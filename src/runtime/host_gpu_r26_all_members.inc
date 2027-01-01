  // ---- round 26 part C (patch 0060, docs/card-all-r26.md): every kernel the card can run goes to the card ----------------------------------------------
  //
  // VGPU_HOST_GPU_ALL (vgpu/host_gpu_r26_all.hpp): with it on, the size policy's tests (early, fast keep, after the verdict), its cost test and round 23's
  // rent-or-buy rules are not asked; the policy stays active for what it turns on besides. Read with the policy's other switches (for_device).
  bool all_on = false;
  bool size_rules() const { return r26_size_rules(policy.active(), all_on); }
  SpeedKeeps speed_keeps() const {
    SpeedKeeps k;
    k.size_rule = stats.refused_size;
    k.policy = policy_kept;
    k.policy_cost = policy_cost_kept;
    k.image_rent = image_rent.kept;
    k.push_rent = push_rent.kept;
    k.push_rent_early = push_rent.kept_early;
    return k;
  }
  void r26_all_summary() const {
    const LaunchSplit s = r26_split(stats.offloaded, stats.simulated, r26_host_path_launches().load(std::memory_order_relaxed));
    const SpeedKeeps k = speed_keeps();
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    std::fprintf(stderr, "host_gpu_split: all=%d card=%llu host_path=%llu interpreter=%llu kept_speed=%llu kept_policy=%llu kept_cost=%llu kept_rent=%llu kept_order=%llu kept_history=%llu steady=%llu gemm_held=%llu gemm_held_s=%.6f\n",
                 all_on ? 1 : 0, ull(s.card), ull(s.host_path), ull(s.interpreter), ull(k.total()), ull(k.policy), ull(k.policy_cost),
                 ull(k.image_rent + k.push_rent + k.push_rent_early), ull(order_kept_fp4 + order_kept_ptxk), ull(hist_kept), ull(steady_hits), ull(gemm_held), gemm_held_s);
  }
  // ---- a cuBLAS product while the card holds the memory (VGPU_HOST_GPU_ALL) ----
  // With every launch the card can run on the card, the card holds most of the program's memory between launches. card_gemm (round 15) is built for the other
  // case: it makes the simulator the holder of everything first (reset_for_simulator: every chunk only the card held is pulled, and kept), then pushes what
  // the product reads and pulls its result. In mini-Ergo h2048 that pulled 336 GB for 16 decode tokens. Here the product is what a launch on the card is
  // (Impl::launch's resident path): the chunks only the simulator holds are pushed, the product runs, and every chunk is the card's afterwards; nothing comes
  // back until something on the host reads it (the gate). Taken only while the card holds chunks the simulator does not (card_resident_count > 0) and the
  // switch is on; otherwise card_gemm's own path. A failure before the product ran leaves the memory as it was (false: the host computes it); after, as a
  // launch's. `gemm_held` counts these products, `gemm_held_s` their seconds.
  uint64_t gemm_held = 0, gemm_held_failed = 0;
  double gemm_held_s = 0;
  bool gemm_module_ready() {
    if (gemm_mod) return true;
    const auto load_t0 = std::chrono::steady_clock::now();
    const CUresult load_r = api.cuModuleLoadData(&gemm_mod, kCardGemmPtx);
    ks.gemm_load_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();
    if (load_r) {
      gemm_mod = nullptr;
      gemm_broken = true;
      return false;
    }
    static const char* const names[4] = {"vgpu_card_gemm_t_f16", "vgpu_card_gemm_t_bf16", "vgpu_card_gemm_n_f16", "vgpu_card_gemm_n_bf16"};
    for (int i = 0; i < 4; ++i)
      if (api.cuModuleGetFunction(&gemm_fn[i], gemm_mod, names[i])) {
        gemm_broken = true;
        return false;
      }
    return true;
  }
  bool gemm_card_held(MemoryManager& mem, const GemmCall& g, const GemmExtents& ex) {
    const auto t0 = std::chrono::steady_clock::now();
    // (round 28 part O, patch 0071: with VGPU_HOST_GPU_LAUNCHQ the product is queued behind the launches on the card's stream; only a due write map is read first)
    if (r28q::product_settles_first(r28launchq_on, r26_map_due.load(std::memory_order_acquire))) {
      r28launchq_s.product_settles += inflight;
      settle();
    }
    if (!entry_of(g.a, ex.a_bytes) || !entry_of(g.b, ex.b_bytes) || !entry_of(g.c, ex.c_bytes)) return false;
    if (!await_start()) return false;
    api.cuCtxSetCurrent(ctx);
    if (!gemm_module_ready()) return false;
    const LayoutCache& lay = synced_layout(mem, vmm);
    const uint64_t base = mem.va_base();
    const bool sparse_window = vmm && (mem.reserved_ranges() != 0 || r36ub::process_on());
    if (!sparse_window && lay.hi > base && limits.memory_total && lay.hi - base > limits.memory_total) return false;
    bool backed = true;
    if (sparse_window) {
      for (const auto& [rb, rs] : lay.ranges)
        if (rb < base || !ensure_range(rb, rb + rs)) { backed = false; break; }
    } else {
      backed = lay.hi >= base && ensure_mapped(lay.hi);
    }
    if (!backed) return false;
    if (keeping() && !keeps.empty()) settle_keeps_for_launch();
    // Push what only the simulator holds (Impl::launch's loop: a failure here, with chunks only the card holds, ends the process as it does there).
    uint64_t steady_card = 0;
    const bool steady = steady_now(&steady_card);   // (nothing changed since the last launch on the card: nothing to push, nothing to mark)
    bool card_only_data = steady && steady_card > 0;
    const auto push_failed = [&] {
      push_finish();
      dead = true;
      ++stats.failed;
      ++gemm_held_failed;
      if (r28launchq_on) card_only_data = r28launchq_card_holds();   // (round 28 part O: asked now, the push below does not pass every allocation)
      if (card_only_data) throw Error(Err::Internal, "host_gpu: copying to the card failed while it holds data the simulator does not");
      reset_for_simulator();
      return false;
    };
    // (round 28 part O: the push walks the allocations noted since the last push, as a launch's does (patch 0064's home_push_list), not all of them)
    home_touched.clear();
    std::vector<Res*>& r28_todo = home_todo;
    if (!steady) {
      if (r28launchq_on) home_push_list();
      else {
        r28_todo.clear();
        for (auto& [b, a] : res) r28_todo.push_back(&a);
      }
    }
    if (!steady)
    for (Res* r28_ap : r28_todo) {
      Res& a = *r28_ap;
      card_only_data = card_only_data || a.r.count(Where::Card) > 0;
      if (r28launchq_on && a.r.count(Where::Host) == 0) continue;
      if (r28launchq_on) home_touched.push_back(&a);
      for (const auto& [first, count] : chunk_runs(a.r.host_chunks()))
        for (uint64_t c = first; c < first + count;) {
          const uint64_t n_chunks = std::min<uint64_t>(first + count - c, (32ull << 20) / kChunkSize);
          const uint64_t off = c * kChunkSize, bytes = std::min<uint64_t>(n_chunks * kChunkSize, a.size - off);
          if (!push_range(mem, a.base + off, bytes)) return push_failed();
          stats.pushed_bytes += bytes;
          ks.gemm_pushed += bytes;
          c += n_chunks;
        }
      a.r.card_prepare();
    }
    if (!push_finish()) return push_failed();
    CUdeviceptr pa = g.a, pb = g.b, pc = g.c;
    int m = g.m, n = g.n, k = g.k, tb = g.tb ? 1 : 0;
    long long lda = g.lda, ldb = g.ldb, ldc = g.ldc;
    float alpha = g.alpha, beta = g.beta;
    void* params[] = {&pa, &pb, &pc, &m, &n, &k, &lda, &ldb, &ldc, &tb, &alpha, &beta};
    const unsigned gy = static_cast<unsigned>((g.n + 7) / 8);
    const unsigned gx = g.ta ? static_cast<unsigned>(g.m) : static_cast<unsigned>((g.m + 15) / 16);   // (card_gemm's shapes)
    const auto k0 = std::chrono::steady_clock::now();
    watchdog.arm("vgpu_card_gemm");
    CUresult r = api.cuLaunchKernel(gemm_fn[(g.ta ? 0 : 2) + (g.bf16 ? 1 : 0)], gx, gy, 1, g.ta ? 128 : 256, 1, 1, 0, nullptr, params, nullptr);
    // (round 28 part O: not waited for, as a launch is not (patch 0062): the next settle waits for it, and an error of it is the settle's)
    const bool r28_queue = r28q::product_queued(r28launchq_on, r26_batch, verify != 0, g_runtimes.load(std::memory_order_relaxed) > 1);
    if (!r && !r28_queue) r = api.cuCtxSynchronize();
    if (!r28_queue || r) watchdog.disarm();
    else {
      inflight = true;
      inflight_kernel = "vgpu_card_gemm";
      ++r28launchq_s.products_queued;
    }
    ks.gemm_kernel_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - k0).count();
    if (r && r28launchq_on) card_only_data = r28launchq_card_holds();
    if (r) {   // (as a launch that fails on the card: the context is gone; with data only the card held, the process ends)
      dead = true;
      gemm_broken = true;
      ++stats.failed;
      ++gemm_held_failed;
      if (card_only_data) throw Error(Err::Internal, "host_gpu: a cuBLAS product failed on the card (error " + std::to_string(r) + "), which holds data the simulator does not");
      reset_for_simulator();
      return false;
    }
    std::vector<uint64_t> newly;
    if (!steady && r28launchq_marks(newly)) {   // (round 28 part O: the allocations that changed since the last mark, when they are all known)
      mem.card_void_lookups(newly);
    } else if (!steady || !steady_now(nullptr)) {
      for (auto& [b, a] : res) {   // (as after a launch: the product wrote C, and the card's copy of the rest is current)
        const bool was = a.slot->load(std::memory_order_relaxed) > 0;
        a.r.card_launched();
        update_slot(a);
        if (!was) newly.push_back(a.base);
      }
      mem.card_void_lookups(newly);
      steady_mark();
      r28launchq_full_marked();
    }
    steady_hits += steady;
    ++ks.gemm_card;
    ++gemm_held;
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    gemm_held_s += s;
    stats.card_seconds += s;
    if (logging()) std::fprintf(stderr, "host_gpu: gemm %dx%dx%d on the card, the memory held there: %.3f ms\n", g.m, g.n, g.k, s * 1e3);
    return true;
  }
  // Whether the card holds memory the simulator does not and the switch is on (a racy read before the lock: a wrong answer only changes which path is asked).
  bool all_held(MemoryManager& mem) const { return all_on && !dead && mem.card_resident_count().load(std::memory_order_relaxed) > 0; }
  // ---- the steady state of a program whose launches all go to the card (VGPU_HOST_GPU_ALL) ----
  // After a launch on the card every chunk of every tracked allocation is the card's, and as long as nothing changes a Residency (no host access through the
  // gate, no allocation made or freed, no product or operation on either side: Residency::epoch), the next launch finds the same: nothing to push, nothing
  // to mark as the card's. A decode step of mini-Ergo h2048 is about 1,200 launches over some 1,000 allocations, and these passes over the allocations
  // (the push loop, the byte counts, the marks after the launch) were half of the decode loop's CPU time (perf, docs/card-all-r26.md section 3). With
  // nothing changed since the last launch's mark (steady_mark), steady_now says so and the passes are skipped; their results are the cached ones.
  uint64_t steady_epoch = ~0ull, steady_syncs = ~0ull, steady_card_only = 0, steady_hits = 0;
  size_t steady_n = ~size_t{0}, steady_keeps = 0;   // (round 27 part J: steady_keeps, the keep entries the mark found holding nothing)
  const bool steady_on = r26_all_switch(std::getenv("VGPU_HOST_GPU_STEADY"), true);   // (=0: every launch makes the passes over the allocations)
  bool steady_now(uint64_t* card_only) {
    if (!steady_on || !all_on || verify || !resident || keeps.size() != steady_keeps || Residency::epoch() != steady_epoch || layout.syncs != steady_syncs || res.size() != steady_n) return false;
    if (card_only) *card_only = steady_card_only;
    return true;
  }
  // After a launch on the card has marked its chunks (mu held): the state the next launch may find unchanged.
  void steady_mark() {
    if (!all_on || verify || !resident) return;
    uint64_t card_only = 0;
    for (const auto& [b, a] : res) {
      if (a.r.count(Where::Host)) return;   // (not steady: something is the simulator's alone)
      card_only += card_only_len(a);
    }
    // (round 27 part J: keep entries left by a stretch on the simulator that hold nothing any more, k.kept == 0 after settle_keeps_for_launch, are no
    // reason to make the passes; the router's card policy after a simulator window is then as fast as VGPU_HOST_GPU_ALL from the start.)
    for (const auto& [b, k] : keeps)
      if (k.kept) return;
    steady_keeps = keeps.size();
    steady_card_only = card_only;
    steady_epoch = Residency::epoch();
    steady_syncs = layout.syncs;
    steady_n = res.size();
  }
