  // Round 29 part D (patch 0094, docs/ergo2-r29.md, VGPU_HOST_GPU_ERGO2): members of Runtime::Impl. The rules without a driver are in
  // vgpu/host_gpu_r29_ergo2.hpp; this is the driver side. Two hand-overs through vgpu_turbo_card_op_v1 (CardOp::out carries the struct):
  //   kR29SdpaDevKind  an attention the cuDNN shim hands over with its device operands (R29SdpaDev): four kernels write O on the card;
  //   kR29GemmC32Kind  a cublasGemmEx with 16-bit operands and a float result (R29GemmC32): patch 0060's held product with a float C.
  // Each runs as 0060's held product does (gemm_card_held, host_gpu_r26_all_members.inc; r29ergo2_held below): the chunks only the simulator holds are
  // pushed, the kernels are queued on the card, and every tracked chunk is the card's afterwards. Taken only with the switch on, the card-first admission
  // on and the card holding memory (all_held); otherwise false and the shim goes on as before.
  bool r29ergo2_on = r29ergo2_asked();   // (read once, when the runtime is made; round 29 fold: with ALL or route3's card policy unless set)
  bool r29ergo2_broken = false;
  CUmodule r29ergo2_mod = nullptr;
  CUfunction r29ergo2_fn[11] = {};   // scores f16/bf16, sums, pv f16/bf16, out f16/bf16, gemm t_f16 t_bf16 n_f16 n_bf16 (float C)
  struct R29Ergo2Stats {
    uint64_t asked = 0, card = 0, declined_off = 0, declined_shape = 0, declined_entry = 0, declined_scratch = 0, failed = 0, queued = 0, pushed = 0;
    uint64_t gemm_asked = 0, gemm_card = 0, gemm_declined = 0;
    double s = 0, kernel_s = 0, gemm_s = 0;
  } r29ergo2_st;

  bool r29ergo2_module_ready() {
    if (r29ergo2_mod) return true;
    if (r29ergo2_broken) return false;
    if (api.cuModuleLoadData(&r29ergo2_mod, kR29Ergo2Ptx)) {
      r29ergo2_mod = nullptr;
      r29ergo2_broken = true;
      if (logging() || !quiet()) std::fprintf(stderr, "host_gpu: the driver did not compile the round-29 kernels: attention and the float-result products stay where they were\n");
      return false;
    }
    static const char* const names[11] = {"vgpu_r29_sdpa_scores_f16", "vgpu_r29_sdpa_scores_bf16", "vgpu_r29_sdpa_sums",       "vgpu_r29_sdpa_pv_f16",
                                          "vgpu_r29_sdpa_pv_bf16",    "vgpu_r29_sdpa_out_f16",     "vgpu_r29_sdpa_out_bf16",   "vgpu_r29_gemm_t_f16_f32",
                                          "vgpu_r29_gemm_t_bf16_f32", "vgpu_r29_gemm_n_f16_f32",   "vgpu_r29_gemm_n_bf16_f32"};
    for (int i = 0; i < 11; ++i)
      if (api.cuModuleGetFunction(&r29ergo2_fn[i], r29ergo2_mod, names[i])) {
        r29ergo2_broken = true;
        return false;
      }
    return true;
  }

  bool r29ergo2_engaged(MemoryManager& mem) { return r29ergo2_on && !r29ergo2_broken && !dead && !gemm_broken && !verify && all_held(mem); }

  // gemm_card_held's frame around `launch` (mu held, the operands checked inside one allocation each, the driver started, the module loaded): the window
  // backed, the kept chunks settled, what only the simulator holds pushed; `launch` queues the kernels; then every tracked chunk is the card's, as after a
  // launch. False before anything was queued: nothing changed. A failure after the push is the held product's: with data only the card holds, the process ends.
  template <class Launch>
  bool r29ergo2_held(MemoryManager& mem, const char* name, Launch&& launch) {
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
    uint64_t steady_card = 0;
    const bool steady = steady_now(&steady_card);
    bool card_only_data = steady && steady_card > 0;
    const auto push_failed = [&] {
      push_finish();
      dead = true;
      ++stats.failed;
      ++r29ergo2_st.failed;
      if (r28launchq_on) card_only_data = r28launchq_card_holds();
      if (card_only_data) throw Error(Err::Internal, "host_gpu: copying to the card failed while it holds data the simulator does not");
      reset_for_simulator();
      return false;
    };
    home_touched.clear();
    std::vector<Res*>& todo = home_todo;
    if (!steady) {
      if (r28launchq_on) home_push_list();
      else {
        todo.clear();
        for (auto& [b, x] : res) todo.push_back(&x);
      }
      for (Res* ap : todo) {
        Res& x = *ap;
        card_only_data = card_only_data || x.r.count(Where::Card) > 0;
        if (r28launchq_on && x.r.count(Where::Host) == 0) continue;
        if (r28launchq_on) home_touched.push_back(&x);
        for (const auto& [first, count] : chunk_runs(x.r.host_chunks()))
          for (uint64_t c = first; c < first + count;) {
            const uint64_t n_chunks = std::min<uint64_t>(first + count - c, (32ull << 20) / kChunkSize);
            const uint64_t off = c * kChunkSize, bytes = std::min<uint64_t>(n_chunks * kChunkSize, x.size - off);
            if (!push_range(mem, x.base + off, bytes)) return push_failed();
            stats.pushed_bytes += bytes;
            r29ergo2_st.pushed += bytes;
            c += n_chunks;
          }
        x.r.card_prepare();
      }
    }
    if (!push_finish()) return push_failed();
    const auto k0 = std::chrono::steady_clock::now();
    watchdog.arm(name);
    CUresult r = launch();
    const bool queue = r28q::product_queued(r28launchq_on, r26_batch, verify != 0, g_runtimes.load(std::memory_order_relaxed) > 1);
    if (!r && !queue) r = api.cuCtxSynchronize();
    if (!queue || r) watchdog.disarm();
    else {
      inflight = true;
      inflight_kernel = name;
      ++r29ergo2_st.queued;
    }
    r29ergo2_st.kernel_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - k0).count();
    if (r && r28launchq_on) card_only_data = r28launchq_card_holds();
    if (r) {
      dead = true;
      r29ergo2_broken = true;
      ++stats.failed;
      ++r29ergo2_st.failed;
      if (card_only_data) throw Error(Err::Internal, std::string("host_gpu: ") + name + " failed on the card (error " + std::to_string(r) + "), which holds data the simulator does not");
      reset_for_simulator();
      return false;
    }
    std::vector<uint64_t> newly;
    if (!steady && r28launchq_marks(newly)) {
      mem.card_void_lookups(newly);
    } else if (!steady || !steady_now(nullptr)) {
      for (auto& [b, x] : res) {
        const bool was = x.slot->load(std::memory_order_relaxed) > 0;
        x.r.card_launched();
        update_slot(x);
        if (!was) newly.push_back(x.base);
      }
      mem.card_void_lookups(newly);
      steady_mark();
      r28launchq_full_marked();
    }
    steady_hits += steady;
    return true;
  }

  // Before either hand-over's kernels: a due write map read (as gemm_card_held), the driver up, the module loaded.
  bool r29ergo2_ready() {
    if (r28q::product_settles_first(r28launchq_on, r26_map_due.load(std::memory_order_acquire))) {
      r28launchq_s.product_settles += inflight;
      settle();
    }
    if (!await_start()) return false;
    api.cuCtxSetCurrent(ctx);
    return r29ergo2_module_ready();
  }

  // mu held (Impl::card_op). True: O holds the result on the card (and the simulator's memory reads it through the gate). False: nothing was changed.
  bool r29ergo2_sdpa(MemoryManager& mem, const R29SdpaDev& a) {
    InternalScope internal;
    ++r29ergo2_st.asked;
    const auto t0 = std::chrono::steady_clock::now();
    if (!r29ergo2_engaged(mem)) {
      ++r29ergo2_st.declined_off;
      return false;
    }
    if (!r29_sdpa_ok(a)) {
      ++r29ergo2_st.declined_shape;
      return false;
    }
    const int64_t qd[4] = {a.B, a.Hq, a.Sq, a.D}, od[4] = {a.B, a.Hq, a.Sq, a.Dv};
    const int64_t kd[4] = {a.B, a.Hk, a.c1, a.D}, vd[4] = {a.B, a.Hv, a.c1, a.Dv};
    if (!entry_of(a.q, r29_span_bytes(qd, a.qs)) || !entry_of(a.k, r29_span_bytes(kd, a.ks)) || !entry_of(a.v, r29_span_bytes(vd, a.vs)) ||
        !entry_of(a.o, r29_span_bytes(od, a.os))) {
      ++r29ergo2_st.declined_entry;
      return false;
    }
    const bool has_rows = r29_rows_needed(a);
    const int64_t rows = a.B * a.Hq * a.Sq, keys = a.c1 - a.c0;
    const R29Split sp = r29_split(rows, keys, host_known ? host_mp : 0u);
    const R29Scratch sc = r29_scratch(rows, keys, sp.nsplit, a.Dv, a.Sq, has_rows);
    if (!r29ergo2_ready()) return false;
    if (has_rows) settle();   // (the row table goes up with a synchronous copy: nothing queued may still read the scratch buffer)
    if (!ops_scratch_ensure(sc.bytes)) {
      ++r29ergo2_st.declined_scratch;
      return false;
    }
    if (has_rows) {
      std::vector<int32_t> rt(static_cast<size_t>(a.Sq) * 2);
      for (int64_t i = 0; i < a.Sq; ++i) rt[static_cast<size_t>(2 * i)] = static_cast<int32_t>(a.lo[i]), rt[static_cast<size_t>(2 * i + 1)] = static_cast<int32_t>(a.hi[i]);
      if (api.cuMemcpyHtoD(ops_scratch + sc.rows, rt.data(), rt.size() * 4)) {
        ++r29ergo2_st.declined_scratch;
        return false;
      }
    }
    R29Geo g = r29_geo(a, sp, has_rows);
    CUdeviceptr pq = a.q, pk = a.k, pv = a.v, po = a.o;
    CUdeviceptr pp = ops_scratch + sc.p, pmx = ops_scratch + sc.mx, pz = ops_scratch + sc.z, ppo = ops_scratch + sc.po, prow = has_rows ? ops_scratch + sc.rows : 0;
    const int t = a.bf16 ? 1 : 0;
    const unsigned gx = static_cast<unsigned>(rows), gy = static_cast<unsigned>(sp.nsplit);
    void* p1[] = {&pq, &pk, &prow, &pp, &pmx, &g};
    void* p2[] = {&prow, &pp, &pmx, &pz, &g};
    void* p3[] = {&pv, &prow, &pp, &pmx, &pz, &ppo, &g};
    void* p4[] = {&ppo, &po, &g};
    const bool ok = r29ergo2_held(mem, "vgpu_r29_sdpa", [&] {   // (the four kernels, queued in order on the stream the program's launches use)
      CUresult r = api.cuLaunchKernel(r29ergo2_fn[0 + t], gx, gy, 1, kR29Threads, 1, 1, 0, nullptr, p1, nullptr);
      if (!r) r = api.cuLaunchKernel(r29ergo2_fn[2], gx, gy, 1, kR29Threads, 1, 1, 0, nullptr, p2, nullptr);
      if (!r) r = api.cuLaunchKernel(r29ergo2_fn[3 + t], gx, gy, 1, kR29Threads, 1, 1, 0, nullptr, p3, nullptr);
      if (!r) r = api.cuLaunchKernel(r29ergo2_fn[5 + t], gx, 1, 1, kR29Threads, 1, 1, 0, nullptr, p4, nullptr);
      return r;
    });
    if (!ok) return false;
    ++r29ergo2_st.card;
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    r29ergo2_st.s += s;
    stats.card_seconds += s;
    if (logging())
      std::fprintf(stderr, "host_gpu: attention %lld rows x %lld keys on the card in place (round 29, %d splits of %d): %.3f ms\n", static_cast<long long>(rows),
                   static_cast<long long>(keys), sp.nsplit, sp.len, s * 1e3);
    return true;
  }

  // mu held (Impl::card_op). True: C holds the product on the card. False: nothing was changed (the shim's host path computes it).
  bool r29ergo2_gemm(MemoryManager& mem, const R29GemmC32& g) {
    InternalScope internal;
    ++r29ergo2_st.gemm_asked;
    const auto t0 = std::chrono::steady_clock::now();
    const R29GemmBytes ex = r29_gemm_bytes(g);
    if (!r29ergo2_engaged(mem) || !ex.ok || !entry_of(g.a, ex.a) || !entry_of(g.b, ex.b) || !entry_of(g.c, ex.c) || !r29ergo2_ready()) {
      ++r29ergo2_st.gemm_declined;
      return false;
    }
    const R29GemmGrid gr = r29_gemm_grid(g);
    CUdeviceptr pa = g.a, pb = g.b, pc = g.c;
    int m = g.m, n = g.n, k = g.k, tb = g.tb ? 1 : 0;
    long long lda = g.lda, ldb = g.ldb, ldc = g.ldc;
    float alpha = g.alpha, beta = g.beta;
    void* params[] = {&pa, &pb, &pc, &m, &n, &k, &lda, &ldb, &ldc, &tb, &alpha, &beta};
    if (!r29ergo2_held(mem, "vgpu_r29_gemm_f32", [&] { return api.cuLaunchKernel(r29ergo2_fn[7 + gr.fn], gr.gx, gr.gy, 1, gr.block, 1, 1, 0, nullptr, params, nullptr); })) {
      ++r29ergo2_st.gemm_declined;
      return false;
    }
    ++r29ergo2_st.gemm_card;
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    r29ergo2_st.gemm_s += s;
    stats.card_seconds += s;
    if (logging()) std::fprintf(stderr, "host_gpu: gemm %dx%dx%d (float result) on the card, the memory held there (round 29): %.3f ms\n", g.m, g.n, g.k, s * 1e3);
    return true;
  }

  void r29ergo2_summary() const {
    const R29Ergo2Stats& s = r29ergo2_st;
    const auto u = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    std::fprintf(stderr,
                 "host_gpu_ergo2: on=%d asked=%llu card=%llu declined_off=%llu declined_shape=%llu declined_entry=%llu declined_scratch=%llu failed=%llu queued=%llu "
                 "gemm_asked=%llu gemm_card=%llu gemm_declined=%llu pushed_mib=%.1f s=%.6f gemm_s=%.6f kernel_s=%.6f\n",
                 r29ergo2_on ? 1 : 0, u(s.asked), u(s.card), u(s.declined_off), u(s.declined_shape), u(s.declined_entry), u(s.declined_scratch), u(s.failed), u(s.queued),
                 u(s.gemm_asked), u(s.gemm_card), u(s.gemm_declined), s.pushed / 1048576.0, s.s, s.gemm_s, s.kernel_s);
  }
