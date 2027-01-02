  // ---- round 36 wave 7 part U7 (patch 0184, docs/launchpath-r36.md; vgpu/host_gpu_r36_launchpath.hpp): the card's half of a launch site ------------------
  // Members of Runtime::Impl, included in its body. mu held by every caller but the summary.
  // What card_blocker said nothing against, by the numbers that change with what it reads (~0: ask again).
  uint64_t r36lp_layout = ~0ull, r36lp_blockers = ~0ull, r36lp_enters = ~0ull;

  r28mt::SmallReads r36lp_reads;   // (r28pf_read)

  const bool r38ls_on = r38ls::on_with([](const char* n) -> const char* { return std::getenv(n); });   // (round 38 part D, patch 0220, VGPU_HOST_GPU_LATESITE)
  // The router's answer is known without asking it: none, or a run fixed on the card with nothing to predict.
  bool r36lp_router_ready() const {
    if (!r27) return true;
    if (r38sp_over) return false;   // (round 38 part B, patch 0218: the next launch sets the router aside)
    return !r27_in_graph && r28route2 && !r28route2->wants_prediction() && r27->steady_on(r27::kCard) && all_on && !r32allback_done && !r38ls::first_rule_asks(r38ls_on, r36tf_acted, r36tf_moved, r28route2->has_record());
  }
  // (round 38 part D, patch 0220) The same for a launch site and for the copies: also a run VGPU_HOST_GPU_TORCHFIRST put on the card, which has no record. What such a run
  // asks of every launch r38ls_unit asks. (Not for the lane, which writes its launches down later.)
  bool r38ls_ready() const {
    if (r36lp_router_ready()) return true;
    if (r38sp_over) return false;   // (round 38 part B, patch 0218: as in r36lp_router_ready)
    return r38ls::sites_in_first_run(r38ls_on, r36tf_state == R36Tf::Card, r36tf_back) && !r27_in_graph && r28route2 && r27->steady_on(r27::kCard) && all_on && !r32allback_done;
  }
  // Before a site's launch of such a run is counted: whether the rule leaves the card (r36tf_before), and the launch's price on the CPU side, which the next run's plan is
  // made from. False: the ordinary way takes the launch (the policy just changed, or the price is due to be worked out again: one launch in 64 of a key).
  bool r38ls_unit(void* pred, double* s) {
    if (!r27 || r36lp_router_ready()) return true;
    R28Route2Pred* const p = static_cast<R28Route2Pred*>(pred);
    if (r28route2->wants_prediction() && (!p || !p->left)) return false;
    r36tf_before();
    if (!r38ls_ready()) return false;
    if (r28route2->wants_prediction()) {
      --p->left;
      *s = p->s;
    }
    return true;
  }
  // The memory is as the last ordinary launch left it, and nothing in it bars the card (r28passthru_try's questions).
  bool r36lp_memory_same(MemoryManager& mem) {
    if (mem.card_layout_generation() != r28passthru_gen || !steady_now(nullptr) || mem.peer_linked()) return false;
    const uint64_t blockers = mem.card_blocker_generation();
    if (r36lp_layout == r28passthru_gen && r36lp_blockers == blockers && r36lp_enters == r28passthru_state.enters) return true;
    if (mem.card_blocker(vmm)) return false;
    r36lp_layout = r28passthru_gen;
    r36lp_blockers = blockers;
    r36lp_enters = r28passthru_state.enters;
    return true;
  }
  // A unit of a fixed run at `t`: r27_launch's steps for it, the clock read once.
  void r36lp_unit(void* key, double t, double pred, const uint32_t* shape) {
    r27->begin_known(*static_cast<r27::KeyStat*>(key), t);
    r35cr_tick();
    r38rk_unit(r38rk::threads(shape, shape + 3), 0);   // (round 38 part T, patch 0230)
    const double cpu = r28route2->wants_cpu(t) ? r28route2_clock(CLOCK_PROCESS_CPUTIME_ID) : -1;
    const bool ended = r28route2->unit_every(r36lp::kCheckEvery_s, t, cpu, r28route2_wait_s, r28route2_onetime(), r28route2_wall0 < 0 ? -1 : r28route2_wall0 + t, pred);
    r29r3_after_unit();
    if (r27_log) r27_live();   // (round 37 part A, patch 0196: VGPU_HOST_GPU_ROUTE_LOG no longer turns the launch sites off; the unit logs as r27_launch's does)
    if (ended) r28route2_ended();
    if (ended || r28route2->take_checkpoint()) r28route2_save(-1);
    if (r27->take_dirty()) r27_save();
    r27_kao = false;
  }

  bool r36lp_learn(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, r36lp::CardSite* c) {
    if (!r28passthru_state.on || !r28passthru_wanted() || r36h_remote() || args.size() > r36lp::kMaxArgs) return false;
    if (cfg.cooperative || cfg.cluster != std::array<uint32_t, 3>{0, 0, 0} || cfg.shared_bytes > r36lp::kMaxShared || cfg.textures || cfg.conditionals || (cfg.warp_size && cfg.warp_size != 32)) return false;
    // (ggml's fused kernels, which 0076 may give a copy of their input, keep the ordinary way: r28fold_fusion_guarded's two characters)
    if (fn.name.size() >= 18 && fn.name[2] == '1' && fn.name[3] == '3') return false;
    const auto it = r28passthru_fns.find(&fn);
    if (it == r28passthru_fns.end()) return false;
    const R28PtFn& e = it->second;
    if (!home_fn_same(e.key, module_key(fn), e.name.size(), e.name.data(), fn.name.size(), fn.name.data())) return false;
    if (!e.shapes.has(cfg.grid.data(), cfg.block.data(), cfg.shared_bytes) || !r28pt::same_sizes(e.sizes, args) || (e.mc && !e.mc->copies.empty())) return false;
    c->f = nullptr;
    c->name = r36lp::kept(fn.name);
    c->module = e.mc;
    c->table = e.mc && e.mc->tab;
    c->table_writes = pcs.table_writes;
    c->wmap = wmap;
    if (c->table && !sync_ptx_table(*e.mc)) return false;   // (launch_syms: this launch's still)
    if (c->table_writes != pcs.table_writes) return false;
    c->trap = e.trap;
    c->enters = r28passthru_state.enters;
    c->router = r27.get();
    c->key = nullptr;
    if (r27) {
      if (!r38ls_ready()) return false;
      uint64_t arg_bytes = 0;
      for (const auto& a : args) arg_bytes += a.size();
      uint64_t& name = r27_names[fn.uid.key()];   // (patch 0196: by the kernel's own key as r27_launch, not an address a later module's kernel may have)
      if (!name) name = r27::hash_text(fn.name) | 1;
      const uint64_t key = r27::launch_key(reinterpret_cast<const void*>(static_cast<uintptr_t>(name)), uint64_t{cfg.grid[0]} * cfg.grid[1] * cfg.grid[2], uint64_t{cfg.block[0]} * cfg.block[1] * cfg.block[2], arg_bytes);
      c->key = r27->stat(key);
      c->pred = &r28route2_preds[key];   // (r28route2_cpu_pred's; an unordered_map's value stays where it is, and none is erased)
    }
    c->f = e.f;
    return true;
  }

  r36lp::Sent r36lp_try(r36lp::Site& s, void** args, MemoryManager& mem) {
    const r36lp::CardSite& c = s.card;
    r36lp::Counts& n = r36lp::g_counts;
    if (!r28passthru_state.on || !c.f || c.enters != r28passthru_state.enters || r32allback_host || !r28passthru_wanted() || !start_ready || start_failed) {
      ++n.no_state;
      return r36lp::Sent::No;
    }
    if (c.router != r27.get() || !r38ls_ready()) {
      ++n.no_router;
      return r36lp::Sent::No;
    }
    if (!r36lp_memory_same(mem)) {
      ++n.no_memory;
      return r36lp::Sent::No;
    }
    if (c.table && (c.table_writes != pcs.table_writes || c.wmap != wmap)) {
      ++n.no_table;
      return r36lp::Sent::No;
    }
    const MemoryManager::HostMapRange range = mem.host_map_range();
    bool host = false;
    for (uint32_t a = 0; a < s.nargs; ++a) {
      if (!args[a]) return r36lp::Sent::No;
      if (host || !r36lp::may_point_to_host(args[a], s.size[a], range)) continue;
      for (uint32_t i = 0; i + 8 <= s.size[a] && !host; i += 8) {
        uint64_t v;
        std::memcpy(&v, static_cast<const uint8_t*>(args[a]) + i, 8);
        host = v && mem.host_map_possible(v) && mem.is_host_mapped(v);
      }
    }
    // A pointer into mapped host memory (or bytes that look like one: PyTorch's concatenation passes a table whose unused rows are what the stack held):
    // the ordinary way gives the card the buffers and waits for the kernel, as nothing else would before the program reads them. So here.
    if (host && (c.trap || !hostmap || !pin_host_maps(mem))) {
      ++n.host_arg;
      return r36lp::Sent::No;
    }
    double pred = 0;
    if (!r38ls_unit(c.pred, &pred)) {
      ++n.no_router;
      return r36lp::Sent::No;
    }
    const auto now = std::chrono::steady_clock::now();
    if (r27) {
      r36lp_unit(c.key, std::chrono::duration<double>(now - r27_t0).count(), pred, s.shape.data());
      if (!r27->steady_on(r27::kCard)) {   // (this unit ended the card's run: r27_launch's end, and the ordinary way with the answer)
        const r27::Policy p = r27->policy();
        r27_apply(p);
        if (p == r27::kCpu) ++stats.simulated;
        r36td_answer.put(p == r27::kCpu);
        ++n.answered;
        return r36lp::Sent::Answered;
      }
      ++r27_card_units;
    }
    InternalScope internal;
    api.cuCtxSetCurrent(ctx);
    fast_last = nullptr;
    early_kept_now = false;
    r28fusion_plan = {};
    watchdog.arm_kept(c.name, now);
    r34lc::stamp(r34lc::kPtChecks);
    CUresult r = api.cuLaunchKernel(static_cast<CUfunction>(c.f), s.shape[0], s.shape[1], s.shape[2], s.shape[3], s.shape[4], s.shape[5], s.shape[6], nullptr, args, nullptr);
    if (host && !r) {
      r = api.cuCtxSynchronize();
      ++n.waited;
    }
    r34lc::stamp(r34lc::kDriver);
    if (r) {   // (as r28passthru_try)
      if (!inflight || host) watchdog.disarm();
      dead = true;
      ++stats.failed;
      throw Error(Err::Internal, "host_gpu: " + *c.name + " failed on the card (error " + std::to_string(r) + "), which holds data from earlier launches that the simulator does not, so the simulator "
                  "cannot take the launch over and the process ends (VGPU_HOST_GPU_PASSTHRU=0 keeps the per-launch path, docs/passthru-r28.md)");
    }
    inflight = true;
    inflight_kernel.keep(c.name);
    r26s.queued += !host;   // (r26_note's part for a queued launch outside a graph's learning, which r26_keep_in_sim's thread state rules out: the caller)
    if (c.trap) r26_queued_trap = true;
    ++stats.card_runs;
    ++stats.offloaded;
    ++steady_hits;
    r28passthru_state.sent_fast();
    if (r27) r27->queued();
    ++n.sent;
    r34lc::stamp(r34lc::kPtPost);
    r34lc::where(r34lc::kWherePt);
    if (r37lane::on()) r37lane_card(mem, host, now);   // (patch 0204)
    return r36lp::Sent::Yes;
  }
  // One product on the card's cuBLAS that is as one before it, with the memory as the last ordinary launch left it (every chunk of every allocation the
  // card's alone) and the product to be queued behind the launches: lib_call's answer with nothing to settle, push, pull or mark. True: `*code` is the
  // answer. False: nothing was done. (Runtime::lib_call, after the questions of the router and of the minimum work.)
  bool r36lp_gemm(MemoryManager& mem, const LibCall& c, int* code) {
    if (!r36lp::on() || c.kind != LibCall::kGemm || c.gemms.size() != 1 || c.gemms[0].pointers() || c.regions.empty() || !r28passthru_state.on) return false;
    if (dead || verify || !resident || mode != Mode::Turbo || !start_ready || start_failed || g_r36h || !libs_ok || libs.verify || logging() || !keeping()) return false;
    if (r33pw_on && r31st::call_reduced(c)) return false;
    if (!lib_seen.count(lib_shape(c)) || !r36lp_memory_same(mem) || lib_regions_clash(c.regions)) return false;
    for (const LibRegion& r : c.regions)
      if (!r.span() || !entry_of(r.addr, r.span())) return false;
    InternalScope internal;
    R30LibqCall r30q(*this, mem, r30libq_queues, c.kind, libs.verify);
    if (!r30libq_now || r28q::product_settles_first(r28launchq_on, r26_map_due.load(std::memory_order_acquire))) return false;
    if (!lib_forced(libs, c) && !(libs.tf32_warm && r31st::call_reduced(c)) && !r28torchk_no_rule(mem)) return false;   // (the measured rule is asked: the ordinary way)
    api.cuCtxSetCurrent(ctx);
    r26_thread_enter();
    r34sr_note_lib(c);
    r38sp_note_lib(c.regions);   // (round 38 part B, patch 0218)
    const auto t0 = std::chrono::steady_clock::now();
    const int st = lib_run(c);
    inflight = true;
    static const std::string* const what = r36lp::kept("a cuBLAS call");
    inflight_kernel.keep(what);
    ++r30libq_ks.queued;
    if (st) {   // (the library refused the call: nothing was written)
      ++lks.refused[0];
      *code = -1;
      return true;
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    lks.kernel_s += s;
    lks.s += s;
    stats.card_seconds += s;
    ++lks.items;
    ++lks.card[0];
    ++r36lp::g_counts.gemm;
    if (r37lane::on()) r37lane_keep(c);   // (patch 0204)
    *code = 1;
    return true;
  }
  // A copy to a chunk the simulator once read back stays on the card's side while every launch is the card's: written the old way it would be the
  // simulator's again, and the launch after it an ordinary one with a push.
  bool r36lp_copies_stay() const { return r36lp::on() && r28passthru_state.on && (!r27 || r38ls_ready()); }
  void r36lp_summary() const {
    if (!r36lp::on()) return;
    char b[320];
    r36lp::line(r36lp::g_counts, b, sizeof b);
    std::fprintf(stderr, "%s\n", b);
  }
