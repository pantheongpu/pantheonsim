  // ---- round 35 part A (patch 0145, docs/coldroute-r35.md): VGPU_HOST_GPU_COLDROUTE, members of Runtime::Impl (vgpu/host_gpu_r35_coldroute.hpp) ----
  //
  // Included from host_gpu_r28_route2_members.inc. Before each save of the router's record (r28route2_save, mu held): how long this run has waited on
  // held work (patch 0139's helpers, the one in flight included; read from the warm thread's atomics), and whether that holds the run out of its
  // policy's price (r35cr::held, against the run's wall time so far). The summary line says what was decided.
  int r35cr_state = 0;   // 0 not asked, 1 on, -1 off
  double r35cr_held_s = 0, r35cr_wall_s = -1;
  bool r35cr_marked = false;   // the last save marked the run held
  bool r35cr_cold_untrusted = false;   // the cold run's card-side window scores were dropped (Session::untrust_card_scores)
  // The card library's warms (patch 0061's lib_warm_one, on the warm thread or SAFEWARM's start thread; the lock's wait left out): the enqueues that
  // took at least r35cr::final_s() (a driver finalization of the shape's kernel, which a later run reads from the cache) and their seconds, and
  // every enqueue by time (< 1 ms, < 10 ms, < 50 ms, < 250 ms, < 1 s, more) for the summary.
  // `start`: on the driver's start thread (SAFEWARM's hold), before the start is done.
  std::atomic<double> r35cr_final_s{0}, r35cr_final_start_s{0};
  std::atomic<uint64_t> r35cr_final_n{0};
  std::atomic<uint64_t> r35cr_hist[6] = {};
  void r35cr_warm(double s, bool start) {
    const int b = s < 1e-3 ? 0 : s < 1e-2 ? 1 : s < 5e-2 ? 2 : s < 0.25 ? 3 : s < 1 ? 4 : 5;
    ++r35cr_hist[b];
    if (s < r35cr::final_s()) return;
    ++r35cr_final_n;
    std::atomic<double>& a = start ? r35cr_final_start_s : r35cr_final_s;
    a.store(a.load() + s);   // (one warm at a time: lib_warm_mu; SAFEWARM's start-thread warms come before the warm thread's)
  }
  // SAFEWARM's hold (patch 0130) with COLDSTART on (patch 0139): a recorded shape whose kernel no helper has finalized yet (no done mark,
  // <history>/secondrun/done/L<hash>) is not warmed on the start thread, where its finalization would run in the process before the start is done
  // (mini-B: 6.6 s, mini-h2048: 7.8-8.5 s for the first product, the program waiting for the start); it is left to the warm thread, whose helper
  // finalizes it outside the process (patch 0139), as in run 1. From the start thread, after libs_load (libs_dir and lib_ws_bytes are set).
  std::atomic<uint64_t> r35cr_sw_skipped{0};
  bool r35cr_sw_skip(const LibGemm& g, int math) {
    static const int on = [] { return r35cr::on() && r34cs::on() ? 1 : 0; }();
    if (!on || mode != Mode::Turbo || !r35cr::coldstart_card_ok(host_sm, r35cr::coldstart_user_set())) return false;
    const std::string h = history_dir();
    if (h.empty() || libs_dir.empty()) return false;
    if (r36ar_short(h + "/secondrun")) return false;   // (round 36 part Q, patch 0152)
    const std::string rec = r34sr::lib_record(libs_dir, lib_ws_bytes, r34cs::shape_of(g, math));
    if (r34sr::exists(h + "/secondrun/done/L" + r34sr::hash_text(rec.data(), rec.size()))) return false;
    ++r35cr_sw_skipped;
    return true;
  }
  double r35cr_in_onetime = 0, r35cr_outside = 0;   // (the last tick's)
  // From r28route2_unit, before each unit (mu held): the finalizations so far, to the meter. The start thread's count only as far as the program
  // waited for the start (ks.start_wait_s, part of the one-time costs); the warm thread's join them.
  void r35cr_tick() {
    if (!r28route2 || !r35cr_on()) return;
    r35cr_in_onetime = std::min(r35cr_final_start_s.load(), ks.start_wait_s);
    r35cr_in_onetime += r36cg.st.extra_s;   // (round 36 part Z7, patch 0191: what the cut guard added, inside ks.mod_load_s; a later run does not pay it, so no policy's price; 0 with CUTGUARD off)
    r35cr_in_onetime += r38sb_loads.price_s;   // (round 38 part S, patch 0237: the first compile of the kernels without the recording, inside ks.mod_load_s)
    r35cr_outside = r35cr_final_s.load();
    r28route2->meter_mut().set_held(r35cr_in_onetime, r35cr_outside);
  }

  bool r35cr_on() {
    if (r35cr_state == 0) r35cr_state = r35cr::on() ? 1 : -1;
    return r35cr_state == 1;
  }
  void r35cr_before_save(double exit_wall = -1) {
    if (!r28route2 || !r35cr_on()) return;
    r35cr_tick();
    r35cr_held_s = r34cs_waited();   // (the helpers' wait: an indirect cost, the shapes' calls going the old way meanwhile; the run is not priced)
    r35cr_wall_s = r28route2_wall();
    const bool waited = r35cr::held(r35cr_held_s, r35cr_wall_s);
    // (round 36 part Q, patch 0152: a run that waited on COLDSTART's helpers is held only when the wait can explain that it lost)
    r35cr_marked = r35cr::retry() ? waited : r34cs_working.load() && r36ar::hold_price(waited, exit_wall >= 0, exit_wall, r35cr_held_s + r28route2->meter().held(), r28route2->other_wall());
    // The cold run: windows of the default and the card measured while the run waited on finalizations or helpers say nothing of those policies'
    // steady cost (mini-B, RTX PRO 6000: the default was predicted out in 4 of 5 base series and 10 of 10 COLDSTART series, and the program settled
    // on cpu at 6.5 s; the series that tried the default settled on it at 5.9 s).
    r35cr_cold_untrusted = !r28route2->applied() && r35cr::held(r35cr_held_s + r35cr_final_start_s.load() + r35cr_final_s.load(), r35cr_wall_s);
    if (r35cr_cold_untrusted) r28route2->untrust_card_scores();
    r28route2->set_held(r35cr_marked, r35cr::retry() ? r35cr::kMaxHeld : r36ar::max_held(r36ar_on()));
  }
  void r35cr_summary() {
    if (!r28route2 || r35cr_state != 1) return;
    const r28route2::Session& s = *r28route2;
    const int pol = s.applied() ? s.the_plan().policy : -1;
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    std::fprintf(stderr, "host_gpu_coldroute: on=1 helper_s=%.3f final_start_s=%.3f final_warm_s=%.3f final_n=%llu in_onetime_s=%.3f outside_s=%.3f warms=%llu/%llu/%llu/%llu/%llu/%llu sw_skipped=%llu cold_untrusted=%d wall_s=%.3f marked=%d held_out=%d capped=%d deferred=%d plan=%s policy=%s\n",
                 r35cr_held_s, r35cr_final_start_s.load(), r35cr_final_s.load(), ull(r35cr_final_n.load()), r35cr_in_onetime, r35cr_outside, ull(r35cr_hist[0].load()), ull(r35cr_hist[1].load()), ull(r35cr_hist[2].load()),
                 ull(r35cr_hist[3].load()), ull(r35cr_hist[4].load()), ull(r35cr_hist[5].load()), ull(r35cr_sw_skipped.load()), r35cr_cold_untrusted ? 1 : 0, r35cr_wall_s, r35cr_marked ? 1 : 0, s.held_out() ? 1 : 0, s.held_capped() ? 1 : 0, s.deferred() ? 1 : 0,
                 s.applied() ? r28route2::plan_name(s.the_plan().kind) : "cold", pol >= 0 ? r27::policy_name(pol) : "-");
  }
