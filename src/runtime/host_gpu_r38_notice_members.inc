  // ---- round 38 part J (patch 0227, docs/notice-r38.md): when turbo runs on the CPU, one line says why (vgpu/host_gpu_r38_notice.hpp) ------------------------
  // Included in Runtime::Impl after the router's members. mu held by every caller.
  int r38nt_ctx_error = 0;             // the start thread's context error, set before the start is done
  uint64_t r38nt_used_at_start = 0;    // the card's memory in use when this process's context had just been made
  bool r38nt_route_done = false;

  // await_start, the driver could not be used. True: the line is said and the old one is not needed.
  bool r38nt_start_failed() {
    if (mode != Mode::Turbo) return false;
    const std::string t = r38nt::held_at_start(r38nt_ctx_error);
    return !t.empty() && r38nt::say(r38nt::Cause::kCardHeld, t);
  }
  // The card has no room for `need` bytes of the program's live memory; free, total: cuMemGetInfo's.
  void r38nt_short(uint64_t need, uint64_t free, uint64_t total) {
    if (mode != Mode::Turbo || !total) return;
    const r38nt::Shortage s = r38nt::shortage(need, kWindowReserve, total, r38nt_used_at_start);
    if (!r38nt::wanted(s.cause)) return;
    r38nt::say(s.cause, s.cause == r38nt::Cause::kCardHeld ? r38nt::held_in_part(need, total, s.others) : r38nt::no_fit(need, total, free));
  }
  // `more` bytes could not be backed.
  void r38nt_unbacked(uint64_t more, uint64_t free, uint64_t total) { r38nt_short(layout.known ? layout.total : backing.bytes() + more, free, total); }
  // A launch refused before anything was backed: the live memory is over the card's.
  void r38nt_refused(uint64_t need) {
    if (mode != Mode::Turbo || !r38nt::wanted(r38nt::Cause::kNoFit)) return;
    size_t freeb = 0, total = 0;
    if (api.cuMemGetInfo(&freeb, &total) == 0) r38nt_short(need, freeb, total);
  }
  // At each unit's policy, each library call of a program without launches, and at exit: the router has put the program on the CPU.
  void r38nt_route() {
    if (r38nt_route_done || !r27 || dead) return;
    // (the card was refused for its memory, and that is said: the router then measures the CPU as the faster side, which is the same news)
    if (!r38nt::wanted(r38nt::Cause::kRouteCpu) || r38nt::g_once.said(r38nt::Cause::kCardHeld) || r38nt::g_once.said(r38nt::Cause::kNoFit) || (r28route2 ? r28route2->user() : r27->is_fixed())) {
      r38nt_route_done = true;
      return;
    }
    if (r27->policy() != r27::kCpu) return;
    const double wall = r28route2 ? r28route2_wall() : -1;
    if ((wall < 0 ? r27_now() : wall) < r38nt::after_s()) return;
    const bool planned = r28route2 && r28route2->applied() && !r28route2->ended();
    const r38nt::Route w = r38nt::route(false, planned, planned && r28route2->the_plan().kind == r28route2::Plan::Trial, true, r27->exploring());
    if (w == r38nt::Route::kNone) return;
    r38nt_route_done = true;
    double cpu_s = 0, other_s = 0;
    if (w == r38nt::Route::kChosen) {   // (against the card policy's runs: the default's may have been on the CPU as well)
      const r28route2::Record2& r = r28route2->record();
      if (r.p[r27::kCpu].wall_n > 0 && r.p[r27::kCard].wall_n > 0) cpu_s = r.p[r27::kCpu].wall_s, other_s = r.p[r27::kCard].wall_s;
    }
    r38nt::say(r38nt::Cause::kRouteCpu, r38nt::route_cpu(w, cpu_s, other_s));
  }
