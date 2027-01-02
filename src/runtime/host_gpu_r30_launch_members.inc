  // ---- round 30 part A (patch 0100, docs/launch-r30.md; vgpu/host_gpu_r30_launch.hpp): the card path's fixed cost per launch and library call -------
  // Members of Runtime::Impl, included in its body after host_gpu_r29_ergo2_members.inc. VGPU_HOST_GPU_LAUNCH=1; off: every member below is a no-op
  // (settle() and cuCtxSynchronize as before, the driver's own cuCtxSetCurrent in `api`).
  const bool r30launch_on = r30launch::env_on();
  r30launch::Counts r30launch_ks;
  // 1. cuCtxSetCurrent through the per-thread note (after Api::load and 0071's profile wrap, so the profile counts the calls made).
  // (a function-local pointer, not a struct holding it: GCC 13.3 crashes on a member struct with a field of this file's anonymous-namespace types)
  using R30SetFn = CUresult (*)(CUcontext);
  static R30SetFn& r30launch_real_set() {
    static R30SetFn f = nullptr;
    return f;
  }
  static std::atomic<uint64_t>& r30launch_setcur_count(int skipped) {
    static std::atomic<uint64_t> n[2] = {};
    return n[skipped];
  }
  static CUresult r30launch_w_setcur(CUcontext c) {
    bool skipped = false;
    const int r = r30launch::CurrentNote::set(c, [](void* x) { return static_cast<int>(r30launch_real_set()(static_cast<CUcontext>(x))); }, &skipped);
    r30launch_setcur_count(skipped ? 1 : 0).fetch_add(1, std::memory_order_relaxed);
    return static_cast<CUresult>(r);
  }
  static void r30launch_wrap_api(Api& a) {
    if (!r30launch::env_on() || !a.cuCtxSetCurrent || a.cuCtxSetCurrent == &r30launch_w_setcur) return;
    if (!r30launch_real_set()) r30launch_real_set() = a.cuCtxSetCurrent;
    a.cuCtxSetCurrent = &r30launch_w_setcur;
  }

  // 2. The walk over the keep entries before a card launch (settle_keeps_for_launch; 0062's steady test, r28launchq_steady): it does something only for an
  // entry with chunks kept (k.kept > 0), and only keep_mark raises k.kept. When the last walk left no entry kept and no chunk was marked since (keep_marks_made
  // unchanged: the count is the process's, so another runtime's mark counts too), the walk would change nothing and is not made.
  uint64_t r30launch_clean_at = ~uint64_t{0};   // keep_marks_made() at the start of the last walk that left nothing kept; ~0: not known
  uint64_t r30launch_walks = 0, r30launch_walks_skipped = 0;
  bool r30launch_keeps_clean() const { return r30launch_on && r30launch_clean_at == keep_marks_made().load(std::memory_order_relaxed); }
  // Before settle_keeps_for_launch's walk: true when it is not needed.
  bool r30launch_skip_walk() {
    if (!r30launch_on) return false;
    if (r30launch_keeps_clean()) {
      ++r30launch_walks_skipped;
      return true;
    }
    ++r30launch_walks;
    return false;
  }
  // After the walk (started when keep_marks_made() was `at`): whether any entry is still kept (an entry whose allocation is gone keeps its count).
  void r30launch_walked(uint64_t at) {
    if (!r30launch_on) return;
    for (const auto& [b, k] : keeps)
      if (k.kept) {
        r30launch_clean_at = ~uint64_t{0};
        return;
      }
    r30launch_clean_at = at;
  }

  void r30launch_summary() {
    if (!r30launch_on || quiet()) return;
    r30launch::Counts c = r30launch_ks;
    c.setcur_skipped = r30launch_setcur_count(1).load(std::memory_order_relaxed);
    c.setcur_made = r30launch_setcur_count(0).load(std::memory_order_relaxed);
    c.walks = r30launch_walks;
    c.walks_skipped = r30launch_walks_skipped;
    char line[512];
    r30launch::summary_line(r30launch_on, c, line, sizeof line);
    std::fprintf(stderr, "%s\n", line);
  }
