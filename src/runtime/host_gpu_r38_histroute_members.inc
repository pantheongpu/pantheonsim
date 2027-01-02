  // ---- round 38 part U (patch 0236, vgpu/host_gpu_r38_histroute.hpp, docs/trial-r38.md): VGPU_HOST_GPU_HISTROUTE -------------------------------------
  // Included from host_gpu_r28_route2_members.inc (inside Runtime::Impl). mu held by the callers.
  const bool r38hr_on = r38hr::on([](const char* n) -> const char* { return std::getenv(n); });
  bool r38hr_gave_up = false;

  // hist_init (before the driver would be started) and hist_keeps (a launch), only while the history holds the run: whether the router has it on the card.
  bool r38hr_gives_up() {
    if (!r38hr_on || !r28route2 || !r38hr::wants_card(r28route2->the_plan(), r28route2->ended(), r36tf_state == R36Tf::Ask)) return false;
    hist_hold = false;
    r38hr_gave_up = true;
    if (logging()) std::fprintf(stderr, "host_gpu_history: the router has this run on the card: the driver starts, and the record's verdict (%s) is dropped\n", hist_before.c_str());
    return true;
  }
  void r38hr_summary() const {
    if (r38hr_on && hist_on) std::fprintf(stderr, "host_gpu_histroute: on=1 before=%s gave_up=%d held=%d\n", hist_before.c_str(), r38hr_gave_up ? 1 : 0, hist_hold ? 1 : 0);
  }
