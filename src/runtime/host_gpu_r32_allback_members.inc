  // ---- round 32 part C (patch 0119, docs/allback-r32.md): all-card backs off when it is losing (vgpu/host_gpu_r32_allback.hpp) ----
  // Asked after every change-of-side count (Runtime::before_simulated, the card launch's side.on_card), mu held. Once it acts, `all_on` is false for the
  // rest of the process: r27_apply (the router's card policy) and r28torchk_lib (the torchk engagement) leave it off.
  const bool r32allback_sw = r32allback::switch_on();
  const bool r32allback_to_cpu = r32allback::cpu_on();   // (=cpu: to the CPU side, r27_cpu)
  bool r32allback_done = false;
  bool r32allback_host = false;   // (=cpu, after it acted: launches, products, card operations and graph replays stay on the host)
  uint64_t r32allback_cpu_kept = 0;
  uint64_t r32allback_changes = 0, r32allback_card = 0, r32allback_launch = 0;
  double r32allback_moved = 0;
  void r32allback_check() {
    if (r32allback_done || !r32allback::backs_off(r32allback_sw, all_on, verify != 0, dead, side.changes, stats.card_runs, side.paying())) return;
    r32allback_done = true;
    r32allback_changes = side.changes, r32allback_card = stats.card_runs, r32allback_launch = stats.offloaded + stats.simulated;
    r32allback_moved = side.moved / 1048576.0;
    all_on = false;
    r32allback_host = r32allback_to_cpu;   // (what the card holds comes back as each simulator launch needs it: before_simulated, memtrack's lazy pulls)
    steady_epoch = ~0ull;   // (0060's steady path is all-card's alone)
    r33allback1_note();   // (round 33 part E, patch 0124: the record the next run starts from)
    if (logging())
      std::fprintf(stderr, "host_gpu_allback: %llu changes of side moved %.1f MiB in %llu card launches: all-card ends, the size rules decide from here on\n",
                   static_cast<unsigned long long>(side.changes), r32allback_moved, static_cast<unsigned long long>(stats.card_runs));
  }
  // try_launch, mu held: true when the launch stays in the simulator (=cpu after the back-off).
  bool r32allback_cpu_launch() {
    if (!r32allback_host) return false;
    ++stats.simulated;
    ++r32allback_cpu_kept;
    if (logging()) last.kept = "allback: all-card backed off to the CPU side (VGPU_HOST_GPU_ALLBACK=cpu)";
    return true;
  }
  void r32allback_summary() const {
    if (!r32allback_sw && !logging()) return;
    std::fprintf(stderr, "host_gpu_allback: on=%d cpu=%d backed=%d cpu_kept=%llu at_changes=%llu at_card=%llu at_launch=%llu at_moved_mib=%.1f\n", r32allback_sw ? 1 : 0, r32allback_to_cpu ? 1 : 0, r32allback_done ? 1 : 0, static_cast<unsigned long long>(r32allback_cpu_kept),
                 static_cast<unsigned long long>(r32allback_changes), static_cast<unsigned long long>(r32allback_card), static_cast<unsigned long long>(r32allback_launch),
                 r32allback_moved);
  }
