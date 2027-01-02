  // ---- round 30 part G (patch 0106, docs/router-r30.md): VGPU_HOST_GPU_ROUTE3_ASFIXED (vgpu/host_gpu_r30_router.hpp) ----------------------------------
  //
  // Included from host_gpu_r28_route2_members.inc (inside Runtime::Impl). With route3 on and the switch on: the library calls as under a fixed setting
  // (Config2::lib_free, LibFix::set_free) and the late key looked for before units 1, 2, 4, ..., 32 (r28route2_late). Off: nothing below does anything.
  bool r30rt_on = false, r30rt_probe = false, r30rt_keyed = false;
  uint64_t r30rt_probes = 0;

  // From r28route2_init with route3 on, before the Session is made.
  void r30rt_init() {
    r30rt_on = r30router::switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_ROUTE3_ASFIXED"));
    if (!r30rt_on) return;
    r28route2_cfg.lib_free = r30router::part_on(std::getenv("VGPU_HOST_GPU_ROUTE3_ASFIXED_LIB"));
    r30rt_probe = r30router::part_on(std::getenv("VGPU_HOST_GPU_ROUTE3_ASFIXED_PROBE"));
    // The default's second run within retry_ratio (as the card's and the cpu's), not skip_ratio: on the A10G it was mini-B's run 5 at 1.33x the card
    // (+29%) and granite's run 4 at 1.17x (+12%), each a whole run (docs/router-r30.md section 2). VGPU_HOST_GPU_ROUTE3_AGAIN_RATIO: another ratio.
    r28route2_cfg.again_ratio = r28route2_cfg.retry_ratio;
    r28route2_cfg.first_cheapest = r30router::part_on(std::getenv("VGPU_HOST_GPU_ROUTE3_ASFIXED_FIRST"));   // (the first choice: the cheapest)
    r28route2_cfg.cold_min_units = r30router::cold_min_units(std::getenv("VGPU_HOST_GPU_ROUTE3_COLD_MIN_UNITS"));   // (round 30 fold)
    if (const char* v = std::getenv("VGPU_HOST_GPU_ROUTE3_AGAIN_RATIO"); v && *v) {
      char* end = nullptr;
      const double d = std::strtod(v, &end);
      if (end != v && d >= 0) r28route2_cfg.again_ratio = d;
    }
  }
  // Before each unit's meter (r28route2_unit): the late key's early looks.
  void r30rt_unit() {
    if (!r30rt_probe || r30rt_keyed || !r28route2 || r28route2->has_record() || r27_init_files || !r27_table_on) return;
    if (!r30router::probe_unit(r28route2->meter().units() + 1)) return;
    ++r30rt_probes;
    r28route2_late("probe");
  }
  void r30rt_summary() {
    if (!r30rt_on) return;
    std::fprintf(stderr, "host_gpu_route3_asfixed: on=1 lib_free=%d probe=%d again_ratio=%.3f first_cheapest=%d probes=%llu keyed=%d late_key=%d cold_min_units=%llu\n", r28route2_cfg.lib_free ? 1 : 0, r30rt_probe ? 1 : 0, r28route2_cfg.again_ratio, r28route2_cfg.first_cheapest ? 1 : 0,
                 static_cast<unsigned long long>(r30rt_probes), r30rt_keyed ? 1 : 0, r27_late_key ? 1 : 0, static_cast<unsigned long long>(r28route2_cfg.cold_min_units));
  }
