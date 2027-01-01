  // ---- round 27 part H (patch 0065, docs/card-eligible-r27.md): PTX the card compiles, with its .version lowered when the driver is older ----------
  //
  // (vgpu/host_gpu_r27_jit.hpp has the rules.) Every PTX module the card is given is loaded here (r27_load, from function_for). The text's `.version` is
  // lowered to the newest the card's driver takes when it is newer; the driver's compiler is then the feature check (a text that uses anything newer
  // fails to load, and the module stays in the simulator, as before). The driver's own compute cache (CUDA_CACHE_PATH, beside the history) keeps the
  // compiled image across processes.
  bool r27_wide = true;            // VGPU_HOST_GPU_JIT_WIDE (the wider retarget, module_card)
  int r27_driver = -1;             // cuDriverGetVersion (-1: not asked yet, 0: not known)
  struct R27Stats {
    uint64_t wide = 0, wide_refused = 0, lowered = 0, loads = 0;
    double jit_s = 0;
  } jit_stats;   // (was r27: renamed in r28, patch 0067 names its router r27)

  void jit_init() {
    r27_wide = r27_wide_on();
  }
  int r27_driver_version() {
    if (r27_driver < 0) {
      int v = 0;
      r27_driver = api.cuDriverGetVersion && api.cuDriverGetVersion(&v) == 0 ? v : 0;
    }
    return r27_driver;
  }
  // Loads what the card is given for a module: a cubin as it is; PTX (`ptx`) with its .version lowered for the driver. The result is cuModuleLoadData's.
  CUresult r27_load(CUmodule* mod, const void* bytes, bool ptx) {
    if (!ptx || mode != Mode::Turbo) return api.cuModuleLoadData(mod, bytes);
    ++jit_stats.loads;
    bool lowered = false;
    const int drv = r27_driver_version();
    const std::string text = r27_lower_ptx_version(static_cast<const char*>(bytes), r27_driver_ptx_isa(drv), &lowered);
    if (lowered) {
      ++jit_stats.lowered;
      if (logging()) std::fprintf(stderr, "host_gpu: the card's PTX .version lowered to the driver's (%d.%d)\n", r27_driver_ptx_isa(drv) / 10, r27_driver_ptx_isa(drv) % 10);
    }
    const auto t0 = std::chrono::steady_clock::now();
    const CUresult r = api.cuModuleLoadData(mod, text.c_str());
    jit_stats.jit_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return r;
  }
  void jit_summary() const {
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    std::fprintf(stderr,
                 "host_gpu_jit: wide=%d driver=%d wide_retargeted=%llu wide_refused=%llu lowered=%llu ptx_loads=%llu jit_s=%.6f\n", r27_wide ? 1 : 0,
                 r27_driver > 0 ? r27_driver : 0, ull(jit_stats.wide), ull(jit_stats.wide_refused), ull(jit_stats.lowered), ull(jit_stats.loads), jit_stats.jit_s);
    r27_vars_summary();   // (host_gpu_r27_vars_members.inc)
  }
