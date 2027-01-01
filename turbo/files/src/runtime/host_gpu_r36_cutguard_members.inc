// Round 36 part Z7 (patch 0191, docs/cutguard-r36.md): VGPU_HOST_GPU_CUTGUARD, members of Runtime::Impl (vgpu/host_gpu_r36_cutguard.hpp).
// function_for asks r36cg_admits (mu held, the driver started) before the card's driver is given a cut; the summary prints r36cg.
r36cg::Guard r36cg;
bool r36cg_open = false;
std::string r36cg_name;   // the driver and the card the verdicts are for

bool r36cg_admits(const void* bytes, size_t n) {
  if (!r36cg::on()) return true;
  if (!r36cg_open) {
    r36cg_open = true;
    const std::string h = history_dir(), drv = r36cg::driver_name(lib_path);
    if (!drv.empty()) r36cg_name = drv + "-sm" + std::to_string(host_sm);
    std::string file;
    if (!h.empty() && !r36cg_name.empty() && history::make_dirs(h + "/cutguard")) file = h + "/cutguard/" + r36cg::file_name(drv, host_sm);
    r36cg.open(file);
    if (r36cg.stopped()) r30ff::cuts_refused().store(true, std::memory_order_relaxed);
  }
  const bool ok = r36cg.admits(bytes, n, [&](r36cg::Client& c) {
    std::vector<std::string> env;   // the driver's variables as this process's driver sees them, and what it finds its files by
    for (char** e = r36ls_take_env(); e && *e; ++e)   // (patch 0189's copy: the program may be in setenv on another thread)
      if (std::strncmp(*e, "CUDA_", 5) == 0 || std::strncmp(*e, "HOME=", 5) == 0 || std::strncmp(*e, "PATH=", 5) == 0) env.push_back(*e);
    const char* r = c.start(r34sr::cli_path(), lib_path, card_dev, std::move(env));
    if (logging()) std::fprintf(stderr, "host_gpu: a helper tries the cuts this driver has not loaded before: %s\n", r);
    return r;
  });
  if (r36cg.stopped()) r30ff::cuts_refused().store(true, std::memory_order_relaxed);   // (no module is cut any more: their other kernels come from one whole image)
  return ok;
}
