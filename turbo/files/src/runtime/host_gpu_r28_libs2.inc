// Round 28 part Q (patch 0073, docs/libs2-r28.md): the library shims' calls on the card's cuDNN / cuFFT / cuSOLVER / cuSPARSE
// (host_gpu_r28_libs2_members.inc). A part of host_gpu.cpp, after Runtime::Impl. Codes as Runtime::lib_call.

int Runtime::lib2_call(MemoryManager& mem, const Lib2Call& c) {
  Impl& im = *impl_;
  // -2: not now and never in this process for this family (the shim stops building its calls for this device).
  if (c.family < 0 || c.family >= kL2Families || !im.r28libs2_usable(c.family) || !im.libs.on || im.dead || (im.libs_tried && !im.libs_ok)) return -2;
  std::lock_guard<GateLock> lock(im.mu);
  if (im.r27_cpu() || im.r27_libs_step_aside(mem)) return -1;   // (the router, as for 0061's calls: the CPU side's unit; card-first with the memory on the card)
  if (c.work < im.r28libs2_sw.min_work) {   // (not timed: the rule never sees these)
    ++im.r28libs2_small;
    return -1;
  }
  return im.r28libs2_call(mem, c);
}

void Runtime::lib2_done(MemoryManager& mem, int code, int family, int64_t rows, double work, double seconds) {
  Impl& im = *impl_;
  std::lock_guard<GateLock> lock(im.mu);
  im.r28libs2_done(mem, code, family, rows, work, seconds);
}
