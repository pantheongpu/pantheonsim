// Round 28 part Q (patch 0073, docs/libs2-r28.md): the library shims' calls on the card's cuDNN / cuFFT / cuSOLVER / cuSPARSE
// (host_gpu_r28_libs2_members.inc). A part of host_gpu.cpp, after Runtime::Impl. Codes as Runtime::lib_call.

int Runtime::lib2_call(MemoryManager& mem, const Lib2Call& c) {
  Impl& im = *impl_;
  if (c.op == kL2SpKeep && c.sk.step == r36sk::kRelease) {   // (round 36 part W7, patch 0186)
    std::lock_guard<GateLock> lock(im.mu);
    im.r36sk_release(c.sk.ticket);
    return 1;
  }
  // -2: not now and never in this process for this family (the shim stops building its calls for this device).
  if (c.family < 0 || c.family >= kL2Families || !im.r28libs2_usable(c.family) || !im.libs.on || im.dead || im.libs_refused) return -2;
  std::lock_guard<GateLock> lock(im.mu);
  if (c.op == kL2SpKeep && c.sk.step == r36sk::kCopy && !im.r36sk_copy_fits(c)) return -1;   // (round 36 part W7, patch 0186)
  if (!c.must && (im.r27_cpu() || im.r27_libs_step_aside(mem))) return -1;   // (the router, as for 0061's calls: the CPU side's unit; card-first with the memory on the card)
  if (!c.must && c.work < im.r28libs2_sw.min_work && !im.r28torchk_small(mem)) {   // (not timed: the rule never sees these; round 28 part X: unless the card holds the memory card-first)
    ++im.r28libs2_small;
    return -1;
  }
  im.r28settle_begin();   // (round 28 part W, patch 0079)
  return im.r28torchk_lib(im.r28settle_exit(mem, c.regions, im.r28libs2_call(mem, c)));   // (round 28 part X: the first call on the card starts the card-first admission)
}

// Round 36 part N6 (patch 0178): under the conditions of lib2_call for a convolution.
int Runtime::lib2_engines(MemoryManager& mem, r36cp::Query* q, int64_t plan) {
  Impl& im = *impl_;
  const int none = q ? static_cast<int>(r36cp::kSimulators) : -1;
  if (!r36cp::process_on() || !im.r28libs2_usable(kL2Conv) || !im.libs.on || im.dead || im.libs_refused) return none;
  std::lock_guard<GateLock> lock(im.mu);
  if (!q || q->json_of || !q->dropped.empty()) return im.r36cp_enter_plan(plan, q);
  if (im.r27_cpu() || im.r27_libs_step_aside(mem) || (q->work < im.r28libs2_sw.min_work && !im.r28torchk_small(mem))) return none;
  return im.r36cp_enter(mem, *q);
}

void Runtime::lib2_done(MemoryManager& mem, int code, int family, int64_t rows, double work, double seconds) {
  Impl& im = *impl_;
  std::lock_guard<GateLock> lock(im.mu);
  im.r28libs2_done(mem, code, family, rows, work, seconds);
}
