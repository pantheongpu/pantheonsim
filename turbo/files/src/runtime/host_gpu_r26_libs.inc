// Round 26 part D (patch 0061, docs/card-libs-r26.md): the library shims' calls on the card's own cuBLAS / cuBLASLt (host_gpu_r26_libs_members.inc).
// A part of host_gpu.cpp, after Runtime::Impl.

int Runtime::lib_call(MemoryManager& mem, const LibCall& c) {
  Impl& im = *impl_;
  // -2: not now and never in this process (the shim stops building calls for this device).
  if (!im.libs.on || im.dead || (im.libs_tried && !im.libs_ok)) return -2;
  if ((c.kind == LibCall::kGemm && !im.libs.gemm) || (c.kind == LibCall::kLt && !im.libs.lt)) return -2;
  std::lock_guard<GateLock> lock(im.mu);
  if (c.work < im.libs.min_work) {   // (not timed: the rule never sees these)
    ++im.lks.small;
    return -1;
  }
  return im.lib_call(mem, c);
}

void Runtime::lib_done(MemoryManager& mem, int code, int path, int64_t rows, double work, double seconds) {
  Impl& im = *impl_;
  std::lock_guard<GateLock> lock(im.mu);
  im.lib_done(mem, code, path, rows, work, seconds);
}
