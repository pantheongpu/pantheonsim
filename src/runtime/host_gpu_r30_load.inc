// ---- round 30 part E (patch 0104, docs/load-r30.md): the shim's call for a host-to-device copy (vgpu/host_gpu_r30_load.hpp) ----
// Included once by host_gpu.cpp at namespace vgpu::hostgpu. The direct path needs one simulated device with a card that started (as part C's
// write_direct); the parallel path needs no card.
namespace r30load {
namespace {
Runtime::Impl* load_impl() {
  if (g_runtimes.load(std::memory_order_relaxed) != 1 || g_all_impls.size() != 1) return nullptr;
  Runtime::Impl* im = g_all_impls.front();
  return im && im->r30load_on && !im->start_failed ? im : nullptr;
}
std::atomic<uint64_t> g_par{0}, g_par_bytes{0};
}  // namespace
// The parallel path: the copy into the simulator's memory, made by several threads, each a run of whole chunks. Only where the memory manager's own
// write would do nothing but fill chunks: no card copy of the allocation (a write there goes through the gate, on the calling thread), no result cache
// or speculation listening to writes, no host mapping (MemoryManager::write_parallel_ok says so).
bool par_write(MemoryManager* mem, uint64_t dst, const void* src, uint64_t len) {
  const Switch& s = sw();
  static const bool turbo = [] {   // (turbo mode only, as every switch of the layer: patch 0002's gate)
    const char* m = std::getenv("VGPU_ENTERPRISE_MODE");
    return m && std::strcmp(m, "turbo") == 0;
  }();
  if (!s.par || !turbo || len < s.min_bytes || !mem->write_parallel_ok(dst, len)) return false;
  const unsigned t = threads_for(len, s.threads, 4ull << 20);
  if (t <= 1) return false;
  const uint8_t* p = static_cast<const uint8_t*>(src);
  const uint64_t head = (kChunk - dst % kChunk) % kChunk;   // (pieces start on chunk boundaries: two threads never fill one chunk)
  exec::run_parallel(t, [&](unsigned i) {
    uint64_t lo = 0, hi = 0;
    if (len <= head) {
      if (i == 0) lo = 0, hi = len;
    } else {
      piece(len - head, t, i, kChunk, &lo, &hi);
      lo += head, hi += head;
      if (i == 0) lo = 0;
    }
    if (hi > lo) mem->write(dst + lo, p + lo, hi - lo);
  });
  g_par.fetch_add(1, std::memory_order_relaxed);
  g_par_bytes.fetch_add(len, std::memory_order_relaxed);
  return true;
}
bool write(void* mem, uint64_t dst, const void* src, uint64_t len) {
  const Switch& s = sw();
  if (!(s.direct || s.par) || len < s.min_bytes || !src) return false;
  MemoryManager* m = static_cast<MemoryManager*>(mem);
  if (s.direct)
    if (Runtime::Impl* im = load_impl(); im && im->r30load_direct(m, dst, src, len)) return true;
  return par_write(m, dst, src, len);
}
uint64_t par_calls() { return g_par.load(std::memory_order_relaxed); }
uint64_t par_bytes() { return g_par_bytes.load(std::memory_order_relaxed); }
}  // namespace r30load
