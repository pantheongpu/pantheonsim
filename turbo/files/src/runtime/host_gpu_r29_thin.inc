// ---- round 29 part C (patch 0093, docs/thin-r29.md): the shim's calls for a copy into or inside memory the card holds (vgpu/host_gpu_r29_thin.hpp) ----
// Included once by host_gpu.cpp at namespace vgpu::hostgpu. One simulated device with a card that started, as part AA's read_direct.
namespace r29thin {
namespace {
Runtime::Impl* thin_impl() {
  if (g_runtimes.load(std::memory_order_relaxed) != 1 || g_all_impls.size() != 1) return nullptr;
  Runtime::Impl* im = g_all_impls.front();
  return im && im->r29thin_on && !im->start_failed && im->start_ready ? im : nullptr;
}
}  // namespace
bool write_direct(const void* mem, uint64_t dst, const void* src, uint64_t len) {
  if (!env_on()) return false;
  Runtime::Impl* im = thin_impl();
  return im && im->r29thin_write(const_cast<MemoryManager*>(static_cast<const MemoryManager*>(mem)), dst, src, len);
}
bool copy_direct(const void* mem, uint64_t dst, uint64_t src, uint64_t len) {
  if (!env_on()) return false;
  Runtime::Impl* im = thin_impl();
  return im && im->r29thin_copy(const_cast<MemoryManager*>(static_cast<const MemoryManager*>(mem)), dst, src, len);
}
}  // namespace r29thin
