// ---- round 28 part AA (patch 0083, docs/prefill120-r28.md): the shim's call for a device-to-host copy (vgpu/host_gpu_r28_prefill.hpp) ----
// Included once by host_gpu.cpp at namespace vgpu::hostgpu. One simulated device with a card that started, as the card graphs (r26g::graph_impl).
namespace r28pf {
bool read_direct(const void* mem, uint64_t src, void* dst, uint64_t len) {
  if (g_runtimes.load(std::memory_order_relaxed) != 1 || g_all_impls.size() != 1) return false;
  Runtime::Impl* im = g_all_impls.front();
  if (!im || (!im->r28pf_on && !r36lp::on() && !im->r38pf_reg_on) || im->start_failed || !im->start_ready) return false;
  return im->r28pf_read(const_cast<MemoryManager*>(static_cast<const MemoryManager*>(mem)), src, dst, len);
}
}  // namespace r28pf
