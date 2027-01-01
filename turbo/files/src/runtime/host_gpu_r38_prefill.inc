// ---- round 38 part C (patch 0219, docs/prefill-r38.md): the runtime's calls of vgpu/host_gpu_r38_prefill.hpp ----
// Included once by host_gpu.cpp at namespace vgpu::hostgpu, after the card graphs (r26g::graph_impl: one simulated device, turbo, a card that started).
namespace r38pf {
bool segments_on() {
  Runtime::Impl* im = r26g::graph_impl();
  return im && im->r38pf_seg_on;
}
void replayed(size_t card, size_t by_node) {
  if (Runtime::Impl* im = r26g::graph_impl()) ++im->r38pf_replays, im->r38pf_card += card, im->r38pf_nodes += by_node;
}
void exec_gone(const void* exec, size_t segments) {
  Runtime::Impl* im = r26g::graph_impl();
  if (!im) return;
  std::lock_guard<GateLock> g(im->mu);
  if (im->r38pf_orphans.keys.size() > 4 * kMaxPlans) im->r38pf_orphans.keys.clear();   // (names whose card graph went as the least used)
  for (size_t i = 0; i < segments; ++i)
    if (const void* k = segment_key(exec, i); im->r26_plans.by_exec.count(k)) im->r38pf_orphans.add(k);
}
void registered(void* p, size_t n, bool read_only) {
  Runtime::Impl* im = r26g::graph_impl();
  if (!im || !im->start_ready || !im->r38pf_reg_on || read_only) return;
  im->r38pf_ranges.add(reinterpret_cast<uintptr_t>(p), n);
  if (!register_wanted(true, n, read_only)) return;
  const auto t0 = std::chrono::steady_clock::now();
  if (!make_pages(p, n)) return;
  ++im->r38pf_regs;
  im->r38pf_reg_bytes += n;
  im->r38pf_reg_ns += static_cast<uint64_t>(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count());
}
void unregistered(void* p) {
  if (Runtime::Impl* im = r26g::graph_impl()) im->r38pf_ranges.drop(reinterpret_cast<uintptr_t>(p));
}
}  // namespace r38pf
