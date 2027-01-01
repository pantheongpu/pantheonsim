// Round 38 part S (patch 0229, docs/smallbig-r38.md; vgpu/host_gpu_r38_smallbig.hpp), VGPU_HOST_GPU_PINREAD: the program's page-locked blocks. Included at the end of
// host_gpu.cpp, inside namespace vgpu::hostgpu.
namespace r38sb {
HostBlocks& host_blocks() {
  static HostBlocks* b = new HostBlocks;   // (never destroyed: a program frees its blocks after this library's static objects have gone)
  return *b;
}
bool pinread_on() {
  static const bool on = switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_PINREAD"));
  return on;
}
void host_made(void* p, uint64_t size) {
  if (pinread_on()) host_blocks().made(reinterpret_cast<uint64_t>(p), size);
}
void host_freeing(void* p) {
  if (!pinread_on() || !host_blocks().freed(reinterpret_cast<uint64_t>(p))) return;
  for (Runtime::Impl* im : g_all_impls) im->r38sb_unpin(p);
}
}  // namespace r38sb
