// Round 37 part G (patch 0201, docs/fwspeed-r37.md): VGPU_HOST_GPU_FWSPEED: its reading, what is taken for XLA's delay kernel, which chunks a pull leaves out,
// and the card's zero scan, run by the simulator on ranges with a single non-zero byte.
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "vgpu/exec/launch.hpp"
#include "vgpu/host_gpu_r37_fwspeed.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/registry.hpp"
#include "vgpu/ptx/parser.hpp"
#include "vtest.hpp"

using namespace vgpu;
namespace fw = vgpu::hostgpu::r37fw;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
std::vector<uint8_t> bytes(uint64_t v, size_t n) {
  std::vector<uint8_t> b(n);
  std::memcpy(b.data(), &v, n);
  return b;
}
}  // namespace

VTEST(fwspeed_r37_switch) {
  g_env = {{"VGPU_HOST_GPU_DEFAULTS", "0"}};
  VCHECK(!fw::parts_with(env).any());
  g_env["VGPU_HOST_GPU_FWSPEED"] = "1";
  VCHECK(!fw::parts_with(env).any());   // (nothing without FRAMEWORKS)
  g_env = {{"VGPU_HOST_GPU_FRAMEWORKS", "1"}};
  const fw::Parts all = fw::parts_with(env);
  VCHECK(all.spin && all.stamp && all.zero && all.graph && all.first && all.adjoint && all.copy && all.fill && all.solver && all.plan);
  g_env["VGPU_HOST_GPU_FWSPEED"] = "0";
  VCHECK(!fw::parts_with(env).any());
  g_env["VGPU_HOST_GPU_FWSPEED"] = "zero,spin";
  const fw::Parts two = fw::parts_with(env);
  VCHECK(two.spin && two.zero && !two.stamp && !two.graph && !two.first && !two.adjoint && !two.copy && !two.fill && !two.solver && !two.plan);
}

VTEST(fwspeed_r37_delay_kernel) {
  const uint32_t one[3] = {1, 1, 1}, wide[3] = {2, 1, 1};
  const std::vector<std::pair<uint64_t, uint64_t>> spans = {{0x1000, 64}, {0x7f0000000000, 4096}};
  const std::vector<std::vector<uint8_t>> args = {bytes(0x7f0000000010, 8), bytes(1, 4)};
  VCHECK(fw::is_delay_kernel(fw::kDelayKernel, one, one, args, true, spans));
  // A program's own spin kernels: another name, whatever else is the same, or the name with another shape, other parameters, no loop, device memory.
  VCHECK(!fw::is_delay_kernel("_Z4spinPVii", one, one, args, true, spans));
  VCHECK(!fw::is_delay_kernel("_ZN4mine11DelayKernelEPVii", one, one, args, true, spans));
  VCHECK(!fw::is_delay_kernel(std::string(fw::kDelayKernel) + "_", one, one, args, true, spans));
  VCHECK(!fw::is_delay_kernel(fw::kDelayKernel, wide, one, args, true, spans));
  VCHECK(!fw::is_delay_kernel(fw::kDelayKernel, one, wide, args, true, spans));
  VCHECK(!fw::is_delay_kernel(fw::kDelayKernel, one, one, args, false, spans));
  VCHECK(!fw::is_delay_kernel(fw::kDelayKernel, one, one, {args[0]}, true, spans));
  VCHECK(!fw::is_delay_kernel(fw::kDelayKernel, one, one, {args[0], bytes(1, 8)}, true, spans));
  VCHECK(!fw::is_delay_kernel(fw::kDelayKernel, one, one, {bytes(0x200000001000, 8), args[1]}, true, spans));
  VCHECK(!fw::is_delay_kernel(fw::kDelayKernel, one, one, {bytes(0x7f0000000ffe, 8), args[1]}, true, spans));   // (runs over the end)
}

VTEST(fwspeed_r37_frameworks) {
  for (const char* p : {"/v/site-packages/tensorflow/libtensorflow_framework.so.2", "/v/site-packages/jaxlib/_jax.so", "/v/jax_plugins/xla_cuda12/xla_cuda_plugin.so",
                        "/v/site-packages/cupy_backends/cuda/api/runtime.cpython-312-x86_64-linux-gnu.so"})
    VCHECK(fw::is_framework(p));
  for (const char* p : {"/v/lib/libtorch_cuda.so", "/v/_jax.so", "/v/cuda/api/runtime.so", "libc.so.6", ""}) VCHECK(!fw::is_framework(p));
  VCHECK(!fw::is_framework(nullptr) && !fw::framework_loaded());
}

VTEST(fwspeed_r37_copy_runs) {
  using Runs = std::vector<std::pair<uint64_t, uint64_t>>;
  VCHECK((fw::copy_runs({0, 0, 0, 0}, {1, 1, 1, 1}) == Runs{}));
  VCHECK((fw::copy_runs({0, 1, 1, 0, 1}, {1, 1, 0, 1, 1}) == Runs{{1, 2}, {4, 1}}));
  VCHECK((fw::copy_runs({0, 0, 0}, {1, 0, 1}) == Runs{{1, 1}}));   // (zero on the card over something in the simulator: copied)
  VCHECK((fw::copy_runs({0, 0}, {}) == Runs{{0, 2}}));
}

VTEST(fwspeed_r37_zero_chunks_of_the_simulator) {
  MemoryManager mem{1 << 26};
  const uint64_t p = mem.alloc(5 * fw::kChunk);
  const uint8_t b = 1, z = 0, three = 3;
  mem.fill(p + fw::kChunk, &z, 1, fw::kChunk);
  mem.fill(p + 2 * fw::kChunk, &three, 1, fw::kChunk);
  mem.write(p + 3 * fw::kChunk + 9, &b, 1);
  mem.write(p + 4 * fw::kChunk + 9, &b, 1);
  mem.write(p + 4 * fw::kChunk + 9, &z, 1);
  const uint8_t* at[5];
  VCHECK(mem.card_chunk_ptrs(p, 0, 5, at) == 1);
  VCHECK(fw::zero_chunk(at[0]) && fw::zero_chunk(at[1]));
  VCHECK(!fw::zero_chunk(at[2]) && !fw::zero_chunk(at[3]) && !fw::zero_chunk(at[4]));   // (the last holds zeros that would have to be read)
}

VTEST(fwspeed_r37_zero_scan) {
  const DeviceProfile p = load_gpu("nvidia/a10g");
  MemoryManager mem{1 << 26};
  const uint64_t n = 6, src = mem.alloc(n * fw::kChunk), map = mem.alloc(n);
  const uint8_t b = 0x80;
  mem.write(src + fw::kChunk - 1, &b, 1);           // chunk 0: its last byte
  mem.write(src + 2 * fw::kChunk, &b, 1);           // chunk 2: its first
  mem.write(src + 4 * fw::kChunk + 33333, &b, 1);   // chunk 4: one inside; 1, 3 and 5 are zero
  const auto m = ptx::parse(fw::kZeroScanPtx);
  exec::LaunchConfig cfg;
  cfg.grid = {static_cast<uint32_t>(n), 1, 1};
  cfg.block = {256, 1, 1};
  exec::launch(m.entries.at(0), cfg, {bytes(src, 8), bytes(map, 8)}, mem, p);
  uint8_t got[6];
  mem.read(map, got, 6);
  const uint8_t want[6] = {1, 0, 1, 0, 1, 0};
  VCHECK(std::memcmp(got, want, 6) == 0);
}
VTEST_MAIN
