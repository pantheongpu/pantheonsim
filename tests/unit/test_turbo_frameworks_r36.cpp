// Round 36 part C7 (patch 0192, docs/frameworks-r36.md): VGPU_HOST_GPU_FRAMEWORKS. Run unset and with =1 (CMakeLists.txt): the predicate form of cp.async and
// the sizes that are no power of two give what an A10G gives with the switch, the range lookup under the pointer queries, and the switch's reading.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "vgpu/exec/launch.hpp"
#include "vgpu/host_gpu_r36_frameworks.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/registry.hpp"
#include "vgpu/ptx/parser.hpp"
#include "vtest.hpp"

using namespace vgpu;
namespace r36fw = vgpu::hostgpu::r36fw;

namespace {
std::vector<uint8_t> arg_u64(uint64_t v) {
  std::vector<uint8_t> b(8);
  std::memcpy(b.data(), &v, 8);
  return b;
}
// Eight threads copy 16 bytes each with `last` as the fourth operand: %p1 = the thread's id is odd, %r6 = the id. The shared bytes start as 0xAA.
std::vector<uint8_t> copied(const std::string& last) {
  const std::string ptx = R"(.version 8.0
.target sm_86
.address_size 64
.visible .entry k(.param .u64 src, .param .u64 dst)
{
  .shared .align 16 .b8 sh[128];
  .reg .pred %p<3>;
  .reg .b32 %r<20>;
  .reg .b64 %rd<8>;
  ld.param.u64 %rd1, [src];
  ld.param.u64 %rd2, [dst];
  cvta.to.global.u64 %rd1, %rd1;
  cvta.to.global.u64 %rd2, %rd2;
  mov.u32 %r6, %tid.x;
  shl.b32 %r2, %r6, 4;
  mov.u32 %r3, sh;
  add.u32 %r3, %r3, %r2;
  cvt.u64.u32 %rd3, %r2;
  add.u64 %rd4, %rd1, %rd3;
  add.u64 %rd5, %rd2, %rd3;
  mov.u32 %r4, 0xAAAAAAAA;
  st.shared.b32 [%r3], %r4;
  st.shared.b32 [%r3+4], %r4;
  st.shared.b32 [%r3+8], %r4;
  st.shared.b32 [%r3+12], %r4;
  and.b32 %r5, %r6, 1;
  setp.eq.u32 %p1, %r5, 1;
  cp.async.cg.shared.global [%r3+0], [%rd4+0], 0x10, )" + last + R"(;
  cp.async.commit_group;
  cp.async.wait_group 0;
  ld.shared.b32 %r10, [%r3];
  ld.shared.b32 %r11, [%r3+4];
  ld.shared.b32 %r12, [%r3+8];
  ld.shared.b32 %r13, [%r3+12];
  st.global.b32 [%rd5], %r10;
  st.global.b32 [%rd5+4], %r11;
  st.global.b32 [%rd5+8], %r12;
  st.global.b32 [%rd5+12], %r13;
  ret;
}
)";
  MemoryManager mem{1 << 26};
  const DeviceProfile prof = load_gpu("nvidia/a10g");
  const auto m = ptx::parse(ptx);
  const uint64_t src = mem.alloc(128), dst = mem.alloc(128);
  std::vector<uint8_t> b(128);
  for (int i = 0; i < 128; ++i) b[i] = static_cast<uint8_t>(i + 1);
  mem.write(src, b.data(), 128);
  exec::LaunchConfig cfg;
  cfg.block = {8, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(src), arg_u64(dst)}, mem, prof);
  mem.read(dst, b.data(), 128);
  return b;
}
}  // namespace

VTEST(cp_async_with_a_predicate_or_an_odd_size) {
  if (!r36fw::on()) return;   // (without the switch: a size read from another register, or a refused launch)
  const auto p = copied("%p1");
  const auto n = copied("%r6");
  for (int t = 0; t < 8; ++t)
    for (int i = 0; i < 16; ++i) {
      const uint8_t v = static_cast<uint8_t>(16 * t + i + 1);
      VCHECK_EQ(int(p[16 * t + i]), int(t % 2 ? 0 : v));   // true: zeros
      VCHECK_EQ(int(n[16 * t + i]), int(i < t ? v : 0));   // the first t bytes
    }
}

VTEST(chunks_are_aligned_powers_of_two_and_add_up) {
  for (uint64_t n = 1; n <= 16; ++n) {
    uint64_t off = 0;
    while (off < n) {
      const uint32_t c = r36fw::chunk_of(n - off);
      VCHECK((c & (c - 1)) == 0 && c <= 8 && off % c == 0 && off + c <= n);
      off += c;
    }
    VCHECK(off == n);
  }
}

VTEST(the_range_lookup_names_the_reservation_and_the_mapping) {
  MemoryManager mm{1ull << 30};
  const uint64_t g = 2ull << 20, va = mm.reserve(8 * g, g);
  r36fw::VmmRange r;
  VCHECK(mm.vmm_range(va, &r) && r.res_base == va && r.res_size == 8 * g && r.map_size == 0);
  const uint64_t h = mm.create_handle(2 * g), h2 = mm.create_handle(g);
  mm.map(va, 2 * g, 0, h);
  mm.map(va + 2 * g, g, 0, h2);
  mm.set_access(va, 2 * g, true, true);
  VCHECK(mm.vmm_range(va + g + 4096, &r) && r.res_base == va && r.map_base == va && r.map_size == 2 * g && r.readable);
  VCHECK(mm.vmm_range(va + 2 * g + 8, &r) && r.map_base == va + 2 * g && r.map_size == g && !r.readable);
  VCHECK(mm.vmm_range(va + 3 * g, &r) && r.map_size == 0);
  VCHECK(!mm.vmm_range(va + 8 * g, &r) && !mm.vmm_range(va - 1, &r));
}

VTEST(off_unless_set) {
  static std::map<std::string, std::string> env;
  const auto get = [](const char* n) -> const char* {
    const auto it = env.find(n);
    return it == env.end() ? nullptr : it->second.c_str();
  };
  VCHECK(!r36fw::on(get));
  for (const char* v : {"0", "off", ""}) {
    env = {{"VGPU_HOST_GPU_FRAMEWORKS", v}};
    VCHECK(!r36fw::on(get));
  }
  env = {{"VGPU_HOST_GPU_FRAMEWORKS", "1"}};
  VCHECK(r36fw::on(get));
}

VTEST(the_wheels_beside_tensorflow_and_jax) {
  const std::string row = "7f00-7f01 r--p 00000000 08:01 12 ";
  VCHECK(r36fw::wheel_dir(row + "/v/lib/libc.so.6\n" + row + "/v/site-packages/tensorflow/libtensorflow_framework.so.2\n") == "/v/site-packages/nvidia/cudnn");
  VCHECK(r36fw::wheel_dir(row + "/w/site-packages/jaxlib/_jax.so\n") == "/w/site-packages/nvidia/cudnn");
  VCHECK(r36fw::wheel_dir(row + "/v/lib/libc.so.6\n").empty());
}
VTEST_MAIN
