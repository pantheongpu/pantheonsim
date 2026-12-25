// A kernel that calls through a function pointer is charged for the static shared memory of the device functions whose
// address is taken in the module, and of what those reach -- not for every module-scope .shared variable.
//
// The report (pantheonsim #791): a program built with -rdc=true has each kernel's static __shared__ hoisted to module scope
// (and so each device function's), and a kernel that called an nvstd::function (an indirect call) was charged for all of
// it. Five never-launched kernels declaring 48000 bytes each made a kernel with no shared memory of its own fail to launch
// on an H100 ("cannot place a single block on a multiprocessor ... limited by shared memory"), where a real GPU runs it.
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "vgpu/error.hpp"
#include "vgpu/exec/launch.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/ptx/parser.hpp"
#include "vgpu/registry.hpp"
#include "vgpu/runtime/runtime.hpp"
#include "vtest.hpp"

using namespace vgpu;
using vgpu::exec::LaunchConfig;

namespace {

const char* kHeader = ".version 8.0\n.target sm_80\n.address_size 64\n";

std::vector<uint8_t> arg_u64(uint64_t v) {
  std::vector<uint8_t> b(8);
  std::memcpy(b.data(), &v, 8);
  return b;
}

// NK kernels, each with a 48000-byte module-scope .shared array of its own (what -rdc=true makes of the issue's
// smem_tmpl<I>): never launched, but 5 of them are 240000 bytes, more than the 232448 one H100 block may hold.
std::string big_kernels(int nk) {
  std::string s;
  for (int i = 1; i <= nk; ++i) {
    const std::string n = std::to_string(i);
    s += ".shared .align 4 .b8 smem" + n + "[48000];\n";
    s += ".visible .entry big" + n + "(.param .u64 p)\n{\n .reg .b32 %r<3>;\n mov.u32 %r1, %tid.x;\n"
         " st.shared.u32 [smem" + n + "], %r1;\n bar.sync 0;\n ld.shared.u32 %r2, [smem" + n + "];\n ret;\n}\n";
  }
  return s;
}

// A device function reached through a pointer: it adds 7 and keeps a word of shared memory (`extra`) of its own.
const char* kTarget = R"(
.shared .align 4 .b8 target_smem[1024];
.func (.param .b32 r) target(.param .b32 a)
{
  .reg .b32 %r<8>;
  ld.param.b32 %r1, [a];
  mov.u32 %r4, target_smem;
  shl.b32 %r5, %r1, 2;
  add.u32 %r4, %r4, %r5;
  st.shared.u32 [%r4], %r1;
  ld.shared.u32 %r2, [%r4];
  add.u32 %r3, %r2, 7;
  st.param.b32 [r], %r3;
  ret;
}
)";

// A device function nothing calls and nothing takes the address of; it names a variable only it uses.
const char* kHidden = R"(
.shared .align 4 .b8 hidden_smem[2048];
.func (.param .b32 r) hidden(.param .b32 a)
{
  .reg .b32 %r<3>;
  ld.param.b32 %r1, [a];
  st.shared.u32 [hidden_smem], %r1;
  ld.shared.u32 %r2, [hidden_smem];
  st.param.b32 [r], %r2;
  ret;
}
)";

// The kernel of the issue: takes a function's address with mov and calls it through the register (nvstd::function).
const char* kIndirectKernel = R"(
.visible .entry via_mov(.param .u64 p)
{
  .reg .b32 %r<6>;
  .reg .b64 %rd<6>;
  ld.param.u64 %rd1, [p];
  cvta.to.global.u64 %rd2, %rd1;
  mov.u32 %r1, %tid.x;
  mov.u64 %rd3, target;
  {
  .param .b32 a0;
  st.param.b32 [a0], %r1;
  .param .b32 r0;
  proto: .callprototype (.param .b32 _) _ (.param .b32 _);
  call (r0), %rd3, (a0), proto;
  ld.param.b32 %r2, [r0];
  }
  mul.wide.u32 %rd4, %r1, 4;
  add.u64 %rd5, %rd2, %rd4;
  st.global.u32 [%rd5], %r2;
  ret;
}
)";

// The same, with the address read out of a global table the module initialises.
const char* kTableKernel = R"(
.global .align 8 .u64 table[1] = {target};
.visible .entry via_table(.param .u64 p)
{
  .reg .b32 %r<6>;
  .reg .b64 %rd<8>;
  ld.param.u64 %rd1, [p];
  cvta.to.global.u64 %rd2, %rd1;
  mov.u32 %r1, %tid.x;
  mov.u64 %rd3, table;
  ld.global.u64 %rd6, [%rd3];
  {
  .param .b32 a0;
  st.param.b32 [a0], %r1;
  .param .b32 r0;
  proto: .callprototype (.param .b32 _) _ (.param .b32 _);
  call (r0), %rd6, (a0), proto;
  ld.param.b32 %r2, [r0];
  }
  mul.wide.u32 %rd4, %r1, 4;
  add.u64 %rd5, %rd2, %rd4;
  st.global.u32 [%rd5], %r2;
  ret;
}
)";

// A kernel that calls `target` directly: charged for it, without any pointer.
const char* kDirectKernel = R"(
.visible .entry direct(.param .u64 p)
{
  .reg .b32 %r<6>;
  .reg .b64 %rd<6>;
  ld.param.u64 %rd1, [p];
  cvta.to.global.u64 %rd2, %rd1;
  mov.u32 %r1, %tid.x;
  {
  .param .b32 a0;
  st.param.b32 [a0], %r1;
  .param .b32 r0;
  call.uni (r0), target, (a0);
  ld.param.b32 %r2, [r0];
  }
  mul.wide.u32 %rd4, %r1, 4;
  add.u64 %rd5, %rd2, %rd4;
  st.global.u32 [%rd5], %r2;
  ret;
}
)";

const ptx::EntryFn& entry(const ptx::Module& m, const std::string& name) {
  for (const auto& e : m.entries)
    if (e.name == name) return e;
  throw std::runtime_error("no entry " + name);
}

std::string module_text(int nk, bool with_mov, bool with_table) {
  std::string s = std::string(kHeader) + big_kernels(nk) + kTarget + kHidden + kDirectKernel;
  if (with_mov) s += kIndirectKernel;
  if (with_table) s += kTableKernel;
  return s;
}

}  // namespace

// The reported shape: a kernel with an indirect call owns only what the functions behind a pointer need.
VTEST(indirect_call_is_not_charged_for_other_kernels_shared) {
  const ptx::Module m = ptx::parse(module_text(6, true, false));
  // via_mov can land on `target` (its address is taken); `hidden` is unreachable and the big kernels' arrays are
  // other kernels' own.
  VCHECK_EQ(entry(m, "via_mov").static_shared_size, uint32_t{1024});
  for (int i = 1; i <= 6; ++i) VCHECK_EQ(entry(m, "big" + std::to_string(i)).static_shared_size, uint32_t{48000});
}

// A function whose address is held in a global's initialiser is reachable through a pointer too.
VTEST(function_in_a_global_table_is_charged_to_an_indirect_caller) {
  const ptx::Module m = ptx::parse(module_text(6, false, true));
  VCHECK_EQ(entry(m, "via_table").static_shared_size, uint32_t{1024});
}

// Only a direct call: a kernel that never calls through a pointer is charged for what it calls, as before.
VTEST(direct_call_keeps_charging_the_callee) {
  const ptx::Module m = ptx::parse(module_text(6, true, false));
  VCHECK_EQ(entry(m, "direct").static_shared_size, uint32_t{1024});
}

// A function whose address nothing takes is not reachable through a pointer. Without the mov kernel `target` is
// called directly only, so an indirect kernel with no taken function is charged nothing.
VTEST(indirect_call_with_no_taken_function_reaches_nothing) {
  std::string s = std::string(kHeader) + big_kernels(6) + kTarget + kHidden;
  s += R"(
.visible .entry via_reg(.param .u64 p)
{
  .reg .b32 %r<4>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd1, [p];
  ld.global.u64 %rd2, [%rd1];
  {
  .param .b32 a0;
  mov.u32 %r1, %tid.x;
  st.param.b32 [a0], %r1;
  .param .b32 r0;
  proto: .callprototype (.param .b32 _) _ (.param .b32 _);
  call (r0), %rd2, (a0), proto;
  ld.param.b32 %r2, [r0];
  }
  ret;
}
)";
  const ptx::Module m = ptx::parse(s);
  VCHECK_EQ(entry(m, "via_reg").static_shared_size, uint32_t{0});
}

// The program of the issue, through the runtime: five kernels' worth of static shared memory in the module, a kernel
// of its own with none that calls through a pointer, launched on an H100. It used to fail with launch-resources.
VTEST(h100_launch_of_an_indirect_caller_beside_240000_bytes_of_other_kernels_shared) {
  const std::string src = module_text(5, true, false);
  runtime::Runtime rt(load_gpu("nvidia/h100"));
  auto& dev = rt.device(0);
  const uint64_t mod = dev.load_module(src);
  const ptx::EntryFn* fn = dev.get_function(mod, "via_mov");
  const uint64_t out = dev.memory().alloc(64 * 4);
  LaunchConfig cfg;
  cfg.block = {64, 1, 1};
  dev.launch(*fn, cfg, {arg_u64(out)}, dev.symbols(mod));
  for (uint32_t t = 0; t < 64; ++t) VCHECK_EQ(dev.memory().load_scalar(out + 4 * t, 4), uint64_t{t + 7});
}

VTEST_MAIN
