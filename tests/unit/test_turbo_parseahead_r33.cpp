// Round 33 part B (patch 0122, docs/parseahead-r33.md): VGPU_HOST_GPU_PARSEAHEAD (vgpu/host_gpu_r33_parseahead.hpp, src/runtime/runtime.cpp).
// The switch is read through r28_env (a 0090 default since round 34 part C, docs/pickdef-r34.md: on unless "0"/"off" or VGPU_HOST_GPU_DEFAULTS=0). With it and VGPU_HOST_GPU_PARSEAHEAD_POOL=1 on, a lazily parsed module's kernels are parsed by the workers; the kernels the launching
// thread takes from them behave as its own parse: the module's globals and device functions, function addresses in the module's order, the
// register estimate and the launch's resources (kernel_resources) the same as a whole parse gives, and a kernel the simulator cannot parse still
// refused with UnsupportedPtx when it is looked up. No driver: turbo mode is stood in for by r33pa::test_turbo().
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "vgpu/error.hpp"
#include "vgpu/exec/launch.hpp"
#include "vgpu/host_gpu_r33_parseahead.hpp"
#include "vgpu/ptx/parser.hpp"
#include "vgpu/ptx/regalloc.hpp"
#include "vgpu/registry.hpp"
#include "vgpu/runtime/runtime.hpp"
#include "vtest.hpp"

using namespace vgpu;
namespace pa = vgpu::hostgpu::r33pa;

namespace {
const char* g_v = nullptr;
const char* g_defaults = nullptr;
const char* fake(const char* n) {
  if (!std::strcmp(n, "VGPU_HOST_GPU_PARSEAHEAD")) return g_v;
  if (!std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS")) return g_defaults;
  return nullptr;
}

// A module of several kernels: a global, a device function, a kernel nothing can parse, and one heavy on registers.
std::string module_text() {
  std::string t = R"(.version 8.7
.target sm_100a
.address_size 64
.global .align 4 .u32 g;
.func (.param .b32 r) twice(.param .b32 x)
{
  .reg .b32 %a;
  ld.param.b32 %a, [x];
  add.s32 %a, %a, %a;
  st.param.b32 [r], %a;
  ret;
}
.visible .entry set_g()
{
  .reg .b64 %p;
  .reg .b32 %v;
  mov.u64 %p, g;
  mov.u32 %v, 21;
  st.global.u32 [%p], %v;
  ret;
}
.visible .entry unused()
{
  .reg .b32 %r<2>;
  tcgen05.mma.cta_group::1.kind::f16.ashift [%r0], [%r1], %r0, %r0, %r0;
  ret;
}
.visible .entry read_g(.param .u64 out)
{
  .reg .b64 %p<3>;
  .reg .b32 %v<2>;
  ld.param.u64 %p0, [out];
  mov.u64 %p1, g;
  ld.global.u32 %v0, [%p1];
  {
  .param .b32 param0;
  st.param.b32 [param0], %v0;
  .param .b32 retval0;
  call.uni (retval0), twice, (param0);
  ld.param.b32 %v1, [retval0];
  }
  st.global.u32 [%p0], %v1;
  mov.u64 %p2, twice;
  st.global.u64 [%p0+8], %p2;
  ret;
}
.visible .entry heavy(.param .u64 out)
{
  .reg .b64 %p;
  .reg .b32 %v<48>;
  ld.param.u64 %p, [out];
)";
  for (int i = 0; i < 48; ++i) t += "  mov.u32 %v" + std::to_string(i) + ", " + std::to_string(i * 7 + 1) + ";\n";
  for (int i = 1; i < 48; ++i) t += "  add.s32 %v0, %v0, %v" + std::to_string(i) + ";\n";
  t += "  st.global.u32 [%p], %v0;\n  ret;\n}\n";
  return t;
}

std::vector<uint8_t> arg(uint64_t v) {
  std::vector<uint8_t> b(8);
  std::memcpy(b.data(), &v, 8);
  return b;
}
}  // namespace

VTEST(switch_read_through_r28_env) {
  g_v = nullptr, g_defaults = nullptr;
  VCHECK(pa::on(fake));   // (round 34 part C, docs/pickdef-r34.md: a 0090 default, on when not set)
  g_v = "1";
  VCHECK(pa::on(fake));
  g_v = "0";
  VCHECK(!pa::on(fake));
  g_v = "off";
  VCHECK(!pa::on(fake));
  g_v = nullptr, g_defaults = "0";
  VCHECK(!pa::on(fake));
  VCHECK_EQ(pa::env_threads("3", 16), 3u);
  VCHECK_EQ(pa::env_threads(nullptr, 16), 4u);
  VCHECK_EQ(pa::env_threads("99", 16), 16u);
  VCHECK_EQ(pa::env_threads(nullptr, 1), 1u);
  VCHECK_EQ(pa::env_budget("8"), uint64_t{8} << 20);
  VCHECK_EQ(pa::env_budget(nullptr), uint64_t{256} << 20);
}

VTEST(kernels_parsed_ahead_behave_as_the_launching_threads_own) {
  setenv("VGPU_HOST_GPU_PARSEAHEAD", "1", 1);
  setenv("VGPU_HOST_GPU_PARSEAHEAD_THREADS", "2", 1);
  setenv("VGPU_HOST_GPU_PARSEAHEAD_POOL", "1", 1);   // (the workers are asked for by name)
  VCHECK(pa::pick_on());
  pa::test_turbo() = true;
  VCHECK(pa::switch_on());
  VCHECK(pa::pool_on());
  const DeviceProfile prof = load_gpu("nvidia/b200");
  runtime::Runtime rt(prof);
  auto& dev = rt.device(0);
  const std::string text = module_text();
  setenv("VGPU_LAZY_MODULE_BYTES", "0", 1);
  const uint64_t mod = dev.load_module(text);
  unsetenv("VGPU_LAZY_MODULE_BYTES");
  pa::Pool::get().idle();   // (every kernel parsed by a worker before the first lookup)
  const uint64_t taken0 = pa::stats().taken.load();
  const uint64_t out = dev.memory().alloc(16);
  dev.launch(*dev.get_function(mod, "set_g"), exec::LaunchConfig{}, {}, dev.symbols(mod));
  dev.launch(*dev.get_function(mod, "read_g"), exec::LaunchConfig{}, {arg(out)}, dev.symbols(mod));
  VCHECK_EQ(dev.memory().load_scalar(out, 4), 42ull);   // set_g's global, doubled by twice
  VCHECK_EQ(dev.memory().load_scalar(out + 8, 8), dev.symbols(mod)->at("twice"));
  VCHECK(pa::stats().taken.load() >= taken0 + 2);
  // A kernel the simulator cannot parse: the worker's parse failed, the launching thread's says so.
  auto err = VCAPTURE(Error, dev.get_function(mod, "unused"));
  VCHECK(err.code() == Err::UnsupportedPtx);
  // The register estimate came with the kernel, and is the one the kernel's own analysis gives; the launch's resources are a whole parse's.
  const ptx::EntryFn* heavy = dev.get_function(mod, "heavy");
  VCHECK(heavy->regs_analyzed);
  const ptx::RegisterUsage u = ptx::analyze_registers(*heavy);
  VCHECK_EQ(heavy->cached_regs_per_thread, u.regs_per_thread);
  VCHECK_EQ(heavy->cached_pred_regs, u.pred_regs);
  VCHECK_EQ(heavy->cached_peak_live, u.peak_live);
  const ptx::Module whole = ptx::parse(text.substr(0, text.find(".visible .entry unused")) + text.substr(text.find(".visible .entry read_g")));
  const ptx::EntryFn* ref = whole.find_entry("heavy");
  VCHECK(ref != nullptr);
  for (uint32_t threads : {32u, 256u, 1024u}) {
    const exec::KernelResources a = exec::kernel_resources(*heavy, prof, threads, 0, true);
    const exec::KernelResources b = exec::kernel_resources(*ref, prof, threads, 0, true);
    VCHECK_EQ(a.usage.regs_per_thread, b.usage.regs_per_thread);
    VCHECK_EQ(a.usage.spilled_regs, b.usage.spilled_regs);
    VCHECK_EQ(a.usage.local_bytes, b.usage.local_bytes);
    VCHECK_EQ(a.occupancy.blocks_per_sm, b.occupancy.blocks_per_sm);
  }
  dev.launch(*heavy, exec::LaunchConfig{}, {arg(out)}, dev.symbols(mod));
  uint64_t want = 0;
  for (int i = 0; i < 48; ++i) want += static_cast<uint64_t>(i * 7 + 1);
  VCHECK_EQ(dev.memory().load_scalar(out, 4), want);
  const pa::PoolStats ps = pa::Pool::get().stats();
  VCHECK(ps.offered >= 4);
  VCHECK(ps.parsed >= 3);
  VCHECK(ps.failed >= 1);   // (unused)
}

// A lookup that comes before the workers: whatever state the kernel's job is in (queued, in hand, done), the kernel is the same.
VTEST(lookups_racing_the_workers) {
  pa::test_turbo() = true;
  const DeviceProfile prof = load_gpu("nvidia/b200");
  runtime::Runtime rt(prof);
  auto& dev = rt.device(0);
  const std::string text = module_text();
  for (int round = 0; round < 20; ++round) {
    setenv("VGPU_LAZY_MODULE_BYTES", "0", 1);
    const uint64_t mod = dev.load_module(text);
    unsetenv("VGPU_LAZY_MODULE_BYTES");
    const uint64_t out = dev.memory().alloc(16);
    dev.launch(*dev.get_function(mod, "heavy"), exec::LaunchConfig{}, {arg(out)}, dev.symbols(mod));
    dev.launch(*dev.get_function(mod, "set_g"), exec::LaunchConfig{}, {}, dev.symbols(mod));
    dev.launch(*dev.get_function(mod, "read_g"), exec::LaunchConfig{}, {arg(out)}, dev.symbols(mod));
    VCHECK_EQ(dev.memory().load_scalar(out, 4), 42ull);
    auto err = VCAPTURE(Error, dev.get_function(mod, "unused"));
    VCHECK(err.code() == Err::UnsupportedPtx);
  }
  pa::Pool::get().idle();
  VCHECK(pa::stats().self.load() + pa::stats().taken.load() > 0);
}

VTEST_MAIN
