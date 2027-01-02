// Round 36 part P6 (patch 0179, docs/granitetext-r36.md): vgpu/host_gpu_r36_cardregs.hpp. VGPU_HOST_GPU_CARDREGS is on by default and off for anything but "1"; the driver is asked with the
// program's text cut to the kernel; a count taken from the card changes the occupancy as measured (ggml's flash_attn_ext_f16<64,64,32,2>: 176 registers
// estimated, 148 on an A10G; 128 threads, 23,040 bytes of shared memory: 2 blocks and 3); no answer leaves the estimate; without a card nothing changes.
#include <cstdlib>
#include <cstring>
#include <string>

#include "vgpu/exec/launch.hpp"
#include "vgpu/host_gpu_r36_cardregs.hpp"
#include "vgpu/host_gpu_rt.hpp"
#include "vgpu/registry.hpp"
#include "vgpu/runtime/runtime.hpp"
#include "vtest.hpp"

using namespace vgpu;
namespace cr = vgpu::hostgpu::r36cr;

namespace {
const char *g_name = "", *g_v = nullptr;
const char* fake(const char* n) { return std::strcmp(n, g_name) ? nullptr : g_v; }

const char* const kModule = R"(.version 7.0
.target sm_86
.address_size 64
.global .align 4 .b8 tab[4] = {1, 2, 3, 4};
.visible .entry one(.param .u64 p)
{
  .reg .b32 %r<3>;
  .reg .b64 %d<2>;
  ld.param.u64 %d1, [p];
  mov.u32 %r1, 7;
  st.global.u32 [%d1], %r1;
  ret;
}
.visible .entry two(.param .u64 p)
{
  .reg .b32 %r<3>;
  .reg .b64 %d<2>;
  ld.param.u64 %d1, [p];
  mov.u32 %r1, 9;
  st.global.u32 [%d1], %r1;
  ret;
}
)";
uint32_t blocks(const ptx::EntryFn& fn, const DeviceProfile& p) { return exec::kernel_resources(fn, p, 128, 23040).occupancy.blocks_per_sm; }
}  // namespace

VTEST(the_switch) {
  VCHECK(cr::on_with(fake));   // (a default)
  g_name = "VGPU_HOST_GPU_DEFAULTS", g_v = "0";
  VCHECK(!cr::on_with(fake));
  g_name = "VGPU_HOST_GPU_CARDREGS";
  for (const char* v : {"0", "", "10", "on"}) {
    g_v = v;
    VCHECK(!cr::on_with(fake));
  }
  g_v = "1";
  VCHECK(cr::on_with(fake));
}

VTEST(the_text_the_driver_compiles) {
  const std::string m = kModule;
  bool cut = false;
  const std::string t = cr::question_text(m, "two", &cut);
  VCHECK(cut);
  VCHECK(t.find(".entry two(") != std::string::npos);
  VCHECK(t.find(".entry one(") == std::string::npos);
  VCHECK(t.find(".global .align 4 .b8 tab[4]") != std::string::npos);   // (the declarations stay)
  VCHECK(t.find("mov.u32 %r1, 9;") != std::string::npos);
  VCHECK(cr::question_text(m, "three", &cut) == m);   // (no such entry, or a text the cut does not read: the whole module)
  VCHECK(!cut);
  VCHECK(cr::question_text("/* c */\n" + m, "two", &cut) == "/* c */\n" + m);
  VCHECK(!cut);
}

VTEST(whom_the_driver_can_answer_for) {
  VCHECK(cr::asks(false, 86, 86));
  VCHECK(!cr::asks(false, 89, 86));   // (another architecture allocates registers its own way)
  VCHECK(!cr::asks(false, 0, 86));    // (no card known)
  VCHECK(!cr::asks(true, 86, 86));    // (SASS: the cubin says it)
}

VTEST(a_count_from_the_card) {
  runtime::Runtime rt(load_gpu("nvidia/a10g"));
  auto& dev = rt.device(0);
  const uint64_t mod = dev.load_module(kModule);
  const ptx::EntryFn* fn = dev.get_function(mod, "one");
  const DeviceProfile& p = dev.profile();
  const uint32_t estimate = exec::kernel_resources(*fn, p, 128, 0).usage.regs_per_thread;
  VCHECK(estimate > 0);
  for (int bad : {0, -1, 256}) VCHECK(!cr::take(*fn, bad));
  VCHECK_EQ(exec::kernel_resources(*fn, p, 128, 0).usage.regs_per_thread, estimate);
  VCHECK(cr::take(*fn, 176));
  VCHECK_EQ(blocks(*fn, p), 2u);
  VCHECK(cr::take(*fn, 148));
  VCHECK_EQ(blocks(*fn, p), 3u);
  VCHECK_EQ(exec::kernel_resources(*fn, p, 128, 0).usage.regs_per_thread, 148u);
}

VTEST(without_a_card_the_estimate_stays) {
  setenv("VGPU_HOST_GPU_CARDREGS", "1", 1);
  VCHECK(cr::on());
  runtime::Runtime rt(load_gpu("nvidia/a10g"));
  auto& dev = rt.device(0);
  const uint64_t mod = dev.load_module(kModule);
  const ptx::EntryFn* fn = dev.get_function(mod, "two");
  const uint32_t before = exec::kernel_resources(*fn, dev.profile(), 128, 0).usage.regs_per_thread;
  hostgpu::Runtime::card_registers(dev.profile(), dev.ordinal(), dev.physical(), *fn);
  VCHECK_EQ(exec::kernel_resources(*fn, dev.profile(), 128, 0).usage.regs_per_thread, before);
}

VTEST_MAIN
