// Round 36 part K5 (patch 0175, docs/prefill-r36.md): vgpu/host_gpu_r36_prefill.hpp. VGPU_HOST_GPU_PRINTQ and VGPU_HOST_GPU_FRONT are off unless "1";
// a declaration's list of numbers is left out and everything else kept; pressure() gives what the instruction-by-instruction solution gives on random
// control-flow graphs; a lazily parsed module's kernels are the same with FRONT as without it, globals' bytes included.
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "vgpu/exec/launch.hpp"
#include "vgpu/host_gpu_r36_prefill.hpp"
#include "vgpu/ptx/regalloc.hpp"
#include "vgpu/registry.hpp"
#include "vgpu/runtime/runtime.hpp"
#include "vtest.hpp"

using namespace vgpu;
namespace pf = vgpu::hostgpu::r36pf;

namespace {
const char *g_name = "", *g_v = nullptr;
const char* fake(const char* n) { return std::strcmp(n, g_name) ? nullptr : g_v; }

std::string slim(const std::string& t) {
  std::string o;
  pf::slim_declaration(t, 0, t.size(), &o);
  return o;
}

// The rule of ptx::analyze_registers, an instruction at a time.
pf::Pressure plain(size_t n, uint32_t regs, const pf::RegLists& d, const pf::RegLists& u, const std::vector<uint32_t>& width, const std::vector<uint32_t>& pred,
                   const std::vector<std::vector<size_t>>& succ) {
  std::vector<std::vector<bool>> in(n, std::vector<bool>(regs)), out = in;
  for (bool ch = true; ch;) {
    ch = false;
    for (size_t i = n; i-- > 0;) {
      std::vector<bool> o(regs);
      for (size_t s : succ[i])
        for (uint32_t r = 0; r < regs; ++r)
          if (in[s][r]) o[r] = true;
      if (o != out[i]) out[i] = o, ch = true;
      for (uint32_t x = d.at[i]; x < d.at[i + 1]; ++x) o[d.ids[x]] = false;
      for (uint32_t x = u.at[i]; x < u.at[i + 1]; ++x) o[u.ids[x]] = true;
      if (o != in[i]) in[i] = o, ch = true;
    }
  }
  pf::Pressure p;
  for (size_t i = 0; i < n; ++i) {
    for (uint32_t x = d.at[i]; x < d.at[i + 1]; ++x) out[i][d.ids[x]] = true;
    uint32_t live = 0, pr = 0;
    for (uint32_t r = 0; r < regs; ++r)
      if (out[i][r]) (pred[r] ? pr : live) += pred[r] ? 1 : width[r];
    p.live = std::max(p.live, live), p.pred = std::max(p.pred, pr);
  }
  return p;
}

const char* kModule = R"(.version 7.8
.target sm_80
.address_size 64
.global .align 1 .b8 text[6] = {104, 101, 108, 108, 111, 0};
.global .align 4 .u32 table[3] = {7,
 9,
 -1};
.global .align 8 .u64 funcs[2] = {twice, 0};
.func (.param .b32 r) twice(.param .b32 x)
{
  .reg .b32 %a;
  ld.param.b32 %a, [x];
  add.s32 %a, %a, %a;
  st.param.b32 [r], %a;
  ret;
}
.visible .entry sum(.param .u64 out)
{
  .reg .b32 %v<12>;
  .reg .b64 %p<4>;
  .reg .pred %c;
  ld.param.u64 %p0, [out];
  mov.u64 %p1, table;
  mov.u64 %p2, text;
  mov.u32 %v0, 0;
  mov.u32 %v1, 0;
L:
  ld.global.u32 %v2, [%p1];
  add.s32 %v0, %v0, %v2;
  add.s64 %p1, %p1, 4;
  add.s32 %v1, %v1, 1;
  setp.lt.s32 %c, %v1, 3;
  @%c bra L;
  ld.global.u8 %v3, [%p2+1];
  add.s32 %v0, %v0, %v3;
  {
  .param .b32 param0;
  st.param.b32 [param0], %v0;
  .param .b32 retval0;
  call.uni (retval0), twice, (param0);
  ld.param.b32 %v4, [retval0];
  }
  {
    .reg .b64 %v4;
    .reg .b32 low, %v5;
    mov.u64 %v4, 5;
    cvt.u32.u64 low, %v4;
    mov.u32 %v5, low;
    mov.u32 %v11, %v5;
  }
  st.global.u32 [%p0], %v4;
  st.global.u32 [%p0+4], %v11;
  ret;
}
)";
}  // namespace

VTEST(switches_are_off_unless_one) {
  for (const char* n : {"VGPU_HOST_GPU_PRINTQ", "VGPU_HOST_GPU_FRONT"}) {
    const auto on = [&](const char* v) { g_name = n, g_v = v; return std::strcmp(n, "VGPU_HOST_GPU_FRONT") ? pf::printq_with(fake) : pf::front_with(fake); };
    VCHECK(on(nullptr) == vgpu::hostgpu::r28_default_on(n));   // (defaults since the round 36 fold)
    VCHECK(!on("0"));
    VCHECK(!on(""));
    VCHECK(!on("10"));
    VCHECK(on("1"));
  }
}

VTEST(a_list_of_numbers_is_left_out_and_nothing_else) {
  VCHECK_EQ(slim(".global .align 1 .b8 s[3] = {1, 0x2f, -3};"), std::string(".global .align 1 .b8 s[3] ;"));
  VCHECK_EQ(slim(".const .align 4 .f32 s[2] = {0f3F800000,\n 0f00000000\n};"), std::string(".const .align 4 .f32 s[2] \n\n;"));
  for (const char* t : {".global .align 8 .u64 f[2] = {twice, 0};", ".global .align 8 .u64 f[2] = {0, generic(x)};", ".global .u32 x = 5;", ".global .u64 p = f;", ".global .u32 x;",
                        ".extern .shared .align 4 .b8 s[];", ".global .b8 s[1] /* = {1} */ = {1};", ".global .b8 s[1] = {1", ".global .b8 s[1] = {};", ".global .b8 s[2] = {1, /*x*/ 2};",
                        ".extern .func (.param .b32 r) vprintf (.param .b64 a, .param .b64 b);", ""})
    VCHECK_EQ(slim(t), std::string(t));
}

VTEST(blocks_give_the_instructions_answer) {
  std::mt19937 rng(7);
  const auto pick = [&](uint32_t n) { return static_cast<uint32_t>(rng() % n); };
  for (int round = 0; round < 300; ++round) {
    const size_t n = 1 + pick(60);
    const uint32_t regs = 1 + pick(150);
    pf::RegLists d, u;
    std::vector<uint32_t> width(regs), pred(regs);
    for (uint32_t r = 0; r < regs; ++r) width[r] = 1 + pick(2), pred[r] = pick(5) == 0;
    std::vector<std::vector<size_t>> succ(n);
    for (size_t i = 0; i < n; ++i) {
      for (uint32_t k = pick(3); k; --k) d.ids.push_back(pick(regs));
      for (uint32_t k = pick(4); k; --k) u.ids.push_back(pick(regs));
      d.end(), u.end();
      const uint32_t kind = pick(12);
      if (kind == 0) continue;   // (a return)
      if (kind <= 2) succ[i].push_back(pick(static_cast<uint32_t>(n)));
      if (kind == 3) for (uint32_t k = pick(4); k; --k) succ[i].push_back(pick(static_cast<uint32_t>(n)));
      if (kind != 1 && i + 1 < n) succ[i].push_back(i + 1);
    }
    const pf::Pressure want = plain(n, regs, d, u, width, pred, succ);
    const pf::Pressure got = pf::pressure(n, regs, d, u, width, pred, 8, [&](size_t i, size_t* buf) {
      std::copy(succ[i].begin(), succ[i].end(), buf);
      return static_cast<int>(succ[i].size());
    });
    VCHECK_EQ(got.live, want.live);
    VCHECK_EQ(got.pred, want.pred);
  }
}

VTEST(a_lazy_module_with_the_switch) {
  // (front_on is read once a process, so this whole test runs with it on; the values are what the module says, and the estimate is checked by the test above
  // and, for ggml's kernels, by scripts/r36-w5-prefill/frontbench.cpp with the switch both ways)
  setenv("VGPU_HOST_GPU_FRONT", "1", 1);
  VCHECK(pf::front_on());
  runtime::Runtime rt(load_gpu("nvidia/a10g"));
  auto& dev = rt.device(0);
  setenv("VGPU_LAZY_MODULE_BYTES", "0", 1);
  const uint64_t mod = dev.load_module(kModule);
  unsetenv("VGPU_LAZY_MODULE_BYTES");
  const ptx::EntryFn* fn = dev.get_function(mod, "sum");
  const uint64_t out = dev.memory().alloc(8);
  std::vector<uint8_t> a(8);
  std::memcpy(a.data(), &out, 8);
  dev.launch(*fn, exec::LaunchConfig{}, {a}, dev.symbols(mod));
  VCHECK_EQ(dev.memory().load_scalar(out, 4), uint64_t{2 * (7 + 9 - 1 + 101)});
  VCHECK_EQ(dev.memory().load_scalar(out + 4, 4), 5ull);   // (the block's own %v4 is another, 64-bit register)
  // The tables: every register once, its file and its number in the order the text names them.
  VCHECK_EQ(fn->reg_ids.size(), size_t{fn->num_regs});
  VCHECK_EQ(fn->num_regs, fn->num_regs32 + fn->num_regs64);
  VCHECK_EQ(fn->num_regs64, 5u);   // %p0-3 and the block's %v4
  VCHECK_EQ(fn->reg_ids.at("%v0"), 0u);
  VCHECK_EQ(fn->reg_ids.at("%v10"), 10u);
  VCHECK_EQ(fn->reg_ids.at("%p3"), 3u);
  VCHECK(fn->reg_wide.at("%p3") && !fn->reg_wide.at("%v3") && !fn->reg_wide.at("%c"));
  VCHECK_EQ(fn->reg_decls.size(), fn->reg_ids.size());
  VCHECK_EQ(dev.memory().load_scalar(dev.symbols(mod)->at("funcs"), 8), dev.symbols(mod)->at("twice"));
  const ptx::RegisterUsage r = ptx::analyze_registers(*fn);
  VCHECK(r.peak_live > 0 && r.regs_per_thread % 8 == 0);
  VCHECK_EQ(r.pred_regs, 1u);
}

VTEST_MAIN
