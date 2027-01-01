// Round 31 part C (patch 0114, docs/same35-r31.md): VGPU_HOST_GPU_LIBS_SAME_TF32 (vgpu/host_gpu_r31_sametf32.hpp) as the library switches read it:
// off unless set; on, only the reduced-precision f32 products (TF32 math mode, FAST_* compute types; cuBLASLt with a FAST_* compute type) are forced
// to the card's library, every other call keeps the defaults. No driver, no card.
#include <cstring>

#include "vgpu/host_gpu_r26_libs.hpp"
#include "vgpu/host_gpu_r31_sametf32.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
const char* g_tf = nullptr;
const char* g_same = nullptr;
const char* g_defaults = nullptr;
const char* fake(const char* n) {
  if (!std::strcmp(n, "VGPU_HOST_GPU_LIBS_SAME_TF32")) return g_tf;
  if (!std::strcmp(n, "VGPU_HOST_GPU_LIBS_SAME")) return g_same;
  if (!std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS")) return g_defaults;
  return nullptr;
}
void set(const char* tf, const char* same = nullptr, const char* defaults = nullptr) { g_tf = tf, g_same = same, g_defaults = defaults; }

constexpr int kTf32Math = 3, kTensorOpMath = 1, kDefaultMath = 0, kPedanticMath = 2, kDisallowReduced = 16;
constexpr int k32F = 68, k32FPedantic = 69, k16F = 64;

LibCall gemm(int at, int compute, int math, int64_t m = 1, int64_t n = 4, int64_t k = 2048) {
  LibCall c;
  c.kind = LibCall::kGemm;
  c.math_mode = math;
  LibGemm g;
  g.atype = g.btype = g.ctype = at;
  g.compute = compute;
  g.m = m, g.n = n, g.k = k;
  c.gemms.push_back(g);
  c.work = static_cast<double>(m) * n * k;
  return c;
}
LibCall lt(int compute) {
  LibCall c;
  c.kind = LibCall::kLt;
  c.lt.compute = compute;
  return c;
}
}  // namespace

VTEST(off_unless_set) {
  set(nullptr);
  VCHECK(!r31st::on(fake));
  LibSwitches s = lib_switches(fake);
  VCHECK(!s.same_tf32 && !s.force && s.min_work == 65536.0);
  VCHECK(!lib_forced(s, gemm(kLibF32, k32F, kTf32Math)));
  set("0");
  VCHECK(!r31st::on(fake));
  set("off");
  VCHECK(!r31st::on(fake));
}

VTEST(on_keeps_the_defaults_for_everything_else) {
  set("1");
  const LibSwitches s = lib_switches(fake);
  VCHECK(s.same_tf32 && !s.force && s.min_work == 65536.0 && s.warm);   // (the switch changes no global setting)
}

VTEST(the_reduced_precision_f32_products) {
  set("1");
  const LibSwitches s = lib_switches(fake);
  // Ollama's router logits and its small 1 x 4 x 2048 products: cublasSgemm with the handle in TF32 math.
  VCHECK(lib_forced(s, gemm(kLibF32, k32F, kTf32Math)));
  VCHECK(lib_forced(s, gemm(kLibF32, k32F, kTf32Math | kDisallowReduced, 256, 62, 2048)));
  VCHECK(lib_forced(s, gemm(kLibF32, k32F, kTensorOpMath)));   // (the old tensor-op mode: the shim rounds to f16)
  VCHECK(lib_forced(s, gemm(kLibF32, r31st::kFastTf32, kDefaultMath)));
  VCHECK(lib_forced(s, gemm(kLibF32, r31st::kFast16F, kDefaultMath)));
  VCHECK(lib_forced(s, gemm(kLibF32, r31st::kFast16BF, kDefaultMath)));
  VCHECK(lib_forced(s, lt(r31st::kFastTf32)));
}

VTEST(not_the_others) {
  set("1");
  const LibSwitches s = lib_switches(fake);
  VCHECK(!lib_forced(s, gemm(kLibF32, k32F, kDefaultMath)));            // plain f32
  VCHECK(!lib_forced(s, gemm(kLibF32, k32F, kPedanticMath)));
  VCHECK(!lib_forced(s, gemm(kLibF32, k32FPedantic, kTf32Math)));       // a pedantic compute type wins over the math mode
  VCHECK(!lib_forced(s, gemm(kLibF16, k32F, kTf32Math)));               // mini-B's f16 products, whatever the mode
  VCHECK(!lib_forced(s, gemm(kLibBf16, k32F, kDefaultMath)));
  VCHECK(!lib_forced(s, gemm(kLibF16, k16F, kDefaultMath)));
  VCHECK(!lib_forced(s, lt(k32F)));
  LibCall tr;
  tr.kind = LibCall::kTrsm;
  VCHECK(!lib_forced(s, tr));
}

VTEST(libs_same_still_means_every_call) {
  set(nullptr, "1");
  const LibSwitches s = lib_switches(fake);
  VCHECK(s.force && !s.same_tf32 && lib_forced(s, gemm(kLibF16, k32F, kDefaultMath)));
  set("1", "1");
  VCHECK(lib_forced(lib_switches(fake), gemm(kLibF16, k32F, kDefaultMath)));
}

VTEST(a_set_value_wins_over_defaults_off) {
  set("1", nullptr, "0");
  VCHECK(r31st::on(fake));
  set(nullptr, nullptr, "0");
  VCHECK(!r31st::on(fake));
}

VTEST_MAIN
