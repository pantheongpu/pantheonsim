// Round 33 part C (patch 0123, docs/tf32warm-r33.md): VGPU_HOST_GPU_LIBS_TF32_WARM (vgpu/host_gpu_r33_tf32warm.hpp) as the library switches read it:
// off unless set; on, the reduced-precision f32 products skip the minimum work and the measured rule (lib_norule) but keep the old ways the value names
// (lib_no_old_way); SAME_TF32 / LIBS_SAME still force them; every other call keeps the defaults. No driver, no card.
#include <cstring>

#include "vgpu/host_gpu_r26_libs.hpp"
#include "vgpu/host_gpu_r33_tf32prewarm.hpp"
#include "vgpu/host_gpu_r33_tf32warm.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
const char* g_tw = nullptr;
const char* g_tf = nullptr;
const char* g_same = nullptr;
const char* g_defaults = nullptr;
const char* g_pw = nullptr;
const char* fake(const char* n) {
  if (!std::strcmp(n, "VGPU_HOST_GPU_LIBS_TF32_PREWARM")) return g_pw;
  if (!std::strcmp(n, "VGPU_HOST_GPU_LIBS_TF32_WARM")) return g_tw;
  if (!std::strcmp(n, "VGPU_HOST_GPU_LIBS_SAME_TF32")) return g_tf;
  if (!std::strcmp(n, "VGPU_HOST_GPU_LIBS_SAME")) return g_same;
  if (!std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS")) return g_defaults;
  return nullptr;
}
void set(const char* tw, const char* tf = nullptr, const char* same = nullptr, const char* defaults = nullptr) {
  g_tw = tw, g_tf = tf, g_same = same, g_defaults = defaults;
}

constexpr int kTf32Math = 3, kDefaultMath = 0;
constexpr int k32F = 68;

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
const LibCall kTf32 = gemm(kLibF32, k32F, kTf32Math);
const LibCall kF16 = gemm(kLibF16, k32F, kDefaultMath);
}  // namespace

VTEST(values) {
  VCHECK(r33tw::mode_of(nullptr) == 0 && r33tw::mode_of("") == 0 && r33tw::mode_of("0") == 0 && r33tw::mode_of("off") == 0);
  VCHECK(r33tw::mode_of("1") == (r33tw::kStart | r33tw::kShape) && r33tw::mode_of("on") == (r33tw::kStart | r33tw::kShape));
  VCHECK(r33tw::mode_of("start") == r33tw::kStart && r33tw::mode_of("shape") == r33tw::kShape);
  VCHECK(!std::strcmp(r33tw::mode_name(r33tw::kStart | r33tw::kShape), "1") && !std::strcmp(r33tw::mode_name(r33tw::kShape), "shape"));
}

VTEST(off_unless_set) {
  set(nullptr);
  const LibSwitches s = lib_switches(fake);
  VCHECK(s.tf32_warm == 0 && !s.same_tf32 && !s.force && s.min_work == 65536.0 && s.warm);
  VCHECK(!lib_norule(s, kTf32));
  VCHECK(!lib_no_old_way(s, kTf32, r33tw::kStart) && !lib_no_old_way(s, kTf32, r33tw::kShape));
}

VTEST(on_no_rule_but_both_old_ways) {
  set("1");
  const LibSwitches s = lib_switches(fake);
  VCHECK(s.tf32_warm == (r33tw::kStart | r33tw::kShape) && !s.same_tf32 && !s.force && s.min_work == 65536.0 && s.warm);
  VCHECK(!lib_forced(s, kTf32));
  VCHECK(lib_norule(s, kTf32));
  VCHECK(lib_norule(s, gemm(kLibF32, k32F, kTf32Math, 256, 62, 2048)));
  VCHECK(!lib_no_old_way(s, kTf32, r33tw::kStart) && !lib_no_old_way(s, kTf32, r33tw::kShape));
}

VTEST(start_and_shape) {
  set("start");
  LibSwitches s = lib_switches(fake);
  VCHECK(lib_norule(s, kTf32) && !lib_no_old_way(s, kTf32, r33tw::kStart) && lib_no_old_way(s, kTf32, r33tw::kShape));
  set("shape");
  s = lib_switches(fake);
  VCHECK(lib_norule(s, kTf32) && lib_no_old_way(s, kTf32, r33tw::kStart) && !lib_no_old_way(s, kTf32, r33tw::kShape));
}

VTEST(not_the_others) {
  for (const char* v : {"1", "start", "shape"}) {
    set(v);
    const LibSwitches s = lib_switches(fake);
    VCHECK(!lib_norule(s, kF16) && !lib_norule(s, gemm(kLibF32, k32F, kDefaultMath)));
    VCHECK(!lib_no_old_way(s, kF16, r33tw::kStart) && !lib_no_old_way(s, kF16, r33tw::kShape));
  }
}

VTEST(same_tf32_and_libs_same_still_force) {
  set("1", "1");
  LibSwitches s = lib_switches(fake);
  VCHECK(lib_forced(s, kTf32) && lib_norule(s, kTf32) && lib_no_old_way(s, kTf32, r33tw::kStart) && lib_no_old_way(s, kTf32, r33tw::kShape));
  VCHECK(!lib_norule(s, kF16));
  set("1", nullptr, "1");
  s = lib_switches(fake);
  VCHECK(lib_no_old_way(s, kF16, r33tw::kStart) && lib_norule(s, kF16));
}

VTEST(a_set_value_wins_over_defaults_off) {
  set("1", nullptr, nullptr, "0");
  VCHECK(r33tw::mode(fake) == (r33tw::kStart | r33tw::kShape));
  set(nullptr, nullptr, nullptr, "0");
  VCHECK(r33tw::mode(fake) == 0);
}

// VGPU_HOST_GPU_LIBS_TF32_PREWARM (vgpu/host_gpu_r33_tf32prewarm.hpp): the switch, which calls the record keeps, its lines and its path.
VTEST(prewarm_switch) {
  set(nullptr);
  g_pw = nullptr;
  VCHECK(!r33pw::on(fake));
  g_pw = "0";
  VCHECK(!r33pw::on(fake));
  g_pw = "1";
  VCHECK(r33pw::on(fake));
  g_defaults = "0";   // (a set value wins over DEFAULTS=0)
  VCHECK(r33pw::on(fake));
  g_pw = nullptr;
  VCHECK(!r33pw::on(fake));
  g_defaults = nullptr;
}

VTEST(prewarm_recordable) {
  VCHECK(r33pw::recordable(kTf32));
  VCHECK(!r33pw::recordable(kF16));
  VCHECK(!r33pw::recordable(gemm(kLibF32, k32F, kDefaultMath)));
  LibCall two = kTf32;
  two.gemms.push_back(two.gemms[0]);
  VCHECK(!r33pw::recordable(two));   // (a grouped call)
  LibCall ptr = kTf32;
  ptr.gemms[0].pa = {1}, ptr.gemms[0].pb = {2}, ptr.gemms[0].pc = {3};
  VCHECK(!r33pw::recordable(ptr));   // (pointer-batched)
}

VTEST(prewarm_line_round_trip) {
  r33pw::Shape s;
  s.math = kTf32Math;
  s.shape = 0xfedcba9876543210ull;
  LibGemm& g = s.g;
  g.ta = 1, g.tb = 0, g.m = 256, g.n = 62, g.k = 2048, g.lda = 2048, g.ldb = 2048, g.ldc = 256;
  g.atype = g.btype = g.ctype = kLibF32;
  g.compute = k32F;
  g.batch = 3, g.sa = 0, g.sb = 2048 * 62, g.sc = 256 * 62;
  const std::string line = r33pw::format(s);
  r33pw::Shape t;
  VCHECK(r33pw::parse(line, &t));
  VCHECK(t.math == s.math && t.shape == s.shape && t.g.ta == 1 && t.g.tb == 0 && t.g.m == 256 && t.g.n == 62 && t.g.k == 2048 && t.g.lda == 2048 &&
         t.g.ldb == 2048 && t.g.ldc == 256 && t.g.atype == kLibF32 && t.g.btype == kLibF32 && t.g.ctype == kLibF32 && t.g.compute == k32F && t.g.batch == 3 &&
         t.g.sa == 0 && t.g.sb == 2048 * 62 && t.g.sc == 256 * 62 && !t.g.pointers() && t.g.a == 0 && t.g.algo == -1);
  VCHECK(r33pw::format(t) == line);
}

VTEST(prewarm_bad_lines) {
  r33pw::Shape s;
  s.math = kTf32Math;
  s.g = kTf32.gemms[0];
  s.g.lda = 1, s.g.ldb = 2048, s.g.ldc = 1;
  const std::string good = r33pw::format(s);
  r33pw::Shape t;
  VCHECK(r33pw::parse(good, &t));
  VCHECK(!r33pw::parse("", &t));
  VCHECK(!r33pw::parse("v2" + good.substr(2), &t));        // another version
  VCHECK(!r33pw::parse(good.substr(0, good.size() - 2), &t) || r33pw::format(t) != good);   // a torn line is not this line
  VCHECK(!r33pw::parse(good + " 7", &t));                   // trailing fields
  r33pw::Shape f16 = s;
  f16.g.atype = f16.g.btype = f16.g.ctype = kLibF16;
  VCHECK(!r33pw::parse(r33pw::format(f16), &t));            // not the class
  r33pw::Shape plain = s;
  plain.math = kDefaultMath;
  VCHECK(!r33pw::parse(r33pw::format(plain), &t));          // plain f32
  r33pw::Shape neg = s;
  neg.g.m = 0;
  VCHECK(!r33pw::parse(r33pw::format(neg), &t));
  r33pw::Shape huge = s;
  huge.g.m = huge.g.n = huge.g.k = 1 << 20, huge.g.lda = huge.g.ldb = huge.g.ldc = 1 << 20;
  VCHECK(!r33pw::parse(r33pw::format(huge), &t));           // over the scratch bound
}

VTEST(prewarm_path) {
  VCHECK(r33pw::path("", 5).empty());
  VCHECK(r33pw::path("/r", 0x1234) == "/r/0000000000001234.tf32");
}

VTEST_MAIN
