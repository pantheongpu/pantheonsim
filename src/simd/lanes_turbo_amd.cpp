// CPU turbo for the AMD engine (include/vgpu/simd/turbo_amd.hpp, docs/turbo-amd.md): v_exp_f32, v_log_f32, v_sin_f32 and v_cos_f32 on the
// turbo table's special-function kernels (lanes_turbo_sfu.cpp), in place of 64 libm calls a wave. There is no arithmetic of its own here:
// the kernels are the ones the NVIDIA engine's MUFU uses under turbo, at the width install_sfu chose once (AVX2 or AVX-512), and what they
// do not keep of simple mode is handed to the exact kernel lane by lane.
//
// Which lanes are the exact kernel's, and why:
//   * a turbo result that is a zero, an infinity or a NaN. The kernels follow the NVIDIA unit there (a subnormal operand or result is a
//     zero, the NaN is 0x7fffffff, the sine within 2^-25 turn of a zero crossing is a zero); the AMD instructions in simple mode are libm's.
//     So the class of every result, the sign of a zero and the bits of a NaN are simple mode's.
//   * for the sine and cosine, an angle above 256 turns in magnitude: the ISA guides' range, and the range the error bound is stated for.
// Every other lane is a normal number in both modes, within kAmdUlp units of the last place of simple mode's (tools/turbo-error, amd.*;
// tests/unit/test_turbo_amd.cpp).
#include "vgpu/simd/turbo_amd.hpp"

#include <atomic>
#include <mutex>

#include "vgpu/exec/mufu_model.hpp"
#include "vgpu/simd/turbo.hpp"

namespace vgpu::simd::turbo {

void amd_f32(AmdFn fn, void (*mufu)(unsigned, uint32_t*, const uint32_t*), AmdK3 exact, uint32_t* r, const uint32_t* a, unsigned n) {
  const unsigned kind = vgpu::mufu::kTurboKind + static_cast<unsigned>(fn);
  const uint32_t trig = fn == AmdFn::Cos || fn == AmdFn::Sin ? 1u : 0u;
  for (unsigned base = 0; base < n; base += 32) {
    const uint32_t* const x = a + base;
    uint32_t* const y = r + base;
    mufu(kind, y, x);
    uint32_t redo = 0;
    for (unsigned l = 0; l < 32; ++l) {
      const uint32_t e = y[l] & 0x7F800000u;
      const uint32_t far = trig & static_cast<uint32_t>((x[l] & 0x7FFFFFFFu) > 0x43800000u);   // |x| > 256.0f (a NaN is the first test's)
      redo |= (static_cast<uint32_t>(e == 0) | static_cast<uint32_t>(e == 0x7F800000u) | far) << l;
    }
    for (; redo; redo &= redo - 1) {
      const unsigned l = static_cast<unsigned>(__builtin_ctz(redo));
      exact(y + l, x + l, x + l, x + l, 1);
    }
  }
}

namespace {

using MufuFn = void (*)(unsigned, uint32_t*, const uint32_t*);
// A tier kernel has no argument to carry its exact twin in, so each (function, exact kernel) pair gets a kernel of its own. One process has
// one build of the tier's kernels and one device architecture in the usual case. Two exact kernels a function is every pair the tier has (exp and
// log: gfx942's, and the card-measured ones gfx1030 and, since public pull request 844, gfx950 share); the third is the unit test's own exact
// kernel, which found no slot once the test decoded both kinds (round 37 part H). A fourth would simply stay exact.
constexpr unsigned kSlots = 3;
std::atomic<AmdK3> g_exact[kAmdFns][kSlots];
std::atomic<MufuFn> g_mufu{nullptr};

template <unsigned Fn, unsigned Slot>
void bound(uint32_t* r, const uint32_t* a, const uint32_t*, const uint32_t*, unsigned n) {
  amd_f32(static_cast<AmdFn>(Fn), g_mufu.load(std::memory_order_relaxed), g_exact[Fn][Slot].load(std::memory_order_relaxed), r, a, n);
}
constexpr AmdK3 kBound[kAmdFns][kSlots] = {
    {bound<0, 0>, bound<0, 1>, bound<0, 2>}, {bound<1, 0>, bound<1, 1>, bound<1, 2>}, {bound<2, 0>, bound<2, 1>, bound<2, 2>}, {bound<3, 0>, bound<3, 1>, bound<3, 2>}};

}  // namespace

AmdK3 amd_f32_kernel(AmdFn fn, AmdK3 exact) {
  // The one gate (VGPU_ENTERPRISE_MODE=turbo), and the tier's own rule for its vector kernels: none at VGPU_SIMD=base or off.
  if (!exact || !cpu_turbo_enabled() || !simd::enabled() || simd::level() == Level::Base) return nullptr;
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  if (!g_mufu.load(std::memory_order_relaxed)) {
    const Kernels& k = simd::kernels();   // the table in use: under turbo the one make_turbo built (src/simd/simd.cpp)
    // False when install_sfu put no kernel in it (a CPU without AVX2 and FMA) or VGPU_MUFU_EXACT keeps the exact functions.
    if (!vgpu::mufu::turbo()) return nullptr;
    g_mufu.store(k.mufu);
  }
  const unsigned f = static_cast<unsigned>(fn);
  for (unsigned s = 0; s < kSlots; ++s) {
    const AmdK3 have = g_exact[f][s].load(std::memory_order_relaxed);
    if (have == exact) return kBound[f][s];
    if (!have) {
      g_exact[f][s].store(exact);
      return kBound[f][s];
    }
  }
  return nullptr;
}

bool amd_is_turbo_kernel(AmdK3 k) {
  for (const auto& row : kBound)
    for (const AmdK3 b : row)
      if (k == b) return true;
  return false;
}

}  // namespace vgpu::simd::turbo
