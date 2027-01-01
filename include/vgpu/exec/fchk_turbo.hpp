// FCHK under CPU turbo (docs/turbo-cpu.md item 5). FCHK Pd, a, b says whether a / b must take the division's slow path, the subroutine
// the cubin calls after its MUFU.RCP + FFMA sequence (about 40 instructions on the way through, 100 in the subroutine). The exact
// engine answers "always", which is correct for every input and makes every f32 division run the subroutine. Turbo answers from the
// operands' exponents: a lane skips the slow path when both operands are normal numbers well inside the exponent range and the quotient
// is too, which is where the fast sequence is correctly rounded; every other lane (zero, subnormal, infinity, NaN, a large or small
// exponent, a denominator with a significand of all ones) still takes it. A slow path not run is the one thing turbo changes here: the executed-instruction counters are lower than
// in the exact engine, and a lane's quotient is the fast sequence's. With turbo's RCP that quotient is the correctly rounded one as far as it was
// checked: every one of the 2^23 significands of the denominator that the predicate lets through, at both vector widths (tests/unit/test_turbo_sfu.cpp,
// turbo_sfu_fchk_fast_sequence_every_denominator_significand, which says what is swept and what rests on Markstein's theorem).
#pragma once

#include <cstdint>

namespace vgpu::mufu {

// True where lane (a, b) needs the slow path. ea, eb: biased exponents, both in [27, 227] (2^-100 .. 2^100) and ea - eb within [-100, 100].
// A denominator whose significand is all ones (2 - 2^-23 times a power of two) takes the slow path too: its reciprocal is the one a Newton step does
// not round correctly (the known exception of division by a refined reciprocal), and 1 / it came out one ulp low in the sweep of every significand.
inline bool fchk_slow(uint32_t a, uint32_t b) {
  const uint32_t ea = (a >> 23) & 0xffu, eb = (b >> 23) & 0xffu;
  return ea - 27u > 200u || eb - 27u > 200u || ea - eb + 100u > 200u ||   // (unsigned: a value below the range wraps above it)
         (b & 0x7fffffu) == 0x7fffffu;
}

// Bit l of the result: lane l needs the slow path.
inline uint32_t fchk_slow_mask(const uint32_t* a, const uint32_t* b) {
  uint32_t m = 0;
  for (unsigned l = 0; l < 32; ++l) m |= static_cast<uint32_t>(fchk_slow(a[l], b[l])) << l;
  return m;
}

}  // namespace vgpu::mufu
