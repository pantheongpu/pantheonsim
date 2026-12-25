// Scalar facts of the AMD cards that a recorded run settles (tools/amd-session probes, RunPod, 2026-12-17), as plain functions the executor calls and
// tests/unit/test_cdna3_card_matrix.cpp holds to the recorded words (amd/tests/data/card/mi350x/scalar/).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace vgpu::amd::card {

// v_cvt_pk_fp8_f32 / v_cvt_pk_bf8_f32 of one float on gfx950 (OCP e4m3 / e5m2), round to nearest even, no stochastic bits. 48,011 recorded inputs each
// (every step of 1/32 up to 1000, a step of 7 up to 70,000, random words, NaNs, infinities, zeros) give the card's byte under these rules:
//  * the overflow test is on the ROUNDED value: 448 < x < 464 is 0x7e (the largest e4m3) and 57344 < x < 61440 is 0x7b, ties to even (464 gives 0x7e, 61440 gives
//    0x7c); beyond that e4m3 gives the NaN 0x7f | sign and e5m2 the infinity 0x7c | sign (with `saturate` or `ovfl`, the largest value);
//  * a NaN input is 0xff (e4m3) and 0xfe (e5m2) whatever its sign; an infinity is the sign with 0x7f (e4m3) or 0x7c (e5m2), or the largest value with `ovfl`.
inline uint32_t f32_to_ocp8(double x, bool e4m3, bool saturate, bool ovfl) {
  const int mant = e4m3 ? 3 : 2, bias = e4m3 ? 7 : 15;
  const double mx = e4m3 ? 448.0 : 57344.0;
  const uint32_t sign = std::signbit(x) ? 0x80u : 0u, largest = e4m3 ? 0x7Eu : 0x7Bu, over = e4m3 ? (sign | 0x7Fu) : (sign | 0x7Cu);
  if (std::isnan(x)) return e4m3 ? 0xFFu : 0xFEu;
  if (std::isinf(x)) return ovfl ? sign | largest : over;
  const double a = std::fabs(x);
  if (a == 0) return sign;
  const int emin = 1 - bias, e = std::max(std::ilogb(a), emin);
  const double step = std::ldexp(1.0, e - mant), n = std::nearbyint(a / step), v = n * step;
  if (v > mx) return saturate || ovfl ? sign | largest : over;
  if (v == 0) return sign;
  if (v < std::ldexp(1.0, emin)) return sign | static_cast<uint32_t>(n);   // below the least normal
  const int ve = std::ilogb(v);
  return sign | static_cast<uint32_t>(ve + bias) << mant | (static_cast<uint32_t>(std::ldexp(v, mant - ve)) - (1u << mant));
}

// v_cvt_pk_fp8_f32 / v_cvt_pk_bf8_f32 of one float on gfx942 (FNUZ e4m3 / e5m2; MI300X, RunPod 2026-12-17, 48,011 recorded inputs each, 100%): round to nearest even, and the
// overflow test is on the ROUNDED value (like gfx950's): 240 < x < 248 is the largest e4m3 (0x7f; 248 ties to 256 and overflows), 57344 < x <= 61440 the largest e5m2; beyond that
// the NaN 0x80 (with `saturate`, the largest value); a NaN and an infinity are 0x80, zero is 0x00 (no negative zero).
inline uint32_t f32_to_fnuz8(double x, bool e4m3, bool saturate) {
  const int mant = e4m3 ? 3 : 2, bias = e4m3 ? 8 : 16;
  const double mx = e4m3 ? 240.0 : 57344.0;
  const uint32_t sign = std::signbit(x) ? 0x80u : 0u, largest = sign | 0x7Fu;
  if (std::isnan(x)) return 0x80u;
  if (std::isinf(x)) return saturate ? largest : 0x80u;
  const double a = std::fabs(x);
  if (a == 0) return 0;
  const int emin = 1 - bias, e = std::max(std::ilogb(a), emin);
  const double step = std::ldexp(1.0, e - mant), n = std::nearbyint(a / step), v = n * step;
  if (v > mx) return saturate ? largest : 0x80u;
  if (v == 0) return 0;
  if (v < std::ldexp(1.0, emin)) return sign | static_cast<uint32_t>(n);   // below the least normal
  const int ve = std::ilogb(v);
  return sign | static_cast<uint32_t>(ve + bias) << mant | (static_cast<uint32_t>(std::ldexp(v, mant - ve)) - (1u << mant));
}

// v_cvt_rpi_i32_f32 on gfx942 and gfx950 (an MI300X and an MI350X, the same words): floor(x + 0.5) saturating to the 32-bit range (2,008 recorded non-NaN inputs); a NaN is the saturated value of its SIGN: 0x7fffffff for
// a positive NaN, 0x80000000 for a negative one (14 recorded NaNs on each card).
inline uint32_t cvt_rpi_i32_f32(float x, bool nan_by_sign) {
  if (std::isnan(x)) return nan_by_sign ? (std::signbit(x) ? 0x80000000u : 0x7FFFFFFFu) : 0u;
  const double r = std::floor(static_cast<double>(x) + 0.5);
  return r >= 2147483647.0 ? 0x7FFFFFFFu : r <= -2147483648.0 ? 0x80000000u : static_cast<uint32_t>(static_cast<int32_t>(r));
}

}  // namespace vgpu::amd::card
