// The payload and sign of a NaN that comes out of an operation with two or three NaN operands is the operand order's: the
// hardware (and x86's SSE, and libm's fma) hand on the first NaN of their operand order, quieted. C++ leaves the order of the
// operands of + , * and fma() to the compiler, and GCC swaps them as it likes, differently at -O0, -O1 and -O3 and in two copies
// of one loop, so the NaN a plain `x + y` leaves was the compiler's choice, and the recorded digests of
// amd/tests/unit/test_gcn_same_bits.cpp held one compiler's. These give the result of the plain operation unless it is a NaN with a
// NaN operand, and then the first NaN operand in the order the template names, quieted: the same bits in every build.
//
//   Order for two operands: 0 = x then y, 1 = y then x. The order each call site uses is the one that reproduces the recorded digests
//   (found by trying them, as for the matrix instructions in mfma_math.hpp), so it is not the same at every site.
//   Order for three operands (fma): the permutation of (a, b, c): 0 abc, 1 acb, 2 bac, 3 bca, 4 cab, 5 cba.
#pragma once
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace vgpu::amd {

template <typename T>
inline T nan_quieted(T x) {
  if constexpr (sizeof(T) == 4) return std::bit_cast<T>(std::bit_cast<uint32_t>(x) | 0x400000u);
  else return std::bit_cast<T>(std::bit_cast<uint64_t>(x) | (1ull << 51));
}

// The NaN an operation makes of operands that are not NaNs (infinity minus infinity, zero times infinity), given its result: x86
// makes the one with the sign bit set, which is what the engine's results hold; other hosts (AArch64) make the positive one.
template <typename T>
inline T nan_made(T r) {
#if defined(__x86_64__)
  return r;
#else
  (void)r;
  if constexpr (sizeof(T) == 4) return std::bit_cast<T>(0xFFC00000u);
  else return std::bit_cast<T>(uint64_t{0xFFF8000000000000ull});
#endif
}

// a * b + c where the denormal mode flushes, given the host's r. x86 decides that a result is tiny after rounding it, AArch64 (FPCR.FZ)
// before: one that rounds up to the smallest normal number is that number on x86, and a zero on AArch64. So a zero that came out under
// FZ is worked out again without it (the denormal operands read as zeros, as FZ reads them), scaled up so that it is rounded as if the
// exponent had no lower end, which is how x86 rounds it before it looks at the size, and kept if it is then a normal number.
template <bool Fused, typename T>
inline T tiny_after_rounding(T r, T a, T b, T c) {
#if defined(__aarch64__)
  if (r != 0 || a == 0 || b == 0 || std::fabs(c) > 1) return r;   // (a tiny sum needs a small c)
  uint64_t fpcr;
  __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
  const uint64_t fz = uint64_t{1} << 24;
  if (!(fpcr & fz)) return r;
  __asm__ volatile("msr fpcr, %0" ::"r"(fpcr & ~fz));
  constexpr T kMin = std::numeric_limits<T>::min();
  constexpr T kScale = T(uint64_t{1} << std::numeric_limits<T>::digits);
  const auto in = [](T v) { return std::fabs(v) < kMin ? std::copysign(T(0), v) : v; };
  if (std::fabs(a) > std::fabs(b)) std::swap(a, b);   // (a is the small one, which the scale cannot overflow)
  volatile T va = a, vb = b, vc = c;   // (volatile: the arithmetic stays between the two writes of FPCR)
  volatile T v = 0;
  if constexpr (Fused) v = std::fma(in(va) * kScale, in(vb), in(vc) * kScale);
  else v = in(va) * kScale * in(vb);
  const T scaled = v;
  const bool normal = std::fabs(scaled) >= kMin * kScale;
  const T got = normal ? scaled / kScale : r;
  __asm__ volatile("msr fpcr, %0" ::"r"(fpcr));
  return got;
#else
  (void)a, (void)b, (void)c;
  return r;
#endif
}

// The result r of a function of x (a square root, a logarithm): a NaN it made of a number, as nan_made has it.
template <typename T>
inline T nan_made_of(T r, T x) { return r != r && x == x ? nan_made(r) : r; }

template <int Order, typename T>
inline T nan_add(T x, T y) {
  const T r = x + y;
  if (r == r) return r;
  if constexpr (Order == 0) return x != x ? nan_quieted(x) : y != y ? nan_quieted(y) : nan_made(r);
  else return y != y ? nan_quieted(y) : x != x ? nan_quieted(x) : nan_made(r);
}
template <int Order, typename T>
inline T nan_mul(T x, T y) {
  const T r = x * y;
  if (r == r) return tiny_after_rounding<false>(r, x, y, T(0));
  if constexpr (Order == 0) return x != x ? nan_quieted(x) : y != y ? nan_quieted(y) : nan_made(r);
  else return y != y ? nan_quieted(y) : x != x ? nan_quieted(x) : nan_made(r);
}
template <int Order, typename T>
inline T nan_sub(T x, T y) {   // x - y; the NaN that comes out is an operand's as it is, not negated
  const T r = x - y;
  if (r == r) return r;
  if constexpr (Order == 0) return x != x ? nan_quieted(x) : y != y ? nan_quieted(y) : nan_made(r);
  else return y != y ? nan_quieted(y) : x != x ? nan_quieted(x) : nan_made(r);
}
template <int Order, typename T>
inline T nan_fma(T a, T b, T c) {
  const T r = std::fma(a, b, c);
  if (r == r) return tiny_after_rounding<true>(r, a, b, c);
  static constexpr int kPerm[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
  const T v[3] = {a, b, c};
  for (int i : kPerm[Order])
    if (v[i] != v[i]) return nan_quieted(v[i]);
  return nan_made(r);
}

// std::fma where the source leaves the operand order to the library: on x86-64 it is that call, elsewhere the same bits (the NaN is
// the second multiplicand's, the first's, then the addend's: glibc 2.39 with FMA, measured).
template <typename T>
inline T host_fma(T a, T b, T c) {
#if defined(__x86_64__)
  return std::fma(a, b, c);
#else
  return nan_fma<2>(a, b, c);
#endif
}

// A product and a sum likewise: the plain operation on x86-64, x86's NaN elsewhere.
template <typename T>
inline T host_mul(T a, T b) {
#if defined(__x86_64__)
  return a * b;
#else
  return nan_mul<0>(a, b);
#endif
}
template <typename T>
inline T host_add(T a, T b) {
#if defined(__x86_64__)
  return a + b;
#else
  return nan_add<0>(a, b);
#endif
}

// C's fmin and fmax as the libm of the CI image (glibc 2.39) gives them, which the recorded digests hold: the comparison where there
// is one (+0 with -0 gives the second operand); a signaling NaN beside a number gives that NaN, quieted; a quiet NaN beside a number
// gives the number; two NaNs give the first, quieted. GCC treats fmin and fmax as commutative and passes the operands to the library
// in whichever order it likes (differently at -O0 and -O3, and from one call to the next), so which of the two NaNs, or which zero,
// a plain std::fmax(x, y) gave was the compiler's choice. Order 1 here is the library's answer for (y, x) instead of (x, y).
template <typename T>
inline bool nan_signaling(T x) {
  if constexpr (sizeof(T) == 4) return x != x && !(std::bit_cast<uint32_t>(x) & 0x400000u);
  else return x != x && !(std::bit_cast<uint64_t>(x) & (1ull << 51));
}
template <typename T>
inline T libm_fmax(T a, T b) {
  if (a > b) return a;
  if (a < b) return b;
  if (a == b) return b;
  const bool an = a != a, bn = b != b;
  if (an && bn) return nan_quieted(a);
  if (nan_signaling(a)) return nan_quieted(a);
  if (nan_signaling(b)) return nan_quieted(b);
  return an ? b : a;
}
template <typename T>
inline T libm_fmin(T a, T b) {
  if (a < b) return a;
  if (a > b) return b;
  if (a == b) return b;
  const bool an = a != a, bn = b != b;
  if (an && bn) return nan_quieted(a);
  if (nan_signaling(a)) return nan_quieted(a);
  if (nan_signaling(b)) return nan_quieted(b);
  return an ? b : a;
}
template <int Order, typename T>
inline T nan_fmax(T x, T y) {
  if constexpr (Order & 1) return libm_fmax(y, x);
  else return libm_fmax(x, y);
}
template <int Order, typename T>
inline T nan_fmin(T x, T y) {
  if constexpr (Order & 1) return libm_fmin(y, x);
  else return libm_fmin(x, y);
}

}  // namespace vgpu::amd
