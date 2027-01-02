// CPU turbo, round 25 (docs/ergo-prefill-r25.md): exp(x) for eight doubles at a time with the bits of the host's own std::exp.
//
// Patch 0026's attention (turbo_sdpa.hpp) takes exp(score - max) in double for every kept (row, key) pair, a billion calls for one prefill
// chunk of a global Ergo layer at a context of 32768, and defines its result with std::exp. That is glibc's exp on the hosts turbo runs on
// (glibc 2.28 and later: sysdeps/ieee754/dbl-64/e_exp.c, the table-driven algorithm with 128 table entries), and on a host with FMA and
// AVX2 glibc's ifunc runs the copy compiled with -mfma (__exp_fma). Its main path, for 2^-54 <= |x| < 512, is a fixed sequence of IEEE
// double operations, read here off the disassembly of libm.so.6 of glibc 2.39 (scripts/r25/exp_fma.s):
//     kd = fma(x, N / ln 2, 0x1.8p52);  ki = bits(kd);  kd = kd - 0x1.8p52;
//     r = fma(kd, -ln2hi / N, x);  r = fma(kd, -ln2lo / N, r);
//     tail = T[2 (ki mod 128)];  sbits = T[2 (ki mod 128) + 1] + (ki << 45);
//     p23 = fma(r, C3, C2);  t = r + tail;  r2 = r * r;  p45 = fma(r, C5, C4);
//     t2 = fma(p23, r2, t);  r4 = r2 * r2;  tmp = fma(r4, p45, t2);  result = fma(scale, tmp, scale), scale = double(sbits)
// with glibc's constants and table (__exp_data, the same values: kExpTab below). Done lane by lane with the same operations in the same
// order, under the same rounding mode, a lane gives the very bits of that sequence. A lane outside the main path (|x| < 2^-54, |x| >= 512,
// infinities, NaN) is handed to std::exp itself.
//
// Whether the host's std::exp is that sequence is not assumed: enabled() compares the two on 1,417,120 arguments (every table entry with
// arguments on and between the rounding boundaries of k, random arguments over the whole main range and the range attention uses) once per
// process, and the eight-lane path is used only if every one is the same bit for bit (a libm with another algorithm, another table, or no
// FMA in its exp, e.g. glibc's SSE2 copy on a host without FMA, fails it at once). VGPU_TURBO_VEXP=0 turns it off.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

#include "vgpu/simd/turbo.hpp"

namespace vgpu::turbo_vexp {

namespace detail {

// glibc __exp_data (EXP_TABLE_BITS 7): tab[2 i] = the tail of 2^(i / 128), tab[2 i + 1] = bits(2^(i / 128)) - (i << 45).
alignas(64) inline constexpr uint64_t kExpTab[256] = {
    0x0000000000000000ull, 0x3ff0000000000000ull, 0x3c9b3b4f1a88bf6eull, 0x3feff63da9fb3335ull, 0xbc7160139cd8dc5dull, 0x3fefec9a3e778061ull,
    0xbc905e7a108766d1ull, 0x3fefe315e86e7f85ull, 0x3c8cd2523567f613ull, 0x3fefd9b0d3158574ull, 0xbc8bce8023f98efaull, 0x3fefd06b29ddf6deull,
    0x3c60f74e61e6c861ull, 0x3fefc74518759bc8ull, 0x3c90a3e45b33d399ull, 0x3fefbe3ecac6f383ull, 0x3c979aa65d837b6dull, 0x3fefb5586cf9890full,
    0x3c8eb51a92fdeffcull, 0x3fefac922b7247f7ull, 0x3c3ebe3d702f9cd1ull, 0x3fefa3ec32d3d1a2ull, 0xbc6a033489906e0bull, 0x3fef9b66affed31bull,
    0xbc9556522a2fbd0eull, 0x3fef9301d0125b51ull, 0xbc5080ef8c4eea55ull, 0x3fef8abdc06c31ccull, 0xbc91c923b9d5f416ull, 0x3fef829aaea92de0ull,
    0x3c80d3e3e95c55afull, 0x3fef7a98c8a58e51ull, 0xbc801b15eaa59348ull, 0x3fef72b83c7d517bull, 0xbc8f1ff055de323dull, 0x3fef6af9388c8deaull,
    0x3c8b898c3f1353bfull, 0x3fef635beb6fcb75ull, 0xbc96d99c7611eb26ull, 0x3fef5be084045cd4ull, 0x3c9aecf73e3a2f60ull, 0x3fef54873168b9aaull,
    0xbc8fe782cb86389dull, 0x3fef4d5022fcd91dull, 0x3c8a6f4144a6c38dull, 0x3fef463b88628cd6ull, 0x3c807a05b0e4047dull, 0x3fef3f49917ddc96ull,
    0x3c968efde3a8a894ull, 0x3fef387a6e756238ull, 0x3c875e18f274487dull, 0x3fef31ce4fb2a63full, 0x3c80472b981fe7f2ull, 0x3fef2b4565e27cddull,
    0xbc96b87b3f71085eull, 0x3fef24dfe1f56381ull, 0x3c82f7e16d09ab31ull, 0x3fef1e9df51fdee1ull, 0xbc3d219b1a6fbffaull, 0x3fef187fd0dad990ull,
    0x3c8b3782720c0ab4ull, 0x3fef1285a6e4030bull, 0x3c6e149289cecb8full, 0x3fef0cafa93e2f56ull, 0x3c834d754db0abb6ull, 0x3fef06fe0a31b715ull,
    0x3c864201e2ac744cull, 0x3fef0170fc4cd831ull, 0x3c8fdd395dd3f84aull, 0x3feefc08b26416ffull, 0xbc86a3803b8e5b04ull, 0x3feef6c55f929ff1ull,
    0xbc924aedcc4b5068ull, 0x3feef1a7373aa9cbull, 0xbc9907f81b512d8eull, 0x3feeecae6d05d866ull, 0xbc71d1e83e9436d2ull, 0x3feee7db34e59ff7ull,
    0xbc991919b3ce1b15ull, 0x3feee32dc313a8e5ull, 0x3c859f48a72a4c6dull, 0x3feedea64c123422ull, 0xbc9312607a28698aull, 0x3feeda4504ac801cull,
    0xbc58a78f4817895bull, 0x3feed60a21f72e2aull, 0xbc7c2c9b67499a1bull, 0x3feed1f5d950a897ull, 0x3c4363ed60c2ac11ull, 0x3feece086061892dull,
    0x3c9666093b0664efull, 0x3feeca41ed1d0057ull, 0x3c6ecce1daa10379ull, 0x3feec6a2b5c13cd0ull, 0x3c93ff8e3f0f1230ull, 0x3feec32af0d7d3deull,
    0x3c7690cebb7aafb0ull, 0x3feebfdad5362a27ull, 0x3c931dbdeb54e077ull, 0x3feebcb299fddd0dull, 0xbc8f94340071a38eull, 0x3feeb9b2769d2ca7ull,
    0xbc87deccdc93a349ull, 0x3feeb6daa2cf6642ull, 0xbc78dec6bd0f385full, 0x3feeb42b569d4f82ull, 0xbc861246ec7b5cf6ull, 0x3feeb1a4ca5d920full,
    0x3c93350518fdd78eull, 0x3feeaf4736b527daull, 0x3c7b98b72f8a9b05ull, 0x3feead12d497c7fdull, 0x3c9063e1e21c5409ull, 0x3feeab07dd485429ull,
    0x3c34c7855019c6eaull, 0x3feea9268a5946b7ull, 0x3c9432e62b64c035ull, 0x3feea76f15ad2148ull, 0xbc8ce44a6199769full, 0x3feea5e1b976dc09ull,
    0xbc8c33c53bef4da8ull, 0x3feea47eb03a5585ull, 0xbc845378892be9aeull, 0x3feea34634ccc320ull, 0xbc93cedd78565858ull, 0x3feea23882552225ull,
    0x3c5710aa807e1964ull, 0x3feea155d44ca973ull, 0xbc93b3efbf5e2228ull, 0x3feea09e667f3bcdull, 0xbc6a12ad8734b982ull, 0x3feea012750bdabfull,
    0xbc6367efb86da9eeull, 0x3fee9fb23c651a2full, 0xbc80dc3d54e08851ull, 0x3fee9f7df9519484ull, 0xbc781f647e5a3ecfull, 0x3fee9f75e8ec5f74ull,
    0xbc86ee4ac08b7db0ull, 0x3fee9f9a48a58174ull, 0xbc8619321e55e68aull, 0x3fee9feb564267c9ull, 0x3c909ccb5e09d4d3ull, 0x3feea0694fde5d3full,
    0xbc7b32dcb94da51dull, 0x3feea11473eb0187ull, 0x3c94ecfd5467c06bull, 0x3feea1ed0130c132ull, 0x3c65ebe1abd66c55ull, 0x3feea2f336cf4e62ull,
    0xbc88a1c52fb3cf42ull, 0x3feea427543e1a12ull, 0xbc9369b6f13b3734ull, 0x3feea589994cce13ull, 0xbc805e843a19ff1eull, 0x3feea71a4623c7adull,
    0xbc94d450d872576eull, 0x3feea8d99b4492edull, 0x3c90ad675b0e8a00ull, 0x3feeaac7d98a6699ull, 0x3c8db72fc1f0eab4ull, 0x3feeace5422aa0dbull,
    0xbc65b6609cc5e7ffull, 0x3feeaf3216b5448cull, 0x3c7bf68359f35f44ull, 0x3feeb1ae99157736ull, 0xbc93091fa71e3d83ull, 0x3feeb45b0b91ffc6ull,
    0xbc5da9b88b6c1e29ull, 0x3feeb737b0cdc5e5ull, 0xbc6c23f97c90b959ull, 0x3feeba44cbc8520full, 0xbc92434322f4f9aaull, 0x3feebd829fde4e50ull,
    0xbc85ca6cd7668e4bull, 0x3feec0f170ca07baull, 0x3c71affc2b91ce27ull, 0x3feec49182a3f090ull, 0x3c6dd235e10a73bbull, 0x3feec86319e32323ull,
    0xbc87c50422622263ull, 0x3feecc667b5de565ull, 0x3c8b1c86e3e231d5ull, 0x3feed09bec4a2d33ull, 0xbc91bbd1d3bcbb15ull, 0x3feed503b23e255dull,
    0x3c90cc319cee31d2ull, 0x3feed99e1330b358ull, 0x3c8469846e735ab3ull, 0x3feede6b5579fdbfull, 0xbc82dfcd978e9db4ull, 0x3feee36bbfd3f37aull,
    0x3c8c1a7792cb3387ull, 0x3feee89f995ad3adull, 0xbc907b8f4ad1d9faull, 0x3feeee07298db666ull, 0xbc55c3d956dcaebaull, 0x3feef3a2b84f15fbull,
    0xbc90a40e3da6f640ull, 0x3feef9728de5593aull, 0xbc68d6f438ad9334ull, 0x3feeff76f2fb5e47ull, 0xbc91eee26b588a35ull, 0x3fef05b030a1064aull,
    0x3c74ffd70a5fddcdull, 0x3fef0c1e904bc1d2ull, 0xbc91bdfbfa9298acull, 0x3fef12c25bd71e09ull, 0x3c736eae30af0cb3ull, 0x3fef199bdd85529cull,
    0x3c8ee3325c9ffd94ull, 0x3fef20ab5fffd07aull, 0x3c84e08fd10959acull, 0x3fef27f12e57d14bull, 0x3c63cdaf384e1a67ull, 0x3fef2f6d9406e7b5ull,
    0x3c676b2c6c921968ull, 0x3fef3720dcef9069ull, 0xbc808a1883ccb5d2ull, 0x3fef3f0b555dc3faull, 0xbc8fad5d3ffffa6full, 0x3fef472d4a07897cull,
    0xbc900dae3875a949ull, 0x3fef4f87080d89f2ull, 0x3c74a385a63d07a7ull, 0x3fef5818dcfba487ull, 0xbc82919e2040220full, 0x3fef60e316c98398ull,
    0x3c8e5a50d5c192acull, 0x3fef69e603db3285ull, 0x3c843a59ac016b4bull, 0x3fef7321f301b460ull, 0xbc82d52107b43e1full, 0x3fef7c97337b9b5full,
    0xbc892ab93b470dc9ull, 0x3fef864614f5a129ull, 0x3c74b604603a88d3ull, 0x3fef902ee78b3ff6ull, 0x3c83c5ec519d7271ull, 0x3fef9a51fbc74c83ull,
    0xbc8ff7128fd391f0ull, 0x3fefa4afa2a490daull, 0xbc8dae98e223747dull, 0x3fefaf482d8e67f1ull, 0x3c8ec3bc41aa2008ull, 0x3fefba1bee615a27ull,
    0x3c842b94c3a9eb32ull, 0x3fefc52b376bba97ull, 0x3c8a64a931d185eeull, 0x3fefd0765b6e4540ull, 0xbc8e37bae43be3edull, 0x3fefdbfdad9cbe14ull,
    0x3c77893b4d91cd9dull, 0x3fefe7c1819e90d8ull, 0x3c5305c14160cc89ull, 0x3feff3c22b8f71f1ull,
};
inline constexpr uint64_t kInvLn2N = 0x40671547652b82feull, kShift = 0x4338000000000000ull, kNegLn2hiN = 0xbf762e42fefa0000ull,
                          kNegLn2loN = 0xbd0cf79abc9e3b3aull, kC2 = 0x3fdffffffffffdbdull, kC3 = 0x3fc555555555543cull,
                          kC4 = 0x3fa55555cf172b91ull, kC5 = 0x3f81111167a4d017ull;

inline double as_double(uint64_t u) {
  double d;
  std::memcpy(&d, &u, 8);
  return d;
}

// The sequence above for one double (the scalar statement of it; the tests and enabled() hold the eight-lane form to it and to std::exp).
// Valid for 2^-54 <= |x| < 512 only.
inline double exp_main(double x) {
  uint64_t xb;
  std::memcpy(&xb, &x, 8);
  double kd = std::fma(x, as_double(kInvLn2N), as_double(kShift));
  uint64_t ki;
  std::memcpy(&ki, &kd, 8);
  kd = kd - as_double(kShift);
  double r = std::fma(kd, as_double(kNegLn2hiN), x);
  r = std::fma(kd, as_double(kNegLn2loN), r);
  const uint64_t idx = 2 * (ki & 127u);
  const double tail = as_double(kExpTab[idx]);
  const uint64_t sbits = kExpTab[idx + 1] + (ki << 45);
  const double p23 = std::fma(r, as_double(kC3), as_double(kC2));
  const double t = r + tail;
  const double r2 = r * r;
  const double p45 = std::fma(r, as_double(kC5), as_double(kC4));
  const double t2 = std::fma(p23, r2, t);
  const double r4 = r2 * r2;
  const double tmp = std::fma(r4, p45, t2);
  const double scale = as_double(sbits);
  return std::fma(scale, tmp, scale);
}
inline bool in_main(double x) {
  uint64_t xb;
  std::memcpy(&xb, &x, 8);
  return ((xb >> 52) & 0x7ffu) - 0x3c9u <= 0x3eu;   // (unsigned: the exponent field in [0x3c9, 0x407], 2^-54 <= |x| < 512)
}

#if defined(__x86_64__) && defined(__GNUC__)
#define VGPU_VEXP_T512 __attribute__((target("avx512f,avx512dq,fma")))
// Eight lanes of the sequence; *ok gets the lanes it is valid for (the main range).
VGPU_VEXP_T512 inline __m512d exp8(__m512d x, __mmask8* ok) {
  const __m512i xb = _mm512_castpd_si512(x);
  const __m512i top = _mm512_and_si512(_mm512_srli_epi64(xb, 52), _mm512_set1_epi64(0x7ff));
  *ok = _mm512_cmple_epu64_mask(_mm512_sub_epi64(top, _mm512_set1_epi64(0x3c9)), _mm512_set1_epi64(0x3e));
  const __m512d shift = _mm512_set1_pd(as_double(kShift));
  __m512d kd = _mm512_fmadd_pd(x, _mm512_set1_pd(as_double(kInvLn2N)), shift);
  const __m512i ki = _mm512_castpd_si512(kd);
  kd = _mm512_sub_pd(kd, shift);
  __m512d r = _mm512_fmadd_pd(kd, _mm512_set1_pd(as_double(kNegLn2hiN)), x);
  r = _mm512_fmadd_pd(kd, _mm512_set1_pd(as_double(kNegLn2loN)), r);
  const __m512i idx = _mm512_slli_epi64(_mm512_and_si512(ki, _mm512_set1_epi64(127)), 1);
  const __m512d tail = _mm512_i64gather_pd(idx, reinterpret_cast<const double*>(kExpTab), 8);
  const __m512i sb = _mm512_add_epi64(_mm512_i64gather_epi64(idx, reinterpret_cast<const long long*>(kExpTab + 1), 8), _mm512_slli_epi64(ki, 45));
  const __m512d p23 = _mm512_fmadd_pd(r, _mm512_set1_pd(as_double(kC3)), _mm512_set1_pd(as_double(kC2)));
  const __m512d t = _mm512_add_pd(r, tail);
  const __m512d r2 = _mm512_mul_pd(r, r);
  const __m512d p45 = _mm512_fmadd_pd(r, _mm512_set1_pd(as_double(kC5)), _mm512_set1_pd(as_double(kC4)));
  const __m512d t2 = _mm512_fmadd_pd(p23, r2, t);
  const __m512d r4 = _mm512_mul_pd(r2, r2);
  const __m512d tmp = _mm512_fmadd_pd(r4, p45, t2);
  const __m512d scale = _mm512_castsi512_pd(sb);
  return _mm512_fmadd_pd(scale, tmp, scale);
}

// Eight arguments from memory (for the check and the tests): returns the lanes in the main range.
VGPU_VEXP_T512 inline __mmask8 exp8_array(const double* in, double* out) {
  __mmask8 ok;
  _mm512_storeu_pd(out, exp8(_mm512_loadu_pd(in), &ok));
  return ok;
}

// out[j] = std::exp(double(x[j]) - m) for j < n.
VGPU_VEXP_T512 inline void exp_minus_avx512(const float* x, double m, int64_t n, double* out) {
  const __m512d mv = _mm512_set1_pd(m);
  int64_t j = 0;
  for (; j + 8 <= n; j += 8) {
    const __m512d d = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(x + j)), mv);
    __mmask8 ok;
    _mm512_storeu_pd(out + j, exp8(d, &ok));
    if (ok != 0xff)
      for (int l = 0; l < 8; ++l)
        if (!((ok >> l) & 1)) out[j + l] = std::exp(static_cast<double>(x[j + l]) - m);
  }
  for (; j < n; ++j) out[j] = std::exp(static_cast<double>(x[j]) - m);
}
#undef VGPU_VEXP_T512
#endif

// The arguments enabled() compares on (deterministic, 1,417,120 of them): for each of the 128 table entries, x = (k + i / 128 + s / 200) ln 2
// for 40 values of k from -400 to 380 and s from -50 to 50 (on and either side of the arguments where k changes); then 300,000 each of
// random x in [-745, 0] (what attention asks for: a score minus its row's maximum), in [-511.5, 511.5], and of magnitude 2^-61 to 2^-1.
inline void check_args(std::vector<double>* v) {
  std::mt19937_64 rng(0x5eed2025u);
  const double ln2 = 0.69314718055994530942;
  v->clear();
  for (int i = 0; i < 128; ++i)
    for (int k = -400; k <= 380; k += 20)
      for (int s = -50; s <= 50; ++s) v->push_back((double(k) + double(i) / 128.0 + double(s) / 25600.0) * ln2);
  for (int i = 0; i < 300000; ++i) {
    const double u = double(rng() >> 11) * 0x1p-53;
    v->push_back(-745.0 * u), v->push_back(1023.0 * u - 511.5), v->push_back(std::ldexp(u - 0.5, -int(rng() % 60)));
  }
}

}  // namespace detail

// out[j] = std::exp(double(x[j]) - m) for j < n, the bits of std::exp: eight lanes at a time where enabled(), else std::exp itself.
using ExpMinusFn = void (*)(const float* x, double m, int64_t n, double* out);
inline void exp_minus_scalar(const float* x, double m, int64_t n, double* out) {
  for (int64_t j = 0; j < n; ++j) out[j] = std::exp(static_cast<double>(x[j]) - m);
}

// Whether the eight-lane path is the host's std::exp (checked once per process; see the top of the file). False without AVX-512F/DQ and FMA.
inline bool enabled(const vgpu::simd::turbo::Caps& caps) {
#if defined(__x86_64__) && defined(__GNUC__)
  if (!(caps.avx512f && caps.avx512dq && caps.fma)) return false;
  static const bool same = [] {
    if (const char* v = std::getenv("VGPU_TURBO_VEXP"); v && v[0] == '0') return false;
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512dq") || !__builtin_cpu_supports("fma")) return false;
    std::vector<double> args;
    detail::check_args(&args);
    while (args.size() % 8) args.push_back(-1.0);
    for (size_t i = 0; i < args.size(); i += 8) {
      double got[8];
      const __mmask8 ok = detail::exp8_array(args.data() + i, got);
      for (int l = 0; l < 8; ++l) {
        const double x = args[i + size_t(l)], want = std::exp(x);
        if (!detail::in_main(x)) continue;   // (such a lane is never taken from the eight-lane path)
        const double s = detail::exp_main(x);
        if (!((ok >> l) & 1) || std::memcmp(&got[l], &want, 8) != 0 || std::memcmp(&s, &want, 8) != 0) return false;
      }
    }
    return true;
  }();
  return same;
#else
  (void)caps;
  return false;
#endif
}

inline ExpMinusFn pick(const vgpu::simd::turbo::Caps& caps) {
#if defined(__x86_64__) && defined(__GNUC__)
  if (enabled(caps)) return &detail::exp_minus_avx512;
#endif
  return &exp_minus_scalar;
}

}  // namespace vgpu::turbo_vexp
