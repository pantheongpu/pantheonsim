// mma spike: deterministic test cases (shared by the CUDA reference program and the HIP emulation program) and the emulation of the
// Ampere tensor-core sum (pantheonsim include/vgpu/exec/tc_ampere.hpp, chunk_finite / chunk_special) in integer arithmetic.
#pragma once
#include <cstdint>
#include <cmath>
#include <cstring>
#ifdef __CUDACC__
#define XV_HD __host__ __device__
#elif defined(__HIPCC__)
#define XV_HD __host__ __device__
#else
#define XV_HD
#endif
struct Rng { uint64_t s; uint32_t next() { s = s * 6364136223846793005ull + 1442695040888963407ull; uint32_t x = (uint32_t)(s >> 33); return x ^ (x >> 11); } };
static inline float bits2f(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
static inline uint32_t f2bits(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }
static inline float f16bits_to_f32(uint32_t h) {
  uint32_t s = (h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023;
  if (e == 31) return bits2f(s | 0x7f800000u | (m << 13));
  if (e == 0) { float v = (float)m * 5.9604644775390625e-8f; return s ? -v : v; }
  return bits2f(s | ((e + 112) << 23) | (m << 13));
}
enum { F16 = 0, TF32 = 1 };
// classes: 0 narrow exponents, 1 wide, 2 cancelling pairs, 3 subnormals mixed in, 4 specials (inf/nan/zero), 5 very wide spread
static const int NCLASS = 6;
static inline void gen_operand(Rng& r, int kind, int cls, uint32_t* hbits, float* val) {
  uint32_t sign = r.next() & 1, m = r.next() & 1023;
  int emin = kind == F16 ? 1 : 1, emax = kind == F16 ? 30 : 254, bias = kind == F16 ? 15 : 127;
  int e;
  uint32_t u = r.next() % 64;
  if (cls == 0) e = bias + (int)(r.next() % 5) - 2;
  else if (cls == 1) e = kind == F16 ? bias + (int)(r.next() % 17) - 8 : bias + (int)(r.next() % 81) - 40;
  else if (cls == 5) e = kind == F16 ? 1 + (int)(r.next() % 30) : 1 + (int)(r.next() % 254);
  else e = bias + (int)(r.next() % 7) - 3;
  if (cls == 3 && u < 20) e = 0;                   // subnormal (or zero when m == 0)
  if (u == 63 || (u == 62 && cls != 4)) { e = 0; m = 0; }   // zero
  if (cls == 4 && u > 52) { e = kind == F16 ? 31 : 255; m = (u & 1) ? 0 : (m | 1); }   // inf / nan
  if (e > emax && e < (kind == F16 ? 31 : 255)) e = emax;
  if (kind == F16) { *hbits = (sign << 15) | ((uint32_t)e << 10) | m; *val = f16bits_to_f32(*hbits); }
  else { uint32_t b = (sign << 31) | ((uint32_t)e << 23) | (m << 13); *hbits = b; *val = bits2f(b); }
}
static inline float gen_acc(Rng& r, int cls) {
  uint32_t sign = r.next() & 1, m = r.next() & 0x7fffff; int e = 127 + (int)(r.next() % 41) - 20;
  uint32_t u = r.next() % 32;
  if (cls == 0) e = 127 + (int)(r.next() % 5) - 2;
  if (cls == 3 && u < 8) e = 0;
  if (cls == 5) e = 1 + (int)(r.next() % 254);
  if (u == 31) { e = 0; m = 0; }
  if (cls == 4 && u > 28) { e = 255; m = (u & 1) ? 0 : m | 1; }
  if (cls == 2) { e = 127 - 30 + (int)(r.next() % 10); }   // tiny accumulator next to the cancelling products
  return bits2f((sign << 31) | ((uint32_t)e << 23) | m);
}
// One case: A 16 x K, B K x 8, C 16 x 8 as floats (exact values) and the 16-bit/32-bit patterns of A and B
static inline void gen_case(uint64_t id, int kind, int cls, int K, float* A, float* B, float* C, uint32_t* Ab, uint32_t* Bb) {
  Rng r{0x9E3779B97F4A7C15ull ^ (id * 0xD1B54A32D192ED03ull) ^ ((uint64_t)cls << 56) ^ ((uint64_t)kind << 60)}; for (int i = 0; i < 5; i++) r.next();
  for (int i = 0; i < 16 * K; i++) gen_operand(r, kind, cls, &Ab[i], &A[i]);
  for (int i = 0; i < K * 8; i++) gen_operand(r, kind, cls, &Bb[i], &B[i]);
  if (cls == 2) {   // cancelling products: pair k, k+1 of every row/column: a_{k+1} = a_k, b_{k+1} = -b_k  (product pairs cancel exactly)
    for (int i = 0; i < 16; i++) for (int k = 0; k + 1 < K; k += 2) { A[i * K + k + 1] = A[i * K + k]; Ab[i * K + k + 1] = Ab[i * K + k]; }
    for (int j = 0; j < 8; j++) for (int k = 0; k + 1 < K; k += 2) { B[(k + 1) * 8 + j] = -B[k * 8 + j]; Bb[(k + 1) * 8 + j] = Bb[k * 8 + j] ^ (kind == F16 ? 0x8000u : 0x80000000u); }
    if (r.next() % 3 == 0) for (int i = 0; i < 16; i++) A[i * K + 1] = A[i * K + 1] * 1.0f;   // (some pairs left exact)
  }
  for (int i = 0; i < 128; i++) C[i] = gen_acc(r, cls);
}

// ---------------------------------------------------------------- the emulation (device code: integer arithmetic only)
struct Dec { int sig, lsb, ex; };
XV_HD static inline Dec dec_op(uint32_t b, int emin) {
  uint32_t e = (b >> 23) & 0xff, m = b & 0x7fffff; Dec d;
  if (e == 0) { d.sig = (int)(m >> 13); d.lsb = -136; d.ex = -126; }
  else { d.sig = 0x400 | (int)(m >> 13); d.lsb = (int)e - 137; d.ex = (int)e - 127 > emin ? (int)e - 127 : emin; }
  if (b >> 31) d.sig = -d.sig;
  return d;
}
XV_HD static inline int align_term(int sig, int s) {
  if (sig == 0) return 0;
  uint32_t mag = (uint32_t)(sig < 0 ? -sig : sig);
  uint32_t v = s >= 0 ? (mag << s) : (-s >= 32 ? 0u : mag >> (-s));
  return sig < 0 ? -(int)v : (int)v;
}
XV_HD static inline uint32_t finish_rz(uint32_t mag, int e, bool neg) {
  if (e < -149) { int drop = -149 - e; mag = drop >= 32 ? 0u : mag >> drop; e = -149; }
  if (mag == 0) return 0;
  int n = 32 - __builtin_clz(mag), un = e + n - 1; uint32_t sg = neg ? 0x80000000u : 0;
  if (un > 127) return sg | 0x7f800000u;
  if (un >= -126) return sg | ((uint32_t)(un + 127) << 23) | (((mag << (24 - n))) & 0x7fffffu);
  return sg | (mag << (e + 149));
}
XV_HD static inline uint32_t to_f32_rz(int S, int g) {
  if (S == 0) return 0;
  uint32_t mag = (uint32_t)(S < 0 ? -(int64_t)S : (int64_t)S); int n = 32 - __builtin_clz(mag), e = g;
  if (n > 24) { mag >>= (n - 24); e += n - 24; }
  return finish_rz(mag, e, S < 0);
}
// One chunk of n products (a[i*astride], b[i*bstride] as float bit patterns) plus the accumulator (f32 bits): returns the new accumulator bits
XV_HD static inline uint32_t chunk(const uint32_t* a, int as, const uint32_t* b, int bs, int n, uint32_t acc, int emin) {
  // specials: any inf/nan among accumulator and operands
  bool sp = ((acc >> 23) & 0xff) == 0xff;
  for (int t = 0; t < n; t++) sp |= (((a[t * as] >> 23) & 0xff) == 0xff) | (((b[t * bs] >> 23) & 0xff) == 0xff);
  if (sp) {
    bool nan = ((acc >> 23) & 0xff) == 0xff && (acc & 0x7fffff), pinf = acc == 0x7f800000u, ninf = acc == 0xff800000u;
    for (int t = 0; t < n; t++) {
      uint32_t x = a[t * as], y = b[t * bs];
      bool xi = ((x >> 23) & 0xff) == 0xff, yi = ((y >> 23) & 0xff) == 0xff;
      bool xn = xi && (x & 0x7fffff), yn = yi && (y & 0x7fffff);
      bool xz = (x << 1) == 0 || (((x >> 23) & 0xff) == 0 && false), yz = (y << 1) == 0;   // zeros (subnormals are nonzero finite values)
      uint32_t ex = (x >> 23) & 0xff, ey = (y >> 23) & 0xff;
      xz = ex == 0 && (x & 0x7fffff) == 0; yz = ey == 0 && (y & 0x7fffff) == 0;
      if (xn || yn || (xi && yz) || (yi && xz)) nan = true;
      else if (xi || yi) { if ((x ^ y) >> 31) ninf = true; else pinf = true; }
    }
    if (nan || (pinf && ninf)) return 0x7fffffffu;
    return pinf ? 0x7f800000u : ninf ? 0xff800000u : 0u;
  }
  int top = -2147483647 - 1, psig[16], plsb[16];
  for (int t = 0; t < n; t++) {
    Dec x = dec_op(a[t * as], emin), y = dec_op(b[t * bs], emin);
    psig[t] = x.sig * y.sig; plsb[t] = x.lsb + y.lsb;
    if (psig[t] != 0) { int T = x.ex + y.ex + 1; if (T > top) top = T; }
  }
  uint32_t ae = (acc >> 23) & 0xff, am = acc & 0x7fffff;
  int csig = ae == 0 ? (int)am : (int)(am | 0x800000u), clsb = ae == 0 ? -149 : (int)ae - 150;
  if (acc >> 31) csig = -csig;
  if (csig != 0) {
    uint32_t cm = (uint32_t)(csig < 0 ? -csig : csig);
    int lead = (32 - __builtin_clz(cm)) - 1 + clsb + 1; if (lead < -125) lead = -125;
    if (lead > top) top = lead;
  } else if (top != -2147483647 - 1) { if (top < -131) top = -131; }
  if (top == -2147483647 - 1) return 0;
  int g = top - 25;
  int S = align_term(csig, clsb - g);
  for (int t = 0; t < n; t++) S += align_term(psig[t], plsb[t] - g);
  return to_f32_rz(S, g);
}
