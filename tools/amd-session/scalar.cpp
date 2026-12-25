// Scalar / vector instruction facts of gfx942/gfx950, one text line per measurement: "<tag> <input words> -> <result words>".
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
#define CK(x) do { if ((x) != hipSuccess) { fprintf(stderr, "hip error line %d\n", __LINE__); return 1; } } while (0)
// 1: v_cvt_rpi_i32_f32; 2: cvt fp8 (builtin, gfx942 FNUZ / gfx950 OCP); 3: bf8; 4: v_sqrt_f64; 5: v_dot2_f32_f16; 6: v_dot2c_f32_f16; 7: s_max_i32 / s_max_u32 / s_min_i32 / s_min_u32 with SCC
__global__ void k(int which, const uint64_t* in, uint64_t* out, int n) {
  int i = which == 7 ? blockIdx.x : blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;   // (which 7: one wave a case, its scalar instructions read lane 0's values)
  uint64_t x = in[2 * i], y = in[2 * i + 1], r = 0;
  if (which == 1) { int o; asm volatile("v_cvt_rpi_i32_f32 %0, %1" : "=v"(o) : "v"((uint32_t)x)); r = (uint32_t)o; }
  else if (which == 2) { r = (uint32_t)__builtin_amdgcn_cvt_pk_fp8_f32(__uint_as_float((uint32_t)x), __uint_as_float((uint32_t)y), 0, false) & 0xff; }
  else if (which == 3) { r = (uint32_t)__builtin_amdgcn_cvt_pk_bf8_f32(__uint_as_float((uint32_t)x), __uint_as_float((uint32_t)y), 0, false) & 0xff; }
  else if (which == 4) { double o; asm volatile("v_sqrt_f64 %0, %1" : "=v"(o) : "v"(__longlong_as_double(x))); r = __double_as_longlong(o); }
  else if (which == 5) { float o; asm volatile("v_dot2_f32_f16 %0, %1, %2, %3" : "=v"(o) : "v"((uint32_t)x), "v"((uint32_t)(x >> 32)), "v"((uint32_t)y)); r = __float_as_uint(o); }
  else if (which == 6) { float o = __uint_as_float((uint32_t)y); asm volatile("v_dot2c_f32_f16 %0, %1, %2" : "+v"(o) : "v"((uint32_t)x), "v"((uint32_t)(x >> 32))); r = __float_as_uint(o); }
  else if (which == 7) {
    uint32_t a = __builtin_amdgcn_readfirstlane((uint32_t)x), b = __builtin_amdgcn_readfirstlane((uint32_t)y), m, s;
#define SOP(NAME, PRE, SLOT) asm volatile(PRE " %2, %2\n\t" NAME " %0, %2, %3\n\ts_cselect_b32 %1, 1, 0" : "=s"(m), "=s"(s) : "s"(a), "s"(b)); out[(SLOT) * n + i] = (uint64_t)m | ((uint64_t)s << 32);
    SOP("s_max_i32", "s_cmp_eq_u32", 1) SOP("s_max_u32", "s_cmp_eq_u32", 2) SOP("s_min_i32", "s_cmp_eq_u32", 3) SOP("s_min_u32", "s_cmp_eq_u32", 4)
    SOP("s_max_i32", "s_cmp_lg_u32", 5) SOP("s_max_u32", "s_cmp_lg_u32", 6) SOP("s_min_i32", "s_cmp_lg_u32", 7) SOP("s_min_u32", "s_cmp_lg_u32", 8)
    asm volatile("s_cmp_lt_i32 %2, %3\n\ts_cselect_b32 %1, 1, 0\n\ts_mov_b32 %0, 0" : "=s"(m), "=s"(s) : "s"(a), "s"(b)); out[9 * n + i] = (uint64_t)s << 32;   // control: s_cmp_lt_i32 sets SCC
  }
  out[i] = r;
}
int main() {
  std::mt19937_64 g(12345);
  std::vector<std::vector<uint64_t>> V(8);
  auto f32 = [](float f) { uint32_t u; memcpy(&u, &f, 4); return (uint64_t)u; };
  // 1: rpi
  { uint32_t sp[] = {0x7fc00000, 0xffc00000, 0x7f800001, 0xff800001, 0x7fffffff, 0x7f800000, 0xff800000, 0, 0x80000000, 0x3f000000, 0xbf000000, 0x3fc00000, 0xbfc00000, 0x40200000, 0xc0200000, 0x4f000000, 0xcf000000, 0x4f800000, 0xcf800001, 0x4effffff, 0x00000001, 0x80000001};
    for (uint32_t u : sp) { V[1].push_back(u); V[1].push_back(0); }
    for (int i = 0; i < 2000; i++) { uint32_t u = (uint32_t)g(); V[1].push_back(u); V[1].push_back(0); } }
  // 2,3: fp8 / bf8 from f32 (two inputs per instruction: lane results byte 0 = first)
  for (int w = 2; w <= 3; w++) {
    for (float v = 0.f; v <= 1000.f; v += 1.f / 32) { V[w].push_back(f32(v)); V[w].push_back(f32(-v)); }
    for (float v = 0.f; v <= 70000.f; v += 7.f) { V[w].push_back(f32(v)); V[w].push_back(f32(-v)); }
    uint32_t sp[] = {0x7fc00000, 0xffc00000, 0x7f800000, 0xff800000, 0x7f800001, 0x7fffffff, 0x80000000, 1, 0x80000001};
    for (uint32_t u : sp) { V[w].push_back(u); V[w].push_back(0); }
    for (int i = 0; i < 6000; i++) { V[w].push_back((uint32_t)g()); V[w].push_back((uint32_t)g()); }
  }
  // 4: sqrt f64
  { uint64_t sp[] = {0, 0x8000000000000000ull, 0x7ff0000000000000ull, 0xfff0000000000000ull, 0x7ff8000000000000ull, 0xfff8000000000000ull, 0x7ff0000000000001ull, 1, 0x000fffffffffffffull, 0x3ff0000000000000ull, 0x4000000000000000ull, 0xbff0000000000000ull};
    for (uint64_t u : sp) { V[4].push_back(u); V[4].push_back(0); }
    for (int i = 0; i < 6000; i++) { uint64_t u = g(); if (i % 3 == 0) u &= ~(1ull << 63); if (i % 5 == 0) u = (u & 0x800fffffffffffffull) | ((uint64_t)(1023 - 40 + g() % 80) << 52); V[4].push_back(u); V[4].push_back(0); } }
  // 5, 6: dot2 on f16 pairs (a lo, b hi packed in x) with denormals; y = f32 addend
  for (int w = 5; w <= 6; w++) {
    uint16_t hs[] = {0, 0x8000, 1, 0x8001, 0x03ff, 0x83ff, 0x0200, 0x3c00, 0xbc00, 0x0400, 0x7bff, 0x4000, 0x0001};
    uint32_t cs[] = {0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x807fffff, 0x00800000, 0x3f800000, 0x33800000};
    for (uint16_t a0 : hs) for (uint16_t a1 : hs) for (uint16_t b0 : {(uint16_t)0x3c00, (uint16_t)0x0001, (uint16_t)0x0200, (uint16_t)0x3800}) for (uint32_t c : cs) {
      uint32_t pa = (uint32_t)a0 | ((uint32_t)a1 << 16), pb = (uint32_t)b0 | ((uint32_t)b0 << 16);
      V[w].push_back(pa | ((uint64_t)pb << 32)); V[w].push_back(c); }
  }
  // 7: scalar min/max ties
  { uint32_t vs[] = {0, 1, 5, 0x7fffffff, 0x80000000, 0xffffffff, 0xfffffffe, 42}; for (uint32_t a : vs) for (uint32_t b : vs) { V[7].push_back(a); V[7].push_back(b); } }
  uint64_t *di, *dout;
  for (int w = 1; w <= 7; w++) {
    int n = (int)(V[w].size() / 2); CK(hipMalloc(&di, V[w].size() * 8)); CK(hipMalloc(&dout, (size_t)n * 10 * 8)); CK(hipMemset(dout, 0, (size_t)n * 10 * 8));
    CK(hipMemcpy(di, V[w].data(), V[w].size() * 8, hipMemcpyHostToDevice));
    hipLaunchKernelGGL(k, dim3(w == 7 ? n : (n + 63) / 64), dim3(64), 0, 0, w, di, dout, n);
    if (hipDeviceSynchronize() != hipSuccess) { fprintf(stderr, "which %d failed\n", w); continue; }
    std::vector<uint64_t> o((size_t)n * 10); CK(hipMemcpy(o.data(), dout, o.size() * 8, hipMemcpyDeviceToHost));
    for (int i = 0; i < n; i++) {
      printf("%d %016llx %016llx %016llx", w, (unsigned long long)V[w][2 * i], (unsigned long long)V[w][2 * i + 1], (unsigned long long)o[i]);
      if (w == 7) for (int j = 1; j < 10; j++) printf(" %016llx", (unsigned long long)o[(size_t)j * n + i]);
      printf("\n"); }
  }
  return 0;
}
