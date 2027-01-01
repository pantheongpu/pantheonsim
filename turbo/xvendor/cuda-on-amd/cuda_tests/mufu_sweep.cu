// mufu_sweep: every PTX .approx math form, swept over input bit patterns, run on the A10G (reference) and, through the shim, on the RX 6800.
//   mufu_sweep FORM LO HI HASH OUT.bin [STRIDE]  thread t = LO + i*STRIDE for i in [0,(HI-LO)/STRIDE) covers inputs t*1024 .. t*1024+1023 (the 32-bit patterns, or for the two-operand
//                                            forms a deterministic pseudo-random pair per index); writes one 32-bit FNV hash per thread
//   mufu_sweep FORM LO HI DUMP OUT.bin T...   writes the 1024 result words of each listed thread (to count mismatches / ulp on the host)
// FORM names: rcp_ftz rcp rsq_ftz rsq sqrt_ftz sqrt ex2_ftz ex2 lg2_ftz lg2 sin cos tanh div_apx_ftz div_apx div_full_ftz div_full rcp64 rsq64
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>
static __device__ __forceinline__ uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
#define U1(NAME, ASM)                                                                                                     \
  extern "C" __global__ void sw_##NAME(uint32_t* out, uint32_t lo, int dump, uint32_t stride) {                                           \
    uint32_t t = lo + (blockIdx.x * blockDim.x + threadIdx.x) * stride; uint32_t h = 2166136261u;                                   \
    for (uint32_t k = 0; k < 1024; k++) { uint32_t i = t * 1024u + k; float x = __uint_as_float(i), o;                   \
      asm(ASM : "=f"(o) : "f"(x)); uint32_t r = __float_as_uint(o);                                                      \
      if (dump) out[(size_t)(blockIdx.x * blockDim.x + threadIdx.x) * 1024 + k] = r; else h = (h ^ r) * 16777619u; }     \
    if (!dump) out[blockIdx.x * blockDim.x + threadIdx.x] = h; }
U1(rcp_ftz, "rcp.approx.ftz.f32 %0, %1;") U1(rcp, "rcp.approx.f32 %0, %1;")
U1(rsq_ftz, "rsqrt.approx.ftz.f32 %0, %1;") U1(rsq, "rsqrt.approx.f32 %0, %1;")
U1(sqrt_ftz, "sqrt.approx.ftz.f32 %0, %1;") U1(sqrt, "sqrt.approx.f32 %0, %1;")
U1(ex2_ftz, "ex2.approx.ftz.f32 %0, %1;") U1(ex2, "ex2.approx.f32 %0, %1;")
U1(lg2_ftz, "lg2.approx.ftz.f32 %0, %1;") U1(lg2, "lg2.approx.f32 %0, %1;")
U1(sin, "sin.approx.f32 %0, %1;") U1(cos, "cos.approx.f32 %0, %1;") U1(tanh, "tanh.approx.f32 %0, %1;")
#define U2(NAME, ASM)                                                                                                     \
  extern "C" __global__ void sw_##NAME(uint32_t* out, uint32_t lo, int dump, uint32_t stride) {                                           \
    uint32_t t = lo + (blockIdx.x * blockDim.x + threadIdx.x) * stride; uint32_t h = 2166136261u;                                   \
    for (uint32_t k = 0; k < 1024; k++) { uint32_t i = t * 1024u + k; float a = __uint_as_float(mix(i)), b = __uint_as_float(mix(i ^ 0x9e3779b9u)), o; \
      asm(ASM : "=f"(o) : "f"(a), "f"(b)); uint32_t r = __float_as_uint(o);                                              \
      if (dump) out[(size_t)(blockIdx.x * blockDim.x + threadIdx.x) * 1024 + k] = r; else h = (h ^ r) * 16777619u; }     \
    if (!dump) out[blockIdx.x * blockDim.x + threadIdx.x] = h; }
U2(div_apx_ftz, "div.approx.ftz.f32 %0, %1, %2;") U2(div_apx, "div.approx.f32 %0, %1, %2;")
U2(div_full_ftz, "div.full.ftz.f32 %0, %1, %2;") U2(div_full, "div.full.f32 %0, %1, %2;")
#define D1(NAME, ASM)                                                                                                     \
  extern "C" __global__ void sw_##NAME(uint32_t* out, uint32_t lo, int dump, uint32_t stride) {                                           \
    uint32_t t = lo + (blockIdx.x * blockDim.x + threadIdx.x) * stride; uint32_t h = 2166136261u;                                   \
    for (uint32_t k = 0; k < 1024; k++) { uint32_t i = t * 1024u + k; double x = __longlong_as_double(((uint64_t)i) << 32), o; \
      asm(ASM : "=d"(o) : "d"(x)); uint64_t r = (uint64_t)__double_as_longlong(o); uint32_t hi = (uint32_t)(r >> 32), lw = (uint32_t)r;  \
      if (dump) out[(size_t)(blockIdx.x * blockDim.x + threadIdx.x) * 1024 + k] = hi | (lw ? 1u : 0u) * 0u; else { h = (h ^ hi) * 16777619u; h = (h ^ lw) * 16777619u; } } \
    if (!dump) out[blockIdx.x * blockDim.x + threadIdx.x] = h; }
D1(rcp64, "rcp.approx.ftz.f64 %0, %1;") D1(rsq64, "rsqrt.approx.ftz.f64 %0, %1;")

// ---- 16-bit forms. Operand patterns: scalar a = i & 0xffff, b = i >> 16 (ALL pairs of 16-bit patterns for the two-operand forms), c = mix(i) & 0xffff
// (fma: 2^32 samples of 2^48); packed forms take two pseudo-random 32-bit registers; one-operand f32 forms take all 2^32 float patterns.
#define HBBODY(NAME, STMT)                                                                                              \
  extern "C" __global__ void sw_##NAME(uint32_t* out, uint32_t lo, int dump, uint32_t stride) {                          \
    uint32_t t = lo + (blockIdx.x * blockDim.x + threadIdx.x) * stride; uint32_t h = 2166136261u;                         \
    for (uint32_t k = 0; k < 1024; k++) { uint32_t i = t * 1024u + k; unsigned short a = i & 0xffff, b = i >> 16, c = mix(i) & 0xffff, o;  \
      STMT; uint32_t r = o;                                                                                              \
      if (dump) out[(size_t)(blockIdx.x * blockDim.x + threadIdx.x) * 1024 + k] = r; else h = (h ^ r) * 16777619u; }     \
    if (!dump) out[blockIdx.x * blockDim.x + threadIdx.x] = h; }
#define HB1(NAME, ASM) HBBODY(NAME, asm(ASM : "=h"(o) : "h"(a)))
#define HB2(NAME, ASM) HBBODY(NAME, asm(ASM : "=h"(o) : "h"(a), "h"(b)))
#define HB3(NAME, ASM) HBBODY(NAME, asm(ASM : "=h"(o) : "h"(a), "h"(b), "h"(c)))
HB2(add_f16, "add.rn.f16 %0, %1, %2;") HB2(sub_f16, "sub.rn.f16 %0, %1, %2;") HB2(mul_f16, "mul.rn.f16 %0, %1, %2;") HB3(fma_f16, "fma.rn.f16 %0, %1, %2, %3;")
HB3(fma_bf16, "fma.rn.bf16 %0, %1, %2, %3;") HB1(ex2_f16, "ex2.approx.f16 %0, %1;") HB1(tanh_f16, "tanh.approx.f16 %0, %1;")
HB1(neg_f16, "neg.f16 %0, %1;") HB1(abs_f16, "abs.f16 %0, %1;") HB2(min_f16, "min.f16 %0, %1, %2;") HB2(max_f16, "max.f16 %0, %1, %2;")
#define HR(NAME, ASM, IN, INC)                                                                                            \
  extern "C" __global__ void sw_##NAME(uint32_t* out, uint32_t lo, int dump, uint32_t stride) {                          \
    uint32_t t = lo + (blockIdx.x * blockDim.x + threadIdx.x) * stride; uint32_t h = 2166136261u;                         \
    for (uint32_t k = 0; k < 1024; k++) { uint32_t i = t * 1024u + k; unsigned short o; float x = __uint_as_float(i);   \
      asm(ASM : "=h"(o) : IN(x)); uint32_t r = o;                                                                         \
      if (dump) out[(size_t)(blockIdx.x * blockDim.x + threadIdx.x) * 1024 + k] = r; else h = (h ^ r) * 16777619u; }     \
    if (!dump) out[blockIdx.x * blockDim.x + threadIdx.x] = h; }
#define FIN(x) "f"(x)
HR(cvt_f2h, "cvt.rn.f16.f32 %0, %1;", FIN, 0) HR(cvt_f2bf, "cvt.rn.bf16.f32 %0, %1;", FIN, 0)
extern "C" __global__ void sw_cvt_h2f(uint32_t* out, uint32_t lo, int dump, uint32_t stride) {
  uint32_t t = lo + (blockIdx.x * blockDim.x + threadIdx.x) * stride; uint32_t h = 2166136261u;
  for (uint32_t k = 0; k < 1024; k++) { uint32_t i = t * 1024u + k; unsigned short a = i & 0xffff; float o; asm("cvt.f32.f16 %0, %1;" : "=f"(o) : "h"(a)); uint32_t r = __float_as_uint(o);
    if (dump) out[(size_t)(blockIdx.x * blockDim.x + threadIdx.x) * 1024 + k] = r; else h = (h ^ r) * 16777619u; }
  if (!dump) out[blockIdx.x * blockDim.x + threadIdx.x] = h; }
extern "C" __global__ void sw_cvt_h2f_bf(uint32_t* out, uint32_t lo, int dump, uint32_t stride) {
  uint32_t t = lo + (blockIdx.x * blockDim.x + threadIdx.x) * stride; uint32_t h = 2166136261u;
  for (uint32_t k = 0; k < 1024; k++) { uint32_t i = t * 1024u + k; unsigned short a = i & 0xffff; float o; asm("cvt.f32.bf16 %0, %1;" : "=f"(o) : "h"(a)); uint32_t r = __float_as_uint(o);
    if (dump) out[(size_t)(blockIdx.x * blockDim.x + threadIdx.x) * 1024 + k] = r; else h = (h ^ r) * 16777619u; }
  if (!dump) out[blockIdx.x * blockDim.x + threadIdx.x] = h; }
#define PBODY(NAME, STMT)                                                                                               \
  extern "C" __global__ void sw_##NAME(uint32_t* out, uint32_t lo, int dump, uint32_t stride) {                          \
    uint32_t t = lo + (blockIdx.x * blockDim.x + threadIdx.x) * stride; uint32_t h = 2166136261u;                         \
    for (uint32_t k = 0; k < 1024; k++) { uint32_t i = t * 1024u + k; uint32_t a = mix(i), b = mix(i ^ 0x9e3779b9u), c = mix(i ^ 0x85ebca6bu), r;   \
      STMT;                                                                                                               \
      if (dump) out[(size_t)(blockIdx.x * blockDim.x + threadIdx.x) * 1024 + k] = r; else h = (h ^ r) * 16777619u; }     \
    if (!dump) out[blockIdx.x * blockDim.x + threadIdx.x] = h; }
#define P1(NAME, ASM) PBODY(NAME, asm(ASM : "=r"(r) : "r"(a)))
#define P2(NAME, ASM) PBODY(NAME, asm(ASM : "=r"(r) : "r"(a), "r"(b)))
#define P3(NAME, ASM) PBODY(NAME, asm(ASM : "=r"(r) : "r"(a), "r"(b), "r"(c)))
P2(add_f16x2, "add.rn.f16x2 %0, %1, %2;") P2(mul_f16x2, "mul.rn.f16x2 %0, %1, %2;") P3(fma_f16x2, "fma.rn.f16x2 %0, %1, %2, %3;")
P1(ex2_f16x2, "ex2.approx.f16x2 %0, %1;") P1(tanh_f16x2, "tanh.approx.f16x2 %0, %1;") P1(neg_f16x2, "neg.f16x2 %0, %1;")
P2(cvt_f2h2, "{\n\t.reg .f32 fa, fb;\n\tmov.b32 fa, %1;\n\tmov.b32 fb, %2;\n\tcvt.rn.f16x2.f32 %0, fa, fb;\n}")
P2(cvt_f2bf2, "{\n\t.reg .f32 fa, fb;\n\tmov.b32 fa, %1;\n\tmov.b32 fb, %2;\n\tcvt.rn.bf16x2.f32 %0, fa, fb;\n}")

// ---- round 3: .sat, setp, bf16x2, plain half mul+add (contraction probe), f32 NaN canonicalisation
#define U3(NAME, ASM)                                                                                                     \
  extern "C" __global__ void sw_##NAME(uint32_t* out, uint32_t lo, int dump, uint32_t stride) {                          \
    uint32_t t = lo + (blockIdx.x * blockDim.x + threadIdx.x) * stride; uint32_t h = 2166136261u;                         \
    for (uint32_t k = 0; k < 1024; k++) { uint32_t i = t * 1024u + k; float a = __uint_as_float(mix(i)), b = __uint_as_float(mix(i ^ 0x9e3779b9u)), c = __uint_as_float(mix(i ^ 0x85ebca6bu)), o; \
      asm(ASM : "=f"(o) : "f"(a), "f"(b), "f"(c)); uint32_t r = __float_as_uint(o);                                       \
      if (dump) out[(size_t)(blockIdx.x * blockDim.x + threadIdx.x) * 1024 + k] = r; else h = (h ^ r) * 16777619u; }     \
    if (!dump) out[blockIdx.x * blockDim.x + threadIdx.x] = h; }
U2(add_f32, "add.rn.f32 %0, %1, %2;") U2(mul_f32, "mul.rn.f32 %0, %1, %2;") U2(sub_f32, "sub.rn.f32 %0, %1, %2;") U2(div_rn, "div.rn.f32 %0, %1, %2;")
U2(add_sat_f32, "add.sat.f32 %0, %1, %2;") U2(mul_sat_f32, "mul.sat.f32 %0, %1, %2;") U2(min_f32, "min.f32 %0, %1, %2;") U2(max_f32, "max.f32 %0, %1, %2;")
U3(fma_f32, "fma.rn.f32 %0, %1, %2, %3;") U3(fma_sat_f32, "fma.rn.sat.f32 %0, %1, %2, %3;") U3(muladd_plain_f32, "{\n\t.reg .f32 t;\n\tmul.f32 t, %1, %2;\n\tadd.f32 %0, t, %3;\n}")
HB2(add_sat_f16, "add.rn.sat.f16 %0, %1, %2;") HB2(mul_sat_f16, "mul.rn.sat.f16 %0, %1, %2;") HB3(fma_sat_f16, "fma.rn.sat.f16 %0, %1, %2, %3;")
HB3(muladd_plain_f16, "{\n\t.reg .b16 t;\n\tmul.f16 t, %1, %2;\n\tadd.f16 %0, t, %3;\n}")
HB3(muladd_rn_f16, "{\n\t.reg .b16 t;\n\tmul.rn.f16 t, %1, %2;\n\tadd.rn.f16 %0, t, %3;\n}")
P3(fma_bf16x2, "fma.rn.bf16x2 %0, %1, %2, %3;")
P2(add_sat_f16x2, "add.rn.sat.f16x2 %0, %1, %2;")
HBBODY(setp_f16, asm("{\n\t.reg .pred p;\n\t.reg .u32 m, t;\n\tmov.u32 m, 0;\n\t"
  "setp.lt.f16 p, %1, %2; selp.u32 t, 1, 0, p; or.b32 m, m, t;\n\t"
  "setp.le.f16 p, %1, %2; selp.u32 t, 2, 0, p; or.b32 m, m, t;\n\t"
  "setp.gt.f16 p, %1, %2; selp.u32 t, 4, 0, p; or.b32 m, m, t;\n\t"
  "setp.ge.f16 p, %1, %2; selp.u32 t, 8, 0, p; or.b32 m, m, t;\n\t"
  "setp.eq.f16 p, %1, %2; selp.u32 t, 16, 0, p; or.b32 m, m, t;\n\t"
  "setp.ne.f16 p, %1, %2; selp.u32 t, 32, 0, p; or.b32 m, m, t;\n\t"
  "setp.ltu.f16 p, %1, %2; selp.u32 t, 64, 0, p; or.b32 m, m, t;\n\t"
  "setp.leu.f16 p, %1, %2; selp.u32 t, 128, 0, p; or.b32 m, m, t;\n\t"
  "setp.gtu.f16 p, %1, %2; selp.u32 t, 256, 0, p; or.b32 m, m, t;\n\t"
  "setp.geu.f16 p, %1, %2; selp.u32 t, 512, 0, p; or.b32 m, m, t;\n\t"
  "setp.equ.f16 p, %1, %2; selp.u32 t, 1024, 0, p; or.b32 m, m, t;\n\t"
  "setp.neu.f16 p, %1, %2; selp.u32 t, 2048, 0, p; or.b32 m, m, t;\n\t"
  "setp.num.f16 p, %1, %2; selp.u32 t, 4096, 0, p; or.b32 m, m, t;\n\t"
  "setp.nan.f16 p, %1, %2; selp.u32 t, 8192, 0, p; or.b32 m, m, t;\n\t"
  "cvt.u16.u32 %0, m;\n}" : "=h"(o) : "h"(a), "h"(b)))
typedef void (*K)(uint32_t*, uint32_t, int, uint32_t);
struct F { const char* n; K k; };
static F forms[] = {{"rcp_ftz", sw_rcp_ftz}, {"rcp", sw_rcp}, {"rsq_ftz", sw_rsq_ftz}, {"rsq", sw_rsq}, {"sqrt_ftz", sw_sqrt_ftz}, {"sqrt", sw_sqrt}, {"ex2_ftz", sw_ex2_ftz},
  {"ex2", sw_ex2}, {"lg2_ftz", sw_lg2_ftz}, {"lg2", sw_lg2}, {"sin", sw_sin}, {"cos", sw_cos}, {"tanh", sw_tanh}, {"div_apx_ftz", sw_div_apx_ftz}, {"div_apx", sw_div_apx},
  {"div_full_ftz", sw_div_full_ftz}, {"div_full", sw_div_full}, {"rcp64", sw_rcp64}, {"rsq64", sw_rsq64}, {"add_f16", sw_add_f16}, {"sub_f16", sw_sub_f16}, {"mul_f16", sw_mul_f16}, {"fma_f16", sw_fma_f16}, {"fma_bf16", sw_fma_bf16}, {"ex2_f16", sw_ex2_f16}, {"tanh_f16", sw_tanh_f16}, {"neg_f16", sw_neg_f16}, {"abs_f16", sw_abs_f16}, {"min_f16", sw_min_f16}, {"max_f16", sw_max_f16}, {"cvt_f2h", sw_cvt_f2h}, {"cvt_f2bf", sw_cvt_f2bf}, {"cvt_h2f", sw_cvt_h2f}, {"cvt_h2f_bf", sw_cvt_h2f_bf}, {"add_f16x2", sw_add_f16x2}, {"mul_f16x2", sw_mul_f16x2}, {"fma_f16x2", sw_fma_f16x2}, {"ex2_f16x2", sw_ex2_f16x2}, {"tanh_f16x2", sw_tanh_f16x2}, {"neg_f16x2", sw_neg_f16x2}, {"cvt_f2h2", sw_cvt_f2h2}, {"cvt_f2bf2", sw_cvt_f2bf2}, {"add_f32", sw_add_f32}, {"mul_f32", sw_mul_f32}, {"sub_f32", sw_sub_f32}, {"div_rn", sw_div_rn}, {"add_sat_f32", sw_add_sat_f32}, {"mul_sat_f32", sw_mul_sat_f32}, {"min_f32", sw_min_f32}, {"max_f32", sw_max_f32}, {"fma_f32", sw_fma_f32}, {"fma_sat_f32", sw_fma_sat_f32}, {"muladd_plain_f32", sw_muladd_plain_f32}, {"add_sat_f16", sw_add_sat_f16}, {"mul_sat_f16", sw_mul_sat_f16}, {"fma_sat_f16", sw_fma_sat_f16}, {"muladd_plain_f16", sw_muladd_plain_f16}, {"muladd_rn_f16", sw_muladd_rn_f16}, {"fma_bf16x2", sw_fma_bf16x2}, {"add_sat_f16x2", sw_add_sat_f16x2}, {"setp_f16", sw_setp_f16}};
int main(int argc, char** argv) {
  if (argc < 6) { fprintf(stderr, "usage\n"); return 2; }
  K k = nullptr; for (auto& f : forms) if (!strcmp(f.n, argv[1])) k = f.k;
  if (!k) { fprintf(stderr, "no such form\n"); return 2; }
  uint32_t lo = strtoul(argv[2], 0, 0), hi = strtoul(argv[3], 0, 0); int dump = !strcmp(argv[4], "DUMP");
  std::vector<uint32_t> ids;
  uint32_t stride = (!dump && argc > 6) ? strtoul(argv[6], 0, 0) : 1; if (stride < 1) stride = 1;
  if (!dump) for (uint32_t t = lo; t < hi; t += stride) ids.push_back(t); else for (int a = 6; a < argc; a++) ids.push_back(strtoul(argv[a], 0, 0));
  // one launch per run of consecutive thread ids
  size_t per = dump ? 1024 : 1; uint32_t* d; size_t n = ids.size(); cudaMalloc(&d, n * per * 4);
  uint32_t* h = (uint32_t*)malloc(n * per * 4);
  if (!dump) { k<<<(unsigned)((n + 255) / 256), 256>>>(d, lo, 0, stride); }
  else { for (size_t j = 0; j < n; j++) k<<<1, 1>>>(d + j * 1024, ids[j], 1, 1); }
  cudaError_t e = cudaDeviceSynchronize(); if (e != cudaSuccess) { fprintf(stderr, "error %d\n", (int)e); return 1; }
  cudaMemcpy(h, d, n * per * 4, cudaMemcpyDeviceToHost);
  FILE* f = fopen(argv[5], "wb"); fwrite(h, 4, n * per, f); fclose(f);
  return 0;
}
