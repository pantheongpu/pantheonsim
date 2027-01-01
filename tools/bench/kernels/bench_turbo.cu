// Tolerance-checked benchmark workloads for CPU turbo (docs/turbo-cpu.md, phase 0).
//
// One binary, one workload per run:   bench_turbo <workload> <quick|full>      (or --list)
//
// Same shape as tools/bench/kernels/bench.cu (one workload per process, a timed device phase, a host check, PASS last,
// the same BENCH line), with ONE difference: turbo is not bit exact, so a result passes when it is within a stated bound of
// a double-precision host reference, not when it matches bit for bit. Every bound is a named constant next to its workload
// and is printed on the BENCH line as worst_err_over_bound (0 = exact, 1 = at the bound). PASS is printed only inside the
// bound, and zeros, infinities and NaN must stay what they are (the special-value launches before the timed phase).
//
// What it covers (the gaps the inventory in docs/turbo-cpu.md found in bench.cu):
//   wmma_f16 wmma_bf16 wmma_tf32 mma_f16 mma_bf16 mma_tf32   tensor cores, default H100 profile (the Hopper sum rule)
//   hfma2_f16 hfma2_bf16                                       packed HFMA2 / HFMA2.BF16 recurrences
//   cvt                                                        f32 <-> f16 and f32 <-> bf16 conversions
//   rcp rsqrt sqrt ex2 lg2 sin cos tanh                        the MUFU unit (PTX *.approx)
//   fdiv                                                       f32 division (the FCHK idiom)
//   ml_mix                                                     wmma + exp2 + reciprocal + f16 HFMA2 + bf16 rounding
//
// Build: nvcc -std=c++17 -O2 -arch=sm_90 -cudart shared bench_turbo.cu (sm_90: the default profile is nvidia/h100, so
// the engine runs the SASS it was given and uses the Hopper tensor rule). Run it through turbo/tools/cpu-bench.sh.
//
// BENCH_TURBO_SCALE (a real number, default 1) multiplies the iteration count of "full" runs, so a host that is much
// faster or slower than the one the workloads were sized on can still get seconds-long runs.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <time.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

using namespace nvcuda;

#define CK(x)                                                                          \
  do {                                                                                 \
    cudaError_t e_ = (x);                                                              \
    if (e_ != cudaSuccess) {                                                           \
      std::fprintf(stderr, "FAIL %s:%d %s -> %s\n", __FILE__, __LINE__, #x,            \
                   cudaGetErrorName(e_));                                              \
      return 1;                                                                        \
    }                                                                                  \
  } while (0)

#define REQUIRE(cond, ...)                                                             \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                        \
      std::fprintf(stderr, __VA_ARGS__);                                               \
      std::fprintf(stderr, "\n");                                                      \
      return 1;                                                                        \
    }                                                                                  \
  } while (0)

// ---- the timed phase (as in bench.cu) -----------------------------------------------------------------------------
static double now_cpu() {
  timespec t;
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
  return double(t.tv_sec) + double(t.tv_nsec) * 1e-9;
}
static double now_wall() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return double(t.tv_sec) + double(t.tv_nsec) * 1e-9;
}
static struct {
  double c0 = 0, w0 = 0, cpu = 0, wall = 0;
} g_phase;
static void phase_begin() {
  g_phase.c0 = now_cpu();
  g_phase.w0 = now_wall();
}
static void phase_end() {
  g_phase.cpu += now_cpu() - g_phase.c0;
  g_phase.wall += now_wall() - g_phase.w0;
}

static bool g_full = false;
static double g_scale = 1.0;
// quick is for a correctness pass, full for timing (scaled by BENCH_TURBO_SCALE).
static int pick(int quick, int full) {
  if (!g_full) return quick;
  const int v = int(full * g_scale);
  return v < 1 ? 1 : v;
}

// ---- tolerance checks ----------------------------------------------------------------------------------------------
static double g_worst = 0;  // largest error / bound seen over every check of the run
static bool g_bad = false;

// |got - want| <= bound. A NaN or an infinity where the reference is finite is always a failure.
static bool within(const char* what, long idx, double got, double want, double bound) {
  if (!std::isfinite(got) || !std::isfinite(want)) {
    if (std::isnan(want) ? std::isnan(got) : got == want) return true;
    std::fprintf(stderr, "FAIL %s[%ld]: got %g want %g (class differs)\n", what, idx, got, want);
    g_bad = true;
    return false;
  }
  const double err = std::fabs(got - want);
  const double ratio = bound > 0 ? err / bound : (err == 0 ? 0 : 1e30);
  if (ratio > g_worst) g_worst = ratio;
  if (err <= bound) return true;
  std::fprintf(stderr, "FAIL %s[%ld]: got %.9g want %.9g err %.3g > bound %.3g\n", what, idx, got, want, err,
               bound);
  g_bad = true;
  return false;
}

// Special values: zeros, infinities and NaN must stay themselves (sign of a zero or an infinity included, payload and sign
// of a NaN not). A finite want is checked to `tol` absolutely.
static bool same_class(const char* what, long idx, float got, float want, double tol) {
  bool ok;
  if (std::isnan(want)) ok = std::isnan(got);
  else if (std::isinf(want)) ok = std::isinf(got) && std::signbit(got) == std::signbit(want);
  else if (want == 0.0f) ok = got == 0.0f && std::signbit(got) == std::signbit(want);
  else ok = std::isfinite(got) && std::fabs(double(got) - double(want)) <= tol;
  if (!ok) {
    std::fprintf(stderr, "FAIL special %s[%ld]: got %g want %g\n", what, idx, got, want);
    g_bad = true;
  }
  return ok;
}

static const double kU23 = 1.0 / 8388608.0;  // 2^-23, one f32 ulp at the bottom of a binade
static double pow2(int e) { return std::ldexp(1.0, e); }

// ---- tensor cores ----------------------------------------------------------------------------------------------------
// Positive operands with 8 significant bits (v/128, v in 1..255): exactly representable in f16, bf16 and tf32, so every
// product and every per-step sum is known exactly on the host (in double) and only the f32 accumulation across the loop
// can differ between summation rules. Bound for C after `iters` accumulations of a positive step into a positive C
// (no cancellation): each step may lose a few f32 ulps of the running sum, which is at most 2^-23 of the final C per ulp, so
// |C - iters*s| <= kTcUlpsPerStep * iters * 2^-23 * (iters*s). Measured on the exact engine (worst error over the bound):
// the Hopper rule (chunks of 16) loses about 1.2 ulp a step, the Ampere rule (two truncating chunks of 8 a step) about 2.04.
// The bound is 3, so both pass with margin and a sum that is worse than the Ampere rule does not.
static const double kTcUlpsPerStep = 3.0;
static double tc_bound(double want, int iters) { return kTcUlpsPerStep * iters * kU23 * std::fabs(want) + 1e-9; }

static float t_val(int w, int r, int c, int salt) { return float(1 + (w * 7 + r * 37 + c * 91 + salt * 53) % 255) / 128.0f; }

// wmma, f16/bf16 (K=16) and tf32 (K=8): C(16x16) += A(16xK, row major) * B(Kx16, column major), `iters` times.
template <class In, class Frag, int K>
__global__ void k_wmma(const In* A, const In* B, float* C, int iters) {
  const int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  wmma::fragment<wmma::matrix_a, 16, 16, K, Frag, wmma::row_major> fa;
  wmma::fragment<wmma::matrix_b, 16, 16, K, Frag, wmma::col_major> fb;
  wmma::fragment<wmma::accumulator, 16, 16, K, float> fc;
  wmma::fill_fragment(fc, 0.0f);
  wmma::load_matrix_sync(fa, A + w * 16 * K, K);
  wmma::load_matrix_sync(fb, B + w * 16 * K, K);
  if constexpr (std::is_same<Frag, wmma::precision::tf32>::value) {
    for (int t = 0; t < fa.num_elements; ++t) fa.x[t] = wmma::__float_to_tf32(fa.x[t]);
    for (int t = 0; t < fb.num_elements; ++t) fb.x[t] = wmma::__float_to_tf32(fb.x[t]);
  }
  for (int k = 0; k < iters; ++k) wmma::mma_sync(fc, fa, fb, fc);
  wmma::store_matrix_sync(C + w * 256, fc, 16, wmma::mem_row_major);
}

template <class In, class Frag, int K, class Conv>
static int run_wmma(const char* name, int iters, Conv conv) {
  const int blocks = 8, threads = 128, warps = blocks * threads / 32;
  std::vector<In> hA(warps * 16 * K), hB(warps * 16 * K);
  for (int w = 0; w < warps; ++w)
    for (int r = 0; r < 16; ++r)
      for (int c = 0; c < K; ++c) hA[w * 16 * K + r * K + c] = conv(t_val(w, r, c, 0));  // A(r,c) row major
  for (int w = 0; w < warps; ++w)
    for (int c = 0; c < 16; ++c)
      for (int r = 0; r < K; ++r) hB[w * 16 * K + c * K + r] = conv(t_val(w, r, c, 1));  // B(r,c) column major
  In *dA, *dB;
  float* dC;
  CK(cudaMalloc(&dA, hA.size() * sizeof(In)));
  CK(cudaMalloc(&dB, hB.size() * sizeof(In)));
  CK(cudaMalloc(&dC, warps * 256 * 4));
  CK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(In), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(In), cudaMemcpyHostToDevice));
  phase_begin();
  k_wmma<In, Frag, K><<<blocks, threads>>>(dA, dB, dC, iters);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  std::vector<float> h(warps * 256);
  CK(cudaMemcpy(h.data(), dC, h.size() * 4, cudaMemcpyDeviceToHost));
  phase_end();
  for (int w = 0; w < warps; ++w)
    for (int r = 0; r < 16; ++r)
      for (int c = 0; c < 16; ++c) {
        double s = 0;
        for (int k = 0; k < K; ++k) s += double(t_val(w, r, k, 0)) * double(t_val(w, k, c, 1));
        const double want = s * iters;
        within(name, w * 256 + r * 16 + c, h[w * 256 + r * 16 + c], want, tc_bound(want, iters));
      }
  CK(cudaFree(dA));
  CK(cudaFree(dB));
  CK(cudaFree(dC));
  return g_bad;
}
static int w_wmma_f16() {
  return run_wmma<half, half, 16>("wmma_f16", pick(60, 18000), [](float v) { return __float2half(v); });
}
static int w_wmma_bf16() {
  return run_wmma<__nv_bfloat16, __nv_bfloat16, 16>("wmma_bf16", pick(60, 18000), [](float v) { return __float2bfloat16(v); });
}
static int w_wmma_tf32() {
  return run_wmma<float, wmma::precision::tf32, 8>("wmma_tf32", pick(60, 24000), [](float v) { return v; });
}

// mma.sync written as PTX with the PTX ISA fragment layout (groupID = lane>>2, threadID_in_group = lane&3).
// m16n8k16 for f16 and bf16 (HMMA.16816.F32 and HMMA.16816.F32.BF16), m16n8k8 for tf32 (HMMA.1688.F32.TF32).
__global__ void k_mma_f16(const uint16_t* A, const uint16_t* B, float* C, int iters) {
  const int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint16_t* a = A + w * 256;  // 16x16 row major
  const uint16_t* b = B + w * 128;  // 16x8 column major: B(k,n) at b[n*16+k]
  auto pack = [](const uint16_t* p) { return *reinterpret_cast<const uint32_t*>(p); };
  uint32_t a0 = pack(a + g * 16 + t * 2), a1 = pack(a + (g + 8) * 16 + t * 2);
  uint32_t a2 = pack(a + g * 16 + t * 2 + 8), a3 = pack(a + (g + 8) * 16 + t * 2 + 8);
  uint32_t b0 = pack(b + g * 16 + t * 2), b1 = pack(b + g * 16 + t * 2 + 8);
  float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  for (int k = 0; k < iters; ++k)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  float* c = C + w * 128;  // 16x8 row major
  c[g * 8 + t * 2] = c0;
  c[g * 8 + t * 2 + 1] = c1;
  c[(g + 8) * 8 + t * 2] = c2;
  c[(g + 8) * 8 + t * 2 + 1] = c3;
}
__global__ void k_mma_bf16(const uint16_t* A, const uint16_t* B, float* C, int iters) {
  const int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint16_t* a = A + w * 256;
  const uint16_t* b = B + w * 128;
  auto pack = [](const uint16_t* p) { return *reinterpret_cast<const uint32_t*>(p); };
  uint32_t a0 = pack(a + g * 16 + t * 2), a1 = pack(a + (g + 8) * 16 + t * 2);
  uint32_t a2 = pack(a + g * 16 + t * 2 + 8), a3 = pack(a + (g + 8) * 16 + t * 2 + 8);
  uint32_t b0 = pack(b + g * 16 + t * 2), b1 = pack(b + g * 16 + t * 2 + 8);
  float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  for (int k = 0; k < iters; ++k)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  float* c = C + w * 128;
  c[g * 8 + t * 2] = c0;
  c[g * 8 + t * 2 + 1] = c1;
  c[(g + 8) * 8 + t * 2] = c2;
  c[(g + 8) * 8 + t * 2 + 1] = c3;
}
__global__ void k_mma_tf32(const float* A, const float* B, float* C, int iters) {
  const int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const float* a = A + w * 128;  // 16x8 row major
  const float* b = B + w * 64;   // 8x8 column major: B(k,n) at b[n*8+k]
  uint32_t a0 = __float_as_uint(a[g * 8 + t]), a1 = __float_as_uint(a[(g + 8) * 8 + t]);
  uint32_t a2 = __float_as_uint(a[g * 8 + t + 4]), a3 = __float_as_uint(a[(g + 8) * 8 + t + 4]);
  uint32_t b0 = __float_as_uint(b[g * 8 + t]), b1 = __float_as_uint(b[g * 8 + t + 4]);
  float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  for (int k = 0; k < iters; ++k)
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  float* c = C + w * 128;
  c[g * 8 + t * 2] = c0;
  c[g * 8 + t * 2 + 1] = c1;
  c[(g + 8) * 8 + t * 2] = c2;
  c[(g + 8) * 8 + t * 2 + 1] = c3;
}

// kind: 0 f16, 1 bf16, 2 tf32.
static int run_mma(const char* name, int kind, int iters) {
  const int blocks = 8, threads = 128, warps = blocks * threads / 32;
  const int K = kind == 2 ? 8 : 16;
  std::vector<uint16_t> a16(warps * 16 * K), b16(warps * 8 * K);
  std::vector<float> a32(warps * 16 * K), b32(warps * 8 * K);
  auto bits16 = [&](float v) -> uint16_t {
    if (kind == 0) {
      half h = __float2half(v);
      return *reinterpret_cast<uint16_t*>(&h);
    }
    __nv_bfloat16 b = __float2bfloat16(v);
    return *reinterpret_cast<uint16_t*>(&b);
  };
  for (int w = 0; w < warps; ++w) {
    for (int r = 0; r < 16; ++r)
      for (int c = 0; c < K; ++c) {
        const float v = t_val(w, r, c, 0);
        a16[w * 16 * K + r * K + c] = bits16(v);
        a32[w * 16 * K + r * K + c] = v;
      }
    for (int n = 0; n < 8; ++n)
      for (int k = 0; k < K; ++k) {
        const float v = t_val(w, k, n, 1);
        b16[w * 8 * K + n * K + k] = bits16(v);
        b32[w * 8 * K + n * K + k] = v;
      }
  }
  void *dA, *dB;
  float* dC;
  const size_t eb = kind == 2 ? 4 : 2;
  CK(cudaMalloc(&dA, a16.size() * eb));
  CK(cudaMalloc(&dB, b16.size() * eb));
  CK(cudaMalloc(&dC, warps * 128 * 4));
  CK(cudaMemcpy(dA, kind == 2 ? (const void*)a32.data() : (const void*)a16.data(), a16.size() * eb, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dB, kind == 2 ? (const void*)b32.data() : (const void*)b16.data(), b16.size() * eb, cudaMemcpyHostToDevice));
  phase_begin();
  if (kind == 0) k_mma_f16<<<blocks, threads>>>((const uint16_t*)dA, (const uint16_t*)dB, dC, iters);
  else if (kind == 1) k_mma_bf16<<<blocks, threads>>>((const uint16_t*)dA, (const uint16_t*)dB, dC, iters);
  else k_mma_tf32<<<blocks, threads>>>((const float*)dA, (const float*)dB, dC, iters);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  std::vector<float> h(warps * 128);
  CK(cudaMemcpy(h.data(), dC, h.size() * 4, cudaMemcpyDeviceToHost));
  phase_end();
  for (int w = 0; w < warps; ++w)
    for (int r = 0; r < 16; ++r)
      for (int c = 0; c < 8; ++c) {
        double s = 0;
        for (int k = 0; k < K; ++k) s += double(t_val(w, r, k, 0)) * double(t_val(w, k, c, 1));
        const double want = s * iters;
        within(name, w * 128 + r * 8 + c, h[w * 128 + r * 8 + c], want, tc_bound(want, iters));
      }
  CK(cudaFree(dA));
  CK(cudaFree(dB));
  CK(cudaFree(dC));
  return g_bad;
}
static int w_mma_f16() { return run_mma("mma_f16", 0, pick(60, 36000)); }
static int w_mma_bf16() { return run_mma("mma_bf16", 1, pick(60, 36000)); }
static int w_mma_tf32() { return run_mma("mma_tf32", 2, pick(60, 48000)); }

// ---- packed f16 / bf16 HFMA2 -----------------------------------------------------------------------------------------
// Each lane runs x <- x*a + c on both halves of a packed pair, with a different (a, c) per half, `iters` times. For
// |a| < 1 the recurrence converges to the fixed point x* = c / (1 - a) whatever the start, so the host knows the answer
// without modelling the rounding. Rounding adds at most half an ulp per step, and the contraction (factor |a| <= 0.75)
// turns that into at most 0.5 ulp / (1 - |a|) = 2 ulp of the fixed point. Bound: 4 ulp of the format plus a floor.
// Selected by arithmetic, not by an array, so the device code needs no local memory.
__host__ __device__ static inline float h_a(uint32_t i) {
  const uint32_t s = i & 3u;
  return s == 0 ? 0.5f : s == 1 ? 0.25f : s == 2 ? 0.75f : -0.5f;
}
__host__ __device__ static inline float h_c(uint32_t i) {
  const float t[8] = {1.0f, 0.5f, 3.0f, 0.125f, -2.0f, 0.75f, 5.0f, 0.375f};
  return t[(i * 5u) & 7u];
}
static const double kF16Ulp = 1.0 / 1024.0, kBf16Ulp = 1.0 / 128.0;  // relative ulp (2^-10 and 2^-7) at the top of a binade
static const double kHfmaUlps = 4.0;

__global__ void k_hfma2_f16(float2* out, int iters) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const half2 a = __floats2half2_rn(h_a(i), h_a(i + 3));
  const half2 c = __floats2half2_rn(h_c(i), h_c(i + 3));
  half2 x = __floats2half2_rn(0.0f, 8.0f);
  for (int k = 0; k < iters; ++k) x = __hfma2(x, a, c);
  out[i] = __half22float2(x);
}
__global__ void k_hfma2_bf16(float2* out, int iters) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const __nv_bfloat162 a = __floats2bfloat162_rn(h_a(i), h_a(i + 3));
  const __nv_bfloat162 c = __floats2bfloat162_rn(h_c(i), h_c(i + 3));
  __nv_bfloat162 x = __floats2bfloat162_rn(0.0f, 8.0f);
  for (int k = 0; k < iters; ++k) x = __hfma2(x, a, c);
  out[i] = __bfloat1622float2(x);
}
// One packed fma on explicit operands, for the special-value launches (inputs are rounded to the format first).
__global__ void k_hfma2_f16_one(const float* a, const float* b, const float* c, float* out) {
  const int i = threadIdx.x;
  out[i] = __low2float(__hfma2(__floats2half2_rn(a[i], a[i]), __floats2half2_rn(b[i], b[i]), __floats2half2_rn(c[i], c[i])));
}
__global__ void k_hfma2_bf16_one(const float* a, const float* b, const float* c, float* out) {
  const int i = threadIdx.x;
  out[i] = __low2float(__hfma2(__floats2bfloat162_rn(a[i], a[i]), __floats2bfloat162_rn(b[i], b[i]),
                               __floats2bfloat162_rn(c[i], c[i])));
}

// Inputs are rounded to the format first; want16 and wantbf are the results in f16 and in bf16 (they differ where a value
// is out of range for one and not the other).
struct Fma3 {
  float a, b, c, want16, wantbf;
};
static int run_hfma2_specials(bool bf16) {
  const float inf = INFINITY, nan = NAN;
  const Fma3 cases[] = {
      {2.0f, 3.0f, 1.0f, 7.0f, 7.0f},           {1.0f, 0.0f, 0.0f, 0.0f, 0.0f},
      {-1.0f, 0.0f, -0.0f, -0.0f, -0.0f},       {60000.0f, 2.0f, 0.0f, inf, 120000.0f},
      {-60000.0f, 2.0f, 0.0f, -inf, -120000.0f}, {inf, 1.0f, 0.0f, inf, inf},
      {inf, 0.0f, 1.0f, nan, nan},              {nan, 1.0f, 1.0f, nan, nan},
      {1.0f, 1.0f, nan, nan, nan},              {inf, 1.0f, -inf, nan, nan},
      {1e-5f, 1e-5f, 0.0f, 0.0f, 1e-10f},       {-1e-5f, 1e-5f, -0.0f, -0.0f, -1e-10f},
      {1e-30f, 1e-30f, 0.0f, 0.0f, 0.0f},       {1.0f, 1.0f, -1.0f, 0.0f, 0.0f},
      {0.5f, 0.5f, 0.25f, 0.5f, 0.5f},
  };
  const int n = sizeof(cases) / sizeof(cases[0]);
  const int cap = 32;  // the launch is one warp: every lane reads its slot
  std::vector<float> a(cap), b(cap), c(cap), o(cap);
  for (int i = 0; i < n; ++i) a[i] = cases[i].a, b[i] = cases[i].b, c[i] = cases[i].c;
  float *da, *db, *dc, *dout;
  CK(cudaMalloc(&da, cap * 4)); CK(cudaMalloc(&db, cap * 4)); CK(cudaMalloc(&dc, cap * 4)); CK(cudaMalloc(&dout, cap * 4));
  CK(cudaMemcpy(da, a.data(), cap * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(db, b.data(), cap * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dc, c.data(), cap * 4, cudaMemcpyHostToDevice));
  if (bf16) k_hfma2_bf16_one<<<1, 32>>>(da, db, dc, dout);
  else k_hfma2_f16_one<<<1, 32>>>(da, db, dc, dout);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(o.data(), dout, cap * 4, cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; ++i) {
    const float want = bf16 ? cases[i].wantbf : cases[i].want16;
    same_class(bf16 ? "hfma2_bf16_special" : "hfma2_f16_special", i, o[i], want, std::fabs(want) / 64.0);
  }
  CK(cudaFree(da)); CK(cudaFree(db)); CK(cudaFree(dc)); CK(cudaFree(dout));
  return g_bad;
}
static int run_hfma2(bool bf16) {
  if (run_hfma2_specials(bf16)) return 1;
  const int blocks = 8, threads = 128, n = blocks * threads;
  const int iters = pick(200, bf16 ? 400000 : 1600000);
  float2* d;
  CK(cudaMalloc(&d, n * sizeof(float2)));
  phase_begin();
  if (bf16) k_hfma2_bf16<<<blocks, threads>>>(d, iters);
  else k_hfma2_f16<<<blocks, threads>>>(d, iters);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  std::vector<float2> h(n);
  CK(cudaMemcpy(h.data(), d, n * sizeof(float2), cudaMemcpyDeviceToHost));
  phase_end();
  const double ulp = bf16 ? kBf16Ulp : kF16Ulp;
  for (int i = 0; i < n; ++i) {
    const float aa[2] = {h_a(i), h_a(i + 3)}, cc[2] = {h_c(i), h_c(i + 3)};
    const float got[2] = {h[i].x, h[i].y};
    for (int s = 0; s < 2; ++s) {
      const double fix = double(cc[s]) / (1.0 - double(aa[s]));
      // The start (0 or 8) decays by |a|^iters: negligible after 200 steps (0.75^200 < 1e-24).
      within(bf16 ? "hfma2_bf16" : "hfma2_f16", i * 2 + s, got[s], fix, kHfmaUlps * ulp * std::fabs(fix) + 1e-3);
    }
  }
  CK(cudaFree(d));
  return g_bad;
}
static int w_hfma2_f16() { return run_hfma2(false); }
static int w_hfma2_bf16() { return run_hfma2(true); }

// ---- conversions -----------------------------------------------------------------------------------------------------
// Per lane: sum over k of the round trip f32 -> narrow -> f32 of x_k (all positive, so no cancellation). Each term is within
// half an ulp of the format (relative 2^-11 for f16, 2^-8 for bf16, round to nearest even); the f32 sum adds 2^-24 of the
// running total per step. Terms: f16 and bf16 round trips, plus the packed conversions.
__host__ __device__ static inline float cvt_arg(uint32_t i, uint32_t k) {
  return float(1 + ((i * 37u + k * 101u) & 4095u)) * (1.0f / 64.0f);  // 1/64 .. 64, exact in f32
}
// The f32 sum restarts every kRound terms and each round's sum joins a double total, so the f32 summation error stays at
// kRound * 2^-24 of the sum however long the run is (a long f32 sum would need a bound too loose to catch anything).
static const int kRound = 256;
__global__ void k_cvt(double* out_h, double* out_b, double* out_h2, int rounds) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  double th = 0, tb = 0, tp = 0;
  for (int r = 0; r < rounds; ++r) {
    float sh = 0, sb = 0, sp = 0;
    for (int j = 0; j < kRound; ++j) {
      const float x = cvt_arg(i, r * kRound + j);
      sh += __half2float(__float2half_rn(x));
      sb += __bfloat162float(__float2bfloat16_rn(x));
      const float2 p = __half22float2(__floats2half2_rn(x, x * 0.5f));
      sp += p.x + p.y;
    }
    th += sh;
    tb += sb;
    tp += sp;
  }
  out_h[i] = th;
  out_b[i] = tb;
  out_h2[i] = tp;
}
__global__ void k_cvt_one(const float* in, float* oh, float* ob) {
  const int i = threadIdx.x;
  oh[i] = __half2float(__float2half_rn(in[i]));
  ob[i] = __bfloat162float(__float2bfloat16_rn(in[i]));
}
static int w_cvt() {
  {  // special values, not timed
    const float inf = INFINITY, nan = NAN;
    struct C {
      float in, wh, wb;
    };
    const C cases[] = {{0.0f, 0.0f, 0.0f},       {-0.0f, -0.0f, -0.0f},      {inf, inf, inf},
                       {-inf, -inf, -inf},       {nan, nan, nan},            {1.0f, 1.0f, 1.0f},
                       {1e10f, inf, 1e10f},      {-1e10f, -inf, -1e10f},     {65504.0f, 65504.0f, 65504.0f},
                       {65520.0f, inf, 65536.0f}, {1e-10f, 0.0f, 1e-10f},    {-1e-10f, -0.0f, -1e-10f},
                       {3.4028235e38f, inf, inf}, {1.0009765625f, 1.0009765625f, 1.0f},
                       {1.00048828125f, 1.0f, 1.0f}};  // the last is an exact tie for f16: rounds to even
    const int n = sizeof(cases) / sizeof(cases[0]);
    const int cap = 32;  // one warp: every lane reads its slot
    std::vector<float> in(cap), oh(cap), ob(cap);
    for (int i = 0; i < n; ++i) in[i] = cases[i].in;
    float *di, *doh, *dob;
    CK(cudaMalloc(&di, cap * 4)); CK(cudaMalloc(&doh, cap * 4)); CK(cudaMalloc(&dob, cap * 4));
    CK(cudaMemcpy(di, in.data(), cap * 4, cudaMemcpyHostToDevice));
    k_cvt_one<<<1, 32>>>(di, doh, dob);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(oh.data(), doh, cap * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ob.data(), dob, cap * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
      same_class("cvt_f16_special", i, oh[i], cases[i].wh, 1e-6 * std::fabs(cases[i].wh) + 1e-30);
      // bf16 is half as precise per bit: a finite expectation holds to 2^-8 relative.
      same_class("cvt_bf16_special", i, ob[i], cases[i].wb, std::fabs(cases[i].wb) / 128.0 + 1e-30);
    }
    CK(cudaFree(di)); CK(cudaFree(doh)); CK(cudaFree(dob));
    if (g_bad) return 1;
  }
  const int blocks = 8, threads = 128, n = blocks * threads;
  const int rounds = pick(2, 1640);
  const int iters = rounds * kRound;
  double *dh, *db, *dp;
  CK(cudaMalloc(&dh, n * 8)); CK(cudaMalloc(&db, n * 8)); CK(cudaMalloc(&dp, n * 8));
  phase_begin();
  k_cvt<<<blocks, threads>>>(dh, db, dp, rounds);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  std::vector<double> h(n), b(n), p(n);
  CK(cudaMemcpy(h.data(), dh, n * 8, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(b.data(), db, n * 8, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(p.data(), dp, n * 8, cudaMemcpyDeviceToHost));
  phase_end();
  const double acc = kRound * pow2(-24);  // f32 summation within a round: each add loses at most 2^-24 of the running total
  for (int i = 0; i < n; ++i) {
    if (i % 13) continue;  // a sample, spread over every lane and warp
    double s1 = 0, s2 = 0;
    for (int k = 0; k < iters; ++k) {
      const double x = cvt_arg(i, k);
      s1 += x;
      s2 += x * 1.5;
    }
    within("cvt_f16", i, h[i], s1, s1 * (pow2(-11) + acc));
    within("cvt_bf16", i, b[i], s1, s1 * (pow2(-8) + acc));
    within("cvt_f16x2", i, p[i], s2, s2 * (pow2(-11) + acc));
  }
  CK(cudaFree(dh)); CK(cudaFree(db)); CK(cudaFree(dp));
  return g_bad;
}

// ---- MUFU and division -----------------------------------------------------------------------------------------------
// OP selects the function. Every lane sums f(x_k) over `iters` arguments spread over the function's useful range, and
// also keeps f(x_0) alone so the per-call error is checked tightly (not only the sum). Reference: double precision.
// Stated bounds (the hardware's own are about 2^-22; turbo may be 4x looser):
//   rcp rsqrt sqrt ex2: relative 2^-20          lg2: 2^-20 relative plus 2^-20 absolute (near x = 1 the value is ~0)
//   sin cos: absolute 2^-19 (arguments in [-2, 2))   tanh: relative 2^-10 plus 2^-16 absolute   fdiv: 1 ulp (2^-23 relative)
// Sum bound: the per-call bounds added up, plus 2^-24 of the round's |sum| for each f32 add of a round (kRound terms).
enum Op { RCP, RSQRT, SQRT, EX2, LG2, SIN, COS, TANH, FDIV };
struct Bound {
  double rel, abs;
};
static Bound op_bound(int op) {
  switch (op) {
    case RCP: case RSQRT: case SQRT: case EX2: return {pow2(-20), 0};
    case LG2: return {pow2(-20), pow2(-20)};
    case SIN: case COS: return {0, pow2(-19)};
    case TANH: return {pow2(-10), pow2(-16)};
    default: return {kU23, 0};  // FDIV
  }
}
static const char* op_name(int op) {
  static const char* n[] = {"rcp", "rsqrt", "sqrt", "ex2", "lg2", "sin", "cos", "tanh", "fdiv"};
  return n[op];
}
// Arguments are multiples of 1/256 (exact in f32) in the range each function is meant for.
__host__ __device__ static inline float op_arg(int op, uint32_t i, uint32_t k) {
  switch (op) {
    case EX2: return float(int((i * 7u + k * 13u) & 2047u) - 1024) * (1.0f / 256.0f);  // [-4, 4)
    case SIN: case COS: case TANH: return float(int((i * 7u + k * 13u) & 1023u) - 512) * (1.0f / 256.0f);  // [-2, 2)
    case FDIV: return float(1 + ((i * 5u + k * 3u) & 1023u)) * (1.0f / 64.0f);  // numerator 1/64 .. 16
    default: return float(64 + ((i * 7u + k * 13u) & 1023u)) * (1.0f / 256.0f);  // [0.25, 4.25)
  }
}
__host__ __device__ static inline float op_arg2(uint32_t i, uint32_t k) {  // fdiv denominator 1/32 .. 16
  return float(1 + ((i * 11u + k * 7u) & 511u)) * (1.0f / 32.0f);
}
template <int OP>
__device__ __forceinline__ float apply(float x, float y) {
  float r;
  if (OP == RCP) asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  else if (OP == RSQRT) asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  else if (OP == SQRT) asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  else if (OP == EX2) asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  else if (OP == LG2) asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  else if (OP == SIN) asm("sin.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  else if (OP == COS) asm("cos.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  else if (OP == TANH) asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  else r = x / y;  // IEEE division: the compiler's FCHK idiom (MUFU.RCP, Newton steps, FCHK, slow path)
  return r;
}
static double op_ref(int op, double x, double y) {
  switch (op) {
    case RCP: return 1.0 / x;
    case RSQRT: return 1.0 / std::sqrt(x);
    case SQRT: return std::sqrt(x);
    case EX2: return std::exp2(x);
    case LG2: return std::log2(x);
    case SIN: return std::sin(x);
    case COS: return std::cos(x);
    case TANH: return std::tanh(x);
    default: return x / y;
  }
}
template <int OP>
__global__ void k_op(double* out, float* first, int rounds) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const float f0 = apply<OP>(op_arg(OP, i, 0), op_arg2(i, 0));
  double total = 0.0;
  for (int r = 0; r < rounds; ++r) {
    float acc = 0.0f;  // an f32 sum of kRound terms, then into the double total (see k_cvt)
    for (int j = 0; j < kRound; ++j) acc += apply<OP>(op_arg(OP, i, r * kRound + j), op_arg2(i, r * kRound + j));
    total += acc;
  }
  out[i] = total;
  first[i] = f0;
}
template <int OP>
__global__ void k_op_special(const float* x, const float* y, float* out) {
  const int i = threadIdx.x;
  out[i] = apply<OP>(x[i], y[i]);
}
struct Sp {
  float x, y, want;
};
static std::vector<Sp> op_specials(int op) {
  const float inf = INFINITY, nan = NAN, big = 3.0e38f;
  switch (op) {
    case RCP: return {{0.0f, 0, inf}, {-0.0f, 0, -inf}, {inf, 0, 0.0f}, {-inf, 0, -0.0f}, {nan, 0, nan}, {2.0f, 0, 0.5f}, {-4.0f, 0, -0.25f}};
    case RSQRT: return {{0.0f, 0, inf}, {-0.0f, 0, -inf}, {inf, 0, 0.0f}, {-1.0f, 0, nan}, {nan, 0, nan}, {4.0f, 0, 0.5f}};
    case SQRT: return {{0.0f, 0, 0.0f}, {-0.0f, 0, -0.0f}, {inf, 0, inf}, {-1.0f, 0, nan}, {nan, 0, nan}, {4.0f, 0, 2.0f}};
    case EX2: return {{-inf, 0, 0.0f}, {inf, 0, inf}, {nan, 0, nan}, {0.0f, 0, 1.0f}, {-200.0f, 0, 0.0f}, {200.0f, 0, inf}, {1.0f, 0, 2.0f}};
    case LG2: return {{0.0f, 0, -inf}, {1.0f, 0, 0.0f}, {inf, 0, inf}, {-1.0f, 0, nan}, {nan, 0, nan}, {8.0f, 0, 3.0f}};
    case SIN: return {{0.0f, 0, 0.0f}, {-0.0f, 0, -0.0f}, {inf, 0, nan}, {-inf, 0, nan}, {nan, 0, nan}, {1.0f, 0, 0.8414709848f}};
    case COS: return {{0.0f, 0, 1.0f}, {inf, 0, nan}, {-inf, 0, nan}, {nan, 0, nan}, {1.0f, 0, 0.5403023059f}};
    case TANH: return {{0.0f, 0, 0.0f}, {-0.0f, 0, -0.0f}, {inf, 0, 1.0f}, {-inf, 0, -1.0f}, {nan, 0, nan}, {1.0f, 0, 0.7615941560f}};
    default:  // FDIV
      return {{1.0f, 0.0f, inf},     {-1.0f, 0.0f, -inf},   {0.0f, 0.0f, nan},      {inf, inf, nan},   {1.0f, inf, 0.0f},
              {-1.0f, inf, -0.0f},   {0.0f, 1.0f, 0.0f},    {-0.0f, 1.0f, -0.0f},   {inf, 2.0f, inf},  {big, 1e-3f, inf},
              {1e-30f, 1e30f, 0.0f}, {nan, 1.0f, nan},      {1.0f, nan, nan},       {1.0f, 3.0f, 0.3333333433f}, {7.0f, 2.0f, 3.5f}};
  }
}
template <int OP>
static int run_op() {
  {  // special values: not timed, class must be exact
    const std::vector<Sp> sp = op_specials(OP);
    const int n = int(sp.size());
    const int cap = 32;  // one warp: every lane reads its slot
    std::vector<float> x(cap, 1.0f), y(cap, 1.0f), o(cap);
    for (int i = 0; i < n; ++i) x[i] = sp[i].x, y[i] = sp[i].y;
    float *dx, *dy, *dout;
    CK(cudaMalloc(&dx, cap * 4)); CK(cudaMalloc(&dy, cap * 4)); CK(cudaMalloc(&dout, cap * 4));
    CK(cudaMemcpy(dx, x.data(), cap * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dy, y.data(), cap * 4, cudaMemcpyHostToDevice));
    k_op_special<OP><<<1, 32>>>(dx, dy, dout);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(o.data(), dout, cap * 4, cudaMemcpyDeviceToHost));
    const Bound b = op_bound(OP);
    for (int i = 0; i < n; ++i) same_class(op_name(OP), i, o[i], sp[i].want, b.rel * std::fabs(sp[i].want) + b.abs + 1e-30);
    CK(cudaFree(dx)); CK(cudaFree(dy)); CK(cudaFree(dout));
    if (g_bad) return 1;
  }
  const int blocks = 8, threads = 128, n = blocks * threads;
  const int rounds = pick(2, OP == FDIV ? 330 : 1400);
  const int iters = rounds * kRound;
  double* dout;
  float* dfirst;
  CK(cudaMalloc(&dout, n * 8));
  CK(cudaMalloc(&dfirst, n * 4));
  phase_begin();
  k_op<OP><<<blocks, threads>>>(dout, dfirst, rounds);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  std::vector<double> h(n);
  std::vector<float> f(n);
  CK(cudaMemcpy(h.data(), dout, n * 8, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(f.data(), dfirst, n * 4, cudaMemcpyDeviceToHost));
  phase_end();
  const Bound b = op_bound(OP);
  for (int i = 0; i < n; ++i) {
    if (i % 13) continue;  // a sample, spread over every lane and warp
    const double r0 = op_ref(OP, op_arg(OP, i, 0), op_arg2(i, 0));
    within(op_name(OP), i, f[i], r0, b.rel * std::fabs(r0) + b.abs);
    double s = 0, bound = 0, mag = 0;
    for (int k = 0; k < iters; ++k) {
      const double r = op_ref(OP, op_arg(OP, i, k), op_arg2(i, k));
      s += r;
      mag += std::fabs(r);
      bound += b.rel * std::fabs(r) + b.abs;
    }
    within(op_name(OP), 100000 + i, h[i], s, bound + mag * pow2(-24) * kRound);
  }
  CK(cudaFree(dout));
  CK(cudaFree(dfirst));
  return g_bad;
}
static int w_rcp() { return run_op<RCP>(); }
static int w_rsqrt() { return run_op<RSQRT>(); }
static int w_sqrt() { return run_op<SQRT>(); }
static int w_ex2() { return run_op<EX2>(); }
static int w_lg2() { return run_op<LG2>(); }
static int w_sin() { return run_op<SIN>(); }
static int w_cos() { return run_op<COS>(); }
static int w_tanh() { return run_op<TANH>(); }
static int w_fdiv() { return run_op<FDIV>(); }

// ---- an ML-like mix ----------------------------------------------------------------------------------------------
// One wmma f16 tile per warp, then per step an activation-like epilogue on every accumulator element, all in one kernel:
//   s = A*B (one wmma, accumulator starts at 0)          tensor core
//   x = s * f_k / 64, f_k in {0.5, 0.75, 1.0, 1.25}       f32
//   y = ex2(-x);  z = y * rcp(1 + y)                      MUFU ex2 and rcp
//   h = f16(z);  o = hfma2(h, 2, 0.25)                    f32 -> f16, packed HFMA2
//   acc += f32(bf16(o))                                   f32 -> bf16 -> f32
// s is exact (a sum of 16 products with 14 fractional bits, under 2^6, fits f32), so only the epilogue is approximate.
// Bound per step: f16 rounding of z (2^-11 * 0.5) doubled by the fma, the fma's own rounding (2^-11 * 1.25), bf16 rounding
// of o (2^-8 * 1.25), and 1e-5 for the ex2/rcp approximations, summed: 4.2e-3; per run iters times that, plus the f32 sum.
static const float kMixF[4] = {0.5f, 0.75f, 1.0f, 1.25f};
static const double kMixStepBound = 5e-3;
__global__ void k_ml_mix(const half* A, const half* B, float* out, int iters) {
  const int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc, fe;
  wmma::load_matrix_sync(fa, A + w * 256, 16);
  wmma::load_matrix_sync(fb, B + w * 256, 16);
  wmma::fill_fragment(fe, 0.0f);
  const half2 two = __floats2half2_rn(2.0f, 2.0f), quarter = __floats2half2_rn(0.25f, 0.25f);
  const float f[4] = {0.5f, 0.75f, 1.0f, 1.25f};
  for (int k = 0; k < iters; ++k) {
    wmma::fill_fragment(fc, 0.0f);
    wmma::mma_sync(fc, fa, fb, fc);
    const float fk = f[k & 3] * (1.0f / 64.0f);
    for (int t = 0; t < fc.num_elements; ++t) {
      const float x = fc.x[t] * fk;
      float y, d;
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(-x));
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(d) : "f"(1.0f + y));
      const half h = __float2half_rn(y * d);
      const half2 o = __hfma2(__half2half2(h), two, quarter);
      fe.x[t] += __bfloat162float(__float2bfloat16_rn(__low2float(o)));
    }
  }
  wmma::store_matrix_sync(out + w * 256, fe, 16, wmma::mem_row_major);
}
static int w_ml_mix() {
  const int blocks = 8, threads = 128, warps = blocks * threads / 32;
  const int iters = pick(60, 15000);
  std::vector<half> hA(warps * 256), hB(warps * 256);
  for (int w = 0; w < warps; ++w)
    for (int r = 0; r < 16; ++r)
      for (int c = 0; c < 16; ++c) {
        hA[w * 256 + r * 16 + c] = __float2half(t_val(w, r, c, 0));
        hB[w * 256 + c * 16 + r] = __float2half(t_val(w, r, c, 1));
      }
  half *dA, *dB;
  float* dO;
  CK(cudaMalloc(&dA, hA.size() * 2));
  CK(cudaMalloc(&dB, hB.size() * 2));
  CK(cudaMalloc(&dO, warps * 256 * 4));
  CK(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));
  phase_begin();
  k_ml_mix<<<blocks, threads>>>(dA, dB, dO, iters);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  std::vector<float> h(warps * 256);
  CK(cudaMemcpy(h.data(), dO, h.size() * 4, cudaMemcpyDeviceToHost));
  phase_end();
  for (int w = 0; w < warps; ++w)
    for (int r = 0; r < 16; ++r)
      for (int c = 0; c < 16; ++c) {
        if ((w * 256 + r * 16 + c) % 13) continue;
        double s = 0;
        for (int k = 0; k < 16; ++k) s += double(t_val(w, r, k, 0)) * double(t_val(w, k, c, 1));
        double want = 0;
        for (int k = 0; k < iters; ++k) {
          const double x = s * kMixF[k & 3] / 64.0;
          const double y = std::exp2(-x);
          want += 2.0 * (y / (1.0 + y)) + 0.25;
        }
        within("ml_mix", w * 256 + r * 16 + c, h[w * 256 + r * 16 + c], want, iters * kMixStepBound + want * iters * pow2(-24));
      }
  CK(cudaFree(dA));
  CK(cudaFree(dB));
  CK(cudaFree(dO));
  return g_bad;
}

struct Entry {
  const char* name;
  int (*fn)();
};
static const Entry kWorkloads[] = {
    {"wmma_f16", w_wmma_f16}, {"wmma_bf16", w_wmma_bf16}, {"wmma_tf32", w_wmma_tf32}, {"mma_f16", w_mma_f16},
    {"mma_bf16", w_mma_bf16}, {"mma_tf32", w_mma_tf32},   {"hfma2_f16", w_hfma2_f16}, {"hfma2_bf16", w_hfma2_bf16},
    {"cvt", w_cvt},           {"rcp", w_rcp},             {"rsqrt", w_rsqrt},         {"sqrt", w_sqrt},
    {"ex2", w_ex2},           {"lg2", w_lg2},             {"sin", w_sin},             {"cos", w_cos},
    {"tanh", w_tanh},         {"fdiv", w_fdiv},           {"ml_mix", w_ml_mix},
};

int main(int argc, char** argv) {
  if (argc >= 2 && std::strcmp(argv[1], "--list") == 0) {
    for (const Entry& e : kWorkloads) std::printf("%s\n", e.name);
    return 0;
  }
  if (argc != 3 || (std::strcmp(argv[2], "quick") && std::strcmp(argv[2], "full"))) {
    std::fprintf(stderr, "usage: %s <workload> <quick|full>   (or --list)\n", argv[0]);
    return 2;
  }
  g_full = std::strcmp(argv[2], "full") == 0;
  if (const char* s = std::getenv("BENCH_TURBO_SCALE")) {
    const double v = std::atof(s);
    if (v > 0) g_scale = v;
  }
  for (const Entry& e : kWorkloads) {
    if (std::strcmp(e.name, argv[1])) continue;
    const int rc = e.fn();
    if (rc || g_bad) {
      std::printf("FAIL %s\n", e.name);
      return 1;
    }
    std::printf("BENCH workload=%s size=%s device_cpu_s=%.6f device_wall_s=%.6f units=0 unit=none worst_err_over_bound=%.4f\n",
                e.name, argv[2], g_phase.cpu, g_phase.wall, g_worst);
    std::printf("PASS\n");
    return 0;
  }
  std::fprintf(stderr, "unknown workload '%s' (try --list)\n", argv[1]);
  return 2;
}
