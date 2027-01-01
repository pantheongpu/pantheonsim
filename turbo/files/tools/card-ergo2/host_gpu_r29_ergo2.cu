// Turbo mode with a host GPU, round 29 part D (patch 0094, docs/ergo2-r29.md, VGPU_HOST_GPU_ERGO2): attention for the cuDNN shim on the card, on the program's
// own device memory: Q, K and V are read where the program keeps them (the card's window of the simulator's addresses) and the result is written there, as a
// launch of the program's would, so nothing comes to the host and nothing is pushed back after it. Loaded by src/runtime/host_gpu_r29_ergo2_members.inc;
// the simulator never runs these kernels.
//
// Patch 0034's kernel (tools/card-ops/host_gpu_ops.cu, vgpu_card_sdpa_*) gives each query row one block and works the softmax and the sums in double: a decode
// step of Ergo's global layer (64 rows over 32768 keys) kept 64 of the RTX PRO 6000's 188 SMs busy in double-precision arithmetic for 7 ms. These split the
// keys of a row over several blocks (the split-K form of "flash decoding") and work in float:
//   1. vgpu_r29_sdpa_scores_<t>  block (row, split): the scaled scores of its keys into P, and their largest into MX[row, split];
//   2. vgpu_r29_sdpa_sums        block (row, split): m = max over MX[row, *], Z[row, split] = sum of exp(score - m) over its keys;
//   3. vgpu_r29_sdpa_pv_<t>      block (row, split): Zr = sum over Z[row, *] (double, in split order), each probability exp(score - m) / Zr rounded to the
//                                16-bit type (as patch 0034's kernel and the host paths round it), times V, summed per output element into PO[row, split];
//   4. vgpu_r29_sdpa_out_<t>     block row: the sum over the splits (double, in split order) rounded to the 16-bit type, into O.
// And vgpu_r29_gemm_<t|n>_<f16|bf16>_f32, patch 0060's held product kernels with a float result (end of this file).
// Every sum has a fixed order (a lane's elements, then a fixed shuffle tree, then the warps in order; the splits in order), so the same inputs give the same
// bits on every run; the order is these kernels' own, which turbo allows (docs/modes.md). A row whose keys are all outside its range gets 0 (cuDNN's rows that
// keep no key are not asked here: the shim's plan_sdpa_window refuses them).
//
// Built to PTX by hand and kept as text (src/runtime/host_gpu_r29_ergo2_ptx.inc): tools/card-ergo2/regen.sh.
#include <cuda_fp16.h>

typedef unsigned short u16;

struct F16 {
  static __device__ __forceinline__ float load(u16 v) { __half_raw r; r.x = v; return __half2float(__half(r)); }
  static __device__ __forceinline__ float round_io(float f) { return __half2float(__float2half(f)); }
  static __device__ __forceinline__ u16 store(float f) { return static_cast<__half_raw>(__float2half(f)).x; }
};
struct BF16 {
  static __device__ __forceinline__ float load(u16 v) { return __uint_as_float(static_cast<unsigned>(v) << 16); }
  static __device__ __forceinline__ float round_io(float f) {   // to nearest even
    unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return f;
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
  }
  static __device__ __forceinline__ u16 store(float f) {   // to nearest even; a NaN stays a quiet NaN
    unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<u16>(0x7fc0u | ((u >> 16) & 0x8000u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<u16>(u >> 16);
  }
};

#define NT 128          // threads per block
#define NW (NT / 32)    // warps per block
#define DMAX 256        // the largest head dimension (D and Dv) these take

// The geometry every kernel shares. Row r is (batch b, query head h, query position i), i fastest. Strides are in elements. Keys [c0, c1) are the ones any row
// keeps; row i keeps [lo, hi] (has_rows: rows[2 i], rows[2 i + 1]; else [c0, c1 - 1]). Split s of a row covers keys [c0 + s len, c0 + (s + 1) len).
struct Geo {
  long long nrows;
  int Hq, Sq, D, Dv, gk, gv;
  long long qs0, qs1, qs2, qs3, ks0, ks1, ks2, vs0, vs1, vs2, os0, os1, os2, os3;
  int c0, c1, has_rows, nsplit, len;
  double scale;
};
struct Row {
  long long b;
  int h, i, lo, hi;   // [lo, hi]: this split's keys of the row (lo > hi: none)
};
__device__ __forceinline__ Row row_of(const Geo& g, const int* rows, long long r, int s) {
  Row x;
  x.i = static_cast<int>(r % g.Sq);
  x.h = static_cast<int>((r / g.Sq) % g.Hq);
  x.b = r / (static_cast<long long>(g.Sq) * g.Hq);
  const int rlo = g.has_rows ? rows[2 * x.i] : g.c0, rhi = g.has_rows ? rows[2 * x.i + 1] : g.c1 - 1;
  const int slo = g.c0 + s * g.len, shi = min(g.c1, slo + g.len) - 1;
  x.lo = max(rlo, slo);
  x.hi = min(rhi, shi);
  return x;
}
__device__ __forceinline__ float split_max(const Geo& g, const float* MX, long long r) {
  float m = -INFINITY;
  for (int s = 0; s < g.nsplit; ++s) m = fmaxf(m, MX[r * g.nsplit + s]);
  return m;
}

// ---- 1. scores ------------------------------------------------------------------------------------------------------------------------------------------
template <class T>
__device__ __forceinline__ void scores(const u16* Q, const u16* K, const int* rows, float* P, float* MX, Geo g) {
  __shared__ float q[DMAX];
  __shared__ float wmax[NW];
  const long long r = blockIdx.x;
  const int s = blockIdx.y, t = threadIdx.x, w = t >> 5, lane = t & 31;
  if (r >= g.nrows) return;
  const Row x = row_of(g, rows, r, s);
  const u16* qr = Q + x.b * g.qs0 + static_cast<long long>(x.h) * g.qs1 + static_cast<long long>(x.i) * g.qs2;
  for (int e = t; e < g.D; e += NT) q[e] = T::load(qr[static_cast<long long>(e) * g.qs3]);
  __syncthreads();
  const u16* kb = K + x.b * g.ks0 + static_cast<long long>(x.h / g.gk) * g.ks1;
  float* p = P + r * static_cast<long long>(g.c1 - g.c0) - g.c0;
  float mx = -INFINITY;
  for (int j = x.lo + w; j <= x.hi; j += NW) {   // a warp per key: lane l takes elements l, l + 32, ... (neighbouring lanes read neighbouring elements)
    const u16* kr = kb + static_cast<long long>(j) * g.ks2;
    float a = 0.0f;
    for (int e = lane; e < g.D; e += 32) a = fmaf(q[e], T::load(kr[e]), a);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xFFFFFFFFu, a, o);
    const float sc = static_cast<float>(static_cast<double>(a) * g.scale);
    if (lane == 0) p[j] = sc;
    mx = fmaxf(mx, sc);
  }
  if (lane == 0) wmax[w] = mx;
  __syncthreads();
  if (t == 0) {
    float m = -INFINITY;
    for (int i = 0; i < NW; ++i) m = fmaxf(m, wmax[i]);
    MX[r * g.nsplit + s] = m;
  }
}

// ---- 2. the sums of the exponentials ------------------------------------------------------------------------------------------------------------------
extern "C" __global__ void vgpu_r29_sdpa_sums(const int* rows, const float* P, const float* MX, float* Z, Geo g) {
  __shared__ float part[NT];
  const long long r = blockIdx.x;
  const int s = blockIdx.y, t = threadIdx.x;
  if (r >= g.nrows) return;
  const Row x = row_of(g, rows, r, s);
  const float m = split_max(g, MX, r);
  const float* p = P + r * static_cast<long long>(g.c1 - g.c0) - g.c0;
  float z = 0.0f;
  if (m != -INFINITY)
    for (int j = x.lo + t; j <= x.hi; j += NT) z += expf(p[j] - m);
  part[t] = z;
  __syncthreads();
  for (int o = NT / 2; o > 0; o >>= 1) {
    if (t < o) part[t] += part[t + o];
    __syncthreads();
  }
  if (t == 0) Z[r * g.nsplit + s] = part[0];
}

// ---- 3. probabilities times V -------------------------------------------------------------------------------------------------------------------------
template <class T>
__device__ __forceinline__ void pv(const u16* V, const int* rows, const float* P, const float* MX, const float* Z, float* PO, Geo g) {
  __shared__ float pt[NT];
  const long long r = blockIdx.x;
  const int s = blockIdx.y, t = threadIdx.x;
  if (r >= g.nrows) return;
  const Row x = row_of(g, rows, r, s);
  const float m = split_max(g, MX, r);
  double zr = 0.0;
  for (int i = 0; i < g.nsplit; ++i) zr += static_cast<double>(Z[r * g.nsplit + i]);
  const float zf = static_cast<float>(zr);
  const float* p = P + r * static_cast<long long>(g.c1 - g.c0) - g.c0;
  const u16* vb = V + x.b * g.vs0 + static_cast<long long>(x.h / g.gv) * g.vs1;
  float acc[DMAX / NT];
#pragma unroll
  for (int q = 0; q < DMAX / NT; ++q) acc[q] = 0.0f;
  for (int j0 = x.lo; j0 <= x.hi; j0 += NT) {   // a tile of NT keys: each thread makes one probability, then every thread uses all of them
    const int n = min(NT, x.hi - j0 + 1);
    __syncthreads();
    if (t < n) pt[t] = m == -INFINITY ? 0.0f : T::round_io(expf(p[j0 + t] - m) / zf);
    __syncthreads();
    for (int jj = 0; jj < n; ++jj) {
      const u16* vr = vb + static_cast<long long>(j0 + jj) * g.vs2;
      const float pj = pt[jj];
#pragma unroll
      for (int q = 0; q < DMAX / NT; ++q) {
        const int e = t + q * NT;
        if (e < g.Dv) acc[q] = fmaf(pj, T::load(vr[e]), acc[q]);
      }
    }
  }
  float* po = PO + (r * g.nsplit + s) * static_cast<long long>(g.Dv);
#pragma unroll
  for (int q = 0; q < DMAX / NT; ++q) {
    const int e = t + q * NT;
    if (e < g.Dv) po[e] = acc[q];
  }
}

// ---- 4. the splits summed, into the program's output --------------------------------------------------------------------------------------------------
template <class T>
__device__ __forceinline__ void out(const float* PO, u16* O, Geo g) {
  const long long r = blockIdx.x;
  if (r >= g.nrows) return;
  const int i = static_cast<int>(r % g.Sq), h = static_cast<int>((r / g.Sq) % g.Hq);
  const long long b = r / (static_cast<long long>(g.Sq) * g.Hq);
  u16* o = O + b * g.os0 + static_cast<long long>(h) * g.os1 + static_cast<long long>(i) * g.os2;
  for (int e = threadIdx.x; e < g.Dv; e += NT) {
    double a = 0.0;
    for (int s = 0; s < g.nsplit; ++s) a += static_cast<double>(PO[(r * g.nsplit + s) * static_cast<long long>(g.Dv) + e]);
    o[static_cast<long long>(e) * g.os3] = T::store(static_cast<float>(a));
  }
}

extern "C" {
__global__ void vgpu_r29_sdpa_scores_f16(const u16* Q, const u16* K, const int* rows, float* P, float* MX, Geo g) { scores<F16>(Q, K, rows, P, MX, g); }
__global__ void vgpu_r29_sdpa_scores_bf16(const u16* Q, const u16* K, const int* rows, float* P, float* MX, Geo g) { scores<BF16>(Q, K, rows, P, MX, g); }
__global__ void vgpu_r29_sdpa_pv_f16(const u16* V, const int* rows, const float* P, const float* MX, const float* Z, float* PO, Geo g) { pv<F16>(V, rows, P, MX, Z, PO, g); }
__global__ void vgpu_r29_sdpa_pv_bf16(const u16* V, const int* rows, const float* P, const float* MX, const float* Z, float* PO, Geo g) { pv<BF16>(V, rows, P, MX, Z, PO, g); }
__global__ void vgpu_r29_sdpa_out_f16(const float* PO, u16* O, Geo g) { out<F16>(PO, O, g); }
__global__ void vgpu_r29_sdpa_out_bf16(const float* PO, u16* O, Geo g) { out<BF16>(PO, O, g); }
}

// ---- the router's product: a cublasGemmEx with 16-bit operands and a float result ------------------------------------------------------------------
// Patch 0060's held product (tools/card-gemm/host_gpu_gemm.cu) writes its result in the operands' 16-bit type only; Ergo's router GEMV (bf16 weights and
// activations, float logits) went to the shim's CPU path, which brought its 4 MiB operator back from the card every layer. These are the same kernels with
// the result kept in float: f32 accumulation, the same order of the sums (strided partial sums, then a fixed tree), no rounding at the end.
#define JB 8
#define TT 128
#define NR 16
#define NQ 16
template <class T>
__device__ __forceinline__ void gemm_t32(const u16* A, const u16* B, float* C, int m, int n, int k, long long lda, long long ldb, long long ldc, int tb, float alpha, float beta) {
  __shared__ float part[JB][TT];
  const int i = blockIdx.x, j0 = blockIdx.y * JB, t = threadIdx.x;
  const int nj = min(JB, n - j0);
  float acc[JB];
  for (int j = 0; j < JB; ++j) acc[j] = 0.0f;
  const u16* a = A + static_cast<long long>(i) * lda;
  for (int p = t; p < k; p += TT) {
    const float av = T::load(a[p]);
    for (int j = 0; j < nj; ++j) {
      const u16 bv = tb ? B[(j0 + j) + static_cast<long long>(p) * ldb] : B[p + static_cast<long long>(j0 + j) * ldb];
      acc[j] = fmaf(av, T::load(bv), acc[j]);
    }
  }
  for (int j = 0; j < JB; ++j) part[j][t] = acc[j];
  __syncthreads();
  if (t < nj) {
    float s[8];
    for (int q = 0; q < 8; ++q) s[q] = 0.0f;
    for (int q = 0; q < TT; ++q) s[q & 7] += part[t][q];
    const float sum = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    float* c = C + i + static_cast<long long>(j0 + t) * ldc;
    *c = beta == 0.0f ? alpha * sum : alpha * sum + beta * *c;
  }
}
template <class T>
__device__ __forceinline__ void gemm_n32(const u16* A, const u16* B, float* C, int m, int n, int k, long long lda, long long ldb, long long ldc, int tb, float alpha, float beta) {
  __shared__ float part[JB][NR * NQ];
  const int t = threadIdx.x, r = t % NR, q = t / NR;
  const int i = blockIdx.x * NR + r, j0 = blockIdx.y * JB;
  const int nj = min(JB, n - j0);
  float acc[JB];
  for (int j = 0; j < JB; ++j) acc[j] = 0.0f;
  if (i < m) {
    for (int p = q; p < k; p += NQ) {
      const float av = T::load(A[i + static_cast<long long>(p) * lda]);
      for (int j = 0; j < nj; ++j) {
        const u16 bv = tb ? B[(j0 + j) + static_cast<long long>(p) * ldb] : B[p + static_cast<long long>(j0 + j) * ldb];
        acc[j] = fmaf(av, T::load(bv), acc[j]);
      }
    }
  }
  for (int j = 0; j < JB; ++j) part[j][t] = acc[j];
  __syncthreads();
  if (i < m && q < nj) {
    float s[4];
    for (int x = 0; x < 4; ++x) s[x] = 0.0f;
    for (int x = 0; x < NQ; ++x) s[x & 3] += part[q][r + x * NR];
    const float sum = (s[0] + s[1]) + (s[2] + s[3]);
    float* c = C + i + static_cast<long long>(j0 + q) * ldc;
    *c = beta == 0.0f ? alpha * sum : alpha * sum + beta * *c;
  }
}
#define GEMM32_PARAMS const u16* A, const u16* B, float* C, int m, int n, int k, long long lda, long long ldb, long long ldc, int tb, float alpha, float beta
#define GEMM32_ARGS A, B, C, m, n, k, lda, ldb, ldc, tb, alpha, beta
extern "C" {
__global__ void vgpu_r29_gemm_t_f16_f32(GEMM32_PARAMS) { gemm_t32<F16>(GEMM32_ARGS); }
__global__ void vgpu_r29_gemm_t_bf16_f32(GEMM32_PARAMS) { gemm_t32<BF16>(GEMM32_ARGS); }
__global__ void vgpu_r29_gemm_n_f16_f32(GEMM32_PARAMS) { gemm_n32<F16>(GEMM32_ARGS); }
__global__ void vgpu_r29_gemm_n_bf16_f32(GEMM32_PARAMS) { gemm_n32<BF16>(GEMM32_ARGS); }
}
