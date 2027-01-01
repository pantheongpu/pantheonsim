// Turbo mode, round 17 (docs/ergo-cardops.md): more kernels the host GPU runs for the library shims and for one recognised kernel pattern, on memory the card
// keeps (patch 0029's write watch). Loaded by src/runtime/host_gpu_cardops.inc; the simulator never runs them.
//
//   vgpu_card_sdpa_<f16|bf16>   scaled-dot-product attention for the cuDNN shim (patch 0026's shapes): one block per query row, K and V read where the program's
//                               key/value cache lies, Q and the result in a scratch buffer of the card. f32 dot products, the softmax in double, each probability
//                               rounded to the 16-bit type (as the host paths round it), f32 products with V summed in double.
//   vgpu_card_sums_<t|n>_<f16|bf16>   the sums of a matrix product with 16-bit operands, as f32, into the scratch buffer (cuBLASLt: the shim's epilogue runs on
//                               the host on these sums, as it does on the host path's).
//   vgpu_card_fp4_gemv          the MXFP4 dequantise-and-multiply decode kernel (tools/bench/kernels/bench_fp4.cu, mxfp4_gemv) with the E2M1 conversion as a
//                               table, for cards that have no such instruction: the same operations in the same order, so the same bits.
// The order of the sums in the first two is these kernels' own: turbo allows last-bit differences (docs/modes.md). The same inputs give the same bits each run.
//
// Built to PTX by hand and kept as text (src/runtime/host_gpu_ops_ptx.inc): tools/card-ops/regen.sh.
#include <cuda_fp16.h>

typedef unsigned short u16;

struct F16 {
  static __device__ __forceinline__ float load(u16 v) { __half_raw r; r.x = v; return __half2float(__half(r)); }
  static __device__ __forceinline__ float round_io(float f) { return __half2float(__float2half(f)); }
};
struct BF16 {
  static __device__ __forceinline__ float load(u16 v) { return __uint_as_float(static_cast<unsigned>(v) << 16); }
  static __device__ __forceinline__ float round_io(float f) {   // to nearest even
    unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return f;
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
  }
};

// ---- attention ------------------------------------------------------------------------------------------------------------------------------------------
// Row r = (batch b, query head h, query position i) is block r. Keys [c0, c1) are the ones any row keeps; row i keeps keys rows[2 i] to rows[2 i + 1]
// (has_rows) or all of them. P holds (c1 - c0) floats per row (scores, then probabilities), O holds Dv floats per row. flag[0] is set when a result is not finite
// (the caller then computes the operation on the host).
#define ST 256
template <class T>
__device__ __forceinline__ void sdpa(const u16* K, const u16* V, const float* Q, const int* rows, float* P, float* O, int* flag, long long nrows, int Hq, int Sq, int D, int Dv,
                                     int gk, int gv, long long ks0, long long ks1, long long ks2, long long vs0, long long vs1, long long vs2, int c0, int c1, double scale, int has_rows) {
  __shared__ double red[ST];
  __shared__ float part[8][ST];
  const long long row = blockIdx.x + static_cast<long long>(blockIdx.y) * gridDim.x;
  if (row >= nrows) return;
  const int t = threadIdx.x;
  const int i = static_cast<int>(row % Sq), h = static_cast<int>((row / Sq) % Hq);
  const long long b = row / (static_cast<long long>(Sq) * Hq);
  const int lo = has_rows ? rows[2 * i] : c0, hi = has_rows ? rows[2 * i + 1] : c1 - 1;
  const float* q = Q + row * D;
  float* p = P + row * (c1 - c0) - c0;
  const u16* kb = K + b * ks0 + static_cast<long long>(h / gk) * ks1;
  const u16* vb = V + b * vs0 + static_cast<long long>(h / gv) * vs1;
  float mx = -INFINITY;
  for (int j = lo + t; j <= hi; j += ST) {
    const u16* kr = kb + static_cast<long long>(j) * ks2;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int e = 0;
    for (; e + 4 <= D; e += 4) {
      a0 = fmaf(q[e], T::load(kr[e]), a0);
      a1 = fmaf(q[e + 1], T::load(kr[e + 1]), a1);
      a2 = fmaf(q[e + 2], T::load(kr[e + 2]), a2);
      a3 = fmaf(q[e + 3], T::load(kr[e + 3]), a3);
    }
    for (; e < D; ++e) a0 = fmaf(q[e], T::load(kr[e]), a0);
    const float s = static_cast<float>(static_cast<double>((a0 + a1) + (a2 + a3)) * scale);
    p[j] = s;
    mx = fmaxf(mx, s);
  }
  red[t] = mx;
  __syncthreads();
  for (int o = ST / 2; o > 0; o >>= 1) {
    if (t < o) red[t] = fmax(red[t], red[t + o]);
    __syncthreads();
  }
  const double m = red[0];
  __syncthreads();
  double z = 0.0;
  for (int j = lo + t; j <= hi; j += ST) z += exp(static_cast<double>(p[j]) - m);
  red[t] = z;
  __syncthreads();
  for (int o = ST / 2; o > 0; o >>= 1) {
    if (t < o) red[t] = red[t] + red[t + o];
    __syncthreads();
  }
  const double Z = red[0];
  for (int j = lo + t; j <= hi; j += ST) p[j] = T::round_io(static_cast<float>(exp(static_cast<double>(p[j]) - m) / Z));
  for (int e0 = 0; e0 < Dv; e0 += 8) {
    const int ne = min(8, Dv - e0);
    float acc[8];
    for (int x = 0; x < 8; ++x) acc[x] = 0.0f;
    for (int j = lo + t; j <= hi; j += ST) {
      const float pj = p[j];
      const u16* vr = vb + static_cast<long long>(j) * vs2 + e0;
      for (int x = 0; x < ne; ++x) acc[x] = fmaf(pj, T::load(vr[x]), acc[x]);
    }
    for (int x = 0; x < 8; ++x) part[x][t] = acc[x];
    __syncthreads();
    if (t < ne) {
      double s = 0.0;
      for (int x = 0; x < ST; ++x) s += static_cast<double>(part[t][x]);
      const float r = static_cast<float>(s);
      O[row * Dv + e0 + t] = r;
      if (!isfinite(r)) flag[0] = 1;
    }
    __syncthreads();
  }
}

// ---- the sums of a product --------------------------------------------------------------------------------------------------------------------------------
// O[i + j m] = sum over p of op(A)(i, p) op(B)(p, j), f32. The shapes are those of patch 0029's product kernels (tools/card-gemm/host_gpu_gemm.cu).
#define JB 8
#define TT 128
template <class T>
__device__ __forceinline__ void sums_t(const u16* A, const u16* B, float* O, int m, int n, int k, long long lda, long long ldb, int tb) {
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
    O[i + static_cast<long long>(j0 + t) * m] = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
  }
}
#define NR 16
#define NQ 16
template <class T>
__device__ __forceinline__ void sums_n(const u16* A, const u16* B, float* O, int m, int n, int k, long long lda, long long ldb, int tb) {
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
    O[i + static_cast<long long>(j0 + q) * m] = (s[0] + s[1]) + (s[2] + s[3]);
  }
}

// ---- MXFP4 decode ---------------------------------------------------------------------------------------------------------------------------------------
// mxfp4_gemv of tools/bench/kernels/bench_fp4.cu, statement for statement, with the conversion of a byte (two E2M1 values, low nibble first) read from a table:
// an E2M1 value is exact in f16 and in f32, so the table holds what cvt.rn.f16x2.e2m1x2 followed by cvt.f32.f16 gives.
__device__ __forceinline__ float e2m1(unsigned nib) {
  const unsigned mag = nib & 7u;
  // 0, 0.5, 1, 1.5, 2, 3, 4, 6
  const unsigned bits = mag == 0 ? 0u : mag == 1 ? 0x3f000000u : mag == 2 ? 0x3f800000u : mag == 3 ? 0x3fc00000u : mag == 4 ? 0x40000000u : mag == 5 ? 0x40400000u : mag == 6 ? 0x40800000u : 0x40c00000u;
  return __uint_as_float(bits | ((nib & 8u) << 28));
}

extern "C" {
__global__ void vgpu_card_fp4_gemv(const unsigned char* __restrict__ W, const unsigned char* __restrict__ S, const u16* __restrict__ x, float* __restrict__ y, int N, int K) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.x * (blockDim.x >> 5) + warp;
  if (row >= N) return;
  const int nb = K >> 5;
  const uint4* wrow = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * (K >> 1));
  const unsigned char* srow = S + static_cast<size_t>(row) * nb;
  float acc = 0.f;
  for (int b = lane; b < nb; b += 32) {
    const uint4 w = wrow[b];
    const float sc = __uint_as_float(static_cast<unsigned>(srow[b]) << 23);
    const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<size_t>(b) * 32);
    const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    const unsigned ww[4] = {w.x, w.y, w.z, w.w};
    const unsigned xx[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w, x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const unsigned byte = (ww[i] >> (8 * j)) & 0xFF;
        const unsigned xv = xx[i * 4 + j];
        s = fmaf(e2m1(byte & 15u), __uint_as_float(xv << 16), s);
        s = fmaf(e2m1(byte >> 4), __uint_as_float(xv & 0xFFFF0000u), s);
      }
    }
    acc = fmaf(s, sc, acc);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
  if (lane == 0) y[row] = acc;
}

#define SDPA_PARAMS const u16* K, const u16* V, const float* Q, const int* rows, float* P, float* O, int* flag, long long nrows, int Hq, int Sq, int D, int Dv, int gk, int gv, \
                    long long ks0, long long ks1, long long ks2, long long vs0, long long vs1, long long vs2, int c0, int c1, double scale, int has_rows
#define SDPA_ARGS K, V, Q, rows, P, O, flag, nrows, Hq, Sq, D, Dv, gk, gv, ks0, ks1, ks2, vs0, vs1, vs2, c0, c1, scale, has_rows
__global__ void vgpu_card_sdpa_f16(SDPA_PARAMS) { sdpa<F16>(SDPA_ARGS); }
__global__ void vgpu_card_sdpa_bf16(SDPA_PARAMS) { sdpa<BF16>(SDPA_ARGS); }
#define SUMS_PARAMS const u16* A, const u16* B, float* O, int m, int n, int k, long long lda, long long ldb, int tb
__global__ void vgpu_card_sums_t_f16(SUMS_PARAMS) { sums_t<F16>(A, B, O, m, n, k, lda, ldb, tb); }
__global__ void vgpu_card_sums_t_bf16(SUMS_PARAMS) { sums_t<BF16>(A, B, O, m, n, k, lda, ldb, tb); }
__global__ void vgpu_card_sums_n_f16(SUMS_PARAMS) { sums_n<F16>(A, B, O, m, n, k, lda, ldb, tb); }
__global__ void vgpu_card_sums_n_bf16(SUMS_PARAMS) { sums_n<BF16>(A, B, O, m, n, k, lda, ldb, tb); }
}
