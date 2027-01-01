// Turbo mode, round 15 (docs/ergo-card.md): the kernels the host GPU runs for a cublasGemmEx with half or bfloat16 operands that the cuBLAS shim hands to the
// card (src/runtime/host_gpu.cpp, Runtime::card_gemm). C = alpha * op(A) * op(B) + beta * C, column-major, f32 accumulation, one rounding to the 16-bit
// format at the end. The order of the sum is this kernel's own (strided partial sums, then a fixed tree): turbo allows last-bit differences from the
// simulator's order (docs/modes.md). The same inputs give the same bits on every run.
//
// Built to PTX once, by hand, and kept as text (src/runtime/host_gpu_gemm_ptx.inc): tools/card-gemm/regen.sh. The simulator never runs these kernels.
#include <cuda_fp16.h>

#define JB 8      // columns of C per block
#define TT 128    // threads per block

typedef unsigned short u16;

struct F16 {
  static __device__ __forceinline__ float load(u16 v) { __half_raw r; r.x = v; return __half2float(__half(r)); }
  static __device__ __forceinline__ u16 store(float f) { return static_cast<__half_raw>(__float2half(f)).x; }
};
struct BF16 {
  static __device__ __forceinline__ float load(u16 v) { return __uint_as_float(static_cast<unsigned>(v) << 16); }
  static __device__ __forceinline__ u16 store(float f) {   // round to nearest even; a NaN stays a quiet NaN
    unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<u16>(0x7fc0u | ((u >> 16) & 0x8000u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<u16>(u >> 16);
  }
};

// op(A) = A^T: row i of op(A) is column i of A, contiguous. One block per (row i, group of JB columns of C); its threads stride over p.
template <class T>
__device__ __forceinline__ void gemm_t(const u16* A, const u16* B, u16* C, int m, int n, int k, long long lda, long long ldb, long long ldc, int tb, float alpha, float beta) {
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
    u16* c = C + i + static_cast<long long>(j0 + t) * ldc;
    *c = T::store(beta == 0.0f ? alpha * sum : alpha * sum + beta * T::load(*c));
  }
}

// op(A) = A: element (i, p) is A[i + p * lda]. One block per (NR rows, group of JB columns); thread (r, q) takes row r and every NQ-th p from q, so the NR
// threads of one q read neighbouring elements. The NQ partial sums of a row are then added in a fixed order.
#define NR 16
#define NQ 16
template <class T>
__device__ __forceinline__ void gemm_n(const u16* A, const u16* B, u16* C, int m, int n, int k, long long lda, long long ldb, long long ldc, int tb, float alpha, float beta) {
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
  if (i < m && q < nj) {   // thread (r, q) finishes column j0 + q of its row
    float s[4];
    for (int x = 0; x < 4; ++x) s[x] = 0.0f;
    for (int x = 0; x < NQ; ++x) s[x & 3] += part[q][r + x * NR];
    const float sum = (s[0] + s[1]) + (s[2] + s[3]);
    u16* c = C + i + static_cast<long long>(j0 + q) * ldc;
    *c = T::store(beta == 0.0f ? alpha * sum : alpha * sum + beta * T::load(*c));
  }
}

extern "C" {
__global__ void vgpu_card_gemm_t_f16(const u16* A, const u16* B, u16* C, int m, int n, int k, long long lda, long long ldb, long long ldc, int tb, float alpha, float beta) { gemm_t<F16>(A, B, C, m, n, k, lda, ldb, ldc, tb, alpha, beta); }
__global__ void vgpu_card_gemm_t_bf16(const u16* A, const u16* B, u16* C, int m, int n, int k, long long lda, long long ldb, long long ldc, int tb, float alpha, float beta) { gemm_t<BF16>(A, B, C, m, n, k, lda, ldb, ldc, tb, alpha, beta); }
__global__ void vgpu_card_gemm_n_f16(const u16* A, const u16* B, u16* C, int m, int n, int k, long long lda, long long ldb, long long ldc, int tb, float alpha, float beta) { gemm_n<F16>(A, B, C, m, n, k, lda, ldb, ldc, tb, alpha, beta); }
__global__ void vgpu_card_gemm_n_bf16(const u16* A, const u16* B, u16* C, int m, int n, int k, long long lda, long long ldb, long long ldc, int tb, float alpha, float beta) { gemm_n<BF16>(A, B, C, m, n, k, lda, ldb, ldc, tb, alpha, beta); }
}
