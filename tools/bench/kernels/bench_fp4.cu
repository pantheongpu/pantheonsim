// MXFP4 dequantise-and-multiply, the way a model like Ergo would run it (round 13, workstream fp4).
//
// Weights are OCP MXFP4: E2M1 values (two per byte, low nibble first), one E8M0 scale (a power of two, 2^(s-127)) per block of 32 values along K.
// Activations are bf16. Two hand-written kernels:
//   gemv  decode shape, one token: y[n] = sum_k W[n][k] * x[k]. One warp per output row; a lane reads one 16-byte block (32 weights)
//         and its scale, converts each byte with `cvt.rn.f16x2.e2m1x2` (the sm_100a / sm_120a packed conversion), multiplies by
//         the bf16 activations in f32, scales the block sum by 2^(s-127) and accumulates; a shuffle tree finishes the row.
//   gemm  prefill shape, M tokens: Y[m][n] = sum_k X[m][k] * W[n][k]. A block dequantises a 64 x 64 weight tile to bf16 in shared memory
//         (exact: a value has two significant bits) and a warp multiplies it with `wmma` bf16 (m16n16k16) against the activation tile.
// Built for sm_120a (the Blackwell consumer profile `nvidia/rtx5090`, which has the e2m1 conversions).
//
// Usage: bench_fp4 gemv|gemm|unpack [quick|full [reps]]  (unpack: every byte value through the conversion, at all four byte positions, against the format). Self-checking against a double-precision host reference with the same dequantisation:
// prints `PASS` only when every checked output is within K * 2^-23 of the sum of absolute terms (the f32 accumulation bound), and
// `worst_err_over_bound=<x>` (0 = exact, 1 = at the bound). Same input every run (fixed seed), so two modes can be compared bit for bit
// through the printed `checksum=` (a hash of the raw output bytes).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>

using namespace nvcuda;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("FAIL: %s at line %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)

// ---- the E2M1 conversion, packed pair of nibbles -> f16x2 -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t e2m1x2_to_f16x2(uint32_t byte) {
  uint32_t r;
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM101_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM110_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
  asm("{ .reg .b8 c, d; .reg .b16 h; cvt.u16.u32 h, %1; mov.b16 {c, d}, h; cvt.rn.f16x2.e2m1x2 %0, c; }" : "=r"(r) : "r"(byte));
#else
  // table form for any other target (not used by the benchmark; keeps the file compiling elsewhere)
  const float t[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  float lo = t[byte & 7] * ((byte & 8) ? -1.f : 1.f), hi = t[(byte >> 4) & 7] * ((byte & 128) ? -1.f : 1.f);
  __half2 h = __floats2half2_rn(lo, hi);
  r = *reinterpret_cast<uint32_t*>(&h);
#endif
  return r;
}
__device__ __forceinline__ float2 f16x2_to_f32x2(uint32_t v) {
  float2 f;
  asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.f32.f16 %0, a; cvt.f32.f16 %1, b; }" : "=f"(f.x), "=f"(f.y) : "r"(v));
  return f;
}

// ---- every byte through the conversion ------------------------------------------------------------------------------------------------
__global__ void unpack_all(const uint32_t* __restrict__ in, uint32_t* __restrict__ out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint32_t w = in[i];
#pragma unroll
  for (int j = 0; j < 4; ++j) out[i * 4 + j] = e2m1x2_to_f16x2((w >> (8 * j)) & 0xFF);
}

// ---- decode: one warp per output row --------------------------------------------------------------------------------------------------
__global__ void mxfp4_gemv(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const __nv_bfloat16* __restrict__ x,
                           float* __restrict__ y, int N, int K) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.x * (blockDim.x >> 5) + warp;
  if (row >= N) return;
  const int nb = K >> 5;
  const uint4* wrow = reinterpret_cast<const uint4*>(W + (size_t)row * (K >> 1));
  const uint8_t* srow = S + (size_t)row * nb;
  float acc = 0.f;
  for (int b = lane; b < nb; b += 32) {
    const uint4 w = wrow[b];
    const float sc = __uint_as_float((uint32_t)srow[b] << 23);
    const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)b * 32);
    const uint4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
    const uint32_t xx[16] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w, x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 wf = f16x2_to_f32x2(e2m1x2_to_f16x2((ww[i] >> (8 * j)) & 0xFF));
        const uint32_t xv = xx[i * 4 + j];
        s = fmaf(wf.x, __uint_as_float(xv << 16), s);
        s = fmaf(wf.y, __uint_as_float(xv & 0xFFFF0000u), s);
      }
    }
    acc = fmaf(s, sc, acc);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
  if (lane == 0) y[row] = acc;
}

// ---- prefill: dequantise a weight tile to bf16, then wmma -----------------------------------------------------------------------------
constexpr int BM = 32, BN = 64, BK = 64, LD = BK + 8;
__global__ void mxfp4_gemm(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const __nv_bfloat16* __restrict__ X,
                           float* __restrict__ Y, int M, int N, int K) {
  __shared__ __align__(16) __nv_bfloat16 sW[BN * LD];
  __shared__ __align__(16) __nv_bfloat16 sX[BM * LD];
  const int t = threadIdx.x, warp = t >> 5;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int nb = K >> 5;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0, c1;
  wmma::fill_fragment(c0, 0.f);
  wmma::fill_fragment(c1, 0.f);
  const int mt = warp & 1, nt = (warp >> 1) * 2;
  for (int k0 = 0; k0 < K; k0 += BK) {
    {  // weights: thread t dequantises row n0 + t/2, block (k0/32 + t%2)
      const int n = t >> 1, kb = t & 1;
      const uint4 w = *reinterpret_cast<const uint4*>(W + (size_t)(n0 + n) * (K >> 1) + (size_t)(k0 >> 1) + kb * 16);
      const float sc = __uint_as_float((uint32_t)S[(size_t)(n0 + n) * nb + (k0 >> 5) + kb] << 23);
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      uint4* dst = reinterpret_cast<uint4*>(&sW[n * LD + kb * 32]);
#pragma unroll
      for (int g = 0; g < 4; ++g) {  // 8 values per uint4 = one word
        uint32_t o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 wf = f16x2_to_f32x2(e2m1x2_to_f16x2((ww[g] >> (8 * j)) & 0xFF));
          const __nv_bfloat162 p = __floats2bfloat162_rn(wf.x * sc, wf.y * sc);
          o[j] = *reinterpret_cast<const uint32_t*>(&p);
        }
        dst[g] = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
    for (int i = t; i < BM * BK / 8; i += 128) {  // activations: 32 x 64 bf16, 8 per uint4
      const int r = i >> 3, c = (i & 7) * 8;
      *reinterpret_cast<uint4*>(&sX[r * LD + c]) = *reinterpret_cast<const uint4*>(X + (size_t)(m0 + r) * K + k0 + c);
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b0, b1;
      wmma::load_matrix_sync(a, &sX[(mt * 16) * LD + kk], LD);
      wmma::load_matrix_sync(b0, &sW[((nt + 0) * 16) * LD + kk], LD);
      wmma::load_matrix_sync(b1, &sW[((nt + 1) * 16) * LD + kk], LD);
      wmma::mma_sync(c0, a, b0, c0);
      wmma::mma_sync(c1, a, b1, c1);
    }
    __syncthreads();
  }
  wmma::store_matrix_sync(Y + (size_t)(m0 + mt * 16) * N + n0 + (nt + 0) * 16, c0, N, wmma::mem_row_major);
  wmma::store_matrix_sync(Y + (size_t)(m0 + mt * 16) * N + n0 + (nt + 1) * 16, c1, N, wmma::mem_row_major);
}

// ---- host ---------------------------------------------------------------------------------------------------------------------------
static uint32_t rng_state = 0x1234567u;
static uint32_t rnd() { rng_state = rng_state * 1664525u + 1013904223u; return rng_state >> 8; }
static const float kE2M1[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
static float deq(uint32_t nib) { return (nib & 8 ? -1.f : 1.f) * kE2M1[nib & 7]; }
static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }  // inputs are made exactly representable

int main(int argc, char** argv) {
  const char* which = argc > 1 ? argv[1] : "gemv";
  const bool quick = argc > 2 && !std::strcmp(argv[2], "quick");
  if (!std::strcmp(which, "unpack")) {   // all 256 byte values at all four byte positions, against the format
    const int n = 4096;
    std::vector<uint32_t> in(n), out((size_t)n * 4);
    for (int i = 0; i < n; ++i) in[i] = (uint32_t)i * 2654435761u ^ ((uint32_t)i << 11);
    for (int b = 0; b < 256; ++b) in[b] = 0x01010101u * (uint32_t)b;   // every byte value, in all four positions
    uint32_t *di, *dout;
    CK(cudaMalloc(&di, n * 4)); CK(cudaMalloc(&dout, (size_t)n * 16));
    CK(cudaMemcpy(di, in.data(), n * 4, cudaMemcpyHostToDevice));
    unpack_all<<<n / 128, 128>>>(di, dout, n);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(out.data(), dout, (size_t)n * 16, cudaMemcpyDeviceToHost));
    static const uint16_t hb[8] = {0x0000, 0x3800, 0x3c00, 0x3e00, 0x4000, 0x4200, 0x4400, 0x4600};   // 0 .5 1 1.5 2 3 4 6 as binary16
    long bad = 0;
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < 4; ++j) {
        const uint32_t byte = (in[i] >> (8 * j)) & 0xFF;
        uint32_t want = 0;
        for (int k = 0; k < 2; ++k) { const uint32_t nib = (byte >> (4 * k)) & 15; want |= (uint32_t)(hb[nib & 7] | ((nib & 8) ? 0x8000 : 0)) << (16 * k); }
        const uint32_t got = out[(size_t)i * 4 + j];
        if (got != want) ++bad;
        h ^= got; h *= 1099511628211ull;
      }
    std::printf("unpack words=%d values=%d bad=%ld\nchecksum=%016llx kernel_s=0\n%s\n", n, n * 8, bad, (unsigned long long)h, bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
  }
  const bool gemv = !std::strcmp(which, "gemv");
  if (!gemv && std::strcmp(which, "gemm")) { std::printf("usage: bench_fp4 gemv|gemm|unpack [quick|full [reps]]\n"); return 2; }
  // Ergo shapes (hidden 8192, expert ff 4096) for the decode kernel; the prefill kernel uses a smaller tile of the same kind.
  const int M = gemv ? 1 : 128;
  const int N = gemv ? (quick ? 512 : 4096) : (quick ? 256 : 1024);
  const int K = gemv ? 8192 : 4096;
  const int reps = argc > 3 ? std::atoi(argv[3]) : (gemv ? (quick ? 1 : 4) : 1);

  std::vector<uint8_t> W((size_t)N * (K / 2)), S((size_t)N * (K / 32));
  std::vector<uint16_t> X((size_t)M * K);
  for (auto& b : W) b = (uint8_t)rnd();
  for (auto& s : S) s = (uint8_t)(120 + rnd() % 11);   // 2^-7 .. 2^3
  for (auto& v : X) v = f2bf((float)((int)(rnd() % 255) - 127) / 128.f);   // 8 significant bits at most: exact in bf16
  uint8_t *dW, *dS; __nv_bfloat16* dX; float* dY;
  CK(cudaMalloc(&dW, W.size())); CK(cudaMalloc(&dS, S.size())); CK(cudaMalloc(&dX, X.size() * 2)); CK(cudaMalloc(&dY, (size_t)M * N * 4));
  CK(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dS, S.data(), S.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dX, X.data(), X.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemset(dY, 0, (size_t)M * N * 4));
  const auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < reps; ++r) {
    if (gemv) mxfp4_gemv<<<N / 8, 256>>>(dW, dS, dX, dY, N, K);
    else mxfp4_gemm<<<dim3(N / BN, M / BM), 128>>>(dW, dS, dX, dY, M, N, K);
  }
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  const double kernel_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::vector<float> Y((size_t)M * N);
  CK(cudaMemcpy(Y.data(), dY, Y.size() * 4, cudaMemcpyDeviceToHost));

  // reference: same dequantisation, double accumulation; compare against K * 2^-23 of the sum of absolute terms
  double worst = 0; long bad = 0, checked = 0;
  std::vector<float> wrow(K);
  const int nstep = gemv ? 1 : 5;
  for (int n = 0; n < N; n += nstep) {
    for (int k = 0; k < K; ++k) {
      const uint8_t byte = W[(size_t)n * (K / 2) + k / 2];
      wrow[k] = deq((k & 1) ? (byte >> 4) : (byte & 15)) * std::ldexp(1.0f, (int)S[(size_t)n * (K / 32) + k / 32] - 127);
    }
    for (int m = 0; m < M; ++m) {
      double ref = 0, sa = 0;
      for (int k = 0; k < K; ++k) { const double p = (double)wrow[k] * bf2f(X[(size_t)m * K + k]); ref += p; sa += std::fabs(p); }
      const double bound = (double)K * std::ldexp(1.0, -23) * sa, err = std::fabs((double)Y[(size_t)m * N + n] - ref);
      const double r = bound > 0 ? err / bound : (err == 0 ? 0 : 1e9);
      if (!(r <= 1.0) || std::isnan(Y[(size_t)m * N + n])) ++bad;
      if (r > worst) worst = r;
      ++checked;
    }
  }
  uint64_t h = 1469598103934665603ull;   // FNV-1a over the raw output bytes
  const uint8_t* p = reinterpret_cast<const uint8_t*>(Y.data());
  for (size_t i = 0; i < Y.size() * 4; ++i) { h ^= p[i]; h *= 1099511628211ull; }
  std::printf("%s %s M=%d N=%d K=%d reps=%d checked=%ld bad=%ld\n", which, quick ? "quick" : "full", M, N, K, reps, checked, bad);
  std::printf("worst_err_over_bound=%.4g checksum=%016llx kernel_s=%.3f\n", worst, (unsigned long long)h, kernel_s);
  std::printf("%s\n", bad == 0 ? "PASS" : "FAIL");
  return bad == 0 ? 0 : 1;
}
