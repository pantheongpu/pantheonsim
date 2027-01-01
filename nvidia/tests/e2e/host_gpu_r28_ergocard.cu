// Round 28 part AD (patch 0086, docs/ergocard-r28.md): the MXFP4 decode kernel of scripts/r16/ergo_real.cu between two plain kernels, as Ergo's
// expert step runs them: `scale` writes the activations, `mxfp4_gemv` reads them with the packed E2M1 weights, `bump` reads its result. Built for
// sm_120a (the E2M1 conversion needs sm_100a or later). run_host_gpu_stub.sh step 86: under VGPU_HOST_GPU_ALL=1 round 18's order switch keeps every
// mxfp4_gemv in the simulator (the census names it: order_fp4); with VGPU_HOST_GPU_ERGOCARD=1 the stand-in card is given all of them.
// Prints the sum of y and of z (the stand-in card computes nothing: the run with every launch on it prints the inputs' sums).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

typedef unsigned short bf16;

__device__ __forceinline__ uint32_t e2m1x2_to_f16x2(uint32_t byte) {
  uint32_t r;
  asm("{ .reg .b8 c, d; .reg .b16 h; cvt.u16.u32 h, %1; mov.b16 {c, d}, h; cvt.rn.f16x2.e2m1x2 %0, c; }" : "=r"(r) : "r"(byte));
  return r;
}
__device__ __forceinline__ float2 f16x2_to_f32x2(uint32_t v) {
  float2 f;
  asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.f32.f16 %0, a; cvt.f32.f16 %1, b; }" : "=f"(f.x), "=f"(f.y) : "r"(v));
  return f;
}
__global__ void mxfp4_gemv(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, const bf16* __restrict__ x, float* __restrict__ y, int N, int K) {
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
__global__ void scale(bf16* x, int k, int it) {   // x[i] = bf16(1 + ((i + it) % 7) / 8)
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < k) {
    const float f = 1.0f + static_cast<float>((i + it) % 7) / 8.0f;
    x[i] = static_cast<bf16>(__float_as_uint(f) >> 16);
  }
}
__global__ void bump(const float* y, float* z, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) z[i] += y[i];
}

int main() {
  const int N = 256, K = 1024, iters = 4;
  std::vector<uint8_t> w(static_cast<size_t>(N) * K / 2), s(static_cast<size_t>(N) * K / 32);
  for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<uint8_t>((i * 37 + 11) & 0x77);   // (magnitudes up to 4, both signs avoided: no NaN)
  for (size_t i = 0; i < s.size(); ++i) s[i] = static_cast<uint8_t>(124 + (i % 5));
  uint8_t *dw, *ds;
  bf16* dx;
  float *dy, *dz;
  cudaMalloc(&dw, w.size());
  cudaMalloc(&ds, s.size());
  cudaMalloc(&dx, K * sizeof(bf16));
  cudaMalloc(&dy, N * sizeof(float));
  cudaMalloc(&dz, N * sizeof(float));
  cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(ds, s.data(), s.size(), cudaMemcpyHostToDevice);
  cudaMemset(dy, 0, N * sizeof(float));
  cudaMemset(dz, 0, N * sizeof(float));
  for (int it = 0; it < iters; ++it) {
    scale<<<(K + 255) / 256, 256>>>(dx, K, it);
    mxfp4_gemv<<<N / 8, 256>>>(dw, ds, dx, dy, N, K);
    bump<<<(N + 255) / 256, 256>>>(dy, dz, N);
  }
  std::vector<float> y(N), z(N);
  cudaMemcpy(y.data(), dy, N * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(z.data(), dz, N * sizeof(float), cudaMemcpyDeviceToHost);
  double sy = 0, sz = 0;
  for (int i = 0; i < N; ++i) sy += y[i], sz += z[i];
  const cudaError_t e = cudaGetLastError();
  std::printf("ergocard y %.6g z %.6g %s\n", sy, sz, e == cudaSuccess ? "ok" : cudaGetErrorString(e));
  return e == cudaSuccess ? 0 : 1;
}
