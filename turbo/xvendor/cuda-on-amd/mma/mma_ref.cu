// CUDA reference: real mma.sync on the A10G for the cases of common.h. Output: one FNV hash per case (and with `show ID`, the 128 outputs).
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include "common.h"
__global__ void mma_tf32(const uint32_t* A, const uint32_t* B, const float* C, float* D) {      // m16n8k8: one warp per case
  int cs = blockIdx.x, l = threadIdx.x, g = l >> 2, t = l & 3;
  const uint32_t* a = A + cs * 128; const uint32_t* b = B + cs * 64; const float* c = C + cs * 128;
  uint32_t a0 = a[g * 8 + t], a1 = a[(g + 8) * 8 + t], a2 = a[g * 8 + t + 4], a3 = a[(g + 8) * 8 + t + 4], b0 = b[t * 8 + g], b1 = b[(t + 4) * 8 + g];
  float c0 = c[g * 8 + 2 * t], c1 = c[g * 8 + 2 * t + 1], c2 = c[(g + 8) * 8 + 2 * t], c3 = c[(g + 8) * 8 + 2 * t + 1], d0, d1, d2, d3;
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
               : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
  float* d = D + cs * 128; d[g * 8 + 2 * t] = d0; d[g * 8 + 2 * t + 1] = d1; d[(g + 8) * 8 + 2 * t] = d2; d[(g + 8) * 8 + 2 * t + 1] = d3;
}
__global__ void mma_f16(const uint32_t* A, const uint32_t* B, const float* C, float* D) {       // m16n8k16 f16, f32 accumulate
  int cs = blockIdx.x, l = threadIdx.x, g = l >> 2, t = l & 3;
  const uint32_t* a = A + cs * 256; const uint32_t* b = B + cs * 128; const float* c = C + cs * 128;
  auto pa = [&](int r, int k) { return (a[r * 16 + k] & 0xffff) | (a[r * 16 + k + 1] << 16); };
  auto pb = [&](int k, int cc) { return (b[k * 8 + cc] & 0xffff) | (b[(k + 1) * 8 + cc] << 16); };
  uint32_t a0 = pa(g, 2 * t), a1 = pa(g + 8, 2 * t), a2 = pa(g, 2 * t + 8), a3 = pa(g + 8, 2 * t + 8), b0 = pb(2 * t, g), b1 = pb(2 * t + 8, g);
  float c0 = c[g * 8 + 2 * t], c1 = c[g * 8 + 2 * t + 1], c2 = c[(g + 8) * 8 + 2 * t], c3 = c[(g + 8) * 8 + 2 * t + 1], d0, d1, d2, d3;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
               : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
  float* d = D + cs * 128; d[g * 8 + 2 * t] = d0; d[g * 8 + 2 * t + 1] = d1; d[(g + 8) * 8 + 2 * t] = d2; d[(g + 8) * 8 + 2 * t + 1] = d3;
}
int main(int argc, char** argv) {
  int kind = !strcmp(argv[1], "tf32") ? TF32 : F16, cls = atoi(argv[2]); uint64_t n = strtoull(argv[3], 0, 0), first = argc > 4 ? strtoull(argv[4], 0, 0) : 0; int show = argc > 5;
  int K = kind == TF32 ? 8 : 16;
  std::vector<uint32_t> Ab(n * 16 * K), Bb(n * K * 8); std::vector<float> C(n * 128), D(n * 128), tmpA(16 * K), tmpB(K * 8);
  for (uint64_t i = 0; i < n; i++) gen_case(first + i, kind, cls, K, tmpA.data(), tmpB.data(), &C[i * 128], &Ab[i * 16 * K], &Bb[i * K * 8]);
  uint32_t *dA, *dB; float *dC, *dD; cudaMalloc(&dA, Ab.size() * 4); cudaMalloc(&dB, Bb.size() * 4); cudaMalloc(&dC, C.size() * 4); cudaMalloc(&dD, D.size() * 4);
  cudaMemcpy(dA, Ab.data(), Ab.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(dB, Bb.data(), Bb.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(dC, C.data(), C.size() * 4, cudaMemcpyHostToDevice);
  if (kind == TF32) mma_tf32<<<(unsigned)n, 32>>>(dA, dB, dC, dD); else mma_f16<<<(unsigned)n, 32>>>(dA, dB, dC, dD);
  cudaError_t e = cudaDeviceSynchronize(); if (e) { fprintf(stderr, "cuda error %d\n", (int)e); return 1; }
  cudaMemcpy(D.data(), dD, D.size() * 4, cudaMemcpyDeviceToHost);
  for (uint64_t i = 0; i < n; i++) { uint32_t h = 2166136261u; for (int k = 0; k < 128; k++) h = (h ^ f2bits(D[i * 128 + k])) * 16777619u; printf("%08x\n", h); }
  if (show) for (int k = 0; k < 128; k++) fprintf(stderr, "D[%d]=%08x\n", k, f2bits(D[k]));
  return 0;
}
