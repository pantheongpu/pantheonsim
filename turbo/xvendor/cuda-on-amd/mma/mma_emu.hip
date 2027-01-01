// HIP emulation (gfx1030): thread per output element, the chunked align/truncate sum of common.h in integer arithmetic. Same hashes as mma_ref.cu.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>
#include "common.h"
#ifdef FIXED
__global__ void emu_fixed(const uint32_t* A, const uint32_t* B, const float* C, uint32_t* D, uint64_t n) {
  const int K = FIXED_K, chunkn = FIXED_CH, emin = FIXED_EMIN;
  uint64_t id = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; if (id >= n * 128) return;
  uint64_t cs = id / 128; int o = id % 128, i = o / 8, j = o % 8;
  const uint32_t* a = A + cs * 16 * K + i * K; const uint32_t* b = B + cs * K * 8 + j;
  uint32_t acc = __float_as_uint(C[cs * 128 + o]);
#pragma unroll
  for (int k0 = 0; k0 < K; k0 += chunkn) acc = chunk(a + k0, 1, b + k0 * 8, 8, chunkn, acc, emin);
  D[id] = acc;
}
#endif
__global__ void emu(const uint32_t* A, const uint32_t* B, const float* C, uint32_t* D, int K, int chunkn, int emin, uint64_t n, int seq) {
  uint64_t id = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; if (id >= n * 128) return;
  uint64_t cs = id / 128; int o = id % 128, i = o / 8, j = o % 8;
  const uint32_t* a = A + cs * 16 * K + i * K; const uint32_t* b = B + cs * K * 8 + j;
  uint32_t acc = __float_as_uint(C[cs * 128 + o]);
  if (seq) { float f = __uint_as_float(acc); for (int k = 0; k < K; k++) f = f + __uint_as_float(a[k]) * __uint_as_float(b[k * 8]); acc = __float_as_uint(f); }
  else for (int k0 = 0; k0 < K; k0 += chunkn) acc = chunk(a + k0, 1, b + k0 * 8, 8, chunkn, acc, emin);
  D[id] = acc;
}
int main(int argc, char** argv) {
  int kind = !strcmp(argv[1], "tf32") ? TF32 : F16, cls = atoi(argv[2]); uint64_t n = strtoull(argv[3], 0, 0), first = argc > 4 ? strtoull(argv[4], 0, 0) : 0; int show = argc > 5; int seq = getenv("SEQ") != nullptr;
  int K = kind == TF32 ? 8 : 16, chunkn = kind == TF32 ? 4 : 8, emin = kind == TF32 ? -126 : -14;
  std::vector<uint32_t> Ab(n * 16 * K), Bb(n * K * 8), D(n * 128); std::vector<float> C(n * 128), tmpA(16 * K), tmpB(K * 8);
  for (uint64_t i = 0; i < n; i++) gen_case(first + i, kind, cls, K, tmpA.data(), tmpB.data(), &C[i * 128], &Ab[i * 16 * K], &Bb[i * K * 8]);
  // the emulation takes operand bit patterns as f32: an f16 operand is widened exactly first
  std::vector<uint32_t> Af(Ab.size()), Bf(Bb.size());
  for (size_t i = 0; i < Ab.size(); i++) Af[i] = kind == F16 ? f2bits(f16bits_to_f32(Ab[i])) : Ab[i];
  for (size_t i = 0; i < Bb.size(); i++) Bf[i] = kind == F16 ? f2bits(f16bits_to_f32(Bb[i])) : Bb[i];
  uint32_t *dA, *dB, *dD; float* dC; (void)hipMalloc(&dA, Af.size() * 4); (void)hipMalloc(&dB, Bf.size() * 4); (void)hipMalloc(&dC, C.size() * 4); (void)hipMalloc(&dD, D.size() * 4);
  (void)hipMemcpy(dA, Af.data(), Af.size() * 4, hipMemcpyHostToDevice); (void)hipMemcpy(dB, Bf.data(), Bf.size() * 4, hipMemcpyHostToDevice); (void)hipMemcpy(dC, C.data(), C.size() * 4, hipMemcpyHostToDevice);
  auto t0 = std::chrono::steady_clock::now();
  hipLaunchKernelGGL(emu, dim3((unsigned)((n * 128 + 255) / 256)), dim3(256), 0, 0, dA, dB, dC, dD, K, chunkn, emin, n, seq);
  hipError_t e = hipDeviceSynchronize(); if (e) { fprintf(stderr, "hip error %d\n", (int)e); return 1; }
  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  (void)hipMemcpy(D.data(), dD, D.size() * 4, hipMemcpyDeviceToHost);
  for (uint64_t i = 0; i < n; i++) { uint32_t h = 2166136261u; for (int k = 0; k < 128; k++) h = (h ^ D[i * 128 + k]) * 16777619u; printf("%08x\n", h); }
  if (show) for (int k = 0; k < 128; k++) fprintf(stderr, "D[%d]=%08x\n", k, D[k]);
  fprintf(stderr, "emulated %llu mma (m16n8k%d) in %.4f s = %.1f M mma/s\n", (unsigned long long)n, K, sec, n / sec / 1e6);
  return 0;
}
