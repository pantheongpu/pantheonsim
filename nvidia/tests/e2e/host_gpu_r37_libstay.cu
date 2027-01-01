// Round 37 part H (patch 0202, docs/spmv-r37.md), for run_host_gpu_r37_libstay_stub.sh: a program that launches nothing. Batched single-precision complex
// transforms through cuFFT, each with the last one's result, with the program's own small touches of the results between them: a part written from the
// host, a part read back, a fill, a copy to other memory. The stand-in library's transform is out = in + 1, so what every element must be at the end is
// known; `right` says whether it is. The card holds nothing alone but what the transforms leave there.
#include <cuda_runtime.h>
#include <cufft.h>

#include <cstdio>
#include <vector>

int main(int argc, char**) {
  const int n = 4096, batch = 16, steps = 6;
  const size_t floats = 2u * n * batch, bytes = floats * sizeof(float);
  float *a = nullptr, *b = nullptr, *c = nullptr;
  if (cudaMalloc(&a, bytes) || cudaMalloc(&b, bytes) || cudaMalloc(&c, bytes)) return 1;
  std::vector<float> want(floats), got(floats);
  for (size_t i = 0; i < floats; ++i) want[i] = static_cast<float>(i % 1021);
  if (cudaMemcpy(a, want.data(), bytes, cudaMemcpyHostToDevice)) return 1;
  cufftHandle plan;
  int dims[1] = {n};
  if (cufftPlanMany(&plan, 1, dims, nullptr, 1, n, nullptr, 1, n, CUFFT_C2C, batch)) return 1;
  if (argc > 1) {   // (first of all a call the card refuses, on page-locked memory: the driver may not have started yet when it comes back)
    float* h = nullptr;
    if (cudaHostAlloc(&h, bytes, cudaHostAllocMapped)) return 1;
    for (size_t i = 0; i < floats; ++i) h[i] = 0.0f;
    if (cufftExecC2C(plan, reinterpret_cast<cufftComplex*>(h), reinterpret_cast<cufftComplex*>(h), CUFFT_FORWARD) || cudaDeviceSynchronize() || h[0] != 0.0f) return 1;
  }
  bool parts = true;
  for (int k = 0; k < steps; ++k) {
    if (cufftExecC2C(plan, reinterpret_cast<cufftComplex*>(a), reinterpret_cast<cufftComplex*>(b), CUFFT_FORWARD)) return 1;
    for (float& x : want) x += 1.0f;
    const size_t at = 1000 + 20000 * static_cast<size_t>(k), some = 300;   // (inside one 64 KiB chunk, and not at its edges)
    if (k % 3 == 0) {   // a part of the result written from the host
      std::vector<float> v(some, 7.0f + static_cast<float>(k));
      if (cudaMemcpy(b + at, v.data(), some * sizeof(float), cudaMemcpyHostToDevice)) return 1;
      for (size_t i = 0; i < some; ++i) want[at + i] = v[i];
    } else if (k % 3 == 1) {   // a part read back
      std::vector<float> v(some);
      if (cudaMemcpy(v.data(), b + at, some * sizeof(float), cudaMemcpyDeviceToHost)) return 1;
      for (size_t i = 0; i < some; ++i) parts = parts && v[i] == want[at + i];
    } else {   // a part filled, and the whole copied to other memory and back
      if (cudaMemset(b + at, 0, some * sizeof(float))) return 1;
      for (size_t i = 0; i < some; ++i) want[at + i] = 0.0f;
      if (cudaMemcpy(c, b, bytes, cudaMemcpyDeviceToDevice) || cudaMemset(b, 0, bytes) || cudaMemcpy(b, c, bytes, cudaMemcpyDeviceToDevice)) return 1;
    }
    float* t = a; a = b; b = t;
  }
  for (int k = 0; k < 4; ++k) {   // (a chain nobody looks into: what the switch is for)
    if (cufftExecC2C(plan, reinterpret_cast<cufftComplex*>(a), reinterpret_cast<cufftComplex*>(b), CUFFT_FORWARD)) return 1;
    for (float& x : want) x += 1.0f;
    float* t = a; a = b; b = t;
  }
  for (int k = 0; k < 4; ++k)   // (one operand read by every call, as a solver's matrix is)
    if (cufftExecC2C(plan, reinterpret_cast<cufftComplex*>(a), reinterpret_cast<cufftComplex*>(b), CUFFT_FORWARD)) return 1;
  // (in place, and a result freed before anybody read it)
  if (cufftExecC2C(plan, reinterpret_cast<cufftComplex*>(a), reinterpret_cast<cufftComplex*>(a), CUFFT_FORWARD)) return 1;
  if (cufftExecC2C(plan, reinterpret_cast<cufftComplex*>(a), reinterpret_cast<cufftComplex*>(b), CUFFT_FORWARD) || cudaFree(b)) return 1;
  for (float& x : want) x += 1.0f;
  if (cudaMemcpy(got.data(), a, bytes, cudaMemcpyDeviceToHost)) return 1;
  size_t bad = 0;
  for (size_t i = 0; i < floats; ++i) bad += got[i] != want[i];
  std::printf("libstay right=%d parts=%d bad=%zu\n", bad == 0, parts ? 1 : 0, bad);
  cufftDestroy(plan);
  return 0;
}
