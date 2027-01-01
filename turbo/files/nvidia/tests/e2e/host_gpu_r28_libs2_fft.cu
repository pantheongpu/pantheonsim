// Round 28 part Q (patch 0073, docs/libs2-r28.md), for run_host_gpu_r28_libs2_stub.sh: one batched single-precision complex transform through cuFFT
// (16 transforms of 4096 points), out of place, and what came back: a checksum, and whether the output is the input plus one in every float, which is
// what the test's stand-in card library "computes" (so the line tells which side computed the transform).
#include <cuda_runtime.h>
#include <cufft.h>

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
  const int n = 4096, batch = 16;
  const size_t floats = 2u * n * batch;
  std::vector<float> in(floats), out(floats, 0.0f);
  for (size_t i = 0; i < floats; ++i) in[i] = std::sin(0.001f * static_cast<float>(i)) + 0.25f * static_cast<float>(i % 7);
  void *din = nullptr, *dout = nullptr;
  if (cudaMalloc(&din, floats * sizeof(float)) != cudaSuccess || cudaMalloc(&dout, floats * sizeof(float)) != cudaSuccess) return 1;
  if (cudaMemcpy(din, in.data(), floats * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return 1;
  cufftHandle plan;
  int dims[1] = {n};
  if (cufftPlanMany(&plan, 1, dims, nullptr, 1, n, nullptr, 1, n, CUFFT_C2C, batch) != CUFFT_SUCCESS) { std::printf("plan failed\n"); return 1; }
  for (int rep = 0; rep < 2; ++rep)
    if (cufftExecC2C(plan, static_cast<cufftComplex*>(din), static_cast<cufftComplex*>(dout), CUFFT_FORWARD) != CUFFT_SUCCESS) { std::printf("exec failed\n"); return 1; }
  if (cudaMemcpy(out.data(), dout, floats * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
  double sum = 0.0;
  bool plus_one = true;
  for (size_t i = 0; i < floats; ++i) {
    sum += std::fabs(static_cast<double>(out[i]));
    plus_one = plus_one && out[i] == in[i] + 1.0f;
  }
  std::printf("fft checksum=%.6e out_is_in_plus_one=%d first=%.6f,%.6f\n", sum, plus_one ? 1 : 0, out[0], out[1]);
  cufftDestroy(plan);
  cudaFree(din);
  cudaFree(dout);
  return 0;
}
