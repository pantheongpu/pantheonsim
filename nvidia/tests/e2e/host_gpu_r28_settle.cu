// Round 28 part W (patch 0079, docs/settle-r28.md), for run_host_gpu_r28_settle_stub.sh: library calls between the program's own launches, which is
// where the settle before a library call costs. Two batched single-precision complex transforms through cuFFT (16 transforms of 4096 points), one out
// of place and one in place, with launches of a kernel of the program's before, between and after them, and 4 MiB of memory the transforms never name.
// The kernel leaves every float as it found it (it rotates the float's bits 32 times, a count the compiler does not know), so the memory is the same
// whether the simulator ran it or a stand-in card that computes nothing "ran" it (STUB_CARD_OK=1); what a launch on the card changes is who holds the
// memory. The line printed says which side computed each transform (the stand-in library's transform is out = in + 1) and that the input and the
// bystander came through unchanged.
// (round 36 part Q6) Built with SETTLE_ELECT for sm_90 the kernel also has an ELECT, a card-local form only VGPU_HOST_GPU_BIGCARD admits; it changes nothing.
#include <cuda_runtime.h>
#include <cufft.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

__global__ void settle_touch(float* p, int n, int turns) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned u = __float_as_uint(p[i]);
#ifdef SETTLE_ELECT
  int first = 0;
  asm volatile("{ .reg .pred %%p; elect.sync _|%%p, 0xffffffff; selp.u32 %0, 1, 0, %%p; }" : "=r"(first));
  if (first && turns < 0) u = 0;   // (never; the compiler does not know)
#endif
  for (int k = 0; k < turns; ++k) u = (u << 1) | (u >> 31);
  p[i] = __uint_as_float(u);
}

// (round 36, patch 0168) A kernel turbo never gives the card: it holds a texture fetch, which no thread reaches.
__global__ void settle_refused(float* p, int n, cudaTextureObject_t t) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < 0) p[i] = tex1Dfetch<float>(t, i);
}

static bool touch(void* p, size_t floats) {
  settle_touch<<<static_cast<unsigned>((floats + 255) / 256), 256>>>(static_cast<float*>(p), static_cast<int>(floats), 32);
  return cudaDeviceSynchronize() == cudaSuccess;
}

int main() {
  const int n = 4096, batch = 16;
  const size_t floats = 2u * n * batch, by_floats = 1u << 20;
  std::vector<float> in(floats), out(floats, 0.0f), io(floats, 0.0f), in_back(floats, 0.0f), by(by_floats), by_back(by_floats, 0.0f);
  for (size_t i = 0; i < floats; ++i) in[i] = std::sin(0.001f * static_cast<float>(i)) + 0.25f * static_cast<float>(i % 7);
  for (size_t i = 0; i < by_floats; ++i) by[i] = static_cast<float>(i % 1021) * 0.5f;
  void *din = nullptr, *dout = nullptr, *dio = nullptr, *dby = nullptr;
  if (cudaMalloc(&din, floats * sizeof(float)) != cudaSuccess || cudaMalloc(&dout, floats * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&dio, floats * sizeof(float)) != cudaSuccess || cudaMalloc(&dby, by_floats * sizeof(float)) != cudaSuccess)
    return 1;
  if (cudaMemcpy(din, in.data(), floats * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return 1;
  if (cudaMemcpy(dio, in.data(), floats * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return 1;
  if (cudaMemcpy(dby, by.data(), by_floats * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return 1;
  if (cudaMemset(dout, 0, floats * sizeof(float)) != cudaSuccess) return 1;
  cufftHandle plan;
  int dims[1] = {n};
  if (cufftPlanMany(&plan, 1, dims, nullptr, 1, n, nullptr, 1, n, CUFFT_C2C, batch) != CUFFT_SUCCESS) { std::printf("plan failed\n"); return 1; }
  // (Turbo starts the card's driver beside the program and keeps a process's first launches in the simulator until it is up: a few launches first, so
  // that the ones below do not depend on how long the start takes.)
  for (int k = 0; k < 8; ++k)
    if (!touch(dby, by_floats)) { std::printf("launch failed\n"); return 1; }
  // The program's own launches: after them the card (when they went there) holds the input, the in-place buffer and the bystander alone.
  if (!touch(din, floats) || !touch(dio, floats) || !touch(dby, by_floats)) { std::printf("launch failed\n"); return 1; }
  if (cufftExecC2C(plan, static_cast<cufftComplex*>(din), static_cast<cufftComplex*>(dout), CUFFT_FORWARD) != CUFFT_SUCCESS) { std::printf("exec failed\n"); return 1; }
  if (!touch(dby, by_floats) || !touch(dout, floats)) { std::printf("launch failed\n"); return 1; }
  if (cufftExecC2C(plan, static_cast<cufftComplex*>(dio), static_cast<cufftComplex*>(dio), CUFFT_FORWARD) != CUFFT_SUCCESS) { std::printf("exec failed\n"); return 1; }
  if (!touch(dio, floats)) { std::printf("launch failed\n"); return 1; }
  if (std::getenv("SETTLE_REFUSED")) {
    settle_refused<<<4, 256>>>(static_cast<float*>(dio), static_cast<int>(floats), 0);
    if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("launch failed\n"); return 1; }
  }
  if (cudaMemcpy(out.data(), dout, floats * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
  if (cudaMemcpy(io.data(), dio, floats * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
  if (cudaMemcpy(in_back.data(), din, floats * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
  if (cudaMemcpy(by_back.data(), dby, by_floats * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
  double out_sum = 0.0, io_sum = 0.0;
  bool out_plus = true, io_plus = true;
  for (size_t i = 0; i < floats; ++i) {
    out_sum += std::fabs(static_cast<double>(out[i]));
    io_sum += std::fabs(static_cast<double>(io[i]));
    out_plus = out_plus && out[i] == in[i] + 1.0f;
    io_plus = io_plus && io[i] == in[i] + 1.0f;
  }
  const bool in_same = !std::memcmp(in.data(), in_back.data(), floats * sizeof(float));
  const bool by_same = !std::memcmp(by.data(), by_back.data(), by_floats * sizeof(float));
  std::printf("settle out_plus_one=%d inplace_plus_one=%d in_same=%d bystander_same=%d out_sum=%.6e inplace_sum=%.6e\n", out_plus ? 1 : 0, io_plus ? 1 : 0, in_same ? 1 : 0,
              by_same ? 1 : 0, out_sum, io_sum);
  cufftDestroy(plan);
  cudaFree(din);
  cudaFree(dout);
  cudaFree(dio);
  cudaFree(dby);
  return 0;
}
