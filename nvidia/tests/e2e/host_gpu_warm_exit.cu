// run_host_gpu_warm_exit_stub.sh's program: f16 products (f32 sums) of `shapes` new shapes, each of which turbo mode warms in the card's library on a
// thread of its own while the call itself goes the old way, then the program ends at once, with the warms still running or queued. Prints one line.
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

int main(int argc, char** argv) {
  const int shapes = argc > 1 ? std::atoi(argv[1]) : 24;
  const int how = argc > 2 ? std::atoi(argv[2]) : 0;   // 0: return from main; 1: exit() from another thread while main sleeps
  const int big = 128 + 8 * shapes;
  __half *a = nullptr, *b = nullptr, *c = nullptr;
  if (cudaMalloc(&a, sizeof(__half) * big * big) || cudaMalloc(&b, sizeof(__half) * big * big) || cudaMalloc(&c, sizeof(__half) * big * big)) return 2;
  cudaMemset(a, 0, sizeof(__half) * big * big);
  cudaMemset(b, 0, sizeof(__half) * big * big);
  cublasHandle_t h;
  if (cublasCreate(&h)) return 3;
  const float one = 1.0f, zero = 0.0f;
  const auto gemm = [&](int n) {
    return cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, a, CUDA_R_16F, n, b, CUDA_R_16F, n, &zero, c, CUDA_R_16F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  };
  if (gemm(128)) return 4;   // (starts the card's driver)
  std::this_thread::sleep_for(std::chrono::milliseconds(800));
  for (int i = 1; i <= shapes; ++i)
    if (gemm(128 + 8 * i)) return 5;
  const int small = argc > 3 ? std::atoi(argv[3]) : 0;   // (round 30 part I, patch 0108: one product of small x small x small, under the minimum work)
  if (small > 0 && gemm(small)) return 6;
  // (round 31 part C, patch 0114: f32 products with the handle in TF32 math, a 16 x 16 x 16 one under the minimum work and a 48 x 48 x 48 one of a new shape)
  const int tf32 = argc > 4 ? std::atoi(argv[4]) : 0;
  if (tf32 > 0) {
    if (cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH)) return 7;
    float* f = reinterpret_cast<float*>(a);
    float* g = reinterpret_cast<float*>(b);
    float* o = reinterpret_cast<float*>(c);
    for (int n : {16, 48})
      if (cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, f, n, g, n, &zero, o, n)) return 8;
  }
  cudaDeviceSynchronize();
  std::printf("products=%d\n", shapes + 1 + (small > 0 ? 1 : 0) + (tf32 > 0 ? 2 : 0));
  std::fflush(stdout);
  if (how == 1) {
    std::thread([] { std::exit(0); }).detach();
    std::this_thread::sleep_for(std::chrono::seconds(60));
  }
  return 0;
}
