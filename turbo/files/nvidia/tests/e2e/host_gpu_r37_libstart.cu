// run_host_gpu_r37_libstart_stub.sh's program (round 37 part H, patch 0216): one product again and again, <calls> of them, <pause> ms apart, from its first moment on and with no kernel of its
// own, so that some calls are made while the card's driver starts and its library is being loaded.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

int main(int argc, char** argv) {
  const int calls = argc > 1 ? std::atoi(argv[1]) : 100, pause = argc > 2 ? std::atoi(argv[2]) : 5, n = 128;
  float *a = nullptr, *b = nullptr, *c = nullptr;
  if (cudaMalloc(&a, sizeof(float) * n * n) || cudaMalloc(&b, sizeof(float) * n * n) || cudaMalloc(&c, sizeof(float) * n * n)) return 2;
  cudaMemset(a, 0, sizeof(float) * n * n);
  cudaMemset(b, 0, sizeof(float) * n * n);
  cublasHandle_t h;
  if (cublasCreate(&h)) return 3;
  const float one = 1.0f, zero = 0.0f;
  for (int i = 0; i < calls; ++i) {
    if (cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, a, n, b, n, &zero, c, n)) return 4;   // (f32: goes around a starting driver to the host; f16 would take patch 0029's kernel and wait)
    std::this_thread::sleep_for(std::chrono::milliseconds(pause));
  }
  cudaDeviceSynchronize();
  std::printf("products=%d\n", calls);
  return 0;
}
