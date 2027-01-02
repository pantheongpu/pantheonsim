// run_host_gpu_r37_libstart_stub.sh's program (round 37 part H, patch 0216): one product again and again, <calls> of them, <pause> ms apart, from its first moment on and with no kernel of its
// own, so that some calls are made while the card's driver starts and its library is being loaded.
// Round 39 (patch 0239): with STUB_LOAD_WAIT=<file> it adds a byte to that file after each product (the stand-in library's load waits for them), and goes on after <calls>
// until the stand-in library has made kWant products (STUB_BLAS_LOG, a line each), kMost at most. Not by an argument: the records are kept by command line.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <sys/stat.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

static long size_of(const char* file) {
  struct stat s;
  return ::stat(file, &s) == 0 ? static_cast<long>(s.st_size) : 0;
}

int main(int argc, char** argv) {
  constexpr int kMost = 4000;
  constexpr long kWant = 60 * 8;   // (bytes of "product\n")
  const int calls = argc > 1 ? std::atoi(argv[1]) : 100, pause = argc > 2 ? std::atoi(argv[2]) : 5, n = 128;
  const char* const log = std::getenv("STUB_BLAS_LOG");
  std::FILE* made = nullptr;
  if (const char* f = std::getenv("STUB_LOAD_WAIT")) {
    if (!(made = std::fopen(f, "wb"))) return 5;
    std::setvbuf(made, nullptr, _IONBF, 0);
  }
  float *a = nullptr, *b = nullptr, *c = nullptr;
  if (cudaMalloc(&a, sizeof(float) * n * n) || cudaMalloc(&b, sizeof(float) * n * n) || cudaMalloc(&c, sizeof(float) * n * n)) return 2;
  cudaMemset(a, 0, sizeof(float) * n * n);
  cudaMemset(b, 0, sizeof(float) * n * n);
  cublasHandle_t h;
  if (cublasCreate(&h)) return 3;
  const float one = 1.0f, zero = 0.0f;
  int i = 0;
  for (; i < calls || (made && log && i < kMost && size_of(log) < kWant); ++i) {
    if (cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, a, n, b, n, &zero, c, n)) return 4;   // (f32: goes around a starting driver to the host; f16 would take patch 0029's kernel and wait)
    if (made) std::fputc('.', made);
    std::this_thread::sleep_for(std::chrono::milliseconds(pause));
  }
  cudaDeviceSynchronize();
  std::printf("products=%d\n", i);
  return 0;
}
