// Round 37 part M (patch 0207, docs/setenv-r37.md): many small kernels, each used for the first time while a second thread sets variables without a pause
// (run_host_gpu_r37_setenv_stub.sh). Nothing here or in the C++ library asks for a variable: a crash in getenv is the simulator's.   host_gpu_r37_setenv <seconds>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <utility>

#include <cuda_runtime.h>

extern char** environ;
constexpr int kKernels = 64, kN = 4096;

template <int K>
__global__ void step(unsigned* a, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] = a[i] * (2u * K + 3u) + (i ^ K) + (K % 5 == 0 ? static_cast<unsigned>(sqrtf(static_cast<float>(i))) : 0u);
}

static void setter(const std::atomic<bool>& stop) {
  const std::string value(96, 'x');
  for (unsigned i = 0; !stop.load(std::memory_order_relaxed); ++i) {
    setenv(("R37_T_" + std::to_string(i % 2000)).c_str(), value.c_str() + i % 97, 1);
    if (i % 3 == 2) unsetenv(("R37_T_" + std::to_string((i - 1) % 2000)).c_str());
    size_t n = 0;
    while (environ[n]) ++n;
    void* junk[4];
    for (size_t k = 0; k < 4; ++k) junk[k] = memset(malloc((n + k) * 8), 0x5a, (n + k) * 8);   // (over what setenv freed)
    for (void* j : junk) free(j);
  }
}

template <int... K>
static cudaError_t round_of(unsigned* a, std::integer_sequence<int, K...>) {
  (step<K><<<kN / 256, 256>>>(a, kN), ...);
  return cudaDeviceSynchronize();
}

int main(int argc, char** argv) {
  const double seconds = argc > 1 ? atof(argv[1]) : 2.0;
  std::atomic<bool> stop{false};
  std::thread t(setter, std::cref(stop));
  static unsigned host[kN];
  unsigned* a = nullptr;
  int rc = 0;
  unsigned long long first = 0;
  const auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; !rc && (r == 0 || std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds); ++r) {
    for (int i = 0; i < kN; ++i) host[i] = i;
    unsigned long long sum = 0;
    if (cudaMalloc(&a, sizeof host) || cudaMemcpy(a, host, sizeof host, cudaMemcpyHostToDevice) || round_of(a, std::make_integer_sequence<int, kKernels>{}) ||
        cudaMemcpy(host, a, sizeof host, cudaMemcpyDeviceToHost) || cudaFree(a))
      rc = 1;
    for (unsigned v : host) sum = sum * 1000003u + v;
    if (r == 0) first = sum;
    if (sum != first) rc = 2;
  }
  stop = true;
  t.join();
  printf("%llu\n", first);
  return rc;
}
