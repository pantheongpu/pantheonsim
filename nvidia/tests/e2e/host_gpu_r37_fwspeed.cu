// Round 37 part G (patch 0201, docs/fwspeed-r37.md), for run_host_gpu_r37_fwspeed_card.sh. stdout: what holds natively and on every side; stderr: times.
// argv[1] = spin: XLA's GpuTimer in short (delay kernel, event, launches, event, release) with a kernel of XLA's own mangled name;
//           user: a program's own kernels that spin on a flag of mapped host memory; pool: a 512 MiB cuMemMap block read back after unmapping, in the cases
//           where a chunk that is zero on the card may and may not be left out of the copy back.
#include <cuda.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

enum class State { kHold, kRelease, kTimedOut };
#define XLA_DELAY _ZN15stream_executor3gpu12_GLOBAL__N_111DelayKernelEPVNS_17GpuSemaphoreStateES2_
extern "C" __global__ void XLA_DELAY(volatile State* semaphore, State target) {   // (the name XLA's anonymous-namespace kernel has in its wheels)
  const long long t0 = clock64();
  bool waiting;
  while ((waiting = (*semaphore != target)) && clock64() - t0 < 200000000) {}
  if (waiting) *semaphore = State::kTimedOut;
}
namespace mine {
__global__ void DelayKernel(volatile int* flag, int want) {   // the user's own: ends by the flag or by its limit, and says which
  const long long t0 = clock64();
  while (*flag != want && clock64() - t0 < 2000000) {}
  flag[1] = *flag == want ? 7 : 8;
}
}
__global__ void step(unsigned* p, int n, unsigned k) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = p[i] * 1664525u + k;
}
__global__ void put(unsigned char* p, long long n, long long every, long long at, unsigned char v) {   // zero, but v at `at` in every `every` bytes
  const long long w = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  for (long long i = w * 1024; i < (w + 1) * 1024 && i < n; ++i) p[i] = every && i % every == at ? v : 0;
}
#define OK(x) do { const int r_ = (int)(x); if (r_) { std::printf("error %d at line %d\n", r_, __LINE__); return 1; } } while (0)

static unsigned long long sum(const std::vector<unsigned char>& b) {
  unsigned long long h = 1469598103934665603ull;
  for (size_t i = 0; i < b.size(); ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}
static void fill(CUdeviceptr p, long long n, long long every, long long at, unsigned char v) {
  put<<<static_cast<unsigned>((n + 1024 * 256 - 1) / (1024 * 256)), 256>>>(reinterpret_cast<unsigned char*>(p), n, every, at, v);
}

int main(int argc, char** argv) {
  const char* how = argc > 1 ? argv[1] : "spin";
  const int n = 1 << 20;
  unsigned* p = nullptr;
  OK(cudaMalloc(&p, size_t{n} * 4));
  OK(cudaMemset(p, 1, size_t{n} * 4));
  for (int k = 0; k < 6; ++k) { step<<<n / 256, 256>>>(p, n, k); OK(cudaDeviceSynchronize()); }   // (the driver starts beside the program)
  if (!std::strcmp(how, "spin")) {
    volatile State* sem = nullptr;
    OK(cudaHostAlloc((void**)&sem, 64, cudaHostAllocMapped));
    *sem = State::kRelease;   // (one round already released: what a first launch loads and maps waits for the card)
    XLA_DELAY<<<1, 1>>>(sem, State::kRelease);
    step<<<n / 256, 256>>>(p, n, 1);
    OK(cudaDeviceSynchronize());
    int released = 0;
    float total = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 8; ++r) {
      CUevent a, b;   // (the driver's, as XLA's)
      OK(cuEventCreate(&a, 0)); OK(cuEventCreate(&b, 0));
      *sem = State::kHold;
      XLA_DELAY<<<1, 1>>>(sem, State::kRelease);
      OK(cuEventRecord(a, nullptr));
      for (int k = 0; k < 10; ++k) step<<<n / 256, 256>>>(p, n, r * 10 + k);
      OK(cuEventRecord(b, nullptr));
      if (*sem == State::kHold) *sem = State::kRelease;
      OK(cudaDeviceSynchronize());
      released += *sem == State::kRelease;
      float ms = -1;
      OK(cuEventElapsedTime(&ms, a, b));
      if (ms <= 0) return std::printf("elapsed %f\n", ms), 1;
      total += ms;
      OK(cuEventDestroy(a)); OK(cuEventDestroy(b));
    }
    std::fprintf(stderr, "released %d of 8 elapsed_ms %.4f wall_s %.3f\n", released, total / 8, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  } else if (!std::strcmp(how, "user")) {
    volatile int* flag = nullptr;
    OK(cudaHostAlloc((void**)&flag, 64, cudaHostAllocMapped));
    flag[0] = 1, flag[1] = 0;
    mine::DelayKernel<<<1, 1>>>(flag, 1);   // set before the launch
    OK(cudaDeviceSynchronize());
    std::printf("user set=%d\n", flag[1]);
    flag[0] = 0, flag[1] = 0;
    mine::DelayKernel<<<1, 1>>>(flag, 1);   // never set: its limit
    OK(cudaDeviceSynchronize());
    std::printf("user unset=%d\n", flag[1]);
  } else {
    CUdevice dev;
    OK(cuCtxGetDevice(&dev));
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    const size_t sz = 512ull << 20;
    std::vector<unsigned char> host(sz);
    for (int c = 0; c < 6; ++c) {
      CUdeviceptr va, va2;
      CUmemGenericAllocationHandle h;
      CUmemAccessDesc acc{prop.location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
      OK(cuMemAddressReserve(&va, sz, 0, 0, 0));
      OK(cuMemCreate(&h, sz, &prop, 0));
      OK(cuMemMap(va, sz, 0, h, 0));
      OK(cuMemSetAccess(va, sz, &acc, 1));
      OK(cuMemsetD8(va, 0, sz));   // (a fresh block's bytes are not defined)
      const long long chunk = 65536;
      if (c == 0) fill(va, sz, 64 * chunk, 64 * chunk - 1, 5);                    // one byte, the last of a chunk, in 4 MiB
      if (c == 1) fill(va, sz, 0, 0, 0);                                         // written, all zero
      if (c == 2) { for (size_t i = 0; i < sz; ++i) host[i] = (unsigned char)(i * 7 + 1);
                    OK(cuMemcpyHtoD(va, host.data(), sz)); fill(va, sz, 0, 0, 0); }   // the host held data, the card wrote zeros
      if (c == 3) { OK(cuMemsetD8(va + sz / 2, 9, chunk * 33)); fill(va, sz, 128 * chunk, 0, 3); }   // a set the card wrote over
      if (c == 4) { fill(va, sz, 32 * chunk, 100, 1); OK(cuMemsetD8(va + 32 * chunk, 0, chunk)); }     // the program zeroes a chunk the card filled
      if (c == 5) { fill(va, sz, 16 * chunk, 5, 2); fill(va, sz / 2, 0, 0, 0); }      // written, then half zeroed on the card
      OK(cuCtxSynchronize());
      OK(cuMemUnmap(va, sz));
      OK(cuMemAddressReserve(&va2, sz, 0, 0, 0));
      OK(cuMemMap(va2, sz, 0, h, 0));
      OK(cuMemSetAccess(va2, sz, &acc, 1));
      OK(cuMemcpyDtoH(host.data(), va2, sz));
      std::printf("pool %d %016llx\n", c, sum(host));
      if (c == 5) { fill(va2, sz, 0, 0, 0); fill(va2, sz / 4, 8 * chunk, 77, 6); }   // written, unmapped and given back unread
      OK(cuCtxSynchronize());
      OK(cuMemUnmap(va2, sz)); OK(cuMemRelease(h)); OK(cuMemAddressFree(va, sz)); OK(cuMemAddressFree(va2, sz));
    }
  }
  std::vector<unsigned char> out(size_t{n} * 4);
  OK(cudaMemcpy(out.data(), p, out.size(), cudaMemcpyDeviceToHost));
  std::printf("%s values=%016llx\n", how, sum(out));
  return 0;
}
