// Feasibility: can the real card map memory at the simulator's device window (0x2000'0000'0000), through HIP's normal VMM calls,
// and does a registered host buffer get the same address on the card? Normal HIP APIs and a hipcc kernel only.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
__global__ void fill(unsigned* p, unsigned n, unsigned v) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = v + i;
}
static bool g_ok = true;
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { g_ok = false; printf("  %s -> %s\n", #x, hipGetErrorString(e_)); } } while (0)
int main(int argc, char** argv) {
  unsigned long long want = argc > 1 ? strtoull(argv[1], nullptr, 0) : 0x200000000000ull;
  int dev = 0; hipSetDevice(dev);
  hipDeviceProp_t p; hipGetDeviceProperties(&p, dev);
  int vmm = -1; CK(hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, dev));
  printf("device %s %s vmm_supported=%d\n", p.name, p.gcnArchName, vmm);
  hipMemAllocationProp prop{}; prop.type = hipMemAllocationTypePinned; prop.location.type = hipMemLocationTypeDevice; prop.location.id = dev;
  size_t gran = 0; CK(hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityMinimum));
  printf("granularity %zu\n", gran);
  const size_t sz = 64ull << 20;
  void* va = nullptr;
  if (argc > 2) {   // the window the card path reserves: 1 TiB at the address, then a 64 MiB map inside it
    void* big = nullptr;
    CK(hipMemAddressReserve(&big, 1ull << 40, 0, (void*)want, 0));
    printf("reserve 1 TiB at %#llx -> %p (%s)\n", want, big, (unsigned long long)big == want ? "SAME" : "DIFFERENT");
    if (!g_ok || !big) return 1;
    va = big;
  } else {
    CK(hipMemAddressReserve(&va, sz, 0, (void*)want, 0));
  }
  if (!g_ok) va = nullptr;
  printf("reserve at %#llx -> %p (%s)\n", want, va, (unsigned long long)va == want ? "SAME" : "DIFFERENT");
  if (va) {
    hipMemGenericAllocationHandle_t h{};
    CK(hipMemCreate(&h, sz, &prop, 0));
    CK(hipMemMap(va, sz, 0, h, 0));
    hipMemAccessDesc acc{}; acc.location = prop.location; acc.flags = hipMemAccessFlagsProtReadWrite;
    CK(hipMemSetAccess(va, sz, &acc, 1));
    const unsigned n = sz / 4;
    if (!g_ok) { printf("vmm mapping failed: no launch\n"); return 1; }
    hipLaunchKernelGGL(fill, dim3((n + 255) / 256), dim3(256), 0, 0, (unsigned*)va, n, 7u);
    CK(hipDeviceSynchronize());
    unsigned* hbuf = (unsigned*)malloc(sz);
    CK(hipMemcpy(hbuf, va, sz, hipMemcpyDeviceToHost));
    unsigned bad = 0; for (unsigned i = 0; i < n; ++i) bad += hbuf[i] != 7u + i;
    printf("vmm kernel write+read back: bad=%u %s\n", bad, bad ? "FAIL" : "PASS");
    CK(hipMemUnmap(va, sz)); CK(hipMemRelease(h)); CK(hipMemAddressFree(va, sz)); free(hbuf);
  }
  // Second way: host memory mapped at the simulator's VA in this process (mmap MAP_FIXED_NOREPLACE), registered with HIP.
  unsigned long long hva = want + (1ull << 40) - (256ull << 20);   // inside a window the reserve above did not touch
  void* hm = mmap((void*)hva, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
  printf("host mmap at %#llx -> %p\n", hva, hm);
  if (hm != MAP_FAILED) {
    memset(hm, 0, sz);
    CK(hipHostRegister(hm, sz, hipHostRegisterDefault));
    void* dp = nullptr; CK(hipHostGetDevicePointer(&dp, hm, 0));
    printf("registered host: device pointer %p (%s)\n", dp, dp == hm ? "SAME" : "DIFFERENT");
    const unsigned n = sz / 4;
    if (g_ok && dp == hm) {
      hipLaunchKernelGGL(fill, dim3((n + 255) / 256), dim3(256), 0, 0, (unsigned*)hm, n, 11u);   // host address passed as is
      CK(hipDeviceSynchronize());
      unsigned bad = 0; for (unsigned i = 0; i < n; ++i) bad += ((unsigned*)hm)[i] != 11u + i;
      printf("registered host kernel write at host address: bad=%u %s\n", bad, bad ? "FAIL" : "PASS");
    }
    CK(hipHostUnregister(hm)); munmap(hm, sz);
  }
  return 0;
}
