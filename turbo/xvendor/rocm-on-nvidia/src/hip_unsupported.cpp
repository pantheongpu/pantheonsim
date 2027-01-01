// Calls APIs the shim does not implement: expect hipErrorNotSupported (801) each time, one stderr line per name.
#include <hip/hip_runtime.h>
#include <cstdio>
int main() {
  void* p = nullptr; size_t pitch = 0;
  hipError_t a = hipMallocPitch(&p, &pitch, 256, 16);
  hipError_t b = hipMallocPitch(&p, &pitch, 256, 16);
  hipError_t c = hipDeviceEnablePeerAccess(0, 0);
  hipError_t d = hipHostRegister(&p, 8, 0);
  printf("hipMallocPitch=%d,%d hipDeviceEnablePeerAccess=%d hipHostRegister=%d (hipErrorNotSupported=%d)\n", (int)a, (int)b, (int)c, (int)d, (int)hipErrorNotSupported);
  printf("hipGetLastError=%d\n", (int)hipGetLastError());
  return 0;
}
