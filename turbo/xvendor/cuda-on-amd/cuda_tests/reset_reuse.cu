// Context lifecycle through the static runtime: allocate, cudaDeviceReset (the driver must run the runtime's context-state
// destructors), allocate again on the fresh context, repeat. Memory only (no kernel), so the translator is not involved.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at line %d\n", cudaGetErrorName(e_), __LINE__); return 1; } } while (0)
int main() {
  for (int round = 0; round < 3; round++) {
    unsigned char h[256], r[256];
    for (int i = 0; i < 256; i++) h[i] = (unsigned char)(i * 7 + round);
    void* d = nullptr;
    CK(cudaMalloc(&d, 256));
    CK(cudaMemcpy(d, h, 256, cudaMemcpyHostToDevice));
    memset(r, 0, 256);
    CK(cudaMemcpy(r, d, 256, cudaMemcpyDeviceToHost));
    printf("round %d: roundtrip %s\n", round, memcmp(h, r, 256) == 0 ? "equal" : "DIFFERENT");
    cudaStream_t s; CK(cudaStreamCreate(&s)); CK(cudaMemsetAsync(d, 0x5a, 256, s)); CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(r, d, 256, cudaMemcpyDeviceToHost));
    printf("round %d: memset %s\n", round, r[0] == 0x5a && r[255] == 0x5a ? "ok" : "BAD");
    CK(cudaStreamDestroy(s));
    CK(cudaFree(d));
    CK(cudaDeviceReset());
    int dev = -1; CK(cudaGetDevice(&dev)); printf("round %d: after reset device %d\n", round, dev);
  }
  printf("Test PASSED\n");
  return 0;
}
