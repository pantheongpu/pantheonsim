// error codes and strings: the shim must report what CUDA reports (run natively on the A10G for the reference)
#include <cstdio>
#include <cuda_runtime.h>
static void show(const char *what, cudaError_t e) { printf("%-34s -> %3d %s | %s\n", what, (int)e, cudaGetErrorName(e), cudaGetErrorString(e)); }
int main() {
  void *p = nullptr;
  show("cudaMalloc(1 << 50)", cudaMalloc(&p, (size_t)1 << 50));
  show("cudaGetLastError after the above", cudaGetLastError());
  show("cudaGetLastError again (cleared)", cudaGetLastError());
  show("cudaMemcpy(null, null, 16, H2D)", cudaMemcpy(nullptr, nullptr, 16, cudaMemcpyHostToDevice));
  show("cudaFree((void*)0x1234)", cudaFree((void *)0x1234));
  show("cudaSetDevice(99)", cudaSetDevice(99));
  cudaEvent_t e;
  cudaEventCreate(&e);
  show("cudaEventDestroy(e)", cudaEventDestroy(e));
  cudaStream_t s = nullptr;
  show("cudaStreamCreate", cudaStreamCreate(&s));
  show("cudaStreamDestroy", cudaStreamDestroy(s));
  show("cudaPeekAtLastError", cudaPeekAtLastError());
  int codes[] = {0, 1, 2, 3, 4, 9, 12, 21, 35, 98, 100, 101, 209, 400, 600, 700, 719, 801, 999};
  for (int c : codes) printf("string(%d) = %s | %s\n", c, cudaGetErrorName((cudaError_t)c), cudaGetErrorString((cudaError_t)c));
  return 0;
}
