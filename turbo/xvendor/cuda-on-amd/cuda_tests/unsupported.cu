// A call the forwarder does not implement must return cudaErrorNotSupported (801) and name itself once on stderr.
#include <cstdio>
#include <cuda_runtime.h>
int main() {
  cudaGraph_t g = nullptr;
  cudaError_t e1 = cudaGraphCreate(&g, 0);
  cudaError_t e2 = cudaGraphCreate(&g, 0);   // second call: error again, but the name is printed only once
  printf("cudaGraphCreate -> %d %d (cudaErrorNotSupported=%d)\n", (int)e1, (int)e2, (int)cudaErrorNotSupported);
  cudaError_t e3 = cudaStreamBeginCapture(nullptr, cudaStreamCaptureModeGlobal);
  printf("cudaStreamBeginCapture -> %d\n", (int)e3);
  return (e1 == cudaErrorNotSupported && e2 == cudaErrorNotSupported) ? 0 : 1;
}
