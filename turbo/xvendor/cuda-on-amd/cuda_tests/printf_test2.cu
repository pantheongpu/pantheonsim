// printf leftovers: %s (device string), `*` width/precision, output ordering around a synchronous cudaMemcpy and cudaEventSynchronize, a full ring
#include <cstdio>
#include <cuda_runtime.h>
__device__ const char dname[] = "device-string";
__global__ void k(const char* s, int w) {
  if (threadIdx.x == 0) {
    printf("name=%s|%10s|%-10s|%.3s\n", s, s, s, s);
    printf("star: [%*d] [%-*d] [%*d]\n", w, 42, w, 42, 3, 7);
    printf("const: %s and %s\n", dname, "literal");
  }
}
__global__ void k2(int* p) { if (threadIdx.x == 0) { *p = 7; printf("kernel two wrote %d\n", 7); } }
int main() {
  char* d; cudaMalloc(&d, 32); cudaMemcpy(d, "hello-device", 13, cudaMemcpyHostToDevice);
  printf("host: before\n");
  k<<<1, 32>>>(d, 8);
  int* p; cudaMalloc(&p, 4); int h = 0;
  k2<<<1, 32>>>(p);
  cudaMemcpy(&h, p, 4, cudaMemcpyDeviceToHost);        // synchronous: the output of both kernels must appear before the next host line
  printf("host: after memcpy h=%d\n", h);
  cudaEvent_t e; cudaEventCreate(&e); k2<<<1, 32>>>(p); cudaEventRecord(e); cudaEventSynchronize(e);
  printf("host: after event\n");
  return 0;
}
