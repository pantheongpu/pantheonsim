#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
int main() {
  int n = -1;
  cudaError_t e = cudaGetDeviceCount(&n);
  printf("cudaGetDeviceCount: %s n=%d\n", cudaGetErrorName(e), n);
  int drv = 0, rt = 0;
  cudaDriverGetVersion(&drv); cudaRuntimeGetVersion(&rt);
  printf("driver version %d runtime version %d\n", drv, rt);
  cudaDeviceProp p;
  e = cudaGetDeviceProperties(&p, 0);
  if (e != cudaSuccess) { printf("cudaGetDeviceProperties: %s\n", cudaGetErrorName(e)); return 1; }
  printf("name=%s\n", p.name);
  printf("major=%d minor=%d\n", p.major, p.minor);
  printf("totalGlobalMem_MiB=%zu\n", p.totalGlobalMem >> 20);
  printf("sharedMemPerBlock=%zu regsPerBlock=%d warpSize=%d memPitch_ok=%d\n", p.sharedMemPerBlock, p.regsPerBlock, p.warpSize, p.memPitch > 0);
  printf("maxThreadsPerBlock=%d maxThreadsDim=%d,%d,%d maxGridSize=%d,%d,%d\n", p.maxThreadsPerBlock,
         p.maxThreadsDim[0], p.maxThreadsDim[1], p.maxThreadsDim[2], p.maxGridSize[0], p.maxGridSize[1], p.maxGridSize[2]);
  printf("multiProcessorCount=%d\n", p.multiProcessorCount);
  printf("maxThreadsPerMultiProcessor=%d l2CacheSize_KiB=%d\n", p.maxThreadsPerMultiProcessor, p.l2CacheSize >> 10);
  printf("totalConstMem=%zu concurrentKernels=%d integrated=%d unifiedAddressing=%d managedMemory=%d\n", p.totalConstMem, p.concurrentKernels, p.integrated, p.unifiedAddressing, p.managedMemory);
  printf("pciBusID=%d pciDeviceID=%d pciDomainID=%d\n", p.pciBusID, p.pciDeviceID, p.pciDomainID);
  int v = -1;
  cudaDeviceGetAttribute(&v, cudaDevAttrWarpSize, 0); printf("attr warpSize=%d\n", v);
  cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, 0); printf("attr multiProcessorCount=%d\n", v);
  cudaDeviceGetAttribute(&v, cudaDevAttrComputeCapabilityMajor, 0); printf("attr ccMajor=%d\n", v);
  cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlock, 0); printf("attr maxSharedMemPerBlock=%d\n", v);
  size_t f = 0, t = 0; cudaMemGetInfo(&f, &t); printf("cudaMemGetInfo ok=%d total_MiB=%zu\n", f > 0 && f <= t, t >> 20);
  int dev = -1; cudaGetDevice(&dev); printf("cudaGetDevice=%d\n", dev);
  printf("sizeof(cudaDeviceProp)=%zu\n", sizeof(cudaDeviceProp));
  return 0;
}
