// prints offsets of cudaDeviceProp members; the shim's static_asserts must agree (run on the A10G)
#include <cstdio>
#include <cstddef>
#include <cuda_runtime.h>
#define P(m) printf("%s %zu\n", #m, offsetof(cudaDeviceProp, m))
int main() {
  printf("sizeof %zu\n", sizeof(cudaDeviceProp));
  P(uuid); P(luid); P(totalGlobalMem); P(sharedMemPerBlock); P(regsPerBlock); P(warpSize); P(memPitch); P(maxThreadsPerBlock);
  P(maxThreadsDim); P(maxGridSize); P(totalConstMem); P(major); P(minor); P(multiProcessorCount); P(pciBusID);
  P(l2CacheSize); P(maxThreadsPerMultiProcessor); P(sharedMemPerMultiprocessor); P(managedMemory); P(cooperativeLaunch);
  P(sharedMemPerBlockOptin); P(hostNumaMultinodeIpcSupported); P(reserved);
  printf("dim3 %zu cudaStream_t %zu\n", sizeof(dim3), sizeof(cudaStream_t));
}
