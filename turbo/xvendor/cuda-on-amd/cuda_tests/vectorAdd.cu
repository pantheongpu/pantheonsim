// vectorAdd in the shape of the CUDA samples program, plain runtime API, <<< >>> launch.
// Output is deterministic so the A10G run and the AMD run can be compared byte for byte.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>

__global__ void vectorAdd(const float *a, const float *b, float *c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s (%d) at %s:%d: %s\n", cudaGetErrorName(e_), (int)e_, __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1);} } while (0)

static uint32_t lcg = 12345u;
static float rnd() { lcg = lcg * 1664525u + 1013904223u; return ((lcg >> 8) & 0xFFFF) / 32768.0f - 1.0f; }

int main() {
  int n = 50000;
  size_t bytes = n * sizeof(float);
  printf("[Vector addition of %d elements]\n", n);
  float *h_a = (float *)malloc(bytes), *h_b = (float *)malloc(bytes), *h_c = (float *)malloc(bytes);
  for (int i = 0; i < n; i++) { h_a[i] = rnd(); h_b[i] = rnd(); }
  float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
  CK(cudaMalloc((void **)&d_a, bytes));
  CK(cudaMalloc((void **)&d_b, bytes));
  CK(cudaMalloc((void **)&d_c, bytes));
  CK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));
  int threadsPerBlock = 256;
  int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;
  printf("CUDA kernel launch with %d blocks of %d threads\n", blocksPerGrid, threadsPerBlock);
  vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c, n);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
  int bad = 0; uint64_t h = 1469598103934665603ull;
  for (int i = 0; i < n; i++) {
    if (h_a[i] + h_b[i] != h_c[i]) bad++;
    uint32_t u; memcpy(&u, &h_c[i], 4);
    for (int k = 0; k < 4; k++) { h ^= (u >> (8 * k)) & 0xFF; h *= 1099511628211ull; }
  }
  printf("c[0]=%.6f c[1]=%.6f c[%d]=%.6f\n", h_c[0], h_c[1], n - 1, h_c[n - 1]);
  printf("mismatches=%d fnv=%016llx\n", bad, (unsigned long long)h);
  CK(cudaFree(d_a)); CK(cudaFree(d_b)); CK(cudaFree(d_c));
  free(h_a); free(h_b); free(h_c);
  CK(cudaDeviceReset());
  printf(bad ? "Test FAILED\n" : "Test PASSED\n");
  printf("Done\n");
  return bad != 0;
}
