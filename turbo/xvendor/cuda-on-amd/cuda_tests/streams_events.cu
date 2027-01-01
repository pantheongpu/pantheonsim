// two streams, events, cudaMemsetAsync, cudaMemcpyAsync (pinned host memory) with the vadd kernel of spike-a
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>

__global__ void vadd(const float *a, const float *b, float *c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s (%d) at %s:%d: %s\n", cudaGetErrorName(e_), (int)e_, __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1);} } while (0)

static uint32_t lcg = 777u;
static float rnd() { lcg = lcg * 1664525u + 1013904223u; return ((lcg >> 8) & 0xFFFF) / 32768.0f - 1.0f; }

int main() {
  const int n = 1 << 16;
  const size_t bytes = n * sizeof(float);
  float *h_a[2], *h_b[2], *h_c[2], *d_a[2], *d_b[2], *d_c[2];
  cudaStream_t s[2];
  cudaEvent_t start[2], stop[2], done01;
  for (int k = 0; k < 2; k++) {
    CK(cudaMallocHost((void **)&h_a[k], bytes));
    CK(cudaHostAlloc((void **)&h_b[k], bytes, cudaHostAllocDefault));
    CK(cudaMallocHost((void **)&h_c[k], bytes));
    for (int i = 0; i < n; i++) { h_a[k][i] = rnd(); h_b[k][i] = rnd(); }
    CK(cudaMalloc((void **)&d_a[k], bytes));
    CK(cudaMalloc((void **)&d_b[k], bytes));
    CK(cudaMalloc((void **)&d_c[k], bytes));
    CK(cudaStreamCreate(&s[k]));
    CK(cudaEventCreate(&start[k]));
    CK(cudaEventCreateWithFlags(&stop[k], cudaEventDefault));
  }
  CK(cudaEventCreate(&done01));
  for (int k = 0; k < 2; k++) {
    CK(cudaEventRecord(start[k], s[k]));
    CK(cudaMemsetAsync(d_c[k], 0xFF, bytes, s[k]));   // poison, the kernel must overwrite all of it
    CK(cudaMemcpyAsync(d_a[k], h_a[k], bytes, cudaMemcpyHostToDevice, s[k]));
    CK(cudaMemcpyAsync(d_b[k], h_b[k], bytes, cudaMemcpyHostToDevice, s[k]));
    if (k == 1) CK(cudaStreamWaitEvent(s[1], done01, 0));   // stream 1 waits for an event recorded on stream 0
    vadd<<<(n + 255) / 256, 256, 0, s[k]>>>(d_a[k], d_b[k], d_c[k], n);
    CK(cudaGetLastError());
    if (k == 0) CK(cudaEventRecord(done01, s[0]));
    CK(cudaMemcpyAsync(h_c[k], d_c[k], bytes, k ? cudaMemcpyDefault : cudaMemcpyDeviceToHost, s[k]));   // Default: the runtime infers the direction from the pointers
    CK(cudaEventRecord(stop[k], s[k]));
  }
  CK(cudaEventSynchronize(stop[0]));
  CK(cudaStreamSynchronize(s[1]));
  cudaError_t q = cudaEventQuery(stop[1]);
  printf("cudaEventQuery after sync: %s\n", cudaGetErrorName(q));
  float ms0 = -1, ms1 = -1;
  CK(cudaEventElapsedTime(&ms0, start[0], stop[0]));
  CK(cudaEventElapsedTime(&ms1, start[1], stop[1]));
  printf("elapsed sane: %d %d\n", ms0 >= 0.0f && ms0 < 5000.0f, ms1 >= 0.0f && ms1 < 5000.0f);
  CK(cudaStreamQuery(s[0]));
  int total_bad = 0;
  for (int k = 0; k < 2; k++) {
    int bad = 0; uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; i++) {
      if (h_a[k][i] + h_b[k][i] != h_c[k][i]) bad++;
      uint32_t u; memcpy(&u, &h_c[k][i], 4);
      for (int j = 0; j < 4; j++) { h ^= (u >> (8 * j)) & 0xFF; h *= 1099511628211ull; }
    }
    printf("stream %d: mismatches=%d fnv=%016llx\n", k, bad, (unsigned long long)h);
    total_bad += bad;
  }
  CK(cudaDeviceSynchronize());
  for (int k = 0; k < 2; k++) {
    CK(cudaStreamDestroy(s[k])); CK(cudaEventDestroy(start[k])); CK(cudaEventDestroy(stop[k]));
    CK(cudaFreeHost(h_a[k])); CK(cudaFreeHost(h_b[k])); CK(cudaFreeHost(h_c[k]));
    CK(cudaFree(d_a[k])); CK(cudaFree(d_b[k])); CK(cudaFree(d_c[k]));
  }
  CK(cudaEventDestroy(done01));
  printf(total_bad ? "Test FAILED\n" : "Test PASSED\n");
  return total_bad != 0;
}
