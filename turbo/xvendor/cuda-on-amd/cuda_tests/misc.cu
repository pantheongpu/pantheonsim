// the runtime calls the other tests do not reach: explicit cudaLaunchKernel, pitched memory and 2-D copies,
// stream flags/priority, host-pointer mapping, device flags, peer query
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
__global__ void inc(int *p, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) p[i] += 1; }
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorName(e_), __FILE__, __LINE__); return 1; } } while (0)
int main() {
  int bad = 0;
  // explicit cudaLaunchKernel (the non-<<< >>> form)
  int *d; const int n = 512;
  CK(cudaMalloc((void **)&d, n * sizeof(int)));
  CK(cudaMemset(d, 0, n * sizeof(int)));
  void *args[] = { &d, (void *)&n };
  CK(cudaLaunchKernel((const void *)inc, dim3(2), dim3(256), args, 0, 0));
  CK(cudaLaunchKernel((const void *)inc, dim3(2), dim3(256), args, 0, 0));
  CK(cudaDeviceSynchronize());
  int h[512]; CK(cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; i++) bad += h[i] != 2;
  printf("cudaLaunchKernel twice: mismatches=%d\n", bad);
  // 2-D: pitched allocation, memset2D, memcpy2D both ways, async variant
  const size_t w = 100 * sizeof(int), rows = 8;
  int host[8][100], back[8][100];
  for (int r = 0; r < 8; r++) for (int c = 0; c < 100; c++) host[r][c] = r * 1000 + c;
  void *dp; size_t pitch;
  CK(cudaMallocPitch(&dp, &pitch, w, rows));
  printf("pitch >= width: %d\n", pitch >= w);
  CK(cudaMemset2D(dp, pitch, 0, w, rows));
  CK(cudaMemcpy2D(dp, pitch, host, w, w, rows, cudaMemcpyHostToDevice));
  cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  CK(cudaMemcpy2DAsync(back, w, dp, pitch, w, rows, cudaMemcpyDeviceToHost, s));
  CK(cudaStreamSynchronize(s));
  printf("2D roundtrip equal: %d\n", memcmp(host, back, sizeof host) == 0);
  unsigned fl = 99; CK(cudaStreamGetFlags(s, &fl)); printf("stream flags: %u\n", fl);
  CK(cudaStreamDestroy(s));
  int lo, hi; CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
  cudaStream_t sp; CK(cudaStreamCreateWithPriority(&sp, cudaStreamDefault, hi)); CK(cudaStreamDestroy(sp));
  printf("priority range: lo>=hi %d\n", lo >= hi);
  // mapped host memory
  int *hp, *dpm; CK(cudaHostAlloc((void **)&hp, 4096, cudaHostAllocMapped));
  CK(cudaHostGetDevicePointer((void **)&dpm, hp, 0)); printf("mapped device pointer non-null: %d\n", dpm != nullptr);
  CK(cudaFreeHost(hp));
  // device flags, peer
  CK(cudaSetDeviceFlags(cudaDeviceScheduleAuto)); unsigned df = 99; CK(cudaGetDeviceFlags(&df)); printf("device flags readable\n");
  int can = -1; CK(cudaDeviceCanAccessPeer(&can, 0, 0)); printf("canAccessPeer(0,0)=%d\n", can);
  CK(cudaFree(dp)); CK(cudaFree(d));
  printf(bad ? "Test FAILED\n" : "Test PASSED\n");
  return bad != 0;
}
