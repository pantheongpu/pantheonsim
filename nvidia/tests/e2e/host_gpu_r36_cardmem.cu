// run_host_gpu_r36_cardmem_stub.sh's program (round 36 part V7, patch 0185): launches that leave memory as it was, one of a kernel the suite keeps in the
// simulator, then steps of small fills, small reads, a device-to-device copy and a read of the copy. Prints what the memory holds.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

__global__ void touch(volatile int* p, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = p[i];
}
__global__ void simtouch(volatile int* p, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = p[i];
}

int main(int argc, char**) {   // (any argument: round 37, launches of the simulator's between the steps too)
  const int n = 1 << 17;   // (512 KiB each: 8 chunks)
  int *x, *y, *z;
  if (cudaMalloc(&x, n * 4) || cudaMalloc(&y, n * 4) || cudaMalloc(&z, 1024) || cudaMemset(z, 0, 1024)) return 2;
  std::vector<int> h(n), part(40000);
  for (int i = 0; i < n; ++i) h[i] = i * 7 + 3;
  cudaMemcpy(x, h.data(), n * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(y, h.data(), n * 4, cudaMemcpyHostToDevice);
  const auto all = [&] {
    for (int* p : {x, y}) touch<<<n / 256, 256>>>(p, n);
  };
  for (int i = 0; i < 4; ++i) all();
  simtouch<<<n / 256, 256>>>(x, n);
  for (int i = 0; i < 2; ++i) all();
  long long sum = 0;
  for (int i = 0; i < 8; ++i) {
    int one = 0;
    if (argc > 1) simtouch<<<1, 256>>>(z, 256);   // (x and y stay on the card, untouched: the fills go the old way, and after the launches below the copy is the card's)
    if (cudaMemset(x + 3000 * i + 1, i + 1, 8) || cudaMemset(x + 3000 * i + 5, 0, 4)) return 3;
    all();
    if (cudaMemcpy(&one, x + 3000 * i + 2, 4, cudaMemcpyDeviceToHost)) return 4;
    sum += one;
    if (cudaMemcpy(y, x, n * 4, cudaMemcpyDeviceToDevice)) return 5;
    if (argc > 1 && i % 2) simtouch<<<n / 256, 256>>>(y, n);   // (reads what the queued copy wrote)
    all();
    if (cudaMemcpy(part.data(), y + 1000, part.size() * 4, cudaMemcpyDeviceToHost)) return 6;   // (more than a chunk: read back through the simulator's memory)
    for (int v : part) sum += v;
  }
  if (cudaMemset(y + 16384 * 2 - 100, 0xff, 200 * 4)) return 7;   // (across two chunks)
  std::vector<int> bx(n), by(n);
  if (cudaMemcpy(bx.data(), x, n * 4, cudaMemcpyDeviceToHost) || cudaMemcpy(by.data(), y, n * 4, cudaMemcpyDeviceToHost)) return 8;
  long long sx = 0, sy = 0;
  for (int i = 0; i < n; ++i) sx = sx * 31 + bx[i], sy = sy * 31 + by[i];
  std::printf("reads=%lld x=%llx y=%llx at=%d,%d,%d,%d\n", sum, sx, sy, bx[3001], bx[3005], by[16384 * 2 - 100], by[16384 * 2 + 100]);
  return 0;
}
