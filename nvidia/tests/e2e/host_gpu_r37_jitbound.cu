// Round 37 part S (patch 0212, docs/jitexit-r37.md): a program with one hot kernel, for run_host_gpu_r37_jitbound_stub.sh. argv[1]: launches. Prints a sum of what it computed.
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void hot(unsigned* x, float* y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned a = x[i];
  float f = y[i];
  for (int k = 0; k < 200; ++k) {
    a = a * 1664525u + 1013904223u + (a >> 7);
    f = f * 0.999f + (float)(a & 255u) * 0.0625f;
    a ^= a << 3;
  }
  x[i] = a;
  y[i] = f;
}

int main(int argc, char** argv) {
  const int n = 1 << 16, launches = argc > 1 ? std::atoi(argv[1]) : 10;
  std::vector<unsigned> h(n);
  std::vector<float> g(n);
  for (int i = 0; i < n; ++i) h[i] = 2654435761u * static_cast<unsigned>(i), g[i] = static_cast<float>(i & 15);
  unsigned* x;
  float* y;
  if (cudaMalloc(&x, n * sizeof *x) != cudaSuccess || cudaMalloc(&y, n * sizeof *y) != cudaSuccess) return 1;
  cudaMemcpy(x, h.data(), n * sizeof *x, cudaMemcpyHostToDevice);
  cudaMemcpy(y, g.data(), n * sizeof *y, cudaMemcpyHostToDevice);
  for (int l = 0; l < launches; ++l) hot<<<(n + 255) / 256, 256>>>(x, y, n);
  if (cudaMemcpy(h.data(), x, n * sizeof *x, cudaMemcpyDeviceToHost) != cudaSuccess || cudaMemcpy(g.data(), y, n * sizeof *y, cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
  unsigned s = 0;
  double t = 0;
  for (int i = 0; i < n; ++i) s = s * 31u + h[i], t += g[i];
  std::printf("%08x %.6f\n", s, t);
  return 0;
}
