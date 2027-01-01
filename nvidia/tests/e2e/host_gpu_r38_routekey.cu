// Round 38 part T (patch 0230, docs/routekey-r38.md): run_host_gpu_r38_routekey_stub.sh's program: a seed and an output file that change the command line and not the work, and n and steps that change it.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
__global__ void init(float* a, int n, unsigned seed) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n * n) { unsigned x = (i + 1) * 2654435761u ^ seed; x ^= x >> 13; x *= 1274126177u; a[i] = (x >> 8) * (1.0f / 16777216.0f); }
}
__global__ void step(const float* a, float* b, int n) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= n || y >= n) return;
  const int l = x ? x - 1 : n - 1, r = x + 1 < n ? x + 1 : 0, u = y ? y - 1 : n - 1, d = y + 1 < n ? y + 1 : 0;
  b[y * n + x] = 0.2f * (a[y * n + x] + a[y * n + l] + a[y * n + r] + a[u * n + x] + a[d * n + x]);
}
__global__ void probe(const float* a, int n, float* out) {
  float s = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) s += a[i * n + (i * 7) % n];
  atomicAdd(out, s);
}
int main(int c, char** v) {
  const unsigned seed = c > 1 ? strtoul(v[1], 0, 10) : 1; const int n = c > 2 ? atoi(v[2]) : 512, steps = c > 3 ? atoi(v[3]) : 20000;
  float *a, *b, *o; cudaMalloc(&a, sizeof(float) * n * n); cudaMalloc(&b, sizeof(float) * n * n); cudaMalloc(&o, 4);
  init<<<(n * n + 255) / 256, 256>>>(a, n, seed); cudaMemset(o, 0, 4);
  const dim3 g((n + 15) / 16, (n + 15) / 16), t(16, 16); double sum = 0; float h = 0;
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < steps; ++i) {
    step<<<g, t>>>(a, b, n); std::swap(a, b);
    if (i % 100 == 99) { probe<<<1, 64>>>(a, n, o); cudaMemcpy(&h, o, 4, cudaMemcpyDeviceToHost); sum += h; cudaMemset(o, 0, 4); }
  }
  cudaDeviceSynchronize();
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("ROW {\"case\": \"seedsim\", \"ms\": %.6f, \"loop_s\": %.4f, \"value\": [%.3f]}\n", s * 1e3 / steps, s, sum);
  if (c > 4) if (FILE* f = fopen(v[4], "w")) { fprintf(f, "%.9g\n", sum); fclose(f); }
  return 0;
}
