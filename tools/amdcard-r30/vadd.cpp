#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
__global__ void vadd(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}
int main(int argc, char** argv) {
  int n = argc > 1 ? atoi(argv[1]) : (1 << 20);
  int reps = argc > 2 ? atoi(argv[2]) : 1;
  std::vector<float> a(n), b(n), c(n);
  for (int i = 0; i < n; ++i) { a[i] = i * 0.5f; b[i] = 1.0f + i; }
  float *da, *db, *dc;
  hipMalloc(&da, n * 4); hipMalloc(&db, n * 4); hipMalloc(&dc, n * 4);
  hipMemcpy(da, a.data(), n * 4, hipMemcpyHostToDevice);
  hipMemcpy(db, b.data(), n * 4, hipMemcpyHostToDevice);
  for (int r = 0; r < reps; ++r) hipLaunchKernelGGL(vadd, dim3((n + 255) / 256), dim3(256), 0, 0, da, db, dc, n);
  hipError_t e = hipDeviceSynchronize();
  hipMemcpy(c.data(), dc, n * 4, hipMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < n; ++i) if (c[i] != a[i] + b[i]) ++bad;
  hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  printf("%s %s n=%d reps=%d err=%s bad=%d %s\n", p.name, p.gcnArchName, n, reps, hipGetErrorString(e), bad, bad ? "FAIL" : "PASS");
  return bad != 0;
}
