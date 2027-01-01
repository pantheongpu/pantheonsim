// Round 33 part G (docs/amddelta-r33.md): what the delta copies must get right, as a HIP program with its own CPU reference. Run by run_stub.sh under the
// simulator with the AMD card path on a stand-in card (stub_hip.cpp), and on a real card by pod.sh. Kernels scale, saxpy and add_one go to the card;
// negate_odd is one the stand-in does not have, so the simulator runs it between card launches (its writes must reach the card). Host copies of
// part of a page, a memset, a device-to-device copy, a free and an allocation again at the same address, and a launch that changes nothing.
// Prints "delta_test checksum=<hex> PASS" (or FAIL with the first difference).
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

__global__ void scale(float* x, float s, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] *= s;
}
__global__ void saxpy(float* y, const float* x, float a, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i] + y[i];
}
__global__ void add_one(int* x, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] += 1;
}
__global__ void negate_odd(float* x, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && (i % 7) == 3) x[i] = -x[i];
}

#define CK(e)                                                               \
  do {                                                                      \
    hipError_t r_ = (e);                                                    \
    if (r_ != hipSuccess) {                                                 \
      std::printf("delta_test %s: %s FAIL\n", #e, hipGetErrorString(r_)); \
      return 1;                                                             \
    }                                                                       \
  } while (0)

static unsigned blocks(int n) { return (n + 255) / 256; }

int main(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 3 * 1024 * 1024 + 123;   // ~12 MiB of floats, not a whole number of pages
  const int m = 100000;
  std::vector<float> x(n), y(n, 0.0f), z(n);
  std::vector<int> f(m, 0);
  for (int i = 0; i < n; ++i) x[i] = static_cast<float>(i % 1000) * 0.25f;
  float *dx, *dy, *dz;
  int* df;
  CK(hipMalloc(&dx, n * 4));
  CK(hipMalloc(&dy, n * 4));
  CK(hipMalloc(&df, m * 4));
  CK(hipMemcpy(dx, x.data(), n * 4, hipMemcpyHostToDevice));
  CK(hipMemset(df, 0, m * 4));
  CK(hipMemset(dy, 0, n * 4));
  auto sc = [&](float s) {
    hipLaunchKernelGGL(scale, dim3(blocks(n)), dim3(256), 0, 0, dx, s, n);
    for (float& v : x) v *= s;
  };
  // 1. a launch, then one that changes nothing (x * 1)
  sc(2.0f);
  sc(1.0f);
  // 2. the host changes part of two pages in the middle, at an odd offset
  const int at = 1000003, len = 1500;
  for (int i = 0; i < len; ++i) x[at + i] = -7.5f + i;
  CK(hipMemcpy(dx + at, x.data() + at, len * 4, hipMemcpyHostToDevice));
  sc(3.0f);
  // 3. the simulator writes (negate_odd: not on the stand-in card), between card launches; and add_one on f, several times
  for (int r = 0; r < 3; ++r) {
    hipLaunchKernelGGL(negate_odd, dim3(blocks(n)), dim3(256), 0, 0, dx, n);
    for (int i = 0; i < n; ++i)
      if (i % 7 == 3) x[i] = -x[i];
    hipLaunchKernelGGL(add_one, dim3(blocks(m)), dim3(256), 0, 0, df, m);
    for (int& v : f) v += 1;
    sc(0.5f);
  }
  // 4. a memset of part of y, then saxpy
  CK(hipMemset(dy + 5000, 0x40, 4000 * 4));   // 0x40404040 = 3.0039215f
  {
    float v;
    std::memset(&v, 0x40, 4);
    for (int i = 5000; i < 9000; ++i) y[i] = v;
  }
  hipLaunchKernelGGL(saxpy, dim3(blocks(n)), dim3(256), 0, 0, dy, dx, 0.5f, n);
  for (int i = 0; i < n; ++i) y[i] = 0.5f * x[i] + y[i];
  // 5. free y, allocate z (the same address, most likely), fill part of it from x on the device, the rest from the host
  CK(hipFree(dy));
  CK(hipMalloc(&dz, n * 4));
  for (int i = 0; i < n; ++i) z[i] = 1.0f + (i & 15);
  CK(hipMemcpy(dz, z.data(), n * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dz + 77, dx + 77, 300000 * 4, hipMemcpyDeviceToDevice));
  for (int i = 77; i < 77 + 300000; ++i) z[i] = x[i];
  hipLaunchKernelGGL(saxpy, dim3(blocks(n)), dim3(256), 0, 0, dz, dx, 2.0f, n);
  for (int i = 0; i < n; ++i) z[i] = 2.0f * x[i] + z[i];
  sc(1.0f);
  CK(hipDeviceSynchronize());
  // 6. read everything back and compare
  std::vector<float> gx(n), gz(n), gy(n);
  std::vector<int> gf(m);
  CK(hipMemcpy(gx.data(), dx, n * 4, hipMemcpyDeviceToHost));
  CK(hipMemcpy(gz.data(), dz, n * 4, hipMemcpyDeviceToHost));
  CK(hipMemcpy(gf.data(), df, m * 4, hipMemcpyDeviceToHost));
  uint64_t h = 1469598103934665603ull;
  auto mixin = [&](const void* p, size_t b) {
    const unsigned char* c = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < b; ++i) h = (h ^ c[i]) * 1099511628211ull;
  };
  mixin(gx.data(), n * 4), mixin(gz.data(), n * 4), mixin(gf.data(), m * 4);
  for (int i = 0; i < n; ++i)
    if (std::memcmp(&gx[i], &x[i], 4) || std::memcmp(&gz[i], &z[i], 4)) {
      std::printf("delta_test checksum=%016llx x[%d]=%g want %g z[%d]=%g want %g FAIL\n", (unsigned long long)h, i, gx[i], x[i], i, gz[i], z[i]);
      return 1;
    }
  for (int i = 0; i < m; ++i)
    if (gf[i] != f[i]) {
      std::printf("delta_test checksum=%016llx f[%d]=%d want %d FAIL\n", (unsigned long long)h, i, gf[i], f[i]);
      return 1;
    }
  std::printf("delta_test checksum=%016llx PASS\n", (unsigned long long)h);
  return 0;
}
