// Times lifted PTX against the nvcc cubin built from the same source, same launch path (cuLaunchKernel + cuEvents).
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#define CK(x) do{CUresult r=(x); if(r){const char*s; cuGetErrorString(r,&s); fprintf(stderr,"%s:%d %s %s\n",__FILE__,__LINE__,#x,s); exit(2);}}while(0)
static double tk(CUfunction f, unsigned gx, unsigned gy, unsigned bx, unsigned by, void** a, int reps) {
  CUevent e0, e1; CK(cuEventCreate(&e0, 0)); CK(cuEventCreate(&e1, 0));
  for (int i = 0; i < 2; i++) CK(cuLaunchKernel(f, gx, gy, 1, bx, by, 1, 0, 0, a, 0)); CK(cuCtxSynchronize());
  std::vector<float> t;
  for (int i = 0; i < reps; i++) { CK(cuEventRecord(e0, 0)); CK(cuLaunchKernel(f, gx, gy, 1, bx, by, 1, 0, 0, a, 0)); CK(cuEventRecord(e1, 0)); CK(cuEventSynchronize(e1)); float ms; CK(cuEventElapsedTime(&ms, e0, e1)); t.push_back(ms); }
  std::sort(t.begin(), t.end()); return t[t.size() / 2];
}
int main(int argc, char** argv) {
  CK(cuInit(0)); CUdevice d; CK(cuDeviceGet(&d, 0)); CUcontext c; CK(cuDevicePrimaryCtxRetain(&c, d)); CK(cuCtxSetCurrent(c));
  CUmodule ml, mr; CK(cuModuleLoad(&ml, argv[1])); CK(cuModuleLoad(&mr, argv[2]));
  const int n = 1024; CUdeviceptr A, B, C, O, X; CK(cuMemAlloc(&A, n * n * 4)); CK(cuMemAlloc(&B, n * n * 4)); CK(cuMemAlloc(&C, n * n * 4)); CK(cuMemAlloc(&O, 1 << 22)); CK(cuMemAlloc(&X, 1 << 22));
  std::vector<float> h(n * n); for (int i = 0; i < n * n; i++) h[i] = (float)(i % 17) * 0.1f; CK(cuMemcpyHtoD(A, h.data(), n * n * 4)); CK(cuMemcpyHtoD(B, h.data(), n * n * 4)); CK(cuMemcpyHtoD(X, h.data(), 1 << 20));
  int iters = 8192, nn = n, nx = 1 << 18; float fa = 0.9999f, fb = 0.0001f;
  void* a_spin[] = {&O, &iters, &fa, &fb}; void* a_gemm[] = {&A, &B, &C, &nn}; void* a_div[] = {&X, &O, &nx};
  printf("%-12s %12s %12s %8s\n", "kernel", "lifted(ms)", "native(ms)", "ratio");
  struct { const char* nm; unsigned gx, gy, bx, by; void** a; } cs[] = {
    {"spin_fma", 4096, 1, 256, 1, a_spin}, {"gemm_naive", n / 16, n / 16, 16, 16, a_gemm}, {"tile_gemm", n / 16, n / 16, 16, 16, a_gemm}, {"divsqrt", nx / 256, 1, 256, 1, a_div}};
  for (auto& k : cs) {
    CUfunction fl, fr; CK(cuModuleGetFunction(&fl, ml, k.nm)); CK(cuModuleGetFunction(&fr, mr, k.nm));
    double tl = tk(fl, k.gx, k.gy, k.bx, k.by, k.a, 15), tr = tk(fr, k.gx, k.gy, k.bx, k.by, k.a, 15);
    printf("%-12s %12.4f %12.4f %8.3f\n", k.nm, tl, tr, tl / tr);
  }
}
