// Times the lifted PTX module and the hand-written CUDA cubin through the SAME cuLaunchKernel path with cuEvents.
// usage: bench lifted.ptx ref.cubin [kernel-name-suffix-for-mangling]
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <string>
#define CK(x) do{CUresult r=(x); if(r){const char*s; cuGetErrorString(r,&s); fprintf(stderr,"%s:%d %s %s\n",__FILE__,__LINE__,#x,s); exit(2);}}while(0)
static double time_kernel(CUfunction f, unsigned grid, unsigned block, void** args, int reps) {
  CUevent a, b; CK(cuEventCreate(&a, 0)); CK(cuEventCreate(&b, 0));
  for (int i = 0; i < 3; i++) CK(cuLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, 0, args, 0));
  CK(cuCtxSynchronize());
  std::vector<float> t;
  for (int i = 0; i < reps; i++) {
    CK(cuEventRecord(a, 0)); CK(cuLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, 0, args, 0)); CK(cuEventRecord(b, 0));
    CK(cuEventSynchronize(b)); float ms; CK(cuEventElapsedTime(&ms, a, b)); t.push_back(ms);
  }
  std::sort(t.begin(), t.end()); return t[t.size() / 2];
}
int main(int argc, char** argv) {
  CK(cuInit(0)); CUdevice d; CK(cuDeviceGet(&d, 0)); CUcontext c; CK(cuDevicePrimaryCtxRetain(&c, d)); CK(cuCtxSetCurrent(c));
  CUmodule ml, mr; CK(cuModuleLoad(&ml, argv[1])); CK(cuModuleLoad(&mr, argv[2]));
  const int N = 1 << 25; size_t B = (size_t)N * 4;
  CUdeviceptr da, db, dc, dout, df, di;
  CK(cuMemAlloc(&da, B)); CK(cuMemAlloc(&db, B)); CK(cuMemAlloc(&dc, B)); CK(cuMemAlloc(&dout, 1 << 20)); CK(cuMemAlloc(&df, B)); CK(cuMemAlloc(&di, B));
  std::vector<float> h(N); for (int i = 0; i < N; i++) h[i] = (float)(i % 977) * 0.37f;
  CK(cuMemcpyHtoD(da, h.data(), B)); CK(cuMemcpyHtoD(db, h.data(), B));
  std::vector<int> xi(N); for (int i = 0; i < N; i++) xi[i] = (int)(((unsigned)i * 2654435761u) >> 16) % 4000 - 500;
  CK(cuMemcpyHtoD(di, xi.data(), B));
  struct K { const char* name; unsigned grid, block; };
  int n = N; float alpha = 0.75f;
  void* a_va[] = {&da, &db, &dc, &n}; void* a_bs[] = {&da, &dout, &n}; void* a_mx[] = {&di, &df, &dc, &n, &alpha};
  struct Case { const char* name; unsigned grid, block; void** args; double bytes; } cs[] = {
    {"vector_add", (unsigned)((N + 255) / 256), 256, a_va, 3.0 * B}, {"block_sum", 1024, 256, a_bs, (double)B},
    {"mix", (unsigned)((N + 255) / 256), 256, a_mx, 3.0 * B}};
  printf("%-12s %12s %12s %8s %14s\n", "kernel", "lifted(ms)", "native(ms)", "ratio", "native GB/s");
  for (auto& k : cs) {
    CUfunction fl, fr; CK(cuModuleGetFunction(&fl, ml, k.name)); CK(cuModuleGetFunction(&fr, mr, k.name));
    double tl = time_kernel(fl, k.grid, k.block, k.args, 30), tr = time_kernel(fr, k.grid, k.block, k.args, 30);
    printf("%-12s %12.4f %12.4f %8.3f %14.1f\n", k.name, tl, tr, tl / tr, k.bytes / (tr * 1e-3) / 1e9);
  }
  return 0;
}
