// hipModuleLaunchKernel with the `extra` form (HIP_LAUNCH_PARAM_BUFFER_POINTER / BUFFER_SIZE / END): one packed argument buffer.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#define CK(x) do{hipError_t e=(x); if(e!=hipSuccess){fprintf(stderr,"%s:%d %s -> %d\n",__FILE__,__LINE__,#x,(int)e); exit(2);}}while(0)
int main(int argc, char** argv) {
  hipModule_t m; CK(hipModuleLoad(&m, argv[1])); std::string od = argv[2];
  const int N = 5000; std::vector<float> a(N), b(N), c(N, -1.f);
  for (int i = 0; i < N; i++) { a[i] = i * 0.5f - 100.f; b[i] = (float)(i % 13); }
  float *da, *db, *dc; CK(hipMalloc(&da, N * 4)); CK(hipMalloc(&db, N * 4)); CK(hipMalloc(&dc, N * 4));
  CK(hipMemcpy(da, a.data(), N * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(db, b.data(), N * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(dc, c.data(), N * 4, hipMemcpyHostToDevice));
  hipFunction_t f; CK(hipModuleGetFunction(&f, m, "vector_add"));
  struct { float* a; float* b; float* c; int n; } args = {da, db, dc, N};      // sizeof == 32 (tail padding), explicit args end at 28
  size_t size = sizeof(args);
  void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
  CK(hipModuleLaunchKernel(f, (N + 255) / 256, 1, 1, 256, 1, 1, 0, 0, nullptr, extra));
  CK(hipDeviceSynchronize());
  CK(hipMemcpy(c.data(), dc, N * 4, hipMemcpyDeviceToHost));
  FILE* fo = fopen((od + "/extra_vadd.bin").c_str(), "wb"); fwrite(c.data(), 4, N, fo); fclose(fo);
  int bad = 0; for (int i = 0; i < N; i++) bad += (c[i] != a[i] + b[i]);
  printf("extra-form launch: %d mismatches vs host sum\n", bad);
  return bad ? 1 : 0;
}
