// __device__ / __constant__ globals, hipMemcpyToSymbol / FromSymbol / hipGetSymbolAddress, dynamic LDS via <<<>>>, extra launch form.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#define CK(x) do{hipError_t e=(x); if(e!=hipSuccess){fprintf(stderr,"%s:%d %s -> %d\n",__FILE__,__LINE__,#x,(int)e); exit(2);}}while(0)

__device__ float g_arr[256];
__constant__ int c_coef[16];
__device__ int g_counter = 7;
__device__ float g_init[4] = {1.5f, 2.5f, 3.5f, 4.5f};

__global__ void use_globals(float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { out[i] = g_arr[i & 255] * (float)c_coef[i & 15] + g_init[i & 3] + (float)g_counter; }
  if (i == 0) g_counter = g_counter * 3 + 1;          // write to a device global
  if (i < 256) g_arr[i] += 1.0f;
}
__global__ void dyn_lds(const float* in, float* out, int n) {
  extern __shared__ float dyn[];
  int t = threadIdx.x, i = blockIdx.x * blockDim.x + threadIdx.x;
  dyn[t] = in[i] * 2.0f; __syncthreads();
  out[i] = dyn[blockDim.x - 1 - t] + dyn[t];
}
int main(int argc, char** argv) {
  std::string od = argv[1];
  auto dump = [&](const char* name, const void* p, size_t n) { std::string path = od + "/" + name; FILE* f = fopen(path.c_str(), "wb"); fwrite(p, 1, n, f); fclose(f); };
  std::vector<float> h(256); for (int i = 0; i < 256; i++) h[i] = (float)i * 0.25f - 7.f;
  int coef[16]; for (int i = 0; i < 16; i++) coef[i] = i * 3 - 5;
  CK(hipMemcpyToSymbol(HIP_SYMBOL(g_arr), h.data(), sizeof h[0] * 256));
  CK(hipMemcpyToSymbol(HIP_SYMBOL(c_coef), coef, sizeof coef));
  float* d; CK(hipMalloc(&d, 1000 * 4));
  use_globals<<<4, 256>>>(d, 1000);
  CK(hipDeviceSynchronize());
  std::vector<float> o(1000); CK(hipMemcpy(o.data(), d, 4000, hipMemcpyDeviceToHost));
  dump("g_out.bin", o.data(), 4000);
  std::vector<float> back(256); CK(hipMemcpyFromSymbol(back.data(), HIP_SYMBOL(g_arr), 256 * 4)); dump("g_arr_after.bin", back.data(), 1024);
  int cnt = 0; CK(hipMemcpyFromSymbol(&cnt, HIP_SYMBOL(g_counter), 4)); dump("g_counter.bin", &cnt, 4);
  float init[4]; CK(hipMemcpyFromSymbol(init, HIP_SYMBOL(g_init), 16)); dump("g_init.bin", init, 16);
  void* addr = nullptr; CK(hipGetSymbolAddress(&addr, HIP_SYMBOL(g_counter))); printf("symbol address non-null: %d\n", addr != nullptr);
  // dynamic LDS
  float* din; float* dout; CK(hipMalloc(&din, 4096 * 4)); CK(hipMalloc(&dout, 4096 * 4));
  std::vector<float> in(4096); for (int i = 0; i < 4096; i++) in[i] = (float)(i % 97) * 0.5f; CK(hipMemcpy(din, in.data(), 4096 * 4, hipMemcpyHostToDevice));
  dyn_lds<<<16, 256, 256 * sizeof(float)>>>(din, dout, 4096);
  CK(hipDeviceSynchronize());
  std::vector<float> r(4096); CK(hipMemcpy(r.data(), dout, 4096 * 4, hipMemcpyDeviceToHost)); dump("dyn_out.bin", r.data(), 4096 * 4);
  printf("globals ok counter=%d\n", cnt);
  return 0;
}
