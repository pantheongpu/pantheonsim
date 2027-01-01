// An ordinary HIP program (kernels compiled into the binary, <<<>>> launches, streams, events,
// memset, async copies).  Built once with stock hipcc for gfx1030; the same binary runs on the RX 6800
// (stock libamdhip64) and on an NVIDIA GPU (libamdhip64.so.7 shim substituted through LD_LIBRARY_PATH).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#define CK(x) do{hipError_t e=(x); if(e!=hipSuccess){fprintf(stderr,"%s:%d %s -> %d %s\n",__FILE__,__LINE__,#x,(int)e,hipGetErrorString(e)); exit(2);}}while(0)

__global__ void vector_add(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}
__global__ void block_sum(const float* in, float* out, int n) {
  __shared__ float sm[256];
  int tid = threadIdx.x; float acc = 0.0f;
  for (int i = blockIdx.x * 256 + tid; i < n; i += gridDim.x * 256) acc += in[i];
  sm[tid] = acc; __syncthreads();
  for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }
  if (tid == 0) out[blockIdx.x] = sm[0];
}
__global__ void fill(int* p, int n, int v) { int i = blockIdx.x*blockDim.x+threadIdx.x; if (i<n) p[i] = v + i; }

static void dump(const std::string& dir, const char* name, const void* p, size_t n) {
  std::string path = dir + "/" + name; FILE* f = fopen(path.c_str(), "wb"); fwrite(p, 1, n, f); fclose(f);
}
int main(int argc, char** argv) {
  std::string od = argv[1];
  hipDeviceProp_t pr; CK(hipGetDeviceProperties(&pr, 0));
  printf("device: %s warp=%d maxThreadsPerBlock=%d totalGlobalMem>0:%d\n", pr.name, pr.warpSize, pr.maxThreadsPerBlock, pr.totalGlobalMem > 0);
  int cnt = 0; CK(hipGetDeviceCount(&cnt)); CK(hipSetDevice(0));
  const int N = 100003;
  std::vector<float> a(N), b(N), c(N, -1.f);
  for (int i = 0; i < N; i++) { a[i] = (float)(i % 977) * 0.37f - 11.f; b[i] = (float)(i % 131) * 1.13f + 0.5f; }
  float *da, *db, *dc, *dout; int* di;
  CK(hipMalloc(&da, N*4)); CK(hipMalloc(&db, N*4)); CK(hipMalloc(&dc, N*4)); CK(hipMalloc(&dout, 400*4)); CK(hipMalloc(&di, N*4));
  hipStream_t s; CK(hipStreamCreate(&s));
  hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
  CK(hipMemcpyAsync(da, a.data(), N*4, hipMemcpyHostToDevice, s));
  CK(hipMemcpy(db, b.data(), N*4, hipMemcpyHostToDevice));
  CK(hipMemset(dc, 0xff, N*4));                       // 0xffffffff = NaN pattern; kernel overwrites all but the tail
  CK(hipEventRecord(e0, s));
  hipLaunchKernelGGL(vector_add, dim3((N + 255) / 256), dim3(256), 0, s, da, db, dc, N - 7);
  CK(hipEventRecord(e1, s)); CK(hipEventSynchronize(e1));
  float ms = -1; CK(hipEventElapsedTime(&ms, e0, e1)); printf("vector_add kernel time >= 0: %d\n", ms >= 0);
  CK(hipMemcpy(c.data(), dc, N*4, hipMemcpyDeviceToHost));
  dump(od, "app_vector_add.bin", c.data(), N*4);
  CK(hipMemset(dout, 0, 400*4));
  block_sum<<<37, 256, 0, s>>>(da, dout, N);
  CK(hipStreamSynchronize(s));
  std::vector<float> o(400); CK(hipMemcpy(o.data(), dout, 400*4, hipMemcpyDeviceToHost));
  dump(od, "app_block_sum.bin", o.data(), 400*4);
  fill<<<(N+255)/256, 256>>>(di, N, 1000);
  CK(hipDeviceSynchronize());
  CK(hipGetLastError());
  std::vector<int> iv(N); CK(hipMemcpy(iv.data(), di, N*4, hipMemcpyDeviceToHost));
  dump(od, "app_fill.bin", iv.data(), N*4);
  CK(hipMemcpy(dc, da, N*4, hipMemcpyDeviceToDevice));
  CK(hipMemcpy(c.data(), dc, N*4, hipMemcpyDeviceToHost));
  printf("d2d copy ok: %d\n", memcmp(c.data(), a.data(), N*4) == 0);
  CK(hipFree(da)); CK(hipFree(db)); CK(hipFree(dc)); CK(hipFree(dout)); CK(hipFree(di));
  CK(hipStreamDestroy(s)); CK(hipEventDestroy(e0)); CK(hipEventDestroy(e1));
  printf("app ok c...\n");
  return 0;
}
