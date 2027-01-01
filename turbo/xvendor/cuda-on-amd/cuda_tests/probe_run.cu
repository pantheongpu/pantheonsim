// probe_run: the 15 typical kernels of probe_kernels.cu, each launched on its own with deterministic inputs; per kernel the launch
// status, the sync status and the output words (hex, exact bits) are printed. Run natively and through the shim, stdout compared.
#include <cuda_runtime.h>
#include <cstdio>
struct Pair { float a; int b; };
__constant__ float c_tab[16];
__device__ int g_counter;
__global__ void k_saxpy(float a, const float *x, float *y, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = a * x[i] + y[i]; }
__global__ void k_dynshared(float *out, int n) { extern __shared__ float s[]; int t = threadIdx.x; s[t] = t; __syncthreads(); if (t < n) out[t] = s[(t + 1) % blockDim.x]; }
__global__ void k_atomic(int *c, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) atomicAdd(c, 1); }
__global__ void k_shfl(float *out) { float v = threadIdx.x; for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o); if (threadIdx.x == 0) out[blockIdx.x] = v; }
__global__ void k_math(float *x, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) x[i] = sqrtf(x[i]) + expf(x[i] * 0.01f) + sinf(x[i]); }
__global__ void k_struct(Pair p, float *out) { out[0] = p.a + p.b; }
__global__ void k_const(float *out) { out[threadIdx.x] = c_tab[threadIdx.x & 15]; }
__global__ void k_global_var(int *out) { out[threadIdx.x] = g_counter + (int)threadIdx.x; }
__global__ void k_local(float *out, int n) { float t[8]; for (int i = 0; i < 8; i++) t[i] = i * n; float s = 0; for (int i = 0; i < 8; i++) s += t[(threadIdx.x + i) & 7]; out[threadIdx.x] = s; }
__global__ void k_vec4(const float4 *in, float4 *out) { out[threadIdx.x] = in[threadIdx.x]; }
__global__ void k_ftz_div(float *x, float *y) { x[threadIdx.x] = x[threadIdx.x] / y[threadIdx.x]; }
__global__ void k_printf() { if (threadIdx.x == 0) printf("hi\n"); }

template <typename T> __global__ void k_tmpl(T *x, T v) { x[threadIdx.x] += v; }
template __global__ void k_tmpl<int>(int *, int);
template __global__ void k_tmpl<double>(double *, double);
__device__ float helper(float v) { return v * 2.0f + 1.0f; }
__global__ void k_call(float *x) { x[threadIdx.x] = helper(x[threadIdx.x]); }

static unsigned fnv(const void* p, size_t n) { const unsigned char* b = (const unsigned char*)p; unsigned h = 2166136261u; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 16777619u; } return h; }
#define SHOW(name, ptr, bytes) do { cudaError_t l = cudaGetLastError(), s = cudaDeviceSynchronize(); \
  printf("%-14s launch=%d sync=%d", name, (int)l, (int)s); \
  if (l == cudaSuccess && s == cudaSuccess) { unsigned char* h = (unsigned char*)malloc(bytes); cudaMemcpy(h, ptr, bytes, cudaMemcpyDeviceToHost); printf(" fnv=%08x words:", fnv(h, bytes)); \
    for (size_t i = 0; i < (bytes) / 4 && i < 6; i++) printf(" %08x", ((unsigned*)h)[i]); free(h); } printf("\n"); cudaGetLastError(); } while (0)
int main() {
  const int n = 256;
  float *x, *y, *o; int *ci; float4 *v4a, *v4b; double *dd;
  cudaMalloc(&x, n * 4); cudaMalloc(&y, n * 4); cudaMalloc(&o, 4096); cudaMalloc(&ci, 4096); cudaMalloc(&v4a, n * 16); cudaMalloc(&v4b, n * 16); cudaMalloc(&dd, n * 8);
  float hx[n], hy[n]; float4 hv[n]; double hd[n];
  for (int i = 0; i < n; i++) { hx[i] = 1.0f + i * 0.25f; hy[i] = 3.0f + (i % 7); hv[i] = make_float4(i, i + 1, i + 2, i + 3); hd[i] = i * 0.5; }
  auto reset = [&]() { cudaMemcpy(x, hx, n * 4, cudaMemcpyHostToDevice); cudaMemcpy(y, hy, n * 4, cudaMemcpyHostToDevice); cudaMemset(o, 0, 4096); cudaMemset(ci, 0, 4096);
                       cudaMemcpy(v4a, hv, n * 16, cudaMemcpyHostToDevice); cudaMemset(v4b, 0, n * 16); cudaMemcpy(dd, hd, n * 8, cudaMemcpyHostToDevice); };
  reset(); k_saxpy<<<2, 128>>>(2.5f, x, y, n); SHOW("k_saxpy", y, n * 4);
  reset(); k_dynshared<<<1, 64, 64 * 4>>>(o, 64); SHOW("k_dynshared", o, 64 * 4);
  reset(); k_atomic<<<4, 64>>>(ci, n); SHOW("k_atomic", ci, 4);
  reset(); k_shfl<<<2, 64>>>(o); SHOW("k_shfl", o, 2 * 4);
  reset(); k_math<<<2, 128>>>(x, n); SHOW("k_math", x, n * 4);
  reset(); { struct Pair p = {1.5f, 7}; k_struct<<<1, 1>>>(p, o); SHOW("k_struct", o, 4); }
  reset(); { float tab[16]; for (int i = 0; i < 16; i++) tab[i] = i * 3.0f; cudaError_t e = cudaMemcpyToSymbol(c_tab, tab, sizeof tab); printf("memcpyToSymbol(c_tab)=%d\n", (int)e); }
  k_const<<<1, 32>>>(o); SHOW("k_const", o, 32 * 4);
  reset(); { int g = 100; cudaError_t e = cudaMemcpyToSymbol(g_counter, &g, 4); printf("memcpyToSymbol(g_counter)=%d\n", (int)e); }
  k_global_var<<<1, 32>>>(ci); SHOW("k_global_var", ci, 32 * 4);
  reset(); k_local<<<1, 32>>>(o, 3); SHOW("k_local", o, 32 * 4);
  reset(); k_vec4<<<1, n>>>(v4a, v4b); SHOW("k_vec4", v4b, n * 16);
  reset(); k_ftz_div<<<1, 128>>>(x, y); SHOW("k_ftz_div", x, 128 * 4);
  reset(); k_printf<<<1, 32>>>(); { cudaError_t l = cudaGetLastError(), s = cudaDeviceSynchronize(); printf("k_printf       launch=%d sync=%d\n", (int)l, (int)s); }
  reset(); k_tmpl<int><<<1, 64>>>(ci, 5); SHOW("k_tmpl<int>", ci, 64 * 4);
  reset(); k_tmpl<double><<<1, 64>>>(dd, 1.25); SHOW("k_tmpl<double>", dd, 64 * 8);
  reset(); k_call<<<1, 128>>>(x); SHOW("k_call", x, 128 * 4);
  return 0;
}
