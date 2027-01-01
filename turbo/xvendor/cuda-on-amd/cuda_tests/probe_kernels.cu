// translator coverage probe: typical kernels, one construct each. Only compiled to PTX (nvcc -ptx), never run.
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
int main() { return 0; }
