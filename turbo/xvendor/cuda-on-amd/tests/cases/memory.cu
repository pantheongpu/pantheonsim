// vector loads/stores, local memory, device functions, constant/global variables, generic pointers,
// dynamic shared memory, 8/16-bit accesses
extern "C" __global__ void vec_ldst(const float4* in4, float4* out4, const int2* in2, int2* out2,
                                    const int4* ini4, int4* outi4, int n) {
  __shared__ float4 s[256];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float4 v = in4[i];
    s[threadIdx.x] = make_float4(v.w, v.z, v.y, v.x);
    int2 w = in2[i];
    out2[i] = make_int2(w.y, w.x + 1);
    int4 q = ini4[i];
    outi4[i] = make_int4(q.z, q.w, q.x, q.y);
  }
  __syncthreads();
  if (i < n) out4[i] = s[(threadIdx.x + 1) & 255];
}

extern "C" __global__ void local_arr(const int* idx, int* out, int n) {
  int a[32];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  for (int k = 0; k < 32; k++) a[k] = k * 3 + (int)threadIdx.x;
  unsigned j = idx[i] & 31;
  int s = 0;
  for (int k = 0; k < 8; k++) { a[(j + k) & 31] += k; s += a[(j * 3 + k) & 31]; }
  if (i < n) out[i] = s;
}

__device__ __noinline__ int mix(int a, int b) { int r = a; for (int k = 0; k < 4; k++) r = r * 31 + b + k; return r; }
__device__ __noinline__ float poly(float x, float c) { return x * x * c + x; }
__device__ __noinline__ unsigned long long widen(unsigned a, unsigned b) { return ((unsigned long long)a << 32) | b; }

extern "C" __global__ void call_fn(const int* a, const float* x, int* oi, float* of, unsigned long long* ow, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    oi[i] = mix(a[i], i);
    of[i] = poly(x[i], 0.5f) + poly(x[i] + 1.0f, 2.0f);
    ow[i] = widen(a[i], i);
  }
}

__constant__ float c_tab[16];
__constant__ int c_init[4] = {10, 20, 30, 40};
__device__ int d_counter;
__device__ int d_tab[4] = {1000, 2000, 3000, 4000};
extern "C" __global__ void const_mem(const int* idx, float* o1, int* o2, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    o1[i] = c_tab[idx[i] & 15] * 2.0f;
    o2[i] = c_init[i & 3] + d_tab[(i >> 2) & 3];
    atomicAdd(&d_counter, 1);
  }
}

__device__ __noinline__ float bump(float* p, int k) { p[k] = p[k] * 2.0f + 1.0f; return p[k]; }
extern "C" __global__ void generic_ptr(float* g, float* out, int n) {
  __shared__ float s[128];
  int t = threadIdx.x;
  s[t] = g[blockIdx.x * 128 + t];
  __syncthreads();
  float r = bump(s, t);                              // generic pointer to shared memory
  float r2 = bump(g + blockIdx.x * 128, t);          // generic pointer to global memory
  out[blockIdx.x * 128 + t] = r + r2 * 0.5f;
}

extern "C" __global__ void dyn_small(const unsigned char* b8, const short* s16, const unsigned short* u16,
                                     unsigned char* ob8, short* os16, unsigned* o32, int n) {
  extern __shared__ unsigned char dyn[];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  dyn[threadIdx.x] = b8[i] + 1;
  __syncthreads();
  unsigned char left = dyn[(threadIdx.x + 1) % blockDim.x];
  if (i < n) {
    ob8[i] = left;
    os16[i] = (short)(s16[i] * 3 - 1);
    o32[i] = (unsigned)(signed char)b8[i] + (unsigned)u16[i] + (unsigned)(int)s16[i];
  }
}

// big dynamically indexed local array: forces real scratch (private) memory on AMD, also in hipcc's own output
extern "C" __global__ void local_big(const int* idx, int* out, int n) {
  int a[300];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  for (int k = 0; k < 300; k++) a[k] = k * 7 + i;
  int j = idx[i];
  int s = 0;
  for (int k = 0; k < 16; k++) { a[(j + k * 13) % 300] ^= k; s += a[(j * 5 + k) % 300]; }
  if (i < n) out[i] = s;
}
