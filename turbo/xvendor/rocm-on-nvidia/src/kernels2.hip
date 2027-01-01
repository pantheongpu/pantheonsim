// Directed coverage kernels for instruction families that vector_add/block_sum/mix do not reach.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define GI (blockIdx.x * blockDim.x + threadIdx.x)

// uniform (SGPR) integer work: s_sub, s_mul, s_lshr, s_ashr, s_cmp, s_cbranch_scc*, s_cselect, s_add_i32 ...
extern "C" __global__ void k_scalar(int* out, int n, int a, int b, unsigned u) {
  int acc = 0;
  for (int k = 0; k < a; k++) {
    if (((b >> k) & 1) == 0) acc += k * b; else acc -= (b - k);
    acc = (acc >> 3) ^ (int)(u >> (k & 7));
    if (acc < -50000) acc = -acc;
    if (k == 5) acc = (a > b) ? acc + 3 : acc - 3;
  }
  int i = GI; if (i < n) out[i] = acc + i;
}
// vector integer ops: v_sub_nc, v_mul_lo, v_min/max i32/u32, v_lshl_or ...
extern "C" __global__ void k_vint(const int* x, const int* y, int* o, int n) {
  int i = GI; if (i >= n) return;
  int a = x[i], b = y[i];
  unsigned ua = (unsigned)a, ub = (unsigned)b;
  int r = min(a, b) * 3 - max(a, b) + (int)min(ua, ub) - (int)max(ua, ub) + a * b;
  r ^= (a << 3) | (b & 7);
  r += (a - b) + (int)((ua >> 5) | (ub << 2));
  o[i] = r;
}
// float ALU + conversions: v_sub_f32, v_fma_f32, v_min/max_f32, v_cvt_f32_i32/u32, v_cvt_i32_f32/u32_f32, floor/ceil/trunc/rint
extern "C" __global__ void k_float(const float* x, const float* y, float* o, int* oi, unsigned* ou, int n) {
  int i = GI; if (i >= n) return;
  float a = x[i], b = y[i];
  float r = fmaf(a, b, y[i]) - fminf(a, b) + fmaxf(a, b) * 0.5f + (float)(int)i + (float)(unsigned)(i * 3);
  r += floorf(a) + ceilf(b) - truncf(a * 0.3f) + rintf(b * 1.7f);
  o[i] = r;
  oi[i] = (int)(a * 1e7f);              // saturates for large values
  ou[i] = (unsigned)fabsf(b * 1e8f);
}
// memory shapes: global_load_ubyte/sbyte/ushort/sshort/dwordx2/dwordx4, global_store_byte/short/dwordx2/dwordx4
extern "C" __global__ void k_mem(const unsigned char* b, const signed char* sb, const unsigned short* us, const short* ss,
                                 const float2* f2, const float4* f4, int* o, float2* o2, float4* o4, unsigned char* ob, short* os, int n) {
  int i = GI; if (i >= n) return;
  o[i] = b[i] + sb[i] * 3 + us[i] * 5 + ss[i] * 7;
  o2[i] = make_float2(f2[i].y, f2[i].x + 1.0f);
  float4 v = f4[i]; o4[i] = make_float4(v.w, v.z, v.y, v.x);
  int t1 = b[i] + i, t2 = ss[i] - i; asm volatile("" : "+v"(t1), "+v"(t2));   // keep the arithmetic 32-bit
  ob[i] = (unsigned char)t1; os[i] = (short)t2;
}
// ds_write2 / ds_read2
extern "C" __global__ void k_lds2(const float* in, float* out, int n) {
  __shared__ float sm[512];
  int t = threadIdx.x, i = GI;
  sm[t] = in[i]; sm[t + 256] = in[i] * 2.0f;           // two stores per thread, 256 words apart
  __syncthreads();
  out[i] = sm[t ^ 1] + sm[(t ^ 1) + 256];              // two loads from one base
}
// f32 approximations (hardware transcendental instructions)
extern "C" __global__ void k_transc(const float* x, float* o, int n) {
  int i = GI; if (i >= n) return;
  float a = x[i];
  o[i * 6 + 0] = __builtin_amdgcn_sqrtf(a); o[i * 6 + 1] = __builtin_amdgcn_rcpf(a); o[i * 6 + 2] = __builtin_amdgcn_exp2f(a * 0.05f);
  o[i * 6 + 3] = __builtin_amdgcn_logf(a);  o[i * 6 + 4] = __builtin_amdgcn_sinf(a * 0.01f); o[i * 6 + 5] = __builtin_amdgcn_cosf(a * 0.01f);
}
// library math and division (the compiler's multi-instruction expansions)
extern "C" __global__ void k_libm(const float* x, const float* y, float* o, int n) {
  int i = GI; if (i >= n) return;
  float a = x[i], b = y[i];
  o[i * 4 + 0] = a / b; o[i * 4 + 1] = sqrtf(a); o[i * 4 + 2] = expf(a * 0.01f); o[i * 4 + 3] = sinf(a * 0.1f) + logf(a) + rsqrtf(a);
}
// readlane / readfirstlane
extern "C" __global__ void k_lane(const int* x, int* o, int n) {
  int i = GI; if (i >= n) return;
  int v = x[i];
  o[i * 2 + 0] = __builtin_amdgcn_readlane(v, 5) + threadIdx.x;
  int w = (v & 1) ? v : -v;
  o[i * 2 + 1] = __builtin_amdgcn_readfirstlane(w) ^ (int)threadIdx.x;
}
// atomics: global int add/min/max/or/cas-loop float add; LDS add.  Only order-independent values are stored.
extern "C" __global__ void k_atomic(const int* x, int* cnt, int* mx, unsigned* mnu, float* facc, int* ldsout, int n) {
  __shared__ int sm[4];
  if (threadIdx.x < 4) sm[threadIdx.x] = 0;
  __syncthreads();
  int i = GI;
  if (i < n) {
    int v = x[i];
    atomicAdd(&cnt[v & 15], 1);
    atomicMax(&mx[v & 7], v);
    atomicMin(&mnu[v & 3], (unsigned)v);
    atomicAdd(&facc[v & 1], 1.0f);
    atomicAdd(&sm[v & 3], v & 3);
    atomicOr(&cnt[16 + (v & 1)], 1 << (v & 15));
    atomicXor(&cnt[20], v);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    ldsout[blockIdx.x] = atomicAdd(&cnt[100 + blockIdx.x], 3);     // value returned: this block's counter is untouched by others
    ldsout[40 + blockIdx.x] = atomicAdd(&sm[0], 0);               // LDS add with return, after the barrier
  }
  if (threadIdx.x < 4) atomicAdd(&cnt[32 + threadIdx.x], sm[threadIdx.x]);
}
// f16
extern "C" __global__ void k_half(const __half* a, const __half* b, __half* o, float* of, int n) {
  int i = GI; if (i >= n) return;
  __half x = a[i], y = b[i];
  o[i] = __hadd(__hmul(x, y), __hsub(x, y));
  of[i] = __half2float(x) * 2.0f + __half2float(__float2half(of[i]));
}

// max3/min3/med3, 24-bit mad, ds_write2_b32 (stride 64 words), subrev, bit ops
extern "C" __global__ void k_misc(const int* x, const int* y, const int* z, int* o, int n) {
  __shared__ int sm[512];
  int t = threadIdx.x, i = GI;
  int a = x[i], b = y[i], c = z[i];
  sm[t] = a; sm[t + 64] = b + 1; __syncthreads();
  int d = sm[(t + 3) & 63] + sm[((t + 3) & 63) + 64];      // 64-thread blocks: no overlap between sm[t] and sm[t+64]
  o[i * 8 + 0] = max(max(a, b), c);
  o[i * 8 + 1] = min(min(a, b), c);
  o[i * 8 + 2] = ((a << 8) >> 8) * ((b << 8) >> 8) + c;
  o[i * 8 + 3] = d - a;
  o[i * 8 + 4] = max(min(a, b), min(max(a, b), c));        // median of three
  o[i * 8 + 5] = (int)(((unsigned)a & 0xffffff) * ((unsigned)b & 0xffffff));
  o[i * 8 + 6] = c - (a ^ b);
  o[i * 8 + 7] = __builtin_amdgcn_ubfe(a, 3, 9) + __builtin_popcount(b);
}

// ---- M2b ----
// uniform 64-bit integer work: s_sub_u32 / s_subb_u32, s_lshr_b64, s_lshl_b64, s_add_u32/s_addc_u32
extern "C" __global__ void k_u64(unsigned long long* out, int n, unsigned long long a, unsigned long long b, int sh) {
  unsigned long long r = (a - b) ^ (a >> sh) ^ (b << 3) ^ ((a - b) >> 7);
  int i = GI; if (i < n) out[i] = r + i;
}
// ds_write2_b32 / ds_read2_b32 with offsets that are not multiples of 64 words (plain forms, not the st64 variants)
extern "C" __global__ void k_lds2p(const int* in, int* out, int n) {
  __shared__ int sm[200];
  int t = threadIdx.x, i = GI;
  sm[t] = in[i]; sm[t + 100] = in[i] * 3 + 1; __syncthreads();
  int u = (t + 1) % 100;
  out[i] = sm[u] + sm[u + 100];
}
// packed f16 math: v_pk_add_f16 / v_pk_mul_f16 / v_pk_fma_f16 / v_pk_max_f16 ...
extern "C" __global__ void k_pk(const __half2* a, const __half2* b, __half2* o, int n) {
  int i = GI; if (i >= n) return;
  __half2 x = a[i], y = b[i];
  o[i] = __hfma2(x, y, __hadd2(x, __hmul2(y, y)));
}
// does a 16-bit VALU op preserve or zero the destination's upper half?  (inline asm: a plain v_add_f16 / v_mul_f16 / v_max_f16)
extern "C" __global__ void k_hupper(const unsigned* a, const unsigned* b, unsigned* o, int n) {
  int i = GI; if (i >= n) return;
  unsigned x = 0xAAAA0000u, y = 0xBBBB0000u, z = 0xCCCC0000u, av = a[i] & 0xBBFF, bv = b[i] & 0xBBFF;      // finite halves only: NaN payload bits are not comparable
  asm volatile("v_add_f16 %0, %1, %2" : "+v"(x) : "v"(av), "v"(bv));
  asm volatile("v_mul_f16 %0, %1, %2" : "+v"(y) : "v"(av), "v"(bv));
  asm volatile("v_max_f16 %0, %1, %2" : "+v"(z) : "v"(av), "v"(bv));
  unsigned u = 0x5555aaaau, w = 0x77770000u, q = 0x99990000u;
  asm volatile("v_add_nc_u16 %0, %1, %2" : "+v"(u) : "v"(av), "v"(bv));           // integer 16-bit ops: upper half of the destination?
  asm volatile("v_mul_lo_u16 %0, %1, %2" : "+v"(w) : "v"(av), "v"(bv));
  asm volatile("v_sub_nc_u16 %0, %1, %2" : "+v"(q) : "v"(av), "v"(bv));
  o[i * 6 + 0] = x; o[i * 6 + 1] = y; o[i * 6 + 2] = z; o[i * 6 + 3] = u; o[i * 6 + 4] = w; o[i * 6 + 5] = q;
}
// dynamic LDS: extern __shared__, size given at launch
extern "C" __global__ void k_dynlds(const float* in, float* out, int n) {
  extern __shared__ float dyn[];
  int t = threadIdx.x, i = GI;
  dyn[t] = in[i] * 2.0f; __syncthreads();
  out[i] = dyn[blockDim.x - 1 - t] + dyn[t];
}
// static + dynamic LDS together
extern "C" __global__ void k_dynlds2(const float* in, float* out, int n) {
  extern __shared__ float dyn[];
  __shared__ float stat[64];
  int t = threadIdx.x, i = GI;
  if (t < 64) stat[t] = (float)t; dyn[t] = in[i]; __syncthreads();
  out[i] = dyn[blockDim.x - 1 - t] + stat[t & 63];
}
// each packed f16 op on its own (v_pk_add_f16, v_pk_mul_f16, v_pk_max_f16, v_pk_min_f16, with a negated operand)
extern "C" __global__ void k_pk2(const __half2* a, const __half2* b, __half2* o, int n) {
  int i = GI; if (i >= n) return;
  __half2 x = a[i], y = b[i];
  o[i * 5 + 0] = __hadd2(x, y);
  o[i * 5 + 1] = __hmul2(x, y);
  typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
  f16x2 xv = __builtin_bit_cast(f16x2, x), yv = __builtin_bit_cast(f16x2, y);
  o[i * 5 + 2] = __builtin_bit_cast(__half2, __builtin_elementwise_max(xv, yv));
  o[i * 5 + 3] = __builtin_bit_cast(__half2, __builtin_elementwise_min(xv, yv));
  o[i * 5 + 4] = __hsub2(y, x);
}
