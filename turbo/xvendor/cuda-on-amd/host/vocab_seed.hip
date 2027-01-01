// vocab_seed.hip -- hipcc's OWN code for constructs the translator also emits (warp shuffles/ballots, LDS accesses of every width
// except 96-bit, byte/short/double/vector global access, atomics), compiled by hipcc and run once on the RX 6800. The mnemonics of
// its assembly become allowed in results/vocab_hipcc.txt (the launch gate, see scripts/xv_translate.sh): a translated kernel may
// then use them because hipcc's own code ran them on this card. Never put a float3/96-bit shared access here.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
__global__ void k_shfl(float* o, const float* in) {
  int t = threadIdx.x; float v = in[t];
  float a = __shfl_down(v, 1), b = __shfl_up(v, 2), c = __shfl_xor(v, 4), d = __shfl(v, 7);
  int w = __shfl_down((int)t, 3, 16);
  unsigned long long bal = __ballot(v > 3.0f);
  o[t] = a + b + c + d + w + (float)(bal & 0xff) + (__any(v > 100.f) ? 1.f : 0.f) + (__all(v >= 0.f) ? 2.f : 0.f);
}
__global__ void k_lds(float* o, const float* in, const double* ind, const short* ins, const unsigned char* inb) {
  __shared__ float sf[256]; __shared__ double sd[128]; __shared__ short ss[256]; __shared__ unsigned char sb[256]; __shared__ float2 s2[128]; __shared__ float4 s4[64];
  int t = threadIdx.x;
  sf[t] = in[t]; ss[t] = ins[t]; sb[t] = inb[t]; if (t < 128) { sd[t] = ind[t]; s2[t] = make_float2(in[t], in[t + 1]); } if (t < 64) s4[t] = make_float4(in[t], in[t+1], in[t+2], in[t+3]);
  __syncthreads();
  float acc = sf[(t + 1) & 255] + sf[(t + 3) & 255] + (float)ss[(t + 5) & 255] + (float)sb[(t + 7) & 255];
  if (t < 128) acc += (float)sd[(t + 1) & 127] + s2[(t + 1) & 127].y + s2[t].x;
  if (t < 64) acc += s4[(t + 1) & 63].w + s4[t].x;
  __syncthreads();
  sf[255 - t] = acc; atomicAdd(&sf[t & 15], 1.0f);
  __shared__ int cnt; if (t == 0) cnt = 0; __syncthreads(); atomicAdd(&cnt, 1); __syncthreads();
  o[t] = sf[t] + (float)cnt;
}
__global__ void k_glob(float* of, double* od, short* os, unsigned char* ob, float4* o4, const float4* i4, float2* o2, const float2* i2, int* ci, unsigned* cu, unsigned long long* cl, float* cf, const double* id, int n) {
  int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= n) return;
  float4 v = i4[t]; o4[t] = make_float4(v.w, v.z, v.y, v.x); float2 w = i2[t]; o2[t] = make_float2(w.y, w.x);
  of[t] = v.x * 2.0f + w.x; od[t] = id[t] * 3.0; os[t] = (short)(t - 100); ob[t] = (unsigned char)(t * 3);
  atomicAdd(ci, 1); atomicMax(cu, (unsigned)t); atomicMin(cu + 1, (unsigned)t); atomicOr(cu + 2, 1u << (t & 31)); atomicAnd(cu + 3, ~(1u << (t & 31)));
  atomicXor(cu + 4, (unsigned)t); atomicExch(cu + 5, (unsigned)t); atomicAdd(cl, (unsigned long long)t); atomicAdd(cf, 0.5f); atomicInc(cu + 6, 7u); atomicCAS(cu + 7, 0u, (unsigned)t + 1);
}
__global__ void k_pair(float* o, const float* in) {   // paired 32-bit LDS accesses: ds_read2_b32 / ds_read2st64_b32 / ds_write2_b32 / ds_write2st64_b32
  __shared__ float a[512]; __shared__ float b[512]; __shared__ float c[66]; int t = threadIdx.x;
  a[t] = in[t]; a[t + 64] = in[t + 64]; b[t] = in[t + 1]; b[t + 128] = in[t + 2]; b[t + 256] = in[t + 3];
  c[t] = in[t]; c[t + 1 + 64 - 64] += 1.0f;
  __syncthreads();
  float x = a[(t + 1) & 63] + a[((t + 1) & 63) + 64] + b[t] + b[t + 128] + b[t + 256] + c[t] + c[t + 2];
  __syncthreads();
  a[(t + 3) & 63] = x; a[((t + 3) & 63) + 64] = x + 1.0f; b[t + 1] = x; b[t + 2] = x * 2.0f;
  __syncthreads();
  o[t] = a[t] + a[t + 64] + b[t + 1] + b[t + 2];
}
__global__ void k_f3(float3* o, const float3* in, int n) {   // 96-bit GLOBAL (not LDS) accesses: global_load_dwordx3 / global_store_dwordx3
  int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= n) return;
  float3 v = in[t]; o[t] = make_float3(v.z, v.x, v.y);
}
__global__ void k_flat(char* o, const char* g, int sel) {   // a pointer that is global or shared: flat (generic) byte loads and stores
  __shared__ char sh[64]; int t = threadIdx.x; sh[t] = (char)(t + 1);
  __syncthreads();
  const char* p = sel ? sh : g;
  char* q = sel ? (char*)sh : o;
  o[t] = p[(t + 1) & 63] + q[t];
}
int main() {
  const int n = 256; hipError_t e;
  std::vector<float> hf(n + 8, 1.5f); std::vector<double> hd(n, 2.5); std::vector<short> hs(n, 3); std::vector<unsigned char> hb(n, 4);
  float *f, *o; double *d, *od; short *s, *os; unsigned char *b, *ob; float4 *i4, *o4; float2 *i2, *o2; int* ci; unsigned* cu; unsigned long long* cl; float* cf;
  hipMalloc(&f, (n + 8) * 4); hipMalloc(&o, n * 4); hipMalloc(&d, n * 8); hipMalloc(&od, n * 8); hipMalloc(&s, n * 2); hipMalloc(&os, n * 2); hipMalloc(&b, n); hipMalloc(&ob, n);
  hipMalloc(&i4, n * 16); hipMalloc(&o4, n * 16); hipMalloc(&i2, n * 8); hipMalloc(&o2, n * 8); hipMalloc(&ci, 4); hipMalloc(&cu, 64); hipMalloc(&cl, 8); hipMalloc(&cf, 4);
  hipMemcpy(f, hf.data(), (n + 8) * 4, hipMemcpyHostToDevice); hipMemcpy(d, hd.data(), n * 8, hipMemcpyHostToDevice); hipMemcpy(s, hs.data(), n * 2, hipMemcpyHostToDevice); hipMemcpy(b, hb.data(), n, hipMemcpyHostToDevice);
  hipMemset(i4, 0, n * 16); hipMemset(i2, 0, n * 8); hipMemset(ci, 0, 4); hipMemset(cu, 0, 64); hipMemset(cl, 0, 8); hipMemset(cf, 0, 4);
  { float3 *a3, *b3; hipMalloc(&a3, 64 * 12); hipMalloc(&b3, 64 * 12); hipMemset(a3, 0, 64 * 12); k_f3<<<1, 64>>>(b3, a3, 64); }
  { char *oc, *gc; hipMalloc(&oc, 64); hipMalloc(&gc, 64); hipMemset(gc, 1, 64); k_flat<<<1, 64>>>(oc, gc, 1); k_flat<<<1, 64>>>(oc, gc, 0); }
  k_pair<<<1, 64>>>(o, f); k_shfl<<<1, 64>>>(o, f); k_lds<<<1, 256>>>(o, f, d, s, b); k_glob<<<1, 256>>>(o, od, os, ob, o4, i4, o2, i2, ci, cu, cl, cf, d, n);
  e = hipDeviceSynchronize(); std::vector<float> r(n); hipMemcpy(r.data(), o, n * 4, hipMemcpyDeviceToHost);
  int c = 0; hipMemcpy(&c, ci, 4, hipMemcpyDeviceToHost);
  printf("vocab_seed: sync=%d o[0]=%g count=%d\n", (int)e, r[0], c);
  return 0;
}
