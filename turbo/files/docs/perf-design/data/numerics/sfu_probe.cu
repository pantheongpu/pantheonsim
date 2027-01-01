// sfu_probe.cu: one thread per sampled float bit pattern; every approximate or special PTX float instruction the
// five programs use (and the neighbours), results written as raw words. Run on the card and on the simulator, compare
// word by word (wprobe_cmp.py). nvcc -arch=sm_86 -cudart shared sfu_probe.cu -o sfu_probe ; ./sfu_probe OUT_PREFIX
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#define NF 16
__device__ __forceinline__ float ex2a(float x) { float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float ex2f(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float lg2a(float x) { float r; asm("lg2.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float lg2f(float x) { float r; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float rcpa(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float rsqa(float x) { float r; asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float rsqf(float x) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float sqra(float x) { float r; asm("sqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float sqrf(float x) { float r; asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float sina(float x) { float r; asm("sin.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float cosa(float x) { float r; asm("cos.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float tanha(float x) { float r; asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float divap(float x, float y) { float r; asm("div.approx.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(y)); return r; }
__global__ void k(uint32_t stride, uint32_t off, uint32_t n, uint32_t* out) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  uint32_t b = i * stride + off;
  float x = __uint_as_float(b);
  float y = __uint_as_float(b * 2654435761u);   // a second operand for the two-operand forms
  uint32_t* o = out + (size_t)i * NF;
  o[0] = __float_as_uint(ex2a(x));  o[1] = __float_as_uint(ex2f(x));
  o[2] = __float_as_uint(lg2a(x));  o[3] = __float_as_uint(lg2f(x));
  o[4] = __float_as_uint(rcpa(x));  o[5] = __float_as_uint(rsqa(x));
  o[6] = __float_as_uint(rsqf(x));  o[7] = __float_as_uint(sqra(x));
  o[8] = __float_as_uint(sqrf(x));  o[9] = __float_as_uint(sina(x));
  o[10] = __float_as_uint(cosa(x)); o[11] = __float_as_uint(tanha(x));
  o[12] = __float_as_uint(divap(x, y));
  o[13] = __float_as_uint(__fdividef(x, y));
  o[14] = __float_as_uint(1.0f / x);          // div.rn.f32 (compiled with prec-div)
  o[15] = __float_as_uint(fmaf(x, y, 1.5f));
}
int main(int argc, char** argv) {
  uint32_t n = 1u << 22, stride = 1021;       // odd stride: every bit pattern class is visited
  uint32_t* d; cudaMalloc(&d, (size_t)n * NF * 4);
  std::vector<uint32_t> h((size_t)n * NF);
  const char* names[NF] = {"ex2","ex2ftz","lg2","lg2ftz","rcpftz","rsqrt","rsqrtftz","sqrt","sqrtftz","sin","cos","tanh","divapprox","fdividef","div_rn","fma"};
  uint32_t offs[3] = {0, 0, 0};
  for (int pass = 0; pass < 3; pass++) {      // pass 0: stride over all 2^32 patterns; pass 1: bits 0..2^25 (zero, denormals, tiny); pass 2: the same with the sign bit set
    uint32_t st = pass ? 7 : stride, of = pass == 2 ? 0x80000000u : 0;
    k<<<(n + 255) / 256, 256>>>(st, of, n, d);
    cudaMemcpy(h.data(), d, h.size() * 4, cudaMemcpyDeviceToHost);
    char fn[256]; snprintf(fn, sizeof fn, "%s.p%d.bin", argv[1], pass);
    FILE* f = fopen(fn, "wb"); fwrite(h.data(), 4, h.size(), f); fclose(f);
  }
  printf("done n=%u nf=%d\n", n, NF);
  for (int i = 0; i < NF; i++) printf("%s ", names[i]); printf("\n");
}
