// Lane-level dump of v_smfmac_f32_16x16x32_f16 (FORM 1) and v_smfmac_f32_32x32x16_f16 (FORM 2) for one (CBSZ, ABID) = (-DCB, -DAB).
// in: per vector, 64 lanes x (4 A halves | 8 B halves | 1 index word) = 64*(2+4+1) words of 32 bits; C is zero. out: 64 lanes x NREG words.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
typedef _Float16 h4 __attribute__((ext_vector_type(4)));
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef float f16v __attribute__((ext_vector_type(16)));
#if FORM == 1
enum { NREG = 4 };
typedef f4 AT;
#define OP(a, b, c, i) __builtin_amdgcn_smfmac_f32_16x16x32_f16(a, b, c, i, CB, AB)
#else
enum { NREG = 16 };
typedef f16v AT;
#define OP(a, b, c, i) __builtin_amdgcn_smfmac_f32_32x32x16_f16(a, b, c, i, CB, AB)
#endif
__global__ void k(const uint32_t* in, uint32_t* out, int n) {
  const int l = threadIdx.x;
  for (int v = 0; v < n; v++) {
    const uint32_t* p = in + ((size_t)v * 64 + l) * 7;
    h4 a; h8 b; uint32_t idx = p[6];
    __builtin_memcpy(&a, p, 8); __builtin_memcpy(&b, p + 2, 16);
    AT c; for (int r = 0; r < NREG; r++) c[r] = 0.f;
    c = OP(a, b, c, (int)idx);
    for (int r = 0; r < NREG; r++) out[((size_t)v * 64 + l) * NREG + r] = __float_as_uint(c[r]);
  }
}
int main(int argc, char** argv) {
  FILE* f = fopen(argv[1], "rb"); if (!f) return 2;
  std::vector<uint32_t> in; uint32_t w; while (fread(&w, 4, 1, f) == 1) in.push_back(w); fclose(f);
  const int n = (int)(in.size() / (64 * 7)); std::vector<uint32_t> out((size_t)n * 64 * NREG);
  uint32_t *di, *dout; hipMalloc(&di, in.size() * 4); hipMalloc(&dout, out.size() * 4); hipMemcpy(di, in.data(), in.size() * 4, hipMemcpyHostToDevice);
  hipLaunchKernelGGL(k, dim3(1), dim3(64), 0, 0, di, dout, n);
  if (hipDeviceSynchronize() != hipSuccess) { fprintf(stderr, "launch failed\n"); return 1; }
  hipMemcpy(out.data(), dout, out.size() * 4, hipMemcpyDeviceToHost);
  f = fopen(argv[2], "wb"); fwrite(out.data(), 4, out.size(), f); fclose(f);
  return 0;
}
