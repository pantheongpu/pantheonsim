// Lane-level dump of the f64 MFMA forms: per vector, 64 A words, 64 B words and 64*NREG accumulator words in; 64*NREG result words out (binary, little endian).
//   FORM 1: v_mfma_f64_16x16x4_f64 (NREG 4); FORM 2: v_mfma_f64_4x4x4_4b_f64 (NREG 1).   usage: probe64 <in.bin> <out.bin>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
typedef double d4 __attribute__((ext_vector_type(4)));
#if FORM == 1
enum { NREG = 4 };
#elif FORM == 2
enum { NREG = 1 };
#else
#error FORM
#endif
__global__ void k(const uint64_t* A, const uint64_t* B, const uint64_t* C, uint64_t* D, int n) {
  const int l = threadIdx.x;
  for (int v = 0; v < n; v++) {
    double a = __longlong_as_double(A[v * 64 + l]), b = __longlong_as_double(B[v * 64 + l]);
#if FORM == 1
    d4 c;
    for (int r = 0; r < 4; r++) c[r] = __longlong_as_double(C[((size_t)v * 64 + l) * 4 + r]);
    c = __builtin_amdgcn_mfma_f64_16x16x4f64(a, b, c, 0, 0, 0);
    for (int r = 0; r < 4; r++) D[((size_t)v * 64 + l) * 4 + r] = __double_as_longlong(c[r]);
#else
    double c = __longlong_as_double(C[(size_t)v * 64 + l]);
    c = __builtin_amdgcn_mfma_f64_4x4x4f64(a, b, c, 0, 0, 0);
    D[(size_t)v * 64 + l] = __double_as_longlong(c);
#endif
  }
}
int main(int argc, char** argv) {
  FILE* f = fopen(argv[1], "rb"); if (!f) return 2;
  std::vector<uint64_t> in; uint64_t w; while (fread(&w, 8, 1, f) == 1) in.push_back(w); fclose(f);
  const size_t per = 128 + 64 * NREG; const int n = (int)(in.size() / per);
  std::vector<uint64_t> A, B, C, out((size_t)n * 64 * NREG);
  for (int v = 0; v < n; v++) { const uint64_t* p = &in[v * per]; A.insert(A.end(), p, p + 64); B.insert(B.end(), p + 64, p + 128); C.insert(C.end(), p + 128, p + per); }
  uint64_t *dA, *dB, *dC, *dD;
  hipMalloc(&dA, A.size() * 8); hipMalloc(&dB, B.size() * 8); hipMalloc(&dC, C.size() * 8); hipMalloc(&dD, out.size() * 8);
  hipMemcpy(dA, A.data(), A.size() * 8, hipMemcpyHostToDevice); hipMemcpy(dB, B.data(), B.size() * 8, hipMemcpyHostToDevice); hipMemcpy(dC, C.data(), C.size() * 8, hipMemcpyHostToDevice);
  hipLaunchKernelGGL(k, dim3(1), dim3(64), 0, 0, dA, dB, dC, dD, n);
  if (hipDeviceSynchronize() != hipSuccess) { fprintf(stderr, "launch failed\n"); return 1; }
  hipMemcpy(out.data(), dD, out.size() * 8, hipMemcpyDeviceToHost);
  f = fopen(argv[2], "wb"); fwrite(out.data(), 8, out.size(), f); fclose(f);
  fprintf(stderr, "form %d, %d vectors\n", FORM, n);
  return 0;
}
