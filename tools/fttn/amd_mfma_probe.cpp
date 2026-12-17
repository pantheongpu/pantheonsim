// D[0][0] of one MFMA instruction per input of a vector file, on a CDNA card: D[0][0] = sum_k A[0][k] * B[k][0] + C[0][0], every other element zero.
// One form per build, picked with -DFORM=<n> (list below); the file has "A words | B words | C word" per line (K words each, hex), the result is one word per line.
//
//   hipcc --offload-arch=<gfx> -O1 -DFORM=<n> -o probe tools/fttn/amd_mfma_probe.cpp ; probe <vectors> <results>
//
// Lane layout (CDNA ISA): a form with M rows and KG k-groups has lane l = row l%M of group l/M, holding k = KPER*(l/M) .. +KPER-1 of A and of B (column l%M);
// the multi-block forms (4x4x4, 16x16x4, 32x32x4) have one k-group (lane 0 holds all K) and the lanes above it are other blocks. Every lane that is
// not row 0 / column 0 of block 0 reads zeros, and the accumulator register 0 of lane 0 is D[0][0].
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

typedef _Float16 h4 __attribute__((ext_vector_type(4)));
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef short s4 __attribute__((ext_vector_type(4)));
typedef __bf16 b8 __attribute__((ext_vector_type(8)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef float f16v __attribute__((ext_vector_type(16)));
typedef float f32v __attribute__((ext_vector_type(32)));

// FORM: 1 f16 16x16x16, 2 f16 32x32x8, 3 f16 4x4x4, 4 f16 16x16x4, 5 f16 32x32x4, 6 f16 16x16x32 (gfx950), 7 f16 32x32x16 (gfx950),
//       8 bf16_1k 16x16x16, 9 bf16_1k 32x32x8, 10 bf16_1k 4x4x4, 11 bf16_1k 16x16x4, 12 bf16_1k 32x32x4, 13 bf16 16x16x32 (gfx950), 14 bf16 32x32x16 (gfx950),
//       15 fp8 16x16x32 (e4m3 x e4m3), 16 bf8 16x16x32 (e5m2 x e5m2), 17 fp8 32x32x16, 18 xf32 16x16x8 (gfx942 only; two f32 words per lane), 19 xf32 32x32x4, 20 f32 16x16x4 (16x16x4f32: K 4), 21 f32 32x32x2 (K 2)
#ifndef FORM
#error "define FORM"
#endif
#define CALL3 0, 0, 0
#if FORM == 1
typedef uint16_t ET; typedef h4 VT; typedef f4 AT; enum { KPER = 4, KG = 4, GL = 16 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_16x16x16f16(x, y, c, CALL3)
#elif FORM == 2
typedef uint16_t ET; typedef h4 VT; typedef f16v AT; enum { KPER = 4, KG = 2, GL = 32 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_32x32x8f16(x, y, c, CALL3)
#elif FORM == 3
typedef uint16_t ET; typedef h4 VT; typedef f4 AT; enum { KPER = 4, KG = 1, GL = 4 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_4x4x4f16(x, y, c, CALL3)
#elif FORM == 4
typedef uint16_t ET; typedef h4 VT; typedef f16v AT; enum { KPER = 4, KG = 1, GL = 16 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_16x16x4f16(x, y, c, CALL3)
#elif FORM == 5
typedef uint16_t ET; typedef h4 VT; typedef f32v AT; enum { KPER = 4, KG = 1, GL = 32 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_32x32x4f16(x, y, c, CALL3)
#elif FORM == 6
typedef uint16_t ET; typedef h8 VT; typedef f4 AT; enum { KPER = 8, KG = 4, GL = 16 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_16x16x32_f16(x, y, c, CALL3)
#elif FORM == 7
typedef uint16_t ET; typedef h8 VT; typedef f16v AT; enum { KPER = 8, KG = 2, GL = 32 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_32x32x16_f16(x, y, c, CALL3)
#elif FORM == 8
typedef uint16_t ET; typedef s4 VT; typedef f4 AT; enum { KPER = 4, KG = 4, GL = 16 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(x, y, c, CALL3)
#elif FORM == 9
typedef uint16_t ET; typedef s4 VT; typedef f16v AT; enum { KPER = 4, KG = 2, GL = 32 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(x, y, c, CALL3)
#elif FORM == 10
typedef uint16_t ET; typedef s4 VT; typedef f4 AT; enum { KPER = 4, KG = 1, GL = 4 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(x, y, c, CALL3)
#elif FORM == 11
typedef uint16_t ET; typedef s4 VT; typedef f16v AT; enum { KPER = 4, KG = 1, GL = 16 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_16x16x4bf16_1k(x, y, c, CALL3)
#elif FORM == 12
typedef uint16_t ET; typedef s4 VT; typedef f32v AT; enum { KPER = 4, KG = 1, GL = 32 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_32x32x4bf16_1k(x, y, c, CALL3)
#elif FORM == 13
typedef uint16_t ET; typedef b8 VT; typedef f4 AT; enum { KPER = 8, KG = 4, GL = 16 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_16x16x32_bf16(x, y, c, CALL3)
#elif FORM == 14
typedef uint16_t ET; typedef b8 VT; typedef f16v AT; enum { KPER = 8, KG = 2, GL = 32 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_32x32x16_bf16(x, y, c, CALL3)
#elif FORM == 15
typedef uint8_t ET; typedef long VT; typedef f4 AT; enum { KPER = 8, KG = 4, GL = 16 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(x, y, c, CALL3)
#elif FORM == 16
typedef uint8_t ET; typedef long VT; typedef f4 AT; enum { KPER = 8, KG = 4, GL = 16 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_16x16x32_bf8_bf8(x, y, c, CALL3)
#elif FORM == 17
typedef uint8_t ET; typedef long VT; typedef f16v AT; enum { KPER = 8, KG = 2, GL = 32 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_32x32x16_fp8_fp8(x, y, c, CALL3)
#elif FORM == 18
typedef uint32_t ET; typedef float __attribute__((ext_vector_type(2))) VT; typedef f4 AT; enum { KPER = 2, KG = 4, GL = 16 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_16x16x8_xf32(x, y, c, CALL3)
#elif FORM == 19
typedef uint32_t ET; typedef float __attribute__((ext_vector_type(2))) VT; typedef f16v AT; enum { KPER = 2, KG = 2, GL = 32 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_32x32x4_xf32(x, y, c, CALL3)
#elif FORM == 20
typedef uint32_t ET; typedef float VT; typedef f4 AT; enum { KPER = 1, KG = 4, GL = 16 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_16x16x4f32(x, y, c, CALL3)
#elif FORM == 21
typedef uint32_t ET; typedef float VT; typedef f16v AT; enum { KPER = 1, KG = 2, GL = 32 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_32x32x2f32(x, y, c, CALL3)
#elif FORM == 22
typedef uint32_t ET; typedef float VT; typedef f4 AT; enum { KPER = 1, KG = 1, GL = 4 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_4x4x1f32(x, y, c, CALL3)
#elif FORM == 23
typedef uint32_t ET; typedef float VT; typedef f16v AT; enum { KPER = 1, KG = 1, GL = 4 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_16x16x1f32(x, y, c, CALL3)
#elif FORM == 24
typedef uint32_t ET; typedef float VT; typedef f32v AT; enum { KPER = 1, KG = 1, GL = 4 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_32x32x1f32(x, y, c, CALL3)
#elif FORM == 25
typedef uint8_t ET; typedef long VT; typedef f4 AT; enum { KPER = 8, KG = 4, GL = 16 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_16x16x32_fp8_bf8(x, y, c, CALL3)
#elif FORM == 26
typedef uint8_t ET; typedef long VT; typedef f4 AT; enum { KPER = 8, KG = 4, GL = 16 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_16x16x32_bf8_fp8(x, y, c, CALL3)
#elif FORM == 27
typedef uint8_t ET; typedef long VT; typedef f16v AT; enum { KPER = 8, KG = 2, GL = 32 };
#define MFMA(x, y, c) __builtin_amdgcn_mfma_f32_32x32x16_bf8_bf8(x, y, c, CALL3)
#else
#error "unknown FORM"
#endif
enum { K = KPER * KG };

__global__ void probe(const ET* a, const ET* b, const uint32_t* c, uint32_t* d, int n) {
  const int l = threadIdx.x, wave = blockDim.x;
  ET zeros[KPER];
  for (int i = 0; i < KPER; i++) zeros[i] = 0;
  for (int v = 0; v < n; v++) {
    const bool act = (l % GL) == 0 && (l / GL) < KG;
    const int g = (l / GL) < KG ? l / GL : 0;
    ET ra[KPER], rb[KPER];
    for (int i = 0; i < KPER; i++) { ra[i] = act ? a[K * v + KPER * g + i] : zeros[i]; rb[i] = act ? b[K * v + KPER * g + i] : zeros[i]; }
    VT x, y;
    __builtin_memcpy(&x, ra, sizeof x);
    __builtin_memcpy(&y, rb, sizeof y);
    AT acc;
    for (int i = 0; i < (int)(sizeof(AT) / 4); i++) acc[i] = 0.f;
    acc[0] = __uint_as_float(l == 0 ? c[v] : 0u);
    acc = MFMA(x, y, acc);
    d[v * wave + l] = __float_as_uint(acc[0]);
  }
}

int main(int argc, char** argv) {
  if (argc != 3) { fprintf(stderr, "usage: %s <vectors> <results>\n", argv[0]); return 2; }
  std::vector<ET> A, B;
  std::vector<uint32_t> C;
  std::ifstream in(argv[1]);
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::replace(line.begin(), line.end(), '|', ' ');
    std::istringstream s(line);
    std::string w;
    for (int i = 0; i < 2 * K; i++) { if (!(s >> w)) { fprintf(stderr, "short line\n"); return 2; } (i < K ? A : B).push_back((ET)strtoul(w.c_str(), nullptr, 16)); }
    if (!(s >> w)) { fprintf(stderr, "no accumulator\n"); return 2; }
    C.push_back((uint32_t)strtoul(w.c_str(), nullptr, 16));
  }
  const int n = (int)C.size();
  hipDeviceProp_t prop;
  if (hipGetDeviceProperties(&prop, 0) != hipSuccess) { fprintf(stderr, "no device\n"); return 1; }
  fprintf(stderr, "%s (%s), form %d, K %d, wave %d, %d inputs\n", prop.name, prop.gcnArchName, FORM, (int)K, prop.warpSize, n);
  ET *dA, *dB; uint32_t *dC, *dD;
  hipMalloc(&dA, A.size() * sizeof(ET)); hipMalloc(&dB, B.size() * sizeof(ET)); hipMalloc(&dC, n * 4); hipMalloc(&dD, (size_t)n * prop.warpSize * 4);
  hipMemcpy(dA, A.data(), A.size() * sizeof(ET), hipMemcpyHostToDevice);
  hipMemcpy(dB, B.data(), B.size() * sizeof(ET), hipMemcpyHostToDevice);
  hipMemcpy(dC, C.data(), n * 4, hipMemcpyHostToDevice);
  hipLaunchKernelGGL(probe, dim3(1), dim3(prop.warpSize), 0, 0, dA, dB, dC, dD, n);
  std::vector<uint32_t> DW((size_t)n * prop.warpSize);
  const hipError_t e_launch = hipGetLastError(), e_sync = hipDeviceSynchronize();
  const hipError_t e_copy = hipMemcpy(DW.data(), dD, DW.size() * 4, hipMemcpyDeviceToHost);
  if (e_launch != hipSuccess || e_sync != hipSuccess || e_copy != hipSuccess) { fprintf(stderr, "launch failed\n"); return 1; }
  FILE* f = fopen(argv[2], "w");
  for (int i = 0; i < n; i++) fprintf(f, "%08x\n", DW[(size_t)i * prop.warpSize]);
  fclose(f);
  return 0;
}
