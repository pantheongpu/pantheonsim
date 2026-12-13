// One matrix-core instruction per input of tools/numerics/block_fma.py's vector file, on the card: D[0][0] = sum_k A[0][k]*B[k][0] + C[0][0] with
// every other element of A, B and C zero, 16 f16 products and an f32 accumulator. The result is one f32 hex word per line.
//
//   hipcc --offload-arch=<gfx> -O1 -o amd_matrix_probe tools/fttn/amd_matrix_probe.cpp
//   amd_matrix_probe <vectors file> <results file>
//
// gfx908, gfx90a, gfx942, gfx950: v_mfma_f32_16x16x16f16 (wave64; lane l holds A[l%16][4*(l/16) .. +3], B[4*(l/16) .. +3][l%16], and the
// accumulator rows 4*(l/16)+i of column l%16, so element [0][0] is lane 0's first). gfx11 (RX 7900 XTX): v_wmma_f32_16x16x16_f16 (wave32;
// lane l holds row l%16 of A and column l%16 of B in full, and accumulator rows 2*i+l/16). gfx12 (RX 9070 XT): v_wmma_f32_16x16x16_f16, gfx12 form
// (lane l holds k = 8*(l/16) .. +7, accumulator rows 8*(l/16)+i). Element [0][0] is lane 0's first register in all three.
//
// Written against the builtins' LLVM signatures; run on the simulator by amd/tests/e2e/run_amd_matrix_probe.sh where a ROCm hipcc is present.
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
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef float f8 __attribute__((ext_vector_type(8)));

// Every lane runs the same instructions: the lanes that are not row 0 of A or column 0 of B read a block of zeros instead of the operands, and the
// accumulator is chosen with an integer select, so nothing is divergent between the loads and the matrix instruction.
// One block of one wave does every input in turn and every lane stores its first accumulator register (d[v * wave + lane]), as the simulator's own
// WMMA tests do; the host reads lane 0's.
__global__ void probe(const uint16_t* a, const uint16_t* b, const uint32_t* c, const uint16_t* zeros, uint32_t* d, int n) {
  const int l = threadIdx.x, wave = blockDim.x;
  for (int v = 0; v < n; v++) {
  const bool first = (l % 16) == 0;            // row 0 of A, column 0 of B
  const _Float16* A = reinterpret_cast<const _Float16*>(first ? a + 16 * v : zeros);
  const _Float16* B = reinterpret_cast<const _Float16*>(first ? b + 16 * v : zeros);
  const float c0 = __uint_as_float(l == 0 ? c[v] : 0u);
  uint32_t out = 0xdeadbeefu;
#if defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__)
  h4 x, y;
  for (int i = 0; i < 4; i++) { x[i] = A[4 * (l / 16) + i]; y[i] = B[4 * (l / 16) + i]; }
  f4 acc = {c0, 0, 0, 0};
  acc = __builtin_amdgcn_mfma_f32_16x16x16f16(x, y, acc, 0, 0, 0);
  out = __float_as_uint(acc[0]);
#elif defined(__GFX11__)
  h16 x, y;
  for (int i = 0; i < 16; i++) { x[i] = A[i]; y[i] = B[i]; }
  f8 acc = {c0, 0, 0, 0, 0, 0, 0, 0};
  acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x, y, acc);
  out = __float_as_uint(acc[0]);
#elif defined(__GFX12__)
  h8 x, y;
  for (int i = 0; i < 8; i++) { x[i] = A[8 * (l / 16) + i]; y[i] = B[8 * (l / 16) + i]; }
  f8 acc = {c0, 0, 0, 0, 0, 0, 0, 0};
  acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x, y, acc);
  out = __float_as_uint(acc[0]);
#endif
  d[v * wave + l] = out;
  }
}

int main(int argc, char** argv) {
  if (argc != 3) { fprintf(stderr, "usage: %s <vectors> <results>\n", argv[0]); return 2; }
  std::vector<uint16_t> A, B;
  std::vector<uint32_t> C;
  std::ifstream in(argv[1]);
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::replace(line.begin(), line.end(), '|', ' ');
    std::istringstream s(line);
    std::string w;
    for (int i = 0; i < 32; i++) { if (!(s >> w)) { fprintf(stderr, "short line\n"); return 2; } (i < 16 ? A : B).push_back((uint16_t)strtoul(w.c_str(), nullptr, 16)); }
    if (!(s >> w)) { fprintf(stderr, "no accumulator\n"); return 2; }
    C.push_back((uint32_t)strtoul(w.c_str(), nullptr, 16));
  }
  const int n = (int)C.size();
  hipDeviceProp_t prop;
  if (hipGetDeviceProperties(&prop, 0) != hipSuccess) { fprintf(stderr, "no device\n"); return 1; }
  fprintf(stderr, "%s (%s), wave %d, %d inputs\n", prop.name, prop.gcnArchName, prop.warpSize, n);
  uint16_t *dA, *dB, *dZ; uint32_t *dC, *dD;
  hipMalloc(&dZ, 64); hipMemset(dZ, 0, 64);
  hipMalloc(&dA, A.size() * 2); hipMalloc(&dB, B.size() * 2); hipMalloc(&dC, n * 4); hipMalloc(&dD, (size_t)n * prop.warpSize * 4);
  hipMemcpy(dA, A.data(), A.size() * 2, hipMemcpyHostToDevice);
  hipMemcpy(dB, B.data(), B.size() * 2, hipMemcpyHostToDevice);
  hipMemcpy(dC, C.data(), n * 4, hipMemcpyHostToDevice);
  hipLaunchKernelGGL(probe, dim3(1), dim3(prop.warpSize), 0, 0, dA, dB, dC, dZ, dD, n);
  std::vector<uint32_t> DW((size_t)n * prop.warpSize), D(n);
  const hipError_t e_launch = hipGetLastError(), e_sync = hipDeviceSynchronize();
  const hipError_t e_copy = hipMemcpy(DW.data(), dD, DW.size() * 4, hipMemcpyDeviceToHost);
  if (e_launch != hipSuccess || e_sync != hipSuccess || e_copy != hipSuccess) {
    fprintf(stderr, "launch failed: launch %s, sync %s, copy %s\n", hipGetErrorString(e_launch), hipGetErrorString(e_sync), hipGetErrorString(e_copy));
    return 1;
  }
  hipFree(dZ); hipFree(dA); hipFree(dB); hipFree(dC); hipFree(dD);
  for (int i = 0; i < n; i++) D[i] = DW[(size_t)i * prop.warpSize];
  FILE* f = fopen(argv[2], "w");
  for (int i = 0; i < n; i++) fprintf(f, "%08x\n", D[i]);
  fclose(f);
  for (int i = 0; i < n; i++) if (D[i] == 0xdeadbeefu) { fprintf(stderr, "this architecture has no matrix instruction in the probe\n"); return 3; }
  return 0;
}
