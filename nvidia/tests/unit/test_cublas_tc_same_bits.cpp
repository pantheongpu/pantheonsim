// cublasGemmEx with half and bfloat16 operands on the A10G profile (the Ampere tensor-core sum and the A10G split-K table) must give the
// same bits as before the operands were read in place (no float copy of A and B, gemm_tensor_sum.hpp Half16Src).
//
// The expected checksums below (FNV-1a over the m x n result bytes of each case) were RECORDED FROM THE PRE-CHANGE TREE (origin/main
// a0d86ae5, the float-copy path) with VGPU_RECORD=1 on the rented A10G rig, 2026-12-17; the cases are fixed (inputs from one seeded
// generator, shapes from the table and a K sweep), so a difference of one bit in any result fails the test.
// Run with VGPU_RECORD=1 to print the table in the form below instead of checking it.
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "cublas_splitk.hpp"
#include "vtest.hpp"

namespace {

struct Case {
  bool bf16, out16, ta, tb;
  int m, n, k;
  float alpha, beta;
};

std::string name_of(const Case& c) {
  char b[96];
  std::snprintf(b, sizeof b, "%s_%s_%c%c_%dx%dx%d_a%g_b%g", c.bf16 ? "bf16" : "f16", c.out16 ? "o16" : "o32", c.ta ? 'T' : 'N',
                c.tb ? 'T' : 'N', c.m, c.n, c.k, static_cast<double>(c.alpha), static_cast<double>(c.beta));
  return b;
}

void put16(std::vector<uint8_t>& raw, size_t i, bool bf16, float v) {
  if (bf16) { const __nv_bfloat16 h = __float2bfloat16(v); std::memcpy(raw.data() + i * 2, &h, 2); }
  else { const __half h = __float2half(v); std::memcpy(raw.data() + i * 2, &h, 2); }
}
std::vector<uint8_t> make16(bool bf16, size_t n, std::mt19937_64& rng) {
  std::vector<uint8_t> raw(n * 2);
  for (size_t i = 0; i < n; ++i) put16(raw, i, bf16, static_cast<float>((static_cast<int>(rng() % 513) - 256) / 64.0));
  return raw;
}

uint64_t run(cublasHandle_t h, const Case& c) {
  std::mt19937_64 rng(0x5eed0000u + static_cast<uint64_t>(c.m) * 131 + static_cast<uint64_t>(c.n) * 17 + static_cast<uint64_t>(c.k));
  const int lda = c.ta ? c.k : c.m, ldb = c.tb ? c.n : c.k, ldc = c.m;
  const size_t na = static_cast<size_t>(c.m) * c.k, nb = static_cast<size_t>(c.k) * c.n, nc = static_cast<size_t>(c.m) * c.n;
  const auto A = make16(c.bf16, na, rng), B = make16(c.bf16, nb, rng);
  const size_t cb = c.out16 ? 2 : 4;
  std::vector<uint8_t> C(nc * cb);
  if (c.out16) { auto t = make16(false, nc, rng); C = t; }
  else for (size_t i = 0; i < nc; ++i) { const float v = static_cast<float>((static_cast<int>(rng() % 513) - 256) / 64.0); std::memcpy(C.data() + i * 4, &v, 4); }
  void *dA, *dB, *dC;
  cudaMalloc(&dA, A.size()); cudaMalloc(&dB, B.size()); cudaMalloc(&dC, C.size());
  cudaMemcpy(dA, A.data(), A.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dB, B.data(), B.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dC, C.data(), C.size(), cudaMemcpyHostToDevice);
  const cudaDataType in = c.bf16 ? CUDA_R_16BF : CUDA_R_16F, out = c.out16 ? CUDA_R_16F : CUDA_R_32F;
  const cublasStatus_t st = cublasGemmEx(h, c.ta ? CUBLAS_OP_T : CUBLAS_OP_N, c.tb ? CUBLAS_OP_T : CUBLAS_OP_N, c.m, c.n, c.k, &c.alpha, dA, in, lda,
                                         dB, in, ldb, &c.beta, dC, out, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  VCHECK_EQ(st, CUBLAS_STATUS_SUCCESS);
  std::vector<uint8_t> got(C.size());
  cudaMemcpy(got.data(), dC, got.size(), cudaMemcpyDeviceToHost);
  cudaFree(dA); cudaFree(dB); cudaFree(dC);
  uint64_t hsh = 1469598103934665603ull;
  for (uint8_t b : got) { hsh ^= b; hsh *= 1099511628211ull; }
  return hsh;
}

std::vector<Case> cases() {
  std::vector<Case> v;
  // The split-K table's rows (every 29th of the A10G's, f16/bf16 only, up to 3M products), both alpha/beta forms.
  const auto& rows = vgpu::gemmtc::splitk_detail::rows(vgpu::gemmtc::SplitTable::A10g);
  for (size_t i = 0; i < rows.size(); i += 29) {
    const auto& r = rows[i];
    if (r.type > 3 || static_cast<long>(r.m) * r.n * r.k > 3000000L) continue;
    v.push_back({r.type >= 2, (r.type & 1) != 0, r.ta != 0, r.tb != 0, r.m, r.n, r.k, 1.0f, 0.0f});
    if (i % 58 == 0) v.push_back({r.type >= 2, (r.type & 1) != 0, r.ta != 0, r.tb != 0, r.m, r.n, r.k, 0.5f, 0.75f});
  }
  // The K sweep, around the chunk and slice lengths, and the shapes of a small model's prefill (181 tokens).
  for (int k : {1, 8, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128, 129, 192, 255, 256, 257, 384, 448, 512, 513, 768, 1000, 1024, 1536, 2048, 3072, 4096})
    for (bool bf : {false, true}) v.push_back({bf, false, false, false, 64, 64, k, 1.0f, 0.0f});
  for (bool tb : {false, true}) {
    v.push_back({false, false, true, tb, 576, 181, 576, 1.0f, 0.0f});
    v.push_back({false, true, true, tb, 1536, 181, 576, 1.0f, 0.0f});
    v.push_back({false, false, true, tb, 576, 181, 1536, 1.0f, 1.0f});
    v.push_back({true, false, false, tb, 181, 576, 576, 2.0f, 0.0f});
  }
  return v;
}

// name -> checksum, recorded on the pre-change tree
const std::map<std::string, uint64_t>& expected() {
  static const std::map<std::string, uint64_t> e = {
#include "test_cublas_tc_same_bits.inc"
  };
  return e;
}

}  // namespace

VTEST(cublas_tc_same_bits_a10g) {
  cublasHandle_t h;
  VCHECK_EQ(cublasCreate(&h), CUBLAS_STATUS_SUCCESS);
  const bool record = std::getenv("VGPU_RECORD") != nullptr;
  size_t checked = 0;
  for (const Case& c : cases()) {
    const uint64_t got = run(h, c);
    const std::string nm = name_of(c);
    if (record) { std::printf("    {\"%s\", 0x%016llxull},\n", nm.c_str(), static_cast<unsigned long long>(got)); continue; }
    const auto it = expected().find(nm);
    if (it == expected().end()) throw vtest::Failure("no recorded checksum for " + nm);
    if (it->second != got) throw vtest::Failure("different bits from the pre-change tree: " + nm);
    ++checked;
  }
  if (!record) VCHECK(checked >= 50);
  cublasDestroy(h);
}

VTEST_MAIN
