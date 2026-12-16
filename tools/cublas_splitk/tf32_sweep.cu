// Where does cuBLAS switch to its TF32 tensor-core kernel on an sm_89 card, and what sum does that kernel make? Run on the card (issue: the L4 / L40S TF32 lines
// of e2e_sm89_card_data). Three parts, one program, printed as lines starting with a tag:
//   boundary <m> <n> <k> fast <class> default <class>    cublasGemmEx with FAST_TF32 (and TF32 math mode) and with the default compute type: "tf32" or "plain fp32"
//   fit ...                                              for each K of the 128x128 sweep and some products with m n k in [2^18, 2^21): the models of nvidia/src/gemm_tensor_sum.hpp
//                                                        (a chain of tensor-core chunks, cut over K into slices of L products added in order in f32) tried against the card's
//                                                        bits: every model that reproduces the card bit for bit ("FULL"), else the best three by matching outputs
//   row {4,ta,tb,m,n,k,L,0}                              the cublas_splitk table row of the smallest L that reproduces the card with the profile's own rule (chunk 4, grid 25)
// The raw outputs of the small products are kept in <out>/<m>x<n>x<k>.<ta><tb>.f32 (column-major, little-endian floats).
//   nvcc -std=c++20 -O2 -I<repo>/include -I<repo>/nvidia/src -arch=sm_89 -Xcompiler -ffp-contract=off -Xcompiler -pthread tf32_sweep.cu <repo>/src/simd/simd.cpp <repo>/src/simd/lanes.cpp -o tf32_sweep -lcublas
//   tf32_sweep <out dir>                 the three parts above (the card)
//   tf32_sweep <out dir> --lowk          only products of k = 1..8 at m >= 4, n >= 2 (where the card's K cut is)
//   tf32_sweep <out dir> --low           only the boundary below 2^15 (m, n from 1, k from 1): where the smallest TF32 product is
//   tf32_sweep <out dir> --check <file>  no card: for the "tf32 f32 128x128x<K> NN" lines of a pinned sweep file (nvidia/tests/data/card/sm89-*/cublas_tc_gemm.sweep.txt) the
//                                        slice lengths L of the profile's rule (chunk 4, grid 25, slices of L added in f32) whose answer has the file's checksum
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "gemm_input_rounding.hpp"
#include "gemm_tensor_sum.hpp"

extern "C" int vgpu_tensor_sum_v2(int, unsigned* chunk, unsigned* chunk_tf32, int* cc, int* splitk) { *chunk = 8; *chunk_tf32 = 4; *cc = 89; *splitk = 0; return 1; }
extern "C" int vgpu_tensor_sum_v1(int, unsigned* chunk, unsigned* chunk_tf32, int* cc) { *chunk = 8; *chunk_tf32 = 4; *cc = 89; return 1; }
extern "C" long long vgpu_cublas_tf32_min_mnk_v1(int) { return 1; }

// the generator of nvidia/tests/e2e/cublas_tc_gemm.cu
static uint64_t g_state;
static float next_value() {
  g_state ^= g_state << 13; g_state ^= g_state >> 7; g_state ^= g_state << 17;
  return static_cast<float>((static_cast<double>(g_state >> 11) / 9007199254740992.0 - 0.5) * 4.0);
}
static std::vector<float> make(size_t n) { std::vector<float> v(n); for (auto& x : v) x = next_value(); return v; }
static void seed(int m, int n, int k) { g_state = 0x9e3779b97f4a7c15ull ^ (static_cast<uint64_t>(m) << 40) ^ (static_cast<uint64_t>(n) << 20) ^ static_cast<uint64_t>(k); }
static uint64_t fnv(const std::vector<float>& v) {
  uint64_t h = 1469598103934665603ull;
  const uint8_t* p = reinterpret_cast<const uint8_t*>(v.data());
  for (size_t i = 0; i < v.size() * 4; ++i) { h ^= p[i]; h *= 1099511628211ull; }
  return h;
}

struct Prod { int m, n, k; bool ta, tb; };

// run the card: C = A x B, alpha 1, beta 0; fast: FAST_TF32 with the TF32 math mode, else the default compute type
static bool card(cublasHandle_t h, const Prod& p, bool fast, std::vector<float>& A, std::vector<float>& B, std::vector<float>& C) {
  const int lda = p.ta ? p.k : p.m, ldb = p.tb ? p.n : p.k;
  seed(p.m, p.n, p.k);
  A = make(static_cast<size_t>(lda) * (p.ta ? p.m : p.k));
  B = make(static_cast<size_t>(ldb) * (p.tb ? p.k : p.n));
  C = make(static_cast<size_t>(p.m) * p.n);
  float *dA, *dB, *dC;
  cudaMalloc(&dA, A.size() * 4); cudaMalloc(&dB, B.size() * 4); cudaMalloc(&dC, C.size() * 4);
  cudaMemcpy(dA, A.data(), A.size() * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(dB, B.data(), B.size() * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(dC, C.data(), C.size() * 4, cudaMemcpyHostToDevice);
  cublasSetMathMode(h, fast ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH);
  const float one = 1.f, zero = 0.f;
  const cublasStatus_t st = cublasGemmEx(h, p.ta ? CUBLAS_OP_T : CUBLAS_OP_N, p.tb ? CUBLAS_OP_T : CUBLAS_OP_N, p.m, p.n, p.k, &one, dA, CUDA_R_32F, lda, dB, CUDA_R_32F, ldb,
                                         &zero, dC, CUDA_R_32F, p.m, fast ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  cudaDeviceSynchronize();
  cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost);
  cudaFree(dA); cudaFree(dB); cudaFree(dC);
  return st == CUBLAS_STATUS_SUCCESS;
}

// plain FP32 answer (error against the double product 1e-6 and below) or the TF32 one (1e-4 to 1e-3)
static const char* klass(const Prod& p, const std::vector<float>& A, const std::vector<float>& B, const std::vector<float>& C) {
  const int lda = p.ta ? p.k : p.m, ldb = p.tb ? p.n : p.k;
  double err = 0, mag = 0;
  for (int j = 0; j < p.n; j += 7)
    for (int i = 0; i < p.m; i += 5) {
      double ref = 0;
      for (int q = 0; q < p.k; ++q)
        ref += static_cast<double>(A[p.ta ? q + static_cast<size_t>(i) * lda : i + static_cast<size_t>(q) * lda]) * B[p.tb ? j + static_cast<size_t>(q) * ldb : q + static_cast<size_t>(j) * ldb];
      err = std::max(err, std::fabs(C[i + static_cast<size_t>(j) * p.m] - ref));
      mag = std::max(mag, std::fabs(ref));
    }
  return err / mag < 2e-6 ? "plain" : "tf32";
}

static float trunc_tf32(float x) { return vgpu::gemmround::from_bits(vgpu::gemmround::to_bits(x) & ~0x1fffu); }

int main(int argc, char** argv) {
  const std::string out = argc > 1 ? argv[1] : ".";
  const std::string mode = argc > 2 ? argv[2] : "";
  if (mode == "--check") {   // the model against a file of the card's checksums: no card needed
    std::FILE* f = std::fopen(argv[3], "r");
    if (!f) { std::printf("cannot open %s\n", argv[3]); return 1; }
    char line[512];
    while (std::fgets(line, sizeof line, f)) {
      int K = 0;
      unsigned long long want = 0;
      if (std::sscanf(line, "tf32 f32 128x128x%d NN: status 0 class tf32 checksum 0x%llx", &K, &want) != 2) continue;
      const Prod p{128, 128, K, false, false};
      seed(128, 128, K);
      std::vector<float> A = make(static_cast<size_t>(128) * K), B = make(static_cast<size_t>(K) * 128), fa(A.size()), fb(B.size());
      for (size_t i = 0; i < A.size(); ++i) fa[i] = vgpu::gemmround::to_tf32(A[i]);
      for (size_t i = 0; i < B.size(); ++i) fb[i] = vgpu::gemmround::to_tf32(B[i]);
      vgpu::gemmtc::Model md;
      md.kind = 1; md.chunk = 8; md.chunk_tf32 = 4; md.grid = 25; md.cc = 89; md.splitk = 0;
      std::string hits;
      for (int L = 4; L <= K; L += (L < 128 ? 4 : 32)) {
        std::vector<float> P;
        vgpu::gemmtc::product(md, vgpu::gemmtc::Format::Tf32, false, false, 128, 128, K, fa.data(), 128, fb.data(), K, P, L < K ? L : 0);
        if (fnv(P) == want) hits += " " + std::to_string(L);
      }
      std::printf("check 128x128x%d checksum 0x%016llx L:%s\n", K, want, hits.empty() ? " none" : hits.c_str());
    }
    std::fclose(f);
    return 0;
  }
  cublasHandle_t h;
  cublasCreate(&h);
  std::vector<float> A, B, C;
  if (mode == "--lowk") {   // small k at every size of m, n >= 4, 2: where the k cut is
    for (int m : {4, 5, 16, 64, 256, 1024, 2048})
      for (int n : {2, 3, 16, 64, 256, 1024, 2048})
        for (int k : {1, 2, 3, 4, 5, 6, 7, 8}) {
          if (static_cast<long long>(m) * n * k > (1ll << 24)) continue;
          const Prod p{m, n, k, false, false};
          std::string fcl = "refused";
          if (card(h, p, true, A, B, C)) fcl = klass(p, A, B, C);
          std::printf("lowk %d %d %d fast %s\n", m, n, k, fcl.c_str());
        }
    return 0;
  }
  if (mode == "--low") {   // below 2^15: m, n from 1, k from 1
    for (int m : {1, 2, 3, 4, 8, 16, 32, 64})
      for (int n : {1, 2, 3, 4, 8, 16, 32, 64})
        for (int k : {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096}) {
          const long long mnk = static_cast<long long>(m) * n * k;
          if (mnk > (1ll << 15)) continue;
          const Prod p{m, n, k, false, false};
          std::string fcl = "refused";
          if (card(h, p, true, A, B, C)) fcl = klass(p, A, B, C);
          std::printf("low %d %d %d mnk 2^%.2f fast %s\n", m, n, k, std::log2(static_cast<double>(mnk)), fcl.c_str());
        }
    return 0;
  }

  // 1. the boundary: products of m n k from 2^15 to 2^23 on both sides of 2^18 and 2^21
  const int mn[][2] = {{32, 32}, {64, 64}, {128, 128}, {256, 256}, {512, 512}, {64, 128}, {128, 64}, {256, 128}, {128, 256}, {1024, 64}, {64, 1024}, {32, 256}, {256, 32}};
  for (const auto& d : mn)
    for (int k = 8; k <= 8192; k *= 2) {
      const long long mnk = static_cast<long long>(d[0]) * d[1] * k;
      if (mnk < (1ll << 15) || mnk > (1ll << 23)) continue;
      const Prod p{d[0], d[1], k, false, false};
      std::string f = "refused", g = "refused";
      if (card(h, p, true, A, B, C)) f = klass(p, A, B, C);
      if (card(h, p, false, A, B, C)) g = klass(p, A, B, C);
      std::printf("boundary %d %d %d mnk 2^%.2f fast %s default %s\n", p.m, p.n, p.k, std::log2(static_cast<double>(mnk)), f.c_str(), g.c_str());
      std::fflush(stdout);
    }
  // and k = 1..: the shapes the K sweep is off-grid for, at the 128 x 128 of the sweep, as a finer walk
  for (int k = 4; k <= 128; k += 4) {
    const Prod p{128, 128, k, false, false};
    std::string f = "refused";
    if (card(h, p, true, A, B, C)) f = klass(p, A, B, C);
    std::printf("boundary %d %d %d mnk 2^%.2f fast %s default -\n", p.m, p.n, p.k, std::log2(128.0 * 128 * k), f.c_str());
  }

  // 2. the fit
  std::vector<Prod> prods;
  for (int k : {16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024}) prods.push_back({128, 128, k, false, false});
  const Prod extra[] = {{64, 64, 64, false, false}, {64, 64, 128, false, false}, {64, 64, 256, false, false}, {128, 64, 128, false, false}, {64, 128, 64, false, false},
                        {256, 128, 32, false, false}, {128, 256, 32, false, false}, {256, 256, 16, false, false}, {128, 128, 32, true, false}, {128, 128, 64, true, false},
                        {128, 128, 64, false, true}, {128, 128, 64, true, true}, {64, 64, 128, true, false}, {128, 128, 80, false, false}, {128, 128, 160, false, false}};
  for (const Prod& p : extra) prods.push_back(p);
  struct Rule { unsigned chunk; int grid; };
  const Rule rules[] = {{4, 25}, {8, 25}, {8, 26}, {16, 26}};
  for (const Prod& p : prods) {
    if (!card(h, p, true, A, B, C)) { std::printf("fit %dx%dx%d %c%c refused\n", p.m, p.n, p.k, p.ta ? 'T' : 'N', p.tb ? 'T' : 'N'); continue; }
    std::printf("fit %dx%dx%d %c%c card class %s checksum 0x%016llx\n", p.m, p.n, p.k, p.ta ? 'T' : 'N', p.tb ? 'T' : 'N', klass(p, A, B, C), static_cast<unsigned long long>(fnv(C)));
    if (p.m * p.n <= 16384) {
      char name[128];
      std::snprintf(name, sizeof name, "%s/%dx%dx%d.%c%c.f32", out.c_str(), p.m, p.n, p.k, p.ta ? 'T' : 'N', p.tb ? 'T' : 'N');
      if (FILE* f = std::fopen(name, "wb")) { std::fwrite(C.data(), 4, C.size(), f); std::fclose(f); }
    }
    std::vector<int> Ls;
    for (int L = 4; L < p.k && L <= 128; L += 4) Ls.push_back(L);
    for (int L = 160; L < p.k; L += 32) Ls.push_back(L);
    Ls.push_back(p.k);
    struct Best { size_t match = 0; std::string what; };
    std::vector<Best> best;
    int smallest4 = -1;
    for (int conv = 0; conv < 2; ++conv) {
      std::vector<float> fa(A.size()), fb(B.size());
      for (size_t i = 0; i < A.size(); ++i) fa[i] = conv == 0 ? vgpu::gemmround::to_tf32(A[i]) : trunc_tf32(A[i]);
      for (size_t i = 0; i < B.size(); ++i) fb[i] = conv == 0 ? vgpu::gemmround::to_tf32(B[i]) : trunc_tf32(B[i]);
      for (const Rule& r : rules) {
        vgpu::gemmtc::Model md;
        md.kind = 1; md.chunk = 8; md.chunk_tf32 = r.chunk; md.grid = r.grid; md.cc = 89; md.splitk = 0;
        for (int L : Ls) {
          std::vector<float> P;
          vgpu::gemmtc::product(md, vgpu::gemmtc::Format::Tf32, p.ta, p.tb, p.m, p.n, p.k, fa.data(), p.ta ? p.k : p.m, fb.data(), p.tb ? p.n : p.k, P, L < p.k ? L : 0);
          size_t match = 0;
          for (size_t i = 0; i < P.size(); ++i) match += std::memcmp(&P[i], &C[i], 4) == 0;
          char what[160];
          std::snprintf(what, sizeof what, "chunk=%u grid=%d L=%d input=%s match=%zu/%zu", r.chunk, r.grid, L, conv == 0 ? "rna" : "trunc", match, P.size());
          if (match == P.size()) {
            std::printf("fit %dx%dx%d FULL %s\n", p.m, p.n, p.k, what);
            if (conv == 0 && r.chunk == 4 && r.grid == 25 && smallest4 < 0) smallest4 = L;
          }
          best.push_back({match, what});
        }
      }
      if (smallest4 >= 0) break;   // the profile's own rule reproduces it: no need for the truncating inputs
    }
    std::sort(best.begin(), best.end(), [](const Best& a, const Best& b) { return a.match > b.match; });
    for (size_t i = 0; i < 3 && i < best.size(); ++i) std::printf("fit %dx%dx%d best%zu %s\n", p.m, p.n, p.k, i + 1, best[i].what.c_str());
    if (smallest4 >= 0) std::printf("row {4,%d,%d,%d,%d,%d,%d,0}\n", p.ta, p.tb, p.m, p.n, p.k, smallest4);
    else std::printf("row none %dx%dx%d\n", p.m, p.n, p.k);
    std::fflush(stdout);
  }
  cublasDestroy(h);
  return 0;
}
