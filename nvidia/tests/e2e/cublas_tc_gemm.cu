// cuBLAS tensor-core GEMMs (FP16, BF16 and TF32 inputs) on random data: one checksum per case, to be compared with what a real card
// printed (nvidia/tests/data/cublas_tc_gemm.<card>.txt, run by run_cublas_tc_gemm.sh).
//
// A real card's tensor core does not sum a K-long dot product in sequence: it adds a chunk of products and the accumulator in one
// step (docs/matrix-numerics.md), and the chunk, and so the bits of the answer, depend on the architecture (Hopper's chunk is twice
// Ampere's). cuBLAS on the simulator computes on the host; before issue "Cross-architecture (cuBLAS tensor-core GEMM)" it summed in
// sequence on every profile, so a half-precision GEMM printed the same bytes on a T4 profile and an H100 profile and neither was a
// card's. This program is the oracle that holds the library to the cards that were run.
//
// The cases of the first group are chains of chunks. The second group ("splitk ...") is made of products cuBLAS cuts over K: slices of L
// products, each a chain from zero, added in order in f32 (found with tools/cublas_splitk/split_probe.cu, a summation-tree probe). L is
// cuBLAS's heuristic's and depends on the shape, the transposes, the types and the card's multiprocessor count; the simulator carries the
// table of the products that were measured on a T4 and an A10G (nvidia/src/cublas_splitk_*.inc, nvidia/docs/cublas.md) and the plain chain
// for the rest, which is a guess.
//
// Output, one line per case:  <name>: status <cublas status> checksum 0x<fnv1a-64 of the output bits> first <first 4 outputs, hex>
// Inputs: a fixed xorshift generator, values (r - 0.5) * 4 rounded to the input format; the same bytes on every machine.
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint64_t g_state = 0x9e3779b97f4a7c15ull;
static float next_value() {
  g_state ^= g_state << 13;
  g_state ^= g_state >> 7;
  g_state ^= g_state << 17;
  const double r = static_cast<double>(g_state >> 11) / 9007199254740992.0;   // [0, 1)
  return static_cast<float>((r - 0.5) * 4.0);
}

enum Fmt { F16, BF16, F32 };
static size_t fmt_bytes(Fmt f) { return f == F32 ? 4 : 2; }

static std::vector<uint8_t> make(Fmt f, size_t n) {
  std::vector<uint8_t> v(n * fmt_bytes(f));
  for (size_t i = 0; i < n; ++i) {
    const float x = next_value();
    if (f == F16) { const __half h = __float2half(x); std::memcpy(&v[i * 2], &h, 2); }
    else if (f == BF16) { const __nv_bfloat16 h = __float2bfloat16(x); std::memcpy(&v[i * 2], &h, 2); }
    else std::memcpy(&v[i * 4], &x, 4);
  }
  return v;
}

struct Case {
  const char* name;
  Fmt in, out;
  cublasComputeType_t compute;
  int m, n, k;
  bool ta, tb;
  float alpha, beta;
};

static uint64_t fnv(const std::vector<uint8_t>& v) {
  uint64_t h = 1469598103934665603ull;
  for (uint8_t b : v) { h ^= b; h *= 1099511628211ull; }
  return h;
}

static cudaDataType dt(Fmt f) { return f == F16 ? CUDA_R_16F : f == BF16 ? CUDA_R_16BF : CUDA_R_32F; }

static int g_cc = 0;   // compute capability times ten of the device

// The plain FP32 answer or the TF32 one? The product of the same inputs in double, the normwise error of the output against it: TF32 inputs
// (10 bits) give about 1e-4 to 1e-3, an FP32 kernel 1e-6 and below.
static const char* tf32_class(const Case& c, const std::vector<uint8_t>& A, const std::vector<uint8_t>& B, const std::vector<uint8_t>& C) {
  const int lda = c.ta ? c.k : c.m, ldb = c.tb ? c.n : c.k;
  auto f = [](const std::vector<uint8_t>& v, size_t i) { float x; std::memcpy(&x, &v[i * 4], 4); return static_cast<double>(x); };
  double err = 0, mag = 0;
  for (int j = 0; j < c.n; j += 7)
    for (int i = 0; i < c.m; i += 5) {
      double ref = 0;
      for (int p = 0; p < c.k; ++p)
        ref += f(A, c.ta ? p + static_cast<size_t>(i) * lda : i + static_cast<size_t>(p) * lda) * f(B, c.tb ? j + static_cast<size_t>(p) * ldb : p + static_cast<size_t>(j) * ldb);
      const double got = f(C, i + static_cast<size_t>(j) * c.m);
      err = std::max(err, std::fabs(got - ref));
      mag = std::max(mag, std::fabs(ref));
    }
  return err / mag < 2e-6 ? "plain fp32" : "tf32";
}

static void run(cublasHandle_t h, const Case& c) {
  g_state = 0x9e3779b97f4a7c15ull ^ (static_cast<uint64_t>(c.m) << 40) ^ (static_cast<uint64_t>(c.n) << 20) ^ static_cast<uint64_t>(c.k);
  const int lda = c.ta ? c.k : c.m, ldb = c.tb ? c.n : c.k, ldc = c.m;
  const size_t na = static_cast<size_t>(lda) * (c.ta ? c.m : c.k), nb = static_cast<size_t>(ldb) * (c.tb ? c.k : c.n),
               nc = static_cast<size_t>(ldc) * c.n;
  auto A = make(c.in, na), B = make(c.in, nb), C = make(c.out, nc);
  void *dA, *dB, *dC;
  cudaMalloc(&dA, A.size());
  cudaMalloc(&dB, B.size());
  cudaMalloc(&dC, C.size());
  cudaMemcpy(dA, A.data(), A.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dB, B.data(), B.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dC, C.data(), C.size(), cudaMemcpyHostToDevice);
  cublasSetMathMode(h, c.compute == CUBLAS_COMPUTE_32F_FAST_TF32 ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH);
  const cublasStatus_t st = cublasGemmEx(h, c.ta ? CUBLAS_OP_T : CUBLAS_OP_N, c.tb ? CUBLAS_OP_T : CUBLAS_OP_N, c.m, c.n, c.k, &c.alpha,
                                         dA, dt(c.in), lda, dB, dt(c.in), ldb, &c.beta, dC, dt(c.out), ldc, c.compute, CUBLAS_GEMM_DEFAULT);
  cudaDeviceSynchronize();
  cudaMemcpy(C.data(), dC, C.size(), cudaMemcpyDeviceToHost);
  std::printf("%s: status %d", c.name, static_cast<int>(st));
  if (st == CUBLAS_STATUS_SUCCESS && c.compute == CUBLAS_COMPUTE_32F_FAST_TF32 && g_cc < 80) {
    // A card before Ampere has no TF32 tensor core: its answer is an ordinary FP32 kernel's, whose association is the library's.
    // Only that it is the plain answer (and not the TF32 one) is held to.
    std::printf(" class %s", tf32_class(c, A, B, C));
  } else if (st == CUBLAS_STATUS_SUCCESS) {
    if (c.compute == CUBLAS_COMPUTE_32F_FAST_TF32) std::printf(" class %s", tf32_class(c, A, B, C));
    std::printf(" checksum 0x%016llx first", static_cast<unsigned long long>(fnv(C)));
    for (int i = 0; i < 4 && static_cast<size_t>(i) < nc; ++i) {
      if (c.out == F32) { uint32_t u; std::memcpy(&u, &C[i * 4], 4); std::printf(" %08x", u); }
      else { uint16_t u; std::memcpy(&u, &C[i * 2], 2); std::printf(" %04x", u); }
    }
  }
  std::printf("\n");
  cudaFree(dA); cudaFree(dB); cudaFree(dC);
}

// --sweep: the K walk of cuBLAS's kernels (K = 16 to 1024 at 128x128 into FP32 and FP16, all three formats), printed by the card runs of the
// Hopper and Blackwell issues (a wgmma kernel steps K by 16 per instruction, 8 for TF32); not part of the pinned files of the default run.
int main(int argc, char** argv) {
  const bool sweep = argc > 1 && std::strcmp(argv[1], "--sweep") == 0;
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  g_cc = prop.major * 10 + prop.minor;
  cublasHandle_t h;
  cublasCreate(&h);
  const cublasComputeType_t C32 = CUBLAS_COMPUTE_32F, CT = CUBLAS_COMPUTE_32F_FAST_TF32;
  const Case cases[] = {
      // The shape of the application smoke's gemm_f16 / gemm_bf16 (PyTorch x.half() @ y.half()), and others in the same family.
      {"f16 f16 32x40x48 NN",       F16,  F16, C32, 32, 40, 48, false, false, 1.f, 0.f},
      {"bf16 bf16 32x40x48 NN",     BF16, BF16, C32, 32, 40, 48, false, false, 1.f, 0.f},
      {"f16 f32 32x40x48 NN",       F16,  F32, C32, 32, 40, 48, false, false, 1.f, 0.f},
      {"bf16 f32 32x40x48 NN",      BF16, F32, C32, 32, 40, 48, false, false, 1.f, 0.f},
      {"f16 f16 64x64x64 NN",       F16,  F16, C32, 64, 64, 64, false, false, 1.f, 0.f},
      {"f16 f16 64x64x64 TN",       F16,  F16, C32, 64, 64, 64, true,  false, 1.f, 0.f},
      {"f16 f16 64x64x64 NT",       F16,  F16, C32, 64, 64, 64, false, true,  1.f, 0.f},
      {"f16 f32 128x96x256 NN",     F16,  F32, C32, 128, 96, 256, false, false, 1.f, 0.f},
      {"f16 f32 128x96x256 TN",     F16,  F32, C32, 128, 96, 256, true,  false, 1.f, 0.f},
      {"bf16 f32 128x96x256 NN",    BF16, F32, C32, 128, 96, 256, false, false, 1.f, 0.f},
      {"f16 f16 96x80x512 alpha beta", F16, F16, C32, 96, 80, 512, false, false, 0.5f, 0.25f},
      {"f16 f32 64x64x16 NN",       F16,  F32, C32, 64, 64, 16, false, false, 1.f, 0.f},
      {"f16 f32 64x64x8 NN",        F16,  F32, C32, 64, 64, 8, false, false, 1.f, 0.f},
      // TF32: a product big enough for the card's tensor-core kernel (m n k >= 2^21).
      {"tf32 f32 128x128x128 NN",   F32,  F32, CT, 128, 128, 128, false, false, 1.f, 0.f},
      {"tf32 f32 128x128x128 TN",   F32,  F32, CT, 128, 128, 128, true,  false, 1.f, 0.f},
      {"tf32 f32 128x128x128 NT alpha beta", F32, F32, CT, 128, 128, 128, false, true, 0.5f, 0.25f},
      // Products cuBLAS cuts over K (issue "Cross-architecture (cuBLAS tensor-core GEMM): products cuBLAS splits over K"): the slices of each are
      // a chain from zero, summed in order. Picked from the survey tables of nvidia/src/cublas_splitk_{a10g,t4}.inc by
      // tools/cublas_splitk/gen_cases.py: a spread of transposes, types and slice counts, some with alpha and beta.
      {"splitk bf16 f32 64x64x256 NN", BF16, F32, C32, 64, 64, 256, false, false, 1.f, 0.f},
      {"splitk bf16 f32 64x64x256 NN alpha beta", BF16, F32, C32, 64, 64, 256, false, false, 0.5f, 0.25f},
      {"splitk bf16 f32 64x64x256 NN alpha beta 1.3 0.7", BF16, F32, C32, 64, 64, 256, false, false, 1.3f, 0.7f},
      {"splitk bf16 f32 64x64x256 NN alpha 1.3", BF16, F32, C32, 64, 64, 256, false, false, 1.3f, 0.f},
      {"splitk bf16 f32 64x64x256 NN beta 0.7", BF16, F32, C32, 64, 64, 256, false, false, 1.f, 0.7f},
      {"splitk bf16 f32 64x64x256 TN", BF16, F32, C32, 64, 64, 256, true, false, 1.f, 0.f},
      {"splitk bf16 f32 64x64x256 TN alpha beta", BF16, F32, C32, 64, 64, 256, true, false, 0.5f, 0.25f},
      {"splitk bf16 f32 64x64x256 TN alpha beta 1.3 0.7", BF16, F32, C32, 64, 64, 256, true, false, 1.3f, 0.7f},
      {"splitk bf16 f32 64x64x256 TN alpha 1.3", BF16, F32, C32, 64, 64, 256, true, false, 1.3f, 0.f},
      {"splitk bf16 f32 64x64x256 TN beta 0.7", BF16, F32, C32, 64, 64, 256, true, false, 1.f, 0.7f},
      {"splitk bf16 f32 64x64x4096 NT alpha beta 1.3 0.7", BF16, F32, C32, 64, 64, 4096, false, true, 1.3f, 0.7f},
      {"splitk bf16 f32 64x128x1024 NN", BF16, F32, C32, 64, 128, 1024, false, false, 1.f, 0.f},
      {"splitk bf16 f32 64x128x1024 NN alpha beta", BF16, F32, C32, 64, 128, 1024, false, false, 0.5f, 0.25f},
      {"splitk bf16 f32 64x128x1024 NN alpha beta 1.3 0.7", BF16, F32, C32, 64, 128, 1024, false, false, 1.3f, 0.7f},
      {"splitk bf16 f32 64x128x1024 NN alpha 1.3", BF16, F32, C32, 64, 128, 1024, false, false, 1.3f, 0.f},
      {"splitk bf16 f32 64x128x1024 NN beta 0.7", BF16, F32, C32, 64, 128, 1024, false, false, 1.f, 0.7f},
      {"splitk bf16 f32 64x128x2048 NT alpha beta", BF16, F32, C32, 64, 128, 2048, false, true, 0.5f, 0.25f},
      {"splitk bf16 f32 128x64x1536 TN alpha beta 1.3 0.7", BF16, F32, C32, 128, 64, 1536, true, false, 1.3f, 0.7f},
      {"splitk bf16 f32 128x128x768 NN", BF16, F32, C32, 128, 128, 768, false, false, 1.f, 0.f},
      {"splitk bf16 f32 128x128x768 NN alpha beta", BF16, F32, C32, 128, 128, 768, false, false, 0.5f, 0.25f},
      {"splitk bf16 f32 128x128x768 NN alpha beta 1.3 0.7", BF16, F32, C32, 128, 128, 768, false, false, 1.3f, 0.7f},
      {"splitk bf16 f32 128x128x768 NN alpha 1.3", BF16, F32, C32, 128, 128, 768, false, false, 1.3f, 0.f},
      {"splitk bf16 f32 128x128x768 NN beta 0.7", BF16, F32, C32, 128, 128, 768, false, false, 1.f, 0.7f},
      {"splitk bf16 f32 128x128x1024 NN", BF16, F32, C32, 128, 128, 1024, false, false, 1.f, 0.f},
      {"splitk bf16 f32 128x128x1024 NN alpha beta", BF16, F32, C32, 128, 128, 1024, false, false, 0.5f, 0.25f},
      {"splitk bf16 f32 128x128x1024 NN alpha beta 1.3 0.7", BF16, F32, C32, 128, 128, 1024, false, false, 1.3f, 0.7f},
      {"splitk bf16 f32 128x128x1024 NN alpha 1.3", BF16, F32, C32, 128, 128, 1024, false, false, 1.3f, 0.f},
      {"splitk bf16 f32 128x128x1024 NN beta 0.7", BF16, F32, C32, 128, 128, 1024, false, false, 1.f, 0.7f},
      {"splitk bf16 f32 256x64x1024 TT alpha beta 1.3 0.7", BF16, F32, C32, 256, 64, 1024, true, true, 1.3f, 0.7f},
      {"splitk f16 f16 64x64x128 TT", F16, F16, C32, 64, 64, 128, true, true, 1.f, 0.f},
      {"splitk f16 f16 64x64x128 TT alpha beta", F16, F16, C32, 64, 64, 128, true, true, 0.5f, 0.25f},
      {"splitk f16 f16 64x64x128 TT alpha beta 1.3 0.7", F16, F16, C32, 64, 64, 128, true, true, 1.3f, 0.7f},
      {"splitk f16 f16 64x64x128 TT alpha 1.3", F16, F16, C32, 64, 64, 128, true, true, 1.3f, 0.f},
      {"splitk f16 f16 64x64x128 TT beta 0.7", F16, F16, C32, 64, 64, 128, true, true, 1.f, 0.7f},
      {"splitk f16 f16 64x128x1536 NN alpha beta", F16, F16, C32, 64, 128, 1536, false, false, 0.5f, 0.25f},
      {"splitk f16 f16 64x512x512 TT alpha beta 1.3 0.7", F16, F16, C32, 64, 512, 512, true, true, 1.3f, 0.7f},
      {"splitk f16 f16 256x64x768 NN", F16, F16, C32, 256, 64, 768, false, false, 1.f, 0.f},
      {"splitk f16 f16 256x64x768 TN alpha beta", F16, F16, C32, 256, 64, 768, true, false, 0.5f, 0.25f},
      {"splitk f16 f32 64x64x128 TN", F16, F32, C32, 64, 64, 128, true, false, 1.f, 0.f},
      {"splitk f16 f32 64x64x128 TN alpha beta", F16, F32, C32, 64, 64, 128, true, false, 0.5f, 0.25f},
      {"splitk f16 f32 64x64x128 TN alpha beta 1.3 0.7", F16, F32, C32, 64, 64, 128, true, false, 1.3f, 0.7f},
      {"splitk f16 f32 64x64x128 TN alpha 1.3", F16, F32, C32, 64, 64, 128, true, false, 1.3f, 0.f},
      {"splitk f16 f32 64x64x128 TN beta 0.7", F16, F32, C32, 64, 64, 128, true, false, 1.f, 0.7f},
      {"splitk f16 f32 64x64x256 NN", F16, F32, C32, 64, 64, 256, false, false, 1.f, 0.f},
      {"splitk f16 f32 64x64x256 NN alpha beta", F16, F32, C32, 64, 64, 256, false, false, 0.5f, 0.25f},
      {"splitk f16 f32 64x64x256 NN alpha beta 1.3 0.7", F16, F32, C32, 64, 64, 256, false, false, 1.3f, 0.7f},
      {"splitk f16 f32 64x64x256 NN alpha 1.3", F16, F32, C32, 64, 64, 256, false, false, 1.3f, 0.f},
      {"splitk f16 f32 64x64x256 NN beta 0.7", F16, F32, C32, 64, 64, 256, false, false, 1.f, 0.7f},
      {"splitk f16 f32 64x64x256 TN", F16, F32, C32, 64, 64, 256, true, false, 1.f, 0.f},
      {"splitk f16 f32 64x64x256 TN alpha beta", F16, F32, C32, 64, 64, 256, true, false, 0.5f, 0.25f},
      {"splitk f16 f32 64x64x256 TN alpha beta 1.3 0.7", F16, F32, C32, 64, 64, 256, true, false, 1.3f, 0.7f},
      {"splitk f16 f32 64x64x256 TN alpha 1.3", F16, F32, C32, 64, 64, 256, true, false, 1.3f, 0.f},
      {"splitk f16 f32 64x64x256 TN beta 0.7", F16, F32, C32, 64, 64, 256, true, false, 1.f, 0.7f},
      {"splitk f16 f32 64x64x1536 TT alpha beta 1.3 0.7", F16, F32, C32, 64, 64, 1536, true, true, 1.3f, 0.7f},
      {"splitk f16 f32 64x64x4096 NN", F16, F32, C32, 64, 64, 4096, false, false, 1.f, 0.f},
      {"splitk f16 f32 64x128x512 NT alpha beta", F16, F32, C32, 64, 128, 512, false, true, 0.5f, 0.25f},
      {"splitk f16 f32 128x128x512 NN alpha beta 1.3 0.7", F16, F32, C32, 128, 128, 512, false, false, 1.3f, 0.7f},
      {"splitk tf32 f32 64x64x2048 TT", F32, F32, CT, 64, 64, 2048, true, true, 1.f, 0.f},
      {"splitk tf32 f32 128x64x256 TN", F32, F32, CT, 128, 64, 256, true, false, 1.f, 0.f},
      {"splitk tf32 f32 128x64x256 TN alpha beta", F32, F32, CT, 128, 64, 256, true, false, 0.5f, 0.25f},
      {"splitk tf32 f32 128x64x256 TN alpha beta 1.3 0.7", F32, F32, CT, 128, 64, 256, true, false, 1.3f, 0.7f},
      {"splitk tf32 f32 128x64x256 TN alpha 1.3", F32, F32, CT, 128, 64, 256, true, false, 1.3f, 0.f},
      {"splitk tf32 f32 128x64x256 TN beta 0.7", F32, F32, CT, 128, 64, 256, true, false, 1.f, 0.7f},
      {"splitk tf32 f32 128x64x1024 TT alpha beta 1.3 0.7", F32, F32, CT, 128, 64, 1024, true, true, 1.3f, 0.7f},
      {"splitk tf32 f32 128x256x256 NN", F32, F32, CT, 128, 256, 256, false, false, 1.f, 0.f},
      {"splitk tf32 f32 128x256x256 NN alpha beta", F32, F32, CT, 128, 256, 256, false, false, 0.5f, 0.25f},
      {"splitk tf32 f32 128x256x256 NN alpha beta 1.3 0.7", F32, F32, CT, 128, 256, 256, false, false, 1.3f, 0.7f},
      {"splitk tf32 f32 128x256x256 NN alpha 1.3", F32, F32, CT, 128, 256, 256, false, false, 1.3f, 0.f},
      {"splitk tf32 f32 128x256x256 NN beta 0.7", F32, F32, CT, 128, 256, 256, false, false, 1.f, 0.7f},
      {"splitk tf32 f32 128x256x512 NT alpha beta", F32, F32, CT, 128, 256, 512, false, true, 0.5f, 0.25f},
      {"splitk tf32 f32 256x64x1024 TN alpha beta 1.3 0.7", F32, F32, CT, 256, 64, 1024, true, false, 1.3f, 0.7f},
      {"splitk tf32 f32 512x64x512 NN", F32, F32, CT, 512, 64, 512, false, false, 1.f, 0.f},
      {"chain f16 f32 128x96x256 NN alpha beta 1.3 0.7", F16, F32, C32, 128, 96, 256, false, false, 1.3f, 0.7f},
      {"chain f16 f32 128x96x256 NN alpha 1.3", F16, F32, C32, 128, 96, 256, false, false, 1.3f, 0.f},
      {"chain f16 f32 128x96x256 NN beta 0.7", F16, F32, C32, 128, 96, 256, false, false, 1.f, 0.7f},
      {"chain f16 f16 128x96x256 NN alpha beta 1.3 0.7", F16, F16, C32, 128, 96, 256, false, false, 1.3f, 0.7f},
      {"chain f16 f16 128x96x256 NN alpha 1.3", F16, F16, C32, 128, 96, 256, false, false, 1.3f, 0.f},
      {"chain f16 f16 128x96x256 NN beta 0.7", F16, F16, C32, 128, 96, 256, false, false, 1.f, 0.7f},
      {"chain bf16 f32 128x96x256 NN alpha beta 1.3 0.7", BF16, F32, C32, 128, 96, 256, false, false, 1.3f, 0.7f},
      {"chain bf16 f32 128x96x256 NN alpha 1.3", BF16, F32, C32, 128, 96, 256, false, false, 1.3f, 0.f},
      {"chain bf16 f32 128x96x256 NN beta 0.7", BF16, F32, C32, 128, 96, 256, false, false, 1.f, 0.7f},
      {"chain tf32 f32 128x128x128 NN alpha beta 1.3 0.7", F32, F32, CT, 128, 128, 128, false, false, 1.3f, 0.7f},
      {"chain tf32 f32 128x128x128 NN alpha 1.3", F32, F32, CT, 128, 128, 128, false, false, 1.3f, 0.f},
      {"chain tf32 f32 128x128x128 NN beta 0.7", F32, F32, CT, 128, 128, 128, false, false, 1.f, 0.7f},
  };
  if (sweep) {
    static char names[64][48];
    std::vector<Case> sw;
    int n = 0;
    for (int k : {16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024}) {
      std::snprintf(names[n], 48, "f16 f32 128x128x%d NN", k); sw.push_back({names[n++], F16, F32, C32, 128, 128, k, false, false, 1.f, 0.f});
      std::snprintf(names[n], 48, "f16 f16 128x128x%d NN", k); sw.push_back({names[n++], F16, F16, C32, 128, 128, k, false, false, 1.f, 0.f});
      std::snprintf(names[n], 48, "bf16 f32 128x128x%d NN", k); sw.push_back({names[n++], BF16, F32, C32, 128, 128, k, false, false, 1.f, 0.f});
      std::snprintf(names[n], 48, "tf32 f32 128x128x%d NN", k); sw.push_back({names[n++], F32, F32, CT, 128, 128, k, false, false, 1.f, 0.f});
    }
    for (const Case& c : sw) run(h, c);
    cublasDestroy(h);
    return 0;
  }
  for (const Case& c : cases) {
    // A Turing card's BF16 and TF32 products are plain FP32 kernels (no tensor core): cuBLAS may cut those over K too, with a heuristic of its own
    // that no table here covers. Only the products of a tensor core are printed from the split-K cases.
    if (g_cc < 80 && (!std::strncmp(c.name, "splitk ", 7) || !std::strncmp(c.name, "chain ", 6)) && (c.in == BF16 || c.compute == CT)) continue;
    run(h, c);
  }
  cublasDestroy(h);
  return 0;
}
