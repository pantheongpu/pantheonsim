// The cuBLASLt rules measured on an H100 SXM5 (2026-12-15 and 2026-12-17), held to the card's recorded statuses.
//
//   lt_h100_rules           run on nvidia/h100: replays every row of nvidia/tests/data/card/h100/probes/lt_rowwise_sweep.txt (576 rows: m, n, k, lda, ldb, ldc,
//                           and the status cublasLtMatmulAlgoGetHeuristic gave for the tensor-wise control and for outer-vector scales) and holds the simulator
//                           to each status; then the block-scaled n = 3 point (status 0 on the card, lt_blockscaled_paths).
//   lt_h100_rules other     run on nvidia/b200: replays every row of nvidia/tests/data/card/b200/probes/lt_rowwise_sweep.txt.gz (the same 576 cells on a B200, 2026-12-17):
//                           the card refused the outer-vector matmul in ALL 576 (status 15) and accepted the tensor-wise control in all 576
//                           (numerics.cublaslt_outer_vector_refused); the h100's block-scaled n = 3 rule is not named there (not run on the B200), so n = 3 stays INVALID_VALUE.
//
//                           Then (2026-12-19) every row of nvidia/tests/data/card/h100/probes/lt_fp8d_sweep.txt (576 rows): E4M3 x E4M3 with tensor-wise scales into an
//                           E4M3 D with a D scale and amax (numerics.cublaslt_fp8_out_align): refused (status 15) unless m, k and the leading dimensions are multiples
//                           of 16. On nvidia/b200 (other) the same calls are all accepted: that profile does not name the rule (no B200 data).
// Heuristic calls only: nothing is run, the card's data is the status. The rows are the card's, the descriptors are those of
// nvidia/tools/h100_probes/lt_rowwise_sweep.cu (E4M3 x E4M3 into BF16, A transposed, FAST_ACCUM).
// VGPU_E2E_EXPECTS_REFUSALS: the simulator logs every refusal it answers.
#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static int fails = 0;
static void expect(bool ok, const char* what) {
  if (!ok) { std::printf("FAIL %s\n", what); ++fails; }
}

static int heuristic(cublasLtHandle_t lt, bool outer, int m, int n, int k, int lda, int ldb, int ldc, float* s1, float* sa, float* sb) {
  cublasLtMatmulDesc_t desc;
  cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  const cublasOperation_t T = CUBLAS_OP_T;
  const int8_t fast = 1;
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof T);
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof fast);
  if (outer) {
    const int32_t mode = 3;   // CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F
    cublasLtMatmulDescSetAttribute(desc, (cublasLtMatmulDescAttributes_t)31, &mode, sizeof mode);
    cublasLtMatmulDescSetAttribute(desc, (cublasLtMatmulDescAttributes_t)32, &mode, sizeof mode);
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof sa);
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof sb);
  } else {
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &s1, sizeof s1);
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &s1, sizeof s1);
  }
  cublasLtMatrixLayout_t a, b, c;
  cublasLtMatrixLayoutCreate(&a, CUDA_R_8F_E4M3, k, m, lda);
  cublasLtMatrixLayoutCreate(&b, CUDA_R_8F_E4M3, k, n, ldb);
  cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, m, n, ldc);
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  cublasLtMatmulHeuristicResult_t hr;
  int found = 0;
  const int st = (int)cublasLtMatmulAlgoGetHeuristic(lt, desc, a, b, c, c, pref, 1, &hr, &found);
  cublasLtMatmulPreferenceDestroy(pref);
  for (auto l : {a, b, c}) cublasLtMatrixLayoutDestroy(l);
  cublasLtMatmulDescDestroy(desc);
  return st;
}

// E4M3 x E4M3, tensor-wise A and B scales, E4M3 D with a D scale and amax, BF16 C (nvidia/tools/h100_probes/lt_fp8d_sweep.cu); the heuristic's status.
static int heuristic_fp8d(cublasLtHandle_t lt, int m, int n, int k, int lda, int ldb, int ldc, float* s1) {
  cublasLtMatmulDesc_t desc;
  cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  const cublasOperation_t T = CUBLAS_OP_T;
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof T);
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &s1, sizeof s1);
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &s1, sizeof s1);
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &s1, sizeof s1);
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, &s1, sizeof s1);
  cublasLtMatrixLayout_t a, b, c, d;
  cublasLtMatrixLayoutCreate(&a, CUDA_R_8F_E4M3, k, m, lda);
  cublasLtMatrixLayoutCreate(&b, CUDA_R_8F_E4M3, k, n, ldb);
  cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, m, n, ldc);
  cublasLtMatrixLayoutCreate(&d, CUDA_R_8F_E4M3, m, n, ldc);
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  cublasLtMatmulHeuristicResult_t hr;
  int found = 0;
  const int st = (int)cublasLtMatmulAlgoGetHeuristic(lt, desc, a, b, c, d, pref, 1, &hr, &found);
  cublasLtMatmulPreferenceDestroy(pref);
  for (auto l : {a, b, c, d}) cublasLtMatrixLayoutDestroy(l);
  cublasLtMatmulDescDestroy(desc);
  return st;
}

// FP8 with VEC128_32F A scales and BLK128x128_32F B scales at m, n, k = 256 (lt_blockscaled_paths.cu's hopper form); the heuristic's status.
static int vec128(cublasLtHandle_t lt, int m, int n, float* s) {
  const int k = 256;
  cublasLtMatmulDesc_t desc;
  cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  const cublasOperation_t T = CUBLAS_OP_T;
  const int32_t am = 4, bm = 5;   // VEC128_32F, BLK128x128_32F
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof T);
  cublasLtMatmulDescSetAttribute(desc, (cublasLtMatmulDescAttributes_t)31, &am, sizeof am);
  cublasLtMatmulDescSetAttribute(desc, (cublasLtMatmulDescAttributes_t)32, &bm, sizeof bm);
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &s, sizeof s);
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &s, sizeof s);
  cublasLtMatrixLayout_t a, b, d;
  cublasLtMatrixLayoutCreate(&a, CUDA_R_8F_E4M3, k, m, k);
  cublasLtMatrixLayoutCreate(&b, CUDA_R_8F_E4M3, k, n, k);
  cublasLtMatrixLayoutCreate(&d, CUDA_R_32F, m, n, m);
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  cublasLtMatmulHeuristicResult_t hr;
  int found = 0;
  const int st = (int)cublasLtMatmulAlgoGetHeuristic(lt, desc, a, b, d, d, pref, 1, &hr, &found);
  cublasLtMatmulPreferenceDestroy(pref);
  for (auto l : {a, b, d}) cublasLtMatrixLayoutDestroy(l);
  cublasLtMatmulDescDestroy(desc);
  return st;
}

int main(int argc, char** argv) {
  const bool h100 = !(argc > 1 && std::strcmp(argv[1], "other") == 0);
  const char* data = std::getenv("VGPU_E2E_DATA");
  if (!data) { std::printf("SKIP: VGPU_E2E_DATA is not set\n"); return 0; }
  cublasLtHandle_t lt;
  if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) { std::printf("FAIL cublasLtCreate\n"); return 1; }
  float *s1 = nullptr, *sa = nullptr, *sb = nullptr;
  cudaMalloc((void**)&s1, 4);
  cudaMalloc((void**)&sa, 1024);
  cudaMalloc((void**)&sb, 1024);
  const std::string path = std::string(data) + (h100 ? "/card/h100/probes/lt_rowwise_sweep.txt" : "/card/b200/probes/lt_rowwise_sweep.txt.gz");
  std::FILE* f = h100 ? std::fopen(path.c_str(), "r") : popen(("gzip -dc '" + path + "'").c_str(), "r");   // (the B200's file is gzipped)
  if (!f) { std::printf("FAIL cannot open %s\n", path.c_str()); return 1; }
  char line[512];
  int rows = 0, refused = 0, accepted = 0;
  while (std::fgets(line, sizeof line, f)) {
    int m, n, k, lda, ldb, ldc, th, tf, tm, oh, of, om;
    if (std::sscanf(line, "m %d n %d k %d lda %d ldb %d ldc %d | tensor: heur %d found %d mm %d | outer: heur %d found %d mm %d", &m, &n, &k, &lda, &ldb,
                    &ldc, &th, &tf, &tm, &oh, &of, &om) != 12)
      continue;
    ++rows;
    char what[128];
    std::snprintf(what, sizeof what, "m %d n %d k %d lda %d ldc %d tensor-wise control", m, n, k, lda, ldc);
    expect(heuristic(lt, false, m, n, k, lda, ldb, ldc, s1, sa, sb) == th, what);   // the card accepted all 576 (th == 0)
    std::snprintf(what, sizeof what, "m %d n %d k %d lda %d ldc %d outer-vector (card heuristic status %d)", m, n, k, lda, ldc, oh);   // (the B200's rows all say 15)
    expect(heuristic(lt, true, m, n, k, lda, ldb, ldc, s1, sa, sb) == oh, what);
    (oh ? refused : accepted)++;
  }
  if (h100) std::fclose(f); else pclose(f);
  expect(rows == 576 && refused == (h100 ? 336 : 576) && accepted == (h100 ? 240 : 0), "the sweep file holds 576 rows with the card's refusals (H100 336, B200 576)");
  std::printf("%d rows replayed: the card refused %d, accepted %d\n", rows, refused, accepted);

  {   // E4M3 D: the card's statuses, row for row (h100); the profile without the rule accepts every row.
    const std::string fpath = std::string(data) + "/card/h100/probes/lt_fp8d_sweep.txt";
    std::FILE* g = std::fopen(fpath.c_str(), "r");
    if (!g) { std::printf("FAIL cannot open %s\n", fpath.c_str()); return 1; }
    int frows = 0, frefused = 0, faccepted = 0;
    while (std::fgets(line, sizeof line, g)) {
      int m, n, k, lda, ldb, ldc, fh, ff, fmh, fmn;
      if (std::sscanf(line, "m %d n %d k %d lda %d ldb %d ldc %d | f8: heur %d found %d mm_h %d mm_n %d", &m, &n, &k, &lda, &ldb, &ldc, &fh, &ff, &fmh, &fmn) != 10)
        continue;
      ++frows;
      char what[128];
      std::snprintf(what, sizeof what, "m %d n %d k %d lda %d ldc %d E4M3 D (card heuristic status %d)", m, n, k, lda, ldc, fh);
      expect(heuristic_fp8d(lt, m, n, k, lda, ldb, ldc, s1) == (h100 ? fh : 0), what);
      (fh ? frefused : faccepted)++;
    }
    std::fclose(g);
    expect(frows == 576 && frefused == 432 && faccepted == 144, "the E4M3 D sweep file holds 576 rows (432 refused, 144 accepted)");
    std::printf("%d E4M3 D rows replayed: the card refused %d, accepted %d\n", frows, frefused, faccepted);
  }

  // Block-scaled n = 3: the card gave status 0 at m 8, n 3 (session-lt_blockscaled_paths.txt.gz). The simulator's m % 4 rule stays (not measured).
  expect(vec128(lt, 8, 4, s1) == 0, "VEC128/BLK128 at m 8, n 4 is accepted");
  expect(vec128(lt, 8, 3, s1) == (h100 ? 0 : (int)CUBLAS_STATUS_INVALID_VALUE), h100 ? "n = 3 is accepted (the card's status 0)" : "n = 3 is INVALID_VALUE");
  expect(vec128(lt, 6, 4, s1) == (int)CUBLAS_STATUS_INVALID_VALUE, "m = 6 stays INVALID_VALUE (no card data)");
  cudaFree(s1);
  cudaFree(sa);
  cudaFree(sb);
  cublasLtDestroy(lt);
  std::printf("%s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
