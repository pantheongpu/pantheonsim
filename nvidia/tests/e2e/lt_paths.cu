// cuBLASLt as PyTorch drives it: fp16 and bf16 matmuls with a bias epilogue
// (addmm, Linear), strided batches (bmm), and torch._scaled_mm's FP8 matmuls
// with tensor-wise and row-wise scales, an FP8 output with its scale and amax.
//
// The reference is computed here on the host, and the conversions to and from
// fp8, fp16 and bf16 come from CUDA's own headers, so the shim's hand-written
// encoders are checked against NVIDIA's rather than against themselves.
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <vector>

static int failures = 0;

static void check(bool ok, const char* what, double err) {
  std::printf("%-4s %s (%.2e)\n", ok ? "ok" : "FAIL", what, err);
  if (!ok) ++failures;
}

#define CK(x)                                                                    \
  do {                                                                           \
    const int r_ = (int)(x);                                                     \
    if (r_ != 0) {                                                               \
      std::printf("FAIL %s returned %d\n", #x, r_);                             \
      ++failures;                                                                \
      return;                                                                    \
    }                                                                            \
  } while (0)

template <class T> T* upload(const std::vector<T>& h) {
  T* d = nullptr;
  cudaMalloc(&d, std::max<size_t>(1, h.size()) * sizeof(T));
  cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
  return d;
}
template <class T> std::vector<T> download(const T* d, size_t n) {
  std::vector<T> h(n);
  cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
  return h;
}

static double val(int i, int j, int seed) { return std::sin(0.37 * i + 0.61 * j + seed) * 1.5; }

// Host conversions, from NVIDIA's headers.
static float f(__half h) { return __half2float(h); }
static float f(__nv_bfloat16 h) { return __bfloat162float(h); }
static float f(__nv_fp8_e4m3 h) { return (float)h; }

static double max_rel(const std::vector<double>& ref, const std::vector<double>& got) {
  double err = 0, scale = 1e-30;
  for (size_t i = 0; i < ref.size(); ++i) {
    err = std::fmax(err, std::fabs(ref[i] - got[i]));
    scale = std::fmax(scale, std::fabs(ref[i]));
  }
  return err / scale;
}

static cublasLtHandle_t lt;

struct Layouts {
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr, d = nullptr;
  ~Layouts() {
    for (auto l : {a, b, c, d})
      if (l) cublasLtMatrixLayoutDestroy(l);
  }
};

// D = A^T B + bias in fp16, ReLU'd, as a Linear layer's forward: A is k x m
// (weights, transposed), B is k x n, column-major.
static void half_bias_relu() {
  const int m = 5, n = 4, k = 7;
  std::vector<__half> a((size_t)k * m), b((size_t)k * n), bias(m), d((size_t)m * n);
  for (int i = 0; i < k * m; ++i) a[i] = __float2half((float)val(i % k, i / k, 1));
  for (int i = 0; i < k * n; ++i) b[i] = __float2half((float)val(i % k, i / k, 2));
  for (int i = 0; i < m; ++i) bias[i] = __float2half((float)(0.25 * i - 0.5));
  __half *da = upload(a), *db = upload(b), *dbias = upload(bias), *dd = upload(d);
  cublasLtMatmulDesc_t desc;
  CK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const cublasOperation_t T = CUBLAS_OP_T;
  const cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_RELU_BIAS;
  CK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof T));
  CK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof epi));
  CK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &dbias, sizeof dbias));
  Layouts L;
  CK(cublasLtMatrixLayoutCreate(&L.a, CUDA_R_16F, k, m, k));
  CK(cublasLtMatrixLayoutCreate(&L.b, CUDA_R_16F, k, n, k));
  CK(cublasLtMatrixLayoutCreate(&L.d, CUDA_R_16F, m, n, m));
  const float alpha = 1.0f, beta = 0.0f;
  CK(cublasLtMatmul(lt, desc, &alpha, da, L.a, db, L.b, &beta, dd, L.d, dd, L.d, nullptr, nullptr, 0, 0));
  const auto out = download(dd, d.size());
  std::vector<double> ref, got;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      double s = f(bias[i]);
      for (int p = 0; p < k; ++p) s += (double)f(a[(size_t)i * k + p]) * f(b[(size_t)j * k + p]);
      ref.push_back(s > 0 ? s : 0);
      got.push_back(f(out[(size_t)j * m + i]));
    }
  const double e = max_rel(ref, got);
  check(e < 2e-3, "fp16 A^T B + bias, ReLU epilogue", e);
  cublasLtMatmulDescDestroy(desc);
  for (void* p : {(void*)da, (void*)db, (void*)dbias, (void*)dd}) cudaFree(p);
}

// A strided batch in bf16, beta != 0 reading C, row-major layouts.
static void bf16_batched_rowmajor() {
  const int m = 3, n = 4, k = 5, batch = 3;
  std::vector<__nv_bfloat16> a((size_t)m * k * batch), b((size_t)k * n * batch), c((size_t)m * n * batch),
      d((size_t)m * n * batch);
  for (size_t i = 0; i < a.size(); ++i) a[i] = __float2bfloat16((float)val((int)i, 1, 3));
  for (size_t i = 0; i < b.size(); ++i) b[i] = __float2bfloat16((float)val((int)i, 2, 4));
  for (size_t i = 0; i < c.size(); ++i) c[i] = __float2bfloat16((float)val((int)i, 3, 5));
  auto *da = upload(a), *db = upload(b), *dc = upload(c), *dd = upload(d);
  cublasLtMatmulDesc_t desc;
  CK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  Layouts L;
  const int32_t row = CUBLASLT_ORDER_ROW, count = batch;
  auto make = [&](cublasLtMatrixLayout_t* l, int r, int cols) {
    const int64_t stride = (int64_t)r * cols;
    cublasLtMatrixLayoutCreate(l, CUDA_R_16BF, r, cols, cols);
    cublasLtMatrixLayoutSetAttribute(*l, CUBLASLT_MATRIX_LAYOUT_ORDER, &row, sizeof row);
    cublasLtMatrixLayoutSetAttribute(*l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof count);
    cublasLtMatrixLayoutSetAttribute(*l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof stride);
  };
  make(&L.a, m, k);
  make(&L.b, k, n);
  make(&L.c, m, n);
  make(&L.d, m, n);
  int32_t got_order = -1;
  size_t written = 0;
  CK(cublasLtMatrixLayoutGetAttribute(L.a, CUBLASLT_MATRIX_LAYOUT_ORDER, &got_order, sizeof got_order, &written));
  check(got_order == CUBLASLT_ORDER_ROW && written == sizeof got_order,
        "a layout reports the attribute asked for, not its batch count", 0);
  const float alpha = 0.5f, beta = -1.0f;
  CK(cublasLtMatmul(lt, desc, &alpha, da, L.a, db, L.b, &beta, dc, L.c, dd, L.d, nullptr, nullptr, 0, 0));
  const auto out = download(dd, d.size());
  std::vector<double> ref, got;
  for (int s = 0; s < batch; ++s)
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j) {
        double acc = 0;
        for (int p = 0; p < k; ++p)
          acc += (double)f(a[(size_t)s * m * k + (size_t)i * k + p]) * f(b[(size_t)s * k * n + (size_t)p * n + j]);
        ref.push_back(alpha * acc + beta * f(c[(size_t)s * m * n + (size_t)i * n + j]));
        got.push_back(f(out[(size_t)s * m * n + (size_t)i * n + j]));
      }
  const double e = max_rel(ref, got);
  check(e < 1e-2, "bf16 strided batch, row-major, alpha A B + beta C", e);
  cublasLtMatmulDescDestroy(desc);
  for (void* p : {(void*)da, (void*)db, (void*)dc, (void*)dd}) cudaFree(p);
}

// torch._scaled_mm: E4M3 A^T B with fp32 scales on the device, bf16 out; then
// row-wise (outer-vector) scales; then an E4M3 output with its scale and amax.
static void fp8_scaled() {
  const int m = 4, n = 6, k = 8;
  std::vector<__nv_fp8_e4m3> a((size_t)k * m), b((size_t)k * n);
  for (int i = 0; i < k * m; ++i) a[i] = __nv_fp8_e4m3((float)val(i % k, i / k, 6) * 3);
  for (int i = 0; i < k * n; ++i) b[i] = __nv_fp8_e4m3((float)val(i % k, i / k, 7) * 3);
  auto *da = upload(a), *db = upload(b);
  const std::vector<float> sa_t = {0.5f}, sb_t = {2.5f};
  std::vector<float> sa_r(m), sb_r(n);
  for (int i = 0; i < m; ++i) sa_r[i] = 0.25f * (i + 1);
  for (int j = 0; j < n; ++j) sb_r[j] = 1.0f + 0.5f * j;
  float *dsa = upload(sa_t), *dsb = upload(sb_t), *dsar = upload(sa_r), *dsbr = upload(sb_r);
  auto dot = [&](int i, int j) {
    double s = 0;
    for (int p = 0; p < k; ++p) s += (double)f(a[(size_t)i * k + p]) * f(b[(size_t)j * k + p]);
    return s;
  };

  cublasLtMatmulDesc_t desc;
  CK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const cublasOperation_t T = CUBLAS_OP_T;
  const int8_t fast = 1;
  CK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof T));
  CK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof fast));
  CK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dsa, sizeof dsa));
  CK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dsb, sizeof dsb));
  Layouts L;
  CK(cublasLtMatrixLayoutCreate(&L.a, CUDA_R_8F_E4M3, k, m, k));
  CK(cublasLtMatrixLayoutCreate(&L.b, CUDA_R_8F_E4M3, k, n, k));
  CK(cublasLtMatrixLayoutCreate(&L.c, CUDA_R_16BF, m, n, m));
  CK(cublasLtMatrixLayoutCreate(&L.d, CUDA_R_16BF, m, n, m));
  auto* dd = upload(std::vector<__nv_bfloat16>((size_t)m * n));
  const float alpha = 1.0f, beta = 0.0f;
  cublasLtMatmulPreference_t pref;
  CK(cublasLtMatmulPreferenceCreate(&pref));
  cublasLtMatmulHeuristicResult_t heur;
  int found = 0;
  CK(cublasLtMatmulAlgoGetHeuristic(lt, desc, L.a, L.b, L.c, L.d, pref, 1, &heur, &found));
  CK(cublasLtMatmul(lt, desc, &alpha, da, L.a, db, L.b, &beta, dd, L.c, dd, L.d, &heur.algo, nullptr, 0, 0));
  auto out = download(dd, (size_t)m * n);
  std::vector<double> ref, got;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      ref.push_back(sa_t[0] * sb_t[0] * dot(i, j));
      got.push_back(f(out[(size_t)j * m + i]));
    }
  double e = max_rel(ref, got);
  check(e < 1e-2 && found == 1, "E4M3 A^T B with tensor-wise scales, bf16 out", e);

  // Row-wise: one scale per row of A^T (m of them) and per column of B (n).
  const int32_t outer = 3;  // CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F
  CK(cublasLtMatmulDescSetAttribute(desc, (cublasLtMatmulDescAttributes_t)31, &outer, sizeof outer));
  CK(cublasLtMatmulDescSetAttribute(desc, (cublasLtMatmulDescAttributes_t)32, &outer, sizeof outer));
  CK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dsar, sizeof dsar));
  CK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dsbr, sizeof dsbr));
  int cc_major = 0;
  cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
  if (!std::getenv("VGPU_GPU") && (cc_major == 9 || cc_major == 10)) {
    // Measured on an H100 80GB HBM3 (2026-12-15, nvidia/tests/data/card/h100/logs/native/lt_paths.txt): the tensor-wise matmul above passes at this
    // shape (m 4, n 6, k 8) and THIS call returns CUBLAS_STATUS_NOT_SUPPORTED (15). Which condition refuses (the 8-byte leading dimension or
    // the outer-vector mode on cc 9.0) is not known, so the check is not run on a real Hopper.
    std::printf("skip E4M3 A^T B with row-wise (outer-vector) scales: NOT_SUPPORTED at this shape on an H100 or a B200 (refused at every shape of the B200 sweep)\n");
  } else if (cc_major == 9) {
    // The simulator's H100 profile names numerics.cublaslt_outer_vector_align: the card refuses outer-vector scales unless m % 8 == 0 and the leading
    // dimensions are multiples of 16 (nvidia/tests/data/card/h100/probes/lt_rowwise_sweep.txt; replayed whole by e2e_lt_h100_rules). m 4 is refused;
    // the numbers are then checked at a shape the card accepts (m 8, n 6, k 16, leading dimension 16).
    check(cublasLtMatmul(lt, desc, &alpha, da, L.a, db, L.b, &beta, dd, L.c, dd, L.d, nullptr, nullptr, 0, 0) == CUBLAS_STATUS_NOT_SUPPORTED,
          "row-wise (outer-vector) scales at m 4 are refused on an H100 profile", 0);
    const int m8 = 8, n8 = 6, k8 = 16;
    std::vector<__nv_fp8_e4m3> a8((size_t)k8 * m8), b8((size_t)k8 * n8);
    for (int i = 0; i < k8 * m8; ++i) a8[i] = __nv_fp8_e4m3((float)val(i % k8, i / k8, 6) * 3);
    for (int i = 0; i < k8 * n8; ++i) b8[i] = __nv_fp8_e4m3((float)val(i % k8, i / k8, 7) * 3);
    auto *da8 = upload(a8), *db8 = upload(b8);
    std::vector<float> sa8(m8), sb8(n8);
    for (int i = 0; i < m8; ++i) sa8[i] = 0.25f * (i + 1);
    for (int j = 0; j < n8; ++j) sb8[j] = 1.0f + 0.5f * j;
    float *dsa8 = upload(sa8), *dsb8 = upload(sb8);
    CK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dsa8, sizeof dsa8));
    CK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dsb8, sizeof dsb8));
    Layouts L8r;
    CK(cublasLtMatrixLayoutCreate(&L8r.a, CUDA_R_8F_E4M3, k8, m8, k8));
    CK(cublasLtMatrixLayoutCreate(&L8r.b, CUDA_R_8F_E4M3, k8, n8, k8));
    CK(cublasLtMatrixLayoutCreate(&L8r.c, CUDA_R_16BF, m8, n8, m8));
    CK(cublasLtMatrixLayoutCreate(&L8r.d, CUDA_R_16BF, m8, n8, m8));
    auto* dd8 = upload(std::vector<__nv_bfloat16>((size_t)m8 * n8));
    CK(cublasLtMatmul(lt, desc, &alpha, da8, L8r.a, db8, L8r.b, &beta, dd8, L8r.c, dd8, L8r.d, nullptr, nullptr, 0, 0));
    const auto out8 = download(dd8, (size_t)m8 * n8);
    ref.clear();
    got.clear();
    for (int j = 0; j < n8; ++j)
      for (int i = 0; i < m8; ++i) {
        double s = 0;
        for (int p = 0; p < k8; ++p) s += (double)f(a8[(size_t)i * k8 + p]) * f(b8[(size_t)j * k8 + p]);
        ref.push_back(sa8[i] * sb8[j] * s);
        got.push_back(f(out8[(size_t)j * m8 + i]));
      }
    e = max_rel(ref, got);
    check(e < 1e-2, "E4M3 A^T B with row-wise (outer-vector) scales at m 8, leading dimension 16", e);
    for (void* q : {(void*)da8, (void*)db8, (void*)dsa8, (void*)dsb8, (void*)dd8}) cudaFree(q);
    // Put the m 4 scales back for the mixed-mode refusal below.
    CK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dsar, sizeof dsar));
    CK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dsbr, sizeof dsbr));
  } else {
    CK(cublasLtMatmul(lt, desc, &alpha, da, L.a, db, L.b, &beta, dd, L.c, dd, L.d, nullptr, nullptr, 0, 0));
    out = download(dd, (size_t)m * n);
    ref.clear();
    got.clear();
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < m; ++i) {
        ref.push_back(sa_r[i] * sb_r[j] * dot(i, j));
        got.push_back(f(out[(size_t)j * m + i]));
      }
    e = max_rel(ref, got);
    check(e < 1e-2, "E4M3 A^T B with row-wise (outer-vector) scales", e);
  }

  // A block scale on A with an outer-vector one on B is refused, not
  // approximated (lt_blockscaled_paths.cu has the block-scaled modes). Modes of different
  // families cannot go together: INVALID_VALUE, as an L4's cuBLASLt 13.3 answers
  // (nvidia/tests/data/lowprec/lt.l4.txt, scalemix group).
  const int32_t block = 2;  // CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0
  CK(cublasLtMatmulDescSetAttribute(desc, (cublasLtMatmulDescAttributes_t)31, &block, sizeof block));
  check(cublasLtMatmul(lt, desc, &alpha, da, L.a, db, L.b, &beta, dd, L.c, dd, L.d, nullptr, nullptr, 0, 0) ==
            CUBLAS_STATUS_INVALID_VALUE,
        "a block scale on A alone is refused", 0);
  cublasLtMatmulDescDestroy(desc);
  cublasLtMatmulPreferenceDestroy(pref);

  // E4M3 out: D = scaleD * (A^T B), saturating; amax is taken before scaleD. Measured on an H100 80GB HBM3 (2026-12-19,
  // nvidia/tests/data/card/h100/probes/lt_fp8d_sweep.txt, 576 rows, 0 violations): with an E4M3 D and tensor-wise scales cublasLtMatmulAlgoGetHeuristic answers
  // NOT_SUPPORTED (15) unless m, k and the leading dimensions of A and B and of C and D are multiples of 16 (n is free). The shape above (m 4, n 6, k 8) is
  // refused on a card and by the H100 profile (numerics.cublaslt_fp8_out_align, replayed whole by e2e_lt_h100_rules); the numbers are then checked at m 16, n 6, k 16.
  // Other Hopper or later GPUs were not measured for an FP8 D and keep the shape above.
  const bool d8_refused_here = cc_major == 9;
  {
    const int dm = d8_refused_here ? 16 : m, dn = n, dk = d8_refused_here ? 16 : k;
    std::vector<__nv_fp8_e4m3> a8d((size_t)dk * dm), b8d((size_t)dk * dn);
    for (int i = 0; i < dk * dm; ++i) a8d[i] = __nv_fp8_e4m3((float)val(i % dk, i / dk, 6) * 3);
    for (int i = 0; i < dk * dn; ++i) b8d[i] = __nv_fp8_e4m3((float)val(i % dk, i / dk, 7) * 3);
    auto *da8d = upload(a8d), *db8d = upload(b8d);
    auto dot8 = [&](int i, int j) {
      double s = 0;
      for (int p = 0; p < dk; ++p) s += (double)f(a8d[(size_t)i * dk + p]) * f(b8d[(size_t)j * dk + p]);
      return s;
    };
    cublasLtMatmulDesc_t d8;
    CK(cublasLtMatmulDescCreate(&d8, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    CK(cublasLtMatmulDescSetAttribute(d8, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof T));
    float* dscale = upload(std::vector<float>{40.0f});
    float* damax = upload(std::vector<float>{-1.0f});
    CK(cublasLtMatmulDescSetAttribute(d8, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &dscale, sizeof dscale));
    CK(cublasLtMatmulDescSetAttribute(d8, CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, &damax, sizeof damax));
    Layouts L8;
    CK(cublasLtMatrixLayoutCreate(&L8.a, CUDA_R_8F_E4M3, dk, dm, dk));
    CK(cublasLtMatrixLayoutCreate(&L8.b, CUDA_R_8F_E4M3, dk, dn, dk));
    CK(cublasLtMatrixLayoutCreate(&L8.c, CUDA_R_16BF, dm, dn, dm));
    CK(cublasLtMatrixLayoutCreate(&L8.d, CUDA_R_8F_E4M3, dm, dn, dm));
    auto* d8out = upload(std::vector<__nv_fp8_e4m3>((size_t)dm * dn));
    if (d8_refused_here) {
      // the card's refusal at m 4, n 6, k 8 (leading dimension 8), kept as a check
      cublasLtMatrixLayout_t s8a, s8b, s8c, s8d;
      CK(cublasLtMatrixLayoutCreate(&s8a, CUDA_R_8F_E4M3, k, m, k));
      CK(cublasLtMatrixLayoutCreate(&s8b, CUDA_R_8F_E4M3, k, n, k));
      CK(cublasLtMatrixLayoutCreate(&s8c, CUDA_R_16BF, m, n, m));
      CK(cublasLtMatrixLayoutCreate(&s8d, CUDA_R_8F_E4M3, m, n, m));
      auto* small = upload(std::vector<__nv_fp8_e4m3>((size_t)m * n));
      check(cublasLtMatmul(lt, d8, &alpha, da, s8a, db, s8b, &beta, nullptr, s8c, small, s8d, nullptr, nullptr, 0, 0) == CUBLAS_STATUS_NOT_SUPPORTED,
            "an E4M3 output at m 4, n 6, k 8 is refused on an H100 (m, k and the leading dimensions must be multiples of 16)", 0);
      for (auto l : {s8a, s8b, s8c, s8d}) cublasLtMatrixLayoutDestroy(l);
      cudaFree(small);
    }
    CK(cublasLtMatmul(lt, d8, &alpha, da8d, L8.a, db8d, L8.b, &beta, nullptr, L8.c, d8out, L8.d, nullptr, nullptr, 0, 0));
    const auto o8 = download(d8out, (size_t)dm * dn);
    double amax = 0;
    bool bits = true;
    int saturated = 0;
    for (int j = 0; j < dn; ++j)
      for (int i = 0; i < dm; ++i) {
        const double v = dot8(i, j);
        amax = std::fmax(amax, std::fabs(v));
        // NVIDIA's own saturating conversion is the reference, bit for bit.
        const __nv_fp8_storage_t want = __nv_cvt_double_to_fp8(v * 40.0, __NV_SATFINITE, __NV_E4M3);
        __nv_fp8_storage_t have;
        std::memcpy(&have, &o8[(size_t)j * dm + i], 1);
        if (have != want) bits = false;
        saturated += std::fabs(v * 40.0) > 448.0;
      }
    const float got_amax = download(damax, 1)[0];
    check(bits && saturated > 0, "E4M3 out matches NVIDIA's saturating conversion bit for bit", saturated);
    check(std::fabs(got_amax - amax) <= 1e-5 * amax, "amax of D is taken before D's scale", std::fabs(got_amax - amax));
    cublasLtMatmulDescDestroy(d8);
    for (auto l : {L8.a, L8.b, L8.c, L8.d}) cublasLtMatrixLayoutDestroy(l);
    for (void* p : {(void*)dscale, (void*)damax, (void*)d8out, (void*)da8d, (void*)db8d}) cudaFree(p);
  }
  for (void* p : {(void*)da, (void*)db, (void*)dsa, (void*)dsb, (void*)dsar, (void*)dsbr, (void*)dd}) cudaFree(p);
}

// alpha in device memory, and an epilogue it does not implement.
static void pointer_mode_and_refusal() {
  const int m = 3, n = 2, k = 4;
  std::vector<float> a((size_t)m * k), b((size_t)k * n);
  for (int i = 0; i < m * k; ++i) a[i] = (float)val(i, 0, 8);
  for (int i = 0; i < k * n; ++i) b[i] = (float)val(i, 1, 9);
  float *da = upload(a), *db = upload(b), *dd = upload(std::vector<float>((size_t)m * n));
  float* dalpha = upload(std::vector<float>{-2.0f, 0.0f});  // alpha, beta
  cublasLtMatmulDesc_t desc;
  CK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const int32_t mode = CUBLASLT_POINTER_MODE_DEVICE;
  CK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &mode, sizeof mode));
  Layouts L;
  CK(cublasLtMatrixLayoutCreate(&L.a, CUDA_R_32F, m, k, m));
  CK(cublasLtMatrixLayoutCreate(&L.b, CUDA_R_32F, k, n, k));
  CK(cublasLtMatrixLayoutCreate(&L.d, CUDA_R_32F, m, n, m));
  CK(cublasLtMatmul(lt, desc, dalpha, da, L.a, db, L.b, dalpha + 1, dd, L.d, dd, L.d, nullptr, nullptr, 0, 0));
  const auto out = download(dd, (size_t)m * n);
  std::vector<double> ref, got(out.begin(), out.end());
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      double s = 0;
      for (int p = 0; p < k; ++p) s += (double)a[(size_t)p * m + i] * b[(size_t)j * k + p];
      ref.push_back(-2.0 * s);
    }
  const double e = max_rel(ref, got);
  check(e < 1e-6, "alpha and beta read from device memory in the device pointer mode", e);
  const cublasLtEpilogue_t bgrad = CUBLASLT_EPILOGUE_BGRADB;
  CK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &bgrad, sizeof bgrad));
  check(cublasLtMatmul(lt, desc, dalpha, da, L.a, db, L.b, dalpha + 1, dd, L.d, dd, L.d, nullptr, nullptr, 0, 0) ==
            CUBLAS_STATUS_NOT_SUPPORTED,
        "an epilogue it does not implement is refused, not skipped", 0);
  cublasLtMatmulDescDestroy(desc);
  for (void* p : {(void*)da, (void*)db, (void*)dd, (void*)dalpha}) cudaFree(p);
}

// The logger calls frameworks and bindings make at start-up (cudarc sets a
// level). An RTX 3060's cuBLASLt takes levels 0 to 6 and refuses the rest,
// and takes any mask.
static void logger() {
  check(cublasLtLoggerSetLevel(0) == CUBLAS_STATUS_SUCCESS, "logger level 0 taken", 0);
  check(cublasLtLoggerSetLevel(5) == CUBLAS_STATUS_SUCCESS, "logger level 5 taken", 0);
  check(cublasLtLoggerSetLevel(6) == CUBLAS_STATUS_SUCCESS, "logger level 6 taken", 0);
  check(cublasLtLoggerSetLevel(7) == CUBLAS_STATUS_INVALID_VALUE, "logger level 7 refused", 0);
  check(cublasLtLoggerSetLevel(-1) == CUBLAS_STATUS_INVALID_VALUE, "logger level -1 refused", 0);
  check(cublasLtLoggerSetMask(31) == CUBLAS_STATUS_SUCCESS, "logger mask 31 taken", 0);
  check(cublasLtLoggerSetMask(1000) == CUBLAS_STATUS_SUCCESS, "logger mask 1000 taken", 0);
  check(cublasLtLoggerSetCallback(nullptr) == CUBLAS_STATUS_SUCCESS, "logger callback cleared", 0);
  check(cublasLtLoggerSetFile(nullptr) == CUBLAS_STATUS_SUCCESS, "logger file cleared", 0);
  check(cublasLtLoggerSetLevel(0) == CUBLAS_STATUS_SUCCESS, "logger back off", 0);
}

// torch._int_mm: int8 x int8 into int32 with CUBLAS_COMPUTE_32I and an int32 scale, column-major, no
// transposes (PyTorch swaps the operands to get a row-major product). Exact integer arithmetic, so the
// result must equal the host's; int8 into a float D, or an int8 D, is refused rather than guessed.
static void int8_into_int32() {
  const int m = 48, n = 32, k = 64;
  std::vector<int8_t> a((size_t)m * k), b((size_t)k * n);
  for (size_t i = 0; i < a.size(); ++i) a[i] = (int8_t)(((i * 37 + 11) % 255) - 127);
  for (size_t i = 0; i < b.size(); ++i) b[i] = (int8_t)(((i * 53 + 5) % 255) - 127);
  std::vector<int32_t> ref((size_t)m * n, 0), d((size_t)m * n, -1);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      int64_t acc = 0;
      for (int p = 0; p < k; ++p) acc += (int)a[(size_t)p * m + i] * (int)b[(size_t)j * k + p];
      ref[(size_t)j * m + i] = (int32_t)acc;
    }
  int8_t *da = upload(a), *db = upload(b);
  int32_t* dd = upload(d);
  Layouts L;
  cublasLtMatmulDesc_t desc = nullptr;
  CK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32I, CUDA_R_32I));
  CK(cublasLtMatrixLayoutCreate(&L.a, CUDA_R_8I, m, k, m));
  CK(cublasLtMatrixLayoutCreate(&L.b, CUDA_R_8I, k, n, k));
  CK(cublasLtMatrixLayoutCreate(&L.c, CUDA_R_32I, m, n, m));
  CK(cublasLtMatrixLayoutCreate(&L.d, CUDA_R_32I, m, n, m));
  const int32_t alpha = 1, beta = 0;
  const cublasStatus_t st = cublasLtMatmul(lt, desc, &alpha, da, L.a, db, L.b, &beta, dd, L.c, dd, L.d, nullptr, nullptr, 0, 0);
  check(st == CUBLAS_STATUS_SUCCESS, "int8 x int8 -> int32 matmul accepted", st);
  const std::vector<int32_t> got = download(dd, d.size());
  check(got == ref, "int8 x int8 -> int32 equals the host's exact product", 0);
  // alpha = 2 scales in int32
  const int32_t alpha2 = 2;
  CK(cublasLtMatmul(lt, desc, &alpha2, da, L.a, db, L.b, &beta, dd, L.c, dd, L.d, nullptr, nullptr, 0, 0));
  const std::vector<int32_t> got2 = download(dd, d.size());
  bool twice = true;
  for (size_t i = 0; i < ref.size(); ++i) twice = twice && got2[i] == 2 * ref[i];
  check(twice, "int32 alpha scales the integer product", 0);
  // an int8 operand with a float compute type is not an int8 matmul
  cublasLtMatmulDesc_t fdesc = nullptr;
  CK(cublasLtMatmulDescCreate(&fdesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const float fa = 1.f, fb = 0.f;
  check(cublasLtMatmul(lt, fdesc, &fa, da, L.a, db, L.b, &fb, dd, L.c, dd, L.d, nullptr, nullptr, 0, 0) ==
            CUBLAS_STATUS_NOT_SUPPORTED,
        "int8 operands with CUBLAS_COMPUTE_32F refused", 0);
  cublasLtMatmulDescDestroy(fdesc);
  cublasLtMatmulDescDestroy(desc);
  cudaFree(da); cudaFree(db); cudaFree(dd);
}

int main() {
  if (cublasLtCreate(&lt)) {
    std::printf("FAIL: cublasLtCreate\n");
    return 1;
  }
  half_bias_relu();
  bf16_batched_rowmajor();
  fp8_scaled();
  int8_into_int32();
  pointer_mode_and_refusal();
  logger();
  cublasLtDestroy(lt);
  std::printf(failures ? "FAIL: %d cuBLASLt checks\n" : "PASS: every cuBLASLt check\n", failures);
  return failures ? 1 : 0;
}
