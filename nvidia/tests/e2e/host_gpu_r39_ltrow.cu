// Round 39 part f (patch 0246, docs/frameworks-r39.md), for run_host_gpu_r39_ltrow_stub.sh: D = op(A) * op(B) with each of A and B in column order and in row order, plain and transposed (16 products),
// padded and not square, every sum exact in float. A and B go to the card through a launch that leaves every float as it was; D goes through another and is read back. The line printed says
// how many products are the ones the program computed itself, and whether D's padding kept its value.
#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

__global__ void ltrow_touch(float* p, int n, int turns) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned u = __float_as_uint(p[i]);
  for (int k = 0; k < turns; ++k) u = (u << 1) | (u >> 31);
  p[i] = __uint_as_float(u);
}
static bool touch(void* p, size_t floats) {
  ltrow_touch<<<static_cast<unsigned>((floats + 255) / 256), 256>>>(static_cast<float*>(p), static_cast<int>(floats), 32);
  return cudaGetLastError() == cudaSuccess;
}

int main() {
  const int m = 24, n = 40, k = 56, pad = 5;
  const size_t room = 128 * 128;
  float *da, *db, *dd, *dby;
  const size_t by = size_t{1} << 18;
  std::vector<float> byv(by, 0.5f);
  if (cudaMalloc(&da, room * 4) || cudaMalloc(&db, room * 4) || cudaMalloc(&dd, room * 4) || cudaMalloc(&dby, by * 4) || cudaMemcpy(dby, byv.data(), by * 4, cudaMemcpyHostToDevice)) return 1;
  // (the driver starts beside the program: a few launches and a wait first, as host_gpu_r28_settle.cu)
  for (int i = 0; i < 8; ++i)
    if (!touch(dby, by) || cudaDeviceSynchronize()) { std::printf("launch failed\n"); return 1; }
  cublasLtHandle_t h;
  if (cublasLtCreate(&h)) return 1;
  int right = 0, padding = 0;
  const float one = 1.0f, zero = 0.0f;
  for (int form = 0; form < 16; ++form) {
    const bool ra = form & 1, rb = form & 2, ta = form & 4, tb = form & 8;
    const int arows = ta ? k : m, acols = ta ? m : k, brows = tb ? n : k, bcols = tb ? k : n;
    const int lda = (ra ? acols : arows) + pad, ldb = (rb ? bcols : brows) + pad, ldd = m + pad;
    const auto av = [&](int r, int c) { return static_cast<float>((r * 7 + c * 3 + form) % 5); };
    const auto bv = [&](int r, int c) { return static_cast<float>((r * 5 + c * 11 + form) % 4); };
    std::vector<float> a(room, 100.0f), b(room, 100.0f), got(room);
    for (int r = 0; r < arows; ++r)
      for (int c = 0; c < acols; ++c) a[ra ? size_t(r) * lda + c : size_t(c) * lda + r] = av(r, c);
    for (int r = 0; r < brows; ++r)
      for (int c = 0; c < bcols; ++c) b[rb ? size_t(r) * ldb + c : size_t(c) * ldb + r] = bv(r, c);
    std::vector<float> d(room, -3.0f);
    if (cudaMemcpy(da, a.data(), room * 4, cudaMemcpyHostToDevice) || cudaMemcpy(db, b.data(), room * 4, cudaMemcpyHostToDevice) || cudaMemcpy(dd, d.data(), room * 4, cudaMemcpyHostToDevice)) return 1;
    if (!touch(da, room) || !touch(db, room) || !touch(dd, room)) { std::printf("launch failed\n"); return 1; }
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t la, lb, ld;
    const cublasOperation_t oa = ta ? CUBLAS_OP_T : CUBLAS_OP_N, ob = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasLtOrder_t row = CUBLASLT_ORDER_ROW;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) || cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &oa, sizeof oa) ||
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &ob, sizeof ob) || cublasLtMatrixLayoutCreate(&la, CUDA_R_32F, arows, acols, ra ? 512 : lda) ||
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_32F, brows, bcols, rb ? 512 : ldb) || cublasLtMatrixLayoutCreate(&ld, CUDA_R_32F, m, n, ldd))
      return 1;
    const int64_t la_ld = lda, lb_ld = ldb;
    if (ra && (cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_ORDER, &row, sizeof row) || cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_LD, &la_ld, sizeof la_ld))) return 1;
    if (rb && (cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_ORDER, &row, sizeof row) || cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_LD, &lb_ld, sizeof lb_ld))) return 1;
    if (const int r = cublasLtMatmul(h, desc, &one, da, la, db, lb, &zero, nullptr, nullptr, dd, ld, nullptr, nullptr, 0, nullptr)) { std::printf("matmul failed: %d (form %d)\n", r, form); return 1; }
    if (!touch(dd, room) || cudaMemcpy(got.data(), dd, room * 4, cudaMemcpyDeviceToHost)) return 1;
    bool same = true, kept = true;
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < m; ++i) {
        float s = 0.0f;
        for (int p = 0; p < k; ++p) s += (ta ? av(p, i) : av(i, p)) * (tb ? bv(j, p) : bv(p, j));
        same = same && got[size_t(j) * ldd + i] == s;
      }
      for (int i = m; i < ldd; ++i) kept = kept && got[size_t(j) * ldd + i] == -3.0f;
    }
    right += same;
    padding += kept;
    cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(ld);
    cublasLtMatmulDescDestroy(desc);
  }
  std::printf("ltrow products_right=%d padding_kept=%d of 16\n", right, padding);
  cublasLtDestroy(h);
  return 0;
}
