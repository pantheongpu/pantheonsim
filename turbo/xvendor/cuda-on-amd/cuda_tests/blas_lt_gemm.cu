// blas_lt_gemm.cu -- plain cublasLt GEMMs (fp32, fp64, f16, row-major, bias epilogue, device pointer mode, C != D) on integer data, output hashed; A10G vs shim.
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %d at line %d\n", (int)e_, __LINE__); exit(2); } } while (0)
static uint64_t rs = 31415926535897932ull;
static int rnd(int lo, int hi) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return lo + (int)(rs % (uint64_t)(hi - lo + 1)); }
static uint64_t fnv(const void* p, size_t n) { uint64_t h = 1469598103934665603ull; const unsigned char* c = (const unsigned char*)p; for (size_t i = 0; i < n; i++) { h ^= c[i]; h *= 1099511628211ull; } return h; }
static const char* S(cublasStatus_t s) { return cublasGetStatusName(s); }
template <class T> static T* dev(const std::vector<T>& h) { T* d; CK(cudaMalloc(&d, h.size() * sizeof(T) + 16)); CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
static void rep(const char* name, cublasStatus_t s, const void* d, size_t bytes, int lane) {
  CK(cudaDeviceSynchronize()); std::vector<unsigned char> h(bytes); CK(cudaMemcpy(h.data(), d, bytes, cudaMemcpyDeviceToHost));
  for (size_t i = 0; lane && i + lane <= bytes; i += lane) { bool neg0 = h[i + lane - 1] == 0x80; for (int k = 0; k + 1 < lane; k++) neg0 = neg0 && h[i + k] == 0; if (neg0) h[i + lane - 1] = 0; }
  printf("%-52s %-30s %016llx\n", name, S(s), (unsigned long long)fnv(h.data(), bytes));
}
struct Cfg { const char* name; int type; int ta, tb, order; bool cneqd, bias, devptr; double alpha, beta; int m, n, k; int pad; };
static cublasLtHandle_t lt;
template <class T> static T cv(double v);
template <> float cv<float>(double v) { return (float)v; }
template <> double cv<double>(double v) { return v; }
template <> __half cv<__half>(double v) { return __float2half((float)v); }
template <class T> static void run(const Cfg& c, cudaDataType dtype, cublasComputeType_t comp, cudaDataType scale) {
  int m = c.m, n = c.n, k = c.k; bool row = c.order == 1;
  int arows = c.ta ? k : m, acols = c.ta ? m : k, brows = c.tb ? n : k, bcols = c.tb ? k : n;   // logical stored dims (rows x cols) of A and B
  auto fill = [&](int sz) { std::vector<T> v(sz); for (auto& x : v) x = cv<T>(rnd(-2, 2)); return v; };
  int lda = (row ? acols : arows) + c.pad, ldb = (row ? bcols : brows) + c.pad, ldd = (row ? n : m) + c.pad;
  std::vector<T> A = fill(lda * (row ? arows : acols)), B = fill(ldb * (row ? brows : bcols)), C = fill(ldd * (row ? m : n)), bias = fill(m);
  T *dA = dev(A), *dB = dev(B), *dC = dev(C), *dD = c.cneqd ? dev(fill(ldd * (row ? m : n))) : dC, *dbias = dev(bias);
  cublasLtMatmulDesc_t desc; cublasLtMatmulDescCreate(&desc, comp, scale);
  cublasOperation_t ta = c.ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb = c.tb ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta); cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb);
  if (c.bias) { cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS; cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof ep); cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &dbias, sizeof dbias); }
  if (c.devptr) { int pm = CUBLASLT_POINTER_MODE_DEVICE; cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof pm); }
  cublasLtMatrixLayout_t la, lb, lc, ld; cublasLtOrder_t ord = row ? CUBLASLT_ORDER_ROW : CUBLASLT_ORDER_COL;
  cublasLtMatrixLayoutCreate(&la, dtype, arows, acols, lda); cublasLtMatrixLayoutCreate(&lb, dtype, brows, bcols, ldb); cublasLtMatrixLayoutCreate(&lc, dtype, row ? m : m, row ? n : n, ldd); cublasLtMatrixLayoutCreate(&ld, dtype, m, n, ldd);
  for (auto l : {la, lb, lc, ld}) cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &ord, sizeof ord);
  cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref); size_t wsmax = 0; cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsmax, sizeof wsmax);
  cublasLtMatmulHeuristicResult_t heur; int found = 0;
  cublasStatus_t sh = cublasLtMatmulAlgoGetHeuristic(lt, desc, la, lb, lc, ld, pref, 1, &heur, &found);
  T al = cv<T>(c.alpha), be = cv<T>(c.beta); T *dal, *dbe; CK(cudaMalloc(&dal, 16)); CK(cudaMalloc(&dbe, 16)); CK(cudaMemcpy(dal, &al, sizeof al, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dbe, &be, sizeof be, cudaMemcpyHostToDevice));
  float alf = (float)c.alpha, bef = (float)c.beta; double ald = c.alpha, bed = c.beta; const void *pal, *pbe;   // scale type float for f16 data with compute 32F
  if (sizeof(T) == 2) { pal = c.devptr ? (void*)dal : (void*)&alf; pbe = c.devptr ? (void*)dbe : (void*)&bef; } else { pal = c.devptr ? (void*)dal : (void*)&al; pbe = c.devptr ? (void*)dbe : (void*)&be; } (void)ald; (void)bed;
  if (sizeof(T) == 2 && c.devptr) { float *fa, *fb; CK(cudaMalloc(&fa, 16)); CK(cudaMalloc(&fb, 16)); CK(cudaMemcpy(fa, &alf, 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(fb, &bef, 4, cudaMemcpyHostToDevice)); pal = fa; pbe = fb; }
  cublasStatus_t s = cublasLtMatmul(lt, desc, pal, dA, la, dB, lb, pbe, dC, lc, dD, ld, found ? &heur.algo : NULL, NULL, 0, 0);
  char nm[160]; snprintf(nm, sizeof nm, "%s (heuristic %s found=%d state=%s)", c.name, S(sh), found, found ? S(heur.state) : "-");
  size_t bytes = (size_t)ldd * (row ? m : n) * sizeof(T);
  rep(nm, s, dD, bytes, sizeof(T) == 2 ? 2 : (int)sizeof(T));
}
int main() {
  cublasLtCreate(&lt);
  { cublasLtMatmulHeuristicResult_t r; printf("sizeof heuristic result %zu, workspaceSize at %zu, state at %zu, wavesCount at %zu, algo size %zu\n", sizeof r, offsetof(cublasLtMatmulHeuristicResult_t, workspaceSize), offsetof(cublasLtMatmulHeuristicResult_t, state), offsetof(cublasLtMatmulHeuristicResult_t, wavesCount), sizeof r.algo); }
  Cfg f32[] = {{"fp32 NN col", 0, 0, 0, 0, false, false, false, 1, 0, 8, 6, 5, 0}, {"fp32 NN col ld pad, C!=D alpha 2 beta -1", 0, 0, 0, 0, true, false, false, 2, -1, 9, 7, 5, 3},
    {"fp32 TN col C=D beta 1", 0, 1, 0, 0, false, false, false, 1, 1, 8, 8, 8, 0}, {"fp32 NT col beta 0 C!=D", 0, 0, 1, 0, true, false, false, 3, 0, 6, 5, 4, 2},
    {"fp32 TT col", 0, 1, 1, 0, false, false, false, 1, 0, 7, 5, 6, 0}, {"fp32 NN row-major", 0, 0, 0, 1, false, false, false, 1, 0, 8, 6, 5, 0},
    {"fp32 TN row-major ld pad C!=D", 0, 1, 0, 1, true, false, false, 2, -1, 9, 7, 5, 3}, {"fp32 NN col bias", 0, 0, 0, 0, false, true, false, 1, 0, 8, 6, 5, 0},
    {"fp32 NN row-major bias", 0, 0, 0, 1, false, true, false, 1, 0, 8, 6, 5, 0}, {"fp32 NN col device-pointer alpha/beta", 0, 0, 0, 0, true, false, true, 2, -1, 8, 6, 5, 0}};
  for (auto& c : f32) run<float>(c, CUDA_R_32F, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  Cfg f64[] = {{"fp64 NN col", 1, 0, 0, 0, false, false, false, 1, 0, 8, 6, 5, 0}, {"fp64 TN col C!=D alpha 2 beta -1", 1, 1, 0, 0, true, false, false, 2, -1, 9, 7, 5, 3}, {"fp64 NN row-major bias", 1, 0, 0, 1, false, true, false, 1, 0, 8, 6, 5, 0}};
  for (auto& c : f64) run<double>(c, CUDA_R_64F, CUBLAS_COMPUTE_64F, CUDA_R_64F);
  Cfg f16[] = {{"f16 NN col compute 32F", 2, 0, 0, 0, false, false, false, 1, 0, 16, 16, 16, 0}, {"f16 TN col C!=D compute 32F", 2, 1, 0, 0, true, false, false, 2, -1, 16, 16, 16, 0}};
  for (auto& c : f16) run<__half>(c, CUDA_R_16F, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  // calls the shim does not take
  { cublasLtMatmulDesc_t d; cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F); cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_RELU; printf("epilogue RELU set: %s\n", S(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof ep)));
    cublasLtMatrixLayout_t l; cublasLtMatrixLayoutCreate(&l, CUDA_R_32F, 4, 4, 4); int b = 2; printf("batch count 2 set: %s\n", S(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &b, sizeof b))); }
  cublasLtDestroy(lt); printf("done\n"); return 0;
}
