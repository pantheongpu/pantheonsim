// blas_trsv.cu -- finds out which side is right when blas_extra's hash differs (strsv upper, op C): solve op(A) x = b for every fill/op/diag, check
// against a long double host solve. Prints, per configuration, the number of wrong elements. Small-integer data, diagonal +-1: the solution is exact.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdint.h>
#include <vector>
static uint64_t rs = 88172645463325252ull;
static int rnd(int lo, int hi) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return lo + (int)(rs % (uint64_t)(hi - lo + 1)); }
int main(int argc, char** argv) {
  cublasHandle_t h; cublasCreate(&h);
  const int n = 9, ld = 11; const char* ON[] = {"N", "T", "C"};
  int total_bad = 0;
  for (int rep = 0; rep < 20; rep++)
  for (int up = 0; up < 2; up++) for (int t = 0; t < 3; t++) for (int u = 0; u < 2; u++) {
    std::vector<float> A(ld * n); for (int j = 0; j < n; j++) for (int i = 0; i < ld; i++) A[i + j * ld] = (float)rnd(-1, 1);
    for (int j = 0; j < n; j++) A[j + j * ld] = rnd(0, 1) ? 1.f : -1.f;
    for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) if (up ? (i > j) : (i < j)) A[i + j * ld] = 99.f;   // the triangle that must not be read
    if (u) for (int j = 0; j < n; j++) A[j + j * ld] = 7.f;                                                    // diagonal not read for unit
    std::vector<float> b(n); for (auto& v : b) v = (float)rnd(-2, 2);
    // dense op(A): zero outside the referenced triangle, unit diagonal if requested
    std::vector<long double> M(n * n, 0);   // M[i + j*n] = op(A)(i, j)
    for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) { bool ref = up ? (i <= j) : (i >= j); long double v = ref ? A[i + j * ld] : 0; if (i == j && u) v = 1; if (t == 0) M[i + j * n] = v; else M[j + i * n] = v; }
    bool lower = (t == 0) ? !up : up;   // after op, the matrix is lower triangular when (N and fill lower) or (T and fill upper)
    std::vector<long double> x(n);
    if (lower) for (int i = 0; i < n; i++) { long double s = b[i]; for (int j = 0; j < i; j++) s -= M[i + j * n] * x[j]; x[i] = s / M[i + i * n]; }
    else for (int i = n - 1; i >= 0; i--) { long double s = b[i]; for (int j = i + 1; j < n; j++) s -= M[i + j * n] * x[j]; x[i] = s / M[i + i * n]; }
    float *dA, *dx; cudaMalloc(&dA, ld * n * 4); cudaMalloc(&dx, n * 4); cudaMemcpy(dA, A.data(), ld * n * 4, cudaMemcpyHostToDevice); cudaMemcpy(dx, b.data(), n * 4, cudaMemcpyHostToDevice);
    cublasStatus_t st = cublasStrsv(h, up ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER, (cublasOperation_t)t, u ? CUBLAS_DIAG_UNIT : CUBLAS_DIAG_NON_UNIT, n, dA, ld, dx, 1);
    std::vector<float> r(n); cudaMemcpy(r.data(), dx, n * 4, cudaMemcpyDeviceToHost);
    int bad = 0; for (int i = 0; i < n; i++) if ((float)x[i] != r[i]) bad++;
    if (bad || st) { printf("rep %d strsv %s %s %s: status %d, %d of %d wrong\n", rep, up ? "U" : "L", ON[t], u ? "unit" : "nonunit", (int)st, bad, n); total_bad++; }
    cudaFree(dA); cudaFree(dx);
  }
  printf("configurations with a wrong result: %d of %d\n", total_bad, 20 * 12);
  return 0;
}
