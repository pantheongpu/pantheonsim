// blas_xt.cu -- cublasXt on one device: host matrices, Sgemm/Dgemm, integer data, host result hashed.
#include <cublasXt.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <vector>
static uint64_t rs = 141421356237309ull;
static int rnd(int lo, int hi) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return lo + (int)(rs % (uint64_t)(hi - lo + 1)); }
static uint64_t fnv(const void* p, size_t n) { uint64_t h = 1469598103934665603ull; const unsigned char* c = (const unsigned char*)p; for (size_t i = 0; i < n; i++) { h ^= c[i]; h *= 1099511628211ull; } return h; }
template <class T> static std::vector<T> mat(size_t n) { std::vector<T> v(n); for (auto& x : v) x = (T)rnd(-2, 2); return v; }
int main() {
  cublasXtHandle_t h; printf("XtCreate: %s\n", cublasGetStatusName(cublasXtCreate(&h)));
  int dev[1] = {0}; printf("XtDeviceSelect: %s\n", cublasGetStatusName(cublasXtDeviceSelect(h, 1, dev)));
  printf("XtSetBlockDim 256: %s", cublasGetStatusName(cublasXtSetBlockDim(h, 256))); int b = 0; cublasXtGetBlockDim(h, &b); printf(", get %d\n", b);
  for (int ta = 0; ta < 2; ta++) for (int tb = 0; tb < 2; tb++) { size_t m = 37, n = 29, k = 23, lda = 41, ldb = 43, ldc = 40;
    auto A = mat<float>(lda * 40), B = mat<float>(ldb * 40), C = mat<float>(ldc * n); float al = 2, be = -1;
    cublasStatus_t s = cublasXtSgemm(h, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, &al, A.data(), lda, B.data(), ldb, &be, C.data(), ldc);
    printf("XtSgemm %c%c: %s %016llx\n", "NT"[ta], "NT"[tb], cublasGetStatusName(s), (unsigned long long)fnv(C.data(), C.size() * 4));
    auto Ad = mat<double>(lda * 40), Bd = mat<double>(ldb * 40), Cd = mat<double>(ldc * n); double ald = 2, bed = -1;
    s = cublasXtDgemm(h, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, &ald, Ad.data(), lda, Bd.data(), ldb, &bed, Cd.data(), ldc);
    printf("XtDgemm %c%c: %s %016llx\n", "NT"[ta], "NT"[tb], cublasGetStatusName(s), (unsigned long long)fnv(Cd.data(), Cd.size() * 8)); }
  int two[2] = {0, 1}; printf("XtDeviceSelect 2 devices: %s\n", cublasGetStatusName(cublasXtDeviceSelect(h, 2, two)));
  printf("XtDestroy: %s\n", cublasGetStatusName(cublasXtDestroy(h))); return 0;
}
