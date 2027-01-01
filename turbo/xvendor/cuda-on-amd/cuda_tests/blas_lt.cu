// blas_lt.cu -- a program that links libcublasLt: on the shim it must load, report the version, and fail per call (NOT_SUPPORTED, named once on stderr).
#include <cublasLt.h>
#include <stdio.h>
int main() {
  printf("cublasLtGetVersion: %zu\n", cublasLtGetVersion());
  cublasLtHandle_t lt = NULL;
  cublasStatus_t s = cublasLtCreate(&lt);
  printf("cublasLtCreate: %d (%s)\n", (int)s, cublasLtGetStatusName(s));
  s = cublasLtCreate(&lt);
  printf("cublasLtCreate again: %d\n", (int)s);
  if (s == CUBLAS_STATUS_SUCCESS) cublasLtDestroy(lt);
  return 0;
}
