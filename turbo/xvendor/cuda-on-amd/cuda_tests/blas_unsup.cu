// blas_unsup.cu -- calls cuBLAS functions the shim does not implement; each must return CUBLAS_STATUS_NOT_SUPPORTED (15) and name itself once on
// stderr (twice called: named once). On the A10G the same calls succeed or return an argument error; the point is the shim's behaviour.
#include <cublas_v2.h>
#include <cublasXt.h>
#include <cuda_runtime.h>
#include <stdio.h>
int main() {
  cublasHandle_t h; cublasCreate(&h);
  cuComplex* c; cudaMalloc((void**)&c, 4096); cuComplex one = make_cuComplex(1, 0), zero = make_cuComplex(0, 0);
  for (int i = 0; i < 2; i++)
    printf("Cgemm3m (call %d): %d\n", i, (int)cublasCgemm3m(h, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &one, c, 4, c, 4, &zero, c, 4));
  cublasXtHandle_t xt; printf("XtCreate: %d\n", (int)cublasXtCreate(&xt));
  float f = 0; printf("Stpttr: %d\n", (int)cublasStpttr(h, CUBLAS_FILL_MODE_LOWER, 4, (const float*)c, (float*)c, 4));
  printf("SetEmulationStrategy: %d\n", (int)cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_DEFAULT));
  printf("SetSmCountTarget: %d\n", (int)cublasSetSmCountTarget(h, 8));
  printf("Sdot still works after unsupported calls: ");
  float x[4] = {1, 2, 3, 4}; float* d; cudaMalloc((void**)&d, 16); cudaMemcpy(d, x, 16, cudaMemcpyHostToDevice);
  printf("%d ", (int)cublasSdot(h, 4, d, 1, d, 1, &f)); printf("%g\n", f);
  cublasDestroy(h);
  return 0;
}
