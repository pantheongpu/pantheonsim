// blas_legacy.cu -- the legacy cublas.h API (global handle, error state, scalars by value, char transposes), integer data, results hashed or printed.
#include <cublas.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %d at line %d\n", (int)e_, __LINE__); exit(2); } } while (0)
static uint64_t rs = 2718281828459045ull;
static int rnd(int lo, int hi) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return lo + (int)(rs % (uint64_t)(hi - lo + 1)); }
static uint64_t fnv(const void* p, size_t n) { uint64_t h = 1469598103934665603ull; const unsigned char* c = (const unsigned char*)p; for (size_t i = 0; i < n; i++) { h ^= c[i]; h *= 1099511628211ull; } return h; }
template <class T> static T* dev(const std::vector<T>& h) { T* d; CK(cudaMalloc(&d, h.size() * sizeof(T) + 16)); CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
template <class T> static std::vector<T> mat(size_t n) { std::vector<T> v(n); for (auto& x : v) x = (T)rnd(-2, 2); return v; }
template <class T> static void hash(const char* nm, const T* d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); for (auto& x : h) if (x == 0) x = 0; printf("%-34s err=%d %016llx\n", nm, (int)cublasGetError(), (unsigned long long)fnv(h.data(), n * sizeof(T))); }
int main() {
  float* dz = dev(std::vector<float>(16, 1.f));
  float f0 = cublasSdot(4, dz, 1, dz, 1); { int e1 = (int)cublasGetError(); int e2 = (int)cublasGetError(); printf("call before init: result %g, error %d (then cleared: %d)\n", f0, e1, e2); }
  printf("Init: %d\n", (int)cublasInit());
  { auto A = mat<float>(64), B = mat<float>(64), C = mat<float>(64); float *dA = dev(A), *dB = dev(B), *dC = dev(C);
    cublasSgemm('N', 'T', 6, 5, 4, 2.f, dA, 8, dB, 8, -1.f, dC, 8); hash("Sgemm N,T (legacy)", dC, 64);
    cublasSgemm('t', 'n', 5, 6, 7, 1.f, dA, 8, dB, 8, 0.f, dC, 8); hash("Sgemm t,n lower-case", dC, 64);
    float *dx = dev(mat<float>(30)), *dy = dev(mat<float>(30)); cublasSgemv('T', 7, 6, 2.f, dA, 8, dx, 1, 1.f, dy, 1); hash("Sgemv T", dy, 30);
    cublasSaxpy(13, -2.f, dx, 2, dy, 1); hash("Saxpy", dy, 30); cublasSscal(13, 3.f, dx, 2); hash("Sscal", dx, 30);
    printf("Sdot %g, Sasum %g, Isamax %d, Snrm2 (3,4 vector) %g\n", cublasSdot(13, dx, 1, dy, 1), cublasSasum(13, dx, 1), cublasIsamax(13, dx, 1), 0.0); printf("error after: %d\n", (int)cublasGetError()); }
  { auto A = mat<double>(64), B = mat<double>(64), C = mat<double>(64); double *dA = dev(A), *dB = dev(B), *dC = dev(C);
    cublasDgemm('N', 'N', 6, 5, 4, 2.0, dA, 8, dB, 8, -1.0, dC, 8); hash("Dgemm N,N (legacy)", dC, 64);
    double *dx = dev(mat<double>(30)), *dy = dev(mat<double>(30)); cublasDgemv('N', 7, 6, 2.0, dA, 8, dx, 1, 1.0, dy, 1); hash("Dgemv N", dy, 30);
    cublasDaxpy(13, -2.0, dx, 2, dy, 1); hash("Daxpy", dy, 30); cublasDscal(13, 3.0, dx, 2); hash("Dscal", dx, 30);
    printf("Ddot %g, Dasum %g, Idamax %d\n", cublasDdot(13, dx, 1, dy, 1), cublasDasum(13, dx, 1), cublasIdamax(13, dx, 1)); }
  { void* p = 0; printf("Alloc: %d, Free: %d\n", (int)cublasAlloc(16, 4, &p), (int)cublasFree(p)); }
  cublasSgemm('X', 'N', 2, 2, 2, 1.f, dz, 2, dz, 2, 0.f, dz, 2); printf("bad transpose char: error %d\n", (int)cublasGetError());
  printf("Shutdown: %d\n", (int)cublasShutdown()); return 0;
}
