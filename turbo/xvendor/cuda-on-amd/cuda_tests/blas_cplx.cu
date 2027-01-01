// blas_cplx.cu -- complex (C and Z) level 1/2/3 routines not covered elsewhere: hermitian, symmetric, banded, packed, triangular; integer data, output hashed.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %d at line %d\n", (int)e_, __LINE__); exit(2); } } while (0)
static cublasHandle_t H;
static uint64_t rs = 1618033988749894ull;
static int rnd(int lo, int hi) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return lo + (int)(rs % (uint64_t)(hi - lo + 1)); }
static uint64_t fnv(const void* p, size_t n) { uint64_t h = 1469598103934665603ull; const unsigned char* c = (const unsigned char*)p; for (size_t i = 0; i < n; i++) { h ^= c[i]; h *= 1099511628211ull; } return h; }
template <class V> static V* dev(const std::vector<V>& h) { V* d; CK(cudaMalloc(&d, h.size() * sizeof(V) + 16)); CK(cudaMemcpy(d, h.data(), h.size() * sizeof(V), cudaMemcpyHostToDevice)); return d; }
// n complex elements = 2n lanes of R
template <class R> static std::vector<R> cm(size_t n) { std::vector<R> v(2 * n); for (auto& x : v) x = (R)rnd(-2, 2); return v; }
template <class R> static void rep(const char* nm, cublasStatus_t s, const void* d, size_t nelem) {
  std::vector<R> h(2 * nelem); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(h.data(), d, h.size() * sizeof(R), cudaMemcpyDeviceToHost)); for (auto& x : h) if (x == 0) x = 0;
  printf("%-30s %-30s %016llx\n", nm, cublasGetStatusName(s), (unsigned long long)fnv(h.data(), h.size() * sizeof(R)));
}
#define RUN(P, T, R, MK) \
static void run##P() { const int n = 7, ld = 9; char nm[80]; T al = MK(2, 1), be = MK(-1, 1), one = MK(1, 0); R ral = 2, rbe = -1; \
  for (int up = 0; up < 2; up++) { cublasFillMode_t f = up ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER; const char* F = up ? "U" : "L"; \
    auto A = cm<R>(ld * n), x = cm<R>(n), y = cm<R>(n), C = cm<R>(ld * n), Bm = cm<R>(ld * n); T *dA = (T*)dev(A), *dx = (T*)dev(x), *dy = (T*)dev(y), *dC = (T*)dev(C), *dB = (T*)dev(Bm); \
    snprintf(nm, sizeof nm, #P "hemv %s", F); rep<R>(nm, cublas##P##hemv(H, f, n, &al, dA, ld, dx, 1, &be, dy, 1), dy, n); \
    CK(cudaMemcpy(dC, C.data(), C.size() * sizeof(R), cudaMemcpyHostToDevice)); snprintf(nm, sizeof nm, #P "her %s", F); rep<R>(nm, cublas##P##her(H, f, n, &ral, dx, 1, dC, ld), dC, ld * n); \
    CK(cudaMemcpy(dC, C.data(), C.size() * sizeof(R), cudaMemcpyHostToDevice)); snprintf(nm, sizeof nm, #P "her2 %s", F); rep<R>(nm, cublas##P##her2(H, f, n, &al, dx, 1, dy, 1, dC, ld), dC, ld * n); \
    CK(cudaMemcpy(dC, C.data(), C.size() * sizeof(R), cudaMemcpyHostToDevice)); snprintf(nm, sizeof nm, #P "syr %s", F); rep<R>(nm, cublas##P##syr(H, f, n, &al, dx, 1, dC, ld), dC, ld * n); \
    CK(cudaMemcpy(dy, y.data(), y.size() * sizeof(R), cudaMemcpyHostToDevice)); snprintf(nm, sizeof nm, #P "symv %s", F); rep<R>(nm, cublas##P##symv(H, f, n, &al, dA, ld, dx, 1, &be, dy, 1), dy, n); \
    for (int t = 0; t < 2; t++) { cublasOperation_t op = t ? CUBLAS_OP_C : CUBLAS_OP_N; \
      CK(cudaMemcpy(dC, C.data(), C.size() * sizeof(R), cudaMemcpyHostToDevice)); snprintf(nm, sizeof nm, #P "herk %s %s", F, t ? "C" : "N"); rep<R>(nm, cublas##P##herk(H, f, op, n, 5, &ral, dA, ld, &rbe, dC, ld), dC, ld * n); \
      CK(cudaMemcpy(dC, C.data(), C.size() * sizeof(R), cudaMemcpyHostToDevice)); snprintf(nm, sizeof nm, #P "her2k %s %s", F, t ? "C" : "N"); rep<R>(nm, cublas##P##her2k(H, f, op, n, 5, &al, dA, ld, dB, ld, &rbe, dC, ld), dC, ld * n); \
      CK(cudaMemcpy(dC, C.data(), C.size() * sizeof(R), cudaMemcpyHostToDevice)); cublasOperation_t ot = t ? CUBLAS_OP_T : CUBLAS_OP_N; snprintf(nm, sizeof nm, #P "syr2k %s %s", F, t ? "T" : "N"); rep<R>(nm, cublas##P##syr2k(H, f, ot, n, 5, &al, dA, ld, dB, ld, &be, dC, ld), dC, ld * n); } \
    for (int side = 0; side < 2; side++) { CK(cudaMemcpy(dC, C.data(), C.size() * sizeof(R), cudaMemcpyHostToDevice)); snprintf(nm, sizeof nm, #P "hemm %c %s", side ? 'R' : 'L', F); rep<R>(nm, cublas##P##hemm(H, side ? CUBLAS_SIDE_RIGHT : CUBLAS_SIDE_LEFT, f, 5, 5, &al, dA, ld, dB, ld, &be, dC, ld), dC, ld * n); } \
    for (int t = 0; t < 3; t++) { std::vector<R> Tm = cm<R>(ld * n); for (int j = 0; j < n; j++) { Tm[2 * (j + j * ld)] = 1; Tm[2 * (j + j * ld) + 1] = 0; } T* dT = (T*)dev(Tm); cublasOperation_t op = (cublasOperation_t)t; \
      CK(cudaMemcpy(dx, x.data(), x.size() * sizeof(R), cudaMemcpyHostToDevice)); snprintf(nm, sizeof nm, #P "trmv %s %c", F, "NTC"[t]); rep<R>(nm, cublas##P##trmv(H, f, op, CUBLAS_DIAG_NON_UNIT, n, dT, ld, dx, 1), dx, n); \
      CK(cudaMemcpy(dx, x.data(), x.size() * sizeof(R), cudaMemcpyHostToDevice)); snprintf(nm, sizeof nm, #P "trsv %s %c", F, "NTC"[t]); rep<R>(nm, cublas##P##trsv(H, f, op, CUBLAS_DIAG_UNIT, n, dT, ld, dx, 1), dx, n); \
      CK(cudaMemcpy(dx, x.data(), x.size() * sizeof(R), cudaMemcpyHostToDevice)); snprintf(nm, sizeof nm, #P "tbmv %s %c k=2", F, "NTC"[t]); rep<R>(nm, cublas##P##tbmv(H, f, op, CUBLAS_DIAG_NON_UNIT, n, 2, dT, ld, dx, 1), dx, n); \
      CK(cudaMemcpy(dx, x.data(), x.size() * sizeof(R), cudaMemcpyHostToDevice)); snprintf(nm, sizeof nm, #P "tbsv %s %c k=2 unit", F, "NTC"[t]); rep<R>(nm, cublas##P##tbsv(H, f, op, CUBLAS_DIAG_UNIT, n, 2, dT, ld, dx, 1), dx, n); \
      CK(cudaMemcpy(dx, x.data(), x.size() * sizeof(R), cudaMemcpyHostToDevice)); snprintf(nm, sizeof nm, #P "tpmv %s %c", F, "NTC"[t]); rep<R>(nm, cublas##P##tpmv(H, f, op, CUBLAS_DIAG_NON_UNIT, n, dT, dx, 1), dx, n); \
      CK(cudaMemcpy(dx, x.data(), x.size() * sizeof(R), cudaMemcpyHostToDevice)); snprintf(nm, sizeof nm, #P "tpsv %s %c unit", F, "NTC"[t]); rep<R>(nm, cublas##P##tpsv(H, f, op, CUBLAS_DIAG_UNIT, n, dT, dx, 1), dx, n); } \
    CK(cudaMemcpy(dy, y.data(), y.size() * sizeof(R), cudaMemcpyHostToDevice)); snprintf(nm, sizeof nm, #P "hbmv %s k=2", F); rep<R>(nm, cublas##P##hbmv(H, f, n, 2, &al, dA, ld, dx, 1, &be, dy, 1), dy, n); \
    CK(cudaMemcpy(dy, y.data(), y.size() * sizeof(R), cudaMemcpyHostToDevice)); snprintf(nm, sizeof nm, #P "hpmv %s", F); rep<R>(nm, cublas##P##hpmv(H, f, n, &al, dA, dx, 1, &be, dy, 1), dy, n); \
    CK(cudaMemcpy(dC, C.data(), C.size() * sizeof(R), cudaMemcpyHostToDevice)); snprintf(nm, sizeof nm, #P "gerc"); rep<R>(nm, cublas##P##gerc(H, n, n, &al, dx, 1, dy, 1, dC, ld), dC, ld * n); \
    (void)one; } }
RUN(C, cuComplex, float, make_cuComplex)
RUN(Z, cuDoubleComplex, double, make_cuDoubleComplex)
int main() { cublasCreate(&H); runC(); runZ(); cublasDestroy(H); printf("done\n"); return 0; }
