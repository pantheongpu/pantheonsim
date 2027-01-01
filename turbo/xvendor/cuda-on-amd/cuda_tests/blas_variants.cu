// blas_variants.cu -- the S/D/C/Z twins and the _64 (int64) names of the common routines, small-integer data, output hashed per call (like blas_extra).
// A10G and RX 6800 lines must be identical.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %d at line %d\n", (int)e_, __LINE__); exit(2); } } while (0)
static cublasHandle_t H;
static uint64_t rs = 1234567890123ull;
static int rnd(int lo, int hi) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return lo + (int)(rs % (uint64_t)(hi - lo + 1)); }
static uint64_t fnv(const void* p, size_t n) { uint64_t h = 1469598103934665603ull; const unsigned char* c = (const unsigned char*)p; for (size_t i = 0; i < n; i++) { h ^= c[i]; h *= 1099511628211ull; } return h; }
template <class T> static T* dev(const std::vector<T>& h) { T* d; CK(cudaMalloc(&d, h.size() * sizeof(T) + 16)); CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
template <class T> static void rep(const char* name, cublasStatus_t s, const T* d, size_t n) {
  CK(cudaDeviceSynchronize()); std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  { std::vector<unsigned char> hb((unsigned char*)h.data(), (unsigned char*)h.data() + n * sizeof(T)); char c0 = name[0]; int lane = (c0 == 's' || c0 == 'c') ? 4 : (c0 == 'd' || c0 == 'z') ? 8 : 0;
    for (size_t i = 0; lane && i + lane <= hb.size(); i += lane) { bool neg0 = hb[i + lane - 1] == 0x80; for (int k = 0; k + 1 < lane; k++) neg0 = neg0 && hb[i + k] == 0; if (neg0) hb[i + lane - 1] = 0; } memcpy(h.data(), hb.data(), hb.size()); }   // -0.0 == +0.0 for the hash
  printf("%-34s %-30s %016llx\n", name, cublasGetStatusName(s), (unsigned long long)fnv(h.data(), n * sizeof(T)));
}
template <class T> struct B;
static cuComplex mkc(int a, int b) { return make_cuComplex((float)a, (float)b); }
static cuDoubleComplex mkz(int a, int b) { return make_cuDoubleComplex(a, b); }
template <class T> static T gen();
template <> float gen<float>() { return (float)rnd(-2, 2); }
template <> double gen<double>() { return (double)rnd(-2, 2); }
template <> cuComplex gen<cuComplex>() { int a = rnd(-2, 2); return mkc(a, rnd(-2, 2)); }
template <> cuDoubleComplex gen<cuDoubleComplex>() { int a = rnd(-2, 2); return mkz(a, rnd(-2, 2)); }
template <class T> static T sc(int a, int b);
template <> float sc<float>(int a, int) { return (float)a; }
template <> double sc<double>(int a, int) { return (double)a; }
template <> cuComplex sc<cuComplex>(int a, int b) { return mkc(a, b); }
template <> cuDoubleComplex sc<cuDoubleComplex>(int a, int b) { return mkz(a, b); }
template <class T> static std::vector<T> mat(size_t n) { std::vector<T> v(n); for (auto& x : v) x = gen<T>(); return v; }

#define DEFB(T, R, P, DOT, ASUM, IAMAX, GER, SYR, SYMM) \
template <> struct B<T> { typedef R RT; static const char* nm() { return #P; } \
  static cublasStatus_t gemm(cublasOperation_t a, cublasOperation_t b, int m, int n, int k, const T* al, const T* A, int lda, const T* Bm, int ldb, const T* be, T* C, int ldc) { return cublas##P##gemm(H, a, b, m, n, k, al, A, lda, Bm, ldb, be, C, ldc); } \
  static cublasStatus_t gemv(cublasOperation_t a, int m, int n, const T* al, const T* A, int lda, const T* x, int ix, const T* be, T* y, int iy) { return cublas##P##gemv(H, a, m, n, al, A, lda, x, ix, be, y, iy); } \
  static cublasStatus_t dot(int n, const T* x, int ix, const T* y, int iy, T* r) { return cublas##DOT(H, n, x, ix, y, iy, r); } \
  static cublasStatus_t axpy(int n, const T* a, const T* x, int ix, T* y, int iy) { return cublas##P##axpy(H, n, a, x, ix, y, iy); } \
  static cublasStatus_t scal(int n, const T* a, T* x, int ix) { return cublas##P##scal(H, n, a, x, ix); } \
  static cublasStatus_t copy(int n, const T* x, int ix, T* y, int iy) { return cublas##P##copy(H, n, x, ix, y, iy); } \
  static cublasStatus_t swap(int n, T* x, int ix, T* y, int iy) { return cublas##P##swap(H, n, x, ix, y, iy); } \
  static cublasStatus_t asum(int n, const T* x, int ix, R* r) { return cublas##ASUM(H, n, x, ix, r); } \
  static cublasStatus_t iamax(int n, const T* x, int ix, int* r) { return cublas##IAMAX(H, n, x, ix, r); } \
  static cublasStatus_t ger(int m, int n, const T* al, const T* x, int ix, const T* y, int iy, T* A, int lda) { return cublas##GER(H, m, n, al, x, ix, y, iy, A, lda); } \
  static cublasStatus_t syrk(cublasFillMode_t f, cublasOperation_t t, int n, int k, const T* al, const T* A, int lda, const T* be, T* C, int ldc) { return cublas##P##syrk(H, f, t, n, k, al, A, lda, be, C, ldc); } \
  static cublasStatus_t symm(cublasSideMode_t s, cublasFillMode_t f, int m, int n, const T* al, const T* A, int lda, const T* Bm, int ldb, const T* be, T* C, int ldc) { return cublas##P##symm(H, s, f, m, n, al, A, lda, Bm, ldb, be, C, ldc); } \
  static cublasStatus_t trsm(cublasSideMode_t s, cublasFillMode_t f, cublasOperation_t t, cublasDiagType_t d, int m, int n, const T* al, const T* A, int lda, T* Bm, int ldb) { return cublas##P##trsm(H, s, f, t, d, m, n, al, A, lda, Bm, ldb); } \
  static cublasStatus_t trmm(cublasSideMode_t s, cublasFillMode_t f, cublasOperation_t t, cublasDiagType_t d, int m, int n, const T* al, const T* A, int lda, const T* Bm, int ldb, T* C, int ldc) { return cublas##P##trmm(H, s, f, t, d, m, n, al, A, lda, Bm, ldb, C, ldc); } \
  static cublasStatus_t geam(cublasOperation_t a, cublasOperation_t b, int m, int n, const T* al, const T* A, int lda, const T* be, const T* Bm, int ldb, T* C, int ldc) { return cublas##P##geam(H, a, b, m, n, al, A, lda, be, Bm, ldb, C, ldc); } \
  static cublasStatus_t gemmStrided(cublasOperation_t a, cublasOperation_t b, int m, int n, int k, const T* al, const T* A, int lda, long long sa, const T* Bm, int ldb, long long sb, const T* be, T* C, int ldc, long long sc_, int bc) { return cublas##P##gemmStridedBatched(H, a, b, m, n, k, al, A, lda, sa, Bm, ldb, sb, be, C, ldc, sc_, bc); } \
};
DEFB(float, float, S, Sdot, Sasum, Isamax, Sger, Ssyrk, Ssymm)
DEFB(double, double, D, Ddot, Dasum, Idamax, Dger, Dsyrk, Dsymm)
DEFB(cuComplex, float, C, Cdotu, Scasum, Icamax, Cgeru, Csyrk, Csymm)
DEFB(cuDoubleComplex, double, Z, Zdotu, Dzasum, Izamax, Zgeru, Zsyrk, Zsymm)

template <class T> static void run() {
  typedef typename B<T>::RT R; char nm[100]; const char* P = B<T>::nm(); const int ld = 12; const char* ON[] = {"N", "T", "C"}; const char* FN[] = {"L", "U"};
  T al = sc<T>(2, 1), be = sc<T>(-1, 1), one = sc<T>(1, 0);
  for (int ta = 0; ta < 3; ta++) for (int tb = 0; tb < 3; tb++) {
    int m = 7, n = 6, k = 5; auto A = mat<T>(ld * 9), Bm = mat<T>(ld * 9), C = mat<T>(ld * 9); T *dA = dev(A), *dB = dev(Bm), *dC = dev(C);
    snprintf(nm, sizeof nm, "%cgemm %s %s", P[0], ON[ta], ON[tb]); rep(nm, B<T>::gemm((cublasOperation_t)ta, (cublasOperation_t)tb, m, n, k, &al, dA, ld, dB, ld, &be, dC, ld), dC, ld * 9);
    CK(cudaMemcpy(dC, C.data(), ld * 9 * sizeof(T), cudaMemcpyHostToDevice));
    snprintf(nm, sizeof nm, "%cgeam %s %s", P[0], ON[ta], ON[tb]); rep(nm, B<T>::geam((cublasOperation_t)ta, (cublasOperation_t)tb, m, n, &al, dA, ld, &be, dB, ld, dC, ld), dC, ld * 9);
  }
  for (int t = 0; t < 3; t++) { int m = 9, n = 8; auto A = mat<T>(ld * 9), x = mat<T>(30), y = mat<T>(30); T *dA = dev(A), *dx = dev(x), *dy = dev(y);
    snprintf(nm, sizeof nm, "%cgemv %s inc 2,3", P[0], ON[t]); rep(nm, B<T>::gemv((cublasOperation_t)t, m, n, &al, dA, ld, dx, 2, &be, dy, 3), dy, 30); }
  { int n = 17; auto x = mat<T>(60), y = mat<T>(60); T *dx = dev(x), *dy = dev(y); T r = sc<T>(0, 0); T* dr; CK(cudaMalloc(&dr, 32));
    cublasStatus_t s = B<T>::dot(n, dx, 2, dy, 3, &r); snprintf(nm, sizeof nm, "%cdot(u) n=17 inc 2,3", P[0]); printf("%-34s %-30s %016llx\n", nm, cublasGetStatusName(s), (unsigned long long)fnv(&r, sizeof r));
    snprintf(nm, sizeof nm, "%caxpy", P[0]); rep(nm, B<T>::axpy(n, &al, dx, 2, dy, 3), dy, 60);
    snprintf(nm, sizeof nm, "%cscal", P[0]); rep(nm, B<T>::scal(n, &al, dx, 2), dx, 60);
    snprintf(nm, sizeof nm, "%ccopy", P[0]); rep(nm, B<T>::copy(n, dx, 2, dy, 1), dy, 60);
    snprintf(nm, sizeof nm, "%cswap", P[0]); rep(nm, B<T>::swap(n, dx, 1, dy, 2), dy, 60);
    R ar = 0; s = B<T>::asum(n, dx, 1, &ar); snprintf(nm, sizeof nm, "%casum", P[0]); printf("%-34s %-30s %016llx\n", nm, cublasGetStatusName(s), (unsigned long long)fnv(&ar, sizeof ar));
    int ix = 0; s = B<T>::iamax(n, dx, 1, &ix); snprintf(nm, sizeof nm, "i%camax", tolower(P[0])); printf("%-34s %-30s %d\n", nm, cublasGetStatusName(s), ix);
    auto A = mat<T>(ld * 9); T* dA = dev(A); snprintf(nm, sizeof nm, "%cger(u)", P[0]); rep(nm, B<T>::ger(8, 7, &al, dx, 1, dy, 1, dA, ld), dA, ld * 9); }
  for (int up = 0; up < 2; up++) for (int t = 0; t < 2; t++) { auto A = mat<T>(ld * 9), C = mat<T>(ld * 9); T *dA = dev(A), *dC = dev(C);
    snprintf(nm, sizeof nm, "%csyrk %s %s", P[0], FN[up], ON[t]); rep(nm, B<T>::syrk(up ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER, (cublasOperation_t)t, 8, 6, &al, dA, ld, &be, dC, ld), dC, ld * 9); }
  for (int side = 0; side < 2; side++) for (int up = 0; up < 2; up++) { int m = 6, n = 5, k = side ? n : m; auto A = mat<T>(ld * 9), Bm = mat<T>(ld * 9), C = mat<T>(ld * 9); T *dA = dev(A), *dB = dev(Bm), *dC = dev(C);
    cublasFillMode_t fm = up ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER; cublasSideMode_t sm = side ? CUBLAS_SIDE_RIGHT : CUBLAS_SIDE_LEFT; (void)k;
    snprintf(nm, sizeof nm, "%csymm %c %s", P[0], side ? 'R' : 'L', FN[up]); rep(nm, B<T>::symm(sm, fm, m, n, &al, dA, ld, dB, ld, &be, dC, ld), dC, ld * 9);
    for (int t = 0; t < 3; t++) { std::vector<T> Tm(ld * 9); for (int j = 0; j < 9; j++) for (int i = 0; i < ld; i++) { Tm[i + j * ld] = gen<T>(); } for (int j = 0; j < 9; j++) Tm[j + j * ld] = sc<T>(1, 0);   // unit-modulus real diagonal: exact solves
      T* dT = dev(Tm); std::vector<T> Bx = mat<T>(ld * 9); T *dBx = dev(Bx), *dO = dev(Bx);
      snprintf(nm, sizeof nm, "%ctrmm %c %s %s", P[0], side ? 'R' : 'L', FN[up], ON[t]); rep(nm, B<T>::trmm(sm, fm, (cublasOperation_t)t, CUBLAS_DIAG_NON_UNIT, m, n, &al, dT, ld, dBx, ld, dO, ld), dO, ld * 9);
      snprintf(nm, sizeof nm, "%ctrsm %c %s %s unit", P[0], side ? 'R' : 'L', FN[up], ON[t]); rep(nm, B<T>::trsm(sm, fm, (cublasOperation_t)t, CUBLAS_DIAG_UNIT, m, n, &one, dT, ld, dBx, ld), dBx, ld * 9); }
  }
  { int m = 5, n = 4, k = 3, bc = 4; long long sa = 20, sb = 16, sc_ = 24; auto A = mat<T>(sa * bc), Bm = mat<T>(sb * bc), C = mat<T>(sc_ * bc); T *dA = dev(A), *dB = dev(Bm), *dC = dev(C);
    snprintf(nm, sizeof nm, "%cgemmStridedBatched N N", P[0]); rep(nm, B<T>::gemmStrided(CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &al, dA, m, sa, dB, k, sb, &be, dC, m, sc_, bc), dC, sc_ * bc); }
}

// the _64 names (S and D): same data as the 32-bit calls, results must be identical to them
template <class T> struct B64;
#define DEF64(T, P) template <> struct B64<T> { \
  static cublasStatus_t gemm(int ta, int tb, int64_t m, int64_t n, int64_t k, const T* al, const T* A, int64_t lda, const T* Bm, int64_t ldb, const T* be, T* C, int64_t ldc) { return cublas##P##gemm_64(H, (cublasOperation_t)ta, (cublasOperation_t)tb, m, n, k, al, A, lda, Bm, ldb, be, C, ldc); } \
  static cublasStatus_t gemv(int t, int64_t m, int64_t n, const T* al, const T* A, int64_t lda, const T* x, int64_t ix, const T* be, T* y, int64_t iy) { return cublas##P##gemv_64(H, (cublasOperation_t)t, m, n, al, A, lda, x, ix, be, y, iy); } \
  static cublasStatus_t dot(int64_t n, const T* x, int64_t ix, const T* y, int64_t iy, T* r) { return cublas##P##dot_64(H, n, x, ix, y, iy, r); } \
  static cublasStatus_t axpy(int64_t n, const T* a, const T* x, int64_t ix, T* y, int64_t iy) { return cublas##P##axpy_64(H, n, a, x, ix, y, iy); } \
  static cublasStatus_t scal(int64_t n, const T* a, T* x, int64_t ix) { return cublas##P##scal_64(H, n, a, x, ix); } \
  static cublasStatus_t asum(int64_t n, const T* x, int64_t ix, T* r) { return cublas##P##asum_64(H, n, x, ix, r); } \
  static cublasStatus_t nrm2(int64_t n, const T* x, int64_t ix, T* r) { return cublas##P##nrm2_64(H, n, x, ix, r); } \
  static cublasStatus_t syrk(int up, int t, int64_t n, int64_t k, const T* al, const T* A, int64_t lda, const T* be, T* C, int64_t ldc) { return cublas##P##syrk_64(H, up ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER, (cublasOperation_t)t, n, k, al, A, lda, be, C, ldc); } \
  static cublasStatus_t trsm(int side, int up, int t, int64_t m, int64_t n, const T* al, const T* A, int64_t lda, T* Bm, int64_t ldb) { return cublas##P##trsm_64(H, side ? CUBLAS_SIDE_RIGHT : CUBLAS_SIDE_LEFT, up ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER, (cublasOperation_t)t, CUBLAS_DIAG_UNIT, m, n, al, A, lda, Bm, ldb); } \
  static cublasStatus_t gemmStrided(int64_t m, int64_t n, int64_t k, const T* al, const T* A, int64_t lda, long long sa, const T* Bm, int64_t ldb, long long sb, const T* be, T* C, int64_t ldc, long long sc_, int64_t bc) { return cublas##P##gemmStridedBatched_64(H, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, al, A, lda, sa, Bm, ldb, sb, be, C, ldc, sc_, bc); } };
DEF64(float, S)
DEF64(double, D)
template <class T> static void run64() {
  char nm[100]; char p = sizeof(T) == 4 ? 'S' : 'D'; const int ld = 12; T al = (T)2, be = (T)-1;
  for (int ta = 0; ta < 2; ta++) for (int tb = 0; tb < 2; tb++) { auto A = mat<T>(ld * 9), Bm = mat<T>(ld * 9), C = mat<T>(ld * 9); T *dA = dev(A), *dB = dev(Bm), *dC = dev(C), *dC2 = dev(C);
    cublasStatus_t s64 = B64<T>::gemm(ta, tb, 7, 6, 5, &al, dA, ld, dB, ld, &be, dC, ld); cublasStatus_t s32 = B<T>::gemm((cublasOperation_t)ta, (cublasOperation_t)tb, 7, 6, 5, &al, dA, ld, dB, ld, &be, dC2, ld);
    std::vector<T> r1(ld * 9), r2(ld * 9); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(r1.data(), dC, ld * 9 * sizeof(T), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(r2.data(), dC2, ld * 9 * sizeof(T), cudaMemcpyDeviceToHost));
    snprintf(nm, sizeof nm, "%cgemm_64 %s %s", p, ta ? "T" : "N", tb ? "T" : "N"); printf("%-34s %-30s %016llx same-as-32bit=%d (32-bit status %s)\n", nm, cublasGetStatusName(s64), (unsigned long long)fnv(r1.data(), r1.size() * sizeof(T)), memcmp(r1.data(), r2.data(), r1.size() * sizeof(T)) == 0, cublasGetStatusName(s32)); }
  { auto A = mat<T>(ld * 9), x = mat<T>(40), y = mat<T>(40); T *dA = dev(A), *dx = dev(x), *dy = dev(y);
    snprintf(nm, sizeof nm, "%cgemv_64 N", p); rep(nm, B64<T>::gemv(0, 9, 8, &al, dA, ld, dx, 2, &be, dy, 3), dy, 40);
    T r = 0; cublasStatus_t s = B64<T>::dot(17, dx, 2, dy, 1, &r); snprintf(nm, sizeof nm, "%cdot_64", p); printf("%-34s %-30s %016llx\n", nm, cublasGetStatusName(s), (unsigned long long)fnv(&r, sizeof r));
    s = B64<T>::asum(17, dx, 1, &r); snprintf(nm, sizeof nm, "%casum_64", p); printf("%-34s %-30s %016llx\n", nm, cublasGetStatusName(s), (unsigned long long)fnv(&r, sizeof r));
    s = B64<T>::nrm2(4, dx, 1, &r); snprintf(nm, sizeof nm, "%cnrm2_64 (status only)", p); printf("%-34s %-30s\n", nm, cublasGetStatusName(s));
    snprintf(nm, sizeof nm, "%caxpy_64", p); rep(nm, B64<T>::axpy(17, &al, dx, 2, dy, 1), dy, 40);
    snprintf(nm, sizeof nm, "%cscal_64", p); rep(nm, B64<T>::scal(17, &al, dx, 2), dx, 40);
    auto C = mat<T>(ld * 9); T* dC = dev(C); snprintf(nm, sizeof nm, "%csyrk_64 U N", p); rep(nm, B64<T>::syrk(1, 0, 8, 6, &al, dA, ld, &be, dC, ld), dC, ld * 9);
    T one = 1; std::vector<T> Tm(ld * 9); for (int j = 0; j < 9; j++) for (int i = 0; i < ld; i++) Tm[i + j * ld] = (T)rnd(-1, 1); T* dT = dev(Tm); auto Bx = mat<T>(ld * 9); T* dBx = dev(Bx);
    snprintf(nm, sizeof nm, "%ctrsm_64 L U N unit", p); rep(nm, B64<T>::trsm(0, 1, 0, 6, 5, &one, dT, ld, dBx, ld), dBx, ld * 9);
    long long sa = 20, sb = 16, sc_ = 24; auto A2 = mat<T>(sa * 4), B2 = mat<T>(sb * 4), C2 = mat<T>(sc_ * 4); T *dA2 = dev(A2), *dB2 = dev(B2), *dC2 = dev(C2);
    snprintf(nm, sizeof nm, "%cgemmStridedBatched_64", p); rep(nm, B64<T>::gemmStrided(5, 4, 3, &al, dA2, 5, sa, dB2, 3, sb, &be, dC2, 5, sc_, 4), dC2, sc_ * 4); }
}

int main() {
  cublasCreate(&H);
  run<float>(); run<double>(); run<cuComplex>(); run<cuDoubleComplex>();
  run64<float>(); run64<double>();
  cublasDestroy(H);
  printf("done\n");
  return 0;
}
