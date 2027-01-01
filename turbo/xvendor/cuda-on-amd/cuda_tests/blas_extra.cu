// blas_extra.cu -- exercises the converted enums (fill mode, side, diag, op) and the less common routines with small-integer inputs, where
// every result is exactly representable: the output of each call is hashed (FNV-1a over the result bytes) and printed with the status. The
// A10G (real cuBLAS) and the RX 6800 (shim) outputs are diffed: every line must be identical.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %d at line %d\n", (int)e_, __LINE__); exit(2); } } while (0)
static uint64_t rs = 88172645463325252ull;
static int rnd(int lo, int hi) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return lo + (int)(rs % (uint64_t)(hi - lo + 1)); }
template <class T> static std::vector<T> mat(int n, int lo = -2, int hi = 2) { std::vector<T> v(n); for (auto& x : v) x = (T)rnd(lo, hi); return v; }
static std::vector<float> trimat(int n, int ld, bool upper, bool unit) {   // triangular matrix, diagonal +-1 (exact solves), garbage elsewhere
  std::vector<float> a((size_t)ld * n);
  for (int j = 0; j < n; j++) for (int i = 0; i < ld; i++) { float v = (float)rnd(-1, 1); if (i == j) v = rnd(0, 1) ? 1.f : -1.f; if (i < n && j < n && i != j && ((upper && i > j) || (!upper && i < j))) v = 99.f; a[i + (size_t)j * ld] = v; }
  if (unit) for (int j = 0; j < n; j++) a[j + (size_t)j * ld] = 7.f;   // not referenced for unit diag
  return a;
}
static uint64_t fnv(const void* p, size_t n) { uint64_t h = 1469598103934665603ull; const unsigned char* c = (const unsigned char*)p; for (size_t i = 0; i < n; i++) { h ^= c[i]; h *= 1099511628211ull; } return h; }
template <class T> static T* dev(const std::vector<T>& h) { T* d; CK(cudaMalloc(&d, h.size() * sizeof(T) + 16)); CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
static void rep(const char* name, cublasStatus_t s, const void* d, size_t bytes) {
  CK(cudaDeviceSynchronize()); std::vector<char> h(bytes); CK(cudaMemcpy(h.data(), d, bytes, cudaMemcpyDeviceToHost));
  { char c0 = name[0]; int lane = (c0 == 's' || c0 == 'c') ? 4 : (c0 == 'd' || c0 == 'z') ? 8 : 0; if (name[0] == ' ') lane = 0;
    for (size_t i = 0; lane && i + lane <= h.size(); i += lane) { bool neg0 = (unsigned char)h[i + lane - 1] == 0x80; for (int k = 0; k + 1 < lane; k++) neg0 = neg0 && h[i + k] == 0; if (neg0) h[i + lane - 1] = 0; } }   // -0.0 == +0.0 for the hash
  printf("%-44s %-32s %016llx\n", name, cublasGetStatusName(s), (unsigned long long)fnv(h.data(), bytes));
}
static const char* ON[] = {"N", "T", "C"}; static const char* FN[] = {"L", "U", "F"}; static const char* SN[] = {"L", "R"}; static const char* DN[] = {"nonunit", "unit"};

int main() {
  cublasHandle_t h; cublasCreate(&h);
  char nm[120]; float al = 2.f, be = -1.f, one = 1.f; double ald = 2., bed = -1.;
  const int n = 9, ld = 11;
  // ---- level 1
  { auto x = mat<float>(40), y = mat<float>(40); float *dx = dev(x), *dy = dev(y); int r = 0;
    rep("scopy n=13 inc 2,3", cublasScopy(h, 13, dx, 2, dy, 3), dy, 160);
    rep("sswap n=13 inc 2,3 (y)", cublasSswap(h, 13, dx, 2, dy, 3), dy, 160); rep("sswap (x)", CUBLAS_STATUS_SUCCESS, dx, 160);
    float c = 0, s = 1; rep("srot c=0 s=1 (x)", cublasSrot(h, 13, dx, 1, dy, 1, &c, &s), dx, 160); rep("srot (y)", CUBLAS_STATUS_SUCCESS, dy, 160);
    int* di; CK(cudaMalloc(&di, 16)); cublasStatus_t st = cublasIsamin(h, 40, dx, 1, &r); printf("%-44s %-32s %d\n", "isamin n=40", cublasGetStatusName(st), r);
    float sa = 0; st = cublasSasum(h, 40, dx, 1, &sa); printf("%-44s %-32s %g\n", "sasum n=40", cublasGetStatusName(st), sa);
    double xd[8], yd[8]; for (int i = 0; i < 8; i++) { xd[i] = rnd(-3, 3); yd[i] = rnd(-3, 3); } double *dxd = dev(std::vector<double>(xd, xd + 8)), *dyd = dev(std::vector<double>(yd, yd + 8));
    rep("daxpy n=8", cublasDaxpy(h, 8, &ald, dxd, 1, dyd, 1), dyd, 64);
  }
  // ---- level 2: symv ger syr syr2 trmv trsv gbmv  (all fill modes, ops, diag types)
  for (int up = 0; up < 2; up++) {
    cublasFillMode_t fm = up ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
    auto A = mat<float>(ld * n), x = mat<float>(n), y = mat<float>(n); float *dA = dev(A), *dx = dev(x), *dy = dev(y);
    snprintf(nm, sizeof nm, "ssymv %s", FN[up]); rep(nm, cublasSsymv(h, fm, n, &al, dA, ld, dx, 1, &be, dy, 1), dy, n * 4);
    auto C = mat<float>(ld * n); float* dC = dev(C); snprintf(nm, sizeof nm, "ssyr %s", FN[up]); rep(nm, cublasSsyr(h, fm, n, &al, dx, 1, dC, ld), dC, ld * n * 4);
    C = mat<float>(ld * n); CK(cudaMemcpy(dC, C.data(), ld * n * 4, cudaMemcpyHostToDevice)); snprintf(nm, sizeof nm, "ssyr2 %s", FN[up]); rep(nm, cublasSsyr2(h, fm, n, &al, dx, 1, dy, 1, dC, ld), dC, ld * n * 4);
    for (int t = 0; t < 3; t++) for (int u = 0; u < 2; u++) {
      auto T = trimat(n, ld, up, u); float* dT = dev(T); auto v = mat<float>(n); float* dv = dev(v);
      snprintf(nm, sizeof nm, "strmv %s %s %s", FN[up], ON[t], DN[u]); rep(nm, cublasStrmv(h, fm, (cublasOperation_t)t, u ? CUBLAS_DIAG_UNIT : CUBLAS_DIAG_NON_UNIT, n, dT, ld, dv, 1), dv, n * 4);
      CK(cudaMemcpy(dv, v.data(), n * 4, cudaMemcpyHostToDevice));
      snprintf(nm, sizeof nm, "strsv %s %s %s", FN[up], ON[t], DN[u]); rep(nm, cublasStrsv(h, fm, (cublasOperation_t)t, u ? CUBLAS_DIAG_UNIT : CUBLAS_DIAG_NON_UNIT, n, dT, ld, dv, 1), dv, n * 4);
      if (const char* dmp = getenv("XV_DUMP")) if (strstr(nm, dmp)) { std::vector<float> r(n); CK(cudaMemcpy(r.data(), dv, n * 4, cudaMemcpyDeviceToHost)); printf("DUMP %s\n A:", nm); for (int j = 0; j < n; j++) { for (int i = 0; i < n; i++) printf(" %g", T[i + j * ld]); printf(" |"); } printf("\n b:"); for (float f : v) printf(" %g", f); printf("\n x:"); for (float f : r) printf(" %g", f); printf("\n"); }
    }
  }
  { auto A = mat<float>(ld * n), x = mat<float>(n), y = mat<float>(n); float *dA = dev(A), *dx = dev(x), *dy = dev(y); rep("sger 9x9", cublasSger(h, n, n, &al, dx, 1, dy, 1, dA, ld), dA, ld * n * 4);
    for (int t = 0; t < 2; t++) { auto Y = mat<float>(n); float* dY = dev(Y); snprintf(nm, sizeof nm, "sgbmv %s kl=2 ku=1", ON[t]); rep(nm, cublasSgbmv(h, (cublasOperation_t)t, n, n, 2, 1, &al, dA, ld, dx, 1, &be, dY, 1), dY, n * 4); } }
  // ---- level 3: symm syrk syr2k trmm trsm geam dgmm
  for (int side = 0; side < 2; side++) for (int up = 0; up < 2; up++) {
    cublasFillMode_t fm = up ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER; cublasSideMode_t sm = side ? CUBLAS_SIDE_RIGHT : CUBLAS_SIDE_LEFT;
    int m = 7, nn = 5, k = side ? nn : m;
    auto A = mat<float>(ld * k), B = mat<float>(ld * nn), C = mat<float>(ld * nn); float *dA = dev(A), *dB = dev(B), *dC = dev(C);
    snprintf(nm, sizeof nm, "ssymm %s %s", SN[side], FN[up]); rep(nm, cublasSsymm(h, sm, fm, m, nn, &al, dA, ld, dB, ld, &be, dC, ld), dC, ld * nn * 4);
    for (int t = 0; t < 3; t++) for (int u = 0; u < 2; u++) {
      auto T = trimat(k, ld, up, u); float* dT = dev(T); auto Bx = mat<float>(ld * nn); float* dBx = dev(Bx), *dO; CK(cudaMalloc(&dO, ld * nn * 4 + 16)); CK(cudaMemcpy(dO, Bx.data(), ld * nn * 4, cudaMemcpyHostToDevice));
      cublasDiagType_t dg = u ? CUBLAS_DIAG_UNIT : CUBLAS_DIAG_NON_UNIT;
      snprintf(nm, sizeof nm, "strmm %s %s %s %s (out-of-place)", SN[side], FN[up], ON[t], DN[u]); rep(nm, cublasStrmm(h, sm, fm, (cublasOperation_t)t, dg, m, nn, &al, dT, ld, dBx, ld, dO, ld), dO, ld * nn * 4);
      snprintf(nm, sizeof nm, "strsm %s %s %s %s", SN[side], FN[up], ON[t], DN[u]); rep(nm, cublasStrsm(h, sm, fm, (cublasOperation_t)t, dg, m, nn, &one, dT, ld, dBx, ld), dBx, ld * nn * 4);
    }
  }
  for (int up = 0; up < 2; up++) for (int t = 0; t < 2; t++) {
    cublasFillMode_t fm = up ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER; int nn = 8, k = 6; int rows = t ? k : nn;
    auto A = mat<float>(ld * 8), B = mat<float>(ld * 8), C = mat<float>(ld * nn); float *dA = dev(A), *dB = dev(B), *dC = dev(C); (void)rows;
    snprintf(nm, sizeof nm, "ssyrk %s %s", FN[up], ON[t]); rep(nm, cublasSsyrk(h, fm, (cublasOperation_t)t, nn, k, &al, dA, ld, &be, dC, ld), dC, ld * nn * 4);
    CK(cudaMemcpy(dC, C.data(), ld * nn * 4, cudaMemcpyHostToDevice)); snprintf(nm, sizeof nm, "ssyr2k %s %s", FN[up], ON[t]); rep(nm, cublasSsyr2k(h, fm, (cublasOperation_t)t, nn, k, &al, dA, ld, dB, ld, &be, dC, ld), dC, ld * nn * 4);
    CK(cudaMemcpy(dC, C.data(), ld * nn * 4, cudaMemcpyHostToDevice)); snprintf(nm, sizeof nm, "dsyrk %s %s", FN[up], ON[t]);
    { std::vector<double> Ad(A.begin(), A.end()), Cd(C.begin(), C.end()); double *dAd = dev(Ad), *dCd = dev(Cd); rep(nm, cublasDsyrk(h, fm, (cublasOperation_t)t, nn, k, &ald, dAd, ld, &bed, dCd, ld), dCd, ld * nn * 8); }
  }
  for (int t1 = 0; t1 < 2; t1++) for (int t2 = 0; t2 < 2; t2++) { int m = 6, nn = 5; auto A = mat<float>(ld * 9), B = mat<float>(ld * 9), C = mat<float>(ld * 9); float *dA = dev(A), *dB = dev(B), *dC = dev(C);
    snprintf(nm, sizeof nm, "sgeam %s %s", ON[t1], ON[t2]); rep(nm, cublasSgeam(h, (cublasOperation_t)t1, (cublasOperation_t)t2, m, nn, &al, dA, ld, &be, dB, ld, dC, ld), dC, ld * 9 * 4); }
  for (int side = 0; side < 2; side++) { auto A = mat<float>(ld * 9), x = mat<float>(9), C = mat<float>(ld * 9); float *dA = dev(A), *dx = dev(x), *dC = dev(C);
    snprintf(nm, sizeof nm, "sdgmm %s", SN[side]); rep(nm, cublasSdgmm(h, side ? CUBLAS_SIDE_RIGHT : CUBLAS_SIDE_LEFT, 6, 5, dA, ld, dx, 1, dC, ld), dC, ld * 9 * 4); }
  // ---- complex gemm (int-valued real and imaginary parts), all op combinations including conjugate transpose
  for (int ta = 0; ta < 3; ta++) for (int tb = 0; tb < 3; tb += 2) {
    int m = 5, nn = 4, k = 6; auto Af = mat<float>(2 * ld * 8), Bf = mat<float>(2 * ld * 8), Cf = mat<float>(2 * ld * 8);
    cuComplex *dA = (cuComplex*)dev(Af), *dB = (cuComplex*)dev(Bf), *dC = (cuComplex*)dev(Cf); cuComplex a = make_cuComplex(2, 1), b = make_cuComplex(1, -1);
    snprintf(nm, sizeof nm, "cgemm %s %s", ON[ta], ON[tb]); rep(nm, cublasCgemm(h, (cublasOperation_t)ta, (cublasOperation_t)tb, m, nn, k, &a, dA, ld, dB, ld, &b, dC, ld), dC, 2 * ld * 8 * 4);
    std::vector<double> Ad(Af.begin(), Af.end()), Bd(Bf.begin(), Bf.end()), Cd(Cf.begin(), Cf.end()); cuDoubleComplex *zA = (cuDoubleComplex*)dev(Ad), *zB = (cuDoubleComplex*)dev(Bd), *zC = (cuDoubleComplex*)dev(Cd); cuDoubleComplex za = make_cuDoubleComplex(2, 1), zb = make_cuDoubleComplex(1, -1);
    snprintf(nm, sizeof nm, "zgemm %s %s", ON[ta], ON[tb]); rep(nm, cublasZgemm(h, (cublasOperation_t)ta, (cublasOperation_t)tb, m, nn, k, &za, zA, ld, zB, ld, &zb, zC, ld), zC, 2 * ld * 8 * 8);
  }
  // ---- strided batched with transposes and unequal strides; double batched
  { int m = 6, nn = 5, k = 4, batch = 3; long long sa = 40, sb = 50, sc = 35; auto A = mat<float>(sa * batch), B = mat<float>(sb * batch), C = mat<float>(sc * batch);
    float *dA = dev(A), *dB = dev(B), *dC = dev(C);
    rep("sgemmStridedBatched T,T strides 40/50/35", cublasSgemmStridedBatched(h, CUBLAS_OP_T, CUBLAS_OP_T, m, nn, k, &al, dA, k, sa, dB, nn, sb, &be, dC, m, sc, batch), dC, sc * batch * 4);
    std::vector<double> Ad(A.begin(), A.end()), Bd(B.begin(), B.end()), Cd(C.begin(), C.end()); double *dAd = dev(Ad), *dBd = dev(Bd), *dCd = dev(Cd);
    rep("dgemmStridedBatched N,T", cublasDgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_T, m, nn, k, &ald, dAd, m, sa, dBd, nn, sb, &bed, dCd, m, sc, batch), dCd, sc * batch * 8); }
  // ---- device pointer mode for alpha/beta
  { cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE); float *da, *db; CK(cudaMalloc(&da, 4)); CK(cudaMalloc(&db, 4)); CK(cudaMemcpy(da, &al, 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(db, &be, 4, cudaMemcpyHostToDevice));
    auto A = mat<float>(ld * 8), B = mat<float>(ld * 8), C = mat<float>(ld * 8); float *dA = dev(A), *dB = dev(B), *dC = dev(C);
    rep("sgemm device-pointer alpha/beta", cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 8, 8, 8, da, dA, ld, dB, ld, db, dC, ld), dC, ld * 8 * 4);
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST); }
  cublasDestroy(h);
  printf("done\n");
  return 0;
}
