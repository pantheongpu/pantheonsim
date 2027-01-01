// blas_api.cu -- semantics probe for the cuBLAS shim: handle/stream/pointer-mode/math-mode behaviour, argument errors, NaN handling,
// negative strides, Hgemm, the _64 names, Set/GetVector, status strings, unsupported calls. Prints one line per observation; the output
// of the A10G (real cuBLAS) and of the RX 6800 (shim) is diffed (results/blas_api.diff).
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %d at line %d\n", (int)e_, __LINE__); exit(2); } } while (0)
static const char* S(cublasStatus_t s) { return cublasGetStatusName(s); }
template <class T> static T* dev(const std::vector<T>& h) { T* d; CK(cudaMalloc(&d, h.size() * sizeof(T) + 16)); CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
template <class T> static std::vector<T> fetch(const T* d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

int main() {
  cublasHandle_t h;
  printf("create: %s\n", S(cublasCreate(&h)));
  int v = 0; { cublasStatus_t sv = cublasGetVersion(h, &v); printf("GetVersion: %s %d\n", S(sv), v); }
  int ma = -1, mi = -1, pa = -1; cublasGetProperty(MAJOR_VERSION, &ma); cublasGetProperty(MINOR_VERSION, &mi); cublasGetProperty(PATCH_LEVEL, &pa); printf("GetProperty: %d.%d.%d\n", ma, mi, pa);
  { cublasStatus_t sv = cublasGetVersion(NULL, &v); printf("GetVersion(NULL handle): %s\n", S(sv)); }
  for (int s = 0; s <= 16; s++) { if (s == 2 || s == 4 || s == 5 || s == 6 || s == 9 || s == 10 || s == 12) continue; printf("status %d: %s | %s\n", s, cublasGetStatusName((cublasStatus_t)s), cublasGetStatusString((cublasStatus_t)s)); }
  printf("status 99: %s | %s\n", cublasGetStatusName((cublasStatus_t)99), cublasGetStatusString((cublasStatus_t)99));
  // ---- defaults
  cublasMath_t mm = (cublasMath_t)-1; cublasPointerMode_t pm = (cublasPointerMode_t)-1; cublasAtomicsMode_t am = (cublasAtomicsMode_t)-1; cudaStream_t st = (cudaStream_t)0x1234;
  { cublasStatus_t a = cublasGetMathMode(h, &mm), b = cublasGetPointerMode(h, &pm), c = cublasGetAtomicsMode(h, &am), d = cublasGetStream(h, &st);
    printf("defaults: math %s %d, pointer %s %d, atomics %s %d, stream %s %s\n", S(a), (int)mm, S(b), (int)pm, S(c), (int)am, S(d), st == NULL ? "null(legacy default)" : (st == cudaStreamLegacy ? "legacy" : "other")); }
  // math / pointer / atomics: set, get, invalid values
  printf("SetMathMode 99: %s\n", S(cublasSetMathMode(h, (cublasMath_t)99)));
  cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
  printf("SetPointerMode 5: %s\n", S(cublasSetPointerMode(h, (cublasPointerMode_t)5)));
  printf("SetAtomicsMode 7: %s\n", S(cublasSetAtomicsMode(h, (cublasAtomicsMode_t)7)));
  printf("SetAtomicsMode allowed: %s\n", S(cublasSetAtomicsMode(h, CUBLAS_ATOMICS_ALLOWED))); cublasSetAtomicsMode(h, CUBLAS_ATOMICS_NOT_ALLOWED);
  { void* ws; CK(cudaMalloc(&ws, 1 << 20)); printf("SetWorkspace: %s\n", S(cublasSetWorkspace(h, ws, 1 << 20))); }
  { // a small user workspace (32 KiB, the cuBLAS minimum), then routines that may want scratch memory
    void* ws; CK(cudaMalloc(&ws, 32768)); printf("SetWorkspace 32 KiB: %s\n", S(cublasSetWorkspace(h, ws, 32768)));
    int n = 256; std::vector<float> a(n * n, 1.f); float* d = dev(a); float al = 1, be = 0, r = 0; cublasStatus_t s1, s2, s3, s4;
    s1 = cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &al, d, n, d, n, &be, d, n); s2 = cublasSdot(h, n * n, d, 1, d, 1, &r); s3 = cublasSgemv(h, CUBLAS_OP_T, n, n, &al, d, n, d, 1, &be, d, 1); s4 = cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, 32, 32, 32, &al, d, 32, 1024, d, 32, 1024, &be, d, 32, 1024, 8);
    CK(cudaDeviceSynchronize()); printf("  with 32 KiB workspace: sgemm %s, sdot %s, sgemv %s, batched %s\n", S(s1), S(s2), S(s3), S(s4)); }
  // ---- stream round trip
  cudaStream_t s1; CK(cudaStreamCreate(&s1));
  printf("SetStream(created): %s\n", S(cublasSetStream(h, s1))); cudaStream_t g = NULL; cublasGetStream(h, &g); printf("GetStream == created: %d\n", g == s1);
  printf("SetStream(per-thread): %s\n", S(cublasSetStream(h, cudaStreamPerThread))); g = NULL; cublasGetStream(h, &g); printf("GetStream == per-thread: %d\n", g == cudaStreamPerThread);
  printf("SetStream(legacy): %s\n", S(cublasSetStream(h, cudaStreamLegacy))); g = NULL; cublasGetStream(h, &g); printf("GetStream == legacy: %d\n", g == cudaStreamLegacy);
  printf("SetStream(NULL): %s\n", S(cublasSetStream(h, NULL))); g = (cudaStream_t)1; cublasGetStream(h, &g); printf("GetStream == NULL: %d\n", g == NULL);
  // ordering on a created stream: async copy in, sgemm, async copy out, no synchronisation in between
  {
    int n = 128; std::vector<float> A(n * n), B(n * n), C(n * n, 0.f);
    for (int i = 0; i < n * n; i++) { A[i] = (float)((i * 7) % 5 - 2); B[i] = (float)((i * 3) % 7 - 3); }
    float *dA, *dB, *dC; CK(cudaMalloc(&dA, n * n * 4)); CK(cudaMalloc(&dB, n * n * 4)); CK(cudaMalloc(&dC, n * n * 4));
    float *hA, *hB, *hC; CK(cudaMallocHost((void**)&hA, n * n * 4)); CK(cudaMallocHost((void**)&hB, n * n * 4)); CK(cudaMallocHost((void**)&hC, n * n * 4));
    memcpy(hA, A.data(), n * n * 4); memcpy(hB, B.data(), n * n * 4);
    cublasSetStream(h, s1);
    CK(cudaMemcpyAsync(dA, hA, n * n * 4, cudaMemcpyHostToDevice, s1)); CK(cudaMemcpyAsync(dB, hB, n * n * 4, cudaMemcpyHostToDevice, s1));
    float al = 1, be = 0;
    printf("sgemm on stream: %s\n", S(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &al, dA, n, dB, n, &be, dC, n)));
    CK(cudaMemcpyAsync(hC, dC, n * n * 4, cudaMemcpyDeviceToHost, s1)); CK(cudaStreamSynchronize(s1));
    double chk = 0; int bad = 0;
    for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) { double s = 0; for (int l = 0; l < n; l++) s += (double)A[i + l * n] * B[l + j * n]; chk += s; if ((float)s != hC[i + j * n]) bad++; }
    printf("stream ordering: %d wrong of %d (checksum %.0f)\n", bad, n * n, chk);
    cublasSetStream(h, NULL);
    // two handles on two streams, interleaved
    cublasHandle_t h2; cublasCreate(&h2); cudaStream_t s2; CK(cudaStreamCreate(&s2)); cublasSetStream(h2, s2);
    float *dC2; CK(cudaMalloc(&dC2, n * n * 4)); cublasSetStream(h, s1);
    cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &al, dA, n, dB, n, &be, dC, n); cublasSgemm(h2, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &al, dA, n, dB, n, &be, dC2, n);
    CK(cudaDeviceSynchronize()); auto r1 = fetch(dC, n * n); auto r2 = fetch(dC2, n * n);
    int b2 = 0; for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) { double s = 0, t = 0; for (int l = 0; l < n; l++) { s += (double)A[i + l * n] * B[l + j * n]; t += (double)A[l + i * n] * B[l + j * n]; } b2 += ((float)s != r1[i + j * n]) + ((float)t != r2[i + j * n]); }
    printf("two handles, two streams: %d wrong\n", b2);
    cublasDestroy(h2); cublasSetStream(h, NULL);
  }
  // ---- argument errors
  {
    std::vector<float> a(64, 1.f); float* d = dev(a); float al = 1, be = 0;
    auto G = [&](int m, int n, int k, int lda, int ldb, int ldc, const float* A, const float* B, float* C, cublasOperation_t ta = CUBLAS_OP_N) { return cublasSgemm(h, ta, CUBLAS_OP_N, m, n, k, &al, A, lda, B, ldb, &be, C, ldc); };
    printf("sgemm m=-1: %s\n", S(G(-1, 4, 4, 4, 4, 4, d, d, d)));
    printf("sgemm lda<m: %s\n", S(G(8, 4, 4, 4, 4, 8, d, d, d)));
    printf("sgemm ldc<m: %s\n", S(G(8, 4, 4, 8, 4, 4, d, d, d)));
    printf("sgemm m=0: %s\n", S(G(0, 4, 4, 1, 4, 1, d, d, d)));
    printf("sgemm k=0 (C = beta*C): %s\n", S(G(4, 4, 0, 4, 1, 4, d, d, d)));
    printf("sgemm A=NULL: %s\n", S(G(4, 4, 4, 4, 4, 4, NULL, d, d)));
    printf("sgemm C=NULL: %s\n", S(G(4, 4, 4, 4, 4, 4, d, d, NULL)));
    printf("sgemm op=7: %s\n", S(G(4, 4, 4, 4, 4, 4, d, d, d, (cublasOperation_t)7)));
    printf("sgemm op=CONJG: %s\n", S(G(4, 4, 4, 4, 4, 4, d, d, d, CUBLAS_OP_CONJG)));
    printf("sgemm alpha=NULL: %s\n", S(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, NULL, d, 4, d, 4, &be, d, 4)));
    printf("sgemm NULL handle: %s\n", S(cublasSgemm(NULL, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &al, d, 4, d, 4, &be, d, 4)));
    float r = 7;
    printf("sdot n=0: %s r=%g\n", S(cublasSdot(h, 0, d, 1, d, 1, &r)), r); r = 7;
    printf("sdot incx=0: %s r=%g\n", S(cublasSdot(h, 4, d, 0, d, 1, &r)), r); r = 7;
    printf("snrm2 n=0: %s r=%g\n", S(cublasSnrm2(h, 0, d, 1, &r)), r); r = 7;
    int ix = 7; printf("isamax n=0: %s r=%d\n", S(cublasIsamax(h, 0, d, 1, &ix)), ix); ix = 7;
    printf("isamax n=-1: %s r=%d\n", S(cublasIsamax(h, -1, d, 1, &ix)), ix);
    printf("saxpy n=-1: %s\n", S(cublasSaxpy(h, -1, &al, d, 1, d, 1)));
    printf("sscal incx=0: %s\n", S(cublasSscal(h, 4, &al, d, 0)));
    printf("sgemv m=-1: %s\n", S(cublasSgemv(h, CUBLAS_OP_N, -1, 4, &al, d, 4, d, 1, &be, d, 1)));
    printf("sgemv lda<m: %s\n", S(cublasSgemv(h, CUBLAS_OP_N, 8, 4, &al, d, 4, d, 1, &be, d, 1)));
    printf("batched count=-1: %s\n", S(cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &al, d, 4, 16, d, 4, 16, &be, d, 4, 16, -1)));
    printf("batched count=0: %s\n", S(cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, &al, d, 4, 16, d, 4, 16, &be, d, 4, 16, 0)));
    cudaFree(d);
  }
  // ---- NaN and Inf handling: beta == 0 must not read C; alpha == 0 must not read A, B
  {
    int n = 8; float nanv = nanf(""); std::vector<float> A(n * n, 1.f), B(n * n, 2.f), C(n * n, nanv), AN(n * n, nanv);
    float *dA = dev(A), *dB = dev(B), *dC = dev(C), *dAN = dev(AN); float al = 1, be = 0, z = 0;
    cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &al, dA, n, dB, n, &be, dC, n); auto r = fetch(dC, n * n);
    printf("beta=0, C=NaN: C[0]=%g (expect 16)\n", r[0]);
    CK(cudaMemcpy(dC, C.data(), n * n * 4, cudaMemcpyHostToDevice));
    float one = 1;
    cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &z, dAN, n, dB, n, &one, dC, n); r = fetch(dC, n * n);
    printf("alpha=0, A=NaN, beta=1, C=NaN: C[0]=%g\n", r[0]);
    std::vector<float> C1(n * n, 5.f); CK(cudaMemcpy(dC, C1.data(), n * n * 4, cudaMemcpyHostToDevice));
    cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &z, dAN, n, dB, n, &one, dC, n); r = fetch(dC, n * n);
    printf("alpha=0, A=NaN, beta=1, C=5: C[0]=%g\n", r[0]);
    CK(cudaMemcpy(dC, C1.data(), n * n * 4, cudaMemcpyHostToDevice));
    cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &al, dAN, n, dB, n, &be, dC, n); r = fetch(dC, n * n);
    printf("alpha=1, A=NaN: C[0]=%g\n", r[0]);
    float xn[4] = {1, nanv, 3, 4}; float* dx = dev(std::vector<float>(xn, xn + 4)); int ix = 0; cublasIsamax(h, 4, dx, 1, &ix); printf("isamax with NaN: %d\n", ix);
    float rn = 0; cublasSnrm2(h, 4, dx, 1, &rn); printf("snrm2 with NaN: %g\n", rn);
    float xi[4] = {1, INFINITY, 3, 4}; float* dxi = dev(std::vector<float>(xi, xi + 4)); cublasSnrm2(h, 4, dxi, 1, &rn); printf("snrm2 with Inf: %g\n", rn);
    float xb[3] = {3e30f, 4e30f, 0}; float* dxb = dev(std::vector<float>(xb, xb + 3)); cublasSnrm2(h, 3, dxb, 1, &rn); printf("snrm2 3e30,4e30 (squares overflow fp32): %.9g\n", rn);
    { std::vector<float> big(1000, 1e25f); float* db = dev(big); float rb = 0; cublasSnrm2(h, 1000, db, 1, &rb); printf("snrm2 1000 x 1e25 (squares overflow): %.9g\n", rb);
      std::vector<float> mix(8, 1.f); mix[5] = 1e30f; float* dm = dev(mix); cublasSnrm2(h, 8, dm, 1, &rb); printf("snrm2 {1 x7, 1e30}: %.9g\n", rb);
      std::vector<double> dbl = {3e200, 4e200, 0}; double* dd = dev(dbl); double rd = 0; cublasDnrm2(h, 3, dd, 1, &rd); printf("dnrm2 3e200,4e200: %.17g\n", rd);
      std::vector<double> dsm = {3e-200, 4e-200, 0}; double* ds = dev(dsm); cublasDnrm2(h, 3, ds, 1, &rd); printf("dnrm2 3e-200,4e-200: %.17g\n", rd);
      std::vector<float> st2 = {3e30f, 0.f, 4e30f, 0.f}; float* d2 = dev(st2); cublasSnrm2(h, 2, d2, 2, &rb); printf("snrm2 incx=2 3e30,4e30: %.9g\n", rb);
      float inf1[2] = {INFINITY, 1.f}; float* di = dev(std::vector<float>(inf1, inf1 + 2)); cublasSnrm2(h, 2, di, 1, &rb); printf("snrm2 {inf,1}: %.9g\n", rb); }
    float xs[3] = {3e-30f, 4e-30f, 0}; float* dxs = dev(std::vector<float>(xs, xs + 3)); cublasSnrm2(h, 3, dxs, 1, &rn); printf("snrm2 3e-30,4e-30 (squares underflow): %.9g\n", rn);
  }
  // ---- negative and strided increments (BLAS: negative inc walks backwards from the end)
  {
    int n = 9; std::vector<float> x(n * 2), y(n * 3);
    for (size_t i = 0; i < x.size(); i++) x[i] = (float)(i % 7 + 1); for (size_t i = 0; i < y.size(); i++) y[i] = (float)(i % 5 + 1);
    float *dx = dev(x), *dy = dev(y); float r = 0;
    cublasSdot(h, n, dx, -2, dy, 3, &r); double ref = 0; for (int i = 0; i < n; i++) ref += (double)x[(n - 1 - i) * 2] * y[i * 3];
    printf("sdot incx=-2 incy=3: %g (expect %g)\n", r, ref);
    cublasSdot(h, n, dx, -1, dy, -1, &r); ref = 0; for (int i = 0; i < n; i++) ref += (double)x[(n - 1 - i)] * y[n - 1 - i]; printf("sdot incx=-1 incy=-1: %g (expect %g)\n", r, ref);
    int ix = 0; cublasIsamax(h, n, dx, 2, &ix); printf("isamax incx=2: %d\n", ix);
    float al = 2; cublasSaxpy(h, n, &al, dx, -2, dy, 1); auto ry = fetch(dy, y.size()); double s = 0; for (float f : ry) s += f; printf("saxpy incx=-2 incy=1 checksum: %g\n", s);
  }
  // ---- Hgemm (half), integer-valued so every partial sum is exact in fp16 (|sum| < 2048)
  {
    int m = 16, n = 16, k = 16; std::vector<__half> A(m * k), B(k * n), C(m * n); std::vector<float> Af(m * k), Bf(k * n);
    for (int i = 0; i < m * k; i++) { Af[i] = (float)((i * 5) % 7 - 3); A[i] = __float2half(Af[i]); } for (int i = 0; i < k * n; i++) { Bf[i] = (float)((i * 3) % 5 - 2); B[i] = __float2half(Bf[i]); } for (auto& c : C) c = __float2half(1.f);
    __half *dA = dev(A), *dB = dev(B), *dC = dev(C); __half al = __float2half(1.f), be = __float2half(1.f);
    cublasStatus_t s = cublasHgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &al, dA, m, dB, k, &be, dC, m); printf("Hgemm int-valued 16x16x16: %s\n", S(s));
    if (s == CUBLAS_STATUS_SUCCESS) { auto r = fetch(dC, m * n); int bad = 0; for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) { float t = 1; for (int l = 0; l < k; l++) t += Af[i + l * m] * Bf[l + j * k]; if (__half2float(r[i + j * m]) != t) bad++; } printf("  wrong elements: %d\n", bad); }
  }
  // ---- the _64 (ILP64) names the headers emit
  {
    int64_t n = 33; std::vector<float> A(n * n), B(n * n), C(n * n, 0.f), C2(n * n, 0.f);
    for (int i = 0; i < n * n; i++) { A[i] = (float)((i * 7) % 5 - 2); B[i] = (float)((i * 3) % 7 - 3); }
    float *dA = dev(A), *dB = dev(B), *dC = dev(C), *dC2 = dev(C2); float al = 1, be = 0;
    cublasStatus_t s1 = cublasSgemm_64(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &al, dA, n, dB, n, &be, dC, n);
    cublasStatus_t s2 = cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, (int)n, (int)n, (int)n, &al, dA, (int)n, dB, (int)n, &be, dC2, (int)n);
    CK(cudaDeviceSynchronize()); auto r1 = fetch(dC, n * n), r2 = fetch(dC2, n * n); printf("Sgemm_64: %s, Sgemm: %s, results equal: %d\n", S(s1), S(s2), memcmp(r1.data(), r2.data(), n * n * 4) == 0);
    float r = 0; printf("Sdot_64: %s", S(cublasSdot_64(h, n * n, dA, 1, dB, 1, &r))); printf(" %g\n", r);
    printf("Saxpy_64: %s\n", S(cublasSaxpy_64(h, n * n, &al, dA, 1, dC, 1)));
    printf("Sgemv_64: %s\n", S(cublasSgemv_64(h, CUBLAS_OP_N, n, n, &al, dA, n, dB, 1, &be, dC, 1)));
  }
  // ---- Set/Get Vector, Matrix (helpers that forward to hipMemcpy2D)
  {
    float hx[10], hy[10]; for (int i = 0; i < 10; i++) hx[i] = (float)i; float* d; CK(cudaMalloc(&d, 40 * 4)); CK(cudaMemset(d, 0, 160));
    printf("SetVector incx=1 incd=2: %s\n", S(cublasSetVector(5, 4, hx, 1, d, 2))); memset(hy, 0, sizeof hy);
    printf("GetVector incd=2 incy=2: %s\n", S(cublasGetVector(5, 4, d, 2, hy, 2))); printf("  hy:"); for (int i = 0; i < 10; i++) printf(" %g", hy[i]); printf("\n");
    float hm[12], hn[12]; for (int i = 0; i < 12; i++) hm[i] = (float)(i + 1); memset(hn, 0, sizeof hn);
    printf("SetMatrix 3x3 lda=4 ldb=5: %s\n", S(cublasSetMatrix(3, 3, 4, hm, 4, d, 5))); printf("GetMatrix: %s\n", S(cublasGetMatrix(3, 3, 4, d, 5, hn, 4))); printf("  hn:"); for (int i = 0; i < 12; i++) printf(" %g", hn[i]); printf("\n");
    cudaStream_t s; CK(cudaStreamCreate(&s)); float* hp; CK(cudaMallocHost((void**)&hp, 40)); for (int i = 0; i < 10; i++) hp[i] = (float)(i * 2);
    printf("SetVectorAsync: %s\n", S(cublasSetVectorAsync(10, 4, hp, 1, d, 1, s))); float* hq; CK(cudaMallocHost((void**)&hq, 40)); printf("GetVectorAsync: %s\n", S(cublasGetVectorAsync(10, 4, d, 1, hq, 1, s))); CK(cudaStreamSynchronize(s)); printf("  hq:"); for (int i = 0; i < 10; i++) printf(" %g", hq[i]); printf("\n");
  }
  // ---- GemmEx / SgemmEx type matrix: what is accepted (the shim only forwards fp32 / fp64)
  {
    int n = 16; std::vector<float> a(n * n, 1.f); float* d = dev(a); float al = 1, be = 0; double ald = 1, bed = 0; std::vector<double> ad(n * n, 1.0); double* dd = dev(ad);
    printf("SgemmEx f32: %s\n", S(cublasSgemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &al, d, CUDA_R_32F, n, d, CUDA_R_32F, n, &be, d, CUDA_R_32F, n)));
    printf("SgemmEx f16 in/f32 out: %s\n", S(cublasSgemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &al, d, CUDA_R_16F, n, d, CUDA_R_16F, n, &be, d, CUDA_R_32F, n)));
    printf("GemmEx f32/32F: %s\n", S(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &al, d, CUDA_R_32F, n, d, CUDA_R_32F, n, &be, d, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)));
    printf("GemmEx f32/32F alg 5 tensor-op: %s\n", S(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &al, d, CUDA_R_32F, n, d, CUDA_R_32F, n, &be, d, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_ALGO5_TENSOR_OP)));
    printf("GemmEx f64/64F: %s\n", S(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &ald, dd, CUDA_R_64F, n, dd, CUDA_R_64F, n, &bed, dd, CUDA_R_64F, n, CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT)));
    printf("GemmEx f32 with compute 64F: %s\n", S(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &ald, d, CUDA_R_32F, n, d, CUDA_R_32F, n, &bed, d, CUDA_R_32F, n, CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT)));
    __half* dh; CK(cudaMalloc(&dh, n * n * 2)); CK(cudaMemset(dh, 0, n * n * 2)); __half hone = __float2half(1.f);
    printf("GemmEx f16/16F: %s\n", S(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &hone, dh, CUDA_R_16F, n, dh, CUDA_R_16F, n, &hone, dh, CUDA_R_16F, n, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT)));
    printf("GemmEx f16/32F: %s\n", S(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &al, dh, CUDA_R_16F, n, dh, CUDA_R_16F, n, &be, d, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)));
    printf("GemmEx f32 with compute 32I: %s\n", S(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &al, d, CUDA_R_32F, n, d, CUDA_R_32F, n, &be, d, CUDA_R_32F, n, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT)));
  }
  { std::vector<float> a(16, 1.f); float* d = dev(a); printf("sdot result=NULL (host mode, LAST because the A10G state afterwards hangs isamax): %s\n", S(cublasSdot(h, 4, d, 1, d, 1, NULL))); }
  cublasDestroy(h);
  printf("destroy done\n");
  return 0;
}
