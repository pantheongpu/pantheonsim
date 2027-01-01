// blas_num.cu -- numerical comparison driver for the cuBLAS shim (M3 step 1).
// Plain CUDA C++, host code only (no kernels). Runs gemm / gemv / dot / nrm2 / asum / axpy / scal / iamax / strided-batched /
// batched / GemmEx / TF32 cases on the GPU through cuBLAS, and for every case writes the GPU result plus a long double CPU
// reference (rounded to double) and a scale (sum of |terms|) into OUT/out.bin, with one line per case in OUT/index.tsv:
//   name  dtype  count  byte-offset(result)   [then count doubles of reference, count doubles of scale]
// Two input modes: "int" (small integers in [-4,4], every partial sum exact in fp32: results must be bit identical on any
// correct BLAS) and "rnd" (uniform floats in [-1,1): tolerance report only).
// usage: blas_num OUTDIR [quick]
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <string>

static FILE *g_bin, *g_idx;
static size_t g_off;
static cublasHandle_t H;
static bool g_noref;   // XV_NOREF=1: skip the O(n^3) long double references (zeros are written); the A10G run carries them

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %d (%s) at %s:%d\n", (int)e_, cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
static bool BK(cublasStatus_t s, const char* what) { if (s != CUBLAS_STATUS_SUCCESS) { printf("cuBLAS %s -> status %d\n", what, (int)s); return false; } return true; }

struct Rng { uint64_t s; explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 12345) {}
  uint32_t next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(s >> 33); } };
template <class T> static T gen(Rng& r, bool intmode) {
  if (intmode) return (T)((int)(r.next() % 9) - 4);
  return (T)((double)(r.next() & 0xFFFFFF) / 8388608.0 - 1.0);
}
template <class T> static std::vector<T> genv(size_t n, uint64_t seed, bool intmode) { Rng r(seed); std::vector<T> v(n); for (auto& x : v) x = gen<T>(r, intmode); return v; }

template <class T> static const char* dt() { return sizeof(T) == 4 ? "f32" : "f64"; }
static void emit(const char* name, const char* dtype, size_t n, const void* res, size_t esz, const std::vector<double>& ref, const std::vector<double>& scale) {
  fprintf(g_idx, "%s\t%s\t%zu\t%zu\n", name, dtype, n, g_off);
  fwrite(res, esz, n, g_bin); g_off += esz * n;
  fwrite(ref.data(), 8, n, g_bin); g_off += 8 * n;
  fwrite(scale.data(), 8, n, g_bin); g_off += 8 * n;
}

template <class T> static T* dev(const std::vector<T>& h) { T* d; CK(cudaMalloc(&d, h.size() * sizeof(T) + 16)); CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
template <class T> static std::vector<T> fetch(const T* d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

// ---- typed wrappers
static cublasStatus_t X_gemm(int ta, int tb, int m, int n, int k, const float* a, const float* A, int lda, const float* B, int ldb, const float* b, float* C, int ldc) { return cublasSgemm(H, (cublasOperation_t)ta, (cublasOperation_t)tb, m, n, k, a, A, lda, B, ldb, b, C, ldc); }
static cublasStatus_t X_gemm(int ta, int tb, int m, int n, int k, const double* a, const double* A, int lda, const double* B, int ldb, const double* b, double* C, int ldc) { return cublasDgemm(H, (cublasOperation_t)ta, (cublasOperation_t)tb, m, n, k, a, A, lda, B, ldb, b, C, ldc); }
static cublasStatus_t X_gemv(int t, int m, int n, const float* a, const float* A, int lda, const float* x, int incx, const float* b, float* y, int incy) { return cublasSgemv(H, (cublasOperation_t)t, m, n, a, A, lda, x, incx, b, y, incy); }
static cublasStatus_t X_gemv(int t, int m, int n, const double* a, const double* A, int lda, const double* x, int incx, const double* b, double* y, int incy) { return cublasDgemv(H, (cublasOperation_t)t, m, n, a, A, lda, x, incx, b, y, incy); }
static cublasStatus_t X_dot(int n, const float* x, int ix, const float* y, int iy, float* r) { return cublasSdot(H, n, x, ix, y, iy, r); }
static cublasStatus_t X_dot(int n, const double* x, int ix, const double* y, int iy, double* r) { return cublasDdot(H, n, x, ix, y, iy, r); }
static cublasStatus_t X_nrm2(int n, const float* x, int ix, float* r) { return cublasSnrm2(H, n, x, ix, r); }
static cublasStatus_t X_nrm2(int n, const double* x, int ix, double* r) { return cublasDnrm2(H, n, x, ix, r); }
static cublasStatus_t X_asum(int n, const float* x, int ix, float* r) { return cublasSasum(H, n, x, ix, r); }
static cublasStatus_t X_asum(int n, const double* x, int ix, double* r) { return cublasDasum(H, n, x, ix, r); }
static cublasStatus_t X_axpy(int n, const float* a, const float* x, int ix, float* y, int iy) { return cublasSaxpy(H, n, a, x, ix, y, iy); }
static cublasStatus_t X_axpy(int n, const double* a, const double* x, int ix, double* y, int iy) { return cublasDaxpy(H, n, a, x, ix, y, iy); }
static cublasStatus_t X_scal(int n, const float* a, float* x, int ix) { return cublasSscal(H, n, a, x, ix); }
static cublasStatus_t X_scal(int n, const double* a, double* x, int ix) { return cublasDscal(H, n, a, x, ix); }

static const char* opn(int o) { return o == 0 ? "N" : o == 1 ? "T" : "C"; }
struct AB { double a, b; const char* tag; };

// ---- gemm: P = op(A) op(B) in long double once per (size, trans, mode); then every alpha/beta
template <class T> static void run_gemm(int m, int n, int k, int ta, int tb, bool im, int pad, const std::vector<AB>& abs) {
  int ar = ta == 0 ? m : k, ac = ta == 0 ? k : m, br = tb == 0 ? k : n, bc = tb == 0 ? n : k;
  int lda = ar + pad, ldb = br + pad;
  uint64_t seed = (uint64_t)m * 1000003 + n * 10007 + k * 101 + ta * 7 + tb * 3 + (im ? 1 : 0);
  auto A = genv<T>((size_t)lda * ac, seed, im), B = genv<T>((size_t)ldb * bc, seed + 1, im);
  std::vector<long double> P((size_t)m * n, 0), S((size_t)m * n, 0);
  if (!g_noref) for (int j = 0; j < n; j++)
    for (int l = 0; l < k; l++) {
      long double b = tb == 0 ? B[l + (size_t)j * ldb] : B[j + (size_t)l * ldb];
      for (int i = 0; i < m; i++) {
        long double a = ta == 0 ? A[i + (size_t)l * lda] : A[l + (size_t)i * lda];
        P[i + (size_t)j * m] += a * b; S[i + (size_t)j * m] += fabsl(a * b);
      }
    }
  T *dA = dev(A), *dB = dev(B);
  for (auto& ab : abs) {
    auto C0 = genv<T>((size_t)m * n, seed + 2, im);
    T *dC = dev(C0); T al = (T)ab.a, be = (T)ab.b;
    if (!BK(X_gemm(ta, tb, m, n, k, &al, dA, lda, dB, ldb, &be, dC, m), "gemm")) { cudaFree(dC); continue; }
    CK(cudaDeviceSynchronize());
    auto R = fetch(dC, (size_t)m * n);
    std::vector<double> ref(R.size()), sc(R.size());
    for (size_t i = 0; i < R.size(); i++) { ref[i] = (double)((long double)ab.a * P[i] + (long double)ab.b * C0[i]); sc[i] = (double)(fabsl((long double)ab.a) * S[i] + fabsl((long double)ab.b * C0[i])); }
    char name[160]; snprintf(name, sizeof name, "%cgemm_%s_%s%s_%dx%dx%d_%s", sizeof(T) == 4 ? 's' : 'd', im ? "int" : "rnd", opn(ta), opn(tb), m, n, k, ab.tag);
    emit(name, dt<T>(), R.size(), R.data(), sizeof(T), ref, sc);
    cudaFree(dC);
  }
  cudaFree(dA); cudaFree(dB);
}

template <class T> static void run_gemv(int t, int m, int n, bool im, int incx, int incy, const std::vector<AB>& abs) {
  uint64_t seed = (uint64_t)m * 7919 + n * 13 + t * 5 + incx * 3 + incy + (im ? 1 : 0);
  int lda = m + 1;
  int xl = t == 0 ? n : m, yl = t == 0 ? m : n;
  auto A = genv<T>((size_t)lda * n, seed, im), x = genv<T>((size_t)xl * incx, seed + 1, im);
  T *dA = dev(A), *dx = dev(x);
  for (auto& ab : abs) {
    auto y0 = genv<T>((size_t)yl * incy, seed + 2, im);
    T* dy = dev(y0); T al = (T)ab.a, be = (T)ab.b;
    if (!BK(X_gemv(t, m, n, &al, dA, lda, dx, incx, &be, dy, incy), "gemv")) { cudaFree(dy); continue; }
    CK(cudaDeviceSynchronize());
    auto R = fetch(dy, (size_t)yl * incy);
    std::vector<T> Ro(yl); std::vector<double> ref(yl), sc(yl);
    for (int i = 0; i < yl; i++) {
      long double s = 0, a = 0;
      for (int l = 0; l < xl; l++) { long double av = t == 0 ? A[i + (size_t)l * lda] : A[l + (size_t)i * lda]; long double xv = x[(size_t)l * incx]; s += av * xv; a += fabsl(av * xv); }
      long double y0v = y0[(size_t)i * incy];
      ref[i] = (double)((long double)ab.a * s + (long double)ab.b * y0v); sc[i] = (double)(fabsl((long double)ab.a) * a + fabsl((long double)ab.b * y0v));
      Ro[i] = R[(size_t)i * incy];
    }
    char name[160]; snprintf(name, sizeof name, "%cgemv_%s_%s_%dx%d_inc%d_%d_%s", sizeof(T) == 4 ? 's' : 'd', im ? "int" : "rnd", opn(t), m, n, incx, incy, ab.tag);
    emit(name, dt<T>(), yl, Ro.data(), sizeof(T), ref, sc);
    cudaFree(dy);
  }
  cudaFree(dA); cudaFree(dx);
}

template <class T> static void run_l1(int n, bool im, int mode_pm) {   // mode_pm 0 host pointer mode, 1 device
  uint64_t seed = (uint64_t)n * 31 + (im ? 1 : 0);
  auto x = genv<T>((size_t)n, seed, im), y = genv<T>((size_t)n, seed + 1, im);
  T *dx = dev(x), *dy = dev(y);
  char c = sizeof(T) == 4 ? 's' : 'd';
  long double sd = 0, sdA = 0, ss = 0, sa = 0;
  for (int i = 0; i < n; i++) { sd += (long double)x[i] * y[i]; sdA += fabsl((long double)x[i] * y[i]); ss += (long double)x[i] * x[i]; sa += fabsl((long double)x[i]); }
  T* dr; CK(cudaMalloc(&dr, 64));
  auto get = [&](T* r)->T { if (mode_pm) { T v; CK(cudaMemcpy(&v, r, sizeof(T), cudaMemcpyDeviceToHost)); return v; } return *r; };
  if (mode_pm) BK(cublasSetPointerMode(H, CUBLAS_POINTER_MODE_DEVICE), "SetPointerMode");
  T hr = 0; T* rp = mode_pm ? dr : &hr;
  char name[160];
  if (BK(X_dot(n, dx, 1, dy, 1, rp), "dot")) { CK(cudaDeviceSynchronize()); T v = get(rp); snprintf(name, sizeof name, "%cdot_%s_%s_n%d", c, im ? "int" : "rnd", mode_pm ? "devptr" : "hostptr", n); emit(name, dt<T>(), 1, &v, sizeof(T), {(double)sd}, {(double)sdA}); }
  if (BK(X_nrm2(n, dx, 1, rp), "nrm2")) { CK(cudaDeviceSynchronize()); T v = get(rp); snprintf(name, sizeof name, "%cnrm2_%s_%s_n%d", c, im ? "int" : "rnd", mode_pm ? "devptr" : "hostptr", n); emit(name, dt<T>(), 1, &v, sizeof(T), {(double)sqrtl(ss)}, {(double)sqrtl(ss)}); }
  if (BK(X_asum(n, dx, 1, rp), "asum")) { CK(cudaDeviceSynchronize()); T v = get(rp); snprintf(name, sizeof name, "%casum_%s_%s_n%d", c, im ? "int" : "rnd", mode_pm ? "devptr" : "hostptr", n); emit(name, dt<T>(), 1, &v, sizeof(T), {(double)sa}, {(double)sa}); }
  if (mode_pm) BK(cublasSetPointerMode(H, CUBLAS_POINTER_MODE_HOST), "SetPointerMode");
  if (!mode_pm) {
    // axpy: y = alpha x + y ; scal: x = alpha x (alpha: 1, 2, other)
    double alphas[3] = {1.0, 2.0, im ? -3.0 : 0.7};
    for (int q = 0; q < 3; q++) {
      T al = (T)alphas[q];
      auto y1 = y; T* dy1 = dev(y1);
      if (BK(X_axpy(n, &al, dx, 1, dy1, 1), "axpy")) { CK(cudaDeviceSynchronize()); auto R = fetch(dy1, n); std::vector<double> ref(n), sc(n);
        for (int i = 0; i < n; i++) { ref[i] = (double)((long double)alphas[q] * x[i] + y[i]); sc[i] = (double)(fabsl((long double)alphas[q] * x[i]) + fabsl((long double)y[i])); }
        snprintf(name, sizeof name, "%caxpy_%s_n%d_a%d", c, im ? "int" : "rnd", n, q); emit(name, dt<T>(), n, R.data(), sizeof(T), ref, sc); }
      cudaFree(dy1);
      auto x1 = x; T* dx1 = dev(x1);
      if (BK(X_scal(n, &al, dx1, 1), "scal")) { CK(cudaDeviceSynchronize()); auto R = fetch(dx1, n); std::vector<double> ref(n), sc(n);
        for (int i = 0; i < n; i++) { ref[i] = (double)((long double)alphas[q] * x[i]); sc[i] = fabs(ref[i]); }
        snprintf(name, sizeof name, "%cscal_%s_n%d_a%d", c, im ? "int" : "rnd", n, q); emit(name, dt<T>(), n, R.data(), sizeof(T), ref, sc); }
      cudaFree(dx1);
    }
  }
  cudaFree(dx); cudaFree(dy); cudaFree(dr);
}

static void run_iamax(int n, int mode) {   // mode 0 random, 1 all ties (first index must win), 2 max at the end, 3 negative max
  auto x = genv<float>((size_t)n, 99 + n, mode != 0 ? false : false);
  if (mode == 1) for (auto& v : x) v = 3.0f;
  if (mode == 2) x[n - 1] = 7.5f;
  if (mode == 3) { x[n / 2] = -9.0f; if (n > 3) x[n - 2] = 9.0f; }
  float* d = dev(x); int r = -1, rh = -1;
  if (BK(cublasIsamax(H, n, d, 1, &r), "isamax")) {
    int best = 0; for (int i = 1; i < n; i++) if (fabsf(x[i]) > fabsf(x[best])) best = i; rh = best + 1;
    char name[100]; snprintf(name, sizeof name, "isamax_m%d_n%d", mode, n);
    emit(name, "i32", 1, &r, 4, {(double)rh}, {0});
  }
  cudaFree(d);
}

static void run_strided(int m, int n, int k, int batch, bool im, bool ptrs) {
  uint64_t seed = m * 131 + n * 17 + k + batch * 1000 + (im ? 1 : 0) + (ptrs ? 77 : 0);
  size_t sa = (size_t)m * k, sb = (size_t)k * n, sc = (size_t)m * n;
  auto A = genv<float>(sa * batch, seed, im), B = genv<float>(sb * batch, seed + 1, im), C0 = genv<float>(sc * batch, seed + 2, im);
  float *dA = dev(A), *dB = dev(B), *dC = dev(C0); float al = im ? 2.f : 0.7f, be = im ? -1.f : 0.3f;
  cublasStatus_t st;
  if (!ptrs) st = cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &al, dA, m, (long long)sa, dB, k, (long long)sb, &be, dC, m, (long long)sc, batch);
  else {
    std::vector<const float*> pa(batch); std::vector<const float*> pb(batch); std::vector<float*> pc(batch);
    for (int b = 0; b < batch; b++) { pa[b] = dA + b * sa; pb[b] = dB + b * sb; pc[b] = dC + b * sc; }
    const float** dpa; const float** dpb; float** dpc;
    CK(cudaMalloc(&dpa, batch * 8)); CK(cudaMalloc(&dpb, batch * 8)); CK(cudaMalloc(&dpc, batch * 8));
    CK(cudaMemcpy(dpa, pa.data(), batch * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dpb, pb.data(), batch * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dpc, pc.data(), batch * 8, cudaMemcpyHostToDevice));
    st = cublasSgemmBatched(H, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &al, dpa, m, dpb, k, &be, dpc, m, batch);
    CK(cudaDeviceSynchronize()); cudaFree(dpa); cudaFree(dpb); cudaFree(dpc);
  }
  if (BK(st, ptrs ? "SgemmBatched" : "SgemmStridedBatched")) {
    CK(cudaDeviceSynchronize()); auto R = fetch(dC, sc * batch);
    std::vector<double> ref(R.size()), scl(R.size());
    if (!g_noref) for (int b = 0; b < batch; b++) for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) {
      long double s = 0, a = 0;
      for (int l = 0; l < k; l++) { long double p = (long double)A[b * sa + i + (size_t)l * m] * B[b * sb + l + (size_t)j * k]; s += p; a += fabsl(p); }
      size_t o = b * sc + i + (size_t)j * m; ref[o] = (double)((long double)al * s + (long double)be * C0[o]); scl[o] = (double)(fabsl((long double)al) * a + fabsl((long double)be * C0[o]));
    }
    char name[120]; snprintf(name, sizeof name, "sgemm%s_%s_%dx%dx%d_b%d", ptrs ? "Batched" : "StridedBatched", im ? "int" : "rnd", m, n, k, batch);
    emit(name, "f32", R.size(), R.data(), 4, ref, scl);
  }
  cudaFree(dA); cudaFree(dB); cudaFree(dC);
}


// half gemm: inputs rounded to half, reference computed from the rounded inputs; result converted to float for the file (dtype "h16")
static void run_hgemm(int n, bool im) {
  uint64_t seed = 4242 + n + (im ? 1 : 0);
  auto Af = genv<float>((size_t)n * n, seed, im), Bf = genv<float>((size_t)n * n, seed + 1, im), Cf = genv<float>((size_t)n * n, seed + 2, im);
  std::vector<__half> A(n * n), B(n * n), C(n * n);
  for (int i = 0; i < n * n; i++) { A[i] = __float2half(Af[i]); B[i] = __float2half(Bf[i]); C[i] = __float2half(Cf[i]); Af[i] = __half2float(A[i]); Bf[i] = __half2float(B[i]); Cf[i] = __half2float(C[i]); }
  __half *dA = dev(A), *dB = dev(B), *dC = dev(C); __half al = __float2half(im ? 2.f : 0.75f), be = __float2half(im ? -1.f : 0.5f);
  if (!BK(cublasHgemm(H, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &al, dA, n, dB, n, &be, dC, n), "Hgemm")) return;
  CK(cudaDeviceSynchronize()); auto R = fetch(dC, (size_t)n * n);
  std::vector<float> Rf(n * n); std::vector<double> ref(n * n), sc(n * n);
  for (int i = 0; i < n * n; i++) Rf[i] = __half2float(R[i]);
  if (!g_noref) for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) { long double s = 0, a = 0; for (int l = 0; l < n; l++) { long double p = (long double)Af[i + (size_t)l * n] * Bf[l + (size_t)j * n]; s += p; a += fabsl(p); }
    long double alv = __half2float(al), bev = __half2float(be); size_t o = i + (size_t)j * n; ref[o] = (double)(alv * s + bev * Cf[o]); sc[o] = (double)(fabsl(alv) * a + fabsl(bev * Cf[o])); }
  char name[100]; snprintf(name, sizeof name, "hgemm_%s_NN_%dx%dx%d", im ? "int" : "rnd", n, n, n);
  emit(name, "h16", Rf.size(), Rf.data(), 4, ref, sc);
  cudaFree(dA); cudaFree(dB); cudaFree(dC);
}

static void run_gemmex(int n, bool im, bool dbl, int computeType, const char* tag) {
  uint64_t seed = n * 3 + (im ? 1 : 0) + 555;
  int N = n;
  std::vector<double> ref((size_t)N * N), sc((size_t)N * N);
  if (!dbl) {
    auto A = genv<float>((size_t)N * N, seed, im), B = genv<float>((size_t)N * N, seed + 1, im), C0 = genv<float>((size_t)N * N, seed + 2, im);
    float *dA = dev(A), *dB = dev(B), *dC = dev(C0); float al = im ? 2.f : 0.7f, be = im ? -1.f : 0.3f;
    cublasStatus_t st = cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &al, dA, CUDA_R_32F, N, dB, CUDA_R_32F, N, &be, dC, CUDA_R_32F, N, (cublasComputeType_t)computeType, CUBLAS_GEMM_DEFAULT);
    if (BK(st, "GemmEx f32")) { CK(cudaDeviceSynchronize()); auto R = fetch(dC, (size_t)N * N);
      if (!g_noref) for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) { long double s = 0, a = 0; for (int l = 0; l < N; l++) { long double p = (long double)A[i + (size_t)l * N] * B[l + (size_t)j * N]; s += p; a += fabsl(p); } size_t o = i + (size_t)j * N; ref[o] = (double)((long double)al * s + (long double)be * C0[o]); sc[o] = (double)(fabsl((long double)al) * a + fabsl((long double)be * C0[o])); }
      char name[120]; snprintf(name, sizeof name, "gemmex_f32_%s_%s_%d", im ? "int" : "rnd", tag, N); emit(name, "f32", R.size(), R.data(), 4, ref, sc); }
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
  } else {
    auto A = genv<double>((size_t)N * N, seed, im), B = genv<double>((size_t)N * N, seed + 1, im), C0 = genv<double>((size_t)N * N, seed + 2, im);
    double *dA = dev(A), *dB = dev(B), *dC = dev(C0); double al = im ? 2. : 0.7, be = im ? -1. : 0.3;
    cublasStatus_t st = cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &al, dA, CUDA_R_64F, N, dB, CUDA_R_64F, N, &be, dC, CUDA_R_64F, N, (cublasComputeType_t)computeType, CUBLAS_GEMM_DEFAULT);
    if (BK(st, "GemmEx f64")) { CK(cudaDeviceSynchronize()); auto R = fetch(dC, (size_t)N * N);
      if (!g_noref) for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) { long double s = 0, a = 0; for (int l = 0; l < N; l++) { long double p = (long double)A[i + (size_t)l * N] * B[l + (size_t)j * N]; s += p; a += fabsl(p); } size_t o = i + (size_t)j * N; ref[o] = (double)((long double)al * s + (long double)be * C0[o]); sc[o] = (double)(fabsl((long double)al) * a + fabsl((long double)be * C0[o])); }
      char name[120]; snprintf(name, sizeof name, "gemmex_f64_%s_%s_%d", im ? "int" : "rnd", tag, N); emit(name, "f64", R.size(), R.data(), 8, ref, sc); }
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
  }
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: blas_num OUTDIR [quick]\n"); return 1; }
  bool quick = argc > 2;
  g_noref = getenv("XV_NOREF") != nullptr;
  std::string d = argv[1];
  g_bin = fopen((d + "/out.bin").c_str(), "wb"); g_idx = fopen((d + "/index.tsv").c_str(), "w");
  if (!g_bin || !g_idx) { printf("cannot open output in %s\n", argv[1]); return 1; }
  int v = 0; CK(cudaRuntimeGetVersion(&v));
  if (!BK(cublasCreate(&H), "cublasCreate")) return 3;
  int cv = 0; BK(cublasGetVersion(H, &cv), "GetVersion"); printf("cublas version %d\n", cv);
  cublasMath_t mm; BK(cublasGetMathMode(H, &mm), "GetMathMode"); printf("default math mode %d\n", (int)mm);
  cublasPointerMode_t pm; BK(cublasGetPointerMode(H, &pm), "GetPointerMode"); printf("default pointer mode %d\n", (int)pm);
  cublasAtomicsMode_t am; BK(cublasGetAtomicsMode(H, &am), "GetAtomicsMode"); printf("default atomics mode %d\n", (int)am);

  std::vector<AB> ab3 = {{1, 0, "a1b0"}, {1, 1, "a1b1"}, {0, 0, "a0b0"}, {0, 1, "a0b1"}, {0, 0, "x"}};
  ab3.pop_back();
  for (int im = 1; im >= 0; im--) {
    std::vector<AB> abs = {{1, 0, "a1b0"}, {1, 1, "a1b1"}, {im ? 2.0 : 0.75, im ? -3.0 : -1.3, "aXbY"}, {0, 1, "a0b1"}, {0, 0, "a0b0"}};
    int sizes[][3] = {{1, 1, 1}, {4, 3, 2}, {64, 64, 64}, {256, 256, 256}, {257, 129, 65}};
    for (auto& s : sizes) for (int ta = 0; ta < 2; ta++) for (int tb = 0; tb < 2; tb++) {
      int pad = (s[0] == 257) ? 3 : 0;
      run_gemm<float>(s[0], s[1], s[2], ta, tb, im, pad, abs);
      if (s[0] <= 256 || s[0] == 257) run_gemm<double>(s[0], s[1], s[2], ta, tb, im, pad, abs);
    }
    run_gemm<float>(33, 17, 9, 2, 0, im, 0, {abs[0], abs[2]});   // CUBLAS_OP_C on real data equals T
    run_gemm<float>(257, 129, 65, 1, 2, im, 0, {abs[0], abs[2]});
    run_gemm<float>(1024, 1024, 1024, 0, 0, im, 0, {abs[0], abs[2]});
    if (!quick) { run_gemm<float>(1024, 1024, 1024, 1, 0, im, 0, {abs[2]}); run_gemm<double>(512, 512, 512, 0, 0, im, 0, {abs[0], abs[2]}); }
    for (int t = 0; t < 2; t++) {
      int ms[][2] = {{1, 1}, {64, 64}, {257, 129}, {1024, 1024}};
      for (auto& s : ms) run_gemv<float>(t, s[0], s[1], im, 1, 1, {abs[0], abs[2]});
      run_gemv<float>(t, 257, 129, im, 2, 3, {abs[0], abs[2]});
      run_gemv<double>(t, 257, 129, im, 1, 1, {abs[0], abs[2]});
      run_gemv<double>(t, 1024, 1024, im, 1, 1, {abs[2]});
    }
    for (int n : {1, 7, 64, 257, 4096, 100000}) { run_l1<float>(n, im, 0); run_l1<double>(n, im, 0); }
    run_l1<float>(257, im, 1); run_l1<double>(4096, im, 1);
    run_strided(64, 64, 64, 8, im, false); run_strided(33, 17, 9, 5, im, false);
    run_strided(64, 64, 64, 8, im, true); run_strided(33, 17, 9, 5, im, true);
    run_gemmex(256, im, false, CUBLAS_COMPUTE_32F, "c32f"); run_gemmex(256, im, true, CUBLAS_COMPUTE_64F, "c64f");
  }
  for (int im = 1; im >= 0; im--) for (int n : {16, 64, 256}) run_hgemm(n, im);
  // nrm2 on inputs whose sum of squares is a perfect square: the result is exactly representable
  for (int n : {1, 4, 16, 1024}) { std::vector<float> x(n, 3.0f); float* dx = dev(x); float r = 0; if (BK(cublasSnrm2(H, n, dx, 1, &r), "nrm2sq")) { char nm[60]; snprintf(nm, sizeof nm, "snrm2_exact_n%d", n); emit(nm, "f32", 1, &r, 4, {3.0 * sqrt((double)n)}, {3.0 * sqrt((double)n)}); } cudaFree(dx); }
  for (int mode = 0; mode < 4; mode++) for (int n : {1, 5, 257, 100000}) run_iamax(n, mode);
  // TF32 / math mode: sgemm 256^3 random under every math mode, GemmEx with fast compute types
  {
    int Nn = 256;
    cublasMath_t modes[] = {CUBLAS_DEFAULT_MATH, CUBLAS_TF32_TENSOR_OP_MATH, CUBLAS_PEDANTIC_MATH, CUBLAS_TENSOR_OP_MATH};
    const char* mn[] = {"default", "tf32", "pedantic", "tensorop"};
    for (int q = 0; q < 4; q++) {
      cublasStatus_t s1 = cublasSetMathMode(H, modes[q]); cublasMath_t back = CUBLAS_DEFAULT_MATH; cublasGetMathMode(H, &back);
      printf("SetMathMode(%s=%d) -> %d, GetMathMode -> %d\n", mn[q], (int)modes[q], (int)s1, (int)back);
      std::vector<AB> abs = {{1, 0, mn[q]}};
      run_gemm<float>(Nn, Nn, Nn, 0, 0, false, 0, abs);
      std::vector<AB> abi = {{1, 0, mn[q]}};
      run_gemm<float>(Nn, Nn, Nn, 0, 0, true, 0, abi);
    }
    cublasSetMathMode(H, CUBLAS_DEFAULT_MATH);
    run_gemmex(Nn, false, false, CUBLAS_COMPUTE_32F_FAST_TF32, "fasttf32");
    run_gemmex(Nn, false, false, CUBLAS_COMPUTE_32F_PEDANTIC, "c32fped");
  }
  fclose(g_bin); fclose(g_idx);
  cublasDestroy(H);
  printf("done\n");
  return 0;
}
