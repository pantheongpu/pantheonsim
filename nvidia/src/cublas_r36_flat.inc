// Round 36 part J5 (patch 0174, docs/libaudit-r36.md): cuBLAS routines on the card's own cuBLAS (VGPU_HOST_GPU_LIBS2_MORE=1), called by name
// (common_r36_flat.inc). A part of cublas_api.cpp, after deferred_to_graph; the complex and batched parts use it too. Scalars are values read in the handle's
// pointer mode by the caller.
#include "r28_libs2_try.inc"
#include "common_r36_flat.inc"
#define R36_BLAS(name) (std::string("cublas") + R36Num<T>::letter + (name))
namespace {

using vgpu::hostgpu::kL2Blas;
using vgpu::hostgpu::r36lm::fi;

bool r26_capturing(cublasHandle_t h);   // (cublas_r26_libs.inc, further down)
inline int64_t r36_host(const void* p) { return static_cast<int64_t>(reinterpret_cast<intptr_t>(p)); }
// The scalars of a call, in host memory (its handle in device mode: read back). False: not to be had.
template <class T>
bool r36_scalar(cublasHandle_t h, const T* p, T* out) {
  if (!p) return false;
  if (reinterpret_cast<Handle*>(h)->pointer_mode == CUBLAS_POINTER_MODE_HOST) { *out = *p; return true; }
  return cudaMemcpy(out, p, sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess;
}
template <class T>
bool r36_is_zero(const T& v) { static const T z{}; return std::memcmp(&v, &z, sizeof(T)) == 0; }
inline void r36_wait(cublasHandle_t h) { r36cm_wait(reinterpret_cast<Handle*>(h)->stream); }   // (round 36 part V7, patch 0185)
template <class T>
std::vector<T*> r36_list(const T* const* array, int batch) {
  std::vector<T*> p(static_cast<size_t>(std::max(batch, 0)));
  if (!p.empty() && cudaMemcpy(p.data(), array, p.size() * sizeof(T*), cudaMemcpyDeviceToHost) != cudaSuccess) p.clear();
  return p;
}

template <class T>
bool r36_gemm(R28Try& t, cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const T* alpha, const T* A, int lda, const T* B, int ldb, const T* beta,
              T* C, int ldc) {
  if (!R36Flat::wanted(kL2Blas) || !valid(h) || m < 1 || n < 1 || k < 1 || !A || !B || !C) return false;
  const int ra = ta == CUBLAS_OP_N ? m : k, ca = ta == CUBLAS_OP_N ? k : m, rb = tb == CUBLAS_OP_N ? k : n, cb = tb == CUBLAS_OP_N ? n : k;
  if (lda < ra || ldb < rb || ldc < m) return false;
  r36_wait(h);
  T al, be;
  if (!r36_scalar(h, alpha, &al) || !r36_scalar(h, beta, &be)) return false;
  R36Flat f(kL2Blas, R36_BLAS("gemm_v2"), static_cast<double>(m) * n * k * R36Num<T>::comps * R36Num<T>::comps);
  f.c.flat.blas_ws = reinterpret_cast<Handle*>(h)->workspace;   // (round 36, patch 0189)
  const auto a = f.mat(A, ra, ca, lda, true, false), b = f.mat(B, rb, cb, ldb, true, false), c = f.mat(C, m, n, ldc, !r36_is_zero(be), true);
  return f.go(t, {fi(ta), fi(tb), fi(m), fi(n), fi(k), fi(r36_host(&al)), a, fi(lda), b, fi(ldb), fi(r36_host(&be)), c, fi(ldc)});
}
// `batch` products, the matrices sA, sB and sC elements apart.
template <class T>
bool r36_gemm_strided(R28Try& t, cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const T* alpha, const T* A, int lda, long long sA, const T* B,
                      int ldb, long long sB, const T* beta, T* C, int ldc, long long sC, int batch) {
  if (!R36Flat::wanted(kL2Blas) || !valid(h) || m < 1 || n < 1 || k < 1 || batch < 1 || !A || !B || !C || r26_capturing(h)) return false;
  const int ra = ta == CUBLAS_OP_N ? m : k, ca = ta == CUBLAS_OP_N ? k : m, rb = tb == CUBLAS_OP_N ? k : n, cb = tb == CUBLAS_OP_N ? n : k;
  if (lda < ra || ldb < rb || ldc < m || sA < 0 || sB < 0 || (batch > 1 && sC < static_cast<long long>(ldc) * n)) return false;
  r36_wait(h);
  T al, be;
  if (!r36_scalar(h, alpha, &al) || !r36_scalar(h, beta, &be)) return false;
  R36Flat f(kL2Blas, R36_BLAS("gemmStridedBatched"), static_cast<double>(m) * n * k * batch * R36Num<T>::comps * R36Num<T>::comps);
  f.c.flat.blas_ws = reinterpret_cast<Handle*>(h)->workspace;   // (round 36, patch 0189)
  const auto span = [&](long long s, int ld, int rows, int cols) { return s * (batch - 1) + static_cast<int64_t>(ld) * (cols - 1) + rows; };
  const bool gaps = ldc != m || (batch > 1 && sC != static_cast<long long>(ldc) * n);
  const auto a = f.mem(A, span(sA, lda, ra, ca), true, false), b = f.mem(B, span(sB, ldb, rb, cb), true, false), c = f.mem(C, span(sC, ldc, m, n), gaps || !r36_is_zero(be), true);
  return f.go(t, {fi(ta), fi(tb), fi(m), fi(n), fi(k), fi(r36_host(&al)), a, fi(lda), fi(sA), b, fi(ldb), fi(sB), fi(r36_host(&be)), c, fi(ldc), fi(sC), fi(batch)});
}
template <class T>
bool r36_gemv(R28Try& t, cublasHandle_t h, cublasOperation_t tr, int m, int n, const T* alpha, const T* A, int lda, const T* x, int incx, const T* beta, T* y, int incy) {
  if (!R36Flat::wanted(kL2Blas) || !valid(h) || m < 1 || n < 1 || lda < m || incx < 1 || incy < 1 || !A || !x || !y) return false;
  r36_wait(h);
  T al, be;
  if (!r36_scalar(h, alpha, &al) || !r36_scalar(h, beta, &be)) return false;
  const int64_t nx = tr == CUBLAS_OP_N ? n : m, ny = tr == CUBLAS_OP_N ? m : n;
  R36Flat f(kL2Blas, R36_BLAS("gemv_v2"), static_cast<double>(m) * n * R36Num<T>::comps * R36Num<T>::comps);
  f.c.flat.blas_ws = reinterpret_cast<Handle*>(h)->workspace;   // (round 36, patch 0189)
  const auto a = f.mat(A, m, n, lda, true, false), vx = f.mem(x, (nx - 1) * incx + 1, true, false), vy = f.mem(y, (ny - 1) * incy + 1, incy > 1 || !r36_is_zero(be), true);
  return f.go(t, {fi(tr), fi(m), fi(n), fi(r36_host(&al)), a, fi(lda), vx, fi(incx), fi(r36_host(&be)), vy, fi(incy)});
}
// A dot product whose result goes to device memory (what PyTorch asks for).
template <class T>
bool r36_dot(R28Try& t, cublasHandle_t h, const char* name, int n, const T* x, int incx, const T* y, int incy, T* result) {
  if (!R36Flat::wanted(kL2Blas) || !valid(h) || n < 1 || incx < 1 || incy < 1 || !x || !y || !result) return false;
  if (reinterpret_cast<Handle*>(h)->pointer_mode != CUBLAS_POINTER_MODE_DEVICE) return false;
  r36_wait(h);
  R36Flat f(kL2Blas, R36_BLAS(name), static_cast<double>(n) * R36Num<T>::comps);
  f.c.flat.blas_ws = reinterpret_cast<Handle*>(h)->workspace;   // (round 36, patch 0189)
  f.c.flat.device_results = true;
  const auto vx = f.mem(x, (static_cast<int64_t>(n) - 1) * incx + 1, true, false), vy = f.mem(y, (static_cast<int64_t>(n) - 1) * incy + 1, true, false), r = f.mem(result, 1, false, true);
  return f.go(t, {fi(n), vx, fi(incx), vy, fi(incy), r});
}
template <class T>
bool r36_getrf_batched(R28Try& t, cublasHandle_t h, int n, T* const A[], int lda, int* pivots, int* infos, int batch) {
  if (!R36Flat::wanted(kL2Blas) || !valid(h) || n < 1 || batch < 1 || lda < n || !A || !infos) return false;
  r36_wait(h);
  R36Flat f(kL2Blas, R36_BLAS("getrfBatched"), static_cast<double>(n) * n * n * batch);
  f.c.flat.blas_ws = reinterpret_cast<Handle*>(h)->workspace;   // (round 36, patch 0189)
  const auto a = f.list<T>(A, r36_list<T>(A, batch), n, n, lda, true, true), p = pivots ? f.mem(pivots, static_cast<int64_t>(n) * batch, false, true) : fi(0),
             in = f.mem(infos, batch, false, true);
  return f.go(t, {fi(n), a, fi(lda), p, in, fi(batch)});
}
// `info`: a host int.
template <class T>
bool r36_getrs_batched(R28Try& t, cublasHandle_t h, cublasOperation_t tr, int n, int nrhs, const T* const A[], int lda, const int* pivots, T* const B[], int ldb, int* info, int batch) {
  if (!R36Flat::wanted(kL2Blas) || !valid(h) || n < 1 || nrhs < 1 || batch < 1 || lda < n || ldb < n || !A || !B || !info) return false;
  r36_wait(h);
  R36Flat f(kL2Blas, R36_BLAS("getrsBatched"), static_cast<double>(n) * n * nrhs * batch);
  f.c.flat.blas_ws = reinterpret_cast<Handle*>(h)->workspace;   // (round 36, patch 0189)
  const auto a = f.list<T>(A, r36_list<T>(A, batch), n, n, lda, true, false), p = pivots ? f.mem(pivots, static_cast<int64_t>(n) * batch, true, false) : fi(0),
             b = f.list<T>(B, r36_list<T>(B, batch), n, nrhs, ldb, true, true);
  int got = 0;
  if (!f.go(t, {fi(tr), fi(n), fi(nrhs), a, fi(lda), p, b, fi(ldb), fi(r36_host(&got)), fi(batch)})) return false;
  *info = got;
  return true;
}
template <class T>
bool r36_getri_batched(R28Try& t, cublasHandle_t h, int n, const T* const A[], int lda, const int* pivots, T* const C[], int ldc, int* infos, int batch) {
  if (!R36Flat::wanted(kL2Blas) || !valid(h) || n < 1 || batch < 1 || lda < n || ldc < n || !A || !C || !infos) return false;
  r36_wait(h);
  R36Flat f(kL2Blas, R36_BLAS("getriBatched"), 2.0 * n * n * n * batch);
  f.c.flat.blas_ws = reinterpret_cast<Handle*>(h)->workspace;   // (round 36, patch 0189)
  const auto a = f.list<T>(A, r36_list<T>(A, batch), n, n, lda, true, false), p = pivots ? f.mem(pivots, static_cast<int64_t>(n) * batch, true, false) : fi(0),
             c = f.list<T>(C, r36_list<T>(C, batch), n, n, ldc, false, true), in = f.mem(infos, batch, false, true);
  return f.go(t, {fi(n), a, fi(lda), p, c, fi(ldc), in, fi(batch)});
}
template <class T>
bool r36_geqrf_batched(R28Try& t, cublasHandle_t h, int m, int n, T* const A[], int lda, T* const Tau[], int* info, int batch) {
  if (!R36Flat::wanted(kL2Blas) || !valid(h) || m < 1 || n < 1 || batch < 1 || lda < m || !A || !Tau || !info) return false;
  r36_wait(h);
  const int k = std::min(m, n);
  R36Flat f(kL2Blas, R36_BLAS("geqrfBatched"), static_cast<double>(m) * n * k * batch);
  f.c.flat.blas_ws = reinterpret_cast<Handle*>(h)->workspace;   // (round 36, patch 0189)
  const auto a = f.list<T>(A, r36_list<T>(A, batch), m, n, lda, true, true), ta = f.list<T>(Tau, r36_list<T>(Tau, batch), k, 1, k, false, true);
  int got = 0;
  if (!f.go(t, {fi(m), fi(n), a, fi(lda), ta, fi(r36_host(&got)), fi(batch)})) return false;
  *info = got;
  return true;
}

}  // namespace
#undef R36_BLAS
