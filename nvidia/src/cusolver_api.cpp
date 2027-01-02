// libvgpucusolver -- VirtualGPU's cuSOLVER, presented as libcusolver.so.12.
//
// The dense (cusolverDn) factorizations: Cholesky, LU with partial pivoting,
// Householder QR, symmetric eigendecomposition and the SVD, in single and
// double precision. Everything runs on the host in double and is rounded to the
// caller's type, so the single-precision results agree with hardware to
// single-precision rounding rather than bit-for-bit.
//
// Conventions follow LAPACK exactly, because that is what callers unpack:
// column-major storage with a leading dimension, 1-based pivots, reflectors
// stored below the diagonal with their tau vector, eigenvalues ascending,
// singular values descending.
//
// Also the symmetric indefinite factorization (sytrf, Xsytrs, sytri) and, in
// cusolver_complex.inc, the complex types. The sparse module (cusolverSp) is
// cusolver_sp.cpp, built into this library too; the multi-GPU one
// (cusolverMg) is a library of its own, cusolvermg_api.cpp. The reductions,
// generalized and selected eigen, potri/lauum and the remaining 64-bit X
// functions (Xgetrf, Xtrtri, Xsyevdx, Xgesvd, Xgesvdp, Xgesvdr, Xlarft) are
// cusolver_dense_more.inc; the iterative refinement solvers cusolver_irs.inc;
// the refactorization module (cusolverRf) cusolver_rf.cpp.
//
// Xgeev computes right eigenvectors only: jobvl = VECTOR is INTERNAL_ERROR,
// as NVIDIA's CUDA 13.0 and 13.2 libraries answer on an RTX 3060 (its
// documentation says geev supports right eigenvectors only).
#include <cusolverDn.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <set>
#include <vector>

#include <cuda_runtime.h>
#include "r28_libs2_try.inc"   // (round 28 part Q, patch 0073)

#include "capture_defer.hpp"
#include "complex_linalg.hpp"
#include "host_dense.hpp"
#include "host_jacobi.hpp"

// Every read and write of device memory below is the commit point of a call made on a capturing stream
// (capture_defer.hpp).
#define cudaMemcpy ::vgpu_capture::memcpy_commit
#define cudaMemset ::vgpu_capture::memset_commit

namespace {

bool quiet() { const char* q = std::getenv("VGPU_QUIET"); return q && q[0] == '1'; }

struct Handle {
  cudaStream_t stream = nullptr;
  int det_mode = 1;   // CUSOLVER_DETERMINISTIC_RESULTS
  int math_mode = 1;  // CUSOLVER_DEFAULT_MATH
  int emulation = 0;  // CUDA_EMULATION_STRATEGY_DEFAULT
};

// The handles and parameter objects this library hands out, with how to copy each: a call made while
// its stream captures keeps copies (capture_defer.hpp).
vgpu_capture::Registry g_reg;
template <class T> T* track(T* p) { return g_reg.track(p); }
bool known(const void* p) { return g_reg.known(p); }
void untrack(const void* p) { g_reg.untrack(p); }
// The stream a call on `h` is on; null for a handle that is not one.
cudaStream_t stream_of(const void* h) { return known(h) ? static_cast<const Handle*>(h)->stream : nullptr; }

// Column-major access into a host copy that keeps the caller's leading dimension.
struct Mat {
  std::vector<double> v;
  int ld = 0;
  double& operator()(int r, int c) { return v[(size_t)c * ld + r]; }
  double operator()(int r, int c) const { return v[(size_t)c * ld + r]; }
};

template <class T> bool load(const void* dev, size_t n, Mat* m, int ld) {
  m->ld = ld;
  m->v.assign(n, 0.0);
  if (!n) return true;
  std::vector<T> tmp(n);
  if (cudaMemcpy(tmp.data(), dev, n * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess)
    return false;
  for (size_t i = 0; i < n; ++i) m->v[i] = (double)tmp[i];
  return true;
}
template <class T> bool save(void* dev, const std::vector<double>& v) {
  if (v.empty()) return true;
  std::vector<T> tmp(v.size());
  for (size_t i = 0; i < v.size(); ++i) tmp[i] = (T)v[i];
  return cudaMemcpy(dev, tmp.data(), tmp.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
}
void set_info(int* dev_info, int value) {
  if (dev_info) cudaMemcpy(dev_info, &value, sizeof(int), cudaMemcpyHostToDevice);
}

// LAPACK-style argument checking, as an RTX 3060's cuSOLVER does it for potrf, potrs, syevd and gesvd: the first
// argument that is wrong is named in info as minus its position, and the call is an invalid value.
struct BadArg {
  bool bad;
  int position;
};
cusolverStatus_t refuse(int* dev_info, std::initializer_list<BadArg> checks) {
  for (const BadArg& c : checks)
    if (c.bad) {
      set_info(dev_info, c.position);
      return CUSOLVER_STATUS_INVALID_VALUE;
    }
  return CUSOLVER_STATUS_SUCCESS;
}
bool known_uplo(cublasFillMode_t u) { return u == CUBLAS_FILL_MODE_LOWER || u == CUBLAS_FILL_MODE_UPPER; }

/* ---- factorizations, all column-major and all in double ---- */

// The factorizations and solves are host_dense.hpp's: the same chains of products and sums per element, in the same
// order, with the loops arranged to run down columns.

// Cholesky. Returns 0, or the 1-based index of the leading minor that failed.
int potrf(Mat& A, int n, bool lower) { return vgpu::hostdense::potrf(A.v.data(), A.ld, n, lower); }

// potrf as an RTX 3060's cuSOLVER 13.0 (cusolverDn?potrf, cusolverDnXpotrf) leaves a matrix that is not positive
// definite, failing at leading minor j: the columns before j factored, NaN at A(j,j), and then
//   - from the lower triangle, the factorization goes on as if column j were 0 (its entries below the diagonal are
//     set to 0, and a later failing column is the same);
//   - from the upper triangle, every entry of rows j.. of the triangle is NaN.
// Measured for n up to 32 (float and double); the card factors larger matrices in blocks, which changes what it
// leaves after the failing column. The columns before it and info are the card's at every size measured.
int potrf_as_card(Mat& A, int n, bool lower) {
  const int rc = potrf(A, n, lower);
  if (rc == 0) return 0;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  auto el = [&](int i, int j) -> double& { return lower ? A(i, j) : A(j, i); };   // the factor's (i, j), i >= j
  for (int j = rc - 1; j < n; ++j) {
    double d = el(j, j);
    for (int k = 0; k < j; ++k) d -= el(j, k) * el(j, k);
    if (!(d > 0.0)) {
      if (!lower) {
        for (int r = j; r < n; ++r)
          for (int c = r; c < n; ++c) el(c, r) = nan;
        break;
      }
      el(j, j) = nan;
      for (int i = j + 1; i < n; ++i) el(i, j) = 0.0;
      continue;
    }
    d = std::sqrt(d);
    el(j, j) = d;
    for (int i = j + 1; i < n; ++i) {
      double t = el(i, j);
      for (int k = 0; k < j; ++k) t -= el(i, k) * el(j, k);
      el(i, j) = t / d;
    }
  }
  return rc;
}

// LU with partial pivoting. ipiv is LAPACK's: 1-based row that row i was
// swapped with. A null ipiv means the caller asked for no pivoting.
int getrf(Mat& A, int m, int n, std::vector<int>* ipiv) {
  const int k = std::min(m, n);
  if (ipiv) ipiv->assign(k, 0);
  return vgpu::hostdense::getrf(A.v.data(), A.ld, m, n, ipiv ? ipiv->data() : nullptr);
}

void apply_pivots(Mat& B, int n, int nrhs, const std::vector<int>& ipiv, bool forward) {
  const int k = (int)ipiv.size();
  for (int s = 0; s < k; ++s) {
    const int i = forward ? s : k - 1 - s;
    const int p = ipiv[i] - 1;
    if (p == i || p < 0 || p >= n) continue;
    for (int c = 0; c < nrhs; ++c) std::swap(B(i, c), B(p, c));
  }
}

// Triangular solves. `unit` means an implicit unit diagonal (LU's L).
void trsm_lower(const Mat& A, Mat& B, int n, int nrhs, bool unit, bool trans) {
  vgpu::hostdense::trsm_lower(A.v.data(), A.ld, B.v.data(), B.ld, n, nrhs, unit, trans);
}

void trsm_upper(const Mat& A, Mat& B, int n, int nrhs, bool unit, bool trans) {
  vgpu::hostdense::trsm_upper(A.v.data(), A.ld, B.v.data(), B.ld, n, nrhs, unit, trans);
}

// Householder QR, LAPACK's dgeqrf/dlarfg convention: beta carries the opposite
// sign to the leading element, v[0] is an implicit 1, and the rest of v
// overwrites the column below the diagonal.
void geqrf(Mat& A, int m, int n, std::vector<double>* tau) {
  tau->assign(std::min(m, n), 0.0);
  vgpu::hostdense::geqrf(A.v.data(), A.ld, m, n, tau->data());
}

// Overwrite the first n columns of A with the corresponding columns of Q.
void orgqr(Mat& A, int m, int n, int k, const std::vector<double>& tau) {
  vgpu::hostdense::orgqr(A.v.data(), A.ld, m, n, k, tau.data());
}

// C := op(Q) C  (left) or C op(Q)  (right), Q given by the reflectors in A.
void ormqr(const Mat& A, Mat& C, int m, int n, int k, const std::vector<double>& tau, bool left,
           bool trans) {
  vgpu::hostdense::ormqr(A.v.data(), A.ld, C.v.data(), C.ld, m, n, k, tau.data(), left, trans);
}

// What the last Jacobi solve on this thread did, for cusolverDnXsyevjGetSweeps
// and friends: its sweeps and the Frobenius norm of what it left off the
// diagonal.
thread_local int tl_sweeps = 0;
thread_local double tl_residual = 0;

// Cyclic Jacobi for the symmetric eigenproblem. Eigenvalues come back ascending
// with their vectors, matching LAPACK's syevd. The sweeps are host_jacobi.hpp's
// (the plain loops, or the same arithmetic in the same order on vector lanes).
void syev(std::vector<double>& a, int n, std::vector<double>* w, std::vector<double>* vecs, bool vectors = true) {
  auto A = [&](int r, int c) -> double& { return a[(size_t)c * n + r]; };
  // The rotations of A do not depend on the vectors: without them (eigenvalues only) they are not accumulated.
  vecs->assign(vectors ? (size_t)n * n : 0, 0.0);
  auto V = [&](int r, int c) -> double& { return (*vecs)[(size_t)c * n + r]; };
  if (vectors)
    for (int i = 0; i < n; ++i) V(i, i) = 1.0;
  tl_sweeps = vgpu::hostjac::syev_sweeps(a.data(), vecs->data(), n, &tl_residual, vgpu::hostjac::Isa::Auto, vectors);
  std::vector<int> order(n);
  for (int i = 0; i < n; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](int x, int y) { return A(x, x) < A(y, y); });
  w->resize(n);
  if (!vectors) {
    for (int i = 0; i < n; ++i) (*w)[i] = A(order[i], order[i]);
    return;
  }
  std::vector<double> sorted((size_t)n * n);
  for (int i = 0; i < n; ++i) {
    (*w)[i] = A(order[i], order[i]);
    for (int r = 0; r < n; ++r) sorted[(size_t)i * n + r] = V(r, order[i]);
  }
  *vecs = std::move(sorted);
}

// One-sided Jacobi SVD of an m-by-n matrix with m >= n. Columns of `a` become
// U*S; `vt` accumulates V, and is transposed by the caller.
// Without want_v (the right vectors are not asked for) they are not accumulated and v comes back empty.
void svd(std::vector<double>& a, int m, int n, std::vector<double>* s, std::vector<double>* v, bool want_v = true) {
  auto A = [&](int r, int c) -> double& { return a[(size_t)c * m + r]; };
  v->assign(want_v ? (size_t)n * n : 0, 0.0);
  auto V = [&](int r, int c) -> double& { return (*v)[(size_t)c * n + r]; };
  if (want_v)
    for (int i = 0; i < n; ++i) V(i, i) = 1.0;
  tl_sweeps = vgpu::hostjac::svd_sweeps(a.data(), v->data(), m, n, &tl_residual, vgpu::hostjac::Isa::Auto, want_v);
  s->assign(n, 0.0);
  for (int c = 0; c < n; ++c) {
    double norm = 0.0;
    for (int i = 0; i < m; ++i) norm += A(i, c) * A(i, c);
    (*s)[c] = std::sqrt(norm);
  }
  // LAPACK reports singular values in descending order.
  std::vector<int> order(n);
  for (int i = 0; i < n; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](int x, int y) { return (*s)[x] > (*s)[y]; });
  std::vector<double> a2((size_t)m * n), v2(want_v ? (size_t)n * n : 0), s2(n);
  for (int c = 0; c < n; ++c) {
    const int o = order[c];
    s2[c] = (*s)[o];
    // Fix the sign so the first nonzero component of each left vector is
    // positive: the decomposition is otherwise only unique up to a sign, and a
    // convention makes the result reproducible.
    double sign = 1.0;
    for (int i = 0; i < m; ++i)
      if (std::fabs(A(i, o)) > 1e-12) { sign = A(i, o) < 0 ? -1.0 : 1.0; break; }
    for (int i = 0; i < m; ++i) a2[(size_t)c * m + i] = sign * A(i, o);
    if (want_v)
      for (int i = 0; i < n; ++i) v2[(size_t)c * n + i] = sign * V(i, o);
  }
  a = std::move(a2);
  if (want_v) *v = std::move(v2);
  *s = std::move(s2);
}

int lwork_hint(int n) { return std::max(1, n) * 64; }

}  // namespace

#define VGPU_EXPORT extern "C" __attribute__((visibility("default")))

/* ---- handle ---- */

VGPU_EXPORT cusolverStatus_t cusolverDnCreate(cusolverDnHandle_t* h) {
  if (!h) return CUSOLVER_STATUS_INVALID_VALUE;
  *h = reinterpret_cast<cusolverDnHandle_t>(track(new Handle()));
  if (!quiet())
    std::fprintf(stderr, "[vgpu] cuSOLVER handle created (host-computed dense factorizations)\n");
  return CUSOLVER_STATUS_SUCCESS;
}
VGPU_EXPORT cusolverStatus_t cusolverDnDestroy(cusolverDnHandle_t h) {
  if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;
  untrack(h); delete reinterpret_cast<Handle*>(h);
  return CUSOLVER_STATUS_SUCCESS;
}
VGPU_EXPORT cusolverStatus_t cusolverDnSetStream(cusolverDnHandle_t h, cudaStream_t s) {
  if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;
  reinterpret_cast<Handle*>(h)->stream = s;
  return CUSOLVER_STATUS_SUCCESS;
}
VGPU_EXPORT cusolverStatus_t cusolverDnGetStream(cusolverDnHandle_t h, cudaStream_t* s) {
  if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (s) *s = reinterpret_cast<Handle*>(h)->stream;
  return CUSOLVER_STATUS_SUCCESS;
}
VGPU_EXPORT cusolverStatus_t cusolverGetProperty(libraryPropertyType type, int* v) {
  if (!v) return CUSOLVER_STATUS_INVALID_VALUE;
  switch (type) {
    case MAJOR_VERSION: *v = CUSOLVER_VER_MAJOR; break;
    case MINOR_VERSION: *v = CUSOLVER_VER_MINOR; break;
    case PATCH_LEVEL: *v = CUSOLVER_VER_PATCH; break;
    default: return CUSOLVER_STATUS_INVALID_VALUE;
  }
  return CUSOLVER_STATUS_SUCCESS;
}
VGPU_EXPORT cusolverStatus_t cusolverGetVersion(int* v) {
  if (!v) return CUSOLVER_STATUS_INVALID_VALUE;
  *v = CUSOLVER_VERSION;
  return CUSOLVER_STATUS_SUCCESS;
}

#include "cusolver_r36_flat.inc"   // (round 36 part J5, patch 0174)

/* ---- Cholesky ---- */

#include "vgpu/host_gpu_r37_fwspeed.hpp"   // (round 37 part G, patch 0201)
namespace {
bool r28_potrf(R28Try& t, cusolverDnHandle_t h, cudaDataType type, cublasFillMode_t uplo, int64_t n, void* A, int64_t lda, int* info);   // (cusolver_r28_libs2.inc, below)
bool r28_syev(R28Try& t, cusolverDnHandle_t h, cudaDataType ta, cudaDataType tw, cusolverEigMode_t jobz, cublasFillMode_t uplo, int64_t n, void* A, int64_t lda, void* W, int* info,
              int64_t batch);
}
#define VGPU_POTRF(P, T)                                                                       \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##potrf_bufferSize(                                \
      cusolverDnHandle_t h, cublasFillMode_t, int n, T*, int, int* lwork) {                    \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                     \
    if (lwork) *lwork = lwork_hint(n);                                                         \
    return CUSOLVER_STATUS_SUCCESS;                                                            \
  }                                                                                            \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##potrf(cusolverDnHandle_t h, cublasFillMode_t uplo,\
                                                    int n, T* A, int lda, T* unused5, int unused6, int* info) { \
  VGPU_DEFER_CALL(g_reg, stream_of(h), cusolverDn##P##potrf, h, uplo, n, A, lda, unused5, unused6, info); \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                     \
    if (const cusolverStatus_t bad = refuse(info, {{!known_uplo(uplo), -1}, {n < 0, -2},       \
                                                   {lda < std::max(1, n), -4}}))               \
      return uplo == CUBLAS_FILL_MODE_FULL ? CUSOLVER_STATUS_EXECUTION_FAILED : bad;            \
    R28Try r28; /* (round 37 part G, patch 0201: as cusolverDnXpotrf) */                        \
    if (vgpu::hostgpu::r37fw::parts().solver && r28_potrf(r28, h, sizeof(T) == 8 ? CUDA_R_64F : CUDA_R_32F, uplo, n, A, lda, info)) return CUSOLVER_STATUS_SUCCESS; \
    Mat a;                                                                                     \
    if (!load<T>(A, (size_t)lda * n, &a, lda)) return CUSOLVER_STATUS_EXECUTION_FAILED;        \
    const int rc = potrf_as_card(a, n, uplo == CUBLAS_FILL_MODE_LOWER);                        \
    set_info(info, rc);                                                                        \
    if (!save<T>(A, a.v)) return CUSOLVER_STATUS_EXECUTION_FAILED;                             \
    return CUSOLVER_STATUS_SUCCESS;                                                            \
  }                                                                                            \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##potrs(cusolverDnHandle_t h, cublasFillMode_t uplo,\
                                                    int n, int nrhs, const T* A, int lda, T* B, \
                                                    int ldb, int* info) { \
  VGPU_DEFER_CALL(g_reg, stream_of(h), cusolverDn##P##potrs, h, uplo, n, nrhs, A, lda, B, ldb, info); \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                     \
    if (const cusolverStatus_t bad = refuse(info, {{!known_uplo(uplo), -1}, {n < 0, -2}, {nrhs < 0, -3}, \
                                                   {lda < std::max(1, n), -5},                 \
                                                   {ldb < std::max(1, n), -7}}))               \
      return bad;                                                                              \
    if (n == 0 || nrhs == 0) {                                                                 \
      set_info(info, 0);                                                                       \
      return CUSOLVER_STATUS_SUCCESS;                                                          \
    }                                                                                          \
    R28Try r28; /* (round 36 part J5, patch 0174) */                                            \
    if (r36_potrs<T>(r28, h, uplo, n, nrhs, A, lda, B, ldb, info)) return CUSOLVER_STATUS_SUCCESS; \
    Mat a, b;                                                                                  \
    if (!load<T>(A, (size_t)lda * n, &a, lda) || !load<T>(B, (size_t)ldb * nrhs, &b, ldb))     \
      return CUSOLVER_STATUS_EXECUTION_FAILED;                                                 \
    if (uplo == CUBLAS_FILL_MODE_LOWER) {                                                      \
      trsm_lower(a, b, n, nrhs, false, false);                                                 \
      trsm_lower(a, b, n, nrhs, false, true);                                                  \
    } else {                                                                                   \
      trsm_upper(a, b, n, nrhs, false, true);                                                  \
      trsm_upper(a, b, n, nrhs, false, false);                                                 \
    }                                                                                          \
    set_info(info, 0);                                                                         \
    return save<T>(B, b.v) ? CUSOLVER_STATUS_SUCCESS : CUSOLVER_STATUS_EXECUTION_FAILED;       \
  }
VGPU_POTRF(S, float)
VGPU_POTRF(D, double)

/* ---- LU ---- */

#include "cusolver_r28_libs2.inc"   // (round 28 part Q, patch 0073: r28_getrf, r28_potrf, r28_syev, r28_gesvdj)

#define VGPU_GETRF(P, T)                                                                        \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##getrf_bufferSize(cusolverDnHandle_t h, int m,     \
                                                               int n, T*, int, int* lwork) {    \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                      \
    if (lwork) *lwork = lwork_hint(std::max(m, n));                                             \
    return CUSOLVER_STATUS_SUCCESS;                                                             \
  }                                                                                             \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##getrf(cusolverDnHandle_t h, int m, int n, T* A,   \
                                                    int lda, T* unused5, int* devIpiv, int* info) { \
  VGPU_DEFER_CALL(g_reg, stream_of(h), cusolverDn##P##getrf, h, m, n, A, lda, unused5, devIpiv, info);     \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                      \
    if (m < 0 || n < 0) return CUSOLVER_STATUS_INVALID_VALUE;                                   \
    /* A short lda is LAPACK's argument 4 in info, and the call succeeds (an RTX 3060). */     \
    if (lda < std::max(1, m)) {                                                                 \
      set_info(info, -4);                                                                       \
      return CUSOLVER_STATUS_SUCCESS;                                                           \
    }                                                                                           \
    R28Try r28; /* (round 28 part Q, patch 0073) */                                             \
    if (r28_getrf(r28, h, sizeof(T) == 8 ? 1 : 0, m, n, A, lda, devIpiv, info)) return CUSOLVER_STATUS_SUCCESS; \
    Mat a;                                                                                      \
    if (!load<T>(A, (size_t)lda * n, &a, lda)) return CUSOLVER_STATUS_EXECUTION_FAILED;         \
    std::vector<int> ipiv;                                                                      \
    const int rc = getrf(a, m, n, devIpiv ? &ipiv : nullptr);                                   \
    set_info(info, rc);                                                                         \
    if (devIpiv && !ipiv.empty() &&                                                             \
        cudaMemcpy(devIpiv, ipiv.data(), ipiv.size() * sizeof(int), cudaMemcpyHostToDevice) !=  \
            cudaSuccess)                                                                        \
      return CUSOLVER_STATUS_EXECUTION_FAILED;                                                  \
    return save<T>(A, a.v) ? CUSOLVER_STATUS_SUCCESS : CUSOLVER_STATUS_EXECUTION_FAILED;        \
  }                                                                                             \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##getrs(                                            \
      cusolverDnHandle_t h, cublasOperation_t trans, int n, int nrhs, const T* A, int lda,      \
      const int* devIpiv, T* B, int ldb, int* info) { \
  VGPU_DEFER_CALL(g_reg, stream_of(h), cusolverDn##P##getrs, h, trans, n, nrhs, A, lda, devIpiv, B, ldb, info); \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                      \
    /* Refused without touching info, as an RTX 3060's cuSOLVER does; nothing to solve is a success. */ \
    if ((trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C) || n < 0 ||      \
        nrhs < 0 || lda < std::max(1, n) || ldb < std::max(1, n))                               \
      return CUSOLVER_STATUS_INVALID_VALUE;                                                     \
    if (n == 0 || nrhs == 0) return CUSOLVER_STATUS_SUCCESS;                                    \
    R28Try r28; /* (round 36 part J5, patch 0174) */                                             \
    if (r36_getrs<T>(r28, h, trans, n, nrhs, A, lda, devIpiv, B, ldb, info)) return CUSOLVER_STATUS_SUCCESS; \
    Mat a, b;                                                                                   \
    if (!load<T>(A, (size_t)lda * n, &a, lda) || !load<T>(B, (size_t)ldb * nrhs, &b, ldb))      \
      return CUSOLVER_STATUS_EXECUTION_FAILED;                                                  \
    std::vector<int> ipiv;                                                                      \
    if (devIpiv) {                                                                              \
      ipiv.resize(n);                                                                           \
      if (cudaMemcpy(ipiv.data(), devIpiv, (size_t)n * sizeof(int), cudaMemcpyDeviceToHost) !=  \
          cudaSuccess)                                                                          \
        return CUSOLVER_STATUS_EXECUTION_FAILED;                                                \
    }                                                                                           \
    if (trans == CUBLAS_OP_N) {                                                                 \
      if (!ipiv.empty()) apply_pivots(b, n, nrhs, ipiv, true);                                  \
      trsm_lower(a, b, n, nrhs, true, false);                                                   \
      trsm_upper(a, b, n, nrhs, false, false);                                                  \
    } else {                                                                                    \
      trsm_upper(a, b, n, nrhs, false, true);                                                   \
      trsm_lower(a, b, n, nrhs, true, true);                                                    \
      if (!ipiv.empty()) apply_pivots(b, n, nrhs, ipiv, false);                                 \
    }                                                                                           \
    set_info(info, 0);                                                                          \
    return save<T>(B, b.v) ? CUSOLVER_STATUS_SUCCESS : CUSOLVER_STATUS_EXECUTION_FAILED;        \
  }
VGPU_GETRF(S, float)
VGPU_GETRF(D, double)

/* ---- QR ---- */

#define VGPU_GEQRF(P, T)                                                                        \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##geqrf_bufferSize(cusolverDnHandle_t h, int m,     \
                                                               int n, T*, int, int* lwork) {    \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                      \
    if (lwork) *lwork = lwork_hint(std::max(m, n));                                             \
    return CUSOLVER_STATUS_SUCCESS;                                                             \
  }                                                                                             \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##geqrf(cusolverDnHandle_t h, int m, int n, T* A,   \
                                                    int lda, T* tau, T* unused6, int unused7, int* info) { \
  VGPU_DEFER_CALL(g_reg, stream_of(h), cusolverDn##P##geqrf, h, m, n, A, lda, tau, unused6, unused7, info);      \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                      \
    if (m < 0 || n < 0 || lda < std::max(1, m)) return CUSOLVER_STATUS_INVALID_VALUE;           \
    R28Try r28; /* (round 36 part J5, patch 0174) */                                             \
    if (r36_geqrf<T>(r28, h, m, n, A, lda, tau, info)) return CUSOLVER_STATUS_SUCCESS;           \
    Mat a;                                                                                      \
    if (!load<T>(A, (size_t)lda * n, &a, lda)) return CUSOLVER_STATUS_EXECUTION_FAILED;         \
    std::vector<double> t;                                                                      \
    geqrf(a, m, n, &t);                                                                         \
    set_info(info, 0);                                                                          \
    if (!save<T>(A, a.v) || !save<T>(tau, t)) return CUSOLVER_STATUS_EXECUTION_FAILED;          \
    return CUSOLVER_STATUS_SUCCESS;                                                             \
  }                                                                                             \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##orgqr_bufferSize(                                 \
      cusolverDnHandle_t h, int m, int n, int, const T*, int, const T*, int* lwork) {           \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                      \
    if (lwork) *lwork = lwork_hint(std::max(m, n));                                             \
    return CUSOLVER_STATUS_SUCCESS;                                                             \
  }                                                                                             \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##orgqr(cusolverDnHandle_t h, int m, int n, int k,  \
                                                    T* A, int lda, const T* tau, T* unused7, int unused8,       \
                                                    int* info) { \
  VGPU_DEFER_CALL(g_reg, stream_of(h), cusolverDn##P##orgqr, h, m, n, k, A, lda, tau, unused7, unused8, info); \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                      \
    R28Try r28; /* (round 36 part J5, patch 0174) */                                             \
    if (r36_orgqr<T>(r28, h, m, n, k, A, lda, tau, info)) return CUSOLVER_STATUS_SUCCESS;        \
    Mat a;                                                                                      \
    if (!load<T>(A, (size_t)lda * n, &a, lda)) return CUSOLVER_STATUS_EXECUTION_FAILED;         \
    Mat t;                                                                                      \
    if (!load<T>(tau, (size_t)k, &t, k)) return CUSOLVER_STATUS_EXECUTION_FAILED;               \
    orgqr(a, m, n, k, t.v);                                                                     \
    set_info(info, 0);                                                                          \
    return save<T>(A, a.v) ? CUSOLVER_STATUS_SUCCESS : CUSOLVER_STATUS_EXECUTION_FAILED;        \
  }                                                                                             \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##ormqr_bufferSize(                                 \
      cusolverDnHandle_t h, cublasSideMode_t, cublasOperation_t, int m, int n, int, const T*,   \
      int, const T*, const T*, int, int* lwork) {                                               \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                      \
    if (lwork) *lwork = lwork_hint(std::max(m, n));                                             \
    return CUSOLVER_STATUS_SUCCESS;                                                             \
  }                                                                                             \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##ormqr(                                            \
      cusolverDnHandle_t h, cublasSideMode_t side, cublasOperation_t trans, int m, int n, int k, \
      const T* A, int lda, const T* tau, T* C, int ldc, T* unused11, int unused12, int* info) { \
  VGPU_DEFER_CALL(g_reg, stream_of(h), cusolverDn##P##ormqr, h, side, trans, m, n, k, A, lda, tau, C, ldc, unused11, unused12, info); \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                      \
    R28Try r28; /* (round 36 part J5, patch 0174) */                                             \
    if (r36_ormqr<T>(r28, h, side, trans, m, n, k, A, lda, tau, C, ldc, info)) return CUSOLVER_STATUS_SUCCESS; \
    const int arows = side == CUBLAS_SIDE_LEFT ? m : n;                                         \
    Mat a, c, t;                                                                                \
    if (!load<T>(A, (size_t)lda * k, &a, lda) || !load<T>(C, (size_t)ldc * n, &c, ldc) ||       \
        !load<T>(tau, (size_t)k, &t, k))                                                        \
      return CUSOLVER_STATUS_EXECUTION_FAILED;                                                  \
    (void)arows;                                                                                \
    ormqr(a, c, m, n, k, t.v, side == CUBLAS_SIDE_LEFT, trans != CUBLAS_OP_N);                  \
    set_info(info, 0);                                                                          \
    return save<T>(C, c.v) ? CUSOLVER_STATUS_SUCCESS : CUSOLVER_STATUS_EXECUTION_FAILED;        \
  }
VGPU_GEQRF(S, float)
VGPU_GEQRF(D, double)

/* ---- symmetric eigenproblem ---- */

#define VGPU_SYEVD(P, T)                                                                        \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##syevd_bufferSize(                                 \
      cusolverDnHandle_t h, cusolverEigMode_t, cublasFillMode_t, int n, const T*, int,          \
      const T*, int* lwork) {                                                                   \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                      \
    if (lwork) *lwork = lwork_hint(n);                                                          \
    return CUSOLVER_STATUS_SUCCESS;                                                             \
  }                                                                                             \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##syevd(                                            \
      cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, T* A, int lda, \
      T* W, T* unused7, int unused8, int* info) { \
  VGPU_REFUSE_CALL(stream_of(h), CUSOLVER_STATUS_INTERNAL_ERROR, cusolverDn##P##syevd, h, jobz, uplo, n, A, lda, W, unused7, unused8, info); \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                      \
    if (const cusolverStatus_t bad = refuse(info, {{jobz != CUSOLVER_EIG_MODE_NOVECTOR &&       \
                                                        jobz != CUSOLVER_EIG_MODE_VECTOR, -1}, \
                                                   {!known_uplo(uplo), -2}, {n < 0, -3},       \
                                                   {lda < std::max(1, n), -5}}))               \
      return bad;                                                                               \
    R28Try r28; /* (round 36 part J5, patch 0174) */                                             \
    if (r36_syevd<T>(r28, h, jobz, uplo, n, A, lda, W, info)) return CUSOLVER_STATUS_SUCCESS;    \
    Mat a;                                                                                      \
    if (!load<T>(A, (size_t)lda * n, &a, lda)) return CUSOLVER_STATUS_EXECUTION_FAILED;         \
    /* Only one triangle is meaningful; mirror it so the solver sees a full     \
       symmetric matrix. */                                                                     \
    std::vector<double> full((size_t)n * n);                                                    \
    for (int c = 0; c < n; ++c)                                                                 \
      for (int r = 0; r < n; ++r) {                                                             \
        const bool take = uplo == CUBLAS_FILL_MODE_LOWER ? r >= c : r <= c;                     \
        full[(size_t)c * n + r] = take ? a(r, c) : a(c, r);                                     \
      }                                                                                         \
    std::vector<double> w, v;                                                                   \
    syev(full, n, &w, &v, jobz == CUSOLVER_EIG_MODE_VECTOR);                                    \
    set_info(info, 0);                                                                          \
    if (!save<T>(W, w)) return CUSOLVER_STATUS_EXECUTION_FAILED;                                \
    if (jobz == CUSOLVER_EIG_MODE_VECTOR) {                                                     \
      for (int c = 0; c < n; ++c)                                                               \
        for (int r = 0; r < n; ++r) a(r, c) = v[(size_t)c * n + r];                             \
      if (!save<T>(A, a.v)) return CUSOLVER_STATUS_EXECUTION_FAILED;                            \
    }                                                                                           \
    return CUSOLVER_STATUS_SUCCESS;                                                             \
  }
VGPU_SYEVD(S, float)
VGPU_SYEVD(D, double)

/* ---- SVD ---- */

#define VGPU_GESVD(P, T)                                                                        \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##gesvd_bufferSize(cusolverDnHandle_t h, int m,     \
                                                               int n, int* lwork) {             \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                      \
    if (lwork) *lwork = lwork_hint(std::max(m, n));                                             \
    return CUSOLVER_STATUS_SUCCESS;                                                             \
  }                                                                                             \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##gesvd(                                            \
      cusolverDnHandle_t h, signed char jobu, signed char jobvt, int m, int n, T* A, int lda,   \
      T* S, T* U, int ldu, T* VT, int ldvt, T* unused12, int unused13, T* unused14, int* info) { \
  VGPU_REFUSE_CALL(stream_of(h), CUSOLVER_STATUS_INTERNAL_ERROR, cusolverDn##P##gesvd, h, jobu, jobvt, m, n, A, lda, S, U, ldu, VT, ldvt, unused12, unused13, unused14, info); \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                      \
    /* LAPACK's jobs, upper case only, and not both 'O' (an RTX 3060: info -1 or -2). */        \
    const auto job = [](signed char j) { return j == 'A' || j == 'S' || j == 'O' || j == 'N'; }; \
    if (const cusolverStatus_t bad = refuse(info, {{!job(jobu), -1},                            \
                                                   {!job(jobvt) || (jobu == 'O' && jobvt == 'O'), -2}})) \
      return bad;                                                                               \
    /* cuSOLVER's gesvd requires m >= n: an invalid value, with info 0, as on an RTX 3060. */   \
    if (m < n) {                                                                                \
      set_info(info, 0);                                                                        \
      return CUSOLVER_STATUS_INVALID_VALUE;                                                     \
    }                                                                                           \
    if (const cusolverStatus_t bad = refuse(info, {{n < 0, -4}, {lda < std::max(1, m), -6}}))   \
      return bad;                                                                               \
    R28Try r28; /* (round 36 part J5, patch 0174) */                                             \
    if (r36_gesvd<T>(r28, h, jobu, jobvt, m, n, A, lda, S, U, ldu, VT, ldvt, info)) return CUSOLVER_STATUS_SUCCESS; \
    Mat a;                                                                                      \
    if (!load<T>(A, (size_t)lda * n, &a, lda)) return CUSOLVER_STATUS_EXECUTION_FAILED;         \
    std::vector<double> packed((size_t)m * n);                                                  \
    for (int c = 0; c < n; ++c)                                                                 \
      for (int r = 0; r < m; ++r) packed[(size_t)c * m + r] = a(r, c);                          \
    std::vector<double> s, v;                                                                   \
    svd(packed, m, n, &s, &v, jobvt == 'O' || (VT && jobvt != 'N'));                            \
    set_info(info, 0);                                                                          \
    if (!save<T>(S, s)) return CUSOLVER_STATUS_EXECUTION_FAILED;                                \
    /* jobu 'O': the n left vectors overwrite A's columns; jobvt 'O': V^T overwrites A's first \
       n rows. Nothing else of A is defined afterwards, as LAPACK says. */                      \
    if (jobu == 'O' || jobvt == 'O') {                                                          \
      Mat out;                                                                                  \
      out.v.assign((size_t)lda * n, 0.0);                                                       \
      for (int c = 0; c < n; ++c) {                                                             \
        const double sc = s[c] > 0 ? 1.0 / s[c] : 0.0;                                          \
        for (int r = 0; r < m; ++r)                                                             \
          out.v[(size_t)c * lda + r] = jobu == 'O' ? packed[(size_t)c * m + r] * sc             \
                                                   : r < n ? v[(size_t)r * n + c] : 0.0;        \
      }                                                                                         \
      if (!save<T>(A, out.v)) return CUSOLVER_STATUS_EXECUTION_FAILED;                          \
    }                                                                                           \
    if (U && jobu != 'N' && jobu != 'O') {                                                      \
      const int ucols = jobu == 'A' ? m : n;                                                    \
      std::vector<double> u((size_t)ldu * ucols, 0.0);                                          \
      for (int c = 0; c < std::min(n, ucols); ++c) {                                            \
        const double sc = s[c] > 0 ? 1.0 / s[c] : 0.0;                                          \
        for (int r = 0; r < m; ++r) u[(size_t)c * ldu + r] = packed[(size_t)c * m + r] * sc;    \
      }                                                                                         \
      if (!save<T>(U, u)) return CUSOLVER_STATUS_EXECUTION_FAILED;                              \
    }                                                                                           \
    if (VT && jobvt != 'N' && jobvt != 'O') {                                                   \
      const int vrows = jobvt == 'A' ? n : n;                                                   \
      std::vector<double> vt((size_t)ldvt * n, 0.0);                                            \
      for (int c = 0; c < n; ++c)                                                               \
        for (int r = 0; r < vrows; ++r) vt[(size_t)c * ldvt + r] = v[(size_t)r * n + c];        \
      if (!save<T>(VT, vt)) return CUSOLVER_STATUS_EXECUTION_FAILED;                            \
    }                                                                                           \
    return CUSOLVER_STATUS_SUCCESS;                                                             \
  }
VGPU_GESVD(S, float)
VGPU_GESVD(D, double)

/* ---- the 64-bit generic API (cusolverDnX*), Jacobi SVD and eigensolvers,
        batched Cholesky: what PyTorch's torch.linalg calls ----
   The 64-bit forms take the element type as a cudaDataType; real float and
   double are supported, and the complex types are refused with
   CUSOLVER_STATUS_NOT_SUPPORTED. The algorithms are the ones above. Jacobi
   SVD and eigensolvers return what the one-sided Jacobi and the symmetric
   solver here compute, which converge to the same decompositions; their
   tolerance and sweep settings are accepted and have nothing to tune. */

namespace {

struct Params { int dummy = 0; };
// The Jacobi settings, and what the last call that used them did (gesvdj,
// syevj, sygvj; a batched call marks them so the getters refuse, as
// NVIDIA's documents).
struct JacobiInfo {
  double tol = 0;
  int sweeps = 100;
  int sort = 1;
  double residual = 0;
  int executed = 0;
  bool batched = false;
};
template <class I> void jacobi_note(I info, bool batched) {
  if (!known(info)) return;
  auto* j = reinterpret_cast<JacobiInfo*>(info);
  j->batched = batched;
  j->executed = std::max(1, std::max(tl_sweeps, vgpu_la::tl_sweeps));
  j->residual = std::max(tl_residual, vgpu_la::tl_residual);
  tl_sweeps = vgpu_la::tl_sweeps = 0;
  tl_residual = vgpu_la::tl_residual = 0;
}

// Runs body<T> for a real element type named by a cudaDataType.
template <class F>
cusolverStatus_t by_type(cudaDataType t, F&& body) {
  if (t == CUDA_R_32F) return body(float{});
  if (t == CUDA_R_64F) return body(double{});
  return CUSOLVER_STATUS_NOT_SUPPORTED;
}

// Extends the first k orthonormal columns of the column-major m x m matrix Q
// to a full orthonormal basis, by Gram-Schmidt against the standard basis --
// what a full U or V needs past the matrix's rank.
void complete_basis(std::vector<double>& Q, int m, int k) {
  int filled = k;
  for (int e = 0; e < m && filled < m; ++e) {
    std::vector<double> x(m, 0.0);
    x[e] = 1.0;
    for (int pass = 0; pass < 2; ++pass)
      for (int c = 0; c < filled; ++c) {
        double d = 0;
        for (int i = 0; i < m; ++i) d += Q[(size_t)c * m + i] * x[i];
        for (int i = 0; i < m; ++i) x[i] -= d * Q[(size_t)c * m + i];
      }
    double nrm = 0;
    for (double t : x) nrm += t * t;
    nrm = std::sqrt(nrm);
    if (nrm < 1e-8) continue;
    for (int i = 0; i < m; ++i) Q[(size_t)filled * m + i] = x[i] / nrm;
    ++filled;
  }
}

// The SVD of a column-major m x n matrix of any shape: S (k = min(m, n)
// values, descending), U (m x ucols) and V (n x vcols), each column-major and
// packed, with ucols/vcols = k (economy) or m/n (full). A zero singular value's
// vector, and every column past k, completes an orthonormal basis.
// With vectors false only S is made (and U and V come back empty): the rotations do not depend on the vectors, and the basis
// completion is only for them.
void svd_any(const Mat& a, int m, int n, bool full, std::vector<double>* S, std::vector<double>* U,
             std::vector<double>* V, bool vectors = true) {
  const bool wide = m < n;
  const int r = wide ? n : m, c = wide ? m : n;   // factor the tall one: r >= c
  std::vector<double> t((size_t)r * c), s, v;
  for (int j = 0; j < c; ++j)
    for (int i = 0; i < r; ++i) t[(size_t)j * r + i] = wide ? a(j, i) : a(i, j);
  svd(t, r, c, &s, &v, vectors);   // t becomes (left vectors x s), v is c x c
  if (!vectors) {
    S->assign(s.begin(), s.begin() + c);
    U->clear();
    V->clear();
    return;
  }
  std::vector<double> L((size_t)r * r, 0.0), R((size_t)c * c, 0.0);
  int good = 0;
  for (int j = 0; j < c; ++j) {
    if (s[j] <= 1e-300) break;
    for (int i = 0; i < r; ++i) L[(size_t)j * r + i] = t[(size_t)j * r + i] / s[j];
    ++good;
  }
  complete_basis(L, r, good);
  R = v;
  const int k = c;
  *S = std::vector<double>(s.begin(), s.begin() + k);
  // For a wide matrix the roles swap: A = R S L^T.
  const std::vector<double>& Umat = wide ? R : L;
  const std::vector<double>& Vmat = wide ? L : R;
  const int ucols = full ? m : k, vcols = full ? n : k;
  U->assign((size_t)m * ucols, 0.0);
  V->assign((size_t)n * vcols, 0.0);
  for (int j = 0; j < ucols; ++j)
    for (int i = 0; i < m; ++i) (*U)[(size_t)j * m + i] = Umat[(size_t)j * m + i];
  for (int j = 0; j < vcols; ++j)
    for (int i = 0; i < n; ++i) (*V)[(size_t)j * n + i] = Vmat[(size_t)j * n + i];
}

// Writes a packed column-major rows x cols matrix into device memory with a
// leading dimension.
template <class T> bool save_ld(void* dev, const std::vector<double>& packed, int rows, int cols, int ld) {
  std::vector<double> out((size_t)ld * cols, 0.0);
  if (cols > 0) {
    // Keep what the caller had between rows and ld.
    Mat keep;
    if (!load<T>(dev, (size_t)ld * cols, &keep, ld)) return false;
    out = keep.v;
  }
  for (int j = 0; j < cols; ++j)
    for (int i = 0; i < rows; ++i) out[(size_t)j * ld + i] = packed[(size_t)j * rows + i];
  return save<T>(dev, out);
}

// The symmetric matrix one triangle of A holds, as the solver needs it.
std::vector<double> symmetric(const Mat& a, int n, cublasFillMode_t uplo) {
  std::vector<double> full((size_t)n * n);
  for (int c = 0; c < n; ++c)
    for (int r = 0; r < n; ++r) {
      const bool take = uplo == CUBLAS_FILL_MODE_LOWER ? r >= c : r <= c;
      full[(size_t)c * n + r] = take ? a(r, c) : a(c, r);
    }
  return full;
}

template <class T>
cusolverStatus_t eig_into(void* A, int64_t n, int64_t lda, void* W, cusolverEigMode_t jobz, cublasFillMode_t uplo,
                          int* info) {
  Mat a;
  if (!load<T>(A, (size_t)lda * n, &a, (int)lda)) return CUSOLVER_STATUS_EXECUTION_FAILED;
  std::vector<double> full = symmetric(a, (int)n, uplo), w, v;
  syev(full, (int)n, &w, &v, jobz == CUSOLVER_EIG_MODE_VECTOR);
  set_info(info, 0);
  if (!save<T>(W, w)) return CUSOLVER_STATUS_EXECUTION_FAILED;
  if (jobz == CUSOLVER_EIG_MODE_VECTOR) {
    for (int c = 0; c < n; ++c)
      for (int r = 0; r < n; ++r) a(r, c) = v[(size_t)c * n + r];
    if (!save<T>(A, a.v)) return CUSOLVER_STATUS_EXECUTION_FAILED;
  }
  return CUSOLVER_STATUS_SUCCESS;
}

template <class T>
cusolverStatus_t svd_into(cusolverEigMode_t jobz, bool full, int m, int n, const void* A, int lda, void* S, void* U,
                          int ldu, void* V, int ldv, int* info) {
  Mat a;
  if (!load<T>(A, (size_t)lda * n, &a, lda)) return CUSOLVER_STATUS_EXECUTION_FAILED;
  std::vector<double> s, u, v;
  svd_any(a, m, n, full, &s, &u, &v, jobz == CUSOLVER_EIG_MODE_VECTOR);
  set_info(info, 0);
  if (!save<T>(S, s)) return CUSOLVER_STATUS_EXECUTION_FAILED;
  if (jobz == CUSOLVER_EIG_MODE_VECTOR) {
    const int k = std::min(m, n);
    if (U && !save_ld<T>(U, u, m, full ? m : k, ldu)) return CUSOLVER_STATUS_EXECUTION_FAILED;
    if (V && !save_ld<T>(V, v, n, full ? n : k, ldv)) return CUSOLVER_STATUS_EXECUTION_FAILED;
  }
  return CUSOLVER_STATUS_SUCCESS;
}

// A device array of device pointers, as the batched forms take.
template <class T> std::vector<T*> pointers(T* const* dev_array, int count) {
  std::vector<T*> h(count > 0 ? count : 0);
  if (count > 0) cudaMemcpy(h.data(), dev_array, count * sizeof(T*), cudaMemcpyDeviceToHost);
  return h;
}

}  // namespace

#include "cusolver_complex.inc"

VGPU_EXPORT cusolverStatus_t cusolverDnCreateParams(cusolverDnParams_t* p) {
  if (!p) return CUSOLVER_STATUS_INVALID_VALUE;
  *p = reinterpret_cast<cusolverDnParams_t>(track(new Params()));
  return CUSOLVER_STATUS_SUCCESS;
}
VGPU_EXPORT cusolverStatus_t cusolverDnDestroyParams(cusolverDnParams_t p) {
  if (!known(p)) return CUSOLVER_STATUS_INVALID_VALUE;
  untrack(p);
  delete reinterpret_cast<Params*>(p);
  return CUSOLVER_STATUS_SUCCESS;
}
// One algorithm each here, so the choice has nothing to select. The functions are GETRF and POTRF and the algorithms
// ALG_0..ALG_2; anything else is an invalid value (an RTX 3060's cuSOLVER 13.0).
VGPU_EXPORT cusolverStatus_t cusolverDnSetAdvOptions(cusolverDnParams_t p, cusolverDnFunction_t fn, cusolverAlgMode_t alg) {
  if (!known(p)) return CUSOLVER_STATUS_INVALID_VALUE;
  if ((fn != CUSOLVERDN_GETRF && fn != CUSOLVERDN_POTRF) ||
      (alg != CUSOLVER_ALG_0 && alg != CUSOLVER_ALG_1 && alg != CUSOLVER_ALG_2))
    return CUSOLVER_STATUS_INVALID_VALUE;
  return CUSOLVER_STATUS_SUCCESS;
}

static size_t x_workspace(int64_t n) { return (size_t)std::max<int64_t>(1, n) * 64 * sizeof(double); }

VGPU_EXPORT cusolverStatus_t cusolverDnXpotrf_bufferSize(cusolverDnHandle_t h, cusolverDnParams_t, cublasFillMode_t,
                                                         int64_t n, cudaDataType, const void*, int64_t, cudaDataType,
                                                         size_t* dev, size_t* host) {
  if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (dev) *dev = x_workspace(n);
  if (host) *host = 0;
  return CUSOLVER_STATUS_SUCCESS;
}
VGPU_EXPORT cusolverStatus_t cusolverDnXpotrf(cusolverDnHandle_t h, cusolverDnParams_t unused1, cublasFillMode_t uplo,
                                              int64_t n, cudaDataType type, void* A, int64_t lda, cudaDataType unused7, void* unused8,
                                              size_t unused9, void* unused10, size_t unused11, int* info) {
  VGPU_DEFER_CALL(g_reg, stream_of(h), cusolverDnXpotrf, h, unused1, uplo, n, type, A, lda, unused7, unused8, unused9, unused10, unused11, info);
  if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (n < 0 || lda < std::max<int64_t>(1, n)) return CUSOLVER_STATUS_INVALID_VALUE;
  if (is_complex(type))
    return by_ctype(type, [&](auto t) {
      return c_potrf<decltype(t)>(A, (int)n, (int)lda, uplo == CUBLAS_FILL_MODE_LOWER, info);
    });
  R28Try r28;   // (round 28 part Q, patch 0073)
  if (r28_potrf(r28, h, type, uplo, n, A, lda, info)) return CUSOLVER_STATUS_SUCCESS;
  return by_type(type, [&](auto t) {
    using T = decltype(t);
    Mat a;
    if (!load<T>(A, (size_t)lda * n, &a, (int)lda)) return CUSOLVER_STATUS_EXECUTION_FAILED;
    const int rc = potrf_as_card(a, (int)n, uplo == CUBLAS_FILL_MODE_LOWER);
    set_info(info, rc);
    if (!save<T>(A, a.v)) return CUSOLVER_STATUS_EXECUTION_FAILED;
    return CUSOLVER_STATUS_SUCCESS;
  });
}
VGPU_EXPORT cusolverStatus_t cusolverDnXpotrs(cusolverDnHandle_t h, cusolverDnParams_t unused1, cublasFillMode_t uplo,
                                              int64_t n, int64_t nrhs, cudaDataType ta, const void* A, int64_t lda,
                                              cudaDataType tb, void* B, int64_t ldb, int* info) {
  VGPU_DEFER_CALL(g_reg, stream_of(h), cusolverDnXpotrs, h, unused1, uplo, n, nrhs, ta, A, lda, tb, B, ldb, info);
  if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (ta != tb) return CUSOLVER_STATUS_NOT_SUPPORTED;
  R28Try r28;   // (round 36 part J5, patch 0174)
  if (ta == CUDA_R_32F ? r36_xpotrs<float>(r28, h, uplo, n, nrhs, ta, A, lda, B, ldb, info) : ta == CUDA_R_64F ? r36_xpotrs<double>(r28, h, uplo, n, nrhs, ta, A, lda, B, ldb, info)
      : ta == CUDA_C_32F ? r36_xpotrs<cuComplex>(r28, h, uplo, n, nrhs, ta, A, lda, B, ldb, info) : ta == CUDA_C_64F && r36_xpotrs<cuDoubleComplex>(r28, h, uplo, n, nrhs, ta, A, lda, B, ldb, info))
    return CUSOLVER_STATUS_SUCCESS;
  if (is_complex(ta))
    return by_ctype(ta, [&](auto t) {
      return c_potrs<decltype(t)>(A, (int)n, (int)lda, uplo == CUBLAS_FILL_MODE_LOWER, B, (int)nrhs, (int)ldb, info);
    });
  return by_type(ta, [&](auto t) {
    using T = decltype(t);
    Mat a, b;
    if (!load<T>(A, (size_t)lda * n, &a, (int)lda) || !load<T>(B, (size_t)ldb * nrhs, &b, (int)ldb))
      return CUSOLVER_STATUS_EXECUTION_FAILED;
    if (uplo == CUBLAS_FILL_MODE_LOWER) {
      trsm_lower(a, b, (int)n, (int)nrhs, false, false);
      trsm_lower(a, b, (int)n, (int)nrhs, false, true);
    } else {
      trsm_upper(a, b, (int)n, (int)nrhs, false, true);
      trsm_upper(a, b, (int)n, (int)nrhs, false, false);
    }
    set_info(info, 0);
    return save<T>(B, b.v) ? CUSOLVER_STATUS_SUCCESS : CUSOLVER_STATUS_EXECUTION_FAILED;
  });
}

VGPU_EXPORT cusolverStatus_t cusolverDnXgeqrf_bufferSize(cusolverDnHandle_t h, cusolverDnParams_t, int64_t m,
                                                         int64_t n, cudaDataType, const void*, int64_t, cudaDataType,
                                                         const void*, cudaDataType, size_t* dev, size_t* host) {
  if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (dev) *dev = x_workspace(std::max(m, n));
  if (host) *host = 0;
  return CUSOLVER_STATUS_SUCCESS;
}
VGPU_EXPORT cusolverStatus_t cusolverDnXgeqrf(cusolverDnHandle_t h, cusolverDnParams_t unused1, int64_t m, int64_t n,
                                              cudaDataType ta, void* A, int64_t lda, cudaDataType ttau, void* tau,
                                              cudaDataType unused9, void* unused10, size_t unused11, void* unused12, size_t unused13, int* info) {
  VGPU_DEFER_CALL(g_reg, stream_of(h), cusolverDnXgeqrf, h, unused1, m, n, ta, A, lda, ttau, tau, unused9, unused10, unused11, unused12, unused13, info);
  if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (m < 0 || n < 0 || lda < std::max<int64_t>(1, m)) return CUSOLVER_STATUS_INVALID_VALUE;
  if (ta != ttau) return CUSOLVER_STATUS_NOT_SUPPORTED;
  R28Try r28;   // (round 36 part J5, patch 0174)
  if (ta == CUDA_R_32F ? r36_xgeqrf<float>(r28, h, m, n, ta, A, lda, tau, info) : ta == CUDA_R_64F ? r36_xgeqrf<double>(r28, h, m, n, ta, A, lda, tau, info)
      : ta == CUDA_C_32F ? r36_xgeqrf<cuComplex>(r28, h, m, n, ta, A, lda, tau, info) : ta == CUDA_C_64F && r36_xgeqrf<cuDoubleComplex>(r28, h, m, n, ta, A, lda, tau, info))
    return CUSOLVER_STATUS_SUCCESS;
  if (is_complex(ta))
    return by_ctype(ta, [&](auto t) { return c_geqrf<decltype(t)>(A, (int)m, (int)n, (int)lda, tau, info); });
  return by_type(ta, [&](auto t) {
    using T = decltype(t);
    Mat a;
    if (!load<T>(A, (size_t)lda * n, &a, (int)lda)) return CUSOLVER_STATUS_EXECUTION_FAILED;
    std::vector<double> tv;
    geqrf(a, (int)m, (int)n, &tv);
    set_info(info, 0);
    if (!save<T>(A, a.v) || !save<T>(tau, tv)) return CUSOLVER_STATUS_EXECUTION_FAILED;
    return CUSOLVER_STATUS_SUCCESS;
  });
}

VGPU_EXPORT cusolverStatus_t cusolverDnXsyevd_bufferSize(cusolverDnHandle_t h, cusolverDnParams_t, cusolverEigMode_t,
                                                         cublasFillMode_t, int64_t n, cudaDataType, const void*,
                                                         int64_t, cudaDataType, const void*, cudaDataType,
                                                         size_t* dev, size_t* host) {
  if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (dev) *dev = x_workspace(n);
  if (host) *host = 0;
  return CUSOLVER_STATUS_SUCCESS;
}
VGPU_EXPORT cusolverStatus_t cusolverDnXsyevd(cusolverDnHandle_t h, cusolverDnParams_t unused1, cusolverEigMode_t jobz,
                                              cublasFillMode_t uplo, int64_t n, cudaDataType ta, void* A, int64_t lda,
                                              cudaDataType tw, void* W, cudaDataType unused10, void* unused11, size_t unused12, void* unused13, size_t unused14,
                                              int* info) {
  VGPU_REFUSE_CALL(stream_of(h), CUSOLVER_STATUS_INTERNAL_ERROR, cusolverDnXsyevd, h, unused1, jobz, uplo, n, ta, A, lda, tw, W, unused10, unused11, unused12, unused13, unused14, info);
  if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (n < 0 || lda < std::max<int64_t>(1, n)) return CUSOLVER_STATUS_INVALID_VALUE;
  // A complex (Hermitian) matrix has real eigenvalues, of its precision.
  if (is_complex(ta)) {
    if (tw != (ta == CUDA_C_32F ? CUDA_R_32F : CUDA_R_64F)) return CUSOLVER_STATUS_NOT_SUPPORTED;
    return by_ctype(ta, [&](auto t) { return c_heev<decltype(t)>(A, (int)n, (int)lda, W, jobz, uplo, info); });
  }
  if (ta != tw) return CUSOLVER_STATUS_NOT_SUPPORTED;
  R28Try r28;   // (patch 0201: on the card, as cusolverDnXsyevBatched is)
  if (vgpu::hostgpu::r37fw::parts().solver && r28_syev(r28, h, ta, tw, jobz, uplo, n, A, lda, W, info, 1)) return CUSOLVER_STATUS_SUCCESS;
  return by_type(ta, [&](auto t) { return eig_into<decltype(t)>(A, n, lda, W, jobz, uplo, info); });
}

/* Jacobi SVD */
VGPU_EXPORT cusolverStatus_t cusolverDnCreateGesvdjInfo(gesvdjInfo_t* info) {
  if (!info) return CUSOLVER_STATUS_INVALID_VALUE;
  *info = reinterpret_cast<gesvdjInfo_t>(track(new JacobiInfo()));
  return CUSOLVER_STATUS_SUCCESS;
}
VGPU_EXPORT cusolverStatus_t cusolverDnDestroyGesvdjInfo(gesvdjInfo_t info) {
  if (!known(info)) return CUSOLVER_STATUS_INVALID_VALUE;
  untrack(info);
  delete reinterpret_cast<JacobiInfo*>(info);
  return CUSOLVER_STATUS_SUCCESS;
}
VGPU_EXPORT cusolverStatus_t cusolverDnXgesvdjSetTolerance(gesvdjInfo_t info, double tol) {
  if (!known(info)) return CUSOLVER_STATUS_INVALID_VALUE;
  reinterpret_cast<JacobiInfo*>(info)->tol = tol;
  return CUSOLVER_STATUS_SUCCESS;
}
VGPU_EXPORT cusolverStatus_t cusolverDnXgesvdjSetMaxSweeps(gesvdjInfo_t info, int sweeps) {
  if (!known(info)) return CUSOLVER_STATUS_INVALID_VALUE;
  reinterpret_cast<JacobiInfo*>(info)->sweeps = sweeps;
  return CUSOLVER_STATUS_SUCCESS;
}
// Singular values come back sorted, descending, either way.
VGPU_EXPORT cusolverStatus_t cusolverDnXgesvdjSetSortEig(gesvdjInfo_t info, int sort) {
  if (!known(info)) return CUSOLVER_STATUS_INVALID_VALUE;
  reinterpret_cast<JacobiInfo*>(info)->sort = sort;
  return CUSOLVER_STATUS_SUCCESS;
}

#define VGPU_JACOBI(P, T)                                                                                            \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##gesvdj_bufferSize(cusolverDnHandle_t h, cusolverEigMode_t, int, int m, \
                                                                int n, const T*, int, const T*, const T*, int,       \
                                                                const T*, int, int* lwork, gesvdjInfo_t) {           \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                           \
    if (lwork) *lwork = lwork_hint(std::max(m, n));                                                                  \
    return CUSOLVER_STATUS_SUCCESS;                                                                                  \
  }                                                                                                                  \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##gesvdj(cusolverDnHandle_t h, cusolverEigMode_t jobz, int econ, int m,  \
                                                     int n, T* A, int lda, T* S, T* U, int ldu, T* V, int ldv, T* unused12,   \
                                                     int unused13, int* info, gesvdjInfo_t jp) { \
  VGPU_DEFER_CALL(g_reg, stream_of(h), cusolverDn##P##gesvdj, h, jobz, econ, m, n, A, lda, S, U, ldu, V, ldv, unused12, unused13, info, jp); \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                           \
    if (m < 0 || n < 0 || lda < std::max(1, m)) return CUSOLVER_STATUS_INVALID_VALUE;                                \
    R28Try r28; /* (round 28 part Q, patch 0073) */                                                                  \
    if (known(jp) && r28_gesvdj(r28, h, sizeof(T) == 8 ? 1 : 0, jobz, econ, m, n, A, lda, S, U, ldu, V, ldv, info,   \
                                reinterpret_cast<const JacobiInfo*>(jp)->sweeps, reinterpret_cast<const JacobiInfo*>(jp)->tol)) { \
      jacobi_note(jp, false);                                                                                        \
      return CUSOLVER_STATUS_SUCCESS;                                                                                \
    }                                                                                                                \
    const cusolverStatus_t st = svd_into<T>(jobz, !econ, m, n, A, lda, S, U, ldu, V, ldv, info);                     \
    jacobi_note(jp, false);                                                                                          \
    return st;                                                                                                       \
  }                                                                                                                  \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##gesvdjBatched_bufferSize(                                              \
      cusolverDnHandle_t h, cusolverEigMode_t, int m, int n, const T*, int, const T*, const T*, int, const T*, int,  \
      int* lwork, gesvdjInfo_t, int) {                                                                               \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                           \
    if (lwork) *lwork = lwork_hint(std::max(m, n));                                                                  \
    return CUSOLVER_STATUS_SUCCESS;                                                                                  \
  }                                                                                                                  \
  /* Each matrix at A + b * lda * n; full U (m x m) and V (n x n) per matrix, as the batched form computes. */     \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##gesvdjBatched(cusolverDnHandle_t h, cusolverEigMode_t jobz, int m,     \
                                                            int n, T* A, int lda, T* S, T* U, int ldu, T* V, int ldv, \
                                                            T* unused11, int unused12, int* info, gesvdjInfo_t jp, int batch) { \
  VGPU_DEFER_CALL(g_reg, stream_of(h), cusolverDn##P##gesvdjBatched, h, jobz, m, n, A, lda, S, U, ldu, V, ldv, unused11, unused12, info, jp, batch);        \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                           \
    if (m < 0 || n < 0 || batch < 0 || lda < std::max(1, m)) return CUSOLVER_STATUS_INVALID_VALUE;                   \
    jacobi_note(jp, true);                                                                                           \
    R28Try r28; /* (round 36 part J5, patch 0174) */                                                                                             \
    if (known(jp) && r36_gesvdj_batched<T>(r28, h, jobz, m, n, A, lda, S, U, ldu, V, ldv, info, reinterpret_cast<const JacobiInfo*>(jp)->tol,    \
                                           reinterpret_cast<const JacobiInfo*>(jp)->sweeps, reinterpret_cast<const JacobiInfo*>(jp)->sort, batch)) return CUSOLVER_STATUS_SUCCESS; \
    const int k = std::min(m, n);                                                                                    \
    for (int b = 0; b < batch; ++b) {                                                                                \
      const cusolverStatus_t st = svd_into<T>(jobz, true, m, n, A + (size_t)b * lda * n, lda, S + (size_t)b * k,     \
                                              U ? U + (size_t)b * ldu * m : nullptr, ldu,                            \
                                              V ? V + (size_t)b * ldv * n : nullptr, ldv, info ? info + b : nullptr);\
      if (st != CUSOLVER_STATUS_SUCCESS) return st;                                                                  \
    }                                                                                                                \
    return CUSOLVER_STATUS_SUCCESS;                                                                                  \
  }                                                                                                                  \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##gesvdaStridedBatched_bufferSize(                                       \
      cusolverDnHandle_t h, cusolverEigMode_t, int, int m, int n, const T*, int, long long, const T*, long long,     \
      const T*, int, long long, const T*, int, long long, int* lwork, int) {                                         \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                           \
    if (lwork) *lwork = lwork_hint(std::max(m, n));                                                                  \
    return CUSOLVER_STATUS_SUCCESS;                                                                                  \
  }                                                                                                                  \
  /* The leading `rank` singular triplets of each tall matrix; the residual's norm is reported as zero, since the   \
     decomposition here is not approximate. */                                                                      \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##gesvdaStridedBatched(                                                  \
      cusolverDnHandle_t h, cusolverEigMode_t jobz, int rank, int m, int n, const T* A, int lda, long long sA, T* S, \
      long long sS, T* U, int ldu, long long sU, T* V, int ldv, long long sV, T* unused16, int unused17, int* info, double* nrm,       \
      int batch) { \
  VGPU_REFUSE_CALL(stream_of(h), CUSOLVER_STATUS_INTERNAL_ERROR, cusolverDn##P##gesvdaStridedBatched, h, jobz, rank, m, n, A, lda, sA, S, sS, U, ldu, sU, V, ldv, sV, unused16, unused17, info, nrm, batch); \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                           \
    if (m < n || rank < 1 || rank > n) return CUSOLVER_STATUS_INVALID_VALUE;                                         \
    R28Try r28; /* (round 36 part J5, patch 0174) */                                                                 \
    if (r36_gesvda<T>(r28, h, jobz, rank, m, n, A, lda, sA, S, sS, U, ldu, sU, V, ldv, sV, info, nrm, batch)) return CUSOLVER_STATUS_SUCCESS; \
    for (int b = 0; b < batch; ++b) {                                                                                \
      Mat a;                                                                                                         \
      if (!load<T>(A + b * sA, (size_t)lda * n, &a, lda)) return CUSOLVER_STATUS_EXECUTION_FAILED;                   \
      std::vector<double> s, u, v;                                                                                   \
      svd_any(a, m, n, false, &s, &u, &v, jobz == CUSOLVER_EIG_MODE_VECTOR);                                         \
      s.resize(rank);                                                                                                \
      if (!save<T>(S + b * sS, s)) return CUSOLVER_STATUS_EXECUTION_FAILED;                                          \
      if (jobz == CUSOLVER_EIG_MODE_VECTOR) {                                                                        \
        if (!save_ld<T>(U + b * sU, u, m, rank, ldu) || !save_ld<T>(V + b * sV, v, n, rank, ldv))                   \
          return CUSOLVER_STATUS_EXECUTION_FAILED;                                                                   \
      }                                                                                                              \
      if (info) set_info(info + b, 0);                                                                               \
      if (nrm) nrm[b] = 0.0;                                                                                         \
    }                                                                                                                \
    return CUSOLVER_STATUS_SUCCESS;                                                                                  \
  }                                                                                                                  \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##syevj_bufferSize(cusolverDnHandle_t h, cusolverEigMode_t,              \
                                                               cublasFillMode_t, int n, const T*, int, const T*,     \
                                                               int* lwork, syevjInfo_t) {                            \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                           \
    if (lwork) *lwork = lwork_hint(n);                                                                               \
    return CUSOLVER_STATUS_SUCCESS;                                                                                  \
  }                                                                                                                  \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##syevj(cusolverDnHandle_t h, cusolverEigMode_t jobz,                    \
                                                    cublasFillMode_t uplo, int n, T* A, int lda, T* W, T* unused7, int unused8,      \
                                                    int* info, syevjInfo_t jp) { \
  VGPU_REFUSE_CALL(stream_of(h), CUSOLVER_STATUS_INTERNAL_ERROR, cusolverDn##P##syevj, h, jobz, uplo, n, A, lda, W, unused7, unused8, info, jp); \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                           \
    if (n < 0 || lda < std::max(1, n)) return CUSOLVER_STATUS_INVALID_VALUE;                                         \
    const cusolverStatus_t st = eig_into<T>(A, n, lda, W, jobz, uplo, info);                                         \
    jacobi_note(jp, false);                                                                                          \
    return st;                                                                                                       \
  }                                                                                                                  \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##syevjBatched_bufferSize(cusolverDnHandle_t h, cusolverEigMode_t,       \
                                                                      cublasFillMode_t, int n, const T*, int,        \
                                                                      const T*, int* lwork, syevjInfo_t, int) {      \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                           \
    if (lwork) *lwork = lwork_hint(n);                                                                               \
    return CUSOLVER_STATUS_SUCCESS;                                                                                  \
  }                                                                                                                  \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##syevjBatched(cusolverDnHandle_t h, cusolverEigMode_t jobz,             \
                                                           cublasFillMode_t uplo, int n, T* A, int lda, T* W, T* unused7,    \
                                                           int unused8, int* info, syevjInfo_t jp, int batch) { \
  VGPU_DEFER_CALL(g_reg, stream_of(h), cusolverDn##P##syevjBatched, h, jobz, uplo, n, A, lda, W, unused7, unused8, info, jp, batch); \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                           \
    if (n < 0 || batch < 0 || lda < std::max(1, n)) return CUSOLVER_STATUS_INVALID_VALUE;                            \
    jacobi_note(jp, true);                                                                                           \
    for (int b = 0; b < batch; ++b) {                                                                                \
      const cusolverStatus_t st = eig_into<T>(A + (size_t)b * lda * n, n, lda, W + (size_t)b * n, jobz, uplo,        \
                                              info ? info + b : nullptr);                                            \
      if (st != CUSOLVER_STATUS_SUCCESS) return st;                                                                  \
    }                                                                                                                \
    return CUSOLVER_STATUS_SUCCESS;                                                                                  \
  }                                                                                                                  \
  /* Batched Cholesky: arrays of device pointers, one matrix each. */                                               \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##potrfBatched(cusolverDnHandle_t h, cublasFillMode_t uplo, int n,       \
                                                           T* Aarray[], int lda, int* infos, int batch) { \
  VGPU_DEFER_CALL(g_reg, stream_of(h), cusolverDn##P##potrfBatched, h, uplo, n, Aarray, lda, infos, batch); \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                           \
    if (n < 0 || batch < 0 || lda < std::max(1, n)) return CUSOLVER_STATUS_INVALID_VALUE;                            \
    R28Try r28; /* (round 36 part J5, patch 0174) */                                                                 \
    if (r36_potrf_batched<T>(r28, h, uplo, n, Aarray, lda, infos, batch)) return CUSOLVER_STATUS_SUCCESS;            \
    const auto ptrs = pointers<T>(Aarray, batch);                                                                    \
    for (int b = 0; b < batch; ++b) {                                                                                \
      Mat a;                                                                                                         \
      if (!load<T>(ptrs[b], (size_t)lda * n, &a, lda)) return CUSOLVER_STATUS_EXECUTION_FAILED;                      \
      const int rc = potrf(a, n, uplo == CUBLAS_FILL_MODE_LOWER);                                                    \
      set_info(infos + b, rc);                                                                                       \
      if (rc == 0 && !save<T>(ptrs[b], a.v)) return CUSOLVER_STATUS_EXECUTION_FAILED;                                \
    }                                                                                                                \
    return CUSOLVER_STATUS_SUCCESS;                                                                                  \
  }                                                                                                                  \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##potrsBatched(cusolverDnHandle_t h, cublasFillMode_t uplo, int n,       \
                                                           int nrhs, T* Aarray[], int lda, T* Barray[], int ldb,     \
                                                           int* info, int batch) { \
  VGPU_DEFER_CALL(g_reg, stream_of(h), cusolverDn##P##potrsBatched, h, uplo, n, nrhs, Aarray, lda, Barray, ldb, info, batch); \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                           \
    if (nrhs != 1) return CUSOLVER_STATUS_INVALID_VALUE; /* cuSOLVER supports one right-hand side here */           \
    const auto pa = pointers<T>(Aarray, batch), pb = pointers<T>(Barray, batch);                                     \
    for (int b = 0; b < batch; ++b) {                                                                                \
      Mat a, x;                                                                                                      \
      if (!load<T>(pa[b], (size_t)lda * n, &a, lda) || !load<T>(pb[b], (size_t)ldb * nrhs, &x, ldb))                 \
        return CUSOLVER_STATUS_EXECUTION_FAILED;                                                                     \
      if (uplo == CUBLAS_FILL_MODE_LOWER) {                                                                          \
        trsm_lower(a, x, n, nrhs, false, false);                                                                     \
        trsm_lower(a, x, n, nrhs, false, true);                                                                      \
      } else {                                                                                                       \
        trsm_upper(a, x, n, nrhs, false, true);                                                                      \
        trsm_upper(a, x, n, nrhs, false, false);                                                                     \
      }                                                                                                              \
      if (!save<T>(pb[b], x.v)) return CUSOLVER_STATUS_EXECUTION_FAILED;                                             \
    }                                                                                                                \
    set_info(info, 0);                                                                                               \
    return CUSOLVER_STATUS_SUCCESS;                                                                                  \
  }
VGPU_JACOBI(S, float)
VGPU_JACOBI(D, double)

VGPU_EXPORT cusolverStatus_t cusolverDnCreateSyevjInfo(syevjInfo_t* info) {
  if (!info) return CUSOLVER_STATUS_INVALID_VALUE;
  *info = reinterpret_cast<syevjInfo_t>(track(new JacobiInfo()));
  return CUSOLVER_STATUS_SUCCESS;
}
VGPU_EXPORT cusolverStatus_t cusolverDnDestroySyevjInfo(syevjInfo_t info) {
  if (!known(info)) return CUSOLVER_STATUS_INVALID_VALUE;
  untrack(info);
  delete reinterpret_cast<JacobiInfo*>(info);
  return CUSOLVER_STATUS_SUCCESS;
}
VGPU_EXPORT cusolverStatus_t cusolverDnXsyevjSetSortEig(syevjInfo_t info, int sort) {
  if (!known(info)) return CUSOLVER_STATUS_INVALID_VALUE;
  reinterpret_cast<JacobiInfo*>(info)->sort = sort;
  return CUSOLVER_STATUS_SUCCESS;
}

/* ---- batched symmetric eigen, the 64-bit API: torch.linalg.eigh on a batch ---- */

VGPU_EXPORT cusolverStatus_t cusolverDnXsyevBatched_bufferSize(cusolverDnHandle_t h, cusolverDnParams_t,
                                                               cusolverEigMode_t, cublasFillMode_t, int64_t n,
                                                               cudaDataType, const void*, int64_t, cudaDataType,
                                                               const void*, cudaDataType, size_t* dev, size_t* host,
                                                               int64_t) {
  if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (dev) *dev = x_workspace(n);
  if (host) *host = 0;
  return CUSOLVER_STATUS_SUCCESS;
}
VGPU_EXPORT cusolverStatus_t cusolverDnXsyevBatched(cusolverDnHandle_t h, cusolverDnParams_t unused1, cusolverEigMode_t jobz,
                                                    cublasFillMode_t uplo, int64_t n, cudaDataType ta, void* A,
                                                    int64_t lda, cudaDataType tw, void* W, cudaDataType unused10, void* unused11,
                                                    size_t unused12, void* unused13, size_t unused14, int* info, int64_t batch) {
  VGPU_DEFER_CALL(g_reg, stream_of(h), cusolverDnXsyevBatched, h, unused1, jobz, uplo, n, ta, A, lda, tw, W, unused10, unused11, unused12, unused13, unused14, info, batch);
  if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (n < 0 || batch < 0 || lda < std::max<int64_t>(1, n)) return CUSOLVER_STATUS_INVALID_VALUE;
  if (is_complex(ta)) {
    if (tw != (ta == CUDA_C_32F ? CUDA_R_32F : CUDA_R_64F)) return CUSOLVER_STATUS_NOT_SUPPORTED;
    return by_ctype(ta, [&](auto t) {
      using T = decltype(t);
      using R = SolReal<T>;
      R28Try r28;   // (round 36 part J5, patch 0174)
      if (r36_xsyev_batched(r28, h, jobz, uplo, n, ta, static_cast<T*>(A), lda, tw, static_cast<R*>(W), info, batch)) return CUSOLVER_STATUS_SUCCESS;
      for (int64_t b = 0; b < batch; ++b) {
        const cusolverStatus_t st = c_heev<T>(static_cast<T*>(A) + (size_t)(b * lda * n), (int)n, (int)lda,
                                              static_cast<R*>(W) + (size_t)(b * n), jobz, uplo,
                                              info ? info + b : nullptr);
        if (st != CUSOLVER_STATUS_SUCCESS) return st;
      }
      return CUSOLVER_STATUS_SUCCESS;
    });
  }
  if (ta != tw) return CUSOLVER_STATUS_NOT_SUPPORTED;
  R28Try r28;   // (round 28 part Q, patch 0073)
  if (r28_syev(r28, h, ta, tw, jobz, uplo, n, A, lda, W, info, batch)) return CUSOLVER_STATUS_SUCCESS;
  return by_type(ta, [&](auto t) {
    using T = decltype(t);
    for (int64_t b = 0; b < batch; ++b) {
      const cusolverStatus_t st = eig_into<T>(static_cast<T*>(A) + (size_t)(b * lda * n), n, lda,
                                              static_cast<T*>(W) + (size_t)(b * n), jobz, uplo, info ? info + b : nullptr);
      if (st != CUSOLVER_STATUS_SUCCESS) return st;
    }
    return CUSOLVER_STATUS_SUCCESS;
  });
}

/* ---- general (nonsymmetric) eigen: torch.linalg.eig ----
   Hessenberg reduction by Householder similarities, then Francis double-shift
   QR to real Schur form with the transformations accumulated, then back
   substitution for the eigenvectors: the EISPACK orthes/hqr2 algorithm, in
   the public-domain form JAMA gives it. Computed in double.

   Output follows LAPACK's geev, which cuSOLVER's does: W complex, or, typed
   real (as PyTorch passes it), 2n reals -- the n real parts, then the n
   imaginary parts, as LAPACK's WR and WI; VR, for a
   real A, real, with a complex pair's vector stored as two columns (real
   part, then imaginary part) at the first eigenvalue of the pair, the one
   with positive imaginary part; each vector scaled to unit 2-norm with its
   largest component real. Left eigenvectors are not computed: NVIDIA's
   documents right vectors only, and with jobvl = VECTOR its Xgeev and
   _bufferSize return INTERNAL_ERROR (RTX 3060, CUDA 13.0 and 13.2's
   libcusolver alike), so this does too. A real A's VR is real, as its
   documentation's type table has it: a complex VR is INVALID_VALUE. */

namespace {

struct Geev {
  int n;
  std::vector<double> H, V, d, e;  // row-major n x n for the algorithm's indexing
  double& h(int i, int j) { return H[(size_t)i * n + j]; }
  double& v(int i, int j) { return V[(size_t)i * n + j]; }
};

void orthes(Geev& g) {
  const int n = g.n, low = 0, high = n - 1;
  std::vector<double> ort(n, 0.0);
  for (int m = low + 1; m <= high - 1; ++m) {
    double scale = 0.0;
    for (int i = m; i <= high; ++i) scale += std::fabs(g.h(i, m - 1));
    if (scale == 0.0) continue;
    double hh = 0.0;
    for (int i = high; i >= m; --i) {
      ort[i] = g.h(i, m - 1) / scale;
      hh += ort[i] * ort[i];
    }
    double gg = std::sqrt(hh);
    if (ort[m] > 0) gg = -gg;
    hh -= ort[m] * gg;
    ort[m] -= gg;
    for (int j = m; j < n; ++j) {
      double f = 0.0;
      for (int i = high; i >= m; --i) f += ort[i] * g.h(i, j);
      f /= hh;
      for (int i = m; i <= high; ++i) g.h(i, j) -= f * ort[i];
    }
    for (int i = 0; i <= high; ++i) {
      double f = 0.0;
      for (int j = high; j >= m; --j) f += ort[j] * g.h(i, j);
      f /= hh;
      for (int j = m; j <= high; ++j) g.h(i, j) -= f * ort[j];
    }
    ort[m] *= scale;
    g.h(m, m - 1) = scale * gg;
  }
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) g.v(i, j) = i == j ? 1.0 : 0.0;
  for (int m = high - 1; m >= low + 1; --m) {
    if (g.h(m, m - 1) == 0.0) continue;
    for (int i = m + 1; i <= high; ++i) ort[i] = g.h(i, m - 1);
    for (int j = m; j <= high; ++j) {
      double gg = 0.0;
      for (int i = m; i <= high; ++i) gg += ort[i] * g.v(i, j);
      gg = (gg / ort[m]) / g.h(m, m - 1);  // two divisions avoid underflow
      for (int i = m; i <= high; ++i) g.v(i, j) += gg * ort[i];
    }
  }
}

std::complex<double> cdiv(double xr, double xi, double yr, double yi) {
  return std::complex<double>(xr, xi) / std::complex<double>(yr, yi);
}

// Returns 0, or n when the QR iteration failed to converge.
int hqr2(Geev& g) {
  const int nn = g.n, low = 0, high = nn - 1;
  int n = nn - 1;
  const double eps = std::ldexp(1.0, -52);
  double exshift = 0.0, p = 0, q = 0, r = 0, s = 0, z = 0, t, w, x, y;
  double norm = 0.0;
  for (int i = 0; i < nn; ++i)
    for (int j = std::max(i - 1, 0); j < nn; ++j) norm += std::fabs(g.h(i, j));
  int iter = 0, total = 0;
  while (n >= low) {
    int l = n;
    while (l > low) {
      s = std::fabs(g.h(l - 1, l - 1)) + std::fabs(g.h(l, l));
      if (s == 0.0) s = norm;
      if (std::fabs(g.h(l, l - 1)) < eps * s) break;
      --l;
    }
    if (l == n) {  // one root
      g.h(n, n) += exshift;
      g.d[n] = g.h(n, n);
      g.e[n] = 0.0;
      --n;
      iter = 0;
    } else if (l == n - 1) {  // two roots
      w = g.h(n, n - 1) * g.h(n - 1, n);
      p = (g.h(n - 1, n - 1) - g.h(n, n)) / 2.0;
      q = p * p + w;
      z = std::sqrt(std::fabs(q));
      g.h(n, n) += exshift;
      g.h(n - 1, n - 1) += exshift;
      x = g.h(n, n);
      if (q >= 0) {  // a real pair
        z = p >= 0 ? p + z : p - z;
        g.d[n - 1] = x + z;
        g.d[n] = z != 0.0 ? x - w / z : g.d[n - 1];
        g.e[n - 1] = g.e[n] = 0.0;
        x = g.h(n, n - 1);
        s = std::fabs(x) + std::fabs(z);
        p = x / s;
        q = z / s;
        r = std::sqrt(p * p + q * q);
        p /= r;
        q /= r;
        for (int j = n - 1; j < nn; ++j) {
          z = g.h(n - 1, j);
          g.h(n - 1, j) = q * z + p * g.h(n, j);
          g.h(n, j) = q * g.h(n, j) - p * z;
        }
        for (int i = 0; i <= n; ++i) {
          z = g.h(i, n - 1);
          g.h(i, n - 1) = q * z + p * g.h(i, n);
          g.h(i, n) = q * g.h(i, n) - p * z;
        }
        for (int i = low; i <= high; ++i) {
          z = g.v(i, n - 1);
          g.v(i, n - 1) = q * z + p * g.v(i, n);
          g.v(i, n) = q * g.v(i, n) - p * z;
        }
      } else {  // a complex pair
        g.d[n - 1] = g.d[n] = x + p;
        g.e[n - 1] = z;
        g.e[n] = -z;
      }
      n -= 2;
      iter = 0;
    } else {  // not converged yet: a double QR step
      if (++total > 60 * nn + 100) return nn;
      x = g.h(n, n);
      y = w = 0.0;
      if (l < n) {
        y = g.h(n - 1, n - 1);
        w = g.h(n, n - 1) * g.h(n - 1, n);
      }
      if (iter == 10) {  // Wilkinson's exceptional shift
        exshift += x;
        for (int i = low; i <= n; ++i) g.h(i, i) -= x;
        s = std::fabs(g.h(n, n - 1)) + std::fabs(g.h(n - 1, n - 2));
        x = y = 0.75 * s;
        w = -0.4375 * s * s;
      }
      if (iter == 30) {  // MATLAB's exceptional shift
        s = (y - x) / 2.0;
        s = s * s + w;
        if (s > 0) {
          s = std::sqrt(s);
          if (y < x) s = -s;
          s = x - w / ((y - x) / 2.0 + s);
          for (int i = low; i <= n; ++i) g.h(i, i) -= s;
          exshift += s;
          x = y = w = 0.964;
        }
      }
      ++iter;
      int m = n - 2;
      while (m >= l) {
        z = g.h(m, m);
        r = x - z;
        s = y - z;
        p = (r * s - w) / g.h(m + 1, m) + g.h(m, m + 1);
        q = g.h(m + 1, m + 1) - z - r - s;
        r = g.h(m + 2, m + 1);
        s = std::fabs(p) + std::fabs(q) + std::fabs(r);
        p /= s;
        q /= s;
        r /= s;
        if (m == l) break;
        if (std::fabs(g.h(m, m - 1)) * (std::fabs(q) + std::fabs(r)) <
            eps * (std::fabs(p) * (std::fabs(g.h(m - 1, m - 1)) + std::fabs(z) + std::fabs(g.h(m + 1, m + 1)))))
          break;
        --m;
      }
      for (int i = m + 2; i <= n; ++i) {
        g.h(i, i - 2) = 0.0;
        if (i > m + 2) g.h(i, i - 3) = 0.0;
      }
      for (int k = m; k <= n - 1; ++k) {
        const bool notlast = k != n - 1;
        if (k != m) {
          p = g.h(k, k - 1);
          q = g.h(k + 1, k - 1);
          r = notlast ? g.h(k + 2, k - 1) : 0.0;
          x = std::fabs(p) + std::fabs(q) + std::fabs(r);
          if (x == 0.0) continue;
          p /= x;
          q /= x;
          r /= x;
        }
        s = std::sqrt(p * p + q * q + r * r);
        if (p < 0) s = -s;
        if (s == 0) continue;
        if (k != m) g.h(k, k - 1) = -s * x;
        else if (l != m) g.h(k, k - 1) = -g.h(k, k - 1);
        p += s;
        x = p / s;
        y = q / s;
        z = r / s;
        q /= p;
        r /= p;
        for (int j = k; j < nn; ++j) {
          p = g.h(k, j) + q * g.h(k + 1, j);
          if (notlast) {
            p += r * g.h(k + 2, j);
            g.h(k + 2, j) -= p * z;
          }
          g.h(k, j) -= p * x;
          g.h(k + 1, j) -= p * y;
        }
        for (int i = 0; i <= std::min(n, k + 3); ++i) {
          p = x * g.h(i, k) + y * g.h(i, k + 1);
          if (notlast) {
            p += z * g.h(i, k + 2);
            g.h(i, k + 2) -= p * r;
          }
          g.h(i, k) -= p;
          g.h(i, k + 1) -= p * q;
        }
        for (int i = low; i <= high; ++i) {
          p = x * g.v(i, k) + y * g.v(i, k + 1);
          if (notlast) {
            p += z * g.v(i, k + 2);
            g.v(i, k + 2) -= p * r;
          }
          g.v(i, k) -= p;
          g.v(i, k + 1) -= p * q;
        }
      }
    }
  }
  if (norm == 0.0) return 0;
  // Back substitution for the eigenvectors of the quasi-triangular form.
  for (n = nn - 1; n >= 0; --n) {
    p = g.d[n];
    q = g.e[n];
    if (q == 0) {  // a real vector
      int l = n;
      g.h(n, n) = 1.0;
      for (int i = n - 1; i >= 0; --i) {
        w = g.h(i, i) - p;
        r = 0.0;
        for (int j = l; j <= n; ++j) r += g.h(i, j) * g.h(j, n);
        if (g.e[i] < 0.0) {
          z = w;
          s = r;
        } else {
          l = i;
          if (g.e[i] == 0.0) {
            g.h(i, n) = w != 0.0 ? -r / w : -r / (eps * norm);
          } else {
            x = g.h(i, i + 1);
            y = g.h(i + 1, i);
            q = (g.d[i] - p) * (g.d[i] - p) + g.e[i] * g.e[i];
            t = (x * s - z * r) / q;
            g.h(i, n) = t;
            g.h(i + 1, n) = std::fabs(x) > std::fabs(z) ? (-r - w * t) / x : (-s - y * t) / z;
          }
          t = std::fabs(g.h(i, n));
          if ((eps * t) * t > 1)
            for (int j = i; j <= n; ++j) g.h(j, n) /= t;
        }
      }
    } else if (q < 0) {  // a complex vector, at the second of the pair
      int l = n - 1;
      if (std::fabs(g.h(n, n - 1)) > std::fabs(g.h(n - 1, n))) {
        g.h(n - 1, n - 1) = q / g.h(n, n - 1);
        g.h(n - 1, n) = -(g.h(n, n) - p) / g.h(n, n - 1);
      } else {
        const auto c = cdiv(0.0, -g.h(n - 1, n), g.h(n - 1, n - 1) - p, q);
        g.h(n - 1, n - 1) = c.real();
        g.h(n - 1, n) = c.imag();
      }
      g.h(n, n - 1) = 0.0;
      g.h(n, n) = 1.0;
      for (int i = n - 2; i >= 0; --i) {
        double ra = 0.0, sa = 0.0, vr, vi;
        for (int j = l; j <= n; ++j) {
          ra += g.h(i, j) * g.h(j, n - 1);
          sa += g.h(i, j) * g.h(j, n);
        }
        w = g.h(i, i) - p;
        if (g.e[i] < 0.0) {
          z = w;
          r = ra;
          s = sa;
        } else {
          l = i;
          if (g.e[i] == 0) {
            const auto c = cdiv(-ra, -sa, w, q);
            g.h(i, n - 1) = c.real();
            g.h(i, n) = c.imag();
          } else {
            x = g.h(i, i + 1);
            y = g.h(i + 1, i);
            vr = (g.d[i] - p) * (g.d[i] - p) + g.e[i] * g.e[i] - q * q;
            vi = (g.d[i] - p) * 2.0 * q;
            if (vr == 0.0 && vi == 0.0)
              vr = eps * norm * (std::fabs(w) + std::fabs(q) + std::fabs(x) + std::fabs(y) + std::fabs(z));
            const auto c = cdiv(x * r - z * ra + q * sa, x * s - z * sa - q * ra, vr, vi);
            g.h(i, n - 1) = c.real();
            g.h(i, n) = c.imag();
            if (std::fabs(x) > std::fabs(z) + std::fabs(q)) {
              g.h(i + 1, n - 1) = (-ra - w * g.h(i, n - 1) + q * g.h(i, n)) / x;
              g.h(i + 1, n) = (-sa - w * g.h(i, n) - q * g.h(i, n - 1)) / x;
            } else {
              const auto c2 = cdiv(-r - y * g.h(i, n - 1), -s - y * g.h(i, n), z, q);
              g.h(i + 1, n - 1) = c2.real();
              g.h(i + 1, n) = c2.imag();
            }
          }
          t = std::max(std::fabs(g.h(i, n - 1)), std::fabs(g.h(i, n)));
          if ((eps * t) * t > 1)
            for (int j = i; j <= n; ++j) {
              g.h(j, n - 1) /= t;
              g.h(j, n) /= t;
            }
        }
      }
    }
  }
  // Back to the eigenvectors of the original matrix.
  for (int j = nn - 1; j >= low; --j)
    for (int i = low; i <= high; ++i) {
      z = 0.0;
      for (int k = low; k <= std::min(j, high); ++k) z += g.v(i, k) * g.h(k, j);
      g.v(i, j) = z;
    }
  return 0;
}

}  // namespace

namespace {
// The type combinations NVIDIA's Xgeev takes (RTX 3060, CUDA 13.0, as its
// documentation lists them): A, VL, VR and compute of one type, W that type or,
// for a real A, the complex type of its precision. Anything else is
// INVALID_VALUE from both calls, with the workspace sizes set to 0.
bool geev_types_ok(cudaDataType ta, cudaDataType tw, cudaDataType tvl, cudaDataType tvr, cudaDataType tc) {
  if (tvl != ta || tvr != ta || tc != ta) return false;
  if (ta == CUDA_R_32F) return tw == CUDA_R_32F || tw == CUDA_C_32F;
  if (ta == CUDA_R_64F) return tw == CUDA_R_64F || tw == CUDA_C_64F;
  return (ta == CUDA_C_32F || ta == CUDA_C_64F) && tw == ta;
}
// n, lda, and ldvl/ldvr >= 1 (>= n when that side's vectors are asked for).
// A jobvl or jobvr other than VECTOR is taken as NOVECTOR, as NVIDIA's takes it.
bool geev_args_ok(cusolverEigMode_t jobvl, cusolverEigMode_t jobvr, int64_t n, int64_t lda, int64_t ldvl,
                  int64_t ldvr) {
  if (n < 0 || lda < std::max<int64_t>(1, n) || ldvl < 1 || ldvr < 1) return false;
  if (jobvl == CUSOLVER_EIG_MODE_VECTOR && ldvl < n) return false;
  if (jobvr == CUSOLVER_EIG_MODE_VECTOR && ldvr < n) return false;
  return true;
}
}  // namespace

namespace {
// A general complex matrix (vgpu_la::geev): W and VR of A's own type, as is
// the compute type (checked by the caller).
cusolverStatus_t complex_geev(int64_t n, cudaDataType ta, void* A, int64_t lda, cudaDataType, void* W, bool vectors,
                              cudaDataType, void* VR, int64_t ldvr, cudaDataType, int* info) {
  return by_ctype(ta, [&](auto tag) {
    using T = decltype(tag);
    const int N = (int)n;
    CMat a;
    if (!cload<T>(A, (int)lda, N, &a)) return CUSOLVER_STATUS_EXECUTION_FAILED;
    std::vector<cd> w;
    CMat v;
    const int rc = vgpu_la::geev(a, N, &w, vectors ? &v : nullptr);
    set_info(info, rc);
    if (!csave<T>(W, w)) return CUSOLVER_STATUS_EXECUTION_FAILED;
    if (vectors && rc == 0 && N > 0 && !csave_ld<T>(VR, v, N, N, (int)ldvr)) return CUSOLVER_STATUS_EXECUTION_FAILED;
    return CUSOLVER_STATUS_SUCCESS;
  });
}
}  // namespace

VGPU_EXPORT cusolverStatus_t cusolverDnXgeev_bufferSize(cusolverDnHandle_t h, cusolverDnParams_t,
                                                        cusolverEigMode_t jobvl, cusolverEigMode_t jobvr, int64_t n,
                                                        cudaDataType ta, const void*, int64_t lda, cudaDataType tw,
                                                        const void*, cudaDataType tvl, const void*, int64_t ldvl,
                                                        cudaDataType tvr, const void*, int64_t ldvr, cudaDataType tc,
                                                        size_t* dev, size_t* host) {
  if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (!geev_types_ok(ta, tw, tvl, tvr, tc)) {
    if (dev) *dev = 0;
    if (host) *host = 0;
    return CUSOLVER_STATUS_INVALID_VALUE;
  }
  if (!geev_args_ok(jobvl, jobvr, n, lda, ldvl, ldvr)) return CUSOLVER_STATUS_INVALID_VALUE;
  if (jobvl == CUSOLVER_EIG_MODE_VECTOR) return CUSOLVER_STATUS_INTERNAL_ERROR;  // right vectors only
  if (dev) *dev = x_workspace(n);
  if (host) *host = x_workspace(n);
  return CUSOLVER_STATUS_SUCCESS;
}
VGPU_EXPORT cusolverStatus_t cusolverDnXgeev(cusolverDnHandle_t h, cusolverDnParams_t unused1, cusolverEigMode_t jobvl,
                                             cusolverEigMode_t jobvr, int64_t n, cudaDataType ta, void* A, int64_t lda,
                                             cudaDataType tw, void* W, cudaDataType tvl, void* unused11, int64_t ldvl,
                                             cudaDataType tvr, void* VR, int64_t ldvr, cudaDataType tc, void* unused17, size_t unused18,
                                             void* unused19, size_t unused20, int* info) {
  VGPU_REFUSE_CALL(stream_of(h), CUSOLVER_STATUS_INTERNAL_ERROR, cusolverDnXgeev, h, unused1, jobvl, jobvr, n, ta, A, lda, tw, W, tvl, unused11, ldvl, tvr, VR, ldvr, tc, unused17, unused18, unused19, unused20, info);
  if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (!geev_types_ok(ta, tw, tvl, tvr, tc)) return CUSOLVER_STATUS_INVALID_VALUE;
  // A bad size, or left vectors, which NVIDIA's computes none of: INTERNAL_ERROR, info untouched.
  if (!geev_args_ok(jobvl, jobvr, n, lda, ldvl, ldvr) || jobvl == CUSOLVER_EIG_MODE_VECTOR)
    return CUSOLVER_STATUS_INTERNAL_ERROR;
  const bool vectors = jobvr == CUSOLVER_EIG_MODE_VECTOR;
  if (ta == CUDA_C_32F || ta == CUDA_C_64F) return complex_geev(n, ta, A, lda, tw, W, vectors, tvr, VR, ldvr, tc, info);
  const bool w_real = tw == ta;
  const bool vr_complex = false;  // a real A's vectors are real, LAPACK-packed
  return by_type(ta, [&](auto tag) {
    using T = decltype(tag);
    const int N = (int)n;
    Mat a;
    if (!load<T>(A, (size_t)lda * n, &a, (int)lda)) return CUSOLVER_STATUS_EXECUTION_FAILED;
    Geev g{N, std::vector<double>((size_t)N * N), std::vector<double>((size_t)N * N), std::vector<double>(N),
           std::vector<double>(N)};
    for (int i = 0; i < N; ++i)
      for (int j = 0; j < N; ++j) g.h(i, j) = a(i, j);
    const int rc = N ? (orthes(g), hqr2(g)) : 0;
    set_info(info, rc);
    std::vector<T> w((size_t)2 * N);
    for (int i = 0; i < N; ++i) {
      w[w_real ? i : 2 * i] = (T)g.d[i];
      w[w_real ? N + i : 2 * i + 1] = (T)g.e[i];
    }
    if (N && cudaMemcpy(W, w.data(), w.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess)
      return CUSOLVER_STATUS_EXECUTION_FAILED;
    if (!vectors || rc) return CUSOLVER_STATUS_SUCCESS;
    // Each vector to unit 2-norm with its largest component real, as LAPACK leaves them.
    std::vector<std::vector<std::complex<double>>> vecs(N, std::vector<std::complex<double>>(N));
    for (int j = 0; j < N; ++j) {
      auto& vj = vecs[j];
      if (g.e[j] == 0.0) for (int i = 0; i < N; ++i) vj[i] = g.v(i, j);
      else if (g.e[j] > 0.0) for (int i = 0; i < N; ++i) vj[i] = {g.v(i, j), g.v(i, j + 1)};
      else for (int i = 0; i < N; ++i) vj[i] = std::conj(vecs[j - 1][i]);
      if (g.e[j] < 0.0) continue;  // the conjugate of a vector already scaled
      double nrm = 0.0;
      int big = 0;
      for (int i = 0; i < N; ++i) {
        nrm += std::norm(vj[i]);
        if (std::abs(vj[i]) > std::abs(vj[big])) big = i;
      }
      nrm = std::sqrt(nrm);
      std::complex<double> scale = nrm > 0 ? 1.0 / nrm : 1.0;
      if (g.e[j] > 0.0 && std::abs(vj[big]) > 0) scale *= std::conj(vj[big]) / std::abs(vj[big]);
      for (auto& x : vj) x *= scale;
    }
    std::vector<T> out;
    if (vr_complex) {
      out.assign((size_t)2 * ldvr * N, T(0));
      for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i) {
          out[2 * ((size_t)j * ldvr + i)] = (T)vecs[j][i].real();
          out[2 * ((size_t)j * ldvr + i) + 1] = (T)vecs[j][i].imag();
        }
    } else {  // LAPACK's packing: (re, im) columns at the pair's first eigenvalue
      out.assign((size_t)ldvr * N, T(0));
      for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i) {
          const auto& src = g.e[j] < 0.0 ? vecs[j - 1][i] : vecs[j][i];
          out[(size_t)j * ldvr + i] = (T)(g.e[j] < 0.0 ? src.imag() : src.real());
        }
    }
    if (cudaMemcpy(VR, out.data(), out.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess)
      return CUSOLVER_STATUS_EXECUTION_FAILED;
    return CUSOLVER_STATUS_SUCCESS;
  });
}

/* ---- symmetric indefinite: sytrf, Xsytrs, sytri; and laswp ----
   LAPACK's Bunch-Kaufman factorization (sytrf.hpp), which is what cuSOLVER's
   computes: an RTX 3060's CUDA 13.0 gives the same pivots and the same factors
   to rounding (nvidia/tests/e2e/solver_sytrf_paths.cu). Complex matrices are
   symmetric, not Hermitian. The other triangle is never touched.

   NVIDIA's sytri, on that card, returns success and info 0 and leaves A as it
   was, at every size tried. This computes what the API documents, the
   inverse, as LAPACK's xSYTRI does. */

#include "sytrf.hpp"

namespace {

template <class T> struct Sym;
template <> struct Sym<float> {
  using V = double;
  static V in(float x) { return x; }
  static float out(V v) { return (float)v; }
  static constexpr int lwork = 24608;  // what NVIDIA's sytrf_bufferSize answers
};
template <> struct Sym<double> {
  using V = double;
  static V in(double x) { return x; }
  static double out(V v) { return v; }
  static constexpr int lwork = 13328;
};
template <> struct Sym<cuComplex> {
  using V = std::complex<double>;
  static V in(cuComplex x) { return {x.x, x.y}; }
  static cuComplex out(V v) { return make_cuComplex((float)v.real(), (float)v.imag()); }
  static constexpr int lwork = 13328;
};
template <> struct Sym<cuDoubleComplex> {
  using V = std::complex<double>;
  static V in(cuDoubleComplex x) { return {x.x, x.y}; }
  static cuDoubleComplex out(V v) { return make_cuDoubleComplex(v.real(), v.imag()); }
  static constexpr int lwork = 11016;
};

template <class T> bool sym_load(const void* dev, size_t n, std::vector<typename Sym<T>::V>* out) {
  std::vector<T> raw(n);
  if (n && cudaMemcpy(raw.data(), dev, n * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
  out->resize(n);
  for (size_t i = 0; i < n; ++i) (*out)[i] = Sym<T>::in(raw[i]);
  return true;
}
template <class T> bool sym_save(void* dev, const std::vector<typename Sym<T>::V>& v) {
  std::vector<T> raw(v.size());
  for (size_t i = 0; i < v.size(); ++i) raw[i] = Sym<T>::out(v[i]);
  return raw.empty() || cudaMemcpy(dev, raw.data(), raw.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
}
bool uplo_ok(cublasFillMode_t u) { return u == CUBLAS_FILL_MODE_LOWER || u == CUBLAS_FILL_MODE_UPPER; }
// The elements a column-major n-column matrix with leading dimension ld spans.
size_t span(int64_t ld, int64_t cols) { return cols > 0 ? (size_t)ld * (size_t)(cols - 1) + (size_t)ld : 0; }

template <class T>
cusolverStatus_t sytrf(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, T* A, int lda, int* ipiv, int* info) {
  using V = typename Sym<T>::V;
  if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (!uplo_ok(uplo) || n < 0 || lda < std::max(1, n)) return CUSOLVER_STATUS_INVALID_VALUE;
  if (n == 0) {
    set_info(info, 0);
    return CUSOLVER_STATUS_SUCCESS;
  }
  std::vector<V> a;
  if (!sym_load<T>(A, span(lda, n), &a)) return CUSOLVER_STATUS_EXECUTION_FAILED;
  std::vector<int> piv((size_t)n);
  const int rc = vgpu_sy::sytf2<V>(uplo == CUBLAS_FILL_MODE_UPPER, n, a.data(), lda, piv.data());
  set_info(info, rc);
  const bool ok = sym_save<T>(A, a) &&
                  (!ipiv || cudaMemcpy(ipiv, piv.data(), piv.size() * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess);
  return ok ? CUSOLVER_STATUS_SUCCESS : CUSOLVER_STATUS_EXECUTION_FAILED;
}

template <class T>
cusolverStatus_t sytri(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, T* A, int lda, const int* ipiv, int* info) {
  using V = typename Sym<T>::V;
  if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (!uplo_ok(uplo) || n < 0 || lda < std::max(1, n)) return CUSOLVER_STATUS_INVALID_VALUE;
  if (n == 0) {
    set_info(info, 0);
    return CUSOLVER_STATUS_SUCCESS;
  }
  std::vector<V> a;
  std::vector<int> piv((size_t)n);
  if (!sym_load<T>(A, span(lda, n), &a) ||
      cudaMemcpy(piv.data(), ipiv, piv.size() * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess)
    return CUSOLVER_STATUS_EXECUTION_FAILED;
  for (int p : piv)
    if (p == 0 || std::abs(p) > n) return CUSOLVER_STATUS_INVALID_VALUE;
  const int rc = vgpu_sy::sytri<V>(uplo == CUBLAS_FILL_MODE_UPPER, n, a.data(), lda, piv.data());
  set_info(info, rc);
  if (rc == 0 && !sym_save<T>(A, a)) return CUSOLVER_STATUS_EXECUTION_FAILED;
  return CUSOLVER_STATUS_SUCCESS;
}

template <class T> cusolverStatus_t sytrs64(cublasFillMode_t uplo, int64_t n, int64_t nrhs, const void* A, int64_t lda,
                                            const int64_t* ipiv, void* B, int64_t ldb) {
  using V = typename Sym<T>::V;
  std::vector<V> a, b;
  std::vector<int64_t> piv((size_t)n);
  if (!sym_load<T>(A, span(lda, n), &a) || !sym_load<T>(B, span(ldb, nrhs), &b) ||
      (n && cudaMemcpy(piv.data(), ipiv, piv.size() * sizeof(int64_t), cudaMemcpyDeviceToHost) != cudaSuccess))
    return CUSOLVER_STATUS_EXECUTION_FAILED;
  for (int64_t p : piv)
    if (p == 0 || std::llabs(p) > n) return CUSOLVER_STATUS_INVALID_VALUE;
  vgpu_sy::sytrs<V, int64_t>(uplo == CUBLAS_FILL_MODE_UPPER, (int)n, (int)nrhs, a.data(), (int)lda, piv.data(),
                             b.data(), (int)ldb);
  return sym_save<T>(B, b) ? CUSOLVER_STATUS_SUCCESS : CUSOLVER_STATUS_EXECUTION_FAILED;
}

// LAPACK's xLASWP: rows k1..k2 (1-based) interchanged with ipiv's, in order,
// or in reverse for a negative incx.
template <class T> cusolverStatus_t laswp(cusolverDnHandle_t h, int n, T* A, int lda, int k1, int k2, const int* ipiv,
                                          int incx) {
  if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (n < 0 || lda < 1 || k1 < 1 || k2 < k1) return CUSOLVER_STATUS_INVALID_VALUE;
  if (incx == 0 || n == 0) return CUSOLVER_STATUS_SUCCESS;
  const int count = k1 + (k2 - k1) * std::abs(incx);
  std::vector<int> piv((size_t)count);
  std::vector<T> a(span(lda, n));
  if (cudaMemcpy(piv.data(), ipiv, piv.size() * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(a.data(), A, a.size() * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess)
    return CUSOLVER_STATUS_EXECUTION_FAILED;
  int ix = incx > 0 ? k1 : k1 + (k1 - k2) * incx;
  const int i1 = incx > 0 ? k1 : k2, i2 = incx > 0 ? k2 : k1, inc = incx > 0 ? 1 : -1;
  for (int i = i1; inc > 0 ? i <= i2 : i >= i2; i += inc, ix += incx) {
    const int ip = piv[(size_t)ix - 1];
    if (ip < 1 || ip > lda) return CUSOLVER_STATUS_INVALID_VALUE;
    if (ip != i)
      for (int c = 0; c < n; ++c) std::swap(a[(size_t)c * lda + i - 1], a[(size_t)c * lda + ip - 1]);
  }
  return cudaMemcpy(A, a.data(), a.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess
             ? CUSOLVER_STATUS_SUCCESS
             : CUSOLVER_STATUS_EXECUTION_FAILED;
}

}  // namespace

#define VGPU_SYTRF(P, T)                                                                                          \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##sytrf_bufferSize(cusolverDnHandle_t h, int n, T*, int lda,         \
                                                               int* lwork) {                                     \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                        \
    if (n < 0 || lda < std::max(1, n) || !lwork) return CUSOLVER_STATUS_INVALID_VALUE;                            \
    *lwork = std::max(Sym<T>::lwork, n * 64);                                                                     \
    return CUSOLVER_STATUS_SUCCESS;                                                                               \
  }                                                                                                               \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##sytrf(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, T* A,     \
                                                    int lda, int* ipiv, T* unused6, int unused7, int* info) { \
  VGPU_REFUSE_CALL(stream_of(h), CUSOLVER_STATUS_INTERNAL_ERROR, cusolverDn##P##sytrf, h, uplo, n, A, lda, ipiv, unused6, unused7, info); \
    return sytrf<T>(h, uplo, n, A, lda, ipiv, info);                                                              \
  }                                                                                                               \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##sytri_bufferSize(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, \
                                                               T*, int lda, const int*, int* lwork) {            \
    if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                        \
    if (!uplo_ok(uplo) || n < 0 || lda < std::max(1, n) || !lwork) return CUSOLVER_STATUS_INVALID_VALUE;         \
    *lwork = 1; /* NVIDIA's answer; the work happens on the host */                                               \
    return CUSOLVER_STATUS_SUCCESS;                                                                               \
  }                                                                                                               \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##sytri(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, T* A,     \
                                                    int lda, const int* ipiv, T* unused6, int unused7, int* info) { \
  VGPU_DEFER_CALL(g_reg, stream_of(h), cusolverDn##P##sytri, h, uplo, n, A, lda, ipiv, unused6, unused7, info); \
    return sytri<T>(h, uplo, n, A, lda, ipiv, info);                                                              \
  }                                                                                                               \
  VGPU_EXPORT cusolverStatus_t cusolverDn##P##laswp(cusolverDnHandle_t h, int n, T* A, int lda, int k1, int k2,   \
                                                    const int* ipiv, int incx) { \
  VGPU_DEFER_CALL(g_reg, stream_of(h), cusolverDn##P##laswp, h, n, A, lda, k1, k2, ipiv, incx); \
    return laswp<T>(h, n, A, lda, k1, k2, ipiv, incx);                                                            \
  }
VGPU_SYTRF(S, float)
VGPU_SYTRF(D, double)
VGPU_SYTRF(C, cuComplex)
VGPU_SYTRF(Z, cuDoubleComplex)
#undef VGPU_SYTRF

VGPU_EXPORT cusolverStatus_t cusolverDnXsytrs_bufferSize(cusolverDnHandle_t h, cublasFillMode_t uplo, int64_t n,
                                                         int64_t nrhs, cudaDataType, const void*, int64_t lda,
                                                         const int64_t*, cudaDataType, void*, int64_t ldb,
                                                         size_t* dev, size_t* host) {
  if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (!uplo_ok(uplo) || n < 0 || nrhs < 0 || lda < std::max<int64_t>(1, n) || ldb < std::max<int64_t>(1, n))
    return CUSOLVER_STATUS_INVALID_VALUE;
  if (dev) *dev = 0;  // as NVIDIA's answers
  if (host) *host = 0;
  return CUSOLVER_STATUS_SUCCESS;
}
VGPU_EXPORT cusolverStatus_t cusolverDnXsytrs(cusolverDnHandle_t h, cublasFillMode_t uplo, int64_t n, int64_t nrhs,
                                              cudaDataType ta, const void* A, int64_t lda, const int64_t* ipiv,
                                              cudaDataType tb, void* B, int64_t ldb, void* unused11, size_t unused12, void* unused13, size_t unused14,
                                              int* info) {
  VGPU_DEFER_CALL(g_reg, stream_of(h), cusolverDnXsytrs, h, uplo, n, nrhs, ta, A, lda, ipiv, tb, B, ldb, unused11, unused12, unused13, unused14, info);
  if (!known(h)) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (!uplo_ok(uplo) || n < 0 || nrhs < 0 || lda < std::max<int64_t>(1, n) || ldb < std::max<int64_t>(1, n) ||
      n > INT32_MAX || lda > INT32_MAX || ldb > INT32_MAX || nrhs > INT32_MAX)
    return CUSOLVER_STATUS_INVALID_VALUE;
  if (ta != tb) return CUSOLVER_STATUS_INVALID_VALUE;
  set_info(info, 0);
  if (n == 0 || nrhs == 0) return CUSOLVER_STATUS_SUCCESS;
  switch (ta) {
    case CUDA_R_32F: return sytrs64<float>(uplo, n, nrhs, A, lda, ipiv, B, ldb);
    case CUDA_R_64F: return sytrs64<double>(uplo, n, nrhs, A, lda, ipiv, B, ldb);
    case CUDA_C_32F: return sytrs64<cuComplex>(uplo, n, nrhs, A, lda, ipiv, B, ldb);
    case CUDA_C_64F: return sytrs64<cuDoubleComplex>(uplo, n, nrhs, A, lda, ipiv, B, ldb);
    default: return CUSOLVER_STATUS_NOT_SUPPORTED;
  }
}

#include "cusolver_dense_more.inc"
#include "cusolver_irs.inc"
