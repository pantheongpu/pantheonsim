// Round 36 part J5 (patch 0174, docs/libaudit-r36.md): cuSOLVER's other dense routines on the card's own cuSOLVER (VGPU_HOST_GPU_LIBS2_MORE=1), called by name
// (common_r36_flat.inc). A part of cusolver_api.cpp. Each is offered after the shim's argument checks; the entry point is the program's own.
#include "common_r36_flat.inc"
#define R36_SOL(name) (std::string("cusolverDn") + R36Num<T>::letter + (name))
#define R36_QN(real, cplx) R36_SOL(R36Num<T>::comps == 1 ? (real) : (cplx))
namespace {

using vgpu::hostgpu::kL2Solver;
using vgpu::hostgpu::r36lm::fi;
using vgpu::hostgpu::r36lm::fk;
using vgpu::hostgpu::r36lm::kOutCount;
using vgpu::hostgpu::r36lm::kHostBytes;
using vgpu::hostgpu::r36lm::kHostWork;
using vgpu::hostgpu::r36lm::kJacobi;
using vgpu::hostgpu::r36lm::kOutBytes;
using vgpu::hostgpu::r36lm::kOutHostBytes;
using vgpu::hostgpu::r36lm::kParams;
using vgpu::hostgpu::r36lm::kWork;
using vgpu::hostgpu::r36lm::kWorkCount;

inline double r36_cube(double a, double b, double c) { return a * b * c; }

template <class T>
bool r36_geqrf(R28Try& t, cusolverDnHandle_t h, int m, int n, T* A, int lda, T* tau, int* info) {
  if (!R36Flat::wanted(kL2Solver) || m < 1 || n < 1 || !A || !tau || !info) return false;
  cudaStreamSynchronize(stream_of(h));
  R36Flat f(kL2Solver, R36_SOL("geqrf"), r36_cube(m, n, std::min(m, n)));
  const auto a = f.mat(A, m, n, lda, true, true), ta = f.mem(tau, std::min(m, n), false, true), in = f.mem(info, 1, false, true);
  return f.go(t, {fi(m), fi(n), a, fi(lda), ta, fk(kWork), fk(kWorkCount), in}, R36_SOL("geqrf_bufferSize"), {fi(m), fi(n), a, fi(lda), fk(kOutCount)}, sizeof(T));
}
template <class T>
bool r36_orgqr(R28Try& t, cusolverDnHandle_t h, int m, int n, int k, T* A, int lda, const T* tau, int* info) {
  if (!R36Flat::wanted(kL2Solver) || m < 1 || n < 1 || k < 1 || k > n || n > m || lda < m || !A || !tau || !info) return false;
  cudaStreamSynchronize(stream_of(h));
  R36Flat f(kL2Solver, R36_QN("orgqr", "ungqr"), r36_cube(m, n, k));
  const auto a = f.mat(A, m, n, lda, true, true), ta = f.mem(tau, k, true, false), in = f.mem(info, 1, false, true);
  return f.go(t, {fi(m), fi(n), fi(k), a, fi(lda), ta, fk(kWork), fk(kWorkCount), in}, R36_QN("orgqr_bufferSize", "ungqr_bufferSize"),
              {fi(m), fi(n), fi(k), a, fi(lda), ta, fk(kOutCount)}, sizeof(T));
}
template <class T>
bool r36_ormqr(R28Try& t, cusolverDnHandle_t h, cublasSideMode_t side, cublasOperation_t trans, int m, int n, int k, const T* A, int lda, const T* tau, T* C, int ldc,
               int* info) {
  const int rows = side == CUBLAS_SIDE_LEFT ? m : n;
  if (!R36Flat::wanted(kL2Solver) || m < 1 || n < 1 || k < 1 || k > rows || lda < rows || ldc < m || !A || !tau || !C || !info) return false;
  cudaStreamSynchronize(stream_of(h));
  R36Flat f(kL2Solver, R36_QN("ormqr", "unmqr"), r36_cube(m, n, k));
  const auto a = f.mat(A, rows, k, lda, true, false), ta = f.mem(tau, k, true, false), c = f.mat(C, m, n, ldc, true, true), in = f.mem(info, 1, false, true);
  return f.go(t, {fi(side), fi(trans), fi(m), fi(n), fi(k), a, fi(lda), ta, c, fi(ldc), fk(kWork), fk(kWorkCount), in}, R36_QN("ormqr_bufferSize", "unmqr_bufferSize"),
              {fi(side), fi(trans), fi(m), fi(n), fi(k), a, fi(lda), ta, c, fi(ldc), fk(kOutCount)}, sizeof(T));
}
template <class T>
bool r36_potrs(R28Try& t, cusolverDnHandle_t h, cublasFillMode_t uplo, int n, int nrhs, const T* A, int lda, T* B, int ldb, int* info) {
  if (!R36Flat::wanted(kL2Solver) || n < 1 || nrhs < 1 || lda < n || ldb < n || !A || !B || !info) return false;
  cudaStreamSynchronize(stream_of(h));
  R36Flat f(kL2Solver, R36_SOL("potrs"), r36_cube(n, n, nrhs));
  const auto a = f.mat(A, n, n, lda, true, false), b = f.mat(B, n, nrhs, ldb, true, true), in = f.mem(info, 1, false, true);
  return f.go(t, {fi(uplo), fi(n), fi(nrhs), a, fi(lda), b, fi(ldb), in});
}
template <class T>
bool r36_getrs(R28Try& t, cusolverDnHandle_t h, cublasOperation_t trans, int n, int nrhs, const T* A, int lda, const int* ipiv, T* B, int ldb, int* info) {
  if (!R36Flat::wanted(kL2Solver) || n < 1 || nrhs < 1 || lda < n || ldb < n || !A || !B || !info || !ipiv) return false;
  cudaStreamSynchronize(stream_of(h));
  R36Flat f(kL2Solver, R36_SOL("getrs"), r36_cube(n, n, nrhs));
  const auto a = f.mat(A, n, n, lda, true, false), p = f.mem(ipiv, n, true, false), b = f.mat(B, n, nrhs, ldb, true, true), in = f.mem(info, 1, false, true);
  return f.go(t, {fi(trans), fi(n), fi(nrhs), a, fi(lda), p, b, fi(ldb), in});
}
// R: the eigenvalues' real type.
template <class T, class R>
bool r36_syevd(R28Try& t, cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, T* A, int lda, R* W, int* info) {
  if (!R36Flat::wanted(kL2Solver) || n < 1 || lda < n || !A || !W || !info) return false;
  cudaStreamSynchronize(stream_of(h));
  R36Flat f(kL2Solver, R36_QN("syevd", "heevd"), 9.0 * r36_cube(n, n, n));
  const auto a = f.mat(A, n, n, lda, true, true), w = f.mem(W, n, false, true), in = f.mem(info, 1, false, true);
  return f.go(t, {fi(jobz), fi(uplo), fi(n), a, fi(lda), w, fk(kWork), fk(kWorkCount), in}, R36_QN("syevd_bufferSize", "heevd_bufferSize"),
              {fi(jobz), fi(uplo), fi(n), a, fi(lda), w, fk(kOutCount)}, sizeof(T));
}
template <class T, class R>
bool r36_gesvd(R28Try& t, cusolverDnHandle_t h, signed char jobu, signed char jobvt, int m, int n, T* A, int lda, R* S, T* U, int ldu, T* VT, int ldvt, int* info) {
  const auto plain = [](signed char j) { return j == 'A' || j == 'S' || j == 'N'; };
  if (!R36Flat::wanted(kL2Solver) || n < 1 || m < n || lda < m || !plain(jobu) || !plain(jobvt) || !A || !S || !info) return false;
  if ((jobu != 'N' && (!U || ldu < m)) || (jobvt != 'N' && (!VT || ldvt < n))) return false;
  cudaStreamSynchronize(stream_of(h));
  R36Flat f(kL2Solver, R36_SOL("gesvd"), 20.0 * r36_cube(m, n, n));
  const auto a = f.mat(A, m, n, lda, true, true), s = f.mem(S, n, false, true), u = jobu == 'N' ? fi(0) : f.mat(U, m, jobu == 'A' ? m : n, ldu, false, true),
             v = jobvt == 'N' ? fi(0) : f.mat(VT, n, n, ldvt, false, true), in = f.mem(info, 1, false, true);
  return f.go(t, {fi(jobu), fi(jobvt), fi(m), fi(n), a, fi(lda), s, u, fi(ldu), v, fi(ldvt), fk(kWork), fk(kWorkCount), fi(0), in}, R36_SOL("gesvd_bufferSize"),
              {fi(m), fi(n), fk(kOutCount)}, sizeof(T));
}
// The approximate SVD of `batch` tall matrices, sA apart. nrm is a host array of `batch` doubles.
template <class T, class R>
bool r36_gesvda(R28Try& t, cusolverDnHandle_t h, cusolverEigMode_t jobz, int rank, int m, int n, const T* A, int lda, long long sA, R* S, long long sS, T* U, int ldu, long long sU,
                T* V, int ldv, long long sV, int* info, double* nrm, int batch) {
  if (!R36Flat::wanted(kL2Solver) || batch < 1 || lda < m || !A || !S || !info) return false;
  if (batch > 1 && (sA < static_cast<long long>(lda) * n || sS < rank || sU < static_cast<long long>(ldu) * rank || sV < static_cast<long long>(ldv) * rank)) return false;
  if (!U || !V || ldu < m || ldv < n) return false;   // (also without vectors, as for gesvdjBatched below)
  cudaStreamSynchronize(stream_of(h));
  R36Flat f(kL2Solver, R36_SOL("gesvdaStridedBatched"), 20.0 * r36_cube(m, n, n) * batch);
  const auto last = [&](long long stride, long long one) { return stride * (batch - 1) + one; };
  // (a written one is read too: what lies between its matrices comes back as it was)
  const auto a = f.mem(A, last(sA, static_cast<long long>(lda) * n), true, false), s = f.mem(S, last(sS, rank), true, true),
             u = f.mem(U, last(sU, static_cast<long long>(ldu) * rank), true, true),
             v = f.mem(V, last(sV, static_cast<long long>(ldv) * rank), true, true), in = f.mem(info, batch, false, true);
  return f.go(t, {fi(jobz), fi(rank), fi(m), fi(n), a, fi(lda), fi(sA), s, fi(sS), u, fi(ldu), fi(sU), v, fi(ldv), fi(sV), fk(kWork), fk(kWorkCount), in,
                  fi(reinterpret_cast<int64_t>(nrm)), fi(batch)},
              R36_SOL("gesvdaStridedBatched_bufferSize"),
              {fi(jobz), fi(rank), fi(m), fi(n), a, fi(lda), fi(sA), s, fi(sS), u, fi(ldu), fi(sU), v, fi(ldv), fi(sV), fk(kOutCount), fi(batch)}, sizeof(T));
}
template <class T>
std::vector<T*> r36_pointers(const T* const* array, int batch) {
  std::vector<T*> p(static_cast<size_t>(std::max(batch, 0)));
  if (!p.empty() && cudaMemcpy(p.data(), array, p.size() * sizeof(T*), cudaMemcpyDeviceToHost) != cudaSuccess) p.clear();
  return p;
}
template <class T>
bool r36_potrf_batched(R28Try& t, cusolverDnHandle_t h, cublasFillMode_t uplo, int n, T* const* A, int lda, int* infos, int batch) {
  if (!R36Flat::wanted(kL2Solver) || n < 1 || batch < 1 || lda < n || !A || !infos) return false;
  cudaStreamSynchronize(stream_of(h));
  R36Flat f(kL2Solver, R36_SOL("potrfBatched"), r36_cube(n, n, n) * batch);
  const auto a = f.list<T>(A, r36_pointers<T>(A, batch), n, n, lda, true, true), in = f.mem(infos, batch, false, true);
  return f.go(t, {fi(uplo), fi(n), a, fi(lda), in, fi(batch)});
}

// The 64-bit entry points (T: the matrices' type, `ty` its cudaDataType).
template <class T>
bool r36_xgeqrf(R28Try& t, cusolverDnHandle_t h, int64_t m, int64_t n, cudaDataType ty, void* A, int64_t lda, void* tau, int* info) {
  if (!R36Flat::wanted(kL2Solver) || m < 1 || n < 1 || lda < m || !A || !tau || !info) return false;
  cudaStreamSynchronize(stream_of(h));
  const int64_t k = std::min(m, n);
  R36Flat f(kL2Solver, "cusolverDnXgeqrf", r36_cube(static_cast<double>(m), static_cast<double>(n), static_cast<double>(k)));
  const auto a = f.mat(static_cast<const T*>(A), m, n, lda, true, true), ta = f.mem(static_cast<const T*>(tau), k, false, true), in = f.mem(info, 1, false, true);
  return f.go(t, {fk(kParams), fi(m), fi(n), fi(ty), a, fi(lda), fi(ty), ta, fi(ty), fk(kWork), fk(kWorkCount), fk(kHostWork), fk(kHostBytes), in}, "cusolverDnXgeqrf_bufferSize",
              {fk(kParams), fi(m), fi(n), fi(ty), a, fi(lda), fi(ty), ta, fi(ty), fk(kOutBytes), fk(kOutHostBytes)});
}
template <class T>
bool r36_xpotrs(R28Try& t, cusolverDnHandle_t h, cublasFillMode_t uplo, int64_t n, int64_t nrhs, cudaDataType ty, const void* A, int64_t lda, void* B, int64_t ldb, int* info) {
  if (!R36Flat::wanted(kL2Solver) || n < 1 || nrhs < 1 || lda < n || ldb < n || !A || !B || !info) return false;
  cudaStreamSynchronize(stream_of(h));
  R36Flat f(kL2Solver, "cusolverDnXpotrs", r36_cube(static_cast<double>(n), static_cast<double>(n), static_cast<double>(nrhs)));
  const auto a = f.mat(static_cast<const T*>(A), n, n, lda, true, false), b = f.mat(static_cast<const T*>(B), n, nrhs, ldb, true, true), in = f.mem(info, 1, false, true);
  return f.go(t, {fk(kParams), fi(uplo), fi(n), fi(nrhs), fi(ty), a, fi(lda), fi(ty), b, fi(ldb), in});
}
// R, tr: the eigenvalues' type.
template <class T, class R>
bool r36_xsyev_batched(R28Try& t, cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, int64_t n, cudaDataType ty, T* A, int64_t lda, cudaDataType tr, R* W, int* info,
                       int64_t batch) {
  if (!R36Flat::wanted(kL2Solver) || n < 1 || batch < 1 || lda < n || !A || !W || !info) return false;
  cudaStreamSynchronize(stream_of(h));
  R36Flat f(kL2Solver, "cusolverDnXsyevBatched", 9.0 * r36_cube(static_cast<double>(n), static_cast<double>(n), static_cast<double>(n)) * static_cast<double>(batch));
  const auto a = f.mem(A, lda * n * batch, true, true), w = f.mem(W, n * batch, false, true), in = f.mem(info, batch, false, true);
  return f.go(t, {fk(kParams), fi(jobz), fi(uplo), fi(n), fi(ty), a, fi(lda), fi(tr), w, fi(ty), fk(kWork), fk(kWorkCount), fk(kHostWork), fk(kHostBytes), in, fi(batch)},
              "cusolverDnXsyevBatched_bufferSize", {fk(kParams), fi(jobz), fi(uplo), fi(n), fi(ty), a, fi(lda), fi(tr), w, fi(ty), fk(kOutBytes), fk(kOutHostBytes), fi(batch)});
}
// `batch` matrices one behind another: full U (m x m) and V (n x n) each.
template <class T, class R>
bool r36_gesvdj_batched(R28Try& t, cusolverDnHandle_t h, cusolverEigMode_t jobz, int m, int n, T* A, int lda, R* S, T* U, int ldu, T* V, int ldv, int* info, double tol, int sweeps,
                        int sort, int batch) {
  const bool vec = jobz == CUSOLVER_EIG_MODE_VECTOR;
  if (!R36Flat::wanted(kL2Solver) || m < 1 || n < 1 || batch < 1 || lda < m || !A || !S || !info || !U || !V || ldu < m || ldv < n) return false;   // (U and V also without vectors: the card's routine faults on null ones)
  cudaStreamSynchronize(stream_of(h));
  R36Flat f(kL2Solver, R36_SOL("gesvdjBatched"), 20.0 * r36_cube(m, n, std::min(m, n)) * batch);
  f.c.flat.jacobi_tol = tol;
  f.c.flat.jacobi_sweeps = sweeps;
  f.c.flat.jacobi_sort = sort;
  const int64_t b = batch;
  const auto a = f.mem(A, b * lda * n, true, true), s = f.mem(S, b * std::min(m, n), false, true), u = f.mem(U, b * ldu * m, !vec || ldu > m, true),
             v = f.mem(V, b * ldv * n, !vec || ldv > n, true), in = f.mem(info, b, false, true);
  return f.go(t, {fi(jobz), fi(m), fi(n), a, fi(lda), s, u, fi(ldu), v, fi(ldv), fk(kWork), fk(kWorkCount), in, fk(kJacobi), fi(batch)}, R36_SOL("gesvdjBatched_bufferSize"),
              {fi(jobz), fi(m), fi(n), a, fi(lda), s, u, fi(ldu), v, fi(ldv), fk(kOutCount), fk(kJacobi), fi(batch)}, sizeof(T));
}

}  // namespace
#undef R36_QN
#undef R36_SOL
