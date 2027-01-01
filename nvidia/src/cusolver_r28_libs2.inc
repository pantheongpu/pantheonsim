// Round 28 part Q (patch 0073, docs/libs2-r28.md): the dense factorizations PyTorch's torch.linalg reaches, offered to the card's own cuSOLVER (turbo
// with a host GPU, VGPU_HOST_GPU_LIBS2=1). A part of cusolver_api.cpp. Real single and double precision; the card runs the entry point of the same name.
// The stream is waited for first, as the host path's first read of the matrix does.
namespace {

int r28_sol_type(cudaDataType t) { return t == CUDA_R_32F ? vgpu::hostgpu::kLibF32 : t == CUDA_R_64F ? vgpu::hostgpu::kLibF64 : -1; }
uint64_t r28_addr(const void* p) { return reinterpret_cast<uint64_t>(p); }

// LU: A (m x n, lda) in place, the pivots (none: no pivoting), info.
bool r28_getrf(R28Try& t, cusolverDnHandle_t h, int ty, int m, int n, void* A, int lda, int* ipiv, int* info) {
  using namespace vgpu::hostgpu;
  if (!r28_wanted(kL2Solver) || ty < 0 || m < 1 || n < 1 || !A || !info) return false;
  cudaStreamSynchronize(stream_of(h));
  Lib2Call c;
  c.family = kL2Solver;
  c.op = kL2Getrf;
  c.t = {lib2_matrix(r28_addr(A), ty, m, n, lda), lib2_span(r28_addr(ipiv), kLibI32, ipiv ? static_cast<uint64_t>(std::min(m, n)) : 0), lib2_span(r28_addr(info), kLibI32, 1)};
  c.i = {m, n, lda};
  lib2_regions(c, 0x1u, 0x7u);
  c.work = static_cast<double>(m) * n * std::min(m, n);
  return t.offer(c);
}
// Cholesky: the triangle `uplo` of A (n x n, lda) in place, info.
bool r28_potrf(R28Try& t, cusolverDnHandle_t h, cudaDataType type, cublasFillMode_t uplo, int64_t n, void* A, int64_t lda, int* info) {
  using namespace vgpu::hostgpu;
  const int ty = r28_sol_type(type);
  if (!r28_wanted(kL2Solver) || ty < 0 || n < 1 || !A || !info) return false;
  cudaStreamSynchronize(stream_of(h));
  Lib2Call c;
  c.family = kL2Solver;
  c.op = kL2Potrf;
  c.t = {lib2_matrix(r28_addr(A), ty, n, n, lda), lib2_span(r28_addr(info), kLibI32, 1)};
  c.i = {static_cast<int64_t>(uplo), n, lda};
  lib2_regions(c, 0x1u, 0x3u);
  c.work = static_cast<double>(n) * n * n;
  return t.offer(c);
}
// The symmetric eigenproblem of `batch` matrices: A (each n x n, lda) becomes the vectors (or is destroyed), W the values, info one a matrix.
bool r28_syev(R28Try& t, cusolverDnHandle_t h, cudaDataType ta, cudaDataType tw, cusolverEigMode_t jobz, cublasFillMode_t uplo, int64_t n, void* A, int64_t lda, void* W,
              int* info, int64_t batch) {
  using namespace vgpu::hostgpu;
  const int ty = r28_sol_type(ta);
  if (!r28_wanted(kL2Solver) || ty < 0 || ta != tw || n < 1 || batch < 1 || !A || !W || !info) return false;
  cudaStreamSynchronize(stream_of(h));
  Lib2Call c;
  c.family = kL2Solver;
  c.op = kL2Syevd;
  c.t = {lib2_span(r28_addr(A), ty, static_cast<uint64_t>(lda * n * batch)), lib2_span(r28_addr(W), ty, static_cast<uint64_t>(n * batch)),
         lib2_span(r28_addr(info), kLibI32, static_cast<uint64_t>(batch))};
  c.i = {static_cast<int64_t>(jobz), static_cast<int64_t>(uplo), n, lda, batch};
  lib2_regions(c, 0x1u, 0x7u);
  c.work = 9.0 * static_cast<double>(n) * n * n * static_cast<double>(batch);
  return t.offer(c);
}
// The Jacobi SVD: A (m x n, lda) is destroyed, S the min(m, n) values, U and V the vectors when asked for (economy: min(m, n) columns).
bool r28_gesvdj(R28Try& t, cusolverDnHandle_t h, int ty, cusolverEigMode_t jobz, int econ, int m, int n, void* A, int lda, void* S, void* U, int ldu, void* V, int ldv,
                int* info, int sweeps, double tol) {
  using namespace vgpu::hostgpu;
  if (!r28_wanted(kL2Solver) || ty < 0 || m < 1 || n < 1 || !A || !S || !info) return false;
  const bool vec = jobz == CUSOLVER_EIG_MODE_VECTOR;
  if (vec && (!U || !V || ldu < m || ldv < n)) return false;
  cudaStreamSynchronize(stream_of(h));
  const int k = std::min(m, n);
  Lib2Call c;
  c.family = kL2Solver;
  c.op = kL2Gesvdj;
  c.t = {lib2_matrix(r28_addr(A), ty, m, n, lda), lib2_span(r28_addr(S), ty, static_cast<uint64_t>(k)),
         vec ? lib2_matrix(r28_addr(U), ty, m, econ ? k : m, ldu) : Lib2Tensor{}, vec ? lib2_matrix(r28_addr(V), ty, n, econ ? k : n, ldv) : Lib2Tensor{},
         lib2_span(r28_addr(info), kLibI32, 1)};
  c.i = {static_cast<int64_t>(jobz), econ, m, n, lda, ldu, ldv, sweeps};
  c.d = {tol};
  lib2_regions(c, 0x1u, 0x1fu);
  c.work = 20.0 * static_cast<double>(m) * n * k;
  return t.offer(c);
}

}  // namespace
