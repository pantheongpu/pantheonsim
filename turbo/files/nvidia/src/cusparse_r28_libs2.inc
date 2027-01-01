// Round 28 part Q (patch 0073, docs/libs2-r28.md): CSR SpMV and SpMM offered to the card's own cuSPARSE (turbo with a host GPU, VGPU_HOST_GPU_LIBS2=1).
// A part of cusparse_api.cpp (inside its anonymous namespace, after the checks' helpers). One real precision throughout (single or double), one matrix
// (no batch), scalars the program holds on the host. The stream is waited for first.
int r28_sp_type(cudaDataType t) { return t == CUDA_R_32F ? vgpu::hostgpu::kLibF32 : t == CUDA_R_64F ? vgpu::hostgpu::kLibF64 : -1; }
// An index array as a span of 32-bit words (64-bit indices: two words each): it is only moved, never compared.
vgpu::hostgpu::Lib2Tensor r28_sp_index(const void* p, cusparseIndexType_t it, int64_t n) {
  return vgpu::hostgpu::lib2_span(reinterpret_cast<uint64_t>(p), vgpu::hostgpu::kLibI32, static_cast<uint64_t>(n) * (it == CUSPARSE_INDEX_64I ? 2 : 1));
}
bool r28_sp_matrix(const SpMat& A, cudaDataType ct, vgpu::hostgpu::Lib2Call* c) {
  using namespace vgpu::hostgpu;
  const int ty = r28_sp_type(ct);
  if (ty < 0 || A.format != CUSPARSE_FORMAT_CSR || A.batch != 1 || A.value_type != ct || A.rows < 1 || A.cols < 1 || A.nnz < 1 || !A.rows_ptr || !A.cols_ptr || !A.values)
    return false;
  if ((A.row_type != CUSPARSE_INDEX_32I && A.row_type != CUSPARSE_INDEX_64I) || (A.col_type != CUSPARSE_INDEX_32I && A.col_type != CUSPARSE_INDEX_64I)) return false;
  c->family = kL2Sparse;
  c->t = {r28_sp_index(A.rows_ptr, A.row_type, A.rows + 1), r28_sp_index(A.cols_ptr, A.col_type, A.nnz), lib2_span(reinterpret_cast<uint64_t>(A.values), ty, static_cast<uint64_t>(A.nnz))};
  return true;
}
double r28_sp_scalar(const void* p, cudaDataType ct) {
  if (ct == CUDA_R_64F) { double v; std::memcpy(&v, p, 8); return v; }
  float v; std::memcpy(&v, p, 4); return v;
}
bool r28_spmv(R28Try& t, cusparseHandle_t h, cusparseOperation_t op, const void* alpha, const SpMat& A, const DnVec& X, const void* beta, const DnVec& Y, cudaDataType ct,
              cusparseSpMVAlg_t alg) {
  using namespace vgpu::hostgpu;
  if (!r28_wanted(kL2Sparse) || reinterpret_cast<const Handle*>(h)->mode != CUSPARSE_POINTER_MODE_HOST || X.type != ct || Y.type != ct || !X.values || !Y.values) return false;
  Lib2Call c;
  if (!r28_sp_matrix(A, ct, &c)) return false;
  cudaStreamSynchronize(stream_of(h));
  const int ty = r28_sp_type(ct);
  c.op = kL2SpMV;
  c.t.push_back(lib2_span(reinterpret_cast<uint64_t>(X.values), ty, static_cast<uint64_t>(X.size)));
  c.t.push_back(lib2_span(reinterpret_cast<uint64_t>(Y.values), ty, static_cast<uint64_t>(Y.size)));
  c.i = {static_cast<int64_t>(op), A.rows, A.cols, A.nnz, static_cast<int64_t>(A.base), static_cast<int64_t>(A.row_type), static_cast<int64_t>(A.col_type), static_cast<int64_t>(alg)};
  c.d = {r28_sp_scalar(alpha, ct), r28_sp_scalar(beta, ct)};
  lib2_regions(c, 0xfu | (c.d[1] != 0.0 ? 0x10u : 0u), 0x10u);
  c.work = 64.0 * static_cast<double>(A.nnz);   // (the host path's cost a stored entry, against a cuBLAS product's unit a multiply-add)
  return t.offer(c);
}
bool r28_spmm(R28Try& t, cusparseHandle_t h, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha, const SpMat& A, const DnMat& B, const void* beta,
              const DnMat& C, cudaDataType ct, cusparseSpMMAlg_t alg) {
  using namespace vgpu::hostgpu;
  if (!r28_wanted(kL2Sparse) || reinterpret_cast<const Handle*>(h)->mode != CUSPARSE_POINTER_MODE_HOST || B.type != ct || C.type != ct || !B.values || !C.values) return false;
  if (B.batch != 1 || C.batch != 1 || B.order != C.order || B.rows < 1 || B.cols < 1 || C.rows < 1 || C.cols < 1) return false;
  Lib2Call c;
  if (!r28_sp_matrix(A, ct, &c)) return false;
  cudaStreamSynchronize(stream_of(h));
  const int ty = r28_sp_type(ct);
  const bool col = B.order == CUSPARSE_ORDER_COL;
  c.op = kL2SpMM;
  // (A dense matrix's memory: ld by the other dimension, whichever the order.)
  c.t.push_back(col ? lib2_matrix(reinterpret_cast<uint64_t>(B.values), ty, B.rows, B.cols, B.ld) : lib2_matrix(reinterpret_cast<uint64_t>(B.values), ty, B.cols, B.rows, B.ld));
  c.t.push_back(col ? lib2_matrix(reinterpret_cast<uint64_t>(C.values), ty, C.rows, C.cols, C.ld) : lib2_matrix(reinterpret_cast<uint64_t>(C.values), ty, C.cols, C.rows, C.ld));
  c.i = {static_cast<int64_t>(opA), A.rows, A.cols, A.nnz, static_cast<int64_t>(A.base), static_cast<int64_t>(A.row_type), static_cast<int64_t>(A.col_type), static_cast<int64_t>(alg),
         static_cast<int64_t>(opB), B.rows, B.cols, B.ld, C.rows, C.cols, C.ld, static_cast<int64_t>(B.order)};
  c.d = {r28_sp_scalar(alpha, ct), r28_sp_scalar(beta, ct)};
  lib2_regions(c, 0xfu | (c.d[1] != 0.0 ? 0x10u : 0u), 0x10u);
  c.work = 64.0 * static_cast<double>(A.nnz) * static_cast<double>(opB == CUSPARSE_OPERATION_NON_TRANSPOSE ? B.cols : B.rows);
  return t.offer(c);
}
