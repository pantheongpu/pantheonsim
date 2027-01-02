// Round 28 part Q (patch 0073, docs/libs2-r28.md): CSR SpMV and SpMM offered to the card's own cuSPARSE (turbo with a host GPU, VGPU_HOST_GPU_LIBS2=1).
// A part of cusparse_api.cpp (inside its anonymous namespace, after the checks' helpers). One real precision throughout (single or double), one matrix
// (no batch), scalars the program holds on the host. The stream is waited for first.
int r28_sp_type(cudaDataType t) {
  using namespace vgpu::hostgpu;
  if ((t == CUDA_C_32F || t == CUDA_C_64F) && r36lm::process().flat) return t == CUDA_C_32F ? kLibF32 : kLibF64;   // (round 36 part J5: complex, two components an element)
  return t == CUDA_R_32F ? kLibF32 : t == CUDA_R_64F ? kLibF64 : -1;
}
int r36_sp_comps(cudaDataType t) { return t == CUDA_C_32F || t == CUDA_C_64F ? 2 : 1; }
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
  c->t = {r28_sp_index(A.rows_ptr, A.row_type, A.rows + 1), r28_sp_index(A.cols_ptr, A.col_type, A.nnz), lib2_span(reinterpret_cast<uint64_t>(A.values), ty, static_cast<uint64_t>(A.nnz), r36_sp_comps(ct))};
  return true;
}
// alpha and beta one behind the other, each in its real parts (round 36 part J5: complex ones have two).
std::vector<double> r36_sp_scalars(const void* alpha, const void* beta, cudaDataType ct) {
  std::vector<double> d;
  for (const void* p : {alpha, beta})
    for (int k = 0; k < r36_sp_comps(ct); ++k) {
      double v;
      float f;
      if (ct == CUDA_R_64F || ct == CUDA_C_64F) std::memcpy(&v, static_cast<const char*>(p) + 8 * k, 8);
      else std::memcpy(&f, static_cast<const char*>(p) + 4 * k, 4), v = f;
      d.push_back(v);
    }
  return d;
}
bool r36_sp_zero_beta(const std::vector<double>& d) { return d.back() == 0.0 && d[d.size() / 2] == 0.0; }
bool r28_spmv(R28Try& t, cusparseHandle_t h, cusparseOperation_t op, const void* alpha, const SpMat& A, const DnVec& X, const void* beta, const DnVec& Y, cudaDataType ct,
              cusparseSpMVAlg_t alg) {
  using namespace vgpu::hostgpu;
  if (!r28_wanted(kL2Sparse) || reinterpret_cast<const Handle*>(h)->mode != CUSPARSE_POINTER_MODE_HOST || X.type != ct || Y.type != ct || !X.values || !Y.values) return false;
  Lib2Call c;
  if (!r28_sp_matrix(A, ct, &c)) return false;
  r36cm_wait(stream_of(h));   // (round 36 part V7, patch 0185)
  const int ty = r28_sp_type(ct);
  c.op = kL2SpMV;
  c.t.push_back(lib2_span(reinterpret_cast<uint64_t>(X.values), ty, static_cast<uint64_t>(X.size), r36_sp_comps(ct)));
  c.t.push_back(lib2_span(reinterpret_cast<uint64_t>(Y.values), ty, static_cast<uint64_t>(Y.size), r36_sp_comps(ct)));
  c.i = {static_cast<int64_t>(op), A.rows, A.cols, A.nnz, static_cast<int64_t>(A.base), static_cast<int64_t>(A.row_type), static_cast<int64_t>(A.col_type), static_cast<int64_t>(alg)};
  c.d = r36_sp_scalars(alpha, beta, ct);
  lib2_regions(c, 0xfu | (r36_sp_zero_beta(c.d) ? 0u : 0x10u), 0x10u);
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
  r36cm_wait(stream_of(h));   // (round 36 part V7, patch 0185)
  const int ty = r28_sp_type(ct);
  const bool col = B.order == CUSPARSE_ORDER_COL;
  c.op = kL2SpMM;
  // (A dense matrix's memory: ld by the other dimension, whichever the order.)
  c.t.push_back(col ? lib2_matrix(reinterpret_cast<uint64_t>(B.values), ty, B.rows, B.cols, B.ld, r36_sp_comps(ct)) : lib2_matrix(reinterpret_cast<uint64_t>(B.values), ty, B.cols, B.rows, B.ld, r36_sp_comps(ct)));
  c.t.push_back(col ? lib2_matrix(reinterpret_cast<uint64_t>(C.values), ty, C.rows, C.cols, C.ld, r36_sp_comps(ct)) : lib2_matrix(reinterpret_cast<uint64_t>(C.values), ty, C.cols, C.rows, C.ld, r36_sp_comps(ct)));
  c.i = {static_cast<int64_t>(opA), A.rows, A.cols, A.nnz, static_cast<int64_t>(A.base), static_cast<int64_t>(A.row_type), static_cast<int64_t>(A.col_type), static_cast<int64_t>(alg),
         static_cast<int64_t>(opB), B.rows, B.cols, B.ld, C.rows, C.cols, C.ld, static_cast<int64_t>(B.order)};
  c.d = r36_sp_scalars(alpha, beta, ct);
  lib2_regions(c, 0xfu | (r36_sp_zero_beta(c.d) ? 0u : 0x10u), 0x10u);
  c.work = 64.0 * static_cast<double>(A.nnz) * static_cast<double>(opB == CUSPARSE_OPERATION_NON_TRANSPOSE ? B.cols : B.rows);
  return t.offer(c);
}

// Round 36 part J5 (patch 0174, VGPU_HOST_GPU_LIBS2_MORE=1): the index conversions PyTorch's sparse tensors make at every product, and the sparse product.
// `out`: C, in host memory (cusparseSpGEMM_copy delivers it).
bool r36_spgemm(R28Try& t, cusparseHandle_t h, const void* alpha, const SpMat& A, const SpMat& B, bool keeps_c, const SpMat& C, cudaDataType ct, cusparseSpGEMMAlg_t alg,
                vgpu::hostgpu::r36lm::SpGemmOut* out) {
  using namespace vgpu::hostgpu;
  if (!r36lm::process().flat || !r28_wanted(kL2Sparse) || keeps_c || reinterpret_cast<const Handle*>(h)->mode != CUSPARSE_POINTER_MODE_HOST || !alpha) return false;
  if (C.value_type != ct || A.row_type != B.row_type || A.col_type != B.col_type) return false;
  Lib2Call c, b;
  if (!r28_sp_matrix(A, ct, &c) || !r28_sp_matrix(B, ct, &b)) return false;
  cudaStreamSynchronize(stream_of(h));
  c.op = kL2SpGemm;
  c.t.insert(c.t.end(), b.t.begin(), b.t.end());
  for (const SpMat* m : {&A, &B})
    for (int64_t v : {m->rows, m->cols, m->nnz, static_cast<int64_t>(m->base), static_cast<int64_t>(m->row_type), static_cast<int64_t>(m->col_type)}) c.i.push_back(v);
  c.i.push_back(static_cast<int64_t>(alg));
  c.d = r36_sp_scalars(alpha, alpha, ct);
  c.d.resize(c.d.size() / 2);
  c.flat.args = {r36lm::fi(static_cast<int64_t>(reinterpret_cast<intptr_t>(out)))};
  lib2_regions(c, 0x3fu, 0u);
  c.work = 64.0 * static_cast<double>(A.nnz + B.nnz) * std::max(1.0, static_cast<double>(B.nnz) / static_cast<double>(B.rows));
  return t.offer(c);
}
bool r36_index_conversion(R28Try& t, cusparseHandle_t h, const char* name, const int* in, int64_t n_in, int nnz, int m, int* out, int64_t n_out, cusparseIndexBase_t base) {
  using namespace vgpu::hostgpu;
  if (!R36Flat::wanted(kL2Sparse) || nnz < 1 || m < 1 || !in || !out) return false;
  r36cm_wait(stream_of(h));   // (round 36 part V7, patch 0185)
  R36Flat f(kL2Sparse, name, 16.0 * (static_cast<double>(nnz) + m));
  const auto a = f.mem(in, n_in, true, false), o = f.mem(out, n_out, false, true);
  return f.go(t, {a, r36lm::fi(nnz), r36lm::fi(m), o, r36lm::fi(static_cast<int64_t>(base))});
}
