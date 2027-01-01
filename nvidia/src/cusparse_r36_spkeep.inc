// Round 36 part W7 (patch 0186, docs/spgemm-r36.md): the generic API's stateful and less common routines offered to the card's cuSPARSE
// (VGPU_HOST_GPU_LIBS2_MORE_SPARSE=1). A part of cusparse_api.cpp, inside its anonymous namespace after cusparse_r28_libs2.inc. What a call needs is in
// vgpu/host_gpu_r36_spkeep.hpp. A call the card does not take is computed on the host, which needs nothing of what the card kept: a product is made again
// from its operands, a solve reads the matrix.
std::atomic<uint64_t> g_r36sk_next{1};

bool r36sk_wanted(cusparseHandle_t h) {
  // (not in a verify run, which computes each call on both sides: a kept product or analysis has no result to compare yet, and orders within a row differ)
  static const bool verify = vgpu::hostgpu::lib2_switches([](const char* n) -> const char* { return vgpu::hostgpu::r28_env(n); }).verify;
  return !verify && vgpu::hostgpu::r36sk::process_on() && r28_wanted(vgpu::hostgpu::kL2Sparse) && known(h) && reinterpret_cast<const Handle*>(h)->mode == CUSPARSE_POINTER_MODE_HOST;
}

// What the card keeps for a descriptor of the program's; given back with it.
struct R36SkTicket {
  uint64_t id = 0;
  int dev = 0;
  R36SkTicket() = default;
  R36SkTicket(const R36SkTicket&) = delete;
  R36SkTicket& operator=(const R36SkTicket&) = delete;
  ~R36SkTicket() { drop(); }
  void drop() {
    if (!id) return;
    vgpu::hostgpu::Lib2Call c;
    c.family = vgpu::hostgpu::kL2Sparse;
    c.op = vgpu::hostgpu::kL2SpKeep;
    c.sk.step = vgpu::hostgpu::r36sk::kRelease;
    c.sk.ticket = id;
    id = 0;
    vgpu_turbo_lib2_call_v1(dev, &c);
  }
};

struct R36SkCall {   // a call being filled
  vgpu::hostgpu::Lib2Call c;
  uint32_t rd = 0, wr = 0;
  bool ok = true;
  R36SkCall(int step, double work) {
    c.family = vgpu::hostgpu::kL2Sparse;
    c.op = vgpu::hostgpu::kL2SpKeep;
    c.sk.step = step;
    c.work = work;
  }
  int32_t tensor(const vgpu::hostgpu::Lib2Tensor& t, bool read, bool write) {
    if (!t.addr || !t.bytes() || c.t.size() >= 32) {
      ok = false;
      return -1;
    }
    const uint32_t bit = 1u << c.t.size();
    if (read) rd |= bit;
    if (write) wr |= bit;
    c.t.push_back(t);
    return static_cast<int32_t>(c.t.size()) - 1;
  }
  // A CSR, CSC or COO matrix of the four plain types; how its structure and its values are used.
  void matrix(const SpMat& A, bool read_ix, bool write_ix, bool read_val, bool write_val, bool arrays = true) {
    vgpu::hostgpu::r36sk::Mat m;
    const bool coo = A.format == CUSPARSE_FORMAT_COO;
    const auto index = [](cusparseIndexType_t t) { return t == CUSPARSE_INDEX_32I || t == CUSPARSE_INDEX_64I; };
    if ((A.format != CUSPARSE_FORMAT_CSR && A.format != CUSPARSE_FORMAT_CSC && !coo) || A.batch != 1 || r28_sp_type(A.value_type) < 0 || !index(A.row_type) || !index(A.col_type) ||
        A.rows < 1 || A.cols < 1) {
      ok = false;
      return;
    }
    m.format = static_cast<int32_t>(A.format);
    m.type = static_cast<int32_t>(A.value_type);
    m.base = static_cast<int32_t>(A.base);
    m.off_type = static_cast<int32_t>(A.row_type);
    m.idx_type = static_cast<int32_t>(A.col_type);
    m.rows = A.rows;
    m.cols = A.cols;
    m.nnz = A.nnz;
    if (arrays) {
      m.t[0] = tensor(r28_sp_index(A.rows_ptr, A.row_type, coo ? A.nnz : (A.format == CUSPARSE_FORMAT_CSR ? A.rows : A.cols) + 1), read_ix, write_ix);
      m.t[1] = tensor(r28_sp_index(A.cols_ptr, A.col_type, A.nnz), read_ix, write_ix);
      m.t[2] = tensor(vgpu::hostgpu::lib2_span(reinterpret_cast<uint64_t>(A.values), r28_sp_type(A.value_type), static_cast<uint64_t>(A.nnz), r36_sp_comps(A.value_type)), read_val, write_val);
    }
    c.sk.m.push_back(m);
  }
  void vector(const DnVec& x, bool read, bool write) {
    vgpu::hostgpu::r36sk::Dense v;
    if (r28_sp_type(x.type) < 0 || x.size < 1 || !x.values) { ok = false; return; }
    v.rows = x.size;
    v.type = static_cast<int32_t>(x.type);
    v.addr = reinterpret_cast<uint64_t>(x.values);
    if (read || write) v.t = tensor(vgpu::hostgpu::lib2_span(v.addr, r28_sp_type(x.type), static_cast<uint64_t>(x.size), r36_sp_comps(x.type)), read, write);
    c.sk.v.push_back(v);
  }
  void dense(const DnMat& x, bool read, bool write) {
    vgpu::hostgpu::r36sk::Dense v;
    if (r28_sp_type(x.type) < 0 || x.rows < 1 || x.cols < 1 || !x.values || x.batch != 1) { ok = false; return; }
    const bool col = x.order == CUSPARSE_ORDER_COL;
    v.rows = x.rows;
    v.cols = x.cols;
    v.ld = x.ld;
    v.type = static_cast<int32_t>(x.type);
    v.order = static_cast<int32_t>(x.order);
    v.addr = reinterpret_cast<uint64_t>(x.values);
    if (read || write) v.t = tensor(vgpu::hostgpu::lib2_matrix(v.addr, r28_sp_type(x.type), col ? x.rows : x.cols, col ? x.cols : x.rows, x.ld, r36_sp_comps(x.type)), read, write);
    c.sk.v.push_back(v);
  }
  bool go(R28Try& t, cusparseHandle_t h) {
    if (!ok) return false;
    if (vgpu::hostgpu::r37ls::queues(c)) r36cm_wait(stream_of(h));   // (round 37 part H, patch 0202)
    else cudaStreamSynchronize(stream_of(h));
    vgpu::hostgpu::lib2_regions(c, rd, wr);
    return t.offer(c);
  }
  bool keep(R28Try& t, cusparseHandle_t h, R36SkTicket* k) {   // (one that leaves something under a new ticket)
    k->drop();
    c.sk.ticket = g_r36sk_next.fetch_add(1, std::memory_order_relaxed);
    if (!go(t, h)) return false;
    k->id = c.sk.ticket;
    k->dev = t.dev;
    return true;
  }
};
bool r36sk_same(std::initializer_list<cudaDataType> types, cudaDataType ct) {
  for (cudaDataType t : types)
    if (t != ct) return false;
  return r28_sp_type(ct) >= 0;
}

// ---- C = alpha A B ----
bool r36sk_gemm_keep(R28Try& t, cusparseHandle_t h, const void* alpha, const SpMat& A, const SpMat& B, bool keeps_c, const SpMat& C, cudaDataType ct, cusparseSpGEMMAlg_t alg, R36SkTicket* k,
                     int64_t* nnz) {
  if (!r36sk_wanted(h) || !alpha || keeps_c || !r36sk_same({A.value_type, B.value_type, C.value_type}, ct)) return false;
  // (the card's library takes three CSR matrices of one base and one pair of index types)
  for (const SpMat* m : {&A, &B, &C})
    if (m->format != CUSPARSE_FORMAT_CSR || m->base != A.base || m->row_type != A.row_type || m->col_type != A.col_type) return false;
  R36SkCall q(vgpu::hostgpu::r36sk::kGemmKeep, 64.0 * static_cast<double>(A.nnz + B.nnz) * std::max(1.0, static_cast<double>(B.nnz) / static_cast<double>(std::max<int64_t>(B.rows, 1))));
  q.matrix(A, true, false, true, false);
  q.matrix(B, true, false, true, false);
  SpMat c = C;
  c.nnz = 0;
  q.matrix(c, false, false, false, false, false);
  q.c.sk.o = {static_cast<int64_t>(alg)};
  q.c.d = r36_sp_scalars(alpha, alpha, ct);
  for (size_t i = q.c.d.size() / 2; i < q.c.d.size(); ++i) q.c.d[i] = 0.0;
  q.c.sk.nnz = nnz;
  return q.keep(t, h, k);
}
bool r36sk_gemm_copy(R28Try& t, cusparseHandle_t h, const void* alpha, const SpMat& C, cudaDataType ct, cusparseSpGEMMAlg_t alg, const R36SkTicket& k) {
  if (!k.id || !r36sk_wanted(h) || !alpha || !r36sk_same({C.value_type}, ct)) return false;
  R36SkCall q(vgpu::hostgpu::r36sk::kGemmCopy, 64.0 * static_cast<double>(C.nnz));
  q.c.must = true;   // (the product is on the card, whatever the router thinks of the call)
  q.matrix(C, false, true, false, true);
  q.c.sk.m.clear();   // (the card's own descriptor of C was made with the product)
  q.c.sk.o = {static_cast<int64_t>(alg)};
  q.c.d = r36_sp_scalars(alpha, alpha, ct);   // (the values are scaled by the copy, with the scalar it is given)
  for (size_t i = q.c.d.size() / 2; i < q.c.d.size(); ++i) q.c.d[i] = 0.0;
  q.c.sk.ticket = k.id;
  return q.go(t, h);
}

// ---- op(A) y = alpha x, and with matrices ----
struct R36SkTri {   // what the two kinds of solve have in common
  bool mm;
  cusparseOperation_t opA, opB;
  int alg;
  std::vector<int64_t> o() const { return {mm ? 1 : 0, static_cast<int64_t>(opA), static_cast<int64_t>(opB), alg}; }
};
bool r36sk_tri_keep(R28Try& t, cusparseHandle_t h, const R36SkTri& w, const void* alpha, const SpMat& A, const DnVec* x, const DnVec* y, const DnMat* B, const DnMat* C, cudaDataType ct,
                    R36SkTicket* k) {
  if (!r36sk_wanted(h) || !alpha || (A.format != CUSPARSE_FORMAT_CSR && A.format != CUSPARSE_FORMAT_COO)) return false;
  if (!r36sk_same({A.value_type, w.mm ? B->type : x->type, w.mm ? C->type : y->type}, ct)) return false;
  // (a solve of the simulator's costs an entry about what a stored entry of its products does, and more with columns)
  R36SkCall q(vgpu::hostgpu::r36sk::kTriKeep, 64.0 * static_cast<double>(A.nnz) * (w.mm ? static_cast<double>(std::max<int64_t>(C->cols, 1)) : 1.0));
  q.matrix(A, true, false, true, false);
  if (!q.ok) return false;
  q.c.sk.m[0].fill = static_cast<int32_t>(A.fill);
  q.c.sk.m[0].diag = static_cast<int32_t>(A.diag);
  if (w.mm) q.dense(*B, false, false), q.dense(*C, false, false);
  else q.vector(*x, false, false), q.vector(*y, false, false);
  q.c.sk.o = w.o();
  q.c.d = r36_sp_scalars(alpha, alpha, ct);
  return q.keep(t, h, k);
}
bool r36sk_tri_solve(R28Try& t, cusparseHandle_t h, const R36SkTri& w, const void* alpha, const SpMat& A, const DnVec* x, const DnVec* y, const DnMat* B, const DnMat* C, cudaDataType ct,
                     const R36SkTicket& k) {
  if (!k.id || !r36sk_wanted(h) || !alpha || !r36sk_same({A.value_type, w.mm ? B->type : x->type, w.mm ? C->type : y->type}, ct)) return false;
  R36SkCall q(vgpu::hostgpu::r36sk::kTriSolve, 64.0 * static_cast<double>(A.nnz) * (w.mm ? static_cast<double>(std::max<int64_t>(C->cols, 1)) : 1.0));
  q.c.must = true;   // (the program changed the matrix and did not say so: the card, as natively, solves with what the analysis saw)
  if (w.mm) q.dense(*B, true, false), q.dense(*C, false, true);
  else q.vector(*x, true, false), q.vector(*y, false, true);
  q.c.sk.o = w.o();
  q.c.d = r36_sp_scalars(alpha, alpha, ct);
  q.c.sk.ticket = k.id;
  return q.go(t, h);
}
// New values for the analysed matrix. When the card does not take them its analysis is out of date: later solves are the host's.
void r36sk_tri_update(cusparseHandle_t h, bool mm, const SpMat& A, const void* values, int part, R36SkTicket* k) {
  if (!k->id) return;
  bool done = false;
  if (r36sk_wanted(h) && r28_sp_type(A.value_type) >= 0) {
    R28Try t;
    R36SkCall q(vgpu::hostgpu::r36sk::kTriUpdate, 0);
    q.c.must = true;
    q.tensor(vgpu::hostgpu::lib2_span(reinterpret_cast<uint64_t>(values), r28_sp_type(A.value_type), static_cast<uint64_t>(part ? A.rows : A.nnz), r36_sp_comps(A.value_type)), true, false);
    q.c.sk.o = {mm ? 1 : 0, part};
    q.c.sk.ticket = k->id;
    done = q.go(t, h);
  }
  if (!done) k->drop();
}

// ---- products with the formats r28_spmv and r28_spmm leave (COO, CSC), sampled products, dense <-> sparse ----
bool r36sk_spmv(R28Try& t, cusparseHandle_t h, cusparseOperation_t op, const void* alpha, const SpMat& A, const DnVec& X, const void* beta, const DnVec& Y, cudaDataType ct, cusparseSpMVAlg_t alg) {
  if (!r36sk_wanted(h) || A.format == CUSPARSE_FORMAT_CSR || !alpha || !beta || !r36sk_same({A.value_type, X.type, Y.type}, ct)) return false;
  R36SkCall q(vgpu::hostgpu::r36sk::kOnce, 64.0 * static_cast<double>(A.nnz));
  q.c.sk.routine = vgpu::hostgpu::r36sk::kSpMV;
  q.c.d = r36_sp_scalars(alpha, beta, ct);
  q.matrix(A, true, false, true, false);
  q.vector(X, true, false);
  q.vector(Y, !r36_sp_zero_beta(q.c.d), true);
  q.c.sk.o = {static_cast<int64_t>(op), static_cast<int64_t>(alg)};
  return q.go(t, h);
}
bool r36sk_spmm(R28Try& t, cusparseHandle_t h, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha, const SpMat& A, const DnMat& B, const void* beta, const DnMat& C, cudaDataType ct,
                cusparseSpMMAlg_t alg) {
  if (!r36sk_wanted(h) || (A.format == CUSPARSE_FORMAT_CSR && B.order == C.order) || !alpha || !beta || !r36sk_same({A.value_type, B.type, C.type}, ct)) return false;
  R36SkCall q(vgpu::hostgpu::r36sk::kOnce, 64.0 * static_cast<double>(A.nnz) * static_cast<double>(std::max<int64_t>(C.cols, 1)));
  q.c.sk.routine = vgpu::hostgpu::r36sk::kSpMM;
  q.c.d = r36_sp_scalars(alpha, beta, ct);
  q.matrix(A, true, false, true, false);
  q.dense(B, true, false);
  q.dense(C, !r36_sp_zero_beta(q.c.d), true);
  q.c.sk.o = {static_cast<int64_t>(opA), static_cast<int64_t>(opB), static_cast<int64_t>(alg)};
  return q.go(t, h);
}
bool r36sk_sddmm(R28Try& t, cusparseHandle_t h, cusparseOperation_t opA, cusparseOperation_t opB, const void* alpha, const DnMat& A, const DnMat& B, const void* beta, const SpMat& C, cudaDataType ct,
                 cusparseSDDMMAlg_t alg) {
  if (!r36sk_wanted(h) || C.format != CUSPARSE_FORMAT_CSR || !alpha || !beta || !r36sk_same({A.type, B.type, C.value_type}, ct)) return false;
  R36SkCall q(vgpu::hostgpu::r36sk::kOnce, 2.0 * static_cast<double>(C.nnz) * static_cast<double>(opA == CUSPARSE_OPERATION_NON_TRANSPOSE ? A.cols : A.rows) + 64.0 * static_cast<double>(C.nnz));
  q.c.sk.routine = vgpu::hostgpu::r36sk::kSDDMM;
  q.c.d = r36_sp_scalars(alpha, beta, ct);
  q.matrix(C, true, false, !r36_sp_zero_beta(q.c.d), true);
  q.dense(A, true, false);
  q.dense(B, true, false);
  q.c.sk.o = {static_cast<int64_t>(opA), static_cast<int64_t>(opB), static_cast<int64_t>(alg)};
  return q.go(t, h);
}
bool r36sk_to_dense(R28Try& t, cusparseHandle_t h, const SpMat& A, const DnMat& B, cusparseSparseToDenseAlg_t alg) {
  if (!r36sk_wanted(h) || !r36sk_same({A.value_type}, B.type)) return false;
  R36SkCall q(vgpu::hostgpu::r36sk::kOnce, 16.0 * static_cast<double>(A.nnz) + 4.0 * static_cast<double>(B.rows) * static_cast<double>(B.cols));
  q.c.sk.routine = vgpu::hostgpu::r36sk::kToDense;
  q.matrix(A, true, false, true, false);
  q.dense(B, false, true);
  q.c.sk.o = {static_cast<int64_t>(alg)};
  return q.go(t, h);
}
// The analysis (its count into *nnz; a compressed matrix's offsets are written by it, as on the card) and the conversion (with `convert`: all three arrays).
bool r36sk_to_sparse(R28Try& t, cusparseHandle_t h, const DnMat& A, const SpMat& B, cusparseDenseToSparseAlg_t alg, bool convert, int64_t* nnz) {
  if (!r36sk_wanted(h) || !r36sk_same({B.value_type}, A.type)) return false;
  R36SkCall q(vgpu::hostgpu::r36sk::kOnce, 8.0 * static_cast<double>(A.rows) * static_cast<double>(A.cols));
  q.c.sk.routine = convert ? vgpu::hostgpu::r36sk::kToSparse : vgpu::hostgpu::r36sk::kToSparseCount;
  SpMat b = B;
  if (!convert) b.nnz = 0;
  q.matrix(b, false, true, false, true, convert);
  if (!convert && q.ok && B.format != CUSPARSE_FORMAT_COO)
    q.c.sk.m[0].t[0] = q.tensor(r28_sp_index(B.rows_ptr, B.row_type, (B.format == CUSPARSE_FORMAT_CSR ? B.rows : B.cols) + 1), false, true);
  q.dense(A, true, false);
  q.c.sk.o = {static_cast<int64_t>(alg)};
  q.c.sk.nnz = nnz;
  return q.go(t, h);
}

// ---- the older routines, called by name (part J5's R36Flat) ----
bool r36sk_flat_wanted(cusparseHandle_t h) { return r36sk_wanted(h) && R36Flat::wanted(vgpu::hostgpu::kL2Sparse); }
vgpu::hostgpu::r36lm::FlatArg r36sk_descr(cusparseMatDescr_t d);   // (after MatDescr, in cusparse_api.cpp)
// An array of `elems` values of vb bytes each, which are only moved: as 32-bit words.
vgpu::hostgpu::r36lm::FlatArg r36sk_words(R36Flat& f, const void* p, int64_t elems, size_t vb, bool read, bool write) {
  return f.mem(static_cast<const int*>(p), elems * static_cast<int64_t>(vb / 4), read, write);
}
template <class T>
bool r36sk_geam(R28Try& t, cusparseHandle_t h, bool count, int m, int n, const T* alpha, cusparseMatDescr_t dA, int nnzA, const T* valA, const int* offA, const int* colA, const T* beta,
                cusparseMatDescr_t dB, int nnzB, const T* valB, const int* offB, const int* colB, cusparseMatDescr_t dC, int nnzC, T* valC, int* offC, int* colC, int* total) {
  using namespace vgpu::hostgpu::r36lm;
  if (!r36sk_flat_wanted(h) || m < 1 || n < 1 || nnzA < 1 || nnzB < 1 || !offA || !colA || !offB || !colB || !offC || !descr(dA) || !descr(dB) || !descr(dC)) return false;
  if (count ? !total : (!alpha || !beta || !valA || !valB || !valC || !colC || nnzC < 1)) return false;
  cudaStreamSynchronize(stream_of(h));
  const char P = R36Num<T>::letter;
  R36Flat f(vgpu::hostgpu::kL2Sparse, count ? "cusparseXcsrgeam2Nnz" : std::string("cusparse") + P + "csrgeam2", 64.0 * (static_cast<double>(nnzA) + nnzB));
  const FlatArg none = fi(0), work = fk(kWork), oa = f.mem(offA, int64_t{m} + 1, true, false), ca = f.mem(colA, nnzA, true, false), ob = f.mem(offB, int64_t{m} + 1, true, false),
                cb = f.mem(colB, nnzB, true, false), oc = f.mem(offC, int64_t{m} + 1, !count, count);
  const auto host = [](const void* p) { return fi(static_cast<int64_t>(reinterpret_cast<intptr_t>(p))); };
  const T one = [] { T x; std::memset(&x, 0, sizeof x); return x; }();   // (the size does not depend on the scalars)
  const std::string size = std::string("cusparse") + P + "csrgeam2_bufferSizeExt";
  const R36Args size_args = {fi(m), fi(n), host(&one), r36sk_descr(dA), fi(nnzA), none, oa, ca, host(&one), r36sk_descr(dB), fi(nnzB), none, ob, cb, r36sk_descr(dC), none, oc, none, fk(kOutBytes)};
  if (count) return f.go(t, {fi(m), fi(n), r36sk_descr(dA), fi(nnzA), oa, ca, r36sk_descr(dB), fi(nnzB), ob, cb, r36sk_descr(dC), oc, host(total), work}, size, size_args);
  const FlatArg va = f.mem(valA, nnzA, true, false), vb = f.mem(valB, nnzB, true, false), vc = f.mem(valC, nnzC, false, true), cc = f.mem(colC, nnzC, false, true);
  return f.go(t, {fi(m), fi(n), host(alpha), r36sk_descr(dA), fi(nnzA), va, oa, ca, host(beta), r36sk_descr(dB), fi(nnzB), vb, ob, cb, r36sk_descr(dC), vc, oc, cc, work}, size, size_args);
}
bool r36sk_csr2csc(R28Try& t, cusparseHandle_t h, int m, int n, int nnz, const void* val, const int* off, const int* col, void* cval, int* coff, int* crow, cudaDataType type, size_t vb,
                   cusparseAction_t action, cusparseIndexBase_t base, cusparseCsr2CscAlg_t alg) {
  using namespace vgpu::hostgpu::r36lm;
  const bool numeric = action == CUSPARSE_ACTION_NUMERIC;
  if (!r36sk_flat_wanted(h) || m < 1 || n < 1 || nnz < 1 || !off || !col || !coff || !crow || (numeric && (!val || !cval || vb % 4))) return false;
  cudaStreamSynchronize(stream_of(h));
  R36Flat f(vgpu::hostgpu::kL2Sparse, "cusparseCsr2cscEx2", 32.0 * static_cast<double>(nnz) + 8.0 * n);
  const FlatArg v = numeric ? r36sk_words(f, val, nnz, vb, true, false) : fi(0), o = f.mem(off, int64_t{m} + 1, true, false), c = f.mem(col, nnz, true, false),
                cv = numeric ? r36sk_words(f, cval, nnz, vb, false, true) : fi(0), co = f.mem(coff, int64_t{n} + 1, false, true), cr = f.mem(crow, nnz, false, true);
  R36Args a = {fi(m), fi(n), fi(nnz), v, o, c, cv, co, cr, fi(static_cast<int64_t>(type)), fi(static_cast<int64_t>(action)), fi(static_cast<int64_t>(base)), fi(static_cast<int64_t>(alg))};
  R36Args s = a;
  a.push_back(fk(kWork));
  s.push_back(fk(kOutBytes));
  return f.go(t, a, "cusparseCsr2cscEx2_bufferSize", s);
}
// The sorts. `offsets`: a CSR matrix's (its columns are sorted within the rows), null for coordinates.
bool r36sk_sort(R28Try& t, cusparseHandle_t h, const char* name, int m, int n, int nnz, cusparseMatDescr_t d, const int* offsets, int* rows, int* cols, int* P) {
  using namespace vgpu::hostgpu::r36lm;
  if (!r36sk_flat_wanted(h) || m < 1 || n < 1 || nnz < 1 || !cols || (offsets ? !descr(d) : !rows)) return false;
  cudaStreamSynchronize(stream_of(h));
  R36Flat f(vgpu::hostgpu::kL2Sparse, name, 64.0 * static_cast<double>(nnz));
  const FlatArg r = offsets ? f.mem(offsets, int64_t{m} + 1, true, false) : f.mem(rows, nnz, true, true), c = f.mem(cols, nnz, true, true), p = P ? f.mem(P, nnz, true, true) : fi(0);
  R36Args a = {fi(m), fi(n), fi(nnz)};
  const R36Args s = {fi(m), fi(n), fi(nnz), r, c, fk(kOutBytes)};
  if (offsets) a.push_back(r36sk_descr(d));
  for (const FlatArg& x : {r, c, p, fk(kWork)}) a.push_back(x);
  return f.go(t, a, offsets ? "cusparseXcsrsort_bufferSizeExt" : "cusparseXcoosort_bufferSizeExt", s);
}
