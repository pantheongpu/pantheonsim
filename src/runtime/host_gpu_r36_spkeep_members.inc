  // Round 36 part W7 (patch 0186, docs/spgemm-r36.md): VGPU_HOST_GPU_LIBS2_MORE_SPARSE's calls on the card. A part of host_gpu_r28_libs2_members.inc (inside
  // Runtime::Impl, after host_gpu_r36_libs2more_members.inc, whose lookup by name it uses). r28libs2_call has moved the operands; a written array stays
  // on the card as any library call's result does. mu is held; the sparse family is never queued, so every call before this one has ended.
  struct R36SkKept {
    void *descr = nullptr, *A = nullptr, *B = nullptr, *C = nullptr;
    uint64_t buf = 0;
    int kind = 0, type = 0;   // kind: 0 a product, 1 a solve with a vector, 2 with a matrix
    int64_t nnz = 0;
  };
  std::unordered_map<uint64_t, R36SkKept> r36sk_kept;
  r36sk::Pool r36sk_pool;
  std::map<std::string, uint64_t> r36sk_count;
  uint64_t r36sk_refused = 0, r36sk_most = 0, r36sk_copies = 0;

  template <class F> F r36sk_fn(const char* n) { return reinterpret_cast<F>(r36lm_fn(kL2Sparse, n)); }
  void r36sk_free(uint64_t p) {
    if (!lf.mem_free) return;
    settle();   // (round 37 part H, patch 0202: a queued solve may still read it)
    lf.mem_free(p);
  }
  uint64_t r36sk_buffer(uint64_t bytes) {
    bytes = std::max<uint64_t>(bytes, 8);
    if (const uint64_t p = r36sk_pool.take(bytes)) return p;
    const uint64_t want = r36sk::Pool::rounded(bytes);
    CUdeviceptr p = 0;
    if (api.cuMemAlloc(&p, want)) {
      r36sk_pool.trim(0, 0, [&](uint64_t q) { r36sk_free(q); });   // (a full card: the idle blocks first)
      p = 0;
      if (api.cuMemAlloc(&p, want)) return 0;
    }
    r36sk_pool.add(p, want);
    return p;
  }
  void r36sk_drop(R36SkKept& k) {
    if (k.descr)
      if (const auto f = r36sk_fn<int (*)(void*)>(k.kind == 0 ? "cusparseSpGEMM_destroyDescr" : k.kind == 1 ? "cusparseSpSV_destroyDescr" : "cusparseSpSM_destroyDescr")) f(k.descr);
    for (void* m : {k.A, k.B, k.C})
      if (m) r28libs2_sparse.spmat_destroy(m);
    if (k.buf) r36sk_pool.give(k.buf, [&](uint64_t q) { r36sk_free(q); });
    k = R36SkKept{};
  }
  void r36sk_release(uint64_t ticket) {   // (Runtime::lib2_call, outside r28libs2_call)
    const auto it = r36sk_kept.find(ticket);
    if (it == r36sk_kept.end()) return;
    if (!dead) {   // (a lost context has taken its memory along)
      InternalScope internal;
      r26_thread_enter();
      api.cuCtxSetCurrent(ctx);
      r36sk_drop(it->second);
    }
    r36sk_kept.erase(it);
  }

  std::map<int64_t, void*> r36sk_descrs;
  void* r36sk_matdescr(int64_t v) {   // a legacy matrix descriptor of the card's library (kMatDescr), made once
    const auto it = r36sk_descrs.find(v);
    if (it != r36sk_descrs.end()) return it->second;
    const auto create = r36sk_fn<int (*)(void**)>("cusparseCreateMatDescr");
    const auto type = r36sk_fn<int (*)(void*, int)>("cusparseSetMatType"), fill = r36sk_fn<int (*)(void*, int)>("cusparseSetMatFillMode"),
               diag = r36sk_fn<int (*)(void*, int)>("cusparseSetMatDiagType"), base = r36sk_fn<int (*)(void*, int)>("cusparseSetMatIndexBase");
    void* d = nullptr;
    if (!create || !type || !fill || !diag || !base || create(&d) || !d) return nullptr;
    if (type(d, v & 15) || fill(d, v >> 4 & 15) || diag(d, v >> 8 & 15) || base(d, v >> 12 & 15)) return nullptr;
    return r36sk_descrs[v] = d;
  }

  struct R36SkScalars {   // alpha and beta as cuSPARSE reads them
    double d[4] = {};
    float f[4] = {};
    const void *alpha, *beta;
    R36SkScalars(const std::vector<double>& v, int type) {
      const size_t nc = type >= 4 ? 2 : 1;   // (CUDA_C_32F, CUDA_C_64F)
      for (size_t k = 0; k < v.size() && k < 2 * nc; ++k) {
        const size_t at = k / nc * 2 + k % nc;
        d[at] = v[k];
        f[at] = static_cast<float>(v[k]);
      }
      const bool dbl = type & 1;
      alpha = dbl ? static_cast<const void*>(d) : f;
      beta = dbl ? static_cast<const void*>(d + 2) : f + 2;
    }
  };
  void* r36sk_at(const Lib2Call& c, int32_t t) { return t < 0 ? nullptr : reinterpret_cast<void*>(c.t[static_cast<size_t>(t)].addr); }
  int r36sk_mat(const Lib2Call& c, const r36sk::Mat& m, void** out, void* offsets = nullptr) {
    void* const a = m.t[0] < 0 ? offsets : r36sk_at(c, m.t[0]);
    int r;
    if (m.format == 3) {
      const auto f = r36sk_fn<int (*)(void**, int64_t, int64_t, int64_t, void*, void*, void*, int, int, int)>("cusparseCreateCoo");
      r = f ? f(out, m.rows, m.cols, m.nnz, a, r36sk_at(c, m.t[1]), r36sk_at(c, m.t[2]), m.idx_type, m.base, m.type) : 9;
    } else {
      const auto f = m.format == 1 ? r28libs2_sparse.csr : m.format == 2 ? r36sk_fn<decltype(r28libs2_sparse.csr)>("cusparseCreateCsc") : nullptr;
      r = f ? f(out, m.rows, m.cols, m.nnz, a, r36sk_at(c, m.t[1]), r36sk_at(c, m.t[2]), m.off_type, m.idx_type, m.base, m.type) : 9;
    }
    if (r || (m.fill < 0 && m.diag < 0)) return r;
    const auto set = r36sk_fn<int (*)(void*, int, const void*, size_t)>("cusparseSpMatSetAttribute");
    if (!set) return 9;
    if (int e = set(*out, 0, &m.fill, sizeof m.fill)) return e;   // (CUSPARSE_SPMAT_FILL_MODE, CUSPARSE_SPMAT_DIAG_TYPE)
    return set(*out, 1, &m.diag, sizeof m.diag);
  }
  struct R36SkDense {   // (destroyed with the call)
    R28Libs2Sparse& s;
    void* p = nullptr;
    bool vec = false;
    explicit R36SkDense(R28Libs2Sparse& s_) : s(s_) {}
    R36SkDense(const R36SkDense&) = delete;
    ~R36SkDense() { if (p) (vec ? s.dnvec_destroy : s.dnmat_destroy)(p); }
    int make(const r36sk::Dense& v, void* addr) {
      vec = v.cols < 0;
      return vec ? s.dnvec(&p, v.rows, addr, v.type) : s.dnmat(&p, v.rows, v.cols, v.ld, addr, v.type, v.order);
    }
  };
  void* r36sk_addr(const Lib2Call& c, const r36sk::Dense& v) { return v.t < 0 ? reinterpret_cast<void*>(v.addr) : r36sk_at(c, v.t); }

  using R36SkGemmSize = int (*)(void*, int, int, const void*, void*, void*, const void*, void*, int, int, void*, size_t*, void*);
  int r36sk_gemm_keep(const Lib2Call& c, R36SkKept& k) {
    const auto create = r36sk_fn<int (*)(void**)>("cusparseSpGEMM_createDescr");
    const auto estimate = r36sk_fn<R36SkGemmSize>("cusparseSpGEMM_workEstimation"), compute = r36sk_fn<R36SkGemmSize>("cusparseSpGEMM_compute");
    const auto size = r36sk_fn<int (*)(void*, int64_t*, int64_t*, int64_t*)>("cusparseSpMatGetSize");
    if (!create || !estimate || !compute || !size || c.sk.m.size() != 3 || c.sk.o.size() != 1 || !c.sk.nnz) return 9;
    void* const h = r28libs2_sparse.h;
    const int ty = k.type = c.sk.m[0].type, alg = static_cast<int>(c.sk.o[0]);
    const R36SkScalars s(c.d, ty);
    if (int r = r36sk_mat(c, c.sk.m[0], &k.A)) return r;
    if (int r = r36sk_mat(c, c.sk.m[1], &k.B)) return r;
    const CUdeviceptr off = r36lm_buffer(0, static_cast<size_t>(c.sk.m[2].rows + 1) * 8);   // (the offsets are only written by _copy, into the program's array)
    if (!off) return 9;
    if (int r = r36sk_mat(c, c.sk.m[2], &k.C, reinterpret_cast<void*>(off))) return r;
    if (int r = create(&k.descr)) return r;
    size_t n = 0;
    if (int r = estimate(h, 0, 0, s.alpha, k.A, k.B, s.beta, k.C, ty, alg, k.descr, &n, nullptr)) return r;
    const CUdeviceptr work = r36lm_buffer(1, std::max<size_t>(n, 8));
    if (!work) return 9;
    if (int r = estimate(h, 0, 0, s.alpha, k.A, k.B, s.beta, k.C, ty, alg, k.descr, &n, reinterpret_cast<void*>(work))) return r;
    n = 0;
    if (int r = compute(h, 0, 0, s.alpha, k.A, k.B, s.beta, k.C, ty, alg, k.descr, &n, nullptr)) return r;
    if (!(k.buf = r36sk_buffer(n))) return 9;
    if (int r = compute(h, 0, 0, s.alpha, k.A, k.B, s.beta, k.C, ty, alg, k.descr, &n, reinterpret_cast<void*>(k.buf))) return r;
    int64_t rows = 0, cols = 0;
    if (int r = size(k.C, &rows, &cols, &k.nnz)) return r;
    *c.sk.nnz = k.nnz;
    return 0;
  }
  int r36sk_gemm_copy(const Lib2Call& c, R36SkKept& k) {
    const auto copy = r36sk_fn<int (*)(void*, int, int, const void*, void*, void*, const void*, void*, int, int, void*)>("cusparseSpGEMM_copy");
    const auto set = r36sk_fn<int (*)(void*, void*, void*, void*)>("cusparseCsrSetPointers");
    if (!copy || !set || k.kind != 0 || c.t.size() != 3 || c.sk.o.size() != 1) return 9;
    const R36SkScalars s(c.d, k.type);
    if (int r = set(k.C, r36sk_at(c, 0), r36sk_at(c, 1), r36sk_at(c, 2))) return r;
    return copy(r28libs2_sparse.h, 0, 0, s.alpha, k.A, k.B, s.beta, k.C, k.type, static_cast<int>(c.sk.o[0]), k.descr);
  }

  // The solves: cusparseSpSV_* takes one operation, cusparseSpSM_* two.
  int r36sk_tri(const Lib2Call& c, R36SkKept& k, bool analyse) {
    if (c.sk.o.size() != 4 || c.sk.v.size() != 2) return 9;
    const bool mm = c.sk.o[0] != 0;
    if (!analyse && k.kind != (mm ? 2 : 1)) return 9;
    void* const h = r28libs2_sparse.h;
    const int opA = static_cast<int>(c.sk.o[1]), opB = static_cast<int>(c.sk.o[2]), alg = static_cast<int>(c.sk.o[3]);
    R36SkDense x(r28libs2_sparse), y(r28libs2_sparse);
    if (int r = x.make(c.sk.v[0], r36sk_addr(c, c.sk.v[0]))) return r;
    if (int r = y.make(c.sk.v[1], r36sk_addr(c, c.sk.v[1]))) return r;
    using V = int (*)(void*, int, const void*, void*, void*, void*, int, int, void*, void*);        // (the last: a size_t*, the buffer, or absent)
    using M = int (*)(void*, int, int, const void*, void*, void*, void*, int, int, void*, void*);
    if (analyse) {
      if (c.sk.m.size() != 1) return 9;
      k.type = c.sk.m[0].type;
      k.kind = mm ? 2 : 1;
      if (int r = r36sk_mat(c, c.sk.m[0], &k.A)) return r;
      const auto create = r36sk_fn<int (*)(void**)>(mm ? "cusparseSpSM_createDescr" : "cusparseSpSV_createDescr");
      if (!create) return 9;
      if (int r = create(&k.descr)) return r;
    }
    const R36SkScalars s(c.d, k.type);
    const auto call = [&](const char* one, const char* many, void* last) {
      if (mm) {
        const auto f = r36sk_fn<M>(many);
        return f ? f(h, opA, opB, s.alpha, k.A, x.p, y.p, k.type, alg, k.descr, last) : 9;
      }
      const auto f = r36sk_fn<V>(one);
      return f ? f(h, opA, s.alpha, k.A, x.p, y.p, k.type, alg, k.descr, last) : 9;
    };
    if (!analyse) return call("cusparseSpSV_solve", "cusparseSpSM_solve", nullptr);
    size_t n = 0;
    if (int r = call("cusparseSpSV_bufferSize", "cusparseSpSM_bufferSize", &n)) return r;
    if (!(k.buf = r36sk_buffer(n))) return 9;
    return call("cusparseSpSV_analysis", "cusparseSpSM_analysis", reinterpret_cast<void*>(k.buf));
  }
  int r36sk_tri_update(const Lib2Call& c, R36SkKept& k) {
    if (c.t.size() != 1 || c.sk.o.size() != 2 || k.kind != (c.sk.o[0] ? 2 : 1)) return 9;
    const auto f = r36sk_fn<int (*)(void*, void*, void*, int)>(c.sk.o[0] ? "cusparseSpSM_updateMatrix" : "cusparseSpSV_updateMatrix");
    return f ? f(r28libs2_sparse.h, k.descr, r36sk_at(c, 0), static_cast<int>(c.sk.o[1])) : 9;
  }

  int r36sk_once(const Lib2Call& c) {
    using namespace r36sk;
    const Call& q = c.sk;
    if (q.m.size() != 1) return 9;
    void* const h = r28libs2_sparse.h;
    R28Libs2Sparse& s = r28libs2_sparse;
    struct Owned {
      R28Libs2Sparse& s;
      void* p = nullptr;
      ~Owned() { if (p) s.spmat_destroy(p); }
    } A{s};
    const R36SkScalars a(c.d, q.m[0].type);
    if (int r = r36sk_mat(c, q.m[0], &A.p)) return r;
    R36SkDense x(s), y(s);
    if (!q.v.empty())
      if (int r = x.make(q.v[0], r36sk_addr(c, q.v[0]))) return r;
    if (q.v.size() > 1)
      if (int r = y.make(q.v[1], r36sk_addr(c, q.v[1]))) return r;
    const auto o = [&](size_t k) { return k < q.o.size() ? static_cast<int>(q.o[k]) : 0; };
    const int ty = q.m[0].type;
    size_t n = 0;
    CUdeviceptr w = 0;
    const auto room = [&] { return (w = r28libs2_workspace(std::max<size_t>(n, 8))) != 0; };
    const auto wp = [&] { return reinterpret_cast<void*>(w); };
    switch (q.routine) {
      case kSpMV:
        if (q.v.size() != 2 || q.o.size() != 2) return 9;
        if (int r = s.spmv_size(h, o(0), a.alpha, A.p, x.p, a.beta, y.p, ty, o(1), &n)) return r;
        return room() ? s.spmv(h, o(0), a.alpha, A.p, x.p, a.beta, y.p, ty, o(1), wp()) : 9;
      case kSpMM:
        if (q.v.size() != 2 || q.o.size() != 3) return 9;
        if (int r = s.spmm_size(h, o(0), o(1), a.alpha, A.p, x.p, a.beta, y.p, ty, o(2), &n)) return r;
        return room() ? s.spmm(h, o(0), o(1), a.alpha, A.p, x.p, a.beta, y.p, ty, o(2), wp()) : 9;
      case kSDDMM: {
        if (q.v.size() != 2 || q.o.size() != 3) return 9;
        using F = int (*)(void*, int, int, const void*, void*, void*, const void*, void*, int, int, void*);
        const auto size = r36sk_fn<F>("cusparseSDDMM_bufferSize"), pre = r36sk_fn<F>("cusparseSDDMM_preprocess"), run = r36sk_fn<F>("cusparseSDDMM");
        if (!size || !pre || !run) return 9;
        if (int r = size(h, o(0), o(1), a.alpha, x.p, y.p, a.beta, A.p, ty, o(2), &n)) return r;
        if (!room()) return 9;
        if (int r = pre(h, o(0), o(1), a.alpha, x.p, y.p, a.beta, A.p, ty, o(2), wp())) return r;
        return run(h, o(0), o(1), a.alpha, x.p, y.p, a.beta, A.p, ty, o(2), wp());
      }
      case kToDense: {
        if (q.v.size() != 1 || q.o.size() != 1) return 9;
        using F = int (*)(void*, void*, void*, int, void*);
        const auto size = r36sk_fn<F>("cusparseSparseToDense_bufferSize"), run = r36sk_fn<F>("cusparseSparseToDense");
        if (!size || !run) return 9;
        if (int r = size(h, A.p, x.p, o(0), &n)) return r;
        return room() ? run(h, A.p, x.p, o(0), wp()) : 9;
      }
      case kToSparseCount:
      case kToSparse: {   // (the conversion reads what the analysis left in the buffer: both run again in the second call)
        if (q.v.size() != 1 || q.o.size() != 1) return 9;
        using F = int (*)(void*, void*, void*, int, void*);
        const auto size = r36sk_fn<F>("cusparseDenseToSparse_bufferSize"), analysis = r36sk_fn<F>("cusparseDenseToSparse_analysis"), run = r36sk_fn<F>("cusparseDenseToSparse_convert");
        const auto count = r36sk_fn<int (*)(void*, int64_t*, int64_t*, int64_t*)>("cusparseSpMatGetSize");
        if (!size || !analysis || !run || !count) return 9;
        if (int r = size(h, x.p, A.p, o(0), &n)) return r;
        if (!room()) return 9;
        if (int r = analysis(h, x.p, A.p, o(0), wp())) return r;
        int64_t rows = 0, cols = 0, nnz = 0;
        if (int r = count(A.p, &rows, &cols, &nnz)) return r;
        if (q.routine == kToSparseCount) return q.nnz ? (*q.nnz = nnz, 0) : 9;
        if (nnz != q.m[0].nnz) return 9;
        return run(h, x.p, A.p, o(0), wp());
      }
      default: return 9;
    }
  }

  // Whether a copy goes to the card: its cuSPARSE has run, and it has the source (alone, with the simulator, or kept: the simulator's bytes since pushed and not written). mu held.
  bool r36sk_copy_fits(const Lib2Call& c) {
    if (!r28libs2_ks[kL2Sparse].card || c.regions.size() != 2) return false;
    const LibRegion& r = c.regions[0];
    Res* a = entry_of(r.addr, r.span());
    if (!a) return false;
    const auto k = keeps.find(a->base);
    for (uint64_t ch = (r.addr - a->base) / kChunkSize; ch <= (r.addr + r.span() - 1 - a->base) / kChunkSize; ++ch) {
      if (ch < a->r.chunks() && a->r.at(ch) != Where::Host) continue;
      if (k == keeps.end() || ch >= k->second.state.size() || (k->second.state[ch] != Keep::kKept && k->second.state[ch] != Keep::kShared)) return false;
    }
    return true;
  }
  int r36sk_run(const Lib2Call& c) {
    using namespace r36sk;
    if (c.sk.step == kCopy) {
      const int r = api.cuMemcpyDtoD(c.regions[1].addr, c.regions[0].addr, c.regions[1].span());   // (on the default stream, after the work before it)
      ++(r ? r36sk_refused : r36sk_copies);
      return r;
    }
    for (const Mat& m : c.sk.m)
      for (int32_t t : m.t)
        if (t >= static_cast<int32_t>(c.t.size())) return 9;
    for (const Dense& v : c.sk.v)
      if (v.t >= static_cast<int32_t>(c.t.size())) return 9;
    int r = 9;
    const char* what = "?";
    if (c.sk.step == kGemmKeep || c.sk.step == kTriKeep) {
      what = c.sk.step == kGemmKeep ? "cusparseSpGEMM_compute" : c.sk.o.size() == 4 && c.sk.o[0] ? "cusparseSpSM_analysis" : "cusparseSpSV_analysis";
      if (!c.sk.ticket || r36sk_kept.size() >= kMaxTickets || r36sk_kept.count(c.sk.ticket)) return 9;
      R36SkKept k;
      r = c.sk.step == kGemmKeep ? r36sk_gemm_keep(c, k) : r36sk_tri(c, k, true);
      if (r) {
        api.cuCtxSynchronize();   // (work of a half-done call may still read the buffer that goes back)
        r36sk_drop(k);
      } else {
        r36sk_kept.emplace(c.sk.ticket, k);
        r36sk_most = std::max<uint64_t>(r36sk_most, r36sk_kept.size());
      }
    } else if (c.sk.step == kOnce) {
      what = routine_name(c.sk.routine);
      r = r36sk_once(c);
    } else {
      const auto it = r36sk_kept.find(c.sk.ticket);
      if (it == r36sk_kept.end()) return 9;
      R36SkKept& k = it->second;
      switch (c.sk.step) {
        case kGemmCopy: what = "cusparseSpGEMM_copy"; r = r36sk_gemm_copy(c, k); break;
        case kTriSolve: what = k.kind == 2 ? "cusparseSpSM_solve" : "cusparseSpSV_solve"; r = r36sk_tri(c, k, false); break;
        case kTriUpdate: what = k.kind == 2 ? "cusparseSpSM_updateMatrix" : "cusparseSpSV_updateMatrix"; r = r36sk_tri_update(c, k); break;
        default: return 9;
      }
    }
    if (r) ++r36sk_refused;
    else ++r36sk_count[what];
    if (r && logging()) std::fprintf(stderr, "host_gpu: %s on the card: status %d\n", what, r);
    return r;
  }
  void r36sk_summary() const {
    if (!r36sk::process_on()) return;
    std::string s;
    for (const auto& [n, k] : r36sk_count) s += " " + n + "=" + std::to_string(k);
    uint64_t bytes = 0;
    for (const r36sk::Block& b : r36sk_pool.b) bytes += b.bytes;
    std::fprintf(stderr, "host_gpu_libs2_sparse: on=1 copies=%llu refused=%llu tickets_open=%zu tickets_most=%llu buffers=%zu buffer_mib=%.1f calls:%s\n", static_cast<unsigned long long>(r36sk_copies), static_cast<unsigned long long>(r36sk_refused),
                 r36sk_kept.size(), static_cast<unsigned long long>(r36sk_most), r36sk_pool.b.size(), static_cast<double>(bytes) / 1048576.0, s.empty() ? " none" : s.c_str());
  }
