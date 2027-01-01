  // Round 28 part Q (patch 0073, docs/libs2-r28.md): cuSOLVER (dense) and cuSPARSE on the card. A part of host_gpu_r28_libs2_members.inc (inside
  // Runtime::Impl). The operations PyTorch's torch.linalg and sparse products reach, each through the card library's own entry point of the same name
  // (so the bits are the card's): LU (cusolverDn{S,D}getrf), Cholesky (cusolverDnXpotrf), the symmetric eigenproblem (cusolverDnXsyevBatched), the
  // Jacobi SVD (cusolverDn{S,D}gesvdj), and CSR SpMV / SpMM. Real single and double precision only. The library's workspace is the runtime's own
  // buffer on the card (r28libs2_workspace), of the size the library's own _bufferSize gives. Layouts: host_gpu_r28_libs2.hpp.
  struct R28Libs2Solver {
    int (*create)(void**) = nullptr;
    int (*params_create)(void**) = nullptr;
    int (*sgetrf_size)(void*, int, int, void*, int, int*) = nullptr;
    int (*dgetrf_size)(void*, int, int, void*, int, int*) = nullptr;
    int (*sgetrf)(void*, int, int, void*, int, void*, void*, void*) = nullptr;
    int (*dgetrf)(void*, int, int, void*, int, void*, void*, void*) = nullptr;
    int (*xpotrf_size)(void*, void*, int, int64_t, int, const void*, int64_t, int, size_t*, size_t*) = nullptr;
    int (*xpotrf)(void*, void*, int, int64_t, int, void*, int64_t, int, void*, size_t, void*, size_t, void*) = nullptr;
    int (*xsyev_size)(void*, void*, int, int, int64_t, int, const void*, int64_t, int, const void*, int, size_t*, size_t*, int64_t) = nullptr;
    int (*xsyev)(void*, void*, int, int, int64_t, int, void*, int64_t, int, void*, int, void*, size_t, void*, size_t, void*, int64_t) = nullptr;
    int (*jinfo_create)(void**) = nullptr;
    int (*jinfo_destroy)(void*) = nullptr;
    int (*jinfo_tol)(void*, double) = nullptr;
    int (*jinfo_sweeps)(void*, int) = nullptr;
    int (*sgesvdj_size)(void*, int, int, int, int, const void*, int, const void*, const void*, int, const void*, int, int*, void*) = nullptr;
    int (*dgesvdj_size)(void*, int, int, int, int, const void*, int, const void*, const void*, int, const void*, int, int*, void*) = nullptr;
    int (*sgesvdj)(void*, int, int, int, int, void*, int, void*, void*, int, void*, int, void*, int, void*, void*) = nullptr;
    int (*dgesvdj)(void*, int, int, int, int, void*, int, void*, void*, int, void*, int, void*, int, void*, void*) = nullptr;
    void* h = nullptr;
    void* params = nullptr;
  } r28libs2_solver;
  struct R28Libs2Sparse {
    int (*create)(void**) = nullptr;
    int (*csr)(void**, int64_t, int64_t, int64_t, void*, void*, void*, int, int, int, int) = nullptr;
    int (*spmat_destroy)(void*) = nullptr;
    int (*dnvec)(void**, int64_t, void*, int) = nullptr;
    int (*dnvec_destroy)(void*) = nullptr;
    int (*dnmat)(void**, int64_t, int64_t, int64_t, void*, int, int) = nullptr;
    int (*dnmat_destroy)(void*) = nullptr;
    int (*spmv_size)(void*, int, const void*, void*, void*, const void*, void*, int, int, size_t*) = nullptr;
    int (*spmv)(void*, int, const void*, void*, void*, const void*, void*, int, int, void*) = nullptr;
    int (*spmm_size)(void*, int, int, const void*, void*, void*, const void*, void*, int, int, size_t*) = nullptr;
    int (*spmm)(void*, int, int, const void*, void*, void*, const void*, void*, int, int, void*) = nullptr;
    void* h = nullptr;
  } r28libs2_sparse;
  std::vector<uint8_t> r28libs2_host_work;   // (the X entry points' host workspace)

  template <class Sym>
  bool r28libs2_dense_load(int family, Sym& sym, bool& all, std::string& why) {
    if (family == kL2Solver) {
      R28Libs2Solver& s = r28libs2_solver;
      sym("cusolverDnCreate", s.create); sym("cusolverDnCreateParams", s.params_create);
      sym("cusolverDnSgetrf_bufferSize", s.sgetrf_size); sym("cusolverDnDgetrf_bufferSize", s.dgetrf_size);
      sym("cusolverDnSgetrf", s.sgetrf); sym("cusolverDnDgetrf", s.dgetrf);
      sym("cusolverDnXpotrf_bufferSize", s.xpotrf_size); sym("cusolverDnXpotrf", s.xpotrf);
      sym("cusolverDnXsyevBatched_bufferSize", s.xsyev_size); sym("cusolverDnXsyevBatched", s.xsyev);
      sym("cusolverDnCreateGesvdjInfo", s.jinfo_create); sym("cusolverDnDestroyGesvdjInfo", s.jinfo_destroy);
      sym("cusolverDnXgesvdjSetTolerance", s.jinfo_tol); sym("cusolverDnXgesvdjSetMaxSweeps", s.jinfo_sweeps);
      sym("cusolverDnSgesvdj_bufferSize", s.sgesvdj_size); sym("cusolverDnDgesvdj_bufferSize", s.dgesvdj_size);
      sym("cusolverDnSgesvdj", s.sgesvdj); sym("cusolverDnDgesvdj", s.dgesvdj);
      if (!all) return false;
      if (s.create(&s.h) || !s.h || s.params_create(&s.params) || !s.params) {
        why = "cusolverDnCreate failed";
        return false;
      }
      return true;
    }
    R28Libs2Sparse& s = r28libs2_sparse;
    sym("cusparseCreate", s.create); sym("cusparseCreateCsr", s.csr); sym("cusparseDestroySpMat", s.spmat_destroy);
    sym("cusparseCreateDnVec", s.dnvec); sym("cusparseDestroyDnVec", s.dnvec_destroy); sym("cusparseCreateDnMat", s.dnmat);
    sym("cusparseDestroyDnMat", s.dnmat_destroy); sym("cusparseSpMV_bufferSize", s.spmv_size); sym("cusparseSpMV", s.spmv);
    sym("cusparseSpMM_bufferSize", s.spmm_size); sym("cusparseSpMM", s.spmm);
    if (!all) return false;
    if (s.create(&s.h) || !s.h) {
      why = "cusparseCreate failed";
      return false;
    }
    return true;
  }

  // The tensors' addresses are the card's by now (r28libs2_call). 0: done; another value: the library's status (the host computes the call).
  int r28libs2_run_solver(const Lib2Call& c, bool* fresh) {
    *fresh = false;
    R28Libs2Solver& s = r28libs2_solver;
    const auto vp = [](uint64_t a) { return reinterpret_cast<void*>(a); };
    if (c.t.empty()) return 9;
    const bool dbl = c.t[0].type == kLibF64;
    if (!dbl && c.t[0].type != kLibF32) return 9;
    const size_t eb = dbl ? 8 : 4;
    switch (c.op) {
      case kL2Getrf: {   // t = {A, ipiv (or none), info}, i = {m, n, lda}
        if (c.t.size() != 3 || c.i.size() != 3) return 9;
        const int m = static_cast<int>(c.i[0]), n = static_cast<int>(c.i[1]), lda = static_cast<int>(c.i[2]);
        int lwork = 0;
        if (int r = (dbl ? s.dgetrf_size : s.sgetrf_size)(s.h, m, n, vp(c.t[0].addr), lda, &lwork)) return r;
        const CUdeviceptr w = r28libs2_workspace(static_cast<size_t>(std::max(lwork, 1)) * eb);
        if (!w) return 9;
        return (dbl ? s.dgetrf : s.sgetrf)(s.h, m, n, vp(c.t[0].addr), lda, vp(w), vp(c.t[1].addr), vp(c.t[2].addr));
      }
      case kL2Potrf: {   // t = {A, info}, i = {uplo, n, lda}
        if (c.t.size() != 2 || c.i.size() != 3) return 9;
        const int ty = dbl ? 1 : 0;   // (CUDA_R_64F, CUDA_R_32F)
        size_t wb = 0, hb = 0;
        if (int r = s.xpotrf_size(s.h, s.params, static_cast<int>(c.i[0]), c.i[1], ty, vp(c.t[0].addr), c.i[2], ty, &wb, &hb)) return r;
        const CUdeviceptr w = r28libs2_workspace(std::max<size_t>(wb, 8));
        if (!w) return 9;
        if (r28libs2_host_work.size() < hb) r28libs2_host_work.resize(hb);
        return s.xpotrf(s.h, s.params, static_cast<int>(c.i[0]), c.i[1], ty, vp(c.t[0].addr), c.i[2], ty, vp(w), wb, hb ? r28libs2_host_work.data() : nullptr, hb,
                        vp(c.t[1].addr));
      }
      case kL2Syevd: {   // t = {A, W, info}, i = {jobz, uplo, n, lda, batch}
        if (c.t.size() != 3 || c.i.size() != 5) return 9;
        const int ty = dbl ? 1 : 0;
        size_t wb = 0, hb = 0;
        if (int r = s.xsyev_size(s.h, s.params, static_cast<int>(c.i[0]), static_cast<int>(c.i[1]), c.i[2], ty, vp(c.t[0].addr), c.i[3], ty, vp(c.t[1].addr), ty, &wb, &hb,
                                 c.i[4]))
          return r;
        const CUdeviceptr w = r28libs2_workspace(std::max<size_t>(wb, 8));
        if (!w) return 9;
        if (r28libs2_host_work.size() < hb) r28libs2_host_work.resize(hb);
        return s.xsyev(s.h, s.params, static_cast<int>(c.i[0]), static_cast<int>(c.i[1]), c.i[2], ty, vp(c.t[0].addr), c.i[3], ty, vp(c.t[1].addr), ty, vp(w), wb,
                       hb ? r28libs2_host_work.data() : nullptr, hb, vp(c.t[2].addr), c.i[4]);
      }
      case kL2Gesvdj: {   // t = {A, S, U, V, info}, i = {jobz, econ, m, n, lda, ldu, ldv, max_sweeps}, d = {tolerance}
        if (c.t.size() != 5 || c.i.size() != 8 || c.d.size() != 1) return 9;
        void* jp = nullptr;
        if (s.jinfo_create(&jp) || !jp) return 9;
        int r = 0;
        if (c.d[0] > 0) r = s.jinfo_tol(jp, c.d[0]);
        if (!r && c.i[7] > 0) r = s.jinfo_sweeps(jp, static_cast<int>(c.i[7]));
        const int jobz = static_cast<int>(c.i[0]), econ = static_cast<int>(c.i[1]), m = static_cast<int>(c.i[2]), n = static_cast<int>(c.i[3]);
        const int lda = static_cast<int>(c.i[4]), ldu = static_cast<int>(c.i[5]), ldv = static_cast<int>(c.i[6]);
        int lwork = 0;
        if (!r) r = (dbl ? s.dgesvdj_size : s.sgesvdj_size)(s.h, jobz, econ, m, n, vp(c.t[0].addr), lda, vp(c.t[1].addr), vp(c.t[2].addr), ldu, vp(c.t[3].addr), ldv, &lwork, jp);
        const CUdeviceptr w = r ? 0 : r28libs2_workspace(static_cast<size_t>(std::max(lwork, 1)) * eb);
        if (!r && !w) r = 9;
        if (!r)
          r = (dbl ? s.dgesvdj : s.sgesvdj)(s.h, jobz, econ, m, n, vp(c.t[0].addr), lda, vp(c.t[1].addr), vp(c.t[2].addr), ldu, vp(c.t[3].addr), ldv, vp(w), lwork,
                                            vp(c.t[4].addr), jp);
        s.jinfo_destroy(jp);
        return r;
      }
      default: return 9;
    }
  }

  // SpMV: t = {offsets, columns, values, x, y}, i = {op, rows, cols, nnz, base, offsets' index type, columns' index type, algorithm}, d = {alpha, beta}.
  // SpMM: the same with x and y matrices and i continued by {opB, x rows, x cols, x ld, y rows, y cols, y ld, order}.
  int r28libs2_run_sparse(const Lib2Call& c, bool* fresh) {
    *fresh = false;
    R28Libs2Sparse& s = r28libs2_sparse;
    const auto vp = [](uint64_t a) { return reinterpret_cast<void*>(a); };
    const bool mm = c.op == kL2SpMM;
    if ((c.op != kL2SpMV && !mm) || c.t.size() != 5 || c.i.size() != (mm ? 16u : 8u) || c.d.size() != (c.t[2].comps == 2 ? 4u : 2u)) return 9;
    const bool dbl = c.t[2].type == kLibF64;
    if (!dbl && c.t[2].type != kLibF32) return 9;
    const size_t nc = static_cast<size_t>(c.t[2].comps);   // (round 36 part J5: 2, complex values, the scalars' parts one behind another in d)
    const int ty = (dbl ? 1 : 0) + (nc == 2 ? 4 : 0);
    float af[2] = {static_cast<float>(c.d[0]), static_cast<float>(c.d[1])}, bf[2] = {static_cast<float>(c.d[nc]), static_cast<float>(c.d.back())};
    const void* const al = dbl ? static_cast<const void*>(&c.d[0]) : af;
    const void* const be = dbl ? static_cast<const void*>(&c.d[nc]) : bf;
    void *A = nullptr, *X = nullptr, *Y = nullptr;
    int r = s.csr(&A, c.i[1], c.i[2], c.i[3], vp(c.t[0].addr), vp(c.t[1].addr), vp(c.t[2].addr), static_cast<int>(c.i[5]), static_cast<int>(c.i[6]), static_cast<int>(c.i[4]), ty);
    if (!r) r = mm ? s.dnmat(&X, c.i[9], c.i[10], c.i[11], vp(c.t[3].addr), ty, static_cast<int>(c.i[15])) : s.dnvec(&X, c.t[3].count(), vp(c.t[3].addr), ty);
    if (!r) r = mm ? s.dnmat(&Y, c.i[12], c.i[13], c.i[14], vp(c.t[4].addr), ty, static_cast<int>(c.i[15])) : s.dnvec(&Y, c.t[4].count(), vp(c.t[4].addr), ty);
    size_t bytes = 0;
    const int op = static_cast<int>(c.i[0]), alg = static_cast<int>(c.i[7]);
    if (!r) r = mm ? s.spmm_size(s.h, op, static_cast<int>(c.i[8]), al, A, X, be, Y, ty, alg, &bytes) : s.spmv_size(s.h, op, al, A, X, be, Y, ty, alg, &bytes);
    const CUdeviceptr w = r ? 0 : r28libs2_workspace(std::max<size_t>(bytes, 8));
    if (!r && !w) r = 9;
    if (!r) r = mm ? s.spmm(s.h, op, static_cast<int>(c.i[8]), al, A, X, be, Y, ty, alg, vp(w)) : s.spmv(s.h, op, al, A, X, be, Y, ty, alg, vp(w));
    if (A) s.spmat_destroy(A);
    if (X) (mm ? s.dnmat_destroy : s.dnvec_destroy)(X);
    if (Y) (mm ? s.dnmat_destroy : s.dnvec_destroy)(Y);
    return r;
  }
