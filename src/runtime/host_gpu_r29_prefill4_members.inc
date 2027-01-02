  // ---- round 29 part B (patch 0092, docs/qwen4prefill-r29.md): cuBLAS triangular solves on the card's cuBLAS (VGPU_HOST_GPU_PREFILL4=1) -------------
  // The cuBLAS shim's trsm / trsmBatched come as a LibCall of kind kTrsm through lib_call (patch 0061: operands pushed where the card's copy is not the
  // simulator's, B pulled back or left on the card as card-homed memory has it); lib_run hands it here. The measured rule is not asked (lib_call).
  struct R29P4Fns {
    int (*s)(void*, int, int, int, int, int, int, const float*, const float*, int, float*, int) = nullptr;
    int (*d)(void*, int, int, int, int, int, int, const double*, const double*, int, double*, int) = nullptr;
    int (*sb)(void*, int, int, int, int, int, int, const float*, const float* const*, int, float* const*, int, int) = nullptr;
    int (*db)(void*, int, int, int, int, int, int, const double*, const double* const*, int, double* const*, int, int) = nullptr;
  } r29p4_f;
  r29p4::Stats r29p4_s;
  bool r29p4_on = r29p4::parse_switch(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_PREFILL4"));   // (round 29 fold: on when not set)
  void r29p4_syms(void* hbl) {   // (libs_load, after the products' symbols: missing ones leave the shim's host path to these calls)
    r29p4_f.s = reinterpret_cast<decltype(r29p4_f.s)>(dlsym(hbl, "cublasStrsm_v2"));
    r29p4_f.d = reinterpret_cast<decltype(r29p4_f.d)>(dlsym(hbl, "cublasDtrsm_v2"));
    r29p4_f.sb = reinterpret_cast<decltype(r29p4_f.sb)>(dlsym(hbl, "cublasStrsmBatched"));
    r29p4_f.db = reinterpret_cast<decltype(r29p4_f.db)>(dlsym(hbl, "cublasDtrsmBatched"));
  }
  // 0: done; otherwise the library's status (or 2: no card memory for the pointer lists, or 15: the routine is missing), and the shim computes it.
  int r29p4_run(const LibCall& c) {
    const auto* t = static_cast<const r29p4::R29Trsm*>(c.r29);
    if (!t || !r29p4_on) return 15;
    const auto t0 = std::chrono::steady_clock::now();
    const bool f32 = t->type == kLibF32;
    const int m = static_cast<int>(t->m), n = static_cast<int>(t->n), lda = static_cast<int>(t->lda), ldb = static_cast<int>(t->ldb);
    const float af = static_cast<float>(t->alpha);
    const double ad = t->alpha;
    void* blas = nullptr;   // (round 36, patch 0189)
    if (const int st = lib_blas.get(lf, c.ws, -1, lib_ws, lib_ws_bytes, &blas)) return st;
    int r;
    if (t->pointers()) {
      if (f32 ? !r29p4_f.sb : !r29p4_f.db) return 15;
      const size_t e = t->pa.size();
      if (!lib_ptrs_ensure(2 * e * 8)) return 2;
      std::vector<uint64_t> all;
      all.reserve(2 * e);
      all.insert(all.end(), t->pa.begin(), t->pa.end());
      all.insert(all.end(), t->pb.begin(), t->pb.end());
      if (api.cuMemcpyHtoD(lib_ptrs, all.data(), all.size() * 8)) return 2;
      if (f32)
        r = r29p4_f.sb(blas, t->side, t->uplo, t->trans, t->diag, m, n, &af, reinterpret_cast<const float* const*>(lib_ptrs), lda,
                       reinterpret_cast<float* const*>(lib_ptrs + e * 8), ldb, static_cast<int>(e));
      else
        r = r29p4_f.db(blas, t->side, t->uplo, t->trans, t->diag, m, n, &ad, reinterpret_cast<const double* const*>(lib_ptrs), lda,
                       reinterpret_cast<double* const*>(lib_ptrs + e * 8), ldb, static_cast<int>(e));
    } else {
      if (f32 ? !r29p4_f.s : !r29p4_f.d) return 15;
      if (f32)
        r = r29p4_f.s(blas, t->side, t->uplo, t->trans, t->diag, m, n, &af, reinterpret_cast<const float*>(t->a), lda, reinterpret_cast<float*>(t->b), ldb);
      else
        r = r29p4_f.d(blas, t->side, t->uplo, t->trans, t->diag, m, n, &ad, reinterpret_cast<const double*>(t->a), lda, reinterpret_cast<double*>(t->b), ldb);
    }
    if (r) {
      ++r29p4_s.refused;
      return r;
    }
    ++r29p4_s.calls;
    r29p4_s.entries += t->entries();
    r29p4_s.s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return 0;
  }
  void r29p4_summary() const {
    if (!r29p4_on) return;
    std::fprintf(stderr, "host_gpu_prefill4: on=1 trsm_calls=%llu entries=%llu refused=%llu lib_s=%.6f syms=%d%d%d%d\n", static_cast<unsigned long long>(r29p4_s.calls),
                 static_cast<unsigned long long>(r29p4_s.entries), static_cast<unsigned long long>(r29p4_s.refused), r29p4_s.s, r29p4_f.s ? 1 : 0, r29p4_f.d ? 1 : 0,
                 r29p4_f.sb ? 1 : 0, r29p4_f.db ? 1 : 0);
  }
