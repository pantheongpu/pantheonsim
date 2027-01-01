  // ---- round 35 part C (docs/triton-r35.md): VGPU_HOST_GPU_LIBS2_PLAN, a cuDNN backend execution plan kept per forward convolution shape ----------
  //
  // Included from host_gpu_r28_libs2_members.inc (inside Runtime::Impl), before r28libs2_run_conv. Rules in vgpu/host_gpu_r35_libs2plan.hpp. The
  // backend functions are looked up with LIBS2's cuDNN (r28libs2_load); missing ones leave the switch without effect. The plan's descriptors live in
  // R28Libs2Plan (r35_*) and are destroyed with it (r35lp_free).
  struct R35LpFns {
    int (*create)(int, void**) = nullptr;
    int (*destroy)(void*) = nullptr;
    int (*set)(void*, int, int, int64_t, const void*) = nullptr;
    int (*get)(void*, int, int, int64_t, int64_t*, void*) = nullptr;
    int (*finalize)(void*) = nullptr;
    int (*execute)(void*, void*, void*) = nullptr;
  } r35lp_fn;
  struct R35LpKs {
    unsigned long long tried = 0, kept = 0, no_match = 0, refused = 0, executed = 0, legacy = 0, failed = 0, candidates = 0, packs_kept = 0, packs_made = 0;
  } r35lp_ks;
  bool r35lp_have() const {
    const R35LpFns& f = r35lp_fn;
    return f.create && f.destroy && f.set && f.get && f.finalize && f.execute;
  }
  void r35lp_free(R28Libs2Plan& p) {
    p.r36_packs.clear([&](void* d) { if (r35lp_fn.destroy) r35lp_fn.destroy(d); });
    for (auto it = p.r35_own.rbegin(); it != p.r35_own.rend(); ++it)
      if (*it && r35lp_fn.destroy) r35lp_fn.destroy(*it);
    p.r35_own.clear();
    p.r35_plan = nullptr;
  }
  // A descriptor of `type`, kept in `own` (destroyed with it). nullptr when cuDNN refuses.
  void* r35lp_make(int type, std::vector<void*>& own) {
    void* d = nullptr;
    if (r35lp_fn.create(type, &d) || !d) return nullptr;
    own.push_back(d);
    return d;
  }
  void* r35lp_tensor(const Lib2Tensor& t, int64_t uid, const int64_t* strides, int64_t align, std::vector<void*>& own) {
    using namespace r35lp;
    void* d = r35lp_make(kTensorDesc, own);
    if (!d) return nullptr;
    const int32_t dt = r28libs2_dnn_type(t.type);
    const int64_t n = t.rank;
    R35LpFns& f = r35lp_fn;
    if (f.set(d, kAttrTensorType, kTypeDataType, 1, &dt) || f.set(d, kAttrTensorDims, kTypeInt64, n, t.dims) || f.set(d, kAttrTensorStrides, kTypeInt64, n, strides) ||
        f.set(d, kAttrTensorUid, kTypeInt64, 1, &uid) || f.set(d, kAttrTensorAlign, kTypeInt64, 1, &align) || f.finalize(d))
      return nullptr;
    return d;
  }
  // One execute of `plan` on the call's addresses. 0 done. `book` (round 36 part R): the plan's kept variant packs; the pack of these addresses is used
  // again, or made and kept (a pack is host data cudnnBackendExecute only reads: it was destroyed right after the call before).
  int r35lp_exec(void* plan, uint64_t x, uint64_t w, uint64_t y, CUdeviceptr ws, r36ch::PackBook* book = nullptr) {
    using namespace r35lp;
    const r36ch::PackKey key{x, w, y, static_cast<uint64_t>(ws)};
    if (book)
      if (void* const kept = book->find(key)) {
        ++r35lp_ks.packs_kept;
        return r35lp_fn.execute(r28libs2_cudnn, plan, kept);
      }
    std::vector<void*> own;
    void* vp = r35lp_make(kVariantPack, own);
    int r = vp ? 0 : 9;
    const int64_t uids[3] = {1, 2, 3};
    void* ptrs[3] = {reinterpret_cast<void*>(x), reinterpret_cast<void*>(w), reinterpret_cast<void*>(y)};
    void* wsp = reinterpret_cast<void*>(ws);
    R35LpFns& f = r35lp_fn;
    if (!r) r = f.set(vp, kAttrVpUids, kTypeInt64, 3, uids);
    if (!r) r = f.set(vp, kAttrVpPtrs, kTypeVoidPtr, 3, ptrs);
    if (!r) r = f.set(vp, kAttrVpWorkspace, kTypeVoidPtr, 1, &wsp);
    if (!r) r = f.finalize(vp);
    if (!r) r = f.execute(r28libs2_cudnn, plan, vp);
    if (!r && book) {
      ++r35lp_ks.packs_made;
      own.clear();
      if (void* const old = book->put(key, vp)) f.destroy(old);
    }
    for (void* d : own) f.destroy(d);
    return r;
  }
  // The legacy call has just written the shape's output at c.t[2]: build the backend graph, and keep the first of heuristic mode A's engine
  // configurations whose plan writes the same bytes (to scratch). Sets p.r35_state to 1 (kept) or -1 (the legacy call stays).
  void r35lp_pick(const Lib2Call& c, R28Libs2Plan& p, const uint8_t* al, const uint8_t* be) {
    using namespace r35lp;
    p.r35_state = -1;
    ++r35lp_ks.tried;
    R35LpFns& f = r35lp_fn;
    const Lib2Tensor &tx = c.t[0], &tw = c.t[1], &ty = c.t[2];
    const int64_t elem = static_cast<int64_t>(lib_elem_bytes(ty.type));
    const uint64_t ybytes = ty.bytes();
    int64_t wstr[4];
    const Lib2Tensor& flt = c.op == kL2ConvFilter ? ty : tw;   // (round 36 part D4: the filter is what a backward filter call writes)
    if (tx.rank != 4 || tw.rank != 4 || ty.rank != 4 || !elem || !ybytes || !filter_strides(static_cast<int>(c.i[4 + 3 * 2]), flt.rank, flt.dims, wstr)) {
      ++r35lp_ks.refused;
      return;
    }
    const int64_t align = alignment(tx.addr, tw.addr, ty.addr, elem);
    std::vector<void*>& own = p.r35_own;
    const bool dbl = ty.type == kLibF64;
    void* X = r35lp_tensor(tx, 1, tx.strides, align, own);
    void* W = X ? r35lp_tensor(tw, 2, &flt == &tw ? wstr : tw.strides, align, own) : nullptr;
    void* Y = W ? r35lp_tensor(ty, 3, &flt == &ty ? wstr : ty.strides, align, own) : nullptr;
    void* conv = Y ? r35lp_make(kConvDesc, own) : nullptr;
    bool ok = conv != nullptr;
    if (ok) {
      const int32_t comp = dbl ? 1 : 0, mode = c.i[2] ? 0 : 1;
      const int64_t nsp = 2, pad[2] = {c.i[4], c.i[5]}, str[2] = {c.i[6], c.i[7]}, dil[2] = {c.i[8], c.i[9]};
      ok = !f.set(conv, kAttrConvCompType, kTypeDataType, 1, &comp) && !f.set(conv, kAttrConvMode, kTypeConvMode, 1, &mode) &&
           !f.set(conv, kAttrConvSpatialDims, kTypeInt64, 1, &nsp) && !f.set(conv, kAttrConvDilations, kTypeInt64, 2, dil) &&
           !f.set(conv, kAttrConvStrides, kTypeInt64, 2, str) && !f.set(conv, kAttrConvPrePad, kTypeInt64, 2, pad) &&
           !f.set(conv, kAttrConvPostPad, kTypeInt64, 2, pad) && !f.finalize(conv);
    }
    const r36tr::ConvOp o = r36tr::conv_op(c.op);   // (round 36 part D4: the operation's descriptor type and attributes; X, W, Y are c.t[0], [1], [2])
    void* op = ok ? r35lp_make(o.type, own) : nullptr;
    ok = op != nullptr;
    if (ok) {
      const int st = dbl ? kTypeDouble : kTypeFloat;
      ok = !f.set(op, o.conv, kTypeDescriptor, 1, &conv) && !f.set(op, o.t[0], kTypeDescriptor, 1, &X) && !f.set(op, o.t[1], kTypeDescriptor, 1, &W) &&
           !f.set(op, o.t[2], kTypeDescriptor, 1, &Y) && !f.set(op, o.alpha, st, 1, al) && !f.set(op, o.beta, st, 1, be) && !f.finalize(op);
    }
    void* graph = ok ? r35lp_make(kOpGraph, own) : nullptr;
    ok = graph && !f.set(graph, kAttrGraphHandle, kTypeHandle, 1, &r28libs2_cudnn) && !f.set(graph, kAttrGraphOps, kTypeDescriptor, 1, &op) && !f.finalize(graph);
    void* heur = ok ? r35lp_make(kEngineHeur, own) : nullptr;
    const int32_t hmode = kHeurModeA;
    ok = heur && !f.set(heur, kAttrHeurGraph, kTypeDescriptor, 1, &graph) && !f.set(heur, kAttrHeurMode, kTypeHeurMode, 1, &hmode) && !f.finalize(heur);
    void* cfgs[8] = {};
    int64_t got = 0;
    if (ok) {
      for (int k = 0; k < 8 && ok; ++k) ok = (cfgs[k] = r35lp_make(kEngineCfg, own)) != nullptr;
      ok = ok && !f.get(heur, kAttrHeurResults, kTypeDescriptor, 8, &got, cfgs) && got > 0;
    }
    if (!ok) {
      ++r35lp_ks.refused;
      r35lp_free(p);
      return;
    }
    CUdeviceptr y2 = 0;
    std::vector<uint8_t> ref(ybytes), out(ybytes);
    if (api.cuMemAlloc(&y2, ybytes) || api.cuMemcpyDtoH(ref.data(), ty.addr, ybytes)) {
      if (y2 && lf.mem_free) lf.mem_free(y2);
      ++r35lp_ks.refused;
      r35lp_free(p);
      return;
    }
    // (y2 has y's span; the plan writes it with y's strides from y2's base)
    for (int64_t k = 0; k < std::min<int64_t>(got, 8) && p.r35_state < 0; ++k) {
      ++r35lp_ks.candidates;
      void* plan = nullptr;
      if (f.create(kPlanDesc, &plan) || !plan) continue;
      int64_t ws = 0, n = 0;
      bool good = !f.set(plan, kAttrPlanHandle, kTypeHandle, 1, &r28libs2_cudnn) && !f.set(plan, kAttrPlanEngineCfg, kTypeDescriptor, 1, &cfgs[k]) &&
                  !f.finalize(plan) && !f.get(plan, kAttrPlanWorkspace, kTypeInt64, 1, &n, &ws) && ws >= 0 && ws <= (int64_t{1} << 30);
      const CUdeviceptr wsp = good && ws ? r28libs2_workspace(static_cast<size_t>(ws)) : 0;
      if (good && ws && !wsp) good = false;
      if (good) good = r35lp_exec(plan, tx.addr, tw.addr, y2, wsp) == 0 && !api.cuMemcpyDtoH(out.data(), y2, ybytes) && std::memcmp(out.data(), ref.data(), ybytes) == 0;
      if (good) {
        // (round 36 part B7, patch 0190) the heuristics and the other configurations are large and not used again: the plan keeps its own configuration and the graph
        const auto done = [&](void* d) { return d == heur || (d != cfgs[k] && std::find(std::begin(cfgs), std::end(cfgs), d) != std::end(cfgs)); };
        for (void* d : own)
          if (done(d)) f.destroy(d);
        own.erase(std::remove_if(own.begin(), own.end(), done), own.end());
        own.push_back(plan);
        p.r35_plan = plan;
        p.r35_ws = ws;
        p.r35_align = align;
        p.r35_state = 1;
        ++r35lp_ks.kept;
        if (logging()) std::fprintf(stderr, "host_gpu_libs2plan: shape kept, candidate %lld of %lld, workspace %.1f MiB\n", static_cast<long long>(k + 1),
                                    static_cast<long long>(got), static_cast<double>(ws) / 1048576.0);
      } else {
        f.destroy(plan);
      }
    }
    if (lf.mem_free) lf.mem_free(y2);
    if (p.r35_state < 0) {
      ++r35lp_ks.no_match;
      r35lp_free(p);
    }
  }
  // A forward convolution through the kept plan, or `legacy()` (cudnnConvolutionForward). The return is the call's status.
  template <class Legacy>
  int r35lp_conv(const Lib2Call& c, R28Libs2Plan& p, const uint8_t* al, const uint8_t* be, Legacy&& legacy) {
    if (!r35lp::process_on() || !r35lp_have() || p.r35_state < 0) return legacy();
    const uint64_t x = c.t[0].addr, w = c.t[1].addr, y = c.t[2].addr;
    if (p.r35_state == 1) {
      if (!r35lp::meets(x, w, y, p.r35_align)) {
        ++r35lp_ks.legacy;
        return legacy();
      }
      const CUdeviceptr ws = p.r35_ws ? r28libs2_workspace(static_cast<size_t>(p.r35_ws)) : 0;
      if (!p.r35_ws || ws) {
        if (r35lp_exec(p.r35_plan, x, w, y, ws, r36ch::process_on() ? &p.r36_packs : nullptr) == 0) {
          ++r35lp_ks.executed;
          return 0;
        }
        ++r35lp_ks.failed;
        r35lp_free(p);
        p.r35_state = -1;
      }
      return legacy();
    }
    const int32_t ty = c.t[2].type;
    const bool fl = ty == kLibF32 || ty == kLibF16 || ty == kLibBf16 || ty == kLibF64;
    if (!r35lp::eligible(c.op == kL2ConvFwd || r36tr::plan_on(), c.d[1], static_cast<int>(c.i[0]), c.t[0].type, c.t[1].type, ty, fl)) {
      p.r35_state = -1;
      return legacy();
    }
    const int r = legacy();
    if (r) {
      p.r35_state = -1;
      return r;
    }
    r35lp_pick(c, p, al, be);
    return 0;
  }
  void r35lp_summary() const {
    if (!r35lp::process_on() || !r35lp_ks.tried) return;
    const R35LpKs& k = r35lp_ks;
    std::fprintf(stderr, "host_gpu_libs2plan: on=1 have=%d tried=%llu kept=%llu no_match=%llu refused=%llu candidates=%llu executed=%llu legacy=%llu failed=%llu packs_kept=%llu packs_made=%llu\n",
                 r35lp_have() ? 1 : 0, k.tried, k.kept, k.no_match, k.refused, k.candidates, k.executed, k.legacy, k.failed, k.packs_kept, k.packs_made);
  }
