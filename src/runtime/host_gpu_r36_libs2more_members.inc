  // Round 36 part J5 (patch 0174, docs/libaudit-r36.md): VGPU_HOST_GPU_LIBS2_MORE's calls on the card. A part of host_gpu_r28_libs2_members.inc (inside
  // Runtime::Impl), whose r28libs2_call moves the operands and results. Two kinds: cuDNN's recurrent passes, and routines called by name (r36lm::Flat).
  struct R36LmDnnFns {   // cuDNN's CTC loss and spatial transformer
    int (*ctc_create)(void**) = nullptr;
    int (*ctc_destroy)(void*) = nullptr;
    int (*ctc_set)(void*, int, int, int, int) = nullptr;
    int (*ctc_size)(void*, void*, void*, const int*, const int*, const int*, int, void*, size_t*) = nullptr;
    int (*ctc)(void*, void*, const void*, const int*, const int*, const int*, void*, void*, void*, int, void*, void*, size_t) = nullptr;
    int (*st_create)(void**) = nullptr;
    int (*st_destroy)(void*) = nullptr;
    int (*st_set)(void*, int, int, int, const int*) = nullptr;
    int (*st_fwd)(void*, void*, const void*, void*, const void*, const void*, const void*, void*, void*) = nullptr;
    int (*st_back)(void*, void*, const void*, void*, const void*, const void*, void*, void*, const void*, void*, const void*, const void*, const void*, void*) = nullptr;
    int (*grid_fwd)(void*, void*, const void*, void*) = nullptr;
    int (*grid_back)(void*, void*, const void*, void*) = nullptr;
    bool ok = false;
  } r36lm_dnn;
  struct R36LmRnnFns {
    int (*rnn_create)(void**) = nullptr;
    int (*rnn_destroy)(void*) = nullptr;
    int (*rnn_set)(void*, int, int, int, int, int, int, int, int, int32_t, int32_t, int32_t, int32_t, void*, uint32_t) = nullptr;
    int (*data_create)(void**) = nullptr;
    int (*data_destroy)(void*) = nullptr;
    int (*data_set)(void*, int, int, int, int, int, const int*, void*) = nullptr;
    int (*drop_create)(void**) = nullptr;
    int (*drop_destroy)(void*) = nullptr;
    int (*drop_restore)(void*, void*, float, void*, size_t, unsigned long long) = nullptr;
    int (*drop_size)(void*, size_t*) = nullptr;
    int (*temp)(void*, void*, int, void*, size_t*, size_t*) = nullptr;
    int (*weight_size)(void*, void*, size_t*) = nullptr;
    int (*weight_params)(void*, void*, int32_t, size_t, const void*, int32_t, void*, void**, void*, void**) = nullptr;
    int (*build_dynamic)(void*, void*, int) = nullptr;
    int (*fwd)(void*, void*, int, const int32_t*, void*, const void*, void*, void*, void*, const void*, void*, void*, const void*, void*, size_t, const void*, size_t, void*, size_t,
               void*) = nullptr;
    int (*back_data)(void*, void*, const int32_t*, void*, const void*, const void*, void*, void*, void*, const void*, const void*, void*, void*, const void*, const void*, void*, size_t,
                     const void*, size_t, void*, size_t, void*) = nullptr;
    int (*back_weights)(void*, void*, int, const int32_t*, void*, const void*, void*, const void*, void*, const void*, size_t, void*, size_t, void*, size_t, void*) = nullptr;
    bool ok = false;
  } r36lm_rnn;
  RateBook r36lm_rates;   // the rule's cells of kL2Dnn and kL2Blas (r28libs2_rates has a path for each of the first five families)
  std::unordered_map<std::string, void*> r36lm_fns[kL2Families];   // a flat call's functions by name (null: the library has none)
  std::vector<void*> r36lm_libs[kL2Families];                      // the family's loaded files, the last first
  std::map<std::string, uint64_t> r36lm_count;                     // calls the card ran, by name

  RateBook& r28libs2_book(int family) { return family < kRatePaths ? r28libs2_rates : r36lm_rates; }
  static RatePath r28libs2_path(int family) { return static_cast<RatePath>(family % kRatePaths); }

  void r36lm_loaded(int family, void* const* by_name, int n) {   // (after a family's files are open)
    std::vector<void*>& v = r36lm_libs[family];
    for (int k = n; k-- > 0;)
      if (by_name[k]) v.push_back(by_name[k]);
    if (!r36lm::process().dnn || (family != kL2Conv && family != kL2Norm && family != kL2Dnn)) return;
    R36LmRnnFns& f = r36lm_rnn;
    f.ok = true;
    const auto sym = [&](const char* name, auto& fn) {
      void* p = nullptr;
      for (size_t k = 0; !p && k < v.size(); ++k) p = dlsym(v[k], name);
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(p);
      if (!fn) f.ok = false;
    };
    sym("cudnnCreateRNNDescriptor", f.rnn_create); sym("cudnnDestroyRNNDescriptor", f.rnn_destroy); sym("cudnnSetRNNDescriptor_v8", f.rnn_set);
    sym("cudnnCreateRNNDataDescriptor", f.data_create); sym("cudnnDestroyRNNDataDescriptor", f.data_destroy); sym("cudnnSetRNNDataDescriptor", f.data_set);
    sym("cudnnCreateDropoutDescriptor", f.drop_create); sym("cudnnDestroyDropoutDescriptor", f.drop_destroy); sym("cudnnRestoreDropoutDescriptor", f.drop_restore);
    sym("cudnnDropoutGetStatesSize", f.drop_size); sym("cudnnGetRNNTempSpaceSizes", f.temp); sym("cudnnGetRNNWeightSpaceSize", f.weight_size);
    sym("cudnnGetRNNWeightParams", f.weight_params); sym("cudnnBuildRNNDynamic", f.build_dynamic); sym("cudnnRNNForward", f.fwd);
    sym("cudnnRNNBackwardData_v8", f.back_data); sym("cudnnRNNBackwardWeights_v8", f.back_weights);
    const bool rnn_ok = f.ok;
    R36LmDnnFns& o = r36lm_dnn;
    f.ok = true;
    sym("cudnnCreateCTCLossDescriptor", o.ctc_create); sym("cudnnDestroyCTCLossDescriptor", o.ctc_destroy); sym("cudnnSetCTCLossDescriptor_v9", o.ctc_set);
    sym("cudnnGetCTCLossWorkspaceSize", o.ctc_size); sym("cudnnCTCLoss", o.ctc);
    sym("cudnnCreateSpatialTransformerDescriptor", o.st_create); sym("cudnnDestroySpatialTransformerDescriptor", o.st_destroy);
    sym("cudnnSetSpatialTransformerNdDescriptor", o.st_set); sym("cudnnSpatialTfSamplerForward", o.st_fwd); sym("cudnnSpatialTfSamplerBackward", o.st_back);
    sym("cudnnSpatialTfGridGeneratorForward", o.grid_fwd); sym("cudnnSpatialTfGridGeneratorBackward", o.grid_back);
    o.ok = f.ok;
    f.ok = rnn_ok;
  }

  // What is kept of a network between calls (a part of R28Libs2Plan, defined before it): its descriptors and the space it asks for.
  // desc: 0 the network, 1 x's data, 2 y's data, 3 the h state's tensor, 4 the c state's, 5 the dropout.
  static bool r36lm_draws(const Lib2Call& c) { return c.d.size() == 3 && c.d[2] > 0.0; }
  int r36lm_rnn_plan(const Lib2Call& c, R28Libs2Plan& p) {
    using namespace r36lm;
    R36LmRnnFns& f = r36lm_rnn;
    const auto at = [&](int k) { return static_cast<int>(c.i[static_cast<size_t>(k)]); };
    const int B = at(kB), pls = at(kLayers) * at(kDirs), gates = rnn_gates(at(kMode));
    if (c.i.size() != static_cast<size_t>(kRnnInts) + static_cast<size_t>(B) + static_cast<size_t>(pls) * (2 * gates + 1) * 2) return 9;
    if (int r = f.rnn_create(&p.r36_rnn[0])) return r;
    if (r36lm_draws(c)) {
      size_t need = 0;
      const Lib2Tensor& st = c.t.back();   // (the last tensor of every pass)
      if (f.drop_size(r28libs2_cudnn, &need) || !st.addr || need != st.bytes()) return 9;
      if (int r = f.drop_create(&p.r36_rnn[5])) return r;
      if (int r = f.drop_restore(p.r36_rnn[5], r28libs2_cudnn, static_cast<float>(c.d[2]), reinterpret_cast<void*>(st.addr), need, 0)) return r;
    }
    if (int r = f.rnn_set(p.r36_rnn[0], at(kAlgo), at(kMode), at(kBias), at(kDirs) - 1, at(kInput), at(kType), at(kMath), at(kMathType), at(kIn), at(kHid), at(kProj), at(kLayers),
                          p.r36_rnn[5], static_cast<uint32_t>(c.i[kAux])))
      return r;
    if (at(kAlgo) == 2)   // (CUDNN_RNN_ALGO_PERSIST_DYNAMIC: its kernels are made for the batch size)
      if (int r = f.build_dynamic(r28libs2_cudnn, p.r36_rnn[0], B)) return r;
    std::vector<int> len(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) len[static_cast<size_t>(b)] = static_cast<int>(c.i[static_cast<size_t>(kRnnInts + b)]);
    for (int k = 0; k < 2; ++k) {
      uint8_t fill[8] = {};
      const int32_t ty = c.t[0].type;
      const double v = c.d[static_cast<size_t>(k)];
      if (ty == kLibF64) std::memcpy(fill, &v, 8);
      else if (ty == kLibF32) { const float x = static_cast<float>(v); std::memcpy(fill, &x, 4); }
      else if (v != 0.0) return 9;   // (a half-precision padding value other than zero: not one a program was seen to set)
      if (int r = f.data_create(&p.r36_rnn[1 + k])) return r;
      if (int r = f.data_set(p.r36_rnn[1 + k], at(kType), at(kXLayout + k), at(kT), B, at(kXV + k), len.data(), at(kXFill + k) ? fill : nullptr)) return r;
    }
    const int out = at(kMode) == 2 ? at(kProj) : at(kHid);
    for (int k = 0; k < 2; ++k) {
      const int w = k ? at(kHid) : out, dims[3] = {pls, B, w}, strides[3] = {B * w, w, 1};
      if (int r = r28libs2_dnn.tensor_create(&p.r36_rnn[3 + k])) return r;
      if (int r = r28libs2_dnn.tensor_set(p.r36_rnn[3 + k], at(kType), 3, dims, strides)) return r;
    }
    // The program has laid its weights out by the simulator's cudnnGetRNNWeightParams and sized the reserve by its cudnnGetRNNTempSpaceSizes.
    size_t bytes = 0, work = 0, reserve = 0;
    const int64_t es = static_cast<int64_t>(lib_elem_bytes(c.t[0].type));
    if (int r = f.weight_size(r28libs2_cudnn, p.r36_rnn[0], &bytes)) return r;
    if (bytes != static_cast<size_t>(c.i[kWeights] * es)) return 9;
    const bool train = c.op != kL2RnnForward || at(kPass) == 1;   // (CUDNN_FWD_MODE_TRAINING)
    if (int r = f.temp(r28libs2_cudnn, p.r36_rnn[0], train ? 1 : 0, p.r36_rnn[1], &work, &reserve)) return r;
    if (train && reserve > static_cast<size_t>(c.i[kReserve])) return 9;
    const char* const base = reinterpret_cast<const char*>(uint64_t{1} << 40);   // (only the offsets are asked for)
    void *md = nullptr, *bd = nullptr;
    int bad = r28libs2_dnn.tensor_create(&md) || r28libs2_dnn.tensor_create(&bd);
    size_t o = static_cast<size_t>(kRnnInts + B);
    for (int pl = 0; pl < pls && !bad; ++pl)
      for (int lin = 0; lin <= 2 * gates && !bad; ++lin, o += 2) {
        void *m = nullptr, *b = nullptr;
        if (f.weight_params(r28libs2_cudnn, p.r36_rnn[0], pl, bytes, base, lin, md, &m, bd, &b)) bad = 1;
        const auto off = [&](void* q) { return q ? (static_cast<const char*>(q) - base) / es : int64_t{-1}; };
        if (off(m) != c.i[o] || off(b) != c.i[o + 1]) bad = 1;
      }
    if (md) r28libs2_dnn.tensor_destroy(md);
    if (bd) r28libs2_dnn.tensor_destroy(bd);
    if (bad) return 9;
    p.ws = work;
    p.r36_reserve = reserve;
    if (logging())
      std::fprintf(stderr, "host_gpu: recurrent plan (op %d): mode %d, %d x %d, %d layers, %d directions, %zu weights' bytes, workspace %.1f MiB, reserve %.1f of the program's %.1f MiB\n", c.op,
                   at(kMode), at(kIn), at(kHid), at(kLayers), at(kDirs), bytes, work / 1048576.0, reserve / 1048576.0, c.i[kReserve] / 1048576.0);
    return 0;
  }
  void r36lm_plan_free(R28Libs2Plan& p) {
    void* (&d)[6] = p.r36_rnn;
    if (p.r36_kind) {   // (r36lm_run_dnn's: 0 the loss's or the transformer's descriptor, 1.. tensors)
      if (d[0]) (p.r36_kind == 1 ? r36lm_dnn.ctc_destroy : r36lm_dnn.st_destroy)(d[0]);
      for (int k = 1; k < 6; ++k)
        if (d[k]) r28libs2_dnn.tensor_destroy(d[k]);
      for (void*& x : d) x = nullptr;
      return;
    }
    if (d[0]) r36lm_rnn.rnn_destroy(d[0]);
    for (int k = 1; k < 3; ++k)
      if (d[k]) r36lm_rnn.data_destroy(d[k]);
    for (int k = 3; k < 5; ++k)
      if (d[k]) r28libs2_dnn.tensor_destroy(d[k]);
    if (d[5]) r36lm_rnn.drop_destroy(d[5]);
    for (void*& x : d) x = nullptr;
  }
  int r36lm_run_rnn(const Lib2Call& c, R28Libs2Plan& p, bool fresh) {
    using namespace r36lm;
    R36LmRnnFns& f = r36lm_rnn;
    const size_t want = c.op == kL2RnnForward ? 9 : c.op == kL2RnnBackData ? 12 : 6;
    if (!f.ok || c.t.size() != want || c.i.size() < static_cast<size_t>(kRnnInts) || c.d.size() != 3) return 9;
    if (fresh)
      if (int r = r36lm_rnn_plan(c, p)) return r;
    void* (&d)[6] = p.r36_rnn;
    if (!fresh && r36lm_draws(c)) {   // (the states' address and the probability are the call's)
      const Lib2Tensor& st = c.t.back();
      if (!d[5] || !st.addr) return 9;
      if (int r = f.drop_restore(d[5], r28libs2_cudnn, static_cast<float>(c.d[2]), reinterpret_cast<void*>(st.addr), st.bytes(), 0)) return r;
    }
    const CUdeviceptr ws = p.ws ? r28libs2_workspace(p.ws) : 0;
    if (p.ws && !ws) return 9;
    const auto a = [&](int k) { return reinterpret_cast<void*>(c.t[static_cast<size_t>(k)].addr); };
    void* const w = reinterpret_cast<void*>(ws);
    const size_t wb = static_cast<size_t>(c.i[kWeights]) * lib_elem_bytes(c.t[0].type), rb = static_cast<size_t>(c.i[kReserve]);
    if (c.op == kL2RnnForward)
      return f.fwd(r28libs2_cudnn, d[0], static_cast<int>(c.i[kPass]), nullptr, d[1], a(0), d[2], a(1), d[3], a(2), a(3), d[4], a(4), a(5), wb, a(6), p.ws, w, a(7) ? rb : 0, a(7));
    if (c.op == kL2RnnBackData)
      return f.back_data(r28libs2_cudnn, d[0], nullptr, d[2], a(0), a(1), d[1], a(2), d[3], a(3), a(4), a(5), d[4], a(6), a(7), a(8), wb, a(9), p.ws, w, rb, a(10));
    return f.back_weights(r28libs2_cudnn, d[0], static_cast<int>(c.i[kPass]), nullptr, d[1], a(0), d[3], a(1), d[2], a(2), wb, a(3), p.ws, w, rb, a(4));
  }

  // The CTC loss, the bilinear sampler and the affine grid. A call's tensors and numbers: vgpu/host_gpu_r36_libs2more.hpp.
  int r36lm_run_dnn(const Lib2Call& c, R28Libs2Plan& p, bool fresh) {
    using namespace r36lm;
    R36LmDnnFns& f = r36lm_dnn;
    if (!f.ok) return 9;
    void* (&d)[6] = p.r36_rnn;
    void* const h = r28libs2_cudnn;
    const auto a = [&](int k) { return reinterpret_cast<void*>(c.t[static_cast<size_t>(k)].addr); };
    const auto at = [&](int k) { return static_cast<int>(c.i[static_cast<size_t>(k)]); };
    if (c.op == kL2Ctc) {
      if (c.t.size() != 3 || c.i.size() != 5 || c.flat.args.size() != 3) return 9;
      if (fresh) {
        p.r36_kind = 1;
        if (int r = f.ctc_create(&d[0])) return r;
        if (int r = f.ctc_set(d[0], at(1), at(2), at(3), at(4))) return r;
        for (int k = 0; k < 2; ++k) {   // (three dimensions exactly: r28libs2_tensor would add a fourth)
          const Lib2Tensor& x = c.t[static_cast<size_t>(2 * k)];
          if (!x.addr) continue;
          int dims[3], strides[3];
          for (int j = 0; j < 3; ++j) dims[j] = static_cast<int>(x.dims[j]), strides[j] = static_cast<int>(x.strides[j]);
          if (int r = r28libs2_dnn.tensor_create(&d[1 + k])) return r;
          if (int r = r28libs2_dnn.tensor_set(d[1 + k], r28libs2_dnn_type(x.type), 3, dims, strides)) return r;
        }
      }
      const auto host = [&](int k) { return reinterpret_cast<const int*>(static_cast<intptr_t>(c.flat.args[static_cast<size_t>(k)].v)); };
      size_t bytes = 0;   // (the lengths' as much as the shape's: asked for at every call)
      if (int r = f.ctc_size(h, d[1], d[2], host(0), host(1), host(2), at(0), d[0], &bytes)) return r;
      const CUdeviceptr ws = r28libs2_workspace(std::max<size_t>(bytes, 8));
      if (!ws) return 9;
      return f.ctc(h, d[1], a(0), host(0), host(1), host(2), a(1), d[2], a(2), at(0), d[0], reinterpret_cast<void*>(ws), bytes);
    }
    if (c.i.size() != 6) return 9;
    if (fresh) {
      p.r36_kind = 2;
      const int dims[4] = {at(2), at(3), at(4), at(5)};
      if (int r = f.st_create(&d[0])) return r;
      if (int r = f.st_set(d[0], at(0), at(1), 4, dims)) return r;
      const int n = c.op == kL2StSample ? 2 : c.op == kL2StSampleBack ? 3 : 0;
      for (int k = 0; k < n; ++k)
        if (int r = r28libs2_tensor(c.t[static_cast<size_t>(k)], &d[1 + k])) return r;
    }
    if (c.op == kL2StGrid) return f.grid_fwd(h, d[0], a(0), a(1));
    if (c.op == kL2StGridBack) return f.grid_back(h, d[0], a(0), a(1));
    uint8_t v[4][8];   // (the scales, in the type they scale)
    for (size_t k = 0; k < c.d.size() && k < 4; ++k)
      if (!r36lm_scalar(c.t[0].type, c.d[k], v[k])) return 9;
    if (c.op == kL2StSample) return f.st_fwd(h, d[0], v[0], d[1], a(0), a(2), v[1], d[2], a(1));
    return f.st_back(h, d[0], v[0], d[1], a(0), v[1], d[2], a(1), v[2], d[3], a(2), a(3), v[3], a(4));
  }
  static bool r36lm_scalar(int type, double v, uint8_t* out) {
    const float x = static_cast<float>(v);
    if (type == kLibF64) std::memcpy(out, &v, 8);
    else if (type == kLibF32) std::memcpy(out, &x, 4);
    else return false;
    return true;
  }

  // ---- routines called by name ----
  void* r36lm_fn(int family, const std::string& name) {
    const auto it = r36lm_fns[family].find(name);
    if (it != r36lm_fns[family].end()) return it->second;
    void* p = nullptr;
    for (void* l : r36lm_libs[family])
      if ((p = dlsym(l, name.c_str()))) break;
    return r36lm_fns[family][name] = p;
  }
  struct R36LmJacobi {   // (destroyed with the call)
    int (*destroy)(void*);
    void* p = nullptr;
    ~R36LmJacobi() { if (p) destroy(p); }
  };
  int r36lm_run_flat(const Lib2Call& c) {
    using namespace r36lm;
    void* blas = nullptr;   // (round 36, patch 0189)
    if (c.family == kL2Blas && lib_blas.get(lf, c.flat.blas_ws, -1, lib_ws, lib_ws_bytes, &blas)) return 9;
    void* const h = c.family == kL2Blas ? blas : c.family == kL2Sparse ? r28libs2_sparse.h : r28libs2_solver.h;
    void* const fn = r36lm_fn(c.family, c.flat.name);
    if (!h || !fn) return 9;
    int count = 0, host_out = 0;
    size_t bytes = 0, host_bytes = 0;
    CUdeviceptr ws = 0;
    R36LmJacobi jac{r28libs2_solver.jinfo_destroy};
    for (const FlatArg& a : c.flat.args)   // (round 36 part W7, patch 0186)
      if (a.k == kMatDescr && !r36sk_matdescr(a.v)) return 9;
    for (const FlatArg& a : c.flat.args)
      if (a.k == kJacobi && !jac.p) {
        R28Libs2Solver& s = r28libs2_solver;
        const auto sort = reinterpret_cast<int (*)(void*, int)>(r36lm_fn(kL2Solver, "cusolverDnXgesvdjSetSortEig"));
        if (!s.jinfo_create || s.jinfo_create(&jac.p) || !jac.p || !sort || sort(jac.p, c.flat.jacobi_sort)) return 9;
        if (c.flat.jacobi_tol > 0 && s.jinfo_tol(jac.p, c.flat.jacobi_tol)) return 9;
        if (c.flat.jacobi_sweeps > 0 && s.jinfo_sweeps(jac.p, c.flat.jacobi_sweeps)) return 9;
      }
    const auto value = [&](const FlatArg& a) -> int64_t {
      const auto ip = [](const void* p) { return static_cast<int64_t>(reinterpret_cast<intptr_t>(p)); };
      switch (a.k) {
        case kTensor: return static_cast<int64_t>(c.t[static_cast<size_t>(a.v)].addr);
        case kWork: return static_cast<int64_t>(ws);
        case kWorkCount: return c.flat.elem > 1 ? count : static_cast<int64_t>(bytes);
        case kHostWork: return host_bytes ? ip(r28libs2_host_work.data()) : 0;
        case kHostBytes: return static_cast<int64_t>(host_bytes);
        case kParams: return ip(r28libs2_solver.params);
        case kOutCount: return ip(&count);
        case kOutBytes: return ip(&bytes);
        case kOutHostBytes: return ip(&host_bytes);
        case kJacobi: return ip(jac.p);
        case kHostOut: return ip(&host_out);
        case kMatDescr: return ip(r36sk_matdescr(a.v));   // (round 36 part W7, patch 0186)
        default: return 0;
      }
    };
    FlatSlots s;
    if (!c.flat.size_name.empty()) {
      void* const sz = r36lm_fn(c.family, c.flat.size_name);
      if (!sz || !flat_slots(c.flat.size_args, h, value, &s)) return 9;
      if (int r = flat_call(sz, s)) return r;
      if (c.flat.elem > 1) bytes = static_cast<size_t>(std::max(count, 1)) * static_cast<size_t>(c.flat.elem);
      ws = r28libs2_workspace(std::max<size_t>(bytes, 8));
      if (!ws) return 9;
      if (r28libs2_host_work.size() < host_bytes) r28libs2_host_work.resize(host_bytes);
    }
    s = FlatSlots{};
    if (!flat_slots(c.flat.args, h, value, &s)) return 9;
    void* const mode = c.flat.device_results ? r36lm_fn(c.family, "cublasSetPointerMode_v2") : nullptr;   // (the runtime's own handle is in host pointer mode)
    if (c.flat.device_results && !mode) return 9;
    if (mode) reinterpret_cast<int (*)(void*, int)>(mode)(h, 1);
    const int r = flat_call(fn, s);
    if (mode) reinterpret_cast<int (*)(void*, int)>(mode)(h, 0);
    if (!r) ++r36lm_count[c.flat.name];
    return r ? r : host_out ? 9 : 0;   // (an argument error the library reports on the host: the host path says so itself)
  }
  // A sparse product whole: cuSPARSE's four steps on the card, the result read back (SpGemmOut).
  CUdeviceptr r36lm_buf[4] = {};
  size_t r36lm_buf_bytes[4] = {};
  CUdeviceptr r36lm_buffer(int k, size_t bytes) {
    if (bytes > r36lm_buf_bytes[k]) {
      if (r36lm_buf[k] && lf.mem_free) lf.mem_free(r36lm_buf[k]);   // (every call before this one has been waited for: the family is not queued)
      r36lm_buf[k] = 0;
      r36lm_buf_bytes[k] = 0;
      const size_t want = std::max<size_t>(bytes + bytes / 2, 1u << 20);
      if (api.cuMemAlloc(&r36lm_buf[k], want)) return r36lm_buf[k] = 0;
      r36lm_buf_bytes[k] = want;
    }
    return r36lm_buf[k];
  }
  int r36lm_run_spgemm(const Lib2Call& c) {
    R28Libs2Sparse& s = r28libs2_sparse;
    if (c.t.size() != 6 || c.i.size() != 13 || c.d.empty() || c.flat.args.size() != 1) return 9;
    using Size = int (*)(void*, int, int, const void*, void*, void*, const void*, void*, int, int, void*, size_t*, void*);
    const auto fn = [&](const char* n) { return r36lm_fn(kL2Sparse, n); };
    const auto create = reinterpret_cast<int (*)(void**)>(fn("cusparseSpGEMM_createDescr"));
    const auto destroy = reinterpret_cast<int (*)(void*)>(fn("cusparseSpGEMM_destroyDescr"));
    const auto estimate = reinterpret_cast<Size>(fn("cusparseSpGEMM_workEstimation")), compute = reinterpret_cast<Size>(fn("cusparseSpGEMM_compute"));
    const auto copy = reinterpret_cast<int (*)(void*, int, int, const void*, void*, void*, const void*, void*, int, int, void*)>(fn("cusparseSpGEMM_copy"));
    const auto size = reinterpret_cast<int (*)(void*, int64_t*, int64_t*, int64_t*)>(fn("cusparseSpMatGetSize"));
    const auto set = reinterpret_cast<int (*)(void*, void*, void*, void*)>(fn("cusparseCsrSetPointers"));
    if (!create || !destroy || !estimate || !compute || !copy || !size || !set) return 9;
    const auto vp = [](uint64_t a) { return reinterpret_cast<void*>(a); };
    const bool dbl = c.t[2].type == kLibF64, cplx = c.t[2].comps == 2;
    const int ty = (dbl ? 1 : 0) + (cplx ? 4 : 0), alg = static_cast<int>(c.i[12]), it_off = static_cast<int>(c.i[4]), it_col = static_cast<int>(c.i[5]);
    const auto width = [](int it) { return it == 3 ? size_t{8} : size_t{4}; };   // (CUSPARSE_INDEX_64I)
    double ad[2] = {c.d[0], c.d.size() > 1 ? c.d[1] : 0.0}, bd[2] = {0, 0};
    float af[2] = {static_cast<float>(ad[0]), static_cast<float>(ad[1])};
    const void* const al = dbl ? static_cast<const void*>(ad) : af;
    void *A = nullptr, *B = nullptr, *C = nullptr, *d = nullptr;
    const auto csr = [&](void** m, size_t t, size_t i) {
      return s.csr(m, c.i[i], c.i[i + 1], c.i[i + 2], vp(c.t[t].addr), vp(c.t[t + 1].addr), vp(c.t[t + 2].addr), static_cast<int>(c.i[i + 4]), static_cast<int>(c.i[i + 5]),
                   static_cast<int>(c.i[i + 3]), ty);
    };
    int r = csr(&A, 0, 0);
    if (!r) r = csr(&B, 3, 6);
    const size_t off_bytes = static_cast<size_t>(c.i[0] + 1) * width(it_off);
    const CUdeviceptr off = r ? 0 : r36lm_buffer(0, off_bytes);
    if (!r && !off) r = 9;
    if (!r) r = s.csr(&C, c.i[0], c.i[7], 0, vp(off), nullptr, nullptr, it_off, it_col, 0, ty);
    if (!r) r = create(&d);
    size_t n1 = 0, n2 = 0;
    CUdeviceptr b1 = 0, b2 = 0;
    if (!r) r = estimate(r28libs2_sparse.h, 0, 0, al, A, B, bd, C, ty, alg, d, &n1, nullptr);
    if (!r && !(b1 = r36lm_buffer(1, std::max<size_t>(n1, 8)))) r = 9;
    if (!r) r = estimate(r28libs2_sparse.h, 0, 0, al, A, B, bd, C, ty, alg, d, &n1, vp(b1));
    if (!r) r = compute(r28libs2_sparse.h, 0, 0, al, A, B, bd, C, ty, alg, d, &n2, nullptr);
    if (!r && !(b2 = r36lm_buffer(2, std::max<size_t>(n2, 8)))) r = 9;
    if (!r) r = compute(r28libs2_sparse.h, 0, 0, al, A, B, bd, C, ty, alg, d, &n2, vp(b2));
    int64_t rows = 0, cols = 0, nnz = 0;
    if (!r) r = size(C, &rows, &cols, &nnz);
    const size_t val_bytes = static_cast<size_t>(nnz) * lib_elem_bytes(c.t[2].type) * static_cast<size_t>(c.t[2].comps), col_bytes = static_cast<size_t>(nnz) * width(it_col);
    const CUdeviceptr body = r || !nnz ? 0 : r36lm_buffer(3, val_bytes + col_bytes);
    if (!r && nnz && !body) r = 9;
    if (!r) r = set(C, vp(off), vp(body + val_bytes), vp(body));
    if (!r) r = copy(r28libs2_sparse.h, 0, 0, al, A, B, bd, C, ty, alg, d);
    if (!r) {
      r36lm::SpGemmOut& o = *reinterpret_cast<r36lm::SpGemmOut*>(static_cast<intptr_t>(c.flat.args[0].v));
      o.nnz = nnz;
      o.offsets.resize(off_bytes);
      o.columns.resize(col_bytes);
      o.values.resize(val_bytes);
      if (api.cuCtxSynchronize() || api.cuMemcpyDtoH(o.offsets.data(), off, off_bytes) ||
          (nnz && (api.cuMemcpyDtoH(o.values.data(), body, val_bytes) || api.cuMemcpyDtoH(o.columns.data(), body + val_bytes, col_bytes))))
        r = 9;
    }
    if (d) destroy(d);
    for (void* m : {A, B, C})
      if (m) s.spmat_destroy(m);
    if (!r) ++r36lm_count["cusparseSpGEMM"];
    return r;
  }
  // A half-precision plan (cufftMakePlanMany64 knows single and double): cufftXtMakePlanMany with the element types.
  int r36lm_plan_half(int plan, int rank, long long* n, long long* ie, long long* oe, const Lib2Call& c, size_t* work) {
    using Fn = int (*)(int, int, long long*, long long*, long long, long long, int, long long*, long long, long long, int, long long, size_t*, int);
    const auto f = reinterpret_cast<Fn>(r36lm_fn(kL2Fft, "cufftXtMakePlanMany"));
    if (!f) return 11;
    const int type = static_cast<int>(c.i[1]), in = type == 0x2a ? 2 : 6, out = type == 0x2c ? 2 : 6;   // (CUFFT_R2C, CUFFT_C2R; CUDA_R_16F, CUDA_C_16F)
    return f(plan, rank, n, ie, c.i[4], c.i[5], in, oe, c.i[6], c.i[7], out, c.i[3], work, 6);
  }
  void r36lm_summary() const {
    r36sk_summary();   // (round 36 part W7, patch 0186)
    if (!r36lm::process().on) return;
    std::string s;
    for (const auto& [n, k] : r36lm_count) s += " " + n + "=" + std::to_string(k);
    std::fprintf(stderr, "host_gpu_libs2_more: dnn=%d flat=%d calls:%s\n", r36lm::process().dnn ? 1 : 0, r36lm::process().flat ? 1 : 0, s.empty() ? " none" : s.c_str());
  }
