  // ---- round 26 part D (patch 0061, docs/card-libs-r26.md): the card's cuBLAS and cuBLASLt for the library shims' calls ---------------------------------
  //
  // A shim fills a LibCall (vgpu/host_gpu_r26_libs.hpp) and asks lib_call. The operands are brought to the card's window of the simulator's addresses as
  // patch 0029 brings a product's (kept chunks are not copied again), the call runs in the real library on those addresses, and the written regions come back
  // to the simulator's memory (lib_deliver). Codes: 1 done; 0 the measured rule keeps it on the host (the shim times its host path: lib_done); 2 verify (the card
  // computed it, the shim computes it too and lib_done compares); -1 refused (the card cannot or must not take it; nothing was changed);
  // -2 (Runtime::lib_call, Device::lib_call) refused now and for the rest of the process: no card, the libraries off or not loaded, the mode ended.
  // 3: a new shape patch 0029 can do (lib_warm_fits): the shim's host path runs as before, its products going to 0029, while the shape warms (lib_warm_start).
  // The library calls block the caller until the card is done (cuCtxSynchronize), as patch 0029's product did: what part B (patch 0059, card-homed memory)
  // changes is lib_deliver, the one place where a result goes back to the simulator.
  using r26_status = int;
  struct LibFns {
    r26_status (*create)(void**) = nullptr;
    r26_status (*set_math)(void*, int) = nullptr;
    r26_status (*set_pointer)(void*, int) = nullptr;
    r26_status (*set_ws)(void*, void*, size_t) = nullptr;
    r26_status (*mem_free)(unsigned long long) = nullptr;   // (the driver's cuMemFree_v2: the warm's scratch; host_gpu's table has none)
    r26_status (*gemm)(void*, int, int, int, int, int, const void*, const void*, int, int, const void*, int, int, const void*, void*, int, int, int, int) = nullptr;
    r26_status (*gemm_strided)(void*, int, int, int, int, int, const void*, const void*, int, int, long long, const void*, int, int, long long, const void*, void*, int,
                               int, long long, int, int, int) = nullptr;
    r26_status (*gemm_batched)(void*, int, int, int, int, int, const void*, const void* const*, int, int, const void* const*, int, int, const void*, void* const*, int, int,
                               int, int, int) = nullptr;
    r26_status (*lt_create)(void**) = nullptr;
    r26_status (*desc_create)(void**, int, int) = nullptr;
    r26_status (*desc_set)(void*, int, const void*, size_t) = nullptr;
    r26_status (*desc_destroy)(void*) = nullptr;
    r26_status (*layout_create)(void**, int, uint64_t, uint64_t, int64_t) = nullptr;
    r26_status (*layout_set)(void*, int, const void*, size_t) = nullptr;
    r26_status (*layout_destroy)(void*) = nullptr;
    r26_status (*pref_create)(void**) = nullptr;
    r26_status (*pref_set)(void*, int, const void*, size_t) = nullptr;
    r26_status (*pref_destroy)(void*) = nullptr;
    r26_status (*heuristic)(void*, void*, void*, void*, void*, void*, void*, int, void*, int*) = nullptr;
    r26_status (*matmul)(void*, void*, const void*, const void*, void*, const void*, void*, const void*, const void*, void*, void*, void*, const void*, void*, size_t,
                         void*) = nullptr;   // (the stream as void*: a driver type of this file's anonymous namespace here made g++ 13 crash)
  } lf;
  // cublasLtMatmulHeuristicResult_t (cublasLt.h): the algorithm (8 x uint64), workspace size, state, waves, 4 reserved ints.
  struct LtHeuristic {
    uint64_t algo[8];
    size_t workspace;
    int state;
    float waves;
    int reserved[4];
  };
  LibSwitches libs = lib_switches([](const char* n) -> const char* { return std::getenv(n); });
  bool libs_tried = false, libs_ok = false;
  // (round 37 part H, patch 0216: the load is over and failed. `libs_tried && !libs_ok` said so too, but also while the start thread was still loading
  // them (patch 0130, without the lock), and a call that saw it then got -2, after which the shim asks no more in this process)
  std::atomic<bool> libs_refused{false};
  std::string libs_why, libs_dir;
  r36ls::BlasHandles lib_blas;   // (round 36, patch 0189: a handle with the program's workspace size, one with none; and the math mode last set on each)
  void* lib_lt = nullptr;
  void* libs_blas_file = nullptr;   // (round 36 part J5: libcublas, for the routines called by name)
  CUdeviceptr lib_ws = 0, lib_ptrs = 0;
  size_t lib_ws_bytes = 0, lib_ptrs_bytes = 0;
  RateBook lib_rates;
  // Shapes the card's library has run once: the first call of a shape carries the library's one-time work (its start, loading the kernel it picks), up to
  // 150 ms on an L4 against 0.1 ms later, and is not a sample of the measured rule (which would otherwise keep the shape on the host after one probe).
  std::set<uint64_t> lib_seen;
  // Shapes queued or warming (lib_warm_start); one warm at a time (lib_warm_mu).
  std::set<uint64_t> lib_warming;
  void* lib_warm_blas = nullptr;
  int lib_warm_math = -1;
  std::mutex lib_warm_mu;
  // (round 33 part F, patch 0125: VGPU_HOST_GPU_WARMLOCK, on unless "0": the warm's library calls are made with mu held, not beside the launching
  // thread's card work; vgpu/host_gpu_r33_warmlock.hpp)
  const bool r33wl_on = r33wl::on();
  uint64_t r33wl_locked = 0;   // (warm products enqueued with mu held; under lib_warm_mu)
  std::atomic<int> lib_warm_live{0};
  static constexpr uint64_t kLibWarmCap = 512ull << 20;   // scratch for one warm, at most
  static uint64_t lib_shape(const LibCall& c) {
    uint64_t h = 1469598103934665603ull;
    const auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
    mix(static_cast<uint64_t>(c.kind)); mix(static_cast<uint64_t>(c.path)); mix(static_cast<uint64_t>(c.rows));
    uint64_t w;
    std::memcpy(&w, &c.work, 8);
    mix(w);
    for (const LibGemm& g : c.gemms) {
      mix(static_cast<uint64_t>(g.ta * 2 + g.tb)); mix(static_cast<uint64_t>(g.m)); mix(static_cast<uint64_t>(g.n)); mix(static_cast<uint64_t>(g.k));
      mix(static_cast<uint64_t>(g.atype) << 32 | static_cast<uint32_t>(g.ctype)); mix(static_cast<uint64_t>(g.compute)); mix(static_cast<uint64_t>(g.batch));
      mix(g.pa.size());
    }
    if (c.kind == LibCall::kLt) {
      mix(static_cast<uint64_t>(c.lt.la.type) << 32 | static_cast<uint32_t>(c.lt.ld.type)); mix(c.lt.ld.rows); mix(c.lt.ld.cols); mix(c.lt.la.rows);
      for (const auto& [attr, bytes] : c.lt.attrs) {
        mix(static_cast<uint64_t>(attr));
        if (bytes.size() <= 4) {   // (settings; not the 8-byte pointers, which change from call to call)
          uint32_t v = 0;
          std::memcpy(&v, bytes.data(), bytes.size());
          mix(v);
        }
      }
    }
    return h;
  }
  struct LibKs {
    uint64_t card[2] = {0, 0}, cost[2] = {0, 0}, refused[2] = {0, 0}, verified[2] = {0, 0};   // [0] cuBLAS, [1] cuBLASLt
    uint64_t failed = 0, items = 0, small = 0, warm_calls = 0, warmed = 0, warm_failed = 0, start_host = 0, start_old = 0;
    double warm_s = 0;
    double pushed = 0, first = 0, pulled = 0, s = 0, kernel_s = 0, load_s = 0, host_s = 0;
  } lks;
  LibVerify lib_verify_total;
  uint64_t r31same_calls = 0;   // (round 31 part C, patch 0114: calls forced by VGPU_HOST_GPU_LIBS_SAME_TF32 alone)
  uint64_t r33tw_calls = 0, r33tw_start = 0, r33tw_shape = 0;
  // (round 33 part C, patch 0123: VGPU_HOST_GPU_LIBS_TF32_PREWARM, vgpu/host_gpu_r33_tf32prewarm.hpp; the members are below lib_warm_one)
  const bool r33pw_on = r33pw::on([](const char* n) -> const char* { return std::getenv(n); });
  bool r33pw_opened = false;
  std::string r33pw_file;                // ("" no route directory)
  std::set<std::string> r33pw_lines;     // the record's lines, and this run's new ones
  uint64_t r33pw_read = 0, r33pw_queued = 0, r33pw_written = 0, r33pw_dropped = 0;
  std::set<uint64_t> r33pw_met;   // the class's shapes this process called, each counted once: warmed before its first call (hit), warming then (inflight), neither (miss)
  uint64_t r33pw_hit = 0, r33pw_inflight = 0, r33pw_miss = 0;   // (round 33 part C, patch 0123: the class's calls under VGPU_HOST_GPU_LIBS_TF32_WARM, and those that went an old way)
  // The card's result of a verify call on this thread, until the shim's host path has written its own (lib_done).
  struct LibPending {
    bool on = false;
    std::vector<LibRegion> regs;
    std::vector<std::vector<uint8_t>> bytes;
  };
  static LibPending& lib_pending() {
    thread_local LibPending p;
    return p;
  }
  // The shims' calls go here instead of patch 0029's product kernel and patch 0034's sums while the libraries are on and not broken (they are offered first).
  bool libs_take_gemm() const { return libs.on && libs.gemm && !libs_refused && !t_r26_old_path; }
  bool libs_take_lt() const { return libs.on && libs.lt && !libs_refused; }

  // Loads the libraries into the driver's namespace and makes the handles (mu held, context current). Once.
  bool libs_load() {
    if (libs_tried) return libs_ok;
    libs_tried = true;
    const auto t0 = std::chrono::steady_clock::now();
    const auto done = [&](bool ok, const std::string& why) {
      libs_ok = ok;
      libs_refused = !ok;
      libs_why = why;
      lks.load_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (!ok && (logging() || !quiet())) std::fprintf(stderr, "host_gpu: the card's cuBLAS is not used (%s): products go as before\n", why.c_str());
      return ok;
    };
    if (g_r36h) {   // (round 36, patch 0170: VGPU_HOST_GPU_HELPER_LIBS, the libraries of patch 0158's helper)
      const char* wm = std::getenv("VGPU_HOST_GPU_LIBS_WS_MIB");
      lib_ws_bytes = static_cast<size_t>((wm && *wm ? std::max(1.0, std::strtod(wm, nullptr)) : 32.0) * 1048576.0);
      const char* no = r36hl_load(&libs_dir, lib_ws_bytes);
      if (!no) r36hl_note(libs_dir, lib_ws_bytes, va_base, kDeviceVaStride);
      return done(!no, no ? no : "");
    }
    {
      std::lock_guard<std::mutex> g(g_r26_ns_mu);
      if (!g_r26_driver || api.lib != g_r26_driver) return done(false, g_r26_ns_why.empty() ? "the driver is not in a namespace of its own" : g_r26_ns_why);
    }
    Lmid_t ns = 0;
    if (dlinfo(api.lib, RTLD_DI_LMID, &ns)) return done(false, "dlinfo failed");
    void* hlt = nullptr;
    void* hbl = nullptr;
    std::string tried;
    std::vector<std::string> dirs = lib_dirs(std::getenv("VGPU_HOST_GPU_LIBS_DIR"), std::getenv("CUDA_HOME"));
    if (r37fw::parts().wheels)   // (patch 0201: last, the cuBLAS wheel beside TensorFlow or JAX)
      if (const std::string w = r28libs2_torch_lib(); w.size() > 6 && !w.compare(w.size() - 6, 6, "/cudnn")) dirs.push_back(w.substr(0, w.size() - 5) + "cublas/lib");
    for (const std::string& dir : dirs) {
      for (const char* ver : {"13", "12"}) {
        const std::string lt = dir + "/libcublasLt.so." + ver, bl = dir + "/libcublas.so." + ver;
        if (access(lt.c_str(), R_OK) || access(bl.c_str(), R_OK)) continue;
        r37lr_first(ns, lt, dir, r28libs2_torch_lib());   // (round 37 part N, patch 0208)
        hlt = dlmopen(ns, lt.c_str(), RTLD_NOW | RTLD_LOCAL);
        hbl = hlt ? dlmopen(ns, bl.c_str(), RTLD_NOW | RTLD_LOCAL) : nullptr;
        if (hlt && hbl) {
          libs_dir = dir;
          break;
        }
        const char* e = dlerror();
        tried += " " + bl + ": " + (e ? e : "?");
        hlt = hbl = nullptr;
      }
      if (hbl) break;
    }
    if (!hbl) return done(false, "no libcublas.so.13/12 with its libcublasLt" + (tried.empty() ? std::string(" in the search list") : tried));
    bool all = true;
    const auto sym = [&](void* h, const char* n, auto& fn) {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(h, n));
      if (!fn) all = false;
    };
    sym(hbl, "cublasCreate_v2", lf.create); sym(hbl, "cublasSetMathMode", lf.set_math); sym(hbl, "cublasSetPointerMode_v2", lf.set_pointer);
    sym(hbl, "cublasSetWorkspace_v2", lf.set_ws); sym(hbl, "cublasGemmEx", lf.gemm); sym(hbl, "cublasGemmStridedBatchedEx", lf.gemm_strided);
    sym(hbl, "cublasGemmBatchedEx", lf.gemm_batched); sym(api.lib, "cuMemFree_v2", lf.mem_free);
    r29p4_syms(hbl);   // (round 29 part B, patch 0092: the triangular solves, VGPU_HOST_GPU_PREFILL4)
    sym(hlt, "cublasLtCreate", lf.lt_create); sym(hlt, "cublasLtMatmulDescCreate", lf.desc_create); sym(hlt, "cublasLtMatmulDescSetAttribute", lf.desc_set);
    sym(hlt, "cublasLtMatmulDescDestroy", lf.desc_destroy); sym(hlt, "cublasLtMatrixLayoutCreate", lf.layout_create);
    sym(hlt, "cublasLtMatrixLayoutSetAttribute", lf.layout_set); sym(hlt, "cublasLtMatrixLayoutDestroy", lf.layout_destroy);
    sym(hlt, "cublasLtMatmulPreferenceCreate", lf.pref_create); sym(hlt, "cublasLtMatmulPreferenceSetAttribute", lf.pref_set);
    sym(hlt, "cublasLtMatmulPreferenceDestroy", lf.pref_destroy); sym(hlt, "cublasLtMatmulAlgoGetHeuristic", lf.heuristic); sym(hlt, "cublasLtMatmul", lf.matmul);
    if (!all || !api.cuMemAlloc) return done(false, "a library or driver function is missing");
    libs_blas_file = hbl;
    api.cuCtxSetCurrent(ctx);
    void* blas = nullptr;
    if (lf.create(&blas) || !blas) return done(false, "cublasCreate failed");
    lib_blas.adopt(blas);
    if (lf.lt_create(&lib_lt) || !lib_lt) return done(false, "cublasLtCreate failed");
    {
      std::lock_guard<std::mutex> g(g_r26_ns_mu);
      if (!r26_ns_keys_ok()) return done(false, "the namespace took thread keys outside those set apart for it");
    }
    // One workspace for both (cuBLAS's own and the matmuls'); VGPU_HOST_GPU_LIBS_WS_MIB, 32 MiB by default.
    const char* wm = std::getenv("VGPU_HOST_GPU_LIBS_WS_MIB");
    lib_ws_bytes = static_cast<size_t>((wm && *wm ? std::max(1.0, std::strtod(wm, nullptr)) : 32.0) * 1048576.0);
    if (api.cuMemAlloc(&lib_ws, lib_ws_bytes)) return done(false, "no card memory for the workspace");
    if (logging()) std::fprintf(stderr, "host_gpu: the card's cuBLAS and cuBLASLt from %s\n", libs_dir.c_str());
    if (slot == 0) r36hl_note(libs_dir, lib_ws_bytes, va_base, kDeviceVaStride);   // (round 36, patch 0170)
    return done(true, "");
  }

  // The card's memory of an array of `bytes` for pointer lists (grows, never given back).
  bool lib_ptrs_ensure(size_t bytes) {
    if (bytes <= lib_ptrs_bytes) return true;
    const size_t want = std::max<size_t>(bytes, std::max<size_t>(lib_ptrs_bytes * 2, 1 << 16));
    CUdeviceptr p = 0;
    if (api.cuMemAlloc(&p, want)) return false;
    lib_ptrs = p;   // (the old one is not freed: the driver table has no cuMemFree, and it is small)
    lib_ptrs_bytes = want;
    return true;
  }

  // Where a result of the card's goes: into the simulator's memory, the runs of the region only. Part B (card-homed memory) replaces this with a mark that the
  // card holds these bytes. `span` holds the card's bytes of the region's whole span.
  void lib_deliver(MemoryManager& mem, const LibRegion& r, const uint8_t* span) {
    if (r.cols == 1 || r.ld_bytes == r.col_bytes) {
      mem.write(r.addr, span, r.span());
      return;
    }
    for (uint64_t c = 0; c < r.cols; ++c) mem.write(r.addr + c * r.ld_bytes, span + c * r.ld_bytes, r.col_bytes);
  }

  static int lib_scalar_kind(int compute) {   // 0 float, 1 half, 2 double, 3 int32 (cublasComputeType_t)
    switch (compute) {
      case 64: case 65: return 1;
      case 70: case 71: return 2;
      case 72: case 73: return 3;
      default: return 0;
    }
  }
  static void lib_scalar(int kind, double v, uint8_t* out) {
    switch (kind) {
      case 1: { const uint16_t h = lib_to_half(static_cast<float>(v)); std::memcpy(out, &h, 2); break; }
      case 2: std::memcpy(out, &v, 8); break;
      case 3: { const int32_t i = static_cast<int32_t>(v); std::memcpy(out, &i, 4); break; }
      default: { const float f = static_cast<float>(v); std::memcpy(out, &f, 4); break; }
    }
  }

  // (round 36, patch 0170) Whether the card has bytes the simulator does not (as Runtime::launch's card_holds_data).
  bool r36hl_card_holds() const {
    if (r26_map_due.load(std::memory_order_relaxed) || inflight) return true;
    for (const auto& [b, a] : res)
      if (a.r.count(Where::Card) > 0) return true;
    return false;
  }

  // Runs the call's library work on the card (context current, operands there). 0: done.
  int lib_run(const LibCall& c) {
    if (g_r36h) {   // (round 36, patch 0170: in the helper, or on this process's own driver after it. A driver's error is the next synchronize's too)
      int st = 0;
      return g_r36h->lib(c, !resident || !r36hl_card_holds(), &st) ? 999 : st;
    }
    if (c.kind == LibCall::kTrsm) return r29p4_run(c);   // (round 29 part B, patch 0092)
    if (c.kind == LibCall::kGemm) {
      void* blas = nullptr;   // (round 36, patch 0189)
      if (int r = lib_blas.get(lf, c.ws, c.math_mode, lib_ws, lib_ws_bytes, &blas)) return r;
      for (const LibGemm& g : c.gemms) {
        uint8_t al[8], be[8];
        const int sk = lib_scalar_kind(g.compute);
        lib_scalar(sk, g.alpha, al);
        lib_scalar(sk, g.beta, be);
        const auto vp = [](uint64_t a) { return reinterpret_cast<void*>(a); };
        int r;
        if (g.pointers()) {
          const size_t n = g.pa.size();
          if (!lib_ptrs_ensure(3 * n * 8)) return 2;
          std::vector<uint64_t> all;
          all.reserve(3 * n);
          all.insert(all.end(), g.pa.begin(), g.pa.end());
          all.insert(all.end(), g.pb.begin(), g.pb.end());
          all.insert(all.end(), g.pc.begin(), g.pc.end());
          if (api.cuMemcpyHtoD(lib_ptrs, all.data(), all.size() * 8)) return 2;
          r = lf.gemm_batched(blas, g.ta, g.tb, static_cast<int>(g.m), static_cast<int>(g.n), static_cast<int>(g.k), al, reinterpret_cast<const void* const*>(lib_ptrs), g.atype,
                              static_cast<int>(g.lda), reinterpret_cast<const void* const*>(lib_ptrs + n * 8), g.btype, static_cast<int>(g.ldb), be,
                              reinterpret_cast<void* const*>(lib_ptrs + 2 * n * 8), g.ctype, static_cast<int>(g.ldc), static_cast<int>(n), g.compute, g.algo);
        } else if (g.batch > 1) {
          r = lf.gemm_strided(blas, g.ta, g.tb, static_cast<int>(g.m), static_cast<int>(g.n), static_cast<int>(g.k), al, vp(g.a), g.atype, static_cast<int>(g.lda), g.sa, vp(g.b),
                              g.btype, static_cast<int>(g.ldb), g.sb, be, vp(g.c), g.ctype, static_cast<int>(g.ldc), g.sc, g.batch, g.compute, g.algo);
        } else {
          r = lf.gemm(blas, g.ta, g.tb, static_cast<int>(g.m), static_cast<int>(g.n), static_cast<int>(g.k), al, vp(g.a), g.atype, static_cast<int>(g.lda), vp(g.b), g.btype,
                      static_cast<int>(g.ldb), be, vp(g.c), g.ctype, static_cast<int>(g.ldc), g.compute, g.algo);
        }
        if (r) return r;
      }
      return 0;
    }
    // cuBLASLt: the program's descriptor and layouts made again in the card's library.
    const LibLt& t = c.lt;
    void *desc = nullptr, *pref = nullptr, *lay[4] = {nullptr, nullptr, nullptr, nullptr};
    struct Free {
      LibFns& f;
      void*& d;
      void*& p;
      void** l;
      ~Free() {
        if (d) f.desc_destroy(d);
        if (p) f.pref_destroy(p);
        for (int i = 0; i < 4; ++i)
          if (l[i]) f.layout_destroy(l[i]);
      }
    } free_all{lf, desc, pref, lay};
    if (int r = lf.desc_create(&desc, t.compute, t.scale)) return r;
    for (const auto& [attr, bytes] : t.attrs)
      if (int r = lf.desc_set(desc, attr, bytes.data(), bytes.size())) return r;
    const LibLtLayout* ls[4] = {&t.la, &t.lb, &t.lc, &t.ld};
    for (int i = 0; i < 4; ++i) {
      const LibLtLayout& L = *ls[i];
      if (int r = lf.layout_create(&lay[i], L.type, L.rows, L.cols, L.ld)) return r;
      // CUBLASLT_MATRIX_LAYOUT_ORDER 1, _BATCH_COUNT 5, _STRIDED_BATCH_OFFSET 6
      if (L.order) if (int r = lf.layout_set(lay[i], 1, &L.order, 4)) return r;
      if (L.batch != 1) {
        if (int r = lf.layout_set(lay[i], 5, &L.batch, 4)) return r;
        if (int r = lf.layout_set(lay[i], 6, &L.stride, 8)) return r;
      }
    }
    LtHeuristic h[1] = {};
    size_t ws = lib_ws_bytes;
    if (t.choice.how == 2) {   // (round 36, patch 0189: no algorithm given, the library picks one for the workspace it is given)
      ws = std::min(ws, static_cast<size_t>(t.choice.ws));
    } else {
      if (int r = lf.pref_create(&pref)) return r;
      if (int r = r36ls::set_prefs(t.choice, lib_ws_bytes, [&](int attr, const void* p, size_t n) { return lf.pref_set(pref, attr, p, n); })) return r;   // (the program's preference)
      int got = 0;
      if (int r = lf.heuristic(lib_lt, desc, lay[0], lay[1], lay[2], lay[3], pref, 1, h, &got)) return r;
      if (got < 1) return 15;   // (CUBLAS_STATUS_NOT_SUPPORTED)
    }
    const void* al = t.device_scalars ? reinterpret_cast<const void*>(t.alpha_dev) : static_cast<const void*>(t.alpha);
    const void* be = t.device_scalars ? reinterpret_cast<const void*>(t.beta_dev) : static_cast<const void*>(t.beta);
    return lf.matmul(lib_lt, desc, al, reinterpret_cast<const void*>(t.a), lay[0], reinterpret_cast<const void*>(t.b), lay[1], be, reinterpret_cast<const void*>(t.c), lay[2],
                     reinterpret_cast<void*>(t.d), lay[3], t.choice.how == 2 ? nullptr : h[0].algo, ws ? reinterpret_cast<void*>(lib_ws) : nullptr, ws, nullptr);
  }

  // Warms run one at a time on one thread of their own (lib_warm_loop), in the order their shapes came; lib_warm_start queues one. At exit the warms stop
  // (lib_warm_halt, an atexit handler of its own registered before each warm): exit runs the handler before the libraries' own finalizers, and a
  // warm still calling cuBLAS while libcublasLt's destructors run aborted the process ("free(): invalid pointer", round 28 part M, docs/bigcard-r28.md;
  // until then there was a thread per shape, all blocked on lib_warm_mu, and the summary waited 2 s for them).
  struct LibWarmJob {
    std::vector<LibGemm> gemms;
    int math = 0;
    uint64_t shape = 0;
    bool r33pw = false;   // (round 33 part C, patch 0123: a shape from the VGPU_HOST_GPU_LIBS_TF32_PREWARM record: the library is loaded first, or the job dropped)
  };
  std::vector<LibWarmJob> lib_warm_q;   // (under lib_warm_qmu; oldest first)
  bool lib_warm_worker = false;        // (under lib_warm_qmu)
  std::mutex lib_warm_qmu;
  std::condition_variable lib_warm_cv;
  std::atomic<bool> lib_warm_stop{false};
  std::atomic<bool> lib_warm_halted{false};
  static std::vector<Impl*>& lib_warm_impls() {   // (every device's runtime with a warm worker; under lib_warm_impls_mu)
    static std::vector<Impl*>* v = new std::vector<Impl*>;   // (never destroyed: exit's handlers may still read it)
    return *v;
  }
  static std::mutex& lib_warm_impls_mu() {
    static std::mutex* m = new std::mutex;
    return *m;
  }
  static void lib_warm_at_exit() {
    std::vector<Impl*> v;
    {
      std::lock_guard<std::mutex> g(lib_warm_impls_mu());
      v = lib_warm_impls();
    }
    for (Impl* im : v) im->lib_warm_halt();
  }
  // No new warm, the queued ones dropped, and the one running waited for: it holds lib_warm_mu while it calls the library, and this takes lib_warm_mu
  // (no time limit: one warm is one product and a kernel load) and keeps it for the rest of the process, so no warm calls the library again.
  // (quick_exit and _exit run no atexit handler and no library finalizer: nothing to do there. exit from another thread than main runs this on that thread.)
  void lib_warm_halt() {
    if (lib_warm_halted.exchange(true)) return;   // (registered once a warm: the first call does it)
    lib_warm_stop.store(true);
    {
      std::lock_guard<std::mutex> q(lib_warm_qmu);
      r36ar_take_queue();   // (round 36 part Q, patch 0152)
      lib_warm_live -= static_cast<int>(lib_warm_q.size());
      lib_warm_q.clear();
    }
    lib_warm_cv.notify_all();
    const auto t0 = std::chrono::steady_clock::now();
    lib_warm_mu.lock();
    const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (waited > 1.0)   // (exit waits for at most one warm: 9.8 s seen on the RTX PRO 6000 with a cold driver cache)
      std::fprintf(stderr, "host_gpu_libs_exit: the process waited %.2f s at exit for the card library's warm in flight\n", waited);
  }
  void lib_warm_loop() {
    for (;;) {
      LibWarmJob j;
      {
        std::unique_lock<std::mutex> q(lib_warm_qmu);
        lib_warm_cv.wait(q, [&] { return lib_warm_stop.load() || !lib_warm_q.empty(); });
        if (lib_warm_stop.load()) return;
        j = std::move(lib_warm_q.front());
        lib_warm_q.erase(lib_warm_q.begin());
      }
      if (j.r33pw && !r33pw_libs_ready(j.shape)) continue;   // (round 33 part C, patch 0123)
      if (r34cs_before(j)) continue;   // (round 34 part S, patch 0139: VGPU_HOST_GPU_COLDSTART, the shapes finalized by a helper process first; no lock held)
      lib_warm_one(j.gemms, j.math, j.shape);
    }
  }

  // Queues the shape of `c` to run once on scratch memory of the card (lib_warm_loop), then marks the shape seen (later calls go to the library warm).
  void lib_warm_start(const LibCall& c, uint64_t shape) {
    if (lib_warm_stop.load()) return;   // (the process is ending: the call goes the old way, and the shape stays unwarmed)
    lib_warming.insert(shape);
    ++lib_warm_live;
    std::lock_guard<std::mutex> q(lib_warm_qmu);
    lib_warm_q.push_back(LibWarmJob{c.gemms, c.math_mode, shape});
    if (!lib_warm_worker) {
      lib_warm_worker = true;
      {
        std::lock_guard<std::mutex> g(lib_warm_impls_mu());
        lib_warm_impls().push_back(this);
      }
      std::thread([this] { lib_warm_loop(); }).detach();
    }
    lib_warm_cv.notify_one();
  }

  // One warm (on lib_warm_loop's thread; or, round 34 part D (patch 0130), r34_held: on the driver's start thread before the start is done, when no card
  // work of the program can run: without mu, and the result kept for await_start (r34sw_merge) rather than written under mu).
  void lib_warm_one(const std::vector<LibGemm>& gemms, int math, uint64_t shape, bool r34_held = false) {
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = true;
    {
      std::lock_guard<std::mutex> wg(lib_warm_mu);
      if (lib_warm_stop.load()) {   // (the process is ending, lib_warm_halt: no library call from here on)
        --lib_warm_live;
        return;
      }
      // (registered again before each warm, so that it comes after whatever the library registered at exit in its earlier calls, its lazily built
      // statics included, and exit runs it before them; the runtime's summary handler is older and runs after it)
      std::atexit(&Impl::lib_warm_at_exit);
      r26_thread_enter();
      // Round 33 part F (patch 0125, docs/allids-r33.md): the warm's library calls (the handle, its math mode, the scratch's fill and the product) are
      // made with mu held, so that they never run while the launching thread calls the card (its library calls, patch 0029's products, launches,
      // copies). Made beside them, a plain cublasGemmEx warm gave mini-Ergo B other token ids (4.5e-2 of the largest logit, simulated a10g on the
      // RTX PRO 6000) under the defaults' router and under ALL. The wait for the card (cuCtxSynchronize) and the scratch's free are made with mu
      // released, as before. VGPU_HOST_GPU_WARMLOCK=0: the warm as before (no mu).
      api.cuCtxSetCurrent(ctx);
      const bool r34_lock = r33wl_on && !r34_held;   // (round 34 part D, patch 0130)
      r33wl::warm_product(r34_lock, mu, [&] {
        const auto r35_t0 = std::chrono::steady_clock::now();   // (round 35 part A, patch 0145)
        if (!lib_warm_blas && (lf.create(&lib_warm_blas) || !lib_warm_blas)) ok = false;
        if (ok && math != lib_warm_math) {
          ok = lf.set_math(lib_warm_blas, math) == 0;
          lib_warm_math = ok ? math : -1;
        }
        r35cr_warm(std::chrono::duration<double>(std::chrono::steady_clock::now() - r35_t0).count(), r34_held);
        return 0;
      }, [](int) {});
      for (const LibGemm& g0 : gemms) {
        if (!ok) break;
        LibGemm g = g0;
        const uint64_t need = lib_gemm_scratch(g) + 3 * 8 * g.pa.size();
        CUdeviceptr s = 0;
        if (api.cuMemAlloc(&s, need)) {
          ok = false;
          break;
        }
        r33wl::warm_product(r34_lock, mu, [&] {   // (round 33 part F, patch 0125: the fill and the product enqueued with mu held)
        const auto r35_t0 = std::chrono::steady_clock::now();   // (round 35 part A, patch 0145: the enqueue's time, the lock's wait left out)
        api.cuMemsetD8(s, 0, need);
        const uint64_t a = s, b = a + lib_matrix_bytes(g.lda, g.ta ? g.m : g.k, g.atype) +
                                     (g.batch > 1 && !g.pointers() ? static_cast<uint64_t>(g.batch - 1) * lib_elem_bytes(g.atype) * g.sa : 0);
        const uint64_t cc = b + lib_matrix_bytes(g.ldb, g.tb ? g.k : g.n, g.btype) +
                            (g.batch > 1 && !g.pointers() ? static_cast<uint64_t>(g.batch - 1) * lib_elem_bytes(g.btype) * g.sb : 0);
        uint8_t al[8], be[8];
        const int sk = lib_scalar_kind(g.compute);
        lib_scalar(sk, 1.0, al);
        lib_scalar(sk, 0.0, be);
        const auto vp = [](uint64_t x) { return reinterpret_cast<void*>(x); };
        int r;
        if (g.pointers()) {
          const size_t n = g.pa.size();
          const uint64_t arr = s + lib_gemm_scratch(g);
          std::vector<uint64_t> all(3 * n);
          for (size_t i = 0; i < n; ++i) all[i] = a, all[n + i] = b, all[2 * n + i] = cc;
          r = api.cuMemcpyHtoD(arr, all.data(), all.size() * 8);
          if (!r)
            r = lf.gemm_batched(lib_warm_blas, g.ta, g.tb, static_cast<int>(g.m), static_cast<int>(g.n), static_cast<int>(g.k), al, reinterpret_cast<const void* const*>(arr), g.atype,
                                static_cast<int>(g.lda), reinterpret_cast<const void* const*>(arr + n * 8), g.btype, static_cast<int>(g.ldb), be,
                                reinterpret_cast<void* const*>(arr + 2 * n * 8), g.ctype, static_cast<int>(g.ldc), static_cast<int>(n), g.compute, g.algo);
        } else if (g.batch > 1) {
          r = lf.gemm_strided(lib_warm_blas, g.ta, g.tb, static_cast<int>(g.m), static_cast<int>(g.n), static_cast<int>(g.k), al, vp(a), g.atype, static_cast<int>(g.lda), g.sa, vp(b),
                              g.btype, static_cast<int>(g.ldb), g.sb, be, vp(cc), g.ctype, static_cast<int>(g.ldc), g.sc, g.batch, g.compute, g.algo);
        } else {
          r = lf.gemm(lib_warm_blas, g.ta, g.tb, static_cast<int>(g.m), static_cast<int>(g.n), static_cast<int>(g.k), al, vp(a), g.atype, static_cast<int>(g.lda), vp(b), g.btype,
                      static_cast<int>(g.ldb), be, vp(cc), g.ctype, static_cast<int>(g.ldc), g.compute, g.algo);
        }
        r33wl_locked += r34_lock;
        r35cr_warm(std::chrono::duration<double>(std::chrono::steady_clock::now() - r35_t0).count(), r34_held);   // (a driver finalization, patch 0145)
        return r;
        }, [&](int r) {   // (the card waited for, and the scratch freed, with mu released)
        if (r || api.cuCtxSynchronize()) ok = false;
        lf.mem_free(s);
        });
      }
    }
    if (ok) r36ar_warmed(gemms, math);   // (round 36 part Q, patch 0152: a run COLDSTART left to itself marks what it finalized)
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (r34_held) {   // (round 34 part D, patch 0130: read by await_start after the start is done)
      r34sw_held.push_back(R34Held{shape, ok, sec});
      --lib_warm_live;
      return;
    }
    {
      std::lock_guard<GateLock> g(mu);
      lib_warming.erase(shape);
      lib_seen.insert(shape);   // (warmed or not: the next call of the shape goes to the library, which loads the kernel then if this did not)
      ++(ok ? lks.warmed : lks.warm_failed);
      lks.warm_s += sec;
    }
    --lib_warm_live;
  }

  // ---- round 33 part C, patch 0123: VGPU_HOST_GPU_LIBS_TF32_PREWARM (vgpu/host_gpu_r33_tf32prewarm.hpp) ----
  // The record's path and lines, once (mu held).
  size_t r33pw_bad = 0;   // (round 38 part Z, patch 0235: lines the reader refused)
  void r33pw_open() {
    if (r33pw_opened) return;
    r33pw_opened = true;
    std::string cmd;
    if (FILE* f = std::fopen("/proc/self/cmdline", "rb")) {
      char buf[4096];
      size_t n;
      while ((n = std::fread(buf, 1, sizeof buf, f)) > 0 && cmd.size() < (1u << 16)) cmd.append(buf, n);
      std::fclose(f);
    }
    r33pw_file = r33pw::path(r27::table_dir(std::getenv("VGPU_HOST_GPU_ROUTE_DIR"), std::getenv("XDG_CACHE_HOME"), std::getenv("HOME")), r38rk::side_key(cmd, r27::program_key(cmd, {})));
    if (r33pw_file.empty()) return;
    if (FILE* f = std::fopen(r33pw_file.c_str(), "rb")) {
      char buf[1024];
      while (std::fgets(buf, sizeof buf, f) && r33pw_lines.size() < r33pw::kMaxShapes) {
        std::string s(buf);
        if (!r38fr::whole_line(&s)) {   // (round 38 part Z, patch 0235)
          ++r33pw_bad;
          continue;
        }
        r33pw::Shape sh;
        if (!r33pw::parse(s, &sh)) ++r33pw_bad;
        else if (r33pw_lines.insert(s).second) ++r33pw_read;
      }
      std::fclose(f);
    }
  }
  // The driver has started (await_start, mu held): every recorded shape not seen nor warming yet is queued on the warm thread.
  void r33pw_begin() {
    if (!r33pw_on || g_r36h || !libs.on || !libs.gemm || dead || libs_refused) return;
    r33pw_open();
    for (const std::string& s : r33pw_lines) {
      r33pw::Shape sh;
      if (!r33pw::parse(s, &sh) || lib_warming.count(sh.shape) || lib_seen.count(sh.shape)) continue;
      if (lib_warm_stop.load()) break;
      lib_warming.insert(sh.shape);
      ++lib_warm_live;
      ++r33pw_queued;
      std::lock_guard<std::mutex> q(lib_warm_qmu);
      lib_warm_q.push_back(LibWarmJob{{sh.g}, sh.math, sh.shape, true});
      if (!lib_warm_worker) {
        lib_warm_worker = true;
        {
          std::lock_guard<std::mutex> g(lib_warm_impls_mu());
          lib_warm_impls().push_back(this);
        }
        std::thread([this] { lib_warm_loop(); }).detach();
      }
      lib_warm_cv.notify_one();
    }
  }
  // On the warm thread, before a recorded shape's warm: the library loaded here when nobody has yet. False: the job is dropped (the shape stays unwarmed,
  // and a call of it later is as without the switch).
  bool r33pw_libs_ready(uint64_t shape) {
    std::lock_guard<GateLock> g(mu);
    if (!libs_tried && !dead && start_ready) {
      r26_thread_enter();
      api.cuCtxSetCurrent(ctx);
      libs_load();
    }
    if (libs_ok && !dead && !lib_warm_stop.load()) return true;
    lib_warming.erase(shape);
    ++r33pw_dropped;
    --lib_warm_live;
    return false;
  }
  // A class call (lib_call, mu held): its shape into the record, written again whole (a temporary file renamed over it) when it is new.
  void r33pw_note(const LibCall& c) {
    if (!r33pw_on || !r33pw::recordable(c)) return;
    r33pw_open();
    if (r33pw_file.empty() || r33pw_lines.size() >= r33pw::kMaxShapes) return;
    const std::string line = r33pw::format(r33pw::Shape{c.math_mode, lib_shape(c), c.gemms[0]});
    if (!r33pw_lines.insert(line).second) return;
    if (r38fr::append_on() && r33pw_bad <= r38fr::kMaxBad && (r38fr::append_line(r33pw_file, line) || (errno == ENOENT && r27::make_dirs(r33pw_file.substr(0, r33pw_file.rfind('/'))) && r38fr::append_line(r33pw_file, line)))) {   // (round 38 part Z, patch 0235)
      ++r33pw_written;
      return;
    }
    const std::string dir = r33pw_file.substr(0, r33pw_file.rfind('/'));
    if (!r27::make_dirs(dir)) return;
    const std::string tmp = r33pw_file + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return;
    bool ok = true;
    for (const std::string& s : r33pw_lines) ok = ok && std::fprintf(f, "%s\n", s.c_str()) > 0;
    if (std::fclose(f) != 0 || !ok || std::rename(tmp.c_str(), r33pw_file.c_str()) != 0) {
      ::unlink(tmp.c_str());
      return;
    }
    ++r33pw_written;
    r33pw_bad = 0;   // (round 38 part Z, patch 0235: the file is clean now)
  }

  // ---- round 34 part D, patch 0130: VGPU_HOST_GPU_SAFEWARM (vgpu/host_gpu_r34_safewarm.hpp) ----
  const int r34sw_mode = r34sw::mode([](const char* n) -> const char* { return std::getenv(n); });
  bool r34sw_opened = false;
  size_t r34sw_bad = 0;   // (round 38 part Z, patch 0235: lines the reader refused)
  std::string r34sw_file;               // ("" no route directory)
  std::set<std::string> r34sw_lines;    // the record's lines, and this run's new ones
  std::vector<std::string> r34sw_order; // the record's lines in file order (warmed in that order: the order the shapes were first met)
  uint64_t r34sw_tf32 = 0;   // (hold: shapes read from patch 0123's .tf32 record)
  uint64_t r34sw_read = 0, r34sw_warmed = 0, r34sw_failed = 0, r34sw_late = 0, r34sw_queued = 0, r34sw_written = 0, r34sw_new = 0;
  double r34sw_held_s = 0;   // hold: the start thread's time in the warms (before the start was reported done)
  struct R34Held {
    uint64_t shape;
    bool ok;
    double s;
  };
  std::vector<R34Held> r34sw_held;   // (hold: written by the start thread before the start is done, read by await_start after)
  bool r34sw_merged = false;
  // The record's path and lines, once. (hold: on the start thread, before anyone else reads them; otherwise mu held.)
  void r34sw_open() {
    if (r34sw_opened) return;
    r34sw_opened = true;
    std::string cmd;
    if (FILE* f = std::fopen("/proc/self/cmdline", "rb")) {
      char buf[4096];
      size_t n;
      while ((n = std::fread(buf, 1, sizeof buf, f)) > 0 && cmd.size() < (1u << 16)) cmd.append(buf, n);
      std::fclose(f);
    }
    r34sw_file = r34sw::path(r27::table_dir(std::getenv("VGPU_HOST_GPU_ROUTE_DIR"), std::getenv("XDG_CACHE_HOME"), std::getenv("HOME")), r38rk::side_key(cmd, r27::program_key(cmd, {})));
    if (r34sw_file.empty()) return;
    if (FILE* f = std::fopen(r34sw_file.c_str(), "rb")) {
      char buf[1024];
      while (std::fgets(buf, sizeof buf, f) && r34sw_lines.size() < r34sw::kMaxShapes) {
        std::string s(buf);
        if (!r38fr::whole_line(&s)) {   // (round 38 part Z, patch 0235)
          ++r34sw_bad;
          continue;
        }
        r34sw::Shape sh;
        if (!r34sw::parse(s, &sh)) {
          ++r34sw_bad;
        } else if (r34sw_lines.insert(s).second) {
          r34sw_order.push_back(s);
          ++r34sw_read;
        }
      }
      std::fclose(f);
    }
  }
  // From the driver's start thread (context current, address window made). before_done: hold's warms, before the start is reported done; after: queue's.
  void r34sw_at_start(bool before_done) {
    if (!r34sw_mode || g_r36h || !libs.on || !libs.gemm || before_done != (r34sw_mode == r34sw::kHold)) return;
    if (before_done) {
      // Nothing else reaches the card or these members yet: every card path of this runtime starts with await_start (launch, card_gemm, the held
      // product, lib_call, libs2) or is gated on start_ready (graphs, passthru, LOAD, prefill, thin, multi2), which await_start sets only after the start
      // is done; COLD's compiles are asked from the launch path after await_start; pulls, memtrack's reads and settle() only act on data or work the card
      // holds, and nothing reaches the card before await_start. So these warms take no lock (taking mu here would deadlock: await_start's caller holds
      // mu while it waits for the start).
      r34sw_open();
      // (with VGPU_HOST_GPU_LIBS_TF32_PREWARM, patch 0123's .tf32 record too: read here from its file, not through r33pw_open, whose members the
      // launching thread may be using; await_start's r33pw_begin then finds these shapes seen)
      std::vector<r34sw::Shape> jobs;
      for (const std::string& s : r34sw_order) {
        r34sw::Shape sh;
        if (r34sw::parse(s, &sh)) jobs.push_back(sh);
      }
      if (r33pw_on) {
        std::string cmd;
        if (FILE* f = std::fopen("/proc/self/cmdline", "rb")) {
          char buf[4096];
          size_t n;
          while ((n = std::fread(buf, 1, sizeof buf, f)) > 0 && cmd.size() < (1u << 16)) cmd.append(buf, n);
          std::fclose(f);
        }
        const std::string tf = r33pw::path(r27::table_dir(std::getenv("VGPU_HOST_GPU_ROUTE_DIR"), std::getenv("XDG_CACHE_HOME"), std::getenv("HOME")), r38rk::side_key(cmd, r27::program_key(cmd, {})));
        if (FILE* f = tf.empty() ? nullptr : std::fopen(tf.c_str(), "rb")) {
          char buf[1024];
          size_t n = 0;
          while (std::fgets(buf, sizeof buf, f) && n++ < r33pw::kMaxShapes) {
            std::string s(buf);
            if (!r38fr::whole_line(&s)) continue;   // (round 38 part Z, patch 0235)
            r33pw::Shape p;
            if (r33pw::parse(s, &p)) {
              jobs.push_back(r34sw::Shape{p.math, p.shape, p.g});
              ++r34sw_tf32;
            }
          }
          std::fclose(f);
        }
      }
      if (jobs.empty() || libs_tried) return;
      if (!libs_load()) return;
      {
        std::lock_guard<std::mutex> g(lib_warm_impls_mu());   // (so that exit's handler stops these warms as it stops the warm thread's)
        lib_warm_impls().push_back(this);
      }
      const auto t0 = std::chrono::steady_clock::now();
      std::set<uint64_t> done;
      for (const r34sw::Shape& sh : jobs) {
        if (lib_warm_stop.load() || !done.insert(sh.shape).second) continue;
        // (another simulated device's runtime may share this card's context and already run card work, past its own await_start: no warm without
        // the lock then; the shapes are warmed as before when the program meets them)
        if (g_runtimes.load(std::memory_order_relaxed) > 1) {
          ++r34sw_late;
          continue;
        }
        if (!r34sw::in_budget(std::chrono::duration<double>(std::chrono::steady_clock::now() - start_began).count())) {
          ++r34sw_late;
          continue;
        }
        if (r35cr_sw_skip(sh.g, sh.math)) continue;   // (round 35 part A, patch 0145: with COLDSTART, a shape no helper finalized yet is the warm thread's)
        ++lib_warm_live;
        lib_warm_one({sh.g}, sh.math, sh.shape, true);
      }
      r34sw_held_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      return;
    }
    std::lock_guard<GateLock> g(mu);
    if (dead || lib_warm_stop.load()) return;
    r34sw_open();
    if (r34sw_order.empty()) return;
    r26_thread_enter();
    api.cuCtxSetCurrent(ctx);
    if (!libs_load()) return;
    for (const std::string& s : r34sw_order) {
      r34sw::Shape sh;
      if (!r34sw::parse(s, &sh) || lib_warming.count(sh.shape) || lib_seen.count(sh.shape)) continue;
      lib_warming.insert(sh.shape);
      ++lib_warm_live;
      ++r34sw_queued;
      std::lock_guard<std::mutex> q(lib_warm_qmu);
      lib_warm_q.push_back(LibWarmJob{{sh.g}, sh.math, sh.shape, false});
      if (!lib_warm_worker) {
        lib_warm_worker = true;
        {
          std::lock_guard<std::mutex> gi(lib_warm_impls_mu());
          lib_warm_impls().push_back(this);
        }
        std::thread([this] { lib_warm_loop(); }).detach();
      }
      lib_warm_cv.notify_one();
    }
  }
  // await_start, mu held, the start done: hold's warmed shapes are seen (their calls find the kernel loaded and start no warm), as lib_warm_one marks them.
  void r34sw_merge() {
    if (r34sw_merged) return;
    r34sw_merged = true;
    for (const R34Held& h : r34sw_held) {
      lib_seen.insert(h.shape);
      ++(h.ok ? lks.warmed : lks.warm_failed);
      ++(h.ok ? r34sw_warmed : r34sw_failed);
      lks.warm_s += h.s;
    }
  }
  // A shape patch 0061 queues for a warm (lib_call, mu held): into the record when it is new.
  void r34sw_note(const LibCall& c, uint64_t shape) {
    if (!r34sw_mode || !r34sw::recordable(c)) return;
    r34sw_open();
    if (r34sw_file.empty() || r34sw_lines.size() >= r34sw::kMaxShapes) return;
    const std::string line = r34sw::format(r34sw::Shape{c.math_mode, shape, c.gemms[0]});
    if (!r34sw_lines.insert(line).second) return;
    r34sw_order.push_back(line);
    ++r34sw_new;
    if (r38fr::append_on() && r34sw_bad <= r38fr::kMaxBad && (r38fr::append_line(r34sw_file, line) || (errno == ENOENT && r27::make_dirs(r34sw_file.substr(0, r34sw_file.rfind('/'))) && r38fr::append_line(r34sw_file, line)))) {   // (round 38 part Z, patch 0235)
      ++r34sw_written;
      return;
    }
    if (r38wb_on && !r38fr::append_on()) {   // (round 38 part Y, patch 0234, without 0235's WARMAPPEND: only the new line, not the whole file again for each shape, 0.1 s for mini-B's 315; a line written twice is dropped when read)
      if (r34sw_written == 0 && !r27::make_dirs(r34sw_file.substr(0, r34sw_file.rfind('/')))) return;
      FILE* a = std::fopen(r34sw_file.c_str(), "ab");
      if (!a) return;
      const bool put = std::fprintf(a, "%s\n", line.c_str()) > 0;
      if (std::fclose(a) == 0 && put) ++r34sw_written;
      return;
    }
    const std::string dir = r34sw_file.substr(0, r34sw_file.rfind('/'));
    if (!r27::make_dirs(dir)) return;
    const std::string tmp = r34sw_file + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return;
    bool ok = true;
    for (const std::string& s : r34sw_order) ok = ok && std::fprintf(f, "%s\n", s.c_str()) > 0;
    if (std::fclose(f) != 0 || !ok || std::rename(tmp.c_str(), r34sw_file.c_str()) != 0) {
      ::unlink(tmp.c_str());
      return;
    }
    ++r34sw_written;
    r34sw_bad = 0;   // (round 38 part Z, patch 0235: the file is clean now)
  }

#include "host_gpu_r38_warmbits_members.inc"   // (round 38 part Y, patch 0234)
  int lib_call(MemoryManager& mem, const LibCall& c) {
    InternalScope internal;
    R30LibqCall r30q(*this, mem, r30libq_queues, c.kind, libs.verify);   // (round 30 part F, patch 0105: whether this call is queued behind the launches, VGPU_HOST_GPU_LIBQ)
    const int kind = c.kind == LibCall::kLt ? 1 : 0;
    const auto refuse = [&](const char* why) {
      ++lks.refused[kind];
      if (logging()) std::fprintf(stderr, "host_gpu: %s call (%.3g multiply-adds) stays on the host: %s\n", kind ? "cuBLASLt" : "cuBLAS", c.work, why);
      return -1;
    };
    if (dead || verify || !resident || mode != Mode::Turbo) return refuse("the mode is off");
    if (!keeping()) return refuse("no write watch on this machine");
    if (start_failed) return refuse("the driver did not start");
    if (c.regions.empty() || lib_regions_clash(c.regions)) return refuse("a result overlaps an operand");
    if (const char* blocker = mem.card_blocker(vmm)) return refuse(blocker);
    const LayoutCache& lay = synced_layout(mem, vmm);
    if (r37ls_by_operands(mem)) {   // (as card_gemm: what the card alone holds comes back first; round 37 part H, patch 0202)
      r28settle_enter(mem, c.regions, libs.verify, kind ? "cuBLASLt" : "cuBLAS");   // (round 28 part W, patch 0079: `settle(); reset_for_simulator();` unless VGPU_HOST_GPU_SETTLE2=1)
      r37ls_share();
    }
    struct Span {
      Res* a;
      Keep* k;
      uint64_t first, last;
      const LibRegion* r;
    };
    std::vector<Span> spans;
    spans.reserve(c.regions.size());
    for (const LibRegion& r : c.regions) {
      Res* a = r.span() ? entry_of(r.addr, r.span()) : nullptr;
      if (!a) return refuse("an operand is not inside one device allocation");
      spans.push_back({a, &keep_of(*a), (r.addr - a->base) / kChunkSize, (r.addr + r.span() - 1 - a->base) / kChunkSize, &r});
    }
    uint64_t push_first = 0, push_again = 0, pull = 0;
    for (Span& s : spans) {
      if (s.r->write) pull += s.r->span();
      if (!s.r->read) continue;
      settle_span(*s.a, *s.k, s.first, s.last);
      for (uint64_t ch = s.first; ch <= s.last; ++ch) {
        if (r28settle_held(*s.a, *s.k, ch)) continue;   // (round 28 part W: `state == Keep::kKept` unless the call is settled by its operands)
        (s.k->state[ch] == Keep::kNever ? push_first : push_again) += chunk_len(*s.a, ch);
      }
    }
    // (round 28 part V, VGPU_HOST_GPU_ROUTE2: a cell's route is fixed after a fixed number of calls, and comes from the route table in later runs; -1: the rule)
    // (round 28 part X, VGPU_HOST_GPU_TORCHK: when it skips the rule the card takes the call, and ROUTE2 neither fixes nor notes it: as libs.force)
    const bool r31forced = lib_forced(libs, c);   // (round 31 part C, patch 0114: libs.force, or a reduced-precision f32 product under VGPU_HOST_GPU_LIBS_SAME_TF32)
    const bool r33tw_class = !r31forced && libs.tf32_warm && r31st::call_reduced(c);   // (round 33 part C, patch 0123: VGPU_HOST_GPU_LIBS_TF32_WARM)
    if (r33pw_on && r31st::call_reduced(c)) {   // (round 33 part C, patch 0123: VGPU_HOST_GPU_LIBS_TF32_PREWARM's counts)
      const uint64_t sh = lib_shape(c);
      if (r33pw_met.insert(sh).second) ++(lib_seen.count(sh) ? r33pw_hit : lib_warming.count(sh) ? r33pw_inflight : r33pw_miss);
    }
    const bool r28_norule = r31forced || r33tw_class || libs.verify || c.kind == LibCall::kTrsm || r28torchk_no_rule(mem) || r38wb_near(push_first + push_again);   // (kTrsm: round 29 part B, patch 0092; round 33 part C: the class skips the rule)
    const int r28_fix = r28_norule ? -1 : r28route2_lib_pick(c);
    const int r38_big = r28_norule ? 1 : r38br_admit(spans, lib_rates, static_cast<RatePath>(c.path), c.rows, c.work);   // (round 38 part A, patch 0217)
    const bool r28_host = r38_big == 0 || (r38_big != 2 && r28_fix == 0) || (r28_fix < 0 && !r28_norule && r38_big != 2 &&
                                           lib_choose(lib_rates, static_cast<RatePath>(c.path), c.rows, c.work, push_again, push_first, lib_has_fp8(c) ? libs.host_ceiling_fp8 : libs.host_ceiling) != RatePick::Card &&
                                           r28ergocard_rule_keeps(r28ergocard_ks.libs_rule_skipped));   // (round 28 part AD: not under VGPU_HOST_GPU_ERGOCARD with ALL)
    if (r28_fix < 0 && !r28_norule && (start_ready || start_failed)) r28route2_lib_note(c, r28_host);   // (a call while the driver starts is not the rule's: it counts for nothing)
    if (r28_host) {
      ++lks.cost[kind];
      if (logging())
        std::fprintf(stderr, "host_gpu: %s call (%.3g multiply-adds) stays on the host by the measured rule: %.2f MiB to push again, %.2f MiB for the first time\n",
                     kind ? "cuBLASLt" : "cuBLAS", c.work, push_again / 1048576.0, push_first / 1048576.0);
      return 0;
    }
    const bool lib_slow_on_host = lib_waits_for_start(c, libs.host_ceiling, libs.host_ceiling_fp8);
    // (round 28 part V: with a record of VGPU_HOST_GPU_ROUTE2 the calls that go around the starting driver are the record's count, the same calls in
    // every run: r28route2_lib_divert; without one, the calls that find it still starting, as before)
    // (kTrsm, round 29 fold: a triangular solve waits for the starting driver as force and verify do; around it, a short program's solves all went to
    // the host before the libraries were loaded, and stand-in step 7 of run_host_gpu_r28_libs2_stub.sh saw trsm_calls=0 syms=0000 on a slower start)
    if ((!start_ready || r28route2_lib_planned()) && !start_failed && !libs.verify && !r38wb_card() && !lib_no_old_way(libs, c, r33tw::kStart) && c.kind != LibCall::kTrsm && !lib_slow_on_host) {   // (round 33 part C, patch 0123: `!r31forced`, and the class unless VGPU_HOST_GPU_LIBS_TF32_WARM keeps this old way)   // (verify, force and a call the host would take over 0.1 s on wait for it; otherwise: the driver still starting: this call on the host now rather than waiting for it, up to 0.67 s on the L4 rig)
      if (!start_ready) begin_start();
      bool up = start_ready;
      if (!up) {
        std::lock_guard<std::mutex> g(start_sh->mu);
        up = start_sh->done;
      }
      up = !r28route2_lib_divert(up);   // (false: this call goes around the driver)
      if (!up && lib_old_card(c)) {   // (patch 0029 takes it as it did before this patch)
        ++lks.start_old;
        if (r33tw_class) ++r33tw_start;
        t_r26_old_path = true;
        if (logging()) std::fprintf(stderr, "host_gpu: cuBLAS call (%.3g multiply-adds) the old way: the driver is still starting\n", c.work);
        return 3;
      }
      if (!up) {
        ++lks.start_host;
        if (r33tw_class) ++r33tw_start;
        if (logging()) std::fprintf(stderr, "host_gpu: %s call (%.3g multiply-adds) on the host: the driver is still starting\n", kind ? "cuBLASLt" : "cuBLAS", c.work);
        return 0;
      }
    }
    if (!await_start()) return refuse("the driver did not start");
    r30libq_settle();   // (round 30 part F: `settle();` unless the call is queued)
    api.cuCtxSetCurrent(ctx);
    r26_thread_enter();
    if (!libs_load()) return refuse("the card's libraries are not loaded");
    r34sr_note_lib(c);   // (round 34 part K, patch 0132: VGPU_HOST_GPU_SECONDRUN, the shape for the helper's replay)
    const bool r38first = r38wb_first(c);   // (round 38 part Y, patch 0234: VGPU_HOST_GPU_WARMBITS)
    if (libs.warm && !r38wb_on && !g_r36h && !lib_no_old_way(libs, c, r33tw::kShape) && !libs.verify && !dead && lib_warm_fits(c, kLibWarmCap, libs.warm_host_work)) {   // (round 33 part C, patch 0123: `!r31forced`, and the class unless VGPU_HOST_GPU_LIBS_TF32_WARM keeps this old way)   // (a new shape: patch 0029 now, the library warms it meanwhile)
      const uint64_t shape = lib_shape(c);
      if (r28route2_lib_old_way(shape, lib_seen.count(shape) != 0)) {   // (round 28 part V: with VGPU_HOST_GPU_ROUTE2 only the shape's first calls, a fixed number)
        if (!lib_warming.count(shape) && !lib_seen.count(shape)) {
          lib_warm_start(c, shape);
          r34sw_note(c, shape);   // (round 34 part D, patch 0130: VGPU_HOST_GPU_SAFEWARM's record)
        }
        ++lks.warm_calls;
        if (r33tw_class) ++r33tw_shape;
        t_r26_old_path = true;
        if (logging()) std::fprintf(stderr, "host_gpu: cuBLAS call (%.3g multiply-adds) of a new shape: the old way while the library loads its kernel\n", c.work);
        return 3;
      }
    }
    const uint64_t base = mem.va_base();
    const bool sparse_window = vmm && (mem.reserved_ranges() != 0 || r36ub::process_on());
    if (!sparse_window && lay.hi > base && limits.memory_total && lay.hi - base > limits.memory_total) return refuse("the live memory does not fit the card");
    bool backed = true;
    if (sparse_window) {
      const R38Room r38_room(*this, spans);   // (round 38 part A, patch 0217)
      for (const Span& s : spans)
        if (s.a->base < base || !ensure_range(s.a->base, s.a->base + s.a->size)) backed = false;
    } else {
      backed = lay.hi >= base && ensure_mapped(lay.hi);
    }
    if (!backed) return refuse("the card could not back the operands");
    const auto t0 = std::chrono::steady_clock::now();
    const auto broken = [&](const char* why) {
      keeps.clear();   // (what the card holds is not known any more)
      ++lks.failed;
      dead = true;
      if (!quiet()) std::fprintf(stderr, "host_gpu: %s: mode off, the host computes it\n", why);
      return -1;
    };
    // Push (as card_gemm: each chunk marked before its bytes are read).
    std::vector<uint64_t> need;
    uint64_t pushed = 0;
    for (Span& s : spans) {
      if (!s.r->read) continue;
      need.clear();
      for (uint64_t ch = s.first; ch <= s.last; ++ch)
        if (!r28settle_held(*s.a, *s.k, ch)) need.push_back(ch);   // (round 28 part W)
      for (const auto& [first, count] : chunk_runs(need)) {
        ptr_buf.resize(count);
        const int pk = mem.card_chunk_ptrs(s.a->base, first, count, ptr_buf.data());
        for (uint64_t ch = first; ch < first + count; ++ch)
          if (s.k->state[ch] == Keep::kNever) lks.first += chunk_len(*s.a, ch);
        if (pk) ks.marked += keep_mark(watch, *s.k, first, first + count - 1, ptr_buf.data(), kChunkSize, pk == 1);
        for (uint64_t ch = first; ch < first + count;) {
          const uint64_t n_chunks = std::min<uint64_t>(first + count - ch, (32ull << 20) / kChunkSize);
          const uint64_t off = ch * kChunkSize, bytes = std::min<uint64_t>(n_chunks * kChunkSize, s.a->size - off);
          if (!push_range(mem, s.a->base + off, bytes)) {
            push_finish();
            return broken("copying to the card failed");
          }
          stats.pushed_bytes += bytes;
          pushed += bytes;
          ch += n_chunks;
        }
      }
    }
    if (!push_finish()) return broken("copying to the card failed");
    if (!r28settle_pre_run(mem, c.regions)) return broken("copying to the card failed");   // (round 28 part W: nothing unless the call is settled by its operands)
    lks.pushed += static_cast<double>(pushed);
    r38sp_note_lib(c.regions);   // (round 38 part B, patch 0218)
    const auto k0 = std::chrono::steady_clock::now();
    const int st = lib_run(c);
    CUresult r = r30libq_wait(kind ? "cuBLASLt" : "cuBLAS", false);   // (round 30 part F: `api.cuCtxSynchronize()` unless the call is queued: then the next settle waits for it)
    const double kernel_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - k0).count();
    // The written regions' chunks: the card's copy is not the simulator's any more (or will be overwritten from it below).
    const auto lapse_written = [&] {
      for (Span& s : spans)
        if (s.r->write)
          for (uint64_t ch = s.first; ch <= s.last; ++ch) s.k->lapse(ch);
    };
    if (r) {
      lapse_written();
      return broken("a library call failed on the card");
    }
    if (st) {   // (the library refused the call: nothing was written, or what was is not kept)
      lapse_written();
      ++lks.refused[kind];
      if (logging()) std::fprintf(stderr, "host_gpu: the card's %s refused a call (status %d): the host computes it\n", kind ? "cuBLASLt" : "cuBLAS", st);
      return -1;
    }
    // Pull.
    LibPending& pend = lib_pending();
    pend = LibPending{};
    std::vector<uint8_t>& buf = pull_buf;
    for (Span& s : spans) {
      if (!s.r->write || r28settle_stays(mem, *s.a, s.first, s.last, s.r->span(), &pull)) continue;   // (round 28 part W: a result that stays on the card)
      const uint64_t span = s.r->span();
      std::vector<uint8_t>& out = libs.verify ? pend.bytes.emplace_back() : buf;
      out.resize(span);
      if (api.cuMemcpyDtoH(out.data(), s.r->addr, span)) {
        lapse_written();
        return broken("reading a result from the card failed");
      }
      lks.pulled += static_cast<double>(span);
      if (libs.verify) {
        pend.regs.push_back(*s.r);
        continue;
      }
      release_chunks(*s.a, s.first, s.last - s.first + 1);
      lib_deliver(mem, *s.r, out.data());
    }
    lapse_written();
    stats.pulled_bytes += static_cast<uint64_t>(pull);
    const double all_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (c.kind != LibCall::kTrsm && !lib_seen.insert(lib_shape(c)).second && !r30libq_now) lib_rates.note_card(static_cast<RatePath>(c.path), c.rows, c.work, kernel_s);
    lib_rates.move_note(static_cast<double>(pushed), std::chrono::duration<double>(k0 - t0).count());
    if (r38first) r38wb_done(kernel_s);   // (round 38 part Y)
    lks.kernel_s += kernel_s;
    lks.s += all_s;
    lks.items += c.kind == LibCall::kGemm ? c.gemms.size() : 1;
    stats.card_seconds += all_s;
    if (logging())
      std::fprintf(stderr, "host_gpu: %s call (%.3g multiply-adds) on the card%s: %.2f MiB pushed, %.2f MiB back, %.3f ms (library %.3f ms)\n", kind ? "cuBLASLt" : "cuBLAS",
                   c.work, libs.verify ? " (verify)" : "", pushed / 1048576.0, pull / 1048576.0, all_s * 1e3, kernel_s * 1e3);
    if (libs.verify) {
      pend.on = true;
      ++lks.verified[kind];
      return 2;
    }
    ++lks.card[kind];
    return 1;
  }

  // After the shim's host path for a call lib_call answered 0 (its time, for the measured rule) or 2 (verify: the simulator's result against the card's).
  void lib_done(MemoryManager& mem, int code, int path, int64_t rows, double work, double seconds) {
    if (code == 3) {   // (a warming shape's call: patch 0029 and the host as before; not a sample of the library's rule)
      t_r26_old_path = false;
      return;
    }
    if (code == 0) {
      if (path >= 0 && path < kRatePaths) lib_rates.note_host(static_cast<RatePath>(path), rows, work, seconds);
      lks.host_s += seconds;
      return;
    }
    LibPending& pend = lib_pending();
    if (code != 2 || !pend.on) return;
    pend.on = false;
    LibVerify v;
    v.calls = 1;
    std::vector<uint8_t> sim;
    for (size_t i = 0; i < pend.regs.size(); ++i) {
      const LibRegion& r = pend.regs[i];
      sim.resize(r.span());
      mem.read(r.addr, sim.data(), r.span());
      for (uint64_t c = 0; c < r.cols; ++c) lib_compare(r.type, pend.bytes[i].data() + c * r.ld_bytes, sim.data() + c * r.ld_bytes, r.col_bytes, v);
    }
    v.calls_differing = v.diff_bytes ? 1 : 0;
    if (logging() || v.wrong)
      std::fprintf(stderr, "host_gpu_libs_verify: call %llu (%.3g multiply-adds): %llu of %llu elements differ, %llu bytes, worst relative %.3g, worst absolute %.3g, wrong %llu\n",
                   static_cast<unsigned long long>(lib_verify_total.calls + 1), work, static_cast<unsigned long long>(v.diff_elems), static_cast<unsigned long long>(v.elems),
                   static_cast<unsigned long long>(v.diff_bytes), v.worst_rel, v.worst_abs, static_cast<unsigned long long>(v.wrong));
    lib_verify_total.add(v);
    pend = LibPending{};
  }

  void libs_summary() const {
    for (int i = 0; i < 200 && !lib_warm_stop.load() && lib_warm_live.load() > 0 && !r34cs_busy.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));   // (a warm still running: up to 2 s; none after lib_warm_halt; none while patch 0139's helper works)
    const auto ull = [](uint64_t x) { return static_cast<unsigned long long>(x); };
    std::fprintf(stderr,
                 "host_gpu_libs: on=%d loaded=%d dir=%s cublas=%llu/%llu/%llu lt=%llu/%llu/%llu (card/host by rule/refused) verified=%llu/%llu failed=%llu items=%llu pushed_mib=%.1f "
                 "first_mib=%.1f pulled_mib=%.1f card_s=%.6f lib_s=%.6f host_s=%.6f load_s=%.6f start_host=%llu start_old=%llu warm_calls=%llu warmed=%llu warm_failed=%llu warm_s=%.6f%s%s\n",
                 libs.on ? 1 : 0, libs_ok ? 1 : 0, libs_dir.empty() ? "-" : libs_dir.c_str(), ull(lks.card[0]), ull(lks.cost[0]), ull(lks.refused[0]), ull(lks.card[1]), ull(lks.cost[1]),
                 ull(lks.refused[1]), ull(lks.verified[0]), ull(lks.verified[1]), ull(lks.failed), ull(lks.items), lks.pushed / 1048576.0, lks.first / 1048576.0, lks.pulled / 1048576.0,
                 lks.s, lks.kernel_s, lks.host_s, lks.load_s, ull(lks.start_host), ull(lks.start_old), ull(lks.warm_calls), ull(lks.warmed), ull(lks.warm_failed), lks.warm_s, libs_why.empty() ? "" : " why=", libs_why.c_str());
    if (lks.warm_calls && (logging() || !r33wl_on))   // (round 33 part F, patch 0125)
      std::fprintf(stderr, "host_gpu_warmlock: on=%d locked=%llu\n", r33wl_on ? 1 : 0, ull(r33wl_locked));
    if (libs.same_tf32)   // (round 31 part C, patch 0114)
      std::fprintf(stderr, "host_gpu_libsame_tf32: on=1 force=%d calls=%llu\n", libs.force ? 1 : 0, ull(r31same_calls));
    if (r33pw_on)   // (round 33 part C, patch 0123)
      std::fprintf(stderr, "host_gpu_libs_tf32prewarm: on=1 record=%d read=%llu queued=%llu dropped=%llu written=%llu hit=%llu inflight=%llu miss=%llu\n",
                   r33pw_file.empty() ? 0 : 1, ull(r33pw_read), ull(r33pw_queued), ull(r33pw_dropped), ull(r33pw_written), ull(r33pw_hit), ull(r33pw_inflight), ull(r33pw_miss));
    r38wb_summary();   // (round 38 part Y, patch 0234)
    if (r34sw_mode)   // (round 34 part D, patch 0130)
      std::fprintf(stderr, "host_gpu_safewarm: mode=%s record=%d read=%llu tf32=%llu warmed=%llu failed=%llu late=%llu queued=%llu written=%llu new=%llu held_s=%.6f\n",
                   r34sw::mode_name(r34sw_mode), r34sw_file.empty() ? 0 : 1, ull(r34sw_read), ull(r34sw_tf32), ull(r34sw_warmed), ull(r34sw_failed), ull(r34sw_late), ull(r34sw_queued),
                   ull(r34sw_written), ull(r34sw_new), r34sw_held_s);
    if (libs.tf32_warm)   // (round 33 part C, patch 0123)
      std::fprintf(stderr, "host_gpu_libs_tf32warm: on=1 mode=%s forced=%d calls=%llu start_old=%llu shape_old=%llu\n", r33tw::mode_name(libs.tf32_warm),
                   libs.force || libs.same_tf32 ? 1 : 0, ull(r33tw_calls), ull(r33tw_start), ull(r33tw_shape));
    if (r30libspan_sw)   // (round 30 part B, patch 0101)
      std::fprintf(stderr, "host_gpu_libspan: on=1 calls=%llu regions=%llu pieces=%llu\n", ull(r30libspan_calls), ull(r30libspan_regions), ull(r30libspan_pieces));
    if (libs.verify) {
      const LibVerify& v = lib_verify_total;
      std::fprintf(stderr,
                   "host_gpu_libs_verify: calls=%llu calls_differing=%llu elements=%llu differing=%llu differing_bytes=%llu worst_rel=%.6g mean_rel_of_differing=%.6g worst_abs=%.6g wrong=%llu\n",
                   ull(v.calls), ull(v.calls_differing), ull(v.elems), ull(v.diff_elems), ull(v.diff_bytes), v.worst_rel, v.diff_elems ? v.sum_rel / static_cast<double>(v.diff_elems) : 0.0,
                   v.worst_abs, ull(v.wrong));
    }
    r34cs_summary();   // (round 34 part S, patch 0139)
  }
