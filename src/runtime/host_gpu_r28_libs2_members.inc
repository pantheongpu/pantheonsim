  // ---- round 28 part Q (patch 0073, docs/libs2-r28.md): the card's cuDNN, cuFFT, cuSOLVER and cuSPARSE for the library shims' calls -------------------
  //
  // A shim fills a Lib2Call (vgpu/host_gpu_r28_libs2.hpp) and asks r28libs2_call. The flow is patch 0061's lib_call: the read regions are brought to the
  // card's window of the simulator's addresses (kept chunks are not copied again), the call runs in the real library on those addresses, and the written
  // regions come back to the simulator's memory through lib_deliver. Codes as lib_call: 1 done; 0 the measured rule keeps it on the host (the shim times
  // its host path: r28libs2_done); 2 verify (the card computed it, the shim computes it too and r28libs2_done compares); -1 refused, nothing was changed.
  // OFF unless VGPU_HOST_GPU_LIBS2=1. The libraries are loaded into the driver's namespace next to 0061's cuBLAS (which cuDNN and cuSOLVER need), each
  // family the first time a call of it gets this far.
  Lib2Switches r28libs2_sw = lib2_switches([](const char* n) -> const char* { return vgpu::hostgpu::r28_env(n); });
  using r28libs2_st = int;
  struct R28Libs2Dnn {
    r28libs2_st (*create)(void**) = nullptr;
    r28libs2_st (*tensor_create)(void**) = nullptr;
    r28libs2_st (*tensor_set)(void*, int, int, const int*, const int*) = nullptr;
    r28libs2_st (*tensor_destroy)(void*) = nullptr;
    r28libs2_st (*filter_create)(void**) = nullptr;
    r28libs2_st (*filter_set)(void*, int, int, int, const int*) = nullptr;
    r28libs2_st (*filter_destroy)(void*) = nullptr;
    r28libs2_st (*conv_create)(void**) = nullptr;
    r28libs2_st (*conv_set)(void*, int, const int*, const int*, const int*, int, int) = nullptr;
    r28libs2_st (*conv_groups)(void*, int) = nullptr;
    r28libs2_st (*conv_math)(void*, int) = nullptr;
    r28libs2_st (*conv_destroy)(void*) = nullptr;
    r28libs2_st (*fwd_algo)(void*, void*, void*, void*, void*, int, int*, void*) = nullptr;
    r28libs2_st (*data_algo)(void*, void*, void*, void*, void*, int, int*, void*) = nullptr;
    r28libs2_st (*filter_algo)(void*, void*, void*, void*, void*, int, int*, void*) = nullptr;
    r28libs2_st (*fwd)(void*, const void*, void*, const void*, void*, const void*, void*, int, void*, size_t, const void*, void*, void*) = nullptr;
    r28libs2_st (*data)(void*, const void*, void*, const void*, void*, const void*, void*, int, void*, size_t, const void*, void*, void*) = nullptr;
    r28libs2_st (*filter)(void*, const void*, void*, const void*, void*, const void*, void*, int, void*, size_t, const void*, void*, void*) = nullptr;
    r28libs2_st (*bn_inference)(void*, int, const void*, const void*, void*, const void*, void*, void*, void*, const void*, const void*, const void*, const void*, double) = nullptr;
    r28libs2_st (*bn_training)(void*, int, const void*, const void*, void*, const void*, void*, void*, void*, const void*, const void*, double, void*, void*, double, void*,
                               void*) = nullptr;
    r28libs2_st (*bn_backward)(void*, int, const void*, const void*, const void*, const void*, void*, const void*, void*, const void*, void*, void*, void*, const void*, void*, void*,
                               double, const void*, const void*) = nullptr;   // (round 36 part D4; optional: missing, the call stays on the host)
  } r28libs2_dnn;
  struct R28Libs2Fft {
    r28libs2_st (*create)(int*) = nullptr;
    r28libs2_st (*plan_many)(int, int, long long*, long long*, long long, long long, long long*, long long, long long, int, long long, size_t*) = nullptr;
    r28libs2_st (*exec)(int, void*, void*, int) = nullptr;
    r28libs2_st (*destroy)(int) = nullptr;
  } r28libs2_fft;
#include "host_gpu_r28_libs2_dense.inc"   // (cuSOLVER and cuSPARSE: their function tables and r28libs2_run_solver / r28libs2_run_sparse)
  // cudnnConvolution{Fwd,BwdData,BwdFilter}AlgoPerf_t (cudnn_cnn.h): the algorithm, its status, time, memory, determinism, math type, 3 reserved ints.
  struct R28Libs2Perf {
    int algo;
    int status;
    float time;
    size_t memory;
    int determinism;
    int math_type;
    int reserved[3];
  };
  // What is kept of a shape between calls (lib2_plan_key): cuDNN's descriptors and the algorithm it ranked first, a cuFFT plan.
  struct R28Libs2Plan {
    void* desc[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    void* conv = nullptr;
    int algo = -1;
    size_t ws = 0;
    int fft = -1;
    int filter_slot = -1;   // which of desc[] is a cuDNN filter descriptor (a convolution's)
    bool ok = false;
    // round 35 part C (VGPU_HOST_GPU_LIBS2_PLAN, host_gpu_r35_libs2plan_members.inc): 0 not tried, 1 a backend plan is kept, -1 the legacy call stays
    int r35_state = 0;
    void* r35_plan = nullptr;
    int64_t r35_ws = 0, r35_align = 0;
    std::vector<void*> r35_own;
    void* r36_rnn[6] = {};    // round 36 part J5: a recurrent network's descriptors (r36lm_rnn_plan), the CTC loss's or the spatial transformer's (r36lm_run_dnn)
    size_t r36_reserve = 0;
    int r36_kind = 0;   // 0 a recurrent network, 1 the CTC loss, 2 the spatial transformer
    r36ch::PackBook r36_packs;   // round 36 part R (VGPU_HOST_GPU_CONVHOT): the plan's last variant packs
    r36pc::Use<R28Libs2Plan> use;   // round 36 part B7 (patch 0190): its place in the order of use
    uint64_t key = 0;
    size_t fft_work = 0;     // card memory the cuFFT plan owns
  };
  std::unordered_map<uint64_t, R28Libs2Plan> r28libs2_plans;
  r36pc::Order<R28Libs2Plan> r36pc_use;   // round 36 part B7 (patch 0190, vgpu/host_gpu_r36_plancache.hpp)
  uint64_t r36pc_fft = 0, r36pc_evicted = 0, r36pc_most = 0, r36pc_most_fft = 0;
  void r36pc_evict(R28Libs2Plan& p) {   // (the caller has waited for the card)
    r36pc_use.remove(&p);
    r28libs2_plan_free(static_cast<int>(p.key >> 60), p);
    r28libs2_plans.erase(r28libs2_plans.find(p.key));
    ++r36pc_evicted;
  }
  // `p` is about to be used: the shapes not used for the longest time go when there are more than r36pc::kept(). Their next call makes them again as a first call does.
  void r36pc_touch(R28Libs2Plan& p) {
    r36pc_use.touch(&p);
    r36pc_most = std::max<uint64_t>(r36pc_most, r36pc_use.size());
    size_t n = r36pc::excess(r36pc_use.size(), r36pc::kept());
    if (!n) return;
    api.cuCtxSynchronize();   // (a call queued under VGPU_HOST_GPU_LIBQ may still run)
    for (; n && r36pc_use.oldest() != &p; --n) r36pc_evict(*r36pc_use.oldest());
  }
  // `p` is a new cuFFT plan: the oldest other ones go when the work areas pass r36pc::kFftBytes.
  void r36pc_fft_made(R28Libs2Plan& p, size_t work) {
    p.fft_work = work;
    r36pc_fft += work;
    r36pc_most_fft = std::max(r36pc_most_fft, r36pc_fft);
    if (r36pc_fft <= r36pc::kFftBytes) return;
    api.cuCtxSynchronize();
    std::vector<R28Libs2Plan*> go;
    uint64_t left = r36pc_fft;
    for (R28Libs2Plan* o : r36pc_use.all()) {
      if (left <= r36pc::kFftBytes / 4 * 3) break;
      if (o != &p && o->fft_work) go.push_back(o), left -= o->fft_work;
    }
    for (R28Libs2Plan* o : go) r36pc_evict(*o);
  }
  bool r28libs2_tried[kL2Families] = {}, r28libs2_ok[kL2Families] = {};
  std::string r28libs2_why[kL2Families], r28libs2_dir[kL2Families];
  void* r28libs2_cudnn = nullptr;   // the card's cuDNN handle
  CUdeviceptr r28libs2_ws = 0;      // one workspace for every family (grows; the old one is freed)
  size_t r28libs2_ws_bytes = 0;
  RateBook r28libs2_rates;          // a path per family
  struct R28Libs2Ks {
    uint64_t card = 0, cost = 0, refused = 0, verified = 0, lib_refused = 0, plans = 0;
    double pushed = 0, first = 0, pulled = 0, s = 0, lib_s = 0, host_s = 0, load_s = 0;
  } r28libs2_ks[kL2Families];
  uint64_t r28libs2_failed = 0, r28libs2_small = 0;
  LibVerify r28libs2_verify_total[kL2Families];
  static LibPending& r28libs2_pending() {
    thread_local LibPending p;
    return p;
  }
  bool r28libs2_usable(int family) const {
    return r28libs2_sw.on && family >= 0 && family < kL2Families && r28libs2_sw.family[family] && !(r28libs2_tried[family] && !r28libs2_ok[family]);
  }

  // The directory of the program's libtorch_cuda.so, when it has one (PyTorch's wheels carry cuDNN next to it).
  static std::string r28libs2_torch_lib() {
    std::string maps;
    if (FILE* f = std::fopen("/proc/self/maps", "r")) {
      char buf[4096];
      size_t n;
      while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) maps.append(buf, n);
      std::fclose(f);
    }
    if (vgpu::hostgpu::r36fw::on())   // (round 36 part C7, patch 0192: the wheels beside TensorFlow or JAX)
      if (const std::string torch = lib2_mapped_dir(maps, "libtorch_cuda.so"); torch.empty()) return vgpu::hostgpu::r36fw::wheel_dir(maps);
    return lib2_mapped_dir(maps, "libtorch_cuda.so");
  }

  // Loads a family's library into the driver's namespace and finds its functions (mu held, context current, 0061's cuBLAS loaded). Once per family.
  bool r28libs2_load(int family) {
    if (r28libs2_tried[family]) return r28libs2_ok[family];
    const auto t0 = std::chrono::steady_clock::now();
    const auto done = [&](bool ok, const std::string& why) {
      const bool dnn = family == kL2Conv || family == kL2Norm || family == kL2Dnn;   // (cuDNN: one library, three families)
      for (int f = 0; f < kL2Families; ++f) {
        if (f != family && !(dnn && (f == kL2Conv || f == kL2Norm || (f == kL2Dnn && !g_r36h)))) continue;   // (the helper of patch 0158 has no recurrent passes)
        r28libs2_tried[f] = true;
        r28libs2_ok[f] = ok;
        r28libs2_why[f] = why;
        r28libs2_dir[f] = r28libs2_dir[family];
      }
      r28libs2_ks[family].load_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (!ok && (logging() || !quiet()))
        std::fprintf(stderr, "host_gpu: the card's %s library is not used (%s): its calls are computed on the host for the rest of this process, which can be hundreds of times slower\n", lib2_family_name(family), why.c_str());
      return ok;
    };
    if (g_r36h && family != kL2Conv && family != kL2Norm) return done(false, "the driver is the helper's");   // (round 36, patch 0170)
    if (!libs_load()) return done(false, "the card's cuBLAS is not loaded: " + libs_why);
    if (g_r36h) {   // (round 36, patch 0170: VGPU_HOST_GPU_HELPER_LIBS, patch 0158's helper has the library)
      for (const std::string& dir : lib2_dirs(std::getenv("VGPU_HOST_GPU_LIBS2_DIR"), std::getenv("VGPU_HOST_GPU_LIBS_DIR"), libs_dir, r28libs2_torch_lib(), std::getenv("CUDA_HOME"))) {
        bool all = true;
        for (const Lib2File& f : lib2_files(family)) all = all && (!f.need || access((dir + "/" + f.name).c_str(), R_OK) == 0);
        if (!all) continue;
        r28libs2_dir[family] = dir;
        const bool ok = g_r36h->lib_open(dir, 0, 0) == 0;
        if (ok) r36hl_note_dnn(dir);
        return done(ok, ok ? "" : "neither the helper nor this process could load it");
      }
      return done(false, "no libcudnn.so.9 in the search list (VGPU_HOST_GPU_LIBS2_DIR)");
    }
    if (family == kL2Blas) {   // (round 36 part J5: 0061's library and handle)
      r28libs2_dir[family] = libs_dir;
      r36lm_libs[family] = {libs_blas_file};
      return done(libs_blas_file != nullptr, "");
    }
    Lmid_t ns = 0;
    if (dlinfo(api.lib, RTLD_DI_LMID, &ns)) return done(false, "dlinfo failed");
    const std::vector<Lib2File> files = lib2_files(family);
    void* last = nullptr;
    void* by_name[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    std::string tried;
    const std::string torch_lib = r28libs2_torch_lib();
    for (const std::string& dir : lib2_dirs(std::getenv("VGPU_HOST_GPU_LIBS2_DIR"), std::getenv("VGPU_HOST_GPU_LIBS_DIR"), libs_dir, torch_lib, std::getenv("CUDA_HOME"))) {
      bool all = true;
      for (const Lib2File& f : files)
        if (f.need && access((dir + "/" + f.name).c_str(), R_OK)) all = false;
      if (!all) continue;
      std::string bad;   // (round 36 part C7, patch 0195; round 37 part N, patch 0208)
      for (const Lib2File& f : files)
        if (bad.empty()) bad = r37lr_first(ns, dir + "/" + f.name, libs_dir, torch_lib);
      if (!bad.empty()) {
        tried += " " + bad;
        continue;
      }
      bool loaded = true;
      for (size_t k = 0; k < files.size() && k < 8; ++k) {
        const std::string path = dir + "/" + files[k].name;
        if (access(path.c_str(), R_OK)) continue;   // (not a needed one)
        void* h = dlmopen(ns, path.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (!h) h = dlmopen(ns, path.c_str(), RTLD_NOW | RTLD_LOCAL);   // (glibc before 2.34 refuses RTLD_GLOBAL in a namespace)
        if (!h && files[k].need) {
          const char* e = dlerror();
          tried += " " + path + ": " + (e ? e : "?");
          loaded = false;
          break;
        }
        by_name[k] = h;
        if (h) last = h;
      }
      if (loaded && last) {
        r28libs2_dir[family] = dir;
        break;
      }
      last = nullptr;
    }
    if (!last) return done(false, std::string("no ") + files.back().name + (tried.empty() ? " in the search list (VGPU_HOST_GPU_LIBS2_DIR)" : tried.c_str()));
    bool all = true;
    // A function is looked for in the family's last file, then in the others (cuDNN 9 keeps its legacy entry points in libcudnn.so.9, which forwards).
    const auto sym = [&](const char* n, auto& fn) {
      void* p = dlsym(last, n);
      for (int k = 0; !p && k < 8; ++k)
        if (by_name[k]) p = dlsym(by_name[k], n);
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(p);
      if (!fn) {
        all = false;
        tried += std::string(" ") + n;
      }
    };
    r36lm_loaded(family, by_name, 8);   // (round 36 part J5)
    api.cuCtxSetCurrent(ctx);
    if (family == kL2Conv || family == kL2Norm || family == kL2Dnn) {
      R28Libs2Dnn& d = r28libs2_dnn;
      sym("cudnnCreate", d.create); sym("cudnnCreateTensorDescriptor", d.tensor_create); sym("cudnnSetTensorNdDescriptor", d.tensor_set);
      sym("cudnnDestroyTensorDescriptor", d.tensor_destroy); sym("cudnnCreateFilterDescriptor", d.filter_create); sym("cudnnSetFilterNdDescriptor", d.filter_set);
      sym("cudnnDestroyFilterDescriptor", d.filter_destroy); sym("cudnnCreateConvolutionDescriptor", d.conv_create);
      sym("cudnnSetConvolutionNdDescriptor", d.conv_set); sym("cudnnSetConvolutionGroupCount", d.conv_groups); sym("cudnnSetConvolutionMathType", d.conv_math);
      sym("cudnnDestroyConvolutionDescriptor", d.conv_destroy); sym("cudnnGetConvolutionForwardAlgorithm_v7", d.fwd_algo);
      sym("cudnnGetConvolutionBackwardDataAlgorithm_v7", d.data_algo); sym("cudnnGetConvolutionBackwardFilterAlgorithm_v7", d.filter_algo);
      sym("cudnnConvolutionForward", d.fwd); sym("cudnnConvolutionBackwardData", d.data); sym("cudnnConvolutionBackwardFilter", d.filter);
      sym("cudnnBatchNormalizationForwardInference", d.bn_inference); sym("cudnnBatchNormalizationForwardTraining", d.bn_training);
      if (!all) return done(false, "a cuDNN function is missing:" + tried);
      if (d.create(&r28libs2_cudnn) || !r28libs2_cudnn) return done(false, "cudnnCreate failed");
      if (r36tr::bn_on()) {
        void* q = dlsym(last, "cudnnBatchNormalizationBackward");
        for (int k = 0; !q && k < 8; ++k)
          if (by_name[k]) q = dlsym(by_name[k], "cudnnBatchNormalizationBackward");
        d.bn_backward = reinterpret_cast<decltype(d.bn_backward)>(q);
      }
      if (r35lp::process_on() || r36cp::process_on()) {   // (round 36 part N6 needs the same functions; round 35 part C: the backend API for kept plans; missing functions leave the switch without effect)
        R35LpFns& b = r35lp_fn;
        const auto opt = [&](const char* n, auto& fn) {
          void* q = dlsym(last, n);
          for (int k = 0; !q && k < 8; ++k)
            if (by_name[k]) q = dlsym(by_name[k], n);
          fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(q);
        };
        opt("cudnnBackendCreateDescriptor", b.create); opt("cudnnBackendDestroyDescriptor", b.destroy); opt("cudnnBackendSetAttribute", b.set);
        opt("cudnnBackendGetAttribute", b.get); opt("cudnnBackendFinalize", b.finalize); opt("cudnnBackendExecute", b.execute);
      }
    } else if (family == kL2Fft) {
      R28Libs2Fft& f = r28libs2_fft;
      sym("cufftCreate", f.create); sym("cufftMakePlanMany64", f.plan_many); sym("cufftXtExec", f.exec); sym("cufftDestroy", f.destroy);
      if (!all) return done(false, "a cuFFT function is missing:" + tried);
    } else {
      std::string why;
      if (!r28libs2_dense_load(family, sym, all, why)) return done(false, why.empty() ? "a library function is missing:" + tried : why);
    }
    {
      std::lock_guard<std::mutex> g(g_r26_ns_mu);
      if (!r26_ns_keys_ok()) return done(false, "the namespace took thread keys outside those set apart for it (" + r28_ns_keys_text() + ")");
    }
    if (logging()) std::fprintf(stderr, "host_gpu: the card's %s library from %s\n", lib2_family_name(family), r28libs2_dir[family].c_str());
    if (slot == 0 && (family == kL2Conv || family == kL2Norm)) r36hl_note_dnn(r28libs2_dir[family]);   // (round 36, patch 0170)
    return done(true, "");
  }

  // The workspace, at least `bytes` (0 when the card has no memory for it).
  CUdeviceptr r28libs2_workspace(size_t bytes) {
    if (bytes <= r28libs2_ws_bytes) return r28libs2_ws;
    const size_t want = std::max<size_t>(bytes, std::max<size_t>(r28libs2_ws_bytes * 2, 8u << 20));
    CUdeviceptr p = 0;
    if (api.cuMemAlloc(&p, want)) return 0;
    if (r28libs2_ws && lf.mem_free) {
      settle();   // (round 30 part F: a call queued under VGPU_HOST_GPU_LIBQ may still use the old one; nothing to wait for otherwise)
      lf.mem_free(r28libs2_ws);
    }
    r28libs2_ws = p;
    r28libs2_ws_bytes = want;
    return p;
  }

  static int r28libs2_dnn_type(int32_t t) {   // cudnnDataType_t of a LibType (-1: not one the card is given)
    switch (t) {
      case kLibF32: return 0;
      case kLibF64: return 1;
      case kLibF16: return 2;
      case kLibBf16: return 9;
      default: return -1;
    }
  }
  // A cuDNN tensor descriptor of `t` (dims and strides as the shim has them). cuDNN wants 4 to 8 dimensions: a shorter tensor gets trailing ones.
  int r28libs2_tensor(const Lib2Tensor& t, void** out) {
    const int dt = r28libs2_dnn_type(t.type);
    if (dt < 0 || t.rank < 1 || t.rank > kL2MaxRank) return 9;   // (CUDNN_STATUS_NOT_SUPPORTED)
    int dims[kL2MaxRank], strides[kL2MaxRank], n = t.rank;
    for (int k = 0; k < n; ++k) {
      if (t.dims[k] > 0x7fffffff || t.strides[k] > 0x7fffffff) return 9;
      dims[k] = static_cast<int>(t.dims[k]);
      strides[k] = static_cast<int>(t.strides[k]);
    }
    for (; n < 4; ++n) dims[n] = 1, strides[n] = 1;
    if (int r = r28libs2_dnn.tensor_create(out)) return r;
    return r28libs2_dnn.tensor_set(*out, dt, n, dims, strides);
  }
  static void r28libs2_dnn_scalar(int32_t type, double v, uint8_t* out) {   // alpha and beta: double for double tensors, else float
    if (type == kLibF64) {
      std::memcpy(out, &v, 8);
    } else {
      const float f = static_cast<float>(v);
      std::memcpy(out, &f, 4);
    }
  }

#include "host_gpu_r35_libs2plan_members.inc"
#include "host_gpu_r36_libs2more_members.inc"
#include "host_gpu_r36_spkeep_members.inc"   // (round 36 part W7, patch 0186)
#include "host_gpu_r36_convplan_members.inc"   // (round 36 part N6, patch 0178)
  int r28libs2_run_conv(const Lib2Call& c, R28Libs2Plan& p, bool fresh) {
    R28Libs2Dnn& d = r28libs2_dnn;
    if (c.t.size() != 3 || c.i.size() < 4 || c.d.size() < 2) return 9;
    const int nsp = static_cast<int>(c.i[0]);
    if (nsp < 1 || nsp > 3 || c.i.size() != static_cast<size_t>(5 + 3 * nsp)) return 9;
    // Which of the three tensors is the filter: forward {x, w, y}, data {dy, w, dx}, filter {x, dy, dw}.
    const int wi = c.op == kL2ConvFilter ? 2 : 1;
    if (fresh) {
      for (int k = 0; k < 3; ++k) {
        if (k == wi) {
          const Lib2Tensor& w = c.t[k];
          const int dt = r28libs2_dnn_type(w.type), fmt = static_cast<int>(c.i[4 + 3 * nsp]);
          if (dt < 0 || fmt < 0 || w.rank != nsp + 2) return 9;
          int dims[kL2MaxRank];   // (the descriptor's dimensions are in the format's own order for neither: always K, C/G, spatial...)
          for (int j = 0; j < w.rank; ++j) dims[j] = static_cast<int>(w.dims[j]);
          int n = w.rank;
          for (; n < 4; ++n) dims[n] = 1;
          if (int r = d.filter_create(&p.desc[k])) return r;
          if (int r = d.filter_set(p.desc[k], dt, fmt, n, dims)) return r;
        } else if (int r = r28libs2_tensor(c.t[k], &p.desc[k])) {
          return r;
        }
      }
      int pad[3] = {0, 0, 0}, str[3] = {1, 1, 1}, dil[3] = {1, 1, 1};
      for (int k = 0; k < nsp; ++k) {
        pad[k] = static_cast<int>(c.i[4 + k]);
        str[k] = static_cast<int>(c.i[4 + nsp + k]);
        dil[k] = static_cast<int>(c.i[4 + 2 * nsp + k]);
      }
      // cuDNN's Nd descriptor wants at least two spatial dimensions: a 1-D convolution is given a leading one of extent 1 (the tensors already have it
      // as their trailing 1, which is the same memory).
      const int len = std::max(nsp, 2);
      if (int r = d.conv_create(&p.conv)) return r;
      // mode: 0 CUDNN_CONVOLUTION, 1 CUDNN_CROSS_CORRELATION. Compute type: double for double tensors, else float.
      if (int r = d.conv_set(p.conv, len, pad, str, dil, c.i[2] ? 0 : 1, c.t[0].type == kLibF64 ? 1 : 0)) return r;
      if (c.i[1] > 1)
        if (int r = d.conv_groups(p.conv, static_cast<int>(c.i[1]))) return r;
      int math = static_cast<int>(c.i[3]);
      if (const char* v = std::getenv("VGPU_HOST_GPU_LIBS2_CONV_MATH"); v && *v) math = std::atoi(v);   // (to measure: 0 default, 1 tensor op, 2 tensor op with conversion, 3 FMA)
      if (int r = d.conv_math(p.conv, math)) return r;
      R28Libs2Perf perf[10];
      int got = 0, r;
      if (c.op == kL2ConvFwd) r = d.fwd_algo(r28libs2_cudnn, p.desc[0], p.desc[1], p.conv, p.desc[2], 10, &got, perf);
      else if (c.op == kL2ConvData) r = d.data_algo(r28libs2_cudnn, p.desc[1], p.desc[0], p.conv, p.desc[2], 10, &got, perf);
      else r = d.filter_algo(r28libs2_cudnn, p.desc[0], p.desc[1], p.conv, p.desc[2], 10, &got, perf);
      if (r) return r;
      for (int k = 0; k < got; ++k) {   // (ranked by expected time: the first that is supported and whose workspace the card can give)
        if (perf[k].status != 0 || perf[k].memory > (1ull << 30)) continue;
        p.algo = perf[k].algo;
        p.ws = perf[k].memory;
        break;
      }
      if (p.algo < 0) return 9;
      if (logging()) {
        std::string all;
        for (int k = 0; k < got; ++k) all += " " + std::to_string(perf[k].algo) + "/" + std::to_string(perf[k].status) + "/" + std::to_string(perf[k].math_type);
        std::fprintf(stderr, "host_gpu: conv plan (op %d): math type %d asked, algorithm %d, workspace %.1f MiB; ranked (algorithm/status/math):%s\n", c.op, math, p.algo,
                     static_cast<double>(p.ws) / 1048576.0, all.c_str());
      }
    }
    const CUdeviceptr ws = p.ws ? r28libs2_workspace(p.ws) : 0;
    if (p.ws && !ws) return 9;
    uint8_t al[8], be[8];
    r28libs2_dnn_scalar(c.t[2].type, c.d[0], al);
    r28libs2_dnn_scalar(c.t[2].type, c.d[1], be);
    const auto vp = [](uint64_t a) { return reinterpret_cast<void*>(a); };
    void* const w = vp(ws);
    if (c.op == kL2ConvFwd)
      return r35lp_conv(c, p, al, be, [&] { return d.fwd(r28libs2_cudnn, al, p.desc[0], vp(c.t[0].addr), p.desc[1], vp(c.t[1].addr), p.conv, p.algo, w, p.ws, be, p.desc[2], vp(c.t[2].addr)); });
    // (round 36 part D4: the backward ones through a kept plan too with VGPU_HOST_GPU_TRAIN; r35lp::eligible keeps them on the legacy call without it)
    if (c.op == kL2ConvData)
      return r35lp_conv(c, p, al, be, [&] { return d.data(r28libs2_cudnn, al, p.desc[1], vp(c.t[1].addr), p.desc[0], vp(c.t[0].addr), p.conv, p.algo, w, p.ws, be, p.desc[2], vp(c.t[2].addr)); });
    return r35lp_conv(c, p, al, be, [&] { return d.filter(r28libs2_cudnn, al, p.desc[0], vp(c.t[0].addr), p.desc[1], vp(c.t[1].addr), p.conv, p.algo, w, p.ws, be, p.desc[2], vp(c.t[2].addr)); });
  }

  int r28libs2_run_norm(const Lib2Call& c, R28Libs2Plan& p, bool fresh) {
    R28Libs2Dnn& d = r28libs2_dnn;
    if (c.op == kL2BnBackward) {   // (round 36 part D4, patch 0167)
      if (!d.bn_backward || c.t.size() != 8 || c.i.size() != 1 || c.d.size() != 5) return 9;
      if (fresh)   // x, dy, dx and the parameters' descriptor (scale's)
        for (int k = 0; k < 4; ++k)
          if (int r = r28libs2_tensor(c.t[k], &p.desc[k])) return r;
      uint8_t a0[8], b0[8], a1[8], b1[8];
      r28libs2_dnn_scalar(c.t[2].type, c.d[0], a0);
      r28libs2_dnn_scalar(c.t[2].type, c.d[1], b0);
      r28libs2_dnn_scalar(c.t[3].type, c.d[3], a1);
      r28libs2_dnn_scalar(c.t[3].type, c.d[4], b1);
      const auto at = [&](int k) { return reinterpret_cast<void*>(c.t[static_cast<size_t>(k)].addr); };
      return d.bn_backward(r28libs2_cudnn, static_cast<int>(c.i[0]), a0, b0, a1, b1, p.desc[0], at(0), p.desc[1], at(1), p.desc[2], at(2), p.desc[3], at(3), at(4), at(5), c.d[2],
                           at(6), at(7));
    }
    const bool train = c.op == kL2BnTraining;
    if (c.t.size() != (train ? 8u : 6u) || c.i.size() != 1 || c.d.size() != (train ? 4u : 3u)) return 9;
    if (fresh) {   // x, y and the parameters' descriptor (scale's)
      for (int k = 0; k < 3; ++k)
        if (int r = r28libs2_tensor(c.t[k], &p.desc[k])) return r;
    }
    uint8_t al[8], be[8];
    r28libs2_dnn_scalar(c.t[1].type, c.d[0], al);
    r28libs2_dnn_scalar(c.t[1].type, c.d[1], be);
    const auto vp = [](uint64_t a) { return reinterpret_cast<void*>(a); };
    if (!train)
      return d.bn_inference(r28libs2_cudnn, static_cast<int>(c.i[0]), al, be, p.desc[0], vp(c.t[0].addr), p.desc[1], vp(c.t[1].addr), p.desc[2], vp(c.t[2].addr), vp(c.t[3].addr),
                            vp(c.t[4].addr), vp(c.t[5].addr), c.d[2]);
    return d.bn_training(r28libs2_cudnn, static_cast<int>(c.i[0]), al, be, p.desc[0], vp(c.t[0].addr), p.desc[1], vp(c.t[1].addr), p.desc[2], vp(c.t[2].addr), vp(c.t[3].addr), c.d[3],
                         vp(c.t[4].addr), vp(c.t[5].addr), c.d[2], vp(c.t[6].addr), vp(c.t[7].addr));
  }

  int r28libs2_run_fft(const Lib2Call& c, R28Libs2Plan& p, bool fresh) {
    R28Libs2Fft& f = r28libs2_fft;
    if (c.t.size() != 2 || c.i.size() < 8) return 11;   // (CUFFT_NOT_SUPPORTED... any non-zero status keeps the call on the host)
    const int rank = static_cast<int>(c.i[0]);
    if (rank < 1 || rank > 3 || c.i.size() != static_cast<size_t>(8 + 3 * rank)) return 11;
    if (fresh) {
      long long n[3], ie[3], oe[3];
      for (int k = 0; k < rank; ++k) {
        n[k] = c.i[8 + k];
        ie[k] = c.i[8 + rank + k];
        oe[k] = c.i[8 + 2 * rank + k];
      }
      if (int r = f.create(&p.fft)) return r;
      size_t work = 0;
      const bool advanced = ie[0] != 0;   // (no embed: the packed layout, which cuFFT wants as null pointers)
      if (c.t[0].type == kLibF16) {   // (round 36 part J5)
        if (int r = r36lm_plan_half(p.fft, rank, n, advanced ? ie : nullptr, advanced ? oe : nullptr, c, &work)) return r;
      } else if (int r = f.plan_many(p.fft, rank, n, advanced ? ie : nullptr, c.i[4], c.i[5], advanced ? oe : nullptr, c.i[6], c.i[7], static_cast<int>(c.i[1]), c.i[3], &work)) return r;
      r36pc_fft_made(p, work);   // (round 36 part B7, patch 0190)
    }
    // A complex-to-real transform may overwrite its input on the card (cuFFT's documented behaviour for out-of-place C2R); the simulator's never does.
    // The input is the card's copy of the simulator's bytes and stays marked as such, so the transform reads a scratch copy of it.
    uint64_t in = c.t[0].addr;
    const int type = static_cast<int>(c.i[1]);
    if ((type == 0x2c || type == 0x6c) && c.t[0].addr != c.t[1].addr) {
      const size_t bytes = c.t[0].bytes();
      const CUdeviceptr s = r28libs2_workspace(bytes);
      if (!s || api.cuMemcpyDtoD(s, c.t[0].addr, bytes)) return 11;
      in = s;
    }
    return f.exec(p.fft, reinterpret_cast<void*>(in), reinterpret_cast<void*>(c.t[1].addr), static_cast<int>(c.i[2]));
  }

  void r28libs2_plan_free(int family, R28Libs2Plan& p) {
    if (family == kL2Dnn) return r36lm_plan_free(p);   // (round 36 part J5)
    if (family == kL2Conv || family == kL2Norm) {
      for (int k = 0; k < 8; ++k) {
        if (!p.desc[k]) continue;
        if (k == p.filter_slot) r28libs2_dnn.filter_destroy(p.desc[k]);
        else r28libs2_dnn.tensor_destroy(p.desc[k]);
        p.desc[k] = nullptr;
      }
      if (p.conv) r28libs2_dnn.conv_destroy(p.conv);
      p.conv = nullptr;
      r35lp_free(p);
    } else if (family == kL2Fft && p.fft >= 0) {
      r28libs2_fft.destroy(p.fft);
      p.fft = -1;
      r36pc_fft -= p.fft_work;
      p.fft_work = 0;
    }
  }

  // Runs the call's library work on the card (context current, operands there). 0: done.
  std::set<uint64_t> r36hl_seen2;   // (round 36, patch 0170) the shapes this process has had made in the helper
  int r28libs2_run(const Lib2Call& c, bool* fresh_out) {
    if (g_r36h) {   // (round 36, patch 0170, as lib_run)
      int st = 0;
      *fresh_out = r36hl_seen2.insert(lib2_plan_key(c)).second;
      return g_r36h->lib(c, !resident || !r36hl_card_holds(), &st) ? 999 : st;
    }
    if (c.op == kL2Flat) {   // (round 36 part J5)
      *fresh_out = true;   // (not a sample of the rule)
      return r36lm_run_flat(c);
    }
    if (c.family == kL2Solver) return r28libs2_run_solver(c, fresh_out);
    if (c.op == kL2SpKeep) {   // (round 36 part W7, patch 0186)
      *fresh_out = true;
      return r36sk_run(c);
    }
    if (c.op == kL2SpGemm) {   // (round 36 part J5)
      *fresh_out = true;
      return r36lm_run_spgemm(c);
    }
    if (c.family == kL2Sparse) return r28libs2_run_sparse(c, fresh_out);
    if (c.card_cfg && r36cp_run(c, fresh_out)) return 0;   // (round 36 part N6, patch 0178: the configuration the program chose; else the older call)
    const uint64_t key = ((c.plan_key ? c.plan_key : lib2_plan_key(c)) & 0x0fffffffffffffffull) | static_cast<uint64_t>(c.family) << 60;
    auto it = r28libs2_plans.find(key);
    const bool fresh = it == r28libs2_plans.end();
    *fresh_out = fresh;
    if (fresh) {
      it = r28libs2_plans.emplace(key, R28Libs2Plan{}).first;   // (patch 0190: r36pc_touch bounds them)
      it->second.key = key;
      ++r28libs2_ks[c.family].plans;
    }
    R28Libs2Plan& p = it->second;
    r36pc_touch(p);
    if (!fresh && !p.ok) return 9;   // (the library refused this shape before)
    if (fresh) p.filter_slot = c.family == kL2Conv ? (c.op == kL2ConvFilter ? 2 : 1) : -1;
    int r;
    switch (c.family) {
      case kL2Conv: r = r28libs2_run_conv(c, p, fresh); break;
      case kL2Norm: r = r28libs2_run_norm(c, p, fresh); break;
      case kL2Fft: r = r28libs2_run_fft(c, p, fresh); break;
      case kL2Dnn: r = c.op >= kL2Ctc ? r36lm_run_dnn(c, p, fresh) : r36lm_run_rnn(c, p, fresh); break;   // (round 36 part J5)
      default: r = 9; break;
    }
    if (fresh) {
      p.ok = r == 0;
      if (r) r28libs2_plan_free(c.family, p);
    }
    return r;
  }

  int r28libs2_call(MemoryManager& mem, const Lib2Call& c) {
    InternalScope internal;
    R30LibqCall r30q(*this, mem, r30libq_queues_lib2, r37ls::queue_family(c, r36cm::queue_family(c, r36cm::parts().queue && !g_r36h), r37ls::on() && !g_r36h), r28libs2_sw.verify);   // (r36cm: round 36 part V7, patch 0185)
      // (round 30 part F, patch 0105: whether this call is queued behind the launches, VGPU_HOST_GPU_LIBQ)
    const int fam = c.family;
    R28Libs2Ks& ks2 = r28libs2_ks[fam];
    const auto refuse = [&](const char* why) {
      ++ks2.refused;
      if (logging()) std::fprintf(stderr, "host_gpu: %s call (op %d, %.3g work) stays on the host: %s\n", lib2_family_name(fam), c.op, c.work, why);
      return -1;
    };
    if (dead || verify || !resident || mode != Mode::Turbo) return refuse("the mode is off");
    if (!keeping()) return refuse("no write watch on this machine");
    if (start_failed) return refuse("the driver did not start");
    if (c.regions.empty() || lib_regions_clash(c.regions)) return refuse("a result overlaps an operand");
    if (const char* blocker = mem.card_blocker(vmm)) return refuse(blocker);
    const LayoutCache& lay = synced_layout(mem, vmm);
    if (r37ls_by_operands(mem)) {   // (as lib_call: what the card alone holds comes back first; round 37 part H, patch 0202)
      r28settle_enter(mem, c.regions, r28libs2_sw.verify, lib2_family_name(fam));   // (round 28 part W, patch 0079: `settle(); reset_for_simulator();` unless VGPU_HOST_GPU_SETTLE2=1)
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
    const RatePath path = r28libs2_path(fam);
    if (r28libs2_sw.verify && (c.must || (c.op == kL2RnnForward && c.i[r36lm::kPass] == 1))) return refuse("a verify run");   // (round 36 part J5: two layouts of the reserve space)
    if (!c.must && c.op < kL2SpGemm && !r28libs2_sw.force && !r28libs2_sw.verify && !r28torchk_no_rule(mem) && lib_choose(r28libs2_book(fam), path, c.rows, c.work, push_again, push_first, r28libs2_sw.ceiling[fam]) != RatePick::Card) {
      ++ks2.cost;
      if (logging())
        std::fprintf(stderr, "host_gpu: %s call (op %d, %.3g work) stays on the host by the measured rule: %.2f MiB to push again, %.2f MiB for the first time\n",
                     lib2_family_name(fam), c.op, c.work, push_again / 1048576.0, push_first / 1048576.0);
      return 0;
    }
    if (!await_start()) return refuse("the driver did not start");
    r30libq_settle();   // (round 30 part F: `settle();` unless the call is queued)
    api.cuCtxSetCurrent(ctx);
    r26_thread_enter();
    if (!r28libs2_load(fam)) return refuse("the card's library is not loaded");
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
      ++r28libs2_failed;
      dead = true;
      if (!quiet()) std::fprintf(stderr, "host_gpu: %s: mode off, the host computes it\n", why);
      return -1;
    };
    // Push (as lib_call: each chunk marked before its bytes are read).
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
          if (s.k->state[ch] == Keep::kNever) ks2.first += chunk_len(*s.a, ch);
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
    ks2.pushed += static_cast<double>(pushed);
    const auto k0 = std::chrono::steady_clock::now();
    bool fresh = false;
    const int st = r28libs2_run(c, &fresh);
    CUresult r = r30libq_wait(lib2_family_name(fam), true);   // (round 30 part F: `api.cuCtxSynchronize()` unless the call is queued: then the next settle waits for it)
    const double lib_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - k0).count();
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
      ++ks2.lib_refused;
      if (logging()) std::fprintf(stderr, "host_gpu: the card's %s library refused a call (op %d, status %d): the host computes it\n", lib2_family_name(fam), c.op, st);
      return -1;
    }
    // Pull.
    LibPending& pend = r28libs2_pending();
    pend = LibPending{};
    std::vector<uint8_t>& buf = pull_buf;
    for (Span& s : spans) {
      if (!s.r->write || r28settle_stays(mem, *s.a, s.first, s.last, s.r->span(), &pull)) continue;   // (round 28 part W: a result that stays on the card)
      const uint64_t span = s.r->span();
      std::vector<uint8_t>& out = r28libs2_sw.verify ? pend.bytes.emplace_back() : buf;
      out.resize(span);
      if (api.cuMemcpyDtoH(out.data(), s.r->addr, span)) {
        lapse_written();
        return broken("reading a result from the card failed");
      }
      ks2.pulled += static_cast<double>(span);
      if (r28libs2_sw.verify) {
        pend.regs.push_back(*s.r);
        continue;
      }
      release_chunks(*s.a, s.first, s.last - s.first + 1);
      lib_deliver(mem, *s.r, out.data());
    }
    lapse_written();
    stats.pulled_bytes += static_cast<uint64_t>(pull);
    const double all_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!fresh && !r30libq_now) r28libs2_book(fam).note_card(path, c.rows, c.work, lib_s);   // (a shape's first call carries the library's one-time work: not a sample)
    r28libs2_book(fam).move_note(static_cast<double>(pushed), std::chrono::duration<double>(k0 - t0).count());
    ks2.lib_s += lib_s;
    ks2.s += all_s;
    stats.card_seconds += all_s;
    if (logging())
      std::fprintf(stderr, "host_gpu: %s call (op %d, %.3g work) on the card%s: %.2f MiB pushed, %.2f MiB back, %.3f ms (library %.3f ms)\n", lib2_family_name(fam), c.op, c.work,
                   r28libs2_sw.verify ? " (verify)" : "", pushed / 1048576.0, pull / 1048576.0, all_s * 1e3, lib_s * 1e3);
    if (r28libs2_sw.verify) {
      pend.on = true;
      ++ks2.verified;
      return 2;
    }
    ++ks2.card;
    return 1;
  }

  // After the shim's host path for a call r28libs2_call answered 0 (its time, for the measured rule) or 2 (verify: the simulator's result against the card's).
  void r28libs2_done(MemoryManager& mem, int code, int family, int64_t rows, double work, double seconds) {
    if (family < 0 || family >= kL2Families) return;
    if (code == 0) {
      r28libs2_book(family).note_host(r28libs2_path(family), rows, work, seconds);
      r28libs2_ks[family].host_s += seconds;
      return;
    }
    LibPending& pend = r28libs2_pending();
    if (code != 2 || !pend.on) return;
    pend.on = false;
    LibVerify v;
    v.calls = 1;
    std::vector<uint8_t> sim;
    for (size_t i = 0; i < pend.regs.size(); ++i) {
      const LibRegion& r = pend.regs[i];
      sim.resize(r.span());
      mem.read(r.addr, sim.data(), r.span());
      lib_compare(r.type, pend.bytes[i].data(), sim.data(), r.span(), v);
    }
    v.calls_differing = v.diff_bytes ? 1 : 0;
    if (logging() || v.wrong)
      std::fprintf(stderr, "host_gpu_libs2_verify: %s call %llu (%.3g work): %llu of %llu elements differ, %llu bytes, worst relative %.3g, worst absolute %.3g, wrong %llu\n",
                   lib2_family_name(family), static_cast<unsigned long long>(r28libs2_verify_total[family].calls + 1), work, static_cast<unsigned long long>(v.diff_elems),
                   static_cast<unsigned long long>(v.elems), static_cast<unsigned long long>(v.diff_bytes), v.worst_rel, v.worst_abs, static_cast<unsigned long long>(v.wrong));
    r28libs2_verify_total[family].add(v);
    pend = LibPending{};
  }

  void r28libs2_summary() const {
    if (!r28libs2_sw.on) return;
    r35lp_summary();
    r36lm_summary();   // (round 36 part J5)
    r36cp_summary();
    if (r36pc_most) std::fprintf(stderr, "host_gpu_plancache: keep=%zu shapes=%zu most=%llu evicted=%llu fft_mib=%.1f most_fft_mib=%.1f\n", r36pc::kept(), r36pc_use.size(), static_cast<unsigned long long>(r36pc_most),
                                 static_cast<unsigned long long>(r36pc_evicted), static_cast<double>(r36pc_fft) / 1048576.0, static_cast<double>(r36pc_most_fft) / 1048576.0);
    const auto ull = [](uint64_t x) { return static_cast<unsigned long long>(x); };
    for (int f = 0; f < kL2Families; ++f) {
      const R28Libs2Ks& k = r28libs2_ks[f];
      if (!r28libs2_tried[f] && !k.card && !k.cost && !k.refused && !k.verified) continue;
      std::fprintf(stderr,
                   "host_gpu_libs2: family=%s on=%d loaded=%d dir=%s card=%llu host_by_rule=%llu refused=%llu lib_refused=%llu verified=%llu plans=%llu pushed_mib=%.1f first_mib=%.1f "
                   "pulled_mib=%.1f card_s=%.6f lib_s=%.6f host_s=%.6f load_s=%.6f%s%s\n",
                   lib2_family_name(f), r28libs2_sw.family[f] ? 1 : 0, r28libs2_ok[f] ? 1 : 0, r28libs2_dir[f].empty() ? "-" : r28libs2_dir[f].c_str(), ull(k.card), ull(k.cost),
                   ull(k.refused), ull(k.lib_refused), ull(k.verified), ull(k.plans), k.pushed / 1048576.0, k.first / 1048576.0, k.pulled / 1048576.0, k.s, k.lib_s, k.host_s, k.load_s,
                   r28libs2_why[f].empty() ? "" : " why=", r28libs2_why[f].c_str());
      if (r28libs2_sw.verify) {
        const LibVerify& v = r28libs2_verify_total[f];
        std::fprintf(stderr,
                     "host_gpu_libs2_verify: family=%s calls=%llu calls_differing=%llu elements=%llu differing=%llu differing_bytes=%llu worst_rel=%.6g mean_rel_of_differing=%.6g "
                     "worst_abs=%.6g wrong=%llu\n",
                     lib2_family_name(f), ull(v.calls), ull(v.calls_differing), ull(v.elems), ull(v.diff_elems), ull(v.diff_bytes), v.worst_rel,
                     v.diff_elems ? v.sum_rel / static_cast<double>(v.diff_elems) : 0.0, v.worst_abs, ull(v.wrong));
      }
    }
    std::fprintf(stderr, "host_gpu_libs2: on=1 verify=%d force=%d failed=%llu small=%llu\n", r28libs2_sw.verify ? 1 : 0, r28libs2_sw.force ? 1 : 0, ull(r28libs2_failed), ull(r28libs2_small));
    bool any = false;
    for (int f = 0; f < kL2Families; ++f) any = any || r28libs2_ok[f];
    std::lock_guard<std::mutex> g(g_r26_ns_mu);
    if (any && g_r26_ns_key_create) std::fprintf(stderr, "host_gpu_nskeys: inside=%d %s\n", r26_ns_keys_ok() ? 1 : 0, r28_ns_keys_text().c_str());   // (round 36, patch 0168)
  }
