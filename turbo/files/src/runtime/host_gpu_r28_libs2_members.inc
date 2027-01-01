  // ---- round 28 part Q (patch 0073, docs/libs2-r28.md): the card's cuDNN, cuFFT, cuSOLVER and cuSPARSE for the library shims' calls -------------------
  //
  // A shim fills a Lib2Call (vgpu/host_gpu_r28_libs2.hpp) and asks r28libs2_call. The flow is patch 0061's lib_call: the read regions are brought to the
  // card's window of the simulator's addresses (kept chunks are not copied again), the call runs in the real library on those addresses, and the written
  // regions come back to the simulator's memory through lib_deliver. Codes as lib_call: 1 done; 0 the measured rule keeps it on the host (the shim times
  // its host path: r28libs2_done); 2 verify (the card computed it, the shim computes it too and r28libs2_done compares); -1 refused, nothing was changed.
  // OFF unless VGPU_HOST_GPU_LIBS2=1. The libraries are loaded into the driver's namespace next to 0061's cuBLAS (which cuDNN and cuSOLVER need), each
  // family the first time a call of it gets this far.
  Lib2Switches r28libs2_sw = lib2_switches([](const char* n) -> const char* { return std::getenv(n); });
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
  };
  std::unordered_map<uint64_t, R28Libs2Plan> r28libs2_plans;
  bool r28libs2_tried[kL2Families] = {false, false, false, false, false}, r28libs2_ok[kL2Families] = {false, false, false, false, false};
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
    return lib2_mapped_dir(maps, "libtorch_cuda.so");
  }

  // Loads a family's library into the driver's namespace and finds its functions (mu held, context current, 0061's cuBLAS loaded). Once per family.
  bool r28libs2_load(int family) {
    if (r28libs2_tried[family]) return r28libs2_ok[family];
    const auto t0 = std::chrono::steady_clock::now();
    const auto done = [&](bool ok, const std::string& why) {
      const int twin = family == kL2Conv ? kL2Norm : family == kL2Norm ? kL2Conv : -1;   // (cuDNN: one library, two families)
      for (int f : {family, twin}) {
        if (f < 0) continue;
        r28libs2_tried[f] = true;
        r28libs2_ok[f] = ok;
        r28libs2_why[f] = why;
        r28libs2_dir[f] = r28libs2_dir[family];
      }
      r28libs2_ks[family].load_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (!ok && (logging() || !quiet()))
        std::fprintf(stderr, "host_gpu: the card's %s library is not used (%s): its calls go as before\n", lib2_family_name(family), why.c_str());
      return ok;
    };
    if (!libs_load()) return done(false, "the card's cuBLAS is not loaded: " + libs_why);
    Lmid_t ns = 0;
    if (dlinfo(api.lib, RTLD_DI_LMID, &ns)) return done(false, "dlinfo failed");
    const std::vector<Lib2File> files = lib2_files(family);
    void* last = nullptr;
    void* by_name[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    std::string tried;
    for (const std::string& dir : lib2_dirs(std::getenv("VGPU_HOST_GPU_LIBS2_DIR"), std::getenv("VGPU_HOST_GPU_LIBS_DIR"), libs_dir, r28libs2_torch_lib(), std::getenv("CUDA_HOME"))) {
      bool all = true;
      for (const Lib2File& f : files)
        if (f.need && access((dir + "/" + f.name).c_str(), R_OK)) all = false;
      if (!all) continue;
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
    api.cuCtxSetCurrent(ctx);
    if (family == kL2Conv || family == kL2Norm) {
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
    return done(true, "");
  }

  // The workspace, at least `bytes` (0 when the card has no memory for it).
  CUdeviceptr r28libs2_workspace(size_t bytes) {
    if (bytes <= r28libs2_ws_bytes) return r28libs2_ws;
    const size_t want = std::max<size_t>(bytes, std::max<size_t>(r28libs2_ws_bytes * 2, 8u << 20));
    CUdeviceptr p = 0;
    if (api.cuMemAlloc(&p, want)) return 0;
    if (r28libs2_ws && lf.mem_free) lf.mem_free(r28libs2_ws);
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
    if (c.op == kL2ConvFwd) return d.fwd(r28libs2_cudnn, al, p.desc[0], vp(c.t[0].addr), p.desc[1], vp(c.t[1].addr), p.conv, p.algo, w, p.ws, be, p.desc[2], vp(c.t[2].addr));
    if (c.op == kL2ConvData) return d.data(r28libs2_cudnn, al, p.desc[1], vp(c.t[1].addr), p.desc[0], vp(c.t[0].addr), p.conv, p.algo, w, p.ws, be, p.desc[2], vp(c.t[2].addr));
    return d.filter(r28libs2_cudnn, al, p.desc[0], vp(c.t[0].addr), p.desc[1], vp(c.t[1].addr), p.conv, p.algo, w, p.ws, be, p.desc[2], vp(c.t[2].addr));
  }

  int r28libs2_run_norm(const Lib2Call& c, R28Libs2Plan& p, bool fresh) {
    R28Libs2Dnn& d = r28libs2_dnn;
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
      if (int r = f.plan_many(p.fft, rank, n, advanced ? ie : nullptr, c.i[4], c.i[5], advanced ? oe : nullptr, c.i[6], c.i[7], static_cast<int>(c.i[1]), c.i[3], &work)) return r;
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
    if (family == kL2Conv || family == kL2Norm) {
      for (int k = 0; k < 8; ++k) {
        if (!p.desc[k]) continue;
        if (k == p.filter_slot) r28libs2_dnn.filter_destroy(p.desc[k]);
        else r28libs2_dnn.tensor_destroy(p.desc[k]);
        p.desc[k] = nullptr;
      }
      if (p.conv) r28libs2_dnn.conv_destroy(p.conv);
      p.conv = nullptr;
    } else if (family == kL2Fft && p.fft >= 0) {
      r28libs2_fft.destroy(p.fft);
      p.fft = -1;
    }
  }

  // Runs the call's library work on the card (context current, operands there). 0: done.
  int r28libs2_run(const Lib2Call& c, bool* fresh_out) {
    if (c.family == kL2Solver) return r28libs2_run_solver(c, fresh_out);
    if (c.family == kL2Sparse) return r28libs2_run_sparse(c, fresh_out);
    const uint64_t key = (lib2_plan_key(c) & 0x0fffffffffffffffull) | static_cast<uint64_t>(c.family) << 60;
    auto it = r28libs2_plans.find(key);
    const bool fresh = it == r28libs2_plans.end();
    *fresh_out = fresh;
    if (fresh) {
      if (r28libs2_plans.size() >= 4096) {   // (a program with no end of shapes: start again rather than grow)
        for (auto& [k, p] : r28libs2_plans) r28libs2_plan_free(static_cast<int>(k >> 60), p);
        r28libs2_plans.clear();
      }
      it = r28libs2_plans.emplace(key, R28Libs2Plan{}).first;
      ++r28libs2_ks[c.family].plans;
    }
    R28Libs2Plan& p = it->second;
    if (!fresh && !p.ok) return 9;   // (the library refused this shape before)
    if (fresh) p.filter_slot = c.family == kL2Conv ? (c.op == kL2ConvFilter ? 2 : 1) : -1;
    int r;
    switch (c.family) {
      case kL2Conv: r = r28libs2_run_conv(c, p, fresh); break;
      case kL2Norm: r = r28libs2_run_norm(c, p, fresh); break;
      case kL2Fft: r = r28libs2_run_fft(c, p, fresh); break;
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
    if (mem.card_resident_count().load(std::memory_order_relaxed) > 0) {   // (as lib_call: what the card alone holds comes back first)
      settle();
      reset_for_simulator();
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
        if (s.k->state[ch] == Keep::kKept) continue;
        (s.k->state[ch] == Keep::kNever ? push_first : push_again) += chunk_len(*s.a, ch);
      }
    }
    const RatePath path = static_cast<RatePath>(fam);
    if (!r28libs2_sw.force && !r28libs2_sw.verify && lib_choose(r28libs2_rates, path, c.rows, c.work, push_again, push_first, r28libs2_sw.ceiling[fam]) != RatePick::Card) {
      ++ks2.cost;
      if (logging())
        std::fprintf(stderr, "host_gpu: %s call (op %d, %.3g work) stays on the host by the measured rule: %.2f MiB to push again, %.2f MiB for the first time\n",
                     lib2_family_name(fam), c.op, c.work, push_again / 1048576.0, push_first / 1048576.0);
      return 0;
    }
    if (!await_start()) return refuse("the driver did not start");
    settle();
    api.cuCtxSetCurrent(ctx);
    r26_thread_enter();
    if (!r28libs2_load(fam)) return refuse("the card's library is not loaded");
    const uint64_t base = mem.va_base();
    const bool sparse_window = vmm && mem.reserved_ranges() != 0;
    if (!sparse_window && lay.hi > base && limits.memory_total && lay.hi - base > limits.memory_total) return refuse("the live memory does not fit the card");
    bool backed = true;
    if (sparse_window) {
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
        if (s.k->state[ch] != Keep::kKept) need.push_back(ch);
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
    ks2.pushed += static_cast<double>(pushed);
    const auto k0 = std::chrono::steady_clock::now();
    bool fresh = false;
    const int st = r28libs2_run(c, &fresh);
    CUresult r = api.cuCtxSynchronize();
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
      if (!s.r->write) continue;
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
    if (!fresh) r28libs2_rates.note_card(path, c.rows, c.work, lib_s);   // (a shape's first call carries the library's one-time work: not a sample)
    r28libs2_rates.move_note(static_cast<double>(pushed), std::chrono::duration<double>(k0 - t0).count());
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
      r28libs2_rates.note_host(static_cast<RatePath>(family), rows, work, seconds);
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
  }
