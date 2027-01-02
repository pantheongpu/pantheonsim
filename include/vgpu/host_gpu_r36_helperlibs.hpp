// Round 36 wave 4 part G4 (patch 0170, docs/helperlibs-r36.md): VGPU_HOST_GPU_HELPER_LIBS, the card's cuBLAS and cuDNN kept loaded in patch 0158's helper. Off
// unless set, and only with VGPU_HOST_GPU_HELPER=1.
//
// What patch 0061 does in a program's own process (loads the card's cuBLAS and cuBLASLt, makes their handles, runs a LibCall on the card's window of the
// simulator's addresses) is here a class of its own, r36hl::Blas, over a table of library functions. The helper holds one for its life, so that the
// libraries, the handles and the kernels cuBLAS has loaded stay for the next program; a program whose helper is gone makes one on its own driver
// (r36h::Client::lib), so the call that was lost, and those after it, give the same bits. A LibCall crosses the shared memory as a flat text (encode, decode).
//
// What a program leaves behind in it: nothing it can see. The call carries everything (operations, types, scalars, math mode, descriptor attributes,
// layouts, addresses); the math mode is set again when it differs; matmul descriptors live for one call; the stream is the context's null stream and the
// pointer mode is host, always; the workspace (32 MiB) and the pointer lists' memory are the helper's own and written before they are read.
// No CUDA header, no simulator: tests/unit/test_turbo_helper_r36.cpp runs it on fake libraries.
#pragma once

#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "vgpu/host_gpu_r26_libs.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r28_libs2.hpp"
#include "vgpu/host_gpu_r29_prefill4.hpp"

namespace vgpu::hostgpu::r36hl {

using u64 = unsigned long long;

inline bool on_value(const char* v) { return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0; }
// (the caller asks r36h::on() too)
inline bool on() { return on_value(r28_env("VGPU_HOST_GPU_HELPER_LIBS")); }
// A program that made so many launches that it left the helper (kLongProgram) is better off without it from the start: it would lose the card graphs and the
// pass-through till then, and start its own driver in mid-run. An empty file in the helper's directory, named by the program's command line, says so to its
// next run. Wrong, it costs time only.
inline std::string long_mark(const std::string& dir, const std::string& cmdline) {
  uint64_t h = 1469598103934665603ull;   // FNV-1a
  for (unsigned char c : cmdline) h = (h ^ c) * 1099511628211ull;
  char b[32];
  std::snprintf(b, sizeof b, "/long-%016llx", static_cast<unsigned long long>(h));
  return dir + b;
}
inline std::string own_cmdline() {
  std::string s;
  if (std::FILE* f = std::fopen("/proc/self/cmdline", "re")) {
    char b[4096];
    for (size_t n; (n = std::fread(b, 1, sizeof b, f)) > 0;) s.append(b, n);
    std::fclose(f);
  }
  return s;
}
inline bool is_long(const std::string& mark) { return ::access(mark.c_str(), F_OK) == 0; }
inline void mark_long(const std::string& mark) {
  const int fd = ::open(mark.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
  if (fd >= 0) ::close(fd);
}
// The libraries read their own variables (CUBLAS_WORKSPACE_CONFIG, CUBLASLT_LOG_LEVEL, ...), and the helper has none of the program's: such a program
// uses its own.
inline bool own_settings(char** env) {
  for (char** e = env; e && *e; ++e)
    if (std::strncmp(*e, "CUBLAS", 6) == 0 || (std::strncmp(*e, "CUDNN_", 6) == 0 && std::strncmp(*e, "CUDNN_FRONTEND_", 15) != 0)) return true;   // (FRONTEND: read by headers in the program)
  return false;
}

// ---- a call as bytes --------------------------------------------------------------------------------------------------------------------------------

struct Call {   // (LibCall::r29 points at `trsm`)
  LibCall c;
  r29p4::R29Trsm trsm;
};
class Out {
 public:
  std::vector<uint8_t> b;
  template <class T>
  void put(T v) {
    static_assert(std::is_arithmetic_v<T>);
    const size_t at = b.size();
    b.resize(at + sizeof v);
    std::memcpy(b.data() + at, &v, sizeof v);
  }
  void bytes(const void* p, size_t n) { b.insert(b.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n); }
  void list(const std::vector<uint64_t>& v) {
    put<uint64_t>(v.size());
    bytes(v.data(), 8 * v.size());
  }
};
class In {
 public:
  In(const uint8_t* p, size_t n) : p_(p), left_(n) {}
  bool ok = true;
  template <class T>
  void get(T& v) {
    bytes(&v, sizeof v);
  }
  void bytes(void* out, size_t n) {
    if (!ok || n > left_) return void(ok = false);
    if (n) std::memcpy(out, p_, n);
    p_ += n, left_ -= n;
  }
  // A count of things of `each` bytes, no more than are left.
  size_t count(size_t each) {
    uint64_t n = 0;
    get(n);
    if (n > left_ / each) ok = false;
    return ok ? static_cast<size_t>(n) : 0;
  }
  void list(std::vector<uint64_t>& v) {
    v.resize(count(8));
    bytes(v.data(), 8 * v.size());
  }
  bool end() const { return ok && left_ == 0; }

 private:
  const uint8_t* p_;
  size_t left_;
};

// (one list of the fields for both directions: S is Out or In; what Out writes is const)
template <class S, class T>
void layout_io(S& s, T& l) {
  const auto f = [&](auto& v) {
    if constexpr (std::is_same_v<S, Out>) s.put(v);
    else s.get(v);
  };
  f(l.type), f(l.rows), f(l.cols), f(l.ld), f(l.batch), f(l.stride), f(l.order);
}
template <class S, class C>
void call_io(S& s, C& c, size_t n_gemms) {
  const auto f = [&](auto& v) {
    if constexpr (std::is_same_v<S, Out>) s.put(v);
    else s.get(v);
  };
  f(c.math_mode), f(c.ws);
  for (size_t i = 0; i < n_gemms && i < c.gemms.size(); ++i) {
    auto& g = c.gemms[i];
    f(g.ta), f(g.tb), f(g.m), f(g.n), f(g.k), f(g.atype), f(g.btype), f(g.ctype), f(g.compute), f(g.algo), f(g.alpha), f(g.beta);
    f(g.a), f(g.b), f(g.c), f(g.lda), f(g.ldb), f(g.ldc), f(g.sa), f(g.sb), f(g.sc), f(g.batch);
    s.list(g.pa), s.list(g.pb), s.list(g.pc);
  }
}
template <class S, class L>
void lt_io(S& s, L& t) {
  const auto f = [&](auto& v) {
    if constexpr (std::is_same_v<S, Out>) s.put(v);
    else s.get(v);
  };
  f(t.choice.how), f(t.choice.ws);   // (round 36, patch 0189)
  f(t.compute), f(t.scale), f(t.device_scalars), f(t.alpha_dev), f(t.beta_dev), f(t.a), f(t.b), f(t.c), f(t.d);
  s.bytes(t.alpha, sizeof t.alpha), s.bytes(t.beta, sizeof t.beta);
  for (auto* l : {&t.la, &t.lb, &t.lc, &t.ld}) layout_io(s, *l);
}
// (round 36, patch 0189) A list of attributes.
inline void attrs_io(Out& o, const r36ls::Attrs& a) {
  o.put<uint64_t>(a.size());
  for (const auto& [attr, bytes] : a) {
    o.put(attr);
    o.put<uint64_t>(bytes.size());
    o.bytes(bytes.data(), bytes.size());
  }
}
inline void attrs_io(In& in, r36ls::Attrs& a) {
  a.resize(in.count(12));
  for (auto& [attr, bytes] : a) {
    in.get(attr);
    bytes.resize(in.count(1));
    in.bytes(bytes.data(), bytes.size());
  }
}
template <class S, class T>
void trsm_io(S& s, T& t) {
  const auto f = [&](auto& v) {
    if constexpr (std::is_same_v<S, Out>) s.put(v);
    else s.get(v);
  };
  f(t.side), f(t.uplo), f(t.trans), f(t.diag), f(t.m), f(t.n), f(t.lda), f(t.ldb), f(t.type), f(t.alpha), f(t.a), f(t.b);
  s.list(t.pa), s.list(t.pb);
}

// Patch 0073's calls: convolutions and batch normalizations of cuDNN. Told from a LibCall by their first word.
constexpr int32_t kDnnKind = 100;
inline bool encode(const Lib2Call& c, std::vector<uint8_t>* out) {
  if (c.family != kL2Conv && c.family != kL2Norm) return false;
  Out o;
  o.put(kDnnKind);
  o.put(c.family), o.put(c.op);
  o.put<uint64_t>(c.i.size());
  o.bytes(c.i.data(), 8 * c.i.size());
  o.put<uint64_t>(c.d.size());
  o.bytes(c.d.data(), 8 * c.d.size());
  o.put<uint64_t>(c.t.size());
  for (const Lib2Tensor& t : c.t) {
    o.put(t.addr), o.put(t.type), o.put(t.comps), o.put(t.rank);
    o.bytes(t.dims, sizeof t.dims), o.bytes(t.strides, sizeof t.strides);
  }
  *out = std::move(o.b);
  return true;
}
inline bool decode(const uint8_t* p, size_t n, Lib2Call* c) {
  In in(p, n);
  int32_t kind = 0;
  in.get(kind), in.get(c->family), in.get(c->op);
  if (kind != kDnnKind || (c->family != kL2Conv && c->family != kL2Norm)) return false;
  c->i.resize(in.count(8));
  in.bytes(c->i.data(), 8 * c->i.size());
  c->d.resize(in.count(8));
  in.bytes(c->d.data(), 8 * c->d.size());
  c->t.resize(in.count(8 + 3 * 4 + 16 * kL2MaxRank));
  for (Lib2Tensor& t : c->t) {
    in.get(t.addr), in.get(t.type), in.get(t.comps), in.get(t.rank);
    in.bytes(t.dims, sizeof t.dims), in.bytes(t.strides, sizeof t.strides);
    if (t.rank < 0 || t.rank > kL2MaxRank) return false;
  }
  return in.end();
}
inline int32_t kind_of(const uint8_t* p, size_t n) {
  int32_t k = 0;
  if (n >= sizeof k) std::memcpy(&k, p, sizeof k);
  return k;
}

// Only what running the call needs (not its regions, nor the measured rule's fields). False: a call this cannot carry.
inline bool encode(const LibCall& c, std::vector<uint8_t>* out) {
  Out o;
  o.put(c.kind);
  if (c.kind == LibCall::kGemm) {
    o.put<uint64_t>(c.gemms.size());
    call_io(o, c, c.gemms.size());
  } else if (c.kind == LibCall::kLt) {
    lt_io(o, c.lt);
    attrs_io(o, c.lt.attrs), attrs_io(o, c.lt.choice.prefs);
  } else if (c.kind == LibCall::kTrsm && c.r29) {
    o.put(c.ws);   // (round 36, patch 0189)
    trsm_io(o, *static_cast<const r29p4::R29Trsm*>(c.r29));
  } else {
    return false;
  }
  *out = std::move(o.b);
  return true;
}
inline bool decode(const uint8_t* p, size_t n, Call* out) {
  In in(p, n);
  LibCall& c = out->c;
  in.get(c.kind);
  if (c.kind == LibCall::kGemm) {
    c.gemms.resize(in.count(100));   // (a product takes more bytes than that)
    call_io(in, c, c.gemms.size());
    for (const LibGemm& g : c.gemms)
      if (g.pb.size() != g.pa.size() || g.pc.size() != g.pa.size()) return false;
  } else if (c.kind == LibCall::kLt) {
    lt_io(in, c.lt);
    attrs_io(in, c.lt.attrs), attrs_io(in, c.lt.choice.prefs);
  } else if (c.kind == LibCall::kTrsm) {
    in.get(c.ws);
    trsm_io(in, out->trsm);
    if (out->trsm.pb.size() != out->trsm.pa.size()) return false;
    c.r29 = &out->trsm;
  } else {
    return false;
  }
  return in.end();
}

// ---- the libraries ----------------------------------------------------------------------------------------------------------------------------------

struct LtHeuristic {   // cublasLtMatmulHeuristicResult_t (cublasLt.h)
  uint64_t algo[8];
  size_t workspace;
  int state;
  float waves;
  int reserved[4];
};
#define VGPU_R36HL_BLAS(X)                                                                                                                                             \
  X(create, "cublasCreate_v2", (void**))                                                                                                                               \
  X(set_math, "cublasSetMathMode", (void*, int))                                                                                                                       \
  X(set_pointer, "cublasSetPointerMode_v2", (void*, int))                                                                                                              \
  X(set_ws, "cublasSetWorkspace_v2", (void*, void*, size_t))                                                                                                           \
  X(gemm, "cublasGemmEx", (void*, int, int, int, int, int, const void*, const void*, int, int, const void*, int, int, const void*, void*, int, int, int, int))         \
  X(gemm_strided, "cublasGemmStridedBatchedEx", (void*, int, int, int, int, int, const void*, const void*, int, int, long long, const void*, int, int, long long,      \
                                                 const void*, void*, int, int, long long, int, int, int))                                                              \
  X(gemm_batched, "cublasGemmBatchedEx", (void*, int, int, int, int, int, const void*, const void* const*, int, int, const void* const*, int, int, const void*,        \
                                          void* const*, int, int, int, int, int))                                                                                      \
  X(strsm, "cublasStrsm_v2", (void*, int, int, int, int, int, int, const float*, const float*, int, float*, int))                                                      \
  X(dtrsm, "cublasDtrsm_v2", (void*, int, int, int, int, int, int, const double*, const double*, int, double*, int))                                                   \
  X(strsm_batched, "cublasStrsmBatched", (void*, int, int, int, int, int, int, const float*, const float* const*, int, float* const*, int, int))                       \
  X(dtrsm_batched, "cublasDtrsmBatched", (void*, int, int, int, int, int, int, const double*, const double* const*, int, double* const*, int, int))
#define VGPU_R36HL_LT(X)                                                                                                                                               \
  X(lt_create, "cublasLtCreate", (void**))                                                                                                                             \
  X(desc_create, "cublasLtMatmulDescCreate", (void**, int, int))                                                                                                       \
  X(desc_set, "cublasLtMatmulDescSetAttribute", (void*, int, const void*, size_t))                                                                                     \
  X(desc_destroy, "cublasLtMatmulDescDestroy", (void*))                                                                                                                \
  X(layout_create, "cublasLtMatrixLayoutCreate", (void**, int, uint64_t, uint64_t, int64_t))                                                                           \
  X(layout_set, "cublasLtMatrixLayoutSetAttribute", (void*, int, const void*, size_t))                                                                                 \
  X(layout_destroy, "cublasLtMatrixLayoutDestroy", (void*))                                                                                                            \
  X(pref_create, "cublasLtMatmulPreferenceCreate", (void**))                                                                                                           \
  X(pref_set, "cublasLtMatmulPreferenceSetAttribute", (void*, int, const void*, size_t))                                                                               \
  X(pref_destroy, "cublasLtMatmulPreferenceDestroy", (void*))                                                                                                          \
  X(heuristic, "cublasLtMatmulAlgoGetHeuristic", (void*, void*, void*, void*, void*, void*, void*, int, void*, int*))                                                  \
  X(matmul, "cublasLtMatmul", (void*, void*, const void*, const void*, void*, const void*, void*, const void*, const void*, void*, void*, void*, const void*, void*,   \
                               size_t, void*))
#define VGPU_R36HL_DNN(X)                                                                                                                                              \
  X(create, "cudnnCreate", (void**))                                                                                                                                   \
  X(tensor_create, "cudnnCreateTensorDescriptor", (void**))                                                                                                            \
  X(tensor_set, "cudnnSetTensorNdDescriptor", (void*, int, int, const int*, const int*))                                                                               \
  X(tensor_destroy, "cudnnDestroyTensorDescriptor", (void*))                                                                                                           \
  X(filter_create, "cudnnCreateFilterDescriptor", (void**))                                                                                                            \
  X(filter_set, "cudnnSetFilterNdDescriptor", (void*, int, int, int, const int*))                                                                                      \
  X(filter_destroy, "cudnnDestroyFilterDescriptor", (void*))                                                                                                           \
  X(conv_create, "cudnnCreateConvolutionDescriptor", (void**))                                                                                                         \
  X(conv_set, "cudnnSetConvolutionNdDescriptor", (void*, int, const int*, const int*, const int*, int, int))                                                           \
  X(conv_groups, "cudnnSetConvolutionGroupCount", (void*, int))                                                                                                        \
  X(conv_math, "cudnnSetConvolutionMathType", (void*, int))                                                                                                            \
  X(conv_destroy, "cudnnDestroyConvolutionDescriptor", (void*))                                                                                                        \
  X(fwd_algo, "cudnnGetConvolutionForwardAlgorithm_v7", (void*, void*, void*, void*, void*, int, int*, void*))                                                         \
  X(data_algo, "cudnnGetConvolutionBackwardDataAlgorithm_v7", (void*, void*, void*, void*, void*, int, int*, void*))                                                   \
  X(filter_algo, "cudnnGetConvolutionBackwardFilterAlgorithm_v7", (void*, void*, void*, void*, void*, int, int*, void*))                                               \
  X(fwd, "cudnnConvolutionForward", (void*, const void*, void*, const void*, void*, const void*, void*, int, void*, size_t, const void*, void*, void*))                \
  X(data, "cudnnConvolutionBackwardData", (void*, const void*, void*, const void*, void*, const void*, void*, int, void*, size_t, const void*, void*, void*))          \
  X(filter, "cudnnConvolutionBackwardFilter", (void*, const void*, void*, const void*, void*, const void*, void*, int, void*, size_t, const void*, void*, void*))      \
  X(bn_inference, "cudnnBatchNormalizationForwardInference", (void*, int, const void*, const void*, void*, const void*, void*, void*, void*, const void*, const void*, \
                                                              const void*, const void*, double))                                                                       \
  X(bn_training, "cudnnBatchNormalizationForwardTraining", (void*, int, const void*, const void*, void*, const void*, void*, void*, void*, const void*, const void*,   \
                                                            double, void*, void*, double, void*, void*))
struct DnnFns {
#define X(n, sym, args) int(*n) args = nullptr;
  VGPU_R36HL_DNN(X)
#undef X
};
struct Fns {
#define X(n, sym, args) int(*n) args = nullptr;
  VGPU_R36HL_BLAS(X)
  VGPU_R36HL_LT(X)
#undef X
};
// Fills the table from the libraries in `dir` (their major version `ver`). `open` loads a file where the driver is: dlopen in the helper, dlmopen into the
// driver's namespace in a program.
using Open = std::function<void*(const char*)>;
using Load = std::function<bool(Fns*, const std::string& dir, int ver)>;
inline Load loader(Open open) {
  return [open = std::move(open)](Fns* f, const std::string& dir, int ver) {
    const std::string v = std::to_string(ver);
    void* lt = open((dir + "/libcublasLt.so." + v).c_str());   // (first: libcublas needs it by name)
    void* bl = lt ? open((dir + "/libcublas.so." + v).c_str()) : nullptr;
    if (!bl) return false;
#define X(n, sym, args) \
  if (!(f->n = reinterpret_cast<decltype(f->n)>(::dlsym(bl, sym)))) return false;
    VGPU_R36HL_BLAS(X)
#undef X
#define X(n, sym, args) \
  if (!(f->n = reinterpret_cast<decltype(f->n)>(::dlsym(lt, sym)))) return false;
    VGPU_R36HL_LT(X)
#undef X
    return true;
  };
}
// The same for cuDNN: its files of patch 0073 (lib2_files), in their order, from one directory.
using LoadDnn = std::function<bool(DnnFns*, const std::string& dir)>;
inline LoadDnn dnn_loader(Open open) {
  return [open = std::move(open)](DnnFns* f, const std::string& dir) {
    std::vector<void*> hs;
    for (const Lib2File& file : lib2_files(kL2Conv)) {
      const std::string p = dir + "/" + file.name;
      void* h = ::access(p.c_str(), R_OK) == 0 ? open(p.c_str()) : nullptr;
      if (!h && file.need) return false;
      if (h) hs.push_back(h);
    }
    const auto sym = [&](const char* n) -> void* {   // (the last file first, as patch 0073 looks)
      for (size_t k = hs.size(); k-- > 0;)
        if (void* p = ::dlsym(hs[k], n)) return p;
      return nullptr;
    };
#define X(n, s, args) \
  if (!(f->n = reinterpret_cast<decltype(f->n)>(sym(s)))) return false;
    VGPU_R36HL_DNN(X)
#undef X
    return true;
  };
}
struct Loads {
  Load blas;
  LoadDnn dnn;
};
inline Loads loads(const Open& open) { return {loader(open), dnn_loader(open)}; }

// The directory and major version of the libraries patch 0061 would load (its search order). False: none.
inline bool find_libs(const std::vector<std::string>& dirs, std::string* dir, int* ver) {
  for (const std::string& d : dirs)
    for (int v : {13, 12}) {
      const std::string s = std::to_string(v);
      if (::access((d + "/libcublasLt.so." + s).c_str(), R_OK) || ::access((d + "/libcublas.so." + s).c_str(), R_OK)) continue;
      return *dir = d, *ver = v, true;
    }
  return false;
}

// The driver's calls it needs.
struct Card {
  int (*alloc)(u64*, size_t) = nullptr;
  int (*release)(u64) = nullptr;
  int (*htod)(u64, const void*, size_t) = nullptr;
  int (*wait)() = nullptr;   // cuCtxSynchronize
};
constexpr int kNotSupported = 15;   // (CUBLAS_STATUS_NOT_SUPPORTED: the caller computes the call itself)

class Blas {
 public:
  // Once; the context is current on the calling thread. 0: ready (or was).
  int open(const Card& card, const Load& load, const std::string& dir, int ver, size_t ws) {
    if (tried_) return ready_ && dir == dir_ && ver == ver_ ? 0 : 1;
    tried_ = true;
    card_ = card, dir_ = dir, ver_ = ver;
    if (!load || !load(&f_, dir, ver) || f_.create(&h_) || !h_ || f_.lt_create(&lt_) || !lt_) return 1;
    if (card_.alloc(&ws_, ws)) return 2;
    ws_bytes_ = ws;
    handles_.adopt(h_);   // (round 36, patch 0189)
    return ready_ = true, 0;
  }
  bool ready() const { return ready_; }
  bool tried() const { return tried_; }   // (patch 0206)
  const std::string& dir() const { return dir_; }

  // The library work of one call, as patch 0061's lib_run (and 0092's r29p4_run) makes it. The library's status; its kernels are not waited for.
  int run(const LibCall& c) {
    if (!ready_) return kNotSupported;
    if (c.kind == LibCall::kGemm) {
      if (const int r = handles_.get(f_, c.ws, c.math_mode, ws_, ws_bytes_, &h_)) return r;   // (round 36, patch 0189)
      for (const LibGemm& g : c.gemms)
        if (const int r = gemm(g)) return r;
      return 0;
    }
    if (c.kind == LibCall::kLt) return matmul(c.lt);
    if (c.kind == LibCall::kTrsm && c.r29) {
      if (const int r = handles_.get(f_, c.ws, -1, ws_, ws_bytes_, &h_)) return r;
      return trsm(*static_cast<const r29p4::R29Trsm*>(c.r29));
    }
    return kNotSupported;
  }

 private:
  static void* vp(uint64_t a) { return reinterpret_cast<void*>(a); }
  static int in(int64_t v) { return static_cast<int>(v); }
  static void scalar(int compute, double v, uint8_t* out) {   // (as lib_scalar_kind: half, double, int32, else float)
    switch (compute) {
      case 64: case 65: { const uint16_t h = lib_to_half(static_cast<float>(v)); std::memcpy(out, &h, 2); break; }
      case 70: case 71: std::memcpy(out, &v, 8); break;
      case 72: case 73: { const int32_t i = static_cast<int32_t>(v); std::memcpy(out, &i, 4); break; }
      default: { const float f = static_cast<float>(v); std::memcpy(out, &f, 4); break; }
    }
  }
  // Lists of addresses, one after the other, in the card's memory. 0: no room. (The memory grows; the old one may still be read by a call that is out,
  // so it is given back at the next growth.)
  u64 lists(std::initializer_list<const std::vector<uint64_t>*> ls) {
    std::vector<uint64_t> all;
    for (const auto* l : ls) all.insert(all.end(), l->begin(), l->end());
    if (all.size() * 8 > ptrs_bytes_) {
      const size_t want = std::max<size_t>(all.size() * 8, std::max<size_t>(ptrs_bytes_ * 2, 1 << 16));
      u64 p = 0;
      if (card_.alloc(&p, want)) return 0;
      if (old_ptrs_) card_.release(old_ptrs_);
      old_ptrs_ = ptrs_, ptrs_ = p, ptrs_bytes_ = want;
    }
    return card_.htod(ptrs_, all.data(), all.size() * 8) ? 0 : ptrs_;
  }
  int gemm(const LibGemm& g) {
    uint8_t al[8] = {}, be[8] = {};
    scalar(g.compute, g.alpha, al), scalar(g.compute, g.beta, be);
    if (g.pointers()) {
      const size_t n = g.pa.size();
      const u64 p = lists({&g.pa, &g.pb, &g.pc});
      if (!p) return 2;
      return f_.gemm_batched(h_, g.ta, g.tb, in(g.m), in(g.n), in(g.k), al, static_cast<const void* const*>(vp(p)), g.atype, in(g.lda), static_cast<const void* const*>(vp(p + n * 8)),
                             g.btype, in(g.ldb), be, static_cast<void* const*>(vp(p + 2 * n * 8)), g.ctype, in(g.ldc), static_cast<int>(n), g.compute, g.algo);
    }
    if (g.batch > 1)
      return f_.gemm_strided(h_, g.ta, g.tb, in(g.m), in(g.n), in(g.k), al, vp(g.a), g.atype, in(g.lda), g.sa, vp(g.b), g.btype, in(g.ldb), g.sb, be, vp(g.c), g.ctype, in(g.ldc), g.sc,
                             g.batch, g.compute, g.algo);
    return f_.gemm(h_, g.ta, g.tb, in(g.m), in(g.n), in(g.k), al, vp(g.a), g.atype, in(g.lda), vp(g.b), g.btype, in(g.ldb), be, vp(g.c), g.ctype, in(g.ldc), g.compute, g.algo);
  }
  int matmul(const LibLt& t) {
    struct Made {
      const Fns& f;
      void *desc = nullptr, *pref = nullptr, *lay[4] = {};
      ~Made() {
        if (desc) f.desc_destroy(desc);
        if (pref) f.pref_destroy(pref);
        for (void* l : lay)
          if (l) f.layout_destroy(l);
      }
    } m{f_};
    if (const int r = f_.desc_create(&m.desc, t.compute, t.scale)) return r;
    for (const auto& [attr, bytes] : t.attrs)
      if (const int r = f_.desc_set(m.desc, attr, bytes.data(), bytes.size())) return r;
    const LibLtLayout* ls[4] = {&t.la, &t.lb, &t.lc, &t.ld};
    for (int i = 0; i < 4; ++i) {
      const LibLtLayout& l = *ls[i];
      if (const int r = f_.layout_create(&m.lay[i], l.type, l.rows, l.cols, l.ld)) return r;
      // CUBLASLT_MATRIX_LAYOUT_ORDER 1, _BATCH_COUNT 5, _STRIDED_BATCH_OFFSET 6
      if (l.order)
        if (const int r = f_.layout_set(m.lay[i], 1, &l.order, 4)) return r;
      if (l.batch != 1) {
        if (const int r = f_.layout_set(m.lay[i], 5, &l.batch, 4)) return r;
        if (const int r = f_.layout_set(m.lay[i], 6, &l.stride, 8)) return r;
      }
    }
    LtHeuristic h[1] = {};
    size_t ws = ws_bytes_;
    if (t.choice.how == 2) {   // (round 36, patch 0189, as lib_run)
      ws = std::min(ws, static_cast<size_t>(t.choice.ws));
    } else {
      if (const int r = f_.pref_create(&m.pref)) return r;
      if (const int r = r36ls::set_prefs(t.choice, ws_bytes_, [&](int attr, const void* p, size_t n) { return f_.pref_set(m.pref, attr, p, n); })) return r;
      int got = 0;
      if (const int r = f_.heuristic(lt_, m.desc, m.lay[0], m.lay[1], m.lay[2], m.lay[3], m.pref, 1, h, &got)) return r;
      if (got < 1) return kNotSupported;
    }
    const void* al = t.device_scalars ? vp(t.alpha_dev) : static_cast<const void*>(t.alpha);
    const void* be = t.device_scalars ? vp(t.beta_dev) : static_cast<const void*>(t.beta);
    return f_.matmul(lt_, m.desc, al, vp(t.a), m.lay[0], vp(t.b), m.lay[1], be, vp(t.c), m.lay[2], vp(t.d), m.lay[3], t.choice.how == 2 ? nullptr : h[0].algo, ws ? vp(ws_) : nullptr, ws, nullptr);
  }
  int trsm(const r29p4::R29Trsm& t) {
    const float af = static_cast<float>(t.alpha);
    const double ad = t.alpha;
    const bool f32 = t.type == kLibF32;
    if (!f32 && t.type != kLibF64) return kNotSupported;
    if (t.pointers()) {
      const size_t e = t.pa.size();
      const u64 p = lists({&t.pa, &t.pb});
      if (!p) return 2;
      const int n = static_cast<int>(e);
      return f32 ? f_.strsm_batched(h_, t.side, t.uplo, t.trans, t.diag, in(t.m), in(t.n), &af, static_cast<const float* const*>(vp(p)), in(t.lda), static_cast<float* const*>(vp(p + e * 8)), in(t.ldb), n)
                 : f_.dtrsm_batched(h_, t.side, t.uplo, t.trans, t.diag, in(t.m), in(t.n), &ad, static_cast<const double* const*>(vp(p)), in(t.lda), static_cast<double* const*>(vp(p + e * 8)), in(t.ldb), n);
    }
    return f32 ? f_.strsm(h_, t.side, t.uplo, t.trans, t.diag, in(t.m), in(t.n), &af, static_cast<const float*>(vp(t.a)), in(t.lda), static_cast<float*>(vp(t.b)), in(t.ldb))
               : f_.dtrsm(h_, t.side, t.uplo, t.trans, t.diag, in(t.m), in(t.n), &ad, static_cast<const double*>(vp(t.a)), in(t.lda), static_cast<double*>(vp(t.b)), in(t.ldb));
  }

  Fns f_;
  Card card_;
  std::string dir_;
  int ver_ = 0;
  bool tried_ = false, ready_ = false;
  void *h_ = nullptr, *lt_ = nullptr;
  r36ls::BlasHandles handles_;   // (round 36, patch 0189; h_ is the one the call at hand uses)
  u64 ws_ = 0, ptrs_ = 0, old_ptrs_ = 0;
  size_t ws_bytes_ = 0, ptrs_bytes_ = 0;
};

// cuDNN's convolutions and batch normalizations, as patch 0073's r28libs2_run_conv and _run_norm make them (the legacy calls; patch 0151's plans, which are
// only kept when they write the same bytes, are not made here). The descriptors and the algorithm of a shape are kept: they hold no address of a program's.
class Dnn {
 public:
  int open(const Card& card, const LoadDnn& load, const std::string& dir) {
    if (tried_) return ready_ && dir == dir_ ? 0 : 1;
    tried_ = true;
    card_ = card, dir_ = dir;
    if (!load || !load(&f_, dir) || f_.create(&h_) || !h_) return 1;
    return ready_ = true, 0;
  }
  bool ready() const { return ready_; }
  bool tried() const { return tried_; }   // (patch 0206)
  const std::string& dir() const { return dir_; }
  size_t plans() const { return plans_.size(); }

  int run(const Lib2Call& c) {
    if (!ready_) return kNotSupported;
    const uint64_t key = lib2_plan_key(c);
    auto it = plans_.find(key);
    if (it == plans_.end()) {
      if (plans_.size() >= 4096) {   // (no end of shapes: start again rather than grow)
        for (auto& [k, p] : plans_) drop(p);
        plans_.clear();
      }
      it = plans_.emplace(key, Plan{}).first;
      Plan& p = it->second;
      const int r = c.family == kL2Conv ? make_conv(c, p) : make_norm(c, p);
      if (r) {   // (nothing is kept of a shape the library refused)
        drop(p);
        plans_.erase(it);
        return r;
      }
    }
    return c.family == kL2Conv ? conv(c, it->second) : norm(c, it->second);
  }

 private:
  struct Perf {   // cudnnConvolution*AlgoPerf_t
    int algo, status;
    float time;
    size_t memory;
    int determinism, math_type, reserved[3];
  };
  struct Plan {
    void* desc[3] = {};
    int filter_at = -1;
    void* conv = nullptr;
    int algo = -1;
    size_t ws = 0;
  };
  static constexpr int kNo = 9;   // (CUDNN_STATUS_NOT_SUPPORTED: the caller computes it)
  static void* vp(uint64_t a) { return reinterpret_cast<void*>(a); }
  static int type_of(int32_t t) { return t == kLibF32 ? 0 : t == kLibF64 ? 1 : t == kLibF16 ? 2 : t == kLibBf16 ? 9 : -1; }
  static void scalar(int32_t type, double v, uint8_t* out) {
    const float f = static_cast<float>(v);
    if (type == kLibF64) std::memcpy(out, &v, 8);
    else std::memcpy(out, &f, 4);
  }
  int tensor(const Lib2Tensor& t, void** out) {
    const int dt = type_of(t.type);
    if (dt < 0 || t.rank < 1 || t.rank > kL2MaxRank) return kNo;
    int dims[kL2MaxRank], strides[kL2MaxRank], n = t.rank;
    for (int k = 0; k < n; ++k) {
      if (t.dims[k] > 0x7fffffff || t.strides[k] > 0x7fffffff) return kNo;
      dims[k] = static_cast<int>(t.dims[k]), strides[k] = static_cast<int>(t.strides[k]);
    }
    for (; n < 4; ++n) dims[n] = 1, strides[n] = 1;
    if (const int r = f_.tensor_create(out)) return r;
    return f_.tensor_set(*out, dt, n, dims, strides);
  }
  int make_conv(const Lib2Call& c, Plan& p) {
    if (c.t.size() != 3 || c.i.size() < 4 || c.d.size() < 2) return kNo;
    if (c.op != kL2ConvFwd && c.op != kL2ConvData && c.op != kL2ConvFilter) return kNo;
    const int nsp = static_cast<int>(c.i[0]);
    if (nsp < 1 || nsp > 3 || c.i.size() != static_cast<size_t>(5 + 3 * nsp)) return kNo;
    p.filter_at = c.op == kL2ConvFilter ? 2 : 1;
    for (int k = 0; k < 3; ++k) {
      if (k != p.filter_at) {
        if (const int r = tensor(c.t[k], &p.desc[k])) return r;
        continue;
      }
      const Lib2Tensor& w = c.t[k];
      const int dt = type_of(w.type), fmt = static_cast<int>(c.i[4 + 3 * nsp]);
      if (dt < 0 || fmt < 0 || w.rank != nsp + 2) return kNo;
      int dims[kL2MaxRank], n = w.rank;
      for (int j = 0; j < n; ++j) dims[j] = static_cast<int>(w.dims[j]);
      for (; n < 4; ++n) dims[n] = 1;
      if (const int r = f_.filter_create(&p.desc[k])) return r;
      if (const int r = f_.filter_set(p.desc[k], dt, fmt, n, dims)) return r;
    }
    int pad[3] = {0, 0, 0}, str[3] = {1, 1, 1}, dil[3] = {1, 1, 1};
    for (int k = 0; k < nsp; ++k)
      pad[k] = static_cast<int>(c.i[4 + k]), str[k] = static_cast<int>(c.i[4 + nsp + k]), dil[k] = static_cast<int>(c.i[4 + 2 * nsp + k]);
    if (const int r = f_.conv_create(&p.conv)) return r;
    if (const int r = f_.conv_set(p.conv, std::max(nsp, 2), pad, str, dil, c.i[2] ? 0 : 1, c.t[0].type == kLibF64 ? 1 : 0)) return r;
    if (c.i[1] > 1)
      if (const int r = f_.conv_groups(p.conv, static_cast<int>(c.i[1]))) return r;
    if (const int r = f_.conv_math(p.conv, static_cast<int>(c.i[3]))) return r;
    Perf perf[10] = {};
    int got = 0, r;
    if (c.op == kL2ConvFwd) r = f_.fwd_algo(h_, p.desc[0], p.desc[1], p.conv, p.desc[2], 10, &got, perf);
    else if (c.op == kL2ConvData) r = f_.data_algo(h_, p.desc[1], p.desc[0], p.conv, p.desc[2], 10, &got, perf);
    else r = f_.filter_algo(h_, p.desc[0], p.desc[1], p.conv, p.desc[2], 10, &got, perf);
    if (r) return r;
    for (int k = 0; k < got && k < 10 && p.algo < 0; ++k)
      if (perf[k].status == 0 && perf[k].memory <= (1ull << 30)) p.algo = perf[k].algo, p.ws = perf[k].memory;
    return p.algo < 0 ? kNo : 0;
  }
  int make_norm(const Lib2Call& c, Plan& p) {
    const bool train = c.op == kL2BnTraining;
    if (!train && c.op != kL2BnInference) return kNo;
    if (c.t.size() != (train ? 8u : 6u) || c.i.size() != 1 || c.d.size() != (train ? 4u : 3u)) return kNo;
    for (int k = 0; k < 3; ++k)
      if (const int r = tensor(c.t[k], &p.desc[k])) return r;
    return 0;
  }
  // (the calls before it are waited for in the helper, and by the caller on a driver of its own: nothing reads the old one)
  void* workspace(size_t n) {
    if (n <= ws_bytes_) return vp(ws_);
    const size_t want = std::max<size_t>(n, std::max<size_t>(ws_bytes_ * 2, 8u << 20));
    u64 p = 0;
    if (card_.wait && card_.wait()) return nullptr;
    if (card_.alloc(&p, want)) return nullptr;
    if (ws_) card_.release(ws_);
    ws_ = p, ws_bytes_ = want;
    return vp(ws_);
  }
  int conv(const Lib2Call& c, Plan& p) {
    void* const w = p.ws ? workspace(p.ws) : nullptr;
    if (p.ws && !w) return kNo;
    uint8_t al[8] = {}, be[8] = {};
    scalar(c.t[2].type, c.d[0], al), scalar(c.t[2].type, c.d[1], be);
    if (c.op == kL2ConvFwd) return f_.fwd(h_, al, p.desc[0], vp(c.t[0].addr), p.desc[1], vp(c.t[1].addr), p.conv, p.algo, w, p.ws, be, p.desc[2], vp(c.t[2].addr));
    if (c.op == kL2ConvData) return f_.data(h_, al, p.desc[1], vp(c.t[1].addr), p.desc[0], vp(c.t[0].addr), p.conv, p.algo, w, p.ws, be, p.desc[2], vp(c.t[2].addr));
    return f_.filter(h_, al, p.desc[0], vp(c.t[0].addr), p.desc[1], vp(c.t[1].addr), p.conv, p.algo, w, p.ws, be, p.desc[2], vp(c.t[2].addr));
  }
  int norm(const Lib2Call& c, Plan& p) {
    uint8_t al[8] = {}, be[8] = {};
    scalar(c.t[1].type, c.d[0], al), scalar(c.t[1].type, c.d[1], be);
    const int mode = static_cast<int>(c.i[0]);
    const auto a = [&](int k) { return vp(c.t[k].addr); };
    if (c.op == kL2BnInference) return f_.bn_inference(h_, mode, al, be, p.desc[0], a(0), p.desc[1], a(1), p.desc[2], a(2), a(3), a(4), a(5), c.d[2]);
    return f_.bn_training(h_, mode, al, be, p.desc[0], a(0), p.desc[1], a(1), p.desc[2], a(2), a(3), c.d[3], a(4), a(5), c.d[2], a(6), a(7));
  }
  void drop(Plan& p) {
    for (int k = 0; k < 3; ++k)
      if (p.desc[k]) k == p.filter_at ? f_.filter_destroy(p.desc[k]) : f_.tensor_destroy(p.desc[k]);
    if (p.conv) f_.conv_destroy(p.conv);
    p = Plan{};
  }

  DnnFns f_;
  Card card_;
  std::string dir_;
  bool tried_ = false, ready_ = false;
  void* h_ = nullptr;
  std::unordered_map<uint64_t, Plan> plans_;
  u64 ws_ = 0;
  size_t ws_bytes_ = 0;
};

}  // namespace vgpu::hostgpu::r36hl
