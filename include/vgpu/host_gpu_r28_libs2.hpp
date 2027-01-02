// Host-GPU turbo mode, round 28 part Q (patch 0073, docs/libs2-r28.md): more library calls on the card's own NVIDIA libraries.
//
// Patch 0061 gave the cuBLAS / cuBLASLt shims' products to the card's real cuBLAS. This does the same for the other library shims real programs spend
// simulator time in (measured with PyTorch, docs/libs2-r28.md section 1): cuDNN convolutions (forward, backward data, backward filter) and batch
// normalization (inference, training forward), cuFFT transforms, cuSOLVER dense factorizations and solves, cuSPARSE SpMV / SpMM. The libraries are loaded
// into the real driver's link namespace next to 0061's cuBLAS and work on the card's window of the simulator's addresses.
//
// OFF unless VGPU_HOST_GPU_LIBS2=1 (round 28 wave 2's rule). What is here has no driver in it and is unit tested on any machine
// (tests/unit/test_turbo_r28_libs2.cpp): the call a shim fills (Lib2Call), its regions, the switches, the library search list, the plan cache key and the
// cost rule's units. src/runtime/host_gpu_r28_libs2_members.inc (a part of host_gpu.cpp) runs the calls; nvidia/src/*_r28_libs2.inc fill them.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r26_libs.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"   // (round 28 fold, patch 0090: the switches on when not set)
#include "vgpu/host_gpu_r36_libs2more.hpp"   // (round 36 part J5)
#include "vgpu/host_gpu_r36_spkeep.hpp"   // (round 36 part W7)
#include "vgpu/host_gpu_r35_libs2plan.hpp"   // (round 35 part C: VGPU_HOST_GPU_LIBS2_PLAN)

namespace vgpu::hostgpu {

// The library a call belongs to: one switch, one set of counters and one row of the measured rule each.
// (round 36 part J5, patch 0174, VGPU_HOST_GPU_LIBS2_MORE: kL2Dnn, cuDNN's recurrent networks, CTC loss and spatial transformer; kL2Blas, cuBLAS routines called by name)
enum Lib2Family : int32_t { kL2Conv = 0, kL2Norm = 1, kL2Fft = 2, kL2Solver = 3, kL2Sparse = 4, kL2Dnn = 5, kL2Blas = 6, kL2Families = 7 };
inline const char* lib2_family_name(int f) {
  static const char* const n[kL2Families] = {"conv", "norm", "fft", "solver", "sparse", "dnn", "blas"};
  return f >= 0 && f < kL2Families ? n[f] : "?";
}

// The operation inside a family.
enum Lib2Op : int32_t {
  // cuDNN convolution. tensors {x, w, y} (forward), {dy, w, dx} (backward data), {x, dy, dw} (backward filter); the last is written.
  // i = {nsp, groups, flip, math_type, pad[nsp], stride[nsp], dilation[nsp], filter_format}; d = {alpha, beta}
  kL2ConvFwd = 1, kL2ConvData = 2, kL2ConvFilter = 3,
  // cuDNN batch normalization. inference: tensors {x, y, scale, bias, mean, var}; i = {mode}; d = {alpha, beta, eps}
  // training forward: tensors {x, y, scale, bias, running_mean, running_var, save_mean, save_inv_var} (an absent one has addr 0);
  // i = {mode}; d = {alpha, beta, eps, factor}
  kL2BnInference = 10, kL2BnTraining = 11,
  // (round 36 part D4, patch 0167: VGPU_HOST_GPU_TRAIN) training backward: tensors {x, dy, dx, scale, dscale, dbias, save_mean, save_inv_var} (the saved ones
  // may be absent, both); i = {mode}; d = {alpha, beta, eps, alpha_param, beta_param}
  kL2BnBackward = 12,
  // cuFFT. tensors {in, out} (as flat spans); i = {rank, type, direction, batch, istride, idist, ostride, odist, n[rank], inembed[rank], onembed[rank]}
  kL2FftExec = 20,
  // cuSOLVER dense, column-major, one matrix. See host_gpu_r28_libs2_members.inc for each op's tensors.
  kL2Potrf = 30, kL2Potrs = 31, kL2Getrf = 32, kL2Getrs = 33, kL2Geqrf = 34, kL2Syevd = 35, kL2Gesvdj = 36, kL2Orgqr = 37,
  // cuSPARSE generic API. CSR x dense vector / dense matrix.
  kL2SpMV = 40, kL2SpMM = 41,
  // (round 36 part J5, vgpu/host_gpu_r36_libs2more.hpp: the tensors and numbers) cuDNN's recurrent passes, CTC loss, spatial transformer; any family's routine called by name (Lib2Call::flat)
  kL2RnnForward = 50, kL2RnnBackData = 51, kL2RnnBackWeights = 52, kL2Ctc = 53, kL2StSample = 54, kL2StSampleBack = 55, kL2StGrid = 56, kL2StGridBack = 57, kL2SpGemm = 58, kL2Flat = 60,
  kL2SpKeep = 59,   // (round 36 part W7, vgpu/host_gpu_r36_spkeep.hpp: Lib2Call::sk) cuSPARSE's routines with state on the card, or with several descriptors
};

// A tensor (or matrix, vector, index array) of a call: where it is and how the library is to see it. dims and strides count elements; for a library that
// only wants an address (cuFFT, cuSOLVER, cuSPARSE) rank is 1 or 2 and the strides say the leading dimension.
inline constexpr int kL2MaxRank = 8;
struct Lib2Tensor {
  uint64_t addr = 0;
  int32_t type = -1;   // LibType (cudaDataType's values; complex is its real type with two components an element: `comps`)
  int32_t comps = 1;
  int32_t rank = 0;
  int64_t dims[kL2MaxRank] = {};
  int64_t strides[kL2MaxRank] = {};
  uint64_t count() const {
    if (!rank) return 0;
    uint64_t n = 1;
    for (int i = 0; i < rank; ++i) n *= static_cast<uint64_t>(dims[i]);
    return n;
  }
  // Elements from the first to one past the last, as the strides lay them out.
  uint64_t span() const {
    if (!count()) return 0;
    uint64_t s = 1;
    for (int i = 0; i < rank; ++i) s += static_cast<uint64_t>((dims[i] - 1) * strides[i]);
    return s;
  }
  uint64_t bytes() const { return span() * lib_elem_bytes(type) * static_cast<uint64_t>(comps); }
  bool packed() const {   // row-major with no gaps, in the order of dims
    int64_t s = 1;
    for (int i = rank; i-- > 0;) {
      if (strides[i] != s) return false;
      s *= dims[i];
    }
    return true;
  }
};
inline Lib2Tensor lib2_span(uint64_t addr, int32_t type, uint64_t elems, int32_t comps = 1) {
  Lib2Tensor t;
  t.addr = addr;
  t.type = type;
  t.comps = comps;
  t.rank = 1;
  t.dims[0] = static_cast<int64_t>(elems);
  t.strides[0] = 1;
  return t;
}
// A column-major rows x cols matrix with leading dimension ld: dims {cols, rows}, strides {ld, 1}.
inline Lib2Tensor lib2_matrix(uint64_t addr, int32_t type, int64_t rows, int64_t cols, int64_t ld, int32_t comps = 1) {
  Lib2Tensor t;
  t.addr = addr;
  t.type = type;
  t.comps = comps;
  t.rank = 2;
  t.dims[0] = cols;
  t.dims[1] = rows;
  t.strides[0] = ld;
  t.strides[1] = 1;
  return t;
}

struct Lib2Call {
  int32_t family = -1, op = 0;
  std::vector<int64_t> i;
  std::vector<double> d;
  std::vector<Lib2Tensor> t;
  // What the call reads and writes, one entry per tensor that has memory (same order as `t`, absent tensors left out): filled by lib2_regions.
  std::vector<LibRegion> regions;
  double work = 0;    // the measured rule's unit: multiply-adds (conv), elements (norm), n log2 n points (fft), n^3 (solver), stored values x columns (sparse)
  int64_t rows = 1;   // the rule's row bucket
  bool must = false;       // round 36 part J5: an operand is in the card library's own layout (a recurrent network's reserve): no rule or router keeps the call on the host
  r36lm::Flat flat;        // kL2Flat: the routine and its arguments
  r36sk::Call sk;          // round 36 part W7: kL2SpKeep's step, descriptors and ticket
  uint64_t plan_key = 0;   // round 36 part R (CONVHOT): lib2_plan_key of the call when the shim kept it with its plan; 0: computed by the runtime
  int64_t card_cfg = 0;    // round 36 part N6 (CONVPLAN): the card's engine configuration the program's plan was made from (0: none, the older call)
};

// The region of a tensor: its whole span, one run (a strided tensor's gaps belong to it too: the library reads or keeps them as the card's copy has them,
// and they are the simulator's bytes because the span was pushed whole).
inline LibRegion lib2_region(const Lib2Tensor& t, bool read, bool write) {
  LibRegion r;
  r.addr = t.addr;
  r.col_bytes = t.bytes();
  r.cols = 1;
  r.ld_bytes = r.col_bytes;
  r.type = t.type;
  r.read = read;
  r.write = write;
  return r;
}
// Fills c.regions from c.t: `written` and `read` are bit masks over c.t (bit k: tensor k). A tensor with no address or no bytes has no region. Regions of
// the same address and size are merged (an in-place transform: read and write).
inline void lib2_regions(Lib2Call& c, uint32_t read, uint32_t written) {
  c.regions.clear();
  for (size_t k = 0; k < c.t.size() && k < 32; ++k) {
    const Lib2Tensor& t = c.t[k];
    if (!t.addr || !t.bytes()) continue;
    const bool wr = written >> k & 1;
    // A written tensor with gaps in its span (strides, a leading dimension over the rows) is read too: its span comes back whole, and the gaps must then
    // hold the simulator's bytes on the card.
    const bool rd = (read >> k & 1) || (wr && t.span() != t.count());
    if (!rd && !wr) continue;
    LibRegion r = lib2_region(t, rd, wr);
    bool merged = false;
    for (LibRegion& o : c.regions) {
      if (o.addr == r.addr && o.span() == r.span()) {
        o.read = o.read || r.read;
        o.write = o.write || r.write;
        merged = true;
        break;
      }
    }
    if (!merged) c.regions.push_back(r);
  }
}

// ---- the measured rule ----
// One RateBook of this patch's own (vgpu/host_gpu_rates.hpp), a path per family, lib_choose's card-first order (0061): the card is probed first when the
// bytes still to move cost less than the fastest host could do the call in. The ceilings are work units a second, about three times the host rates
// measured on the A10G rig's 16 vCPUs (docs/libs2-r28.md section 1): conv 6.4e9 multiply-adds/s, batch norm 1.8e8 elements/s, FFT 1.6e8 point-logs/s,
// dense factorizations 7e9 flops/s (potrf 512), SpMM 7.6e8 value-columns/s. VGPU_HOST_GPU_LIBS2_HOST_CEIL_<FAMILY> overrides one.
inline double lib2_default_ceiling(int family) {
  static const double c[kL2Families] = {2e10, 6e8, 5e8, 2e10, 2.5e9, 3e9, 2e10};
  return family >= 0 && family < kL2Families ? c[family] : 0;
}
inline double lib2_log2(double n) {
  double l = 0;
  while (n > 1) {
    n /= 2;
    ++l;
  }
  return l < 1 ? 1 : l;
}

// ---- switches ----
struct Lib2Switches {
  bool on = false;                  // VGPU_HOST_GPU_LIBS2 (default 0: nothing here runs)
  bool family[kL2Families] = {true, true, true, true, true, true, true};   // VGPU_HOST_GPU_LIBS2_CONV, _NORM, _FFT, _SOLVER, _SPARSE
  bool verify = false;              // VGPU_HOST_GPU_LIBS2_VERIFY: the card computes, the simulator too, the simulator's result is kept and the two are compared
  bool force = false;               // VGPU_HOST_GPU_LIBS2_FORCE: every call the card can take goes there, no rule
  double min_work = 65536;          // VGPU_HOST_GPU_LIBS2_MIN_WORK: calls under this many work units are not offered
  double ceiling[kL2Families] = {};   // VGPU_HOST_GPU_LIBS2_HOST_CEIL_<FAMILY>
};
inline Lib2Switches lib2_switches(const char* (*get)(const char*)) {
  Lib2Switches s;
  s.on = lib_env_flag(get("VGPU_HOST_GPU_LIBS2"), false);
  static const char* const fam[kL2Families] = {"CONV", "NORM", "FFT", "SOLVER", "SPARSE", "DNN", "BLAS"};
  for (int f = 0; f < kL2Families; ++f) {
    s.family[f] = lib_env_flag(get((std::string("VGPU_HOST_GPU_LIBS2_") + fam[f]).c_str()), true);
    const char* c = get((std::string("VGPU_HOST_GPU_LIBS2_HOST_CEIL_") + fam[f]).c_str());
    s.ceiling[f] = c && *c ? std::strtod(c, nullptr) : lib2_default_ceiling(f);
  }
  s.verify = lib_env_flag(get("VGPU_HOST_GPU_LIBS2_VERIFY"), false);
  const bool r30same = r30ls::same_on(get);   // (round 30 part I, patch 0108: VGPU_HOST_GPU_LIBS_SAME)
  s.force = r30same || lib_env_flag(get("VGPU_HOST_GPU_LIBS2_FORCE"), false);
  const char* mw = get("VGPU_HOST_GPU_LIBS2_MIN_WORK");
  s.min_work = r30ls::min_work(r30same, mw, s.min_work);
  return s;
}
// The shims' side of the switch: whether a shim builds calls of `family` at all (turbo with a host GPU asked for, the patch on, the family on).
inline bool lib2_wanted(const char* (*get)(const char*), int family) {
  const char* v = get("VGPU_HOST_GPU");
  if (!v || std::string(v) != "turbo") return false;
  const Lib2Switches s = lib2_switches(get);
  return s.on && family >= 0 && family < kL2Families && s.family[family];
}

// ---- where the libraries are ----
// The files of a family, in load order (each is loaded by its path into the driver's namespace before the next, so that a DT_NEEDED or a dlopen by name
// inside the library finds the real one already there and never the simulator's shim of the same name, which LD_LIBRARY_PATH would give it). `need` files
// must load; the others are loaded when present (cuDNN opens its engine libraries itself, by name, when a call first needs one).
struct Lib2File {
  const char* name;
  bool need;
};
inline std::vector<Lib2File> lib2_files(int family) {
  switch (family) {
    case kL2Conv:
    case kL2Norm:
    case kL2Dnn:
      return {{"libcudnn_graph.so.9", true}, {"libcudnn_ops.so.9", true}, {"libcudnn_cnn.so.9", true}, {"libcudnn_engines_precompiled.so.9", false},
              {"libcudnn_heuristic.so.9", false}, {"libcudnn.so.9", true}};
    case kL2Fft: return {{"libcufft.so.12", true}};
    case kL2Sparse: return {{"libnvJitLink.so.13", true}, {"libcusparse.so.12", true}};
    case kL2Solver: return {{"libnvJitLink.so.13", true}, {"libcusparse.so.12", true}, {"libcusolver.so.12", true}};
    default: return {};
  }
}
// Directories searched for a family's files, in order: VGPU_HOST_GPU_LIBS2_DIR and VGPU_HOST_GPU_LIBS_DIR (colon-separated), the directory 0061 found its
// cuBLAS in, the wheel directories next to a loaded PyTorch (`torch_lib`: the directory of libtorch_cuda.so, when the program has one: its
// ../../nvidia/cudnn/lib and ../../nvidia/cu13/lib), then 0061's list ($CUDA_HOME/lib64, /usr/local/cuda/lib64, ...). A directory is used for a family only
// when every `need` file of the family is in it (the caller checks).
inline std::vector<std::string> lib2_dirs(const char* env2, const char* env1, const std::string& cublas_dir, const std::string& torch_lib, const char* cuda_home) {
  std::vector<std::string> d;
  const auto split = [&](const char* e) {
    if (!e) return;
    std::string s(e);
    size_t p = 0;
    while (p <= s.size()) {
      const size_t q = s.find(':', p);
      const std::string one = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
      if (!one.empty()) d.push_back(one);
      if (q == std::string::npos) break;
      p = q + 1;
    }
  };
  split(env2);
  split(env1);
  if (!cublas_dir.empty()) d.push_back(cublas_dir);
  if (!torch_lib.empty()) {
    d.push_back(torch_lib + "/../../nvidia/cudnn/lib");
    d.push_back(torch_lib + "/../../nvidia/cu13/lib");
    d.push_back(torch_lib + "/../../nvidia/cu12/lib");
  }
  for (const std::string& x : lib_dirs(nullptr, cuda_home)) d.push_back(x);
  std::vector<std::string> u;
  for (const auto& x : d)
    if (std::find(u.begin(), u.end(), x) == u.end()) u.push_back(x);
  return u;
}
// The directory of the first mapping whose file name is `file` in a /proc/self/maps text ("" when there is none).
inline std::string lib2_mapped_dir(const std::string& maps, const std::string& file) {
  size_t p = 0;
  while (p < maps.size()) {
    size_t e = maps.find('\n', p);
    if (e == std::string::npos) e = maps.size();
    const size_t slash = maps.find('/', p);
    if (slash != std::string::npos && slash < e) {
      const std::string path = maps.substr(slash, e - slash);
      const size_t base = path.rfind('/');
      if (base != std::string::npos && path.compare(base + 1, std::string::npos, file) == 0) return path.substr(0, base);
    }
    p = e + 1;
  }
  return "";
}

// ---- plans kept between calls ----
// The card's library objects of a call (cuDNN descriptors and the algorithm it chose, a cuFFT plan) are made once per distinct shape and kept: the key is
// every parameter of the call except the addresses and the scalars.
inline uint64_t lib2_plan_key(const Lib2Call& c) {
  uint64_t h = 1469598103934665603ull;
  const auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
  mix(static_cast<uint64_t>(c.family));
  mix(static_cast<uint64_t>(c.op));
  mix(c.i.size());
  for (int64_t v : c.i) mix(static_cast<uint64_t>(v));
  mix(c.t.size());
  for (const Lib2Tensor& t : c.t) {
    mix(static_cast<uint64_t>(t.type) << 32 | static_cast<uint32_t>(t.comps));
    mix(static_cast<uint64_t>(t.rank));
    mix(t.addr ? 1 : 0);
    for (int k = 0; k < t.rank; ++k) {
      mix(static_cast<uint64_t>(t.dims[k]));
      mix(static_cast<uint64_t>(t.strides[k]));
    }
  }
  return h;
}

// cuDNN's filter format from a filter tensor's strides (dims are K, C/G, spatial...): 0 CUDNN_TENSOR_NCHW when packed in that order, 1 CUDNN_TENSOR_NHWC
// when the channel is innermost and the rest packed (K, spatial..., C), -1 otherwise (the legacy API has no descriptor for it: the call stays on the host).
inline int lib2_filter_format(const Lib2Tensor& w) {
  if (w.rank < 3) return -1;
  if (w.packed()) return 0;
  int64_t s = 1;
  if (w.strides[1] != 1) return -1;
  s = w.dims[1];
  for (int i = w.rank; i-- > 2;) {
    if (w.strides[i] != s) return -1;
    s *= w.dims[i];
  }
  return w.strides[0] == s ? 1 : -1;
}

}  // namespace vgpu::hostgpu
