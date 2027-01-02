// libvgpucudnn's backend (graph) API: cudnnBackendCreateDescriptor, Set/Get
// Attribute, Finalize, Execute -- what cuDNN 8 and 9 build every convolution
// out of, and what PyTorch's cuDNN path (through cudnn-frontend) calls for
// each one.
//
// A program describes its work as descriptors: tensors, a convolution, an
// operation on them, a graph of operations. It asks the heuristics for
// engine configurations, builds an execution plan from one, and executes the
// plan with a variant pack that says where each tensor is. Here:
//
//   - Every descriptor keeps its attributes as it was given them, and hands
//     them back on GetAttribute, so a caller reads what it wrote.
//   - One engine, global index 0, runs any graph this library can compute:
//     any number of convolution (forward, backward-data, backward-filter),
//     matmul, pointwise, reduction, normalization (layer, instance, batch,
//     RMS; forward and backward), pooling (resampling: max and average,
//     forward and backward) and concatenation operations, joined through
//     virtual tensors -- cudnn-frontend's conv-bias-activation, dgrad-drelu,
//     matmul-epilogue, reduction, norm and pooling patterns, and PyTorch's
//     single convolutions. A graph with any other operation is refused when
//     it is finalized, by name, rather than accepted and run wrongly.
//   - Execute computes on the host, as the classic API here does (see
//     cudnn_api.cpp): the operations run in an order that respects their
//     data, inputs copied out of device memory and outputs copied back after
//     the handle's stream has finished what it was given; intermediates stay
//     on the host, rounded to their declared types. Convolutions take one to
//     three spatial dimensions, groups, dilation, padding and any strides;
//     tensors are float, half, bfloat16, double or integer, and a HALF
//     compute type accumulates in half precision, as the hardware does.
//
// Declarations and values are cuDNN's own headers (fetched at configure time by
// scripts/fetch-cudnn-headers.py); nothing here is NVIDIA's code.
#include "cudnn_common.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cuda_runtime.h>

#include "host_gemm.hpp"
#include "host_parallel.hpp"
#include "vgpu/exec/tc_fp8.hpp"
#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_sdpa.hpp"
#include "vgpu/simd/turbo_sdpa_exact.hpp"   // patch 0037
#include "vgpu/simd/turbo_gemv_mt.hpp"
#include "vgpu/simd/turbo_fp4_gemv.hpp"     // patch 0052: Rows
#include "vgpu/runtime/turbo_view.hpp"      // patch 0052
#include "r28_libs2_try.inc"                // patch 0073 (round 28 part Q)
#include "vgpu/host_gpu_cardops.hpp"
#include "vgpu/host_gpu_r29_ergo2.hpp"   // (round 29 part D, patch 0094)
#include <unistd.h>
#include "vgpu/host_gpu_r36_frameworks.hpp"   // (round 36 part C7, patch 0192)
#include "vgpu/host_gpu_r37_fwspeed.hpp"   // (round 37 part G, patch 0201)
extern "C" int vgpu_turbo_card_op_v1(int device, const void* op);
extern "C" void vgpu_turbo_note_host_v1(int device, int path, long long rows, double work, double seconds);   // round 18 (runtime_api.cpp)
#include "vgpu/runtime/capture.hpp"
#include "vgpu/telemetry.hpp"

namespace {

bool quiet() {
  const char* q = std::getenv("VGPU_QUIET");
  return q && q[0] == '1';
}
bool trace() {
  const char* t = std::getenv("VGPU_TRACE");
  return t && t[0] == '1';
}

// The size of one element of each attribute type, as cuDNN's header defines
// the types: enums are ints, BOOLEAN is a C++ bool, FRACTION two int64s.
size_t elem_size(cudnnBackendAttributeType_t t) {
  switch (t) {
    case CUDNN_TYPE_HANDLE:
    case CUDNN_TYPE_VOID_PTR:
    case CUDNN_TYPE_BACKEND_DESCRIPTOR: return sizeof(void*);
    case CUDNN_TYPE_BOOLEAN: return sizeof(bool);
    case CUDNN_TYPE_INT64: return sizeof(int64_t);
    case CUDNN_TYPE_FLOAT: return sizeof(float);
    case CUDNN_TYPE_DOUBLE: return sizeof(double);
    case CUDNN_TYPE_CHAR: return sizeof(char);
    case CUDNN_TYPE_FRACTION: return sizeof(cudnnFraction_t);
    default: return sizeof(int32_t);  // the enums, and INT32
  }
}

struct Attr {
  cudnnBackendAttributeType_t type = CUDNN_TYPE_INT64;
  int64_t count = 0;
  std::vector<uint8_t> bytes;
};

struct R36Conv;   // round 36 part R (patch 0153, cudnn_r28_libs2.inc)
struct R36Card {   // round 36 part N6 (patch 0178, cudnn_r36_convplan.inc): the card's engine configuration a program was given
  int64_t id = 0;       // the runtime's name for it, the device + 1 in the bits from 48 on
  bool tf32 = false;    // its engine notes TENSOR_CORE
  R36Card() = default;
  R36Card(const R36Card&) = delete;
  R36Card& operator=(const R36Card&) = delete;
  ~R36Card() {   // (patch 0190: the program destroyed the last descriptor that names it)
    if (id) vgpu_turbo_lib2_engines_drop_v1(static_cast<int>(id >> 48) - 1, id & ((1ll << 48) - 1));
  }
};
struct R37GraphPlan {   // round 37 part G (patch 0201): a plan's kept convolution, for its replays in a CUDA graph
  std::mutex mu;
  bool tried = false;
  std::shared_ptr<const R36Conv> conv;
};
struct Desc {
  cudnnBackendDescriptorType_t type;
  bool finalized = false;
  std::map<cudnnBackendAttributeName_t, Attr> attrs;
  // Descriptors this one made itself and hands out by copy (an engine
  // configuration's engine): kept for as long as this one lives.
  std::vector<std::unique_ptr<Desc>> owned;
  std::shared_ptr<const R36Conv> r36_conv;   // (a plan's kept convolution, VGPU_HOST_GPU_CONVHOT; under g_mu; not copied with the descriptor)
  bool r36_tried = false;
  std::shared_ptr<R37GraphPlan> r37_graph;   // (what the graphs this plan is recorded in share, patch 0201; under g_mu; not copied with the descriptor)
  std::shared_ptr<const R36Card> r36_card;   // (an engine or a configuration that stands for one of the card's, VGPU_HOST_GPU_CONVPLAN; copied with the descriptor)

  const Attr* get(cudnnBackendAttributeName_t n) const {
    auto it = attrs.find(n);
    return it == attrs.end() ? nullptr : &it->second;
  }
  int64_t i64(cudnnBackendAttributeName_t n, int64_t dflt = 0) const {
    const Attr* a = get(n);
    if (!a || a->count < 1) return dflt;
    int64_t v = 0;
    std::memcpy(&v, a->bytes.data(), std::min<size_t>(a->bytes.size(), sizeof v));
    if (a->type != CUDNN_TYPE_INT64) v = static_cast<int32_t>(v);  // an enum or INT32
    return v;
  }
  std::vector<int64_t> i64s(cudnnBackendAttributeName_t n) const {
    const Attr* a = get(n);
    std::vector<int64_t> v;
    if (!a) return v;
    v.resize(static_cast<size_t>(a->count));
    if (a->type == CUDNN_TYPE_INT64) std::memcpy(v.data(), a->bytes.data(), v.size() * 8);
    return v;
  }
  Desc* desc(cudnnBackendAttributeName_t n, size_t i = 0) const {
    const Attr* a = get(n);
    if (!a || a->type != CUDNN_TYPE_BACKEND_DESCRIPTOR || static_cast<size_t>(a->count) <= i) return nullptr;
    Desc* d = nullptr;
    std::memcpy(&d, a->bytes.data() + i * sizeof(void*), sizeof(void*));
    return d;
  }
  void set(cudnnBackendAttributeName_t n, cudnnBackendAttributeType_t t, int64_t count, const void* p) {
    Attr& a = attrs[n];
    a.type = t;
    a.count = count;
    a.bytes.assign(static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + elem_size(t) * count);
  }
};

// A descriptor stored in another's attribute is copied, as cuDNN copies it:
// cudnn-frontend destroys its tensor and operation descriptors as soon as the
// graph that uses them is built, so a pointer kept to the caller's would
// dangle. The copy is deep and owned by the descriptor that holds it.
std::unique_ptr<Desc> clone(const Desc* src);

void assign(Desc* dst, const Desc* src) {
  dst->type = src->type;
  dst->finalized = src->finalized;
  dst->attrs.clear();
  dst->r36_conv.reset(), dst->r36_tried = false, dst->r37_graph.reset();
  dst->r36_card = src->r36_card;
  std::vector<std::unique_ptr<Desc>> keep;
  keep.swap(dst->owned);  // src may be one of dst's own children
  for (const auto& [name, a] : src->attrs) {
    Attr copy = a;
    if (a.type == CUDNN_TYPE_BACKEND_DESCRIPTOR) {
      for (int64_t i = 0; i < a.count; ++i) {
        Desc* child = nullptr;
        std::memcpy(&child, a.bytes.data() + i * sizeof(void*), sizeof(void*));
        Desc* mine = nullptr;
        if (child) {
          dst->owned.push_back(clone(child));
          mine = dst->owned.back().get();
        }
        std::memcpy(copy.bytes.data() + i * sizeof(void*), &mine, sizeof(void*));
      }
    }
    dst->attrs[name] = std::move(copy);
  }
}

std::unique_ptr<Desc> clone(const Desc* src) {
  auto d = std::make_unique<Desc>();
  assign(d.get(), src);
  return d;
}

std::mutex g_mu;
std::set<const Desc*> g_live;
bool live(const void* p) {
  std::lock_guard<std::mutex> l(g_mu);
  return p && g_live.count(static_cast<const Desc*>(p));
}

cudnnStatus_t refuse(const char* what, const std::string& why) {
  if (!quiet()) std::fprintf(stderr, "[vgpu] %s: %s\n", what, why.c_str());
  return CUDNN_STATUS_NOT_SUPPORTED;
}

// ---- the graph: tensors, operations, and running them ------------------------

namespace vc = vgpu_cudnn;

// A tensor as an operation names it. Virtual tensors live only inside the
// graph (here, on the host between operations); by-value tensors are scalars
// whose variant-pack pointer is host memory.
struct GTensor {
  vc::Layout l;  // logical dims (a vectorized dimension counts elements, not vectors) and strides
  int64_t uid = 0;
  bool is_virtual = false, by_value = false;
  // A vectorized tensor (CUDNN_ATTR_TENSOR_VECTOR_COUNT): dimension vdim
  // holds vectors of vcount elements, each vector contiguous, and the
  // descriptor's dimensions and strides count vectors -- the graph API's form
  // of NCHW_VECT_C (INT8x4, INT8x32). l has the element count; mem_dims and
  // mem_strides are the descriptor's own.
  int64_t vcount = 1;
  int vdim = -1;
  // A filter reordered for the INT8x32 tensor-core kernels (CUDNN_TENSOR_REORDERING_INT8x32): its memory holds
  // what cudnnReorderFilterAndBias makes of the plain [K][C/32][R][S][32] filter.
  bool int8x32_reordered = false;
  int64_t mem_dims[vc::kMaxRank] = {}, mem_strides[vc::kMaxRank] = {};
  // A ragged tensor (CUDNN_ATTR_TENSOR_RAGGED_OFFSET_DESC): batch b's first
  // element is at offset[b] * mult elements rather than b * strides[0] --
  // packed variable-length sequences (THD) in attention.
  std::shared_ptr<GTensor> ragged;
  int64_t ragged_mult = 1;
  // A by-value tensor's compile-time constant (CUDNN_ATTR_TENSOR_CONSTANT_VALUE),
  // used when the variant pack gives it no pointer.
  std::vector<uint8_t> constant;
};

bool tensor_of(const Desc* d, GTensor* t, std::string* why) {
  if (!d || d->type != CUDNN_BACKEND_TENSOR_DESCRIPTOR) { *why = "a tensor is missing"; return false; }
  const std::vector<int64_t> dims = d->i64s(CUDNN_ATTR_TENSOR_DIMENSIONS), strides = d->i64s(CUDNN_ATTR_TENSOR_STRIDES);
  t->uid = d->i64(CUDNN_ATTR_TENSOR_UNIQUE_ID);
  t->l.type = static_cast<cudnnDataType_t>(d->i64(CUDNN_ATTR_TENSOR_DATA_TYPE));
  const Attr* v = d->get(CUDNN_ATTR_TENSOR_IS_VIRTUAL);
  t->is_virtual = v && !v->bytes.empty() && v->bytes[0];
  const Attr* bv = d->get(CUDNN_ATTR_TENSOR_IS_BY_VALUE);
  t->by_value = bv && !bv->bytes.empty() && bv->bytes[0];
  if (dims.empty() || dims.size() != strides.size() || dims.size() > static_cast<size_t>(vc::kMaxRank)) {
    *why = "tensor " + std::to_string(t->uid) + " has " + std::to_string(dims.size()) + " dimensions and " +
           std::to_string(strides.size()) + " strides";
    return false;
  }
  t->vcount = d->i64(CUDNN_ATTR_TENSOR_VECTOR_COUNT, 1);
  if (t->vcount != 1) {
    t->vdim = static_cast<int>(d->i64(CUDNN_ATTR_TENSOR_VECTORIZED_DIMENSION, -1));
    if (t->vcount < 1 || t->vdim < 0 || t->vdim >= static_cast<int>(dims.size()) || t->is_virtual) {
      *why = "tensor " + std::to_string(t->uid) + ": a vectorized tensor needs a vectorized dimension inside it, and "
             "cannot be virtual";
      return false;
    }
  }
  if (const Desc* rd = d->desc(CUDNN_ATTR_TENSOR_RAGGED_OFFSET_DESC)) {
    t->ragged = std::make_shared<GTensor>();
    std::string w;
    if (!tensor_of(rd, t->ragged.get(), &w) || t->ragged->ragged || t->ragged->is_virtual ||
        (t->ragged->l.type != CUDNN_DATA_INT32 && t->ragged->l.type != CUDNN_DATA_INT64) ||
        t->ragged->l.count() < static_cast<size_t>(dims[0]) + 1) {
      *why = "tensor " + std::to_string(t->uid) + ": its ragged offsets must be an INT32 or INT64 device tensor with " +
             "one more element than the first dimension" + (w.empty() ? "" : " (" + w + ")");
      return false;
    }
    t->ragged_mult = d->i64(CUDNN_ATTR_TENSOR_RAGGED_OFFSET_MULTIPLIER, 1);
    if (t->ragged_mult < 1) { *why = "tensor " + std::to_string(t->uid) + ": the ragged offset multiplier is below 1"; return false; }
  }
  if (const Attr* cv = d->get(CUDNN_ATTR_TENSOR_CONSTANT_VALUE)) t->constant = cv->bytes;
  // A reordered filter: INT8x32's interleaving for the tensor cores, the layout cudnnReorderFilterAndBias makes
  // (vgpu_cudnn::x32_filter_map, measured on an RTX 3060). The other reorderings (F16x16, and FP8's 128x4 blocks
  // of scale factors) are in layouts that were not measured here.
  const int64_t reorder = d->i64(CUDNN_ATTR_TENSOR_REORDERING_MODE, CUDNN_TENSOR_REORDERING_NONE);
  if (reorder == CUDNN_TENSOR_REORDERING_INT8x32) {
    if (t->l.type != CUDNN_DATA_INT8 || t->vcount != 32 || t->vdim != 1 || dims.size() < 3) {
      *why = "tensor " + std::to_string(t->uid) + " is reordered as INT8x32, which needs an INT8 filter whose channel dimension "
             "holds vectors of 32";
      return false;
    }
    t->int8x32_reordered = true;
  } else if (reorder != CUDNN_TENSOR_REORDERING_NONE) {
    *why = "tensor " + std::to_string(t->uid) + " is reordered (F16x16 or FP8 128x4 interleaving), which is not supported";
    return false;
  }
  if (!vc::storable(t->l.type)) {
    *why = std::string("tensor ") + std::to_string(t->uid) + " has data type " + vc::type_name(t->l.type) +
           ", which is not supported";
    return false;
  }
  t->l.rank = static_cast<int>(dims.size());
  for (int i = 0; i < t->l.rank; ++i) {
    // A stride of 0 broadcasts (a by-value or [1..] scalar may say so).
    if (dims[i] <= 0 || strides[i] < 0) { *why = "tensor " + std::to_string(t->uid) + " has a nonpositive extent or negative stride"; return false; }
    t->mem_dims[i] = dims[i], t->mem_strides[i] = strides[i];
    t->l.dims[i] = dims[i] * (i == t->vdim ? t->vcount : 1), t->l.strides[i] = strides[i];
  }
  if (t->vcount != 1) vc::packed_strides(t->l.rank, t->l.dims, false, t->l.strides);
  return true;
}

// Each logical element's offset, in elements, from the tensor's base pointer:
// strided, vectorized or ragged (offs: the ragged offsets, read already).
//
// A ragged tensor's elements past its last offset (the end of the packed
// data) are -1: not read (0) and not written. Others past a batch's own
// length land in the next batch's rows, which come later in logical order
// and so overwrite them, as the hardware's writes of only the valid rows
// leave them.
std::vector<int64_t> element_offsets(const GTensor& t, const std::vector<double>* offs = nullptr) {
  const vc::Layout& L = t.l;
  std::vector<int64_t> o(L.count());
  const int64_t end = offs && offs->size() > static_cast<size_t>(L.dims[0])
                          ? static_cast<int64_t>((*offs)[static_cast<size_t>(L.dims[0])]) * t.ragged_mult : -1;
  // In pieces over the host's threads: each starts from its first element's multi-index and walks with counters.
  vgpu::hostpar::for_range(o.size(), static_cast<uint64_t>(L.rank) * 4 + 4, [&](size_t pb, size_t pe) {
    int64_t at[vc::kMaxRank] = {};
    size_t rest = pb;
    for (int d = L.rank; d-- > 0;) {
      at[d] = static_cast<int64_t>(rest % static_cast<size_t>(L.dims[d]));
      rest /= static_cast<size_t>(L.dims[d]);
    }
    for (size_t i = pb; i < pe; ++i) {
      int64_t off = 0;
      for (int d = 0; d < L.rank; ++d) {
        int64_t idx = at[d];
        if (d == t.vdim) {
          off += (idx / t.vcount) * t.mem_strides[d] * t.vcount + idx % t.vcount;
          continue;
        }
        if (d == 0 && offs) { off += static_cast<int64_t>((*offs)[static_cast<size_t>(idx)]) * t.ragged_mult; continue; }
        off += idx * t.mem_strides[d] * (t.vdim >= 0 ? t.vcount : 1);
      }
      o[i] = end >= 0 && off >= end ? -1 : off;
      for (int d = L.rank; d-- > 0;) {
        if (++at[d] < L.dims[d]) break;
        at[d] = 0;
      }
    }
  });
  if (t.int8x32_reordered && !o.empty()) {
    // The plain byte at o[i] sits where the reordering moved it (K rows of L bytes, K padded to 8 rows).
    const int64_t K = L.dims[0], cols = static_cast<int64_t>(o.size()) / K;
    std::vector<int64_t> moved(o.size(), -1);
    vc::x32_filter_map(K, cols, static_cast<size_t>((K + 7) / 8 * 8 * cols),
                       [&](size_t at_byte, int64_t from) { if (from >= 0) moved[static_cast<size_t>(from)] = static_cast<int64_t>(at_byte); });
    for (auto& v : o)
      if (v >= 0) v = moved[static_cast<size_t>(v)];
  }
  return o;
}

// Reads (gathers) or writes (scatters) a tensor at the given element offsets.
bool gather(cudnnDataType_t type, const void* dev, const std::vector<int64_t>& offs, std::vector<double>* out) {
  out->assign(offs.size(), 0.0);
  if (offs.empty()) return true;
  if (!dev) return false;
  const size_t eb = vc::type_bytes(type);
  int64_t hi = 0;
  for (int64_t o : offs) hi = std::max(hi, o + 1);
  std::vector<uint8_t> raw(static_cast<size_t>(hi) * eb);
  if (hi && cudaMemcpy(raw.data(), dev, raw.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
  for (size_t i = 0; i < offs.size(); ++i)
    if (offs[i] >= 0) (*out)[i] = vc::decode(type, raw.data() + offs[i] * eb);
  return true;
}
bool scatter(cudnnDataType_t type, void* dev, const std::vector<int64_t>& offs, const std::vector<double>& v) {
  if (offs.empty()) return true;
  if (!dev || v.size() < offs.size()) return false;
  const size_t eb = vc::type_bytes(type);
  int64_t hi = 0;
  for (int64_t o : offs) hi = std::max(hi, o + 1);
  if (!hi) return true;
  std::vector<uint8_t> raw(static_cast<size_t>(hi) * eb);
  // What lies between the elements belongs to someone else: keep it.
  if (cudaMemcpy(raw.data(), dev, raw.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
  for (size_t i = 0; i < offs.size(); ++i)
    if (offs[i] >= 0) vc::encode(type, v[i], raw.data() + offs[i] * eb);
  return cudaMemcpy(dev, raw.data(), raw.size(), cudaMemcpyHostToDevice) == cudaSuccess;
}

double scalar(const Desc* op, cudnnBackendAttributeName_t n, double dflt) {
  const Attr* a = op->get(n);
  if (!a || a->count < 1) return dflt;
  if (a->type == CUDNN_TYPE_DOUBLE) { double d; std::memcpy(&d, a->bytes.data(), 8); return d; }
  if (a->type == CUDNN_TYPE_FLOAT) { float f; std::memcpy(&f, a->bytes.data(), 4); return f; }
  return dflt;
}

// What an operation is, which tensors it reads and writes, and its settings,
// checked: everything a graph's finalization needs to accept it and its
// execution needs to run it.
enum class Kind { ConvFwd, ConvData, ConvFilter, Matmul, Pointwise, Reduction, NormFwd, NormBwd, PoolFwd, PoolBwd, Concat,
                  Reshape, Transpose, Slice, Rng, GenStats, Softmax, BandMask, SdpaFwd, SdpaBwd, PagedLoad, MoeFwd, Rope, NoEngine };

// An operation's tensors, by role: which of an Op's inputs (or, for an
// output role, which of {out, more...}) each is; -1 when the graph does not
// give it.
enum Role { kX, kScale, kBias, kEps, kMean, kInv, kFactor, kRunMeanIn, kRunVarIn, kDy,
            kY, kMeanOut, kInvOut, kRunMeanOut, kRunVarOut, kDx, kDscale, kDbias,
            // matmul overrides; resampling's index tensor
            kMOverride, kNOverride, kKOverride, kIdx,
            // RNG
            kSeed, kOffset,
            // softmax and attention
            kSink, kStats, kMax, kSumExp, kFill, kSeqQ, kSeqKV, kLeft, kShift,
            kQ, kK, kV, kO, kDO, kDQ, kDK, kDV, kRngDump, kPageK, kPageV, kDSink, kCuQ, kCuKV,
            // FP8 attention: descale factors of Q, K, V and S, scale factors of S and O, amax of S and O
            kDescQ, kDescK, kDescV, kDescS, kScaleS, kScaleO, kAmaxS, kAmaxO,
            // MoE grouped matmul; rotary embedding
            kWeight, kFirstOffset, kTokenIndex, kTokenKs, kFreqs,
            // statistics generation; paged cache load
            kSum, kSqSum, kContainer, kPageTable, kSeqLen,
            kRoles };

struct Op {
  Kind kind;
  const Desc* desc;
  std::vector<GTensor> in;   // the roles below, in order
  GTensor out;
  // Convolutions: in = {x, w} (forward), {dy, w} (data), {dy, x} (filter).
  vc::ConvGeom geom;
  double alpha = 1.0, beta = 0.0, alpha2 = 1.0;
  vc::Accum acc = vc::Accum::Exact;
  // Convolutions: the plan's engine reads FP32 inputs as TF32 (engine global index 1, numerical note TF32).
  bool tf32 = false;
  int64_t r36_cfg = 0;   // (round 36 part N6, patch 0178: R36Card's id when the plan was made from one of the card's configurations)
  // Pointwise: the mode and its parameters; in = {x}, {x, b}, {x, b, t} or,
  // for a backward mode, {dy, x}.
  cudnnPointwiseMode_t pw = CUDNN_POINTWISE_ADD;
  double lower = 0.0, upper = 0.0, slope = 0.0, elu_alpha = 1.0, softplus_beta = 1.0, swish_beta = 1.0;
  bool has_upper = false;
  int64_t axis = -1;
  // Reduction: the operator. Matmul: in = {a, b}.
  cudnnReduceTensorOp_t red = CUDNN_REDUCE_TENSOR_ADD;
  // Normalization: the mode, whether it trains, the outputs beyond `out`,
  // and where each role is (an index into in, or for an output role into
  // {out, more...}).
  // Resampling (pooling): the mode, how padding reads, and the window.
  cudnnResampleMode_t resample = CUDNN_RESAMPLE_MAXPOOL;
  cudnnPaddingMode_t padding = CUDNN_ZERO_PAD;
  int nsp = 0;
  int64_t win[3] = {1, 1, 1}, pre[3] = {0, 0, 0}, post[3] = {0, 0, 0}, pstr[3] = {1, 1, 1};
  cudnnBackendNormMode_t norm = CUDNN_LAYER_NORM;
  bool training = false;
  // Resampling by interpolation: fractional window, strides and paddings.
  double fwin[3] = {1, 1, 1}, fpre[3] = {0, 0, 0}, fpost[3] = {0, 0, 0}, fstr[3] = {1, 1, 1};
  // Matmul: the value an element outside an overridden M x N is given.
  double pad_value = 0.0;
  // Reshape: view-only (the same memory through other dims and strides) or
  // logical (row-major order kept). Transpose: the permutation. Slice: per
  // dimension start, limit and stride.
  bool view_only = true;
  std::vector<int64_t> perm, start, limit, sstride;
  // RNG: the distribution and its parameters; the seed when it is a value.
  cudnnRngDistribution_t dist = CUDNN_RNG_DISTRIBUTION_BERNOULLI;
  double prob = 0.5, umin = 0.0, umax = 1.0, nmean = 0.0, nstd = 1.0;
  int64_t seed = 0;
  // Diagonal band mask: the comparison.
  cudnnPointwiseMode_t cmp = CUDNN_POINTWISE_CMP_GE;
  // Attention: dropout probability; the pre-softmax subgraph (its schedule,
  // input and output) and the softmax's own operation, when given.
  double dropout = 0.0;
  std::shared_ptr<std::vector<struct Op>> sub;
  int64_t sub_in = 0, sub_out = 0;
  std::shared_ptr<struct Op> softmax;
  // An operation this library computes but no cuDNN engine offers on the
  // RTX 3060 it follows (cuDNN 9.27): the graph finalizes, the heuristics
  // return no configuration, and this says why (the reason cuDNN's own
  // support check gives). Such an operation is never run.
  std::string gap;
  // An operation whose engine the heuristics offer but whose execution plan
  // cannot be built (cudnn-frontend's build_plans fails with "No valid
  // execution plans built"): why.
  std::string late_gap;
  // Multi-GPU batch normalization: the unique ids of the peer statistics tensors.
  std::vector<int64_t> peers;
  // MoE grouped matmul: the routing mode (cudnnMoeGroupedMatmulMode_t's value) and top-k;
  // rotary embedding: the output scale and the rotated width (0: all of it).
  int64_t moe_mode = 0, top_k = 1, rope_dim = 0;
  double out_scale = 1.0;
  bool rope_bwd = false;
  std::vector<GTensor> more;
  int role[kRoles];
  Op() { for (int& r : role) r = -1; }
};

const char* op_name(cudnnBackendDescriptorType_t t) {
  switch (t) {
    case CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR: return "convolution forward";
    case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR: return "convolution backward-data";
    case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR: return "convolution backward-filter";
    case CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR: return "matmul";
    case CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR: return "pointwise";
    case CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR: return "reduction";
    case CUDNN_BACKEND_OPERATION_GEN_STATS_DESCRIPTOR: return "generate-statistics";
    case CUDNN_BACKEND_OPERATION_BN_FINALIZE_STATISTICS_DESCRIPTOR: return "BN finalize-statistics";
    case CUDNN_BACKEND_OPERATION_BN_BWD_WEIGHTS_DESCRIPTOR: return "BN backward-weights";
    case CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR: return "resample forward";
    case CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR: return "resample backward";
    case CUDNN_BACKEND_OPERATION_CONCAT_DESCRIPTOR: return "concatenate";
    case CUDNN_BACKEND_OPERATION_SIGNAL_DESCRIPTOR: return "signal";
    case CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR: return "normalization forward";
    case CUDNN_BACKEND_OPERATION_NORM_BACKWARD_DESCRIPTOR: return "normalization backward";
    case CUDNN_BACKEND_OPERATION_RESHAPE_DESCRIPTOR: return "reshape";
    case CUDNN_BACKEND_OPERATION_RNG_DESCRIPTOR: return "random number generation";
    case CUDNN_BACKEND_OPERATION_PAGED_CACHE_LOAD_DESCRIPTOR: return "paged cache load";
    case CUDNN_BACKEND_OPERATION_BLOCK_SCALE_QUANTIZE_DESCRIPTOR: return "block-scale quantize";
    case CUDNN_BACKEND_OPERATION_BLOCK_SCALE_DEQUANTIZE_DESCRIPTOR: return "block-scale dequantize";
    case CUDNN_BACKEND_OPERATION_EXPAND_BAND_MATRIX_DESCRIPTOR: return "expand band matrix";
    case CUDNN_BACKEND_OPERATION_CONTRACT_BAND_MATRIX_DESCRIPTOR: return "contract band matrix";
    case CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR: return "scaled dot-product attention forward";
    case CUDNN_BACKEND_OPERATION_SDPA_BWD_DESCRIPTOR: return "scaled dot-product attention backward";
    case CUDNN_BACKEND_OPERATION_MOE_GROUPED_MATMUL_DESCRIPTOR: return "MoE grouped matmul";
    case CUDNN_BACKEND_OPERATION_DIAGONAL_BAND_MASK_DESCRIPTOR: return "diagonal band mask";
    case CUDNN_BACKEND_OPERATION_SOFTMAX_DESCRIPTOR: return "softmax";
    case CUDNN_BACKEND_OPERATION_TRANSPOSE_DESCRIPTOR: return "transpose";
    case CUDNN_BACKEND_OPERATION_SLICE_DESCRIPTOR: return "slice";
    case CUDNN_BACKEND_OPERATION_MOE_GROUPED_MATMUL_BWD_DESCRIPTOR: return "MoE grouped matmul backward";
    case CUDNN_BACKEND_OPERATION_ROPE_FWD_DESCRIPTOR: return "rotary position embedding forward";
    case CUDNN_BACKEND_OPERATION_ROPE_BWD_DESCRIPTOR: return "rotary position embedding backward";
    default: return nullptr;
  }
}

enum class Arity { Unary, Binary, Ternary, Backward, Unknown };
Arity arity(cudnnPointwiseMode_t m) {
  switch (m) {
    case CUDNN_POINTWISE_ADD: case CUDNN_POINTWISE_ADD_SQUARE: case CUDNN_POINTWISE_DIV: case CUDNN_POINTWISE_MAX:
    case CUDNN_POINTWISE_MIN: case CUDNN_POINTWISE_MOD: case CUDNN_POINTWISE_MUL: case CUDNN_POINTWISE_POW:
    case CUDNN_POINTWISE_SUB: case CUDNN_POINTWISE_ATAN2: case CUDNN_POINTWISE_CMP_EQ: case CUDNN_POINTWISE_CMP_NEQ:
    case CUDNN_POINTWISE_CMP_GT: case CUDNN_POINTWISE_CMP_GE: case CUDNN_POINTWISE_CMP_LT: case CUDNN_POINTWISE_CMP_LE:
    case CUDNN_POINTWISE_LOGICAL_AND: case CUDNN_POINTWISE_LOGICAL_OR:
      return Arity::Binary;
    case CUDNN_POINTWISE_ABS: case CUDNN_POINTWISE_CEIL: case CUDNN_POINTWISE_COS: case CUDNN_POINTWISE_EXP:
    case CUDNN_POINTWISE_FLOOR: case CUDNN_POINTWISE_LOG: case CUDNN_POINTWISE_NEG: case CUDNN_POINTWISE_RSQRT:
    case CUDNN_POINTWISE_SIN: case CUDNN_POINTWISE_SQRT: case CUDNN_POINTWISE_TAN: case CUDNN_POINTWISE_ERF:
    case CUDNN_POINTWISE_IDENTITY: case CUDNN_POINTWISE_RECIPROCAL: case CUDNN_POINTWISE_LOGICAL_NOT:
    case CUDNN_POINTWISE_GEN_INDEX:
    case CUDNN_POINTWISE_RELU_FWD: case CUDNN_POINTWISE_TANH_FWD: case CUDNN_POINTWISE_SIGMOID_FWD:
    case CUDNN_POINTWISE_ELU_FWD: case CUDNN_POINTWISE_GELU_FWD: case CUDNN_POINTWISE_SOFTPLUS_FWD:
    case CUDNN_POINTWISE_SWISH_FWD: case CUDNN_POINTWISE_GELU_APPROX_TANH_FWD:
      return Arity::Unary;
    case CUDNN_POINTWISE_RELU_BWD: case CUDNN_POINTWISE_TANH_BWD: case CUDNN_POINTWISE_SIGMOID_BWD:
    case CUDNN_POINTWISE_ELU_BWD: case CUDNN_POINTWISE_GELU_BWD: case CUDNN_POINTWISE_SOFTPLUS_BWD:
    case CUDNN_POINTWISE_SWISH_BWD: case CUDNN_POINTWISE_GELU_APPROX_TANH_BWD:
      return Arity::Backward;
    case CUDNN_POINTWISE_BINARY_SELECT:
      return Arity::Ternary;
    default:
      return Arity::Unknown;
  }
}

// a at c's rank: a lower-rank tensor (cudnn-frontend's scalars are [1])
// lines up with c's last dimensions, the leading ones of extent 1.
vc::Layout at_rank(const vc::Layout& a, int rank) {
  if (a.rank >= rank) return a;
  vc::Layout r = a;
  r.rank = rank;
  const int k = rank - a.rank;
  for (int i = rank; i-- > 0;) {
    r.dims[i] = i >= k ? a.dims[i - k] : 1;
    r.strides[i] = i >= k ? a.strides[i - k] : 0;
  }
  return r;
}

// Every dimension of a is c's or 1, at c's rank.
bool broadcasts(const vc::Layout& a0, const vc::Layout& c) {
  const vc::Layout a = at_rank(a0, c.rank);
  if (a.rank != c.rank) return false;
  for (int i = 0; i < a.rank; ++i)
    if (a.dims[i] != c.dims[i] && a.dims[i] != 1) return false;
  return true;
}

// Every dimension of a is c's or divides it (a group of c's entries per
// entry of a: grouped-query heads, group normalization's statistics).
bool divides(const vc::Layout& a, const vc::Layout& c) {
  if (a.rank != c.rank) return false;
  for (int i = 0; i < a.rank; ++i)
    if (a.dims[i] < 1 || c.dims[i] % a.dims[i]) return false;
  return true;
}

bool schedule_ops(const Desc* graph, std::vector<Op>* order, std::string* why, const std::set<int64_t>& free_inputs);

bool op_of(const Desc* d, Op* op, std::string* why) {
  op->desc = d;
  auto tensor = [&](cudnnBackendAttributeName_t n, const char* role, GTensor* t) {
    std::string w;
    if (tensor_of(d->desc(n), t, &w)) return true;
    *why = std::string(op_name(d->type)) + ": " + role + ": " + w;
    return false;
  };
  auto conv = [&](cudnnBackendAttributeName_t cn, const vc::Layout& x, const vc::Layout& w, const vc::Layout& y) {
    const Desc* c = d->desc(cn);
    if (!c || c->type != CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR) { *why = "the convolution's settings are missing"; return false; }
    const int nsp = static_cast<int>(c->i64(CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS));
    const auto pre = c->i64s(CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS), post = c->i64s(CUDNN_ATTR_CONVOLUTION_POST_PADDINGS);
    const auto str = c->i64s(CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES), dil = c->i64s(CUDNN_ATTR_CONVOLUTION_DILATIONS);
    const size_t s = static_cast<size_t>(nsp);
    if (nsp < 1 || nsp > 3 || pre.size() != s || str.size() != s || dil.size() != s) {
      *why = "the convolution's settings are incomplete (spatial " + std::to_string(nsp) + ", pads " +
             std::to_string(pre.size()) + ", strides " + std::to_string(str.size()) + ", dilations " +
             std::to_string(dil.size()) + ")";
      return false;
    }
    // Post paddings may differ from pre paddings (TensorFlow's SAME padding):
    // the output's extent follows from both, positions from the pre ones.
    if (!post.empty() && post.size() != s) { *why = "the convolution's post paddings are incomplete"; return false; }
    const bool flip = c->i64(CUDNN_ATTR_CONVOLUTION_CONV_MODE) == CUDNN_CONVOLUTION;
    if (!vc::conv_geometry(x, w, y, nsp, pre.data(), str.data(), dil.data(), flip, &op->geom, why,
                           post.empty() ? nullptr : post.data()))
      return false;
    const cudnnDataType_t ct = static_cast<cudnnDataType_t>(c->i64(CUDNN_ATTR_CONVOLUTION_COMP_TYPE, CUDNN_DATA_FLOAT));
    op->acc = ct == CUDNN_DATA_HALF ? vc::Accum::Half : vc::Accum::Exact;
    return true;
  };
  // Each role's tensor, if set: inputs go to in, outputs to out (the
  // first) and then more.
  bool have_out = false;
  auto take = [&](cudnnBackendAttributeName_t n, int r, bool required, bool output) {
    if (!d->desc(n)) {
      if (required) *why = std::string(op_name(d->type)) + ": a required tensor is missing";
      return !required;
    }
    GTensor t;
    if (!tensor(n, "a tensor", &t)) return false;
    if (output) {
      if (!have_out) {
        op->out = t;
        op->role[r] = 0;
        have_out = true;
      } else {
        op->more.push_back(t);
        op->role[r] = static_cast<int>(op->more.size());
      }
    } else {
      op->in.push_back(t);
      op->role[r] = static_cast<int>(op->in.size() - 1);
    }
    return true;
  };
  switch (d->type) {
    case CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR: {
      GTensor x, w;
      op->kind = Kind::ConvFwd;
      if (!tensor(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X, "x", &x) ||
          !tensor(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W, "w", &w) ||
          !tensor(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y, "y", &op->out))
        return false;
      op->in = {x, w};
      op->alpha = scalar(d, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA, 1.0);
      op->beta = scalar(d, CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA, 0.0);
      return conv(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC, x.l, w.l, op->out.l);
    }
    case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR: {
      GTensor dy, w;
      op->kind = Kind::ConvData;
      if (!tensor(CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY, "dy", &dy) ||
          !tensor(CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_W, "w", &w) ||
          !tensor(CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX, "dx", &op->out))
        return false;
      op->in = {dy, w};
      op->alpha = scalar(d, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_ALPHA, 1.0);
      op->beta = scalar(d, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_BETA, 0.0);
      return conv(CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_CONV_DESC, op->out.l, w.l, dy.l);
    }
    case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR: {
      GTensor dy, x;
      op->kind = Kind::ConvFilter;
      if (!tensor(CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY, "dy", &dy) ||
          !tensor(CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X, "x", &x) ||
          !tensor(CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DW, "dw", &op->out))
        return false;
      op->in = {dy, x};
      op->alpha = scalar(d, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_ALPHA, 1.0);
      op->beta = scalar(d, CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_BETA, 0.0);
      return conv(CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_CONV_DESC, x.l, op->out.l, dy.l);
    }
    case CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR: {
      GTensor a, b;
      op->kind = Kind::Matmul;
      if (!tensor(CUDNN_ATTR_OPERATION_MATMUL_ADESC, "a", &a) || !tensor(CUDNN_ATTR_OPERATION_MATMUL_BDESC, "b", &b) ||
          !tensor(CUDNN_ATTR_OPERATION_MATMUL_CDESC, "c", &op->out))
        return false;
      const Desc* md = d->desc(CUDNN_ATTR_OPERATION_MATMUL_DESC);
      if (!md || md->type != CUDNN_BACKEND_MATMUL_DESCRIPTOR) { *why = "matmul: the matmul descriptor is missing"; return false; }
      const auto ct = static_cast<cudnnDataType_t>(md->i64(CUDNN_ATTR_MATMUL_COMP_TYPE, CUDNN_DATA_FLOAT));
      op->acc = ct == CUDNN_DATA_HALF ? vc::Accum::Half : vc::Accum::Exact;
      op->pad_value = scalar(md, CUDNN_ATTR_MATMUL_PADDING_VALUE, 0.0);
      const vc::Layout &A = a.l, &B = b.l, &C = op->out.l;
      const int r = C.rank;
      if (r < 2 || A.rank != r || B.rank != r || A.dims[r - 1] != B.dims[r - 2] || A.dims[r - 2] != C.dims[r - 2] ||
          B.dims[r - 1] != C.dims[r - 1]) {
        *why = "matmul: a [.., M, K], b [.., K, N] and c [.., M, N] do not fit together";
        return false;
      }
      // A batch dimension of a or b is c's, 1 (broadcast) or a divisor of
      // c's, each of its entries then serving a consecutive group of c's
      // (grouped-query attention's K and V heads).
      for (int i = 0; i < r - 2; ++i)
        if (C.dims[i] % A.dims[i] || C.dims[i] % B.dims[i]) {
          *why = "matmul: a batch dimension of a or b neither is c's nor divides it";
          return false;
        }
      op->in = {a, b};
      // Per-batch M, N and K: the leading rows, columns and terms each batch
      // really has (padded sequences); the rest of c is the padding value.
      if (!take(CUDNN_ATTR_OPERATION_MATMUL_GEMM_M_OVERRIDE_DESC, kMOverride, false, false) ||
          !take(CUDNN_ATTR_OPERATION_MATMUL_GEMM_N_OVERRIDE_DESC, kNOverride, false, false) ||
          !take(CUDNN_ATTR_OPERATION_MATMUL_GEMM_K_OVERRIDE_DESC, kKOverride, false, false))
        return false;
      for (int ro : {kMOverride, kNOverride, kKOverride}) {
        if (op->role[ro] < 0) continue;
        const vc::Layout& L = op->in[op->role[ro]].l;
        bool fits = L.rank == r;
        for (int i = 0; fits && i < r; ++i) fits = i < r - 2 ? C.dims[i] % L.dims[i] == 0 : L.dims[i] == 1;
        if (!fits) { *why = "matmul: an M/N/K override is not [batch.., 1, 1] over c's batch"; return false; }
      }
      return true;
    }
    case CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR: {
      op->kind = Kind::Pointwise;
      const Desc* pd = d->desc(CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR);
      if (!pd || pd->type != CUDNN_BACKEND_POINTWISE_DESCRIPTOR) { *why = "pointwise: the pointwise descriptor is missing"; return false; }
      op->pw = static_cast<cudnnPointwiseMode_t>(pd->i64(CUDNN_ATTR_POINTWISE_MODE));
      op->lower = scalar(pd, CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP, 0.0);
      op->has_upper = pd->get(CUDNN_ATTR_POINTWISE_RELU_UPPER_CLIP) != nullptr;
      op->upper = scalar(pd, CUDNN_ATTR_POINTWISE_RELU_UPPER_CLIP, 0.0);
      op->slope = scalar(pd, CUDNN_ATTR_POINTWISE_RELU_LOWER_CLIP_SLOPE, 0.0);
      op->elu_alpha = scalar(pd, CUDNN_ATTR_POINTWISE_ELU_ALPHA, 1.0);
      op->softplus_beta = scalar(pd, CUDNN_ATTR_POINTWISE_SOFTPLUS_BETA, 1.0);
      op->swish_beta = scalar(pd, CUDNN_ATTR_POINTWISE_SWISH_BETA, 1.0);
      op->axis = pd->i64(CUDNN_ATTR_POINTWISE_AXIS, -1);
      op->alpha = scalar(d, CUDNN_ATTR_OPERATION_POINTWISE_ALPHA1, 1.0);
      op->alpha2 = scalar(d, CUDNN_ATTR_OPERATION_POINTWISE_ALPHA2, 1.0);
      GTensor x, b, t;
      switch (arity(op->pw)) {
        case Arity::Unary:
          if (!tensor(CUDNN_ATTR_OPERATION_POINTWISE_XDESC, "x", &x) || !tensor(CUDNN_ATTR_OPERATION_POINTWISE_YDESC, "y", &op->out)) return false;
          op->in = {x};
          break;
        case Arity::Binary:
          if (!tensor(CUDNN_ATTR_OPERATION_POINTWISE_XDESC, "x", &x) || !tensor(CUDNN_ATTR_OPERATION_POINTWISE_BDESC, "b", &b) ||
              !tensor(CUDNN_ATTR_OPERATION_POINTWISE_YDESC, "y", &op->out))
            return false;
          op->in = {x, b};
          break;
        case Arity::Ternary:
          if (!tensor(CUDNN_ATTR_OPERATION_POINTWISE_XDESC, "x", &x) || !tensor(CUDNN_ATTR_OPERATION_POINTWISE_BDESC, "b", &b) ||
              !tensor(CUDNN_ATTR_OPERATION_POINTWISE_TDESC, "t", &t) || !tensor(CUDNN_ATTR_OPERATION_POINTWISE_YDESC, "y", &op->out))
            return false;
          op->in = {x, b, t};
          break;
        case Arity::Backward:
          if (!tensor(CUDNN_ATTR_OPERATION_POINTWISE_DYDESC, "dy", &b) || !tensor(CUDNN_ATTR_OPERATION_POINTWISE_XDESC, "x", &x) ||
              !tensor(CUDNN_ATTR_OPERATION_POINTWISE_DXDESC, "dx", &op->out))
            return false;
          op->in = {b, x};
          break;
        default:
          *why = "pointwise mode " + std::to_string(op->pw) + " is not supported";
          return false;
      }
      for (const GTensor& g : op->in)
        if (!broadcasts(g.l, op->out.l)) { *why = "pointwise: an input's dimensions are neither the output's nor 1"; return false; }
      if (op->pw == CUDNN_POINTWISE_GEN_INDEX && (op->axis < 0 || op->axis >= op->out.l.rank)) {
        *why = "pointwise GEN_INDEX: the axis is outside the tensor";
        return false;
      }
      return true;
    }
    case CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR: {
      GTensor x;
      op->kind = Kind::Reduction;
      if (!tensor(CUDNN_ATTR_OPERATION_REDUCTION_XDESC, "x", &x) || !tensor(CUDNN_ATTR_OPERATION_REDUCTION_YDESC, "y", &op->out))
        return false;
      const Desc* rd = d->desc(CUDNN_ATTR_OPERATION_REDUCTION_DESC);
      if (!rd || rd->type != CUDNN_BACKEND_REDUCTION_DESCRIPTOR) { *why = "reduction: the reduction descriptor is missing"; return false; }
      op->red = static_cast<cudnnReduceTensorOp_t>(rd->i64(CUDNN_ATTR_REDUCTION_OPERATOR));
      if (op->red < CUDNN_REDUCE_TENSOR_ADD || op->red > CUDNN_REDUCE_TENSOR_MUL_NO_ZEROS) {
        *why = "reduction operator " + std::to_string(op->red) + " is not supported";
        return false;
      }
      // y's extents are x's, 1, or divisors of x's: each y entry then sums
      // a consecutive group (grouped-query attention's head reduction).
      if (!divides(op->out.l, x.l)) {
        *why = "reduction: every dimension of y must be x's, 1 or a divisor of x's";
        return false;
      }
      op->in = {x};
      return true;
    }
    case CUDNN_BACKEND_OPERATION_CONCAT_DESCRIPTOR: {
      op->kind = Kind::Concat;
      if (!tensor(CUDNN_ATTR_OPERATION_CONCAT_OUTPUT_DESC, "output", &op->out)) return false;
      const Attr* ins = d->get(CUDNN_ATTR_OPERATION_CONCAT_INPUT_DESCS);
      if (!ins || ins->count < 1) { *why = "concatenate: no inputs"; return false; }
      op->axis = d->i64(CUDNN_ATTR_OPERATION_CONCAT_AXIS, -1);
      const vc::Layout& Y = op->out.l;
      if (op->axis < 0 || op->axis >= Y.rank) { *why = "concatenate: the axis is outside the output"; return false; }
      int64_t total = 0;
      for (int64_t i = 0; i < ins->count; ++i) {
        GTensor t;
        if (!tensor_of(d->desc(CUDNN_ATTR_OPERATION_CONCAT_INPUT_DESCS, static_cast<size_t>(i)), &t, why)) return false;
        bool fits = t.l.rank == Y.rank;
        for (int k = 0; fits && k < Y.rank; ++k) fits = k == op->axis || t.l.dims[k] == Y.dims[k];
        if (!fits) { *why = "concatenate: an input differs from the output outside the axis"; return false; }
        total += t.l.dims[op->axis];
        op->in.push_back(t);
      }
      if (total != Y.dims[op->axis]) { *why = "concatenate: the inputs' extents along the axis do not add up to the output's"; return false; }
      // The in-place input (already where it belongs in the output) is
      // copied over itself like the others: the same values.
      return true;
    }
    case CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR: {
      const bool fwd = d->type == CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR;
      op->kind = fwd ? Kind::PoolFwd : Kind::PoolBwd;
      const Desc* rd = d->desc(fwd ? CUDNN_ATTR_OPERATION_RESAMPLE_FWD_DESC : CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DESC);
      if (!rd || rd->type != CUDNN_BACKEND_RESAMPLE_DESCRIPTOR) { *why = "resample: the resample descriptor is missing"; return false; }
      op->resample = static_cast<cudnnResampleMode_t>(rd->i64(CUDNN_ATTR_RESAMPLE_MODE, CUDNN_RESAMPLE_NEAREST));
      if (op->resample != CUDNN_RESAMPLE_MAXPOOL && op->resample != CUDNN_RESAMPLE_AVGPOOL_INCLUDE_PADDING &&
          op->resample != CUDNN_RESAMPLE_AVGPOOL_EXCLUDE_PADDING && op->resample != CUDNN_RESAMPLE_NEAREST &&
          op->resample != CUDNN_RESAMPLE_BILINEAR) {
        *why = "resample mode " + std::to_string(op->resample) + " is not defined";
        return false;
      }
      const bool interp = op->resample == CUDNN_RESAMPLE_NEAREST || op->resample == CUDNN_RESAMPLE_BILINEAR;
      // Interpolation: the engines. Nearest has none, for any parameters (cuDNN
      // documents that, and an RTX 3060 with cuDNN 9.27 agrees); bilinear has
      // one, for upsampling by 2 in NHWC with float data, window 2, strides 1/2,
      // pre-padding 1/2 and post-padding 1 -- documented as the only
      // configuration, and measured to be (every other parameter set tried has
      // no engine; half and bfloat16 data get an engine whose plan cannot be
      // built). That is decided below, once the tensors are known.
      op->padding = static_cast<cudnnPaddingMode_t>(rd->i64(CUDNN_ATTR_RESAMPLE_PADDING_MODE, CUDNN_ZERO_PAD));
      op->nsp = static_cast<int>(rd->i64(CUDNN_ATTR_RESAMPLE_SPATIAL_DIMS));
      // Each setting: integers, or fractions (interpolation's strides and
      // paddings are fractional when it upsamples).
      auto fracs = [&](cudnnBackendAttributeName_t n, double* out) {
        const Attr* a = rd->get(n);
        if (!a || a->count != op->nsp) return false;
        for (int i = 0; i < op->nsp; ++i) {
          if (a->type == CUDNN_TYPE_INT64) {
            int64_t v;
            std::memcpy(&v, a->bytes.data() + i * sizeof v, sizeof v);
            out[i] = static_cast<double>(v);
          } else if (a->type == CUDNN_TYPE_FRACTION) {
            cudnnFraction_t f;
            std::memcpy(&f, a->bytes.data() + i * sizeof f, sizeof f);
            if (f.denominator == 0) return false;
            out[i] = static_cast<double>(f.numerator) / static_cast<double>(f.denominator);
          } else {
            return false;
          }
        }
        return true;
      };
      if (op->nsp < 1 || op->nsp > 3 || !fracs(CUDNN_ATTR_RESAMPLE_WINDOW_DIMS, op->fwin) ||
          !fracs(CUDNN_ATTR_RESAMPLE_STRIDES, op->fstr) || !fracs(CUDNN_ATTR_RESAMPLE_PRE_PADDINGS, op->fpre) ||
          !fracs(CUDNN_ATTR_RESAMPLE_POST_PADDINGS, op->fpost)) {
        *why = "resample: the window, strides and paddings must be lists of 1 to 3 integers or fractions";
        return false;
      }
      for (int i = 0; i < op->nsp; ++i) {
        const bool integral = op->fwin[i] == std::floor(op->fwin[i]) && op->fstr[i] == std::floor(op->fstr[i]) &&
                              op->fpre[i] == std::floor(op->fpre[i]) && op->fpost[i] == std::floor(op->fpost[i]);
        if (!interp && !integral) {
          *why = "resample: pooling takes integer windows, strides and paddings";
          return false;
        }
        op->win[i] = static_cast<int64_t>(op->fwin[i]), op->pstr[i] = static_cast<int64_t>(op->fstr[i]);
        op->pre[i] = static_cast<int64_t>(op->fpre[i]), op->post[i] = static_cast<int64_t>(op->fpost[i]);
        if (op->resample == CUDNN_RESAMPLE_BILINEAR && op->fwin[i] != 2.0) {
          *why = "resample: bilinear interpolation's window is 2";  // cuDNN's documented rule
          return false;
        }
      }
      // The index tensor: max pooling's argmax (or nearest's source) within
      // each window, which the backward pass may read instead of x.
      if (!take(fwd ? CUDNN_ATTR_OPERATION_RESAMPLE_FWD_IDXDESC : CUDNN_ATTR_OPERATION_RESAMPLE_BWD_IDXDESC, kIdx, false, false))
        return false;
      if (op->role[kIdx] >= 0) {
        const GTensor idx = op->in.back();
        op->in.pop_back();
        op->role[kIdx] = -1;
        op->more.push_back(idx);  // placed below: an output forward, an input backward
      }
      op->alpha = scalar(d, fwd ? CUDNN_ATTR_OPERATION_RESAMPLE_FWD_ALPHA : CUDNN_ATTR_OPERATION_RESAMPLE_BWD_ALPHA, 1.0);
      op->beta = scalar(d, fwd ? CUDNN_ATTR_OPERATION_RESAMPLE_FWD_BETA : CUDNN_ATTR_OPERATION_RESAMPLE_BWD_BETA, 0.0);
      GTensor x, y;
      std::vector<GTensor> idx;
      idx.swap(op->more);
      const vc::Layout *X, *Y;
      if (fwd) {
        if (!tensor(CUDNN_ATTR_OPERATION_RESAMPLE_FWD_XDESC, "x", &x) || !tensor(CUDNN_ATTR_OPERATION_RESAMPLE_FWD_YDESC, "y", &op->out))
          return false;
        op->in = {x};
        if (!idx.empty()) op->more = idx, op->role[kIdx] = 1;
        X = &op->in[0].l, Y = &op->out.l;
      } else {
        GTensor dy;
        if (!tensor(CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DYDESC, "dy", &dy) ||
            !tensor(CUDNN_ATTR_OPERATION_RESAMPLE_BWD_DXDESC, "dx", &op->out))
          return false;
        op->in = {dy};
        // x (which max pooling's gradient reads, unless the index tensor
        // says where each maximum was) and y may be given.
        if (d->desc(CUDNN_ATTR_OPERATION_RESAMPLE_BWD_XDESC)) {
          if (!tensor(CUDNN_ATTR_OPERATION_RESAMPLE_BWD_XDESC, "x", &x)) return false;
          op->in.push_back(x);
          op->role[kX] = 1;
        } else if (op->resample == CUDNN_RESAMPLE_MAXPOOL && idx.empty()) {
          *why = "resample backward: max pooling's gradient needs x or the index tensor";
          return false;
        }
        if (d->desc(CUDNN_ATTR_OPERATION_RESAMPLE_BWD_YDESC)) {
          if (!tensor(CUDNN_ATTR_OPERATION_RESAMPLE_BWD_YDESC, "y", &y)) return false;
          op->in.push_back(y);
        }
        if (!idx.empty()) {
          op->in.push_back(idx[0]);
          op->role[kIdx] = static_cast<int>(op->in.size() - 1);
        }
        X = &op->out.l, Y = &op->in[0].l;
      }
      if (X->rank != op->nsp + 2 || Y->rank != X->rank || X->dims[0] != Y->dims[0] || X->dims[1] != Y->dims[1]) {
        *why = "resample: x and y do not have the window's rank, batch and channels";
        return false;
      }
      // y_i = 1 + (x_i + pre_i + post_i - w_i) / s_i, as cuDNN documents it
      // for every mode (the division truncating).
      for (int i = 0; i < op->nsp; ++i) {
        const double span = static_cast<double>(X->dims[2 + i]) + op->fpre[i] + op->fpost[i] - op->fwin[i];
        if (op->fwin[i] <= 0 || op->fstr[i] <= 0 || op->fpre[i] < 0 || op->fpost[i] < 0 || span < 0 ||
            Y->dims[2 + i] != 1 + static_cast<int64_t>(std::floor(span / op->fstr[i] + 1e-9))) {
          *why = "resample: y's extent in spatial dimension " + std::to_string(i) + " is not what the window gives";
          return false;
        }
      }
      if (interp) {
        const char* no_engine = "CUDNN_STATUS_NOT_SUPPORTED; Reason: no engine supports resampling by this interpolation";
        auto nhwc = [](const vc::Layout& l) {
          return l.rank == 4 && l.strides[1] == 1 && l.strides[3] == l.dims[1] && l.strides[2] == l.dims[1] * l.dims[3] &&
                 l.strides[0] == l.dims[1] * l.dims[2] * l.dims[3];
        };
        bool bilinear_config = op->resample == CUDNN_RESAMPLE_BILINEAR && fwd && op->nsp == 2 && op->role[kIdx] < 0 &&
                               (op->padding == CUDNN_ZERO_PAD || op->padding == CUDNN_EDGE_VAL_PAD) && nhwc(*X) && nhwc(*Y);
        for (int i = 0; i < op->nsp && bilinear_config; ++i)
          bilinear_config = op->fstr[i] == 0.5 && op->fpre[i] == 0.5 && op->fpost[i] == 1.0 && op->fwin[i] == 2.0;
        if (!bilinear_config) op->gap = no_engine;
        else if (X->type != CUDNN_DATA_FLOAT || Y->type != CUDNN_DATA_FLOAT)
          op->late_gap = "CUDNN_STATUS_NOT_SUPPORTED; Reason: bilinear resampling runs on FLOAT data only";
      }
      if (op->role[kIdx] >= 0) {
        const vc::Layout& I = fwd ? op->more[0].l : op->in[op->role[kIdx]].l;
        if (!I.same_dims(*Y) || (op->resample != CUDNN_RESAMPLE_MAXPOOL && op->resample != CUDNN_RESAMPLE_NEAREST)) {
          *why = "resample: the index tensor must have y's shape, for max pooling or nearest resampling";
          return false;
        }
      }
      if (!fwd && op->role[kX] >= 0 && !op->in[op->role[kX]].l.same_dims(*X)) {
        *why = "resample backward: x's shape is not dx's";
        return false;
      }
      return true;
    }
    case CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_NORM_BACKWARD_DESCRIPTOR: {
      const bool fwd = d->type == CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR;
      op->kind = fwd ? Kind::NormFwd : Kind::NormBwd;
      op->norm = static_cast<cudnnBackendNormMode_t>(d->i64(fwd ? CUDNN_ATTR_OPERATION_NORM_FWD_MODE : CUDNN_ATTR_OPERATION_NORM_BWD_MODE));
      op->training = fwd && d->i64(CUDNN_ATTR_OPERATION_NORM_FWD_PHASE) == CUDNN_NORM_FWD_TRAINING;
      const char* mode = op->norm == CUDNN_LAYER_NORM ? "layer" : op->norm == CUDNN_INSTANCE_NORM ? "instance"
                       : op->norm == CUDNN_BATCH_NORM ? "batch" : op->norm == CUDNN_RMS_NORM ? "RMS"
                       : op->norm == CUDNN_GROUP_NORM ? "group" : nullptr;
      if (!mode) { *why = "normalization mode " + std::to_string(op->norm) + " is not defined"; return false; }
      if (fwd && op->norm == CUDNN_BATCH_NORM && !op->training) {
        *why = "batch normalization's inference phase is not supported (nor is it by cuDNN's graph API)";
        return false;
      }
      // Multi-GPU batch normalization: the peer statistics tensors are how
      // the participating GPUs, one execution each, exchange their local
      // statistics. cuDNN documents the contract (the list has one tensor
      // per GPU, at most 32, each [num_gpu, 4 * C] floats, zeroed before the
      // run; batch normalization's training forward and its backward only);
      // the words inside are its own protocol, which this library does not
      // use: it meets the executions in memory (peer_exchange: threads of
      // one process) or, for tensors that are memory shared between
      // processes, through files (peer_exchange_files) instead.
      const cudnnBackendAttributeName_t peer_attr =
          fwd ? CUDNN_ATTR_OPERATION_NORM_FWD_PEER_STAT_DESCS : CUDNN_ATTR_OPERATION_NORM_BWD_PEER_STAT_DESCS;
      if (const Attr* ps = d->get(peer_attr)) {
        if (op->norm != CUDNN_BATCH_NORM || (fwd && !op->training)) {
          *why = "multi-GPU normalization (peer statistics) is for batch normalization's training forward and its backward";
          return false;
        }
        if (ps->count < 1 || ps->count > 32) {
          *why = "multi-GPU normalization: the peer statistics list has 1 to 32 tensors, one per participating GPU";
          return false;
        }
        for (int64_t i = 0; i < ps->count; ++i) {
          GTensor pt;
          std::string w;
          if (!tensor_of(d->desc(peer_attr, static_cast<size_t>(i)), &pt, &w)) {
            *why = "multi-GPU normalization: a peer statistics tensor: " + w;
            return false;
          }
          if (pt.is_virtual || pt.by_value || pt.l.type != CUDNN_DATA_FLOAT) {
            *why = "multi-GPU normalization: the peer statistics tensors are non-virtual FLOAT device tensors";
            return false;
          }
          op->peers.push_back(pt.uid);
        }
        if (!fwd && !(d->desc(CUDNN_ATTR_OPERATION_NORM_BWD_MEAN_DESC) && d->desc(CUDNN_ATTR_OPERATION_NORM_BWD_INV_VARIANCE_DESC))) {
          *why = "multi-GPU normalization backward: the saved mean and inverse variance are required";
          return false;
        }
      }
      const bool rms = op->norm == CUDNN_RMS_NORM;
      bool ok;
      if (fwd) {
        ok = take(CUDNN_ATTR_OPERATION_NORM_FWD_YDESC, kY, true, true) &&
             take(CUDNN_ATTR_OPERATION_NORM_FWD_XDESC, kX, true, false) &&
             take(CUDNN_ATTR_OPERATION_NORM_FWD_SCALE_DESC, kScale, true, false) &&
             take(CUDNN_ATTR_OPERATION_NORM_FWD_BIAS_DESC, kBias, !rms, false) &&
             take(CUDNN_ATTR_OPERATION_NORM_FWD_EPSILON_DESC, kEps, true, false);
        if (ok && op->training)
          ok = take(CUDNN_ATTR_OPERATION_NORM_FWD_MEAN_DESC, kMeanOut, false, true) &&
               take(CUDNN_ATTR_OPERATION_NORM_FWD_INV_VARIANCE_DESC, kInvOut, false, true) &&
               take(CUDNN_ATTR_OPERATION_NORM_FWD_EXP_AVG_FACTOR_DESC, kFactor, false, false) &&
               take(CUDNN_ATTR_OPERATION_NORM_FWD_INPUT_RUNNING_MEAN_DESC, kRunMeanIn, false, false) &&
               take(CUDNN_ATTR_OPERATION_NORM_FWD_INPUT_RUNNING_VAR_DESC, kRunVarIn, false, false) &&
               take(CUDNN_ATTR_OPERATION_NORM_FWD_OUTPUT_RUNNING_MEAN_DESC, kRunMeanOut, false, true) &&
               take(CUDNN_ATTR_OPERATION_NORM_FWD_OUTPUT_RUNNING_VAR_DESC, kRunVarOut, false, true);
        else if (ok)
          ok = take(CUDNN_ATTR_OPERATION_NORM_FWD_MEAN_DESC, kMean, !rms, false) &&
               take(CUDNN_ATTR_OPERATION_NORM_FWD_INV_VARIANCE_DESC, kInv, true, false);
        if (ok && op->role[kRunMeanOut] >= 0 && (op->role[kRunMeanIn] < 0 || op->role[kFactor] < 0 || op->role[kRunVarOut] < 0 || op->role[kRunVarIn] < 0)) {
          *why = "normalization forward: running statistics need both inputs, both outputs and the factor";
          return false;
        }
      } else {
        ok = take(CUDNN_ATTR_OPERATION_NORM_BWD_DXDESC, kDx, true, true) &&
             take(CUDNN_ATTR_OPERATION_NORM_BWD_XDESC, kX, true, false) &&
             take(CUDNN_ATTR_OPERATION_NORM_BWD_DYDESC, kDy, true, false) &&
             take(CUDNN_ATTR_OPERATION_NORM_BWD_SCALE_DESC, kScale, true, false) &&
             take(CUDNN_ATTR_OPERATION_NORM_BWD_MEAN_DESC, kMean, false, false) &&
             take(CUDNN_ATTR_OPERATION_NORM_BWD_INV_VARIANCE_DESC, kInv, false, false) &&
             take(CUDNN_ATTR_OPERATION_NORM_BWD_EPSILON_DESC, kEps, false, false) &&
             take(CUDNN_ATTR_OPERATION_NORM_BWD_DSCALE_DESC, kDscale, false, true) &&
             take(CUDNN_ATTR_OPERATION_NORM_BWD_DBIAS_DESC, kDbias, false, true);
        // Without the saved statistics they are recomputed from x, which
        // needs epsilon.
        const bool saved = op->role[kInv] >= 0 && (rms || op->role[kMean] >= 0);
        if (ok && !saved && op->role[kEps] < 0) {
          *why = "normalization backward: without the saved mean and inverse variance, epsilon is required";
          return false;
        }
      }
      if (!ok) return false;
      // Shapes: y (dx) is x's; scale, bias and the statistics broadcast onto x.
      const vc::Layout& X = op->in[op->role[kX]].l;
      if (!op->out.l.same_dims(X)) { *why = std::string(mode) + " normalization: the output's shape is not x's"; return false; }
      // Statistics may also cover groups of x's entries (group
      // normalization's [N, G, 1, 1] over [N, C, ...]).
      for (int r : {kScale, kBias, kRunMeanIn, kRunVarIn, kDy})
        if (op->role[r] >= 0 && !broadcasts(op->in[op->role[r]].l, X)) {
          *why = std::string(mode) + " normalization: a parameter does not broadcast onto x";
          return false;
        }
      for (int r : {kMean, kInv})
        if (op->role[r] >= 0 && !divides(op->in[op->role[r]].l, X)) {
          *why = std::string(mode) + " normalization: a statistic does not cover x";
          return false;
        }
      for (const GTensor& t : op->more)
        if (!divides(t.l, X)) { *why = std::string(mode) + " normalization: an output does not cover x"; return false; }
      if (op->norm == CUDNN_GROUP_NORM) {
        // The groups are the statistics' second dimension: they must be
        // given (by the mean or inverse-variance tensor) to say how many.
        const vc::Layout* st = nullptr;
        for (int r : {kMean, kInv})
          if (op->role[r] >= 0) st = &op->in[op->role[r]].l;
        for (int r : {kMeanOut, kInvOut})
          if (op->role[r] > 0) st = &op->more[op->role[r] - 1].l;
        if (!st || X.rank < 3 || st->dims[0] != X.dims[0] || X.dims[1] % st->dims[1]) {
          *why = "group normalization: the mean or inverse-variance tensor, [N, G, 1, ...] with G dividing C, is required";
          return false;
        }
        for (int i = 2; i < st->rank; ++i)
          if (st->dims[i] != 1) { *why = "group normalization: the statistics must be 1 past the group dimension"; return false; }
      }
      if (op->role[kEps] >= 0 && op->in[op->role[kEps]].l.count() != 1) {
        *why = std::string(mode) + " normalization: epsilon is not a scalar";
        return false;
      }
      return true;
    }
    case CUDNN_BACKEND_OPERATION_RESHAPE_DESCRIPTOR: {
      // The same elements under other dims and strides: view-only keeps
      // their memory (y is x's bytes read through y's strides -- a
      // transpose, when the strides are permuted), logical keeps their
      // row-major order.
      op->kind = Kind::Reshape;
      if (!take(CUDNN_ATTR_OPERATION_RESHAPE_XDESC, kX, true, false) || !take(CUDNN_ATTR_OPERATION_RESHAPE_YDESC, kY, true, true))
        return false;
      op->view_only = d->i64(CUDNN_ATTR_OPERATION_RESHAPE_MODE, CUDNN_RESHAPE_VIEW_ONLY) == CUDNN_RESHAPE_VIEW_ONLY;
      if (op->in[0].l.count() != op->out.l.count()) { *why = "reshape: x and y hold different numbers of elements"; return false; }
      return true;
    }
    case CUDNN_BACKEND_OPERATION_TRANSPOSE_DESCRIPTOR: {
      op->kind = Kind::Transpose;
      if (!take(CUDNN_ATTR_OPERATION_TRANSPOSE_XDESC, kX, true, false) || !take(CUDNN_ATTR_OPERATION_TRANSPOSE_YDESC, kY, true, true))
        return false;
      op->perm = d->i64s(CUDNN_ATTR_OPERATION_TRANSPOSE_PERMUTATION);
      const vc::Layout &X = op->in[0].l, &Y = op->out.l;
      std::vector<bool> seen(static_cast<size_t>(X.rank), false);
      bool ok = static_cast<int>(op->perm.size()) == X.rank && Y.rank == X.rank;
      for (int i = 0; ok && i < X.rank; ++i) {
        const int64_t q = op->perm[i];
        ok = q >= 0 && q < X.rank && !seen[q] && Y.dims[i] == X.dims[q];
        if (ok) seen[q] = true;
      }
      if (!ok) { *why = "transpose: the permutation does not map x's dimensions onto y's"; return false; }
      return true;
    }
    case CUDNN_BACKEND_OPERATION_SLICE_DESCRIPTOR: {
      op->kind = Kind::Slice;
      if (!take(CUDNN_ATTR_OPERATION_SLICE_XDESC, kX, true, false) || !take(CUDNN_ATTR_OPERATION_SLICE_YDESC, kY, true, true))
        return false;
      op->start = d->i64s(CUDNN_ATTR_OPERATION_SLICE_START_INDICES);
      op->limit = d->i64s(CUDNN_ATTR_OPERATION_SLICE_LIMIT_INDICES);
      op->sstride = d->i64s(CUDNN_ATTR_OPERATION_SLICE_STRIDES);
      const vc::Layout &X = op->in[0].l, &Y = op->out.l;
      const size_t r = static_cast<size_t>(X.rank);
      if (op->sstride.empty()) op->sstride.assign(r, 1);
      bool ok = op->start.size() == r && op->limit.size() == r && op->sstride.size() == r && Y.rank == X.rank;
      for (size_t i = 0; ok && i < r; ++i)
        ok = op->sstride[i] >= 1 && op->start[i] >= 0 && op->limit[i] <= X.dims[i] && op->start[i] < op->limit[i] &&
             Y.dims[i] == (op->limit[i] - op->start[i] + op->sstride[i] - 1) / op->sstride[i];
      if (!ok) { *why = "slice: the start, limit and strides do not give y's shape inside x"; return false; }
      return true;
    }
    case CUDNN_BACKEND_OPERATION_RNG_DESCRIPTOR: {
      op->kind = Kind::Rng;
      const Desc* rd = d->desc(CUDNN_ATTR_OPERATION_RNG_DESC);
      if (!rd || rd->type != CUDNN_BACKEND_RNG_DESCRIPTOR) { *why = "random number generation: the RNG descriptor is missing"; return false; }
      op->dist = static_cast<cudnnRngDistribution_t>(rd->i64(CUDNN_ATTR_RNG_DISTRIBUTION, CUDNN_RNG_DISTRIBUTION_BERNOULLI));
      op->prob = scalar(rd, CUDNN_ATTR_RNG_BERNOULLI_DIST_PROBABILITY, 0.5);
      op->umin = scalar(rd, CUDNN_ATTR_RNG_UNIFORM_DIST_MINIMUM, 0.0);
      op->umax = scalar(rd, CUDNN_ATTR_RNG_UNIFORM_DIST_MAXIMUM, 1.0);
      op->nmean = scalar(rd, CUDNN_ATTR_RNG_NORMAL_DIST_MEAN, -1.0);
      op->nstd = scalar(rd, CUDNN_ATTR_RNG_NORMAL_DIST_STANDARD_DEVIATION, -1.0);
      if (!take(CUDNN_ATTR_OPERATION_RNG_YDESC, kY, true, true) || !take(CUDNN_ATTR_OPERATION_RNG_OFFSET_DESC, kOffset, true, false))
        return false;
      const Attr* sa = d->get(CUDNN_ATTR_OPERATION_RNG_SEED);
      if (sa && sa->type == CUDNN_TYPE_BACKEND_DESCRIPTOR) {
        if (!take(CUDNN_ATTR_OPERATION_RNG_SEED, kSeed, true, false)) return false;
      } else {
        op->seed = d->i64(CUDNN_ATTR_OPERATION_RNG_SEED, 0);
      }
      for (int r : {kSeed, kOffset})
        if (op->role[r] >= 0 && op->in[op->role[r]].l.count() != 1) {
          *why = "random number generation: the seed and offset must be single-element tensors";
          return false;
        }
      return true;
    }
    case CUDNN_BACKEND_OPERATION_GEN_STATS_DESCRIPTOR: {
      // Per-channel sum and sum of squares: every output dimension 1 but C.
      op->kind = Kind::GenStats;
      if (!take(CUDNN_ATTR_OPERATION_GENSTATS_XDESC, kX, true, false) ||
          !take(CUDNN_ATTR_OPERATION_GENSTATS_SUMDESC, kSum, true, true) ||
          !take(CUDNN_ATTR_OPERATION_GENSTATS_SQSUMDESC, kSqSum, true, true))
        return false;
      if (d->i64(CUDNN_ATTR_OPERATION_GENSTATS_MODE, CUDNN_GENSTATS_SUM_SQSUM) != CUDNN_GENSTATS_SUM_SQSUM) {
        *why = "generate-statistics: only the SUM_SQSUM mode is defined";
        return false;
      }
      const vc::Layout& X = op->in[0].l;
      for (const vc::Layout* l : {&op->out.l, &op->more[0].l}) {
        bool ok = l->rank == X.rank && X.rank >= 2;
        for (int i = 0; ok && i < X.rank; ++i) ok = l->dims[i] == (i == 1 ? X.dims[1] : 1);
        if (!ok) { *why = "generate-statistics: the outputs must be 1 in every dimension but C, which is x's"; return false; }
      }
      return true;
    }
    case CUDNN_BACKEND_OPERATION_SOFTMAX_DESCRIPTOR: {
      // Softmax over the last dimension, with its row maximum, sum of
      // exponentials and log-sum-exp (stats) as optional outputs, and an
      // optional sink: one more logit per head that joins the denominator.
      op->kind = Kind::Softmax;
      if (!take(CUDNN_ATTR_OPERATION_SOFTMAX_YDESC, kY, true, true) || !take(CUDNN_ATTR_OPERATION_SOFTMAX_XDESC, kX, true, false) ||
          !take(CUDNN_ATTR_OPERATION_SOFTMAX_SINK_DESC, kSink, false, false) ||
          !take(CUDNN_ATTR_OPERATION_SOFTMAX_STATS_DESC, kStats, false, true) ||
          !take(CUDNN_ATTR_OPERATION_SOFTMAX_MAX_DESC, kMax, false, true) ||
          !take(CUDNN_ATTR_OPERATION_SOFTMAX_SUM_EXP_DESC, kSumExp, false, true))
        return false;
      const vc::Layout& X = op->in[op->role[kX]].l;
      if (!op->out.l.same_dims(X) || X.rank < 2) { *why = "softmax: y's shape is not x's"; return false; }
      vc::Layout row = X;
      row.dims[X.rank - 1] = 1;
      for (int r : {kStats, kMax, kSumExp})
        if (op->role[r] > 0 && !op->more[op->role[r] - 1].l.same_dims(row)) {
          *why = "softmax: the statistics are not x's shape with a last dimension of 1";
          return false;
        }
      if (op->role[kSink] >= 0 && !broadcasts(op->in[op->role[kSink]].l, row)) {
        *why = "softmax: the sink does not broadcast onto x's rows";
        return false;
      }
      return true;
    }
    case CUDNN_BACKEND_OPERATION_DIAGONAL_BAND_MASK_DESCRIPTOR: {
      // y = x where the element (row = dimension -2, column = dimension -1)
      // lies inside the band, else b (minus infinity, typically):
      //   right bound (CMP_GE):  row + shift [+ s_kv - s_q] >= col
      //   left bound (CMP_GT):   col + left [- s_kv + s_q] > row
      // the sequence lengths, when given, aligning the diagonal bottom-right.
      op->kind = Kind::BandMask;
      if (!take(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_YDESC, kY, true, true) ||
          !take(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_XDESC, kX, true, false) ||
          !take(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_BDESC, kFill, false, false) ||
          !take(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SEQ_LEN_QDESC, kSeqQ, false, false) ||
          !take(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SEQ_LEN_KVDESC, kSeqKV, false, false) ||
          !take(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_LEFT_BOUND_DESC, kLeft, false, false) ||
          !take(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SHIFT_RIGHT_BOUND_DESC, kShift, false, false))
        return false;
      if (d->desc(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_CU_SEQ_LEN_QDESC) ||
          d->desc(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_CU_SEQ_LEN_KVDESC)) {
        *why = "diagonal band mask: cumulative sequence lengths are not supported";
        return false;
      }
      op->cmp = static_cast<cudnnPointwiseMode_t>(d->i64(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_COMPARISON_MODE, CUDNN_POINTWISE_CMP_GE));
      const vc::Layout& X = op->in[op->role[kX]].l;
      if (!op->out.l.same_dims(X) || X.rank < 2) { *why = "diagonal band mask: y's shape is not x's"; return false; }
      for (int r : {kFill, kSeqQ, kSeqKV, kLeft, kShift})
        if (op->role[r] >= 0 && !broadcasts(op->in[op->role[r]].l, X)) {
          *why = "diagonal band mask: a bound or sequence length does not broadcast onto x";
          return false;
        }
      return true;
    }
    case CUDNN_BACKEND_OPERATION_ROPE_FWD_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_ROPE_BWD_DESCRIPTOR: {
      // Rotary position embedding (non-interleaved), per position s with
      // angles a_j = freqs[s, j], j below half the rotated width r:
      //   y[j] = x[j] c_j - x[j + r/2] s_j,  y[j + r/2] = x[j + r/2] c_j + x[j] s_j
      // on the last r elements of the head dimension, c = scale cos a,
      // s = scale sin a; the first D - r elements are x scaled (measured on
      // an RTX 3060, bf16 and fp16, through a RoPE + attention graph, the
      // only graph shape its engines run). The backward pass is the inverse
      // rotation, scaled alike.
      const bool fwd = d->type == CUDNN_BACKEND_OPERATION_ROPE_FWD_DESCRIPTOR;
      op->kind = Kind::Rope;
      op->out_scale = scalar(d, fwd ? CUDNN_ATTR_OPERATION_ROPE_FWD_OUTPUT_SCALE : CUDNN_ATTR_OPERATION_ROPE_BWD_OUTPUT_SCALE, 1.0);
      op->rope_dim = d->i64(fwd ? CUDNN_ATTR_OPERATION_ROPE_FWD_ROPE_DIM : CUDNN_ATTR_OPERATION_ROPE_BWD_ROPE_DIM, 0);
      op->rope_bwd = !fwd;
      if (!take(fwd ? CUDNN_ATTR_OPERATION_ROPE_FWD_YDESC : CUDNN_ATTR_OPERATION_ROPE_BWD_DXDESC, kY, true, true) ||
          !take(fwd ? CUDNN_ATTR_OPERATION_ROPE_FWD_XDESC : CUDNN_ATTR_OPERATION_ROPE_BWD_DYDESC, kX, true, false) ||
          !take(fwd ? CUDNN_ATTR_OPERATION_ROPE_FWD_FREQSDESC : CUDNN_ATTR_OPERATION_ROPE_BWD_FREQSDESC, kFreqs, true, false))
        return false;
      const vc::Layout &X = op->in[op->role[kX]].l, &F = op->in[op->role[kFreqs]].l;
      if (!op->out.l.same_dims(X)) { *why = "rotary embedding: x and y must have the same dimensions"; return false; }
      const int64_t D = X.dims[X.rank - 1], r = op->rope_dim ? op->rope_dim : D;
      if (X.rank != 4 || F.rank != 4 || r < 2 || r > D || r % 2 || F.dims[3] != r || F.dims[1] != 1 || F.dims[2] != 1 ||
          F.dims[0] < X.dims[2]) {
        *why = "rotary embedding: x is [B, H, S, D], the frequencies [S, 1, 1, rotated width] with an even width of at most D";
        return false;
      }
      return true;
    }
    case CUDNN_BACKEND_OPERATION_MOE_GROUPED_MATMUL_DESCRIPTOR: {
      // Mixture-of-experts grouped matmul (measured on an RTX 3060, fp16,
      // bf16 and fp32): token rows are grouped by expert, the groups being
      // the first_token_offset entries (B * E of them, group g using expert
      // g % E; group g holds the rows from its offset to the next group's,
      // the first from row 0 and the last to the end), and
      //   NONE:    out[i] = token[i] W[e(i)]
      //   GATHER:  out[i] = token[index[i]] W[e(i)]            (i over the index's rows)
      //   SCATTER: out[index[i] * top_k + ks[i]] = token[i] W[e(i)]
      op->kind = Kind::MoeFwd;
      op->moe_mode = d->i64(CUDNN_ATTR_OPERATION_MOE_GROUPED_MATMUL_MODE, CUDNN_MOE_GROUPED_MATMUL_MODE_NONE);
      op->top_k = d->i64(CUDNN_ATTR_OPERATION_MOE_GROUPED_MATMUL_TOP_K, 1);
      if (op->moe_mode < CUDNN_MOE_GROUPED_MATMUL_MODE_NONE || op->moe_mode > CUDNN_MOE_GROUPED_MATMUL_MODE_SCATTER) {
        *why = "MoE grouped matmul: the routing mode is not defined";
        return false;
      }
      if (!take(CUDNN_ATTR_OPERATION_MOE_GROUPED_MATMUL_OUTPUT_DESC, kY, true, true) ||
          !take(CUDNN_ATTR_OPERATION_MOE_GROUPED_MATMUL_TOKEN_DESC, kX, true, false) ||
          !take(CUDNN_ATTR_OPERATION_MOE_GROUPED_MATMUL_WEIGHT_DESC, kWeight, true, false) ||
          !take(CUDNN_ATTR_OPERATION_MOE_GROUPED_MATMUL_FIRST_TOKEN_OFFSET_DESC, kFirstOffset, true, false) ||
          !take(CUDNN_ATTR_OPERATION_MOE_GROUPED_MATMUL_TOKEN_INDEX_DESC, kTokenIndex, false, false) ||
          !take(CUDNN_ATTR_OPERATION_MOE_GROUPED_MATMUL_TOKEN_KS_DESC, kTokenKs, false, false))
        return false;
      const vc::Layout &Tk = op->in[op->role[kX]].l, &W = op->in[op->role[kWeight]].l, &Off = op->in[op->role[kFirstOffset]].l,
                       &Y = op->out.l;
      auto floating = [](cudnnDataType_t t) { return t == CUDNN_DATA_HALF || t == CUDNN_DATA_BFLOAT16 || t == CUDNN_DATA_FLOAT; };
      if (!floating(Tk.type) || Tk.type != W.type || !floating(Y.type)) {
        *why = "MoE grouped matmul: only half, bfloat16 and float tokens and weights are supported";
        return false;
      }
      const bool gather = op->moe_mode == CUDNN_MOE_GROUPED_MATMUL_MODE_GATHER, scatter = op->moe_mode == CUDNN_MOE_GROUPED_MATMUL_MODE_SCATTER;
      if ((gather || scatter) && op->role[kTokenIndex] < 0) { *why = "MoE grouped matmul: gather and scatter need the token index"; return false; }
      if (scatter && (op->role[kTokenKs] < 0 || op->top_k < 1)) { *why = "MoE grouped matmul: scatter needs the token ks and a top-k"; return false; }
      for (int r : {kFirstOffset, kTokenIndex, kTokenKs})
        if (op->role[r] >= 0 && op->in[op->role[r]].l.type != CUDNN_DATA_INT32) { *why = "MoE grouped matmul: the offsets and indices are INT32"; return false; }
      if (Tk.rank != 3 || W.rank != 3 || Y.rank != 3 || Off.rank != 3 || Tk.dims[0] != 1 || Y.dims[0] != 1 || Tk.dims[2] != W.dims[1] ||
          Y.dims[2] != W.dims[2] || Off.count() % static_cast<size_t>(W.dims[0]) != 0) {
        *why = "MoE grouped matmul: token [1, rows, K], weight [E, K, N], output [1, rows, N] and B * E offsets do not fit together";
        return false;
      }
      const int64_t rows_in = gather ? op->in[op->role[kTokenIndex]].l.count() : Tk.dims[1];
      if (Y.dims[1] != rows_in) { *why = "MoE grouped matmul: the output has one row per routed token"; return false; }
      // The card computes a bf16 product only in float: with the compute
      // type of bf16 itself (what cudnn-frontend passes for a graph made in
      // bf16) it finds no engine.
      const int64_t math = d->i64(CUDNN_ATTR_OPERATION_MOE_GROUPED_MATMUL_MATH_PREC, CUDNN_DATA_FLOAT);
      if (Tk.type == CUDNN_DATA_BFLOAT16 && math != CUDNN_DATA_FLOAT)
        op->gap = "CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE; Reason: MOE grouped matmul: input/compute type mismatch";
      return true;
    }
    case CUDNN_BACKEND_OPERATION_MOE_GROUPED_MATMUL_BWD_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_EXPAND_BAND_MATRIX_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_CONTRACT_BAND_MATRIX_DESCRIPTOR: {
      // Operations an RTX 3060 (cuDNN 9.27) finalizes and builds a graph
      // from but offers no engine for -- measured: the heuristics return
      // nothing for the band-matrix operations (which cudnn-frontend never
      // emits) and the MoE backward pass (measured to want Hopper or Blackwell; and
      // cudnn-frontend documents cuBLASLt 13.5, newer than this stack's) -- so there is no result to match and no
      // layout to learn: they are never run.
      op->kind = Kind::NoEngine;
      const bool moe = d->type == CUDNN_BACKEND_OPERATION_MOE_GROUPED_MATMUL_BWD_DESCRIPTOR;
      const bool expand = d->type == CUDNN_BACKEND_OPERATION_EXPAND_BAND_MATRIX_DESCRIPTOR;
      if (!take(moe ? CUDNN_ATTR_OPERATION_MOE_GROUPED_MATMUL_BWD_DWEIGHT_DESC
                    : expand ? CUDNN_ATTR_OPERATION_EXPAND_BAND_MATRIX_YDESC : CUDNN_ATTR_OPERATION_CONTRACT_BAND_MATRIX_YDESC,
                kY, true, true) ||
          !take(moe ? CUDNN_ATTR_OPERATION_MOE_GROUPED_MATMUL_BWD_DOUTPUT_DESC
                    : expand ? CUDNN_ATTR_OPERATION_EXPAND_BAND_MATRIX_XDESC : CUDNN_ATTR_OPERATION_CONTRACT_BAND_MATRIX_XDESC,
                kX, true, false))
        return false;
      if (moe && !take(CUDNN_ATTR_OPERATION_MOE_GROUPED_MATMUL_BWD_TOKEN_DESC, kWeight, true, false)) return false;
      op->gap = moe ? "CUDNN_STATUS_NOT_SUPPORTED; Reason: MoE grouped matmul backward has no engine for this GPU and cuBLASLt"
                    : "CUDNN_STATUS_NOT_SUPPORTED; Reason: no engine supports the band-matrix operations on this GPU";
      return true;
    }
    case CUDNN_BACKEND_OPERATION_PAGED_CACHE_LOAD_DESCRIPTOR: {
      // y[b, h, s, d] = container[table[b, s / bs], h, s % bs, d] for s below
      // the batch's sequence length (y may be K's transpose, through its strides).
      op->kind = Kind::PagedLoad;
      if (!take(CUDNN_ATTR_OPERATION_PAGED_CACHE_LOAD_YDESC, kY, true, true) ||
          !take(CUDNN_ATTR_OPERATION_PAGED_CACHE_LOAD_CONTAINER_DESC, kContainer, true, false) ||
          !take(CUDNN_ATTR_OPERATION_PAGED_CACHE_LOAD_PAGE_TABLE_DESC, kPageTable, true, false) ||
          !take(CUDNN_ATTR_OPERATION_PAGED_CACHE_LOAD_SEQUENCE_DESC, kSeqLen, true, false))
        return false;
      const vc::Layout &C = op->in[op->role[kContainer]].l, &T = op->in[op->role[kPageTable]].l, &Y = op->out.l;
      if (C.rank != 4 || T.rank != 4 || Y.rank != 4 || Y.dims[1] != C.dims[1] || T.dims[0] != Y.dims[0]) {
        *why = "paged cache load: the container [blocks, H, block size, D], page table [B, 1, pages, 1] and y do not fit";
        return false;
      }
      return true;
    }
    case CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_SDPA_BWD_DESCRIPTOR: {
      const bool fwd = d->type == CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR;
      op->kind = fwd ? Kind::SdpaFwd : Kind::SdpaBwd;
      bool ok;
      if (fwd) {
        // A block mask finalizes, but cuDNN's only engines for it are
        // Blackwell's and Rubin's: an RTX 3060 offers none (measured: the
        // heuristics' configurations all fail their support check with
        // NOT_SUPPORTED_ARCH_MISMATCH, "Block mask is only supported on
        // Blackwell and Rubin"), and the mask's bit layout is undocumented.
        if (d->desc(CUDNN_ATTR_OPERATION_SDPA_FWD_BLOCK_MASK_DESC))
          op->gap = "CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH; Reason: Block mask is only supported on Blackwell and Rubin";
        // MXFP8 attention (E8M0 block scales in cuDNN's F8_128x4 layout, Blackwell's engines) is not implemented: the
        // layout is documented only by name. Per-tensor FP8 attention is below.
        if (const Desc* dq = d->desc(CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_QDESC))
          if (dq->i64(CUDNN_ATTR_TENSOR_DATA_TYPE, 0) == CUDNN_DATA_FP8_E8M0) {
            *why = "scaled dot-product attention: MXFP8 (E8M0 block scales) is not supported";
            return false;
          }
        ok = take(CUDNN_ATTR_OPERATION_SDPA_FWD_ODESC, kO, true, true) && take(CUDNN_ATTR_OPERATION_SDPA_FWD_QDESC, kQ, true, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_FWD_KDESC, kK, true, false) && take(CUDNN_ATTR_OPERATION_SDPA_FWD_VDESC, kV, true, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_FWD_STATSDESC, kStats, false, true) &&
             take(CUDNN_ATTR_OPERATION_SDPA_FWD_SCALEDESC, kScale, false, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_FWD_SEQ_LEN_QDESC, kSeqQ, false, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_FWD_SEQ_LEN_KVDESC, kSeqKV, false, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_FWD_CU_SEQ_LEN_QDESC, kCuQ, false, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_FWD_CU_SEQ_LEN_KVDESC, kCuKV, false, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_FWD_PAGE_TABLE_KDESC, kPageK, false, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_FWD_PAGE_TABLE_VDESC, kPageV, false, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_SEED_DESC, kSeed, false, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_OFFSET_DESC, kOffset, false, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_RNG_DUMP_DESC, kRngDump, false, true) &&
             take(CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_QDESC, kDescQ, false, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_KDESC, kDescK, false, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_VDESC, kDescV, false, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_SDESC, kDescS, false, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_FWD_SCALE_SDESC, kScaleS, false, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_FWD_SCALE_ODESC, kScaleO, false, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_FWD_AMAX_SDESC, kAmaxS, false, true) &&
             take(CUDNN_ATTR_OPERATION_SDPA_FWD_AMAX_ODESC, kAmaxO, false, true);
        op->dropout = scalar(d, CUDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_PROBABILITY, 0.0);
        if (ok && op->dropout != 0.0 && (op->role[kSeed] < 0 || op->role[kOffset] < 0 || op->dropout < 0 || op->dropout >= 1)) {
          *why = "scaled dot-product attention: dropout needs a seed, an offset and a probability in [0, 1)";
          return false;
        }
        // The softmax's own descriptor (cuDNN 9.21+): its statistics, row
        // maximum, sum of exponentials and sink join this operation's
        // tensors.
        if (ok && d->desc(CUDNN_ATTR_OPERATION_SDPA_FWD_SOFTMAX_DESC)) {
          auto sm = std::make_shared<Op>();
          if (!op_of(d->desc(CUDNN_ATTR_OPERATION_SDPA_FWD_SOFTMAX_DESC), sm.get(), why)) return false;
          if (sm->kind != Kind::Softmax) { *why = "scaled dot-product attention: the softmax descriptor is not a softmax"; return false; }
          if (sm->role[kSink] >= 0) {
            op->in.push_back(sm->in[sm->role[kSink]]);
            op->role[kSink] = static_cast<int>(op->in.size() - 1);
          }
          for (int r : {kStats, kMax, kSumExp})
            if (sm->role[r] > 0) {
              if (op->role[r] >= 0) { *why = "scaled dot-product attention: statistics given twice"; return false; }
              op->more.push_back(sm->more[sm->role[r] - 1]);
              op->role[r] = static_cast<int>(op->more.size());
            }
          op->softmax = sm;
        }
      } else {
        ok = take(CUDNN_ATTR_OPERATION_SDPA_BWD_DQDESC, kDQ, true, true) && take(CUDNN_ATTR_OPERATION_SDPA_BWD_DKDESC, kDK, true, true) &&
             take(CUDNN_ATTR_OPERATION_SDPA_BWD_DVDESC, kDV, true, true) && take(CUDNN_ATTR_OPERATION_SDPA_BWD_QDESC, kQ, true, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_BWD_KDESC, kK, true, false) && take(CUDNN_ATTR_OPERATION_SDPA_BWD_VDESC, kV, true, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_BWD_ODESC, kO, true, false) && take(CUDNN_ATTR_OPERATION_SDPA_BWD_DODDESC, kDO, true, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_BWD_STATSDESC, kStats, true, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_BWD_SCALEDESC, kScale, false, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_BWD_SEQ_LEN_QDESC, kSeqQ, false, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_BWD_SEQ_LEN_KVDESC, kSeqKV, false, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_BWD_SINK_DESC, kSink, false, false) &&
             take(CUDNN_ATTR_OPERATION_SDPA_BWD_DSINK_DESC, kDSink, false, true);
        // The sink's gradient needs the sink (cudnn-frontend's rule too).
        if (ok && op->role[kDSink] >= 0 && op->role[kSink] < 0) {
          *why = "scaled dot-product attention backward: the sink's gradient needs the sink";
          return false;
        }
      }
      if (!ok) return false;
      // FP8 attention (documentation-derived, not checked against a card): Q, K and V all FP8, with the four descale
      // factors, the two scale factors and O's amax, each one float.
      if (fwd) {
        auto fp8 = [](cudnnDataType_t t) { return t == CUDNN_DATA_FP8_E4M3 || t == CUDNN_DATA_FP8_E5M2; };
        const bool qkv8 = fp8(op->in[op->role[kQ]].l.type) && fp8(op->in[op->role[kK]].l.type) && fp8(op->in[op->role[kV]].l.type);
        const bool any8 = fp8(op->in[op->role[kQ]].l.type) || fp8(op->in[op->role[kK]].l.type) || fp8(op->in[op->role[kV]].l.type);
        bool given = false;
        for (int r : {kDescQ, kDescK, kDescV, kDescS, kScaleS, kScaleO, kAmaxS, kAmaxO}) given = given || op->role[r] >= 0;
        if (any8 && !qkv8) { *why = "scaled dot-product attention: Q, K and V must all be FP8 or none"; return false; }
        if (given && !qkv8) { *why = "scaled dot-product attention: FP8 scale factors on an attention that is not FP8"; return false; }
        if (qkv8) {
          for (int r : {kDescQ, kDescK, kDescV, kDescS, kScaleS, kScaleO})
            if (op->role[r] < 0 || op->in[op->role[r]].l.count() != 1 || op->in[op->role[r]].l.type != CUDNN_DATA_FLOAT) {
              *why = "scaled dot-product attention: FP8 attention needs the descale factors of Q, K, V and S and the scale factors "
                     "of S and O, each one float";
              return false;
            }
          if (op->role[kAmaxO] < 0) { *why = "scaled dot-product attention: FP8 attention needs O's amax"; return false; }
        }
      }
      // The score modifier subgraph: a graph run on the scaled scores
      // (bias, masks, ALiBi, soft-capping) whose input and output uids are
      // given; its other tensors come from this graph's variant pack.
      const Desc* sg = d->desc(fwd ? CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH : CUDNN_ATTR_OPERATION_SDPA_BWD_SUBGRAPH);
      if (sg) {
        op->sub_in = d->i64(fwd ? CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH_INPUT_UID : CUDNN_ATTR_OPERATION_SDPA_BWD_SUBGRAPH_INPUT_UID, -1);
        op->sub_out = d->i64(fwd ? CUDNN_ATTR_OPERATION_SDPA_FWD_SUBGRAPH_OUTPUT_UID : CUDNN_ATTR_OPERATION_SDPA_BWD_SUBGRAPH_OUTPUT_UID, -1);
        op->sub = std::make_shared<std::vector<Op>>();
        if (!schedule_ops(sg, op->sub.get(), why, {op->sub_in})) return false;
        // Its device inputs are this operation's too (for the schedule and
        // the variant pack); virtual ones stay inside it.
        for (const Op& so : *op->sub)
          for (const GTensor& t : so.in)
            if (!t.is_virtual && !t.by_value) op->in.push_back(t);
      }
      // Shapes: Q [B, Hq, Sq, D], K [B, Hk, Skv, D], V [B, Hv, Skv, Dv], O [B, Hq, Sq, Dv],
      // Hk and Hv dividing Hq; or K and V page containers.
      const vc::Layout &Q = op->in[op->role[kQ]].l, &K = op->in[op->role[kK]].l, &V = op->in[op->role[kV]].l;
      const vc::Layout& O = fwd ? op->out.l : op->in[op->role[kO]].l;
      const bool paged = op->role[kPageK] >= 0 || op->role[kPageV] >= 0;
      if (paged && (op->role[kPageK] < 0 || op->role[kPageV] < 0 || (op->role[kSeqKV] < 0 && op->role[kCuKV] < 0))) {
        *why = "scaled dot-product attention: paged K and V need both page tables and the K/V sequence lengths";
        return false;
      }
      bool shapes = Q.rank == 4 && K.rank == 4 && V.rank == 4 && O.rank == 4 && K.dims[3] == Q.dims[3] &&
                    O.dims[0] == Q.dims[0] && O.dims[1] == Q.dims[1] && O.dims[2] == Q.dims[2] && O.dims[3] == V.dims[3] &&
                    K.dims[1] >= 1 && V.dims[1] >= 1 && Q.dims[1] % K.dims[1] == 0 && Q.dims[1] % V.dims[1] == 0;
      if (shapes && !paged)
        shapes = K.dims[0] == Q.dims[0] && V.dims[0] == Q.dims[0] && K.dims[2] == V.dims[2];
      if (!shapes) { *why = "scaled dot-product attention: Q, K, V and O do not fit together"; return false; }
      for (int r : {kSeqQ, kSeqKV})
        if (op->role[r] >= 0 && op->in[op->role[r]].l.count() != static_cast<size_t>(Q.dims[0])) {
          *why = "scaled dot-product attention: a sequence-length tensor does not have one element per batch";
          return false;
        }
      // Cumulative sequence lengths: one more element than batches (the
      // running sum of the lengths, from 0), INT32, and a side gives either
      // its length or its cumulative length, not both.
      for (int r : {kCuQ, kCuKV}) {
        if (op->role[r] < 0) continue;
        const GTensor& cu = op->in[op->role[r]];
        if (cu.l.count() != static_cast<size_t>(Q.dims[0] + 1) || cu.l.type != CUDNN_DATA_INT32) {
          *why = "scaled dot-product attention: a cumulative sequence-length tensor must be INT32 with one element per batch and one more";
          return false;
        }
        if (op->role[r == kCuQ ? kSeqQ : kSeqKV] >= 0) {
          *why = "scaled dot-product attention: a side gives its sequence length or its cumulative one, not both";
          return false;
        }
      }
      if (op->role[kScale] >= 0 && op->in[op->role[kScale]].l.count() != 1) {
        *why = "scaled dot-product attention: the scale is not a single element";
        return false;
      }
      if (!fwd && op->role[kSink] >= 0) {
        vc::Layout rows;
        rows.rank = 4, rows.dims[0] = Q.dims[0], rows.dims[1] = Q.dims[1], rows.dims[2] = Q.dims[2], rows.dims[3] = 1;
        if (!broadcasts(op->in[op->role[kSink]].l, rows) ||
            (op->role[kDSink] >= 0 && !broadcasts(op->more[static_cast<size_t>(op->role[kDSink] - 1)].l, rows))) {
          *why = "scaled dot-product attention backward: the sink (and its gradient) must broadcast onto the rows";
          return false;
        }
      }
      return true;
    }
    default: {
      const char* n = op_name(d->type);
      *why = n ? std::string("the ") + n + " operation is not implemented"
               : "operation descriptor type " + std::to_string(d->type) + " is not implemented";
      return false;
    }
  }
}

// A graph's operations in an order that runs: each after the ones whose
// outputs it reads. Every tensor no operation writes must be one the variant
// pack supplies (not virtual) -- or, for a subgraph (an attention operation's
// score modifiers), one of free_inputs, which its operation provides.
// cudnn-frontend 1.30 builds an attention sink's gradient as
//   dSink = reduce_add(exp(sink - stats) * rowsum(dO * O))
// (a SUB, an EXP, a MUL and an ADD reduction), whose sign is the opposite of
// the gradient: the sink's probability exp(sink - stats) goes to no value, so
// dSink = -sum(exp(sink - stats) * D). The card returns the gradient
// (measured: dnn_attention's sink cases on an RTX 3060, cuDNN 9.27, fail by
// exactly the sign against the literal graph and pass against the gradient),
// so a reduction of that shape -- an ADD over a product of an EXP of (a graph
// input - a tensor) and another tensor, into a result the shape of that
// input -- is negated.
void mark_sink_gradients(std::vector<Op>* order) {
  std::map<int64_t, const Op*> producer;
  for (const Op& o : *order) {
    producer[o.out.uid] = &o;
    for (const GTensor& t : o.more) producer[t.uid] = &o;
  }
  auto made_by = [&](const GTensor& t, Kind k, cudnnPointwiseMode_t pw) -> const Op* {
    const auto it = producer.find(t.uid);
    if (it == producer.end() || it->second->kind != k) return nullptr;
    if (k == Kind::Pointwise && it->second->pw != pw) return nullptr;
    return it->second;
  };
  for (Op& r : *order) {
    if (r.kind != Kind::Reduction || r.red != CUDNN_REDUCE_TENSOR_ADD || r.in.empty()) continue;
    const Op* mul = made_by(r.in[0], Kind::Pointwise, CUDNN_POINTWISE_MUL);
    if (!mul || mul->in.size() != 2) continue;
    for (const GTensor& factor : mul->in) {
      const Op* ex = made_by(factor, Kind::Pointwise, CUDNN_POINTWISE_EXP);
      const Op* sub = ex && !ex->in.empty() ? made_by(ex->in[0], Kind::Pointwise, CUDNN_POINTWISE_SUB) : nullptr;
      if (!sub || sub->in.size() != 2 || producer.count(sub->in[0].uid)) continue;
      if (sub->in[0].l.count() == r.out.l.count()) r.alpha = -r.alpha;
    }
  }
}

bool schedule_ops(const Desc* graph, std::vector<Op>* order, std::string* why, const std::set<int64_t>& free_inputs) {
  const Attr* ops = graph->get(CUDNN_ATTR_OPERATIONGRAPH_OPS);
  if (!ops || ops->count < 1) { *why = "the graph has no operations"; return false; }
  std::vector<Op> all(static_cast<size_t>(ops->count));
  std::map<int64_t, size_t> producer;
  for (size_t i = 0; i < all.size(); ++i) {
    const Desc* d = graph->desc(CUDNN_ATTR_OPERATIONGRAPH_OPS, i);
    if (!d || !op_of(d, &all[i], why)) return false;
    std::vector<int64_t> outs{all[i].out.uid};
    for (const GTensor& t : all[i].more) outs.push_back(t.uid);
    for (int64_t uid : outs)
      if (!producer.emplace(uid, i).second) {
        *why = "tensor " + std::to_string(uid) + " is written by two operations";
        return false;
      }
  }
  for (const Op& o : all)
    for (const GTensor& t : o.in)
      if (t.is_virtual && !producer.count(t.uid) && !free_inputs.count(t.uid)) {
        *why = "virtual tensor " + std::to_string(t.uid) + " is read but no operation writes it";
        return false;
      }
  std::vector<bool> done(all.size(), false);
  std::set<int64_t> ready;
  order->clear();
  while (order->size() < all.size()) {
    bool progress = false;
    for (size_t i = 0; i < all.size(); ++i) {
      if (done[i]) continue;
      bool ok = true;
      for (const GTensor& t : all[i].in) ok &= !producer.count(t.uid) || ready.count(t.uid);
      if (!ok) continue;
      done[i] = true, progress = true;
      ready.insert(all[i].out.uid);
      for (const GTensor& t : all[i].more) ready.insert(t.uid);
      order->push_back(all[i]);
    }
    if (!progress) { *why = "the graph's operations depend on each other in a cycle"; return false; }
  }
  mark_sink_gradients(order);
  return true;
}
bool schedule(const Desc* graph, std::vector<Op>* order, std::string* why) {
  return schedule_ops(graph, order, why, {});
}

// Whether this library can run a graph, and if not, why. A graph made
// without a handle is a subgraph (an attention operation's score modifiers):
// its virtual inputs come from the operation that holds it.
bool runnable(const Desc* graph, std::string* why) {
  std::vector<Op> order;
  void* h = nullptr;
  if (const Attr* ha = graph->get(CUDNN_ATTR_OPERATIONGRAPH_HANDLE))
    if (ha->bytes.size() >= sizeof h) std::memcpy(&h, ha->bytes.data(), sizeof h);
  if (!h) {
    std::set<int64_t> any;
    const Attr* ops = graph->get(CUDNN_ATTR_OPERATIONGRAPH_OPS);
    for (int64_t i = 0; ops && i < ops->count; ++i) {
      Op o;
      const Desc* d = graph->desc(CUDNN_ATTR_OPERATIONGRAPH_OPS, static_cast<size_t>(i));
      if (d && op_of(d, &o, why))
        for (const GTensor& t : o.in)
          if (t.is_virtual) any.insert(t.uid);
    }
    return schedule_ops(graph, &order, why, any);
  }
  return schedule(graph, &order, why);
}

// Does the current device's cuDNN have an engine for a rotary embedding alone? An H100 (cc 9.0) plans both the forward and the backward graph
// (nvidia/tests/data/card/h100/logs/native/cudnn-dnn_frontend_ops.txt.gz, 2026-12-15); the RTX 3060 refuses them. The profile says which
// (numerics.cudnn_rope_alone, absent: refuse); the runtime shim exports the answer.
bool rope_alone_engine() {
  using Fn = int (*)(int);
  static const Fn fn = reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, "vgpu_cudnn_rope_alone_v1"));
  if (!fn) return false;
  int dev = 0;
  cudaGetDevice(&dev);
  return fn(dev) != 0;
}

// The sum the current device's tensor cores make of e4m3 products in wgmma, when its profile names one (numerics.tensor_sum_wgmma_fp8; false: none,
// the products are summed exactly). cuDNN's FP8 attention on an H100 runs both of its products through it (the unnormalised-P form, see run_sdpa).
bool wgmma_fp8_rule(vgpu::Fp8SumRule* rule) {
  using Fn = int (*)(int, unsigned*, int*, int*);
  static const Fn fn = reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, "vgpu_cudnn_wgmma_fp8_rule_v1"));
  if (!fn) return false;
  int dev = 0;
  cudaGetDevice(&dev);
  unsigned chunk = 0;
  int grid = 0, bits = 0;
  if (!fn(dev, &chunk, &grid, &bits)) return false;
  *rule = vgpu::Fp8SumRule{"wgmma e4m3", chunk, grid, bits};
  return true;
}

// Why no cuDNN engine on the RTX 3060 this follows offers one for a graph
// that is otherwise valid (empty: one does). An operation's own reason, or:
// rotary embedding alone -- cuDNN runs it only inside a graph with a matrix
// multiplication or attention (the kernel-generation engine's "no MMA node"
// refusal, measured on an RTX 3060; an H100's profile lifts it, see rope_alone_engine).
std::string engine_gap(const Desc* graph) {
  const Attr* ops = graph->get(CUDNN_ATTR_OPERATIONGRAPH_OPS);
  bool rope = false, mma = false;
  for (int64_t i = 0; ops && i < ops->count; ++i) {
    Op o;
    std::string why;
    const Desc* d = graph->desc(CUDNN_ATTR_OPERATIONGRAPH_OPS, static_cast<size_t>(i));
    if (!d || !op_of(d, &o, &why)) continue;
    if (!o.gap.empty()) return o.gap;
    rope |= o.kind == Kind::Rope;
    mma |= o.kind == Kind::Matmul || o.kind == Kind::ConvFwd || o.kind == Kind::ConvData || o.kind == Kind::ConvFilter ||
           o.kind == Kind::SdpaFwd || o.kind == Kind::SdpaBwd || o.kind == Kind::MoeFwd;
  }
  if (rope && !mma && !rope_alone_engine())
    return "CUDNN_STATUS_NOT_SUPPORTED; Reason: (mmaNodeCount == 0) && !is_pointwise_fusion && (resampleNodeCount == 0)";
  return "";
}

// Why an execution plan cannot be built for a graph the heuristics offered an
// engine for (empty: it can).
std::string plan_gap(const Desc* graph) {
  const Attr* ops = graph->get(CUDNN_ATTR_OPERATIONGRAPH_OPS);
  for (int64_t i = 0; ops && i < ops->count; ++i) {
    Op o;
    std::string why;
    const Desc* d = graph->desc(CUDNN_ATTR_OPERATIONGRAPH_OPS, static_cast<size_t>(i));
    if (d && op_of(d, &o, &why) && !o.late_gap.empty()) return o.late_gap;
  }
  return "";
}

/* ---- running one operation ---- */

double erf_gelu(double x) { return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0))); }
double tanh_gelu_inner(double x) { return std::sqrt(2.0 / M_PI) * (x + 0.044715 * x * x * x); }
double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }

double pointwise(const Op& op, double x, double b, double t, int64_t index) {
  switch (op.pw) {
    case CUDNN_POINTWISE_ADD: return x + b;
    case CUDNN_POINTWISE_ADD_SQUARE: return x + b * b;
    case CUDNN_POINTWISE_DIV: return x / b;
    case CUDNN_POINTWISE_MAX: return std::max(x, b);
    case CUDNN_POINTWISE_MIN: return std::min(x, b);
    case CUDNN_POINTWISE_MOD: return std::fmod(x, b);
    case CUDNN_POINTWISE_MUL: return x * b;
    case CUDNN_POINTWISE_POW: return std::pow(x, b);
    case CUDNN_POINTWISE_SUB: return x - b;
    case CUDNN_POINTWISE_ATAN2: return std::atan2(x, b);
    case CUDNN_POINTWISE_ABS: return std::fabs(x);
    case CUDNN_POINTWISE_CEIL: return std::ceil(x);
    case CUDNN_POINTWISE_COS: return std::cos(x);
    case CUDNN_POINTWISE_EXP: return std::exp(x);
    case CUDNN_POINTWISE_FLOOR: return std::floor(x);
    case CUDNN_POINTWISE_LOG: return std::log(x);
    case CUDNN_POINTWISE_NEG: return -x;
    case CUDNN_POINTWISE_RSQRT: return 1.0 / std::sqrt(x);
    case CUDNN_POINTWISE_SIN: return std::sin(x);
    case CUDNN_POINTWISE_SQRT: return std::sqrt(x);
    case CUDNN_POINTWISE_TAN: return std::tan(x);
    case CUDNN_POINTWISE_ERF: return std::erf(x);
    case CUDNN_POINTWISE_IDENTITY: return x;
    case CUDNN_POINTWISE_RECIPROCAL: return 1.0 / x;
    case CUDNN_POINTWISE_CMP_EQ: return x == b;
    case CUDNN_POINTWISE_CMP_NEQ: return x != b;
    case CUDNN_POINTWISE_CMP_GT: return x > b;
    case CUDNN_POINTWISE_CMP_GE: return x >= b;
    case CUDNN_POINTWISE_CMP_LT: return x < b;
    case CUDNN_POINTWISE_CMP_LE: return x <= b;
    case CUDNN_POINTWISE_LOGICAL_AND: return x != 0.0 && b != 0.0;
    case CUDNN_POINTWISE_LOGICAL_OR: return x != 0.0 || b != 0.0;
    case CUDNN_POINTWISE_LOGICAL_NOT: return x == 0.0;
    case CUDNN_POINTWISE_GEN_INDEX: return static_cast<double>(index);
    case CUDNN_POINTWISE_BINARY_SELECT: return t != 0.0 ? x : b;
    case CUDNN_POINTWISE_RELU_FWD:
      // Below the lower clip: lower + slope * (x - lower); above the upper: upper.
      if (x < op.lower) return op.lower + op.slope * (x - op.lower);
      if (op.has_upper && x > op.upper) return op.upper;
      return x;
    case CUDNN_POINTWISE_TANH_FWD: return std::tanh(x);
    case CUDNN_POINTWISE_SIGMOID_FWD: return sigm(x);
    case CUDNN_POINTWISE_ELU_FWD: return x > 0.0 ? x : op.elu_alpha * (std::exp(x) - 1.0);
    case CUDNN_POINTWISE_GELU_FWD: return erf_gelu(x);
    case CUDNN_POINTWISE_SOFTPLUS_FWD: return std::log1p(std::exp(op.softplus_beta * x)) / op.softplus_beta;
    case CUDNN_POINTWISE_SWISH_FWD: return x * sigm(op.swish_beta * x);
    case CUDNN_POINTWISE_GELU_APPROX_TANH_FWD: return 0.5 * x * (1.0 + std::tanh(tanh_gelu_inner(x)));
    // The backward modes: b is dy, x the forward pass's input.
    case CUDNN_POINTWISE_RELU_BWD:
      if (x <= op.lower) return b * op.slope;
      if (op.has_upper && x >= op.upper) return 0.0;
      return b;
    case CUDNN_POINTWISE_TANH_BWD: { const double th = std::tanh(x); return b * (1.0 - th * th); }
    case CUDNN_POINTWISE_SIGMOID_BWD: { const double s = sigm(x); return b * s * (1.0 - s); }
    case CUDNN_POINTWISE_ELU_BWD: return x > 0.0 ? b : b * op.elu_alpha * std::exp(x);
    case CUDNN_POINTWISE_GELU_BWD: {
      const double cdf = 0.5 * (1.0 + std::erf(x / std::sqrt(2.0)));
      const double pdf = std::exp(-0.5 * x * x) / std::sqrt(2.0 * M_PI);
      return b * (cdf + x * pdf);
    }
    case CUDNN_POINTWISE_SOFTPLUS_BWD: return b * sigm(op.softplus_beta * x);
    case CUDNN_POINTWISE_SWISH_BWD: {
      const double s = sigm(op.swish_beta * x);
      return b * (s + op.swish_beta * x * s * (1.0 - s));
    }
    case CUDNN_POINTWISE_GELU_APPROX_TANH_BWD: {
      const double u = tanh_gelu_inner(x), th = std::tanh(u);
      const double du = std::sqrt(2.0 / M_PI) * (1.0 + 3.0 * 0.044715 * x * x);
      return b * (0.5 * (1.0 + th) + 0.5 * x * (1.0 - th * th) * du);
    }
    default: return 0.0;
  }
}

// For each element of c (logical order), the logical index of a's element
// broadcast onto it: a's extent is c's, 1, or a divisor of c's (each of a's
// entries then covering a consecutive group of c's).
std::vector<size_t> broadcast_index(const vc::Layout& a0, const vc::Layout& c) {
  const vc::Layout a = at_rank(a0, c.rank);
  std::vector<size_t> idx(c.count());
  if (a.same_dims(c)) {   // nothing to broadcast: element i is element i
    vgpu::hostpar::for_range(idx.size(), 1, [&](size_t b, size_t e) { for (size_t i = b; i < e; ++i) idx[i] = i; });
    return idx;
  }
  // a's logical stride in each dimension, and how many consecutive c elements share one of a's entries along it.
  size_t sa[vc::kMaxRank] = {};
  int64_t grp[vc::kMaxRank] = {};
  {
    size_t s = 1;
    for (int d = c.rank; d-- > 0;) {
      sa[d] = s;
      s *= static_cast<size_t>(a.dims[d]);
      grp[d] = c.dims[d] / a.dims[d];
    }
  }
  // In pieces over the host's threads; each starts from its first element's multi-index and then walks with counters
  // (no division per element): j = sum over d of (at[d] / grp[d]) * sa[d].
  vgpu::hostpar::for_range(idx.size(), static_cast<uint64_t>(c.rank) + 2, [&](size_t b, size_t e) {
    int64_t at[vc::kMaxRank] = {}, rem[vc::kMaxRank] = {};
    size_t rest = b, j = 0;
    for (int d = c.rank; d-- > 0;) {
      at[d] = static_cast<int64_t>(rest % static_cast<size_t>(c.dims[d]));
      rest /= static_cast<size_t>(c.dims[d]);
      rem[d] = at[d] % grp[d];
      j += static_cast<size_t>(at[d] / grp[d]) * sa[d];
    }
    for (size_t i = b; i < e; ++i) {
      idx[i] = j;
      for (int d = c.rank; d-- > 0;) {
        if (++at[d] < c.dims[d]) {
          if (++rem[d] == grp[d]) rem[d] = 0, j += sa[d];
          break;
        }
        // d wraps to 0: its entry of a goes back to the first
        j -= static_cast<size_t>((at[d] - 1) / grp[d]) * sa[d];
        at[d] = 0, rem[d] = 0;
      }
    }
  });
  return idx;
}

// Batched c = a b. a's and b's batch dimensions broadcast or group onto c's;
// per-batch M, N and K overrides (the leading rows, columns and terms a
// padded batch really has) leave the rest of c at the padding value.
void run_matmul(const Op& op, const std::vector<const std::vector<double>*>& in, std::vector<double>* c) {
  const vc::Layout &A = op.in[0].l, &B = op.in[1].l, &C = op.out.l;
  const std::vector<double> &a = *in[0], &b = *in[1];
  const int r = C.rank;
  const int64_t M = C.dims[r - 2], N = C.dims[r - 1], K = A.dims[r - 1];
  // The batch: C's leading dimensions, with a's and b's broadcast onto them.
  vc::Layout cb, ab, bb;
  cb.rank = ab.rank = bb.rank = r - 2;
  for (int i = 0; i < r - 2; ++i) cb.dims[i] = C.dims[i], ab.dims[i] = A.dims[i], bb.dims[i] = B.dims[i];
  const size_t batches = r > 2 ? cb.count() : 1;
  const std::vector<size_t> ai = r > 2 ? broadcast_index(ab, cb) : std::vector<size_t>{0};
  const std::vector<size_t> bi = r > 2 ? broadcast_index(bb, cb) : std::vector<size_t>{0};
  // An override's value for each batch.
  auto per_batch = [&](int role, int64_t full) {
    std::vector<int64_t> v(batches, full);
    if (op.role[role] < 0) return v;
    vc::Layout ob;
    ob.rank = r - 2;
    const vc::Layout& L = op.in[op.role[role]].l;
    for (int i = 0; i < r - 2; ++i) ob.dims[i] = L.dims[i];
    const std::vector<size_t> oi = r > 2 ? broadcast_index(ob, cb) : std::vector<size_t>{0};
    for (size_t q = 0; q < batches; ++q)
      v[q] = std::max<int64_t>(0, std::min<int64_t>(full, static_cast<int64_t>((*in[op.role[role]])[oi[q]])));
    return v;
  };
  const std::vector<int64_t> Mq = per_batch(kMOverride, M), Nq = per_batch(kNOverride, N), Kq = per_batch(kKOverride, K);
  c->assign(batches * M * N, op.pad_value);
  // Many products too small to thread inside: the batches (independent) go to the host's threads, one product each.
  if (op.acc != vc::Accum::Half && batches > 1 && static_cast<uint64_t>(M) * N * K < (1u << 24)) {
    double* const cdata = c->data();
    const double* const adata = a.data();
    const double* const bdata = b.data();
    const unsigned nt = vgpu::hostpar::plan(static_cast<uint64_t>(batches) * static_cast<uint64_t>(M) * N * static_cast<uint64_t>(K > 0 ? K : 1),
                                            static_cast<int64_t>(batches), 1u << 22);
    vgpu::hostpar::parallel_for(nt, static_cast<int64_t>(batches), [&](int64_t qi) {
      const size_t q = static_cast<size_t>(qi);
      const double* pa = adata + ai[q] * M * K;
      const double* pb = bdata + bi[q] * K * N;
      double* pc = cdata + q * M * N;
      if (Mq[q] > 0 && Nq[q] > 0)
        vgpu::hostgemm::gemm<double, double>(true, true, Mq[q], Nq[q], Kq[q], pa, K, pb, N,
                                             [=](int64_t i, int64_t j, double acc) { pc[i * N + j] = acc; },
                                             vgpu::hostgemm::Isa::Auto, /*threads=*/1);
    });
    return;
  }
  for (size_t q = 0; q < batches; ++q) {
    const double* pa = a.data() + ai[q] * M * K;
    const double* pb = b.data() + bi[q] * K * N;
    double* pc = c->data() + q * M * N;
    if (op.acc != vc::Accum::Half) {
      // Each element is the chain  s = s + a*b  over k, which the host product runs for many elements at once in the same
      // order (A is [M, K] and B is [K, N], both row-major: op(A) = A^T and op(B) = B^T of the column-major views).
      if (Mq[q] > 0 && Nq[q] > 0)
        vgpu::hostgemm::gemm<double, double>(true, true, Mq[q], Nq[q], Kq[q], pa, K, pb, N,
                                       [=](int64_t i, int64_t j, double acc) { pc[i * N + j] = acc; });
      continue;
    }
    for (int64_t i = 0; i < Mq[q]; ++i)
      for (int64_t j = 0; j < Nq[q]; ++j) {
        double s = 0.0;
        for (int64_t k = 0; k < Kq[q]; ++k)
          s = vc::half_to_float(vc::float_to_half(static_cast<float>(s) + static_cast<float>(pa[i * K + k]) * static_cast<float>(pb[k * N + j])));
        pc[i * N + j] = s;
      }
  }
}

void run_reduction(const Op& op, const std::vector<double>& x, std::vector<double>* y) {
  const vc::Layout &X = op.in[0].l, &Y = op.out.l;
  const size_t ny = Y.count();
  std::vector<double> acc(ny, 0.0);
  std::vector<int64_t> cnt(ny, 0);
  int64_t at[vc::kMaxRank] = {};
  for (size_t i = 0; i < x.size(); ++i) {
    size_t o = 0;
    for (int d = 0; d < X.rank; ++d) o = o * Y.dims[d] + at[d] / (X.dims[d] / Y.dims[d]);
    const double v = x[i];
    const int64_t k = cnt[o]++;
    double& a = acc[o];
    switch (op.red) {
      case CUDNN_REDUCE_TENSOR_ADD: case CUDNN_REDUCE_TENSOR_AVG: a = k ? a + v : v; break;
      case CUDNN_REDUCE_TENSOR_MUL: a = k ? a * v : v; break;
      case CUDNN_REDUCE_TENSOR_MUL_NO_ZEROS: if (v != 0.0) a = (k && a != 0.0) ? a * v : (k ? a : v); else if (!k) a = 0.0; break;
      case CUDNN_REDUCE_TENSOR_MIN: a = k ? std::min(a, v) : v; break;
      case CUDNN_REDUCE_TENSOR_MAX: a = k ? std::max(a, v) : v; break;
      case CUDNN_REDUCE_TENSOR_AMAX: a = k ? std::max(a, std::fabs(v)) : std::fabs(v); break;
      case CUDNN_REDUCE_TENSOR_NORM1: a += std::fabs(v); break;
      case CUDNN_REDUCE_TENSOR_NORM2: a += v * v; break;
    }
    for (int d = X.rank; d-- > 0;) {
      if (++at[d] < X.dims[d]) break;
      at[d] = 0;
    }
  }
  for (size_t o = 0; o < ny; ++o) {
    if (op.red == CUDNN_REDUCE_TENSOR_AVG && cnt[o]) acc[o] /= static_cast<double>(cnt[o]);
    if (op.red == CUDNN_REDUCE_TENSOR_NORM2) acc[o] = std::sqrt(acc[o]);
  }
  *y = std::move(acc);
}

// Layer, instance, batch and RMS normalization: statistics over the
// dimensions where the statistics tensor has extent 1 (by default those the
// mode names: all but N; all but N and C; all but C; all but N), then
// y = scale * (x - mean) * inv + bias, with inv = 1 / sqrt(var + eps) and,
// for RMS, no mean. The backward pass, from the saved statistics:
//   dx = inv * (g - mean(g) - xhat * mean(g * xhat)),  g = dy * scale
// (no mean(g) term for RMS), and dscale, dbias summed over the dimensions
// where they have extent 1. outs[0] is op.out; outs[k] is op.more[k - 1].
/* ---- multi-GPU batch normalization: the executions meet here ---- */

// One round of a group's exchange: every participant adds its vector, and all
// get the sum back. The group is named by its peer statistics tensors'
// addresses (every participant passes the same list). The sum is taken in
// sorted order, so every participant, and every run, gets the same bits.
struct PeerRound {
  size_t expected;
  std::vector<std::vector<double>> parts;
  std::vector<double> sum;
  bool done = false, failed = false;
  std::string error;
  explicit PeerRound(size_t n) : expected(n) {}
};
std::mutex g_peer_mutex;
std::condition_variable g_peer_cv;
std::map<std::vector<uintptr_t>, std::shared_ptr<PeerRound>> g_peer_open;

// How long a participant waits for the others: cuDNN's kernels wait for as
// long as it takes, but a host thread that waits on a participant which never
// comes (another process, or the same thread's next call) would hang the
// program, so it fails instead. VGPU_CUDNN_PEER_TIMEOUT_MS overrides it.
int64_t peer_timeout_ms() {
  const char* e = std::getenv("VGPU_CUDNN_PEER_TIMEOUT_MS");
  const long long v = e ? std::atoll(e) : 0;
  return v > 0 ? v : 60000;
}

// The sum of the participants' vectors, in the order of their bits (a NaN has no order of its own), so that every
// participant and every run gets the same bits. False if they differ in length.
bool sum_parts(std::vector<std::vector<double>>* parts, std::vector<double>* sum, std::string* error) {
  std::sort(parts->begin(), parts->end(), [](const std::vector<double>& a, const std::vector<double>& b) {
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
      uint64_t x, y;
      std::memcpy(&x, &a[i], sizeof x);
      std::memcpy(&y, &b[i], sizeof y);
      if (x != y) return x < y;
    }
    return a.size() < b.size();
  });
  sum->assign((*parts)[0].size(), 0.0);
  for (const std::vector<double>& p : *parts) {
    if (p.size() != sum->size()) {
      *error = "the participants' statistics do not have the same shape";
      return false;
    }
    for (size_t i = 0; i < p.size(); ++i) (*sum)[i] += p[i];
  }
  return true;
}

bool peer_exchange(const std::vector<uintptr_t>& group, std::vector<double>* v, std::string* why) {
  std::unique_lock<std::mutex> lk(g_peer_mutex);
  std::shared_ptr<PeerRound>& open = g_peer_open[group];
  if (!open) open = std::make_shared<PeerRound>(group.size());
  const std::shared_ptr<PeerRound> r = open;
  r->parts.push_back(*v);
  if (vc::trace()) {
    std::fprintf(stderr, "[vgpu][trace] peer exchange: thread %zu, group of %zu (first buffer %p), %zu of %zu here\n",
                 std::hash<std::thread::id>()(std::this_thread::get_id()) % 100000, group.size(),
                 group.empty() ? nullptr : reinterpret_cast<void*>(group[0]), r->parts.size(), r->expected);
  }
  if (r->parts.size() == r->expected) {
    if (!sum_parts(&r->parts, &r->sum, &r->error)) r->failed = true;
    r->done = true;
    g_peer_open.erase(group);
    g_peer_cv.notify_all();
  } else if (!g_peer_cv.wait_for(lk, std::chrono::milliseconds(peer_timeout_ms()), [&] { return r->done; })) {
    // The round is abandoned for everyone in it.
    r->done = r->failed = true;
    r->error = std::to_string(r->parts.size()) + " of " + std::to_string(r->expected) +
               " participants arrived (threads of this process, one per peer statistics tensor, or processes whose tensors are shared memory)";
    auto it = g_peer_open.find(group);
    if (it != g_peer_open.end() && it->second == r) g_peer_open.erase(it);
    g_peer_cv.notify_all();
  }
  if (r->failed) {
    *why = "multi-GPU normalization: " + r->error;
    return false;
  }
  *v = r->sum;
  return true;
}

// ---- participants in other processes ----
//
// A peer statistics tensor that is memory shared between processes -- a file mapped MAP_SHARED, which is what
// cudaIpcOpenMemHandle gives, and what a program that has pinned a shared mapping (cudaHostRegister) has -- names its
// group by the file and offset, the same in every process however each maps it. Such a group meets through files
// in the machine directory instead: a round is a set of files r<k>.<participant>, each holding one participant's
// vector, written whole and renamed into place. A participant joins the newest round if it is not complete yet,
// else starts the next, waits for all of the group's files, and sums them as peer_exchange does. A round's files
// are removed two rounds on, when every participant has certainly read them (a round starts only once the one
// before it is complete); files of processes that no longer exist are ignored.

// The (device, inode, byte offset) of the file mapping `addr` is in, as a string; empty if it is not in a
// MAP_SHARED mapping of a file (or of shared memory) -- ordinary memory, which another process cannot see.
std::string shared_identity(uintptr_t addr) {
  using HostAddr = void* (*)(const void*, size_t);
  static const HostAddr host_address = reinterpret_cast<HostAddr>(dlsym(RTLD_DEFAULT, "vgpu_host_address_v1"));
  uintptr_t host = addr;
  if (host_address)
    if (void* h = host_address(reinterpret_cast<const void*>(addr), 1)) host = reinterpret_cast<uintptr_t>(h);
  FILE* f = std::fopen("/proc/self/maps", "r");
  if (!f) return {};
  std::string id;
  char line[1024];
  while (std::fgets(line, sizeof line, f)) {
    unsigned long long lo = 0, hi = 0, off = 0, inode = 0;
    char perms[8] = {0}, dev[16] = {0};
    if (std::sscanf(line, "%llx-%llx %7s %llx %15s %llu", &lo, &hi, perms, &off, dev, &inode) != 6) continue;
    if (host < lo || host >= hi) continue;
    if (perms[3] == 's' && inode != 0) id = std::string(dev) + ":" + std::to_string(inode) + ":" + std::to_string(off + (host - lo));
    break;
  }
  std::fclose(f);
  return id;
}

// The files of round `k` in `dir` that belong to live processes: their names.
std::vector<std::string> round_files(const std::string& dir, uint64_t k) {
  std::vector<std::string> out;
  DIR* d = ::opendir(dir.c_str());
  if (!d) return out;
  const std::string prefix = "r" + std::to_string(k) + ".";
  while (dirent* e = ::readdir(d)) {
    const std::string n = e->d_name;
    if (n.compare(0, prefix.size(), prefix) != 0 || n.find(".tmp") != std::string::npos) continue;
    // r<k>.<pid>.<participant>: a process that is gone left it behind.
    const long pid = std::atol(n.c_str() + prefix.size());
    if (pid > 0 && ::kill(static_cast<pid_t>(pid), 0) != 0 && errno == ESRCH) continue;
    out.push_back(n);
  }
  ::closedir(d);
  return out;
}

// The round directories this process used. At exit, a directory whose files all belong to this process or to
// processes that are gone is removed (the last participant out does it); one a peer still has files in is left,
// and the next group to start sweeps the leftovers.
std::mutex g_peer_dirs_mutex;
std::set<std::string> g_peer_dirs;

bool peer_dir_is_stale(const std::string& dir) {
  DIR* d = ::opendir(dir.c_str());
  if (!d) return false;
  bool stale = true;
  while (dirent* e = ::readdir(d)) {
    const std::string n = e->d_name;
    if (n[0] != 'r' || n.size() < 2 || n[1] < '0' || n[1] > '9') continue;
    const size_t dot = n.find('.');
    const long pid = dot == std::string::npos ? 0 : std::atol(n.c_str() + dot + 1);
    if (pid > 0 && pid != static_cast<long>(::getpid()) && !(::kill(static_cast<pid_t>(pid), 0) != 0 && errno == ESRCH)) stale = false;
  }
  ::closedir(d);
  return stale;
}

void remove_peer_dir(const std::string& dir) {
  if (DIR* d = ::opendir(dir.c_str())) {
    std::vector<std::string> names;
    while (dirent* e = ::readdir(d))
      if (e->d_name[0] == 'r') names.push_back(e->d_name);
    ::closedir(d);
    for (const std::string& n : names) ::unlink((dir + "/" + n).c_str());
  }
  ::rmdir(dir.c_str());
}

void sweep_peer_dirs_at_exit() {
  std::lock_guard<std::mutex> lk(g_peer_dirs_mutex);
  for (const std::string& dir : g_peer_dirs)
    if (peer_dir_is_stale(dir)) remove_peer_dir(dir);
}

// Leftovers of groups whose processes are all gone.
void sweep_old_peer_dirs(const std::string& root, const std::string& keep) {
  DIR* d = ::opendir(root.c_str());
  if (!d) return;
  std::vector<std::string> dirs;
  while (dirent* e = ::readdir(d))
    if (std::strncmp(e->d_name, "cudnn-peers-", 12) == 0) dirs.push_back(root + "/" + e->d_name);
  ::closedir(d);
  for (const std::string& dir : dirs)
    if (dir != keep && peer_dir_is_stale(dir)) remove_peer_dir(dir);
}

bool peer_exchange_files(const std::vector<std::string>& ids, std::vector<double>* v, std::string* why) {
  uint64_t h = 1469598103934665603ull;
  for (const std::string& s : ids)
    for (char c : s) h = (h ^ static_cast<unsigned char>(c)) * 1099511628211ull;
  char name[64];
  std::snprintf(name, sizeof name, "/cudnn-peers-%016llx", static_cast<unsigned long long>(h));
  const std::string dir = vgpu::telemetry::default_path() + name;
  ::mkdir(vgpu::telemetry::default_path().c_str(), 0700);
  ::mkdir(dir.c_str(), 0700);
  {
    std::lock_guard<std::mutex> lk(g_peer_dirs_mutex);
    static const bool registered = (std::atexit(sweep_peer_dirs_at_exit), true);
    (void)registered;
    if (g_peer_dirs.insert(dir).second) sweep_old_peer_dirs(vgpu::telemetry::default_path(), dir);
  }
  const size_t expected = ids.size();
  static std::atomic<unsigned> seq{0};
  const std::string who = std::to_string(::getpid()) + "." + std::to_string(seq.fetch_add(1));
  // The round: the newest one with files, if it is not complete, else the next.
  uint64_t k = 0;
  {
    std::vector<uint64_t> seen;
    if (DIR* d = ::opendir(dir.c_str())) {
      while (dirent* e = ::readdir(d))
        if (e->d_name[0] == 'r' && e->d_name[1] >= '0' && e->d_name[1] <= '9') seen.push_back(std::strtoull(e->d_name + 1, nullptr, 10));
      ::closedir(d);
    }
    for (uint64_t r : seen) k = std::max(k, r);
    if (!seen.empty() && round_files(dir, k).size() >= expected) ++k;
  }
  const std::string mine = "r" + std::to_string(k) + "." + who;
  {
    const std::string tmp = dir + "/" + mine + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) {
      *why = "multi-GPU normalization: cannot write " + tmp;
      return false;
    }
    const uint64_t n = v->size();
    std::fwrite(&n, sizeof n, 1, f);
    std::fwrite(v->data(), sizeof(double), v->size(), f);
    std::fclose(f);
    ::rename(tmp.c_str(), (dir + "/" + mine).c_str());
  }
  if (k >= 2) {
    DIR* d = ::opendir(dir.c_str());
    std::vector<std::string> old;
    if (d) {
      while (dirent* e = ::readdir(d))
        if (e->d_name[0] == 'r' && e->d_name[1] >= '0' && e->d_name[1] <= '9' && std::strtoull(e->d_name + 1, nullptr, 10) + 2 <= k) old.push_back(e->d_name);
      ::closedir(d);
    }
    for (const std::string& n : old) ::unlink((dir + "/" + n).c_str());
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(peer_timeout_ms());
  std::vector<std::string> files;
  for (;;) {
    files = round_files(dir, k);
    if (files.size() >= expected) break;
    if (std::chrono::steady_clock::now() > deadline) {
      ::unlink((dir + "/" + mine).c_str());
      *why = "multi-GPU normalization: " + std::to_string(files.size()) + " of " + std::to_string(expected) +
             " participants arrived (one process or thread per peer statistics tensor)";
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::vector<std::vector<double>> parts;
  for (const std::string& n : files) {
    FILE* f = std::fopen((dir + "/" + n).c_str(), "rb");
    uint64_t cnt = 0;
    if (!f || std::fread(&cnt, sizeof cnt, 1, f) != 1) {
      if (f) std::fclose(f);
      *why = "multi-GPU normalization: cannot read " + n;
      return false;
    }
    parts.emplace_back(cnt);
    if (std::fread(parts.back().data(), sizeof(double), cnt, f) != cnt) {
      std::fclose(f);
      *why = "multi-GPU normalization: " + n + " is cut short";
      return false;
    }
    std::fclose(f);
  }
  std::vector<double> sum;
  std::string error;
  if (!sum_parts(&parts, &sum, &error)) {
    *why = "multi-GPU normalization: " + error;
    return false;
  }
  *v = std::move(sum);
  return true;
}

// Sums a vector over the participants; false (and a reason) if they do not all come.
using Exchange = std::function<bool(std::vector<double>*)>;

bool run_norm(const Op& op, const std::vector<const std::vector<double>*>& in, std::vector<std::vector<double>>* outs,
              const Exchange& exchange) {
  const vc::Layout& X = op.in[op.role[kX]].l;
  const std::vector<double>& x = *in[op.role[kX]];
  const size_t n = x.size();
  auto input = [&](int r) -> const std::vector<double>* { return op.role[r] >= 0 ? in[op.role[r]] : nullptr; };
  auto layout_in = [&](int r) -> const vc::Layout* { return op.role[r] >= 0 ? &op.in[op.role[r]].l : nullptr; };
  auto layout_out = [&](int r) -> const vc::Layout* {
    return op.role[r] < 0 ? nullptr : op.role[r] == 0 ? &op.out.l : &op.more[op.role[r] - 1].l;
  };
  // The statistics' shape.
  vc::Layout st;
  const vc::Layout* given = nullptr;
  for (const vc::Layout* l : {layout_out(kMeanOut), layout_out(kInvOut), layout_in(kMean), layout_in(kInv)})
    if (l && !given) given = l;
  if (given) {
    st = *given;
  } else {
    st.rank = X.rank;
    for (int i = 0; i < X.rank; ++i) {
      const bool keep = op.norm == CUDNN_BATCH_NORM ? i == 1 : op.norm == CUDNN_INSTANCE_NORM ? i <= 1 : i == 0;
      st.dims[i] = keep ? X.dims[i] : 1;
    }
  }
  const std::vector<size_t> si = broadcast_index(st, X);
  const size_t ns = st.count();
  std::vector<double> cnt(ns, 0.0);
  for (size_t i = 0; i < n; ++i) cnt[si[i]] += 1;
  const bool rms = op.norm == CUDNN_RMS_NORM;
  const double eps = input(kEps) ? (*input(kEps))[0] : 0.0;
  auto bcast = [&](int r, double dflt) {  // a parameter, per element of x
    std::vector<double> v(n, dflt);
    if (op.role[r] < 0) return v;
    const std::vector<size_t> bi = broadcast_index(op.in[op.role[r]].l, X);
    for (size_t i = 0; i < n; ++i) v[i] = (*in[op.role[r]])[bi[i]];
    return v;
  };
  std::vector<double> mean(ns, 0.0), inv(ns, 0.0), var(ns, 0.0);
  const bool saved = op.role[kInv] >= 0 && (rms || op.role[kMean] >= 0);
  if ((op.kind == Kind::NormFwd && op.training) || (op.kind == Kind::NormBwd && !saved)) {
    if (!op.peers.empty()) {
      // Every participant's sums of x and x^2 and its count, per statistic:
      // the batch is all of their batches together (measured on two RTX
      // 3060s, cuDNN 9.27: the mean, inverse variance, output and running
      // statistics are those of the combined batch).
      std::vector<double> v(3 * ns, 0.0);
      for (size_t i = 0; i < n; ++i) v[si[i]] += x[i], v[ns + si[i]] += x[i] * x[i];
      for (size_t k = 0; k < ns; ++k) v[2 * ns + k] = cnt[k];
      if (!exchange(&v)) return false;
      for (size_t k = 0; k < ns; ++k) {
        cnt[k] = v[2 * ns + k];
        mean[k] = v[k] / cnt[k];
        var[k] = std::max(0.0, v[ns + k] / cnt[k] - mean[k] * mean[k]);
        inv[k] = 1.0 / std::sqrt(var[k] + eps);
      }
    } else {
    for (size_t i = 0; i < n; ++i) mean[si[i]] += rms ? 0.0 : x[i];
    for (size_t k = 0; k < ns; ++k) mean[k] /= cnt[k];
    for (size_t i = 0; i < n; ++i) { const double c = x[i] - mean[si[i]]; var[si[i]] += c * c; }
    for (size_t k = 0; k < ns; ++k) var[k] /= cnt[k], inv[k] = 1.0 / std::sqrt(var[k] + eps);
    }
  } else {
    // From the given statistics, read in st's own order.
    const std::vector<size_t> mi = input(kMean) ? broadcast_index(*layout_in(kMean), st) : std::vector<size_t>{};
    const std::vector<size_t> ii = broadcast_index(*layout_in(kInv), st);
    for (size_t k = 0; k < ns; ++k) {
      mean[k] = input(kMean) && !rms ? (*input(kMean))[mi[k]] : 0.0;
      inv[k] = (*input(kInv))[ii[k]];
    }
  }
  const std::vector<double> scale = bcast(kScale, 1.0);
  outs->assign(1 + op.more.size(), {});
  auto put = [&](int r, std::vector<double> v) { if (op.role[r] >= 0) (*outs)[op.role[r]] = std::move(v); };
  // Statistics in an output tensor's own shape (it is st's, or broadcast-equal).
  auto stats_out = [&](int r, const std::vector<double>& v) {
    const vc::Layout* l = layout_out(r);
    if (!l) return;
    const std::vector<size_t> bi = broadcast_index(st, *l);
    std::vector<double> o(l->count());
    for (size_t k = 0; k < o.size(); ++k) o[k] = v[bi[k]];
    put(r, std::move(o));
  };
  if (op.kind == Kind::NormFwd) {
    const std::vector<double> bias = bcast(kBias, 0.0);
    std::vector<double> y(n);
    for (size_t i = 0; i < n; ++i) y[i] = scale[i] * (x[i] - mean[si[i]]) * inv[si[i]] + bias[i];
    put(kY, std::move(y));
    if (op.training) {
      stats_out(kMeanOut, mean);
      stats_out(kInvOut, inv);
      if (op.role[kRunMeanOut] >= 0) {
        // Running variance tracks the unbiased estimate.
        const double f = (*input(kFactor))[0];
        const std::vector<size_t> rmi = broadcast_index(*layout_in(kRunMeanIn), st);
        const std::vector<size_t> rvi = broadcast_index(*layout_in(kRunVarIn), st);
        std::vector<double> rm(ns), rv(ns);
        for (size_t k = 0; k < ns; ++k) {
          const double unbiased = cnt[k] > 1 ? var[k] * cnt[k] / (cnt[k] - 1) : var[k];
          rm[k] = (1.0 - f) * (*input(kRunMeanIn))[rmi[k]] + f * mean[k];
          rv[k] = (1.0 - f) * (*input(kRunVarIn))[rvi[k]] + f * unbiased;
        }
        stats_out(kRunMeanOut, rm);
        stats_out(kRunVarOut, rv);
      }
    }
    return true;
  }
  // Backward.
  const std::vector<double> dy = bcast(kDy, 0.0);
  std::vector<double> xhat(n), g(n), mg(ns, 0.0), mgx(ns, 0.0);
  for (size_t i = 0; i < n; ++i) {
    xhat[i] = (x[i] - mean[si[i]]) * inv[si[i]];
    g[i] = dy[i] * scale[i];
    mg[si[i]] += g[i];
    mgx[si[i]] += g[i] * xhat[i];
  }
  // The scale and bias gradients, over this batch.
  std::vector<double> grads[2];
  const int grad_roles[2] = {kDscale, kDbias};
  for (int j = 0; j < 2; ++j) {
    const vc::Layout* l = layout_out(grad_roles[j]);
    if (!l) continue;
    const std::vector<size_t> bi = broadcast_index(*l, X);
    grads[j].assign(l->count(), 0.0);
    for (size_t i = 0; i < n; ++i) grads[j][bi[i]] += j == 0 ? dy[i] * xhat[i] : dy[i];
  }
  if (!op.peers.empty()) {
    // The batch is every participant's together (measured on two RTX 3060s,
    // cuDNN 9.27): dx follows from the combined sums, and the gradients of
    // the scale and bias come back as the combined sums divided by the
    // number of participants -- their mean, which a data-parallel program
    // sums again across GPUs.
    std::vector<double> v;
    v.insert(v.end(), mg.begin(), mg.end());
    v.insert(v.end(), mgx.begin(), mgx.end());
    v.insert(v.end(), cnt.begin(), cnt.end());
    v.insert(v.end(), grads[0].begin(), grads[0].end());
    v.insert(v.end(), grads[1].begin(), grads[1].end());
    if (!exchange(&v)) return false;
    size_t at = 0;
    for (double* dst : {mg.data(), mgx.data(), cnt.data()}) {
      std::copy(v.begin() + static_cast<std::ptrdiff_t>(at), v.begin() + static_cast<std::ptrdiff_t>(at + ns), dst);
      at += ns;
    }
    for (std::vector<double>& gr : grads)
      for (double& e : gr) e = v[at++] / static_cast<double>(op.peers.size());
  }
  std::vector<double> dx(n);
  for (size_t i = 0; i < n; ++i) {
    const size_t k = si[i];
    dx[i] = inv[k] * (g[i] - (rms ? 0.0 : mg[k] / cnt[k]) - xhat[i] * mgx[k] / cnt[k]);
  }
  put(kDx, std::move(dx));
  for (int j = 0; j < 2; ++j)
    if (layout_out(grad_roles[j])) put(grad_roles[j], std::move(grads[j]));
  return true;
}

// Pooling as the graph API's resampling: per (n, c), each output's window
// over the input, the padding read as zero, minus infinity or the nearest
// edge value as the padding mode says. Average pooling includes padded taps
// in its divisor or not as its mode says; the maximum's gradient goes to the
// first largest tap, recomputed from x.
// The index tensor (max pooling's, measured on an RTX 3060 with cuDNN 9.27):
// the maximum's position in its window, row-major over the window's taps
// with padded taps counted, as INT8; the backward pass may take it in place
// of x.
void run_pool(const Op& op, const std::vector<const std::vector<double>*>& in, std::vector<std::vector<double>>* outs) {
  std::vector<double>* r = &(*outs)[0];
  const bool fwd = op.kind == Kind::PoolFwd;
  const vc::Layout& X = fwd ? op.in[0].l : op.out.l;
  const vc::Layout& Y = fwd ? op.out.l : op.in[0].l;
  if (op.resample == CUDNN_RESAMPLE_BILINEAR) {
    // Bilinear upsampling (the one configuration with an engine: see op_of). Output i, in each
    // spatial dimension, samples the input at s = i * stride - pre + window / 2 - 1/2, clamped to
    // the input's extent, between the two pixels either side of it by their distance -- measured
    // on an RTX 3060 (the weights are exact: s is a multiple of 1/2 here).
    const int64_t C = X.dims[1], H = X.dims[2], W = X.dims[3], OH = Y.dims[2], OW = Y.dims[3];
    auto s_of = [&](int64_t i, int dim) { return static_cast<double>(i) * op.fstr[dim] - op.fpre[dim] + op.fwin[dim] / 2 - 0.5; };
    r->assign(static_cast<size_t>(X.dims[0] * C * OH * OW), 0.0);
    for (int64_t n = 0; n < X.dims[0]; ++n)
      for (int64_t c = 0; c < C; ++c)
        for (int64_t i = 0; i < OH; ++i) {
          const double sy = std::min(std::max(s_of(i, 0), 0.0), static_cast<double>(H - 1));
          const int64_t y0 = static_cast<int64_t>(std::floor(sy)), y1 = std::min(y0 + 1, H - 1);
          const double fy = sy - static_cast<double>(y0);
          for (int64_t j = 0; j < OW; ++j) {
            const double sx = std::min(std::max(s_of(j, 1), 0.0), static_cast<double>(W - 1));
            const int64_t x0 = static_cast<int64_t>(std::floor(sx)), x1 = std::min(x0 + 1, W - 1);
            const double fx = sx - static_cast<double>(x0);
            auto at = [&](int64_t y, int64_t x) { return (*in[0])[static_cast<size_t>(((n * C + c) * H + y) * W + x)]; };
            (*r)[static_cast<size_t>(((n * C + c) * OH + i) * OW + j)] =
                (1 - fy) * ((1 - fx) * at(y0, x0) + fx * at(y0, x1)) + fy * ((1 - fx) * at(y1, x0) + fx * at(y1, x1));
          }
        }
    return;
  }
  int64_t I[3] = {1, 1, 1}, O[3] = {1, 1, 1}, Wn[3] = {1, 1, 1}, P[3] = {0, 0, 0}, S[3] = {1, 1, 1};
  for (int i = 0; i < op.nsp; ++i) {
    const int k = 3 - op.nsp + i;
    I[k] = X.dims[2 + i], O[k] = Y.dims[2 + i], Wn[k] = op.win[i], P[k] = op.pre[i], S[k] = op.pstr[i];
  }
  const int64_t NC = X.dims[0] * X.dims[1], isz = I[0] * I[1] * I[2], osz = O[0] * O[1] * O[2];
  const bool is_max = op.resample == CUDNN_RESAMPLE_MAXPOOL;
  const std::vector<double>* xin = fwd ? in[0] : (is_max && op.role[kX] >= 0 ? in[op.role[kX]] : nullptr);
  const std::vector<double>* idx_in = !fwd && op.role[kIdx] >= 0 ? in[op.role[kIdx]] : nullptr;
  std::vector<double>* idx_out = fwd && op.role[kIdx] > 0 ? &(*outs)[op.role[kIdx]] : nullptr;
  if (idx_out) idx_out->assign(static_cast<size_t>(NC * osz), 0.0);
  r->assign(static_cast<size_t>(fwd ? NC * osz : NC * isz), 0.0);
  for (int64_t nc = 0; nc < NC; ++nc)
    for (int64_t o = 0; o < osz; ++o) {
      const int64_t o0 = o / (O[1] * O[2]), o1 = (o / O[2]) % O[1], o2 = o % O[2];
      double best = -INFINITY, sum = 0.0;
      int64_t arg = -1, valid = 0, taps = 0, warg = 0;
      for (int64_t a = 0; a < Wn[0]; ++a)
        for (int64_t b = 0; b < Wn[1]; ++b)
          for (int64_t c = 0; c < Wn[2]; ++c) {
            int64_t p[3] = {o0 * S[0] - P[0] + a, o1 * S[1] - P[1] + b, o2 * S[2] - P[2] + c};
            ++taps;
            bool inside = true;
            for (int d = 0; d < 3; ++d) inside &= p[d] >= 0 && p[d] < I[d];
            if (!inside && op.padding == CUDNN_EDGE_VAL_PAD) {
              for (int d = 0; d < 3; ++d) p[d] = std::min(std::max<int64_t>(p[d], 0), I[d] - 1);
              inside = true;
            }
            double v;
            int64_t at = -1;
            if (inside) {
              at = (p[0] * I[1] + p[1]) * I[2] + p[2];
              v = xin ? (*xin)[static_cast<size_t>(nc * isz + at)] : 0.0;
              ++valid;
            } else {
              if (op.padding == CUDNN_NEG_INF_PAD) continue;
              v = 0.0;  // zero padding
            }
            if (is_max && (arg == -1 || v > best)) best = v, arg = at, warg = (a * Wn[1] + b) * Wn[2] + c;
            sum += v;
          }
      const double div = op.resample == CUDNN_RESAMPLE_AVGPOOL_EXCLUDE_PADDING ? static_cast<double>(valid)
                                                                              : static_cast<double>(taps);
      if (fwd) {
        (*r)[static_cast<size_t>(nc * osz + o)] = is_max ? best : (div ? sum / div : 0.0);
        if (idx_out) (*idx_out)[static_cast<size_t>(nc * osz + o)] = static_cast<double>(warg);
        continue;
      }
      const double g = (*in[0])[static_cast<size_t>(nc * osz + o)];
      if (is_max && idx_in) {
        // The window position the forward pass recorded.
        const int64_t w = static_cast<int64_t>((*idx_in)[static_cast<size_t>(nc * osz + o)]);
        if (w < 0 || w >= Wn[0] * Wn[1] * Wn[2]) continue;
        int64_t p[3] = {o0 * S[0] - P[0] + w / (Wn[1] * Wn[2]), o1 * S[1] - P[1] + (w / Wn[2]) % Wn[1], o2 * S[2] - P[2] + w % Wn[2]};
        bool inside = true;
        for (int d = 0; d < 3; ++d) inside &= p[d] >= 0 && p[d] < I[d];
        if (!inside && op.padding == CUDNN_EDGE_VAL_PAD) {
          for (int d = 0; d < 3; ++d) p[d] = std::min(std::max<int64_t>(p[d], 0), I[d] - 1);
          inside = true;
        }
        if (inside) (*r)[static_cast<size_t>(nc * isz + (p[0] * I[1] + p[1]) * I[2] + p[2])] += g;
        continue;
      }
      if (is_max) {
        if (arg >= 0) (*r)[static_cast<size_t>(nc * isz + arg)] += g;  // a padded maximum takes it nowhere
        continue;
      }
      for (int64_t a = 0; a < Wn[0]; ++a)
        for (int64_t b = 0; b < Wn[1]; ++b)
          for (int64_t c = 0; c < Wn[2]; ++c) {
            int64_t p[3] = {o0 * S[0] - P[0] + a, o1 * S[1] - P[1] + b, o2 * S[2] - P[2] + c};
            bool inside = true;
            for (int d = 0; d < 3; ++d) inside &= p[d] >= 0 && p[d] < I[d];
            if (!inside && op.padding == CUDNN_EDGE_VAL_PAD) {
              for (int d = 0; d < 3; ++d) p[d] = std::min(std::max<int64_t>(p[d], 0), I[d] - 1);
              inside = true;
            }
            if (inside && div) (*r)[static_cast<size_t>(nc * isz + (p[0] * I[1] + p[1]) * I[2] + p[2])] += g / div;
          }
    }
}

// Concatenation: each input's elements at their offset along the axis.
void run_concat(const Op& op, const std::vector<const std::vector<double>*>& in, std::vector<double>* r) {
  const vc::Layout& Y = op.out.l;
  const int ax = static_cast<int>(op.axis);
  int64_t outer = 1, inner = 1;
  for (int k = 0; k < ax; ++k) outer *= Y.dims[k];
  for (int k = ax + 1; k < Y.rank; ++k) inner *= Y.dims[k];
  r->assign(Y.count(), 0.0);
  int64_t at = 0;
  for (size_t i = 0; i < op.in.size(); ++i) {
    const int64_t e = op.in[i].l.dims[ax];
    for (int64_t o = 0; o < outer; ++o)
      for (int64_t j = 0; j < e * inner; ++j)
        (*r)[static_cast<size_t>((o * Y.dims[ax] + at) * inner + j)] = (*in[i])[static_cast<size_t>(o * e * inner + j)];
    at += e;
  }
}

/* ---- Philox: the RNG operation's generator and attention's dropout ---- */

// Philox4x32-10 (Salmon et al., "Parallel random numbers: as easy as 1, 2,
// 3"), keyed and countered as PyTorch's PhiloxRNGEngine, which cuDNN's RNG
// operation documents it follows: key = seed, counter = {offset, subsequence}
// (each a 64-bit pair of words).
struct Philox4 {
  uint32_t v[4];
};
Philox4 philox(uint64_t seed, uint64_t subsequence, uint64_t offset) {
  uint32_t c[4] = {static_cast<uint32_t>(offset), static_cast<uint32_t>(offset >> 32), static_cast<uint32_t>(subsequence),
                   static_cast<uint32_t>(subsequence >> 32)};
  uint32_t k[2] = {static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)};
  for (int r = 0; r < 10; ++r) {
    const uint64_t p0 = 0xD2511F53ull * c[0], p1 = 0xCD9E8D57ull * c[2];
    const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32), lo0 = static_cast<uint32_t>(p0);
    const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32), lo1 = static_cast<uint32_t>(p1);
    const uint32_t n0 = hi1 ^ c[1] ^ k[0], n2 = hi0 ^ c[3] ^ k[1];
    c[0] = n0, c[1] = lo1, c[2] = n2, c[3] = lo0;
    k[0] += 0x9E3779B9u, k[1] += 0xBB67AE85u;
  }
  return {{c[0], c[1], c[2], c[3]}};
}
// A 32-bit draw as a uniform value in [0, 1).
double unit(uint32_t x) { return static_cast<double>(x) * (1.0 / 4294967296.0); }

// The i-th draw of a stream: the i-th 32-bit output of subsequence 0 from
// the offset on, as PyTorch's engine hands them out.
uint32_t draw(uint64_t seed, uint64_t offset, uint64_t i) {
  return philox(seed, 0, offset + i / 4).v[i % 4];
}

/* ---- data movement: reshape, transpose, slice, paged cache load ---- */

// xr and yr: the ragged offsets of x and y, when they are ragged (a view of
// packed sequences keeps their packing).
void run_reshape(const Op& op, const std::vector<double>& x, std::vector<double>* y, const std::vector<double>* xr,
                 const std::vector<double>* yr) {
  const GTensor &X = op.in[0], &Y = op.out;
  if (!op.view_only) {  // the same row-major order
    *y = x;
    return;
  }
  // y is x's memory read through y's strides: find, for each of y's
  // element offsets, the element of x that lives there.
  const std::vector<int64_t> xo = element_offsets(X, xr), yo = element_offsets(Y, yr);
  int64_t hi = 0;
  for (int64_t o : xo) hi = std::max(hi, o + 1);
  std::vector<int64_t> at(static_cast<size_t>(hi), -1);
  for (size_t i = 0; i < xo.size(); ++i)
    if (xo[i] >= 0) at[static_cast<size_t>(xo[i])] = static_cast<int64_t>(i);
  y->assign(yo.size(), 0.0);
  for (size_t i = 0; i < yo.size(); ++i)
    if (yo[i] >= 0 && yo[i] < hi && at[static_cast<size_t>(yo[i])] >= 0) (*y)[i] = x[static_cast<size_t>(at[static_cast<size_t>(yo[i])])];
}

void run_transpose(const Op& op, const std::vector<double>& x, std::vector<double>* y) {
  const vc::Layout &X = op.in[0].l, &Y = op.out.l;
  y->assign(Y.count(), 0.0);
  int64_t at[vc::kMaxRank] = {}, xs[vc::kMaxRank] = {};
  for (int d = X.rank, s = 1; d-- > 0;) xs[d] = s, s *= static_cast<int>(X.dims[d]);
  for (size_t i = 0; i < y->size(); ++i) {
    int64_t j = 0;
    for (int d = 0; d < Y.rank; ++d) j += at[d] * xs[op.perm[d]];  // y index d is x index perm[d]
    (*y)[i] = x[static_cast<size_t>(j)];
    for (int d = Y.rank; d-- > 0;) {
      if (++at[d] < Y.dims[d]) break;
      at[d] = 0;
    }
  }
}

void run_slice(const Op& op, const std::vector<double>& x, std::vector<double>* y) {
  const vc::Layout &X = op.in[0].l, &Y = op.out.l;
  y->assign(Y.count(), 0.0);
  int64_t at[vc::kMaxRank] = {}, xs[vc::kMaxRank] = {};
  for (int d = X.rank, s = 1; d-- > 0;) xs[d] = s, s *= static_cast<int>(X.dims[d]);
  for (size_t i = 0; i < y->size(); ++i) {
    int64_t j = 0;
    for (int d = 0; d < Y.rank; ++d) j += (op.start[d] + at[d] * op.sstride[d]) * xs[d];
    (*y)[i] = x[static_cast<size_t>(j)];
    for (int d = Y.rank; d-- > 0;) {
      if (++at[d] < Y.dims[d]) break;
      at[d] = 0;
    }
  }
}

// Gathers [B, H, S, D] from a container of pages [blocks, H, block size, D]:
// position s of batch b is in page table[b, s / block size].
void page_gather(const vc::Layout& C, const std::vector<double>& cont, const std::vector<double>& table, int64_t pages,
                 int64_t B, int64_t S, const std::vector<double>* seq, std::vector<double>* out) {
  const int64_t H = C.dims[1], bs = C.dims[2], D = C.dims[3];
  out->assign(static_cast<size_t>(B * H * S * D), 0.0);
  for (int64_t b = 0; b < B; ++b) {
    const int64_t len = seq ? std::min<int64_t>(S, static_cast<int64_t>((*seq)[static_cast<size_t>(b)])) : S;
    for (int64_t s = 0; s < len; ++s) {
      const int64_t page = static_cast<int64_t>(table[static_cast<size_t>(b * pages + s / bs)]);
      if (page < 0 || page >= C.dims[0]) continue;
      for (int64_t h = 0; h < H; ++h)
        for (int64_t d = 0; d < D; ++d)
          (*out)[static_cast<size_t>(((b * H + h) * S + s) * D + d)] =
              cont[static_cast<size_t>(((page * H + h) * bs + s % bs) * D + d)];
    }
  }
}

void run_paged_load(const Op& op, const std::vector<const std::vector<double>*>& in, std::vector<double>* y) {
  const vc::Layout &C = op.in[op.role[kContainer]].l, &T = op.in[op.role[kPageTable]].l, &Y = op.out.l;
  // y may be declared transposed ([B, H, D, S], K's form for Q K^T): its
  // strides say which; the gather is done in [B, H, S, D] and laid out.
  const bool kt = Y.dims[2] == C.dims[3] && Y.strides[2] < Y.strides[3] && (Y.dims[3] != C.dims[3] || Y.strides[2] == 1);
  const int64_t S = kt ? Y.dims[3] : Y.dims[2];
  std::vector<double> g;
  page_gather(C, *in[op.role[kContainer]], *in[op.role[kPageTable]], T.dims[2], Y.dims[0], S, in[op.role[kSeqLen]], &g);
  if (!kt) {
    *y = std::move(g);
    return;
  }
  const int64_t B = Y.dims[0], H = Y.dims[1], D = Y.dims[2];
  y->assign(g.size(), 0.0);
  for (int64_t b = 0; b < B; ++b)
    for (int64_t h = 0; h < H; ++h)
      for (int64_t s = 0; s < S; ++s)
        for (int64_t d = 0; d < D; ++d)
          (*y)[static_cast<size_t>(((b * H + h) * D + d) * S + s)] = g[static_cast<size_t>(((b * H + h) * S + s) * D + d)];
}

/* ---- random numbers, statistics, softmax and masks ---- */

// The RNG operation: one draw per element of y in its logical order.
// Bernoulli gives 1 with the given probability; uniform covers [min, max);
// normal pairs draws through Box-Muller.
void run_rng(const Op& op, const std::vector<const std::vector<double>*>& in, std::vector<double>* y) {
  const uint64_t seed = op.role[kSeed] >= 0 ? static_cast<uint64_t>(static_cast<int64_t>((*in[op.role[kSeed]])[0]))
                                            : static_cast<uint64_t>(op.seed);
  const uint64_t offset = static_cast<uint64_t>(static_cast<int64_t>((*in[op.role[kOffset]])[0]));
  const size_t n = op.out.l.count();
  y->assign(n, 0.0);
  for (size_t i = 0; i < n; ++i) {
    const double u = unit(draw(seed, offset, i));
    switch (op.dist) {
      case CUDNN_RNG_DISTRIBUTION_BERNOULLI: (*y)[i] = u < op.prob ? 1.0 : 0.0; break;
      case CUDNN_RNG_DISTRIBUTION_UNIFORM: (*y)[i] = op.umin + u * (op.umax - op.umin); break;
      default: {
        const double u2 = unit(draw(seed, offset ^ 0x8000000000000000ull, i));
        (*y)[i] = op.nmean + op.nstd * std::sqrt(-2.0 * std::log(1.0 - u)) * std::cos(2.0 * M_PI * u2);
        break;
      }
    }
  }
}

void run_genstats(const Op& op, const std::vector<double>& x, std::vector<std::vector<double>>* outs) {
  const vc::Layout& X = op.in[0].l;
  const int64_t C = X.dims[1];
  int64_t inner = 1;
  for (int d = 2; d < X.rank; ++d) inner *= X.dims[d];
  std::vector<double> sum(static_cast<size_t>(C), 0.0), sq(static_cast<size_t>(C), 0.0);
  for (size_t i = 0; i < x.size(); ++i) {
    const size_t c = static_cast<size_t>((static_cast<int64_t>(i) / inner) % C);
    sum[c] += x[i], sq[c] += x[i] * x[i];
  }
  outs->assign(2, {});
  (*outs)[op.role[kSum]] = std::move(sum);
  (*outs)[op.role[kSqSum]] = std::move(sq);
}

// Softmax along each row (the last dimension) of x, with an optional sink
// logit per row joining the denominator: m = max(row, sink), e = exp(x - m),
// z = sum(e) + exp(sink - m), y = e / z; stats = m + log z (the log-sum-exp),
// and m and z themselves. A row with nothing unmasked gives y = 0.
struct SoftmaxRows {
  std::vector<double> y, stats, max, sum;
};
SoftmaxRows softmax_rows(const std::vector<double>& x, int64_t cols, const std::vector<double>* sink_per_row) {
  SoftmaxRows r;
  const size_t rows = x.size() / static_cast<size_t>(cols);
  r.y.assign(x.size(), 0.0);
  r.stats.assign(rows, 0.0), r.max.assign(rows, 0.0), r.sum.assign(rows, 0.0);
  // Rows are independent. Each exp is computed once and kept (the value is the same each time it is asked for).
  const unsigned threads = vgpu::hostpar::plan(static_cast<uint64_t>(x.size()) * 25, static_cast<int64_t>(rows));
  vgpu::hostpar::parallel_for(threads, static_cast<int64_t>(rows), [&](int64_t ri) {
    const size_t i = static_cast<size_t>(ri);
    const double* xr = x.data() + i * static_cast<size_t>(cols);
    double m = -INFINITY;
    for (int64_t j = 0; j < cols; ++j) m = std::max(m, xr[j]);
    const double sink = sink_per_row ? (*sink_per_row)[i] : -INFINITY;
    m = std::max(m, sink);
    double z = 0.0;
    if (m != -INFINITY) {
      double* yr = r.y.data() + i * static_cast<size_t>(cols);
      for (int64_t j = 0; j < cols; ++j) {
        const double e = std::exp(xr[j] - m);
        yr[j] = e;
        z += e;
      }
      if (sink != -INFINITY) z += std::exp(sink - m);
      for (int64_t j = 0; j < cols; ++j) yr[j] = yr[j] / z;
    }
    r.max[i] = m, r.sum[i] = z, r.stats[i] = m + std::log(z);
  });
  return r;
}

void run_softmax(const Op& op, const std::vector<const std::vector<double>*>& in, std::vector<std::vector<double>>* outs) {
  const vc::Layout& X = op.in[op.role[kX]].l;
  const int64_t cols = X.dims[X.rank - 1];
  std::vector<double> sink;
  if (op.role[kSink] >= 0) {
    vc::Layout row = X;
    row.dims[X.rank - 1] = 1;
    const std::vector<size_t> si = broadcast_index(op.in[op.role[kSink]].l, row);
    sink.resize(si.size());
    for (size_t i = 0; i < si.size(); ++i) sink[i] = (*in[op.role[kSink]])[si[i]];
  }
  SoftmaxRows r = softmax_rows(*in[op.role[kX]], cols, sink.empty() ? nullptr : &sink);
  outs->assign(1 + op.more.size(), {});
  (*outs)[0] = std::move(r.y);
  if (op.role[kStats] > 0) (*outs)[op.role[kStats]] = std::move(r.stats);
  if (op.role[kMax] > 0) (*outs)[op.role[kMax]] = std::move(r.max);
  if (op.role[kSumExp] > 0) (*outs)[op.role[kSumExp]] = std::move(r.sum);
}

// One input of a band mask or an attention operation, broadcast onto x and
// read at element i (or a default when absent).
struct Bcast {
  const std::vector<double>* v = nullptr;
  std::vector<size_t> idx;
  double dflt = 0.0;
  double operator[](size_t i) const { return v ? (*v)[idx[i]] : dflt; }
};
Bcast bcast_of(const Op& op, const std::vector<const std::vector<double>*>& in, int role, const vc::Layout& onto, double dflt) {
  Bcast b;
  b.dflt = dflt;
  if (op.role[role] < 0) return b;
  b.v = in[op.role[role]];
  b.idx = broadcast_index(op.in[op.role[role]].l, onto);
  return b;
}

// Whether element (row, col) of batch b's scores is inside a band; see the
// diagonal band mask's description in op_of.
bool in_band(bool left_mode, cudnnPointwiseMode_t cmp, double row, double col, double bound, double sq, double skv,
             bool have_sq, bool have_skv) {
  double a, b;
  if (!left_mode) {
    a = row + bound + (have_skv ? skv : 0.0) - (have_sq ? sq : 0.0);
    b = col;
  } else {
    a = col + bound - (have_skv ? skv : 0.0) + (have_sq ? sq : 0.0);
    b = row;
  }
  switch (cmp) {
    case CUDNN_POINTWISE_CMP_GT: return a > b;
    case CUDNN_POINTWISE_CMP_GE: return a >= b;
    case CUDNN_POINTWISE_CMP_LT: return a < b;
    case CUDNN_POINTWISE_CMP_LE: return a <= b;
    case CUDNN_POINTWISE_CMP_EQ: return a == b;
    case CUDNN_POINTWISE_CMP_NEQ: return a != b;
    default: return a >= b;
  }
}

void run_bandmask(const Op& op, const std::vector<const std::vector<double>*>& in, std::vector<double>* y) {
  const vc::Layout& X = op.in[op.role[kX]].l;
  const std::vector<double>& x = *in[op.role[kX]];
  const bool left_mode = op.role[kLeft] >= 0;
  const Bcast fill = bcast_of(op, in, kFill, X, 0.0), sq = bcast_of(op, in, kSeqQ, X, 0.0), skv = bcast_of(op, in, kSeqKV, X, 0.0);
  const Bcast bound = bcast_of(op, in, left_mode ? kLeft : kShift, X, 0.0);
  y->assign(x.size(), 0.0);
  // Elements are independent: pieces of them go to the host's threads (the row and column come from the multi-index).
  vgpu::hostpar::for_range(x.size(), 20, [&](size_t pb, size_t pe) {
    int64_t at[vc::kMaxRank] = {};
    size_t rest = pb;
    for (int d = X.rank; d-- > 0;) {
      at[d] = static_cast<int64_t>(rest % static_cast<size_t>(X.dims[d]));
      rest /= static_cast<size_t>(X.dims[d]);
    }
    for (size_t i = pb; i < pe; ++i) {
      const double row = static_cast<double>(at[X.rank - 2]), col = static_cast<double>(at[X.rank - 1]);
      const bool keep = in_band(left_mode, op.cmp, row, col, bound[i], sq[i], skv[i], op.role[kSeqQ] >= 0, op.role[kSeqKV] >= 0);
      (*y)[i] = keep ? x[i] : fill[i];
      for (int d = X.rank; d-- > 0;) {
        if (++at[d] < X.dims[d]) break;
        at[d] = 0;
      }
    }
  });
}

// A value as a TF32 operand: float, the low 13 mantissa bits rounded away to
// nearest, ties away from zero (what the card's fp32 grouped matmul reads).
double tf32(double v) { return vc::tf32_round(v); }

// Rotary position embedding, forward or backward, as op_of defines it.
void run_rope(const Op& op, const std::vector<const std::vector<double>*>& in, std::vector<double>* y) {
  const vc::Layout &X = op.in[op.role[kX]].l, &F = op.in[op.role[kFreqs]].l;
  const std::vector<double> &x = *in[op.role[kX]], &freqs = *in[op.role[kFreqs]];
  const int64_t BH = X.dims[0] * X.dims[1], S = X.dims[2], D = X.dims[3], r = F.dims[3], nope = D - r, half = r / 2;
  const bool bwd = op.rope_bwd;
  y->assign(x.size(), 0.0);
  for (int64_t bh = 0; bh < BH; ++bh)
    for (int64_t s = 0; s < S; ++s) {
      const size_t row = static_cast<size_t>((bh * S + s) * D);
      for (int64_t d = 0; d < nope; ++d) (*y)[row + static_cast<size_t>(d)] = x[row + static_cast<size_t>(d)] * op.out_scale;
      for (int64_t j = 0; j < half; ++j) {
        const float a = static_cast<float>(freqs[static_cast<size_t>(s * r + j)]);
        const double c = std::cos(a) * op.out_scale, sn = std::sin(a) * op.out_scale;
        const size_t i1 = row + static_cast<size_t>(nope + j), i2 = row + static_cast<size_t>(nope + half + j);
        const double x1 = x[i1], x2 = x[i2];
        (*y)[i1] = bwd ? x1 * c + x2 * sn : x1 * c - x2 * sn;
        (*y)[i2] = bwd ? x2 * c - x1 * sn : x2 * c + x1 * sn;
      }
    }
}

// Enterprise patch 0022: whether the windowed attention path below is on. Only under `vgpu-enterprise --mode turbo` (VGPU_ENTERPRISE_MODE=turbo, the
// gate the CPU turbo kernels use); VGPU_TURBO_SWA=0 is a debugging opt-out (it exists to time the patch against the unpatched path in one build).
bool swa_enabled() {
  static const bool on = [] {
    const char* m = std::getenv("VGPU_ENTERPRISE_MODE");
    const char* o = std::getenv("VGPU_TURBO_SWA");
    return m && std::strcmp(m, "turbo") == 0 && !(o && std::strcmp(o, "0") == 0);
  }();
  return on;
}

// Enterprise patch 0026 (docs/ergo-gattn.md): whether the single-precision attention path (Runner::try_gattn) is on. Only with CPU turbo
// (`vgpu-enterprise --mode turbo`; VGPU_TURBO_CPU=0 turns it off with the rest of CPU turbo); VGPU_TURBO_GATTN=0 is a debugging opt-out, which
// scripts/ergo-swa/same_bits.sh uses to hold patch 0022 to the exact path's bits.
bool gattn_enabled() {
  static const bool on = [] {
    const char* o = std::getenv("VGPU_TURBO_GATTN");
    return vgpu::simd::turbo::cpu_turbo_enabled() && !(o && std::strcmp(o, "0") == 0);
  }();
  return on;
}
// The smallest operation the path takes, in scores (batch x query heads x query rows x keys kept). Under it the exact path (or patch 0022's windowed
// form of it) costs a few milliseconds and keeps the exact bits: an Ergo local layer's decode step (64 heads x 512 keys) stays there.
int64_t gattn_min_scores() {
  static const int64_t n = [] {
    const char* o = std::getenv("VGPU_TURBO_GATTN_MIN");
    return o && *o ? static_cast<int64_t>(std::atoll(o)) : int64_t{1} << 16;
  }();
  return n;
}

// The keys an attention operation's masks keep: keys [c0, c1) are the only ones any query row keeps, and row i keeps keys lo[i] to hi[i] (lo > hi: none).
struct SdpaWindow {
  int64_t c0 = 0, c1 = 0;
  std::vector<int64_t> lo, hi;
};

/* ---- running a graph ---- */

// Round 36 part R (patch 0153, docs/resnet-r36.md): VGPU_HOST_GPU_CONVHOT. What a finalized plan of one convolution keeps: its operation, and the call
// offered to the runtime with every field but the addresses. Made at the plan's first execute whose call could be built; the plan's descriptors are
// read-only and its own copies, so nothing in it can change. `tf32_engine`: the plan's engine is the TF32 one, whose use also depends on the device
// (vc::conv_tf32_available), so that answer is asked again at each execute and must be `tf32_device`.
struct R36Conv {
  std::vector<Op> order;
  vgpu::hostgpu::Lib2Call call;
  int64_t uid[3] = {};   // the tensors of call.t in the variant pack
  bool tf32_engine = false, tf32_device = false;
};

// Runs a scheduled graph: inputs from the variant pack (device memory, or
// host memory for a by-value scalar), intermediates on the host rounded to
// their declared types, outputs written back. An attention operation's
// score-modifier subgraph runs in a Runner of its own over the same pack.
struct Runner {
  cudnnHandle_t handle;
  const std::map<int64_t, void*>& ptrs;
  std::map<int64_t, std::vector<double>> values;
  std::set<int64_t> consumed;  // tensors some operation reads

  Runner(cudnnHandle_t h, const std::map<int64_t, void*>& p) : handle(h), ptrs(p) {}

  static constexpr const char* fn = "cudnnBackendExecute";

  void* ptr_of(int64_t uid) const {
    auto p = ptrs.find(uid);
    return p == ptrs.end() ? nullptr : p->second;
  }

  // The element offsets of a tensor that is ragged or vectorized (empty:
  // plainly strided, which read()/write() handle themselves).
  cudnnStatus_t offsets_of(const GTensor& t, std::vector<int64_t>* offs) {
    offs->clear();
    if (t.ragged) {
      const std::vector<double>* ro = nullptr;
      cudnnStatus_t s = input(*t.ragged, &ro);
      if (s != CUDNN_STATUS_SUCCESS) return s;
      *offs = element_offsets(t, ro);
    } else if (t.vdim >= 0) {
      *offs = element_offsets(t);
    }
    return CUDNN_STATUS_SUCCESS;
  }

  cudnnStatus_t input(const GTensor& t, const std::vector<double>** out) {
    auto it = values.find(t.uid);
    if (it == values.end()) {
      void* p = ptr_of(t.uid);
      std::vector<double> v;
      if (t.by_value && !p && !t.constant.empty()) {
        v.assign(t.l.count(), vc::decode(t.l.type, t.constant.data()));
      } else if (!p) {
        return refuse(fn, "no data pointer for tensor " + std::to_string(t.uid));
      } else if (t.by_value) {
        v.assign(t.l.count(), vc::decode(t.l.type, static_cast<const uint8_t*>(p)));
      } else {
        std::vector<int64_t> offs;
        cudnnStatus_t s = offsets_of(t, &offs);
        if (s != CUDNN_STATUS_SUCCESS) return s;
        if (offs.empty() ? !vc::read(t.l, p, &v) : !gather(t.l.type, p, offs, &v)) return CUDNN_STATUS_EXECUTION_FAILED;
      }
      it = values.emplace(t.uid, std::move(v)).first;
    }
    *out = &it->second;
    return CUDNN_STATUS_SUCCESS;
  }

  // An operation's result: kept on the host if virtual, else written out
  // (and read back, rounded to its type, if a later operation reads it).
  cudnnStatus_t store(const GTensor& o, std::vector<double> r, double alpha, double beta) {
    if (o.is_virtual) {
      // v = round_to(type, alpha * v): the type chosen once for the usual floating types, the rest element by element; the
      // elements spread over the host's threads.
      double* d = r.data();
      const cudnnDataType_t ty = o.l.type;
      vgpu::hostpar::for_range(r.size(), 6, [&](size_t b, size_t e) {
        switch (ty) {
          case CUDNN_DATA_FLOAT: for (size_t i = b; i < e; ++i) d[i] = static_cast<double>(static_cast<float>(alpha * d[i])); break;
          case CUDNN_DATA_DOUBLE: for (size_t i = b; i < e; ++i) d[i] = alpha * d[i]; break;
          default: for (size_t i = b; i < e; ++i) d[i] = vc::round_to(ty, alpha * d[i]); break;
        }
      });
      values[o.uid] = std::move(r);
      return CUDNN_STATUS_SUCCESS;
    }
    void* p = ptr_of(o.uid);
    if (!p) return refuse(fn, "no data pointer for tensor " + std::to_string(o.uid));
    std::vector<int64_t> offs;
    cudnnStatus_t s = offsets_of(o, &offs);
    if (s != CUDNN_STATUS_SUCCESS) return s;
    if (offs.empty()) {
      if (!vc::blend_write(o.l, p, r, alpha, beta)) return CUDNN_STATUS_EXECUTION_FAILED;
    } else {
      std::vector<double> prior;
      if (beta != 0.0 && !gather(o.l.type, p, offs, &prior)) return CUDNN_STATUS_EXECUTION_FAILED;
      for (size_t i = 0; i < r.size(); ++i) r[i] = beta != 0.0 ? alpha * r[i] + beta * prior[i] : alpha * r[i];
      if (!scatter(o.l.type, p, offs, r)) return CUDNN_STATUS_EXECUTION_FAILED;
    }
    if (!consumed.count(o.uid)) return CUDNN_STATUS_SUCCESS;
    std::vector<double> back;
    if (offs.empty() ? !vc::read(o.l, p, &back) : !gather(o.l.type, p, offs, &back)) return CUDNN_STATUS_EXECUTION_FAILED;
    values[o.uid] = std::move(back);
    return CUDNN_STATUS_SUCCESS;
  }

  cudnnStatus_t run(const std::vector<Op>& order) {
    for (const Op& op : order) {
      for (const GTensor& t : op.in) consumed.insert(t.uid);
      if (op.sub)
        for (const Op& so : *op.sub)
          for (const GTensor& t : so.in) consumed.insert(t.uid);
    }
    for (const Op& op : order) {
      cudnnStatus_t s = run_op(op);
      if (s != CUDNN_STATUS_SUCCESS) return s;
    }
    return CUDNN_STATUS_SUCCESS;
  }

  // Applies an attention operation's score modifiers to s ([B, H, Sq, Skv]).
  cudnnStatus_t modify_scores(const Op& op, std::vector<double>* s) {
    if (!op.sub) return CUDNN_STATUS_SUCCESS;
    Runner sub(handle, ptrs);
    sub.values[op.sub_in] = *s;
    cudnnStatus_t st = sub.run(*op.sub);
    if (st != CUDNN_STATUS_SUCCESS) return st;
    auto it = sub.values.find(op.sub_out);
    if (it == sub.values.end() || it->second.size() != s->size())
      return refuse(fn, "the attention score subgraph did not produce its output tensor");
    *s = std::move(it->second);
    return CUDNN_STATUS_SUCCESS;
  }

  // Turbo (enterprise patch 0022, docs/ergo-swa.md): the keys that an attention operation's score subgraph keeps, when that subgraph is nothing but
  // diagonal band masks that fill with minus infinity (cuDNN's causal and sliding-window masks, the way cudnn-frontend emits them: a right bound, and a
  // left bound for a window) and every number they read is one by-value scalar. Then a key outside every row's band is not read, multiplied or summed:
  // it would only be masked to minus infinity, which the softmax turns into a probability of exactly 0, and a zero term adds no bit to either sum
  // (docs/turbo-cpu.md, "same bits"). Anything else (a bias, padding, a sink, dropout, paged or ragged keys, a mask that is not -inf) returns false
  // and the operation runs as before. Each row's range is computed in closed form and checked against the mask's own predicate at its edges.
  // (Patch 0026: with `rows_ok`, the row ranges are also computed when the windowed path is off or the band is the whole context; *rows_ok says that
  // w->lo, w->hi, w->c0 and w->c1 are the masks' own. The return value is still whether patch 0022's windowed path applies.)
  bool plan_sdpa_window(const Op& op, SdpaWindow* w, bool* rows_ok = nullptr) {
    if (!(swa_enabled() || rows_ok) || op.kind != Kind::SdpaFwd || !op.sub || op.sub->empty() || op.dropout != 0.0) return false;
    for (int r : {kSeqQ, kSeqKV, kCuQ, kCuKV, kPageK, kPageV, kSink, kDescQ, kDescK, kDescV, kDescS, kScaleS, kScaleO})
      if (op.role[r] >= 0) return false;
    if (op.role[kQ] < 0 || op.role[kK] < 0 || op.role[kV] < 0) return false;
    const GTensor &tq = op.in[op.role[kQ]], &tk = op.in[op.role[kK]], &tv = op.in[op.role[kV]];
    for (const GTensor* t : {&tk, &tv})
      if (t->ragged || t->vdim >= 0 || t->by_value || t->l.rank != 4 || t->l.strides[0] < 0 || t->l.strides[1] < 0 || t->l.strides[2] < 0 || !ptr_of(t->uid)) return false;
    const int64_t Sq = tq.l.dims[2], Skv = tk.l.dims[2];
    if (tq.l.rank != 4 || tv.l.dims[2] != Skv || Sq < 1 || Skv < 2) return false;
    struct Band {
      bool left_mode, have_sq, have_skv;
      cudnnPointwiseMode_t cmp;
      double bound, sq, skv;
    };
    std::vector<Band> bands;
    auto scalar_of = [&](const Op& so, int role, double* out) {
      if (so.role[role] < 0) return true;
      const GTensor& t = so.in[so.role[role]];
      const std::vector<double>* v = nullptr;
      if (t.l.count() != 1 || input(t, &v) != CUDNN_STATUS_SUCCESS || !v || v->size() != 1) return false;
      *out = (*v)[0];
      return true;
    };
    int64_t chain = op.sub_in;
    for (const Op& so : *op.sub) {
      if (so.kind != Kind::BandMask || so.role[kX] < 0 || so.in[so.role[kX]].uid != chain) return false;
      const vc::Layout& X = so.in[so.role[kX]].l;
      const cudnnDataType_t tx = X.type, ty = so.out.l.type;
      if (X.rank != 4 || X.dims[2] != Sq || X.dims[3] != Skv || (tx != CUDNN_DATA_FLOAT && tx != CUDNN_DATA_DOUBLE) ||
          (ty != CUDNN_DATA_FLOAT && ty != CUDNN_DATA_DOUBLE) || so.alpha != 1.0)
        return false;
      switch (so.cmp) {
        case CUDNN_POINTWISE_CMP_GE: case CUDNN_POINTWISE_CMP_GT: case CUDNN_POINTWISE_CMP_LE: case CUDNN_POINTWISE_CMP_LT: break;
        default: return false;
      }
      Band b{so.role[kLeft] >= 0, so.role[kSeqQ] >= 0, so.role[kSeqKV] >= 0, so.cmp, 0.0, 0.0, 0.0};
      double fill = 0.0;
      if (so.role[kFill] < 0 || !scalar_of(so, kFill, &fill) || fill != -INFINITY) return false;
      if (!scalar_of(so, b.left_mode ? kLeft : kShift, &b.bound) || !scalar_of(so, kSeqQ, &b.sq) || !scalar_of(so, kSeqKV, &b.skv)) return false;
      bands.push_back(b);
      chain = so.out.uid;
    }
    if (chain != op.sub_out) return false;
    w->lo.assign(static_cast<size_t>(Sq), 0);
    w->hi.assign(static_cast<size_t>(Sq), Skv - 1);
    const double big = 1e15;
    for (int64_t i = 0; i < Sq; ++i) {
      int64_t lo = 0, hi = Skv - 1;
      for (const Band& b : bands) {
        const double row = static_cast<double>(i);
        // the threshold t that col is compared with: right mode  col ? a  with a = row + bound + skv - sq; left mode  col + c ? row  i.e.  col ? row - c.
        const double a = b.left_mode ? row - (b.bound - (b.have_skv ? b.skv : 0.0) + (b.have_sq ? b.sq : 0.0))
                                     : row + b.bound + (b.have_skv ? b.skv : 0.0) - (b.have_sq ? b.sq : 0.0);
        if (!(std::fabs(a) < big)) return false;
        // upper: col <= a or col < a. lower: col >= a or col > a. Which one depends on the mode and the comparison (in_band's own forms).
        int64_t blo = 0, bhi = Skv - 1;
        const bool upper = b.left_mode ? (b.cmp == CUDNN_POINTWISE_CMP_LE || b.cmp == CUDNN_POINTWISE_CMP_LT)
                                       : (b.cmp == CUDNN_POINTWISE_CMP_GE || b.cmp == CUDNN_POINTWISE_CMP_GT);
        const bool strict = b.cmp == CUDNN_POINTWISE_CMP_GT || b.cmp == CUDNN_POINTWISE_CMP_LT;
        if (upper) bhi = static_cast<int64_t>(strict ? std::ceil(a) - 1.0 : std::floor(a));
        else blo = static_cast<int64_t>(strict ? std::floor(a) + 1.0 : std::ceil(a));
        lo = std::max(lo, blo), hi = std::min(hi, bhi);
      }
      // the closed form against the mask's own predicate, at both edges of the range (and one key outside each)
      auto kept = [&](int64_t col) {
        for (const Band& b : bands)
          if (!in_band(b.left_mode, b.cmp, static_cast<double>(i), static_cast<double>(col), b.bound, b.sq, b.skv, b.have_sq, b.have_skv)) return false;
        return true;
      };
      if (lo <= hi) {
        if (!kept(lo) || !kept(hi) || (lo > 0 && kept(lo - 1)) || (hi + 1 < Skv && kept(hi + 1))) return false;
      } else {
        lo = 1, hi = 0;  // nothing kept in this row (any key checked below)
        if (kept(0) || kept(Skv - 1) || kept(Skv / 2)) return false;
      }
      w->lo[static_cast<size_t>(i)] = lo, w->hi[static_cast<size_t>(i)] = hi;
    }
    w->c0 = Skv, w->c1 = 0;
    for (int64_t i = 0; i < Sq; ++i)
      if (w->lo[static_cast<size_t>(i)] <= w->hi[static_cast<size_t>(i)]) {
        w->c0 = std::min(w->c0, w->lo[static_cast<size_t>(i)]);
        w->c1 = std::max(w->c1, w->hi[static_cast<size_t>(i)] + 1);
      }
    if (rows_ok) *rows_ok = true;
    return swa_enabled() && w->c1 > w->c0 && w->c1 - w->c0 < Skv;
  }

  // Turbo (enterprise patch 0026, docs/ergo-gattn.md): a forward attention operation over half or bfloat16 Q, K and V, large enough to matter, runs
  // in vgpu::turbo_sdpa (single-precision 16-lane products over blocks of 256 keys, K and V streamed off the device and never held as doubles, the
  // host's threads). Taken when the operation is plain attention (no padding or sequence lengths, pages, sink, dropout, FP8, ragged or strided K/V)
  // and its score subgraph is absent or nothing but minus-infinity band masks (plan_sdpa_window's row ranges: causal, sliding window). Returns
  // false with nothing written when it does not apply, a copy fails or an operand is not finite: run_op then goes on as before. Results can
  // differ from the exact path in the last bit of an output element; they do not depend on the thread count or the instruction set.
  bool try_gattn(const Op& op, cudnnStatus_t* status) {
    namespace ts = vgpu::turbo_sdpa;
    if (op.kind != Kind::SdpaFwd || !gattn_enabled() || op.dropout != 0.0) return false;
    for (int r : {kSeqQ, kSeqKV, kCuQ, kCuKV, kPageK, kPageV, kSink, kDescQ, kDescK, kDescV, kDescS, kScaleS, kScaleO})
      if (op.role[r] >= 0) return false;
    if (op.role[kRngDump] > 0 || op.role[kAmaxS] > 0 || op.role[kAmaxO] > 0) return false;
    if (op.role[kQ] < 0 || op.role[kK] < 0 || op.role[kV] < 0) return false;
    const GTensor &tq = op.in[op.role[kQ]], &tk = op.in[op.role[kK]], &tv = op.in[op.role[kV]];
    const cudnnDataType_t io = tq.l.type;
    if ((io != CUDNN_DATA_HALF && io != CUDNN_DATA_BFLOAT16) || tk.l.type != io || tv.l.type != io || tq.l.rank != 4) return false;
    for (const GTensor* t : {&tk, &tv})
      if (t->ragged || t->vdim >= 0 || t->by_value || t->l.rank != 4 || t->l.strides[0] < 0 || t->l.strides[1] < 0 || t->l.strides[2] != t->l.dims[3] ||
          t->l.strides[3] != 1 || !ptr_of(t->uid))
        return false;
    ts::Shape s;
    s.fmt = io == CUDNN_DATA_HALF ? ts::Fmt::F16 : ts::Fmt::Bf16;
    s.B = tq.l.dims[0], s.Hq = tq.l.dims[1], s.Sq = tq.l.dims[2], s.D = tq.l.dims[3];
    s.Hk = tk.l.dims[1], s.Hv = tv.l.dims[1], s.Skv = tk.l.dims[2], s.Dv = tv.l.dims[3];
    if (s.B < 1 || s.Hq < 1 || s.Sq < 1 || s.D < 1 || s.Dv < 1 || s.Hk < 1 || s.Hv < 1 || s.Skv < 1 || tk.l.dims[0] != s.B || tv.l.dims[0] != s.B ||
        tk.l.dims[3] != s.D || tv.l.dims[2] != s.Skv || s.Hq % s.Hk || s.Hq % s.Hv ||
        op.out.l.count() != static_cast<size_t>(s.B * s.Hq * s.Sq * s.Dv))
      return false;
    SdpaWindow w;
    s.c0 = 0, s.c1 = s.Skv;
    if (op.sub && !op.sub->empty()) {
      bool rows_ok = false;
      plan_sdpa_window(op, &w, &rows_ok);
      if (!rows_ok || w.c1 <= w.c0) return false;
      s.c0 = w.c0, s.c1 = w.c1, s.lo = w.lo.data(), s.hi = w.hi.data();
    }
    // (patch 0034: an operation under the threshold is still asked of the host GPU when turbo has one; without it, or when the card declines, it is the exact path's)
    static const bool card_mode = [] {
      const char* v = std::getenv("VGPU_HOST_GPU");
      return v && std::strcmp(v, "turbo") == 0;
    }();
    const bool below_min = s.B * s.Hq * s.Sq * (s.c1 - s.c0) < gattn_min_scores();
    if (below_min && !card_mode) return false;
    if (card_mode && r29_ergo2_sdpa(op, s, tq, tk, tv)) {   // (round 29 part D, patch 0094: on the card in place, nothing read or stored here)
      *status = CUDNN_STATUS_SUCCESS;
      return true;
    }
    if (!ts::pick(s.fmt, vgpu::simd::turbo::detect())) return false;
    const std::vector<double>* qv = nullptr;
    if (input(tq, &qv) != CUDNN_STATUS_SUCCESS || !qv || qv->size() != static_cast<size_t>(s.B * s.Hq * s.Sq * s.D)) return false;
    if (op.role[kScale] >= 0) {
      const std::vector<double>* sv = nullptr;
      if (input(op.in[op.role[kScale]], &sv) != CUDNN_STATUS_SUCCESS || !sv || sv->empty()) return false;
      s.scale = (*sv)[0];
    }
    const std::vector<float> qf(qv->begin(), qv->end());   // exact: the values are the I/O type's
    s.width = vgpu::hostpar::thread_cap();
    auto copier = [&](const GTensor& t) {
      const uint8_t* base = static_cast<const uint8_t*>(ptr_of(t.uid));
      const vc::Layout& l = t.l;
      return [base, &l](uint16_t* dst, int64_t b, int64_t h, int64_t key0, int64_t n) {
        const uint8_t* from = base + static_cast<size_t>(b * l.strides[0] + h * l.strides[1] + key0 * l.strides[2]) * 2;
        return cudaMemcpy(dst, from, static_cast<size_t>(n * l.dims[3]) * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
      };
    };
    auto par = [](int64_t items, uint64_t work, const std::function<void(int64_t)>& f) {
      vgpu::hostpar::parallel_for(vgpu::hostpar::plan(work, items), items, f);
    };
    ts::Result res;
    // Turbo with a host GPU (patch 0034, docs/ergo-cardops.md): the operation runs on the card, on the key/value cache the card keeps, when the runtime finds
    // that it pays; 0 means nothing was touched and the host path below computes it. (Not when the row statistics are asked for: the card returns none.)
    bool on_card = false;
    int offered_dev = -1;   // (round 18: offered and declined; patch 0026's path is timed for the card rule below)
    if (op.role[kStats] <= 0 && op.role[kMax] <= 0 && op.role[kSumExp] <= 0) {
      vgpu::hostgpu::CardOp c;
      c.kind = vgpu::hostgpu::CardOp::kSdpa;
      c.bf16 = io == CUDNN_DATA_BFLOAT16;
      c.B = s.B, c.Hq = s.Hq, c.Sq = s.Sq, c.D = s.D, c.Hk = s.Hk, c.Hv = s.Hv, c.Skv = s.Skv, c.Dv = s.Dv, c.c0 = s.c0, c.c1 = s.c1;
      c.lo = s.lo, c.hi = s.hi, c.scale = s.scale, c.q = qf.data(), c.host_exact = below_min;
      c.k = reinterpret_cast<uintptr_t>(ptr_of(tk.uid)), c.v = reinterpret_cast<uintptr_t>(ptr_of(tv.uid));
      for (int d = 0; d < 3; ++d) c.ks[d] = tk.l.strides[d], c.vs[d] = tv.l.strides[d];
      std::vector<float> of(static_cast<size_t>(s.B * s.Hq * s.Sq * s.Dv));
      c.out = of.data();
      int dev = 0;
      cudaGetDevice(&dev);
      if (vgpu_turbo_card_op_v1(dev, &c) == 1) {
        res.out.assign(of.begin(), of.end());
        res.target = "the host GPU";
        on_card = true;
      } else {
        offered_dev = dev;
      }
    }
    const auto host_t0 = std::chrono::steady_clock::now();
    if (!on_card && (below_min || !gattn_host(s, qf, tk, tv, par, &res, copier))) return false;   // patch 0052: in place
    if (!on_card && offered_dev >= 0)
      vgpu_turbo_note_host_v1(offered_dev, 3, static_cast<long long>(s.Sq), static_cast<double>(s.B * s.Hq * s.Sq) * static_cast<double>(s.c1 - s.c0) * static_cast<double>(s.D + s.Dv),
                              std::chrono::duration<double>(std::chrono::steady_clock::now() - host_t0).count());
    if (std::getenv("VGPU_TURBO_GATTN_TRACE"))   // for tests (scripts/ergo-swa/gattn_check.sh): the path says that it ran
      std::fprintf(stderr, "[gattn] attention on %s: %lld query rows, keys %lld to %lld of %lld\n", res.target, static_cast<long long>(s.B * s.Hq * s.Sq),
                   static_cast<long long>(s.c0), static_cast<long long>(s.c1), static_cast<long long>(s.Skv));
    // The outputs, as run_op stores them: every output after the first, then the first.
    std::vector<std::vector<double>> outs(1 + op.more.size());
    if (op.role[kStats] > 0) outs[static_cast<size_t>(op.role[kStats])] = std::move(res.stats);
    if (op.role[kMax] > 0) outs[static_cast<size_t>(op.role[kMax])] = std::move(res.max);
    if (op.role[kSumExp] > 0) outs[static_cast<size_t>(op.role[kSumExp])] = std::move(res.sum);
    *status = CUDNN_STATUS_SUCCESS;
    for (size_t k = 0; k < op.more.size(); ++k) {
      if (outs[k + 1].empty()) continue;
      *status = store(op.more[k], std::move(outs[k + 1]), 1.0, 0.0);
      if (*status != CUDNN_STATUS_SUCCESS) return true;
    }
    *status = store(op.out, std::move(res.out), 1.0, 0.0);
    return true;
  }

#include "cudnn_sdpa_exact.inc"   // turbo, patch 0037: Runner::try_sdpa_exact
#include "cudnn_gattn_view.inc"   // turbo, patch 0052: Runner::gattn_host
#include "cudnn_r28_libs2.inc"    // turbo with a host GPU, patch 0073: r28_conv
#include "cudnn_r29_ergo2.inc"    // turbo with a host GPU, patch 0094: r29_ergo2_sdpa

  // The keys [c0, c1) of K or V as doubles, [batch, head, key, dim] in logical order: one (batch, head) at a time, from the first kept key's address, so that
  // only the band is copied off the device (read() copies the span of the layout it is given, which for a whole tensor reaches across every head).
  cudnnStatus_t read_key_window(const GTensor& t, const SdpaWindow& w, std::vector<double>* out) {
    const vc::Layout& l = t.l;
    vc::Layout piece = l;
    piece.dims[0] = 1, piece.dims[1] = 1, piece.dims[2] = w.c1 - w.c0;
    const size_t eb = vc::type_bytes(l.type), per = piece.count();
    out->assign(static_cast<size_t>(l.dims[0] * l.dims[1]) * per, 0.0);
    std::vector<double> one;
    for (int64_t b = 0; b < l.dims[0]; ++b)
      for (int64_t h = 0; h < l.dims[1]; ++h) {
        const uint8_t* base = static_cast<const uint8_t*>(ptr_of(t.uid)) + static_cast<size_t>(b * l.strides[0] + h * l.strides[1] + w.c0 * l.strides[2]) * eb;
        if (!vc::read(piece, base, &one) || one.size() != per) return CUDNN_STATUS_EXECUTION_FAILED;
        std::copy(one.begin(), one.end(), out->begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(b * l.dims[1] + h) * per));
      }
    return CUDNN_STATUS_SUCCESS;
  }

  cudnnStatus_t run_sdpa(const Op& op, const std::vector<const std::vector<double>*>& in, std::vector<std::vector<double>>* outs,
                         const SdpaWindow* win = nullptr);
  cudnnStatus_t run_moe(const Op& op, const std::vector<const std::vector<double>*>& in, std::vector<double>* y);
  cudnnStatus_t run_op(const Op& op);
};

// Attention's dropout mask for the [B, H, Sq, Skv] probabilities: 1 where an element is kept (chance 1 - p), else 0.
//
// This is the layout of cuDNN's fused attention kernels' dropout, measured on an RTX 3060 (cuDNN 9, the graph API's SDPA
// node, rng_dump read back; black-box -- the values were read off the card by bisecting the probability, never from
// its code). Each element draws a 16-bit number r from a Philox4x32-7 call (seven rounds, key = {seed low, seed high}),
// and is kept when r <= floor((1 - p) * 65536), in float. A call covers eight elements, two 32-bit words each holding
// two halves (low half first), and the call an element belongs to is picked by its position (i, j) in its (b, h) plane:
//
//   counter = {c0, c1, c2, c3} = the 128-bit number  (tile << 64) + (offset + ri) / 4 + 8 * (b * H + h) + (j % 8)
//     tile = i / 16 + ceil(Sq / 16) * (j / 16)          the 16x16 tile, numbered down the rows first
//     ri   = (i % 8) / 2                                 offset advances by one for every second row of eight
//   the half taken, 0..7 = word * 2 + (low ? 0 : 1):    (i % 2) + 2 * ((j / 8) % 2) + 4 * ((i / 8) % 2)
//
// (so rows i, i + 2, i + 4, i + 6 of a group of eight draw from counters that differ only through ri, which is why
// they agree until the offset reaches into the next counter). The offset is the graph's offset tensor read as a signed
// 64-bit number; for a negative offset the card's value of every eighth column was not matched (a negative offset is
// not a meaningful input, and the others are right), and the layout was checked on batches and heads up to 4 x 8,
// sequence lengths 1 to 1000 (not multiples of 16 included), head sizes 32 to 256, half and bfloat16, seeds and
// offsets up to 2^62 -- all bit for bit. Where the card's kernel does not write the dump (a single query row over
// 257 to 512 keys writes only the first 32 columns of every 128) nothing was observable, and the same formula is used.
void sdpa_dropout_mask(uint64_t seed, int64_t offset, int64_t B, int64_t H, int64_t Sq, int64_t Skv, double p, std::vector<double>* mask) {
  typedef unsigned __int128 u128;
  mask->assign(static_cast<size_t>(B * H * Sq * Skv), 0.0);
  const float threshold = std::floor((1.0f - static_cast<float>(p)) * 65536.0f);
  const int64_t rows = (Sq + 15) / 16, cols = (Skv + 15) / 16;
  const uint32_t k0 = static_cast<uint32_t>(seed), k1 = static_cast<uint32_t>(seed >> 32);
  for (int64_t bh = 0; bh < B * H; ++bh)
    for (int64_t ri = 0; ri < 4; ++ri) {
      const u128 base = static_cast<u128>(static_cast<__int128>((offset + ri) >> 2) + 8 * bh);
      for (int64_t ib = 0; ib < rows; ++ib)
        for (int64_t jb = 0; jb < cols; ++jb) {
          const u128 tile = static_cast<u128>(ib + rows * jb) << 64;
          for (int64_t c = 0; c < 8; ++c) {
            const u128 n = tile + base + static_cast<u128>(c);
            uint32_t v[4] = {static_cast<uint32_t>(n), static_cast<uint32_t>(n >> 32), static_cast<uint32_t>(n >> 64),
                             static_cast<uint32_t>(n >> 96)};
            uint32_t k[2] = {k0, k1};
            for (int r = 0; r < 7; ++r) {
              const uint64_t p0 = 0xD2511F53ull * v[0], p1 = 0xCD9E8D57ull * v[2];
              const uint32_t n0 = static_cast<uint32_t>(p1 >> 32) ^ v[1] ^ k[0], n2 = static_cast<uint32_t>(p0 >> 32) ^ v[3] ^ k[1];
              v[0] = n0, v[1] = static_cast<uint32_t>(p1), v[2] = n2, v[3] = static_cast<uint32_t>(p0);
              k[0] += 0x9E3779B9u, k[1] += 0xBB67AE85u;
            }
            // The elements of this call: rows 2 * ri + {0, 1} (+ 8 for the second half) of the tile, columns c and c + 8.
            for (int64_t hi = 0; hi < 2; ++hi)
              for (int64_t hj = 0; hj < 2; ++hj)
                for (int64_t par = 0; par < 2; ++par) {
                  const int64_t i = ib * 16 + hi * 8 + 2 * ri + par, j = jb * 16 + hj * 8 + c;
                  if (i >= Sq || j >= Skv) continue;
                  const int k_half = static_cast<int>(par + 2 * hj + 4 * hi);
                  const uint32_t w = v[k_half / 2];
                  const uint32_t r16 = (k_half % 2) ? (w >> 16) : (w & 0xffffu);
                  (*mask)[static_cast<size_t>(((bh * Sq) + i) * Skv + j)] = static_cast<float>(r16) <= threshold ? 1.0 : 0.0;
                }
          }
        }
    }
}

// Scaled dot-product attention, forward and backward, as cuDNN's fused
// operations define it:
//   S = scale * Q K^T (then the score subgraph: bias, masks, ...), padded
//   rows and columns (sequence lengths) masked; P = softmax(S) with its
//   log-sum-exp kept as the statistics; dropout keeps each P element with
//   probability 1 - p and scales it by 1 / (1 - p); O = P V, P taken in the
//   I/O type as the hardware's second matmul takes it.
// Backward, from O, dO and the statistics: P = exp(S - stats),
//   dV = P^T dO, dP = dO V^T, dS = P (dP - rowsum(dO O)),
//   dQ = scale dS K, dK = scale dS^T Q,
// grouped K/V heads summing their query heads' gradients.
cudnnStatus_t Runner::run_sdpa(const Op& op, const std::vector<const std::vector<double>*>& in,
                               std::vector<std::vector<double>>* outs, const SdpaWindow* win) {
  const bool fwd = op.kind == Kind::SdpaFwd;
  const vc::Layout &QL = op.in[op.role[kQ]].l, &KL = op.in[op.role[kK]].l, &VL = op.in[op.role[kV]].l;
  const int64_t B = QL.dims[0], Hq = QL.dims[1], Sq = QL.dims[2], D = QL.dims[3], Dv = VL.dims[3];
  const int64_t Hk = KL.dims[1], Hv = VL.dims[1];
  const std::vector<double>& Q = *in[op.role[kQ]];
  std::vector<double> K = *in[op.role[kK]], V = *in[op.role[kV]];
  int64_t Skv = KL.dims[2];
  // Turbo (plan_sdpa_window): K and V hold only the keys [win->c0, win->c1); the masks are applied from the plan below, not run.
  if (win) Skv = win->c1 - win->c0;
  // Each batch's sequence lengths: given directly, or as the differences of
  // cumulative ones (cu[b + 1] - cu[b]; measured on an RTX 3060: the same
  // result as the lengths themselves, padded or ragged); the full extent
  // when the side gives none.
  auto lengths = [&](int seq_role, int cu_role, int64_t full) {
    std::vector<double> l(static_cast<size_t>(B), static_cast<double>(full));
    for (int64_t b = 0; b < B; ++b) {
      const size_t i = static_cast<size_t>(b);
      if (cu_role >= 0) l[i] = (*in[cu_role])[i + 1] - (*in[cu_role])[i];
      else if (seq_role >= 0) l[i] = (*in[seq_role])[i];
    }
    return l;
  };
  const bool has_len_kv = op.role[kSeqKV] >= 0 || op.role[kCuKV] >= 0;
  if (op.role[kPageK] >= 0) {
    // Paged K and V: gather each batch's sequence from its pages.
    const vc::Layout &TK = op.in[op.role[kPageK]].l, &TV = op.in[op.role[kPageV]].l;
    Skv = TK.dims[2] * KL.dims[2];
    const int64_t SkvV = TV.dims[2] * VL.dims[2];
    if (SkvV < Skv) return refuse(fn, "scaled dot-product attention: V's pages cover fewer positions than K's");
    std::vector<double> k2, v2;
    const std::vector<double> kvlen = lengths(op.role[kSeqKV], op.role[kCuKV], Skv);
    page_gather(KL, K, *in[op.role[kPageK]], TK.dims[2], B, Skv, &kvlen, &k2);
    page_gather(VL, V, *in[op.role[kPageV]], TV.dims[2], B, Skv, &kvlen, &v2);
    K.swap(k2), V.swap(v2);
  }
  // FP8 attention (documentation-derived): S = (Q K^T) descale_Q descale_K scale; the softmax's P is quantized to
  // E4M3 after times scale_S; O = (P8 V) descale_S descale_V, its amax is taken, and scaled by scale_O into an FP8 O.
  const bool fp8 = fwd && op.role[kDescQ] >= 0;
  auto factor = [&](int r) { return r >= 0 ? (*in[r])[0] : 1.0; };
  const double d_q = fp8 ? factor(op.role[kDescQ]) : 1.0, d_k = fp8 ? factor(op.role[kDescK]) : 1.0,
               d_v = fp8 ? factor(op.role[kDescV]) : 1.0, d_s = fp8 ? factor(op.role[kDescS]) : 1.0,
               s_s = fp8 ? factor(op.role[kScaleS]) : 1.0, s_o = fp8 ? factor(op.role[kScaleO]) : 1.0;
  const double attn_scale = op.role[kScale] >= 0 ? (*in[op.role[kScale]])[0] : 1.0;
  const double scale = attn_scale * d_q * d_k;
  // A profile that names the wgmma e4m3 sum (numerics.tensor_sum_wgmma_fp8: the H100's) runs FP8 attention as the card does (17,408 of 17,408 recorded
  // bytes, tools/tcpapers/fp8_attention_fit.py --check): S = Q K^T and O = P8 V are both that tensor-core sum (chunks of 32 products, terms aligned to
  // the largest exponent, 13 fraction bits kept, cut toward zero), and P is NOT normalised before it is quantised: P8 = E4M3(exp(S - rowmax) scale_S),
  // O = (P8 V) descale_S descale_V / rowsum(exp(S - rowmax)) scale_O. Any other profile keeps the exact products and the normalised P.
  vgpu::Fp8SumRule tc_rule{};
  const bool tc = fp8 && op.dropout <= 0.0 && op.in[op.role[kQ]].l.type == CUDNN_DATA_FP8_E4M3 && op.in[op.role[kK]].l.type == CUDNN_DATA_FP8_E4M3 &&
                  op.in[op.role[kV]].l.type == CUDNN_DATA_FP8_E4M3 && wgmma_fp8_rule(&tc_rule);
  constexpr int kE4M3Emin = vgpu::exec::tc86::kEminE4M3;
  const bool padded = (op.role[kSeqQ] >= 0 || op.role[kCuQ] >= 0) && has_len_kv;
  const std::vector<double> len_q = lengths(op.role[kSeqQ], op.role[kCuQ], Sq), len_kv = lengths(op.role[kSeqKV], op.role[kCuKV], Skv);
  auto len = [&](int r, int64_t b, int64_t full) {
    const std::vector<double>& l = r == kSeqQ ? len_q : len_kv;
    return std::min<int64_t>(full, static_cast<int64_t>(l[static_cast<size_t>(b)]));
  };
  const cudnnDataType_t io = op.in[op.role[kQ]].l.type;
  const size_t nS = static_cast<size_t>(B * Hq * Sq * Skv);
  // S, scaled, in float as the hardware accumulates it, then modified.
  std::vector<double> S(nS, 0.0);
  for (int64_t b = 0; b < B; ++b)
    for (int64_t h = 0; h < Hq; ++h) {
      const int64_t hk = h / (Hq / Hk);
      // S(i, j) is the chain  acc = acc + Q(i, d) * K(j, d)  over d, the host product's chain: Q and K are [rows, D] row-major,
      // so both are transposed views of the column-major matrices with leading dimension D.
      const double* q = Q.data() + static_cast<size_t>((b * Hq + h) * Sq) * D;
      const double* k = K.data() + static_cast<size_t>((b * Hk + hk) * Skv) * D;
      double* s = S.data() + static_cast<size_t>((b * Hq + h) * Sq) * Skv;
      if (tc) {
        for (int64_t i = 0; i < Sq; ++i)
          for (int64_t j = 0; j < Skv; ++j)
            s[i * Skv + j] = ((vgpu::exec::tc86::fp8_dot(tc_rule, false, kE4M3Emin, kE4M3Emin, q + i * D, 1, k + j * D, 1, static_cast<unsigned>(D), 0.0) *
                               attn_scale) * d_q) * d_k;
      } else if (Sq > 0 && Skv > 0)
        vgpu::hostgemm::gemm<double, double>(true, false, Sq, Skv, D, q, D, k, D,
                                             [=](int64_t i, int64_t j, double acc) { s[i * Skv + j] = static_cast<float>(acc * scale); });
    }
  cudnnStatus_t st = CUDNN_STATUS_SUCCESS;
  if (win) {
    // What the band masks leave of the scores: a key outside its row's range is minus infinity, the rest unchanged.
    for (int64_t bh = 0; bh < B * Hq; ++bh)
      for (int64_t i = 0; i < Sq; ++i) {
        const int64_t lo = win->lo[static_cast<size_t>(i)] - win->c0, hi = win->hi[static_cast<size_t>(i)] - win->c0;
        double* s = S.data() + static_cast<size_t>(bh * Sq + i) * static_cast<size_t>(Skv);
        for (int64_t j = 0; j < Skv; ++j)
          if (j < lo || j > hi) s[j] = -INFINITY;
      }
  } else {
    st = modify_scores(op, &S);
  }
  if (st != CUDNN_STATUS_SUCCESS) return st;
  std::vector<bool> row_live(static_cast<size_t>(B * Hq * Sq), true);
  if (padded)
    for (int64_t b = 0; b < B; ++b) {
      const int64_t lq = len(kSeqQ, b, Sq), lk = len(kSeqKV, b, Skv);
      for (int64_t h = 0; h < Hq; ++h)
        for (int64_t i = 0; i < Sq; ++i) {
          row_live[static_cast<size_t>((b * Hq + h) * Sq + i)] = i < lq;
          for (int64_t j = 0; j < Skv; ++j)
            if (i >= lq || j >= lk) S[static_cast<size_t>(((b * Hq + h) * Sq + i) * Skv + j)] = -INFINITY;
        }
    }
  outs->assign(1 + op.more.size(), {});
  if (fwd) {
    std::vector<double> sink;
    if (op.role[kSink] >= 0) {
      vc::Layout rows;
      rows.rank = 4, rows.dims[0] = B, rows.dims[1] = Hq, rows.dims[2] = Sq, rows.dims[3] = 1;
      const std::vector<size_t> si = broadcast_index(op.in[op.role[kSink]].l, rows);
      sink.resize(si.size());
      for (size_t i = 0; i < si.size(); ++i) sink[i] = (*in[op.role[kSink]])[si[i]];
    }
    SoftmaxRows sm = softmax_rows(S, Skv, sink.empty() ? nullptr : &sink);
    std::vector<double> P = std::move(sm.y);
    std::vector<double> mask;
    if (op.dropout > 0.0) {
      const uint64_t seed = static_cast<uint64_t>(static_cast<int64_t>((*in[op.role[kSeed]])[0]));
      const int64_t offset = static_cast<int64_t>((*in[op.role[kOffset]])[0]);
      sdpa_dropout_mask(seed, offset, B, Hq, Sq, Skv, op.dropout, &mask);
      for (size_t e = 0; e < nS; ++e) P[e] *= mask[e] / (1.0 - op.dropout);
    }
    double amax_s = 0.0, amax_o = 0.0;
    if (fp8)
      for (size_t e = 0; e < P.size(); ++e) amax_s = std::fmax(amax_s, std::fabs(P[e]));
    std::vector<double> O(static_cast<size_t>(B * Hq * Sq * Dv), 0.0);
    // O(i, e) is the chain over j of  p(i, j) * V(j, e)  with the zero p skipped, and a row that is not live left at 0. The host
    // product does not skip: a zero p adds a product 0 * V, which is +-0 when V is finite and changes no bit of a chain that is
    // never -0. So with a finite V the products go to the host product (dead rows as rows of zeros); otherwise the loops below run.
    bool v_finite = true;
    if (!tc)
    for (double e : V)
      if (!std::isfinite(e)) {
        v_finite = false;
        break;
      }
    if (tc) {
      // Row r: e_j = exp(S_j - max_r), P8_j = E4M3(e_j scale_S), O_e = tensor-core sum over j of P8_j V_je, times descale_S, descale_V, over sum_j e_j.
      const int64_t rows = B * Hq * Sq;
      const unsigned threads = vgpu::hostpar::plan(static_cast<uint64_t>(rows) * static_cast<uint64_t>(Skv) * static_cast<uint64_t>(Dv + 1) * 4, rows);
      vgpu::hostpar::parallel_for(threads, rows, [&](int64_t r) {
        if (!row_live[static_cast<size_t>(r)] || !(sm.sum[static_cast<size_t>(r)] > 0.0)) return;   // a dead row stays 0
        const int64_t bh = r / Sq, b = bh / Hq, h = bh % Hq, hv = h / (Hq / Hv);
        std::vector<double> pr(static_cast<size_t>(Skv));
        const double m = sm.max[static_cast<size_t>(r)];
        for (int64_t j = 0; j < Skv; ++j) pr[static_cast<size_t>(j)] = vc::round_to(CUDNN_DATA_FP8_E4M3, std::exp(S[static_cast<size_t>(r * Skv + j)] - m) * s_s);
        const double* v = V.data() + static_cast<size_t>((b * Hv + hv) * Skv) * Dv;
        for (int64_t e = 0; e < Dv; ++e)
          O[static_cast<size_t>(r * Dv + e)] =
              ((vgpu::exec::tc86::fp8_dot(tc_rule, false, kE4M3Emin, kE4M3Emin, pr.data(), 1, v + e, static_cast<size_t>(Dv), static_cast<unsigned>(Skv), 0.0) *
                d_s) * d_v) / sm.sum[static_cast<size_t>(r)];
      });
    } else if (v_finite) {
      std::vector<double> pr(static_cast<size_t>(Sq) * static_cast<size_t>(Skv));
      for (int64_t b = 0; b < B; ++b)
        for (int64_t h = 0; h < Hq; ++h) {
          const int64_t hv = h / (Hq / Hv);
          for (int64_t i = 0; i < Sq; ++i) {
            const bool live = row_live[static_cast<size_t>((b * Hq + h) * Sq + i)];
            for (int64_t j = 0; j < Skv; ++j) {
              const double pe = P[static_cast<size_t>(((b * Hq + h) * Sq + i) * Skv + j)];
              pr[static_cast<size_t>(i * Skv + j)] = !live ? 0.0
                                                     : fp8 ? vc::round_to(CUDNN_DATA_FP8_E4M3, pe * s_s) : vc::round_to(io, pe);
            }
          }
          const double* v = V.data() + static_cast<size_t>((b * Hv + hv) * Skv) * Dv;
          double* o = O.data() + static_cast<size_t>((b * Hq + h) * Sq) * Dv;
          if (Sq > 0 && Dv > 0)
            vgpu::hostgemm::gemm<double, double>(true, true, Sq, Dv, Skv, pr.data(), Skv, v, Dv,
                                                 [=](int64_t i, int64_t e, double acc) { o[i * Dv + e] = acc; });
        }
    } else
    for (int64_t b = 0; b < B; ++b)
      for (int64_t h = 0; h < Hq; ++h) {
        const int64_t hv = h / (Hq / Hv);
        for (int64_t i = 0; i < Sq; ++i) {
          if (!row_live[static_cast<size_t>((b * Hq + h) * Sq + i)]) continue;  // padded rows stay 0
          for (int64_t j = 0; j < Skv; ++j) {
            const double p = fp8 ? vc::round_to(CUDNN_DATA_FP8_E4M3, P[static_cast<size_t>(((b * Hq + h) * Sq + i) * Skv + j)] * s_s)
                                 : vc::round_to(io, P[static_cast<size_t>(((b * Hq + h) * Sq + i) * Skv + j)]);
            if (p == 0.0) continue;
            for (int64_t e = 0; e < Dv; ++e)
              O[static_cast<size_t>(((b * Hq + h) * Sq + i) * Dv + e)] += p * V[static_cast<size_t>(((b * Hv + hv) * Skv + j) * Dv + e)];
          }
        }
      }
    if (fp8) {
      const bool o8 = op.out.l.type == CUDNN_DATA_FP8_E4M3 || op.out.l.type == CUDNN_DATA_FP8_E5M2;
      for (double& o : O) {
        if (!tc) o = static_cast<float>(o * d_s * d_v);   // (the tensor-core form has applied both factors, and the row sum, in double)
        amax_o = std::fmax(amax_o, std::fabs(o));
        if (o8) o = tc ? o * s_o : static_cast<float>(o * s_o);
      }
      if (op.role[kAmaxS] > 0) (*outs)[op.role[kAmaxS]] = {amax_s};
      if (op.role[kAmaxO] > 0) (*outs)[op.role[kAmaxO]] = {amax_o};
    }
    (*outs)[0] = std::move(O);
    if (op.role[kStats] > 0) (*outs)[op.role[kStats]] = std::move(sm.stats);
    if (op.role[kMax] > 0) (*outs)[op.role[kMax]] = std::move(sm.max);
    if (op.role[kSumExp] > 0) (*outs)[op.role[kSumExp]] = std::move(sm.sum);
    if (op.role[kRngDump] > 0) (*outs)[op.role[kRngDump]] = mask.empty() ? std::vector<double>(nS, 1.0) : mask;
    return CUDNN_STATUS_SUCCESS;
  }
  // Backward.
  const std::vector<double> &O = *in[op.role[kO]], &dO = *in[op.role[kDO]], &stats = *in[op.role[kStats]];
  std::vector<double> dQ(Q.size(), 0.0), dK(K.size(), 0.0), dV(V.size(), 0.0);
  // The sink (one more logit per row, its probability exp(sink - stats)
  // going to no value) takes the gradient -exp(sink - stats) * rowsum(dO O),
  // summed over the rows that share it (measured on an RTX 3060 through
  // cudnn-frontend's composite graph, which the card runs: dSink matches).
  std::vector<double> dsink;
  std::vector<size_t> sink_of_row, dsink_of_row;
  if (op.role[kSink] >= 0) {
    vc::Layout rows;
    rows.rank = 4, rows.dims[0] = B, rows.dims[1] = Hq, rows.dims[2] = Sq, rows.dims[3] = 1;
    sink_of_row = broadcast_index(op.in[op.role[kSink]].l, rows);
    if (op.role[kDSink] >= 0) {
      dsink.assign(op.more[static_cast<size_t>(op.role[kDSink] - 1)].l.count(), 0.0);
      dsink_of_row = broadcast_index(op.more[static_cast<size_t>(op.role[kDSink] - 1)].l, rows);
    }
  }
  for (int64_t b = 0; b < B; ++b)
    for (int64_t h = 0; h < Hq; ++h) {
      const int64_t hk = h / (Hq / Hk), hv = h / (Hq / Hv);
      for (int64_t i = 0; i < Sq; ++i) {
        const size_t row = static_cast<size_t>((b * Hq + h) * Sq + i);
        if (!row_live[row]) continue;
        double Drow = 0.0;
        for (int64_t e = 0; e < Dv; ++e) Drow += dO[row * Dv + e] * O[row * Dv + e];
        if (!dsink.empty()) dsink[dsink_of_row[row]] -= std::exp((*in[op.role[kSink]])[sink_of_row[row]] - stats[row]) * Drow;
        for (int64_t j = 0; j < Skv; ++j) {
          const double s = S[row * Skv + j];
          const double p = s == -INFINITY ? 0.0 : std::exp(s - stats[row]);
          if (p == 0.0) continue;
          const double pio = vc::round_to(io, p);
          double dp = 0.0;
          for (int64_t e = 0; e < Dv; ++e) {
            const double g = dO[row * Dv + e];
            dp += g * V[static_cast<size_t>(((b * Hv + hv) * Skv + j) * Dv + e)];
            dV[static_cast<size_t>(((b * Hv + hv) * Skv + j) * Dv + e)] += pio * g;
          }
          const double ds = vc::round_to(io, p * (dp - Drow) * scale);
          for (int64_t d = 0; d < D; ++d) {
            dQ[row * D + d] += ds * K[static_cast<size_t>(((b * Hk + hk) * Skv + j) * D + d)];
            dK[static_cast<size_t>(((b * Hk + hk) * Skv + j) * D + d)] += ds * Q[row * D + d];
          }
        }
      }
    }
  (*outs)[0] = std::move(dQ);
  (*outs)[op.role[kDK]] = std::move(dK);
  (*outs)[op.role[kDV]] = std::move(dV);
  if (!dsink.empty()) (*outs)[op.role[kDSink]] = std::move(dsink);
  return CUDNN_STATUS_SUCCESS;
}

// The MoE grouped matmul, as op_of defines it. Scatter writes only the rows
// the index names, so the rest of the output keeps what it held.
cudnnStatus_t Runner::run_moe(const Op& op, const std::vector<const std::vector<double>*>& in, std::vector<double>* y) {
  const vc::Layout &Tk = op.in[op.role[kX]].l, &W = op.in[op.role[kWeight]].l, &Y = op.out.l;
  const int64_t E = W.dims[0], K = W.dims[1], N = W.dims[2], M = Y.dims[1];
  const std::vector<double> &tok = *in[op.role[kX]], &w = *in[op.role[kWeight]], &off = *in[op.role[kFirstOffset]];
  const bool gather = op.moe_mode == CUDNN_MOE_GROUPED_MATMUL_MODE_GATHER, scatter = op.moe_mode == CUDNN_MOE_GROUPED_MATMUL_MODE_SCATTER;
  const std::vector<double>* idx = op.role[kTokenIndex] >= 0 ? in[op.role[kTokenIndex]] : nullptr;
  const std::vector<double>* ks = op.role[kTokenKs] >= 0 ? in[op.role[kTokenKs]] : nullptr;
  const int64_t routed = gather ? static_cast<int64_t>(idx->size()) : Tk.dims[1];
  const bool tf = Tk.type == CUDNN_DATA_FLOAT;
  y->assign(static_cast<size_t>(M * N), 0.0);
  if (scatter) {
    void* p = op.out.is_virtual ? nullptr : ptr_of(op.out.uid);
    if (p && !vc::read(Y, p, y)) return CUDNN_STATUS_EXECUTION_FAILED;
  }
  const int64_t groups = static_cast<int64_t>(off.size());
  int64_t cursor = 0;
  auto clampi = [&](double v) { return static_cast<int64_t>(std::max(0.0, std::min(static_cast<double>(routed), v))); };
  for (int64_t g = 0; g < groups; ++g) {
    const int64_t start = std::max(cursor, g == 0 ? int64_t{0} : clampi(off[static_cast<size_t>(g)]));
    const int64_t end = g + 1 < groups ? clampi(off[static_cast<size_t>(g + 1)]) : routed;
    if (end <= start) continue;
    cursor = end;
    const int64_t e = g % E;
    for (int64_t i = start; i < end; ++i) {
      int64_t src = i, dst = i;
      if (gather) {
        src = static_cast<int64_t>((*idx)[static_cast<size_t>(i)]);
        // An index outside the tokens makes the card's kernel read outside
        // them (a fault there): refused here.
        if (src < 0 || src >= Tk.dims[1]) return refuse(fn, "MoE grouped matmul: a token index is outside the token tensor");
      } else if (scatter) {
        dst = static_cast<int64_t>((*idx)[static_cast<size_t>(i)]) * op.top_k + static_cast<int64_t>((*ks)[static_cast<size_t>(i)]);
        // A row that lands outside the output is dropped (measured).
        if (dst < 0 || dst >= M || (*idx)[static_cast<size_t>(i)] < 0) continue;
      }
      for (int64_t n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int64_t k = 0; k < K; ++k) {
          const double a = tok[static_cast<size_t>(src * K + k)], b = w[static_cast<size_t>((e * K + k) * N + n)];
          acc += tf ? tf32(a) * tf32(b) : a * b;
        }
        (*y)[static_cast<size_t>(dst * N + n)] = acc;
      }
    }
  }
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t Runner::run_op(const Op& op) {
  if (op.kind == Kind::NoEngine || !op.gap.empty()) return refuse(fn, "no engine for this operation: " + op.gap);
  if (cudnnStatus_t fast = CUDNN_STATUS_SUCCESS; try_gattn(op, &fast)) return fast;  // turbo, patch 0026: large 16-bit attention in single precision
  if (cudnnStatus_t fast = CUDNN_STATUS_SUCCESS; try_sdpa_exact(op, &fast)) return fast;  // turbo, patch 0037: the rest, exact bits, threaded
  R28Try r28;   // (round 28 part Q, patch 0073: a convolution on the card's own cuDNN)
  if (r28_conv(r28, *this, op)) return CUDNN_STATUS_SUCCESS;
  std::vector<const std::vector<double>*> in(op.in.size());
  SdpaWindow window;  // turbo: an attention whose masks keep a band of the keys reads only that band of K and V (plan_sdpa_window)
  const bool windowed = plan_sdpa_window(op, &window);
  if (windowed && std::getenv("VGPU_TURBO_SWA_TRACE"))  // for tests (scripts/ergo-swa/same_bits.sh): the path says that it ran
    std::fprintf(stderr, "[swa] windowed attention: keys %lld to %lld of %lld\n", static_cast<long long>(window.c0), static_cast<long long>(window.c1),
                 static_cast<long long>(op.in[op.role[kK]].l.dims[2]));
  std::vector<std::vector<double>> kv_band(windowed ? 2 : 0);
  for (size_t i = 0; i < op.in.size(); ++i) {
    if (windowed && (static_cast<int>(i) == op.role[kK] || static_cast<int>(i) == op.role[kV])) {
      std::vector<double>& band = kv_band[static_cast<int>(i) == op.role[kK] ? 0 : 1];
      cudnnStatus_t s = read_key_window(op.in[i], window, &band);
      if (s != CUDNN_STATUS_SUCCESS) return s;
      in[i] = &band;
      continue;
    }
    cudnnStatus_t s = input(op.in[i], &in[i]);
    if (s != CUDNN_STATUS_SUCCESS) return s;
  }
  // outs[0] is op.out; outs[k] is op.more[k - 1] (left empty: not written).
  std::vector<std::vector<double>> outs(1 + op.more.size());
  std::vector<double>& r = outs[0];
  double alpha = 1.0, beta = 0.0;
  switch (op.kind) {
    case Kind::ConvFwd:
    case Kind::ConvData:
    case Kind::ConvFilter: {
      // The TF32 engine: FP32 operands are read as TF32 (the products are then exact in FP32; the sum is a double one here, rounded once: the card's
      // order of the sum is not modelled, nvidia/docs/libraries.md).
      const std::vector<double>* a = in[0];
      const std::vector<double>* b = in[1];
      std::vector<double> ra, rb;
      if (op.tf32 && op.in[0].l.type == CUDNN_DATA_FLOAT && op.in[1].l.type == CUDNN_DATA_FLOAT) {
        ra.resize(a->size());
        rb.resize(b->size());
        for (size_t i = 0; i < a->size(); ++i) ra[i] = tf32((*a)[i]);
        for (size_t i = 0; i < b->size(); ++i) rb[i] = tf32((*b)[i]);
        a = &ra;
        b = &rb;
      }
      const vc::ConvDir dir = op.kind == Kind::ConvFwd ? vc::ConvDir::Forward : op.kind == Kind::ConvData ? vc::ConvDir::Data : vc::ConvDir::Filter;
      vc::convolve(op.geom, dir, *a, *b, &r, op.acc);
      alpha = op.alpha, beta = op.beta;
      break;
    }
    case Kind::Matmul: run_matmul(op, in, &r); break;
    case Kind::Reduction: run_reduction(op, *in[0], &r); alpha = op.alpha; break;
    case Kind::PoolFwd:
    case Kind::PoolBwd:
      run_pool(op, in, &outs);
      alpha = op.alpha, beta = op.beta;
      break;
    case Kind::Concat: run_concat(op, in, &r); break;
    case Kind::NormFwd:
    case Kind::NormBwd: {
      Exchange exchange;
      std::string why;
      std::vector<uintptr_t> group;  // outlives the exchange that refers to it
      if (!op.peers.empty()) {
        for (int64_t uid : op.peers) {
          void* p = ptr_of(uid);
          if (!p) return refuse(fn, "no data pointer for peer statistics tensor " + std::to_string(uid));
          group.push_back(reinterpret_cast<uintptr_t>(p));
        }
        std::sort(group.begin(), group.end());
        if (std::adjacent_find(group.begin(), group.end()) != group.end())
          return vc::fail(CUDNN_STATUS_BAD_PARAM, fn, "multi-GPU normalization: two peer statistics tensors are one buffer");
        // Peers in other processes: every tensor is memory shared through a file.
        std::vector<std::string> ids;
        for (uintptr_t a : group) ids.push_back(shared_identity(a));
        const bool across = std::none_of(ids.begin(), ids.end(), [](const std::string& i) { return i.empty(); });
        if (across) {
          std::sort(ids.begin(), ids.end());
          if (std::adjacent_find(ids.begin(), ids.end()) != ids.end())
            return vc::fail(CUDNN_STATUS_BAD_PARAM, fn, "multi-GPU normalization: two peer statistics tensors are one buffer");
          exchange = [ids, &why](std::vector<double>* v) { return peer_exchange_files(ids, v, &why); };
        } else {
          exchange = [&group, &why](std::vector<double>* v) { return peer_exchange(group, v, &why); };
        }
      }
      if (!run_norm(op, in, &outs, exchange)) {
        if (!vc::quiet()) std::fprintf(stderr, "[vgpu] %s: %s\n", fn, why.c_str());
        return vc::fail(CUDNN_STATUS_EXECUTION_FAILED, fn, why);
      }
      break;
    }
    case Kind::Reshape: {
      const std::vector<double>*xr = nullptr, *yr = nullptr;
      for (auto [t, o] : {std::pair<const GTensor*, const std::vector<double>**>{&op.in[0], &xr}, {&op.out, &yr}})
        if (t->ragged) {
          cudnnStatus_t s = input(*t->ragged, o);
          if (s != CUDNN_STATUS_SUCCESS) return s;
        }
      run_reshape(op, *in[0], &r, xr, yr);
      break;
    }
    case Kind::Transpose: run_transpose(op, *in[0], &r); break;
    case Kind::Slice: run_slice(op, *in[0], &r); break;
    case Kind::Rng: run_rng(op, in, &r); break;
    case Kind::GenStats: run_genstats(op, *in[0], &outs); break;
    case Kind::Softmax: run_softmax(op, in, &outs); break;
    case Kind::BandMask: run_bandmask(op, in, &r); break;
    case Kind::PagedLoad: run_paged_load(op, in, &r); break;
    case Kind::Rope: run_rope(op, in, &r); break;
    case Kind::MoeFwd: {
      cudnnStatus_t s = run_moe(op, in, &r);
      if (s != CUDNN_STATUS_SUCCESS) return s;
      break;
    }
    case Kind::NoEngine: break;
    case Kind::SdpaFwd:
    case Kind::SdpaBwd: {
      cudnnStatus_t s = run_sdpa(op, in, &outs, windowed ? &window : nullptr);
      if (s != CUDNN_STATUS_SUCCESS) return s;
      break;
    }
    case Kind::Pointwise: {
      const vc::Layout& Y = op.out.l;
      r.resize(Y.count());
      std::vector<std::vector<size_t>> bi;
      for (const GTensor& t : op.in) bi.push_back(broadcast_index(t.l, Y));
      const bool backward = arity(op.pw) == Arity::Backward;
      // The elements are independent: pieces of them go to the host's threads, each starting from its first element's
      // multi-index (the position along op.axis is what some modes read).
      vgpu::hostpar::for_range(r.size(), 40, [&](size_t pb, size_t pe) {
        int64_t at[vc::kMaxRank] = {};
        size_t rest = pb;
        for (int d = Y.rank; d-- > 0;) {
          at[d] = static_cast<int64_t>(rest % static_cast<size_t>(Y.dims[d]));
          rest /= static_cast<size_t>(Y.dims[d]);
        }
        for (size_t i = pb; i < pe; ++i) {
          // Backward modes: in = {dy, x}; the others: {x, b, t}.
          const double x = backward ? (*in[1])[bi[1][i]] : op.alpha * (*in[0])[bi[0][i]];
          const double b = backward ? (*in[0])[bi[0][i]] : in.size() > 1 ? op.alpha2 * (*in[1])[bi[1][i]] : 0.0;
          const double t = in.size() > 2 ? (*in[2])[bi[2][i]] : 0.0;
          r[i] = pointwise(op, x, b, t, op.axis >= 0 && op.axis < Y.rank ? at[op.axis] : 0);
          for (int d = Y.rank; d-- > 0;) {
            if (++at[d] < Y.dims[d]) break;
            at[d] = 0;
          }
        }
      });
      break;
    }
  }
  // Every output after the first, then the first (which alpha and beta blend).
  for (size_t k = 0; k < op.more.size(); ++k) {
    if (outs[k + 1].empty()) continue;
    cudnnStatus_t s = store(op.more[k], std::move(outs[k + 1]), 1.0, 0.0);
    if (s != CUDNN_STATUS_SUCCESS) return s;
  }
  return store(op.out, std::move(r), alpha, beta);
}

cudnnStatus_t execute_graph(cudnnHandle_t handle, const std::vector<Op>& order, const std::map<int64_t, void*>& ptrs) {
  // The work the program queued before this call comes first.
  vc::sync_handle(handle);
  Runner runner(handle, ptrs);
  return runner.run(order);
}

// Engine global index 1 is the TF32 one (numerical note CUDNN_NUMERICAL_NOTE_TENSOR_CORE, the only note the A10G's TF32 engines carry; cuDNN 9 has no TF32 note): a card with TF32 tensor cores (compute capability 8.0 and later) runs a
// convolution of FP32 tensors with the inputs read as TF32, and cuDNN offers that engine next to the plain FP32 one (index 0), the TF32 one first as its
// heuristics rank it. PyTorch picks by torch.backends.cudnn.allow_tf32 (True by default): it drops the engines that note TF32 when it is False.
// Whether the card's own engine also exists for a graph is not asked here: this one is offered whenever the graph has a FP32 convolution and the card has
// TF32 (nvidia/docs/libraries.md, issue #739; the sum order inside it is not the card's).
constexpr int64_t kTf32Engine = 1;
bool graph_has_tf32_conv(const Desc* graph) {
  if (!vc::conv_tf32_available()) return false;
  std::vector<Op> order;
  std::string why;
  if (!schedule(graph, &order, &why)) return false;
  for (const Op& o : order)
    if ((o.kind == Kind::ConvFwd || o.kind == Kind::ConvData || o.kind == Kind::ConvFilter) && o.in.size() >= 2 && o.in[0].l.type == CUDNN_DATA_FLOAT &&
        o.in[1].l.type == CUDNN_DATA_FLOAT && vc::conv_tf32_eligible(o.geom))
      return true;
  return false;
}

// The engines of a graph: the plain one, global index 0, and the TF32 one (above).
// The one engine: global index 0, for the graph it was made for, owned (with
// its own copy of the graph) by `owner`.
Desc* make_engine(Desc* owner, const Desc* graph, int64_t index = 0) {
  auto e = std::make_unique<Desc>();
  e->type = CUDNN_BACKEND_ENGINE_DESCRIPTOR;
  e->owned.push_back(clone(graph));
  Desc* g = e->owned.back().get();
  e->set(CUDNN_ATTR_ENGINE_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &g);
  e->set(CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64, 1, &index);
  e->finalized = true;
  Desc* raw = e.get();
  owner->owned.push_back(std::move(e));
  return raw;
}

#include "cudnn_r36_convplan.inc"   // turbo with a host GPU, patch 0178 (round 36 part N6)
#include "cudnn_r36_frameworks.inc"   // patch 0192 (round 36 part C7)

// Copies a descriptor into one the caller made, as GetAttribute does for an
// attribute that is a descriptor.
void copy_into(Desc* dst, const Desc* src) { assign(dst, src); }

// ---- a plan as text -----------------------------------------------------------
//
// CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION: a finalized plan is read as JSON, and an execution plan descriptor
// given such text instead of an engine configuration is finalized to the same plan (cudnn-frontend's Graph::serialize
// and deserialize). The header documents the exchange and that the count includes the terminating null; the text itself
// is the library's own, so this one is not NVIDIA's and neither loads the other's:
//
//   {"library":"VirtualGPU","cudnn":CUDNN_VERSION,"plan":DESCRIPTOR}
//   DESCRIPTOR = {"type":cudnnBackendDescriptorType_t,"finalized":0 or 1,"attributes":[[NAME,TYPE,[VALUE,...]],...]}
//
// from the engine configuration down. A value is a number (an integer or an enumerator), a descriptor or null, or the
// element's bytes in hexadecimal (floats, fractions, booleans, characters). Handles and pointers belong to the process
// that wrote them and are left out.
bool is_pointer(cudnnBackendAttributeType_t t) { return t == CUDNN_TYPE_HANDLE || t == CUDNN_TYPE_VOID_PTR; }
bool as_bytes(cudnnBackendAttributeType_t t) {
  return t == CUDNN_TYPE_FLOAT || t == CUDNN_TYPE_DOUBLE || t == CUDNN_TYPE_FRACTION || t == CUDNN_TYPE_BOOLEAN || t == CUDNN_TYPE_CHAR;
}

void write_desc(const Desc* d, std::string* out) {
  *out += "{\"type\":" + std::to_string(static_cast<int>(d->type)) + ",\"finalized\":" + (d->finalized ? "1" : "0") +
          ",\"attributes\":[";
  bool first = true;
  for (const auto& [name, a] : d->attrs) {
    if (is_pointer(a.type)) continue;
    if (!first) *out += ',';
    first = false;
    *out += "[" + std::to_string(static_cast<int>(name)) + "," + std::to_string(static_cast<int>(a.type)) + ",[";
    const size_t size = elem_size(a.type);
    for (size_t i = 0; i < static_cast<size_t>(a.count); ++i) {
      if (i) *out += ',';
      const uint8_t* p = a.bytes.data() + i * size;
      if (a.type == CUDNN_TYPE_BACKEND_DESCRIPTOR) {
        const Desc* child = d->desc(name, i);
        if (child) write_desc(child, out);
        else *out += "null";
      } else if (as_bytes(a.type)) {
        static const char kHex[] = "0123456789abcdef";
        *out += '"';
        for (size_t b = 0; b < size; ++b) {
          *out += kHex[p[b] >> 4];
          *out += kHex[p[b] & 15];
        }
        *out += '"';
      } else if (size == 8) {
        int64_t v;
        std::memcpy(&v, p, sizeof v);
        *out += std::to_string(v);
      } else {
        int32_t v;
        std::memcpy(&v, p, sizeof v);
        *out += std::to_string(v);
      }
    }
    *out += "]]";
  }
  *out += "]}";
}

std::string plan_text(const Desc* config) {
  std::string s = "{\"library\":\"VirtualGPU\",\"cudnn\":" + std::to_string(CUDNN_VERSION) + ",\"plan\":";
  write_desc(config, &s);
  return s + "}";
}

// As much of JSON as that needs: objects in any order of keys, arrays, integers, strings without escapes, and null.
struct Json {
  enum class Is { Null, Integer, String, Array, Object } is = Is::Null;
  int64_t integer = 0;
  std::string string;
  std::vector<Json> items;           // an array's, or an object's values
  std::vector<std::string> keys;     // an object's
  const Json* at(const char* key, Is want) const {
    for (size_t i = 0; i < keys.size(); ++i)
      if (keys[i] == key) return items[i].is == want ? &items[i] : nullptr;
    return nullptr;
  }
};

class JsonReader {
 public:
  explicit JsonReader(const std::string& s) : s_(s) {}
  bool read(Json* out) { return value(out, 0) && (space(), at_ == s_.size()); }

 private:
  static constexpr int kDeepest = 64;   // a plan nests about ten deep
  void space() {
    while (at_ < s_.size() && (s_[at_] == ' ' || s_[at_] == '\n' || s_[at_] == '\t' || s_[at_] == '\r')) ++at_;
  }
  bool take(char c) {
    space();
    if (at_ >= s_.size() || s_[at_] != c) return false;
    ++at_;
    return true;
  }
  bool text(std::string* out) {
    if (!take('"')) return false;
    const size_t end = s_.find('"', at_);
    if (end == std::string::npos) return false;
    *out = s_.substr(at_, end - at_);
    at_ = end + 1;
    return out->find('\\') == std::string::npos;
  }
  bool value(Json* out, int depth) {
    if (depth > kDeepest) return false;
    space();
    if (at_ >= s_.size()) return false;
    const char c = s_[at_];
    if (c == '"') {
      out->is = Json::Is::String;
      return text(&out->string);
    }
    if (c == '[' || c == '{') {
      const char close = c == '[' ? ']' : '}';
      out->is = c == '[' ? Json::Is::Array : Json::Is::Object;
      ++at_;
      if (take(close)) return true;
      do {
        if (c == '{') {
          out->keys.emplace_back();
          if (!text(&out->keys.back()) || !take(':')) return false;
        }
        out->items.emplace_back();
        if (!value(&out->items.back(), depth + 1)) return false;
      } while (take(','));
      return take(close);
    }
    if (s_.compare(at_, 4, "null") == 0) {
      at_ += 4;
      return true;
    }
    out->is = Json::Is::Integer;
    const char* begin = s_.data() + at_;
    const auto r = std::from_chars(begin, s_.data() + s_.size(), out->integer);
    if (r.ec != std::errc()) return false;
    at_ += static_cast<size_t>(r.ptr - begin);
    return true;
  }
  const std::string& s_;
  size_t at_ = 0;
};

cudnnStatus_t finalize(Desc* d);

// The descriptor `j` describes, finalized (and so checked) again where it was finalized when it was written.
std::unique_ptr<Desc> read_desc(const Json& j) {
  using Is = Json::Is;
  const Json* type = j.at("type", Is::Integer);
  const Json* finalized = j.at("finalized", Is::Integer);
  const Json* attributes = j.at("attributes", Is::Array);
  if (j.is != Is::Object || !type || !finalized || !attributes || type->integer != static_cast<int32_t>(type->integer)) return nullptr;
  auto d = std::make_unique<Desc>();
  d->type = static_cast<cudnnBackendDescriptorType_t>(type->integer);
  for (const Json& a : attributes->items) {
    if (a.is != Is::Array || a.items.size() != 3 || a.items[0].is != Is::Integer || a.items[1].is != Is::Integer ||
        a.items[2].is != Is::Array)
      return nullptr;
    if (a.items[0].integer != static_cast<int32_t>(a.items[0].integer) || a.items[1].integer != static_cast<int32_t>(a.items[1].integer))
      return nullptr;
    const auto name = static_cast<cudnnBackendAttributeName_t>(a.items[0].integer);
    const auto at = static_cast<cudnnBackendAttributeType_t>(a.items[1].integer);
    if (is_pointer(at)) return nullptr;
    const size_t size = elem_size(at);
    const std::vector<Json>& values = a.items[2].items;
    std::vector<uint8_t> bytes(values.size() * size);
    for (size_t i = 0; i < values.size(); ++i) {
      const Json& v = values[i];
      uint8_t* p = bytes.data() + i * size;
      if (at == CUDNN_TYPE_BACKEND_DESCRIPTOR) {
        Desc* child = nullptr;
        if (v.is != Is::Null) {
          std::unique_ptr<Desc> made = read_desc(v);
          if (!made) return nullptr;
          child = made.get();
          d->owned.push_back(std::move(made));
        }
        std::memcpy(p, &child, sizeof child);
      } else if (as_bytes(at)) {
        if (v.is != Is::String || v.string.size() != 2 * size) return nullptr;
        for (size_t b = 0; b < size; ++b) {
          const char* digits = v.string.data() + 2 * b;
          const auto r = std::from_chars(digits, digits + 2, p[b], 16);
          if (r.ec != std::errc() || r.ptr != digits + 2) return nullptr;
        }
        if (at == CUDNN_TYPE_BOOLEAN && p[0] > 1) return nullptr;
      } else if (v.is != Is::Integer) {
        return nullptr;
      } else if (size == 8) {
        std::memcpy(p, &v.integer, sizeof v.integer);
      } else {
        const int32_t narrow = static_cast<int32_t>(v.integer);
        if (narrow != v.integer) return nullptr;
        std::memcpy(p, &narrow, sizeof narrow);
      }
    }
    d->set(name, at, static_cast<int64_t>(values.size()), bytes.data());
  }
  if (finalized->integer && finalize(d.get()) != CUDNN_STATUS_SUCCESS) return nullptr;
  return d;
}

// Gives a plan that has text and no engine configuration the configuration the text describes.
cudnnStatus_t load_plan(Desc* plan) {
  const char* const kWhat = "cudnnBackendFinalize(execution plan)";
  const Attr* a = plan->get(CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION);
  if (!a || a->type != CUDNN_TYPE_CHAR) return CUDNN_STATUS_BAD_PARAM;
  std::string text(a->bytes.begin(), a->bytes.end());
  while (!text.empty() && text.back() == '\0') text.pop_back();
  Json j;
  if (!JsonReader(text).read(&j) || j.is != Json::Is::Object) {
    refuse(kWhat, "the plan's text is not a serialized plan");
    return CUDNN_STATUS_BAD_PARAM;
  }
  const Json* library = j.at("library", Json::Is::String);
  const Json* version = j.at("cudnn", Json::Is::Integer);
  if (!library || library->string != "VirtualGPU" || !version || version->integer != CUDNN_VERSION)
    return refuse(kWhat, "the plan's text was written by another cuDNN library or version");
  const Json* config = j.at("plan", Json::Is::Object);
  std::unique_ptr<Desc> cfg = config ? read_desc(*config) : nullptr;
  if (!cfg || cfg->type != CUDNN_BACKEND_ENGINECFG_DESCRIPTOR) {
    refuse(kWhat, "the plan's text does not describe a plan");
    return CUDNN_STATUS_BAD_PARAM;
  }
  const Desc* engine = cfg->desc(CUDNN_ATTR_ENGINECFG_ENGINE);
  const Desc* graph = engine ? engine->desc(CUDNN_ATTR_ENGINE_OPERATION_GRAPH) : nullptr;
  if (graph && engine->i64(CUDNN_ATTR_ENGINE_GLOBAL_INDEX) == kTf32Engine && !graph_has_tf32_conv(graph))
    return refuse(kWhat, "the plan's engine needs TF32 tensor cores, which this GPU does not have");
  Desc* raw = cfg.get();
  plan->owned.push_back(std::move(cfg));
  plan->set(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &raw);
  return CUDNN_STATUS_SUCCESS;
}

}  // namespace

#define VGPU_EXPORT extern "C" __attribute__((visibility("default")))

VGPU_EXPORT cudnnStatus_t cudnnBackendCreateDescriptor(cudnnBackendDescriptorType_t type,
                                                      cudnnBackendDescriptor_t* out) {
  if (!out) return CUDNN_STATUS_BAD_PARAM;
  auto* d = new Desc();
  d->type = type;
  {
    std::lock_guard<std::mutex> l(g_mu);
    g_live.insert(d);
  }
  *out = reinterpret_cast<cudnnBackendDescriptor_t>(d);
  if (trace()) std::fprintf(stderr, "[vgpu][trace] cudnnBackendCreateDescriptor(%d) -> %p\n", type, (void*)d);
  return CUDNN_STATUS_SUCCESS;
}

VGPU_EXPORT cudnnStatus_t cudnnBackendDestroyDescriptor(cudnnBackendDescriptor_t desc) {
  if (!live(desc)) return CUDNN_STATUS_BAD_PARAM;
  auto* d = reinterpret_cast<Desc*>(desc);
  {
    std::lock_guard<std::mutex> l(g_mu);
    g_live.erase(d);
  }
  delete d;
  return CUDNN_STATUS_SUCCESS;
}

// Clears a descriptor back to what it was when it was created.
VGPU_EXPORT cudnnStatus_t cudnnBackendInitialize(cudnnBackendDescriptor_t desc) {
  if (!live(desc)) return CUDNN_STATUS_BAD_PARAM;
  auto* d = reinterpret_cast<Desc*>(desc);
  d->finalized = false;
  d->attrs.clear();
  d->r36_conv.reset(), d->r36_tried = false, d->r37_graph.reset();
  d->r36_card.reset();
  return CUDNN_STATUS_SUCCESS;
}

VGPU_EXPORT cudnnStatus_t cudnnBackendSetAttribute(cudnnBackendDescriptor_t desc,
                                                  cudnnBackendAttributeName_t name,
                                                  cudnnBackendAttributeType_t type, int64_t count,
                                                  const void* values) {
  if (!live(desc) || count < 0 || (count && !values)) return CUDNN_STATUS_BAD_PARAM;
  auto* d = reinterpret_cast<Desc*>(desc);
  if (d->finalized) return CUDNN_STATUS_BAD_PARAM;  // a finalized descriptor is read-only
  if (type == CUDNN_TYPE_BACKEND_DESCRIPTOR) {
    // Copies of the descriptors given, which the caller may destroy.
    std::vector<Desc*> mine(static_cast<size_t>(count), nullptr);
    for (int64_t i = 0; i < count; ++i) {
      Desc* given = nullptr;
      std::memcpy(&given, static_cast<const uint8_t*>(values) + i * sizeof(void*), sizeof(void*));
      if (!given) continue;
      if (!live(given)) return CUDNN_STATUS_BAD_PARAM;
      d->owned.push_back(clone(given));
      mine[static_cast<size_t>(i)] = d->owned.back().get();
    }
    d->set(name, type, count, mine.data());
  } else {
    d->set(name, type, count, values);
  }
  if (trace()) {
    std::fprintf(stderr, "[vgpu][trace] cudnnBackendSetAttribute(%p, %d, type %d, %lld)", (void*)d, name, type, (long long)count);
    if (type == CUDNN_TYPE_BACKEND_DESCRIPTOR && count > 0) {
      void* v0 = nullptr;
      std::memcpy(&v0, values, sizeof v0);
      std::fprintf(stderr, " first=%p live=%d", v0, live(v0) ? 1 : 0);
    }
    std::fprintf(stderr, "\n");
  }
  return CUDNN_STATUS_SUCCESS;
}

VGPU_EXPORT cudnnStatus_t cudnnBackendFinalize(cudnnBackendDescriptor_t desc) {
  if (!live(desc)) return CUDNN_STATUS_BAD_PARAM;
  auto* d = reinterpret_cast<Desc*>(desc);
  if (trace()) std::fprintf(stderr, "[vgpu][trace] cudnnBackendFinalize(%p, type %d)\n", (void*)d, d->type);
  return finalize(d);
}

namespace {

cudnnStatus_t finalize(Desc* d) {
  std::string why;
  switch (d->type) {
    case CUDNN_BACKEND_TENSOR_DESCRIPTOR: {
      const size_t nd = d->i64s(CUDNN_ATTR_TENSOR_DIMENSIONS).size();
      if (!nd || nd != d->i64s(CUDNN_ATTR_TENSOR_STRIDES).size() || !d->get(CUDNN_ATTR_TENSOR_UNIQUE_ID))
        return CUDNN_STATUS_BAD_PARAM;
      break;
    }
    case CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR:
      if (!runnable(d, &why)) return refuse("cudnnBackendFinalize(operation graph)", why);
      break;
    case CUDNN_BACKEND_ENGINE_DESCRIPTOR:
      // Engine 0 is the one the heuristics offer; a program may also pin an
      // engine by its global index with knobs (cudnn-frontend does for
      // deterministic attention backward on Hopper and Blackwell): any index
      // names the same host interpreter here, the knobs being performance
      // choices only.
      if (d->i64(CUDNN_ATTR_ENGINE_GLOBAL_INDEX, -1) < 0 || !d->desc(CUDNN_ATTR_ENGINE_OPERATION_GRAPH))
        return CUDNN_STATUS_NOT_SUPPORTED;
      {
        std::string why;
        if (!runnable(d->desc(CUDNN_ATTR_ENGINE_OPERATION_GRAPH), &why)) return refuse("cudnnBackendFinalize(engine)", why);
        if (const std::string gap = engine_gap(d->desc(CUDNN_ATTR_ENGINE_OPERATION_GRAPH)); !gap.empty())
          return refuse("cudnnBackendFinalize(engine)", "this engine does not support the operation graph: " + gap);
      }
      break;
    case CUDNN_BACKEND_ENGINECFG_DESCRIPTOR:
      if (!d->desc(CUDNN_ATTR_ENGINECFG_ENGINE)) return CUDNN_STATUS_BAD_PARAM;
      break;
    case CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR:
      if (!d->desc(CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH)) return CUDNN_STATUS_BAD_PARAM;
      break;
    case CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR: {
      if (!d->get(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG) && d->get(CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION))
        if (const cudnnStatus_t s = load_plan(d); s != CUDNN_STATUS_SUCCESS) return s;
      const Desc* cfg = d->desc(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG);
      const Desc* eng = cfg ? cfg->desc(CUDNN_ATTR_ENGINECFG_ENGINE) : nullptr;
      if (!eng || !eng->desc(CUDNN_ATTR_ENGINE_OPERATION_GRAPH)) return CUDNN_STATUS_BAD_PARAM;
      if (const std::string gap = plan_gap(eng->desc(CUDNN_ATTR_ENGINE_OPERATION_GRAPH)); !gap.empty())
        return refuse("cudnnBackendFinalize(execution plan)", "no plan can be built for this graph: " + gap);
      if (const int r = r36_plan(eng)) return static_cast<cudnnStatus_t>(r);   // (round 36 part N6, patch 0178)
      break;
    }
    case CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_NORM_FORWARD_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_NORM_BACKWARD_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_RESAMPLE_FWD_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_RESAMPLE_BWD_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_CONCAT_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_RESHAPE_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_TRANSPOSE_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_SLICE_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_RNG_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_GEN_STATS_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_SOFTMAX_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_DIAGONAL_BAND_MASK_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_PAGED_CACHE_LOAD_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_ROPE_FWD_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_ROPE_BWD_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_MOE_GROUPED_MATMUL_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_MOE_GROUPED_MATMUL_BWD_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_EXPAND_BAND_MATRIX_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_CONTRACT_BAND_MATRIX_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR:
    case CUDNN_BACKEND_OPERATION_SDPA_BWD_DESCRIPTOR: {
      // Shapes that do not fit are the caller's error; a setting this
      // library does not compute is refused by name.
      Op op;
      if (!op_of(d, &op, &why)) {
        if (why.find("not supported") != std::string::npos || why.find("not implemented") != std::string::npos)
          return refuse("cudnnBackendFinalize", why);
        if (trace()) std::fprintf(stderr, "[vgpu] cudnnBackendFinalize: %s\n", why.c_str());
        vgpu_cudnn::set_last_error("cudnnBackendFinalize: " + why);
        return CUDNN_STATUS_BAD_PARAM;
      }
      break;
    }
    case CUDNN_BACKEND_POINTWISE_DESCRIPTOR:
      if (!d->get(CUDNN_ATTR_POINTWISE_MODE) || !d->get(CUDNN_ATTR_POINTWISE_MATH_PREC)) return CUDNN_STATUS_BAD_PARAM;
      if (arity(static_cast<cudnnPointwiseMode_t>(d->i64(CUDNN_ATTR_POINTWISE_MODE))) == Arity::Unknown)
        return refuse("cudnnBackendFinalize", "pointwise mode " + std::to_string(d->i64(CUDNN_ATTR_POINTWISE_MODE)) +
                                                  " is not supported");
      break;
    case CUDNN_BACKEND_MATMUL_DESCRIPTOR:
      if (!d->get(CUDNN_ATTR_MATMUL_COMP_TYPE)) return CUDNN_STATUS_BAD_PARAM;
      break;
    case CUDNN_BACKEND_RNG_DESCRIPTOR: {
      // cuDNN's documented refusals: a negative standard deviation or
      // probability, a uniform range whose maximum is below its minimum.
      const int64_t dist = d->i64(CUDNN_ATTR_RNG_DISTRIBUTION, CUDNN_RNG_DISTRIBUTION_BERNOULLI);
      if ((dist == CUDNN_RNG_DISTRIBUTION_NORMAL && scalar(d, CUDNN_ATTR_RNG_NORMAL_DIST_STANDARD_DEVIATION, -1.0) < 0) ||
          (dist == CUDNN_RNG_DISTRIBUTION_UNIFORM && scalar(d, CUDNN_ATTR_RNG_UNIFORM_DIST_MAXIMUM, 1.0) < scalar(d, CUDNN_ATTR_RNG_UNIFORM_DIST_MINIMUM, 0.0)) ||
          (dist == CUDNN_RNG_DISTRIBUTION_BERNOULLI && scalar(d, CUDNN_ATTR_RNG_BERNOULLI_DIST_PROBABILITY, 0.5) < 0) ||
          dist < CUDNN_RNG_DISTRIBUTION_BERNOULLI || dist > CUDNN_RNG_DISTRIBUTION_NORMAL)
        return CUDNN_STATUS_BAD_PARAM;
      break;
    }
    case CUDNN_BACKEND_RESAMPLE_DESCRIPTOR: {
      if (!d->get(CUDNN_ATTR_RESAMPLE_SPATIAL_DIMS)) return CUDNN_STATUS_BAD_PARAM;
      // Interpolation's window is 2 in every dimension: cuDNN documents it
      // for bilinear, and an RTX 3060 (cuDNN 9.27) refuses a window of 1 for
      // nearest too, with NOT_SUPPORTED.
      const int64_t mode = d->i64(CUDNN_ATTR_RESAMPLE_MODE, CUDNN_RESAMPLE_NEAREST);
      if (mode == CUDNN_RESAMPLE_NEAREST || mode == CUDNN_RESAMPLE_BILINEAR) {
        const Attr* w = d->get(CUDNN_ATTR_RESAMPLE_WINDOW_DIMS);
        for (int64_t i = 0; w && i < w->count; ++i) {
          double v = 0;
          if (w->type == CUDNN_TYPE_INT64) { int64_t x; std::memcpy(&x, w->bytes.data() + i * 8, 8); v = static_cast<double>(x); }
          else if (w->type == CUDNN_TYPE_FRACTION) {
            cudnnFraction_t f; std::memcpy(&f, w->bytes.data() + i * sizeof f, sizeof f);
            v = f.denominator ? static_cast<double>(f.numerator) / static_cast<double>(f.denominator) : 0.0;
          }
          if (v != 2.0) return refuse("cudnnBackendFinalize", "resample: interpolation's window must be 2");
        }
      }
      break;
    }
    case CUDNN_BACKEND_REDUCTION_DESCRIPTOR: {
      if (!d->get(CUDNN_ATTR_REDUCTION_OPERATOR) || !d->get(CUDNN_ATTR_REDUCTION_COMP_TYPE)) return CUDNN_STATUS_BAD_PARAM;
      const int64_t r = d->i64(CUDNN_ATTR_REDUCTION_OPERATOR);
      if (r < CUDNN_REDUCE_TENSOR_ADD || r > CUDNN_REDUCE_TENSOR_MUL_NO_ZEROS)
        return refuse("cudnnBackendFinalize", "reduction operator " + std::to_string(r) + " is not supported");
      break;
    }
    case CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR:
    case CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR:
    case CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR:
    case CUDNN_BACKEND_INTERMEDIATE_INFO_DESCRIPTOR:
      break;
    default: {
      // Norms, resampling, attention and the rest: the graph they would join
      // is refused anyway, but say which one arrived first.
      const char* n = op_name(d->type);
      return refuse("cudnnBackendFinalize", n ? std::string("the ") + n + " operation is not implemented"
                                              : "descriptor type " + std::to_string(d->type) + " is not implemented");
    }
  }
  d->finalized = true;
  return CUDNN_STATUS_SUCCESS;
}

}  // namespace

VGPU_EXPORT cudnnStatus_t cudnnBackendGetAttribute(cudnnBackendDescriptor_t const desc,
                                                  cudnnBackendAttributeName_t name,
                                                  cudnnBackendAttributeType_t type, int64_t requested,
                                                  int64_t* count, void* values) {
  if (!live(desc) || requested < 0) return CUDNN_STATUS_BAD_PARAM;
  auto* d = reinterpret_cast<Desc*>(desc);
  if (trace()) std::fprintf(stderr, "[vgpu][trace] cudnnBackendGetAttribute(%p, %d, type %d, %lld)\n", (void*)d, name, type, (long long)requested);
  // A scalar answer, written at the width the caller asked for: cudnn-frontend
  // reads CUDNN_ATTR_ENGINECFG_SHARED_MEMORY_USED into an int32_t, and an
  // 8-byte write there ran past it (ASan, e2e_dnn_attention).
  auto give_i64 = [&](int64_t v) {
    if (count) *count = 1;
    if (requested >= 1 && values) {
      if (type == CUDNN_TYPE_INT32) {
        const int32_t w = static_cast<int32_t>(v);
        std::memcpy(values, &w, sizeof w);
      } else if (type == CUDNN_TYPE_BOOLEAN) {
        const bool b = v != 0;
        std::memcpy(values, &b, sizeof b);
      } else {
        std::memcpy(values, &v, sizeof v);
      }
    }
    return CUDNN_STATUS_SUCCESS;
  };
  auto give_none = [&]() {
    if (count) *count = 0;
    return CUDNN_STATUS_SUCCESS;
  };
  switch (name) {
    // What this library computes rather than stores.
    case CUDNN_ATTR_OPERATIONGRAPH_ENGINE_GLOBAL_COUNT: {
      std::string why;
      if (!(runnable(d, &why) && engine_gap(d).empty())) return give_i64(0);
      return give_i64(graph_has_tf32_conv(d) ? 2 : 1);
    }
    case CUDNN_ATTR_ENGINEHEUR_RESULTS: {
      // One configuration: engine 0, no knobs. The caller made the ENGINECFG
      // descriptors it passes; they are filled in.
      Desc* graph = d->desc(CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH);
      std::string why;
      if (!graph || !runnable(graph, &why)) {
        if (trace()) std::fprintf(stderr, "[vgpu][trace] engine heuristics: no engine: %s\n", why.c_str());
        return give_none();
      }
      // A valid graph no engine of the card offers: no configuration, as
      // cuDNN's own filter of its heuristics' candidates leaves none (its
      // support checks' reasons are the last error's text, which
      // cudnn-frontend puts in "No valid engine configs for ...").
      if (const std::string gap = engine_gap(graph); !gap.empty()) {
        if (trace()) std::fprintf(stderr, "[vgpu][trace] engine heuristics: no engine: %s\n", gap.c_str());
        vgpu_cudnn::set_last_error("Warning: No viable engine configs among (0) heuristics result(s). \nWarning: " + gap);
        return give_none();
      }
      // (round 36 part N6, patch 0178: VGPU_HOST_GPU_CONVPLAN) The card's own configurations, when the card is to compute the convolution.
      if (vgpu::hostgpu::r36cp::Query q; r36_query(d, graph, requested, values != nullptr, &q)) {
        if (count) *count = q.given;
        for (size_t i = 0; i < q.engines.size() && values; ++i) {
          Desc* cfg = nullptr;
          std::memcpy(&cfg, static_cast<char*>(values) + i * sizeof(void*), sizeof(void*));
          if (!live(cfg)) {
            r36_unused(q, i);   // (patch 0190)
            return CUDNN_STATUS_BAD_PARAM;
          }
          cfg->type = CUDNN_BACKEND_ENGINECFG_DESCRIPTOR;
          cfg->attrs.clear();
          cfg->owned.clear();
          r36_fill(cfg, graph, q.engines[i]);
        }
        return CUDNN_STATUS_SUCCESS;
      }
      // The TF32 engine first (as the card's heuristics rank it), then the plain one; one configuration where the graph has no TF32 convolution.
      std::vector<int64_t> indices;
      if (graph_has_tf32_conv(graph)) indices.push_back(kTf32Engine);
      indices.push_back(0);
      // With a result array the count is what was written, never more than was asked for (PyTorch's cudnn-frontend asks for one result and sizes its
      // list by the count: two for one asked left an empty entry and the convolution crashed). Without an array it is how many there are.
      if (count) *count = values ? std::min<int64_t>(requested, static_cast<int64_t>(indices.size())) : static_cast<int64_t>(indices.size());
      for (int64_t i = 0; i < requested && i < static_cast<int64_t>(indices.size()) && values; ++i) {
        Desc* cfg = nullptr;
        std::memcpy(&cfg, static_cast<char*>(values) + i * sizeof(void*), sizeof(void*));
        if (!live(cfg)) return CUDNN_STATUS_BAD_PARAM;
        cfg->type = CUDNN_BACKEND_ENGINECFG_DESCRIPTOR;
        cfg->attrs.clear();
        cfg->owned.clear();
        cfg->r36_card.reset();
        Desc* engine = make_engine(cfg, graph, indices[static_cast<size_t>(i)]);
        cfg->set(CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &engine);
        cfg->finalized = true;
      }
      return CUDNN_STATUS_SUCCESS;
    }
    case CUDNN_ATTR_ENGINECFG_ENGINE: {
      const Desc* engine = d->desc(CUDNN_ATTR_ENGINECFG_ENGINE);
      if (!engine) return CUDNN_STATUS_BAD_PARAM;
      if (count) *count = 1;
      if (requested >= 1 && values) {
        Desc* dst = nullptr;
        std::memcpy(&dst, values, sizeof(void*));
        if (!live(dst)) return CUDNN_STATUS_BAD_PARAM;
        dst->type = CUDNN_BACKEND_ENGINE_DESCRIPTOR;
        copy_into(dst, engine);
      }
      return CUDNN_STATUS_SUCCESS;
    }
    case CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG: {
      const Desc* cfg = d->desc(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG);
      if (!cfg) return CUDNN_STATUS_BAD_PARAM;
      if (count) *count = 1;
      if (requested >= 1 && values) {
        Desc* dst = nullptr;
        std::memcpy(&dst, values, sizeof(void*));
        if (!live(dst)) return CUDNN_STATUS_BAD_PARAM;
        dst->type = CUDNN_BACKEND_ENGINECFG_DESCRIPTOR;
        copy_into(dst, cfg);
      }
      return CUDNN_STATUS_SUCCESS;
    }
    case CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE:
    case CUDNN_ATTR_ENGINECFG_WORKSPACE_SIZE:
    case CUDNN_ATTR_ENGINECFG_SHARED_MEMORY_USED:
      return give_i64(0);  // computed on the host: no workspace
    // Engine 0 has no knobs, numerical notes or behaviour notes to report,
    // and a plan computes no intermediates.
    case CUDNN_ATTR_ENGINE_NUMERICAL_NOTE:
      if (!d->r36_card && d->i64(CUDNN_ATTR_ENGINE_GLOBAL_INDEX, -1) == kTf32Engine) {
        // The TF32 engine says so (as the A10G's do: note 0, TENSOR_CORE), and PyTorch's allow_tf32 = False filters on it.
        if (count) *count = 1;
        if (requested >= 1 && values) {
          const cudnnBackendNumericalNote_t note = CUDNN_NUMERICAL_NOTE_TENSOR_CORE;
          std::memcpy(values, &note, sizeof note);
        }
        return CUDNN_STATUS_SUCCESS;
      }
      if (!d->get(name)) return give_none();
      break;
    case CUDNN_ATTR_ENGINE_KNOB_INFO:
    case CUDNN_ATTR_ENGINE_BEHAVIOR_NOTE:
    case CUDNN_ATTR_ENGINE_LAYOUT_INFO:
    case CUDNN_ATTR_ENGINECFG_KNOB_CHOICES:
    case CUDNN_ATTR_EXECUTION_PLAN_COMPUTED_INTERMEDIATE_UIDS:
    case CUDNN_ATTR_EXECUTION_PLAN_RUN_ONLY_INTERMEDIATE_UIDS:
      if (!d->get(name)) return give_none();
      break;
    case CUDNN_ATTR_EXECUTION_PLAN_JSON_REPRESENTATION: {
      if (const std::string j = r36_plan_json(d); !j.empty()) {   // (round 36 part N6, patch 0178: a plan made from the card's configuration gives the card's own text)
        if (count) *count = static_cast<int64_t>(j.size());
        if (values && requested > 0) std::memcpy(values, j.data(), std::min<size_t>(static_cast<size_t>(requested), j.size()));
        return CUDNN_STATUS_SUCCESS;
      }
      const Desc* cfg = d->finalized ? d->desc(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG) : nullptr;
      if (!cfg) return CUDNN_STATUS_BAD_PARAM;
      const std::string text = plan_text(cfg);
      const size_t size = text.size() + 1;   // the count is that of a null-terminated string
      if (count) *count = static_cast<int64_t>(size);
      if (values && requested > 0) std::memcpy(values, text.c_str(), std::min(static_cast<size_t>(requested), size));
      return CUDNN_STATUS_SUCCESS;
    }
    default:
      break;
  }
  // Anything else: what the caller set, handed back.
  const Attr* a = d->get(name);
  if (!a) {
    if (trace() || !quiet())
      std::fprintf(stderr, "[vgpu] cudnnBackendGetAttribute: attribute %d of descriptor type %d is not answered\n",
                   name, d->type);
    return CUDNN_STATUS_NOT_SUPPORTED;
  }
  if (count) *count = a->count;
  if (values && requested > 0) {
    if (a->type == CUDNN_TYPE_BACKEND_DESCRIPTOR && type == CUDNN_TYPE_BACKEND_DESCRIPTOR) {
      // Descriptor-valued: copy each into the caller's own.
      for (int64_t i = 0; i < std::min(requested, a->count); ++i) {
        Desc* src = d->desc(name, static_cast<size_t>(i));
        Desc* dst = nullptr;
        std::memcpy(&dst, static_cast<uint8_t*>(values) + i * sizeof(void*), sizeof(void*));
        if (!src || !live(dst)) return CUDNN_STATUS_BAD_PARAM;
        dst->type = src->type;
        copy_into(dst, src);
      }
    } else {
      const size_t n = std::min<size_t>(static_cast<size_t>(requested) * elem_size(type), a->bytes.size());
      std::memcpy(values, a->bytes.data(), n);
    }
  }
  return CUDNN_STATUS_SUCCESS;
}

namespace {

// Checks a plan and its variant pack, and gives the operations to run and the
// device pointers the pack names.
cudnnStatus_t prepare_plan(const Desc* p, const Desc* v, std::vector<Op>* order, std::map<int64_t, void*>* ptrs) {
  if (!p->finalized || !v->finalized) return CUDNN_STATUS_BAD_PARAM;
  const Desc* cfg = p->desc(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG);
  const Desc* eng = cfg ? cfg->desc(CUDNN_ATTR_ENGINECFG_ENGINE) : nullptr;
  const Desc* graph = eng ? eng->desc(CUDNN_ATTR_ENGINE_OPERATION_GRAPH) : nullptr;
  if (!graph) return CUDNN_STATUS_BAD_PARAM;
  std::string why;
  if (!schedule(graph, order, &why)) return refuse("cudnnBackendExecute", why);
  if (eng->r36_card)   // (round 36 part N6, patch 0178)
    for (Op& o : *order) {
      o.r36_cfg = eng->r36_card->id;
      o.tf32 = eng->r36_card->tf32 && o.in.size() >= 2 && o.in[0].l.type == CUDNN_DATA_FLOAT && o.in[1].l.type == CUDNN_DATA_FLOAT;
    }
  else if (eng->i64(CUDNN_ATTR_ENGINE_GLOBAL_INDEX, -1) == kTf32Engine && vc::conv_tf32_available())
    for (Op& o : *order)
      if (o.kind == Kind::ConvFwd || o.kind == Kind::ConvData || o.kind == Kind::ConvFilter) o.tf32 = vc::conv_tf32_eligible(o.geom);
  if (const std::string gap = engine_gap(graph); !gap.empty()) return refuse("cudnnBackendExecute", "no engine for this graph: " + gap);
  // The variant pack: unique ids and the device pointers that go with them.
  const std::vector<int64_t> uids = v->i64s(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS);
  const Attr* ptr_attr = v->get(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS);
  if (!ptr_attr || static_cast<size_t>(ptr_attr->count) != uids.size()) return CUDNN_STATUS_BAD_PARAM;
  for (size_t i = 0; i < uids.size(); ++i) {
    void* ptr = nullptr;
    std::memcpy(&ptr, ptr_attr->bytes.data() + i * sizeof(void*), sizeof(void*));
    (*ptrs)[uids[i]] = ptr;
  }
  return CUDNN_STATUS_SUCCESS;
}

// Round 36 part R (patch 0153, VGPU_HOST_GPU_CONVHOT): a kept convolution at the pack's addresses. False: not this way (a pack that is not the plain one,
// a stream that is being captured, another TF32 answer): the caller goes the whole way, nothing was done.
bool r36_execute(cudnnHandle_t handle, const R36Conv& k, const Desc* v, cudnnStatus_t* st) {
  const Attr* ids = v->get(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS);
  const Attr* pts = v->get(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS);
  if (!ids || !pts || ids->type != CUDNN_TYPE_INT64 || ids->count != pts->count) return false;
  void* at[3] = {};
  for (int64_t i = 0; i < ids->count; ++i) {
    int64_t uid = 0;
    std::memcpy(&uid, ids->bytes.data() + i * 8, 8);
    for (int j = 0; j < 3; ++j)
      if (uid == k.uid[j]) std::memcpy(&at[j], pts->bytes.data() + i * static_cast<int64_t>(sizeof(void*)), sizeof(void*));   // (the last of a repeated id, as the map)
  }
  if (!at[0] || !at[1] || !at[2]) return false;
  if (k.tf32_engine && vc::conv_tf32_available() != k.tf32_device) return false;
  cudaStream_t stream = nullptr;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudnnGetStream(handle, &stream) == CUDNN_STATUS_SUCCESS && stream && cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
      cap != cudaStreamCaptureStatusNone)
    return false;
  vc::sync_handle(handle);
  R28Try r28;
  if (Runner::r36_conv_offer(r28, k, at)) return true;   // (*st: success)
  std::map<int64_t, void*> ptrs;   // (the host path, timed or compared by r28 as Runner::run_op's; the call is not offered twice)
  for (int j = 0; j < 3; ++j) ptrs[k.uid[j]] = at[j];
  Runner runner(handle, ptrs);
  *st = runner.run(k.order);
  return true;
}

}  // namespace

VGPU_EXPORT cudnnStatus_t cudnnBackendExecute(cudnnHandle_t handle, cudnnBackendDescriptor_t plan,
                                             cudnnBackendDescriptor_t pack) {
  if (!live(plan) || !live(pack)) return CUDNN_STATUS_BAD_PARAM;
  const auto* p = reinterpret_cast<const Desc*>(plan);
  const auto* v = reinterpret_cast<const Desc*>(pack);
  // Round 36 part R (patch 0153): a plan of one convolution that has been executed before.
  const bool r36_on = vgpu::hostgpu::r36ch::process_on() && r28_wanted(vgpu::hostgpu::kL2Conv);
  bool r36_make = false;
  if (r36_on && p->finalized && v->finalized) {
    std::shared_ptr<const R36Conv> kept;
    {
      std::lock_guard<std::mutex> l(g_mu);
      kept = p->r36_conv;
      r36_make = !p->r36_tried;
    }
    cudnnStatus_t st = CUDNN_STATUS_SUCCESS;
    if (kept && r36_execute(handle, *kept, v, &st)) return st;
  }
  std::vector<Op> order;
  std::map<int64_t, void*> ptrs;
  if (const cudnnStatus_t st = prepare_plan(p, v, &order, &ptrs); st != CUDNN_STATUS_SUCCESS) return st;
  // Inside a captured region the plan is recorded, not run: it executes at each
  // launch of the graph, over what the graph's kernels have produced by then
  // (computing now would read operands that do not exist yet, and the
  // synchronization it begins with is not allowed on a capturing stream). The
  // plan and the pack are copied, because the caller may destroy both once the
  // capture is over; the device pointers in the pack are read at launch.
  cudaStream_t stream = nullptr;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudnnGetStream(handle, &stream) == CUDNN_STATUS_SUCCESS && stream &&
      cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusActive) {
    std::shared_ptr<Desc> plan_copy = clone(p), pack_copy = clone(v);
    // (Round 37 part G, patch 0201, docs/fwspeed-r37.md: a replay waits for the simulator's work only, as sync_handle does outside a graph, and a plan
    // of one convolution is prepared at its first replay.)
    std::shared_ptr<R37GraphPlan> shared;
    if (vgpu::hostgpu::r37fw::parts().graph && r28_wanted(vgpu::hostgpu::kL2Conv)) {
      std::lock_guard<std::mutex> l(g_mu);
      auto* mine = reinterpret_cast<Desc*>(plan);
      if (!mine->r37_graph) mine->r37_graph = std::make_shared<R37GraphPlan>();
      shared = mine->r37_graph;
    }
    if (vgpu_record_host_op_if_capturing(stream, [plan_copy, pack_copy, stream, shared, r36_on] {
          if (shared && r36_on) {
            std::shared_ptr<const R36Conv> conv;
            {
              std::lock_guard<std::mutex> l(shared->mu);
              conv = shared->conv;
            }
            cudnnStatus_t st = CUDNN_STATUS_SUCCESS;
            if (conv) {
              vgpu_cudnn::sync_stream(stream);
              if (r36_execute(nullptr, *conv, pack_copy.get(), &st)) return;
            }
          }
          std::vector<Op> ops;
          std::map<int64_t, void*> device_ptrs;
          if (prepare_plan(plan_copy.get(), pack_copy.get(), &ops, &device_ptrs) != CUDNN_STATUS_SUCCESS) return;
          if (shared) vgpu_cudnn::sync_stream(stream);
          else cudaStreamSynchronize(stream);
          if (shared && r36_on) {
            std::lock_guard<std::mutex> l(shared->mu);
            if (!shared->tried) {
              const Desc* cfg = plan_copy->desc(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG);
              const Desc* eng = cfg ? cfg->desc(CUDNN_ATTR_ENGINECFG_ENGINE) : nullptr;
              shared->conv = Runner::r36_conv_make(ops, device_ptrs, eng && r36_engine_tf32(eng));
              shared->tried = true;
            }
          }
          Runner runner(nullptr, device_ptrs);
          runner.run(ops);
        }))
      return CUDNN_STATUS_SUCCESS;
  }
  if (r36_make) {
    const Desc* cfg = p->desc(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG);
    const Desc* eng = cfg ? cfg->desc(CUDNN_ATTR_ENGINECFG_ENGINE) : nullptr;
    auto made = Runner::r36_conv_make(order, ptrs, eng && r36_engine_tf32(eng));
    std::lock_guard<std::mutex> l(g_mu);
    auto* mine = reinterpret_cast<Desc*>(plan);
    if (!mine->r36_tried) mine->r36_conv = std::move(made), mine->r36_tried = true;
  }
  return execute_graph(handle, order, ptrs);
}

// cudnn-frontend references cudnnReorderFilterAndBias (for INT8x32 filters),
// so a program built with it needs the symbol to load. Weak: the classic
// API's own definition, where there is one, takes its place.
extern "C" __attribute__((visibility("default"), weak)) cudnnStatus_t cudnnReorderFilterAndBias(
    cudnnHandle_t, const cudnnFilterDescriptor_t, cudnnReorderType_t, const void*, void*, int, const void*, void*) {
  return vgpu_cudnn::fail(CUDNN_STATUS_NOT_SUPPORTED, "cudnnReorderFilterAndBias", "filter reordering is not supported");
}

// Recording a plan into a CUDA graph: this library computes on the host, so
// there are no kernels to record. NOT_SUPPORTED is what cuDNN answers for an
// engine without CUDA-graph support, and cudnn-frontend then executes the
// plan directly.
VGPU_EXPORT cudnnStatus_t cudnnBackendPopulateCudaGraph(cudnnHandle_t, cudnnBackendDescriptor_t, cudnnBackendDescriptor_t,
                                                       cudaGraph_t) {
  return refuse("cudnnBackendPopulateCudaGraph", "plans are computed on the host and cannot be recorded into a CUDA graph");
}
VGPU_EXPORT cudnnStatus_t cudnnBackendUpdateCudaGraph(cudnnHandle_t, cudnnBackendDescriptor_t, cudnnBackendDescriptor_t,
                                                     cudaGraph_t) {
  return refuse("cudnnBackendUpdateCudaGraph", "plans are computed on the host and cannot be recorded into a CUDA graph");
}
