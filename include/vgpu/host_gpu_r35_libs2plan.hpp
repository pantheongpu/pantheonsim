// Round 35 part C (docs/triton-r35.md): VGPU_HOST_GPU_LIBS2_PLAN, a cuDNN backend execution plan kept per convolution shape for LIBS2's card calls
// (src/runtime/host_gpu_r35_libs2plan_members.inc).
//
// LIBS2 (round 28 part Q) runs a shim's convolution on the card's cuDNN through the legacy API (cudnnConvolutionForward): descriptors and algorithm are
// kept per shape, but cuDNN 9 builds an execution plan inside every legacy call (its engine heuristics, operation graph and tensor descriptors). A
// torch.compile resnet18 forward on the A10G spent ~2 ms of host time per call there (24.5% of the process's samples; native PyTorch keeps its plans).
// With the switch on, a forward convolution with beta 0 and two spatial dimensions gets, on its second call of a shape, a backend operation graph,
// heuristic mode A's engine configurations, and an execution plan for each until one gives the legacy call's output bit for bit (the legacy call
// runs that time, its output is the call's result; the candidates write to scratch). That plan is then kept: every later call of the shape is a
// variant pack and cudnnBackendExecute. No candidate equal to the legacy bits, a refusal, or an execute error: the shape stays on the legacy call.
// "1" (in 0090's list, read through r28_env) on; "0" or VGPU_HOST_GPU_DEFAULTS=0 off.
//
// Here: the switch, the rules without the card (which calls may use a plan, the filter's strides from its format, the alignment a plan promises).
#pragma once

#include <cstdint>
#include <cstdlib>

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r36_convhot.hpp"   // (round 36 part R, patch 0153)
#include "vgpu/host_gpu_r36_train.hpp"     // (round 36 part D4, patch 0167)
#include "vgpu/host_gpu_r36_convplan.hpp"  // (round 36 part N6, patch 0178)

namespace vgpu::hostgpu::r35lp {

inline bool parse(const char* v) { return v && v[0] == '1' && !v[1]; }
inline bool switch_with(const char* (*get)(const char*)) { return parse(r28_env_with("VGPU_HOST_GPU_LIBS2_PLAN", get)); }
inline bool process_on() {
  static const bool on = switch_with([](const char* n) -> const char* { return std::getenv(n); });
  return on;
}

// cuDNN backend enum values (cudnn_graph.h of cuDNN 9; this file is built without cuDNN's headers, as the rest of LIBS2).
enum : int {
  kTensorDesc = 17, kConvDesc = 1, kConvFwdOp = 10, kOpGraph = 15, kEngineHeur = 4, kEngineCfg = 3, kPlanDesc = 5, kVariantPack = 16,
  kTypeHandle = 0, kTypeDataType = 1, kTypeInt64 = 3, kTypeFloat = 4, kTypeDouble = 5, kTypeVoidPtr = 6, kTypeConvMode = 7, kTypeHeurMode = 8,
  kTypeDescriptor = 15,
  kAttrConvCompType = 100, kAttrConvMode = 101, kAttrConvDilations = 102, kAttrConvStrides = 103, kAttrConvPostPad = 104, kAttrConvPrePad = 105,
  kAttrConvSpatialDims = 106, kAttrHeurMode = 200, kAttrHeurGraph = 201, kAttrHeurResults = 202, kAttrPlanHandle = 400, kAttrPlanEngineCfg = 401,
  kAttrPlanWorkspace = 402, kAttrFwdAlpha = 700, kAttrFwdBeta = 701, kAttrFwdConv = 702, kAttrFwdW = 703, kAttrFwdX = 704, kAttrFwdY = 705,
  kAttrGraphHandle = 800, kAttrGraphOps = 801, kAttrTensorAlign = 900, kAttrTensorType = 901, kAttrTensorDims = 902, kAttrTensorStrides = 903,
  kAttrTensorUid = 906, kAttrVpUids = 1000, kAttrVpPtrs = 1001, kAttrVpWorkspace = 1003, kHeurModeA = 3,
};

// Whether a convolution call may use a kept plan: forward (op 0 of LIBS2's convolutions), beta 0 (the candidates are compared on a fresh output),
// two spatial dimensions, and 16-, 32- or 64-bit float tensors of one type.
inline bool eligible(bool forward, double beta, int spatial, int32_t tx, int32_t tw, int32_t ty, bool float_type) {
  return forward && beta == 0.0 && spatial == 2 && tx == tw && tw == ty && float_type;
}

// The filter's strides (K, C/G, H, W) as its legacy format lays it out: 0 NCHW, 1 NHWC. False for another format or rank.
inline bool filter_strides(int fmt, int rank, const int64_t* dims, int64_t* strides) {
  if (rank != 4) return false;
  const int64_t c = dims[1], h = dims[2], w = dims[3];
  if (fmt == 0) {
    strides[3] = 1, strides[2] = w, strides[1] = h * w, strides[0] = c * h * w;
    return true;
  }
  if (fmt == 1) {
    strides[1] = 1, strides[3] = c, strides[2] = w * c, strides[0] = h * w * c;
    return true;
  }
  return false;
}

// The alignment a plan is built for (and promises): 16 bytes when every address is 16-byte aligned, else the element size. A later call whose
// addresses do not meet its plan's alignment runs the legacy call.
inline int64_t alignment(uint64_t x, uint64_t w, uint64_t y, int64_t elem) { return ((x | w | y) & 15) == 0 ? 16 : elem; }
inline bool meets(uint64_t x, uint64_t w, uint64_t y, int64_t align) { return align > 0 && ((x | w | y) % static_cast<uint64_t>(align)) == 0; }

}  // namespace vgpu::hostgpu::r35lp
