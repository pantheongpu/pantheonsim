// Round 35 part C (docs/triton-r35.md): VGPU_HOST_GPU_LIBS2_PLAN (vgpu/host_gpu_r35_libs2plan.hpp), a cuDNN backend plan kept per forward
// convolution shape. Without the card: the switch's values, which calls may use a plan, the filter's strides from its legacy format, the alignment
// a plan is built for, and the cuDNN 9 enum values the plan code uses (cudnn_graph.h; this tree is built without cuDNN's headers).
#include <map>
#include <string>

#include "vgpu/host_gpu_r35_libs2plan.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
}  // namespace

VTEST(libs2plan_switch) {
  g_env.clear();
  VCHECK(r35lp::switch_with(env) == r28_default_on("VGPU_HOST_GPU_LIBS2_PLAN"));
  g_env["VGPU_HOST_GPU_LIBS2_PLAN"] = "1";
  VCHECK(r35lp::switch_with(env));
  g_env["VGPU_HOST_GPU_LIBS2_PLAN"] = "0";
  VCHECK(!r35lp::switch_with(env));
  g_env["VGPU_HOST_GPU_LIBS2_PLAN"] = "1";
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "0";
  VCHECK(r35lp::switch_with(env));   // (set by hand: DEFAULTS=0 turns off only the defaults)
  g_env.erase("VGPU_HOST_GPU_LIBS2_PLAN");
  VCHECK(!r35lp::switch_with(env));
}

VTEST(libs2plan_eligible) {
  VCHECK(r35lp::eligible(true, 0.0, 2, 0, 0, 0, true));
  VCHECK(!r35lp::eligible(false, 0.0, 2, 0, 0, 0, true));   // backward data / filter: the legacy call
  VCHECK(!r35lp::eligible(true, 1.0, 2, 0, 0, 0, true));    // beta != 0 (accumulating into y)
  VCHECK(!r35lp::eligible(true, 0.0, 1, 0, 0, 0, true));    // 1-D and 3-D
  VCHECK(!r35lp::eligible(true, 0.0, 3, 0, 0, 0, true));
  VCHECK(!r35lp::eligible(true, 0.0, 2, 2, 0, 0, true));    // mixed types
  VCHECK(!r35lp::eligible(true, 0.0, 2, 3, 3, 3, false));   // int8
}

VTEST(libs2plan_filter_strides) {
  const int64_t dims[4] = {64, 3, 7, 5};   // K, C, H, W
  int64_t s[4] = {};
  VCHECK(r35lp::filter_strides(0, 4, dims, s));   // NCHW
  VCHECK(s[0] == 105 && s[1] == 35 && s[2] == 5 && s[3] == 1);
  VCHECK(r35lp::filter_strides(1, 4, dims, s));   // NHWC
  VCHECK(s[0] == 105 && s[1] == 1 && s[2] == 15 && s[3] == 3);
  VCHECK(!r35lp::filter_strides(2, 4, dims, s));
  VCHECK(!r35lp::filter_strides(0, 5, dims, s));
}

VTEST(libs2plan_alignment) {
  VCHECK(r35lp::alignment(0x1000, 0x2000, 0x3000, 4) == 16);
  VCHECK(r35lp::alignment(0x1000, 0x2004, 0x3000, 4) == 4);
  VCHECK(r35lp::alignment(0x1002, 0x2000, 0x3000, 2) == 2);
  VCHECK(r35lp::meets(0x1000, 0x2000, 0x3010, 16));
  VCHECK(!r35lp::meets(0x1000, 0x2004, 0x3000, 16));
  VCHECK(r35lp::meets(0x1000, 0x2004, 0x3000, 4));
  VCHECK(!r35lp::meets(0x1000, 0x2000, 0x3000, 0));
}

VTEST(libs2plan_cudnn_enums) {   // (cudnn_graph.h of cuDNN 9.24)
  VCHECK(r35lp::kTensorDesc == 17 && r35lp::kConvDesc == 1 && r35lp::kConvFwdOp == 10 && r35lp::kOpGraph == 15 && r35lp::kEngineHeur == 4);
  VCHECK(r35lp::kEngineCfg == 3 && r35lp::kPlanDesc == 5 && r35lp::kVariantPack == 16);
  VCHECK(r35lp::kTypeHandle == 0 && r35lp::kTypeDataType == 1 && r35lp::kTypeInt64 == 3 && r35lp::kTypeFloat == 4 && r35lp::kTypeDouble == 5);
  VCHECK(r35lp::kTypeVoidPtr == 6 && r35lp::kTypeConvMode == 7 && r35lp::kTypeHeurMode == 8 && r35lp::kTypeDescriptor == 15);
  VCHECK(r35lp::kAttrConvCompType == 100 && r35lp::kAttrConvSpatialDims == 106 && r35lp::kAttrHeurResults == 202 && r35lp::kAttrPlanWorkspace == 402);
  VCHECK(r35lp::kAttrFwdY == 705 && r35lp::kAttrGraphOps == 801 && r35lp::kAttrTensorUid == 906 && r35lp::kAttrVpWorkspace == 1003 && r35lp::kHeurModeA == 3);
}

VTEST_MAIN
