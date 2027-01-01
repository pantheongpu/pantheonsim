// Round 36 part D4 (docs/train-r36.md, patch 0167): VGPU_HOST_GPU_TRAIN (vgpu/host_gpu_r36_train.hpp) without the card: the switches, what a backward batch
// normalization reads and writes, the backend attributes of the three convolutions, and which convolutions may use a kept plan.
#include <map>
#include <string>

#include "vgpu/host_gpu_r28_libs2.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
Lib2Call bn_call(double beta, double beta_param, bool saved) {
  Lib2Call c;
  c.family = kL2Norm;
  c.op = kL2BnBackward;
  for (int k = 0; k < 8; ++k) c.t.push_back(k >= 6 && !saved ? Lib2Tensor{} : lib2_span(0x10000u * (k + 1), kLibF32, k < 3 ? 4096 : 16));
  c.i = {1};
  c.d = {1.0, beta, 1e-5, 1.0, beta_param};
  lib2_regions(c, r36tr::bn_reads(beta, beta_param), r36tr::kBnWrites);
  return c;
}
}  // namespace

VTEST(train_switches) {
  g_env.clear();
  const bool dflt = r28_default_on("VGPU_HOST_GPU_TRAIN");
  VCHECK(r36tr::switches_with(env).bn == dflt && r36tr::switches_with(env).plan == dflt);
  g_env["VGPU_HOST_GPU_TRAIN"] = "1";
  VCHECK(r36tr::switches_with(env).bn && r36tr::switches_with(env).plan);
  g_env["VGPU_HOST_GPU_TRAIN_BN"] = "0";
  VCHECK(!r36tr::switches_with(env).bn && r36tr::switches_with(env).plan);
  g_env["VGPU_HOST_GPU_TRAIN_PLAN"] = "0";
  VCHECK(!r36tr::switches_with(env).plan);
  g_env = {{"VGPU_HOST_GPU_TRAIN", "0"}, {"VGPU_HOST_GPU_TRAIN_BN", "1"}, {"VGPU_HOST_GPU_TRAIN_PLAN", "1"}};
  VCHECK(!r36tr::switches_with(env).bn && !r36tr::switches_with(env).plan);   // (a sub-switch turns nothing on alone)
  g_env = {{"VGPU_HOST_GPU_DEFAULTS", "0"}};
  VCHECK(!r36tr::switches_with(env).bn && !r36tr::switches_with(env).plan);
}

VTEST(train_bn_regions) {
  const Lib2Call c = bn_call(0.0, 0.0, true);
  VCHECK(c.regions.size() == 8);
  for (size_t k = 0; k < 8 && k < c.regions.size(); ++k) {
    const bool result = k == 2 || k == 4 || k == 5;
    VCHECK(c.regions[k].write == result);
    VCHECK(c.regions[k].read == !result);   // (beta 0: a result is not pushed)
  }
  const Lib2Call b = bn_call(1.0, 1.0, true);
  VCHECK(b.regions.size() == 8 && b.regions[2].read && b.regions[4].read && b.regions[5].read);
  VCHECK(bn_call(0.0, 0.0, false).regions.size() == 6);   // (no saved statistics)
}

VTEST(train_bn_key_is_its_own) {   // the forward pass has as many tensors: only the operation tells the two plans apart
  Lib2Call a = bn_call(0.0, 0.0, true), b = a;
  b.op = kL2BnTraining;
  VCHECK(lib2_plan_key(a) != lib2_plan_key(b));
  b = bn_call(0.0, 0.0, false);
  VCHECK(lib2_plan_key(a) != lib2_plan_key(b));
}

VTEST(train_conv_ops) {
  const r36tr::ConvOp f = r36tr::conv_op(kL2ConvFwd), d = r36tr::conv_op(kL2ConvData), w = r36tr::conv_op(kL2ConvFilter);
  VCHECK(f.type == r35lp::kConvFwdOp && f.conv == r35lp::kAttrFwdConv && f.alpha == r35lp::kAttrFwdAlpha && f.beta == r35lp::kAttrFwdBeta);
  VCHECK(f.t[0] == r35lp::kAttrFwdX && f.t[1] == r35lp::kAttrFwdW && f.t[2] == r35lp::kAttrFwdY);
  // cudnn_graph.h of cuDNN 9: CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR 11, _BACKWARD_DATA_ 12
  VCHECK(d.type == 12 && d.t[0] == 711 && d.t[1] == 709 && d.t[2] == 710);   // DY, W, DX
  VCHECK(w.type == 11 && w.t[0] == 716 && w.t[1] == 717 && w.t[2] == 715);   // X, DY, DW
}

VTEST_MAIN
