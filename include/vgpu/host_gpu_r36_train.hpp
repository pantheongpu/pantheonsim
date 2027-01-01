// Round 36 part D4 (docs/train-r36.md, patch 0167): VGPU_HOST_GPU_TRAIN, the library calls of a training step's backward pass on the card.
//
// LIBS2 (round 28 part Q) gave cuDNN's convolutions and batch normalization to the card's own library, but not batch normalization's backward pass: the
// host computed it, so every one of them pulled x and dy from the card and pushed dx back. And LIBS2_PLAN keeps a backend plan only for forward
// convolutions: a backward one pays the legacy call's plan building every time. With the switch on:
//   - cudnnBatchNormalizationBackward (and the Ex form without a fused operation) is offered to the card like the forward pass (VGPU_HOST_GPU_TRAIN_BN);
//   - LIBS2_PLAN's kept plans also serve backward data and backward filter convolutions, by the same rule: only a plan that writes the legacy call's
//     bytes is kept (VGPU_HOST_GPU_TRAIN_PLAN).
// OFF unless VGPU_HOST_GPU_TRAIN=1; the two sub-switches are on with it unless "0" (to measure one alone).
//
// Here: the switches and what the calls read and write, without cuDNN (unit test tests/unit/test_turbo_train_r36.cpp).
#pragma once

#include <cstdint>
#include <cstdlib>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r36tr {

struct Switches {
  bool bn = false, plan = false;
};
inline Switches switches_with(const char* (*get)(const char*)) {
  const auto is = [&](const char* n, char c) {
    const char* v = r28_env_with(n, get);
    return v && v[0] == c && !v[1];
  };
  Switches s;
  if (!is("VGPU_HOST_GPU_TRAIN", '1')) return s;
  s.bn = !is("VGPU_HOST_GPU_TRAIN_BN", '0');
  s.plan = !is("VGPU_HOST_GPU_TRAIN_PLAN", '0');
  return s;
}
inline const Switches& process() {
  static const Switches s = switches_with([](const char* n) -> const char* { return std::getenv(n); });
  return s;
}
inline bool bn_on() { return process().bn; }
inline bool plan_on() { return process().plan; }

// Batch normalization's backward pass, tensors {x, dy, dx, scale, dscale, dbias, save_mean, save_inv_var} (bit k: tensor k). A result is read only when a
// beta blends it.
inline constexpr uint32_t kBnWrites = 0x4u | 0x10u | 0x20u;
inline uint32_t bn_reads(double beta, double beta_param) {
  return 0x1u | 0x2u | 0x8u | 0x40u | 0x80u | (beta != 0.0 ? 0x4u : 0u) | (beta_param != 0.0 ? 0x30u : 0u);
}

// A convolution's operation in cuDNN 9's backend API (cudnn_graph.h; this file is built without cuDNN's headers): the operation descriptor's type and its
// attributes. t[k] is the attribute of LIBS2's tensor k: {x, w, y} (forward, op 1), {dy, w, dx} (backward data, op 2), {x, dy, dw} (backward filter, op 3).
struct ConvOp {
  int type, alpha, beta, conv, t[3];
};
inline ConvOp conv_op(int lib2_op) {
  if (lib2_op == 2) return {12, 706, 707, 708, {711, 709, 710}};
  if (lib2_op == 3) return {11, 712, 713, 714, {716, 717, 715}};
  return {10, 700, 701, 702, {704, 703, 705}};
}

}  // namespace vgpu::hostgpu::r36tr
