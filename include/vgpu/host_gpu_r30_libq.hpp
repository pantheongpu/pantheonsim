// Host-GPU turbo mode, round 30 part F (patch 0105, docs/torchk-r30.md): a library call on the card's cuBLAS / cuBLASLt that leaves its results on the
// card is queued behind the program's launches, as a launch or patch 0060's held product is, instead of waiting for the card twice.
//
// Why: with VGPU_HOST_GPU_TORCHK (on by default since patch 0090) the cuBLAS products of a program whose memory the card holds card-first no longer
// step aside to 0060's held product (gemm_card_held, queued on the card's stream since patch 0071) but go to 0061's library call (lib_call), and
// lib_call waited for the card before the call (settle: cuCtxSynchronize of the queued launches) and after it (cuCtxSynchronize of the library's
// kernels). mini-B's decode made 12,207 such calls in a run (18,025 settles against 6,263 with TORCHK off) and decoded at 15.0 against 18.0 tok/s.
// Under patch 0079's settle by operands (VGPU_HOST_GPU_SETTLE2, a "narrow" call) nothing comes back to the simulator from such a call (every written
// region stays on the card) and nothing it reads was left in flight by the host, so neither wait is needed: the card's stream orders the library's
// kernels after the launches before it and before the launches after it (the launches, 0060's products and the card's libraries all use the
// context's null stream), and the next access that reads the card (a pull, the program's own synchronize) waits for it, as for a queued launch.
//
// With VGPU_HOST_GPU_LIBQ=1 (default off; read through r28_env), a 0061 call (cuBLAS or cuBLASLt products, not the triangular solves of patch 0092)
// is queued when all of these hold:
//   * the call is narrow (SETTLE2 on and the card alone held memory when it came) and not a verify call (VGPU_HOST_GPU_LIBS_VERIFY: the shim
//     compares the card's result with its own, so the result comes back);
//   * patch 0071's launch queue would queue a product now (r28q::product_queued: LAUNCHQ on, patch 0062's batching on (VGPU_HOST_GPU_BATCH, the
//     default), not a verify run, one simulated device: with several, each waits for its own launches).
// Before such a call the queued launches are waited for only when their write map is due (as gemm_card_held does: r28q::product_settles_first).
// The call's kernel time is then not known: the measured rule is not given a card sample for it (it is not asked for such calls under TORCHK anyway).
// An error of the library's kernels is the next settle's, as a queued launch's is ("failed on the card after its launch had returned").
// Patch 0073's calls (Runtime::lib2_call: cuDNN convolutions and normalizations, cuFFT transforms) are queued the same way under the same switch
// (VGPU_HOST_GPU_LIBQ_LIB2, on unless "0" while LIBQ is on): ResNet-50's 640 cuDNN calls a run waited twice each as mini-B's products did. Not cuSOLVER and
// cuSPARSE (their runs read results back for their own use: info, sizes). The library workspace patch 0073 grows waits for the queue before the old one is
// freed. And the cuDNN shim's own wait before each call (sync_handle: cudaStreamSynchronize of the handle's stream, which waited for the card too, 2,463
// waits in a ResNet-50 run on the L4) waits only for the simulator's work on the stream (vgpu_turbo_stream_wait_sim_v1): the call on the card is queued
// behind the launches, and a host path reads what the card holds through the gate, which waits for the card.
// No driver in this file: unit tested (tests/unit/test_turbo_libq_r30.cpp).
#pragma once

#include <cstdint>

#include "vgpu/host_gpu_r26_libs.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r28_libs2.hpp"

namespace vgpu::hostgpu {

struct R30LibqSwitches {
  bool on = false;    // VGPU_HOST_GPU_LIBQ (default 0)
  bool lib2 = true;   // VGPU_HOST_GPU_LIBQ_LIB2: patch 0073's cuDNN / cuFFT calls too (0: only 0061's products)
};
inline R30LibqSwitches r30libq_switches(const char* (*get)(const char*)) {
  R30LibqSwitches s;
  s.on = lib_env_flag(r28_env_with("VGPU_HOST_GPU_LIBQ", get), false);
  s.lib2 = lib_env_flag(get("VGPU_HOST_GPU_LIBQ_LIB2"), true);
  return s;
}

// Whether lib_call queues this call: `kind` is LibCall::kind, `narrow` the settle's (patch 0079) state after its enter, `lib_verify` 0061's verify
// switch, `product_queued` r28q::product_queued's answer for now.
inline bool r30libq_queues(const R30LibqSwitches& s, int32_t kind, bool narrow, bool lib_verify, bool product_queued) {
  return s.on && (kind == LibCall::kGemm || kind == LibCall::kLt) && narrow && !lib_verify && product_queued;
}

// The same for a call of patch 0073's family `family` (Lib2Family).
inline bool r30libq_queues_lib2(const R30LibqSwitches& s, int32_t family, bool narrow, bool lib_verify, bool product_queued) {
  return s.on && s.lib2 && (family == kL2Conv || family == kL2Norm || family == kL2Fft || family == kL2Dnn) && narrow && !lib_verify && product_queued;
}

struct R30LibqStats {
  uint64_t queued = 0;          // library calls queued (not waited for)
  uint64_t queued2 = 0;         // of them, patch 0073's calls
  uint64_t waited = 0;          // library calls waited for as before (the switch on)
  uint64_t settles_skipped = 0; // waits for the queued launches not made before a queued call
  uint64_t map_settles = 0;     // waits made because a write map was due
};

}  // namespace vgpu::hostgpu
