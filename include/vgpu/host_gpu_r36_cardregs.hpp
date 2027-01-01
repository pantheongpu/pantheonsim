// Round 36 part P6 (patch 0179, docs/granitetext-r36.md): VGPU_HOST_GPU_CARDREGS=1, the occupancy questions answered with the register count the card's
// driver gives the kernel.
//
// A program can ask how many blocks of a kernel a multiprocessor holds (cudaOccupancyMaxActiveBlocksPerMultiprocessor, cuOccupancy*) and choose its launch
// by the answer. The answer follows from the registers a thread needs. For a kernel that comes as PTX the simulator estimates them from the text (the peak of
// live values), and ptxas does something else: 176 estimated against 148 for one of ggml's flash-attention kernels, so 2 blocks where the card says 3. ggml
// launches blocks * multiprocessors of them, each sums a part, and a second kernel adds the parts up: another count of blocks is another order of additions
// and other last bits than the native program's (granite3.1-moe:1b's text then differs where two tokens are nearly tied).
//
// With the switch on, in turbo mode, with a card of the simulated card's architecture: the first question about a kernel gives the driver the program's own
// PTX, cut to that kernel, and asks it for the register count (CU_FUNC_ATTRIBUTE_NUM_REGS). The kernel keeps it (EntryFn's cached analysis), so every later
// question, cudaFuncGetAttributes' numRegs included, uses it too. Nothing is launched from that module. Any failure leaves the estimate. The cost is a compile
// of one kernel by the driver (kept by the driver's own cache afterwards) and, in a program that had not used the card yet, the driver's start.
//
// On by default (r28_env); VGPU_HOST_GPU_CARDREGS=0 or VGPU_HOST_GPU_DEFAULTS=0 keeps the estimate. Exact mode, simple mode and a machine without a card keep the estimate.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_cold.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/ptx/ast.hpp"

namespace vgpu::hostgpu::r36cr {

inline bool on_with(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_CARDREGS", get);
  return v && v[0] == '1' && !v[1];
}
inline bool on() {
  static const bool o = on_with([](const char* n) -> const char* { return std::getenv(n); });
  return o;
}

// The text the driver compiles for the question: the module with `kernel` as its only entry, or the whole module when the cut does not read it. (What the
// kernels share through variables does not matter here, unlike for a card module that runs: this one is only asked about.)
inline std::string question_text(const std::string& module, const std::string& kernel, bool* cut = nullptr) {
  std::vector<r28cold::PtxFn> fns;
  std::string one;
  if (r28cold::list_functions(module, &fns)) one = r28cold::one_kernel(module, fns, kernel);
  if (cut) *cut = !one.empty();
  return one.empty() ? module : one;
}

// Is the driver's answer one the simulated card would give? Its architecture must be the card's; a kernel that comes as SASS carries its count already.
inline bool asks(bool sass, int card_sm, int simulated_sm) { return !sass && card_sm > 0 && card_sm == simulated_sm; }

// The kernel's register count is `regs` from now on (exec::kernel_resources reads it). False for a count no kernel has.
inline bool take(const ptx::EntryFn& fn, int regs) {
  if (regs <= 0 || regs > 255) return false;
  fn.cached_regs_per_thread = static_cast<uint32_t>(regs);
  fn.regs_analyzed = true;
  return true;
}

}  // namespace vgpu::hostgpu::r36cr
