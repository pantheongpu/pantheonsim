// Host-GPU mode, the part that talks to the machine's real driver (docs/perf-design/09-host-gpu-spike.md). Off unless the program
// runs with VGPU_HOST_GPU=exact or =turbo (docs/perf-design/12-host-gpu-turbo.md); the decisions are in vgpu/host_gpu.hpp.
#pragma once

#include <atomic>
#include <cstdint>
#include <vector>

#include "vgpu/host_gpu_r36_launchpath.hpp"   // (patch 0184)
#include "vgpu/error.hpp"
#include "vgpu/exec/launch.hpp"
#include "vgpu/host_gpu.hpp"
#include "vgpu/host_gpu_cardops.hpp"
#include "vgpu/host_gpu_r26_libs.hpp"
#include "vgpu/host_gpu_r28_libs2.hpp"
#include "vgpu/host_gpu_resident.hpp"
#include "vgpu/host_gpu_tol.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/profile.hpp"
#include "vgpu/ptx/ast.hpp"

namespace vgpu::hostgpu {

// (round 37 part I, patch 0211) Kernels of this process that ended with an error a card ends the context for (a bad address, a trap, a failed assert, ...), or that
// failed on the card when it held the only copy of the data. Not counted: a launch refused before it ran.
std::atomic<uint64_t>& kernel_faults();
void note_launch_error(const Error& e);

struct Stats {
  uint64_t offloaded = 0, simulated = 0;
  uint64_t refused_kernel = 0, refused_size = 0, refused_launch = 0, failed = 0;
  // VGPU_HOST_GPU_VERIFY: launches run on both, by whether the kernel passed the exact scan and whether the bytes were equal.
  uint64_t pushed_bytes = 0, pulled_bytes = 0;   // moved to and from the card
  uint64_t same_exact_set = 0, differ_exact_set = 0, same_other = 0, differ_other = 0;
  // The machine-readable lines (host_gpu_turbo:, host_gpu_refusals:). `card_runs` counts every launch that ran on the card, the ones a verify run
  // repeats in the simulator included; the seconds are wall time of the card path (copies, launch, wait) and of the simulator's launches.
  uint64_t card_runs = 0;
  double card_seconds = 0, sim_seconds = 0;
  // Launches kept in the simulator for their kernel's code, by why (vgpu/host_gpu.hpp TurboRefusal); `refused_exact` is exact mode's count of
  // launches whose kernel turbo mode would admit with its default switches.
  uint64_t refused_never = 0, refused_atomics = 0, refused_off = 0, refused_exact = 0;
  // Turbo mode (docs/perf-design/12-host-gpu-turbo.md "Turbo fit"): launches kept in the simulator because no image of their module runs on the card
  // (or the card's image cannot be given the simulator's variables), and because the launch does not fit the card.
  uint64_t refused_image = 0, refused_fit = 0;
  uint64_t retargeted = 0, retarget_refused = 0;   // modules of plain sm_90 PTX the driver compiled for an older card (loaded), and ones the scan refused for a form that card lacks
  TolReport tol;   // turbo mode's verify: every compared launch
  // Sampled launches (vgpu/host_gpu.hpp "The first blocks of a launch, timed"): how many, how many of them the card then ran (`sample_sent`, also
  // in `offloaded`), how many copies did not answer in time, and what the samples cost the process in wall seconds (the fork and the wait).
  uint64_t sampled = 0, sample_sent = 0, sample_timeouts = 0;
  uint64_t sample_after_driver = 0;   // samples made with the driver up (Round sp76; 0 with VGPU_HOST_GPU_SAMPLE_STARTED=0, where sample_plan refuses them)
  double sample_seconds = 0;
  // Launches the card ran because the card held the live memory (vgpu/host_gpu.hpp streak_offload, Round sp65; also in `offloaded`), and the bytes
  // only the card held at those launches: what the simulator would have pulled back first had it run them.
  uint64_t streak_sent = 0, streak_card_only_bytes = 0;
};

// Whether VGPU_HOST_GPU is turbo: the loaders of the shim keep every image of a fatbin only then (nvidia/src/fatbin_sass.cpp).
bool turbo_selected();

// The shim's __cudaRegisterFatBinary tells the mode about each fatbin the program registers (before main): with VGPU_HOST_GPU_HISTORY set they are hashed into the program's
// identity (docs/perf-design/12-host-gpu-turbo.md section 17). Does nothing without it.
void note_program_image(const void* fatbin_wrapper);

// The forked copies of sampled launches (runtime.cpp): reaps the ones that have ended, waits for the rest when asked. Returns how many were
// still running.
size_t sample_copies_reap(bool wait);

class Runtime {
 public:
  // The runtime for a device's launches, or null when the mode is off or could not be started (said once on stderr unless
  // VGPU_QUIET). Exact mode serves only device 0 of the simulated machine (its window is the one reserved on the card). Turbo mode serves every simulated device
  // for which the machine has a card, each on its own (docs/perf-design/12-host-gpu-turbo.md section 17); `physical` is the device's slot (its window), -1: the ordinal.
  static Runtime* for_device(const DeviceProfile& profile, int ordinal, int physical = -1);
  // Turbo mode with VGPU_HOST_GPU_FIT=1 (every fitting launch goes to the card, so the card is going to be needed): starts the real driver on its helper thread when the simulated
  // device is created, so that its 0.15 to 0.35 s overlap the program's own set-up (reading input, allocating, copying) instead of delaying the first launch. Returns at once; the
  // first launch still waits for it (to the same 10 s deadline). Does nothing in exact mode, with VGPU_HOST_GPU_FIT=0, or with VGPU_HOST_GPU_PRESTART=0.
  // Whether this is turbo mode: the simulator then makes the launch checks of the simulated profile (Device::check_launch) before the card is asked, as a launch it runs itself would.
  bool turbo() const;
  // (patch 0248, vgpu/exec/oll40_card.hpp) Turbo mode, and the card has not been found unusable: what the simulator runs then counts for the card's rules.
  bool card_in_use() const;
  static void prestart(const DeviceProfile& profile, int ordinal, int physical = -1);
  // Round 36 part P6 (patch 0179, VGPU_HOST_GPU_CARDREGS=1, vgpu/host_gpu_r36_cardregs.hpp): before an occupancy question about `fn` is answered. A PTX kernel's
  // register count is taken from the card's driver once and kept in `fn`; nothing happens with the switch off, in exact mode or without a card.
  static void card_registers(const DeviceProfile& profile, int ordinal, int physical, const ptx::EntryFn& fn);

  // Runs the launch on the card if it is eligible and worth it, and returns true; false leaves the launch to the simulator, with
  // the simulator's memory untouched. `sim_seconds`: how long the simulator took for a launch it did run (feeds the estimate).
  // `syms` (round 17): the addresses of the kernel's module's variables, by name; a PTX module the card reads them through needs them.
  // Round 23 (docs/card-rows.md): try_launch would keep this launch at once, as the early policy kept it before (nothing is counted). runtime.cpp then
  // leaves the launch's checks to the simulator, which makes them anyway.
  bool keeps_at_once(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args);
  // Round 36 part M5 (patch 0177, docs/torchdec-r36.md): a prepared launch by the short path; false: call try_launch as before.
  bool try_repeat(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                  const exec::SymbolTable* syms);
  // Round 36 part U7, patch 0184 (docs/launchpath-r36.md): the card's half of a launch site, filled after an ordinary launch, and a launch of it.
  bool learn_site(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, r36lp::CardSite* c);
  r36lp::Sent try_site(r36lp::Site& s, void** args, MemoryManager& mem);
  bool try_launch(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args,
                  MemoryManager& mem, const exec::SymbolTable* syms = nullptr);
  // Round 15 (docs/ergo-card.md): a half or bfloat16 product of the cuBLAS shim (vgpu/host_gpu_resident.hpp GemmCall) on the card, when turbo's policy is on,
  // the machine can watch writes and the product is worth the card. True: C holds the result in the simulator's memory. False: nothing was changed.
  bool card_gemm(MemoryManager& mem, const GemmCall& g);
  // Round 17 (docs/ergo-cardops.md): attention or the sums of a product for a library shim (vgpu/host_gpu_cardops.hpp CardOp). True: op.out holds the result.
  // False: nothing was changed.
  bool card_op(MemoryManager& mem, const CardOp& op);
  // Round 18 (patch 0036, docs/card-rule.md): what a shim's host path took for work the card was offered and did not take (path: vgpu/host_gpu_rates.hpp RatePath).
  void note_host(int path, int64_t rows, double work, double seconds);
  // Round 26 part D (patch 0061, docs/card-libs-r26.md): a library shim's call (vgpu/host_gpu_r26_libs.hpp LibCall) on the card's own cuBLAS / cuBLASLt.
  // 1: done, the results are in the simulator's memory. 0: the measured rule keeps it on the host (lib_done gets the host's time). 2: verify (the card computed
  // it; the shim computes it too and lib_done compares). -1: refused, nothing was changed.
  int lib_call(MemoryManager& mem, const LibCall& c);
  void lib_done(MemoryManager& mem, int code, int path, int64_t rows, double work, double seconds);
  // Round 28 part Q (patch 0073, docs/libs2-r28.md): the same for a cuDNN / cuFFT / cuSOLVER / cuSPARSE call (vgpu/host_gpu_r28_libs2.hpp Lib2Call).
  int lib2_call(MemoryManager& mem, const Lib2Call& c);
  // Round 36 part N6 (patch 0178, vgpu/host_gpu_r36_convplan.hpp): the card's engine configurations for a program's heuristics query (`q`), or, without one, the
  // plan of configuration `plan` (0 there, over 0 cuDNN's status, -1 none).
  int lib2_engines(MemoryManager& mem, r36cp::Query* q, int64_t plan);
  void lib2_done(MemoryManager& mem, int code, int family, int64_t rows, double work, double seconds);
  // Round 26 (docs/card-home-r26.md): the program waits for the device: launches queued on the card end, and their write map is read (settle). Throws as
  // settle does when one failed.
  void settle_queue();
  // Round 37 part G (patch 0201, docs/fwspeed-r37.md): the program records an event that can be timed: recorded on the card too, behind the queued launches. Gives
  // a ticket (`ticket`: the event's one from before, 0 none; 0 back: not on the card); *spinning: XLA's delay kernel holds the queue, so nobody may wait now.
  int64_t card_stamp(int64_t ticket, bool* spinning);
  void card_unstamp(int64_t ticket);
  bool card_elapsed(int64_t a, int64_t b, float* ms);   // the card driver's cuEventElapsedTime; false: no answer
  // Patch 0193 (docs/modkey-r36.md): the program unloaded a module: its keys (vgpu/turbo_modkey.hpp) in the tables of the card's side, either may be null.
  void module_unloaded(const void* card_key, const void* sass_key);
  // `mem`, when the mode is verifying, is the simulator's memory after the launch it just ran.
  // Called before the simulator runs a launch: whatever only the card holds comes back, and the card's copy is no longer valid (the launch may write anything).
  void before_simulated(MemoryManager& mem);
  // Round 26 part C (patch 0060, docs/card-all-r26.md): whether the CPU host paths of a launch the card did not take (0033's copies, 0041's routing, 0053's
  // torch.cat) may run before before_simulated: they read and write only through the memory manager's gated accesses (or decline), so the chunks only the
  // card holds come back one by one as they are read, not all at once. VGPU_HOST_GPU_ALL on, not in a verify run.
  bool host_paths_gated() const;
  void note_simulated(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, double sim_seconds, const MemoryManager* mem = nullptr,
                      const std::vector<std::vector<uint8_t>>* args = nullptr);

  // The first blocks of a launch, timed (vgpu/host_gpu.hpp). After try_launch left a launch to the simulator: whether the caller should sample it
  // first, and how (the blocks a forked copy of the process runs, its budget, how long to wait for it).
  struct SamplePlan {
    uint64_t limit = 0, stride = 1;
    double budget_s = 0, timeout_s = 0;
    const exec::BlockProbe* probe = nullptr;   // not null: progress inside the blocks (Round sp61), good until sample_decide
    // Bounded blocks (Round sp75; exec::LaunchPart::block_limit_s, block_cap_s, need_s): all 0 when the rule is off (VGPU_HOST_GPU_SAMPLE_BLOCK=0).
    double block_limit_s = 0, block_cap_s = 0, need_s = 0;
  };
  bool sample_plan(const ptx::EntryFn& fn, SamplePlan* plan);
  bool driver_start_begun() const;
  bool r36_host_only() const;   // (round 36 part L, patch 0161) the run is planned on the CPU side and the driver was never started
  // In a sample's copy of a process whose driver is up (Round sp76), before it runs a block: every chunk becomes the simulator's in the copy's
  // own memory, so that no access of its blocks reaches the gate. False: a chunk is the card's alone, or the gate's table was being changed
  // when the process was forked (the copy must end without an answer). Touches the copy's memory only, never the driver.
  bool sample_copy_begin();
  // What the copy reported (`answered` false: it did not, in time, and was ended), and what the sample cost the process in wall seconds.
  struct SampleRun {
    bool answered = false;
    bool driver_started_at_fork = false;   // whether the driver was up when the process was forked (Round sp76; before it: never)
    exec::LaunchPart part;
    double wall_s = 0, fork_s = 0;
  };
  // Decides on the sample. True: the card ran the whole launch (nothing of the sample exists in this process); the launch is done. False: the
  // simulator runs the launch, as if it had not been sampled.
  bool sample_decide(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                     const SampleRun& run);

  struct Impl;
  ~Runtime();

 private:
  Runtime();
  Impl* impl_;
};

}  // namespace vgpu::hostgpu
