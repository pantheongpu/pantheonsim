// Kernel launch: grid/block iteration + the SIMT warp interpreter.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <functional>
#include <map>
#include <mutex>
#include <unordered_map>

#include "vgpu/exec/block_progress.hpp"
#include "vgpu/exec/scheduler.hpp"
#include "vgpu/exec/texture.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/profile.hpp"
#include "vgpu/ptx/ast.hpp"
#include "vgpu/ptx/regalloc.hpp"

namespace vgpu::exec {

// A kernel a device-side launch can name: the kernel and the symbol table of
// the module it came from, by the address the runtime gave it.
struct KernelRef {
  const ptx::EntryFn* fn = nullptr;
  const std::map<std::string, uint64_t>* symbols = nullptr;
  int arch = 0;   // the module's .target sm_XX (what cudaFuncAttributes::ptxVersion says); 0: unknown
  uint64_t constant = 0;   // the bytes of constant memory the kernel has (cudaFuncAttributes::constSizeBytes)
};

namespace devrt {
struct Services;   // vgpu/exec/devrt.hpp
}
using KernelTable = std::map<uint64_t, KernelRef>;

// The values of a CUDA graph's conditional handles, by handle: what a kernel in
// the graph sets with cudaGraphSetConditional, and what the graph's
// conditional nodes read to decide whether a body runs, how often, or which.
// Owned by the runtime that launches the graph; a value outlives a launch.
struct GraphConditionals {
  std::mutex mu;
  std::unordered_map<uint64_t, uint32_t> values;
};

// Device-side graph launch (cudaGraphLaunch called from a kernel). The
// runtime that launched the graph the kernel runs in answers each call: it
// checks the graph and the named stream and queues the launch, which runs
// once the kernel is done. Returns the cudaError_t the call returns, or a
// negative value when the call faults with an illegal address, which is what
// an RTX 3060 does for a launch from a kernel outside any graph and for a
// handle that is not a device graph. Called from every thread that calls it,
// possibly from several host threads at once; the implementation locks.
struct DeviceGraphLauncher {
  virtual int launch(uint64_t exec, uint64_t stream) = 0;

 protected:
  ~DeviceGraphLauncher() = default;
};

struct LaunchEnv;   // vgpu/exec/launch_env.hpp

// A few blocks of a launch, run alone and timed (docs/perf-design/12-host-gpu-turbo.md, "The first blocks of a launch, timed"). The run is not
// a launch: the other blocks are never run. It is made in a copy of the process that is thrown away (the host-GPU mode's sample), and only
// the SASS engine's plain block loop makes it: a cooperative or clustered launch, and one whose blocks take turns (lockstep), runs no block at all.
// True in the forked copy of the process that runs a LaunchPart, and only there (set after the fork, before anything runs). A copy is thrown
// away and may be ended at any instant, so it leaves nothing on disk: it queues no compile for the code cache and adds no key to the cache of
// modules. (Both caches write a whole file and rename it, or append one 16-byte key; this is so that not even a temporary file is left.)
inline std::atomic<bool> g_sample_copy{false};

struct LaunchPart {
  // In:
  uint64_t limit = 0;               // how many blocks are run at most
  uint64_t stride = 1;              // the blocks run are 0, stride, 2 x stride, ...: spread over the grid, whose blocks need not be alike
  double budget_s = 0;              // above 0: no further block is taken once the timed runs have lasted this long, or the whole run five times it
  // Bounded blocks (Round sp75; docs/perf-design/12-host-gpu-turbo.md section 12): above 0, a run of a block is stopped once it has lasted
  // part_block_limit() seconds, and the sample ends there. A block stopped in its first run is run again from its start for as many rounds as
  // the first run made, and that second run is the timed one, as for a whole block: `timed_s` then holds the time of a part of the block,
  // which is less than the block takes, `next` counts the block, and `unfinished` is set. With `need_s` above 0 the limit is what one block
  // must last for the whole launch to last need_s on the launch's host threads (and a little over), at least block_limit_s; when that is more
  // than block_cap_s no stopped block could show it, and no block is run at all.
  double block_limit_s = 0;
  double block_cap_s = 0;
  double need_s = 0;
  // Out, written by the run before it returns:
  uint64_t next = 0;                // how many blocks were run and timed, on the calling thread
  double timed_s = 0;               // the sum of their timed runs: each block is run twice and its second run is the timed one (the first pays
                                    // what a launch pays once: decode, set-up, memory the launch is the first to write)
  uint64_t total = 0;               // the blocks of the grid
  unsigned threads = 0;             // the host threads the whole launch would run on
  double first_block_s = -1;        // when the first run of the first block ended, in seconds from the run's start
  double run_s = 0;                 // when the last block ended, on the same clock
  bool unfinished = false;          // bounded blocks: the last block counted was stopped at the limit (its time is a lower bound of the block's)
  double block_limit_used_s = 0;    // bounded blocks: the limit the run used (part_block_limit)
  // Progress inside a block (Round sp61; vgpu/exec/block_progress.hpp): not null, the blocks are not run whole. Each block taken is run until its
  // warps stand in one of the probe's loops (or have ended, or BlockProbe::enter_s has passed) and is read there; in the first, the warp with the most
  // turns left then runs alone for BlockProbe::measure_s. `next` counts the blocks read, `timed_s` the time they took (the budget applies to it), and
  // `first_block_s` and `run_s` are kept as above.
  const BlockProbe* probe = nullptr;
  static constexpr unsigned kReadings = 32;
  BlockReading readings[kReadings];   // the blocks read, in order (the first `next`, kReadings at most)
  TurnMeasure measure;
  uint64_t warps_followed = 0;        // warps read in a followed loop
  uint64_t warps_unfollowed = 0;      // warps read neither in one nor ended (they add no turns)
};

// The limit of a bounded block (LaunchPart::block_limit_s), for a grid of `units` blocks that the launch would run on `threads` host threads.
// 0: bounded blocks are off, or no stopped block could show that the launch lasts need_s (the cap is under what a block must last).
// kPartBlockSlack: a block stopped at the limit gives an estimate of limit x units / threads, which must be over need_s, not at it, and the
// second (timed) run of the same rounds is shorter than the first (0.88 to 0.96 of it on the tensor-core GEMMs, Round sp75: with a slack of 1.25
// the estimate was within 9 % of the bar).
inline constexpr double kPartBlockSlack = 1.4;
inline double part_block_limit(const LaunchPart& p, uint64_t units, unsigned threads) {
  if (!(p.block_limit_s > 0)) return 0;
  if (!(p.need_s > 0)) return p.block_limit_s;
  const double want = kPartBlockSlack * p.need_s * static_cast<double>(threads ? threads : 1) / static_cast<double>(units ? units : 1);
  if (want > p.block_cap_s) return 0;
  return want > p.block_limit_s ? want : p.block_limit_s;
}

struct LaunchConfig {
  std::array<uint32_t, 3> grid{1, 1, 1};
  std::array<uint32_t, 3> block{1, 1, 1};
  uint32_t shared_bytes = 0;
  // Which device this grid runs on, and how many the machine has: what
  // device-side cudaGetDevice and cudaGetDeviceCount answer.
  int device_ordinal = 0;
  int device_count = 1;
  // Thread-block cluster shape in CTAs (cudaLaunchAttributeClusterDimension,
  // or __cluster_dims__ compiled into the kernel). All zeros means no explicit
  // cluster, which PTX defines as behaving like 1x1x1.
  std::array<uint32_t, 3> cluster{0, 0, 0};
  // Lanes per warp for this launch: 8, 16, 32 or 64. Zero runs at the profile's
  // warp_size, which is what every CUDA and HIP launch does. A frontend whose
  // programming model picks the sub-group size per kernel (SPIR-V's SubgroupSize
  // execution mode, Level Zero's required sub-group size) sets it here; launch()
  // runs the grid on a copy of the profile with that width, so nothing else in
  // the profile changes. Warp-wide PTX operations keep their 32-bit masks: shuffle,
  // vote, ballot, activemask, match, redux, elect and the %lanemask registers run
  // at 8, 16 and 32 (the mask is the low `warp_size` bits) and are refused at 64;
  // the tensor-core instructions need exactly 32. A SASS kernel runs at 32 only.
  uint32_t warp_size = 0;
  // The NDRange origin (OpenCL's global work offset, Level Zero's group-count
  // offset times the group size), read by %global_offset_x/y/z (Sreg::GlobalOffset*)
  // and added by nothing: a frontend that wants get_global_id to include it adds
  // it itself. Zero for every CUDA launch.
  std::array<uint32_t, 3> global_offset{0, 0, 0};
  // The number of dimensions the launch was made with, 1 to 3 (get_work_dim);
  // read by Sreg::WorkDim. The grid and block are 3-D either way.
  uint32_t work_dim = 3;
  SchedulerKind scheduler = SchedulerKind::Deterministic;
  // Seed for the random and adversarial schedulers; ignored by the
  // deterministic one. The same seed replays the same execution.
  uint64_t scheduler_seed = 0;
  // Safety net against infinite loops; counts the instructions each warp
  // executes, so a large grid of threads that each finish is not cut off.
  uint64_t max_steps = 1ull << 30;
  // A cooperative launch: every block is resident at once and may wait on the
  // others. Ordinary launches make the opposite promise -- blocks are
  // independent and may run in any order, one at a time -- and running them
  // that way is both faster and a stricter check of that promise, so this
  // changes the scheduler rather than being the default.
  bool cooperative = false;
  // Device address of the grid-barrier workspace a cooperative launch needs.
  // cg::this_grid().sync() reads it out of %envreg1/%envreg2 and traps when it
  // is null, so this is what makes the barrier reachable rather than a crash.
  uint64_t coop_workspace = 0;
  // How many blocks of this kernel the device holds at once (the SMs times the blocks each holds, from
  // the kernel's registers, shared memory and threads), which the runtime fills in for a launch it
  // dispatches. A kernel whose blocks wait on one another runs that many of its blocks together
  // (vgpu/exec/lockstep.hpp). Zero: not known, and blocks run one after another as before.
  uint64_t resident_blocks = 0;
  // Size of the device heap malloc() and free() in a kernel draw from:
  // cudaLimitMallocHeapSize for the device, 8 MiB unless a program set it.
  uint64_t device_heap_bytes = 8ull << 20;
  // Each thread's stack for alloca (cudaLimitStackSize): 1 KiB unless a
  // program set it, as on the device.
  uint64_t stack_bytes = 1024;
  // Texture and surface objects visible to this launch. The handle a kernel
  // receives is only a number; this is what it means. Null when the kernel uses
  // no textures, which is the overwhelming majority.
  const TextureTable* textures = nullptr;
  // The kernels loaded on the device, by address, for dynamic parallelism: a
  // kernel that launches a child grid names it by address. Null when the
  // caller has no table, which leaves device-side launches refused.
  const KernelTable* kernels = nullptr;
  // cudaFuncAttributeNonPortableClusterSizeAllowed, set on the kernel: a
  // cluster may then exceed the portable 8 blocks, up to what the part has.
  bool nonportable_cluster = false;
  // The conditional handles of the graph this kernel runs in. Null for a
  // kernel launched outside a graph, whose cudaGraphSetConditional faults --
  // an illegal address on an RTX 3060.
  GraphConditionals* conditionals = nullptr;
  // The graph this kernel runs in, for device-side graph launch: the handle
  // %current_graph_exec reads (cudaGetCurrentGraphExec), which is the
  // executable graph's handle when that graph was instantiated for device
  // launch and 0 otherwise -- also 0 in a kernel launched outside a graph, as
  // on an RTX 3060 -- and what answers the kernel's cudaGraphLaunch calls.
  // Null outside a graph, where such a call faults.
  uint64_t current_graph_exec = 0;
  DeviceGraphLauncher* graph_launcher = nullptr;
  // What the host's CUDA library answers a kernel's device-runtime queries
  // with (cudaDeviceGetAttribute, cudaDeviceGetLimit, error strings...). Null
  // outside the CUDA shims: those queries then return cudaErrorNotSupported.
  const devrt::Services* devrt = nullptr;
  // The environment variables a launch reads, found in one pass by the caller (vgpu/exec/launch_env.hpp) and good for this launch
  // alone; null: the launch reads them itself.
  const LaunchEnv* env = nullptr;
  // The first blocks of the grid only (host-GPU mode's sample of a launch, vgpu/host_gpu.hpp "The first blocks of a launch, timed"); null for every
  // other launch. The SASS engine's plain block loop is the only one that honours it.
  LaunchPart* part = nullptr;
};

// Invoked periodically during a launch so long-running kernels can still
// publish live telemetry. Receives seconds elapsed since the previous call.
using ProgressFn = std::function<void(double seconds)>;

// Register footprint and residency for a kernel on a device, as the launch
// path computes it. Exposed so tools can report what hardware would.
struct KernelResources {
  ptx::RegisterUsage usage;
  ptx::Occupancy occupancy;
};

// Computes a kernel's register footprint and its occupancy at `block_threads`
// on `profile`. Cached per kernel; deterministic. `for_launch` is set by the launch itself: a PTX-only estimate
// slightly over the block's register file is then clamped to it (the excess is charged as spill) so the launch goes
// ahead; a query for attributes or occupancy reports the estimate as it is.
KernelResources kernel_resources(const ptx::EntryFn& fn, const DeviceProfile& profile,
                                 uint32_t block_threads, uint32_t dynamic_shared = 0, bool for_launch = false);

// Counters for a launch. Everything here is counted exactly as it happens
// rather than sampled, which is the one thing a simulator can offer that
// hardware counters cannot: the numbers are complete and identical run to run.
//
// What is deliberately absent is as important as what is here. There is no
// timing or memory-hierarchy model, so cache hit rates, DRAM throughput, warp
// stall reasons and achieved occupancy are not derivable -- reporting them
// would mean inventing them.
// What a thread-instruction was, in the categories a profiler reports. The
// classes partition every instruction, so they sum to thread_instructions --
// which is a property worth testing, because a classifier that silently drops
// a case looks exactly like one that works.
enum class InstClass : uint8_t {
  Fp16, Fp32, Fp64,   // arithmetic, by operand width
  Integer,            // integer arithmetic and bit manipulation
  BitConvert,         // cvt, cvta, and the pack/unpack moves
  Control,            // branches, returns, barriers, trap
  Memory,             // loads, stores, atomics, async copies
  Tensor,             // mma, wmma, movmatrix -- the tensor-core pipe
  Misc,               // mov, setp, selp, shuffles, votes
  Count
};

struct LaunchStats {
  uint64_t blocks = 0;
  uint64_t warps = 0;
  // Warp-level instruction issues, the same quantity a profiler calls
  // inst_executed: one per instruction executed by a warp regardless of how
  // many lanes were active.
  uint64_t instructions = 0;
  // Summed over active lanes -- thread_inst_executed. The ratio against
  // `instructions` is the average number of lanes doing useful work, so it
  // measures divergence directly.
  uint64_t thread_instructions = 0;
  // Branches where the active mask actually split. A branch all lanes agree on
  // is not divergence and is not counted.
  uint64_t divergent_branches = 0;
  // Memory operations by space, counted per active lane.
  uint64_t global_loads = 0, global_stores = 0;
  uint64_t shared_loads = 0, shared_stores = 0;
  uint64_t local_loads = 0, local_stores = 0;
  uint64_t global_bytes_read = 0, global_bytes_written = 0;
  uint64_t shared_bytes_read = 0, shared_bytes_written = 0;
  // Local memory is the one space that had operation counts and sectors but no
  // byte totals, so a spill-heavy kernel could not be compared against a
  // global-memory-heavy one in the same units. The asymmetry was an oversight,
  // not a decision.
  uint64_t local_bytes_read = 0, local_bytes_written = 0;
  // Atomic read-modify-writes, per active lane, and the bytes they moved. An
  // atomic is a read and a write, so its traffic is counted once here rather
  // than twice in the load and store totals.
  uint64_t atomics = 0;
  uint64_t atomic_bytes = 0;
  // bar.sync executions, per warp.
  uint64_t barriers = 0;

  // ---- counted from the addresses themselves ----
  //
  // These are the two numbers a profiler gives you that actually change how a
  // kernel is written, and both are *derived* on hardware: a device counts
  // them by sampling, so the answer moves between runs. Here every lane's
  // address is in hand at the moment of the access, so they are exact and
  // reproducible.

  // 32-byte sectors touched, which is the granularity memory is moved in. A
  // fully coalesced 32-lane load of 4-byte values touches 4 sectors; the same
  // load with a stride touches up to 32. The ratio against the request count
  // is the coalescing efficiency, and `*_requests` is that denominator: one
  // per warp-level instruction rather than per lane.
  uint64_t global_sectors = 0, local_sectors = 0;
  uint64_t global_requests = 0, shared_requests = 0, local_requests = 0;

  // Shared memory is 32 banks of 4 bytes. Lanes hitting different words in one
  // bank serialize; lanes hitting the *same* word are broadcast and cost
  // nothing. This counts the extra passes that serialization forces -- zero
  // for a conflict-free access, 31 for a 32-way conflict.
  uint64_t shared_bank_conflicts = 0;

  // The same counts split by direction, which is how a profiler reports them:
  // Nsight Compute's l1tex__t_sectors_*_op_ld and _op_st are separate metrics,
  // and so are its per-direction request and bank-conflict counts. Only plain
  // ld and st feed these, as only LDG/STG and LDS/STS feed the metrics they
  // answer; ldmatrix, cp.async and atomics are counted as themselves.
  uint64_t global_sectors_ld = 0, global_sectors_st = 0;
  uint64_t global_requests_ld = 0, global_requests_st = 0;
  uint64_t shared_requests_ld = 0, shared_requests_st = 0;
  uint64_t shared_bank_conflicts_ld = 0, shared_bank_conflicts_st = 0;
  // Bytes the lanes of those same plain global loads and stores asked for,
  // vector width included. global_bytes_read also counts texture, surface and
  // cp.async traffic, which moves no sector counted here, so a bytes-per-sector
  // ratio has to use these.
  uint64_t global_bytes_ld = 0, global_bytes_st = 0;

  // Instruction mix, per active lane, so these sum to thread_instructions.
  uint64_t inst_by_class[static_cast<size_t>(InstClass::Count)] = {};
  // Tensor-core issues counted per warp rather than per lane: an mma is one
  // instruction the whole warp executes together, and a per-lane figure would
  // say 32 for something that happened once.
  uint64_t tensor_instructions = 0;

  // Per-opcode issue counts, indexed by the interned opcode id (see
  // ptx::intern_opcode). Nine classes tell you a kernel is memory-heavy; this
  // tells you it is memory-heavy because of ld.global.nc, which is the
  // difference between a number and a lead. Counted per warp-level issue, like
  // `instructions`.
  //
  // Not a uint64_t member, so it sits outside the block the merge below walks
  // and is folded in by hand -- see add().
  std::vector<uint64_t> inst_by_opcode;

  // Adding a counter used to mean remembering to add it to the merge that
  // folds each host thread's totals together, and forgetting left the new one
  // reading zero however carefully it was collected. Every field is a uint64_t
  // count, so the merge walks them rather than naming them, and a field added
  // above is summed without anyone having to remember.
  // Every member is a uint64_t count, which is what makes walking them safe.
  // A member of any other type must not be folded in by reinterpretation --
  // give it its own handling instead of letting this reach it.
  // Defined out of line: it needs offsetof, which needs the complete type.
  void add(const LaunchStats& other);
  // Enterprise turbo (patch 0066, vgpu/exec/turbo_counters.hpp): the executor does not keep the memory counters of this block (set per
  // block by the SASS executor; not a counter, so after the counter block and not folded in by add()).
  bool skip_memory_counts = false;
};

// Where the plain-counter block ends. Everything before `inst_by_opcode` is a
// uint64_t count and is summed by walking the block; the vector after it is
// not, and reinterpreting it as counters would corrupt it.
inline constexpr size_t kCounterWords =
    offsetof(LaunchStats, inst_by_opcode) / sizeof(uint64_t);

static_assert(offsetof(LaunchStats, inst_by_opcode) % sizeof(uint64_t) == 0,
              "the counter block before inst_by_opcode must be whole uint64_t words; see add()");

inline void LaunchStats::add(const LaunchStats& other) {
  // Fold the vector first, by hand, then walk only the block that precedes it.
  if (other.inst_by_opcode.size() > inst_by_opcode.size())
    inst_by_opcode.resize(other.inst_by_opcode.size(), 0);
  for (size_t i = 0; i < other.inst_by_opcode.size(); ++i)
    inst_by_opcode[i] += other.inst_by_opcode[i];

  auto* dst = reinterpret_cast<uint64_t*>(this);
  const auto* src = reinterpret_cast<const uint64_t*>(&other);
  for (size_t i = 0; i < kCounterWords; ++i) dst[i] += src[i];
}

// Module global-variable addresses (name -> device VA), materialized by the
// runtime at module load. Kernels referencing globals need this at launch.
using SymbolTable = std::map<std::string, uint64_t>;

// Runs `fn` across the whole grid on the CPU. `args` are the raw kernel
// parameter values, one byte-vector per .param (sizes must match).
//
// The grid is split across host threads -- CUDA blocks are independent, which
// is the programming model's central promise -- so a race-free kernel gives the
// same result every time, exactly as it does on hardware. A kernel with no
// atomics whose blocks race through device memory gives the answer of its
// blocks run in order, at any VGPU_THREADS: it runs on the threads on trial and
// in order when the trial finds the race (VGPU_PTX_EXACT, docs/exact-threads.md).
// A kernel with atomics may give an answer that depends on the order of its
// blocks, as on hardware; VGPU_THREADS=1 runs every grid's blocks in order.
//
// Warp scheduling inside a block stays deterministic regardless.
LaunchStats launch(const ptx::EntryFn& fn, const LaunchConfig& cfg,
                   const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                   const DeviceProfile& profile, const SymbolTable* symbols = nullptr,
                   const ProgressFn& progress = nullptr);

// VGPU_PTX_EXACT: launches of this process tried on several threads, and how they ended (for tests and the log); `in_order`
// counts launches run in order without a trial because an earlier trial of the kernel was stopped, or after a stop.
struct PtxExactCounts {
  uint64_t trials = 0, committed = 0, stopped = 0, again = 0, in_order = 0;
};
PtxExactCounts ptx_exact_counts();

// The checks a launch makes before anything runs -- grid, block, cluster
// and launch-bound limits, registers, shared memory -- throwing
// Err::LaunchConfig as the driver refuses them. launch() makes them; the
// SASS executor's launches make them too, through this.
void validate_launch(const ptx::EntryFn& fn, const LaunchConfig& cfg, const DeviceProfile& profile);

}  // namespace vgpu::exec
