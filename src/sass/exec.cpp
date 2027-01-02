asm(".pushsection .text,\"ax\",@progbits\n.p2align 12\n.popsection");
// (The line above puts this unit's code on a 4096-byte boundary: where it starts modulo a page no longer depends on the units linked ahead of it. docs/perf-design/rounds/08-rounds-sp11-sp15.md, Round sp14, combined.)
// The SASS executor: runs a kernel's machine code over a grid on the CPU.
//
// A warp is 32 lanes with the architectural state of sm_70-and-later GPUs:
// R0-R254 per lane (RZ reads zero), P0-P6 (PT is true), the uniform
// registers and predicates one per warp, sixteen convergence barriers, and a
// program counter per lane -- Volta's independent thread scheduling, where
// lanes that took different branches run separately until a BSYNC or
// WARPSYNC brings them together. Each step runs the group of lanes at the
// lowest address (so the side of a branch that falls through runs first and
// reaches the join), except that a group that keeps branching backwards while
// others wait gives way, so one lane spinning on another cannot starve it.
//
// Every instruction completes before the next: the control bits' stall counts
// and scoreboards are timing, which VirtualGPU does not model.
#include "vgpu/exec/global_race.hpp"
#include "vgpu/clock_model.hpp"
#include "vgpu/exec/devrt.hpp"
#include "vgpu/exec/fp4_turbo.hpp"
#include "vgpu/exec/host_fp.hpp"
#include "vgpu/exec/launch_env.hpp"
#include "vgpu/exec/lockstep.hpp"
#include "vgpu/exec/worker_pool.hpp"
#include "vgpu/sass/exec.hpp"
#include "vgpu/sass/block_order.hpp"
#include "vgpu/sass/fp4_direct.hpp"
#include "vgpu/sass/small_direct.hpp"
#include "vgpu/sass/fp4_gemm_direct.hpp"
#include "tier.hpp"
#include "jit.hpp"

#if defined(__SSE2__)
#include <emmintrin.h>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <optional>
#include <utility>
#include <bit>
#include <bitset>
#include <cerrno>
#include <cfenv>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <functional>
#include <map>
#include <memory>
#include <new>
#include <unordered_map>
#include <mutex>
#include <set>
#include <thread>
#include <tuple>

#include "vgpu/error.hpp"
#include "vgpu/exec/device_printf.hpp"
#include "vgpu/exec/turbo_counters.hpp"
#include "vgpu/exec/f32x2.hpp"
#include "vgpu/exec/host_atomic.hpp"
#include "vgpu/exec/ldmatrix.hpp"
#include "vgpu/exec/mem_counters.hpp"
#include "vgpu/exec/sass_atomics.hpp"
#include "vgpu/exec/sass_lanes.hpp"
#include "vgpu/exec/sass_mem_rows.hpp"
#include "vgpu/exec/sass_lea.hpp"
#include "vgpu/exec/imma_frag.hpp"
#include "vgpu/exec/ldsm.hpp"
#include "vgpu/exec/mufu_model.hpp"
#include "vgpu/exec/fchk_turbo.hpp"
#include "vgpu/exec/window_check.hpp"
#include "vgpu/exec/numerics.hpp"
#include "vgpu/exec/tc_ampere.hpp"
#include "vgpu/exec/tc_fp8.hpp"
#include "vgpu/exec/tc_forms.hpp"
#include "vgpu/exec/texture_grad.hpp"
#include "vgpu/exec/tma.hpp"
#include "vgpu/exec/tcgen05.hpp"
#include "vgpu/exec/tile_mma.hpp"
#include "vgpu/exec/wgmma.hpp"
#include "vgpu/simd/fp16.hpp"
#include "vgpu/simd/simd.hpp"
#include "vgpu/simd/turbo_bf16.hpp"
#if __has_include("vgpu/host_cpus.hpp")
#include "vgpu/host_cpus.hpp"
#define VGPU_HAVE_HOST_CPUS 1
#endif

namespace vgpu::sass {

namespace {

using Mask = uint32_t;
constexpr Mask kAll = 0xffffffffu;

float as_f32(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }
uint32_t f32_bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
double as_f64(uint64_t b) { double d; std::memcpy(&d, &b, 8); return d; }
uint64_t f64_bits(double d) { uint64_t b; std::memcpy(&b, &d, 8); return b; }

// The number of set bits of a lane mask. std::popcount in this build (baseline
// x86-64, no POPCNT instruction) is a call into libgcc, and every instruction
// counts its active lanes: vgpu/simd/simd.hpp has the one implementation.
inline unsigned popc(uint32_t v) { return simd::popcount32(v); }

// Why a lane is not runnable.
enum class Wait : uint8_t { None, BSync, WarpSync, Bar, Cluster };

// VGPU_RACE: the accesses this host thread is making now are one atomic's (atomics are ordered against each other). A thread-local, not
// a member of Warp: a warp runs inside one call on one thread, and Warp's size is pinned (see Warp::reset).
inline thread_local bool g_race_atomic = false;
// The memory instruction this host thread is executing, for a race report to name (set by exec_mem while the detector is on).
inline thread_local const Instr* g_race_ins = nullptr;

struct Warp {
  uint32_t index = 0;                 // within the block
  uint32_t nregs = 0;
  std::vector<uint32_t> r;            // r[reg * 32 + lane]
  Mask p[8] = {0, 0, 0, 0, 0, 0, 0, kAll};
  uint32_t ur[256] = {};
  // How many of `ur`'s words may be non-zero: the first block a warp runs sets it to the number of uniform registers its
  // code can write (init_block), so the next block clears that many and no more. Never a word past it has been written.
  uint32_t ur_extent = 256;
  bool up[8] = {false, false, false, false, false, false, false, true};
  uint64_t pc[32] = {};               // per-lane code address
  Mask alive = 0;                     // lanes that are threads of the block
  Mask exited = 0;
  Mask waiting = 0;
  // Lanes whose WARPSYNC is satisfied but that wait for the lanes released
  // before them (named another mask) to run, so the two sets do not execute
  // together as one convergent group.
  Mask ws_held = 0;
  Wait wait_kind[32] = {};
  uint32_t wait_arg[32] = {};         // the barrier a lane waits on
  Mask b[16] = {};                    // convergence barriers
  // BMOV.PQUAD MACTIVE: the threads every instruction runs on until MACTIVE is put back (0: the issuing group).
  Mask mactive_force = 0;
  uint64_t bssy_stamp[16] = {};       // when (Block::bssy_clock) each barrier was last set up: higher is more deeply nested
  uint64_t gmma_issued = 0;           // warpgroup MMAs this warp has issued
  const Code* code_hint = nullptr;    // the code section this warp last ran in (step_warp, and the tier)
  // The tier's chain (tier_ops.inc): how many more calls of step_warp the caller's turn has after this one, and how many the
  // tier has taken over. Set by the caller before each call; the caller adds `extra` to its count and clears it.
  uint32_t budget = 0, extra = 0;
  std::vector<uint8_t> local;         // per-lane local memory, local_size bytes each
  uint32_t local_size = 0;
  uint64_t steps = 0;
  // What the reads of the global timer have charged this warp on top of its instructions (vgpu/clock_model.hpp): SR_GLOBALTIMER is steps + this.
  uint64_t timer_extra = 0;
  // Fairness: how many backward branches the running group has taken while
  // other lanes waited to run.
  uint32_t spins = 0;
  bool give_way = false;
  uint32_t spin_yields = 0;   // YIELDs in a row with no other lane group able to run
  // The pending give_way comes from a backward branch taken often enough while other lanes waited (the simulator's own
  // fairness), not from a YIELD or NANOSLEEP. See UniformSave.
  bool forced = false;
  // The uniform registers and predicates of lane groups the simulator switched away from on a backward branch. ptxas keeps
  // a diverged path's loop state in uniform registers and lets the other path of the same branch reuse them (loki's
  // scorer counts UR4 up through a row of shared memory while its invalid leaves' lanes load a pointer into UR4:
  // pantheonsim #642): the hardware runs one side to its BSYNC unless it meets a YIELD, so neither sees the other's.
  // When the group comes back, it gets them back as it left them.
  struct UniformSave {
    Mask lanes = 0;
    std::vector<uint32_t> ur;
    bool up[8] = {};
  };
  std::vector<UniformSave> ur_saved;
  // YIELDs since the warp last wrote memory (a store, or an atomic that changed a word), with several lane groups
  // taking turns or not: a warp whose groups all spin on words only another warp's lanes can change is not
  // making progress either, and spin_yields alone never sees it.
  uint32_t idle_yields = 0;
  // The registers of the lowest lane of the group that yielded, hashed (Runner::note_yield), and whether they differ from what that lane's
  // previous YIELD saw: a loop that yields on every pass but does new work on each (its registers move) is not a spin-wait.
  uint64_t yield_sig[32] = {};   // (a lane's own: the groups of a warp take turns yielding)
  bool yield_moved = false;
  // The group that last gave way (a YIELD, or a backward branch taken often enough while other lanes waited) and
  // where it stands now: the next group to run is the one after it in address order, wrapping round.
  uint64_t yield_pc = 0;
  Mask slice = 0;             // the group let in by a YIELD: it runs until its own next YIELD or until it blocks
  uint32_t b2r = 0;                   // the last block barrier reduction's result (B2R.RESULT)
  bool b2r_pred = false;
  // Set by a wait that came back unsatisfied (an mbarrier phase check): the
  // warp's turn ends there, so the warps it waits on get to run.
  bool yield = false;
  // Armed until the warp reaches its first store to global memory, where its turn ends once (see
  // step_warp): by then it has issued every load it makes before storing anything.
  bool store_gate = true;
  // The cluster barrier (UCGABAR): lanes that have arrived in its current
  // phase, and the phase each lane's wait waits for.
  Mask cga_arrived = 0;
  // State only a few kernels use: the device runtime's per-thread last error (a failed call sets it, a successful one leaves
  // it), the return-address register (RPCMOV) and the cluster barrier's phase per lane. Every access to it goes through rare(),
  // which notes that it may differ from a new warp's, so that a warp that never touched it does not have it cleared again for
  // the next block (init_block). Out of the line from the rest to keep that state's 640 bytes off the hot members' cache lines.
  struct Rare {
    uint32_t device_error[32] = {};
    uint64_t rpc[32] = {};
    uint64_t cga_target[32] = {};
  };
  Rare rare_;
  bool rare_dirty = false;
  Rare& rare() { rare_dirty = true; return rare_; }
  const Rare& rare() const { return rare_; }
  void reset_rare() {
    if (!rare_dirty) return;
    rare_ = Rare{};
    rare_dirty = false;
  }

  Mask runnable() const { return alive & ~exited & ~waiting; }

  // Back to a new Warp's state for the next block, without building one: `init_block` then sets index, nregs, alive, pc, local_size
  // and the register file. The members are listed here in the order they are declared; any other must be added here too, which
  // the size check below (and, in a debug build, init_block's comparison with a new warp) catches.
  void reset() {
    std::memset(p, 0, sizeof p);
    p[7] = kAll;
    std::memset(ur, 0, std::min<size_t>(ur_extent, 256) * sizeof(uint32_t));
    std::memset(up, 0, sizeof up);
    up[7] = true;
    exited = waiting = ws_held = 0;
    std::memset(wait_kind, 0, sizeof wait_kind);
    std::memset(wait_arg, 0, sizeof wait_arg);
    std::memset(b, 0, sizeof b);
    mactive_force = 0;
    std::memset(bssy_stamp, 0, sizeof bssy_stamp);
    gmma_issued = 0;
    code_hint = nullptr;
    budget = extra = 0;
    local.clear();
    steps = 0;
    timer_extra = 0;
    spins = 0;
    give_way = false;
    spin_yields = 0;
    forced = false;
    ur_saved.clear();
    idle_yields = 0;
    std::memset(yield_sig, 0, sizeof yield_sig);
    yield_moved = false;
    yield_pc = 0;
    slice = 0;
    b2r = 0;
    b2r_pred = false;
    yield = false;
    store_gate = true;
    cga_arrived = 0;
    reset_rare();
  }
  uint32_t& reg(unsigned n, unsigned lane) {
    if (n >= nregs) [[unlikely]] past_file(n);
    return r[n * 32 + lane];
  }
  [[noreturn, gnu::cold, gnu::noinline]] void past_file(unsigned n) const {
    throw std::out_of_range("register R" + std::to_string(n) + " past the warp's " + std::to_string(nregs));
  }
};
// Warp::reset names every member. A member added changes this size (or not, if it fits in padding, which the debug build's
// expect_new_warp would then catch): add it to reset() and to expect_new_warp, then change the number.
static_assert(sizeof(Warp) == 2792, "Warp has a new member: see Warp::reset");

// A warpgroup MMA's shared-memory operands, read by the first of its four
// warps (exec_gmma).
struct GmmaSnapshot {
  std::vector<double> A, B;
  uint8_t taken = 0;   // the warps that have used it
  // The SIMD form (Runner::gmma_fast) decodes the operands into float or int32 tiles instead; `fast` says which this snapshot is.
  bool fast = false;
  std::vector<float> Af, Bf;
  std::vector<int32_t> Ai, Bi;
};

struct Block;

// The blocks of one thread-block cluster, resident and run together, by
// rank; and its barrier (barrier.cluster), whose phase advances when every
// thread of every block that has not exited has arrived. A launch without
// clusters gives each block a cluster of its own.
struct Cluster {
  std::vector<Block*> blocks;
  uint64_t phase = 0;
};

struct Block {
  uint32_t ctaid[3] = {};
  uint32_t rank = 0;            // in its cluster (SR_CgaCtaId)
  uint32_t worker = 0;          // the launch's host thread running it (SR_VIRTUALSMID)
  Cluster* cluster = nullptr;
  Cluster own;                  // the cluster when the launch has none
  std::vector<Warp> warps;
  uint32_t live = 0;            // the block's threads that are alive and have not exited (init_block sets it, EXIT lowers it)
  uint64_t bssy_clock = 0;      // counts BSSYs, to order the warps' barriers by nesting
  std::vector<uint8_t> shared;
  std::map<std::pair<uint32_t, uint64_t>, GmmaSnapshot> gmma;   // (warpgroup, n-th MMA)
  // A block barrier (BAR) in progress: threads arrived, the count it waits
  // for, and the reduction it computes.
  struct Barrier {
    uint32_t arrived = 0;
    uint32_t expected = 0;
    uint32_t mode = 0, red = 0;
    uint32_t popc = 0;
    bool and_ = true, or_ = false;
  };
  Barrier bars_[16];
  // Whether a barrier may differ from a new one (init_block sets them again only then). Every write to one goes through bar().
  bool bars_dirty = false;
  Barrier& bar(unsigned id) { bars_dirty = true; return bars_[id]; }
  const Barrier (&bars() const)[16] { return bars_; }
  // What an mbarrier's word in shared memory has no room for, by its offset:
  // the transaction bytes its phase still waits for (raised by expect-tx,
  // lowered as copies complete; it may dip below zero when a copy lands
  // before its expect-tx), and whether every arrival is in while bytes are
  // still due.
  struct MbarSide {
    int64_t tx = 0;
    bool arrived_all = false;
  };
  std::unordered_map<uint32_t, MbarSide> mbar;
  exec::TensorMemory tmem;      // sm_100's Tensor Memory (tcgen05)
  exec::LaunchStats st;   // this block's counts, folded into the launch's
  // VGPU_RACE: what each 4-byte word of the block's shared memory has seen since the last barrier (Runner::race_note); empty when
  // the detector is off. The epoch counts the barriers (and mbarrier phases) the block has completed, so "no barrier between two
  // accesses" is "the same epoch".
  struct RaceWord {
    uint32_t read_epoch = ~0u, write_epoch = ~0u, atomic_epoch = ~0u;
    uint32_t readers = 0;   // the warps that read it this epoch (a block has at most 32 warps)
    uint16_t writer = 0xFFFF, atomic_a = 0xFFFF, atomic_b = 0xFFFF;
  };
  std::vector<RaceWord> race_words;
  uint32_t race_epoch = 0;
};

// A block's state, kept by the host thread between launches: the warps' register files and local memory, the shared memory and the
// tensor memory are allocated once and reused, instead of for every launch (a launch of one warp spent a tenth of its time on
// them). Taken for the length of a worker's run and given back, so a launch made from inside a block of another (dynamic
// parallelism) takes one of its own. The state of a block is set again by Runner::init_block; bssy_clock, which init_block leaves
// to count on through the blocks of a launch, starts from zero as it does in a new block.
struct PooledBlock {
  std::unique_ptr<Block> block;
  PooledBlock() {
    std::vector<std::unique_ptr<Block>>& pool = free_blocks();
    if (pool.empty()) {
      block = std::make_unique<Block>();
    } else {
      block = std::move(pool.back());
      pool.pop_back();
      block->bssy_clock = 0;
    }
  }
  ~PooledBlock() {
    std::vector<std::unique_ptr<Block>>& pool = free_blocks();
    if (block && pool.size() < 4) pool.push_back(std::move(block));
  }
  PooledBlock(const PooledBlock&) = delete;
  PooledBlock& operator=(const PooledBlock&) = delete;

 private:
  static std::vector<std::unique_ptr<Block>>& free_blocks() {
    thread_local std::vector<std::unique_ptr<Block>> pool;
    return pool;
  }
};

struct Fault : std::exception {
  std::string msg;
  explicit Fault(std::string m) : msg(std::move(m)) {}
  const char* what() const noexcept override { return msg.c_str(); }
};

// Dynamic parallelism, as the PTX engine runs it (src/exec/interpreter.cpp):
// a thread gets a parameter buffer for a kernel of the module, fills it, and
// launches it; the child grid runs after the parent grid has finished and
// before the launch as a whole returns -- a schedule CUDA allows for every
// device-side stream, since it promises no concurrency between a parent and
// its children -- except a tail launch, which waits for the grid's other
// children too. Children run in the order they were launched, parent block by
// parent block, so the order does not depend on how blocks were spread over
// host threads. The half both engines share, and what each call does and
// returns, is vgpu/exec/devrt.hpp.
using Child = exec::devrt::Child<size_t>;     // the kernel is an index in the module's cubin.kernels
using Launches = exec::devrt::Launches<size_t>;

// A kernel's parameter bytes: where its last parameter ends.
uint32_t param_bytes(const CubinKernel& k) {
  uint32_t end = 0;
  for (const CubinParam& p : k.params) end = std::max(end, p.offset + p.size);
  return end;
}

// The lock of an address's cache line (64 stripes, the line's number folded with the page's): the atomics of one line, or of a warp's
// 32 consecutive words, take one or two locks, not one for every 8 bytes.
inline unsigned atomic_stripe(uint64_t addr) { return static_cast<unsigned>(((addr >> 6) ^ (addr >> 12)) & 63); }
std::mutex& atomic_stripe_lock(unsigned stripe) {
  static std::mutex locks[64];
  return locks[stripe];
}
std::mutex& atomic_lock(uint64_t addr) { return atomic_stripe_lock(atomic_stripe(addr)); }

// Whether this process's atomics on plain device memory are the CPU's compare-and-swap rather than the stripe locks
// (vgpu/exec/host_atomic.hpp: the thread count it starts from). Decided once, from the first launch's thread setting.
bool atomics_lock_free(const char* threads_env) {
  static const bool lock_free = [&] {
    unsigned threads;
    if (threads_env && *threads_env) {
      threads = static_cast<unsigned>(std::max(1, std::atoi(threads_env)));
    } else {
#ifdef VGPU_HAVE_HOST_CPUS
      threads = vgpu::host_cpus();
#else
      threads = std::max(1u, std::thread::hardware_concurrency());
#endif
    }
    return threads >= exec::kLockFreeAtomicsFromThreads;
  }();
  return lock_free;
}

// The stripe locks of a warp's atomics, held in the order they were taken and let go together (also when a lane's atomic throws).
struct StripeLocks {
  std::mutex* held[64];
  unsigned n = 0;
  void lock(std::mutex& m) {
    m.lock();
    held[n++] = &m;
  }
  ~StripeLocks() {
    while (n) held[--n]->unlock();
  }
};

void tier_add_total(uint64_t n);   // tier_ops.inc

// The budget of steps a warp may take: the launch's, or VGPU_MAX_STEPS (0: none), by the rule the PTX engine applies
// (effective_max_steps in src/exec/interpreter.cpp). Read at the start of each launch.
uint64_t sass_max_steps(uint64_t configured) {
  static const char* const e = std::getenv("VGPU_MAX_STEPS");   // (once per process: a launch of a few instructions costs less than a getenv)
  if (!e || !*e) return configured;
  const char* p = e;
  while (*p == ' ' || *p == '\t') ++p;
  if (*p == '-' || *p == '+') return configured;   // (strtoull would wrap a negative into a huge budget)
  errno = 0;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(e, &end, 10);
  if (errno != 0 || end == e || *end != '\0') return configured;
  return v == 0 ? std::numeric_limits<uint64_t>::max() : static_cast<uint64_t>(v);
}

// ---- kernels whose blocks wait on one another (vgpu/exec/lockstep.hpp) ----------------------------
//
// A kernel polls global memory when it has a loop with an atomic that returns its old value, or a
// strong load (a volatile or turbo one, CTA scope aside), whose address and operands are the same
// on every turn of the loop, and no store to global memory anywhere in the loop: `while (atomicCAS(lock,
// 0, 1)) {}`, `while (*(volatile int*)flag != n) {}`. A compare-and-swap retry loop is not one: the value
// it swaps in comes from the old value, which changes. The test is cheap and errs towards "no": a
// kernel it misses runs as before, and one it takes for a poller only loses some speed.
//
// Going through the loop's instructions in address order, a register is "variable" when what it
// holds can differ from one turn to the next: it was set from what a load, atomic, shuffle, vote or
// clock returned, or from a variable register, or it is read before the loop sets it and the loop
// does set it (it comes round from the last turn: a counter, an old value). A register the loop only
// reads, or sets from constants and other fixed registers before it reads it, is fixed.
using exec::kPollLoad;
using exec::kPollAtomic;
// `kinds`, when given, gets kPollLoad set when the poll is a strong load and kPollAtomic when it is an atomic that returns its old
// value (a lock being taken): a launch whose waits are loads only may spread over host threads whatever its grid, one that takes locks
// keeps a small grid on one thread (exec/lockstep.hpp).
bool kernel_polls_loop(const std::vector<const Instr*>& body, unsigned* kinds = nullptr) {
  enum : uint8_t { Undef, Fixed, Variable };
  uint8_t state[256] = {};
  std::bitset<256> set_in_loop;
  const auto touch = [](const Operand& o, const auto& f) {
    if (o.kind == Kind::Reg && o.reg != kRZ) {
      for (unsigned i = 0; i < std::max<unsigned>(1, o.width) && o.reg + i < 255; ++i) f(o.reg + i);
    } else if (o.kind == Kind::Mem && o.reg != kRZ) {
      f(o.reg);   // the base: a 64-bit address takes two
      if (o.reg + 1 < 255) f(o.reg + 1);
    }
  };
  for (const Instr* ins : body)
    for (const Operand& d : ins->dst) touch(d, [&](unsigned r) { set_in_loop.set(r); });
  const auto is_variable = [&](unsigned r) {
    if (state[r] == Undef) return set_in_loop.test(r);
    return state[r] == Variable;
  };
  const auto generates = [](const Instr& ins) {
    switch (ins.op) {
      case Op::LDG: case Op::LD: case Op::LDL: case Op::LDS: case Op::LDSM: case Op::LDGSTS: case Op::ATOM:
      case Op::ATOMG: case Op::ATOMS: case Op::CS2R: case Op::SHFL: case Op::VOTE: case Op::MATCH: case Op::REDUX:
      case Op::TEX: case Op::LDGMC:
        return true;
      case Op::S2R:   // thread and block ids are the same on every turn; the clocks are not
        return !ins.src.empty() && ins.src[0].text.find("CLOCK") != std::string::npos;
      default:
        return false;
    }
  };
  bool polls = false;
  unsigned found = 0;
  for (const Instr* ins : body) {
    switch (ins->op) {
      case Op::STG: case Op::ST: case Op::RED: case Op::CALL: case Op::UTMASTG: case Op::UTMAREDG:
      case Op::UBLKRED: case Op::REDAS:
        return false;   // the loop writes global memory, or calls something that might
      default:
        break;
    }
    bool var_src = false;
    for (const Operand& s : ins->src) touch(s, [&](unsigned r) { var_src = var_src || is_variable(r); });
    bool poll = false;
    unsigned kind = 0;
    if (ins->op == Op::ATOM || ins->op == Op::ATOMG) {
      if (ins->dst.empty() || (ins->dst.back().kind == Kind::Reg && ins->dst.back().reg == kRZ)) return false;   // no result: a store
      poll = true;
      kind = kPollAtomic;
    } else if (ins->op == Op::LDG || ins->op == Op::LD) {
      bool strong = false, cta = false;
      for (const std::string& m : ins->mods) {
        strong = strong || m == "STRONG";
        cta = cta || m == "CTA";
      }
      poll = strong && !cta;
      kind = kPollLoad;
    }
    if (poll && !var_src) {
      polls = true;
      found |= kind;
    }
    const uint8_t now = (generates(*ins) || var_src) ? Variable : Fixed;
    for (const Operand& d : ins->dst) touch(d, [&](unsigned r) { state[r] = now; });
  }
  if (polls && kinds) *kinds |= found;
  return polls;
}

// A loop that polls only on some turns: the load whose value decides whether the thread has work to do. Barnes-Hut's SortKernel
// (`while (k >= bottom) { start = volatile startd[k]; if (start >= 0) { ...stores...; k -= dec; } __syncthreads(); }`) waits like
// this for the thread that handles its cell's parent, which may be in a block that has not started. The whole loop writes global
// memory and changes its load's address, so kernel_polls_loop turns it down; but the turns that find nothing to do (the value
// is not there yet) write nothing and change nothing the next turn reads. Those turns are the path through the loop's body that
// the branches on the polled value skip the work on. This follows the paths of the body in address order (forward branches only,
// the loop's own closing branch ends a path), takes the side of a branch (or guard) on the polled value that skips the work first,
// leaves out what a guard on the polled value skips, and asks kernel_polls_loop of the first path that reaches the end. A call
// is allowed when the code it goes to is straight code with no store, ending in EXIT or RET (ptxas's shared exit stub). Budgeted:
// a body with more branches than the budget is not searched. Like the test above it errs towards "no".
bool call_target_is_inert(const Code& code, size_t first_index_of_target) {
  for (size_t j = first_index_of_target; j < code.count && j < first_index_of_target + 32; ++j) {
    const Instr& t = code.instr(j);
    switch (t.op) {
      case Op::EXIT: case Op::RET: return true;
      case Op::STG: case Op::ST: case Op::RED: case Op::ATOM: case Op::ATOMG: case Op::CALL: case Op::BRA: case Op::BRX: case Op::JMP:
      case Op::UTMASTG: case Op::UTMAREDG: case Op::UBLKRED: case Op::REDAS: case Op::Unknown:
        return false;
      default: break;
    }
  }
  return false;
}

bool kernel_polls_conditional(const Code& code, size_t first, size_t last, unsigned* kinds = nullptr) {
  const size_t n = last - first + 1;   // the closing branch is the last of them
  if (n > 400) return false;
  // What depends on a strong load's value: registers (R0..R254) and predicates (P0..P6), going through the body once.
  std::bitset<256> treg;
  std::bitset<8> tpred;
  bool any_load = false;
  const auto is_poll_load = [](const Instr& ins) {
    if (ins.op != Op::LDG && ins.op != Op::LD) return false;
    bool strong = false, cta = false;
    for (const std::string& m : ins.mods) {
      strong = strong || m == "STRONG";
      cta = cta || m == "CTA";
    }
    return strong && !cta;
  };
  const auto reads_taint = [&](const Instr& ins) {
    if (ins.guard != kPT && !ins.guard_uniform && tpred.test(ins.guard)) return true;
    for (const Operand& o : ins.src) {
      if (o.kind == Kind::Reg && o.reg != kRZ) {
        for (unsigned w = 0; w < std::max<unsigned>(1, o.width) && o.reg + w < 255; ++w)
          if (treg.test(o.reg + w)) return true;
      } else if (o.kind == Kind::Pred && o.reg != kPT && o.reg < 8 && tpred.test(o.reg)) {
        return true;
      }
    }
    return false;
  };
  for (size_t j = first; j <= last; ++j) {
    const Instr& ins = code.instr(j);
    bool t = reads_taint(ins);
    if (is_poll_load(ins)) {
      any_load = true;
      t = true;
    }
    if (!t) continue;
    for (const Operand& d : ins.dst) {
      if (d.kind == Kind::Reg && d.reg != kRZ) {
        for (unsigned w = 0; w < std::max<unsigned>(1, d.width) && d.reg + w < 255; ++w) treg.set(d.reg + w);
      } else if (d.kind == Kind::Pred && d.reg != kPT && d.reg < 8) {
        tpred.set(d.reg);
      }
    }
  }
  if (!any_load) return false;
  // Depth-first over the paths; a path is the instructions it runs (those a tainted guard skips are left out).
  std::vector<const Instr*> path;
  size_t budget = 20000;
  std::function<bool(size_t)> walk = [&](size_t j) -> bool {
    while (true) {
      if (j > last || j < first || budget == 0) return false;   // out of the loop, or out of budget
      --budget;
      const Instr& ins = code.instr(j);
      if (j == last) return kernel_polls_loop(path, kinds);   // the closing branch: the path has gone round
      const bool skipped = ins.guard != kPT && !ins.guard_uniform && tpred.test(ins.guard);
      switch (ins.op) {
        case Op::BRA: {
          const int64_t target = ins.src.empty() ? -1 : ins.src.back().imm;
          if (target < 0 || static_cast<uint64_t>(target) <= ins.pc) return false;   // another loop inside this one
          const size_t to = static_cast<size_t>(target) / 16;
          bool conditional = ins.guard != kPT, on_value = skipped;   // (a branch guarded by the polled value is not "skipped": it chooses)
          for (const Operand& o : ins.src)
            if (o.kind == Kind::Pred && o.reg != kPT) {
              conditional = true;
              on_value = on_value || (o.reg < 8 && tpred.test(o.reg));
            }
          if (!conditional) {
            j = to;
            continue;
          }
          const size_t fall = j + 1;
          const size_t mark = path.size();
          if (on_value) {   // the side that skips the work first: the branch taken
            if (walk(to)) return true;
            path.resize(mark);
            j = fall;
          } else {          // not on the polled value: either side may be the path; the fall-through first, then the target
            if (walk(fall)) return true;
            path.resize(mark);
            j = to;
          }
          continue;
        }
        case Op::EXIT: case Op::RET: case Op::BRX: case Op::JMP:
          if (ins.guard == kPT) return false;   // the path leaves the kernel or the loop
          j += 1;
          continue;
        case Op::CALL: {
          const int64_t target = ins.src.empty() ? -1 : ins.src.back().imm;
          if (target < 0 || ins.mnemonic != "CALL" || ins.mods.empty() || ins.mods[0] != "REL") return false;
          const size_t to = static_cast<size_t>(target) / 16;
          if (to >= code.count || !call_target_is_inert(code, to)) return false;
          j += 1;
          continue;
        }
        default:
          break;
      }
      if (!skipped) path.push_back(&ins);
      j += 1;
    }
  };
  return walk(first);
}

unsigned kernel_poll_kinds(const Module& m, const CubinKernel& k) {
  {
    std::lock_guard<std::mutex> g(m.polling_mu);
    if (const auto it = m.polling.find(k.name); it != m.polling.end()) return it->second;
  }
  std::vector<std::string> names = reachable(m, k.name);
  names.push_back(k.name);
  unsigned kinds = 0;
  for (const std::string& f : names) {
    const auto it = m.code_index.find(f == k.name ? k.text_section : ".text." + f);
    if (it == m.code_index.end()) continue;
    const Code& code = m.code[it->second];
    // (every loop is looked at: one that takes a lock decides what a small grid does, whatever the loops before it wait on)
    for (size_t i = 0; i < code.count && !(kinds & kPollAtomic); ++i) {
      const Instr& br = code.instr(i);
      if (br.op != Op::BRA || br.src.empty()) continue;
      const int64_t target = br.src.back().imm;
      if (target < 0 || static_cast<uint64_t>(target) > br.pc) continue;   // a branch back
      const size_t first = static_cast<size_t>(target) / 16;
      if (i - first > 400) continue;
      std::vector<const Instr*> body;
      for (size_t j = first; j <= i; ++j) body.push_back(&code.instr(j));
      if (!kernel_polls_loop(body, &kinds)) kernel_polls_conditional(code, first, i, &kinds);
    }
    if (kinds & kPollAtomic) break;
  }
  std::lock_guard<std::mutex> g(m.polling_mu);
  return m.polling.emplace(k.name, kinds).first->second;
}

// A kernel's Module::KernelStatics: the module's (made by the first launch of the kernel), or, for a module that load() did not make,
// one of the launch's own in `own`.
std::unique_ptr<Module::KernelStatics> compute_statics(const Module& m, const CubinKernel& k) {
  auto ks = std::make_unique<Module::KernelStatics>();
  for (const auto& [name, va] : m.bank_va) {
    // ".nv.constant<N>" for the module; ".nv.constant<N>.<kernel>" for ours.
    const size_t dot = name.find('.', 12);
    const unsigned bank = static_cast<unsigned>(std::stoul(name.substr(12, dot == std::string::npos ? std::string::npos : dot - 12)));
    if (dot != std::string::npos && name.substr(dot + 1) != k.name) continue;
    if (bank >= 32) continue;   // (a bank is named by five bits of an instruction)
    ks->bank_bound |= 1u << bank;
    ks->bank_va[bank] = va;
    ks->bank_size[bank] = m.cubin.section(name)->size;
  }
  ks->bank0_template = m.cubin.section(".nv.constant0." + k.name);
  const auto it = m.code_index.find(k.text_section);
  ks->entry = m.code[it->second].base;
  // (round 15: the module's names are read here, once a kernel, and not by every launch)
  if (m.sm >= 100) {
    for (const CubinSymbol& sym : m.cubin.symbols)
      if (sym.name == ".nv.reservedSmem.offset0") ks->alloc_handshake = static_cast<uint32_t>(sym.value);
      else if (sym.name == "__nv_reservedSMEM_tmem_allocation_pipeline_mbarrier") ks->alloc_mbar = static_cast<uint32_t>(sym.value);
  }
  for (const std::string& e : m.cubin.externs)
    if (e == "malloc" || e == "free") ks->heap_externs = true;
  return ks;
}

const Module::KernelStatics* kernel_statics(const Module& m, const CubinKernel& k, std::unique_ptr<const Module::KernelStatics>& own) {
  const size_t index = static_cast<size_t>(&k - m.cubin.kernels.data());
  if (!m.statics_slots || index >= m.cubin.kernels.size()) return (own = compute_statics(m, k)).get();
  std::atomic<const Module::KernelStatics*>& slot = m.statics_slots[index];
  if (const Module::KernelStatics* have = slot.load(std::memory_order_acquire)) return have;
  std::unique_ptr<const Module::KernelStatics> made = compute_statics(m, k);
  std::lock_guard<std::mutex> g(m.statics_mu);
  if (const Module::KernelStatics* have = slot.load(std::memory_order_relaxed)) return have;
  const Module::KernelStatics* raw = made.get();
  m.statics_owner.push_back(std::move(made));
  slot.store(raw, std::memory_order_release);
  return raw;
}

class Runner {
 public:
  Runner(const Module& m, const CubinKernel& k, const exec::LaunchConfig& cfg,
         const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem, const DeviceProfile& profile)
      : m_(m), k_(k), cfg_(cfg), mem_(mem), profile_(profile), max_steps_(sass_max_steps(cfg.max_steps)) {
    // A cooperative launch's grid-barrier workspace, as the PTX interpreter
    // makes it: 64 zeroed bytes, freed however the launch ends.
    if (cfg.cooperative) {
      coop_ws_ = mem.alloc(64);
      const uint8_t zero = 0;
      mem.fill(coop_ws_, &zero, 1, 64);
    }
    for (int d = 0; d < 3; ++d) {
      cshape_[d] = cfg.cluster[d] ? cfg.cluster[d] : 1;
      csize_ *= cshape_[d];
      clustered_ = clustered_ || cshape_[d] > 1;
    }
    // Each thread's local window: the kernel's frame, or the stack the
    // device gives every thread (cudaLimitStackSize), which alloca grows
    // into below the frame, whichever is larger.
    local_size_ = std::max<uint32_t>({k.min_stack, k.frame_size, 16,
                                      static_cast<uint32_t>(std::min<uint64_t>(cfg.stack_bytes, 1u << 24))});
    local_size_ = (local_size_ + 15) & ~15u;
    shared_size_ = static_cast<uint64_t>(k.shared_bytes) + cfg.shared_bytes;
    // The kernel's statics first: they hold what the module's names say (round 15), which used to be read here by every launch.
    kept_ = Module::launch_setup_kept();
    ks_ = kernel_statics(m, k, own_statics_);
    if (kept_) {
      alloc_handshake_ = ks_->alloc_handshake;
      alloc_mbar_ = ks_->alloc_mbar;
    } else if (m.sm >= 100) {
      for (const CubinSymbol& sym : m.cubin.symbols)
        if (sym.name == ".nv.reservedSmem.offset0") alloc_handshake_ = static_cast<uint32_t>(sym.value);
        else if (sym.name == "__nv_reservedSMEM_tmem_allocation_pipeline_mbarrier") alloc_mbar_ = static_cast<uint32_t>(sym.value);
    }
    // From compute capability 8.0 the driver reserves 1 KiB of shared memory
    // behind every block's own, which it rounds to its 128-byte allocation
    // unit (cooperative_groups keeps the scratch of multi-warp tiles there).
    // SR_SMEMSZ is the whole allocation, and the reserved region's begin is
    // SR_SMEMSZ less the reserved size the constant bank holds.
    if (const uint32_t r = profile_.reserved_smem_per_block()) {
      // From sm_90 ptxas puts the reserved region first, at offset 0, and
      // counts it in the kernel's .nv.shared section (400 bytes of
      // __shared__ make a 0x590-byte section, the variables from 0x400), so
      // there it is already inside the block's own.
      const uint64_t own = m.sm >= 90 && k.shared_bytes >= r ? k.shared_bytes - r : k.shared_bytes;
      kernel_shared_ = (own + cfg.shared_bytes + 127) / 128 * 128;
      shared_size_ = kernel_shared_ + r;
      smemsz_ = shared_size_;
    } else {
      kernel_shared_ = shared_size_;
      // Before 8.0 there is no reserved part, but the allocation is still
      // counted in its unit (256 bytes, cuda_occupancy.h), as the PTX path's
      // %total_smem_size counts it; ptxas reads that register as SR_SMEMSZ.
      // The window itself stays exact, so an overrun into the rounding is
      // still caught.
      smemsz_ = (shared_size_ + 255) / 256 * 256;
    }
    // VGPU_FASTPATH=0 sends every instruction down the general path, as it does for the PTX interpreter: the
    // plain-form ALU kernels (fast_alu), coalesced global accesses and shared-memory accesses inside the
    // block. For checking that the fast paths compute what the general one does.
    if (cfg_.env) env_ = *cfg_.env;   // (the runtime's one pass over the environment for all of the launch's variables, or one of our own)
    else env_ = exec::read_launch_env();
    if (const char* f = env_.fastpath; f && f[0] == '0') fast_ = false;
    race_ = env_.race && (env_.race[0] == '1' || env_.race[0] == '2');
    race_strict_ = race_ && env_.race[0] == '2';
    race_continue_ = env_.race_continue && env_.race_continue[0] == '1';
    if (race_) fast_ = false;   // (every access goes through mem_read / mem_write, where the detector looks)
    vgpu::exec::tc86::refresh_exact(env_.tc_exact);   // VGPU_TC_EXACT=0: the earlier sequential tensor sums
    vgpu::mufu::refresh(env_.mufu_exact);             // VGPU_MUFU_EXACT=0: MUFU at the host's precision, as before the card's unit was modelled
    if (tier::requested()) {
      const char* tr = env_.sass_trace;
      tier_ = fast_ && simd::enabled() && !(tr && *tr) && !race_;   // (the tier's shared accesses do not go through the detector)
      const char* ts = env_.tier_stats;
      tier_stats_ = tier_ && ts && (ts[0] == '1' || ts[0] == '2');
      const char* tc = env_.tier_chain;
      tier_chain_ = !(tc && tc[0] == '0');
    }
    entry_ = ks_->entry;
    build_bank0(args);
  }

  exec::LaunchStats run();
  void set_launches(Launches* dl) { dl_ = dl; }
  void keep_memory_counts() { memskip_ = false; }   // a launch whose counters are read (patch 0066)
  // kernel_poll_kinds and kernel_sees_block_order, from the kernel's statics once a launch has asked (round 15): each used to take the
  // module's lock and look the kernel's name up in a map for every launch.
  unsigned poll_kinds_kept() {
    if (!kept_) return kernel_poll_kinds(m_, k_);
    int v = ks_->poll_kinds.load(std::memory_order_relaxed);
    if (v < 0) ks_->poll_kinds.store(v = static_cast<int>(kernel_poll_kinds(m_, k_)), std::memory_order_relaxed);
    return static_cast<unsigned>(v);
  }
  bool sees_block_order_kept() {
    if (!kept_) return kernel_sees_block_order(m_, k_);
    int v = ks_->block_order.load(std::memory_order_relaxed);
    if (v < 0) ks_->block_order.store(v = kernel_sees_block_order(m_, k_) ? 1 : 0, std::memory_order_relaxed);
    return v != 0;
  }
  // For the tier's handlers (tier_ops.inc): the memory the launch runs on, and the interpreter's memory
  // instructions for the cases a handler leaves to it.
  MemoryManager& memory() { return mem_; }
  bool fastcount() const { return fastcount_; }
  uint32_t tier_sreg(const Block& blk, const Warp& w, unsigned idx, unsigned lane) const { return sreg(blk, w, idx, lane); }
  // The special registers a handler fills a warp's lanes with in one pass (S2R of TID.X/Y/Z, LANEID, CTAID, NTID): the lanes of
  // `ex` of d, exactly the values sreg() gives them one by one; false for any other register.
  bool tier_sreg_fill(const Block& blk, const Warp& w, unsigned idx, uint32_t* d, Mask ex) const;
  bool jit_exit_none(Block& blk, const Warp& w);   // tier_ops.inc: an EXIT no lane of the group takes, for generated code (linking)
  bool jit_call_ok(uint64_t target) const;         // tier_ops.inc: a CALL.REL's target is plain code, not a function the simulator provides
  int64_t jit_ret_target(Warp& w, unsigned r, Mask ex, Mask group, uint64_t base, uint64_t count, uint64_t pc0) const;   // tier_ops.inc: where a RET takes the whole group
  void tier_exec_mem(Block& blk, Warp& w, const Instr& ins, Mask ex) { exec_mem(blk, w, ins, ex); }
  uint32_t tier_cbank32(unsigned bank, uint64_t offset) const { return cbank32(bank, offset); }
  bool tier_int_sat_once() const { return profile_.numerics.tensor_int_sat_once; }   // numerics.tensor_int_sat_blocks: once
  // A float instruction as Runner::execute runs it: the 32-lane fast path first, then the general rule. The tier's handlers for the
  // forms whose result rules are more than a call of a SIMD kernel use this (so that the rules stay in one place, exec_ops.inc).
  void tier_float_op(Block& blk, Warp& w, const Instr& ins, Mask ex) {
    if (!fast_alu(w, ins, ex)) exec_float(blk, w, ins, ex);
  }
  // The `kind` argument of simd::Kernels::hmma for an f16 (0), bf16 (1) or tf32 (2) HMMA: the device's sum model (tc86::sum_model: bit 4 the
  // RTX 3060's rule, bit 5 an H100's) unless VGPU_TC_EXACT=0. exec_mma (exec_ops.inc) and the tier's HMMA handler both call this, so that the choice is made in one place.
  unsigned hmma_kernel_kind(unsigned kind) const { return kind | vgpu::exec::tc86::kernel_kind_bits(profile_); }
  ~Runner() {
    if (coop_ws_) {
      try {
        mem_.free(coop_ws_);
      } catch (const Error&) {
      }
    }
  }

 private:
  // ---- setup ----
  void build_bank0(const std::vector<std::vector<uint8_t>>& args);

  // ---- per-block ----
  void run_block(Block& blk);
  bool block_round(Block& blk, int slice);
  // VGPU_EXACT_THREADS: the launch's blocks on `threads` host threads, on trial (vgpu/memory.hpp, "exact parallel launches").
  // True: the trial committed, and memory and stats_ are those of the blocks run in order. False: nothing was changed (a trial that
  // was stopped has been undone) and the caller runs the blocks in order.
  bool run_exact(unsigned threads, uint64_t units);
  bool exact_trial_ = false;   // a trial is running: what depends on the host thread (the SM number of a big grid) stops it
  uint64_t fingerprint(const Block& blk) const;
  bool break_warpsync_standoff(Block& blk);
  bool break_bsync_standoff(Block& blk);
  void init_block(Block& blk, uint64_t linear);
  bool step_warp(Block& blk, Warp& w);
  void restore_uniforms(Warp& w, Mask group);
  // Progress inside a block (exec::LaunchPart::probe, Round sp61): the block run until its warps stand in a followed loop, read there, and in the first
  // block (`measure`) one warp run alone to time a turn of its loop. The block is left where it stands: the run is a copy's, thrown away.
  void probe_block(Block& blk, exec::LaunchPart& part, bool measure);
  // A block of a sample with bounded blocks (exec::LaunchPart::block_limit_s, Round sp75): true when the block was stopped at the limit (the
  // sample ends there).
  bool bounded_part_block(Block& blk, uint64_t unit, unsigned t, exec::LaunchPart& part, std::chrono::steady_clock::time_point part_t0);
  double part_block_limit_s_ = 0;
  int probe_loop_at(const exec::BlockProbe& p, uint64_t pc) const;
  bool probe_value(const Warp& w, const exec::ProbeOperand& o, unsigned lane, uint32_t* v) const;
  // A warp's turn: up to `limit` calls of step_warp, ending early when it cannot run or yields. With the tier, a call may do the work
  // of several (the chain, tier_ops.inc): `budget` tells it how many calls the turn has left, `extra` how many it took over.
  template <bool Tier>
  void turn(Block& blk, Warp& w, int limit, bool& progress) {
    for (int n = 0; n < limit; ++n) {
      if (!(w.alive & ~w.exited)) break;
      if constexpr (Tier) w.budget = static_cast<uint32_t>(limit - 1 - n);
      if (!step_warp(blk, w)) break;
      progress = true;
      if constexpr (Tier) {
        n += static_cast<int>(w.extra);
        w.extra = 0;
      }
      if (w.yield) break;
    }
  }
  bool tier_run(Block& blk, Warp& w, Mask group, uint64_t pick, const Code& code, const tier::Program& tp);   // tier_ops.inc
  // What tier_ctl hands back (two registers: the run loop's `at` and `all_at` stay out of memory): res 0 = not taken (the interpreter runs it),
  // 1 = taken, 2 = taken and every lane of the group now stands at `at`.
  struct CtlOut { uint64_t at; uint32_t res; };
  CtlOut tier_ctl(Block& blk, Warp& w, const tier::MOp& last, Mask group, unsigned glanes, uint64_t here, bool moved, const Code& code);   // tier_ops.inc
  template <bool Jit>
  [[gnu::always_inline]] inline bool tier_run_t(Block& blk, Warp& w, Mask group, uint64_t pick, const Code& code, const tier::Program& tp);   // tier_ops.inc: the run loop; Jit adds the hook of tier 2
  bool tier_run_jit(Block& blk, Warp& w, Mask group, uint64_t pick, const Code& code, const tier::Program& tp);   // tier_ops.inc: tier_run_t<true>, not inlined
  bool break_spin_wait(const std::vector<Block*>& blocks);
  void execute(Block& blk, Warp& w, const Instr& ins, Mask group, bool advance = true);
  bool fast_alu(Warp& w, const Instr& ins, Mask ex);   // exec_ops.inc
  bool fast_wide(Warp& w, const Instr& ins, Mask ex);   // exec_ops.inc: the wider forms fast_alu hands over
  bool fast_float(Warp& w, const Instr& ins, Mask ex);  // exec_ops.inc: the float forms fast_alu hands over

  // ---- state access ----
  const Instr& fetch(uint64_t addr, const Code** code_out = nullptr);
  uint32_t cbank32(unsigned bank, uint64_t offset) const;
  // 64-bit operands: a register pair inline, as read32/write32 do for one register; the rest out of line.
  [[gnu::always_inline]] uint64_t read64(Warp& w, const Operand& o, unsigned lane) {
    if (o.kind == Kind::Reg && o.reg != kRZ) [[likely]]
      return w.reg(o.reg, lane) | (static_cast<uint64_t>(w.reg(o.reg + 1, lane)) << 32);
    return read64_slow(w, o, lane);
  }
  [[gnu::always_inline]] void write64(Warp& w, const Operand& o, unsigned lane, uint64_t v) {
    if (o.kind == Kind::Reg && o.reg != kRZ) [[likely]] {
      w.reg(o.reg, lane) = static_cast<uint32_t>(v);
      if (o.reg + 1 != kRZ) w.reg(o.reg + 1, lane) = static_cast<uint32_t>(v >> 32);   // R254's partner is RZ
      return;
    }
    write64_slow(w, o, lane, v);
  }
  uint64_t read64_slow(Warp& w, const Operand& o, unsigned lane);
  void write64_slow(Warp& w, const Operand& o, unsigned lane, uint64_t v);
  bool pred(Warp& w, const Operand& o, unsigned lane) const;
  void set_pred(Warp& w, const Operand& o, unsigned lane, bool v);
  uint32_t sreg(const Block& blk, const Warp& w, unsigned idx, unsigned lane) const;

  // ---- memory ----
  enum class Space { Global, Shared, Local, Param };
  Space classify(uint64_t generic, uint64_t* offset) const;
  void mem_read(Block& blk, Warp& w, unsigned lane, Space s, uint64_t addr, void* out, uint32_t n);
  void mem_write(Block& blk, Warp& w, unsigned lane, Space s, uint64_t addr, const void* in, uint32_t n);
  uint64_t generic_addr(Warp& w, const Instr& ins, unsigned lane, const Operand& addr_op, bool wide);

  [[noreturn]] void fault(const Warp& w, const Instr& ins, unsigned lane, const std::string& why,
                          Err code = Err::OutOfBounds) const;
  // A load, store or atomic of `bytes` (a power of two) at an address that is not a multiple of it faults on a card
  // (cudaErrorMisalignedAddress, 716), whatever the space; compute-sanitizer reports it as a misaligned access.
  void check_aligned(const Warp& w, const Instr& ins, unsigned lane, uint64_t addr, uint32_t bytes, const char* what) const {
    if (bytes > 1 && (addr & (bytes - 1))) [[unlikely]]
      misaligned(w, ins, lane, addr, bytes, what);
  }
  [[noreturn]] void misaligned(const Warp& w, const Instr& ins, unsigned lane, uint64_t addr, uint32_t bytes, const char* what) const;

  // ---- instruction groups (exec_ops.inc) ----
  void exec_int(Block& blk, Warp& w, const Instr& ins, Mask ex);
  void exec_float(Block& blk, Warp& w, const Instr& ins, Mask ex);
  void exec_mem(Block& blk, Warp& w, const Instr& ins, Mask ex);
  void exec_warp(Block& blk, Warp& w, const Instr& ins, Mask ex, Mask group);
  void release_warpsync(Warp& w);   // exec_ops.inc
  void note_yield(Warp& w, Mask group);   // exec_ops.inc: a YIELD ran; does the group's state differ from the last one's?
  bool exec_control(Block& blk, Warp& w, const Instr& ins, Mask ex, Mask group);   // true: it set the pcs
  void exec_mma(Block& blk, Warp& w, const Instr& ins, Mask ex);
  void exec_gmma(Block& blk, Warp& w, const Instr& ins, Mask ex);   // warpgroup MMA
  struct GmmaForm {   // what exec_gmma decoded from the instruction, for gmma_fast
    unsigned N, K, desc_ur, sel;
    vgpu::exec::TileElem at, bt;
    bool int_form, acc32, sat, neg_a, neg_b, a_kmajor, b_kmajor, reg_a, sparse;
  };
  __attribute__((noinline, section(".text.unlikely"))) bool gmma_fast(Block& blk, Warp& w, const Instr& ins, Mask ex, const GmmaForm& f);
  void exec_tex(Block& blk, Warp& w, const Instr& ins, Mask ex);   // textures and surfaces
  void exec_syncs(Block& blk, Warp& w, const Instr& ins, Mask ex);   // mbarriers
  uint32_t mbar_offset(Block& blk, Warp& w, const Instr& ins, unsigned lane, bool ur_only, Block** owner);
  uint64_t mbar_arrive(Block& blk, uint32_t off, uint32_t arrivals, int64_t tx, bool drop);
  uint64_t mbar_arrive80(Block& blk, uint32_t off);
  void exec_tma(Block& blk, Warp& w, const Instr& ins, Mask ex);   // TMA and bulk copies
  void exec_tcgen05(Block& blk, Warp& w, const Instr& ins, Mask ex);   // sm_100's tensor core
  void exec_async_store(Block& blk, Warp& w, const Instr& ins, Mask ex);   // STAS, REDAS
  void exec_clc(Block& blk, Warp& w, const Instr& ins, Mask ex);           // UGETNEXTWORKID
  Block& shared_block(Block& blk, uint64_t addr, uint32_t* off);
  Block& cluster_block(Block& blk, uint32_t rank);
  void run_cluster(uint64_t k, unsigned worker);        // one cluster's blocks, together
  void build_cluster(uint64_t k, unsigned worker, Block* blocks, Cluster& cl);   // cluster k's blocks, set up
  void cluster_barrier_check(Block& blk);                // UCGABAR: complete the phase if all are in
  void builtin_call(Block& blk, Warp& w, const Instr& ins, Mask ex, const std::string& name);
  bool device_runtime_call(Block& blk, Warp& w, const Instr& ins, Mask ex, const std::string& name);
  const size_t* kernel_at(uint64_t code_addr);   // the module's kernel whose code starts there
  const exec::KernelRef* ptx_kernel(size_t idx);   // the PTX engine's record of that kernel, if it has one
  uint32_t ival(Warp& w, const Operand& o, unsigned lane);   // with -/~ applied
  // Operand access, inline for the common case -- a register -- since every
  // instruction makes it once per lane per operand; the rest out of line.
  [[gnu::always_inline]] uint32_t read32(Warp& w, const Operand& o, unsigned lane) {
    if (o.kind == Kind::Reg) [[likely]] return o.reg == kRZ ? 0 : w.reg(o.reg, lane);
    return read32_slow(w, o, lane);
  }
  [[gnu::always_inline]] void write32(Warp& w, const Operand& o, unsigned lane, uint32_t v) {
    if (o.kind == Kind::Reg) [[likely]] {
      if (o.reg != kRZ) w.reg(o.reg, lane) = v;
      return;
    }
    write32_slow(w, o, lane, v);
  }
  uint32_t read32_slow(Warp& w, const Operand& o, unsigned lane);
  void write32_slow(Warp& w, const Operand& o, unsigned lane, uint32_t v);

  const Module& m_;
  const CubinKernel& k_;
  const exec::LaunchConfig& cfg_;
  MemoryManager& mem_;
  const DeviceProfile& profile_;
  const uint64_t max_steps_;   // the step budget of a warp (cfg_.max_steps, or VGPU_MAX_STEPS)
  // VGPU_RACE=1 (2: stores that change nothing count too), VGPU_RACE_CONTINUE=1: shared-memory accesses between warps with no barrier
  // between them are reported, as the PTX engine's detector does (vgpu/diagnostics.md). Sampled at launch.
  bool race_ = false, race_strict_ = false, race_continue_ = false;
  void race_note(Block& blk, Warp& w, unsigned lane, uint64_t off, uint32_t n, bool is_write, const void* data);
  void race_report(const Warp& w, unsigned lane, const char* what, uint64_t word, uint32_t other_warp, uint32_t n);
  void race_emit(const Warp& w, unsigned lane, const char* what, const std::string& msg);
  // VGPU_RACE on global memory, between blocks (vgpu/exec/global_race.hpp); null when off.
  std::unique_ptr<exec::GlobalRaces> global_races_;
  uint32_t linear_id(const Block& blk) const { return blk.ctaid[0] + cfg_.grid[0] * (blk.ctaid[1] + cfg_.grid[1] * blk.ctaid[2]); }
  void race_global(const Block& blk, const Warp& w, unsigned lane, uint64_t a, uint32_t n, bool is_write, const void* data);
  exec::LaunchEnv env_;   // the launch's environment variables, read once at its start
  bool fast_ = true;   // VGPU_FASTPATH, sampled at launch
  bool kept_ = true;   // Module::launch_setup_kept(), sampled at launch
  bool memskip_ = exec::turbo_counters::skip_memory_counts();   // turbo without a reader: no memory counters (patch 0066)
  bool fastcount_ = exec::memcount::fast();   // VGPU_FASTCOUNT, sampled at launch (the tier asks it for every global access: the function-static answer is two loads through the GOT)
  // The pre-decoded tier (src/sass/tier.hpp): on unless VGPU_TIER=0, with the fast paths and the SIMD kernels it is held to on and
  // no per-instruction trace. tier_stats_: VGPU_TIER_STATS=1 counts what ran where.
  bool tier_ = false;
  bool tier_stats_ = false;
  const bool jit_link_ = jit::link_requested();   // VGPU_JIT_LINK=1: linking in generated code (jit.hpp, Ctx::olo)
  bool tier_chain_ = true;   // VGPU_TIER_CHAIN=0: one run per call of step_warp, as the interpreter's (tier_ops.inc)
  std::vector<uint8_t> bank0_;
  const Module::KernelStatics* ks_ = nullptr;
  std::unique_ptr<const Module::KernelStatics> own_statics_;   // for a module that load() did not make
  uint64_t entry_ = 0;
  uint64_t coop_ws_ = 0;
  uint32_t local_size_ = 0;
  uint64_t shared_size_ = 0;
  uint64_t kernel_shared_ = 0;   // the block's own shared memory, rounded (see shared_size_)
  // Where ptxas keeps its two-CTA Tensor Memory allocation handshake in the
  // driver's reserved shared memory (.nv.reservedSmem.offset0), or ~0u.
  uint32_t alloc_handshake_ = ~0u;
  // CUDA 12.8's ptxas names the handshake's mbarrier (__nv_reservedSMEM_tmem_
  // allocation_pipeline_mbarrier, at 0x58 beside separate phase, mask and
  // parity words) where CUDA 13's keeps it eight bytes into one 32-byte
  // struct; ~0u when the module is the latter's.
  uint32_t alloc_mbar_ = ~0u;
  void seed_alloc_handshake(Block& blk);   // by the block's rank in its pair
  uint64_t smemsz_ = 0;          // SR_SMEMSZ: the whole allocation, in allocation units
  uint32_t block_threads_ = 0;
  // SR_TID.X/Y/Z of every thread of the block, by thread number (a warp's rows are 32-aligned): one divide-free pass at launch
  // instead of two divides per lane per S2R. Valid for the warps of the block (block_threads_ rounded up to 32).
  uint32_t tid_tab_[3][1024 + 32];
  void build_tid_tab();
  // Thread-block clusters: the shape (1x1x1 without one), its size, and
  // whether the launch has clusters at all (any dimension over 1, as the PTX
  // engine counts %is_explicit_cluster).
  std::array<uint32_t, 3> cshape_{1, 1, 1};
  uint32_t csize_ = 1;
  bool clustered_ = false;
  // The launch's units of work -- blocks, or clusters -- handed out in order;
  // cluster launch control's try_cancel takes the next one, which then never
  // runs.
  std::atomic<uint64_t> next_unit_{0};
  uint64_t units_ = 0;
  exec::LaunchStats stats_;
  // Adds one thread's counters to the launch's (out of line: the one-thread path never calls it).
  [[gnu::noinline]] void merge_stats(const exec::LaunchStats& mine) {
    std::lock_guard<std::mutex> g(stats_mu_);
    stats_.add(mine);
  }
  std::mutex stats_mu_;
  Launches* dl_ = nullptr;   // where device-side launches go (dynamic parallelism)
  std::map<uint64_t, size_t> kernel_by_code_;
  std::map<size_t, const exec::KernelRef*> ptx_refs_;
  std::once_flag kernel_by_code_once_;
  // The heap malloc() draws from, shared by every launch on the device.
};

// Runs one child grid: what devrt's run_children calls for each. `base` is the
// launch of the grid whose children these are (a child differs from it in its
// shape); `sink` takes the counters.
struct ChildRunner {
  const Module& m;
  const exec::LaunchConfig& base;
  MemoryManager& mem;
  const DeviceProfile& profile;
  exec::LaunchStats* sink;
  void add_stats(const exec::LaunchStats& s) {
    if (sink) sink->add(s);
  }
  void operator()(Child& c, Launches& out);
};

// ---- setup -------------------------------------------------------------------

// Bank 0 as the driver fills it for this launch (layout read from what ptxas
// emits for these fields; nvidia/docs/sass.md):
//   0x00 block size x, y, z        0x0c grid size x, y, z
//   0x18 the shared window (64)    0x20 the local window (64)
//   0x28 the initial stack pointer (each thread's local memory size)
//   0x118 the global memory descriptor (64), which .E loads name
//   param_base: the parameters, laid out as .nv.info says
void Runner::build_bank0(const std::vector<std::vector<uint8_t>>& args) {
  const CubinSection* tmpl = ks_->bank0_template;
  bank0_.assign(std::max<size_t>(tmpl ? tmpl->size : 0, k_.param_base + k_.param_size + 16), 0);
  if (tmpl && !tmpl->bytes.empty()) std::memcpy(bank0_.data(), tmpl->bytes.data(), tmpl->bytes.size());
  const auto put32 = [&](size_t off, uint32_t v) { std::memcpy(&bank0_[off], &v, 4); };
  const auto put64 = [&](size_t off, uint64_t v) { std::memcpy(&bank0_[off], &v, 8); };
  // The driver's fields, where each generation keeps them (read from what
  // ptxas emits for blockDim, gridDim, the windows, the stack, the memory
  // descriptor and %envreg1/2):
  //                      ntid   nctaid  shared  local   stack  window-lo  desc   envreg1/2
  //   sm_75-sm_89        0x0    0xc     0x18    0x20    0x28   -          0x118  0x8c/0x90
  //   sm_90              0x0    0xc     SWINHI  0x20    0x28   0xd0       0x208  0x44/0x48
  //   sm_100, sm_120     0x360  0x370   SWINHI  0x2f8   0x37c  0x120      0x358  0x254/0x258
  // (SWINHI: the shared window's high word comes from a special register.)
  // From 0x40 on sm_100 (ptxas 13.5, sm_100a): a byte per SM, read at (SR_VIRTID >> 22) & 0x7f, whose bit 0 is
  // %locality_domain_id and bit 2 %locality_domain_supplemental_sm (PTX ISA 9.5). Left zero: one locality domain whose
  // guaranteed set is every SM, as the PTX engine has it (interpreter.cpp, Sreg::LocalityDomainId).
  const int sm = m_.sm;
  const size_t ntid = sm >= 100 ? 0x360 : 0x0, nctaid = sm >= 100 ? 0x370 : 0xc;
  const size_t local = sm >= 100 ? 0x2f8 : 0x20, stackf = sm >= 100 ? 0x37c : 0x28;
  if (bank0_.size() < 0x400) bank0_.resize(std::max<size_t>(bank0_.size(), sm >= 100 ? 0x380 : 0x220), 0);
  for (int i = 0; i < 3; ++i) {
    put32(ntid + 4 * i, cfg_.block[i]);
    put32(nctaid + 4 * i, cfg_.grid[i]);
  }
  if (sm < 90) put64(0x18, kSharedWindow);
  // %nsmid, which ptxas reads from bank 0 rather than a special register:
  // the SM count, which SR_VIRTUALSMID stays below.
  put32(sm >= 100 ? 0x2d0 : 0x10c, profile_.limits.multiprocessors);
  // The reserved shared memory (see shared_size_): its size, which ptxas
  // subtracts from SR_SMEMSZ for %reserved_smem_offset_begin, and before
  // sm_90 %reserved_smem_offset_end (the 0x120 bytes the driver uses past
  // the begin, as an RTX 3060 reports) and _1, the start of what is left.
  // The shared-memory size registers, as ptxas compiles them (checked on the
  // SASS CUDA 13.0's ptxas writes for sm_75 to sm_120): %dynamic_smem_size is
  // a bank-0 word, the launch's dynamic bytes; %total_smem_size is SR_SMEMSZ
  // less the reserved size below; and from sm_90 %aggr_smem_size is SR_SMEMSZ
  // clamped by another bank-0 word. What the hardware keeps there was not
  // measurable here (no sm_90 card), so it holds the allocation itself and
  // the clamp gives the PTX ISA's answer, which the PTX path gives too. sm_100
  // indexes both words by SR_CgaSize, which is 0 here.
  put32(sm >= 100 ? 0x2ac : 0x2c, cfg_.shared_bytes);
  if (sm >= 90) put32(sm >= 100 ? 0x2bc : 0x13c, static_cast<uint32_t>(smemsz_));
  if (const uint32_t r = profile_.reserved_smem_per_block()) {
    put32(sm >= 100 ? 0x16c : 0x114, r);
    if (sm < 90) {
      put32(0x120, static_cast<uint32_t>(kernel_shared_ + 0x120));
      put32(0x124, static_cast<uint32_t>(kernel_shared_));
    }
  }
  // sm_120: the two reserved-region words ptxas reads for %reserved_smem_offset_end and _1 (indexed by SR_CgaSize, 0 here) as an RTX PRO 6000 Blackwell Server
  // Edition holds them (#752, measured 2026-11-29): end 0x160 (0x40 + the 0x120 bytes the driver uses), _1 0x40; the other three registers are constants of the
  // code (begin 0, cap 0x400, _0 0x40). The same for every static and dynamic size. sm_100 is not measured and keeps 0.
  if (sm == 120 && bank0_.size() >= 0x280) {
    put32(0x278, 0x160);
    put32(0x27c, 0x40);
  }
  // Where the non-global windows start (a pointer at or past it is not
  // global), and the parameter window: bank 0's own address before sm_90,
  // the parameters' from it.
  const uint64_t bound = std::min({kConstWindow, kSharedWindow, kLocalWindow, kParamWindow});
  if (sm >= 90) put64(sm >= 100 ? 0x120 : 0xd0, bound);
  if (sm < 90) {
    put64(0x40, kParamWindow);
    put64(0x50, bound);
  } else {
    put64(sm >= 100 ? 0x348 : 0x198, kParamWindow + k_.param_base);
  }
  put64(local, kLocalWindow);
  put32(stackf, local_size_);
  put64(sm >= 100 ? 0x358 : sm >= 90 ? 0x208 : 0x118, 0);   // the descriptor's bits are a cache policy
  // The cluster's shape (sm_90+), which ptxas reads to compute %cluster_*
  // and %clusterid -- dividing by multiplying with the shape's reciprocals,
  // as floats rounded up so that the truncated products are exact:
  //                  explicit  shape  1/shape  clusters  CTAs
  //   sm_90          0x140     0x144  0x150    0x15c     0x188
  //   sm_100, 120    0x36c     0x2a0  0x2b0    0x2c0     0x2cc
  // (sm_100 indexes the table by SR_CgaSize, which is 0 here.) explicit is
  // 1 with a cluster: %is_explicit_cluster, and cluster.sync()'s choice
  // between the cluster barrier and a block barrier, test it for 1.
  if (sm >= 90) {
    const size_t shape = sm >= 100 ? 0x2a0 : 0x144, recip = sm >= 100 ? 0x2b0 : 0x150;
    const size_t count = sm >= 100 ? 0x2c0 : 0x15c, ctas = sm >= 100 ? 0x2cc : 0x188;
    put32(sm >= 100 ? 0x36c : 0x140, clustered_ ? 1 : 0);
    for (int i = 0; i < 3; ++i) {
      put32(shape + 4 * i, cshape_[i]);
      float r = static_cast<float>(1.0 / cshape_[i]);
      if (static_cast<double>(r) < 1.0 / cshape_[i]) r = std::nextafter(r, 2.0f);
      std::memcpy(&bank0_[recip + 4 * i], &r, 4);
      put32(count + 4 * i, cfg_.grid[i] / cshape_[i]);
    }
    put32(ctas, csize_);
  }
  // %current_graph_exec (cudaGetCurrentGraphExec): the device graph this
  // kernel runs in, or 0. ptxas loads it from bank 0 at 0x120 on sm_75, 0x130
  // on sm_80-sm_89, 0x190 on sm_90 and 0x2e8 from sm_100 (CUDA 12.0's and
  // 13.0's alike). On an RTX 3060 the sm_86 load returned the executable
  // graph's own handle, and 0 in a kernel outside a device graph.
  put64(sm >= 100 ? 0x2e8 : sm >= 90 ? 0x190 : sm >= 80 ? 0x130 : 0x120, cfg_.current_graph_exec);
  // PTX's %envreg1/%envreg2: a cooperative launch's grid barrier workspace,
  // high word first. cg::this_grid().sync() traps when it is zero, which is
  // what an ordinary launch of a grid-sync kernel gets.
  const uint64_t ws = coop_ws_ ? coop_ws_ : cfg_.coop_workspace;
  const size_t env1 = sm >= 100 ? 0x254 : sm >= 90 ? 0x44 : 0x8c;
  put32(env1, static_cast<uint32_t>(ws >> 32));
  put32(env1 + 4, static_cast<uint32_t>(ws));
  if (args.size() != k_.params.size())
    throw Error(Err::InvalidValue, "kernel " + k_.name + " takes " + std::to_string(k_.params.size()) +
                                       " parameters, the launch passed " + std::to_string(args.size()));
  for (size_t i = 0; i < args.size(); ++i) {
    const CubinParam& p = k_.params[i];
    if (args[i].size() != p.size)
      throw Error(Err::InvalidValue, "kernel " + k_.name + " parameter " + std::to_string(i) + " is " +
                                         std::to_string(p.size) + " bytes, the launch passed " +
                                         std::to_string(args[i].size()));
    std::memcpy(&bank0_[k_.param_base + p.offset], args[i].data(), p.size);
  }
}

uint32_t Runner::cbank32(unsigned bank, uint64_t offset) const {
  if (bank == 0) {
    if (offset + 4 > bank0_.size()) return 0;
    uint32_t v;
    std::memcpy(&v, &bank0_[offset], 4);
    return v;
  }
  if (bank >= 32 || !((ks_->bank_bound >> bank) & 1) || offset + 4 > ks_->bank_size[bank]) return 0;   // unbound: reads zero
  return static_cast<uint32_t>(mem_.load_scalar(ks_->bank_va[bank] + offset, 4));
}

// ---- fetch and operands --------------------------------------------------------

const Instr& Runner::fetch(uint64_t addr, const Code** code_out) {
  const Code* c = m_.code_at(addr);
  if (!c) throw Fault("jump to 0x" + [&] { char b[24]; std::snprintf(b, sizeof b, "%llx", (unsigned long long)addr); return std::string(b); }() + ", which is not code");
  if (code_out) *code_out = c;
  return c->instr((addr - c->base) / 16);
}

uint32_t Runner::read32_slow(Warp& w, const Operand& o, unsigned lane) {
  switch (o.kind) {
    case Kind::Reg: return o.reg == kRZ ? 0 : w.reg(o.reg, lane);
    case Kind::UReg: return o.reg >= (m_.sm >= 100 ? 255u : 63u) ? 0 : w.ur[o.reg];
    case Kind::Imm: return static_cast<uint32_t>(o.imm);
    case Kind::FImm: return o.fbits;
    case Kind::CBank: return cbank32(o.reg, static_cast<uint64_t>(o.imm));
    case Kind::UCBank: {
      // cx[URn][off]: the bank is URn's upper half, the offset its low 16 bits plus the immediate.
      const uint32_t u = w.ur[o.reg];
      return cbank32(u >> 16, (u & 0xffff) + static_cast<uint64_t>(o.imm));
    }
    default: return 0;
  }
}

uint64_t Runner::read64_slow(Warp& w, const Operand& o, unsigned lane) {
  switch (o.kind) {
    case Kind::Reg:
      if (o.reg == kRZ) return 0;
      return w.reg(o.reg, lane) | (static_cast<uint64_t>(w.reg(o.reg + 1, lane)) << 32);
    case Kind::UReg: {
      const unsigned z = m_.sm >= 100 ? 255u : 63u;
      if (o.reg >= z) return 0;
      return w.ur[o.reg] | (static_cast<uint64_t>(w.ur[o.reg + 1]) << 32);
    }
    case Kind::CBank:
      return cbank32(o.reg, static_cast<uint64_t>(o.imm)) |
             (static_cast<uint64_t>(cbank32(o.reg, static_cast<uint64_t>(o.imm) + 4)) << 32);
    case Kind::Imm:
      // A 64-bit immediate (sm_120's MOV.64, SEL.64), or a 32-bit one
      // extended as the op's signedness decoded it: nvdisasm prints
      // ISETP.GT.S64's -0x1, and the compare is against -1, not 0xffffffff.
      return static_cast<uint64_t>(o.imm);
    default: return static_cast<uint64_t>(read32(w, o, lane));
  }
}

void Runner::write32_slow(Warp& w, const Operand& o, unsigned /*lane*/, uint32_t v) {
  if (o.kind == Kind::UReg) {
    if (o.reg >= (m_.sm >= 100 ? 255u : 63u)) return;
    w.ur[o.reg] = v;
  }
}

void Runner::write64_slow(Warp& w, const Operand& o, unsigned lane, uint64_t v) {
  write32(w, o, lane, static_cast<uint32_t>(v));
  if (o.kind == Kind::Reg && o.reg == kRZ) return;
  Operand hi = o;
  hi.reg = o.reg + 1;
  write32(w, hi, lane, static_cast<uint32_t>(v >> 32));
}

bool Runner::pred(Warp& w, const Operand& o, unsigned lane) const {
  bool v;
  if (o.kind == Kind::UPred) v = o.reg == kPT ? true : w.up[o.reg];
  else v = o.reg == kPT ? true : ((w.p[o.reg] >> lane) & 1) != 0;
  return v != o.neg;
}

void Runner::set_pred(Warp& w, const Operand& o, unsigned lane, bool v) {
  if (o.reg == kPT) return;
  if (o.kind == Kind::UPred) {
    w.up[o.reg] = v;
    return;
  }
  if (v) w.p[o.reg] |= Mask{1} << lane;
  else w.p[o.reg] &= ~(Mask{1} << lane);
}

// tid % bx, (tid / bx) % by and tid / (bx * by) for each tid, by counters (the lanes past the block's last thread continue the
// count: z keeps growing, as the division gives it).
[[gnu::noinline]] void Runner::build_tid_tab() {
  const uint32_t n = (block_threads_ + 31) & ~31u;
  const uint32_t bx = cfg_.block[0], by = cfg_.block[1];
  uint32_t x = 0, y = 0, z = 0;
  for (uint32_t t = 0; t < n; ++t) {
    tid_tab_[0][t] = x;
    tid_tab_[1][t] = y;
    tid_tab_[2][t] = z;
    if (++x == bx) {
      x = 0;
      if (++y == by) {
        y = 0;
        ++z;
      }
    }
  }
}

[[gnu::noinline]] bool Runner::tier_sreg_fill(const Block& blk, const Warp& w, unsigned idx, uint32_t* d, Mask ex) const {
  const uint32_t* src = nullptr;
  uint32_t v = 0;
  switch (idx) {
    case 0x21: src = &tid_tab_[0][w.index * 32]; break;
    case 0x22: src = &tid_tab_[1][w.index * 32]; break;
    case 0x23: src = &tid_tab_[2][w.index * 32]; break;
    case 0x00:
      exec::sasslanes::lane_ids(d, ex);
      return true;
    case 0x25: v = blk.ctaid[0]; break;
    case 0x26: v = blk.ctaid[1]; break;
    case 0x27: v = blk.ctaid[2]; break;
    case 0x28: v = block_threads_; break;
    default: return false;
  }
  if (src) {
    if (ex == kAll) std::memcpy(d, src, 32 * sizeof(uint32_t));
    else
      for (Mask m = ex; m; m &= m - 1) {
        const unsigned l = static_cast<unsigned>(std::countr_zero(m));
        d[l] = src[l];
      }
  } else {
    exec::sasslanes::fill_lanes(d, ex, v);
  }
  return true;
}

uint32_t Runner::sreg(const Block& blk, const Warp& w, unsigned idx, unsigned lane) const {
  const uint32_t tid = w.index * 32 + lane;
  switch (idx) {
    case 0x00: return lane;                                             // SR_LANEID
    case 0x21: return tid_tab_[0][tid];                                 // SR_TID.X
    case 0x22: return tid_tab_[1][tid];                                 // SR_TID.Y
    case 0x23: return tid_tab_[2][tid];                                 // SR_TID.Z
    case 0x25: return blk.ctaid[0];
    case 0x26: return blk.ctaid[1];
    case 0x27: return blk.ctaid[2];
    case 0x38: return Mask{1} << lane;                                  // SR_EQMASK
    case 0x39: return (Mask{1} << lane) - 1;                            // SR_LTMASK
    case 0x3a: return lane == 31 ? kAll : (Mask{2} << lane) - 1;        // SR_LEMASK
    case 0x3b: return lane == 31 ? 0 : ~((Mask{2} << lane) - 1);        // SR_GTMASK
    case 0x3c: return ~((Mask{1} << lane) - 1);                         // SR_GEMASK
    case 0x50: case 0x51: case 0x52: case 0x53: case 0x01: {
      // The clocks: a count of instructions this warp has run, which is the
      // only honest clock a functional simulator has.
      // (The global timer, 0x52 and 0x53, is the same count plus what its reads have been charged.)
      const uint64_t t = (idx == 0x52 || idx == 0x53) ? w.steps + w.timer_extra : w.steps;
      return (idx == 0x51 || idx == 0x53) ? static_cast<uint32_t>(t >> 32) : static_cast<uint32_t>(t);
    }
    case 0x32: return static_cast<uint32_t>(smemsz_);                   // SR_SMEMSZ
    case 0x2f: return static_cast<uint32_t>(kSharedWindow >> 32);       // SR_SWINHI
    case 0x88: return blk.rank;                                         // SR_CgaCtaId: the rank in the cluster
    case 0x43: {   // SR_VIRTUALSMID (%smid), by the PTX engine's rule
      // Distinct among the blocks resident at once, as a CTA's SM is on the
      // hardware: a grid that fits the device (or a cooperative one) by its
      // linear order, a larger one by the host thread running it -- thread
      // t's rank-r block is SM t * cluster size + r, and the launch caps its
      // threads so that fits. CUTLASS's grouped GEMMs keep a tensor map per
      // SM; read as 0, every CTA rewrote the same one.
      const uint32_t sms = profile_.limits.multiprocessors;
      if (!sms) return 0;
      const uint64_t linear = blk.ctaid[0] + uint64_t{blk.ctaid[1]} * cfg_.grid[0] +
                              uint64_t{blk.ctaid[2]} * cfg_.grid[0] * cfg_.grid[1];
      const uint64_t blocks = uint64_t{cfg_.grid[0]} * cfg_.grid[1] * cfg_.grid[2];
      if (cfg_.cooperative || blocks <= sms) return static_cast<uint32_t>(linear % sms);
      const uint64_t size = clustered_ ? csize_ : 1;
      if (exact_trial_) {   // (the number below is the host thread's: in order it is thread 0's for every block)
        mem_.spec_stop("the kernel read its SM number on a grid larger than the device");
        throw MemoryManager::SpecStop{};
      }
      memo::g_smid_by_worker.store(true, std::memory_order_relaxed);
      return static_cast<uint32_t>((uint64_t{blk.worker} * size + blk.rank) % sms);
    }
    case 0x8a: return 0;                                                // SR_CgaSize (bank 0's envregs at +0)
    case 0x28: return block_threads_;                                   // SR_NTID
    default: return 0;
  }
}

// ---- memory --------------------------------------------------------------------

Runner::Space Runner::classify(uint64_t g, uint64_t* off) const {
  if (g >= kSharedWindow && g < kSharedWindow + (uint64_t{1} << 32)) {
    *off = g - kSharedWindow;
    return Space::Shared;
  }
  if (g >= kLocalWindow && g < kLocalWindow + (uint64_t{1} << 32)) {
    *off = g - kLocalWindow;
    return Space::Local;
  }
  if (g >= kParamWindow && g < kParamWindow + (uint64_t{1} << 32)) {
    *off = g - kParamWindow;
    return Space::Param;
  }
  if (g >= kConstWindow && g < kConstWindow + (uint64_t{1} << 32)) {
    // __constant__ data: a global address of the allocation that holds bank 3
    *off = (ks_->bank_bound >> 3) & 1 ? ks_->bank_va[3] + (g - kConstWindow) : g;
    return Space::Global;
  }
  *off = g;
  return Space::Global;
}

// The block whose shared memory a shared address names: ptxas keeps the
// block's rank in its cluster in bits 24 up of every shared address (its
// own included: shared::cta addresses are SR_CgaCtaId << 24 | offset, and
// mapa swaps the rank), and the offset below.
Block& Runner::shared_block(Block& blk, uint64_t addr, uint32_t* off) {
  *off = static_cast<uint32_t>(addr) & 0xffffff;
  const uint32_t rank = static_cast<uint32_t>(addr >> 24);
  if (rank == blk.rank) return blk;
  if (!blk.cluster || rank >= blk.cluster->blocks.size()) {
    char b[160];
    std::snprintf(b, sizeof b, "a shared address (0x%llx) naming block %u of a cluster of %zu",
                  static_cast<unsigned long long>(addr), rank, blk.cluster ? blk.cluster->blocks.size() : size_t{1});
    throw Fault(b);
  }
  Block& to = *blk.cluster->blocks[rank];
  bool live = false;
  for (const Warp& w : to.warps) live = live || (w.alive & ~w.exited);
  // A block that exits takes its shared memory with it: cluster.sync()
  // before exiting is what keeps a peer's reads valid.
  if (!live) throw Fault("shared memory of block " + std::to_string(rank) + " of the cluster, which has exited");
  return to;
}

void Runner::mem_read(Block& blk, Warp& w, unsigned lane, Space s, uint64_t a, void* out, uint32_t n) {
  switch (s) {
    case Space::Shared: {
      uint32_t off;
      Block& b = shared_block(blk, a, &off);
      if (uint64_t{off} + n > b.shared.size())
        throw Fault("shared read of " + std::to_string(n) + " bytes at 0x" + [&] { char t[24]; std::snprintf(t, sizeof t, "%llx", (unsigned long long)a); return std::string(t); }() +
                    ", past the block's " + std::to_string(b.shared.size()) + " bytes");
      if (race_ && &b == &blk) [[unlikely]] race_note(blk, w, lane, off, n, false, nullptr);
      std::memcpy(out, &b.shared[off], n);
      return;
    }
    case Space::Local:
      if (a + n > w.local_size)
        throw Fault("local read of " + std::to_string(n) + " bytes at 0x" + [&] { char b[24]; std::snprintf(b, sizeof b, "%llx", (unsigned long long)a); return std::string(b); }() +
                    ", past the thread's " + std::to_string(w.local_size) + " bytes");
      if (w.local.empty()) w.local.assign(size_t{w.local_size} * 32, 0);
      std::memcpy(out, &w.local[lane * w.local_size + a], n);
      return;
    case Space::Global:
      if (n <= 8 && (a % n) == 0) {
        const uint64_t v = mem_.load_scalar(a, n);
        std::memcpy(out, &v, n);
      } else {
        mem_.read(a, out, n);
      }
      if (global_races_) [[unlikely]] race_global(blk, w, lane, a, n, false, nullptr);
      return;
    case Space::Param:
      if (a + n > bank0_.size())
        throw Fault("parameter read of " + std::to_string(n) + " bytes past the kernel's " +
                    std::to_string(bank0_.size()) + "-byte constant bank");
      std::memcpy(out, &bank0_[a], n);
      return;
  }
}

void Runner::mem_write(Block& blk, Warp& w, unsigned lane, Space s, uint64_t a, const void* in, uint32_t n) {
  w.idle_yields = 0;   // a store is progress (an atomic that changed nothing puts the count back)
  switch (s) {
    case Space::Shared: {
      uint32_t off;
      Block& b = shared_block(blk, a, &off);
      if (uint64_t{off} + n > b.shared.size())
        throw Fault("shared write of " + std::to_string(n) + " bytes past the block's " + std::to_string(b.shared.size()) + " bytes");
      if (race_ && &b == &blk) [[unlikely]] race_note(blk, w, lane, off, n, true, in);
      std::memcpy(&b.shared[off], in, n);
      return;
    }
    case Space::Local:
      if (a + n > w.local_size)
        throw Fault("local write of " + std::to_string(n) + " bytes past the thread's " + std::to_string(w.local_size) + " bytes");
      if (w.local.empty()) w.local.assign(size_t{w.local_size} * 32, 0);
      std::memcpy(&w.local[lane * w.local_size + a], in, n);
      return;
    case Space::Global:
      if (global_races_) [[unlikely]] race_global(blk, w, lane, a, n, true, in);
      if (n <= 8 && (a % n) == 0) {
        uint64_t v = 0;
        std::memcpy(&v, in, n);
        mem_.store_scalar(a, n, v);
      } else {
        mem_.write(a, in, n);
      }
      return;
    case Space::Param:
      throw Fault("a store into the kernel's parameters (constant memory)");
  }
}

[[noreturn]] void Runner::fault(const Warp& w, const Instr& ins, unsigned lane, const std::string& why,
                                Err code) const {
  char at[64];
  std::snprintf(at, sizeof at, ", warp %u lane %u, at 0x%llx (", w.index, lane, static_cast<unsigned long long>(ins.pc));
  throw Error(code, "SASS kernel " + k_.name + at + to_text(ins) + "): " + why);
}

void Runner::race_report(const Warp& w, unsigned lane, const char* what, uint64_t word, uint32_t other_warp, uint32_t) {
  std::string at = ", warp " + std::to_string(w.index) + " lane " + std::to_string(lane);
  if (const Instr* ins = g_race_ins) {
    char pc[48];
    std::snprintf(pc, sizeof pc, ", at 0x%llx (", static_cast<unsigned long long>(ins->pc));
    at += pc + to_text(*ins) + ")";
  }
  const std::string msg = "SASS kernel " + k_.name + at + ": " + what + " on shared memory at byte offset " + std::to_string(word * 4) +
                          ": warp " + std::to_string(w.index) + " and warp " + std::to_string(other_warp) +
                          " both reach it with no bar.sync between them, so which one wins is not "
                          "something the program decided. Hardware usually hides this because warps "
                          "advance together; it is a real race either way";
  race_emit(w, lane, what, msg);
}

void Runner::race_global(const Block& blk, const Warp& w, unsigned lane, uint64_t a, uint32_t n, bool is_write, const void* data) {
  const Instr* ins = g_race_ins;
  bool strong = false;   // a volatile, acquire or release access
  if (ins)
    for (const std::string& m : ins->mods) strong = strong || m == "STRONG";
  const bool sync = g_race_atomic || strong;
  bool silent = false;
  if (!sync && is_write && !race_strict_ && n <= 32) {
    uint8_t old[32];
    try {
      mem_.read(a, old, n);
      silent = std::memcmp(old, data, n) == 0;
    } catch (const Error&) {   // (the store itself reports a bad address)
      return;
    }
  }
  exec::GlobalRaces::Conflict c;
  if (!global_races_->access(linear_id(blk), a, n, is_write, sync, silent, &c)) return;
  const auto block = [&](uint32_t id) {
    return "(" + std::to_string(id % cfg_.grid[0]) + "," + std::to_string(id / cfg_.grid[0] % cfg_.grid[1]) + "," +
           std::to_string(id / cfg_.grid[0] / cfg_.grid[1]) + ")";
  };
  char at[64];
  std::snprintf(at, sizeof at, " on global memory at 0x%llx: ", static_cast<unsigned long long>(c.address));
  std::string msg = "SASS kernel " + k_.name + ", block " + block(linear_id(blk)) + " warp " + std::to_string(w.index) + " lane " +
                    std::to_string(lane);
  if (ins) {
    char pc[48];
    std::snprintf(pc, sizeof pc, ", at 0x%llx (", static_cast<unsigned long long>(ins->pc));
    msg += pc + to_text(*ins) + ")";
  }
  msg += std::string(": ") + c.what + at + "block " + block(linear_id(blk)) + " and block " + block(c.other) +
         " both reach it, and no fence with an atomic or volatile access orders one before the other";
  race_emit(w, lane, c.what, msg);
}

void Runner::race_emit(const Warp& w, unsigned lane, const char* what, const std::string& msg) {
  if (!race_continue_) throw Error(Err::DataRace, msg);
  // VGPU_RACE_CONTINUE: once per place and kind, 50 at most, and the launch goes on.
  static std::mutex m;
  static std::set<std::string> seen;
  std::lock_guard<std::mutex> lock(m);
  if (seen.size() >= 50) return;
  if (!seen.insert(k_.name + ":" + std::to_string(w.pc[lane]) + ":" + what).second) return;
  std::fprintf(stderr, "VirtualGPU error [data-race]: %s\n  GPU profile: %s\n", msg.c_str(), profile_.id.c_str());
  if (seen.size() == 50) std::fprintf(stderr, "VirtualGPU: 50 races reported, the rest are not printed\n");
}

// The detector's rule (the PTX engine's, src/exec/interpreter.cpp note_shared_access): two warps may touch a shared word with no
// barrier between them only if both read it; atomics from different warps are ordered against each other, a plain access beside
// another warp's atomic is not; a store that leaves the bytes as they were cannot be told apart from no store, so it is recorded
// (a later store of other bytes is caught against it) and not reported, unless VGPU_RACE=2.
void Runner::race_note(Block& blk, Warp& w, unsigned lane, uint64_t off, uint32_t n, bool is_write, const void* data) {
  if (blk.race_words.empty()) return;
  const bool atomic = g_race_atomic;
  bool silent = false;
  if (!atomic && is_write && !race_strict_ && n <= 8) {
    silent = std::memcmp(&blk.shared[off], data, n) == 0;
  }
  const uint32_t me = w.index;
  const uint32_t epoch = blk.race_epoch;
  const uint64_t last = (off + (n ? n - 1 : 0)) / 4;
  for (uint64_t i = off / 4; i <= last && i < blk.race_words.size(); ++i) {
    Block::RaceWord& s = blk.race_words[i];
    if (!atomic && !silent && s.atomic_epoch == epoch) {
      const uint32_t other = s.atomic_a != me ? s.atomic_a : s.atomic_b;
      if (other != 0xFFFF) race_report(w, lane, is_write ? "write-write race" : "write-read race", i, other, n);
    }
    if (is_write) {
      if (!silent && s.write_epoch == epoch && s.writer != 0xFFFF && s.writer != me)
        race_report(w, lane, "write-write race", i, s.writer, n);
      if (!silent && s.read_epoch == epoch) {
        const uint32_t others = s.readers & ~(uint32_t{1} << me);
        if (others) race_report(w, lane, "read-write race", i, static_cast<uint32_t>(std::countr_zero(others)), n);
      }
      if (!atomic) {
        s.writer = static_cast<uint16_t>(me);
        s.write_epoch = epoch;
      }
    } else {
      if (s.write_epoch == epoch && s.writer != 0xFFFF && s.writer != me) race_report(w, lane, "write-read race", i, s.writer, n);
      if (!atomic) {
        if (s.read_epoch != epoch) {
          s.readers = 0;
          s.read_epoch = epoch;
        }
        s.readers |= uint32_t{1} << me;
      }
    }
    if (atomic) {
      if (s.atomic_epoch != epoch) {
        s.atomic_epoch = epoch;
        s.atomic_a = static_cast<uint16_t>(me);
        s.atomic_b = 0xFFFF;
      } else if (s.atomic_a != me && s.atomic_b == 0xFFFF) {
        s.atomic_b = static_cast<uint16_t>(me);
      }
    }
  }
}

[[noreturn]] void Runner::misaligned(const Warp& w, const Instr& ins, unsigned lane, uint64_t addr, uint32_t bytes,
                                     const char* what) const {
  char at[32];
  std::snprintf(at, sizeof at, "0x%llx", static_cast<unsigned long long>(addr));
  fault(w, ins, lane, std::string(what) + " of " + std::to_string(bytes) + " bytes at " + at + " is not aligned to " +
                          std::to_string(bytes) + " bytes (a card faults on this: cudaErrorMisalignedAddress)",
        Err::MisalignedAccess);
}

// ---- the grid ------------------------------------------------------------------

void Runner::seed_alloc_handshake(Block& blk) {
  // tcgen05.alloc.cta_group::2 is a handshake ptxas writes over the reserved
  // region .nv.reservedSmem.offset0 names: an mbarrier at +8 counting one
  // arrival, the phase each side waits for at +0x10 (flipped every round),
  // the column masks at +0x14 and +0x18. The pair's leader (its even CTA)
  // waits for the peer to have acknowledged the round before, claims the
  // columns and signals the peer (an arrive expecting 4 bytes, and st.async
  // of them); the peer waits for that, then acknowledges on the leader's
  // barrier. So the leader's barrier starts with its first phase complete and
  // the peer's does not -- the only start under which both of the kernel's
  // waits end, whichever CTA gets there first. Left zero, every 2-SM
  // kernel waits for ever.
  const uint32_t at = alloc_mbar_ != ~0u ? alloc_mbar_ : alloc_handshake_ != ~0u ? alloc_handshake_ + 8 : ~0u;
  if (at != ~0u && at + 8 <= blk.shared.size()) {
    const bool leader = (blk.rank & 1) == 0;
    const uint64_t bar = 0x001ffffeull | (uint64_t{0x7ffff800u | (leader ? 0x80000000u : 0u)} << 32);
    std::memcpy(&blk.shared[at], &bar, 8);
  }
}

#ifndef NDEBUG
// A debug build checks what init_block leaves against a new Warp, member by member: a member that Warp::reset got wrong, or a uniform
// register written past ur_extent, fails here. (The size of Warp is pinned beside the struct, so that a member added is noticed.)
static void expect_new_warp(const Warp& w) {
  const Warp f;
  const auto same = [](const auto& a, const auto& b) { return std::memcmp(&a, &b, sizeof a) == 0; };
  bool ok = same(w.p, f.p) && same(w.ur, f.ur) && same(w.up, f.up) && w.exited == f.exited && w.waiting == f.waiting &&
            w.ws_held == f.ws_held && same(w.wait_kind, f.wait_kind) && same(w.wait_arg, f.wait_arg) && same(w.b, f.b) &&
            w.mactive_force == f.mactive_force && same(w.bssy_stamp, f.bssy_stamp) && w.gmma_issued == f.gmma_issued &&
            w.code_hint == f.code_hint && w.budget == f.budget && w.extra == f.extra && w.local.empty() && w.steps == f.steps &&
            w.timer_extra == f.timer_extra && w.spins == f.spins && w.give_way == f.give_way && w.spin_yields == f.spin_yields && w.forced == f.forced &&
            w.ur_saved.empty() && w.idle_yields == f.idle_yields && same(w.yield_sig, f.yield_sig) && w.yield_moved == f.yield_moved &&
            w.yield_pc == f.yield_pc && w.slice == f.slice && w.b2r == f.b2r && w.b2r_pred == f.b2r_pred && w.yield == f.yield &&
            w.store_gate == f.store_gate && w.cga_arrived == f.cga_arrived && same(w.rare(), f.rare()) && !w.rare_dirty;
  for (uint32_t v : w.r) ok = ok && v == 0;
  if (!ok) throw std::logic_error("init_block left a warp that is not a new warp's state");
}
#endif

void Runner::init_block(Block& blk, uint64_t linear) {
  blk.rank = 0;
  blk.own.blocks.assign(1, &blk);
  blk.own.phase = 0;
  blk.cluster = &blk.own;
  blk.ctaid[0] = static_cast<uint32_t>(linear % cfg_.grid[0]);
  blk.ctaid[1] = static_cast<uint32_t>((linear / cfg_.grid[0]) % cfg_.grid[1]);
  blk.ctaid[2] = static_cast<uint32_t>(linear / (static_cast<uint64_t>(cfg_.grid[0]) * cfg_.grid[1]));
  blk.shared.assign(shared_size_, 0);
  if (race_) {
    blk.race_words.assign(shared_size_ / 4 + 1, Block::RaceWord{});
    blk.race_epoch = 0;
  } else if (!blk.race_words.empty()) {
    std::vector<Block::RaceWord>().swap(blk.race_words);
  }
  seed_alloc_handshake(blk);
  // The block's counts, back to zero in place: the counters are the words before inst_by_opcode (see LaunchStats::add), and what the
  // vector holds, if anything, goes.
  std::memset(static_cast<void*>(&blk.st), 0, exec::kCounterWords * sizeof(uint64_t));
  blk.st.inst_by_opcode.clear();
  const uint32_t nwarps = (block_threads_ + 31) / 32;
  blk.st.warps = nwarps;
  blk.st.skip_memory_counts = memskip_;
  blk.warps.resize(nwarps);
  const uint32_t nregs = std::max<uint32_t>(k_.regs + 8, 16);
  // The uniform registers an instruction of this module can write: a 6-bit field (UR63 is URZ) before sm_100, and 8 bits (UR255)
  // after. The words past that are never written, so a warp's next block does not clear them (Warp::ur_extent).
  const uint32_t ur_words = m_.sm >= 100 ? 256 : 64;
  for (uint32_t i = 0; i < nwarps; ++i) {
    Warp& w = blk.warps[i];
    // A new warp's state, in place: the register file and local memory keep their memory and start empty, as a new warp's do.
    w.reset();
    w.ur_extent = ur_words;
    w.index = i;
    w.nregs = std::min<uint32_t>(nregs, 256);
    w.r.assign(static_cast<size_t>(w.nregs) * 32, 0);
    const uint32_t first = i * 32;
    const uint32_t n = std::min<uint32_t>(32, block_threads_ - first);
    w.alive = n == 32 ? kAll : ((Mask{1} << n) - 1);
    for (unsigned l = 0; l < 32; ++l) w.pc[l] = entry_;
    w.local_size = local_size_;
    // (the local memory is made on the warp's first local access)
#ifndef NDEBUG
    expect_new_warp(w);
#endif
  }
  blk.live = block_threads_;
  if (blk.bars_dirty) {
    for (Block::Barrier& b : blk.bars_) b = Block::Barrier{};
    blk.bars_dirty = false;
  }
  if (!blk.mbar.empty()) blk.mbar.clear();
  if (!blk.gmma.empty()) blk.gmma.clear();
  if (!blk.tmem.pristine()) blk.tmem.reset();
#ifndef NDEBUG
  // (the block's state beyond its warps, against a new Block's: the barriers, the mbarriers' side records, the warpgroup MMAs, Tensor Memory)
  {
    bool ok = blk.mbar.empty() && blk.gmma.empty() && blk.tmem.pristine();
    for (const Block::Barrier& b : blk.bars_)
      ok = ok && b.arrived == 0 && b.expected == 0 && b.mode == 0 && b.red == 0 && b.popc == 0 && b.and_ && !b.or_;
    if (!ok) throw std::logic_error("init_block left a block that is not a new block's state");
  }
#endif
}

exec::LaunchStats Runner::run() {
  block_threads_ = cfg_.block[0] * cfg_.block[1] * cfg_.block[2];
  if (block_threads_ == 0 || block_threads_ > 1024)
    throw Error(Err::LaunchConfig, "block of " + std::to_string(block_threads_) + " threads");
  build_tid_tab();
  const uint64_t blocks = static_cast<uint64_t>(cfg_.grid[0]) * cfg_.grid[1] * cfg_.grid[2];
  // The unit of work: a block, or with clusters a cluster, whose blocks must
  // be resident together.
  const uint64_t units = clustered_ ? blocks / csize_ : blocks;
  units_ = cfg_.cooperative ? 0 : units;   // a cooperative launch has every block running already
  std::atomic<uint64_t>& next = next_unit_;
  // The first blocks only (exec::LaunchPart, host-GPU mode's sample): the one-thread loop below stops at the part's limit or budget.
  exec::LaunchPart* const part = cfg_.part;
  const auto part_t0 = std::chrono::steady_clock::now();
  if (part) {
    part->total = units;
    part->next = 0;
    if (cfg_.cooperative || clustered_) {   // not run in parts: no block is run
      stats_.blocks = blocks;
      return stats_;
    }
  }
  std::exception_ptr failure;
  std::mutex fail_mu;
  // A launch on one host thread has no one to wait for: nothing else sets `failure`, adds to the launch's counts or takes
  // the locks that guard them.
  bool solo = false;
  const auto worker = [&](unsigned t) {
    PooledBlock held;
    Block& blk = *held.block;
    for (;;) {
      if (part) {
        const uint64_t taken = next.load(std::memory_order_relaxed);
        if (taken >= part->limit) return;
        if (part->budget_s > 0 && taken >= 1 && (part->timed_s >= part->budget_s || part->run_s >= 5 * part->budget_s)) return;
      }
      uint64_t i = next.fetch_add(1);
      if (part) i *= std::max<uint64_t>(part->stride, 1);
      if (i >= units) return;
      if (!solo) {
        std::lock_guard<std::mutex> g(fail_mu);
        if (failure) return;
      }
      try {
        if (clustered_) {
          run_cluster(i, t);
          continue;
        }
        if (part && part->probe) {   // progress inside the block, not the whole block (solo: a part runs on one thread)
          init_block(blk, i);
          blk.worker = t;
          probe_block(blk, *part, part->next == 0);
          continue;
        }
        if (part && part_block_limit_s_ > 0) {   // bounded blocks (exec::LaunchPart::block_limit_s, Round sp75): only in a sample's copy
          if (bounded_part_block(blk, i, t, *part, part_t0)) return;
          continue;
        }
        init_block(blk, i);
        blk.worker = t;
        run_block(blk);
        if (solo) {
          stats_.add(blk.st);
          if (part) {
            // The block again, timed: its first run paid what the launch pays once.
            const auto again = std::chrono::steady_clock::now();
            if (part->first_block_s < 0) part->first_block_s = std::chrono::duration<double>(again - part_t0).count();
            init_block(blk, i);
            blk.worker = t;
            run_block(blk);
            const auto end = std::chrono::steady_clock::now();
            part->timed_s += std::chrono::duration<double>(end - again).count();
            part->run_s = std::chrono::duration<double>(end - part_t0).count();
            ++part->next;
          }
        } else {
          std::lock_guard<std::mutex> g(stats_mu_);
          stats_.add(blk.st);
        }
      } catch (...) {
        std::lock_guard<std::mutex> g(fail_mu);
        if (!failure) failure = std::current_exception();
        return;
      }
    }
  };
  unsigned threads = 1, exact = 1;
  if (!cfg_.cooperative) {
    if (const char* v = env_.threads; v && *v) threads = static_cast<unsigned>(std::max(1, std::atoi(v)));
    else {
#ifdef VGPU_HAVE_HOST_CPUS
      threads = vgpu::host_cpus();
#else
      threads = std::max(1u, std::thread::hardware_concurrency());
#endif
    }
    threads = static_cast<unsigned>(std::min<uint64_t>(threads, units));
    // A kernel that can allocate while it runs (malloc/free) runs on one
    // host thread: the allocator's table is read unlocked by every access, so
    // an allocation in one block beside a load in another is a data race.
    if (kept_) {
      if (ks_->heap_externs) threads = 1;
    } else {
      for (const std::string& e : m_.cubin.externs)
        if (e == "malloc" || e == "free") threads = 1;
    }
    // So does one that can launch kernels: its parameter buffers are
    // allocations too.
    if (m_.device_launches) threads = 1;
    // Enterprise turbo: a kernel that can see the order of its blocks runs them in order, so that a turbo run gives the same output every
    // time and at every thread count (vgpu/sass/block_order.hpp). Every other kernel keeps the host threads.
    if (threads > 1 && turbo_orders_blocks() && sees_block_order_kept()) {
      threads = 1;
      turbo_ordered_launches().fetch_add(1, std::memory_order_relaxed);
    }
    // No more threads than the device has SMs for their clusters, so the
    // blocks resident at once can all have distinct SM numbers (sreg 0x43),
    // as the PTX engine caps its own.
    if (const uint32_t sms = profile_.limits.multiprocessors)
      threads = std::min<unsigned>(threads, std::max<unsigned>(1, sms / static_cast<unsigned>(clustered_ ? csize_ : 1)));
    // VGPU_EXACT_THREADS=N beside VGPU_THREADS=1 (docs/exact-threads.md): the blocks still give the bits of running in order, and
    // a launch that a trial proves independent of the order uses N host threads. Asked for only where the order was asked for.
    if (const char* x = env_.exact_threads; x && *x && env_.threads && *env_.threads && std::atoi(env_.threads) <= 1) {
      exact = static_cast<unsigned>(std::max(1, std::atoi(x)));
      exact = static_cast<unsigned>(std::min<uint64_t>(exact, units));
      if (const uint32_t sms = profile_.limits.multiprocessors) exact = std::min<unsigned>(exact, sms);
    }
  }
  if (part) {   // a part runs on the calling thread alone
    part->threads = threads;
    part_block_limit_s_ = exec::part_block_limit(*part, units, threads);
    part->block_limit_used_s = part_block_limit_s_;
    if (part->block_limit_s > 0 && part->need_s > 0 && !(part_block_limit_s_ > 0)) part->limit = 0;   // (no stopped block could show the launch is long: none is run)
    threads = 1;
  }
  // Blocks that may wait on one another (vgpu/exec/lockstep.hpp): a kernel with a loop that polls
  // global memory runs the blocks the device holds at once together, taking turns.
  bool lockstep = false, loads_only = false;
  uint64_t capacity = 0;
  if (!cfg_.cooperative && !clustered_) {
    const exec::LockstepMode mode = exec::lockstep_mode(env_.lockstep);
    const unsigned kinds = mode == exec::LockstepMode::Auto && cfg_.resident_blocks ? poll_kinds_kept() : 0;
    if (mode == exec::LockstepMode::All || kinds != 0) {
      lockstep = true;
      // Waits on loads only (a chain of look-back flags) give the same answer whichever thread runs a block, so a small grid
      // may use the host threads too; a kernel that takes locks keeps it on one thread, in a fixed order (exec/lockstep.hpp).
      loads_only = exec::lockstep_loads_only(mode, kinds);
      capacity = cfg_.resident_blocks ? cfg_.resident_blocks : units;
    }
  }
  // Not for a cooperative launch (its grid-wide barrier is not modelled by the detector), nor a kernel that allocates or launches
  // while it runs (memory reused after a free would look like a race). One host thread, so a report is the same every time.
  if (race_ && !cfg_.cooperative && !m_.device_launches) {
    bool allocates = false;
    for (const std::string& e : m_.cubin.externs) allocates = allocates || e == "malloc" || e == "free";
    if (!allocates) {
      global_races_ = std::make_unique<exec::GlobalRaces>();
      threads = exact = 1;
    }
  }
  if (cfg_.cooperative) {
    // Every block resident at once, taking turns, so one may wait on another.
    // With clusters, each cluster's blocks are built as run_cluster builds them (cluster k's
    // blocks consecutive here), every cluster resident at once.
    std::vector<Block> all(blocks);
    std::vector<Cluster> clusters(clustered_ ? units : 0);
    if (clustered_) {
      for (uint64_t k = 0; k < units; ++k) build_cluster(k, static_cast<unsigned>(k), &all[k * csize_], clusters[k]);
    } else {
      for (uint64_t i = 0; i < blocks; ++i) init_block(all[i], i);
    }
    for (bool live = true; live;) {
      live = false;
      bool progress = false;
      for (Block& blk : all)
        for (Warp& w : blk.warps) {
          if (!(w.alive & ~w.exited)) continue;
          live = true;
          if (tier_) turn<true>(blk, w, 256, progress);
          else turn<false>(blk, w, 256, progress);
          w.yield = false;
        }
      if (live && !progress) {
        bool broke = false;
        if (clustered_)
          for (Block& blk : all) broke = break_warpsync_standoff(blk) || broke;
        if (broke) continue;
        throw Error(Err::ExecLimit, "SASS kernel " + k_.name + ": every warp of the grid is waiting (deadlock)");
      }
    }
    for (Block& blk : all) stats_.add(blk.st);
  } else if (lockstep && part) {
    // Blocks that take turns are not run in parts: no block is run.
  } else if (lockstep) {
    const exec::LockstepShape shape = exec::lockstep_shape(units, capacity, threads, /*ranges=*/false, /*small_grid_spreads=*/loads_only);
    exec::lockstep_note(k_.name.c_str(), units, shape);
    std::atomic<uint64_t> beat{0};
    std::atomic<bool> failed{false};
    const auto resident = [&](unsigned t) {
      try {
        exec::lockstep_worker<Block>(
            next, beat, units, shape.window, shape.initial, shape.chunk,
            [&](Block& b, uint64_t unit, size_t slot) {
              init_block(b, unit);
              // The SM number a block reads (SR_VIRTUALSMID): distinct among the blocks that are resident together.
              b.worker = static_cast<uint32_t>((uint64_t{t} * shape.window + slot) % std::max<uint32_t>(1, profile_.limits.multiprocessors));
            },
            [&](Block& b) { return !block_round(b, static_cast<int>(exec::kLockstepSlice)); },
            [](const Block& b) { return b.st.global_stores + b.st.shared_stores; },
            [this](const Block& b) { return fingerprint(b); },
            [&](Block& b) {
              std::lock_guard<std::mutex> g(stats_mu_);
              stats_.add(b.st);
            },
            [&] { return failed.load(std::memory_order_relaxed); });
      } catch (...) {
        failed.store(true, std::memory_order_relaxed);
        std::lock_guard<std::mutex> g(fail_mu);
        if (!failure) failure = std::current_exception();
      }
    };
    if (shape.workers <= 1) resident(0);
    else exec::run_parallel(shape.workers, resident);
  } else if (threads <= 1) {
    bool done = false;
    if (exact > 1) {
      // (the width rule of the launches below: a launch too small to pay for a hand-off stays on this thread)
      exec::LaunchWidth width(&k_, units, exact);
      done = exact > 1 && run_exact(exact, units);
      if (!done) {
        solo = true;
        worker(0);
      }
    } else {
      solo = true;
      worker(0);
    }
  } else {
    // A small grid keeps to few threads (vgpu/exec/worker_pool.hpp, LaunchWidth); blocks run the same on any.
    exec::LaunchWidth width(&k_, units, threads);
    if (threads <= 1) {
      solo = true;
      worker(0);
    } else {
      // The same loop as `worker` for several threads, apart from it so that the one-thread loop stays as it was. A lock
      // per block (the failure check, the counters) costs more than a small block does, so each thread keeps its own sum of
      // its blocks' counters and adds it to the launch's once, when it leaves (integer sums: their order changes nothing),
      // and a failure is announced by a flag that is read without the lock.
      std::atomic<bool> failed{false};
      const auto worker_mt = [&](unsigned t) __attribute__((noinline)) {
        PooledBlock held;
        Block& blk = *held.block;
        exec::LaunchStats mine;
        struct Merge {
          Runner& r;
          exec::LaunchStats& mine;
          ~Merge() { r.merge_stats(mine); }
        } merge{*this, mine};
        for (;;) {
          const uint64_t i = next.fetch_add(1);
          if (i >= units || failed.load(std::memory_order_relaxed)) return;
          try {
            if (clustered_) {
              run_cluster(i, t);
              continue;
            }
            init_block(blk, i);
            blk.worker = t;
            run_block(blk);
            mine.add(blk.st);
          } catch (...) {
            std::lock_guard<std::mutex> g(fail_mu);
            if (!failure) failure = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
            return;
          }
        }
      };
      // The host threads are the pool's (vgpu/exec/worker_pool.hpp), parked between launches.
      exec::run_parallel(threads, worker_mt);
    }
  }
  if (failure) std::rethrow_exception(failure);
  stats_.blocks = blocks;
  if (tier_stats_) tier_add_total(stats_.instructions);
  return stats_;
}

// Lanes parked at a BSYNC whose barrier no longer names them. A callee that shares a Bx with its caller
// saves the caller's mask (BMOV.CLEAR) and puts it back on return, and BSYNC releases only the lanes the
// barrier holds while the callee runs. When a warp's lanes reach the callee's epilogue together from
// different call levels (ptxas's shared ABI wrapper, as in PyTorch's bessel_j1 kernels), the masks they
// restore differ and the lanes can be parked at different BSYNCs, each waiting for a mask the other level
// owns. Nothing can move then, so the group of lanes parked at the lowest pc goes on, as every BSYNC did
// before a callee's BSYNC stopped taking the caller's lanes with it.
bool Runner::break_bsync_standoff(Block& blk) {
  bool any = false;
  for (Warp& w : blk.warps) {
    int best = -1;
    uint64_t best_pc = ~uint64_t{0};
    for (unsigned l = 0; l < 32; ++l)
      if (((w.waiting >> l) & 1) && w.wait_kind[l] == Wait::BSync && w.pc[l] < best_pc) {
        best_pc = w.pc[l];
        best = static_cast<int>(w.wait_arg[l]);
      }
    if (best < 0) continue;
    Mask released = 0;
    for (unsigned l = 0; l < 32; ++l)
      if (((w.waiting >> l) & 1) && w.wait_kind[l] == Wait::BSync && static_cast<int>(w.wait_arg[l]) == best) {
        w.waiting &= ~(Mask{1} << l);
        w.wait_kind[l] = Wait::None;
        w.pc[l] += 16;
        released |= Mask{1} << l;
      }
    w.b[best] &= ~released;
    any = true;
  }
  return any;
}

// A WARPSYNC waits for every lane its mask names, and a BSYNC waits for every lane of its barrier. A
// warp can hold both at once: lane 0 alone in an `if (i < n)` block calls __syncthreads(), which ptxas
// compiles to WARPSYNC 0xffffffff; BAR.SYNC, while lanes 1 to 31 skip the block and park at the BSYNC
// that closes it, waiting for lane 0. Each waits for the other. An RTX 3080 Ti runs this (CUB's for_each
// does it in the last tile, and cupoch's kd-tree builder inside it), so when nothing can move the
// WARPSYNC lanes whose absent partners are all parked at a BSYNC go on; the rest of the warp follows
// when they reach the BSYNC.
bool Runner::break_warpsync_standoff(Block& blk) {
  bool any = false;
  for (Warp& w : blk.warps) {
    Mask ws = 0, bs = 0;
    for (unsigned l = 0; l < 32; ++l) {
      if (!((w.waiting >> l) & 1)) continue;
      if (w.wait_kind[l] == Wait::WarpSync) ws |= Mask{1} << l;
      else if (w.wait_kind[l] == Wait::BSync) bs |= Mask{1} << l;
    }
    if (!ws || !bs) continue;
    for (unsigned l = 0; l < 32; ++l) {
      if (!((ws >> l) & 1)) continue;
      const Mask need = w.wait_arg[l] & w.alive & ~w.exited;
      if ((need & ~ws & ~bs) != 0) continue;   // a named lane is neither at a WARPSYNC nor parked at a BSYNC
      w.waiting &= ~(Mask{1} << l);
      w.wait_kind[l] = Wait::None;
      w.pc[l] += 16;
      any = true;
    }
  }
  // The block barrier the lanes go on to counts live lanes, and the ones parked at the BSYNC cannot
  // arrive until the others have gone past it. The hardware counts the warp as arrived, so when nothing
  // can move, a barrier that every other live lane has reached is complete.
  for (unsigned bar_id = 0; bar_id < 16; ++bar_id) {
    const Block::Barrier& b = blk.bars()[bar_id];
    if (!b.arrived || b.expected) continue;
    uint32_t live = 0;
    for (const Warp& w : blk.warps) {
      Mask parked = 0;
      for (unsigned l = 0; l < 32; ++l)
        if (((w.waiting >> l) & 1) && w.wait_kind[l] == Wait::BSync) parked |= Mask{1} << l;
      live += static_cast<uint32_t>(std::popcount(w.alive & ~w.exited & ~parked));
    }
    if (b.arrived < live) continue;
    for (Warp& w : blk.warps) {
      for (unsigned l = 0; l < 32; ++l)
        if (((w.waiting >> l) & 1) && w.wait_kind[l] == Wait::Bar) {
          w.waiting &= ~(Mask{1} << l);
          w.wait_kind[l] = Wait::None;
          w.pc[l] += 16;
        }
      w.b2r = b.red == 0 ? b.popc : b.red == 1 ? b.and_ : b.or_;
      w.b2r_pred = b.red == 0 ? b.popc != 0 : b.red == 1 ? b.and_ : b.or_;
    }
    blk.bar(bar_id) = Block::Barrier{};
    any = true;
  }
  return any;
}

// Where the live lanes of a block stand, for the message when none can move: lanes grouped by
// what they wait on (or "running") and by code address, so a deadlock names the instructions
// the lanes are stuck at instead of only saying that they are.
static std::string stall_summary(const Block& blk) {
  static const char* const kind[] = {"running", "BSYNC", "WARPSYNC", "BAR", "cluster"};
  std::string out;
  unsigned shown = 0;
  for (const Warp& w : blk.warps) {
    const Mask live = w.alive & ~w.exited;
    if (!live) continue;
    std::map<std::tuple<unsigned, uint64_t, unsigned>, Mask> groups;   // what, where, and which Bx for a BSYNC
    for (unsigned l = 0; l < 32; ++l)
      if ((live >> l) & 1) {
        const bool wait = (w.waiting >> l) & 1;
        const unsigned k = wait ? static_cast<unsigned>(w.wait_kind[l]) : 0u;
        groups[{k, w.pc[l], wait && k == static_cast<unsigned>(Wait::BSync) ? static_cast<unsigned>(w.wait_arg[l]) : 0u}] |= Mask{1} << l;
      }
    for (const auto& [at, lanes] : groups) {
      if (++shown > 40) return out + "; ...";
      char b[128];
      if (std::get<0>(at) == static_cast<unsigned>(Wait::BSync))
        std::snprintf(b, sizeof b, "; warp %u lanes %08x BSYNC B%u (members %08x) at 0x%llx", w.index, lanes, std::get<2>(at),
                      w.b[std::get<2>(at)] & live, static_cast<unsigned long long>(std::get<1>(at)));
      else
        std::snprintf(b, sizeof b, "; warp %u lanes %08x %s at 0x%llx", w.index, lanes, kind[std::get<0>(at)],
                      static_cast<unsigned long long>(std::get<1>(at)));
      out += b;
    }
  }
  return out;
}

namespace {
std::atomic<uint64_t> g_exact_trials{0}, g_exact_committed{0}, g_exact_stopped{0}, g_exact_again{0};

// VGPU_EXACT_LOG=<file>: a line per launch that asked for a trial (kernel, blocks, threads, what happened, why, bytes kept for
// undoing, 4 KiB pages touched), and a line with "again" before it for each trial of the launch that a coarse note stopped.
[[gnu::cold, gnu::noinline]] void exact_log(const char* path, const std::string& kernel, uint64_t units, unsigned threads, const char* what,
                                            const char* why, uint64_t kept, uint64_t pages) {
  static std::mutex mu;
  std::lock_guard<std::mutex> g(mu);
  if (FILE* f = std::fopen(path, "a")) {
    std::fprintf(f, "%s\t%llu\t%u\t%s\t%s\t%llu\t%llu\n", kernel.c_str(), static_cast<unsigned long long>(units), threads, what, why,
                 static_cast<unsigned long long>(kept), static_cast<unsigned long long>(pages));
    std::fclose(f);
  }
}

// VGPU_EXACT_STATS=<file>: a line per trial with what its notes cost (MemoryManager::SpecStats), name=value pairs.
[[gnu::cold, gnu::noinline]] void exact_stats(const char* path, const std::string& kernel, uint64_t units, unsigned threads, unsigned attempt,
                                              const MemoryManager::SpecOutcome& out) {
  static std::mutex mu;
  std::lock_guard<std::mutex> g(mu);
  FILE* f = std::fopen(path, "a");
  if (!f) return;
  const MemoryManager::SpecStats& s = out.stats;
  const auto u = [](uint64_t v) { return static_cast<unsigned long long>(v); };
  std::fprintf(f,
               "%s\tblocks=%llu\tthreads=%u\tattempt=%u\tend=%s\thooks=%llu\tpages=%llu\tpages_read=%llu\tpages_shared=%llu\tpages_by_word=%llu"
               "\tpages_coarse=%llu\tpage_looks=%llu\twords_read=%llu\twords_read_first=%llu\twords_read_shared=%llu\twords_written=%llu"
               "\twords_written_first=%llu\tkeeps=%llu\tkept_bytes=%llu\truns_known=%llu\tword_pages=%llu\n",
               kernel.c_str(), u(units), threads, attempt, out.committed ? "committed" : out.coarse ? "coarse" : "stopped", u(s.hooks),
               u(out.shadow_pages), u(s.pages_read), u(s.pages_shared), u(s.pages_by_word), u(s.pages_coarse), u(s.page_looks), u(s.words_read),
               u(s.words_read_first), u(s.words_read_shared), u(s.words_written), u(s.words_written_first), u(s.keeps), u(out.kept_bytes),
               u(s.runs_known), u(s.word_pages));
  std::fclose(f);
}
}  // namespace

[[gnu::cold, gnu::noinline]] bool Runner::run_exact(unsigned threads, uint64_t units) {
  const char* log = env_.exact_log && *env_.exact_log ? env_.exact_log : nullptr;
  const auto skip = [&](const char* why) {
    if (log) exact_log(log, k_.name, units, threads, "in order", why, 0, 0);
    return false;
  };
  // What a trial cannot stand in for. Each is a launch the order of blocks is visible in by some road other than device memory, or
  // one whose blocks are not handed out one by one.
  if (clustered_) return skip("clusters");
  if (units >= 0x7FFFFFF0ull) return skip("too many blocks");
  if (!m_.cubin.externs.empty()) return skip("the module calls device runtime functions (printf, malloc, ...)");
  if (m_.device_launches) return skip("the module launches kernels");
  if (cfg_.textures) return skip("textures or surfaces are bound");
  const auto set = [](const char* v) { return v && *v && !(v[0] == '0' && !v[1]); };
  if (set(env_.sass_trace) || set(env_.trace) || set(env_.race) || tier_stats_) return skip("a trace, the race detector or tier statistics are on");
  if (!mem_.spec_possible()) return skip("the device's memory cannot be shadowed (mapped, shared or card-backed memory, an armed fault, the result cache)");
  {
    std::lock_guard<std::mutex> g(m_.polling_mu);
    auto& hold = m_.exact_hold[k_.name];
    if (hold.second == 0) hold.second = 1;
    if (hold.first > 0) {
      hold.first -= 1;
      return skip("an earlier trial of this kernel was stopped");
    }
  }
  std::vector<exec::LaunchStats> sums;
  std::atomic<uint64_t>& next = next_unit_;
  const char* stats_file = env_.exact_stats && *env_.exact_stats ? env_.exact_stats : nullptr;
  // VGPU_EXACT_PAGES=0: every page is noted by word from its first touch (the note of round sp47), for measurements.
  const bool pages_off = env_.exact_pages && env_.exact_pages[0] == '0' && !env_.exact_pages[1];
  static constexpr uint64_t kExactPageBlocks = 8;
  MemoryManager::SpecOutcome out;
  // A trial stopped by a coarse note (a page noted as a whole where words would have told the blocks apart) is run again with
  // that allocation noted by word; after two such, or with nothing to add, every page is. A trial noted by word throughout has
  // no coarse stop, so this ends.
  for (unsigned attempt = 0;; ++attempt) {
    MemoryManager::SpecPlan plan;
    {
      std::lock_guard<std::mutex> g(m_.polling_mu);
      plan = m_.exact_plan[k_.name];
    }
    // A grid of a few blocks is noted by word from the start: a coarse stop throws away the work up to a block's first store in
    // a page it read, and when the blocks are few and that store comes at a block's end, that is most of the launch.
    if (pages_off || units < kExactPageBlocks) plan.pages = false;
    sums.assign(threads, exec::LaunchStats{});
    mem_.spec_begin(threads, &plan);
    exact_trial_ = true;
    const auto body = [&](unsigned t) {
      PooledBlock held;
      exec::LaunchStats mine;
      mem_.spec_enter(t);
      for (;;) {
        const uint64_t i = next.fetch_add(1);
        if (i >= units || mem_.spec_stopped()) break;
        try {
          Block& blk = *held.block;
          mem_.spec_block(i);
          init_block(blk, i);
          blk.worker = t;
          while (block_round(blk, 4096))
            if (mem_.spec_stopped()) throw MemoryManager::SpecStop{};   // (another block's stop: this one may be waiting on what will never come)
          mine.add(blk.st);
        } catch (...) {
          // Whatever it was (a stop, a fault of the kernel's, a limit), the launch in order meets it again if it is real.
          mem_.spec_stop("a block failed");
          held.block.reset();   // (left in the middle of a block: not for the pool)
          break;
        }
      }
      mem_.spec_leave();
      sums[t] = std::move(mine);
    };
    exec::run_parallel(threads, body);
    exact_trial_ = false;
    out = mem_.spec_end();
    if (stats_file) exact_stats(stats_file, k_.name, units, threads, attempt, out);
    if (out.committed || !out.coarse || !plan.pages) break;
    {
      std::lock_guard<std::mutex> g(m_.polling_mu);
      MemoryManager::SpecPlan& kept = m_.exact_plan[k_.name];
      size_t added = 0;
      for (const auto& range : out.by_word)
        if (std::find(kept.by_word.begin(), kept.by_word.end(), range) == kept.by_word.end()) {
          kept.by_word.push_back(range);
          ++added;
        }
      if (added == 0 || attempt >= 2 || kept.by_word.size() > 32) kept.pages = false;
    }
    g_exact_again.fetch_add(1, std::memory_order_relaxed);
    if (log) exact_log(log, k_.name, units, threads, "again", out.why, out.kept_bytes, out.shadow_pages);
    next.store(0);   // every block again, on trial
  }
  g_exact_trials.fetch_add(1, std::memory_order_relaxed);
  (out.committed ? g_exact_committed : g_exact_stopped).fetch_add(1, std::memory_order_relaxed);
  {
    std::lock_guard<std::mutex> g(m_.polling_mu);
    auto& hold = m_.exact_hold[k_.name];
    if (out.committed) {
      hold = {0, 1};
    } else {
      hold.first = hold.second;
      hold.second = std::min<uint32_t>(hold.second * 2, 4096);
    }
  }
  if (log) exact_log(log, k_.name, units, threads, out.committed ? "committed" : "stopped", out.why, out.kept_bytes, out.shadow_pages);
  if (!out.committed) {
    next.store(0);   // every block again, in order
    return false;
  }
  for (const exec::LaunchStats& s : sums) stats_.add(s);   // (integer sums: the order of adding changes nothing)
  return true;
}

void Runner::run_block(Block& blk) {
  while (block_round(blk, 4096)) {
  }
}

// One round of a block's warps: each runs until it waits, exits, or has had a turn of `slice`
// instructions, so warps that spin on one another all move. Says whether the block is still going.
// (A block alone gets a long turn; blocks that share a host thread, which may wait on one another,
// get a short one, see run().)
bool Runner::block_round(Block& blk, int slice) {
  bool live = false, progress = false;
  for (Warp& w : blk.warps) {
    if (!(w.alive & ~w.exited)) continue;
    live = true;
    if (tier_) turn<true>(blk, w, slice, progress);
    else turn<false>(blk, w, slice, progress);
    if (!w.yield) w.spin_yields = w.idle_yields = 0;
    w.yield = false;
  }
  if (!live) return false;
  if (break_spin_wait({&blk})) return true;
  if (!progress && break_warpsync_standoff(blk)) return true;
  if (!progress && break_bsync_standoff(blk)) return true;
  if (!progress)
    throw Error(Err::ExecLimit, "SASS kernel " + k_.name + ": every warp of block (" + std::to_string(blk.ctaid[0]) +
                                  ", " + std::to_string(blk.ctaid[1]) + ", " + std::to_string(blk.ctaid[2]) +
                                  ") is waiting (a barrier some threads never reach)" + stall_summary(blk));
  return true;
}

// A hash of what a block's warps hold: registers, predicates, program counters and the block's shared
// memory. Equal at two moments a long run of turns apart, the block has been going round a loop that
// changes nothing (a wait), not computing (see exec/lockstep.hpp).
uint64_t Runner::fingerprint(const Block& blk) const {
  uint64_t h = 0xcbf29ce484222325ull;
  for (const Warp& w : blk.warps) {
    h = exec::lockstep_fold(h, w.r.data(), w.r.size() * sizeof(uint32_t));
    h = exec::lockstep_fold(h, w.p, sizeof w.p);
    h = exec::lockstep_fold(h, w.ur, sizeof w.ur);
    h = exec::lockstep_fold(h, w.pc, sizeof w.pc);
    const Mask m[2] = {w.waiting, w.exited};
    h = exec::lockstep_fold(h, m, sizeof m);
    if (!w.local.empty()) h = exec::lockstep_fold(h, w.local.data(), w.local.size());
  }
  return exec::lockstep_fold(h, blk.shared.data(), blk.shared.size());
}

// Cluster k's blocks, resident together and taking turns as a block's warps
// do, so that one may wait on another (barrier.cluster, a peer's mbarrier,
// its shared memory). Ranks run x fastest, as %cluster_ctarank numbers them;
// clusters tile the grid x fastest.
void Runner::build_cluster(uint64_t k, unsigned worker, Block* blocks, Cluster& cl) {
  const uint64_t ncx = cfg_.grid[0] / cshape_[0], ncy = cfg_.grid[1] / cshape_[1];
  const uint64_t kx = k % ncx, ky = (k / ncx) % ncy, kz = k / (ncx * ncy);
  for (uint32_t r = 0; r < csize_; ++r) {
    const uint64_t x = kx * cshape_[0] + r % cshape_[0], y = ky * cshape_[1] + (r / cshape_[0]) % cshape_[1],
                   z = kz * cshape_[2] + r / (cshape_[0] * cshape_[1]);
    init_block(blocks[r], x + y * cfg_.grid[0] + z * uint64_t{cfg_.grid[0]} * cfg_.grid[1]);
    blocks[r].rank = r;
    blocks[r].worker = worker;
    seed_alloc_handshake(blocks[r]);   // now that the block knows its rank
    blocks[r].cluster = &cl;
    cl.blocks.push_back(&blocks[r]);
  }
}

void Runner::run_cluster(uint64_t k, unsigned worker) {
  std::vector<Block> blocks(csize_);
  Cluster cl;
  build_cluster(k, worker, blocks.data(), cl);
  for (;;) {
    bool live = false, progress = false;
    for (Block& blk : blocks)
      for (Warp& w : blk.warps) {
        if (!(w.alive & ~w.exited)) continue;
        live = true;
        if (tier_) turn<true>(blk, w, 4096, progress);
        else turn<false>(blk, w, 4096, progress);
        if (!w.yield) w.spin_yields = w.idle_yields = 0;
        w.yield = false;
      }
    if (!live) break;
    {
      std::vector<Block*> all;
      for (Block& blk : blocks) all.push_back(&blk);
      if (break_spin_wait(all)) continue;
    }
    if (!progress) {
      bool broke = false;
      for (Block& blk : blocks) broke = break_warpsync_standoff(blk) || broke;
      if (broke) continue;
    }
    if (!progress)
      throw Error(Err::ExecLimit, "SASS kernel " + k_.name + ": every warp of cluster " + std::to_string(k) +
                                    " is waiting (a barrier some threads never reach)");
  }
  std::lock_guard<std::mutex> g(stats_mu_);
  for (Block& blk : blocks) stats_.add(blk.st);
}

exec::InstClass inst_class(Op op);   // exec_ops.inc
bool compute_straight(const Instr& ins);   // see annotate_instr

// Every warp of these blocks is parked or spinning (a YIELD loop with no other lane group to run), and some
// lanes stand at a BSYNC: a lane that won a spin lock waits at the BSYNC closing the loop for the lanes that
// spin because it holds the lock, or the lock is held by a lane of another warp that waits the same way.
// NVIDIA's scheduler guarantees forward progress for a thread in a YIELD loop, so after a while some parked
// lanes go on. Which ones? The lock's holder is inside its critical section, the most deeply nested region
// there is, so the lanes parked at the barrier that was set up last go, and the others stay until the next
// stall: letting the outer region's lanes go too runs them on past a barrier the spinners still count them
// in, and the barriers then wait for each other.
bool Runner::break_spin_wait(const std::vector<Block*>& blocks) {
  constexpr uint32_t kIdleYields = 64;   // two turns of every lane group of a warp, and then some
  Warp* best = nullptr;
  unsigned bar = 0;
  uint64_t stamp = 0;
  for (Block* blk : blocks)
    for (Warp& w : blk->warps) {
      if (!(w.alive & ~w.exited)) continue;
      // A warp still doing something other than spinning: its one lane group has not yielded twice in a row, and
      // several groups taking turns have not yielded kIdleYields times without a write between them.
      if (w.runnable() && w.spin_yields < 2 && w.idle_yields < kIdleYields) return false;
      for (unsigned l = 0; l < 32; ++l) {
        if (!((w.waiting >> l) & 1) || w.wait_kind[l] != Wait::BSync) continue;
        const unsigned x = static_cast<unsigned>(w.wait_arg[l]) & 15;
        if (!best || w.bssy_stamp[x] > stamp) {
          best = &w;
          bar = x;
          stamp = w.bssy_stamp[x];
        }
      }
    }
  if (!best) return false;
  Warp& w = *best;
  for (unsigned l = 0; l < 32; ++l) {
    if (!((w.waiting >> l) & 1) || w.wait_kind[l] != Wait::BSync || (static_cast<unsigned>(w.wait_arg[l]) & 15) != bar) continue;
    w.b[bar] &= ~(Mask{1} << l);
    w.waiting &= ~(Mask{1} << l);
    w.wait_kind[l] = Wait::None;
    w.pc[l] += 16;
  }
  w.spin_yields = 0;
  for (Block* blk : blocks)
    for (Warp& o : blk->warps) o.idle_yields = 0;   // the released lanes get their turn before the stall is called again
  return true;
}

// A group the simulator switched away from on a backward branch (Warp::UniformSave) runs again: its uniform registers and
// predicates are put back as it left them.
void Runner::restore_uniforms(Warp& w, Mask group) {
  for (size_t i = 0; i < w.ur_saved.size(); ++i) {
    Warp::UniformSave& sv = w.ur_saved[i];
    if (!(sv.lanes & group)) continue;
    std::copy(sv.ur.begin(), sv.ur.end(), w.ur);
    std::memcpy(w.up, sv.up, sizeof w.up);
    w.ur_saved.erase(w.ur_saved.begin() + static_cast<std::ptrdiff_t>(i));
    return;
  }
}

// One instruction for one group of lanes. False when no lane can run.
bool Runner::step_warp(Block& blk, Warp& w) {
  Mask run = w.runnable();
  if (w.ws_held && (!run || w.give_way)) {
    // Everything released so far has run as far as it can, or is spinning
    // (a YIELD, a backward branch it has taken a good many times): the next
    // set of lanes that named another mask goes (see Op::WARPSYNC).
    const uint32_t arg = w.wait_arg[std::countr_zero(w.ws_held)];
    Mask next = 0;
    for (Mask m = w.ws_held; m; m &= m - 1) {
      const unsigned l = static_cast<unsigned>(std::countr_zero(m));
      if (w.wait_arg[l] == arg) next |= Mask{1} << l;
    }
    w.ws_held &= ~next;
    for (Mask m = next; m; m &= m - 1) {
      const unsigned l = static_cast<unsigned>(std::countr_zero(m));
      w.waiting &= ~(Mask{1} << l);
      w.wait_kind[l] = Wait::None;
      w.pc[l] += 16;
    }
    run = w.runnable();
  }
  if (!run) return false;
  // The group at the lowest address -- or, when the running group has been
  // spinning, the next group up, so it gives the others a turn. One pass
  // over the runnable lanes finds the lowest address and its lanes (every
  // instruction comes through here, so it is kept short).
  // The comparisons are kept out of branches: in a diverged warp the lanes' addresses differ
  // unpredictably, and a mispredicted branch per lane was the largest cost of this loop.
  uint64_t lo = w.pc[std::countr_zero(run)];
  Mask group = 0;
  // With the tier on, a warp whose runnable lanes all stand at one address (the usual case) is found by comparing
  // the 32 addresses at once: the same lo and group the pass below finds.
  if (tier_) {
    group = exec::sasslanes::pick_group(w.pc, run, lo);   // (the lowest address among the runnable lanes, and the lanes there)
  } else
  for (Mask m = run; m; m &= m - 1) {
    const unsigned l = static_cast<unsigned>(std::countr_zero(m));
    const uint64_t p = w.pc[l];
    const bool lower = p < lo;
    group &= lower ? Mask{0} : kAll;
    lo = lower ? p : lo;
    group |= static_cast<Mask>(p == lo) << l;
  }
  uint64_t pick = lo;
  // The group a YIELD let in keeps the warp until it yields in turn or can no longer run, so that the
  // warp's uniform registers (a VOTEU, POPC, UFLO sequence, say) are not shared out between two groups
  // one instruction at a time.
  if (w.slice) {
    const Mask g = w.slice & run;
    if (g) {
      uint64_t slo = ~uint64_t{0};
      for (Mask m = g; m; m &= m - 1) slo = std::min(slo, w.pc[std::countr_zero(m)]);
      pick = slo;
      group = 0;
      for (Mask m = g; m; m &= m - 1) {
        const unsigned l = static_cast<unsigned>(std::countr_zero(m));
        if (w.pc[l] == slo) group |= Mask{1} << l;
      }
      w.give_way = false;
      w.forced = false;
    } else {
      w.slice = 0;
    }
  }
  if (w.give_way) {
    w.give_way = false;
    // The group to let in is the next one up from the group that gave way, wrapping round to the lowest address:
    // every group spinning here gets its turn. (Measured from the lowest address instead, a lane that had won a
    // spin lock and branched past the loop was the "current" group, nothing lay above it, and the lanes still
    // spinning below it ran for ever. Measured from the lowest address in every case, as this first did, a
    // group that was let in and yielded in turn was followed by itself again: with two groups spinning, a
    // third that held the lock they wait for never ran.)
    uint64_t next = ~uint64_t{0}, lowest = ~uint64_t{0};
    for (Mask m = run; m; m &= m - 1) {
      const uint64_t p = w.pc[std::countr_zero(m)];
      if (p == w.yield_pc) continue;   // the group that gave way
      lowest = std::min(lowest, p);
      if (p > w.yield_pc) next = std::min(next, p);
    }
    if (next == ~uint64_t{0}) next = lowest;
    if (next == ~uint64_t{0}) {
      // Nothing else can run. A group that yields over and over like this is spinning on something only
      // the lanes parked at a BSYNC can supply (a lane that won a spin lock stands at the BSYNC closing
      // the loop, waiting for the lanes that are spinning because it holds the lock). NVIDIA's scheduler
      // guarantees forward progress for a thread in a YIELD loop, so after a while the parked lanes go on
      // (break_spin_wait).
      // (Not when the group's registers moved since its last YIELD: a loop that yields on every pass and does new work in each, as
      // group_ballot_barrier's cell loop does, is not waiting for the parked lanes, which only need to wait for the loop to end.)
      if (w.yield_moved) w.spin_yields = 0;
      else ++w.spin_yields;   // run_block decides, with every warp in view, whether the parked lanes go on
    } else {
      w.spin_yields = 0;
    }
    if (next != ~uint64_t{0}) {
      if (w.forced) [[unlikely]] {
        // The simulator's own switch, in the middle of the group's path: it keeps its uniform state for when it comes back.
        Warp::UniformSave& sv = w.ur_saved.emplace_back();
        for (Mask m = run; m; m &= m - 1) {
          const unsigned l = static_cast<unsigned>(std::countr_zero(m));
          if (w.pc[l] == w.yield_pc) sv.lanes |= Mask{1} << l;
        }
        sv.ur.assign(w.ur, w.ur + std::min<uint32_t>(w.ur_extent, 256));
        std::memcpy(sv.up, w.up, sizeof sv.up);
      }
      pick = next;
      group = 0;
      for (Mask m = run; m; m &= m - 1) {
        const unsigned l = static_cast<unsigned>(std::countr_zero(m));
        if (w.pc[l] == pick) group |= Mask{1} << l;
      }
      w.slice = group;
    }
    w.forced = false;
  }
  if (!w.ur_saved.empty()) [[unlikely]] restore_uniforms(w, group);
  // A straight-line run: arithmetic, conversions and plain loads and stores
  // leave the lanes' program counters alone, so the group runs on through
  // them without coming back here or moving its 32 counters each time; they
  // are set once, where the run stops. Control flow, waits and anything that
  // reads its own pc (LEPC) end the run and take the general path.
  uint64_t pc = pick;
  const Code* code = nullptr;
  // The section the warp ran in last is most often the one it is in, so Module::code_at is asked only when it moves
  // to another (a call into a device function, a return). A pc in no section is fetch's fault, as before.
  if (w.code_hint && pc - w.code_hint->base < 16 * w.code_hint->count) {
    code = w.code_hint;
  } else {
    fetch(pc, &code);
    w.code_hint = code;
  }
  if (tier_ && !w.mactive_force) {
    if (const tier::Program* tp = code->tier_program()) {
      jit::Unit* const ju = tp->jit.get();
      if (ju && ju->hook()) return tier_run_jit(blk, w, group, pick, *code, *tp);
      // (One call of the plain loop, so that it stays inlined here. A section that waits for its compile threshold on it -- round sp57, jit::State::Waiting --
      // is told what the call ran.)
      const uint64_t steps0 = w.steps;
      const bool r = tier_run(blk, w, group, pick, *code, *tp);
      if (ju && ju->waiting()) [[unlikely]] {
        // (Patch 0169, jit_exit.hpp: with `batch` one warp in eight tells it, for eight; the call was 1 to 2 % of a program of short calls.)
        if (!ju->thin_wait) ju->wait_note(w.steps - steps0);
        else if (((w.index + blk.ctaid[0] + blk.ctaid[1]) & 7u) == 0) ju->wait_note(8 * (w.steps - steps0));
      }
      return r;
    }
  }
  const Instr* ins = &code->instr((pc - code->base) / 16);
  const uint64_t end = code->base + 16 * code->count;
  for (unsigned n = 0;; ++n) {
    // A warp's first store to global memory ends its turn, once, so that the block's other warps issue the loads
    // their prologues make before it lands. On a card every warp of a block starts within a few cycles of the
    // others, and a store posts only after a load's round trip, so a warp never sees a store of a warp-mate that
    // started with it: Triton's `step += 1` on a one-element tensor has every warp load, add and store the same
    // word, and is right only because of that. Run to the end one warp at a time, warp k would load what warps
    // 0..k-1 stored and add one more each. Any order is a legal one for code with no synchronization; this is
    // the one hardware gives. A block of one warp has no warp-mates to wait for.
    if (w.store_gate && (ins->op == Op::STG || ins->op == Op::ST)) {
      w.store_gate = false;
      if (blk.warps.size() > 1) {
        if (pc != pick)
          for (Mask m = group; m; m &= m - 1) w.pc[std::countr_zero(m)] = pc;
        w.yield = true;
        return true;
      }
    }
    if (++w.steps > max_steps_)
      throw Error(Err::ExecLimit, "SASS kernel " + k_.name + ": a warp ran " + std::to_string(max_steps_) +
                                    " instructions (an infinite loop?" + kSassStepBudgetHint + ")");
    if (n < 256 && pc + 16 < end && ins->straight) {
      execute(blk, w, *ins, group, /*advance=*/false);
      pc += 16;
      ins = &code->instr((pc - code->base) / 16);
      continue;
    }
    if (pc != pick)
      for (Mask m = group; m; m &= m - 1) w.pc[std::countr_zero(m)] = pc;
    execute(blk, w, *ins, group);
    return true;
  }
}

// ---- progress inside a block (vgpu/exec/block_progress.hpp; host-GPU mode's sample, Round sp61) ------------------------------------------

int Runner::probe_loop_at(const exec::BlockProbe& p, uint64_t pc) const {
  for (unsigned i = 0; i < p.count && i < exec::kProbeLoops; ++i)
    if (pc >= p.loops[i].lo && pc <= p.loops[i].hi) return static_cast<int>(i);
  return -1;
}

// What a compare's operand holds for a lane at a pause; false for a register past the warp's file.
bool Runner::probe_value(const Warp& w, const exec::ProbeOperand& o, unsigned lane, uint32_t* v) const {
  switch (o.kind) {
    case exec::ProbeOperand::Reg:
      if (o.reg == kRZ) {
        *v = 0;
        return true;
      }
      if (o.reg >= w.nregs) return false;
      *v = w.r[o.reg * 32 + lane];
      return true;
    case exec::ProbeOperand::UReg:
      if (o.reg >= (m_.sm >= 100 ? 255u : 63u)) {
        *v = 0;
        return true;
      }
      *v = w.ur[o.reg];
      return true;
    case exec::ProbeOperand::Imm:
      *v = static_cast<uint32_t>(o.imm);
      return true;
    case exec::ProbeOperand::CBank:
      *v = cbank32(o.reg, static_cast<uint64_t>(o.imm));
      return true;
    default:
      return false;
  }
}

// A whole block as the part loop of run() runs it (twice, the second run timed), but its first run is stopped once it has lasted the limit.
// The clock is read between rounds of short turns (kBoundedSlice steps a warp: a round of 4096, run_block's, can last longer than the limit
// itself in a block of many warps). A block that ended in its first run is then run again whole and timed, exactly as an unbounded sample
// times it. One that was stopped is run again from its start for as many rounds, and that run is the timed one: what the block did before it
// was stopped, without what a launch pays once (decode, set-up, the copy's page faults), which is less than the block takes.
bool Runner::bounded_part_block(Block& blk, uint64_t unit, unsigned t, exec::LaunchPart& part, std::chrono::steady_clock::time_point part_t0) {
  constexpr int kBoundedSlice = 64;
  const auto since = [](std::chrono::steady_clock::time_point a) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count(); };
  init_block(blk, unit);
  blk.worker = t;
  uint64_t rounds = 0;
  bool ended = true;
  const auto first = std::chrono::steady_clock::now();
  while (block_round(blk, kBoundedSlice)) {
    ++rounds;
    if (since(first) >= part_block_limit_s_) {
      ended = false;
      break;
    }
  }
  stats_.add(blk.st);
  const auto again = std::chrono::steady_clock::now();
  if (part.first_block_s < 0) part.first_block_s = std::chrono::duration<double>(again - part_t0).count();
  init_block(blk, unit);
  blk.worker = t;
  if (ended) {
    run_block(blk);
  } else {
    for (uint64_t made = 0; made < rounds && block_round(blk, kBoundedSlice); ++made) {
    }
  }
  const auto end = std::chrono::steady_clock::now();
  part.timed_s += std::chrono::duration<double>(end - again).count();
  part.run_s = std::chrono::duration<double>(end - part_t0).count();
  ++part.next;
  part.unfinished = !ended;
  return !ended;
}

void Runner::probe_block(Block& blk, exec::LaunchPart& part, bool measure) {
  const exec::BlockProbe& p = *part.probe;
  const auto t0 = std::chrono::steady_clock::now();
  const auto since = [&](std::chrono::steady_clock::time_point a) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count(); };
  const auto live = [](const Warp& w) { return (w.alive & ~w.exited) != 0; };
  const auto in_loop = [&](const Warp& w) {
    for (Mask m = w.alive & ~w.exited; m; m &= m - 1)
      if (probe_loop_at(p, w.pc[std::countr_zero(m)]) >= 0) return true;
    return false;
  };
  // The turns a warp has left: the most of any lane standing in a followed loop.
  const auto turns_left = [&](const Warp& w) {
    double most = 0;
    for (Mask m = w.alive & ~w.exited; m; m &= m - 1) {
      const unsigned l = static_cast<unsigned>(std::countr_zero(m));
      const int li = probe_loop_at(p, w.pc[l]);
      if (li < 0) continue;
      const exec::ProbeLoop& lp = p.loops[li];
      uint32_t x = 0, b = 0;
      if (!probe_value(w, lp.iv, l, &x) || !probe_value(w, lp.bound, l, &b)) continue;
      most = std::max(most, exec::lane_turns_left(x, b, lp));
    }
    return most;
  };
  // 1. Every warp to the loop: rounds of short turns, so that they go together.
  for (;;) {
    if (!block_round(blk, 256)) break;   // (the block ended)
    bool all = true;
    for (const Warp& w : blk.warps)
      if (live(w) && !in_loop(w)) {
        all = false;
        break;
      }
    if (all || since(t0) >= p.enter_s) break;
  }
  // 2. Read.
  exec::BlockReading r;
  Warp* most = nullptr;
  double most_turns = -1;
  for (Warp& w : blk.warps) {
    r.steps += static_cast<double>(w.steps);
    if (!live(w)) continue;
    if (!in_loop(w)) {
      ++part.warps_unfollowed;
      continue;
    }
    ++part.warps_followed;
    const double t = turns_left(w);
    r.turns += t;
    if (t > most_turns) {
      most_turns = t;
      most = &w;
    }
  }
  // 3. The first block: its warp with the most turns left runs alone, and the turns its induction register moves time one turn.
  if (measure && most) {
    Warp& w = *most;
    uint32_t before[32] = {};
    int loop_of[32];
    for (unsigned l = 0; l < 32; ++l) {
      loop_of[l] = -1;
      if (!(((w.alive & ~w.exited) >> l) & 1)) continue;
      const int li = probe_loop_at(p, w.pc[l]);
      if (li >= 0 && probe_value(w, p.loops[li].iv, l, &before[l])) loop_of[l] = li;
    }
    const uint64_t steps0 = w.steps;
    const auto t1 = std::chrono::steady_clock::now();
    bool left = false;
    while (since(t1) < p.measure_s) {
      bool progress = false;
      if (tier_) turn<true>(blk, w, 4096, progress);
      else turn<false>(blk, w, 4096, progress);
      w.yield = false;
      if (!live(w) || !in_loop(w)) {
        left = true;
        break;
      }
      if (!progress) break;   // (it waits for warps that are not running: what it ran is the measure)
    }
    exec::TurnMeasure& m = part.measure;
    m.seconds = since(t1);
    m.steps = w.steps - steps0;
    m.left = left;
    if (left) {
      m.turns = most_turns;
    } else {
      double turns = 0;
      for (unsigned l = 0; l < 32; ++l) {
        uint32_t after = 0;
        if (loop_of[l] < 0 || !(((w.alive & ~w.exited) >> l) & 1) || probe_loop_at(p, w.pc[l]) != loop_of[l] ||
            !probe_value(w, p.loops[loop_of[l]].iv, l, &after))
          continue;
        turns = std::max(turns, exec::turns_between(before[l], after, p.loops[loop_of[l]]));
      }
      m.turns = turns;
    }
  }
  if (part.next < exec::LaunchPart::kReadings) part.readings[part.next] = r;
  const double took = since(t0);
  if (part.first_block_s < 0) part.first_block_s = took;
  part.timed_s += took;
  part.run_s = part.timed_s;
  ++part.next;
}

// Whether an instruction leaves every lane's pc to its caller (see step_warp).
bool compute_straight(const Instr& ins) {
  switch (ins.op) {
    case Op::Unknown:
    // control flow, barriers and waits
    case Op::BRA: case Op::BRX: case Op::JMP: case Op::CALL: case Op::RET: case Op::EXIT:
    case Op::BSSY: case Op::BSYNC: case Op::BREAK: case Op::WARPSYNC: case Op::BAR:
    case Op::NOP: case Op::YIELD: case Op::NANOSLEEP: case Op::BPT: case Op::DEPBAR:
    case Op::MEMBAR: case Op::ERRBAR: case Op::CCTL: case Op::BMOV: case Op::ENDCOLLECTIVE: case Op::UCGABAR:
    // what waits on, or wakes, other lanes or warps
    case Op::ATOMS: case Op::SYNCS: case Op::ARRIVES: case Op::LDGDEPBAR:
    case Op::SHFL: case Op::VOTE: case Op::VOTEU: case Op::MATCH: case Op::REDUX:
      return false;
    case Op::MOV:
      return ins.mnemonic != "LEPC";
    default:
      break;
  }
  // The arithmetic, conversion and memory families only.
  switch (ins.op) {
    case Op::LDG: case Op::STG: case Op::LDS: case Op::STS: case Op::LDL: case Op::STL:
    case Op::LD: case Op::ST: case Op::LDC:
      return true;
    default:
      return inst_class(ins.op) == exec::InstClass::Integer || inst_class(ins.op) == exec::InstClass::Fp32 ||
             inst_class(ins.op) == exec::InstClass::Fp64 || inst_class(ins.op) == exec::InstClass::Fp16 ||
             inst_class(ins.op) == exec::InstClass::BitConvert;
  }
}

// Mask of the group's lanes whose guard predicate holds.
Mask guard_mask(const Warp& w, const Instr& ins, Mask group) {
  if (ins.guard == kPT && !ins.guard_not) return group;
  Mask g;
  if (ins.guard_uniform) g = (ins.guard == kPT || w.up[ins.guard]) ? kAll : 0;
  else g = ins.guard == kPT ? kAll : w.p[ins.guard];
  if (ins.guard_not) g = ~g;
  return group & g;
}

#include "exec_ops.inc"
#include "tier_ops.inc"

}  // namespace

// The tier of a code section: its instructions analysed once (tier.cpp), each bound to its handler (tier_ops.inc).
const tier::Program* Code::tier_program() const {
  Decoded& d = *decoded_;
  if (const tier::Program* p = d.tier.load(std::memory_order_acquire)) return p;
  std::call_once(d.tier_once, [&] {
    if (count == 0) return;
    (void)instr(0);   // decode the section if nobody has yet
    auto prog = std::make_shared<tier::Program>();
    prog->ops.resize(count);
    for (size_t i = 0; i < count; ++i) {
      tier::MOp& op = prog->ops[i];
      tier::analyze(instr(i), sm, *prog, op);
      op.fn = tier_handler_for(op.form);
      // VGPU_TIER_OFF=form,form,... (names as VGPU_TIER_STATS shows them in tier::form_name: iadd3, bsync, ...) leaves those forms to the
      // interpreter, for finding which form a difference comes from.
      static const std::string off = [] { const char* v = std::getenv("VGPU_TIER_OFF"); return v && *v ? std::string(",") + v + "," : std::string(); }();
      if (!off.empty() && off.find(std::string(",") + tier::form_name(op.form) + ",") != std::string::npos) {
        op.form = tier::Form::None;
        op.fn = nullptr;
      }
      if (op.fn) {
        ++prog->native;
        prog->max_reg = std::max(prog->max_reg, op.maxreg);
      }
      op.cont = op.fn && !op.straight &&
                (op.form == tier::Form::S2r || op.form == tier::Form::Uldc || op.form == tier::Form::Ldcu || op.form == tier::Form::Iadd64 || op.form == tier::Form::S2ur || op.form == tier::Form::Umov || op.form == tier::Form::Usel ||
                 op.form == tier::Form::Plop3 || op.form == tier::Form::Sel);
    }
    prog->const_index.clear();
    for (size_t i = count; i-- > 0;) {   // (the last instruction never starts a run: the loop does not take it as a straight one)
      tier::MOp& op = prog->ops[i];
      if (i + 1 < count && op.fn && op.straight && op.unguarded && tier::pure_register_form(op.form))
        op.run = static_cast<uint8_t>(std::min<unsigned>(255u, 1u + prog->ops[i + 1].run));
    }
    jit::attach(*prog, sm);   // (a unit for tier 2 if VGPU_JIT=1: in jit.cpp, so nothing of it is in this function)
    d.tier_owner = prog;
    d.tier.store(prog.get(), std::memory_order_release);
  });
  return d.tier.load(std::memory_order_acquire);
}

// For sass::unsupported (module.cpp).
bool runs_instr(const Instr& ins) { return executes(ins); }

// Called once on each instruction as its code section is decoded (module.cpp):
// sets the facts Instr::cls, ::tensor and ::straight hold, which execute() and
// step_warp() used to work out again from the opcode on every execution.
void annotate_instr(Instr& ins) {
  ins.cls = static_cast<uint8_t>(inst_class(ins.op));
  ins.tensor = ins.op == Op::HMMA || ins.op == Op::IMMA || ins.op == Op::BMMA || ins.op == Op::DMMA ||
               ins.op == Op::QMMA || ins.op == Op::HGMMA || ins.op == Op::IGMMA || ins.op == Op::BGMMA ||
               ins.op == Op::QGMMA;
  ins.straight = compute_straight(ins);
}

namespace {

void ChildRunner::operator()(Child& c, Launches& out) {
  const CubinKernel& k = m.cubin.kernels[c.kernel];
  // The parameters back into one argument per parameter, from where the
  // cubin puts each.
  std::vector<std::vector<uint8_t>> args;
  for (const CubinParam& p : k.params) {
    if (p.offset + p.size > c.params.size()) c.params.resize(p.offset + p.size, 0);
    args.emplace_back(c.params.begin() + p.offset, c.params.begin() + p.offset + p.size);
  }
  exec::LaunchConfig cc = base;
  cc.grid = c.grid;
  cc.block = c.block;
  cc.shared_bytes = c.shared;
  cc.cluster = k.cluster;   // __cluster_dims__, as a host launch applies it
  cc.cooperative = false;
  cc.coop_workspace = 0;
  cc.resident_blocks = 0;   // the parent's figure is for the parent's kernel
  Runner r(m, k, cc, args, mem, profile);
  r.set_launches(&out);
  add_stats(r.run());
}

}  // namespace

bool Module::launch_setup_kept() {
  static const bool on = [] {
    const char* v = std::getenv("VGPU_LAUNCH_SETUP");
    return !(v && v[0] == '0');
  }();
  return on;
}

ExactCounts exact_counts() {
  return {g_exact_trials.load(std::memory_order_relaxed), g_exact_committed.load(std::memory_order_relaxed),
          g_exact_stopped.load(std::memory_order_relaxed), g_exact_again.load(std::memory_order_relaxed)};
}

exec::LaunchStats launch(const Module& m, const std::string& kernel, const exec::LaunchConfig& cfg,
                         const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                         const DeviceProfile& profile) {
  // The kernel's place in the module (round 15): the launch before this one on this host thread most often named the same module and the same
  // name string (a runtime hands in its own record's name), so its answer is tried first and checked by the name itself -- a slot that is
  // stale in any way (another module at the address, another name) fails the check and the map is asked, as it always was.
  struct Last {
    const Module* m = nullptr;
    const std::string* name = nullptr;
    size_t index = 0;
  };
  constexpr size_t kLast = 256;
  thread_local Last last[kLast];
  Last& slot = last[(reinterpret_cast<uintptr_t>(&kernel) * 0x9e3779b97f4a7c15ull) >> 56];
  size_t index;
  if (slot.m == &m && slot.name == &kernel && slot.index < m.cubin.kernels.size() && m.cubin.kernels[slot.index].name == kernel &&
      Module::launch_setup_kept()) {
    index = slot.index;
  } else {
    const auto it = m.kernel_index.find(kernel);
    if (it == m.kernel_index.end()) throw Error(Err::NotFound, "no kernel " + kernel + " in the module");
    index = it->second;
    slot = Last{&m, &kernel, index};
  }
  const exec::DeviceFpScope fp;   // host FP traps do not reach the kernel, nor its flags the host (vgpu/exec/host_fp.hpp, #605)
  // Enterprise turbo (round 17, vgpu/sass/fp4_direct.hpp): the MXFP4 decode kernel on the host, once the simulator's own run of the same
  // code and shape has given the same bits. Does nothing in simple mode, and nothing for any other kernel but look at its parameter sizes.
  fp4_direct::Attempt fp4(m, m.cubin.kernels[index], cfg, args, mem, profile);
  if (exec::LaunchStats direct; fp4.run(&direct)) return direct;
  // Round 19 (vgpu/sass/small_direct.hpp): the small kernels around an Ergo layer's experts and attention, the same way.
  small_direct::Attempt small(m, m.cubin.kernels[index], cfg, args, mem);
  if (exec::LaunchStats direct; small.run(&direct)) return direct;
  // Round 19 (vgpu/sass/fp4_gemm_direct.hpp): the MXFP4 prefill kernel (tiles in shared memory, wmma) the same way, with turbo's tensor-core sum.
  fp4_gemm_direct::Attempt fp4g(m, m.cubin.kernels[index], cfg, args, mem, profile);
  if (exec::LaunchStats direct; fp4g.run(&direct)) return direct;
  Launches dl;
  dl.mem = &mem;
  exec::LaunchStats stats;
  {
    Runner r(m, m.cubin.kernels[index], cfg, args, mem, profile);
    r.set_launches(&dl);
    if (fp4.reads_stats() || small.reads_stats() || fp4g.reads_stats()) r.keep_memory_counts();   // their checks read the counters (patch 0066)
    stats = r.run();
  }
  fp4.check(stats);
  small.check(stats);
  fp4g.check(stats);
  if (!dl.queue.empty() || !dl.by_buffer.empty() || dl.extra.blocks) {
    ChildRunner runner{m, cfg, mem, profile, &stats};
    exec::devrt::complete_children(dl, mem, runner);
  }
  return stats;
}

}  // namespace vgpu::sass
