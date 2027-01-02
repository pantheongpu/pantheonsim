// Round 33 part G (docs/amddelta-r33.md): delta copies and a size gate for the AMD card path (amdcard, patch 0110, amd/src/amdcard_r30.inc).
//
// Round 32 ran 0110 on an MI350X and an MI300X (docs/amdcard-r32.md, docs/mi300x-r32.md): big GEMMs gain 4x-36x, but every launch copied
// every live allocation to the card and back (write-through), so vadd 64M lost (0.38x: 3.8 GiB each way, 2.6 s of copies), and the small programs lost to the
// card's 0.2 s start. Two switches fix that, both read through r28_env and both off unless set (only with VGPU_HOST_GPU_AMD=1, which is itself off):
//
// VGPU_HOST_GPU_AMD_DELTA=1   copy only what changed. Each live allocation keeps, per 4 KiB page (from the allocation's base, the simulator's memo page),
//                             two signatures of the bytes both sides held at the last sync: the simulator's page hash (memo::page_hash, which
//                             MemoryManager::memo_page_hashes gives without reading a chunk the program never wrote) and the card's (`card_sig` below,
//                             which a small kernel computes on the card). Before a launch the card runs, the pages to push are those the host changed
//                             since (writes, fills, copies, allocations and frees, which the memory manager reports to its memo sink; AMD devices have
//                             no memo cache, so the sink is free) and, only after a launch the simulator ran, every page whose simulator hash changed.
//                             An all-zero page is cleared on the card instead of copied. After the launch the card hashes every live page and only the
//                             pages whose card signature changed are copied back. Still write-through: the simulator's memory holds every launch's
//                             result when run_launch returns. A card without the hash kernel's code object (amdcard_r33_hashco.inc) copies back every
//                             page as before (pushes are still deltas).
// VGPU_HOST_GPU_AMD_GATE=1    a launch goes to the card only when its estimated simulator time is more than the card's cost: the start (0.2 s, once),
//                             the bytes it would push, and a fixed per-launch cost. The simulator's time is the kernel's own measured time per
//                             work-item once the simulator ran it, else a static estimate (work-items x code instructions x VGPU_HOST_GPU_AMD_GATE_NS).
//                             A kernel the simulator keeps stays fast to run there; the card never starts for a program whose launches are all small.
//
// Round 34 part G (docs/amddelta-r34.md): DELTA is on when not set whenever VGPU_HOST_GPU_AMD is on (0090's kR29DefaultWith; "0" or
// VGPU_HOST_GPU_DEFAULTS=0 gives write-through back). GATE stays opt-in; with it, VGPU_HOST_GPU_AMD_GATE_FLOPS (on with GATE unless "0") prices a GEMM
// library kernel by the sizes its arguments name (gemm_flops) before the simulator ever ran it, at VGPU_HOST_GPU_AMD_GATE_FLOP_NS (0.01) ns a flop.
//
// Round 34 part R (docs/amdroute-r34.md): GATE, GATE_FLOPS and ROUTE (the gate's per-program record, vgpu/amdcard_r34_route.hpp) are on when not set
// whenever VGPU_HOST_GPU_AMD is on; "0" or VGPU_HOST_GPU_DEFAULTS=0 turns each off.
//
// The rules that need no card are here (unit tested by tests/unit/test_turbo_amdcard_r33.cpp); the card side is amd/src/amdcard_r30.inc.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "vgpu/amdcard_r34_route.hpp"   // (round 34 part R: the gate's per-program record)
#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/memo.hpp"

namespace vgpu::amdcard {

inline constexpr uint64_t kSigPage = 4096;   // = MemoryManager::kMemoPage

inline bool r33_switch(const char* name) {
  const char* v = vgpu::hostgpu::r28_env(name);
  return v && v[0] == '1' && v[1] == '\0';
}
inline bool delta_on() {
  static const bool on = r33_switch("VGPU_HOST_GPU_AMD_DELTA");
  return on;
}
inline bool gate_on() {
  static const bool on = r33_switch("VGPU_HOST_GPU_AMD_GATE");
  return on;
}
// (round 34 part G, docs/amddelta-r34.md) the gate prices a GEMM library kernel by its floating-point work, read from its arguments, before the
// simulator ever ran it: on when not set while VGPU_HOST_GPU_AMD_GATE is on (kR29DefaultWith), "0" gives round 33's estimate back.
inline bool gate_flops_on() {
  static const bool on = r33_switch("VGPU_HOST_GPU_AMD_GATE_FLOPS");
  return on;
}
// (round 34 part R, docs/amdroute-r34.md, vgpu/amdcard_r34_route.hpp) the gate decides per program from the run's own record: on when not set
// whenever VGPU_HOST_GPU_AMD is on (kR29DefaultWith); acts only with the gate.
inline bool route_on() {
  static const bool on = r33_switch("VGPU_HOST_GPU_AMD_ROUTE");
  return on;
}
// (round 36 part T, docs/rdna2-r36.md) the gate prices the card's start as measured for its processor: on when not set whenever VGPU_HOST_GPU_AMD is
// on (kR29DefaultWith); "0" or VGPU_HOST_GPU_DEFAULTS=0 gives the one 0.25 s of the MI350X pod back.
inline bool gate_card_start_on() {
  static const bool on = r33_switch("VGPU_HOST_GPU_AMD_GATE_CARDSTART");
  return on;
}
inline double env_double(const char* name, double dflt) {
  const char* v = std::getenv(name);
  if (!v || !*v) return dflt;
  char* end = nullptr;
  const double d = std::strtod(v, &end);
  return end && *end == '\0' && d >= 0 ? d : dflt;
}

// ---- the card's page signature ------------------------------------------------------------------------------------------------------------------
// The sum (mod 2^64) over the page's 64-bit words w_i (the last one zero-padded) of mix64(w_i ^ K * (i + 1)), plus the page's length. The hash kernel
// (tools/amdcard-r33/pagehash.hip) computes exactly this, in any order (a sum), so the card's answer does not depend on its threads. mix64 is a
// bijection: a page that differs from the last one in one word always has another signature; more words collide with chance about 2^-64.
inline constexpr uint64_t kSigK = 0x9e3779b97f4a7c15ull;
inline uint64_t card_sig(const uint8_t* p, uint64_t n) {
  uint64_t s = n;
  uint64_t i = 0;
  for (; (i + 1) * 8 <= n; ++i) {
    uint64_t w;
    std::memcpy(&w, p + i * 8, 8);
    s += vgpu::memo::mix64(w ^ (kSigK * (i + 1)));
  }
  if (i * 8 < n) {
    uint64_t w = 0;
    std::memcpy(&w, p + i * 8, n - i * 8);
    s += vgpu::memo::mix64(w ^ (kSigK * (i + 1)));
  }
  return s;
}
// The signature of `n` zero bytes (an all-zero page: what the card holds after it clears one).
inline uint64_t zero_card_sig(uint64_t n) {
  static const uint8_t z[kSigPage] = {};
  return card_sig(z, std::min<uint64_t>(n, kSigPage));
}
inline uint64_t zero_sim_sig(uint64_t n) {
  static const uint8_t z[kSigPage] = {};
  return vgpu::memo::page_hash(z, static_cast<size_t>(std::min<uint64_t>(n, kSigPage)));
}

// The pages of an allocation of `size` bytes, and the length of page `p`.
inline uint64_t pages_of(uint64_t size) { return (size + kSigPage - 1) / kSigPage; }
inline uint64_t page_len(uint64_t size, uint64_t p) { return std::min<uint64_t>(kSigPage, size - p * kSigPage); }

// Runs of marked pages, as (first page, page count), with gaps of up to `gap` unmarked pages joined into one run (fewer, larger copies; an unmarked page
// copied again holds the same bytes on both sides, so joining is always safe).
inline std::vector<std::pair<uint64_t, uint64_t>> runs(const std::vector<uint8_t>& marked, uint64_t gap) {
  std::vector<std::pair<uint64_t, uint64_t>> out;
  const uint64_t n = marked.size();
  for (uint64_t i = 0; i < n;) {
    if (!marked[i]) {
      ++i;
      continue;
    }
    uint64_t end = i + 1;
    for (;;) {
      while (end < n && marked[end]) ++end;
      uint64_t j = end;
      while (j < n && !marked[j] && j - end < gap) ++j;
      if (j < n && marked[j] && j - end <= gap) {
        end = j;
        continue;
      }
      break;
    }
    out.push_back({i, end - i});
    i = end;
  }
  return out;
}

// Which of [lo, hi) (addresses) falls on which pages of an allocation at `base` of `size` bytes: marks them. Returns how many were newly marked.
inline uint64_t mark_span(std::vector<uint8_t>& marked, uint64_t base, uint64_t size, uint64_t lo, uint64_t hi) {
  if (hi <= base || lo >= base + size || hi <= lo) return 0;
  lo = std::max(lo, base) - base;
  hi = std::min(hi, base + size) - base;
  uint64_t n = 0;
  for (uint64_t p = lo / kSigPage; p < pages_of(hi); ++p)
    if (p < marked.size() && !marked[p]) marked[p] = 1, ++n;
  return n;
}

// ---- the size gate ------------------------------------------------------------------------------------------------------------------------------
struct GateCosts {
  double start_s = 0.25;          // the card's start: ROCm's HIP in its own namespace, hipInit, the window (0.14-0.21 s measured in round 32)
  double guess_start_s = 0.25;    // (round 36 part T) the start a static guess is weighed against (start_for)
  double launch_s = 0.0015;       // one card launch's fixed cost: launch, synchronize, the hash kernel and its read-back
  double push_bps = 8e9;          // host to card, bytes per second (hipMemcpy from pageable memory)
  double hash_bps = 6e9;          // the simulator's page hashes after a launch it ran, bytes per second
  double static_ns = 0.25;        // ns of simulator time per work-item per code instruction, for a kernel the simulator has not run yet
  double lds_factor = 7;          // ... times this for a kernel that uses LDS (a tiled kernel: its code is a loop). MI350X, round 33: the tiled sgemm ran
                                  // 5-9x its straight-line estimate, softmax 2048 (LDS reduction) 0.05x; 16 sent softmax to the card, 7 keeps it
                                  // and still sends sgemm 2048 from its first launch
  double max_insns = 256;         // code instructions counted at most (library kernels are unrolled: their code length is not their work per item)
  double credit_after = 4;        // the simulator's time on kept launches pays toward the start only past this many starts' worth (a long program)
  double flop_ns = 0.01;          // (round 34) ns of simulator time per floating-point operation of a GEMM kernel the simulator has not run yet (MI350X
                                  // pod, round 33 logs: rocBLAS sgemm 1024-4096 ran at 0.005-0.014 ns/flop on 27 EPYC 9755 cores)
  // The start of a card whose processor was measured; `dflt` for any other. RDNA2 (RX 6800, gfx1030, ROCm 7.2.0): 0.024-0.036 s.
  static double start_of(const std::string& arch, double dflt) { return arch.compare(0, 6, "gfx103") == 0 ? 0.04 : dflt; }
  static GateCosts from_env(const std::string& arch = {}) {
    GateCosts c;
    if (gate_card_start_on()) c.start_s = start_of(arch, c.start_s);
    c.start_s = env_double("VGPU_HOST_GPU_AMD_GATE_START_S", c.start_s);
    c.guess_start_s = env_double("VGPU_HOST_GPU_AMD_GATE_START_S", c.guess_start_s);
    c.launch_s = env_double("VGPU_HOST_GPU_AMD_GATE_LAUNCH_S", c.launch_s);
    c.static_ns = env_double("VGPU_HOST_GPU_AMD_GATE_NS", c.static_ns);
    c.lds_factor = env_double("VGPU_HOST_GPU_AMD_GATE_LDS", c.lds_factor);
    c.flop_ns = env_double("VGPU_HOST_GPU_AMD_GATE_FLOP_NS", c.flop_ns);
    return c;
  }
};

struct GateInput {
  uint64_t items = 0;            // work-items in the launch
  uint64_t code_bytes = 0;       // the kernel's code
  bool lds = false;              // the kernel reserves LDS
  double sim_s_per_item = -1;    // measured: the simulator's last run of this kernel, seconds per work-item (<0: never ran)
  bool started = false;          // the card is running
  uint64_t push_bytes = 0;       // what this launch would push (before the start: every materialized byte)
  uint64_t hash_bytes = 0;       // what the simulator's hashes would read first (after a launch it ran)
  double flops = 0;              // (round 34) a GEMM kernel's floating-point operations, from its arguments (gemm_flops); 0: not a GEMM the gate knows
  double sim_s_per_flop = -1;    // (round 34) measured: the simulator's last run of this kernel, seconds per flop (<0: never ran)
};

inline double estimated_sim_s(const GateInput& in, const GateCosts& c) {
  if (in.flops > 0) return in.flops * (in.sim_s_per_flop >= 0 ? in.sim_s_per_flop : c.flop_ns * 1e-9);   // (round 34: a GEMM, by its work)
  if (in.sim_s_per_item >= 0) return in.sim_s_per_item * static_cast<double>(in.items);
  const double insns = std::clamp(static_cast<double>(in.code_bytes) / 6.0, 1.0, c.max_insns);   // GCN/CDNA instructions are 4 or 8 bytes
  return static_cast<double>(in.items) * insns * c.static_ns * 1e-9 * (in.lds ? c.lds_factor : 1.0);
}
inline double estimated_card_s(const GateInput& in, const GateCosts& c) {
  return (in.started ? 0.0 : c.start_s) + c.launch_s + static_cast<double>(in.push_bytes) / c.push_bps +
         static_cast<double>(in.hash_bytes) / c.hash_bps;
}
// The start's cost still to pay after `kept_s` of simulator time on kept launches: all of it until the program has run credit_after starts' worth (so
// a short program whose launches are all a little below the line never pays a start it cannot win back), then nothing.
inline double start_left(const GateCosts& c, double kept_s) { return kept_s >= c.credit_after * c.start_s ? 0.0 : c.start_s; }
// (round 36 part T) The start `in` is weighed against. A kernel the simulator never ran and that is no known GEMM has only the static estimate, which
// can be many times too high (softmax 2048: 10x or more). A card with a short start would take such a launch on the guess, and the simulator would then never measure
// it. So a guess must beat the long start; the simulator runs the launch otherwise, and from then on its measured time meets the card's own start.
inline double start_for(const GateInput& in, const GateCosts& c, double kept_s) {
  GateCosts k = c;
  if (in.flops <= 0 && in.sim_s_per_item < 0) k.start_s = std::max(c.start_s, c.guess_start_s);
  return start_left(k, kept_s);
}
// True: the card. False: the simulator keeps it.
inline bool gate_card(const GateInput& in, const GateCosts& c) { return estimated_sim_s(in, c) > estimated_card_s(in, c); }

// ---- (round 34 part G) a GEMM library kernel's work, from its arguments ---------------------------------------------------------------------------
// rocBLAS's and hipBLASLt's Tensile kernels have no code size the gate can use (their symbols have none; their code is an unrolled loop over K
// anyway), so round 33 learned their cost only from a first launch in the simulator: rbgemm 4096 lost most of its card win. Their metadata names
// the problem's sizes. ROCm 7.2's gfx950 libraries use two forms (counted over every rocBLAS and hipBLASLt code object): the assembly kernels'
// SizesFree0, SizesFree1, SizesFree2 (M, N, batch) and SizesSum0 (K), one u32 each (62,374 kernels), and the source kernels' SizesFree (a u96:
// M, N, batch) and SizesSum (K) (3,896 kernels, the fallback libraries). The work is 2 * M * N * batch * K; a packed argument is the product of its
// u32 words, and a batch of 0 counts as 1. 0 when M, N or K is missing, or an argument is not whole u32 words inside the segment.
struct NamedArg {
  std::string name;
  uint32_t offset = 0, size = 0;
};
inline double gemm_flops(const std::vector<NamedArg>& args, const uint8_t* bytes, size_t n) {
  double m = -1, nn = -1, k = -1, batch = 1, free_packed = -1;
  for (const NamedArg& a : args) {
    double* to = nullptr;
    if (a.name == "SizesFree0") to = &m;
    else if (a.name == "SizesFree1") to = &nn;
    else if (a.name == "SizesFree2") to = &batch;
    else if (a.name == "SizesSum0" || a.name == "SizesSum") to = &k;
    else if (a.name == "SizesFree") to = &free_packed;
    else continue;
    if (!a.size || a.size % 4 || a.size > 16 || uint64_t{a.offset} + a.size > n) return 0;
    double v = 1;
    for (uint32_t w = 0; w < a.size; w += 4) {
      uint32_t x = 0;
      std::memcpy(&x, bytes + a.offset + w, 4);
      const bool batch_word = to == &batch || (to == &free_packed && w == 8);
      if (batch_word && x == 0) x = 1;
      v *= static_cast<double>(x);
    }
    *to = v;
  }
  if (free_packed >= 0) {
    if (m >= 0 || nn >= 0) return 0;   // (both forms at once: not a layout the gate knows)
    m = free_packed, nn = 1;
  }
  if (m < 0 || nn < 0 || k < 0) return 0;
  return 2.0 * m * nn * std::max(batch, 1.0) * k;
}

}  // namespace vgpu::amdcard
