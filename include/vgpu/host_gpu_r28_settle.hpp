// Host-GPU turbo mode, round 28 part W (patch 0079, docs/settle-r28.md): what comes back to the simulator before a library call on the card.
//
// Patch 0061's lib_call (cuBLAS / cuBLASLt) and patch 0073's r28libs2_call (cuDNN / cuFFT / cuSOLVER / cuSPARSE) start, when the card alone holds
// anything, by making the simulator the holder of everything (reset_for_simulator: every chunk only the card held is pulled and kept), then push what
// the call reads and pull its result. A program whose own kernels run on the card between library calls pays the pull of its whole card-held memory
// before each call (part Q: 25 MiB a call around a 0.5 ms Cholesky factorization).
//
// With VGPU_HOST_GPU_SETTLE2=1 nothing comes back for the call:
//   * a chunk of an operand that the card holds (the card's alone, or shared) is used where it is; only chunks the simulator alone holds are pushed;
//   * the chunks the call writes are the card's alone afterwards (the gate pulls them when the simulator next reads them), so nothing is pulled either;
//     a chunk of a written region that the call does not wholly overwrite (a region's first or last chunk, a matrix with gaps between its columns) and
//     that the card does not hold is pushed first;
//   * an operand that is read and written (an in-place routine) and that only the card holds is copied aside on the card before the call, and copied
//     back if the library refuses the call, so that the host path reads the operand as it was (VGPU_HOST_GPU_SETTLE2_SNAP=0, or no card memory for
//     the copy: such an operand is pulled first instead);
//   * when the call then goes to the simulator (the measured rule, a refusal), the chunks its read regions cover that only the card holds are pulled,
//     in one pass, and nothing else;
//   * the verify switches of 0061 / 0073 (the simulator computes too and its result is the program's): every region of the call is pulled first and
//     the written chunks are the simulator's alone afterwards.
//
// What is here has no driver in it and is the code the runtime runs: the protocol is written against `Ops` (the runtime's tracked memory in
// src/runtime/host_gpu_r28_settle_members.inc; a model of two memories in tests/unit/test_turbo_r28_settle.cpp).
//
// Ops:
//   static constexpr uint64_t chunk                    the residency's granule (64 KiB)
//   Alloc* find(addr, len)                             the tracked allocation that holds [addr, addr + len) whole, or null
//   uint64_t base(const Alloc&), size(const Alloc&)
//   bool host_only(Alloc&, ch), card_only(Alloc&, ch)  the chunk's holder (neither: both hold the same bytes)
//   bool kept(Alloc&, ch)                              the simulator's chunk whose copy on the card is known unwritten (Keep::kKept, after judge)
//   void judge(Alloc&, first, last)                    the kept chunks of the range that were written since lapse
//   uint64_t pull(Alloc&, first, last)                 the card-only chunks of the range come back (both hold them then); the bytes copied
//   uint64_t push(Alloc&, first, count)                the chunks are marked kept and copied to the card; the bytes, ~0 when the copy failed
//   bool push_finish()
//   void to_card(Alloc&, first, last)                  the chunks are the card's alone, no keep
//   void to_host(Alloc&, first, last)                  shared chunks become the simulator's alone (the card's copy is stale), no keep
//   void publish(Alloc&)                               the allocation's count of card-valid chunks is published (the gate reads it)
//   bool scratch(bytes)                                card memory for the copies aside
//   bool snapshot(addr, bytes, at), restore(addr, bytes, at)
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "vgpu/host_gpu_r26_libs.hpp"

namespace vgpu::hostgpu {

struct R28SettleSwitches {
  bool on = false;    // VGPU_HOST_GPU_SETTLE2 (default 0: the settle before a library call is as before)
  bool snap = true;   // VGPU_HOST_GPU_SETTLE2_SNAP: an in-place operand only the card holds is copied aside on the card (0: pulled first)
  bool stat = false;  // VGPU_HOST_GPU_SETTLE2_STAT: the host_gpu_settle summary line (and the counting it needs) with the switch off too
};
inline R28SettleSwitches r28settle_switches(const char* (*get)(const char*)) {
  R28SettleSwitches s;
  s.on = lib_env_flag(get("VGPU_HOST_GPU_SETTLE2"), false);
  s.snap = lib_env_flag(get("VGPU_HOST_GPU_SETTLE2_SNAP"), true);
  s.stat = lib_env_flag(get("VGPU_HOST_GPU_SETTLE2_STAT"), false);
  return s;
}

// A region with no gaps: every byte of its span is the region's.
inline bool r28settle_dense(const LibRegion& r) { return r.cols <= 1 || r.ld_bytes == r.col_bytes; }
// Whether a call that writes `r` overwrites every byte of [lo, hi).
inline bool r28settle_covers(const LibRegion& r, uint64_t lo, uint64_t hi) { return r28settle_dense(r) && lo >= r.addr && hi <= r.addr + r.span(); }
// A written region whose bytes the call also reads: marked read itself, or overlapped by a region that is (the same matrix given as input and output).
inline bool r28settle_in_place(const std::vector<LibRegion>& rs, size_t i) {
  if (i >= rs.size() || !rs[i].write) return false;
  if (rs[i].read) return true;
  for (size_t j = 0; j < rs.size(); ++j)
    if (j != i && rs[j].read && lib_overlap(rs[i], rs[j])) return true;
  return false;
}
// Whether the card holds a chunk's bytes: kept (lib_call's own rule, the only one with the switch off), or, in a narrowed call, not the simulator's alone.
inline bool r28settle_held(bool kept, bool host_only, bool narrow) { return kept || (narrow && !host_only); }

// One library call's state.
struct R28SettleCall {
  bool narrow = false;   // this call settles by its operands (the switch is on and the card held something when it came)
  bool verify = false;   // 0061's / 0073's verify switch: the simulator's result is the program's
  bool ran = false;      // the card's library may have written (r28settle_pre_run was reached)
  struct Snap {
    uint64_t addr = 0, bytes = 0, at = 0;
  };
  std::vector<Snap> snaps;
  // What the call moved (the runtime's counters).
  uint64_t pulled = 0, pushed = 0, snapped = 0, restored = 0, stayed = 0, host_pulled = 0;
};

// Calls fn(index, region, allocation, first chunk, last chunk) for every region that is read (`reads`) or written (`writes`) and lies in one allocation.
template <class Ops, class Fn>
inline void r28settle_each(Ops& o, const std::vector<LibRegion>& rs, bool reads, bool writes, Fn&& fn) {
  for (size_t i = 0; i < rs.size(); ++i) {
    const LibRegion& r = rs[i];
    if (!((reads && r.read) || (writes && r.write)) || !r.span()) continue;
    auto* a = o.find(r.addr, r.span());
    if (!a) continue;
    const uint64_t b = o.base(*a);
    fn(i, r, *a, (r.addr - b) / Ops::chunk, (r.addr + r.span() - 1 - b) / Ops::chunk);
  }
}

// The call starts (the card holds chunks the simulator does not, the switch is on). Nothing comes back, except under verify, where the simulator
// computes the call too: every region of it is pulled now.
template <class Ops>
inline void r28settle_enter(Ops& o, R28SettleCall& st, const std::vector<LibRegion>& rs, bool verify) {
  st = R28SettleCall{};
  st.narrow = true;
  st.verify = verify;
  if (!verify) return;
  r28settle_each(o, rs, true, true, [&](size_t, const LibRegion&, auto& a, uint64_t first, uint64_t last) {
    st.pulled += o.pull(a, first, last);
    o.publish(a);
  });
}

// Before the card's library runs (the read regions are on the card: lib_call's own push, which asks r28settle_held). False: a copy to the card failed.
template <class Ops>
inline bool r28settle_pre_run(Ops& o, R28SettleCall& st, const std::vector<LibRegion>& rs, bool snap_on) {
  if (!st.narrow) return true;
  st.ran = true;
  if (st.verify) return true;   // (every region was pulled; the written chunks are the simulator's afterwards)
  // 1. A chunk of a written region the call does not wholly overwrite must hold the simulator's bytes around what the call writes, because the whole
  //    chunk is the card's afterwards. (A region that is read too was pushed as an operand.)
  bool ok = true;
  r28settle_each(o, rs, false, true, [&](size_t, const LibRegion& r, auto& a, uint64_t first, uint64_t last) {
    if (r.read || !ok) return;
    o.judge(a, first, last);
    const uint64_t b = o.base(a), end = b + o.size(a);
    const auto needs = [&](uint64_t c) {
      const uint64_t lo = b + c * Ops::chunk;
      return !r28settle_held(o.kept(a, c), o.host_only(a, c), true) && !r28settle_covers(r, lo, std::min<uint64_t>(lo + Ops::chunk, end));
    };
    for (uint64_t c = first; c <= last;) {
      if (!needs(c)) {
        ++c;
        continue;
      }
      uint64_t e = c;
      while (e < last && needs(e + 1)) ++e;
      const uint64_t bytes = o.push(a, c, e - c + 1);
      if (bytes == ~uint64_t{0}) {
        ok = false;
        return;
      }
      st.pushed += bytes;
      c = e + 1;
    }
  });
  const bool finished = o.push_finish();
  if (!ok || !finished) return false;
  // 2. An in-place operand only the card holds: the library overwrites the one copy of the call's input. It is copied aside on the card (and put back
  //    if the library refuses the call), or pulled first, so that the simulator's host path can still read it.
  std::vector<size_t> inplace;
  uint64_t total = 0;
  r28settle_each(o, rs, false, true, [&](size_t i, const LibRegion& r, auto& a, uint64_t first, uint64_t last) {
    if (!r28settle_in_place(rs, i)) return;
    bool card = false;
    for (uint64_t c = first; c <= last && !card; ++c) card = o.card_only(a, c);
    if (!card) return;
    inplace.push_back(i);
    total += r.span();
  });
  if (inplace.empty()) return true;
  const bool snap = snap_on && o.scratch(total);
  uint64_t at = 0;
  for (const size_t i : inplace) {
    const LibRegion& r = rs[i];
    auto* a = o.find(r.addr, r.span());
    if (!a) continue;
    if (snap && o.snapshot(r.addr, r.span(), at)) {
      st.snaps.push_back({r.addr, r.span(), at});
      st.snapped += r.span();
      at += r.span();
      continue;
    }
    const uint64_t b = o.base(*a);
    st.pulled += o.pull(*a, (r.addr - b) / Ops::chunk, (r.addr + r.span() - 1 - b) / Ops::chunk);
    o.publish(*a);
  }
  return true;
}

// After the library ran the call, for each written region (`span` its bytes). True: the region stays on the card, its chunks the card's alone (nothing
// is pulled now). False: the caller pulls it as before (not a narrowed call), or the simulator computes it (verify: the chunks are the simulator's).
template <class Ops, class Alloc>
inline bool r28settle_stays(Ops& o, R28SettleCall& st, Alloc& a, uint64_t first, uint64_t last, uint64_t span) {
  if (!st.narrow) return false;
  if (st.verify) {
    o.to_host(a, first, last);
    o.publish(a);
    return false;
  }
  o.to_card(a, first, last);
  o.publish(a);
  st.stayed += span;
  return true;
}

// The call returns `code` (lib_call's: 1 the card computed it, 2 verify, 0 the measured rule keeps it on the host, -1 refused, 3 the old way: patch
// 0029's product, which settles for itself). When the simulator's host path computes the call: an operand copied aside is put back, written chunks both
// sides shared are the simulator's alone (the card's copy may have been written), and the card-only chunks of the read regions are pulled.
// False: an operand copied aside could not be put back (data only the card held is lost: the caller ends the process as a failed launch does).
template <class Ops>
inline bool r28settle_exit(Ops& o, R28SettleCall& st, const std::vector<LibRegion>& rs, int code) {
  if (!st.narrow) return true;
  st.narrow = false;
  if (code == 1 || code == 2) {
    st.snaps.clear();
    return true;
  }
  bool ok = true;
  if (st.ran) {
    for (const R28SettleCall::Snap& s : st.snaps) {
      if (o.restore(s.addr, s.bytes, s.at)) st.restored += s.bytes;
      else ok = false;
    }
    r28settle_each(o, rs, false, true, [&](size_t, const LibRegion&, auto& a, uint64_t first, uint64_t last) {
      o.to_host(a, first, last);
      o.publish(a);
    });
  }
  st.snaps.clear();
  if (!ok) return false;
  if (code == 3) return true;
  r28settle_each(o, rs, true, false, [&](size_t, const LibRegion&, auto& a, uint64_t first, uint64_t last) {
    st.host_pulled += o.pull(a, first, last);
    o.publish(a);
  });
  return true;
}

// The counters of a process (the host_gpu_settle line).
struct R28SettleStats {
  uint64_t calls = 0;          // library calls that reached lib_call / r28libs2_call
  uint64_t held_calls = 0;     // ... while the card held chunks the simulator did not (the settle ran)
  uint64_t narrow_calls = 0;   // ... settled by their operands (the switch on)
  uint64_t settled_bytes = 0;  // pulled by the settle before the call (the switch off: everything the card alone held)
  uint64_t operand_bytes = 0;       // the spans of the calls' regions
  uint64_t operand_chunk_bytes = 0; // the chunks those spans touch (a chunk two regions share counts twice)
  uint64_t operand_card_bytes = 0;  // ... of which only the card held when the call came
  uint64_t pushed_bytes = 0, snapped_bytes = 0, restored_bytes = 0, stayed_bytes = 0, host_pulled_bytes = 0, in_place_pulled_bytes = 0;
  uint64_t snaps = 0, restores = 0, card = 0, host = 0;
  double settle_s = 0;   // the settle before the call
  double call_s = 0;     // lib_call / r28libs2_call from entry to return (the settle, the push, the library, the pull; not the shim's host path)
};

}  // namespace vgpu::hostgpu
