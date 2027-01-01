// Round 34 part E (patch 0131, docs/multipol-r34.md): VGPU_HOST_GPU_MULTIPOLICY, the launch policy of a program with several simulated devices on
// several host cards.
//
// What round 33 measured (docs/multi3-r33.md, 4x A10G, no peer path): all_reduce gets 11.46 GB/s with every launch on the cards, 3.21 GB/s under the
// defaults (native 6.52). Under the defaults no launch even reaches the cost test: the program enables peer access, so MemoryManager::card_blocker
// keeps every launch in the simulator ("peer access links ..."; refused_safety=293 of 293). With VGPU_HOST_GPU_MULTI2_PEER=trust the launches reach
// the cost test, and it keeps them (kept_cost=292): policy_pays prices every tracked byte pushed and pulled back, against static_sim_seconds, a
// one-pass lower bound of the simulator's time (the kernels loop over their buffers: the simulator took ~20 ms a launch).
//
// With VGPU_HOST_GPU_MULTIPOLICY on (read through r28_env; one of the 0090 defaults from round 34, =0 turns it off):
//   (1) 0082's card-to-card copies are on (as VGPU_HOST_GPU_MULTI2=1);
//   (2) a peer link no longer keeps a launch in the simulator when the kernel's own code cannot reach another device's memory: every global, generic or
//       atomic address of its SASS is computed from its parameters, special registers and immediates only, never from a value read from memory or from
//       a constant bank other than the parameters' (peer_address_check below: a forward data flow over the section's branches; flow-insensitive
//       when the flow cannot be followed). Arguments holding another device's pointer were refused already (kernel_eligible). A PTX-only
//       module (no SASS to read), a call out of the section, or an instruction the check does not know: refused, as before. This replaces
//       VGPU_HOST_GPU_MULTI2_PEER=trust (which stays its own opt-in) for the kernels it can prove;
//   (3) a device that has been an end of a copy between two carded devices prices its launches as 0111 (b) did (what the launch pushes now, once; no
//       pull back), with the simulator's time the larger of the static bound and the kernel's measured history; a launch that still does not pay is
//       kept while its device's account of such kept launches' simulator time is below the push's cost, then bought (rent or buy);
//   (4) 0111 (c) (the simulator's copy for an untouched destination when the cards have no peer path) runs only when a probe measures the host's own
//       copy faster than the driver's staged card copy for that pair (on the A10G rig: 10.05 against 12.07 GB/s, so not there).
// VGPU_HOST_GPU_MULTIPOLICY_PEER=0 / _PRICE=0 / _RENT=0 turn (2) / (3) / (3)'s rent off for A/B. No driver here: tests/unit/test_turbo_multipol_r34.cpp.
#pragma once

#include <algorithm>
#include <bitset>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "vgpu/host_gpu.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r28_multi2.hpp"
#include "vgpu/sass/sass.hpp"

namespace vgpu::hostgpu::r34mp {

inline bool flag(const char* v) { return v && *v && !(v[0] == '0' && !v[1]); }
inline bool zero(const char* v) { return v && v[0] == '0' && !v[1]; }

struct Switches {
  bool on = false;     // VGPU_HOST_GPU_MULTIPOLICY (through r28_env)
  bool peer = true;    // _PEER=0: (2) off
  bool price = true;   // _PRICE=0: (3) off
  bool rent = true;    // _RENT=0: (3) without the rent
  bool gate_c = true;  // _GATE_C=0: 0111 (c) as it was (no probe)
};

inline Switches switches(const char* (*get)(const char*)) {
  Switches s;
  s.on = flag(r28_env_with("VGPU_HOST_GPU_MULTIPOLICY", get));
  s.peer = !zero(get("VGPU_HOST_GPU_MULTIPOLICY_PEER"));
  s.price = !zero(get("VGPU_HOST_GPU_MULTIPOLICY_PRICE"));
  s.rent = !zero(get("VGPU_HOST_GPU_MULTIPOLICY_RENT"));
  s.gate_c = !zero(get("VGPU_HOST_GPU_MULTIPOLICY_GATE_C"));
  return s;
}

inline const Switches& process_switches() {
  static const Switches s = switches([](const char* n) -> const char* { return std::getenv(n); });
  return s;
}

// ---- (2) the kernel's addresses ------------------------------------------------------------------------------------------------------------------

// Whether MemoryManager::card_blocker's answer is the peer link alone (it is asked last, so every other check passed) and (2) is on: the launch's
// verdict is then given only if peer_address_check finds the kernel safe (Impl::r34mp_gate).
inline bool peer_link_checked(const Switches& s, const char* blocker) {
  return s.on && s.peer && blocker && std::strncmp(blocker, kR28M2PeerBlocker, sizeof kR28M2PeerBlocker - 1) == 0;
}

enum class PeerWhy : uint8_t { Safe, LoadedAddress, Call, Unknown, NoCode };
inline const char* peer_why_name(PeerWhy w) {
  switch (w) {
    case PeerWhy::Safe: return "safe";
    case PeerWhy::LoadedAddress: return "an address computed from a value read from memory";
    case PeerWhy::Call: return "a call out of the kernel's section";
    case PeerWhy::Unknown: return "an instruction the address check does not know";
    case PeerWhy::NoCode: return "no SASS to check";
  }
  return "?";
}
struct PeerVerdict {
  bool safe = false;
  PeerWhy why = PeerWhy::NoCode;
  uint64_t pc = 0;   // the first instruction that refused it
};

// Register numbers: R<n> is n (0..254), UR<n> is 256 + n. RZ and URZ are not registers.
inline constexpr unsigned kRegs = 512;

// The registers named in an operand's text (Mem, Text): every R<n> and UR<n>, each with the one after it (a 64-bit base is a pair; taking the next one
// always errs towards "loaded").
inline void text_regs(const std::string& t, unsigned urz, std::vector<unsigned>& out) {
  for (size_t i = 0; i < t.size(); ++i) {
    if (i && (std::isalnum(static_cast<unsigned char>(t[i - 1])) || t[i - 1] == '_')) continue;
    bool u = false;
    size_t j = i;
    if (t[j] == 'U' && j + 1 < t.size() && t[j + 1] == 'R') { u = true; ++j; }
    if (t[j] != 'R' || j + 1 >= t.size() || !std::isdigit(static_cast<unsigned char>(t[j + 1]))) continue;
    unsigned n = 0;
    size_t k = j + 1;
    while (k < t.size() && std::isdigit(static_cast<unsigned char>(t[k]))) n = n * 10 + static_cast<unsigned>(t[k++] - '0');
    if (u) {
      if (n >= urz) continue;
      out.push_back(256 + n);
      if (n + 1 < urz) out.push_back(256 + n + 1);
    } else {
      if (n >= sass::kRZ) continue;
      out.push_back(n);
      if (n + 1 < sass::kRZ) out.push_back(n + 1);
    }
    i = k - 1;
  }
}

// The registers an operand reads (sources) or writes (destinations).
inline void operand_regs(const sass::Operand& o, unsigned urz, std::vector<unsigned>& out) {
  switch (o.kind) {
    case sass::Kind::Reg:
      if (o.reg == sass::kRZ) return;
      for (unsigned i = 0; i < std::max<unsigned>(1, o.width) && o.reg + i < sass::kRZ; ++i) out.push_back(o.reg + i);
      return;
    case sass::Kind::UReg:
      if (o.reg >= urz) return;
      for (unsigned i = 0; i < std::max<unsigned>(1, o.width) && o.reg + i < urz; ++i) out.push_back(256 + o.reg + i);
      return;
    case sass::Kind::Mem:
    case sass::Kind::Text:
      text_regs(o.text, urz, out);
      if (o.kind == sass::Kind::Mem && o.reg != sass::kRZ && o.reg < sass::kRZ) {   // (the base as decoded, whatever the text says)
        out.push_back(o.reg);
        if (o.reg + 1 < sass::kRZ) out.push_back(o.reg + 1);
      }
      return;
    case sass::Kind::UCBank:
      if (o.reg < urz) out.push_back(256 + o.reg);
      return;
    default:
      return;
  }
}

// Shared, local and constant accesses: their addresses cannot reach another device's window (a value they read is still "loaded").
inline bool own_space_access(sass::Op op) {
  switch (op) {
    case sass::Op::LDS: case sass::Op::STS: case sass::Op::LDL: case sass::Op::STL: case sass::Op::LDSM: case sass::Op::STSM:
    case sass::Op::ATOMS: case sass::Op::LDC: case sass::Op::ULDC:
      return true;
    default:
      return false;
  }
}

// Whether what an instruction writes is a value read from memory (or from a constant bank other than bank 0, where a __constant__ variable could hold
// a pointer), whatever its register sources are.
inline bool reads_memory_value(const sass::Instr& ins) {
  if (ins.op == sass::Op::LDC) return ins.f[4] != 0;                       // (bank 0: the parameters, which kernel_eligible reads word by word)
  if (ins.op == sass::Op::ULDC) return (ins.f[1] ? ins.f[2] : (ins.src.empty() ? 1u : ins.src[0].reg)) != 0;
  for (const sass::Operand& o : ins.src) {
    if (o.kind == sass::Kind::Mem) return true;
    if (o.kind == sass::Kind::CBank && o.reg != 0) return true;
    if (o.kind == sass::Kind::UCBank) return true;
  }
  switch (ins.op) {   // (operations whose result is another lane's, a texture's or the memory system's)
    case sass::Op::TEX: case sass::Op::TLD: case sass::Op::TLD4: case sass::Op::TXD: case sass::Op::SULD: case sass::Op::LDGMC: case sass::Op::LDTM:
      return true;
    default:
      return false;
  }
}

// The check, over the kernel's own code section. `sm`: the architecture it was decoded for (URZ's number).
inline PeerVerdict peer_address_check(const std::vector<const sass::Instr*>& code, int sm) {
  PeerVerdict v;
  if (code.empty()) return v;
  const unsigned urz = sm >= 100 ? 255u : 63u;
  std::vector<unsigned> regs;
  for (const sass::Instr* ins : code) {
    if (ins->op == sass::Op::Unknown) {
      v.why = PeerWhy::Unknown;
      v.pc = ins->pc;
      return v;
    }
    if (ins->op == sass::Op::CALL) {
      bool rel = false;
      for (const std::string& m : ins->mods) rel = rel || m == "REL";
      bool label = !ins->src.empty() && ins->src[0].kind == sass::Kind::Label;
      if (!rel || !label) {
        v.why = PeerWhy::Call;
        v.pc = ins->pc;
        return v;
      }
    }
  }
  // Forward data flow over the section's control flow: the registers that may hold a loaded value on entry to each instruction (the union over its
  // predecessors). An unpredicated write replaces what its registers held; a predicated one adds to it. A branch to a label is an edge to that
  // instruction, an unpredicated BRA or EXIT has no fall-through. Code whose flow cannot be followed (a jump through a register, a return, a call inside
  // the section, a label outside it) is taken flow-insensitively: a register loaded anywhere is loaded everywhere.
  const size_t n = code.size();
  using Set = std::bitset<kRegs>;
  bool follow = true;
  std::vector<std::vector<size_t>> succ(n);
  for (size_t i = 0; i < n && follow; ++i) {
    const sass::Instr& ins = *code[i];
    const bool always = ins.guard == sass::kPT && !ins.guard_not;
    bool falls = true;
    switch (ins.op) {
      case sass::Op::BRX: case sass::Op::JMP: case sass::Op::RET: case sass::Op::CALL:
        follow = false;
        break;
      case sass::Op::BRA: {
        int64_t label = -1;
        bool cond = false;
        for (const sass::Operand& o : ins.src) {
          if (o.kind == sass::Kind::Label) label = o.imm;
          else cond = true;
        }
        const int64_t base = static_cast<int64_t>(code[0]->pc);
        const int64_t off = label - base;
        if (label < 0 || off < 0 || off % 16 || static_cast<size_t>(off / 16) >= n) { follow = false; break; }
        succ[i].push_back(static_cast<size_t>(off / 16));
        falls = !always || cond;
        break;
      }
      case sass::Op::EXIT:
        falls = !always;
        break;
      default:
        break;
    }
    if (falls && i + 1 < n) succ[i].push_back(i + 1);
  }
  const auto transfer = [&](const sass::Instr& ins, Set& s, bool strong) {
    std::vector<unsigned> w;
    for (const sass::Operand& o : ins.dst)
      if (o.kind == sass::Kind::Reg || o.kind == sass::Kind::UReg) operand_regs(o, urz, w);
    if (w.empty()) return;
    bool from = reads_memory_value(ins);
    if (!from) {
      regs.clear();
      for (const sass::Operand& o : ins.src) operand_regs(o, urz, regs);
      for (unsigned r : regs) from = from || s[r];
    }
    const bool always = ins.guard == sass::kPT && !ins.guard_not;
    for (unsigned r : w) {
      if (from) s.set(r);
      else if (strong && always) s.reset(r);
    }
  };
  std::vector<Set> in(n);
  if (follow) {
    std::vector<char> queued(n, 1);   // (every instruction once, the first on top; then whatever its predecessors change)
    std::vector<size_t> work;
    for (size_t i = n; i-- > 0;) work.push_back(i);
    while (!work.empty()) {
      const size_t i = work.back();
      work.pop_back();
      queued[i] = 0;
      Set out = in[i];
      transfer(*code[i], out, true);
      for (size_t j : succ[i]) {
        const Set merged = in[j] | out;
        if (merged != in[j]) {
          in[j] = merged;
          if (!queued[j]) queued[j] = 1, work.push_back(j);
        }
      }
    }
    // (an instruction no path reaches keeps an empty set: it never runs)
  } else {
    Set all;
    for (bool changed = true; changed;) {
      const Set before = all;
      for (const sass::Instr* ins : code) transfer(*ins, all, false);
      changed = all != before;
    }
    for (Set& s : in) s = all;
  }
  for (size_t i = 0; i < n; ++i) {
    const sass::Instr* ins = code[i];
    if (own_space_access(ins->op)) continue;
    for (const auto* ops : {&ins->src, &ins->dst})
      for (const sass::Operand& o : *ops) {
        if (o.kind != sass::Kind::Mem) continue;
        regs.clear();
        operand_regs(o, urz, regs);
        for (unsigned r : regs)
          if (in[i][r]) {
            v.why = PeerWhy::LoadedAddress;
            v.pc = ins->pc;
            return v;
          }
      }
  }
  v.safe = true;
  v.why = PeerWhy::Safe;
  return v;
}

// ---- (3) the cost test of an endpoint device ----------------------------------------------------------------------------------------------------

// The rent of one device: the simulator's seconds of the launches (3) kept since its last buy.
struct Rent {
  double spent = 0;
  uint64_t kept = 0, bought = 0, admitted = 0;
};

struct PolicyVerdict {
  bool keep = false;
  bool by_price = false;   // kept by policy_pays, sent by the push-once price
  bool by_rent = false;    // ... sent because the rent paid for the push
};

// `priced`: the device is an endpoint and (3) is on. `predicted_s`: the kernel's measured history (SimTimeTable::predict), < 0 when none.
// `move_per_s`: the push rate the rent charges (the runtime's measured rate, Rates::move_per_s).
inline PolicyVerdict policy(bool priced, bool rent_on, uint64_t blocks, uint32_t threads_per_block, uint64_t static_instrs, uint64_t policy_bytes, uint64_t push_bytes,
                            double predicted_s, double move_per_s, bool driver_up, const Costs& c, Rent* rent) {
  PolicyVerdict v;
  const bool old_pays = policy_pays(blocks, threads_per_block, static_instrs, policy_bytes, driver_up, c);
  if (!priced || old_pays) {
    v.keep = !old_pays;
    return v;
  }
  Costs cm = c;   // (the push at the runtime's measured rate, when it has one)
  if (move_per_s > 0) cm.push_bytes_per_s = move_per_s;
  Estimate e;
  e.sim_s = std::max(static_sim_seconds(blocks, threads_per_block, static_instrs, c), predicted_s);
  e.push_bytes = push_bytes;
  e.pull_bytes = 0;
  e.start_s = driver_up ? 0.0 : std::max(c.start_cost_s, 0.0);
  if (should_offload(e, cm)) {
    v.by_price = true;
    if (rent) ++rent->admitted;
    return v;
  }
  if (rent_on && rent && e.sim_s >= c.min_sim_s) {
    const double cost = static_cast<double>(push_bytes) / cm.push_bytes_per_s + e.start_s;
    if (rent->spent >= cost) {
      rent->spent = 0;
      ++rent->bought;
      v.by_rent = true;
      return v;
    }
    rent->spent += e.sim_s;
    ++rent->kept;
  }
  v.keep = true;
  return v;
}

// ---- (4) 0111 (c) by the measured rates -------------------------------------------------------------------------------------------------------

// (c) runs for a pair only when the host's copy was measured faster than the card's staged copy. A probe that failed (rate 0) keeps (c) off: the card
// copy is 0082's, which was what MULTI2 did.
inline bool c_allowed(double host_bytes_per_s, double card_bytes_per_s) { return host_bytes_per_s > 0 && card_bytes_per_s > 0 && host_bytes_per_s > card_bytes_per_s; }

inline constexpr const char kSummaryPrefix[] = "host_gpu_multipolicy: ";

}  // namespace vgpu::hostgpu::r34mp
