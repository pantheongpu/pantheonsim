// Round 39 part f (patch 0256, docs/frameworks-r39.md): VGPU_HOST_GPU_RPCMOV=1 (off when not set): a kernel that uses the return-address register as a spare one goes to the card.
//
// RPCMOV.32 moves half of Rpc, the register a return jumps to on sm_90 and later. unmeasured_private_mnemonic (vgpu/host_gpu.hpp) makes it class Never: no card run had shown
// it safe, and as an address it is not safe everywhere. It holds a place in the code: in a kernel that was moved, trimmed, patched or compiled again for the card, a value the
// program made from one image would return into another. Nor is a return through it scanned: it could run code nobody classed.
//
// The compiler also writes it where nothing is called. Short of registers it parks a value there and takes it back two instructions later:
//     RPCMOV.32 Rpc.LO, R3 ; FMNMX.NAN R3, R12, R8 ; FMNMX.NAN R12, R3, R4 ; RPCMOV.32 R3, Rpc.LO
// Triton's batch norm + max pool under torch.compile (resnet18) is such a kernel, and a launch of it a step stayed in the simulator.
//
// Rule. The RPCMOVs of a code section are all admitted (class Extra) or none, for the kernel and not for a launch:
//   1. the card runs the simulator's own image: not PTX, not another build, not patched, not a cut; card, simulated card and image of one architecture;
//   2. every other instruction of the section is on a closed list (plain_insn) of those that neither touch Rpc nor go anywhere but to a label. CALL, RET, LEPC, BRX, BRXU, JMP,
//      BPT, BMOV and whatever the list does not name, an opcode of a later decoder included, leave the kernel Never. So Rpc is no address, and where the code lies cannot matter;
//   3. each read of a half has an unconditional write of that half before it in the same straight run of code: no branch, and no instruction a branch names, between them.
//      Without one the simulator reads 0, and the card what the register held.
// The public engine's list is unchanged, and so is the class with the switch off.
//
// No driver, no device (tests/unit/test_turbo_rpcmov_r39.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_set>
#include <vector>

#include "vgpu/host_gpu.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/sass/sass.hpp"

namespace vgpu::hostgpu::r39rpc {

inline bool on_value(const char* v) { return v && v[0] == '1' && !v[1]; }
inline bool on() {
  static const bool v = on_value(r28_env("VGPU_HOST_GPU_RPCMOV"));
  return v;
}

// Condition 1.
struct Image {
  bool same_as_sim = false, ptx = false, own_bytes = false, patched = false, cut = false;
  int image_sm = 0, card_sm = 0, sim_sm = 0;
};
inline bool own_image(const Image& m) {
  return m.same_as_sim && !m.ptx && !m.own_bytes && !m.patched && !m.cut && m.card_sm > 0 && m.card_sm == m.sim_sm && m.card_sm == m.image_sm;
}

struct Insn {
  enum Kind { Other, Write, Read, Branch, Refused } kind = Other;   // Refused: condition 2 does not hold for it
  bool high = false;     // Write, Read: Rpc.HI
  bool always = true;    // no guard predicate
  bool entry = false;    // a branch or another label names it
};

// Condition 2's list: arithmetic, moves, memory, barriers of the block.
inline bool plain_insn(const std::string& mnemonic) {
  static const std::unordered_set<std::string> k = {
      "IMAD",  "IADD",  "IADD3", "VIADD",  "VIMNMX", "VIMNMX3", "VIADDMNMX", "LOP3",   "SHF",    "ISETP", "LEA",    "PRMT",  "SEL",    "MOV",   "IMNMX", "IABS",  "POPC",  "FLO",    "BREV",
      "BMSK",  "SGXT",  "PLOP3", "P2R",    "R2P",    "FADD",    "FMUL",      "FFMA",   "FMNMX",  "FMNMX3", "FADD2", "FMUL2", "FFMA2",  "FSETP", "FSET",  "FSEL",  "FCHK",  "MUFU",   "DADD",
      "DMUL",  "DFMA",  "DSETP", "HADD2",  "HMUL2",  "HFMA2",   "HSETP2",    "HMNMX2", "VHMNMX", "I2F",   "I2FP",   "F2I",   "F2IP",   "F2F",   "F2FP",  "FRND",  "I2I",   "I2IP",   "S2R",
      "CS2R",  "S2UR",  "CS2UR", "R2UR",   "LDG",    "STG",     "LDS",       "STS",    "LDL",    "STL",   "LD",     "ST",    "LDC",    "LDCU",  "ULDC",  "LDSM",  "MOVM",  "MEMBAR", "NOP",
      "UMOV",  "UIADD3", "UIMAD", "ULOP3", "USHF",   "UISETP",  "USEL",      "ULEA",   "UPRMT",  "UPOPC", "UFLO",   "UPLOP3", "BAR"};
  return k.count(mnemonic) != 0;
}

// Conditions 2 and 3, on a section read by classify.
inline bool spare_register(const std::vector<Insn>& code) {
  bool have[2] = {false, false};
  for (const Insn& i : code) {
    if (i.kind == Insn::Refused) return false;
    if (i.entry || i.kind == Insn::Branch) have[0] = have[1] = false;
    if (i.kind == Insn::Read && !have[i.high]) return false;
    if (i.kind == Insn::Write) have[i.high] = have[i.high] || i.always;   // (a guarded write over a whole one leaves a known value either way)
  }
  return true;
}

// The decoded section: `at(i)` is its i-th instruction, as sass::Code::instr.
template <class At>
inline std::vector<Insn> classify(size_t count, At at) {
  std::vector<Insn> code(count);
  std::map<uint64_t, size_t> index;
  for (size_t i = 0; i < count; ++i) index[at(i).pc] = i;
  for (size_t i = 0; i < count; ++i) {
    const sass::Instr& ins = at(i);
    Insn& c = code[i];
    const std::string& n = ins.mnemonic;
    c.always = ins.guard == sass::kPT && !ins.guard_not;
    bool label = false, lost = false;
    for (const auto& o : ins.src)
      if (o.kind == sass::Kind::Label) {
        label = true;
        const auto it = index.find(static_cast<uint64_t>(o.imm));
        if (it == index.end()) lost = true;
        else code[it->second].entry = true;
      }
    if (lost || ins.op == sass::Op::Unknown || mods_undecoded(ins.mods)) c.kind = Insn::Refused;   // (out of the section, or not decoded whole)
    else if (ins.op == sass::Op::RPCMOV) {
      if (n != "RPCMOV" || ins.mods != std::vector<std::string>{"32"}) c.kind = Insn::Refused;
      else c.kind = ins.f[0] ? Insn::Read : Insn::Write;
      c.high = ins.f[1] != 0;
    } else if (n == "BRA" || n == "BSSY" || n == "BSYNC" || n == "BREAK" || n == "EXIT") c.kind = Insn::Branch;
    else if (label || !plain_insn(n)) c.kind = Insn::Refused;
  }
  return code;
}

}  // namespace vgpu::hostgpu::r39rpc
