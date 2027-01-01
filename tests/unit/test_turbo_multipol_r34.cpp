// Round 34 part E (patch 0131, docs/multipol-r34.md): the rules of vgpu/host_gpu_r34_multipol.hpp: VGPU_HOST_GPU_MULTIPOLICY's switches (read through
// r28_env; it turns on 0082's copy path), which kernels the peer-link address check admits (hand-built SASS: addresses from parameters, thread ids and
// arithmetic pass; any address from a value read from memory, a non-parameter constant bank, a shared or local value, a uniform register loaded so, an
// absolute call or an unknown instruction refuses), the endpoint's cost test (push once, measured history, rent or buy), and 0111 (c)'s rate gate.
// No driver, no card (the runtime side is step 19 of nvidia/tests/e2e/run_host_gpu_multi_stub.sh, with the stand-in).
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r34_multipol.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;
using vgpu::sass::Instr;
using vgpu::sass::Kind;
using vgpu::sass::Op;
using vgpu::sass::Operand;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
r34mp::Switches with(std::map<std::string, std::string> e) {
  g_env = std::move(e);
  return r34mp::switches(env);
}

Operand R(unsigned n, uint8_t w = 1) {
  Operand o;
  o.kind = Kind::Reg;
  o.reg = n;
  o.width = w;
  return o;
}
Operand UR(unsigned n, uint8_t w = 1) {
  Operand o = R(n, w);
  o.kind = Kind::UReg;
  return o;
}
Operand Imm(int64_t v) {
  Operand o;
  o.kind = Kind::Imm;
  o.imm = v;
  return o;
}
Operand CB(unsigned bank, int64_t off) {
  Operand o;
  o.kind = Kind::CBank;
  o.reg = bank;
  o.imm = off;
  return o;
}
Operand Mem(unsigned base, const std::string& text) {
  Operand o;
  o.kind = Kind::Mem;
  o.reg = base;
  o.text = text;
  return o;
}
Operand SR(const char* name) {
  Operand o;
  o.kind = Kind::SReg;
  o.text = name;
  return o;
}
Operand Label(int64_t at) {
  Operand o;
  o.kind = Kind::Label;
  o.imm = at;
  return o;
}
std::vector<Instr> g_code;
void I(Op op, std::vector<Operand> dst, std::vector<Operand> src, std::vector<std::string> mods = {}, uint32_t f4 = 0) {
  Instr i;
  i.op = op;
  i.pc = 16 * g_code.size();
  i.sm = 86;
  i.dst = std::move(dst);
  i.src = std::move(src);
  i.mods = std::move(mods);
  i.f[4] = f4;
  g_code.push_back(i);
}
r34mp::PeerVerdict check(int sm = 86) {
  std::vector<const Instr*> v;
  for (const Instr& i : g_code) v.push_back(&i);
  return r34mp::peer_address_check(v, sm);
}
// The body of a kernel like all_reduce's add_collective: a[i] += b[i], the addresses from the parameters and the thread's index.
void axpy_body() {
  g_code.clear();
  I(Op::S2R, {R(0)}, {SR("SR_TID.X")});
  I(Op::S2R, {R(3)}, {SR("SR_CTAID.X")});
  I(Op::IMAD, {R(0)}, {R(3), CB(0, 0x0), R(0)});
  I(Op::ULDC, {UR(4, 2)}, {CB(0, 0x118)});
  I(Op::IMAD, {R(2, 2)}, {R(0), Imm(1), CB(0, 0x160)}, {"WIDE"});
  I(Op::IMAD, {R(4, 2)}, {R(0), Imm(1), CB(0, 0x168)}, {"WIDE"});
  I(Op::LDG, {R(6)}, {Mem(2, "desc[UR4][R2.64]")}, {"E"});
  I(Op::LDG, {R(7)}, {Mem(4, "desc[UR4][R4.64]")}, {"E"});
  I(Op::IADD3, {R(7)}, {R(6), R(7), Imm(1)});
  I(Op::STG, {}, {Mem(2, "desc[UR4][R2.64]"), R(7)}, {"E"});
  // (no EXIT: the tests append to it, and what follows an unpredicated EXIT is never reached)
}
}  // namespace

VTEST(the_switch_is_read_through_r28_env_and_turns_on_the_copy_path) {
  VCHECK(with({}).on);   // (a default since round 34's measurements, read through r28_env)
  VCHECK(!with({{"VGPU_HOST_GPU_DEFAULTS", "0"}}).on);
  const r34mp::Switches s = with({{"VGPU_HOST_GPU_MULTIPOLICY", "1"}});
  VCHECK(s.on && s.peer && s.price && s.rent && s.gate_c);
  VCHECK(!with({{"VGPU_HOST_GPU_MULTIPOLICY", "0"}}).on);
  VCHECK(!with({{"VGPU_HOST_GPU_MULTIPOLICY", "1"}, {"VGPU_HOST_GPU_MULTIPOLICY_PEER", "0"}}).peer);
  VCHECK(!with({{"VGPU_HOST_GPU_MULTIPOLICY", "1"}, {"VGPU_HOST_GPU_MULTIPOLICY_PRICE", "0"}}).price);
  VCHECK(!with({{"VGPU_HOST_GPU_MULTIPOLICY", "1"}, {"VGPU_HOST_GPU_MULTIPOLICY_RENT", "0"}}).rent);
  VCHECK(!with({{"VGPU_HOST_GPU_MULTIPOLICY", "1"}, {"VGPU_HOST_GPU_MULTIPOLICY_GATE_C", "0"}}).gate_c);
  // 0082's copy path comes with it (and only with it, MULTI2 or MULTI3)
  g_env = {{"VGPU_HOST_GPU_MULTIPOLICY", "1"}};
  VCHECK(r28multi2_switches(env).on);
  VCHECK(!r28multi2_switches(env).peer_trust);
  g_env = {};
  VCHECK(r28multi2_switches(env).on);   // (the default)
  g_env = {{"VGPU_HOST_GPU_DEFAULTS", "0"}};
  VCHECK(!r28multi2_switches(env).on);
  g_env = {{"VGPU_HOST_GPU_MULTIPOLICY", "0"}};
  VCHECK(!r28multi2_switches(env).on);
  g_env = {{"VGPU_HOST_GPU_MULTIPOLICY", "1"}, {"VGPU_HOST_GPU_DEFAULTS", "0"}};
  VCHECK(r28multi2_switches(env).on);   // (set: the value is the value)
}

VTEST(only_the_peer_link_blocker_is_checked) {
  const r34mp::Switches on = with({{"VGPU_HOST_GPU_MULTIPOLICY", "1"}});
  VCHECK(r34mp::peer_link_checked(on, "peer access links this device's memory with another device's, which the card copy would lack"));
  VCHECK(!r34mp::peer_link_checked(on, "VMM mappings"));
  VCHECK(!r34mp::peer_link_checked(on, nullptr));
  VCHECK(!r34mp::peer_link_checked(with({{"VGPU_HOST_GPU_MULTIPOLICY", "0"}}), "peer access links"));
  VCHECK(!r34mp::peer_link_checked(with({{"VGPU_HOST_GPU_MULTIPOLICY", "1"}, {"VGPU_HOST_GPU_MULTIPOLICY_PEER", "0"}}), "peer access links"));
}

VTEST(addresses_from_parameters_and_thread_ids_pass) {
  axpy_body();
  const r34mp::PeerVerdict v = check();
  VCHECK(v.safe && v.why == r34mp::PeerWhy::Safe);
  // a grid-stride loop, a branch back, a relative call inside the section: still the same addresses
  I(Op::IADD3, {R(0)}, {R(0), CB(0, 0xc), Imm(1)});
  I(Op::BRA, {}, {Label(0)});
  I(Op::CALL, {}, {Label(0)}, {"REL", "NOINC"});
  VCHECK(check().safe);
  // a value read from memory used as data only (stored, compared, added): safe
  I(Op::ISETP, {}, {R(7), R(6)});
  I(Op::STG, {}, {Mem(4, "[R4.64]"), R(6)});
  VCHECK(check().safe);
  // shared memory addressed by a loaded value: the window is not reached
  I(Op::STS, {}, {Mem(7, "[R7]"), R(6)});
  VCHECK(check().safe);
  // bank 0 by a register (a parameter array) is the parameters
  I(Op::LDC, {R(8, 2)}, {Mem(0, "c[0x0][R0+0x160]")}, {"64"}, 0);
  I(Op::LDG, {R(12)}, {Mem(8, "[R8.64]")});   // (into another register: with the call the flow is not followed, and R9 is half of the address)
  VCHECK(check().safe);
}

VTEST(an_address_read_from_memory_refuses) {
  axpy_body();
  I(Op::LDG, {R(10, 2)}, {Mem(2, "[R2.64]")}, {"E", "64"});   // a pointer in memory ...
  I(Op::LDG, {R(12)}, {Mem(10, "[R10.64]")});                  // ... followed
  r34mp::PeerVerdict v = check();
  VCHECK(!v.safe && v.why == r34mp::PeerWhy::LoadedAddress && v.pc == 16 * 11);
  // through arithmetic (a gather: base + loaded index)
  axpy_body();
  I(Op::IMAD, {R(14, 2)}, {R(6), Imm(1), R(4, 2)}, {"WIDE"});
  I(Op::STG, {}, {Mem(14, "[R14.64]"), R(7)});
  VCHECK(check().why == r34mp::PeerWhy::LoadedAddress);
  // the high half of a 64-bit base
  axpy_body();
  I(Op::MOV, {R(21)}, {R(6)});
  I(Op::LDG, {R(22)}, {Mem(20, "[R20.64]")});
  VCHECK(!check().safe);
  // an atomic's and a generic access's address
  axpy_body();
  I(Op::LDG, {R(10, 2)}, {Mem(2, "[R2.64]")});
  I(Op::RED, {}, {Mem(10, "[R10.64]"), R(6)});
  VCHECK(!check().safe);
  axpy_body();
  I(Op::LDS, {R(10, 2)}, {Mem(0, "[R0]")});   // (a pointer kept in shared memory)
  I(Op::ST, {}, {Mem(10, "[R10.64]"), R(6)});
  VCHECK(!check().safe);
  // a loaded value that reaches an address round a loop's back edge
  axpy_body();
  I(Op::LDL, {R(2)}, {Mem(1, "[R1]")});
  I(Op::BRA, {}, {Label(16 * 6)});               // back to the first LDG, past the IMAD that sets R2
  VCHECK(!check().safe);
  // a predicated write does not clear what the register may hold
  axpy_body();
  g_code.insert(g_code.begin() + 6, g_code[4]);  // (a copy of IMAD.WIDE R2 at index 6, before the first LDG)
  g_code[5] = g_code[6];
  g_code[5].op = Op::LDG;                        // R2 loaded at 5 ...
  g_code[5].src = {Mem(10, "[R10.64]")};
  g_code[6].guard = 0;                           // ... and set again only under @P0 at 6
  for (size_t k = 0; k < g_code.size(); ++k) g_code[k].pc = 16 * k;
  VCHECK(!check().safe);
  g_code[6].guard = vgpu::sass::kPT;             // unpredicated: R2 is the parameter's again
  VCHECK(check().safe);
  // a self-loop at the end and code no path reaches change nothing
  axpy_body();
  I(Op::EXIT, {}, {});
  I(Op::LDG, {R(2, 2)}, {Mem(2, "[R2.64]")}, {"64"});   // (after the EXIT: never reached ...)
  I(Op::BRA, {}, {Label(16 * 12)});                    // (... and the self-loop that ends the section)
  VCHECK(check().safe);
}

// all_reduce's add_collective as nvcc 13.0 builds it for sm_86 (cuobjdump of Pantheon's build on the A10G rig): R0 and R5 hold loaded values at the end
// of the loop and are set again from the index before any address uses them. The first version of the check (flow-insensitive) refused it.
VTEST(add_collective_from_pantheon_passes) {
  g_code.clear();
  I(Op::IMAD, {R(1)}, {R(255), R(255), CB(0, 0x28)}, {"MOV", "U32"});                       // 0x000
  I(Op::S2R, {R(0)}, {SR("SR_CTAID.X")});
  I(Op::S2R, {R(3)}, {SR("SR_TID.X")});
  I(Op::IMAD, {R(0)}, {R(0), CB(0, 0x0), R(3)});
  I(Op::ISETP, {}, {R(0), CB(0, 0x170)});
  I(Op::ISETP, {}, {R(255), CB(0, 0x174)});
  g_code.push_back(Instr());
  g_code.back().op = Op::EXIT;
  g_code.back().guard = 0;                                                                    // 0x060 @P0 EXIT
  I(Op::IMAD, {R(6)}, {R(255), R(255), R(0)}, {"MOV", "U32"});                                 // 0x070
  I(Op::ULDC, {UR(4, 2)}, {CB(0, 0x118)}, {"64"});
  I(Op::IMAD, {R(9)}, {R(255), R(255), R(255)}, {"MOV", "U32"});
  I(Op::IMAD, {R(8)}, {R(255), R(255), CB(0, 0x0)}, {"MOV", "U32"});
  I(Op::IMAD, {R(4)}, {R(6), Imm(4), R(255)}, {"SHL", "U32"});                                 // 0x0b0 loop
  I(Op::SHF, {R(0)}, {R(6), Imm(2), R(9)}, {"L", "U64", "HI"});
  I(Op::IADD3, {R(2)}, {R(4), CB(0, 0x160), R(255)});
  I(Op::IADD3, {R(4)}, {R(4), CB(0, 0x168), R(255)});
  I(Op::IADD3, {R(3)}, {R(0), CB(0, 0x164), R(255)}, {"X"});
  I(Op::IADD3, {R(5)}, {R(0), CB(0, 0x16c), R(255)}, {"X"});
  I(Op::LDG, {R(0)}, {Mem(2, "[R2.64]")}, {"E"});                                              // 0x110
  I(Op::LDG, {R(5)}, {Mem(4, "[R4.64]")}, {"E"});
  I(Op::IMAD, {R(11)}, {R(8), CB(0, 0xc), R(255)});
  I(Op::IADD3, {R(6)}, {R(11), R(6), R(255)});
  I(Op::IMAD, {R(9)}, {R(255), R(255), R(9)}, {"X"});
  I(Op::ISETP, {}, {R(6), CB(0, 0x170)});
  I(Op::ISETP, {}, {R(9), CB(0, 0x174)});
  I(Op::IMAD, {R(7)}, {R(0), Imm(1), R(5)}, {"IADD"});
  I(Op::STG, {}, {Mem(2, "[R2.64]"), R(7)}, {"E"});
  g_code.push_back(Instr());
  g_code.back().op = Op::BRA;
  g_code.back().guard = 0;
  g_code.back().guard_not = true;
  g_code.back().src = {Label(0xb0)};                                                           // 0x1a0 @!P0 BRA 0xb0
  I(Op::EXIT, {}, {});
  I(Op::BRA, {}, {Label(0x1c0)});
  for (size_t k = 0; k < g_code.size(); ++k) g_code[k].pc = 16 * k;
  VCHECK(g_code[0x11].pc == 0x110 && g_code[0x1a].pc == 0x1a0);
  const r34mp::PeerVerdict v = check();
  VCHECK(v.safe);
  // the same code with the loop's index read from memory each turn (R6 loaded): refused at the first LDG
  Instr ld = g_code[0x14];
  ld.op = Op::LDG;
  ld.dst = {R(6)};
  ld.src = {Mem(2, "[R2.64]")};
  g_code[0x14] = ld;
  const r34mp::PeerVerdict w = check();
  VCHECK(!w.safe && w.why == r34mp::PeerWhy::LoadedAddress && w.pc == 0x110);
}

VTEST(constants_other_than_the_parameters_refuse) {
  axpy_body();   // __constant__ void* p; ... *p
  I(Op::MOV, {R(16)}, {CB(3, 0x0)});
  I(Op::MOV, {R(17)}, {CB(3, 0x4)});
  I(Op::LDG, {R(18)}, {Mem(16, "[R16.64]")});
  VCHECK(!check().safe);
  axpy_body();
  I(Op::LDC, {R(16, 2)}, {Mem(0, "c[0x3][R0]")}, {"64"}, 3);
  I(Op::LDG, {R(18)}, {Mem(16, "[R16.64]")});
  VCHECK(!check().safe);
  axpy_body();   // a uniform register from bank 3 in the address
  I(Op::ULDC, {UR(6, 2)}, {CB(3, 0x10)}, {"64"});
  I(Op::LDG, {R(18)}, {Mem(2, "[R2.64+UR6]")});
  VCHECK(!check().safe);
  axpy_body();   // ... or moved there from a loaded register
  I(Op::R2UR, {UR(8)}, {R(6)});
  I(Op::LDG, {R(18)}, {Mem(2, "[R2.64+UR8]")});
  VCHECK(!check().safe);
  // URZ in the address is no register; on sm_100 URZ is 255
  axpy_body();
  I(Op::LDG, {R(18)}, {Mem(2, "[R2.64+URZ]")});
  VCHECK(check().safe);
}

VTEST(calls_out_and_unknown_code_refuse) {
  axpy_body();
  I(Op::CALL, {}, {Label(0x400)}, {"ABS", "NOINC"});
  VCHECK(check().why == r34mp::PeerWhy::Call);
  axpy_body();
  I(Op::CALL, {}, {R(2)}, {"REL"});   // (through a register)
  VCHECK(check().why == r34mp::PeerWhy::Call);
  axpy_body();
  I(Op::Unknown, {}, {});
  VCHECK(check().why == r34mp::PeerWhy::Unknown);
  g_code.clear();
  VCHECK(check().why == r34mp::PeerWhy::NoCode && !check().safe);
}

VTEST(text_registers) {
  std::vector<unsigned> r;
  r34mp::text_regs("desc[UR4][R2.64+UR6+0x10]", 63, r);
  VCHECK((r == std::vector<unsigned>{256 + 4, 256 + 5, 2, 3, 256 + 6, 256 + 7}));
  r.clear();
  r34mp::text_regs("[R254]", 63, r);   // (R254 is the last; RZ is 255)
  VCHECK((r == std::vector<unsigned>{254}));
  r.clear();
  r34mp::text_regs("[URZ+0x8] SR_TID.X PR", 63, r);
  VCHECK(r.empty());
  r.clear();
  r34mp::text_regs("[UR63]", 255, r);   // (sm_100: UR63 is a register)
  VCHECK((r == std::vector<unsigned>{256 + 63, 256 + 64}));
}

VTEST(an_endpoint_pays_the_push_once_with_its_measured_time) {
  const Costs c;
  // all_reduce's add_collective on the A10G, as round 33 logged it: 256 blocks of 256 threads, a short loop body, 128 MiB tracked, 64 MiB to push, the
  // simulator measured at ~20 ms a launch
  const uint64_t blocks = 256, instrs = 30, tracked = 128ull << 20, push = 64ull << 20;
  VCHECK(!policy_pays(blocks, 256, instrs, tracked, true, c));   // the old test: kept
  r34mp::Rent rent;
  // not an endpoint: as before
  r34mp::PolicyVerdict v = r34mp::policy(false, true, blocks, 256, instrs, tracked, push, 0.020, 4e9, true, c, &rent);
  VCHECK(v.keep && !v.by_price && !v.by_rent);
  // an endpoint with no history: the static bound alone does not pay 64 MiB, the rent starts
  v = r34mp::policy(true, true, blocks, 256, instrs, tracked, push, -1.0, 4e9, true, c, &rent);
  VCHECK(v.keep);
  // with its measured 20 ms: 64 MiB at 4 GB/s is 16.8 ms, x2 margin: kept by the price, rented; the next one buys
  r34mp::Rent r2;
  v = r34mp::policy(true, true, blocks, 256, instrs, tracked, push, 0.020, 4e9, true, c, &r2);
  VCHECK(v.keep && r2.kept == 1);
  v = r34mp::policy(true, true, blocks, 256, instrs, tracked, push, 0.020, 4e9, true, c, &r2);
  VCHECK(!v.keep && v.by_rent && r2.bought == 1);   // (one kept launch spent 20 ms >= 16.8 ms: bought)
  // the same push at the default 12 GB/s (no measured rate): 5.6 ms, x2 < 20 ms: sent by the price at once
  r34mp::Rent r5;
  v = r34mp::policy(true, true, blocks, 256, instrs, tracked, push, 0.020, 0, true, c, &r5);
  VCHECK(!v.keep && v.by_price && r5.kept == 0);
  // nothing to push (the copies kept it on the card): sent by the price
  v = r34mp::policy(true, true, blocks, 256, instrs, tracked, 0, 0.020, 4e9, true, c, &r2);
  VCHECK(!v.keep && v.by_price);
  // rent off: kept for good
  r34mp::Rent r3;
  for (int k = 0; k < 10; ++k) VCHECK(r34mp::policy(true, false, blocks, 256, instrs, tracked, push, 0.020, 4e9, true, c, &r3).keep);
  // under the floor: never rented
  r34mp::Rent r4;
  for (int k = 0; k < 10; ++k) VCHECK(r34mp::policy(true, true, 1, 32, 10, 0, push, -1.0, 4e9, true, c, &r4).keep);
  VCHECK(r4.kept == 0);
}

VTEST(the_rent_buys_once_it_has_spent_the_push) {
  const Costs c;
  r34mp::Rent rent;
  const uint64_t push = 64ull << 20;   // 16.8 ms at 4 GB/s
  // 10 ms launches (measured), kept by the price (2 x 16.8 > 10)
  VCHECK(r34mp::policy(true, true, 256, 256, 30, 128ull << 20, push, 0.010, 4e9, true, c, &rent).keep);   // spent 10
  VCHECK(r34mp::policy(true, true, 256, 256, 30, 128ull << 20, push, 0.010, 4e9, true, c, &rent).keep);   // spent 20
  const r34mp::PolicyVerdict v = r34mp::policy(true, true, 256, 256, 30, 128ull << 20, push, 0.010, 4e9, true, c, &rent);
  VCHECK(!v.keep && v.by_rent && rent.bought == 1 && rent.spent == 0);
  // the driver start is part of the cost while it is not paid
  r34mp::Rent cold;
  for (int k = 0; k < 3; ++k) VCHECK(r34mp::policy(true, true, 256, 256, 30, 128ull << 20, push, 0.010, 4e9, false, c, &cold).keep);
}

VTEST(c_runs_only_where_the_host_copy_is_faster) {
  VCHECK(!r34mp::c_allowed(10.05e9, 12.07e9));   // round 33's A10G pair
  VCHECK(r34mp::c_allowed(15.2e9, 12.06e9));     // round 28's L4 pair
  VCHECK(!r34mp::c_allowed(0, 12e9));
  VCHECK(!r34mp::c_allowed(12e9, 0));            // (a failed probe: 0082's copy)
}

VTEST_MAIN
