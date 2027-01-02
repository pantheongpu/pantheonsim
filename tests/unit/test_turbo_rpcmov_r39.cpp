// Round 39 part f (patch 0256): which kernels VGPU_HOST_GPU_RPCMOV admits (vgpu/host_gpu_r39_rpcmov.hpp). The code is written out by hand in the form the compiler uses for
// Triton's max pool (no compiled kernel is kept here); the other words are those of the decoder's sm_120 tests (nvidia/tests/data/sass/sm_120a.txt).
#include <utility>
#include <vector>

#include "vgpu/host_gpu.hpp"
#include "vgpu/host_gpu_r28_bigcard.hpp"
#include "vgpu/host_gpu_r39_rpcmov.hpp"
#include "vtest.hpp"

using namespace vgpu;
using namespace vgpu::hostgpu;
using r39rpc::Insn;
using r39rpc::spare_register;

namespace {
const Insn kOther{}, kWrite{Insn::Write}, kRead{Insn::Read}, kBranch{Insn::Branch}, kRefused{Insn::Refused};
Insn high(Insn i) { return i.high = true, i; }
Insn guarded(Insn i) { return i.always = false, i; }
Insn entry(Insn i) { return i.entry = true, i; }

struct W {
  uint64_t hi, lo;
  const char* text;
};
const W kPark = {0x000fcc0000000000ull, 0x0000000300007352ull, "RPCMOV.32 Rpc.LO, R3"}, kBack = {0x000fe20000000000ull, 0x0000000000037353ull, "RPCMOV.32 R3, Rpc.LO"},
        kParkHi = {0x008fcc0000000000ull, 0x0000000380007352ull, "RPCMOV.32 Rpc.HI, R3"}, kBackHi = {0x000fca0000000000ull, 0x0000000080037353ull, "RPCMOV.32 R3, Rpc.HI"},
        kMax1 = {0x010fca0007820000ull, 0x000000080c037209ull, "FMNMX.NAN R3, R12, R8, !PT"}, kMax2 = {0x020fe20007820000ull, 0x00000004030c7209ull, "FMNMX.NAN R12, R3, R4, !PT"},
        kMov = {0x000fc60000000f00ull, 0x0000000a00087202ull, "MOV R8, R10"}, kExit = {0x000fea0003800000ull, 0x000000000000794dull, "EXIT"},
        kCallAbs = {0x003fea0003c00000ull, 0x0000000002007343ull, "CALL.ABS.NOINC R2"}, kTrap = {0x000fd80000300000ull, 0x000000040000795cull, "BPT.TRAP 0x1"};

bool admits(const std::vector<W>& words, uint64_t base = 0) {
  std::vector<sass::Instr> v;
  for (const W& x : words) {
    sass::Word w;
    w.hi = x.hi, w.lo = x.lo;
    v.push_back(sass::decode(w, base + 16 * v.size(), 120));
    if (x.text) VCHECK_EQ(sass::to_text(v.back()), std::string(x.text));
  }
  return spare_register(r39rpc::classify(v.size(), [&](size_t i) -> const sass::Instr& { return v[i]; }));
}
// One instruction the rule must refuse, in a kernel it admits without it.
bool admits_with(const W& w, uint64_t pc) { return admits({kPark, kMax1, kMax2, kBack, w, kExit}, pc - 64); }
}  // namespace

VTEST(rpcmov_off_unless_one) {
  for (const char* v : {static_cast<const char*>(nullptr), "", "0", "11", "on"}) VCHECK(!r39rpc::on_value(v));
  VCHECK(r39rpc::on_value("1"));
}

VTEST(rpcmov_stays_never_in_the_lists) {   // (the switch is asked after them: the engine's class and BIGCARD's are as they were)
  VCHECK(turbo_class("RPCMOV", {"32"}) == InsnClass::Never);
  VCHECK(r28bigcard_class(InsnClass::Never, "RPCMOV", {"32"}, true, true) == InsnClass::Never);
}

VTEST(rpcmov_own_image_only) {
  const r39rpc::Image good{true, false, false, false, false, 120, 120, 120};
  VCHECK(r39rpc::own_image(good));
  const auto bad = [&](auto change) {
    r39rpc::Image m = good;
    change(m);
    return !r39rpc::own_image(m);
  };
  VCHECK(bad([](auto& m) { m.same_as_sim = false; }));
  VCHECK(bad([](auto& m) { m.ptx = true; }));
  VCHECK(bad([](auto& m) { m.own_bytes = true; }));
  VCHECK(bad([](auto& m) { m.patched = true; }));
  VCHECK(bad([](auto& m) { m.cut = true; }));
  VCHECK(bad([](auto& m) { m.card_sm = 100; }));
  VCHECK(bad([](auto& m) { m.sim_sm = 100; }));
  VCHECK(bad([](auto& m) { m.image_sm = 100; }));
  VCHECK(!r39rpc::own_image(r39rpc::Image{true, false, false, false, false, 0, 0, 0}));
}

VTEST(rpcmov_parked_and_taken_back) {
  VCHECK(spare_register({kOther, kWrite, kOther, kOther, kRead, kWrite, kOther, kRead, kBranch}));
  VCHECK(spare_register({kWrite, high(kWrite), kRead, high(kRead)}));
  VCHECK(spare_register({kWrite, kRead, kRead}));
  VCHECK(spare_register({kWrite, guarded(kWrite), guarded(kRead)}));
  VCHECK(spare_register({entry(kWrite), kRead}));
}

VTEST(rpcmov_read_of_an_unknown_value) {
  VCHECK(!spare_register({kRead}));
  VCHECK(!spare_register({kWrite, high(kRead)}));           // (the other half)
  VCHECK(!spare_register({guarded(kWrite), kRead}));        // (written by some threads only)
  VCHECK(!spare_register({kWrite, kBranch, kRead}));        // (not the same run of code)
  VCHECK(!spare_register({kWrite, entry(kOther), kRead}));  // (another path arrives between)
  VCHECK(!spare_register({kWrite, entry(kRead)}));
  VCHECK(!spare_register({kWrite, kRead, kBranch, kRead})); // (one bad read, the whole kernel)
}

VTEST(rpcmov_refused_instruction_anywhere) {
  VCHECK(!spare_register({kWrite, kRead, kRefused}));
  VCHECK(!spare_register({kRefused, kWrite, kRead}));
}

VTEST(rpcmov_decoded_max_pool) {
  VCHECK(admits({kMov, kPark, kMax1, kMax2, kBack, kExit}));
  VCHECK(admits({kPark, kParkHi, kMov, kBackHi, kBack, kExit}));
  VCHECK(!admits({kMov, kBack, kExit}));
  VCHECK(!admits({kPark, kMax1, kBackHi, kExit}));
  VCHECK(!admits({kPark, kExit, kBack}));
  W some = kPark;
  some.lo &= ~uint64_t{0x7000}, some.text = nullptr;   // (the same under @P0)
  VCHECK(!admits({some, kMax1, kMax2, kBack, kExit}));
}

VTEST(rpcmov_decoded_transfers_refused) {
  VCHECK(admits_with(kMov, 0x1000));
  VCHECK(!admits_with(kCallAbs, 0x720));
  VCHECK(!admits_with(kTrap, 0x2b0));
  VCHECK(!admits_with({0x000fea0003c00000ull, 0x0000000000147944ull, "CALL.REL.NOINC 0x790"}, 0x730));
  VCHECK(!admits_with({0x000fdc0003c3ffffull, 0xffffffec10a07950ull, "RET.REL.NODEC R16 0x2220"}, 0x3390));
  VCHECK(!admits_with({0x000fce0000000000ull, 0x000000001014794eull, "LEPC R20, 0x29f0"}, 0x29d0));
  VCHECK(!admits_with({0x000fea000383ffffull, 0xffffffec04547949ull, "BRX R4 -0x12b0"}, 0x610));
  VCHECK(!admits_with({0x000fea000b83ffffull, 0xfffffd28040c7958ull, "BRXU UR4 -0x2d7d0"}, 0x620));
  VCHECK(admits_with({0x000fc0000383ffffull, 0xfffffffc00fc7947ull, "BRA 0x1000"}, 0x1000));   // (to itself, as the compiler ends a kernel)
  VCHECK(!admits_with({0x000fc0000383ffffull, 0xfffffc0000fc7947ull, "BRA -0x3ec00"}, 0x1000));   // (out of the section)
}

VTEST(rpcmov_closed_list) {
  for (const char* n : {"CALL", "RET", "BRX", "BRXU", "JMP", "JMX", "LEPC", "BPT", "BMOV", "KILL", "RTT", "PRET", "UGETNEXTWORKID", "TEX", "RPCMOV", "", "NOT_AN_OPCODE"}) VCHECK(!r39rpc::plain_insn(n));
  for (const char* n : {"FMNMX", "MOV", "LDG", "STG", "HFMA2", "BAR"}) VCHECK(r39rpc::plain_insn(n));
}

VTEST_MAIN
