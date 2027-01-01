// Enterprise turbo's block-order rule (include/vgpu/sass/block_order.hpp): which instructions let a kernel see the order its blocks ran in, so
// that turbo runs such a kernel's blocks in order and every turbo run gives the same output. Held here to the instruction words nvcc really writes
// (taken from the decoder's corpora, nvidia/tests/data/sass/sm_*.txt, with nvdisasm's text): a decoder change that moved the fields the rule reads
// (the operation, the type, the compare-and-swap mark, the two results) would fail the text or the verdict. That whole programs come out the same
// on every run and thread count is scripts/determinism.sh in the enterprise repository (it needs nvcc).
#include <cstdint>
#include <cstdlib>
#include <string>

#include "vgpu/sass/block_order.hpp"
#include "vgpu/sass/sass.hpp"
#include "vtest.hpp"

using namespace vgpu;

namespace {

struct Case {
  int sm;
  const char* word;   // 32 hex digits: the high 64 bits, then the low
  const char* text;
  bool sees;
};

const Case kCases[] = {
    // Atomics that hand nothing back: an integer sum is the same in any order, a float sum is not.
    {86, "0001e4000c10e192000000090400798e", "RED.E.ADD.STRONG.GPU [R4.64], R9", false},
    {86, "0001e4000c10e594000000040200798e", "RED.E.ADD.64.STRONG.GPU [R2.64], R4", false},
    {86, "0001e2000c10e788000008110e00798e", "RED.E.ADD.F32.FTZ.RN.STRONG.GPU [R14.64+0x8], R17", true},
    {86, "0001e2000c10ed88000010120e00798e", "RED.E.ADD.F64.RN.STRONG.GPU [R14.64+0x10], R18", true},
    {75, "0001e400001141000000001b1200798e", "RED.E.ADD.STRONG.GPU [R18], R27", false},
    {75, "0001e20000114700000000151000798e", "RED.E.ADD.F32.FTZ.RN.STRONG.GPU [R16], R21", true},
    {103, "0001e4000c12e514000000121000798e", "REDG.E.ADD.64.STRONG.GPU desc[UR20][R16.64], R18", false},
    {103, "0005e8000c12e3040000000a140079a6", "REDG.E.ADD.F16x4.RN.STRONG.GPU desc[UR4][R20.64], R10", true},
    // Atomics that hand back what they found: always, unless both results are thrown away (PT, RZ) and the operation is an integer one.
    {86, "000ea800081ee1c600000005020279a8", "ATOMG.E.ADD.STRONG.GPU PT, R2, [R2.64], R5", true},
    {86, "000ea200081ee7c600000409061379a8", "ATOMG.E.ADD.F32.FTZ.RN.STRONG.GPU PT, R19, [R6.64+0x4], R9", true},
    {86, "000e6400001ee1110000000f061173a9", "ATOMG.E.CAS.STRONG.GPU PT, R17, [R6], R15, R17", true},
    {86, "000168000c1ee1c40000000702ff79a8", "ATOMG.E.EXCH.STRONG.GPU PT, RZ, [R2.64], R7", true},
    {86, "000ea200099ee1c400000007020379a8", "ATOMG.E.INC.STRONG.GPU PT, R3, [R2.64], R7", true},
    {90, "0001e200081ee1c6000000110cff798a", "ATOM.E.ADD.STRONG.GPU PT, RZ, desc[UR6][R12.64], R17", false},
    {90, "0003e4000810f3c80000000902ff79a2", "ATOM.E.ADD.F32.FTZ.RN.STRONG.GPU P0, RZ, desc[UR8][R2.64], R9", true},
    {90, "000ea200081ef3c60000040b021779a3", "ATOMG.E.ADD.F32.FTZ.RN.STRONG.GPU PT, R23, desc[UR6][R2.64+0x4], R11", true},
    // The SM number is the host thread's on a grid larger than the device; the thread index is not.
    {86, "000e2200000043000000000000007919", "S2R R0, SR_VIRTUALSMID", true},
    {86, "000e2200000021000000000000007919", "S2R R0, SR_TID.X", false},
    // Atomics on shared memory stay inside a block; a plain store shows nothing.
    {86, "0001e4000000000000000c0affff738c", "ATOMS.ADD RZ, [0xc], R10", false},
    {86, "0001e2000c10190a000008ff02007986", "STG.E [R2.64+0x8], RZ", false},
};

sass::Word word(const char* hex) {
  const std::string s(hex);
  sass::Word w;
  w.hi = std::strtoull(s.substr(0, 16).c_str(), nullptr, 16);
  w.lo = std::strtoull(s.substr(16, 16).c_str(), nullptr, 16);
  return w;
}

}  // namespace

VTEST(the_words_nvcc_writes_are_judged_by_what_they_can_show_of_the_order_of_blocks) {
  for (const Case& c : kCases) {
    const sass::Instr ins = sass::decode(word(c.word), 0, c.sm);
    if (sass::to_text(ins) != c.text)
      throw vtest::Failure(std::string(c.word) + " (sm_" + std::to_string(c.sm) + ") is \"" + sass::to_text(ins) + "\", not \"" + c.text + "\"");
    if (sass::sees_block_order(ins) != c.sees)
      throw vtest::Failure(std::string(c.text) + ": sees_block_order is " + (c.sees ? "false" : "true"));
  }
}

// Integer minimum, maximum, and, or, xor with both results thrown away are free of the order like a sum; an increment, a decrement and an
// exchange are not, whatever is thrown away; nor is any of them once it hands its value back. (The corpora hold the ADD, INC, DEC and EXCH
// words; the operation is bits 87 to 90 of the same word, kAtomOp in src/sass/decode.cpp, so the others are made from the ADD word.)
VTEST(only_the_integer_operations_that_commute_are_free_of_the_order) {
  const sass::Word add = word("0001e200081ee1c6000000110cff798a");   // sm_90: ATOM.E.ADD.STRONG.GPU PT, RZ, desc[UR6][R12.64], R17
  const struct { unsigned op; const char* name; bool sees; } ops[] = {
      {0, "ADD", false}, {1, "MIN", false}, {2, "MAX", false}, {3, "INC", true}, {4, "DEC", true},
      {5, "AND", false}, {6, "OR", false},  {7, "XOR", false}, {8, "EXCH", true}};
  for (const auto& o : ops) {
    sass::Word w = add;
    w.hi = (w.hi & ~(uint64_t{0xf} << 23)) | (uint64_t{o.op} << 23);   // bits 87-90
    sass::Instr ins = sass::decode(w, 0, 90);
    VCHECK_CONTAINS(sass::to_text(ins), std::string("ATOM.E.") + o.name);
    if (sass::sees_block_order(ins) != o.sees) throw vtest::Failure(std::string("ATOM.E.") + o.name + " PT, RZ: wrong verdict");
    ins.dst[1].reg = 2;   // the value handed back in R2
    VCHECK(sass::sees_block_order(ins));
    ins.dst[1].reg = sass::kRZ;
    ins.dst[0].reg = 0;   // the predicate result kept in P0
    VCHECK(sass::sees_block_order(ins));
  }
}

// The rule is turbo's alone: off with no mode, and in simple mode. (Read once a process, so one process can ask one question; ctest runs
// this executable once, with no mode set.)
VTEST(the_rule_is_off_outside_turbo) {
  const char* mode = std::getenv("VGPU_ENTERPRISE_MODE");
  const bool want = mode && std::string(mode) == "turbo";
  VCHECK_EQ(sass::turbo_orders_blocks(), want);
}

VTEST_MAIN
