// Enterprise turbo: kernels that can see the order their blocks ran in.
//
// Turbo may differ from simple in the last bits, but a turbo run must be the same every time: same program, same input, same
// output, on any number of host threads. Blocks spread over host threads finish in an order that changes from run to run. A
// kernel without a data race can still show that order, in three ways:
//
//  * an atomic on global memory whose result depends on what the other blocks have done so far: one that hands back the old
//    value (a slot counter, an exchange, a compare-and-swap), a floating-point sum (rounded after every step, so the order of
//    the steps is in the last bits), an increment or decrement that wraps at a bound;
//  * its SM number (SR_VIRTUALSMID): on a grid larger than the device that is the host thread's;
//  * device printf (the kernel, or a function it calls, calls vprintf): the lines of two blocks come out in the order the blocks ran.
//
// Under `vgpu-enterprise --mode turbo` a launch of such a kernel runs its blocks in order on one host thread, exactly as
// VGPU_THREADS=1 does. Every other kernel keeps its host threads, and gives the same bytes on any number of them: integer sums,
// minima, maxima, ands, ors and xors that hand nothing back end in the same word whatever the order, and blocks that share
// nothing else do not meet. Atomics on shared memory (ATOMS) stay inside a block, whose warps always take turns in a fixed order.
//
// Not covered, and said in docs/modes.md: a kernel with a data race between blocks (plain stores to the same word; undefined in
// CUDA, and one fixed answer only with VGPU_THREADS=1), the PTX interpreter (VGPU_SASS=0) and the AMD engine.
//
// Simple mode is not touched: the rule is off unless VGPU_ENTERPRISE_MODE=turbo.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "vgpu/sass/sass.hpp"

namespace vgpu::sass {

// The rule for one instruction (see above). f[0] is the operation and f[4] the operand type of an atomic, f[5] says compare-and-swap, as
// the decoders leave them (src/sass/decode.cpp: kAtomOp, kAtomType; the sm_90 float forms map their types onto the same numbers).
inline bool sees_block_order(const Instr& ins) {
  // An integer sum, minimum, maximum, and, or, xor: the word it leaves is the same in any order. (Not INC or DEC, which wrap at a
  // bound, nor EXCH; not a float, whose sum is rounded at every step and whose minimum of +0 and -0 is the first one.)
  const auto any_order = [&] {
    const uint32_t op = ins.f[0], type = ins.f[4];
    const bool integer = type == 0 || type == 1 || type == 2 || type == 5;   // U32, S32, 64, S64 (3, 4, 6, 7: F32, F16x2, F64, BF16x2)
    return integer && (op == 0 || op == 1 || op == 2 || op == 5 || op == 6 || op == 7);
  };
  switch (ins.op) {
    case Op::RED:   // an atomic that hands nothing back
      return !any_order();
    case Op::ATOM:
    case Op::ATOMG: {
      // It hands back the value it found, unless both of its results are thrown away (PT, RZ: how an atomicMax or atomicAnd whose
      // value the program does not use is written). A compare-and-swap stores or not by what it finds: always in order.
      const bool thrown_away = ins.f[5] == 0 && ins.dst.size() == 2 && ins.dst[0].kind == Kind::Pred && ins.dst[0].reg == kPT &&
                               ins.dst[1].kind == Kind::Reg && ins.dst[1].reg == kRZ;
      return !(thrown_away && any_order());
    }
    case Op::UTMAREDG:
      return true;   // a tensor-map reduction into global memory: not looked into, taken as a sum of floats
    case Op::S2R:
    case Op::S2UR:
    case Op::CS2R:
      for (const Operand& o : ins.src)
        if (o.kind == Kind::SReg && o.reg == 0x43) return true;   // SR_VIRTUALSMID
      return false;
    default:
      return false;
  }
}

// Whether the rule is on: only under `vgpu-enterprise --mode turbo` (the wrapper sets the variable after the license check). Read once.
inline bool turbo_orders_blocks() {
  static const bool on = [] {
    const char* m = std::getenv("VGPU_ENTERPRISE_MODE");
    return m && std::strcmp(m, "turbo") == 0;
  }();
  return on;
}

// For tests: the launches the rule has put in order since the process began.
inline std::atomic<uint64_t>& turbo_ordered_launches() {
  static std::atomic<uint64_t> n{0};
  return n;
}

}  // namespace vgpu::sass
