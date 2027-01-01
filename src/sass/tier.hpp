// The pre-decoded execution tier of the SASS executor (docs/perf-design/01-whole-kernel-translation.md, route a).
//
// What it is. The interpreter (exec.cpp, exec_ops.inc) looks at an Instr's operand kinds, modifiers and form every
// time it executes the instruction, although the decoded Instr never changes. The tier decides those things once,
// when a code section is first run: for each instruction it builds a MOp (a micro-op), a pointer to a handler for
// the form plus the operands resolved to register-file rows, constant rows, or the few things that can only be
// read when the instruction runs (a constant-bank word, a uniform register, a register with a modifier).
// Runner::tier_run (tier_ops.inc) then runs the straight-line instructions of a warp's group through the array.
//
// What it is not. It does not change what happens, only how fast: the tier takes the place of
// Runner::execute for one instruction at a time, at the very place step_warp's straight-line loop calls it, so the
// warp scheduling (256-instruction chunks, the step count, the group selection, YIELD/BSYNC/spin handling) is the
// interpreter's own. An instruction the tier has no handler for -- or any condition it cannot prove safe (a lane
// mask forced by BMOV.PQUAD MACTIVE, a register past the warp's file) -- goes to Runner::execute, which is the
// existing code. Divergent warps work: a handler takes the executing lane mask like the interpreter's does.
//
// On by default: VGPU_TIER=0 turns it off (docs/cli.md). Every handler is held to the bits of the interpreter's path
// for the same form (tests: nvidia/tests/e2e/run_sass_tier.sh, tests/unit/test_tier.cpp).
//
// This header is the data the analysis (tier.cpp: Instr -> MOp, no execution) and the handlers (tier_ops.inc,
// compiled into exec.cpp because they need the executor's private state) share.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include "vgpu/sass/sass.hpp"

namespace vgpu::sass::jit {
struct Unit;
}

namespace vgpu::sass::tier {

// 32 lanes of constant, the shape a source row has in the register file.
struct alignas(32) Row {
  uint32_t v[32];
};

// How a source is found when the instruction runs.
enum class SrcKind : uint8_t {
  Row,    // a register's 32 lanes in the warp: R + off, off = register * 32
  Pool,   // a constant row of the program: pool[off] (an immediate, RZ, a folded modifier)
  Dyn,    // needs work at run time: see Dyn
};
enum class Dyn : uint8_t {
  Reg,     // a register with a modifier: off = register
  Bank0,   // a word of constant bank 0 (kernel parameters, launch shape): off = byte offset
  BankN,   // a word of another constant bank (the module's __constant__ data lives in memory): pad = the bank, off = byte offset
  UReg,    // a uniform register: off = its number
};
// The modifiers a Dyn source carries, applied to its value as the form's domain says (apply()).
enum Mod : uint8_t { kNeg = 1, kNot = 2, kAbs = 4 };

struct Src {
  SrcKind kind = SrcKind::Pool;
  Dyn dyn = Dyn::Reg;
  uint8_t mod = 0;
  uint8_t pad = 0;     // the constant bank of a Dyn::BankN source
  uint32_t off = 0;
};

// Which handler runs an instruction. None: the interpreter does.
enum class Form : uint8_t {
  None,
  Mov,       // MOV Rd, src
  Iadd3,
  Iadd3x,    // IADD3 with carry-outs and/or carry-ins
  Imad,
  Imad32,    // IMAD with a carry-in or a carry-out
  ImadWide,  // IMAD.WIDE: a 64-bit result
  ImadHi,    // IMAD.HI
  IsetpEx,   // ISETP.EX
  Popc,
  I2fp,      // I2FP.F32 from a 32-bit integer
  Ldg,       // global loads and stores of 1, 2, 4 or 8 bytes
  Stg,
  Lds,       // shared memory
  Sts,
  Ldl,       // local memory
  Stl,
  Lop3,
  Lea,
  Shf,
  Isetp,
  Fsetp,
  Fsel,
  Ffma,
  Fadd,
  Fmul,
  Dop,       // DADD, DMUL, DFMA
  Bra,       // a plain relative BRA: run by tier_run itself when it ends a straight-line run
  Bssy,      // BSSY and NOP (and the barriers and fences that do nothing here), which end a run without moving any lane's program counter: run by tier_run too
  Nop,
  Plop3,     // PLOP3, S2R and SEL end a run (they are not straight-line ones) but need nothing of the interpreter
  S2r,
  Cs2r,      // CS2R: a special register, or SRZ, into a register or a pair
  Sel,
  Prmt,
  Imnmx,
  Fmnmx,     // FMNMX
  Mufu,      // MUFU: every function the interpreter's fast path takes
  F2i,       // F2I from f32 to 32 bits
  I2f,       // I2F from 8, 16 or 32 bits to f32 (I2FP.F32 is I2fp)
  F2fp,      // F2FP.PACK_AB to f16 or bf16
  Dsetp,     // DSETP
  Hop2,      // HADD2, HMUL2, HFMA2 (packed f16; the f32-result HADD2.F32 is the interpreter's)
  Unary,     // BREV and FLO
  Iabs,      // IABS
  Ldc,       // LDC from a constant bank
  Bsync,     // BSYNC: ends a run, run by tier_run itself
  Yield,     // YIELD: ends a run, run by tier_run itself
  Bar,       // BAR.SYNC / ARV / RED: ends a run, run by tier_run itself
  Exit,      // EXIT (with up to two condition predicates) when nothing waits at a barrier of any kind: run by tier_run itself
  Shfl,      // SHFL: ends a run, has a handler
  Vote,      // VOTE.{ALL,ANY,EQ}: ends a run, has a handler
  Umov,      // the uniform datapath: computed once for the warp, from the first lane that runs it, into UR/UP
  Uldc,
  Uiadd3,
  Uimad,
  Uisetp,
  Ulea,
  Ulop3,
  Ushf,
  Uunary,    // UFLO, UPOPC
  Usel,
  Hmma,      // HMMA (dense f16, bf16, tf32 with an f32 or f16 accumulator): the SIMD kernel; ends a run, has a handler
  Match,     // MATCH.ANY / MATCH.ALL on 32 or 64 bits: ends a run, has a handler
  Ldsm,      // LDSM, the 16-bit forms (ldmatrix .M88, .MT88): ends a run, has a handler
  Imma,      // IMMA (dense, 8- or 4-bit elements into s32, plain or .SAT): ends a run, has a handler
  Atom,      // ATOMG, ATOM, ATOMS, RED: ends a run; the handler is exec_mem, which batches a warp's atomics
  Fchk,      // FCHK into a predicate: the division's slow path is always taken (exec_float), so the predicate is true on every executing lane
  Call,      // CALL.REL (a fixed target in this section, not a function VirtualGPU provides): ends a run, run by tier_run itself
  Ret,       // RET.REL: ends a run, run by tier_run itself
  Warpsync,  // WARPSYNC: ends a run, run by tier_run itself (the release is the interpreter's: Runner::release_warpsync)
  Ldgsts,    // LDGSTS (cp.async) of 4, 8 or 16 bytes without .ZFILL: ends a run, has a handler
  Ld,        // LD (generic address) of 1 to 16 bytes: the lanes all in the shared window, or none in any window; anything else is the interpreter's
  St,        // ST (generic address): as Ld
  Cvt64,     // F2F between f32 and f64, I2F from a 32-bit integer to f64: the SIMD kernels of fast_float (a pair of rows on one side)
  FltInterp, // F2F, I2F and MUFU.RCP64H/RSQ64H that Cvt64 and the f32 forms leave: fast_float, then exec_float, as the interpreter runs them
  Movm,      // MOVM.16.MT88 (movmatrix): ends a run, has a handler (the 4-bit M832 form is the interpreter's)
  Ldcu,      // LDCU (sm_100 and later): a constant-bank word, narrow field, two words or four, at a uniform register + offset, into UR(s); like Uldc it only
             // reads the warp's uniform registers and writes its own, so the loop goes on past it
  Iadd64,    // IADD.64 (sm_100 and later): a 64-bit sum of two sources, with .X and a carry out; not a straight op (class Misc), so the loop goes on past it
  Isetp64,   // ISETP.<cmp>.S64 / .U64: a 64-bit compare into two predicates
  Mov64,     // MOV.64 (sm_120): a register pair from a pair, a uniform pair, a constant or a 64-bit value
  S2ur,      // S2UR: a special register, the lowest executing lane's, into a uniform register; not a straight op, so the loop goes on past it
  Count_,
};
const char* form_name(Form f);
// The forms whose handlers only read and write registers and predicates (and the uniform ones): see Program::run.
bool pure_register_form(Form f);

// How a form's RESULT is computed, so that the rules of the interpreter cannot drift away from the tier's unnoticed (tests/unit/test_tier.cpp holds
// this table to a checked-in list and reads tier_ops.inc for what a handler may not contain):
//   Kernel: a call of the SIMD kernel (vgpu/simd/simd.hpp) or the shared function that Runner::fast_alu / fast_float / fast_wide calls for the
//           same form, with the same arguments. The rules live in the kernel; the handler only resolves the operands.
//   Interp: the interpreter's own code runs (Runner::fast_alu, then exec_float, exec_mma), for the whole form or for the part of it that has
//           result rules of its own (named in the note). The tier adds only the dispatch.
//   Own:    the tier computes it itself. Only for work with no result rules of a number format: integer and predicate arithmetic whose
//           rules do not depend on a format or a card, scheduling and control, and addresses. Each says why.
enum class Impl : uint8_t { Kernel, Interp, Own };
struct FormImpl {
  Impl impl;
  const char* note;   // for Own: the reason; for Interp and Kernel: what is shared
};
const FormImpl& form_impl(Form f);

struct MOp {
  // `ctx` is exec.cpp's TCtx: what a handler needs of the warp and the launch.
  using Fn = void (*)(void* ctx, const MOp&, uint32_t ex);
  Fn fn = nullptr;               // null: the interpreter executes it
  const Instr* ins = nullptr;    // for the interpreter, faults and statistics
  Src s[3];                      // sources, in the order the handler takes them
  Src p;                         // a predicate source (Dyn::Reg: a per-lane P<n>; Dyn::UReg: a uniform UP<n>), if any
  Src p2;                        // a second one (a BRA's condition predicates are p and p2: aux says how many)
  int64_t imm = 0;               // a memory operand's offset
  uint32_t a = 0, b = 0;         // form-specific immediates (a LOP3's table, an IADD3's +1 count, a shift, ...)
  uint32_t c = 0;
  uint16_t dst = 0;              // destination register row, or kNoReg for RZ
  uint16_t dst2 = 0;             // second destination (a predicate number, or a register)
  uint16_t maxreg = 0;           // one past the highest register this touches (the warp's file must hold it)
  Form form = Form::None;
  uint8_t cls = 0;               // Instr::cls
  uint8_t guard = 7;             // @P<n>; 7 (PT) with guard_not clear is "always"
  bool guard_not = false;
  bool guard_uniform = false;
  bool unguarded = true;
  bool never = false;            // @!PT: the guard is false for every lane, so it does nothing but count
  bool straight = false;         // Instr::straight
  bool store = false;            // an STG or an ST: the op the store gate (Runner::step_warp, tier_run_t) looks for
  bool cont = false;             // has a handler but is not straight, and does nothing but write registers: the run loop may go on past it (set with `fn`, Code::tier_program)
  uint8_t aux = 0;               // form-specific flags
  // How many instructions from this one on (at most 255) the run loop can issue back to back for a whole group (Runner::tier_run_t): straight,
  // unguarded, with a handler, and a pure register form (no memory, no scheduler, nothing that can fault), none of them the section's last. Set
  // when the section's program is built (the analysis does not know the next instruction); 0 for an instruction that is not in such a stretch.
  uint8_t run = 0;
  // A global access: the way of the thread's lookup memory this instruction's allocation was last found in (MemoryManager::find_ordinary's `hint`; only ever
  // a place to look first, and read and written relaxed by whichever thread runs the op).
  // A shared-memory access: the entry of the thread's table of bank passes this instruction's last warp was found in (sass_bank_passes_offsets's `hint`).
  mutable uint8_t way = 0;
  // A global access of a full warp: the shape the last such warp's lanes had (h_global tries the cheap test for this one first; only ever a place to
  // start, read and written relaxed by whichever thread runs the op).
  static constexpr uint8_t kShapeRun = 0, kShapeOne = 1, kShapeOther = 2, kShapeTile = 3;   // (a fragment tile: h_global asks simd::warp_tile_kernel first)
  mutable uint8_t shape = kShapeRun;
};
static_assert(sizeof(MOp) == 96, "an op is 96 bytes: a cache line and a half, which the run loop reads one after the other");
inline constexpr uint16_t kNoReg = 0xffff;

// The tier of one code section: a MOp per instruction, and the constant rows they point at.
struct Program {
  std::vector<MOp> ops;
  std::vector<Row> pool;         // pool[0] is all zero
  std::map<uint32_t, uint32_t> const_index;   // value -> pool row, while the program is built
  uint16_t max_reg = 0;          // the largest MOp::maxreg: a warp whose file holds this needs no per-op check
  size_t native = 0;             // instructions with a handler
  std::shared_ptr<jit::Unit> jit;   // tier 2 (VGPU_JIT=1, src/sass/jit.hpp): the regions of this section, null when there are none or the JIT is off
};

// A shuffle whose lane and clamp are the same for all 32 lanes, with a full width (a segment mask of 0) and a lane under 32 -- every
// __shfl_xor_sync/__shfl_down_sync/__shfl_up_sync/__shfl_sync with a constant or a loop's variable lane -- moves the words in one of a few
// shapes that need no per-lane work. `in` is the in-range predicate (the same arithmetic as exec_warp's per-lane code, worked out for the
// whole warp). None: no such shape, the per-lane code runs.
struct ShflShape {
  enum Kind : uint8_t { None, Ident, Splat, Butterfly, Down, Up };
  Kind kind = None;
  uint32_t x = 0;    // the lane (Splat), the xor mask (Butterfly) or the distance (Down, Up)
  uint32_t in = 0;
};
// The shape of mode `mode` (0 idx, 1 up, 2 down, 3 bfly) with lane `b` and clamp word `cc`; kind None for any other.
bool shfl_shape(unsigned mode, uint32_t b, uint32_t cc, ShflShape& out);
// The shuffle `sh` of the 32 words at `src` into `out` (a full warp).
void shfl_move(const ShflShape& sh, const uint32_t* src, uint32_t* out);
// MOVM.16.MT88 for a whole warp: the 8x8 matrix of 16-bit elements whose row g is the words 4g..4g+3 of `src` (lane 4g+t holds row g, columns 2t, 2t+1),
// transposed into `out` the same way (out lane 4g+t = column g, rows 2t and 2t+1). `src` and `out` may not overlap.
void movm_mt88(const uint32_t* src, uint32_t* out);

// Whether a full warp's 32 addresses are a fragment tile's: lane 4g + t at a0 + g * stride + 4 t (the 8 rows of 16 bytes of an 8 x 8 tile of halves, what a
// wmma load of a row-major operand makes of each of its registers), with a stride of 64 bytes to 1 MiB (rows more than a sector apart, so that a row's
// sectors are its own). `a0` and `stride` are then the tile's.
[[gnu::always_inline]] inline bool tile_rows(const uint64_t* a, uint64_t& stride) {
  stride = a[4] - a[0];
  uint64_t bad = 0;
  for (unsigned g = 0; g < 8; ++g)
    for (unsigned t = 0; t < 4; ++t) bad |= a[4 * g + t] ^ (a[0] + g * stride + 4 * t);
  return bad == 0 && stride >= 64 && stride <= (uint64_t{1} << 20) && !((a[0] | stride) & 3);
}
// Whether the tile at `a0` with row pitch `pitch` (both as simd::warp_tile_kernel and the first lane's address give them) is what tile_rows accepts and lies wholly outside the
// constant window [window, window + 2^32): the tile_rows conditions on a0 and the stride, and the window test on the span of the tile, which is the lanes' test or stricter.
[[gnu::always_inline]] inline bool tile_ok(uint64_t a0, uint64_t pitch, uint64_t window) {
  return !((a0 | pitch) & 3) && pitch >= 64 && pitch <= (uint64_t{1} << 20) && a0 < (uint64_t{1} << 62) &&
         (a0 + 7 * pitch + 16 <= window || a0 >= window + (uint64_t{1} << 32));
}
// The sectors of such a tile: each row of 16 bytes is one sector or two (and no two rows share one), which count_global's `distinct` is.
[[gnu::always_inline]] inline uint64_t tile_sectors(const uint64_t* a) {
  uint64_t n = 0;
  for (unsigned g = 0; g < 8; ++g) n += ((a[4 * g] + 15) >> 5) - (a[4 * g] >> 5) + 1;
  return n;
}
// The same from the first address and the pitch (row g at a0 + g * pitch).
[[gnu::always_inline]] inline uint64_t tile_sectors_at(uint64_t a0, uint64_t pitch) {
  uint64_t n = 0;
  for (unsigned g = 0; g < 8; ++g) {
    const uint64_t a = a0 + g * pitch;
    n += ((a + 15) >> 5) - (a >> 5) + 1;
  }
  return n;
}

// The analysis half. Fills in everything of `op` but `fn` (the executor binds handlers by `form`).
// `sm` is the architecture the code was decoded for. Never throws on an instruction it does not take: Form::None.
void analyze(const Instr& ins, int sm, Program& prog, MOp& op);

// Whether the tier is on: it is, unless VGPU_TIER=0 (read once per process). The executor also requires its fast paths
// (VGPU_FASTPATH) and the SIMD kernels (VGPU_SIMD) on, and no per-instruction trace.
bool requested();

}  // namespace vgpu::sass::tier
