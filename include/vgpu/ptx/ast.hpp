// PTX abstract syntax — the subset VirtualGPU implements.
//
// This is intentionally NOT the full PTX ISA. Instructions are added
// incrementally, driven by real kernels; anything unrecognized is rejected at
// module load with Err::UnsupportedPtx naming the instruction, line, and
// kernel (never silently misbehaving).
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <ostream>
#include <set>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#include "vgpu/turbo_modkey.hpp"

namespace vgpu::sass {
struct Module;
}
namespace vgpu::hostgpu {
struct CardSource;   // (vgpu/host_gpu_source.hpp)
}

namespace vgpu::ptx {

// Scalar type of an operand/instruction, e.g. ".s32" -> {Kind::S, 32}.
struct Type {
  // BF is bfloat16: the same exponent range as f32 with a 7-bit mantissa,
  // so it is a distinct kind rather than an f16 with different bits.
  enum class Kind { B, U, S, F, BF, Pred };
  Kind kind = Kind::B;
  uint32_t bits = 32;

  uint32_t bytes() const { return bits / 8; }
  bool is_float() const { return kind == Kind::F; }
  bool is_bfloat() const { return kind == Kind::BF; }
  // Any real-valued type, for code paths that treat them alike.
  bool is_real() const { return kind == Kind::F || kind == Kind::BF; }
  bool is_signed() const { return kind == Kind::S; }
  std::string str() const;
};

// Special (read-only) registers.
enum class Sreg : uint8_t {
  TidX, TidY, TidZ,
  NtidX, NtidY, NtidZ,
  CtaidX, CtaidY, CtaidZ,
  NctaidX, NctaidY, NctaidZ,
  LaneId,
  // The lane-mask family: a 32-bit mask of the lanes whose id compares the
  // given way with this lane's. Warp-aggregated algorithms are built on these
  // -- CUB's radix sort ranks a lane among its peers with
  // popc(%lanemask_le & match_mask), and a wrong value there is an address, not
  // a number.
  LaneMaskEq, LaneMaskLt, LaneMaskLe, LaneMaskGt, LaneMaskGe,
  // One warp per 32 lanes of the block, in this engine's scheduling.
  WarpId, NWarpId,
  // %envreg<32>: driver-set registers, read as zero unless a driver has set
  // them. A cooperative launch sets %envreg1 and %envreg2 to the halves of its
  // grid-barrier workspace address; everything else stays zero, and
  // cooperative_groups relies on that -- a null pair is how it detects a
  // grid.sync() outside a cooperative launch. ggml's soft_max reads a pair and
  // branches on whether it is zero, which is the same "not set" test.
  EnvReg,
  // Cycle and nanosecond counters. VirtualGPU has no timing model, so these
  // are not times -- see the note at sreg_value(). They exist because kernels
  // read them for *ordering* (spin with a deadline, exponential backoff), and
  // refusing the register fails the whole kernel over something it only uses
  // to decide when to stop waiting.
  Clock, ClockHi, Clock64, GlobalTimer, GlobalTimerLo, GlobalTimerHi,
  // Which multiprocessor this block landed on, and how many the device has.
  SmId, NSmId,
  // Shared memory available to the block: the launch's dynamic bytes, and that
  // plus the module's static declarations, in the allocation unit's steps.
  // %aggr_smem_size (sm_90 and later) adds the driver's reserved shared memory
  // to the second: everything the block was allocated.
  DynamicSmemSize, TotalSmemSize, AggrSmemSize,
  // Where the driver's reserved shared memory lies (sm_80 and later), as
  // offsets in the block's shared window: it starts where the kernel's own
  // shared memory ends, and cooperative_groups keeps the scratch for tiles of
  // more than one warp at %reserved_smem_offset_1.
  ReservedSmemBegin, ReservedSmemEnd, ReservedSmemCap, ReservedSmemOffset0, ReservedSmemOffset1,
  // A serial number for the launch, distinct from every other launch in the
  // process.
  GridId,
  // Thread-block clusters (sm_90 and later). A cluster is a group of CTAs
  // co-scheduled close enough to address each other's shared memory. This
  // engine models the *scheduling level* -- which cluster a block is in, where
  // it sits inside that cluster, and how many there are -- and not the
  // distributed shared memory, which is a memory-model change and stays
  // refused (`.shared::cluster`, mapa, cluster barriers).
  //
  // These are defined for every launch, not only explicit-cluster ones. PTX
  // says a grid launched without a cluster dimension behaves as though the
  // cluster were 1x1x1, so %cluster_ctarank is 0 and %clusterid equals
  // %ctaid. That is what hardware reports, so it is what these report; a
  // kernel that reads them outside a cluster launch gets the same answer here
  // as on an H100 rather than a refusal.
  ClusterIdX, ClusterIdY, ClusterIdZ,
  NClusterIdX, NClusterIdY, NClusterIdZ,
  ClusterCtaIdX, ClusterCtaIdY, ClusterCtaIdZ,
  ClusterNCtaIdX, ClusterNCtaIdY, ClusterNCtaIdZ,
  ClusterCtaRank, ClusterNCtaRank,
  IsExplicitCluster,
  // The executable graph the kernel runs in, if that graph was instantiated
  // for device launch (cudaGetCurrentGraphExec), and 0 otherwise.
  CurrentGraphExec,
  // The registers a non-PTX frontend reads (the PTX parser has no names for
  // them, so no PTX text can reach these). They were added after every PTX
  // register so that no existing value moves.
  //   WarpSize       the lanes per warp this launch runs at (LaunchConfig::warp_size
  //                  or the profile's); what OpenCL's get_max_sub_group_size reads
  //   GlobalOffsetX/Y/Z  LaunchConfig::global_offset, the NDRange origin (zero by default)
  //   WorkDim        LaunchConfig::work_dim, 1..3 (3 by default)
  WarpSize,
  GlobalOffsetX, GlobalOffsetY, GlobalOffsetZ,
  WorkDim,
  // PTX ISA 9.5 (sm_100 and later), after the rest so that no value moves: the locality domain the block's cluster was
  // launched on, and whether its SM is a supplemental SM of that domain. A simulated device is one locality domain whose
  // guaranteed set is every SM (as an L4 reports: CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT 1, and _MULTIPROCESSOR_COUNT
  // its 58 SMs), so both read 0.
  LocalityDomainId, LocalityDomainSupplementalSm,
};

// A virtual register reference. `id` is a dense per-kernel index assigned at
// parse time so the interpreter can index a flat register file instead of
// hashing a name on every operand read -- the difference between ~25M and
// ~100M+ warp-instructions per second. `name` is kept for diagnostics.
inline constexpr uint32_t kNoReg = 0xFFFFFFFFu;
struct Reg {
  std::string name;
  uint32_t id = kNoReg;
  // True for registers declared wider than 32 bits. The interpreter keeps two
  // register files -- 32-bit and 64-bit lanes -- so the common narrow case
  // moves half as much memory per instruction. `id` indexes whichever file
  // this flag selects.
  bool wide = false;
};

// Compare and print a Reg by name, so diagnostics and tests read naturally.
inline bool operator==(const Reg& r, const std::string& s) { return r.name == s; }
inline bool operator==(const Reg& r, const char* s) { return r.name == s; }
inline bool operator==(const Reg& a, const Reg& b) { return a.id == b.id; }
inline std::ostream& operator<<(std::ostream& os, const Reg& r) { return os << r.name; }

struct RegOperand { Reg reg; };                     // %r1, %rd4, %f2, %p1 ...
struct ImmInt { int64_t value = 0; };                   // 42, -1, 0x10
struct ImmFloatBits { uint64_t bits = 0; uint32_t width = 0; };  // 0f3F800000 / 0d...
// `index` is meaningful only for %envregN, where the number selects one of a
// bank of driver-supplied words rather than naming a distinct quantity.
struct SregOperand { Sreg reg = Sreg::TidX; uint32_t index = 0; };
// A bare identifier naming a module .global variable or a function-local
// depot ("mov.u64 %rd, $str;" / "mov.u64 %SPL, __local_depot0;").
struct SymbolOperand { std::string name; };

using Operand = std::variant<RegOperand, ImmInt, ImmFloatBits, SregOperand, SymbolOperand>;

// A memory operand: [base + offset]. The base may be a register, a kernel
// parameter, a call-argument slot, or a variable named directly -- PTX allows
// `st.shared.u32 [myvar+8], %r` without first materializing an address.
struct Addr {
  enum class Base { Reg, EntryParam, CallSlot, Symbol };
  Base base_kind = Base::Reg;
  std::string base;
  uint32_t base_id = kNoReg;  // interned when base_kind == Reg
  bool base_wide = false;     // which register file base_id indexes
  // For base_kind == EntryParam: the parameter's position in the kernel's
  // parameter list, so a load need not look its name up in a hash table.
  uint32_t param_index = kNoReg;
  int64_t offset = 0;
  // For base_kind == Symbol addressed as `var[%reg]`: the element index register (in index_wide's file) and the
  // element size in bytes. The address is the variable's plus the register's value (signed) times index_scale.
  uint32_t index_id = kNoReg;
  bool index_wide = false;
  uint32_t index_scale = 0;
  std::string index;
};

enum class Space { Param, Global, Shared, Local, Generic };

enum class IntBinOp { Add, Sub, Mul, Min, Max, Div, Rem, And, Or, Xor, Shl, Shr };
enum class FloatBinOp { Add, Sub, Mul, Min, Max, Div };
// Ordered comparisons plus the float unordered/NaN-aware forms. The "u"
// variants are true when either operand is NaN; Num/Nan test NaN-ness only.
enum class CmpOp { Eq, Ne, Lt, Le, Gt, Ge, Equ, Neu, Ltu, Leu, Gtu, Geu, Num, Nan };
// Inc and Dec are not "add 1" and "subtract 1": they wrap against the operand.
//   inc: old >= val            ? 0   : old + 1
//   dec: old == 0 || old > val ? val : old - 1
// which is what makes atomicInc a ring-buffer index and not a counter.
enum class AtomOp { Add, Min, Max, And, Or, Xor, Exch, Cas, Inc, Dec };
enum class PredBinOp { And, Or, Xor };

// Vector loads/stores (v2/v4) carry 2 or 4 registers; scalar ops carry 1.
// acquire/release are kept, not dropped as inert: blocks run on several host
// threads, so the ordering a kernel asks for has to be real on the host too.
// `ordered`: .relaxed, .volatile, .acquire or .release -- an access another
// thread may be racing with on purpose, which a vector form must perform as one.
struct OpLd { Space space = Space::Generic; Type ty; std::vector<Reg> dsts; Addr addr; bool acquire = false; bool ordered = false; };
struct OpSt { Space space = Space::Generic; Type ty; Addr addr; std::vector<Operand> srcs; bool release = false; bool ordered = false; };
struct OpMov { Type ty; Reg dst; Operand src; };
// Vector forms of mov used by inline asm to pack/unpack sub-word registers:
//   mov.b32 %r, {%rs1, %rs2};      pack two 16-bit halves into 32 bits
//   mov.b32 {%rs1, %rs2}, %r;      unpack
struct OpMovPack { Type ty; Reg dst; std::vector<Operand> srcs; };
struct OpMovUnpack { Type ty; std::vector<Reg> dsts; Operand src; };
// Address-space conversion. PTX addresses in .shared/.local are offsets within
// that space's window; cvta converts them to/from generic addresses.
//   cvta.<space>.u64    d, a   -> generic  (d = window_base + a)
//   cvta.to.<space>.uNN d, a   -> space    (d = a - window_base)
// .global/.const already alias the generic space, so those are identity.
struct OpCvta { Type ty; Space space = Space::Generic; bool to_space = false; Reg dst; Operand src; };
// The bare modes (.rn/.rz/.rm/.rp) pick how a value is rounded into a narrower
// float. The "i" modes (.rni/.rzi/.rmi/.rpi) instead round to an integral
// value while keeping the float type -- they are what ceilf, floorf, truncf and
// roundf compile to, so conflating them with the bare modes leaves those
// intrinsics returning their input.
enum class Round { None, Rn, Rz, Rm, Rp, Rni, Rzi, Rmi, Rpi };
enum class FRound { Nearest, Zero, MinusInf, PlusInf };
// .sat clamps a float result to [0.0, 1.0] (NaN to +0) and an integer one to
// the destination's range; .ftz flushes f32 subnormal inputs and results to
// sign-preserving zero.
struct OpCvt {
  Type dst_ty; Type src_ty; Round round = Round::None; Reg dst; Operand src;
  bool sat = false, ftz = false;
  bool relu = false;   // cvt.rn.relu.{f16,bf16}.f32: a negative result to +0, NaN to canonical
  bool pzo = false;    // .pzo: a -0.0 result is +0.0
};
// cvt.{rna,rn,rz}[.satfinite][.relu].tf32.f32 d, a: a rounded to tf32, which
// keeps f32's layout with the low 13 mantissa bits zero. .rna rounds ties
// away, on the bits (add 0x1000, clear 13); a NaN is truncated, not rounded
// (measured on an RTX 3060).
struct OpCvtTf32 { bool rna = false, rz = false, satfinite = false, relu = false, pzo = false; Reg dst; Operand src; };
struct OpNot { Type ty; Reg dst; Operand src; bool logical = false; };   // bitwise not; cnot when logical (d = a == 0)
struct OpNeg { Type ty; Reg dst; Operand src; bool ftz = false; };   // arithmetic negate (int/float)
struct OpAbs { Type ty; Reg dst; Operand src; bool ftz = false; };

// Single-operand math: the SFU-approximated transcendentals plus sqrt/rcp.
// VirtualGPU computes them at full host precision; results are within the
// documented approximation tolerance but not bit-identical to a real SFU
// (a documented divergence — see ARCHITECTURE.md).
enum class MathOp { Ex2, Lg2, Sin, Cos, Sqrt, Rsqrt, Rcp, Tanh };
// packed is the .f16x2/.bf16x2 form: two independent 16-bit results in one
// 32-bit register. The type carries which of f16/bf16 the halves are.
// round: sqrt/rcp's .rn/.rz/.rm/.rp (the IEEE forms; .approx is left to
// host precision). ftz: f32 subnormal inputs and results to signed zero.
// two_pi: sin.approx.2pi / cos.approx.2pi (PTX ISA 9.5), the angle in turns rather than radians.
struct OpMath { MathOp op; Type ty; bool packed = false; Reg dst; Operand src; FRound round = FRound::Nearest; bool exact = false; bool ftz = false; bool two_pi = false; };

// Bitfield extract/insert.
struct OpBfe { Type ty; Reg dst; Operand a, b, c; };        // b=start, c=len
struct OpBfi { Type ty; Reg dst; Operand a, b, c, d; };     // insert a into b
struct OpBrev { Type ty; Reg dst; Operand src; };           // bit reverse
struct OpPopcClz { bool popc = false; Type ty; Reg dst; Operand src; };
// bfind.{u32,s32,u64,s64}[.shiftamt] d, a -- the index of the most significant
// set bit, or 0xFFFFFFFF when there is none. The signed form searches for the
// most significant bit that differs from the sign, which is what makes it an
// integer log2 for negative numbers too. .shiftamt reports the distance from
// the top instead of the index, which is what a normalizing shift wants.
struct OpBfind { bool shiftamt = false; Type ty; Reg dst; Operand src; };
// elect.sync d|p, membermask -- names one lane of the member set as leader.
// Hopper's warp-specialized kernels use it to pick the thread that issues a
// TMA copy or drives an mbarrier.
struct OpElect { Reg dst; Reg pred_dst; Operand membermask; };
// isspacep.<space> p, a -- does this generic address point into that window?
// `cluster`: isspacep.shared::cluster -- shared memory of any block of the
// cluster, where plain .shared means this block's.
struct OpIsSpacep { Space space = Space::Global; bool cluster = false; Reg dst; Operand src; };
// mapa: the address of the same shared variable in another block of the
// cluster. `generic` for mapa.u64 on generic addresses, else
// mapa.shared::cluster on shared-window ones.
struct OpMapa { bool generic = false; bool wide = false; Reg dst; Operand src; Operand rank; };
// getctarank: which block of the cluster a shared address belongs to.
struct OpGetCtaRank { bool generic = false; Reg dst; Operand src; };

// Warp shuffle. `pred_dst` is the optional "d|p" second destination.
enum class ShflMode { Up, Down, Bfly, Idx };
// has_members is false for the pre-Volta form without .sync, which takes no
// member mask and shuffles among the lanes that happen to be active.
struct OpShfl { ShflMode mode; Reg dst; Reg pred_dst; Operand a, b, c, member_mask; bool has_members = true; };
// Warp vote/ballot across the active mask.
enum class VoteMode { All, Any, Uni, Ballot };
struct OpVote { VoteMode mode = VoteMode::All; bool ballot = false; Reg dst; Reg src; bool negate_src = false;
                bool has_members = false; Operand members; };  // vote.sync's membermask
// redux.sync.<op>.<type> d, a, membermask -- reduce a across the participating
// lanes of the warp and give every one of them the result.
//
// Extension (patch E7, for a frontend that does not read PTX; the PTX parser still makes only the integer reduce forms):
//  - ReduxOp::Mul, and float types (f16, f32, f64) for Add, Mul, Min and Max (And/Or/Xor stay integer-only). A float
//    step is the engine's own float add/mul/min/max (NaN in one operand loses to the other for min/max, the canonical
//    NaN otherwise), applied in increasing lane order, so a float result does not depend on how the host schedules it.
//  - `mode`: Reduce (every participating lane gets the reduction of all of them), Inclusive (lane L gets the
//    reduction of the participating lanes <= L) or Exclusive (the participating lanes < L; the first participating
//    lane gets the operation's identity).
//  - `cluster` (Reduce only; 0 = the whole warp): the reduction is over each aligned run of `cluster` lanes
//    separately (a power of two, at most the warp width).
// Participation is the executing lanes (the active mask), as for the integer form.
enum class ReduxOp { Add, Min, Max, And, Or, Xor, Mul };
enum class ReduxMode { Reduce, Inclusive, Exclusive };
struct OpRedux { ReduxOp op = ReduxOp::Add; Type ty; Reg dst; Operand src; Operand members;
                 ReduxMode mode = ReduxMode::Reduce; uint32_t cluster = 0; };
// cvt.rn.f16x2.f32 d, a, b -- convert two f32 and pack them into one register,
// a in the high half and b in the low half.
// cvt.{rn,rz}[.relu][.satfinite].{f16x2,bf16x2}.f32 d, a, b.
struct OpCvtF16x2 { Reg dst; Operand a, b; bool bf16 = false; bool rz = false, relu = false, satfinite = false, pzo = false; };
// cvt.pack.sat.<to>.s32[.b32] d, a, b[, c]: a and b saturated to a 16-, 8-,
// 4- or 2-bit integer type and packed, b in the low field and a above it;
// for the narrower types the rest of d comes from the low bits of c.
struct OpCvtPack { uint32_t bits = 8; bool is_signed = true; bool has_c = false; Reg dst; Operand a, b, c; };

// ldmatrix.sync.aligned.m8n8.xN[.trans].b16 {d...}, [addr]
// Loads N 8x8 matrices of 16-bit elements from shared memory. Row r of matrix i
// is at the address supplied by lane i*8+r, and each lane comes away with two
// consecutive elements of one row -- the layout an mma fragment expects.
// movmatrix.sync.aligned.m8n8.trans.b16 d, a
// Transposes an 8x8 matrix of 16-bit elements that the warp already holds in
// registers -- the same fragment layout ldmatrix produces, so this is the
// register-only counterpart to ldmatrix's .trans: it costs no shared memory
// round trip. Flash attention uses it to feed K^T to the second mma.
struct OpMovMatrix { Reg dst; Operand src; };

// ldmatrix.sync.aligned.m8n8.xN[.trans][.shared].b16
// When ".shared" is named, the address register holds an offset in the shared
// window; without it the register holds a generic address that cvta has already
// converted. Both forms occur: llama.cpp cvta's first, Triton does not.
// The shapes (9.7.16.5.15): 8x8 of 16-bit elements, 8x16 and 16x16 of
// 8-bit ones -- or of 6-/4-bit ones (.b6x16_p32, .b4x16_p64: sixteen values
// padded to 16 bytes in shared memory) expanded into the low bits of each
// byte, or .s4 sign-extended to .s8.
enum class LdmShape : uint8_t { M8N8, M8N16, M16N16 };
enum class LdmSrc : uint8_t { B16, B8, B6P32, B4P64, S4 };
struct OpLdMatrix {
  uint32_t count = 1;
  LdmShape shape = LdmShape::M8N8;
  LdmSrc fmt = LdmSrc::B16;
  bool trans = false;
  bool shared_space = false;
  std::vector<Reg> dsts;
  Addr addr;
};

// stmatrix.sync.aligned.m8n8.x{1,2,4}[.trans].shared[::cta].b16 [p], {r, ...}
// The store counterpart of ldmatrix: the warp writes the 8x8 matrices its
// registers hold back to shared memory, in the same distribution ldmatrix reads
// them in. It is how a kernel gets an mma result out of registers and into
// shared memory for the next stage -- what a fused attention kernel's epilogue
// does between its two multiplies.
struct OpStMatrix {
  uint32_t count = 1;
  bool m16n8 = false;          // 16x8 of 8-bit elements (.trans mandatory)
  bool trans = false;
  bool shared_space = false;
  std::vector<Operand> srcs;   // one 32-bit register per matrix, per lane
  Addr addr;
};

// mma.sync.aligned.m16n8kK.row.col.<dtype>.<atype>.<btype>.<ctype>
// The warp-wide tensor-core multiply-accumulate. Distinct from wmma, which is
// the older whole-fragment API: this one names the exact shape and the
// registers each lane holds.
// E3M2/E2M3/E2M1 sit in 8-bit containers (.kind::f8f6f4, .kind::mxf8f6f4);
// E2M1P is e2m1 packed two to a byte (.kind::mxf4, .kind::mxf4nvf4).
enum class MmaElem { F16, BF16, TF32, S8, U8, S4, U4, B1, E4M3, E5M2, F64, E3M2, E2M3, E2M1, E2M1P };
// mma.sync (PTX ISA 9.7.16.5.14): every documented shape except the
// block-scaled and .kind::f8f6f4 ones. m16n8kK, m8n8kK (the integer, b1 and
// f64 ones) and Volta's m8n8k4 f16, which is four 8x8x4 products at once.
struct OpMma {
  uint32_t m = 16, k = 16;   // n is 8 for every shape
  MmaElem ab_type = MmaElem::F16;   // A's type
  MmaElem b_type = MmaElem::F16;
  bool ab_signed = true;     // A's integer signedness
  bool b_signed = true;
  bool acc_f16 = false;      // D in f16x2 registers
  bool c_f16 = false;        // C in f16x2 registers (m8n8k4 may differ from D)
  bool acc_int = false;      // s32 accumulate
  bool acc_f64 = false;      // f64 accumulate
  bool satfinite = false;    // integer: clamp to the s32 range
  bool b1_and = false;       // b1: .and.popc rather than .xor.popc
  bool a_row = true, b_col = true;   // m8n8k4 f16's .alayout/.blayout
  FRound rnd = FRound::Nearest;      // f64
  std::vector<Reg> d, a, b, c;
  // mma.sp: A is structured sparse, holding only its non-zero half; the
  // metadata operand says where each stored element sits in its chunk, and
  // the selector says which threads of each group of four supply it.
  bool sparse = false;
  Operand meta, selector;
  // sm_120's block scaling (9.7.16.3): D = (A * scale_A) * (B * scale_B) + C,
  // with `scale_vec` factors a row of A / column of B, ue8m0 or ue4m3, picked
  // from the scale-a/b-data registers by the {byte-id, thread-id} selectors.
  bool block_scale = false;
  uint32_t scale_vec = 1;
  bool ue4m3 = false;
  Operand sfa, sfa_byte, sfa_thread, sfb, sfb_byte, sfb_thread;
};
// Hopper's warpgroup MMA (sm_90a): wgmma.fence, .commit_group, .wait_group
// and .mma_async. Four warps compute one 64xNxK product; A comes from
// registers or, like B always does, from shared memory through a 64-bit
// matrix descriptor (PTX ISA 9.7.17.5.1.2.2).
enum class WgmmaKind { Fence, Commit, Wait, Mma };
enum class WgmmaElem { F16, BF16, TF32, E4M3, E5M2, S8, U8, B1 };
enum class WgmmaAcc { F16, F32, S32 };
struct OpWgmma {
  WgmmaKind kind = WgmmaKind::Mma;
  uint32_t wait_n = 0;       // wait_group's operand
  uint32_t n = 8, k = 16;    // m is always 64
  WgmmaElem a_type = WgmmaElem::F16, b_type = WgmmaElem::F16;
  WgmmaAcc d_type = WgmmaAcc::F32;
  bool satfinite = false;    // integer only: clamp instead of wrap
  std::vector<Reg> d;        // accumulator in and result out
  bool a_regs = false;       // A from registers rather than a descriptor
  std::vector<Reg> a;        // four registers when a_regs
  Operand a_desc, b_desc;
  Operand scale_d;           // predicate (or 0/1): false means D = A*B
  int scale_a = 1, scale_b = 1;   // -1 negates, float forms only
  int trans_a = 0, trans_b = 0;   // 1 selects M-/N-major, 16-bit forms only
  // wgmma.mma_async.sp: A is structured sparse, M x K/2 stored, the metadata
  // and selector as for mma.sp (per warp, its 16 rows).
  bool sparse = false;
  Operand sp_meta, sp_sel;
};
// Blackwell's fifth-generation tensor core (sm_100a/sm_100f and the a/f
// targets after it, PTX ISA 9.7.18): Tensor Memory -- 128 lanes by 512
// columns of 32-bit cells per CTA -- allocated by a warp, filled and read by
// tcgen05.st/ld in fixed warp-wide shapes, and written by tcgen05.mma, which
// one thread issues for the whole MxNxK product.
enum class Tcgen05Kind {
  Alloc, Dealloc, Relinquish, Ld, St, WaitLd, WaitSt, FenceBefore, FenceAfter, Commit, Mma, Cp, Shift,
};
// tcgen05.ld/st data-movement shapes (9.7.18.2.3).
enum class Tcgen05Shape { S32x32b, S16x64b, S16x128b, S16x256b, S16x32bx2 };
// tcgen05.mma's .kind: the element family, the exact types coming from the
// instruction descriptor.
enum class Tcgen05MmaKind { F16, TF32, F8F6F4, I8, MXF8F6F4, MXF4, MXF4NVF4, TI16 };
// tcgen05.cp shapes (9.7.18.9.2): lanes x bits a lane.
enum class Tcgen05CpShape { S128x256b, S4x256b, S128x128b, S64x128b, S32x128b };
enum class Tcgen05Collector { Fill, Use, LastUse, Discard };
struct OpTcgen05 {
  Tcgen05Kind kind = Tcgen05Kind::Mma;
  uint32_t cta_group = 1;          // .cta_group::1 or ::2
  // alloc/dealloc: .exclusive; `addr` is alloc's destination in shared
  // memory, `taddr` the Tensor Memory address dealloc frees, `ncols` both.
  bool exclusive = false;
  Addr addr;
  Operand taddr, ncols;
  // ld/st: shape, repeat (.xN), .pack::16b / .unpack::16b, the registers,
  // and .16x32bx2's immHalfSplitoff (in columns).
  Tcgen05Shape shape = Tcgen05Shape::S32x32b;
  uint32_t num = 1;
  bool pack16 = false;
  uint32_t half_split = 0;
  std::vector<Reg> regs;
  // commit: the barrier, and .multicast::cluster's ctaMask.
  bool multicast = false;
  Operand cta_mask;
  // mma: D (a Tensor Memory address), A (a descriptor, or a Tensor Memory
  // address when a_tmem), B's descriptor, the instruction descriptor, the
  // disable-output-lane vector (empty when absent), enable-input-d and the
  // optional scale-input-d immediate (-1 when absent).
  Tcgen05MmaKind mma_kind = Tcgen05MmaKind::F16;
  // Block scaling (.block_scale): the scale matrices' Tensor Memory
  // addresses, and scale factors per 32-bit row of K -- 1, 2 or 4
  // (.scale_vec::NX, or .block32/.block16 resolved by kind and K).
  bool block_scale = false;
  Operand scale_a, scale_b;
  // tcgen05.mma.sp: A is M x K/2, expanded by the metadata matrix in Tensor
  // Memory at [sp_meta] (9.7.18.10.9).
  bool sparse = false;
  Operand sp_meta;
  uint32_t scale_vec = 0;      // 0: the kind's default
  // tcgen05.cp: the shape, its .warpx4/.warpx2 multicast, and the source
  // descriptor (in `a`).
  Tcgen05CpShape cp_shape = Tcgen05CpShape::S128x256b;
  int cp_multicast = 0;        // 0 none, 4 .warpx4, 2 .warpx2::02_13, 3 .warpx2::01_23
  int cp_decompress = 0;       // .b8x16 from .b4x16_p64 (4) or .b6x16_p32 (6)
  // tcgen05.mma.ws (weight-stationary): its B collector buffer (0-3) and what
  // it does with it -- .collector::bN::fill/use/lastuse/discard, b0::discard
  // when absent -- and the optional zero-column mask descriptor.
  bool ws = false;
  uint32_t collector_buf = 0;
  Tcgen05Collector collector = Tcgen05Collector::Discard;
  // The module's target, as the interpreter needs it for the forms only one
  // architecture has (sm_103a's K = 96 and absolute leading-dimension
  // addresses): the SM number, and whether it is the arch-specific (a) one.
  int target_sm = 0;
  bool target_arch = false;
  // tcgen05.ld.red (sm_103f): the loaded columns of each thread reduced into
  // `red_dst` -- min or max, over f32 (optionally of magnitudes, or NaN if
  // any is) or u32/s32.
  bool red = false, red_max = false, red_abs = false, red_nan = false;
  char red_type = 'f';   // 'f' f32, 'u' u32, 's' s32
  Reg red_dst;
  // tcgen05.ld.spcompress (sm_107a, PTX ISA 9.4): the loaded f32 columns compressed 2:4 on the
  // way into `regs` (num / 2 registers), their indices (two bits each) into `sp_mdata`; the rowop
  // (red_max, red_abs) says which two of each four are kept -- and with .red, what is reduced.
  bool spcompress = false;
  std::vector<Reg> sp_mdata;
  bool has_zero_mask = false;
  Operand zero_mask;
  Operand d_tmem, a, b_desc, idesc, enable_d;
  bool a_tmem = false;
  std::vector<Operand> disable_lanes;
  int scale_d = -1;
};
// clusterlaunchcontrol (sm_100): try_cancel asks to take over a cluster that
// has not launched yet and writes an opaque 16-byte answer to shared memory;
// query_cancel decodes that answer from a .b128 register.
enum class ClcKind { TryCancel, IsCanceled, FirstCtaid };
struct OpClc {
  ClcKind kind = ClcKind::TryCancel;
  Addr addr, mbar;             // try_cancel's response slot and barrier
  bool multicast = false;      // .multicast::cluster::all
  // query_cancel's .b128 operand. A .b128 register is held as two 64-bit
  // ones, its low and high halves (see the parser's .reg handling).
  Reg resp_lo, resp_hi;
  std::vector<Reg> dst;        // is_canceled: one predicate; get_first_ctaid: 1 or 4 (the 4th may be a sink)
  int dim = -1;                // get_first_ctaid::x/y/z, or -1 for .v4
};
// mov.pred d, {0|1|%p} -- set a predicate from an immediate or copy another.
// Predicates live in their own register file, so this cannot go through the
// ordinary mov path that writes a 32/64-bit value.
// stacksave / stackrestore / alloca (PTX ISA 9.7.19): the per-thread stack
// that alloca carves memory out of, and saving and restoring its pointer.
struct OpStack {
  enum class Kind { Save, Restore, Alloca } kind = Kind::Save;
  bool wide = false;          // .u64 (else .u32)
  Reg dst;                    // stacksave's and alloca's result
  Operand src;                // stackrestore's value, alloca's size
  uint32_t align = 8;         // alloca's immAlign (8, the guaranteed minimum)
};
struct OpMovPred { Reg dst; Operand src; };
// prmt.b32[.mode] d, a, b, c: byte permute. The default mode takes a
// selector nibble per byte of d; the others take c's low two bits: f4e/b4e
// read four bytes forward/backward through {b, a}, rc8 replicates byte s,
// ecl/ecr clamp the byte index at s from the left/right, rc16 replicates
// half-word s.
enum class PrmtMode : uint8_t { Generic, F4e, B4e, Rc8, Ecl, Ecr, Rc16 };
struct OpPrmt { Reg dst; Operand a, b, c; PrmtMode mode = PrmtMode::Generic; };
// lop3.b32 d, a, b, c, immLut -- an arbitrary three-input boolean function,
// selected by an 8-bit lookup table. ptxas fuses chains of and/or/xor/not into
// these, so optimized PTX is full of them: any kernel doing bit manipulation,
// masking or predicate packing tends to arrive as lop3 rather than as the
// operations it was written with.
//
// immLut is the truth table itself. Bit k of the table is the result when
// (a,b,c) supply the bits of k, which is why the canonical way to compute it
// is to evaluate the expression on the constants 0xF0, 0xCC, 0xAA -- and why
// evaluating it that way at runtime, bit-parallel across all 32 positions at
// once, is exact rather than a table walk.
struct OpLop3 { Reg dst; Operand a, b, c; uint8_t lut = 0; };
// slct.dtype.stype d, a, b, c -- a if c >= 0 else b. The selector is compared
// as a signed integer or a float depending on stype, and picking the wrong one
// gets -0.0 backwards.
struct OpSlct { Type ty; bool c_is_float = false; Reg dst; Operand a, b, c; };
// testp.op.ftype p, a -- floating-point classification (finite, infinite, nan,
// number, normal, subnormal). isfinite()/isnan() lower to these.
enum class TestpOp : uint8_t { Finite, Infinite, Number, NotANumber, Normal, Subnormal };
struct OpTestp { TestpOp op = TestpOp::Finite; Type ty; Reg dst; Operand a; };
// sad.type d, a, b, c -- |a-b| + c, the sum-of-absolute-differences step.
struct OpSad { Type ty; Reg dst; Operand a, b, c; };
// match.any.sync.b{32,64} d, a, membermask -- the mask of participating lanes
// whose value of a equals this lane's. CUB and cooperative_groups build
// value-keyed partitions out of it: labeled_partition() is this instruction.
// The .all form additionally reports whether every participant agreed, which
// needs a second destination, so it is parsed separately.
struct OpMatch { bool all = false; Reg dst; Reg pred_dst; Operand a; Operand membermask; };
// mul24.{lo,hi}.{u32,s32} d, a, b -- a product of the low 24 bits. A separate
// instruction rather than a mul with a mask: the hi form takes bits 47:24 of
// the 48-bit product, which masking the inputs of a 32-bit multiply cannot
// produce.
// mul24/mad24.{lo,hi}[.sat].{u32,s32} d, a, b[, c]: the 48-bit product of a
// and b's low 24 bits; .lo takes bits 31:0, .hi bits 47:16; mad24 adds c, and
// .sat (mad24.hi.s32 only) clamps that sum to the s32 range.
struct OpMul24 { bool hi = false; bool is_signed = false; Reg dst; Operand a, b; bool mad = false; bool sat = false; Operand c; };
// szext.{clamp,wrap}.{u32,s32} d, a, b -- sign- or zero-extend a from bit b.
struct OpSzext { bool wrap = false; bool is_signed = false; Reg dst; Operand a, b; };
// fns.b32 d, mask, base, offset -- the position of the n-th set bit of mask,
// searching from `base`. Returns 0xFFFFFFFF when there is no such bit.
struct OpFns { Reg dst; Operand mask, base, offset; };
// mbarrier: the split barrier Ampere introduced and Hopper's pipelines are
// built on. Unlike bar.sync, arriving and waiting are separate instructions,
// so a producer warp can signal and carry on while a consumer waits -- which
// is the whole point, and what cuda::barrier and cuda::pipeline compile to.
//
// A barrier holds an expected arrival count and a phase bit. Each arrival
// decrements what is outstanding; when the last one lands the phase flips and
// the count reloads. A wait asks whether the phase it captured has completed
// yet, and answers with a predicate rather than blocking -- so the kernel
// spins, which is exactly what it does on hardware.
enum class MbarOp : uint8_t {
  Init, Inval, Arrive, ArriveDrop, TestWait, TryWait, PendingCount, ExpectTx, CompleteTx,
};
struct OpMbarrier {
  MbarOp op = MbarOp::Init;
  bool parity = false;      // the .parity form of test_wait/try_wait
  Reg dst;                  // arrive's token, a wait's predicate, pending_count's value
  Addr addr;                // the barrier object, in shared memory
  Operand count;            // init's expected count, or arrive's increment
  bool have_count = false;
  Operand state;            // test_wait's token, or try_wait.parity's parity
  bool have_state = false;
  bool expect_tx = false;   // arrive.expect_tx: `count` is the transaction bytes
  bool no_complete = false; // arrive.noComplete: must not complete the phase
  bool cluster = false;     // .shared::cluster: the barrier may be another block's
};
// barrier.cluster.arrive / barrier.cluster.wait: all threads of a
// thread-block cluster.
struct OpClusterBarrier { bool wait = false; };
// Hopper's bulk asynchronous copies (TMA): cp.async.bulk between global and
// shared memory, and cp.async.bulk.tensor, which moves a box of a tensor a
// tensor map describes. Loads complete on an mbarrier; stores join a bulk
// async-group.
struct OpBulkCopy {
  bool to_shared = true;        // global -> shared (else shared -> global)
  bool tensor = false;
  uint32_t dims = 0;            // .1d .. .5d
  Addr smem;                    // the shared side
  Addr gmem;                    // the global side of a plain bulk copy
  Operand tmap;                 // the tensor map's generic address
  std::vector<Operand> coords;  // the box's starting coordinates
  Operand size;                 // a plain bulk copy's byte count
  Addr mbar;                    // loads: the barrier that counts the bytes
  bool multicast = false;
  Operand cta_mask;
  uint32_t cta_group = 1;       // .cta_group::2: the barrier may be in the peer CTA
  // shared::cta -> shared::cluster: a block's shared memory into another's,
  // completing on a barrier in the destination block. `gmem` is then the
  // source, a shared::cta address.
  bool shared_to_shared = false;
  // cp.reduce.async.bulk: each destination element is combined with the
  // source's by `red_op` rather than overwritten. The element type comes from
  // `red_ty`, or for the tensor form from the tensor map.
  bool reduce = false;
  AtomOp red_op = AtomOp::Add;
  Type red_ty;
  // A tensor copy's load mode: the box (tile), or im2col's column of pixels.
  // A load's im2col offsets (one per spatial dimension) are added to the
  // pixel it starts from; stores and reductions take .im2col_no_offs.
  bool im2col = false;
  std::vector<Operand> im2col_offsets;
  // .tile::gather4 (loads) / .tile::scatter4 (stores), sm_100: four rows of
  // a 2D tensor, at x = coords[0] and y = coords[1..4], packed one after
  // another in shared memory.
  bool four_rows = false;
};
// tensormap.replace (sm_90a): one field of a 128-byte tensor map in global or
// shared memory rewritten in place, as CUTLASS's grouped GEMMs retarget a map
// per group. `ord` picks the dimension for the per-dimension fields.
// AllocClass is the form with no field (`tensormap.replace.tile.alloc_class`, PTX ISA 9.5), which sets the allocation class
// alone.
enum class TmapField {
  GlobalAddress, Rank, BoxDim, GlobalDim, GlobalStride, ElementStride,
  ElemType, InterleaveLayout, SwizzleMode, SwizzleAtomicity, FillMode, AllocClass,
};
// The allocation class a replace sets (.alloc_small, .alloc_large, .alloc_same; PTX ISA 9.5). A .global_address replace with
// none sets Small (the ISA's 9.5 clarification); every other field leaves the class as it is.
enum class TmapAlloc : uint8_t { Unchanged, Small, Large };
struct OpTensormapReplace {
  TmapField field = TmapField::GlobalAddress;
  TmapAlloc alloc = TmapAlloc::Unchanged;
  Space space = Space::Generic;
  Addr addr;
  uint32_t ord = 0;
  Operand value;
  // global_stride in 16-byte units, as PTX before ISA 8.5 took it (see the
  // parser); bytes from 8.5 on.
  bool stride_in_16b = false;
};
// tensormap.query.alloc_class_large{.ss}.b1024 p, [addr] (PTX ISA 9.5): p is true when the map's allocation class is large.
struct OpTensormapQuery { Space space = Space::Generic; Addr addr; Reg dst; };
// tensormap.cp_fenceproxy: 128 bytes from shared to global memory, fenced
// for the tensor-map proxy.
struct OpTensormapCopy { Addr dst; Addr src; };
// st.async / red.async (sm_90): a store or reduction into shared memory of a
// block of the cluster that completes its bytes on an mbarrier there.
struct OpStAsync {
  bool red = false;
  AtomOp op = AtomOp::Add;   // red.async's operation
  Type ty;
  Addr addr;
  std::vector<Operand> srcs;
  Addr mbar;
};
// cp.async.bulk.commit_group / cp.async.bulk.wait_group[.read] N
struct OpBulkGroup { bool wait = false; uint32_t keep = 0; };
// FP8 pack/unpack. The conversions always move a *pair*: PTX has no scalar
// FP8 type, only e4m3x2/e5m2x2 occupying the low 16 bits of a register.
//   to_fp8   from f32: cvt.rn.satfinite.e4m3x2.f32   d, a, b   (a high, b low)
//   to_fp8   from f16: cvt.rn.satfinite.e4m3x2.f16x2 d, a
//   from_fp8 to   f16: cvt.rn.f16x2.e4m3x2           d, a
// cvt between a pair of narrow values packed in 16 bits (8 for e2m1x2) and two
// f32 sources or an f16x2/bf16x2 register (PTX ISA 9.7.10.24): fp8, the OCP
// MX fp6/fp4 types, ue8m0 scale factors and the s2f6 fixed-point type.
enum class NarrowFmt : uint8_t { E4M3, E5M2, E2M3, E3M2, E2M1, UE8M0, S2F6 };
struct OpCvtFp8 {
  NarrowFmt fmt = NarrowFmt::E4M3;
  bool e5m2 = false;        // fmt == E5M2, kept for the fp8 paths
  bool to_fp8 = true;       // direction: to the narrow type
  bool src_f32_pair = false;  // the two-source f32 form
  bool bf16 = false;        // the half side is bf16 rather than f16
  bool satfinite = false;
  bool relu = false;
  bool rz = false, rp = false;   // otherwise .rn
  bool scaled = false;      // .scaled::n2::ue8m0 with a scale-factor operand
  bool scaled_n1 = false;   // .scaled::n1::ue8m0: one factor (the low byte) divides both inputs
  bool pzo = false;         // .pzo: a -0.0 result is +0.0
  Reg dst;
  Operand a, b, sf;
};
// The SIMD video instructions: vadd4, vsub4, vabsdiff4, vmin4, vmax4, vavrg4
// and their 2-way halfword counterparts. Each treats a 32-bit register as four
// bytes (or two halves) and applies the operation lane by lane.
//
// The operand types decide the signedness of the *lanes*, not of the register:
// vabsdiff4.u32.s32.s32 compares signed bytes and produces unsigned ones, and
// reading them all as one 32-bit value gets every lane after the first wrong
// through borrow.
enum class VideoOp : uint8_t { Add, Sub, AbsDiff, Min, Max, Avrg, Shl, Shr, Mad, Set };
// The video instructions (PTX ISA 9.7.20): scalar (lanes = 1) vadd, vsub,
// vabsdiff, vmin, vmax, vshl, vshr, vmad and vset, and the 2- and 4-way SIMD
// vadd/vsub/vavrg/vabsdiff/vmin/vmax/vset.
struct OpVideo {
  VideoOp op = VideoOp::Add;
  uint32_t lanes = 1;                  // 1 (scalar), 2 (half-words) or 4 (bytes)
  bool a_signed = false, b_signed = false, d_signed = false;
  bool sat = false;
  // Scalar: the secondary operation with c (.add/.min/.max), or a merge into
  // c at `dsel`. SIMD: .add accumulates the masked lanes into c; otherwise
  // the masked lanes replace c's.
  enum class Sec : uint8_t { None, Add, Min, Max } sec = Sec::None;
  CmpOp cmp = CmpOp::Eq;               // vset
  bool shift_wrap = false;             // vshl/vshr: .wrap (else .clamp)
  bool po = false, neg_ab = false, neg_c = false;   // vmad
  uint8_t scale = 0;                   // vmad: 0, 7 (.shr7) or 15 (.shr15)
  // Scalar selectors: -1 none, 0-3 .b0-.b3, 4-5 .h0-.h1.
  int8_t asel = -1, bsel = -1, dsel = -1;
  // SIMD selectors: for each lane, which of a's and b's half-words (0-3) or
  // bytes (0-7) it reads; and which lanes the result writes (bit i: lane i).
  std::array<uint8_t, 4> asel_v{}, bsel_v{};
  uint8_t mask = 0;
  Reg dst;
  Operand a, b, c;
  bool has_c = false;
};
// copysign.f32/f64 d, a, b -- magnitude of b with the sign of a.
struct OpCopysign { Type ty; Reg dst; Operand a, b; };
// dp4a.{u32,s32}.{u32,s32} d, a, b, c -- four byte-wise products of a and b
// accumulated into c. Quantized inference leans on this heavily.
// dp4a, and dp2a (`two`): two 16-bit elements of a against the low (or,
// with `hi`, high) two bytes of b.
struct OpDp4a { bool a_signed = false; bool b_signed = false; bool two = false; bool hi = false; Reg dst; Operand a, b, c; };
// bmsk.{clamp,wrap}.b32 d, a, b -- a contiguous mask of b bits starting at a.
struct OpBmsk { bool wrap = false; Reg dst; Operand a, b; };
// Extended-precision arithmetic. PTX has a single per-thread condition-code
// carry bit: ".cc" writes it, and the "addc"/"subc"/"madc" opcodes read it.
// Compilers chain these to synthesise wider-than-native adds -- Numba builds
// 64-bit index arithmetic out of them.
struct OpIntBin {
  IntBinOp op = IntBinOp::Add;
  Type ty;
  Reg dst;
  Operand a, b;
  bool carry_in = false;   // addc/subc: add the carry bit into the result
  bool carry_out = false;  // .cc: leave the carry-out in the condition code
  bool sat = false;        // add/sub.sat.s32: clamp to the s32 range
};
struct OpMadLo {
  Type ty;
  Reg dst;
  Operand a, b, c;
  bool carry_in = false;
  bool carry_out = false;
};
struct OpMulWide { uint32_t src_bits = 32; bool is_signed = false; Reg dst; Operand a, b; };  // 32x32 -> 64
// .wide doubles the type of both the addend and the result, not the multiplicands.
struct OpMadWide { uint32_t src_bits = 32; bool is_signed = false; Reg dst; Operand a, b, c; };
// High half of a same-width multiply. Compilers emit these to turn integer
// division by a constant into a multiply, so they show up in ordinary code.
struct OpMulHi { Type ty; Reg dst; Operand a, b; };
struct OpMadHi { Type ty; Reg dst; Operand a, b, c; bool carry_in = false; bool carry_out = false; bool sat = false; };  // .sat: mad.hi.sat.s32 clamps the true sum
struct OpShf { bool left = false; bool wrap = false; Reg dst; Operand a, b, c; };  // funnel shift b:a
// PTX names an explicit rounding mode on float arithmetic. Unlike .approx,
// which only relaxes accuracy, these change the result -- quantization kernels
// depend on .rz truncating -- so they are carried through and applied.
// nan_propagate is min.NaN/max.NaN, which returns NaN when either operand is
// NaN. Plain min/max return the non-NaN operand, which is fmin/fmax's rule --
// the two disagree on exactly the inputs a numerically fragile kernel cares
// about, so the modifier cannot be dropped.
// .sat clamps the result to [0, 1] (a NaN to +0); min/max.xorsign.abs take
// the smaller/larger magnitude with the sign sign(a) ^ sign(b).
// round_explicit: a rounding modifier was written (.rn included), which rules
// out contracting the instruction into an fma (see contract.hpp).
// approx: div.approx.f32, documented as a * (1/b) -- the reciprocal the
// approximate one rcp.approx gives -- for |b| in [2^-126, 2^126], and 0 (NaN
// for an infinite a) for 2^126 < |b| < 2^128.
struct OpFloatBin { FRound round = FRound::Nearest; FloatBinOp op = FloatBinOp::Add; bool nan_propagate = false; Type ty; Reg dst; Operand a, b; bool sat = false; bool xorsign_abs = false; bool ftz = false; bool round_explicit = false; bool approx = false;
  // full: div.full.f32. ptxas makes it a * MUFU.RCP(b) with both operands scaled out of the ranges where the reciprocal would
  // overflow or flush; the engine follows that while the card's unit is modelled (VGPU_MUFU_EXACT), and divides exactly otherwise.
  bool full = false;
  // f64 only (set by mark_nan_order, src/ptx/contract.cpp): the card's choice among two NaN operands follows ptxas's operand order, not the
  // text's -- the operand defined LATER wins. True when `a` is the later one (the engines' rule is otherwise b's NaN first, then a's).
  bool nan_a_first = false; };
// neg_ab / neg_c negate the product / the addend: what a contracted sub
// becomes (c - a*b is fma(-a, b, c); a*b - c is fma(a, b, -c)).
struct OpFma { Type ty; Reg dst; Operand a, b, c; FRound round = FRound::Nearest; bool sat = false; bool ftz = false; bool neg_ab = false, neg_c = false;
  // f64 only (mark_nan_order): `a` is the later-defined multiplicand, so it is the one ptxas puts first in the card's NaN order (b, c, a) of
  // the engines' rule; the engines read the multiplicands exchanged.
  bool nan_swap_ab = false; };
// min / max of three f32 (PTX ISA 8.8, sm_100): d = min(a, b, c) or max(a, b, c), with .ftz flushing subnormal inputs, .abs taking
// every input's magnitude first, and .NaN giving the canonical NaN when any input is one (without it a NaN input loses).
struct OpFloatMinMax3 { bool is_min = false, nan_propagate = false, ftz = false, abs = false; Reg dst; Operand a, b, c; };
// Packed half2 SIMD: one 32-bit register holds two f16 lanes.
// Half-precision arithmetic. One node covers four shapes, because they differ
// only in how many 16-bit values a 32-bit register holds and how those bits
// decode: f16 and bf16 scalars occupy the low half, f16x2 and bf16x2 pack two.
// bf16 is not an f16 with a different bias -- it has f32's exponent range and
// a 7-bit mantissa -- so the flag selects a different decode, not a scale.
// The modifiers change results, so they are carried: the rounding mode, .ftz
// (subnormal f16 inputs and results to signed zero), .sat (clamp to [0, 1], a
// NaN to +0), .relu (a negative result to +0), and for min/max .NaN and
// .xorsign.abs.
struct HalfMods {
  FRound round = FRound::Nearest;
  bool ftz = false, sat = false, relu = false, nan_propagate = false, xorsign_abs = false;
  bool any() const { return round != FRound::Nearest || ftz || sat || relu || nan_propagate || xorsign_abs; }
};
struct OpF16x2Bin { FloatBinOp op = FloatBinOp::Add; bool bf16 = false; bool packed = true; Reg dst; Operand a, b; HalfMods mods{}; };
struct OpF16x2Fma { bool bf16 = false; bool packed = true; Reg dst; Operand a, b, c; HalfMods mods{}; };
// neg and abs on half types: both are a mask over the sign bits, which sits in
// the top bit of each 16-bit half for f16 and bf16 alike.
struct OpF16x2Neg { bool bf16 = false; bool packed = true; bool absolute = false; Reg dst; Operand src; bool ftz = false; };
// Packed single precision (sm_100+): add/sub/mul/fma.f32x2 on 64-bit registers
// holding two f32 lanes, the first in the low half. Each lane is an ordinary
// f32 operation, rounded as .rn/.rz/.rm/.rp asks, with .ftz applied.
// Mixed precision (PTX ISA 8.6, sm_100 and later): add/sub{.rnd}{.sat}.f32.{f16,bf16} d, a, c and fma{.rnd}{.sat}.f32.{f16,bf16}
// d, a, b, c. a (and b for fma) are 16-bit values in the low half of their registers, widened to f32 exactly; c and d are f32.
// One f32 add, sub or fma (product and sum unrounded), rounded once as `round` says. No .ftz: subnormals are kept. .sat clamps to
// [0, 1], a NaN to +0; without it a NaN result is the canonical 0x7fffffff. op is Add or Sub (unused when fma); for add/sub, b is a
// copy of c.
struct OpMixedF32 {
  FloatBinOp op = FloatBinOp::Add;
  bool fma = false, bf16 = false, sat = false;
  FRound round = FRound::Nearest;
  Reg dst;
  Operand a, b, c;
};
#define VGPU_PTX_HAS_MIXED_F32 1
struct OpF32x2 {
  FloatBinOp op = FloatBinOp::Add;
  bool fma = false, ftz = false;
  FRound round = FRound::Nearest;
  Reg dst;
  Operand a, b, c;
};

// Tensor-core MMA. A warp-collective operation: the 32 lanes jointly hold the
// matrices.
//
// PTX leaves the mapping of matrix elements to fragment registers unspecified,
// but real code reads and writes fragment elements one by one (`frag.x[i]`),
// and relies on what the hardware does: tiny-cuda-nn masks an accumulator with
// the elements of an A fragment, CUTLASS epilogues and many hand-written
// kernels do the same. So the layout here is the one an RTX 3060 (sm_86, the
// Turing-and-later one) shows for every shape and type (`wmma_hw_slot` below),
// measured with `nvcuda::wmma::load_matrix_sync` of a matrix whose element
// (row, col) holds its own index.
enum class MatLayout { Row, Col };
// The element type of the f16, bf16 and tf32 WMMA forms (the register count and the shape follow from it):
//   f16   m16n16k16, 8 registers -- an f16 A or B fragment lists its elements twice over
//   bf16  m16n16k16, 4 registers -- covers the matrix exactly once
//   tf32  m16n16k8,  4 registers
enum class WmmaElem : uint8_t { F16, BF16, TF32 };
// Every WMMA element type and shape (PTX ISA 9.7.16.4). Every fragment holds
// the logical matrix in the hardware's distribution over lanes and registers
// (`wmma_hw_slot`), the load applying the memory layout.
enum class WmmaType : uint8_t { F16, BF16, TF32, F32, F64, S8, U8, S4, U4, B1, S32 };
struct WmmaShape {
  uint32_t m = 16, n = 16, k = 16;
  bool operator==(const WmmaShape&) const = default;
};
inline uint32_t wmma_type_bits(WmmaType t) {
  switch (t) {
    case WmmaType::F16: case WmmaType::BF16: return 16;
    case WmmaType::F64: return 64;
    case WmmaType::S8: case WmmaType::U8: return 8;
    case WmmaType::S4: case WmmaType::U4: return 4;
    case WmmaType::B1: return 1;
    default: return 32;
  }
}
// The matrix a fragment holds ('a' is m x k, 'b' k x n, 'c'/'d' m x n) and the
// registers the ISA gives it: exactly enough for the matrix, except f16 A and
// B, which always take eight .f16x2 registers.
struct WmmaGeom {
  uint32_t rows = 0, cols = 0, bits = 0, reg_bits = 32, regs = 0;
  char frag = 'c';                // 'a', 'b' or 'c' ('d' is 'c')
  WmmaShape shape;
  WmmaType type = WmmaType::F32;
};
inline WmmaGeom wmma_geom(char frag, WmmaShape s, WmmaType t) {
  WmmaGeom g;
  g.frag = frag == 'd' ? 'c' : frag;
  g.shape = s;
  g.type = t;
  g.rows = frag == 'a' ? s.m : frag == 'b' ? s.k : s.m;
  g.cols = frag == 'a' ? s.k : frag == 'b' ? s.n : s.n;
  g.bits = wmma_type_bits(t);
  g.reg_bits = t == WmmaType::F64 ? 64 : 32;
  const uint64_t total = uint64_t{g.rows} * g.cols * g.bits;
  g.regs = static_cast<uint32_t>((total + uint64_t{32} * g.reg_bits - 1) / (uint64_t{32} * g.reg_bits));
  if (t == WmmaType::F16 && (frag == 'a' || frag == 'b')) g.regs = 8;
  return g;
}
// Which matrix element (row, column) the j-th element of a lane's fragment is
// (j counts elements, a register holding reg_bits / bits of them, the first in
// the low bits): the distribution an RTX 3060 shows for every shape and type,
// the one of the `mma.sync` fragments the tensor core takes. With g = lane / 4
// and t = lane % 4:
//   A, f16/bf16   rows 16*rb + g + 8*h, columns 8*kh + 2*t + e         (e: 0..1)
//                 listed rb, kh, h, e; m8n32k16 has the rows g only, and an f16
//                 fragment (8 registers) lists its elements twice over (m16: 8
//                 distinct, m8: 4, m32: 16)
//   A, s8/u8      rows 16*rb + g + 8*h, columns 4*t + e                (e: 0..3)
//   A, tf32       rows g + 8*h, columns 4*kh + t, listed kh, h
//   A, s4/u4      row g, columns 8*t + e;  b1: row g, columns 32*t + e;  f64: (g, t)
//   B, f16/bf16   rows 8*kh + 2*t + e, columns g + 8 * (the column block): n8
//                 one block, n16 listed nh, kh, e, n32 listed nb, kh, nh, e
//   B, s8/u8      rows 4*t + e, columns 8*nh + g, listed nh, e
//   B, tf32       rows 4*kh + t, columns 8*nh + g, listed nh, kh
//   B, s4/u4      rows 8*t + e, column g;  b1: rows 32*t + e, column g;  f64: (t, g)
//   C and D       m16n16: rows g + 8*h, columns 8*nh + 2*t + e, listed nh, h, e;
//                 m32n8: rows 8*rh + g, columns 2*t + e;  m8n32: rows 2*t + e,
//                 columns 8*ch + g;  m8n8: row g, columns 2*t + e
// (tests: nvidia/tests/e2e/wmma_fragment_layout.cu, which loads a matrix of
// indices through every one of these and compares with this table's rules.)
struct WmmaSlot {
  uint32_t row, col;
};
inline WmmaSlot wmma_hw_slot(char frag, WmmaShape s, WmmaType t, uint32_t lane, uint32_t j) {
  const uint32_t g = lane >> 2, q = lane & 3;
  const bool half = t == WmmaType::F16 || t == WmmaType::BF16;
  const bool byte = t == WmmaType::S8 || t == WmmaType::U8;
  if (frag == 'a') {
    if (half) {
      const uint32_t nb = s.m == 8 ? 4 : (s.m / 16) * 8, k = j % nb;
      if (s.m == 8) return {g, 8 * (k >> 1) + 2 * q + (k & 1)};
      return {16 * (k >> 3) + g + 8 * ((k >> 1) & 1), 8 * ((k >> 2) & 1) + 2 * q + (k & 1)};
    }
    if (byte) {
      const uint32_t nb = s.m == 8 ? 4 : (s.m / 16) * 8, k = j % nb;
      if (s.m == 8) return {g, 4 * q + k};
      return {16 * (k >> 3) + g + 8 * ((k >> 2) & 1), 4 * q + (k & 3)};
    }
    if (t == WmmaType::TF32) {
      const uint32_t k = j & 3;
      return {g + 8 * (k & 1), 4 * (k >> 1) + q};
    }
    if (t == WmmaType::S4 || t == WmmaType::U4) return {g, 8 * q + (j & 7)};
    if (t == WmmaType::B1) return {g, 32 * q + (j & 31)};
    return {g, q};   // f64 m8n8k4
  }
  if (frag == 'b') {
    if (half) {
      if (s.n == 8) {
        const uint32_t k = j & 3;
        return {8 * (k >> 1) + 2 * q + (k & 1), g};
      }
      if (s.n == 16) {
        const uint32_t k = j & 7;
        return {8 * ((k >> 1) & 1) + 2 * q + (k & 1), 8 * (k >> 2) + g};
      }
      const uint32_t k = j & 15;
      return {8 * ((k >> 2) & 1) + 2 * q + (k & 1), 16 * (k >> 3) + 8 * ((k >> 1) & 1) + g};
    }
    if (byte) {
      const uint32_t k = j % (s.n == 8 ? 4u : s.n == 16 ? 8u : 16u);
      return {4 * q + (k & 3), 8 * (k >> 2) + g};
    }
    if (t == WmmaType::TF32) {
      const uint32_t k = j & 3;
      return {4 * (k & 1) + q, 8 * (k >> 1) + g};
    }
    if (t == WmmaType::S4 || t == WmmaType::U4) return {8 * q + (j & 7), g};
    if (t == WmmaType::B1) return {32 * q + (j & 31), g};
    return {q, g};   // f64 m8n8k4
  }
  // The accumulator and the result.
  const uint32_t k = j & (s.m == 8 && s.n == 8 ? 1u : 7u);
  if (s.m == 8 && s.n == 8) return {g, 2 * q + k};
  if (s.m == 32) return {8 * (k >> 1) + g, 2 * q + (k & 1)};
  if (s.n == 32) return {2 * q + (k & 1), 8 * (k >> 1) + g};
  return {g + 8 * ((k >> 1) & 1), 8 * (k >> 2) + 2 * q + (k & 1)};
}
inline WmmaSlot wmma_slot(const WmmaGeom& g, uint32_t lane, uint32_t reg, uint32_t e) {
  return wmma_hw_slot(g.frag, g.shape, g.type, lane, reg * (g.reg_bits / g.bits) + e);
}
struct OpWmmaMma {
  WmmaElem elem = WmmaElem::F16;
  MatLayout alayout, blayout;
  std::vector<Reg> d, a, b, c;
  bool generic = false;
  WmmaShape shape;
  WmmaType atype = WmmaType::F16, btype = WmmaType::F16, ctype = WmmaType::F32, dtype = WmmaType::F32;
  bool satfinite = false;      // integer: clamp to the s32 range instead of wrapping
  bool b1_and = false;         // b1: .and.popc rather than .xor.popc
  FRound rnd = FRound::Nearest;  // f64
  bool any_wide = false;       // some fragment register is 64-bit (set by the parser)
};
// wmma.load.{a,b,c}.sync.aligned.<layout>.<shape>[.space].<type> {d...}, [addr], stride
//
// The fragment holds the logical matrix in the hardware's distribution over lanes and registers (wmma_hw_slot); the load applies
// the memory layout, so a .col fragment is the same logical matrix as a .row one loaded from the transposed memory.
struct OpWmmaLoad {
  enum class Which { A, B, C } which = Which::A;
  WmmaElem elem = WmmaElem::F16;
  MatLayout layout = MatLayout::Row;
  Space space = Space::Generic;
  bool generic = false;
  WmmaShape shape;
  WmmaType type = WmmaType::F16;
  bool f32 = false;         // the C fragment is f32; A and B are f16
  Addr addr;
  std::vector<Reg> dsts;
  Operand stride;
};
struct OpWmmaStore {
  MatLayout layout;
  Space space = Space::Generic;
  bool generic = false;
  WmmaShape shape;
  WmmaType type = WmmaType::F32;
  Addr addr;
  std::vector<Operand> src;
  Operand stride;
};
// setp.<cmp>[.<bop>].<type> p[|q], a, b[, [!]c]: with a boolean operation,
// p = (a cmp b) bop c, and the optional q = !(a cmp b) bop c.
struct OpSetp {
  CmpOp cmp = CmpOp::Eq;
  Type ty;
  Reg dst;
  Operand a, b;
  bool has_bop = false;
  PredBinOp bop = PredBinOp::And;
  Reg c;
  bool negate_c = false;
  bool has_q = false;
  Reg dst2;
  // setp.f16x2/.bf16x2: two comparisons, the low halves' into p and the high
  // halves' into q (measured).
  bool packed = false;
  bool ftz = false;   // f32 and f16: subnormal operands compare as signed zero
};
// set.<cmp>.<dtype>.<stype> d, a, b -- setp's sibling that writes a value
// instead of a predicate. The result depends on the destination type, not on
// the comparison: an integer d gets all-ones for true, a float d gets 1.0.
// Writing 1 into an integer d is the easy mistake, and it makes every use as a
// mask silently select one bit.
struct OpSet {
  CmpOp cmp = CmpOp::Eq;
  Type dty;         // destination type: decides true's encoding
  Type sty;         // source type: decides how a and b are compared
  bool packed = false;  // f16x2/bf16x2: two independent comparisons
  // set.{u32,s32}.f16x2: packed sources, and 0xffff in each half that
  // compares true (measured).
  bool packed_int_dst = false;
  bool ftz = false;   // as setp's
  Reg dst;
  Operand a, b;
  // set.<cmp>.<bop>...: the comparison combined with a predicate, as setp's.
  bool has_bop = false;
  PredBinOp bop = PredBinOp::And;
  Reg c;
  bool negate_c = false;
};
struct OpSelp { Type ty; Reg dst; Operand a, b; Reg pred; bool pred_negated = false; };
// and/or/xor.pred. Either source may be an immediate, which nvcc emits for
// a negation (`xor.pred %p2, %p1, -1`): non-zero is true in every lane.
// a_neg / b_neg: the source is written `!%p` (a negated predicate source).
struct OpPredBin { PredBinOp op = PredBinOp::And; Reg dst; Reg a, b; int8_t a_imm = -1, b_imm = -1; bool a_neg = false, b_neg = false; };
struct OpNotPred { Reg dst; Reg src; bool src_neg = false; };
// atom and red are the same instruction; red is the form that discards the
// old value. nvcc emits it whenever the result of an atomicAdd() is unused,
// which in a reduction or a histogram is every call, so a kernel full of
// atomics can easily contain no `atom` at all.
struct OpAtom {
  AtomOp op = AtomOp::Add; Space space = Space::Generic; Type ty; Reg dst; Addr addr; Operand b; Operand c;
  bool discards_result = false; bool packed_half = false;
  bool release = false;   // .release or .acq_rel: earlier writes are ordered before it (VGPU_WEAK_MEMORY)
  // .b128 (sm_90, exch and cas only): each 128-bit operand is a .b128
  // register's two 64-bit halves -- dst/b/c the low ones, these the high.
  bool b128 = false;
  Reg dst_hi;
  Operand b_hi, c_hi;
  // The vector forms (sm_90, PTX ISA 8.1): .v2/.v4 of .f32 (add), .v2/.v4/.v8
  // of .f16 or .bf16 and .v2/.v4 of .f16x2 or .bf16x2 (add, min, max). `vec`
  // is the register count (1 for every other atomic), `dsts` the destination
  // registers and `srcs` the operand registers, one per element; dst and b are
  // unused then. `ty` is the element type (a 32-bit word for f16x2/bf16x2, with
  // packed_half set). Each 32-bit word is updated atomically on its own; the
  // vector as a whole is not one atomic.
  uint8_t vec = 1;
  std::vector<Reg> dsts;
  std::vector<Operand> srcs;
};
// istypep.<texref|samplerref|surfref> p, a: whether a is an opaque variable of
// that type.
struct OpIsTypep { Reg dst; Operand src; };
// st.bulk{.weak}{.shared::cta} [a], size, 0 (sm_100): zero `size` bytes of
// shared memory.
struct OpStBulk { Addr addr; Operand size; bool shared = false; };
struct OpBra { size_t target = 0; std::string label; };  // target = instruction index
// brx.idx{.uni} index, tlist: an indirect branch. `tlist` names a list that
// a `.branchtargets` directive declared (what nvcc writes for a dense switch),
// and each lane goes to the entry its own `index` selects, so one warp can
// leave for several labels at once. `table` is the list's name, `labels` its
// entries, `targets` their instruction indices once resolved. An index past
// the end of the list is not defined by the ISA, and the interpreter refuses
// it by name rather than choosing a behaviour.
struct OpBrx {
  Operand a;                          // the index
  std::string table;
  std::vector<std::string> labels;
  std::vector<size_t> targets;
};
// bar.sync / barrier.sync / bar.arrive on one of the CTA's sixteen barriers,
// and bar.warp.sync (`warp`), which only reconverges the warp. With a count,
// the barrier completes when that many threads -- whole warps -- have
// arrived; without one, when every thread of the CTA that has not exited has.
struct OpBar {
  bool warp = false;
  bool arrive = false;   // arrive without waiting (bar.arrive)
  Operand id;            // 0..15
  bool have_count = false;
  Operand count;
};
// An instruction with nothing to do here: a memory fence, or a backoff hint.
// Distinct from OpBar because a fence is *not* a barrier -- mapping membar onto
// bar.sync made every fence wait for the whole block, which a kernel that
// fences on one warp's path would have hung on.
struct OpNop {};
// membar / fence. Executed as a host memory fence, because blocks run on
// several host threads and what one block wrote must be visible, in order,
// to another that synchronizes through memory rather than a barrier.
struct OpFence {};
// activemask.b32 d -- the mask of lanes of this warp currently executing. Warp
// algorithms use it as the membership for a following .sync operation.
struct OpActiveMask { Reg dst; };
// trap aborts the launch. CUDA reports it as an unspecified launch failure,
// and a kernel that reaches it has detected something it cannot continue past,
// so it must not be silently skipped. brkpt is the same instruction as far as
// a launch with no debugger attached is concerned: execution cannot continue
// past it, so it ends the kernel with the same kind of error, named as itself.
struct OpTrap { bool breakpoint = false; };

// Texture and surface access. The object is a 64-bit handle the host created,
// passed in as an ordinary kernel parameter; everything else about the fetch
// comes from the table it names (see exec/texture.hpp).
//
//   tex.<geom>.v4.<dtype>.<ctype>  {d0,d1,d2,d3}, [obj, {c0,...}]
//   suld.b.<geom>.<type>.<clamp>   {d0,...},      [obj, {x,y}]
//   sust.b.<geom>.<type>.<clamp>   [obj, {x,y}],  {s0,...}
//
// tex always writes four components even when the caller wants one -- the
// widest form is what ptxas emits regardless.
// A texture's geometry. The layered ones (a1d, a2d, acube) take a layer --
// or for acube a cubemap -- index as the first coordinate, an unsigned
// integer; cube and acube take a direction (s, t, r) that picks a face.
enum class TexGeom { D1, D2, D3, A1D, A2D, Cube, ACube };
struct OpTex {
  TexGeom geom = TexGeom::D1;
  uint32_t dims = 1;             // spatial coordinates: 1, 2 or 3 (3 for a cube's direction)
  Type dtype;                    // destination component type (f32, s32, u32)
  Type ctype;                    // coordinate type: f32 for sampled, s32 for fetch
  std::vector<Reg> dsts;         // always four
  Operand obj;                   // the texture object handle
  std::vector<Operand> coords;
  // .level: an explicit level of detail (of .ctype) after the coordinates.
  bool level = false;
  Operand lod;
  // tld4 (texture gather): the component 0..3 (r, g, b, a) whose four
  // bilinear-footprint texels are returned, or -1 for an ordinary fetch.
  int gather = -1;
  // `d|p`: the destination predicate (set when the texel is resident, which
  // is always, here: nothing is paged out), or kNoReg.
  Reg pred_dst;
  // The optional offset vector `e` (texels, -8..7, applied before the fetch)
  // and the depth-compare reference `f`.
  std::vector<Operand> offset;
  bool has_dref = false;
  Operand dref;
  // .grad: dPdx and dPdy, one operand per coordinate.
  bool grad = false;
  std::vector<Operand> ddx, ddy;
  // tex.v2.f16x2: two packed-half destinations instead of four components.
  bool f16x2 = false;
};
// suld/sust's out-of-range policy: fault, clamp to the nearest location, or
// read zero / drop the store.
enum SurfaceOob : uint8_t { kSurfTrap = 0, kSurfClamp = 1, kSurfZero = 2 };
struct OpSuld {
  uint32_t dims = 1;
  bool layered = false;          // .a1d/.a2d: coords are {layer, x[, y, ignored]}
  uint32_t bytes = 4;            // per component, from .b8/.b16/.b32/.b64
  std::vector<Reg> dsts;
  Operand obj;
  std::vector<Operand> coords;   // x is a *byte* offset, y and z are texel rows
  // Out-of-range policy (.trap, .clamp, .zero), as SurfaceOob below.
  uint8_t oob = 0;
};
struct OpSust {
  uint32_t dims = 1;
  bool layered = false;
  bool formatted = false;   // sust.p: srcs are values converted to the surface's format; x is in texels
  uint32_t bytes = 4;
  uint8_t oob = 0;
  Operand obj;
  std::vector<Operand> coords;
  std::vector<Operand> srcs;
};
// txq.{width,height,depth}.b32 d, [tex]  /  txq.level.{width,height,depth}.b32 d, [tex], lod
// The size of a texture object, or of one of its mipmap levels.
enum class TxqQuery : uint8_t { Width, Height, Depth };
struct OpTxq {
  Reg dst;
  Operand obj;                   // the texture object handle
  TxqQuery query = TxqQuery::Width;
  bool level = false;
  Operand lod;                   // .level: the level, unsigned
};
// bar.red.{and,or}.pred d, 0, p  /  bar.red.popc.u32 d, 0, p
// A barrier that also reduces a predicate across every thread in the block and
// gives all of them the result. Unlike bar.sync it produces a value, so it
// cannot complete until every warp has arrived.
enum class BarRedOp { And, Or, Popc };
// bar.red on barrier `id` (0..15). Without a count every thread of the CTA
// takes part, as __syncthreads_count/and/or do; with one, the barrier
// completes when that many threads -- whole warps -- have arrived, and only
// they share the answer.
struct OpBarRed {
  BarRedOp op = BarRedOp::And;
  Reg dst;
  Operand id;
  bool have_count = false;
  Operand count;
  Reg src;
  bool negate_src = false;
};
struct OpRet {};
// Call-sequence machinery (currently only the vprintf builtin is callable).
// A call slot's name as a small integer, one per distinct name in a module (intern_call_slots), so the interpreter
// finds a warp's slot without hashing a string. The ids are meaningful only inside the module they were made for:
// a caller and its callee are always in the same one.
inline constexpr uint32_t kNoSlot = 0xFFFFFFFFu;
struct OpDeclSlot { std::string name; uint32_t size = 0; uint32_t id = kNoSlot; };            // ".param .b64 param0;" in body
// A store into a call slot: one value, or a vector (st.param.v2/.v4) whose
// elements go to consecutive offsets.
struct OpStSlot { std::string slot; int64_t offset = 0; Type ty; std::vector<Operand> srcs; uint32_t id = kNoSlot; };
// cp.async.{ca,cg}.shared.global [dst], [src], cp-size{, src-size};
//
// A copy from global to shared that the *thread* does not wait on: it is
// issued, batched into a group with cp.async.commit_group, and awaited later
// with cp.async.wait_group N (at most N groups still outstanding) or
// cp.async.wait_all. This is what lets a tiled kernel fetch the next tile
// while computing on the current one, and it is the backbone of every modern
// attention and GEMM kernel.
//
// `src_size` is optional and may be smaller than the copy: the bytes past it
// are zero-filled rather than read, which is how kernels handle a tile that
// runs off the end of a tensor without a branch. `ignore_src`, a predicate in
// the same place, is the other spelling of that: true ignores the source and
// copies zeros, false copies all of it (PTX ISA 9.7.10.28.3.1).
struct OpCpAsync {
  uint32_t bytes = 16;                 // 4, 8 or 16
  Addr dst;                            // shared
  Addr src;                            // global
  bool have_src_size = false;
  Operand src_size;                    // bytes actually read; the rest is zeroed
  bool size_is_pred = false;           // (round 36 part C7, patch 0192) src_size is a predicate: true writes zeros, false copies
  bool have_ignore_src = false;
  Reg ignore_src;                      // a predicate: true reads nothing
};

// The group operations. These carry no data: what they do is order the copies
// above against the reads that consume them.
struct OpCpAsyncGroup {
  // MbarrierArrive is cp.async.mbarrier.arrive: instead of joining a numbered
  // group, the outstanding copies are made to complete and then an arrival is
  // signalled on an mbarrier. It is how an Ampere-style pipeline hands a
  // filled buffer to its consumer.
  enum class Kind { Commit, WaitGroup, WaitAll, MbarrierArrive } kind = Kind::Commit;
  uint32_t keep = 0;                   // wait_group N: leave at most N outstanding
  Addr bar;                            // MbarrierArrive: the barrier to signal
  bool noinc = false;                  // .noinc: do not add an arrival of our own
};

// A load from a call slot, one register or a vector of them.
struct OpLdSlot { std::string slot; int64_t offset = 0; Type ty; std::vector<Reg> dsts; uint32_t id = kNoSlot; };
// A call. `callee` names either a builtin (vprintf, __assertfail, malloc,
// free) or a device function defined in the same module, in which case
// `target` points at it. Not owning: a recursive function calls itself, and a
// shared_ptr there made it own itself, a cycle that leaked the whole module.
// The functions are owned by Module::funcs and by every kernel's
// module_funcs, so a callee outlives any kernel that can reach it.
struct EntryFn;
// A byte the interpreter fills in the first time it needs it, from several host threads at once (every writer stores
// the same value, so a relaxed atomic is all it takes); it copies like the plain byte it stands for.
struct LazyByte {
  mutable std::atomic<uint8_t> v{0};
  LazyByte() = default;
  // noexcept (an atomic load and store): without it a vector of Instr or of EntryFn copies its elements when it grows,
  // for an Instr holds one of these, and the variant and the vector holding it then copy too.
  LazyByte(const LazyByte& o) noexcept : v(o.v.load(std::memory_order_relaxed)) {}
  LazyByte& operator=(const LazyByte& o) noexcept {
    v.store(o.v.load(std::memory_order_relaxed), std::memory_order_relaxed);
    return *this;
  }
  uint8_t get() const { return v.load(std::memory_order_relaxed); }
  void set(uint8_t x) const { v.store(x, std::memory_order_relaxed); }
};
struct OpCall {
  std::string callee;
  std::string retval_slot;
  std::vector<std::string> param_slots;
  // The ids of retval_slot (kNoSlot when there is none) and of param_slots, by intern_call_slots.
  uint32_t retval_id = kNoSlot;
  std::vector<uint32_t> param_ids;
  const EntryFn* target = nullptr;  // null for the builtins
  // An indirect call through a function pointer: the callee is whatever
  // address this register holds, so it is resolved per execution rather than
  // at parse time.
  bool indirect = false;
  Reg target_reg;
  // Which of the interpreter's builtins `callee` names, worked out on the first execution (0: not yet).
  LazyByte klass;
};

// The packed integer forms of PTX ISA 8.0 and 9.2-9.4: add, sub, neg, min, max and set on a
// register of two 16-bit or four 8-bit lanes, signed or unsigned, each lane on its own.
// .sat clamps each lane to its range, .relu (min/max.s) clamps a negative result to 0, and set
// writes all ones to a lane whose comparison holds.
enum class PackedIntOp : uint8_t { Add, Sub, Neg, Min, Max, Set };
struct OpPackedInt {
  PackedIntOp kind = PackedIntOp::Add;
  uint32_t lane_bits = 8;
  bool is_signed = false, sat = false, relu = false;
  CmpOp cmp = CmpOp::Eq;
  Reg dst;
  Operand a, b;
};
// add, sub, mul and fma on four narrow floating-point values packed in a register (PTX ISA 9.4,
// "alternate floating point instructions", sm_100a and sm_103a): d = a + c, a - c, a * c or a * b + c,
// exact, then rounded to nearest-even into e5m2x4 or e4m3x4 (.satfinite clamps, and e4m3 otherwise
// overflows to NaN). a and b may be any of e5m2x4, e4m3x4, e3m2x4, e2m3x4, e2m1x4 (a 16-bit register
// of four nibbles), e2m1p4x4 (a nibble in the low half of each byte) and ue8m0x4.
enum class F8x4Op : uint8_t { Add, Sub, Mul, Fma };
struct F8x4Src { NarrowFmt fmt = NarrowFmt::E4M3; bool nibbles = false, padded_nibble = false; };
struct OpF8x4Arith {
  F8x4Op kind = F8x4Op::Add;
  NarrowFmt dfmt = NarrowFmt::E4M3;   // e5m2 or e4m3
  F8x4Src asrc, bsrc;                 // a's type; b's (mul's c, fma's b); add and sub's c is the destination type
  bool satfinite = false;
  Reg dst;
  Operand a, b, c;                    // add/sub: a, c in (a, b); mul: a, c in (a, b); fma: a, b, c
};
// spcompress.<elemsize>.<idxsize>.sp::2:4.xN {mdata}, {cdata}, {data}, spdesc
// (sm_107a): from every group of four elements of the dense `data`, the two the
// descriptor's selection picks, in index order, into `cdata`, with their
// indices in `mdata`. spdecompress goes back: each of `src` elements of
// `cdata` to the position `mdata` gives among `target`, the rest zero.
struct OpSpCompress {
  uint32_t elem_bits = 8, idx_bits = 2, num = 1;
  std::vector<Reg> mdata, cdata;
  std::vector<Operand> data;
  Operand spdesc;
};
struct OpSpDecompress {
  uint32_t elem_bits = 8, idx_bits = 2, num = 1, n_src = 2, n_target = 4;
  std::vector<Reg> data;
  std::vector<Operand> mdata, cdata;
};

// Host-library math (patch E6): the OpenCL.std functions computed by the C library. `ty` is the floating-point type
// of `a` (and `b` where the function takes a second floating-point operand) and of the result, f16, f32 or f64;
// Ilogb's result is a 32-bit integer; the integer operand of Ldexp and Pown is a 32-bit signed integer in `b`.
// Semantics and the determinism statement: include/vgpu/exec/libm.hpp. `ftz` (f32): subnormal operands and results
// to signed zero.
enum class LibmFn : uint8_t {
  Acos, Acosh, Asin, Asinh, Atan, Atan2, Atanh, Cbrt, Cos, Cosh, Erf, Erfc, Exp, Exp2, Exp10, Expm1, Fdim, Fmod, Hypot,
  Ilogb, Ldexp, Lgamma, Log, Log2, Log10, Log1p, Logb, Nextafter, Pow, Pown, Powr, Remainder, Sin, Sinh, Tan, Tanh,
  Tgamma,
  Round,   // halfway cases away from zero (OpenCL round); exact, so no libm accuracy is involved
};
inline constexpr unsigned kLibmFnCount = static_cast<unsigned>(LibmFn::Round) + 1;
struct OpLibm { LibmFn fn = LibmFn::Exp; Type ty; bool ftz = false; Reg dst; Operand a; Operand b; };

// Work-group collective (patch E8): every thread of the block contributes `a` and every thread gets the answer. It
// is a rendezvous like bar.red's: it completes when every live warp of the block has arrived, so it is a barrier too,
// and all the warps of the block must reach it. The combine is a sequential walk in increasing linear thread id
// (x fastest) over the threads that contribute, so a float result is the same on every run. Reduce: the reduction
// of all; InclusiveScan / ExclusiveScan: of the threads <= / < this one (the first thread's exclusive result is the
// identity of the operation); Broadcast: the value `a` of the thread whose linear id is `b` (the same for all
// threads; a value no thread contributed reads as zero). `op` and `ty` follow OpRedux (integers and f16/f32/f64).
enum class WgKind { Reduce, InclusiveScan, ExclusiveScan, Broadcast };
struct OpWgCollective { WgKind kind = WgKind::Reduce; ReduxOp op = ReduxOp::Add; Type ty; Reg dst; Operand a; Operand b; };

// A cooperative-matrix multiply-add over one warp, for a frontend whose matrices live in the lanes' registers (PantheonZE's
// SPV_KHR_cooperative_matrix lowering; PantheonSim's own PTX frontends do not make it). D = C + A * B on an M x K, K x N, M x N tile in one
// instruction instead of M * K sub-group shuffles and M * K * N / W multiply-adds.
//
// Where element (r, c) of a rows x cols matrix lives, for a warp of W lanes:
//   column rule   (cols % W == 0)        lane c % W, register r * (cols / W) + c / W
//   element rule  (otherwise, rows * cols % W == 0)   lane e % W, register e / W, with e = r * cols + c
// B, C and D must follow the column rule (N a multiple of W); A follows whichever applies to K. `a`, `b`, `c` and `d` are the registers
// of those layouts, in register order, one element in the low bits of each (halves and 8-bit integers in the low 16 / 8 bits of a 32-bit
// register). Every lane of the warp must be active (the instruction is convergent; a partial mask is a fault).
//
// The arithmetic is fixed, so the result does not depend on the host: every D element starts from its C element and takes the products in
// increasing k, one correctly rounded fused multiply-add each in f32 (float inputs: F16 and BF16 widen exactly; an F16 accumulator
// widens first and is rounded to nearest even once at the end) or one wrapping 32-bit multiply-add (integer inputs). NaN payloads and
// infinities follow the host's fma, not a card's. A card's tensor unit orders and rounds differently; this is the order of PantheonZE's
// per-instruction lowering, which this instruction replaces bit for bit.
enum class CoopElem : uint8_t { F16, BF16, F32, S8, U8, S16, U16, S32, U32 };
struct OpCoopMma {
  uint32_t m = 8, n = 16, k = 16;
  CoopElem a_type = CoopElem::F16, b_type = CoopElem::F16;   // F16, BF16 (the bits of a bfloat16), F32 or an integer type
  CoopElem c_type = CoopElem::F32;                           // the accumulator and result: F16 or F32 with float inputs, S32 or U32 with integers
  std::vector<Reg> d, a, b, c;
};
#define VGPU_PTX_HAS_COOP_MMA 1

using Op = std::variant<OpLd, OpSt, OpMov, OpMovPack, OpMovUnpack, OpCvta, OpCvt, OpNot, OpNeg, OpAbs, OpMath, OpBfe, OpBfi,
                        OpBrev, OpPopcClz, OpShfl, OpVote, OpPrmt, OpLop3, OpSlct, OpTestp, OpSad, OpMatch, OpMul24, OpSzext, OpFns, OpMbarrier, OpBfind, OpElect, OpIsSpacep, OpCvtFp8, OpVideo, OpCopysign, OpDp4a, OpBmsk, OpTrap, OpTex, OpTxq, OpSuld, OpSust, OpBarRed, OpMovPred, OpRedux, OpCvtF16x2, OpCvtTf32, OpCvtPack, OpLdMatrix, OpStMatrix, OpMma, OpWgmma, OpTcgen05, OpClc, OpClusterBarrier, OpBulkCopy, OpBulkGroup, OpIntBin, OpMadLo, OpMulWide, OpMadWide, OpMulHi, OpMadHi, OpShf, OpIsTypep, OpStBulk, OpStack,
                        OpFloatBin, OpFloatMinMax3, OpFma, OpF16x2Bin, OpF16x2Fma, OpF16x2Neg, OpF32x2, OpWmmaMma, OpWmmaLoad, OpWmmaStore, OpSetp, OpSet, OpSelp, OpPredBin, OpNotPred, OpAtom, OpBra, OpBrx, OpBar,
                        OpRet, OpDeclSlot, OpStSlot, OpLdSlot, OpCall, OpCpAsync, OpCpAsyncGroup, OpMovMatrix, OpNop, OpFence, OpActiveMask, OpMapa, OpGetCtaRank, OpStAsync, OpTensormapReplace, OpTensormapQuery, OpTensormapCopy, OpSpCompress, OpSpDecompress, OpPackedInt, OpF8x4Arith, OpLibm, OpWgCollective, OpCoopMma, OpMixedF32>;

// An instruction of the commonest, simplest forms, decoded once at parse time
// for the interpreter's inner loop. The general Instr is ~1 KB of variant and
// is decoded again at every execution (which alternative, which operand
// kinds, which modifiers); a MicroOp holds only what the arithmetic needs --
// register ids and immediates already resolved -- in 24 bytes, so a loop of
// them stays in cache and runs without any of that. It exists only for the
// forms the interpreter's fast paths already take (32-bit integer arithmetic
// and mad.lo, mov, setp, selp, not, shf, f32 arithmetic and fma, all on the narrow register
// file, no carry, no saturation, no rounding mode (f32 arithmetic may be .ftz, and an fma a contracted sub or .ftz); the 64-bit forms of the address arithmetic around
// memory accesses: integer arithmetic and setp on 64-bit registers, integer conversions, mul.wide; and
// 16-bit integer arithmetic, setp and mov (the result cut to 16 bits, as write_reg does), mul.hi, neg/abs, the conversion of a narrow integer to f32 or f64, 32-bit division, the 64-bit mov and the
// identity cvta; the kernel's start: the thread and block ids, the warp size, ld.param of a scalar, predicate logic;
// and, from round 9: popc/clz, add/sub/mad.lo with the carry bit (32-bit), shfl.sync and vote.sync, f64 add, sub, mul, div and
// fma to nearest (constants through EntryFn::micro_consts), mov of a 64-bit constant and of the halves of a 64-bit register,
// f64 setp, and the conversions of f32/f64 to 32/64-bit integers and between f32 and f64 to nearest);
// anything else has kind None and runs as it always did. build_micro() decides, and mirrors the
// conditions of Interpreter::fast_path exactly.
struct MicroOp {
  enum Kind : uint8_t { None = 0, Int32, MadLo32, Mov32, Setp32, Fma32, Float32, Selp32, Not32, Shf32, Bra,
                        Int64, Cvt, MulWide32, Setp64, MulHi32, Sign32, CvtI2F, Mov64, MovSreg, LdParam, PredBin,
                        NotPred, Int16, Setp16, Mov16, PopcClz32, Shfl32, Vote, CarryAddSub32, CarryMadLo32,
                        Float64, Fma64, MovImm64, CvtF2I, CvtF2F, Unpack64, Pack64,
                        // Decoded only under `vgpu-enterprise --mode turbo` (turbo patch 0028, docs/ergo-ptx.md); in simple mode these
                        // instructions keep kind None and run on the general path, as they always did.
                        Dp4a, Pack32, Unpack32, CvtF16 };
  enum Flags : uint8_t { kSigned = 1, kFloat = 2, kHasPred = 4, kPredNeg = 8, kLeft = 16, kWrap = 32,
                         kDstWide = 64, kFtz = 128 };
  Kind kind = None;
  uint8_t sub = 0;        // IntBinOp, FloatBinOp or CmpOp, by kind; Cvt, CvtI2F: the source's width in bits;
                          // Sign32: 1 for neg, 0 for abs; Fma32: bit 0 negates the product, bit 1 the addend;
                          // MovSreg: the Sreg (255: the warp size); LdParam: the bytes read; PredBin: PredBinOp;
                          // PopcClz32: 1 for popc, 0 for clz; Shfl32: ShflMode, plus 4 when it writes a predicate
                          // (its id in `pred`; such a shfl has no guard); Vote: VoteMode, plus 4 for a negated
                          // source and 8 for ballot; CarryAddSub32, CarryMadLo32: IntBinOp (add, sub) or 0, plus 64 for
                          // a carry in and 128 for a carry out; Float64: FloatBinOp; Fma64: bit 0 negates the product,
                          // bit 1 the addend; CvtF2I, CvtF2F: the Round
  uint8_t flags = 0;
  // Bit i set (0-2): source i is an immediate in src[i], else a register id. Bit 3 + i set: that register is in the
  // 64-bit file (Int64, Cvt, Setp64; an immediate there is the 32-bit value in src[i] sign-extended).
  uint8_t src_imm = 0;
  uint16_t opcode_id = 0;
  uint16_t pred = 0;      // the guard predicate's id, if kHasPred
  uint32_t dst = 0;       // destination register id (a predicate's, for Setp32 and Setp64)
  uint32_t src[3] = {0, 0, 0};   // Selp32: src[2] is the selecting predicate's id; Bra: src[0] the target;
                                 // Cvt: src[1] the destination's width in bits; LdParam: src[0] the parameter's
                                 // position, src[1] the offset in it; PredBin, NotPred: predicate ids (an immediate
                                 // 0 or 1 where src_imm says), NotPred's in src[0];
                                 // Shfl32: src[0..2] the value, the lane
                                 // operand and the clamp/segment operand; Vote: src[0] the source predicate's id;
                                 // Float64, Fma64, MovImm64: a source is a 64-bit register (src_imm bit 3+i) or, where
                                 // src_imm bit i says, the index of a constant in EntryFn::micro_consts;
                                 // CvtF2I, CvtF2F: src[0] the source register (src_imm bit 3: in the 64-bit file),
                                 // src[1] the destination's width in bits (kSigned: a signed integer; kDstWide);
                                 // Unpack64: src[0] the 64-bit register, dst and src[1] the low and high halves' registers
                                 // (kNoReg: unused); Pack64: src[0], src[1] the halves, dst the 64-bit register;
                                 // Dp4a: src[0..2] are a, b and c, sub bit 0 a signed, bit 1 b signed;
                                 // Pack32: mov.b32 d, {lo, hi} of two 16-bit halves in src[0], src[1];
                                 // Unpack32: mov.b32 {lo, hi}, r: src[0] the register, dst and src[1] the halves' registers
                                 // (kNoReg: unused); CvtF16: cvt.f32.f16, src[0] the register
};
static_assert(sizeof(MicroOp) == 24, "keep MicroOp small");

struct Instr {
  size_t line = 0;                 // source line, for diagnostics
  bool has_pred = false;           // @%p / @!%p guard
  bool pred_negated = false;
  Reg pred;
  Op op;
  std::string text;                // original source text, for diagnostics
  // The base mnemonic, interned at parse time: "add" for add.cc.u32, "ld" for
  // ld.global.nc.f32. Counting by this gives a per-opcode histogram, which is
  // finer than the nine instruction classes and is what a profiler's
  // instruction mix actually looks like. Interned rather than stored as a
  // string because it is read once per executed instruction.
  uint16_t opcode_id = 0;
};

// The opcode table the ids index. Grown at parse time and never shrunk, so an
// id stays valid for the life of the process.
uint16_t intern_opcode(const std::string& mnemonic);
const std::vector<std::string>& opcode_names();

// Decodes fn.body into fn.micro. Pure function of the body.
struct EntryFn;
void build_micro(EntryFn& fn);
// Fills EntryFn::order (see there).
void build_order(EntryFn& fn);

// Numbers every call slot name of the module (the slots the instructions use and the callees' parameter and return
// names) and stores the numbers in the instructions and functions. Run once after parsing.
struct Module;
void intern_call_slots(Module& m);

struct ParamDecl {
  std::string name;
  Type ty;
  uint32_t size = 0;   // bytes; scalars: ty.bytes(), aggregates: array size
  uint32_t align = 0;  // 0 = natural (size for scalars)
  // A pointer to work-group memory whose size the launch chooses (a SPIR-V
  // Workgroup pointer kernel argument, OpenCL's __local). The launch supplies
  // the argument as the number of bytes wanted, a little-endian integer filling
  // `size` bytes; before the kernel runs the engine reserves that much shared
  // memory after the block's static and dynamic bytes (16-byte aligned) and
  // replaces the argument with the reservation's offset in the block's shared
  // window, which is what a `.shared` address is. `size` is 4 or 8.
  bool local_mem = false;
};

// A function-local .local depot (per-thread stack memory).
struct LocalDecl {
  std::string name;
  uint32_t size = 0;
  uint32_t align = 8;
  uint32_t offset = 0;  // within the per-thread local frame
};

// A .shared variable (per-block memory). `dynamic` marks the
// "extern .shared .b8 name[]" form whose size comes from the launch config.
struct SharedDecl {
  std::string name;
  uint32_t size = 0;
  uint32_t align = 8;
  uint32_t offset = 0;  // within the per-block shared frame
  bool dynamic = false;
};

struct EntryFn {
  std::string name;
  // A .func rather than a .entry: called from a kernel instead of launched.
  // Its parameters and return value are call slots, not a launch parameter
  // buffer, because each lane passes its own arguments.
  bool is_device_func = false;
  std::vector<std::string> param_slot_names;   // in signature order
  std::vector<uint32_t> param_slot_bytes;      // byte size of each, structs included
  std::string retval_slot_name;                // empty when it returns void
  std::vector<uint32_t> param_slot_ids;        // param_slot_names and retval_slot_name as intern_call_slots numbers
  uint32_t retval_slot_id = kNoSlot;
  uint32_t retval_bytes = 0;
  // Every device function in the module, in definition order. An indirect call
  // carries an address, and the address is the index -- see kFuncVaBase.
  std::vector<std::shared_ptr<const EntryFn>> module_funcs;
  // The names of the module's kernels. Only used to tell "you took the address
  // of a kernel" apart from "you named something that does not exist", which
  // are the same error message otherwise and point at very different problems.
  std::vector<std::string> module_entry_names;
  std::vector<ParamDecl> params;
  std::vector<Instr> body;
  // body[i] decoded for the fast paths (see MicroOp); empty, or the same length
  // as body. Filled at the end of parsing by build_micro().
  std::vector<MicroOp> micro;
  // The 64-bit constants the MicroOps of f64 arithmetic and mov name by position.
  std::vector<uint64_t> micro_consts;
  // The order paths of a diverged warp run in, when the body's own order is not one that works: lowest pc first only reconverges a warp if
  // every forward branch goes to a higher pc, and a compiler may put a block that the loop's latch jumps to before the loop (LLVM's NVPTX
  // does). Then order[pc] is pc's place in a reverse post-order of the control-flow graph, without the back edges, or, when a loop has two
  // entries, in the graph's weak topological order (see build_order). Empty when the body is
  // already in such an order, which is the usual case.
  std::vector<uint32_t> order;
  std::map<std::string, Type> reg_decls;      // declared virtual registers
  // Dense register numbering used by the interpreter's flat register file.
  std::map<std::string, uint32_t> reg_ids;
  std::map<std::string, bool> reg_wide;   // name -> lives in the 64-bit file
  uint32_t num_regs = 0;                  // ids are dense within each file
  uint32_t num_regs32 = 0;
  uint32_t num_regs64 = 0;
  std::map<std::string, LocalDecl> locals;    // .local depots
  // The names this function's body mentions that are module-scope .shared
  // variables or functions: what decides which module .shared a kernel is
  // charged for (see parse()). Filled while parsing, trimmed afterwards.
  std::set<std::string> words_seen;
  uint32_t local_frame_size = 0;              // total per-thread local bytes
  // Launch bounds from __launch_bounds__. `.maxntid` caps the block size the
  // kernel was compiled for and `.reqntid` fixes it exactly; exceeding either
  // is a launch failure on hardware, so both are enforced.
  std::array<uint32_t, 3> max_ntid{0, 0, 0};
  std::array<uint32_t, 3> req_ntid{0, 0, 0};
  // The number of warps (sub-groups) the block must have, ceil(threads / warp
  // width): SPIR-V's SubgroupsPerWorkgroup execution mode. Zero: not required.
  // A launch whose block makes another count is refused, as a .reqntid one is.
  uint32_t req_subgroups = 0;
  uint32_t min_ctas_per_sm = 0;
  uint32_t max_nreg = 0;   // .maxnreg: a register ceiling ptxas must meet
  // .reqnctapercluster: the cluster shape in CTAs the kernel was compiled for
  // (__cluster_dims__). Zero means the kernel names no cluster shape.
  // .explicitcluster says the kernel must be launched with one.
  std::array<uint32_t, 3> req_cluster{0, 0, 0};
  bool explicit_cluster = false;
  // Memoized register analysis. Held here rather than in a pointer-keyed
  // side table: a freed module's address can be reused by the next one, and
  // such a cache then hands back another kernel's register count.
  mutable bool regs_analyzed = false;
  mutable uint32_t cached_regs_per_thread = 0;
  mutable uint32_t cached_pred_regs = 0;
  mutable uint32_t cached_peak_live = 0;
  std::map<std::string, SharedDecl> shared;   // .shared variables (per block)
  uint32_t static_shared_size = 0;            // statically declared shared bytes
  bool uses_dynamic_shared = false;
  // Reads a %reserved_smem_offset_* register, so the block needs the driver's
  // reserved shared memory behind its own.
  bool reads_reserved_smem = false;
  // Where dynamic shared memory begins: above the static allocations,
  // rounded up to the largest alignment an extern .shared declaration asks
  // for. Equal to static_shared_size when nothing asks for more.
  uint32_t dynamic_shared_offset = 0;
  // A kernel loaded from a cubin rather than PTX: its SASS, which the launch
  // runs instead of `body` (empty then). See nvidia/docs/sass.md.
  std::shared_ptr<const sass::Module> sass;
  // The images of the kernel's module that the host GPU could run (VGPU_HOST_GPU=turbo only; null otherwise, and for a module built without an image).
  // The card is given one of these for the card's own architecture, whatever the simulated profile's is (vgpu/host_gpu_source.hpp).
  std::shared_ptr<const hostgpu::CardSource> card;
  ModKey uid;   // (patch 0193)
  // What the kernel's loops poll global memory with (vgpu/exec/lockstep.hpp): -1 not yet
  // looked at, else 0 (nothing), 1 (loads), 2 (atomics) or 3 (both). Memoized here, as the register analysis is, and copyable so that the
  // function still is.
  struct PollsFlag {
    mutable std::atomic<int8_t> v{-1};
    PollsFlag() = default;
    PollsFlag(const PollsFlag& o) noexcept : v(o.v.load()) {}
    PollsFlag& operator=(const PollsFlag& o) noexcept {
      v.store(o.v.load());
      return *this;
    }
  } polls, polls_reach;   // the body's own loops; and with the functions it calls
  // Whether a launch of it may run on trial under VGPU_PTX_EXACT (src/exec/interpreter.cpp, plain_for_trial): 0 not yet looked at,
  // 1 yes, 2 no (atomics, the interpreter's own calls, textures, ...).
  LazyByte exact_trial;
};
// Growing a vector of these moves them (a copy of each would be a copy of a whole function's tables).
static_assert(std::is_nothrow_move_constructible_v<Instr>, "an Instr must move without throwing");
static_assert(std::is_nothrow_move_constructible_v<EntryFn>, "an EntryFn must move without throwing");

// A module-scope .global/.const variable, materialized into device memory at
// module load.
struct GlobalVar {
  std::string name;
  uint32_t align = 1;
  uint64_t size = 0;
  std::vector<uint8_t> init;  // empty or size bytes
  // ".attribute(.managed)": a __managed__ variable. The module gives it device
  // memory like any other global; the runtime, which registers the variable
  // with the host, moves it to memory the host shares (Device::rebind_global).
  bool managed = false;
  // A .const variable (__constant__): module constant memory, which cudaFuncGetAttributes counts as
  // constSizeBytes. Everything else is a .global.
  bool is_const = false;
  // Declared ".extern .global" (or ".const") and, so far, defined nowhere in the module. A whole-program module has nothing to resolve it
  // against, and NVIDIA's driver then drops the qualifier and gives it a zero-initialised definition of that size, which
  // cuModuleGetGlobal returns and the host may write (PoCL's _global_offset_x relies on that). The parser drops this entry when the
  // module defines the name itself.
  bool extern_decl = false;
  // Defined with a linkage qualifier (.visible, .weak or .common) in front, so another module may resolve a reference to it. An .extern
  // declaration cannot be resolved by one without ('.extern variable cannot be resolved by a .static'), which the parser refuses.
  bool linkage = false;
  // A pointer-valued global can be initialised with another symbol's address
  // ("= my_array;"), and an array of them with a list ("= {f, g, h};") -- a
  // table of function pointers is exactly that. Addresses are not known until
  // the module is loaded, so the names are carried here with the byte offset
  // each one belongs at, and resolved then.
  struct SymbolInit {
    uint64_t offset = 0;
    std::string name;
  };
  std::vector<SymbolInit> init_symbols;
};

struct Module {
  std::string version;       // ".version 9.0"
  std::string target;        // ".target sm_86"
  uint32_t address_size = 64;
  std::vector<EntryFn> entries;
  std::vector<GlobalVar> globals;
  // ".extern .global|.const x[];" declarations (no size) of names the module does not define. Whole-program loading refuses them
  // ('Unresolved extern variable'); linking another module in is what would define them, so the parser only records them.
  std::vector<std::string> unresolved_externs;
  // Device functions, by definition order. Kept as shared_ptr so a kernel's
  // module_funcs can hold them without caring how the module is copied or moved.
  std::vector<std::shared_ptr<EntryFn>> funcs;
  std::vector<SharedDecl> module_shared;  // module-scope .shared variables

  const EntryFn* find_entry(const std::string& name) const {
    for (const auto& e : entries)
      if (e.name == name) return &e;
    return nullptr;
  }
};

}  // namespace vgpu::ptx
