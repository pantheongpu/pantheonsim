// The numeric lane kernels of both engines, with one implementation per host
// instruction-set level and a runtime choice between them.
//
// The build is baseline x86-64 (no -m flags anywhere), so a kernel that wants
// AVX2, FMA or F16C is compiled twice: once for the baseline and once under a
// target pragma, and the choice is made once, when the first kernel is asked
// for, from __builtin_cpu_supports. (Not target_clones/IFUNC: the resolver runs
// before main, and under ThreadSanitizer it runs before the sanitizer's runtime
// is up -- see src/exec/interpreter.cpp, wmma_tile.)
//
// The one rule for a kernel: every level gives the same bits as the scalar
// code it replaces, for every input. Floating-point products are rounded and
// then summed (never fused) where the card does that, and fused only where the
// operation is a fused multiply-add. tests/unit/test_simd.cpp runs each kernel
// at every level the CPU has against a plain scalar reference.
//
// VGPU_SIMD=off turns the kernels off in the engines (they keep their scalar
// code); VGPU_SIMD=base|avx2 caps the level (default: the best the CPU has); the
// baseline kernels are always compiled in, so base is the reference the other
// levels are checked against and the escape hatch if a host misbehaves.
//
// A third level, Avx512 (AVX-512 F/BW/DQ/VL and VNNI), is the Avx2 table with the
// three tile kernels replaced by 512-bit forms (src/simd/kernels512.inc). It is
// chosen by default on a host that has them, and with VGPU_SIMD=avx512 (VGPU_SIMD=avx2
// or base keeps the 256-bit or the baseline kernels; see kAvx512Default in
// simd.cpp); level() still names the
// instruction-set family of the lane kernels (Base or Avx2), and kernels().level
// the table in use.
#pragma once

// A four-element shuffle of two vectors by a constant mask, in GCC's and in clang's spelling (the same lanes: clang has no
// __builtin_shuffle). VGPU_SHUFFLE4(a, b, V4i, i0, i1, i2, i3), V4i being GCC's four-int vector type the mask would have.
#if defined(__clang__)
#define VGPU_SHUFFLE4(a, b, MaskType, i0, i1, i2, i3) __builtin_shufflevector(a, b, i0, i1, i2, i3)
#else
#define VGPU_SHUFFLE4(a, b, MaskType, i0, i1, i2, i3) __builtin_shuffle(a, b, (MaskType){i0, i1, i2, i3})
#endif

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace vgpu::exec::memcount {
struct BankMemo;
}
namespace vgpu::simd {
namespace memcount = ::vgpu::exec::memcount;

enum class Level : int { Base = 0, Avx2 = 1, Avx512 = 2 };   // Avx2 = AVX2 + FMA + F16C; Avx512 = that and AVX-512 F/BW/DQ/VL/VNNI
inline constexpr int kLevels = 3;


// The F16C check (the conversions against the scalar ones, every half and a spread of floats; a host that fails it
// gets the baseline for the four kernels that use F16C and AVX2 for the rest) is made on the first use of one of those
// kernels, once, whatever the number of threads asking -- not when the library loads, where it cost 0.4 ms a process.
// kernels_for(Level::Avx2) makes it too.
enum class F16cState { Unchecked, Agrees, Disagrees };
F16cState f16c_state();
namespace testing {
// Back to Unchecked, for a test of the first use; not for use while another thread runs a kernel.
void reset_f16c_check();
// How many times the check has run since the process started or reset_f16c_check.
int f16c_checks_run();
}  // namespace testing

const char* level_name(Level l);
// Whether this host can run `l` (Base always).
bool supported(Level l);
// The instruction-set family of the lane kernels in use: the best of Base and Avx2 the host supports, capped by VGPU_SIMD (an Avx512 table is built on
// the Avx2 one, so this stays Avx2 under it; kernels().level says which table runs).
Level level();

enum class IntCmp : unsigned { Eq, Ne, Lt, Le, Gt, Ge };
enum class IntBin : unsigned { Add, Sub, Mul, And, Or, Xor, Min, Max, Shl, Shr };

struct Kernels {
  Level level;
  // binary16 -> binary32 (exact) and binary32 -> binary16 (to nearest even),
  // n elements, bit for bit what vgpu::simd::f16_to_f32_bits / f32_to_f16_bits
  // (simd/fp16.hpp) give.
  void (*f16_to_f32)(const uint16_t* in, float* out, size_t n);
  void (*f32_to_f16)(const float* in, uint16_t* out, size_t n);

  // The 32 lanes of one warp, r[l] from a[l], b[l], c[l]. r may not alias the sources (they may alias each other).
  // iadd3: a + b + c + add (wrapping). imad: a * b + c (low 32 bits). lop3: the three-input logic function whose
  // truth table is `lut` (bit 4a + 2b + c). ffma/fadd/fmul: the f32 operation on the bits, a fused multiply-add
  // for ffma (one rounding), the sum or product rounded to nearest even, a NaN result the canonical 0x7fffffff.
  void (*iadd3)(uint32_t* r, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t add);
  void (*imad)(uint32_t* r, const uint32_t* a, const uint32_t* b, const uint32_t* c);
  void (*lop3)(uint32_t* r, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t lut);
  void (*ffma)(uint32_t* r, const uint32_t* a, const uint32_t* b, const uint32_t* c);
  void (*fadd)(uint32_t* r, const uint32_t* a, const uint32_t* b);
  void (*fmul)(uint32_t* r, const uint32_t* a, const uint32_t* b);

  // Masked forms over n lanes (a multiple of 8, at most 64), writing only the lanes whose bit of `mask` is set; the
  // others of d keep their value, and d may be one of the sources. ffma_m: as ffma. hfma2_m: each 32-bit lane is
  // two binary16 halves (`halves` = 2) or one in the low half (1; the high half of the result is then zero); each
  // half is the double-precision fused multiply-add of its three inputs rounded once to binary16 (a NaN the canonical
  // 0x7fff) -- the PTX interpreter's fma.rn.f16x2, whose rounding is that of the double, not of an exact fused op.
  void (*ffma_m)(uint32_t* d, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint64_t mask, unsigned n);
  void (*hfma2_m)(uint32_t* d, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint64_t mask, unsigned n,
                  unsigned halves);
  // 32-bit integer lanes over n lanes (a multiple of 32, at most 64). icmp_mask: bit l of the result is `a[l] cmp b[l]`
  // for cmp in {Eq, Ne, Lt, Le, Gt, Ge} (IntCmp), signed or unsigned. ibin_m: d[l] = a[l] op b[l] for the lanes of
  // `mask` (the others keep their value; d may be a source): wrapping add/sub/mul, and/or/xor, min/max, and
  // shl/shr where a count of 32 or more shifts every bit out (a signed shr then fills with the sign), as PTX defines
  // them. imad_m: a * b + c, wrapping.
  uint64_t (*icmp_mask)(unsigned cmp, bool sgn, const uint32_t* a, const uint32_t* b, unsigned n);
  void (*ibin_m)(unsigned op, bool sgn, uint32_t* d, const uint32_t* a, const uint32_t* b, uint64_t mask, unsigned n);
  void (*imad_m)(uint32_t* d, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint64_t mask, unsigned n);

  // binary64 lanes held as the SASS executor holds them, a register pair: the low words of 32 lanes and the high
  // words. kind 0: a + b, 1: a * b, 2: fma(a, b, c), all to nearest even (c is unused for 0 and 1). mods: bit 2i is
  // |source i|, bit 2i + 1 is -source i (the absolute value first). Writes only the lanes of `mask` (the others keep
  // their value; d may be a source); a NaN result is whatever the host gives.
  void (*dop_m)(unsigned kind, unsigned mods, uint32_t* dlo, uint32_t* dhi, const uint32_t* alo, const uint32_t* ahi,
                const uint32_t* blo, const uint32_t* bhi, const uint32_t* clo, const uint32_t* chi, uint32_t mask);

  // binary64 -> binary16 to nearest even in one rounding, a NaN the canonical 0x7fff.
  void (*f64_to_f16_canon)(const double* in, uint16_t* out, size_t n);

  // One warp's mma.m16n8kK of f16, bf16 or tf32 operands with a float or half
  // accumulator, on the registers as the warp holds them: register r of a
  // fragment is the 32 words at x + 32 * r. kind 0 = f16, 1 = bf16, 2 = tf32;
  // K a multiple of 8 (4 for tf32). a has K / (2 * per_reg) registers, b
  // K / (4 * per_reg) (per_reg = 2, tf32 1), c and out 4 registers (acc_f16:
  // 2); c may be null for a zero accumulator. D = C + A x B, each element
  // summed in k order from C, each product rounded to f32 and each sum
  // rounded to f32 (never fused), a NaN result the canonical 0x7fffffff (f16
  // accumulator: 0x7fff), exactly as the SASS executor's general form
  // computes it. `out` may not alias the inputs. With bit 4 of `kind` set (16 + kind) the sum is an RTX 3060's tensor-core
  // sum instead (vgpu/exec/tc_ampere.hpp): chunks of 8 products (4 for tf32) with the accumulator, truncated; with bit 5 (32 + kind) an
  // H100's (chunks of 16, cut one bit lower); with bit 6 (64 + kind) a V100's (chunks of 4, cut one bit coarser than the RTX 3060's). tc86::kernel_kind_bits gives the bits for a device.
  void (*hmma)(unsigned kind, unsigned K, bool acc_f16, const uint32_t* a, const uint32_t* b,
               const uint32_t* c, uint32_t* out);

  // The wider integer forms of the SASS executor's plain-form ALU path, 32 lanes each (r, rlo and rhi may not alias the
  // sources).
  //  blend_m: d[l] = r[l] for the lanes whose bit of `mask` is set; the others of d keep their value.
  //  iadd3x: r[l] = a + b + c + add + bit l of cin_a + bit l of cin_b, wrapping; bit l of *ge1 is whether that sum
  //    (taken in 64 bits) reached 2^32, bit l of *ge2 whether it reached 2 * 2^32 (IADD3's two carry-out predicates).
  //  imad_wide: the 64-bit register pair (rlo, rhi) = a * b + (clo, chi) + bit l of cin, the product of the 32-bit
  //    operands signed (`sgn`) or unsigned, the sum modulo 2^64; bit l of *carry_out is the carry out of that 64-bit sum.
  //  shf: SASS's funnel shift of (top:lo) by n: type 0 S64, 1 U64, 2 S32, 3 U32; the count n is taken modulo the width
  //    (`wrap`, 64 for the 64-bit types, else 32) or limited to it; a left shift (`right` false) shifts in zeros, a right
  //    shift of a signed type the sign (the count limited to 63); r is the high word of the result if `hi`, else the low.
  void (*blend_m)(uint32_t* d, const uint32_t* r, uint32_t mask);
  void (*iadd3x)(uint32_t* r, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t add, uint32_t cin_a,
                 uint32_t cin_b, uint32_t* ge1, uint32_t* ge2);
  void (*imad_wide)(uint32_t* rlo, uint32_t* rhi, const uint32_t* a, const uint32_t* b, const uint32_t* clo,
                    const uint32_t* chi, bool sgn, uint32_t cin, uint32_t* carry_out);
  void (*shf)(uint32_t* r, const uint32_t* lo, const uint32_t* n, const uint32_t* top, unsigned type, bool wrap,
              bool right, bool hi);
  //  lane_unary: r[l] from a[l], by `kind`: 0 the number of set bits, 1 the bits in reverse order, 2 + (sgn ? 1 : 0) +
  //    (sh ? 2 : 0) SASS's FLO: the index of the highest set bit (of the complement for a negative value if `sgn`; all
  //    ones if there is none), or if `sh` that index counted from bit 31 (31 - index; all ones stays).
  void (*lane_unary)(unsigned kind, uint32_t* r, const uint32_t* a);

  // The f32 forms of the SASS executor that carry a flush or a saturation (32 lanes, r may not alias the sources).
  //  ffma_x, fadd_x, fmul_x: ffma/fadd/fmul with `flags` bit 0: a subnormal input, and then a subnormal result, becomes the
  //    zero of its sign; bit 1: the result is clamped to [0, 1] (a NaN gives 0, -0 stays -0) after the flush. A NaN result is
  //    the canonical 0x7fffffff.
  //  fcmp_mask: bit l is SASS's float comparison `cmp` (0 F, 1 LT, 2 EQ, 3 LE, 4 GT, 5 NE, 6 GE, 7 NUM, 8 NAN, 9 LTU, 10 EQU,
  //    11 LEU, 12 GTU, 13 NEU, 14 GEU, 15 T; the ordered ones false when either side is NaN, the U ones true) of a[l] and b[l], the
  //    inputs flushed first if `ftz`.
  //  mufu: MUFU.RCP (kind 4: 1/x), .RSQ (5: 1/sqrt x), .SQRT (8): in double, rounded once to float, the input flushed
  //    first and the result after; a NaN is whatever the host's division or root gives (the executor's own scalar code).
  //  i2f: a 32-bit integer (signed if `sgn`) to f32, to nearest even.
  //  f2i: f32 (flushed first if `ftz`) rounded to an integer (`rnd` 0 to nearest even, 1 down, 2 up, else towards zero) and
  //    clamped to the 32-bit signed or unsigned range; a NaN gives 0.
  //  fmnmx: lane l is min(a, b) if bit l of `min_mask` is set, else max(a, b), the operands flushed first if `ftz`; a NaN
  //    loses (the other operand is the answer, b if both are NaN), of two zeros the minimum is the one with a sign (a's, else b)
  //    and the maximum the other; with `nan`, a NaN operand gives the canonical NaN.
  void (*ffma_x)(uint32_t* r, const uint32_t* a, const uint32_t* b, const uint32_t* c, unsigned flags);
  void (*fadd_x)(uint32_t* r, const uint32_t* a, const uint32_t* b, unsigned flags);
  void (*fmul_x)(uint32_t* r, const uint32_t* a, const uint32_t* b, unsigned flags);
  uint32_t (*fcmp_mask)(unsigned cmp, bool ftz, const uint32_t* a, const uint32_t* b);
  void (*mufu)(unsigned kind, uint32_t* r, const uint32_t* a);
  void (*i2f)(bool sgn, uint32_t* r, const uint32_t* a);
  void (*f2i)(bool sgn, unsigned rnd, bool ftz, uint32_t* r, const uint32_t* a);
  void (*fmnmx)(uint32_t* r, const uint32_t* a, const uint32_t* b, uint32_t min_mask, bool ftz, bool nan);

  //  prmt0: SASS's PRMT in its default mode (r may not alias the sources): byte i of r[l] is byte (n & 7) of the eight bytes b[l]:a[l]
  //    (a's four, then b's four) for the i-th nibble n of sel[l], or, if bit 3 of n is set, the sign bit of that byte copied through
  //    all its bits.
  void (*prmt0)(uint32_t* r, const uint32_t* a, const uint32_t* b, const uint32_t* sel);

  //  dcmp: DSETP's comparison of binary64 lanes held as register pairs (alo/ahi, blo/bhi: the low and high words of 32 lanes), the
  //    sources' |x| and -x by `mods` as dop_m's. For cmp 1 to 14 (the codes of fcmp_mask) bit l of *r is the comparison and
  //    *both_nan is 0. cmp 0 is MIN and 15 MAX: bit l of *r says a is the answer (a NaN loses, b if a is one; of equal values MIN
  //    takes a if its sign is set, MAX if not), bit l of *both_nan that both are NaN.
  void (*dcmp)(unsigned cmp, unsigned mods, const uint32_t* alo, const uint32_t* ahi, const uint32_t* blo, const uint32_t* bhi,
               uint32_t* r, uint32_t* both_nan);

  //  hfma2_bf_m: hfma2_m's twin for bfloat16 pairs (n a multiple of 4, at most 64; both halves of each word): each half of d[l] is
  //    the exact a * b + c of the lanes' bf16 halves in binary64, rounded to binary32 and then to bfloat16 (each to nearest even,
  //    as the SASS executor's general form does), a NaN the canonical 0x7fff. Writes only the lanes of `mask`.
  void (*hfma2_bf_m)(uint32_t* d, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint64_t mask, unsigned n);

  // Tile products, the tensor-core instructions' sums over a whole tile (A is M x K with row stride K, B is K x N with row stride N, all
  // row-major; N a multiple of 8; C and D are M x N with row strides ldc and ldd, C null for zeros; D may be C, not A or B).
  //  tile_f32: D = C + A x B in f32, each element summed in k order, each product rounded and then added (never fused). A NaN
  //    result is whichever one the host's additions kept: callers write the canonical one themselves.
  //  tile_i32: the same for 32-bit integers (8-bit elements or fewer, so a block's sum of products fits 32 bits). Without `sat`
  //    one wrapping sum; with it the products are added `block` at a time and C, or the running value, plus a block's sum is
  //    clamped to the s32 range after each block.
  //  tile_f64: D = C + A x B in binary64, k in order, each step a fused multiply-add in the host's current rounding mode.
  void (*tile_f32)(unsigned M, unsigned N, unsigned K, const float* A, const float* B, const float* C, size_t ldc, float* D, size_t ldd);
  void (*tile_i32)(unsigned M, unsigned N, unsigned K, const int32_t* A, const int32_t* B, const int32_t* C, size_t ldc, unsigned block,
                   bool sat, int32_t* D, size_t ldd);
  void (*tile_f64)(unsigned M, unsigned N, unsigned K, const double* A, const double* B, const double* C, double* D);
  //  tile_f32c: tile_f32 with every NaN in D the canonical 0x7fffffff (what the tensor-core forms write), in the same pass.
  void (*tile_f32c)(unsigned M, unsigned N, unsigned K, const float* A, const float* B, const float* C, size_t ldc, float* D, size_t ldd);

  // The conversions between f32 and f64 and from a 32-bit integer to f64 (SASS's F2F.F64.F32, F2F.F32.F64, I2F.F64.U32/.S32), 32 lanes each. binary64
  // lanes are held as a register pair: the low words in lo/alo, the high words in hi/ahi. Within each block of eight lanes every source word is read
  // before any result is written, so a result row may be a source row (the same lane only).
  //  f2f_widen: f32 -> f64, exact. `mods` bit 0 is |x| and bit 1 -x (the absolute value first), applied to every value but a NaN, which keeps its
  //    sign and payload as the register holds them (SNaN quieted, the payload shifted up 29 bits): what an RTX 3060 writes.
  //  f2f_narrow: f64 -> f32 in the host's current rounding mode (the caller sets SASS's, as dop_m's), `mods` as above; a NaN is the double's sign and
  //    top 22 payload bits with the quiet bit set (the conversion instruction's own), taken from the register as it is, before |x| and -x.
  //  i2d: a 32-bit integer (signed if `sgn`) to f64; exact, +0 for 0 in every rounding mode.
  void (*f2f_widen)(const uint32_t* a, unsigned mods, uint32_t* lo, uint32_t* hi);
  void (*f2f_narrow)(const uint32_t* alo, const uint32_t* ahi, unsigned mods, uint32_t* r);
  void (*i2d)(bool sgn, const uint32_t* a, uint32_t* lo, uint32_t* hi);
};

// The kernels at the level in use, and at a given one (for tests; a level the
// host cannot run is not available: check supported() first).
namespace detail {
// Set when the library is loaded (src/simd/simd.cpp): the baseline kernels and "on" until then, so a call from another
// translation unit's static initialisation still works.
//
// Hidden: libvgpu.a is linked into every shim (libcuda, libcudart, ...), each of which has its own copy of these and
// is meant to -- each is set when its library loads, from the same CPU and the same environment. A default-visibility
// definition in two libraries one process loads is an ODR violation to AddressSanitizer, which aborts the process
// when the second loads.
extern std::atomic<const Kernels*> g_kernels __attribute__((visibility("hidden")));
extern bool g_enabled __attribute__((visibility("hidden")));
}  // namespace detail

// The kernels at the level in use. Inline: it is called once or twice per simulated instruction.
inline const Kernels& kernels() { return *detail::g_kernels.load(std::memory_order_relaxed); }

// Whether the engines use these kernels at all: VGPU_SIMD=off sends every
// instruction down the code the kernels replaced, for A/B runs and to rule
// the kernels out when chasing a difference.
inline bool enabled() { return detail::g_enabled; }

// Which NaN a binary64 DADD (kind 0), DMUL (1) or DFMA (2) gives when an operand is one: the first NaN of (b, a) for a sum or a
// product and of (b, c, a) for an fma, with its quiet bit set -- its sign and payload exactly as the register holds them, NOT as the
// instruction's |x| and -x modifiers would make them (an RTX 3060: DADD of -a with a = 0xfff8...0 and b = 3.0 gives 0xfff8...0, and
// the same for |a|; probed with distinct payloads in every position, nvidia/tests/e2e/float_half_forms.cu). `a`, `b`, `c` are the raw
// operand bits. A NaN made from operands that are not (inf - inf, 0 * inf) is 0xfff8000000000000, as on the card (f64_result).
inline uint64_t dop_nan(unsigned kind, uint64_t a, uint64_t b, uint64_t c) {
  const auto is_nan = [](uint64_t u) { return (u & 0x7fffffffffffffffull) > 0x7ff0000000000000ull; };
  uint64_t pick;
  if (kind == 2) pick = is_nan(b) ? b : is_nan(c) ? c : a;
  else pick = is_nan(b) ? b : a;
  return pick | 0x0008000000000000ull;
}

// The bits of a binary64 result r of the operands x and y (and z), none of which decides a NaN here unless it is one: a NaN made from
// operands that are not (inf - inf, 0 * inf, inf / inf, the root of a negative number) has its sign bit set on x86 and on the card,
// and clear on other hosts (AArch64), where it is given the card's bits.
inline uint64_t f64_result(double r, double x, double y = 0, double z = 0) {
  uint64_t u;
  __builtin_memcpy(&u, &r, 8);
#if !defined(__x86_64__)
  if (r != r && x == x && y == y && z == z) return 0xfff8000000000000ull;
#else
  (void)x, (void)y, (void)z;
#endif
  return u;
}

// x / y in binary64 with the NaN x86 gives: x's when x is one, else y's, quieted. AArch64 takes a signalling NaN first, whichever
// operand it is.
inline uint64_t f64_div(double x, double y) {
#if !defined(__x86_64__)
  if (x != x || y != y) return __builtin_bit_cast(uint64_t, x != x ? x : y) | 0x0008000000000000ull;
#endif
  return f64_result(x / y, x, y);
}

// Population count of a 32-bit word without a libgcc call (a baseline x86-64 build has no POPCNT instruction, so
// std::popcount is a call into libgcc: 2% of a warp-instruction's time, at one per instruction).
inline unsigned popcount32(uint32_t x) {
  x = x - ((x >> 1) & 0x55555555u);
  x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
  x = (x + (x >> 4)) & 0x0f0f0f0fu;
  return (x * 0x01010101u) >> 24;
}
const Kernels& kernels_for(Level l);

// The distinct 32-byte sectors of a warp's accesses that all lie within 63 sectors of one another, in any order (the
// thread-private array a kernel indexes by a value of its own): the AVX2 form of memcount's sectors_window, or null on
// a host or at a level without AVX2. For 1 to 64 lanes (`m` the active ones, not zero) of `span` bytes (1 to 32) at
// addrs[lane]; true with the count in `out`, or false (nothing counted) when an address is not below 2^62 or a sector
// lies outside the 63 that start 24 before the first active lane's (the caller then counts another way). The same
// count as the scalar window, whatever the level: the level changes the speed only.
using SectorWindowFn = bool (*)(const uint64_t* addrs, uint64_t m, uint64_t span, uint64_t& out);
namespace detail {
extern SectorWindowFn g_sector_window __attribute__((visibility("hidden")));
}
inline SectorWindowFn sector_window_kernel() { return detail::g_sector_window; }

// The bank passes of a warp of 32 lanes given as 32-bit offsets, when every word its lanes touch lies within 128 consecutive words (a bitonic
// network's partners, a merge's window, a few 8-byte elements): memcount's sass_bank_passes_offsets counting for it, in AVX2 registers, with no
// table and no loop over the lanes. `m` is the lanes that run (not zero), `bytes` the width (1 to 16); a lane covers the words its bytes cover
// (a lane that does not run is taken at the first running lane's offset, whose words are already counted). The words are the 128 from the
// lowest word's in rows of 32; a bank's passes are the number of rows that have a word in its column, the most over the 32 banks, and the
// rows' column counts are summed by AND and OR (at most four rows). False, nothing counted, when the words spread over more than 128 words, an
// offset is within 16 of 2^32, or the host has no AVX2 (null kernel). The same count as the table of words, whatever the level.
using BankWindowFn = bool (*)(const uint32_t* offs, uint32_t m, uint32_t bytes, uint32_t& out);
namespace detail {
extern BankWindowFn g_bank_window __attribute__((visibility("hidden")));
}
inline BankWindowFn bank_window_kernel() { return detail::g_bank_window; }

// The distinct sectors of a warp's accesses whose lanes' sectors never go backwards in lane order -- coalesced accesses in several runs, a strided gather
// that rises: memcount's sectors_monotone<true>, four lanes to a step in AVX2, or null without AVX2. For lanes `m`, which must be consecutive (not zero),
// of `span` bytes (1 to 32) at addrs[lane]: with each lane's first and last sector f and e, and e' the last sector of the lane before it (none before the first),
// the count is the sum over the lanes of (e - f) + (f != e'), and it is only taken (true, the count in `out`) when no lane has f < e'. False, nothing counted,
// when the lanes have a gap, an address is 2^62 or over, or a lane's sector is below the last of the lane before it (the caller counts another way).
using SectorUpFn = bool (*)(const uint64_t* addrs, uint64_t m, uint64_t span, uint64_t& out);
namespace detail {
extern SectorUpFn g_sector_up __attribute__((visibility("hidden")));
}
inline SectorUpFn sector_up_kernel() { return detail::g_sector_up; }

// memcount::sass_bank_passes_offsets in AVX2 registers (or null without AVX2): the same answer and the same changes to `memo`, for a warp the tier's shared-memory handler
// has as 32-bit offsets, with the first look at the table (the entry this instruction's last warp was found in, `hint`) made without building the key in memory. Called with
// `lanes` (the 32 low bits are the lanes that run; not zero when the caller has counted a lane), `bytes` as the tier has them, and `fast` (VGPU_FASTCOUNT is not off): with
// `fast` false the answer is the reference's, as the scalar function gives it.
using BankOffsetsFn = uint32_t (*)(memcount::BankMemo& memo, const uint32_t* offs, uint64_t lanes, uint32_t bytes, uint8_t* hint);
namespace detail {
extern BankOffsetsFn g_bank_offsets __attribute__((visibility("hidden")));
}
inline BankOffsetsFn bank_offsets_kernel() { return detail::g_bank_offsets; }

// The addresses of a full warp's global access (sassmem::full_warp_rows): addrs[l] = (lo[l] | hi[l] << 32) + add for the 32 lanes (`hi` null: lo[l] + add;
// `lo` null: add), and in `info` the first lane's address, the stride of the first two lanes, whether some lane's address is in [window, window + 2^32),
// and whether all the lanes are on that stride (addrs[l] == a0 + l * stride, modulo 2^64). Null below AVX2 (the scalar loop is then the caller's).
struct WarpRowsInfo {
  uint64_t a0, stride;
  bool in_window, progression;
};
using WarpRowsFn = void (*)(const uint32_t* lo, const uint32_t* hi, uint64_t add, uint64_t window, uint64_t* addrs, WarpRowsInfo& info);
namespace detail {
extern WarpRowsFn g_warp_rows __attribute__((visibility("hidden")));
}
inline WarpRowsFn warp_rows_kernel() { return detail::g_warp_rows; }

// Whether the 32 lanes of a full warp's global access are on consecutive elements of `bytes` bytes (1, 2, 4 or 8; 0: every lane the same), judged on the
// base registers' rows alone and storing nothing: lane l's (lo[l] | hi[l] << 32) (`hi` null: lo[l]) is lane 0's plus l * bytes modulo 2^64 for every l (the added offset is the
// same in every lane and cancels). `lo` is not null. Null below AVX2, like the row kernel.
using WarpRunFn = bool (*)(const uint32_t* lo, const uint32_t* hi, unsigned bytes);
namespace detail {
extern WarpRunFn g_warp_run __attribute__((visibility("hidden")));
}
inline WarpRunFn warp_run_kernel() { return detail::g_warp_run; }

// Whether the 32 lanes' base registers are a fragment tile's, judged on the rows alone and storing nothing: lane 4g + t's pair (lo | hi << 32, `hi` null: lo) is lane 0's plus
// g * pitch + 4 t modulo 2^64, where pitch is lane 4's low word less lane 0's (written to `pitch`) and lies in [64, 2^20]. The added offset is the same in every lane and cancels,
// so the caller adds it to lane 0's pair for the tile's address. `lo` is not null. Null below AVX2, like the row kernel.
using WarpTileFn = bool (*)(const uint32_t* lo, const uint32_t* hi, uint32_t& pitch);
namespace detail {
extern WarpTileFn g_warp_tile __attribute__((visibility("hidden")));
}
inline WarpTileFn warp_tile_kernel() { return detail::g_warp_tile; }

// The AVX2 forms of the PTX engine's f64 lane loops (32 lanes; `m` the active ones; null/absent below AVX2, see
// avx2_f64_available): fma d = a * b + c with the contracted-subtract negations in `sub` (bit 0 the product, bit 1 the
// addend), and add (op 0), sub (1), mul (2) or div (3) into a row of 32 results, returning whether any is a NaN.
bool avx2_f64_available();
void fma_lanes_f64_avx2(uint64_t* d, const uint64_t* a, const uint64_t* b, const uint64_t* c, uint64_t m, unsigned sub);
bool f64_bin_lanes_avx2(unsigned op, uint64_t* r, const uint64_t* a, const uint64_t* b);

namespace testing {
// Switches the kernel above between the level's own (true) and none (false), for the tests that compare the two.
void use_sector_window_kernel(bool on);   // (and the warp-addresses kernel with it)
}

}  // namespace vgpu::simd
