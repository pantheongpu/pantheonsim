// Turbo (patch 0046, docs/qwen4-fp8.md): the Triton kernel w8a8_block_dynamic_fp8_matmul_grouped_kernel (the finegrained-fp8 Hub kernel's
// grouped expert matmul, Qwen4-35B-A3B-FP8's routed experts) run whole as host code. Included by src/exec/interpreter.cpp after
// ptx_host_kernels_prefill.inc (0031's float rules and canonical print, 0040's diagnostics list); launch_grid asks ptxf8::try_launch()
// next to ptxk:: and ptxkp::, and launch() calls ptxf8::verify_pending() after the grid.
//
// THE KERNEL (finegrained-fp8 snapshot d46ff509, build/torch-cuda/grouped.py; Triton 3.8.0 for sm_90, MMAv2): S activation rows of K
// bf16 values sorted by expert, E experts of N x K FP8 E4M3 weights with one f32 scale per 128 x 128 block, C = S x N bf16. Program
// (pid_m, pid_n) finds its expert by a binary search of TileOffsets (NUM_EXPERTS_BIT_LENGTH steps), takes rows
// Offsets[e-1] + 16 * (pid_m - TileOffsets[e-1]) + 0..15 that are below Offsets[e] and columns 128 pid_n .. + 127, and for each K block
// of 128:
//     amax  = max.f32 of abs.f32 of the row's 128 values                         (no NaN or infinity here: those keep the interpreter)
//     a_s   = div.full.f32(amax, 448)
//     q[k]  = cvt.rn.satfinite.e4m3x2.f32(div.full.f32(a[k], max.f32(a_s, 1e-12)))
//     dot   = tl.dot(q, w): q and w widened to f16 (cvt.rn.f16x2.e4m3x2, exact) and summed by eight mma.sync.m16n8k16.f32.f16.f16.f32
//             chained from +0, k in the order of the operands' registers (kChain below: per 32 of k, the first mma takes
//             k = 0 1 4 5 .. 28 29, the second 2 3 6 7 .. 30 31; measured with the unit test's order probe)
//     acc   = fma.rn.f32(mul.f32(dot, a_s), b_s, acc)                          (acc from +0, b_s the block's scale)
// and stores cvt.rn.bf16.f32(acc).
//
// SAME BITS AS THE SIMULATOR IN TURBO. Under CPU turbo (VGPU_TC_EXACT not kept by the user) the interpreter's mma.sync f16 is the
// sequential f32 sum on the host's fused multiply-add (turbo/files/src/simd/lanes_turbo_tensor.cpp, kind bit kKindTurbo), slot by slot
// from C; every product of two widened E4M3 values is exact in f32, so each step is fmaf(w, q, d). The host code makes the same steps in
// the same order: the 128 products of a block one after another in kChain's order, starting at +0. div.full.f32 and max.f32 are
// the interpreter's own functions (Engine below: div_unit32 when the MUFU model is on, as OpFloatBin calls it; IEEE division when it is
// off), the conversion to E4M3 is the interpreter's (double_to_fp8, what OpCvtFp8 calls). So it is NOT the
// card's result (simple mode sums by the device's tensor-core model) and the path is turbo only; in simple mode nothing here runs.
// The check below is what makes this a claim about the build rather than about this comment: the first launches of every key (kernel
// print, S, N, K, grid) also run in the simulator and the bytes are compared; one difference turns the path off for that kernel print.
//
// ANY DOUBT IS THE SIMULATOR'S. A launch is handed back untouched when: the kernel's print is not a registered build; a diagnostic
// is on (0040's list: counters, the result cache while it can record, trace, strict, race, step limit, faults, lockstep); the
// launch is not plain; the block is not the variant's; K is not a multiple of 128; an activation is NaN or infinite, a weight byte is
// E4M3's NaN, a block scale is not finite, or an accumulator comes out NaN; a row would be stored by two programs; an address is
// not one load_run / store_run serve; an index the kernel computes in 32 bits would wrap; the output overlaps an input. Nothing is
// written to device memory until the whole launch is computed.
//
// ROUND 23 (docs/qwen4-ops.md, same bits): item_avx512 reads each weight row as contiguous bytes and transposes them in registers instead of
// gathering across 16 rows, and widens E4M3 through f16 (w / 256, with q * 256 as the other factor: the same exact products); rows with the
// same values are quantised once (quantise_rows, also used by 0047). kChain, the sums' order and the interfaces 0047 calls are unchanged.
//
// SWITCHES. VGPU_TURBO_FP8_GROUPED=0 off. VGPU_TURBO_FP8_GROUPED_CHECK=<n>|all: launches of each key run both ways before the host
// result is trusted (default 1; all = every launch, the proof mode; 0 trusts at once, for the unit test). VGPU_TURBO_FP8_GROUPED_TRACE=1
// prints a tally at exit and every check; =2 also every launch refused, with the check's source line and the launch's numbers. VGPU_TURBO_FP8_GROUPED_DUMP=<dir> (check mode) writes the first 8 checked launches' host and
// simulator bytes there. VGPU_TURBO_FP8_GROUPED_SCALAR=1 takes the scalar path on an AVX-512 host (tests). Threads: the interpreter's
// workers (run_parallel, as 0031 and 0040 use), up to the launch's thread count (VGPU_THREADS). (Not 0024's pool: turbo_gemv_mt.hpp
// brings turbo_gemv.hpp, whose rows_bf16_dp is not inline, and a second translation unit including it fails to link.) The launch's counters are not produced (blocks and warps only), as in 0031.

namespace ptxf8 {

// The interpreter's float helpers (a friend of Interpreter: the patch's one line in the class).
struct Engine {
  // div.full.f32 without .ftz, as OpFloatBin runs it.
  static uint32_t div_full(uint32_t a, uint32_t b) {
    if (vgpu::mufu::enabled()) return static_cast<uint32_t>(Interpreter::div_unit32(a, b, true, false));
    const float r = std::bit_cast<float>(a) / std::bit_cast<float>(b);
    return r != r ? 0x7FFFFFFFu : std::bit_cast<uint32_t>(r);
  }
  static uint32_t max32(uint32_t a, uint32_t b) { return Interpreter::ptx_max32(a, b); }
};

// ---- the builds this file knows -------------------------------------------------------------------------------------------------------

constexpr char kName[] = "w8a8_block_dynamic_fp8_matmul_grouped_kernel";

struct Variant {
  uint64_t print;     // ptxk::canonical_print
  uint32_t warps;     // num_warps (the block is 32 * warps threads)
  uint32_t block_m;   // BLOCK_SIZE_M
  uint32_t bitlen;    // NUM_EXPERTS_BIT_LENGTH
  bool sm120 = false; // an sm_120a build: four m16n8k32 e4m3 mma to a K block (patch 0233, item_sm120_*)
};
// finegrained-fp8 d46ff509, Triton 3.8.0, sm_90: the autotuner's twelve configurations (num_warps 2, 4, 8, 16 x num_stages 2, 3, 4) for
// the specialisations Qwen4-35B-A3B-FP8 makes (BLOCK_SIZE_M 16, 256 experts), from scripts/q4fp8/prints.sh (docs/qwen4-fp8.md).
#include "vgpu/exec/ptx_host_kernels_fp8_prints.inc"

inline bool off_print(uint64_t print, bool set = false) {
  static std::mutex mu;
  static std::vector<uint64_t> off;
  std::lock_guard<std::mutex> lock(mu);
  if (set) { off.push_back(print); return true; }
  return std::find(off.begin(), off.end(), print) != off.end();
}

struct Tally {
  std::atomic<uint64_t> taken{0}, checked_same{0}, checked_diff{0}, other_build{0}, diagnostics{0}, shape{0}, memory{0}, values{0}, off{0},
      rows{0};
  ~Tally() {
    if (const char* v = std::getenv("VGPU_TURBO_FP8_GROUPED_TRACE"); v && *v && *v != '0')
      std::fprintf(stderr,
                   "[vgpu][turbo] fp8 grouped: %llu launches taken (%llu rows), %llu checked the same, %llu checked DIFFERENT; left to the "
                   "simulator: %llu another build, %llu a diagnostic on, %llu shape, %llu memory, %llu values (NaN/inf), %llu turned off\n",
                   (unsigned long long)taken.load(), (unsigned long long)rows.load(), (unsigned long long)checked_same.load(),
                   (unsigned long long)checked_diff.load(), (unsigned long long)other_build.load(), (unsigned long long)diagnostics.load(),
                   (unsigned long long)shape.load(), (unsigned long long)memory.load(), (unsigned long long)values.load(),
                   (unsigned long long)off.load());
  }
};
inline Tally& tally() {
  static Tally t;
  return t;
}
inline bool trace_on() {
  static const bool on = [] { const char* v = std::getenv("VGPU_TURBO_FP8_GROUPED_TRACE"); return v && *v && *v != '0'; }();
  return on;
}
// VGPU_TURBO_FP8_GROUPED_TRACE=2: also each launch the host code refuses, with the check (a source line) and the launch's numbers.
inline bool trace_refusals() {
  static const bool on = [] { const char* v = std::getenv("VGPU_TURBO_FP8_GROUPED_TRACE"); return v && v[0] == '2'; }();
  return on;
}

// The variant of a launch's kernel, or null. The canonical print is computed once per entry.
inline const Variant* variant_of(const ptx::EntryFn& fn) {
  if (fn.name != kName) return nullptr;
  struct Seen { size_t body, params; uint64_t print; };
  static std::mutex mu;
  static std::unordered_map<const void*, Seen> seen;   // (patch 0193)
  uint64_t print;
  {
    std::lock_guard<std::mutex> lock(mu);
    auto it = seen.find(fn.uid.key());
    if (it != seen.end() && it->second.body == fn.body.size() && it->second.params == fn.params.size()) {
      print = it->second.print;
    } else {
      print = ptxk::canonical_print(fn);
      seen[fn.uid.key()] = {fn.body.size(), fn.params.size(), print};
      if (trace_on()) std::fprintf(stderr, "[vgpu][turbo] fp8 grouped: %s canonical print 0x%016llx\n", kName, (unsigned long long)print);
    }
  }
  for (const Variant& v : kVariants)
    if (v.print == print) return &v;
  tally().other_build.fetch_add(1, std::memory_order_relaxed);
  return nullptr;
}

// ---- switches ----------------------------------------------------------------------------------------------------------------------

inline bool enabled() {
  const char* v = std::getenv("VGPU_TURBO_FP8_GROUPED");
  return !(v && v[0] == '0' && v[1] == '\0');
}
// Launches of a key checked against the simulator before the host result is trusted (UINT64_MAX: all).
inline uint64_t check_count() {
  const char* v = std::getenv("VGPU_TURBO_FP8_GROUPED_CHECK");
  if (!v || !*v) return 1;
  if (std::strcmp(v, "all") == 0) return ~uint64_t{0};
  return static_cast<uint64_t>(std::strtoull(v, nullptr, 10));
}
inline bool force_scalar() {
  static const bool on = [] { const char* v = std::getenv("VGPU_TURBO_FP8_GROUPED_SCALAR"); return v && *v && *v != '0'; }();
  return on;
}
inline bool use_avx512() {
#if defined(__x86_64__) && defined(__GNUC__)
  static const bool on = !force_scalar() && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                         __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq");
  return on;
#else
  return false;
#endif
}

// ---- numbers ----------------------------------------------------------------------------------------------------------------------

// E4M3 byte (not 0x7F/0xFF) to its float, exactly, with integer operations only.
inline float e4m3_value(uint32_t b) {
  const uint32_t s = (b & 0x80u) << 24, e = (b >> 3) & 0xFu, m = b & 7u;
  if (e) return std::bit_cast<float>(s | ((e + 120u) << 23) | (m << 20));
  if (!m) return std::bit_cast<float>(s);
  return std::bit_cast<float>(s | (std::bit_cast<uint32_t>(static_cast<float>(m)) - (9u << 23)));
}
// cvt.rn.bf16.f32 of a value that is not NaN: to nearest even (an overflow is the infinity).
inline uint16_t to_bf16(uint32_t u) { return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16); }

// The order of the 128 products of a K block (chain position c takes k = kChain(c)), as the kernel's eight mma.m16n8k16 sum them, each
// starting from the last one's result, and turbo's mma sums its 16 in slot order. Per 32 of k (p), ldmatrix.x4 gives a thread the words
// k = 32p + 4t .. 4t + 3 and 32p + 16 + 4t .. 4t + 3 (t = lane % 4) of a column; each word's bytes 0, 1 go to the first mma's slots, bytes 2, 3 to
// the second's. So the first sums 32p + {0 1 4 5 .. 28 29}, the second 32p + {2 3 6 7 .. 30 31}. Measured, not only read: the test's
// order probe (VGPU_FP8G_ORDER=1) recovers this chain from the interpreter for each of the twelve builds.
constexpr uint32_t kChain(uint32_t c) {
  const uint32_t p = c / 32, second = (c / 16) % 2, s = c % 16;   // s: the slot, 2 t' + u
  return 32 * p + 2 * second + 4 * (s / 2) + s % 2;
}

// ---- the launch ---------------------------------------------------------------------------------------------------------------------

struct Args {
  uint64_t A = 0, B = 0, C = 0, Bs = 0, offsets = 0, tile_offsets = 0;
  int32_t S = 0, N = 0, K = 0, stride_am = 0, stride_be = 0, stride_bn = 0, stride_cm = 0, stride_bs_e = 0, stride_bs_n = 0, num_experts = 0;
};

inline bool read_args(const ptx::EntryFn& fn, const std::vector<std::vector<uint8_t>>& args, Args& a) {
  if (fn.params.size() != 18 || args.size() != 18) return false;
  for (size_t i = 0; i < 18; ++i) {
    const uint32_t want = i < 6 || i >= 16 ? 8u : 4u;
    if (fn.params[i].size != want || args[i].size() != want || fn.params[i].local_mem) return false;
  }
  const auto u64 = [&](size_t i) { uint64_t v; std::memcpy(&v, args[i].data(), 8); return v; };
  const auto s32 = [&](size_t i) { int32_t v; std::memcpy(&v, args[i].data(), 4); return v; };
  a.A = u64(0), a.B = u64(1), a.C = u64(2), a.Bs = u64(3), a.offsets = u64(4), a.tile_offsets = u64(5);
  a.S = s32(6), a.N = s32(7), a.K = s32(8), a.stride_am = s32(9), a.stride_be = s32(10), a.stride_bn = s32(11), a.stride_cm = s32(12);
  a.stride_bs_e = s32(13), a.stride_bs_n = s32(14), a.num_experts = s32(15);
  return true;
}

// One program that stores: its expert and its rows (global row indices, all below Offsets[e]).
struct Tile {
  int64_t expert = 0;
  uint32_t pid_m = 0;
  uint32_t first = 0, count = 0;   // rows first .. first + count - 1 of the launch's row list
};

struct Range {
  uint64_t lo = ~uint64_t{0}, hi = 0;
  void add(uint64_t a, uint64_t len) {
    if (!len) return;
    lo = std::min(lo, a);
    hi = std::max(hi, a + len);
  }
  bool overlaps(const Range& o) const { return lo < hi && o.lo < o.hi && lo < o.hi && o.lo < hi; }
};

// One (tile, pid_n) of the grid: 128 columns of the tile's rows.
struct Work {
  uint32_t tile, pid_n;
};

// The quantised rows: per row and K block, a_s, and the 128 values in chain order as floats.
struct Quant {
  uint32_t kb = 0;                  // K blocks
  std::vector<uint32_t> a_s;        // [row][kb]
  std::vector<float> q;             // [row][kb][128]
};

// The 128 columns' sums for the rows of one work item, scalar: out[r][j] bits of acc. w: the slice's 128 weight rows (row j at j * ldw).
inline bool item_scalar(const uint8_t* w, uint64_t ldw, const float* bs, const Quant& qu, const uint32_t* rows_q, uint32_t nrows, uint32_t* out) {
  for (uint32_t j = 0; j < 128; ++j) {
    const uint8_t* wj = w + j * ldw;
    for (uint32_t kb = 0; kb < qu.kb; ++kb)
      for (uint32_t k = 0; k < 128; ++k)
        if ((wj[kb * 128 + k] & 0x7Fu) == 0x7Fu) return false;
  }
  for (uint32_t r = 0; r < nrows; ++r)
    for (uint32_t j = 0; j < 128; ++j) {
      const uint8_t* wj = w + j * ldw;
      float acc = 0.0f;
      for (uint32_t kb = 0; kb < qu.kb; ++kb) {
        const float* q = qu.q.data() + (size_t{rows_q[r]} * qu.kb + kb) * 128;
        float d = 0.0f;
        for (uint32_t c = 0; c < 128; ++c) d = std::fma(e4m3_value(wj[kb * 128 + kChain(c)]), q[c], d);
        const float t = d * std::bit_cast<float>(qu.a_s[size_t{rows_q[r]} * qu.kb + kb]);
        acc = std::fma(t, bs[kb], acc);
      }
      out[r * 128 + j] = std::bit_cast<uint32_t>(acc);
    }
  return true;
}

#if defined(__x86_64__) && defined(__GNUC__)
#define VGPU_PTXF8_AVX512 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512dq")))

// 16 rows of 32 bytes (r[i]: row i, k = 0 .. 31 of the slice) to 16 vectors of k: lane 0 of t[o] holds k = o and lane 1 holds k = 16 + o, the
// 16 bytes of a lane being rows 0 .. 15 in order (four rounds of unpack, within each 128-bit lane). layout_ok() checks this once at run time.
VGPU_PTXF8_AVX512 inline void transpose16x32(const __m256i r[16], __m256i t[16]) {
  __m256i a[16], b[16], c[16];
#pragma GCC unroll 8
  for (int i = 0; i < 8; ++i) a[2 * i] = _mm256_unpacklo_epi8(r[2 * i], r[2 * i + 1]), a[2 * i + 1] = _mm256_unpackhi_epi8(r[2 * i], r[2 * i + 1]);
  for (int j = 0; j < 4; ++j) {
    b[4 * j + 0] = _mm256_unpacklo_epi16(a[4 * j], a[4 * j + 2]), b[4 * j + 1] = _mm256_unpackhi_epi16(a[4 * j], a[4 * j + 2]);
    b[4 * j + 2] = _mm256_unpacklo_epi16(a[4 * j + 1], a[4 * j + 3]), b[4 * j + 3] = _mm256_unpackhi_epi16(a[4 * j + 1], a[4 * j + 3]);
  }
  for (int m = 0; m < 2; ++m)
    for (int x = 0; x < 4; ++x)
      c[8 * m + 2 * x] = _mm256_unpacklo_epi32(b[8 * m + x], b[8 * m + 4 + x]), c[8 * m + 2 * x + 1] = _mm256_unpackhi_epi32(b[8 * m + x], b[8 * m + 4 + x]);
  for (int y = 0; y < 8; ++y) t[2 * y] = _mm256_unpacklo_epi64(c[y], c[8 + y]), t[2 * y + 1] = _mm256_unpackhi_epi64(c[y], c[8 + y]);
}
// The transpose's layout, checked on bytes that name their row and k (the host path is not used if it is not the one documented above).
VGPU_PTXF8_AVX512 inline bool layout_check() {
  alignas(32) uint8_t in[16][32], out[16][32];
  __m256i r[16], t[16];
  for (int pass = 0; pass < 2; ++pass) {
    for (int i = 0; i < 16; ++i) {
      for (int k = 0; k < 32; ++k) in[i][k] = static_cast<uint8_t>(pass ? i : k);
      r[i] = _mm256_load_si256(reinterpret_cast<const __m256i*>(in[i]));
    }
    transpose16x32(r, t);
    for (int o = 0; o < 16; ++o) {
      _mm256_store_si256(reinterpret_cast<__m256i*>(out[o]), t[o]);
      for (int lane = 0; lane < 2; ++lane)
        for (int i = 0; i < 16; ++i)
          if (out[o][16 * lane + i] != (pass ? i : 16 * lane + o)) return false;
    }
  }
  return true;
}
inline bool layout_ok() {
  static const bool ok = layout_check();
  return ok;
}
// E4M3 bytes to the floats w / 256, exactly (item_avx512): the byte b as an f16 is sign << 15 | (b & 0x7F) << 7 (exponent bias 15 against
// E4M3's 7, so a normal value is w * 2^-8, and E4M3's subnormals m * 2^-9 are f16's subnormals (m << 7) * 2^-24 = m * 2^-17, w * 2^-8 again).
// The sign-extended byte shifted left by 7 has that in bits 15 and 7 .. 13 and a copy of the sign in bit 14, which the mask 0xBF80 clears.

// The same as item_scalar, 16 columns to a vector and the eight groups of a 128-column slice side by side. Per K block and per 32 of k
// (p), each group's 16 weight rows are read as 32 contiguous bytes (so the rows stream through the caches; round 23 replaced 0046's
// gathers, which waited on 16 rows' cache misses at a time), transposed in registers, and widened to w / 256; every row then runs its 32
// steps in chain order on its 8 vectors of dot sums, with q * 256 as the other factor. w * q and (w / 256) * (q * 256) are the same exact
// product (both factors are exact: q is an E4M3 value, at most 448 and at least 2^-9 in magnitude, w / 256 an f16 value, and E4M3 x E4M3
// products are exact in f32), so each fused step rounds the same number and gives the same bits as item_scalar's fma(w, q, d).
VGPU_PTXF8_AVX512 inline bool item_avx512(const uint8_t* w, uint64_t ldw, const float* bs, const Quant& qu, const uint32_t* rows_q, uint32_t nrows,
                                          uint32_t* out) {
  if (!layout_ok()) return item_scalar(w, ldw, bs, qu, rows_q, nrows, out);
  alignas(64) float wf[32][8][16];            // [chain position within the 32][group][lane]: w / 256
  alignas(64) float dsum[16][8][16];          // [row][group][lane]
  alignas(64) float acc[16][8][16];
  // Chain position of k = o and 16 + o within the 32 (kChain's inverse: k = 4t + i is position 2t + i for i < 2 and 16 + 2t + i - 2 else).
  constexpr auto pos = [](uint32_t k) { return (k & 3u) < 2 ? 2 * (k >> 2) + (k & 3u) : 16 + 2 * (k >> 2) + (k & 3u) - 2; };
  __mmask32 nan = 0;
  const __m256i m7f = _mm256_set1_epi8(0x7F);
  for (uint32_t r = 0; r < nrows; ++r)
    for (uint32_t g = 0; g < 8; ++g) _mm512_store_ps(acc[r][g], _mm512_setzero_ps());
  for (uint32_t kb = 0; kb < qu.kb; ++kb) {
    for (uint32_t r = 0; r < nrows; ++r)
      for (uint32_t g = 0; g < 8; ++g) _mm512_store_ps(dsum[r][g], _mm512_setzero_ps());
    for (uint32_t p = 0; p < 4; ++p) {
      const uint8_t* base = w + kb * 128 + p * 32;
      for (uint32_t g = 0; g < 8; ++g) {
        __m256i rr[16], tt[16];
        for (uint32_t i = 0; i < 16; ++i) {
          const uint8_t* row = base + (16 * g + i) * ldw;
          _mm_prefetch(reinterpret_cast<const char*>(row) + 512, _MM_HINT_T0);
          rr[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row));
          nan |= _mm256_cmpeq_epi8_mask(_mm256_and_si256(rr[i], m7f), m7f);
        }
        transpose16x32(rr, tt);
#pragma GCC unroll 16
        for (uint32_t o = 0; o < 16; ++o) {
          // tt[o]'s 32 bytes (k = o, then k = 16 + o) as 32 f16 values w / 256, then as two vectors of floats.
          const __m512i h = _mm512_and_si512(_mm512_slli_epi16(_mm512_cvtepi8_epi16(tt[o]), 7), _mm512_set1_epi16(static_cast<short>(0xBF80)));
          _mm512_store_ps(wf[pos(o)][g], _mm512_cvtph_ps(_mm512_castsi512_si256(h)));
          _mm512_store_ps(wf[pos(16 + o)][g], _mm512_cvtph_ps(_mm512_extracti64x4_epi64(h, 1)));
        }
      }
      for (uint32_t r = 0; r < nrows; ++r) {
        const float* q = qu.q.data() + (size_t{rows_q[r]} * qu.kb + kb) * 128 + p * 32;
        __m512 d0 = _mm512_load_ps(dsum[r][0]), d1 = _mm512_load_ps(dsum[r][1]), d2 = _mm512_load_ps(dsum[r][2]), d3 = _mm512_load_ps(dsum[r][3]);
        __m512 d4 = _mm512_load_ps(dsum[r][4]), d5 = _mm512_load_ps(dsum[r][5]), d6 = _mm512_load_ps(dsum[r][6]), d7 = _mm512_load_ps(dsum[r][7]);
        for (uint32_t s = 0; s < 32; ++s) {
          const __m512 qs = _mm512_set1_ps(q[s] * 256.0f);   // (exact)
          d0 = _mm512_fmadd_ps(_mm512_load_ps(wf[s][0]), qs, d0);
          d1 = _mm512_fmadd_ps(_mm512_load_ps(wf[s][1]), qs, d1);
          d2 = _mm512_fmadd_ps(_mm512_load_ps(wf[s][2]), qs, d2);
          d3 = _mm512_fmadd_ps(_mm512_load_ps(wf[s][3]), qs, d3);
          d4 = _mm512_fmadd_ps(_mm512_load_ps(wf[s][4]), qs, d4);
          d5 = _mm512_fmadd_ps(_mm512_load_ps(wf[s][5]), qs, d5);
          d6 = _mm512_fmadd_ps(_mm512_load_ps(wf[s][6]), qs, d6);
          d7 = _mm512_fmadd_ps(_mm512_load_ps(wf[s][7]), qs, d7);
        }
        _mm512_store_ps(dsum[r][0], d0), _mm512_store_ps(dsum[r][1], d1), _mm512_store_ps(dsum[r][2], d2), _mm512_store_ps(dsum[r][3], d3);
        _mm512_store_ps(dsum[r][4], d4), _mm512_store_ps(dsum[r][5], d5), _mm512_store_ps(dsum[r][6], d6), _mm512_store_ps(dsum[r][7], d7);
      }
    }
    if (nan) return false;
    const __m512 b = _mm512_set1_ps(bs[kb]);
    for (uint32_t r = 0; r < nrows; ++r) {
      const __m512 as = _mm512_set1_ps(std::bit_cast<float>(qu.a_s[size_t{rows_q[r]} * qu.kb + kb]));
      for (uint32_t g = 0; g < 8; ++g)
        _mm512_store_ps(acc[r][g], _mm512_fmadd_ps(_mm512_mul_ps(_mm512_load_ps(dsum[r][g]), as), b, _mm512_load_ps(acc[r][g])));
    }
  }
  for (uint32_t r = 0; r < nrows; ++r)
    for (uint32_t g = 0; g < 8; ++g) _mm512_storeu_ps(reinterpret_cast<float*>(out + r * 128 + g * 16), _mm512_load_ps(acc[r][g]));
  return true;
}
#endif

// ---- sm_120's builds (patch 0233, docs/cpubig-r38.md) -----------------------------------------------------------------------------------
//
// For sm_120a Triton compiles the same source to four mma.sync.m16n8k32.f32.e4m3.e4m3.f32 per K block instead of eight m16n8k16 of widened f16:
// mma p (0 .. 3) takes k = 32p .. 32p + 31. Under VGPU_TC_EXACT=0 the interpreter gives that form exec::mma_narrow_sum: the EXACT sum of the 32
// products and the accumulator, rounded once toward zero. So the order within the 32 cannot show, the four roundings do, and the sum is not
// kChain's chain of fused steps. In double it is exact: a product of two E4M3 values is a multiple of 2^-18 of at most 448^2, the accumulator (from
// +0) a multiple of 2^-18 below 2^25, so every partial sum is an integer of at most 43 bits times 2^-18; the one rounding is the conversion to
// float, made toward zero. (A zero sum is +0 in both.) The rest of a block (a_s, q, the scale's fused step, the bf16 store) is unchanged.
// kChain keeps each 32 of k together, so qu.q's chain order serves here too. A profile whose own FP8 sum is in force (VGPU_TC_EXACT not 0)
// sums by another rule: sm120_sum_in_force() is then false and the launch stays the simulator's.
inline bool sm120_sum_in_force(const DeviceProfile& p) {
  return p.cc_major == 12 && !vgpu::exec::tc86::fp8_rule(p) && !vgpu::exec::tc86::fp8_via_f16(p);
}
inline float toward_zero(double x) {   // (x is zero or a normal float's size)
  const float f = static_cast<float>(x);
  return std::fabs(static_cast<double>(f)) > std::fabs(x) ? std::bit_cast<float>(std::bit_cast<uint32_t>(f) - 1) : f;
}
inline bool item_sm120_scalar(const uint8_t* w, uint64_t ldw, const float* bs, const Quant& qu, const uint32_t* rows_q, uint32_t nrows, uint32_t* out) {
  for (uint32_t j = 0; j < 128; ++j) {
    const uint8_t* wj = w + j * ldw;
    for (uint32_t k = 0; k < qu.kb * 128; ++k)
      if ((wj[k] & 0x7Fu) == 0x7Fu) return false;
  }
  for (uint32_t r = 0; r < nrows; ++r)
    for (uint32_t j = 0; j < 128; ++j) {
      const uint8_t* wj = w + j * ldw;
      float acc = 0.0f;
      for (uint32_t kb = 0; kb < qu.kb; ++kb) {
        const float* q = qu.q.data() + (size_t{rows_q[r]} * qu.kb + kb) * 128;
        float d = 0.0f;
        for (uint32_t p = 0; p < 4; ++p) {
          double s = d;
          for (uint32_t c = 32 * p; c < 32 * p + 32; ++c) s += static_cast<double>(e4m3_value(wj[kb * 128 + kChain(c)])) * static_cast<double>(q[c]);
          d = toward_zero(s);
        }
        const float t = d * std::bit_cast<float>(qu.a_s[size_t{rows_q[r]} * qu.kb + kb]);
        acc = std::fma(t, bs[kb], acc);
      }
      out[r * 128 + j] = std::bit_cast<uint32_t>(acc);
    }
  return true;
}
#if defined(__x86_64__) && defined(__GNUC__)
// The same, item_avx512's reading of the weights with the sums in double (two vectors of 8 columns to a group of 16).
VGPU_PTXF8_AVX512 inline bool item_sm120_avx512(const uint8_t* w, uint64_t ldw, const float* bs, const Quant& qu, const uint32_t* rows_q, uint32_t nrows,
                                                uint32_t* out) {
  if (!layout_ok()) return item_sm120_scalar(w, ldw, bs, qu, rows_q, nrows, out);
  alignas(64) double wd[32][16][8];           // [chain position within the 32][half group][lane]: w / 256
  alignas(64) float dsum[16][8][16];          // [row][group][lane]
  alignas(64) float acc[16][8][16];
  constexpr auto pos = [](uint32_t k) { return (k & 3u) < 2 ? 2 * (k >> 2) + (k & 3u) : 16 + 2 * (k >> 2) + (k & 3u) - 2; };
  __mmask32 nan = 0;
  const __m256i m7f = _mm256_set1_epi8(0x7F);
  std::memset(acc, 0, sizeof acc);
  for (uint32_t kb = 0; kb < qu.kb; ++kb) {
    std::memset(dsum, 0, sizeof dsum);
    for (uint32_t p = 0; p < 4; ++p) {
      const uint8_t* base = w + kb * 128 + p * 32;
      for (uint32_t g = 0; g < 8; ++g) {
        __m256i rr[16], tt[16];
        for (uint32_t i = 0; i < 16; ++i) {
          const uint8_t* row = base + (16 * g + i) * ldw;
          _mm_prefetch(reinterpret_cast<const char*>(row) + 512, _MM_HINT_T0);
          rr[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row));
          nan |= _mm256_cmpeq_epi8_mask(_mm256_and_si256(rr[i], m7f), m7f);
        }
        transpose16x32(rr, tt);
        const auto put = [&](uint32_t at, __m256i h) VGPU_PTXF8_AVX512 {
          const __m512 f = _mm512_cvtph_ps(h);
          _mm512_store_pd(wd[at][2 * g], _mm512_cvtps_pd(_mm512_castps512_ps256(f)));
          _mm512_store_pd(wd[at][2 * g + 1], _mm512_cvtps_pd(_mm512_extractf32x8_ps(f, 1)));
        };
        for (uint32_t o = 0; o < 16; ++o) {
          const __m512i h = _mm512_and_si512(_mm512_slli_epi16(_mm512_cvtepi8_epi16(tt[o]), 7), _mm512_set1_epi16(static_cast<short>(0xBF80)));
          put(pos(o), _mm512_castsi512_si256(h));
          put(pos(16 + o), _mm512_extracti64x4_epi64(h, 1));
        }
      }
      for (uint32_t r = 0; r < nrows; ++r) {
        const float* q = qu.q.data() + (size_t{rows_q[r]} * qu.kb + kb) * 128 + p * 32;
        for (uint32_t half = 0; half < 2; ++half) {   // 8 vectors (64 columns) at a time
          __m512d d[8];
#pragma GCC unroll 8
          for (uint32_t v = 0; v < 8; ++v) d[v] = _mm512_cvtps_pd(_mm256_load_ps(&dsum[r][4 * half + v / 2][8 * (v % 2)]));
          for (uint32_t s = 0; s < 32; ++s) {
            const __m512d qs = _mm512_set1_pd(static_cast<double>(q[s]) * 256.0);
#pragma GCC unroll 8
            for (uint32_t v = 0; v < 8; ++v) d[v] = _mm512_fmadd_pd(_mm512_load_pd(wd[s][8 * half + v]), qs, d[v]);
          }
#pragma GCC unroll 8
          for (uint32_t v = 0; v < 8; ++v)
            _mm256_store_ps(&dsum[r][4 * half + v / 2][8 * (v % 2)], _mm512_cvt_roundpd_ps(d[v], _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
        }
      }
    }
    if (nan) return false;
    const __m512 b = _mm512_set1_ps(bs[kb]);
    for (uint32_t r = 0; r < nrows; ++r) {
      const __m512 as = _mm512_set1_ps(std::bit_cast<float>(qu.a_s[size_t{rows_q[r]} * qu.kb + kb]));
      for (uint32_t g = 0; g < 8; ++g)
        _mm512_store_ps(acc[r][g], _mm512_fmadd_ps(_mm512_mul_ps(_mm512_load_ps(dsum[r][g]), as), b, _mm512_load_ps(acc[r][g])));
    }
  }
  for (uint32_t r = 0; r < nrows; ++r)
    for (uint32_t g = 0; g < 8; ++g) _mm512_storeu_ps(reinterpret_cast<float*>(out + r * 128 + g * 16), _mm512_load_ps(acc[r][g]));
  return true;
}
#undef VGPU_PTXF8_AVX512
#endif

// The rows quantised per K block as the kernel does: amax, a_s = div.full(amax, 448), q = E4M3(div.full(a, max(a_s, 1e-12))), with the
// interpreter's div.full, max and E4M3 encoder; q stored in chain order. Round 23 (docs/qwen4-ops.md): rows with the same bf16 values are
// quantised once (decode gives every routed expert the same token's row: 8 copies, or one row read 8 times through stride_am 0), and the
// (row, K block) pieces, which do not depend on each other, are spread over the interpreter's workers when there are many (prefill). qrow[i] is row i's index in qu.
// Returns 0, or 1 when memory is not what load_run serves, 2 when an activation is NaN or infinite (the launch then stays in the simulator).
inline int quantise_rows(const MemoryManager& mem, const std::vector<uint64_t>& addr, uint32_t K, unsigned nthreads, Quant& qu,
                         std::vector<uint32_t>& qrow) {
  const uint32_t KB = K / 128;
  std::vector<uint16_t> raw;                       // the distinct rows' bf16 values, one after another
  std::unordered_multimap<uint64_t, uint32_t> by_hash;
  std::unordered_map<uint64_t, uint32_t> by_addr;
  std::vector<uint16_t> row(K);
  qrow.resize(addr.size());
  for (size_t i = 0; i < addr.size(); ++i) {
    if (auto it = by_addr.find(addr[i]); it != by_addr.end()) { qrow[i] = it->second; continue; }
    if (!mem.load_run(addr[i], row.data(), uint64_t{2} * K, 2)) return 1;
    uint64_t h = 1469598103934665603ull;
    for (uint32_t k = 0; k < K; ++k) h = (h ^ row[k]) * 1099511628211ull;
    uint32_t found = ~0u;
    for (auto [it, end] = by_hash.equal_range(h); it != end; ++it)
      if (std::memcmp(raw.data() + size_t{it->second} * K, row.data(), size_t{2} * K) == 0) { found = it->second; break; }
    if (found == ~0u) {
      found = static_cast<uint32_t>(raw.size() / K);
      raw.insert(raw.end(), row.begin(), row.end());
      by_hash.emplace(h, found);
    }
    by_addr.emplace(addr[i], found);
    qrow[i] = found;
  }
  const uint64_t nq = raw.size() / K;
  qu.kb = KB;
  qu.a_s.assign(nq * KB, 0);
  qu.q.assign(nq * KB * 128, 0.0f);
  std::atomic<uint64_t> next{0};
  std::atomic<int> bad{0};
  const auto body = [&](unsigned) {
    for (;;) {
      const uint64_t u = next.fetch_add(1, std::memory_order_relaxed);
      if (u >= nq * KB || bad.load(std::memory_order_relaxed)) return;
      const uint16_t* a = raw.data() + u * 128;   // (row u / KB, block u % KB: rows are K = 128 KB values long)
      uint32_t amax = 0, x[128];
      for (uint32_t k = 0; k < 128; ++k) {
        x[k] = uint32_t{a[k]} << 16;
        if ((x[k] & 0x7F800000u) == 0x7F800000u) return bad.store(2);
        amax = Engine::max32(amax, x[k] & 0x7FFFFFFFu);
      }
      const uint32_t as = Engine::div_full(amax, 0x43E00000u);   // 448
      const uint32_t den = Engine::max32(as, 0x2B8CBCCCu);       // 1e-12
      qu.a_s[u] = as;
      float* q = qu.q.data() + u * 128;
      for (uint32_t c = 0; c < 128; ++c) {
        const float v = std::bit_cast<float>(Engine::div_full(x[kChain(c)], den));
        q[c] = e4m3_value(double_to_fp8(static_cast<double>(v), kE4M3, true));   // (OpCvtFp8's encoder)
      }
    }
  };
  // (A piece is a few microseconds and waking the workers costs up to a few hundred (measured, docs/qwen4-ops.md): decode's one distinct
  // row stays on this thread; prefill's many rows go to the workers, 64 pieces to a thread at least.)
  const unsigned threads = static_cast<unsigned>(std::min<uint64_t>(nthreads ? nthreads : 1u, nq * KB / 64));
  if (threads <= 1) body(0);
  else run_parallel(threads, body);
  return bad.load();
}

// check mode: what the host computed for the launch the simulator is about to run.
struct Pending {
  bool armed = false;
  uint64_t print = 0, launch = 0;
  std::string key;
  std::vector<uint64_t> addr;      // one per (row, pid_n): the 256 bytes at C
  std::vector<uint16_t> bytes;     // 128 bf16 per address
};
inline Pending& pending() {
  static thread_local Pending p;
  return p;
}

inline std::mutex& keys_mu() {
  static std::mutex mu;
  return mu;
}
// Launches of each key seen so far (checked ones and trusted ones).
inline std::unordered_map<std::string, uint64_t>& keys() {
  static std::unordered_map<std::string, uint64_t> k;
  return k;
}

inline void dump(const char* dir, uint64_t n, const char* what, const Pending& p, const std::vector<uint16_t>& v) {
  char path[4096];
  std::snprintf(path, sizeof path, "%s/launch%03llu.%s.bin", dir, (unsigned long long)n, what);
  if (std::FILE* f = std::fopen(path, "wb")) {
    std::fwrite(v.data(), 2, v.size(), f);
    std::fclose(f);
  }
  if (what[0] == 'h') {
    std::snprintf(path, sizeof path, "%s/launch%03llu.txt", dir, (unsigned long long)n);
    if (std::FILE* f = std::fopen(path, "w")) {
      std::fprintf(f, "key %s\nsegments %zu (each 128 bf16 at C)\n", p.key.c_str(), p.addr.size());
      std::fclose(f);
    }
  }
}

// After the simulator ran a checked launch: its bytes against the host's. One difference turns the print off.
inline void verify_pending(const MemoryManager& mem) {
  Pending& p = pending();
  if (!p.armed) return;
  p.armed = false;
  std::vector<uint16_t> got(p.bytes.size());
  for (size_t i = 0; i < p.addr.size(); ++i) mem.read(p.addr[i], got.data() + 128 * i, 256);
  uint64_t bad = 0, first = 0;
  for (size_t i = 0; i < got.size(); ++i)
    if (got[i] != p.bytes[i]) {
      if (!bad) first = i;
      ++bad;
    }
  static std::atomic<uint64_t> dumped{0};
  if (const char* dir = std::getenv("VGPU_TURBO_FP8_GROUPED_DUMP"); dir && *dir) {
    const uint64_t n = dumped.fetch_add(1);
    if (n < 8) dump(dir, n, "host", p, p.bytes), dump(dir, n, "sim", p, got);
  }
  if (bad) {
    tally().checked_diff.fetch_add(1, std::memory_order_relaxed);
    off_print(p.print, true);
    std::fprintf(stderr,
                 "[vgpu][turbo] fp8 grouped: the host result differs from the simulator's (%llu of %zu values, first at %llu: simulator 0x%04x, "
                 "host 0x%04x) for %s; the host path is off for this kernel build\n",
                 (unsigned long long)bad, got.size(), (unsigned long long)first, got[first], p.bytes[first], p.key.c_str());
  } else {
    tally().checked_same.fetch_add(1, std::memory_order_relaxed);
    if (trace_on()) std::fprintf(stderr, "[vgpu][turbo] fp8 grouped: checked, same bytes (%zu values) for %s\n", got.size(), p.key.c_str());
  }
}

// launch_grid's question: true when the launch has been run here (`stats` is then its result).
inline bool try_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                       const DeviceProfile& profile, const LaunchEnv& env, bool plain, unsigned nthreads, LaunchStats& stats) {
  if (fn.name.size() != sizeof kName - 1 || fn.name != kName) return false;
  pending().armed = false;
  if (!vgpu::simd::turbo::cpu_turbo_enabled() || !enabled()) return false;
  const Variant* var = variant_of(fn);
  if (!var) return false;
  Tally& t = tally();
  if (off_print(var->print)) { t.off.fetch_add(1, std::memory_order_relaxed); return false; }
  // The mma's sum must be turbo's sequential one (a VGPU_TC_EXACT the user set keeps the device's model).
  if (!plain || ptxkp::diagnostic_on(env, mem) || !vgpu::exec::tc86::turbo_cpu()) { t.diagnostics.fetch_add(1, std::memory_order_relaxed); return false; }
  if (var->sm120 && !sm120_sum_in_force(profile)) { t.diagnostics.fetch_add(1, std::memory_order_relaxed); return false; }   // (patch 0233)
  Args a;
  const auto no = [&](std::atomic<uint64_t>& why, int line = 0) {
    why.fetch_add(1, std::memory_order_relaxed);
    if (trace_refusals())
      std::fprintf(stderr,
                   "[vgpu][turbo] fp8 grouped: refused at line %d: print=0x%016llx grid=%ux%ux%u block=%u S=%d N=%d K=%d stride_am=%d stride_be=%d "
                   "stride_bn=%d stride_cm=%d stride_bs_e=%d stride_bs_n=%d E=%d\n",
                   line, (unsigned long long)var->print, eff.grid[0], eff.grid[1], eff.grid[2], eff.block[0], a.S, a.N, a.K, a.stride_am, a.stride_be,
                   a.stride_bn, a.stride_cm, a.stride_bs_e, a.stride_bs_n, a.num_experts);
    return false;
  };
  if (!read_args(fn, args, a)) return no(t.shape, __LINE__);
  if (eff.block != std::array<uint32_t, 3>{32 * var->warps, 1, 1} || eff.grid[2] != 1 || (profile.warp_size && profile.warp_size != 32)) return no(t.shape, __LINE__);
  if (var->block_m > 16 || a.K <= 0 || a.K % 128 || a.num_experts <= 0 || a.num_experts > (1 << 20) || a.stride_bn < a.K || a.stride_am < 0)
    return no(t.shape, __LINE__);
  const uint32_t gx = eff.grid[0], gy = eff.grid[1], KB = static_cast<uint32_t>(a.K) / 128, E = static_cast<uint32_t>(a.num_experts);
  if (!gx || !gy || int64_t{a.stride_cm} < int64_t{gy} * 128) return no(t.shape, __LINE__);   // (rows of C that overlap: the program order would show)
  // The kernel's 32-bit products: column * stride_bn, pid_n * stride_bs_n (and kb added), row * stride_am, row * stride_cm.
  if (int64_t{gy} * 128 * a.stride_bn + a.K > INT32_MAX || int64_t{gy} * a.stride_bs_n + KB > INT32_MAX || a.stride_bs_n < 0 || a.stride_be < 0 ||
      a.stride_bs_e < 0)
    return no(t.shape, __LINE__);
  if ((a.A & 1) || (a.C & 1) || (a.Bs & 3) || (a.offsets & 3) || (a.tile_offsets & 3)) return no(t.memory, __LINE__);

  // The programs that store: the binary search, as the kernel makes it.
  std::vector<int32_t> toff(E), offs(E);
  if (!mem.load_run(a.tile_offsets, toff.data(), uint64_t{4} * E, 4) || !mem.load_run(a.offsets, offs.data(), uint64_t{4} * E, 4)) return no(t.memory, __LINE__);
  const int32_t total = toff[E - 1];
  std::vector<Tile> tiles;
  std::vector<uint32_t> rows;   // global rows, tile by tile
  for (uint32_t pm = 0; pm < gx; ++pm) {
    if (static_cast<int32_t>(pm) >= total) break;   // (pid_m >= total_tiles: the program returns; pm only grows)
    int32_t lo = 0, hi = static_cast<int32_t>(E);
    for (uint32_t i = 0; i < var->bitlen; ++i) {
      const int32_t mid = (lo + hi) >> 1;
      if (mid < 0 || mid >= static_cast<int32_t>(E)) return no(t.shape, __LINE__);
      const bool left = toff[mid] <= static_cast<int32_t>(pm);
      lo = left ? mid + 1 : lo;
      hi = left ? hi : mid;
    }
    if (lo < 0 || lo >= static_cast<int32_t>(E)) return no(t.shape, __LINE__);
    const int64_t e = lo;
    const int32_t prev = static_cast<int32_t>(std::max<int64_t>(e - 1, 0));
    const int32_t start = e == 0 ? 0 : offs[prev], end = offs[e];
    const int32_t m_exp = static_cast<int32_t>(static_cast<uint32_t>(end) - static_cast<uint32_t>(start));
    const int32_t tile_start = e == 0 ? 0 : toff[prev];
    const int32_t m_off = static_cast<int32_t>((static_cast<uint32_t>(pm) - static_cast<uint32_t>(tile_start)) * var->block_m);
    Tile tl{e, pm, static_cast<uint32_t>(rows.size()), 0};
    for (uint32_t i = 0; i < var->block_m; ++i) {
      const int64_t am = int64_t{m_off} + i;
      if (am != static_cast<int32_t>(am)) return no(t.shape, __LINE__);
      if (static_cast<int32_t>(am) >= m_exp) continue;
      const int64_t row = int64_t{start} + am;
      if (row < 0 || row != static_cast<int32_t>(row) || row * a.stride_am + a.K > INT32_MAX || row * a.stride_cm + int64_t{gy} * 128 > INT32_MAX)
        return no(t.shape, __LINE__);
      rows.push_back(static_cast<uint32_t>(row));
      ++tl.count;
    }
    if (tl.count) tiles.push_back(tl);
  }
  // Two programs that store one row would make the order of the programs visible.
  {
    std::vector<uint32_t> sorted = rows;
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) return no(t.shape, __LINE__);
  }
  const uint64_t nrows = rows.size();

  // Ranges for the overlap test.
  // (One range per tensor: a hull of two tensors, Offsets and TileOffsets, can hold C between them.)
  Range r_c, r_a, r_b, r_bs, r_off, r_toff;
  r_off.add(a.offsets, uint64_t{4} * E), r_toff.add(a.tile_offsets, uint64_t{4} * E);
  for (uint32_t row : rows) {
    r_a.add(a.A + uint64_t{2} * row * static_cast<uint64_t>(a.stride_am), uint64_t{2} * static_cast<uint64_t>(a.K));
    r_c.add(a.C + uint64_t{2} * row * static_cast<uint64_t>(a.stride_cm), uint64_t{256} * gy);
  }
  for (const Tile& tl : tiles) {
    r_b.add(a.B + static_cast<uint64_t>(tl.expert) * static_cast<uint64_t>(a.stride_be), uint64_t{gy} * 128 * static_cast<uint64_t>(a.stride_bn));
    r_bs.add(a.Bs + 4 * (static_cast<uint64_t>(tl.expert) * static_cast<uint64_t>(a.stride_bs_e)), uint64_t{4} * (uint64_t{gy - 1} * a.stride_bs_n + KB));
  }
  if (r_c.overlaps(r_a)) return no(t.shape, __LINE__);
  if (r_c.overlaps(r_b)) return no(t.shape, __LINE__);
  if (r_c.overlaps(r_bs)) return no(t.shape, __LINE__);
  if (r_c.overlaps(r_off)) return no(t.shape, __LINE__);
  if (r_c.overlaps(r_toff)) return no(t.shape, __LINE__);

  // The rows, quantised per K block as the kernel does (each distinct row once).
  Quant qu;
  std::vector<uint32_t> qrow;
  {
    std::vector<uint64_t> addr(nrows);
    for (uint64_t ri = 0; ri < nrows; ++ri) addr[ri] = a.A + uint64_t{2} * rows[ri] * static_cast<uint64_t>(a.stride_am);
    if (const int f = quantise_rows(mem, addr, static_cast<uint32_t>(a.K), nthreads, qu, qrow)) return no(f == 2 ? t.values : t.memory, __LINE__);
  }

  // The work: every (tile, pid_n), on the pool.
  std::vector<Work> work;
  work.reserve(tiles.size() * gy);
  for (uint32_t ti = 0; ti < tiles.size(); ++ti)
    for (uint32_t pn = 0; pn < gy; ++pn) work.push_back({ti, pn});
  std::vector<uint32_t> res(nrows * uint64_t{gy} * 128);   // [row index][column]
  std::atomic<uint64_t> next{0};
  std::atomic<int> failed{0};   // 1 memory, 2 values
  const auto body = [&](unsigned) {
    try {
      std::vector<uint8_t> wbuf;
      std::vector<MemoryManager::ViewPiece> pieces;
      std::vector<float> bs(KB);
      std::vector<uint32_t> rq(var->block_m), out(var->block_m * 128);
      for (;;) {
        const uint64_t wi = next.fetch_add(1, std::memory_order_relaxed);
        if (wi >= work.size() || failed.load(std::memory_order_relaxed)) return;
        const Work& wk = work[wi];
        const Tile& tl = tiles[wk.tile];
        const uint64_t ldw = static_cast<uint64_t>(a.stride_bn);
        const uint64_t wlen = 127 * ldw + static_cast<uint64_t>(a.K);
        const uint64_t waddr = a.B + static_cast<uint64_t>(tl.expert) * static_cast<uint64_t>(a.stride_be) + uint64_t{wk.pid_n} * 128 * ldw;
        const uint8_t* w = nullptr;
        pieces.clear();
        if (mem.view_run(waddr, wlen, &pieces) && pieces.size() == 1 && pieces[0].host) {
          w = pieces[0].host;
        } else {
          wbuf.resize(wlen);
          if (!mem.load_run(waddr, wbuf.data(), wlen, 1)) return failed.store(1);
          w = wbuf.data();
        }
        const uint64_t bsaddr = a.Bs + 4 * (static_cast<uint64_t>(tl.expert) * static_cast<uint64_t>(a.stride_bs_e) + uint64_t{wk.pid_n} * a.stride_bs_n);
        if (!mem.load_run(bsaddr, bs.data(), uint64_t{4} * KB, 4)) return failed.store(1);
        for (float v : bs)
          if (!std::isfinite(v)) return failed.store(2);
        for (uint32_t r = 0; r < tl.count; ++r) rq[r] = qrow[tl.first + r];
        bool ok;
#if defined(__x86_64__) && defined(__GNUC__)
        if (use_avx512()) ok = (var->sm120 ? item_sm120_avx512 : item_avx512)(w, ldw, bs.data(), qu, rq.data(), tl.count, out.data());
        else
#endif
          ok = (var->sm120 ? item_sm120_scalar : item_scalar)(w, ldw, bs.data(), qu, rq.data(), tl.count, out.data());
        if (!ok) return failed.store(2);
        for (uint32_t r = 0; r < tl.count; ++r)
          std::memcpy(res.data() + (uint64_t{tl.first + r} * gy + wk.pid_n) * 128, out.data() + r * 128, 512);
      }
    } catch (...) {
      failed.store(1);
    }
  };
  const uint64_t macs = nrows * uint64_t{gy} * 128 * static_cast<uint64_t>(a.K);
  const unsigned threads = static_cast<unsigned>(std::min<uint64_t>({nthreads ? nthreads : 1u, work.size(), macs / (1u << 20) + 1}));
  if (threads <= 1) body(0);
  else run_parallel(threads, body);
  if (const int f = failed.load()) return no(f == 2 ? t.values : t.memory, __LINE__);

  // bf16, and a NaN keeps the simulator.
  std::vector<uint16_t> c16(res.size());
  for (size_t i = 0; i < res.size(); ++i) {
    if ((res[i] & 0x7FFFFFFFu) > 0x7F800000u) return no(t.values, __LINE__);
    c16[i] = to_bf16(res[i]);
  }
  if (const char* flip = std::getenv("VGPU_TURBO_FP8_GROUPED_TEST_FLIP"); flip && *flip == '1' && !c16.empty()) c16[0] ^= 1;   // (tests only)

  // Check, or trust.
  char keybuf[160];
  std::snprintf(keybuf, sizeof keybuf, "print=0x%016llx S=%d N=%d K=%d grid=%ux%u", (unsigned long long)var->print, a.S, a.N, a.K, gx, gy);
  bool check;
  {
    std::lock_guard<std::mutex> lock(keys_mu());
    check = keys()[keybuf]++ < check_count();
  }
  if (check) {
    Pending& p = pending();
    p.armed = true, p.print = var->print, p.key = keybuf;
    p.addr.clear();
    p.bytes = std::move(c16);
    for (uint64_t ri = 0; ri < nrows; ++ri)
      for (uint32_t pn = 0; pn < gy; ++pn) p.addr.push_back(a.C + uint64_t{2} * (uint64_t{rows[ri]} * static_cast<uint64_t>(a.stride_cm) + uint64_t{pn} * 128));
    return false;
  }
  for (uint64_t ri = 0; ri < nrows; ++ri)
    if (!mem.store_run(a.C + uint64_t{2} * rows[ri] * static_cast<uint64_t>(a.stride_cm), c16.data() + ri * uint64_t{gy} * 128, uint64_t{256} * gy, 2))
      return no(t.memory, __LINE__);   // (stores so far are the values the simulator now stores again)
  stats = LaunchStats{};
  stats.blocks = uint64_t{gx} * gy;
  stats.warps = stats.blocks * var->warps;
  t.taken.fetch_add(1, std::memory_order_relaxed);
  t.rows.fetch_add(nrows, std::memory_order_relaxed);
  return true;
}

}  // namespace ptxf8
