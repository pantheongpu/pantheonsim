// Turbo (patch 0039, docs/ergo-llamadec.md): more of llama.cpp's decode kernels run whole as host code. Included by
// ptx_host_kernels.inc (patch 0031), inside namespace ptxk, after its helpers (flush32, add_ftz, fma_ftz, half_to_f32, fastdiv, Range).
//
// After 0031 the kernels the interpreter still ran in an Ollama decode step were, by warp instructions (docs/ergo-ptxjit.md):
// flash_attn_stream_k_fixup<64, 4, 2> 39%, flash_attn_ext_f16<64, 64, 4, 2> 23%, mul_mat_vec_f<float, float, 1, 256> 8.7%, quantize_q8_1 8.5%.
// This file runs three of them as host code, with the bytes the interpreter stores, as Ollama v0.21.0's cuda_v13 library has them:
//
//   flash_attn_stream_k_fixup<64, 4, 2>                  (fattn-common.cuh: combines the partial results of a stream-k split)
//   mul_mat_vec_f<float, float, 1, 256, false>           (mmvf.cu: an f32 matrix-vector product, no fusion)
//   quantize_q8_1                                        (quantize.cu: f32 to q8_1 blocks of 32, one warp a block)
//
// flash_attn_ext_f16 (mma.sync tiles, ldmatrix, cp.async, f16 accumulation) is NOT here: see docs/ergo-llamadec.md.
//
// Recognition is ptx_kernel_match.inc's: the canonical name and print, so a rebuild that renames registers or labels is taken.
//
// SAME BITS. Each kernel is written from its PTX, instruction for instruction, in the kernel's order: the 32-bit integer arithmetic
// wraps where the PTX's does, the float operations are the engine's (Engine below calls the interpreter's own static helpers for
// max, abs, ex2.approx, div.approx, round-to-integer and the float-to-integer conversion; add/mul/fma with .ftz are 0031's, proven
// there), and the warp shuffles are done lane by lane for all 32 lanes. A launch is taken only when every lane of every warp that does
// any work is active (no shuffle reads an exited lane), every divisor the kernel divides by is non-zero and no division overflows
// (what div.s32 gives then is the interpreter's business), every address is one load_run / store_run serves, no two blocks write one
// byte, and no block reads what another writes. Nothing is stored before every result of the launch is computed.
//
// The approximate operations (ex2.approx, div.approx) are the engine's model of the card's unit (vgpu/exec/mufu_model.hpp); with that
// model off (VGPU_MUFU_EXACT=0) the kernels that use them stay in the interpreter.

// The interpreter's private static helpers (a friend of Interpreter: patch 0039 adds the declaration).
struct Engine {
  static uint32_t max_ftz(uint32_t a, uint32_t b) { return flush32(Interpreter::ptx_max32(flush32(a), flush32(b))); }
  static uint32_t abs_ftz(uint32_t x) { return static_cast<uint32_t>(Interpreter::float_sign_op(32, x, true, false)); }
  // ex2.approx.ftz.f32 (OpMath with the model on: approx32, nothing around it)
  static uint32_t ex2_ftz(uint32_t x) { return static_cast<uint32_t>(Interpreter::approx32(ptx::MathOp::Ex2, true, x)); }
  // div.approx.ftz.f32 (OpFloatBin: operands flushed, div_unit32 with the model on, the result flushed)
  static uint32_t div_approx_ftz(uint32_t a, uint32_t b) {
    return flush32(static_cast<uint32_t>(Interpreter::div_unit32(flush32(a), flush32(b), false, true)));
  }
  // cvt.rzi.f32.f32 (no .ftz): the integral value toward zero; a NaN is the canonical one
  static uint32_t cvt_rzi_f32(uint32_t x) {
    const double r = Interpreter::round_int(static_cast<double>(std::bit_cast<float>(x)), ptx::Round::Rzi);
    const float f = static_cast<float>(r);
    return std::isnan(f) ? 0x7FFFFFFFu : std::bit_cast<uint32_t>(f);
  }
  // cvt.rzi.ftz.s32.f32
  static uint32_t cvt_rzi_ftz_s32(uint32_t x) {
    double v = static_cast<double>(std::bit_cast<float>(x));
    if (v != 0 && std::fabs(v) < static_cast<double>(std::numeric_limits<float>::min())) v = std::copysign(0.0, v);
    return static_cast<uint32_t>(Interpreter::float_to_int_bits(Interpreter::round_int(v, ptx::Round::Rzi), 32, true, 32));
  }
  // cvt.rn.f16.f32
  static uint16_t cvt_rn_f16(uint32_t x) { return static_cast<uint16_t>(double_to_f16(static_cast<double>(std::bit_cast<float>(x)))); }
};

inline uint32_t sub_ftz(uint32_t a, uint32_t b) {
  return flush32(canon_nan32(std::bit_cast<uint32_t>(std::bit_cast<float>(flush32(a)) - std::bit_cast<float>(flush32(b)))));
}
// setp.ltu.ftz.f32: unordered or less than, operands flushed
inline bool ltu_ftz(uint32_t a, uint32_t b) {
  const float x = std::bit_cast<float>(flush32(a)), y = std::bit_cast<float>(flush32(b));
  return std::isnan(x) || std::isnan(y) || x < y;
}

// A division the PTX makes that the host code will not: a zero divisor or INT_MIN / -1. The launch is the interpreter's then.
struct Refuse {};
inline int32_t div_s32(int32_t a, int32_t b) {
  if (b == 0 || (a == INT32_MIN && b == -1)) throw Refuse{};
  return a / b;
}
inline int32_t rem_s32(int32_t a, int32_t b) {
  if (b == 0 || (a == INT32_MIN && b == -1)) throw Refuse{};
  return a % b;
}
inline int32_t wadd(int32_t a, int32_t b) { return static_cast<int32_t>(static_cast<uint32_t>(a) + static_cast<uint32_t>(b)); }
inline int32_t wmul(int32_t a, int32_t b) { return static_cast<int32_t>(static_cast<uint32_t>(a) * static_cast<uint32_t>(b)); }
inline int32_t wshl(int32_t a, int n) { return static_cast<int32_t>(static_cast<uint32_t>(a) << n); }
// div.s64 (C++ truncation; the kernel's u32 shortcut gives the same quotient for an operand below 2^32), never by zero here
inline int64_t div_s64(int64_t a, int64_t b) {
  if (b == 0 || (a == INT64_MIN && b == -1)) throw Refuse{};
  return a / b;
}

// The kinds of this file (0031's are 1 and 2; part 4 of round 19 uses its own range).
enum : int { kFixup64x4x2 = 10, kMmvfF32x256 = 11, kQuantizeQ81 = 12 };

constexpr char kFixupName[] = "_Z25flash_attn_stream_k_fixupILi64ELi4ELi2EEvPfPK6float2iiiii";
constexpr char kMmvfName[] = "_Z13mul_mat_vec_fIffLi1ELi256ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiS9_iii";
constexpr char kQuantizeName[] = "_Z13quantize_q8_1PKfPvlllllj5uint3";
// Canonical prints of Ollama v0.21.0's cuda_v13 libggml-cuda.so (sm_86 PTX), from tests/unit/ggml_dec_kernels.ptx.inc.
constexpr uint64_t kFixupPrint = 0x1c1fe20eea03fca9ull;
constexpr uint64_t kMmvfPrint = 0x2cd5365d2034d171ull;
constexpr uint64_t kQuantizePrint = 0x7b86913e42447c00ull;

static const bool kDecRegistered = register_kernels({{kFixupName, kFixupPrint, kFixup64x4x2, "fattn_fixup_64_4_2"},
                                                     {kMmvfName, kMmvfPrint, kMmvfF32x256, "mmvf_f32_256"},
                                                     {kQuantizeName, kQuantizePrint, kQuantizeQ81, "quantize_q8_1"}});

struct DecTally {
  std::atomic<uint64_t> taken[3]{}, shape[3]{}, memory[3]{};
  ~DecTally() {
    if (const char* v = std::getenv("VGPU_TURBO_PTX_KERNELS_TRACE"); v && *v && *v != '0') {
      static const char* const names[3] = {"fattn_fixup_64_4_2", "mmvf_f32_256", "quantize_q8_1"};
      for (int i = 0; i < 3; ++i)
        std::fprintf(stderr, "[vgpu][turbo] ptx host kernels: %s: %llu taken, left to the interpreter: %llu shape, %llu memory\n", names[i],
                     static_cast<unsigned long long>(taken[i].load()), static_cast<unsigned long long>(shape[i].load()),
                     static_cast<unsigned long long>(memory[i].load()));
    }
  }
};
inline DecTally& dec_tally() {
  static DecTally t;
  return t;
}

inline void dec_log(const char* what, const char* tag, const char* detail = "") {
  static const char* const path = std::getenv("VGPU_TURBO_PTX_KERNELS_LOG");
  if (!path || !*path) return;
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  if (std::FILE* f = std::fopen(path, "a")) {
    std::fprintf(f, "%s %s%s\n", what, tag, detail);
    std::fclose(f);
  }
}

// check mode for these kernels: the stores the host code would make, compared after the interpreter has run the launch.
struct PendingStores {
  bool armed = false;
  const char* tag = "";
  std::vector<std::pair<uint64_t, std::vector<uint8_t>>> runs;
};
inline PendingStores& pending_stores() {
  static thread_local PendingStores p;
  return p;
}
inline void verify_pending_stores(const MemoryManager& mem) {
  PendingStores& p = pending_stores();
  if (!p.armed) return;
  p.armed = false;
  uint64_t bad = 0, total = 0;
  std::vector<uint8_t> got;
  for (const auto& [addr, want] : p.runs) {
    got.resize(want.size());
    mem.read(addr, got.data(), got.size());
    total += want.size();
    for (size_t i = 0; i < want.size(); ++i)
      if (got[i] != want[i] && bad++ < 8 && check_mismatches().fetch_add(1) < 8)
        std::fprintf(stderr, "[vgpu][turbo] ptx host kernels CHECK: %s byte at 0x%llx: interpreter 0x%02x, host 0x%02x\n", p.tag,
                     static_cast<unsigned long long>(addr + i), got[i], want[i]);
  }
  char detail[96];
  std::snprintf(detail, sizeof detail, " bytes=%llu differing=%llu", static_cast<unsigned long long>(total), static_cast<unsigned long long>(bad));
  dec_log(bad ? "CHECK-DIFFERENT" : "check-same", p.tag, detail);
}

// The stores of a launch: made here (true), or handed to check mode.
inline bool commit_runs(MemoryManager& mem, std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& runs, uint32_t unit, bool check,
                        const char* tag) {
  if (check) {
    PendingStores& p = pending_stores();
    p.armed = true, p.tag = tag, p.runs = std::move(runs);
    return true;
  }
  for (const auto& [addr, bytes] : runs)
    if (!mem.store_run(addr, bytes.data(), bytes.size(), unit)) return false;   // (a run checked before: the first one fails or none)
  return true;
}

// No two runs share a byte. (Sorted by address.)
inline bool disjoint(std::vector<std::pair<uint64_t, uint64_t>> spans) {
  std::sort(spans.begin(), spans.end());
  for (size_t i = 1; i < spans.size(); ++i)
    if (spans[i].first < spans[i - 1].first + spans[i - 1].second) return false;
  return true;
}
inline bool overlaps_any(const std::vector<std::pair<uint64_t, uint64_t>>& spans, const Range& r) {
  for (const auto& [a, n] : spans) {
    Range s;
    s.add(a, n);
    if (s.overlaps(r)) return true;
  }
  return false;
}

template <size_t N>
inline bool param_sizes_are(const ptx::EntryFn& fn, const std::vector<std::vector<uint8_t>>& args, const uint32_t (&sizes)[N]) {
  if (fn.params.size() != N || args.size() != N) return false;
  for (size_t i = 0; i < N; ++i)
    if (fn.params[i].size != sizes[i] || args[i].size() != sizes[i] || fn.params[i].local_mem) return false;
  return true;
}
inline uint64_t arg_u64(const std::vector<std::vector<uint8_t>>& args, size_t i, size_t off = 0) {
  uint64_t v;
  std::memcpy(&v, args[i].data() + off, 8);
  return v;
}
inline uint32_t arg_u32(const std::vector<std::vector<uint8_t>>& args, size_t i, size_t off = 0) {
  uint32_t v;
  std::memcpy(&v, args[i].data() + off, 4);
  return v;
}

// Outcome of a launch function: Taken, or left to the interpreter for its shape or for memory.
enum class Took { Yes, Shape, Memory };

// ---- flash_attn_stream_k_fixup<64, 4, 2> -------------------------------------------------------------------------------------------

// The block (64 threads) and grid as the kernel reads them; a launch of llama.cpp's: grid (blocks_num, ncols1 = 4, ncols2 = 2).
inline Took fixup_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                         bool check) {
  static constexpr uint32_t sizes[7] = {8, 8, 4, 4, 4, 4, 4};
  if (!param_sizes_are(fn, args, sizes)) return Took::Shape;
  if (eff.block != std::array<uint32_t, 3>{64, 1, 1}) return Took::Shape;
  if (!vgpu::mufu::enabled()) return Took::Shape;
  const uint64_t dst = arg_u64(args, 0), fix = arg_u64(args, 1);
  const int32_t ne01 = static_cast<int32_t>(arg_u32(args, 2)), ne02 = static_cast<int32_t>(arg_u32(args, 3)),
                ne03 = static_cast<int32_t>(arg_u32(args, 4)), ne11 = static_cast<int32_t>(arg_u32(args, 5)),
                nbatch = static_cast<int32_t>(arg_u32(args, 6));
  const uint32_t gx = eff.grid[0], gy = eff.grid[1], gz = eff.grid[2];
  if (gx == 0 || gx > 0x7FFFFFFFu || gy > 0x7FFFFFFFu || gz > 0x7FFFFFFFu) return Took::Shape;
  if ((dst & 3) || (fix & 7)) return Took::Memory;
  struct Active {
    uint32_t bx, j, c;
    uint64_t dst_addr;
    std::array<uint32_t, 64> val;
  };
  std::vector<Active> act;
  std::vector<std::pair<uint64_t, uint64_t>> writes;
  Range reads_fix;
  try {
    // (the PTX's scalar prologue, register for register)
    const int32_t r3 = div_s32(wadd(wadd(ne11, nbatch), -1), nbatch);
    const int32_t r28 = wadd(ne01, 3);
    const int32_t r32 = wadd(r28, static_cast<int32_t>(static_cast<uint32_t>(r28 >> 31) >> 30)) >> 2;
    const int32_t r5 = wmul(r3, r32);
    const int32_t r35 = wadd(ne02, static_cast<int32_t>(static_cast<uint32_t>(ne02) >> 31)) >> 1;
    const int32_t r6 = wmul(r5, r35);
    const int32_t r36 = wmul(r6, ne03);
    const int64_t rd2 = r36, rd4 = static_cast<int64_t>(gx);
    std::vector<uint8_t> lane_buf(64 * 4);
    for (uint32_t c = 0; c < gz; ++c)
      for (uint32_t j = 0; j < gy; ++j)
        for (uint32_t bx = 0; bx < gx; ++bx) {
          const int32_t r4 = static_cast<int32_t>(bx), r1 = static_cast<int32_t>(j), r54 = static_cast<int32_t>(c);
          int32_t r88 = static_cast<int32_t>(div_s64(int64_t{r36} * int64_t{r4}, rd4));
          const int64_t rd8 = static_cast<int64_t>(static_cast<uint64_t>(rd2) * static_cast<uint64_t>(int64_t{wadd(r4, 1)}));
          const int32_t r8 = static_cast<int32_t>(div_s64(rd8, rd4));
          const int32_t r44 = div_s32(r8, r3), r9 = div_s32(r88, r3);
          const bool p18 = r9 == r44 ? rem_s32(r8, r3) != 0 : false;
          if (r88 == r8 || rem_s32(r88, r3) == 0 || p18) continue;
          const int32_t r10 = div_s32(r88, r6);
          const int32_t r48 = wadd(r88, -wmul(r10, r6));
          const int32_t r11 = div_s32(r48, r5);
          const int32_t r50 = wadd(r48, -wmul(r11, r5));
          const int32_t r12 = div_s32(r50, r3);
          if (wadd(wshl(r12, 2), r1) >= ne01) continue;
          // The block does the fixup. Its per-thread addresses: a base and the thread index.
          const int32_t r53 = wshl(r1, 1), r57 = wshl(ne01, 6);
          const int32_t r59 = wshl(wadd(wmul(r1, ne02), r54), 6), r60 = wshl(r12, 8);
          const int32_t r61 = wadd(wmul(r57, r10), r60), r63 = wshl(r11, 7);
          const auto r65_of = [&](int32_t t) { return wadd(wmul(r61, ne02), wadd(wadd(r59, t), r63)); };
          const auto rd12_of = [&](int32_t t) { return dst + static_cast<uint64_t>(int64_t{r65_of(t)} * 4); };
          Active a{bx, j, c, rd12_of(0), {}};
          for (int32_t t = 1; t < 64; ++t)
            if (rd12_of(t) != a.dst_addr + 4u * static_cast<uint32_t>(t)) return Took::Shape;
          if (!mem.load_run(a.dst_addr, a.val.data(), 256, 4)) return Took::Memory;   // f38
          const int32_t r68 = wadd(wadd(r53, r54), wshl(r4, 3));
          const uint64_t rd28 = fix + static_cast<uint64_t>(int64_t{r68} * 8);
          uint32_t f39f40[2];
          if (!mem.load_run(rd28, f39f40, 8, 8)) return Took::Memory;
          reads_fix.add(rd28, 8);
          uint32_t f39 = f39f40[0];
          std::array<uint32_t, 64> f40;
          f40.fill(f39f40[1]);
          const auto r87_of = [&](int32_t t) {
            return wadd(wadd(wadd(wadd(t, wshl(r4, 9)), wshl(r1, 7)), wshl(r54, 6)), -512);
          };
          int32_t r87_0 = r87_of(0);
          int32_t r86 = wadd(wadd(wadd(r54, wshl(wadd(static_cast<int32_t>(gx), r4), 3)), r53), -8);
          int64_t rd39 = static_cast<int64_t>(static_cast<uint64_t>(rd2) * static_cast<uint64_t>(int64_t{wadd(r4, -1)}));
          const uint64_t rd14 = static_cast<uint32_t>(wshl(static_cast<int32_t>(gx), 5));
          std::array<uint32_t, 64> f7;
          for (uint64_t iter = 0;; ++iter) {
            if (iter > uint64_t{gx} + 2) return Took::Shape;   // (a launch that is not llama.cpp's)
            const int32_t r18 = static_cast<int32_t>(div_s64(rd39, rd4));
            if (r88 == r18) {   // $L__BB25_23
              r87_0 = wadd(r87_0, -512), r86 = wadd(r86, -8), rd39 = static_cast<int64_t>(static_cast<uint64_t>(rd39) - static_cast<uint64_t>(rd2));
              r88 = r18;
              continue;
            }
            // f7 per thread: fix + 4 * (sext(r87) + rd14), contiguous over the threads
            const auto rd34_of = [&](int32_t t) {
              const int32_t r87 = wadd(r87_0, t);
              return fix + ((static_cast<uint64_t>(int64_t{r87}) + rd14) << 2);
            };
            const uint64_t rd34 = rd34_of(0);
            for (int32_t t = 1; t < 64; ++t)
              if (rd34_of(t) != rd34 + 4u * static_cast<uint32_t>(t)) return Took::Shape;
            if (!mem.load_run(rd34, f7.data(), 256, 4)) return Took::Memory;
            reads_fix.add(rd34, 256);
            const uint64_t rd36 = fix + uint64_t{static_cast<uint32_t>(r86)} * 8;
            uint32_t f2526[2];
            if (!mem.load_run(rd36, f2526, 8, 8)) return Took::Memory;
            reads_fix.add(rd36, 8);
            const uint32_t f25 = f2526[0], f26 = f2526[1];
            const uint32_t f10 = Engine::max_ftz(f39, f25);
            const uint32_t f11 = sub_ftz(f39, f10), f12 = sub_ftz(f25, f10);
            constexpr uint32_t kMinus20 = 0xC1A00000u, kLog2e = 0x3FB8AA3Bu;
            const uint32_t f36 = ltu_ftz(f11, kMinus20) ? 0u : Engine::ex2_ftz(mul_ftz(f11, kLog2e));
            const uint32_t f37 = ltu_ftz(f12, kMinus20) ? 0u : Engine::ex2_ftz(mul_ftz(f12, kLog2e));
            for (int t = 0; t < 64; ++t) {
              a.val[t] = fma_ftz(a.val[t], f36, mul_ftz(f7[t], f37));
              f40[t] = fma_ftz(f40[t], f36, mul_ftz(f26, f37));
            }
            if (rem_s32(r18, r3) == 0) break;
            const int32_t r85 = div_s32(r18, r3);
            f39 = f10;
            if (r85 < r9) break;
            r87_0 = wadd(r87_0, -512), r86 = wadd(r86, -8), rd39 = static_cast<int64_t>(static_cast<uint64_t>(rd39) - static_cast<uint64_t>(rd2));
            r88 = r18;
          }
          for (int t = 0; t < 64; ++t) a.val[t] = Engine::div_approx_ftz(a.val[t], f40[t]);
          writes.emplace_back(a.dst_addr, 256);
          act.push_back(a);
        }
  } catch (const Refuse&) {
    return Took::Shape;
  }
  // No block reads or writes what another block writes (each reads and writes its own 64 elements of dst), and dst is not read as fixup data.
  if (!disjoint(writes) || overlaps_any(writes, reads_fix)) return Took::Shape;
  std::vector<std::pair<uint64_t, std::vector<uint8_t>>> runs;
  runs.reserve(act.size());
  for (const Active& a : act) {
    std::vector<uint8_t> b(256);
    std::memcpy(b.data(), a.val.data(), 256);
    runs.emplace_back(a.dst_addr, std::move(b));
  }
  return commit_runs(mem, runs, 4, check, "fattn_fixup_64_4_2") ? Took::Yes : Took::Memory;
}

// ---- mul_mat_vec_f<float, float, 1, 256, false> ------------------------------------------------------------------------------------

// One row (block): thread t's chain acc = fma(x1, y1, fma(x0, y0, acc)) over its float2 pairs t, t + 256, ..., then the warp's butterfly
// (lane 0's sums: ((a0 + a16) + (a8 + a24)) ...), the eight warps' results and 24 zeros through the butterfly again, thread 0 stores.
inline void mmvf_chains_scalar(const uint32_t* x, const uint32_t* y, uint32_t ncols2, uint32_t* acc) {
  for (uint32_t t = 0; t < 256; ++t) {
    uint32_t s = 0;
    for (uint32_t k = t; k < ncols2; k += 256) {
      s = fma_ftz(x[2 * k], y[2 * k], s);
      s = fma_ftz(x[2 * k + 1], y[2 * k + 1], s);
    }
    acc[t] = s;
  }
}

#if defined(__x86_64__) && defined(__GNUC__)
#define VGPU_PTXK_AVX2 __attribute__((target("avx2,fma")))
// a subnormal operand to the zero of its sign (fma.ftz flushes its operands; ptxk_fix256 handles the result)
VGPU_PTXK_AVX2 inline __m256 ptxk_flush_in256(__m256 v) {
  const __m256i vi = _mm256_castps_si256(v);
  const __m256i tiny = _mm256_cmpeq_epi32(_mm256_and_si256(vi, _mm256_set1_epi32(0x7F800000)), _mm256_setzero_si256());
  return _mm256_castsi256_ps(_mm256_andnot_si256(_mm256_and_si256(tiny, _mm256_set1_epi32(0x7FFFFFFF)), vi));
}
// The 256 chains eight at a time: threads t .. t + 7 take floats 2t .. 2t + 15 of each pass (evens are x0, odds x1).
VGPU_PTXK_AVX2 inline void mmvf_chains_avx2(const uint32_t* x, const uint32_t* y, uint32_t ncols2, uint32_t* acc) {
  const float* xf = reinterpret_cast<const float*>(x);
  const float* yf = reinterpret_cast<const float*>(y);
  for (uint32_t t0 = 0; t0 < 256; t0 += 8) {
    __m256 s = _mm256_setzero_ps();
    if (t0 + 8 <= ncols2) {
      uint32_t k0 = t0;
      for (; k0 + 8 <= ncols2; k0 += 256) {
        const __m256 xa = _mm256_loadu_ps(xf + 2 * k0), xb = _mm256_loadu_ps(xf + 2 * k0 + 8);
        const __m256 ya = _mm256_loadu_ps(yf + 2 * k0), yb = _mm256_loadu_ps(yf + 2 * k0 + 8);
        // evens / odds of the 16, in the order 0 1 4 5 | 2 3 6 7 of the threads; put back to 0 .. 7
        const __m256i order = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
        const __m256 x0 = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(xa, xb, 0x88), order);
        const __m256 x1 = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(xa, xb, 0xDD), order);
        const __m256 y0 = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(ya, yb, 0x88), order);
        const __m256 y1 = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(ya, yb, 0xDD), order);
        s = ptxk_fix256(_mm256_fmadd_ps(ptxk_flush_in256(x0), ptxk_flush_in256(y0), s));
        s = ptxk_fix256(_mm256_fmadd_ps(ptxk_flush_in256(x1), ptxk_flush_in256(y1), s));
      }
      _mm256_storeu_ps(reinterpret_cast<float*>(acc + t0), s);
      // a last pass that covers only some of the eight threads
      if (k0 < ncols2)
        for (uint32_t t = t0; t < t0 + 8; ++t) {
          const uint32_t k = k0 + (t - t0);
          if (k >= ncols2) continue;
          uint32_t v = acc[t];
          v = fma_ftz(x[2 * k], y[2 * k], v);
          v = fma_ftz(x[2 * k + 1], y[2 * k + 1], v);
          acc[t] = v;
        }
    } else {
      for (uint32_t t = t0; t < t0 + 8; ++t) {
        uint32_t v = 0;
        for (uint32_t k = t; k < ncols2; k += 256) {
          v = fma_ftz(x[2 * k], y[2 * k], v);
          v = fma_ftz(x[2 * k + 1], y[2 * k + 1], v);
        }
        acc[t] = v;
      }
    }
  }
}
#undef VGPU_PTXK_AVX2
#endif

inline uint32_t butterfly_lane0(const uint32_t* v32) {
  uint32_t v[32];
  std::memcpy(v, v32, sizeof v);
  for (uint32_t half = 16; half >= 1; half >>= 1)
    for (uint32_t l = 0; l < half; ++l) v[l] = add_ftz(v[l], v[l + half]);
  return v[0];
}

inline uint32_t mmvf_row(const uint32_t* x, const uint32_t* y, uint32_t ncols2) {
  alignas(32) uint32_t acc[256];
#if defined(__x86_64__) && defined(__GNUC__)
  if (use_avx2()) mmvf_chains_avx2(x, y, ncols2, acc);
  else
#endif
    mmvf_chains_scalar(x, y, ncols2, acc);
  uint32_t warp[32] = {};   // data_mmv: zeros, then each warp's lane 0
  for (uint32_t w = 0; w < 8; ++w) warp[w] = butterfly_lane0(acc + 32 * w);
  return butterfly_lane0(warp);
}

inline Took mmvf_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                        unsigned nthreads, bool check) {
  static constexpr uint32_t sizes[18] = {8, 8, 8, 32, 8, 4, 4, 4, 4, 4, 12, 4, 4, 4, 12, 4, 4, 4};
  if (!param_sizes_are(fn, args, sizes)) return Took::Shape;
  if (eff.block != std::array<uint32_t, 3>{256, 1, 1} || eff.shared_bytes < 128) return Took::Shape;
  const uint64_t px = arg_u64(args, 0), py = arg_u64(args, 1), pids = arg_u64(args, 2), pdst = arg_u64(args, 4);
  const int32_t ncols2 = static_cast<int32_t>(arg_u32(args, 5)), nchan_y = static_cast<int32_t>(arg_u32(args, 6)),
                stride_row = static_cast<int32_t>(arg_u32(args, 7));
  const int32_t stride_col_dst = static_cast<int32_t>(arg_u32(args, 9));
  const uint32_t cr_mp = arg_u32(args, 10, 0), cr_l = arg_u32(args, 10, 4);
  const int32_t s_chan_x = static_cast<int32_t>(arg_u32(args, 11)), s_chan_y = static_cast<int32_t>(arg_u32(args, 12)),
                s_chan_dst = static_cast<int32_t>(arg_u32(args, 13));
  const uint32_t sr_mp = arg_u32(args, 14, 0), sr_l = arg_u32(args, 14, 4);
  const int32_t s_samp_x = static_cast<int32_t>(arg_u32(args, 15)), s_samp_y = static_cast<int32_t>(arg_u32(args, 16)),
                s_samp_dst = static_cast<int32_t>(arg_u32(args, 17));
  (void)stride_col_dst;   // (thread 0 stores: 0 * stride_col_dst)
  const uint32_t gx = eff.grid[0], gy = eff.grid[1], gz = eff.grid[2];
  const uint64_t rows = uint64_t{gx} * gy * gz;
  if (rows == 0 || rows > (uint64_t{1} << 28) || gx > 0x7FFFFFFFu || gy > 0x7FFFFFFFu || gz > 0x7FFFFFFFu) return Took::Shape;
  if (ncols2 > 0x7FFFFC00) return Took::Shape;
  const uint32_t n2 = ncols2 > 0 ? static_cast<uint32_t>(ncols2) : 0;   // threads below ncols2 have a chain
  if ((px & 7) || (py & 7) || (pdst & 3) || (pids & 3)) return Took::Memory;
  struct Chan {
    int64_t x_off, y_off;   // in floats, without the row's term (x) / the thread's (both)
    int64_t dst_off;        // without the row
  };
  std::vector<Chan> chans(uint64_t{gy} * gz);
  try {
    for (uint32_t z = 0; z < gz; ++z)
      for (uint32_t yb = 0; yb < gy; ++yb) {
        const int32_t r1 = static_cast<int32_t>(yb), r36 = static_cast<int32_t>(z);
        int32_t r94, r95;
        if (pids) {
          uint32_t id;
          if (!mem.load_run(pids + static_cast<uint64_t>(int64_t{r1} * 4), &id, 4, 4)) throw Took::Memory;
          r94 = static_cast<int32_t>(id);
          r95 = rem_s32(r1, nchan_y);
        } else {
          r94 = static_cast<int32_t>(fastdiv(static_cast<uint32_t>(r1), cr_mp, cr_l));
          r95 = r1;
        }
        const int32_t r39 = static_cast<int32_t>(fastdiv(static_cast<uint32_t>(r36), sr_mp, sr_l));
        Chan& c = chans[uint64_t{z} * gy + yb];
        // x: rd3 * rd4 + rd5 (+ rd6 the row, + 2t); y: rd7 * rd8 + rd9 (+ 2t); dst: sext(r1 * r27) + sext(r33) * rd7 (+ the row)
        c.x_off = static_cast<int64_t>(static_cast<uint64_t>(int64_t{r39}) * static_cast<uint64_t>(int64_t{s_samp_x}) +
                                       static_cast<uint64_t>(int64_t{wmul(r94, s_chan_x)}));
        c.y_off = static_cast<int64_t>(static_cast<uint64_t>(int64_t{r36}) * static_cast<uint64_t>(int64_t{s_samp_y}) +
                                       static_cast<uint64_t>(int64_t{wmul(r95, s_chan_y)}));
        c.dst_off = static_cast<int64_t>(static_cast<uint64_t>(int64_t{wmul(r1, s_chan_dst)}) +
                                         static_cast<uint64_t>(int64_t{s_samp_dst}) * static_cast<uint64_t>(int64_t{r36}));
      }
  } catch (const Refuse&) {
    return Took::Shape;
  } catch (Took t) {
    return t;
  }
  // Ranges (the address arithmetic must not wrap for these to be the kernel's: offsets far inside 2^61 floats).
  const auto sane = [](int64_t v) { return v > -(int64_t{1} << 60) && v < (int64_t{1} << 60); };
  std::vector<std::pair<uint64_t, uint64_t>> outs;
  outs.reserve(rows);
  Range r_x, r_y, r_ids;
  if (pids) r_ids.add(pids, uint64_t{4} * gy);
  for (uint64_t ci = 0; ci < chans.size(); ++ci) {
    const Chan& c = chans[ci];
    if (!sane(c.x_off) || !sane(c.y_off) || !sane(c.dst_off)) return Took::Shape;
    for (uint32_t r = 0; r < gx; ++r) {
      const int64_t row = int64_t{wmul(static_cast<int32_t>(r), stride_row)};
      const int64_t d = c.dst_off + int64_t{static_cast<int32_t>(r)};
      outs.emplace_back(pdst + static_cast<uint64_t>(d * 4), 4);
      if (n2) r_x.add(px + static_cast<uint64_t>((c.x_off + row) * 4), uint64_t{n2} * 8);
    }
    if (n2) r_y.add(py + static_cast<uint64_t>(c.y_off * 4), uint64_t{n2} * 8);
  }
  if (!disjoint(outs)) return Took::Shape;
  for (const Range* in : {&r_x, &r_y, &r_ids})
    if (overlaps_any(outs, *in)) return Took::Shape;

  std::vector<uint32_t> res(rows);
  std::atomic<uint64_t> next{0};
  std::atomic<bool> failed{false};
  constexpr uint64_t kChunk = 8;
  const uint64_t chunks = (rows + kChunk - 1) / kChunk;
  const uint64_t work = rows * (uint64_t{n2} + 64);
  const unsigned threads = static_cast<unsigned>(std::min<uint64_t>({nthreads ? nthreads : 1u, chunks, work / 16384 + 1}));
  const auto body = [&](unsigned) {
    try {
      std::vector<uint32_t> xb(size_t{n2} * 2 + 16), yv(size_t{n2} * 2 + 16);
      uint64_t have = ~uint64_t{0};
      for (;;) {
        const uint64_t ch = next.fetch_add(1, std::memory_order_relaxed);
        if (ch >= chunks || failed.load(std::memory_order_relaxed)) return;
        for (uint64_t i = ch * kChunk, end = std::min(rows, i + kChunk); i < end; ++i) {
          const uint64_t ci = i / gx;
          const uint32_t r = static_cast<uint32_t>(i % gx);
          const Chan& c = chans[ci];
          if (n2) {
            if (ci != have) {
              if (!mem.load_run(py + static_cast<uint64_t>(c.y_off * 4), yv.data(), uint64_t{n2} * 8, 8)) return failed.store(true);
              have = ci;
            }
            const int64_t row = int64_t{wmul(static_cast<int32_t>(r), stride_row)};
            if (!mem.load_run(px + static_cast<uint64_t>((c.x_off + row) * 4), xb.data(), uint64_t{n2} * 8, 8)) return failed.store(true);
          }
          res[i] = mmvf_row(xb.data(), yv.data(), n2);
        }
      }
    } catch (...) {
      failed.store(true);
    }
  };
  if (threads <= 1) body(0);
  else run_parallel(threads, body);
  if (failed.load()) return Took::Memory;
  std::vector<std::pair<uint64_t, std::vector<uint8_t>>> runs;
  runs.reserve(rows);
  // (one run per channel: its rows' results are contiguous, dst_off + row)
  for (uint64_t ci = 0; ci < chans.size(); ++ci) {
    const uint64_t a0 = pdst + static_cast<uint64_t>(chans[ci].dst_off * 4);
    std::vector<uint8_t> b(uint64_t{gx} * 4);
    std::memcpy(b.data(), res.data() + ci * gx, b.size());
    runs.emplace_back(a0, std::move(b));
  }
  return commit_runs(mem, runs, 4, check, "mmvf_f32_256") ? Took::Yes : Took::Memory;
}

// ---- quantize_q8_1 -------------------------------------------------------------------------------------------------------------------

// One warp: 32 consecutive elements (one block_q8_1 of 36 bytes). x: the 32 inputs (zero past ne00). out: the block's bytes.
inline void quantize_block(const uint32_t* x, uint8_t* out) {
  uint32_t amax[32], sum[32];
  for (int l = 0; l < 32; ++l) amax[l] = Engine::abs_ftz(x[l]), sum[l] = x[l];
  for (int k = 16; k >= 1; k >>= 1) {   // shfl.sync.bfly, lane by lane (each lane's own value first)
    uint32_t a2[32];
    for (int l = 0; l < 32; ++l) a2[l] = Engine::max_ftz(amax[l], amax[l ^ k]);
    std::memcpy(amax, a2, sizeof a2);
  }
  for (int k = 16; k >= 1; k >>= 1) {
    uint32_t s2[32];
    for (int l = 0; l < 32; ++l) s2[l] = add_ftz(sum[l], sum[l ^ k]);
    std::memcpy(sum, s2, sizeof s2);
  }
  constexpr uint32_t k127 = 0x42FE0000u;
  uint32_t d[32], t[32];
  bool zero[32];
  for (int l = 0; l < 32; ++l) {
    d[l] = Engine::div_approx_ftz(amax[l], k127);
    zero[l] = flush32(amax[l]) << 1 == 0;   // setp.eq.ftz.f32 amax, 0
    if (!zero[l]) t[l] = Engine::div_approx_ftz(x[l], d[l]);
  }
  {   // add.rz.ftz.f32 t, copysign(0.5, t): the host's round-toward-zero mode around the adds only
    const int prev = std::fegetround();
    std::fesetround(FE_TOWARDZERO);
    for (int l = 0; l < 32; ++l)
      if (!zero[l]) {
        volatile float a = std::bit_cast<float>(flush32(t[l])), b = std::bit_cast<float>((t[l] & 0x80000000u) | 0x3F000000u);
        volatile float s = a + b;
        t[l] = flush32(canon_nan32(std::bit_cast<uint32_t>(static_cast<float>(s))));
      }
    std::fesetround(prev);
  }
  for (int l = 0; l < 32; ++l) {
    const uint32_t q = zero[l] ? 0u : Engine::cvt_rzi_f32(t[l]);
    out[4 + l] = static_cast<uint8_t>(Engine::cvt_rzi_ftz_s32(q));
  }
  const uint16_t hd = Engine::cvt_rn_f16(d[0]), hs = Engine::cvt_rn_f16(sum[0]);
  std::memcpy(out, &hd, 2);
  std::memcpy(out + 2, &hs, 2);
}

inline Took quantize_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args,
                            MemoryManager& mem, unsigned nthreads, bool check) {
  static constexpr uint32_t sizes[9] = {8, 8, 8, 8, 8, 8, 8, 4, 12};
  if (!param_sizes_are(fn, args, sizes)) return Took::Shape;
  if (!vgpu::mufu::enabled()) return Took::Shape;
  const uint32_t bx = eff.block[0];
  if (eff.block[1] != 1 || eff.block[2] != 1 || bx == 0 || bx % 32 || bx > 1024) return Took::Shape;
  const uint64_t px = arg_u64(args, 0), pvy = arg_u64(args, 1);
  const int64_t ne00 = static_cast<int64_t>(arg_u64(args, 2)), s01 = static_cast<int64_t>(arg_u64(args, 3)),
                s02 = static_cast<int64_t>(arg_u64(args, 4)), s03 = static_cast<int64_t>(arg_u64(args, 5)),
                ne0 = static_cast<int64_t>(arg_u64(args, 6));
  const uint32_t ne1 = arg_u32(args, 7), mp = arg_u32(args, 8, 0), l = arg_u32(args, 8, 4), d2 = arg_u32(args, 8, 8);
  const uint32_t gx = eff.grid[0], gy = eff.grid[1], gz = eff.grid[2];
  if ((px & 3) || (pvy & 3)) return Took::Memory;
  // Elements i0 < min(ne0, gx * bx) do anything; whole warps only (a warp of a block_q8_1 never straddles the end).
  const int64_t lim = 1ll << 40;
  if (ne0 <= 0 || ne0 % 32 || ne0 > lim || ne00 > lim || std::llabs(s01) > lim || std::llabs(s02) > lim || std::llabs(s03) > lim)
    return Took::Shape;
  const int64_t cover = std::min<int64_t>(ne0, int64_t{gx} * bx);
  const int64_t nread = std::max<int64_t>(0, std::min(ne00, cover));
  if (cover <= 0 || uint64_t{gy} * gz == 0) return Took::Shape;
  struct Row {
    uint64_t x_addr;     // element 0's address (i0 = 0)
    uint64_t out_addr;   // block ib of i0 = 0
  };
  const uint64_t nrows = uint64_t{gy} * gz;
  if (nrows > (uint64_t{1} << 24)) return Took::Shape;
  std::vector<Row> rows(nrows);
  std::vector<std::pair<uint64_t, uint64_t>> outs;
  Range r_in;
  for (uint32_t z = 0; z < gz; ++z) {
    const uint32_t i3 = fastdiv(z, mp, l);
    const int64_t i2 = static_cast<int64_t>(uint64_t{z} - uint64_t{i3} * d2);   // (the PTX's 64-bit difference)
    if (std::llabs(i2) > lim) return Took::Shape;
    for (uint32_t y = 0; y < gy; ++y) {
      // i_cont = (ne1 * i2 + i1) * ne0 + i0: must stay a non-negative 64-bit number (the kernel's division by 32 of it)
      const __int128 base = (static_cast<__int128>(uint64_t{ne1} * z) + y) * ne0;
      if (base < 0 || base + cover > (static_cast<__int128>(1) << 62)) return Took::Shape;
      Row& r = rows[uint64_t{z} * gy + y];
      const __int128 xi = static_cast<__int128>(i3) * s03 + static_cast<__int128>(y) * s01 + static_cast<__int128>(i2) * s02;
      if (xi < -(static_cast<__int128>(1) << 60) || xi > (static_cast<__int128>(1) << 60)) return Took::Shape;
      r.x_addr = px + static_cast<uint64_t>(static_cast<int64_t>(xi) * 4);
      r.out_addr = pvy + static_cast<uint64_t>(static_cast<int64_t>(base / 32)) * 36;
      outs.emplace_back(r.out_addr, static_cast<uint64_t>(cover / 32) * 36);
      if (nread) r_in.add(r.x_addr, static_cast<uint64_t>(nread) * 4);
    }
  }
  if (!disjoint(outs) || overlaps_any(outs, r_in)) return Took::Shape;

  std::vector<std::pair<uint64_t, std::vector<uint8_t>>> runs(nrows);
  std::atomic<uint64_t> next{0};
  std::atomic<bool> failed{false};
  const uint64_t work = nrows * static_cast<uint64_t>(cover) * 8;
  const unsigned threads = static_cast<unsigned>(std::min<uint64_t>({nthreads ? nthreads : 1u, nrows, work / 65536 + 1}));
  const auto body = [&](unsigned) {
    try {
      std::vector<uint32_t> xs(static_cast<size_t>(cover) + 32);
      for (;;) {
        const uint64_t ri = next.fetch_add(1, std::memory_order_relaxed);
        if (ri >= nrows || failed.load(std::memory_order_relaxed)) return;
        const Row& r = rows[ri];
        std::fill(xs.begin(), xs.end(), 0u);
        if (nread && !mem.load_run(r.x_addr, xs.data(), static_cast<uint64_t>(nread) * 4, 4)) return failed.store(true);
        std::vector<uint8_t> out(static_cast<size_t>(cover / 32) * 36);
        for (int64_t b = 0; b < cover / 32; ++b) quantize_block(xs.data() + 32 * b, out.data() + 36 * b);
        runs[ri] = {r.out_addr, std::move(out)};
      }
    } catch (...) {
      failed.store(true);
    }
  };
  if (threads <= 1) body(0);
  else run_parallel(threads, body);
  if (failed.load()) return Took::Memory;
  // (unit 1: the bytes the kernel's u8 and u16 stores make; the 4-byte alignment its v2.u16 store needs is checked above)
  return commit_runs(mem, runs, 1, check, "quantize_q8_1") ? Took::Yes : Took::Memory;
}

// VGPU_TURBO_PTX_KERNELS_DEC=0: this file's kernels stay in the interpreter (0031's do not): what the A/B uses to tell the two apart.
inline bool dec_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("VGPU_TURBO_PTX_KERNELS_DEC");
    return !(v && v[0] == '0' && v[1] == '\0');
  }();
  return on;
}

// ---- dispatch ------------------------------------------------------------------------------------------------------------------------

// launch_grid's question for this file's kinds (try_launch has matched the kernel and checked the mode and the diagnostics).
inline bool dec_launch(int kind, const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args,
                       MemoryManager& mem, const DeviceProfile& profile, unsigned nthreads, bool check, LaunchStats& stats) {
  const int i = kind - kFixup64x4x2;
  static const char* const tags[3] = {"fattn_fixup_64_4_2", "mmvf_f32_256", "quantize_q8_1"};
  pending_stores().armed = false;
  Took took = Took::Shape;
  if (profile.warp_size && profile.warp_size != 32) took = Took::Shape;
  else if (kind == kFixup64x4x2) took = fixup_launch(fn, eff, args, mem, check);
  else if (kind == kMmvfF32x256) took = mmvf_launch(fn, eff, args, mem, nthreads, check);
  else if (kind == kQuantizeQ81) took = quantize_launch(fn, eff, args, mem, nthreads, check);
  DecTally& t = dec_tally();
  if (took != Took::Yes) {
    (took == Took::Shape ? t.shape[i] : t.memory[i]).fetch_add(1, std::memory_order_relaxed);
    dec_log(took == Took::Shape ? "interpreter-shape" : "interpreter-memory", tags[i]);
    pending_stores().armed = false;
    return false;
  }
  if (check) return false;   // the interpreter runs it; verify_pending_stores compares
  stats = LaunchStats{};
  stats.blocks = uint64_t{eff.grid[0]} * eff.grid[1] * eff.grid[2];
  stats.warps = stats.blocks * ((uint64_t{eff.block[0]} * eff.block[1] * eff.block[2] + 31) / 32);
  t.taken[i].fetch_add(1, std::memory_order_relaxed);
  dec_log("taken", tags[i]);
  return true;
}
