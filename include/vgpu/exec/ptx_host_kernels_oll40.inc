// Turbo (patch 0228, docs/cpuollama-r38.md): the K-quant kernels of Ollama run whole as host code. Included by src/exec/interpreter.cpp
// after ptx_host_kernels_oll.inc; launch_grid asks ptxo40::try_launch() after ptxol::, and launch() calls ptxo40::verify_pending() after the
// grid. 0031's float rules and canonical print, 0039's Engine, 0040's diagnostics, 0049's trust rules, unchanged.
//
// Why: the models `ollama pull` gives by default (llama3.1:8b, qwen3.5:4b) are Q4_K_M files, Q4_K and Q6_K weights. 0031, 0040, 0049 and 0057
// know the kernels of Q8_0 and F16 files in Ollama v0.21.0's library, so every product of such a model was the interpreter's: 95 to 99 % of
// a decode step. This file knows
//
//   mul_mat_vec_q<Q4_K | Q6_K | Q8_0, 1, has_fusion>       ggml-cuda/mmvq.cu, the matrix-vector product of a decode step
//   mul_mat_q<...>, mul_mat_q_few<...>                     mmq.cu, the product of a prompt (ptx_host_kernels_oll40_mmq.inc)
//   the quantisers, rms_norm, gated_delta_net              what surrounds them (ptx_host_kernels_oll40_misc.inc)
//   flash_attn_ext_f16<D, D, n1, 4>                        the attention (ptx_host_kernels_oll40_flash.inc)
//   flash_attn_ext_vec<D, 1>                               the same for one query column (ptx_host_kernels_oll40_vec.inc, patch 0248)
//   flash_attn_combine_results, ..._stream_k_fixup_uniform, mul_mat_q_stream_k_fixup, rope_norm (ptx_host_kernels_oll40_join.inc, patch 0248)
//   gated silu and sigmoid, concat_cont, cpy_scalar, ssm_conv_f32, k_bin_bcast  (ptx_host_kernels_oll40_elem.inc, patch 0248)
//
// of Ollama v0.40.21's cuda_v13 library (and mul_mat_vec_q<Q4_K> of v0.21.0's; its Q6_K form splits a superblock over 32 threads and
// is not here), by the mangled name and the canonical print
// (ptx_kernel_match.inc). Another build of the kernel is the interpreter's, as before.
//
// SAME BITS for mul_mat_vec_q. Thread t = 16 g + im of the 128 of a block (one row) sums the superblocks i = g, g + 8, g + 16, ... in rising
// order from +0:
//   Q4_K   v = im / 4, o = im % 4; bytes 4o..4o+3 and 16+4o..+3 of the 32 quant bytes v (low nibbles against y block 8i + 2v, high ones
//          against 8i + 2v + 1); A = sum(low * y), B = sum(high * y), a = sum(y), b = sum(y) over those bytes;
//          s = fma.ftz(dB, float(B * scale[2v + 1]), fma.ftz(dA, float(A * scale[2v]), +0)), m the same of a, b and the mins;
//          sum = add.ftz(sum, s d - m dmin), where ptxas and so the PTX frontend contract the first product:
//          fma(s, d, -(m * dmin)) (src/ptx/contract.cpp; VGPU_PTX_CONTRACT=0 leaves mul, mul, sub)
//   Q6_K   bytes 8im..8im+7 of ql with the two high bits from qh, against y block 8i + 4(im / 8) + (im % 8) / 4 and that + 2, minus 32 sum(y);
//          sum = fma.ftz(d, fma.ftz(dB, float(B * scaleB), fma.ftz(dA, float(A * scaleA), +0)), sum)
//   Q8_0   0031's row.
//   sm_75's body of the K-quant forms has 64 threads (patch 0248): i = g, g + 4, g + 8, ... for the four threads groups g, and two warps to add.
// then 0031's reduction (warps in order per lane, the butterfly 16, 8, 4, 2, 1), the fused bias and the fused gate's activation, whose
// approximate operations are the engine's model of the unit (Engine), once per row.
//   No operation of the K-quant sums can make a subnormal: every d and dmin is an f16 (a multiple of 2^-24) and every other factor an
// integer, so every term and every rounded partial sum is a multiple of 2^-48, or infinite or NaN. So .ftz never acts, and the wide paths make
// the plain IEEE operations; a NaN, once in a sum, stays, and is made the canonical one at the end. The int32 products are exact in f32 (below
// 2^24). A -0 the wide paths make where the kernel has +0 (a product by zero without the "+ 0" of its fma) goes into a sum that starts
// at +0 and so cannot show.
//
// ANY DOUBT IS THE INTERPRETER'S, as in 0049 and 0057: another print, a diagnostic, not a plain launch, a block that is not the kernel's, a
// directed rounding mode somewhere in the process, an address load_run / store_run does not serve, two rows storing one element, a store
// inside something another row reads. (A fused bias read from the very element the row stores is the ordinary in-place sum and is taken: a
// block reads its bias before it stores, and no other block touches it.) Nothing is written before the whole launch is computed. The first
// launch of every (kernel, shape) is run by the interpreter too and compared; a difference turns that kernel's build off for the process.
// NOT REPRODUCED: the counters (blocks and warps only); a run that reads counters is a diagnostic.
//
// Switches: VGPU_TURBO_PTX_KERNELS=0|check|force (0031's), VGPU_TURBO_OLL40=0 (only this file), VGPU_TURBO_OLL40_CHECK=<n>|all (default 1),
// VGPU_TURBO_OLL40_TRACE=1 (a tally at exit; 2: why a launch was refused), VGPU_TURBO_OLL40_ISA=scalar|avx2 (tests: a lesser path),
// VGPU_TURBO_OLL40_CARD=1|0 (vgpu/exec/oll40_card.hpp: patch 0248's kernels also with a card in use, or never),
// VGPU_TURBO_OLL40_TEST_FLIP=1 (tests: a host result made wrong on purpose).

namespace ptxo40 {

using ptxfa::param_sizes_are;
using ptxfa::print_of;
using ptxfa::Took;
using ptxfa::u32_at;
using ptxfa::u64_at;
using ptxk::add_ftz;
using ptxk::fma_ftz;
using ptxk::half_to_f32;
using ptxk::mul_ftz;
using ptxk::Range;
using ptxk::Refuse;
using ptxk::sub_ftz;
// (a friend of Interpreter: patch 0228 adds the declaration)
struct Engine : ptxk::Engine {
  static uint32_t tanh_approx(uint32_t x) { return static_cast<uint32_t>(Interpreter::approx32(ptx::MathOp::Tanh, false, x)); }
  static uint32_t min_ftz(uint32_t a, uint32_t b) { return ptxk::flush32(Interpreter::ptx_min32(ptxk::flush32(a), ptxk::flush32(b))); }
  static uint32_t rcp_ftz(uint32_t x) { return ptxk::flush32(static_cast<uint32_t>(Interpreter::approx32(ptx::MathOp::Rcp, true, ptxk::flush32(x)))); }
  static uint32_t rsqrt_ftz(uint32_t x) { return ptxk::flush32(static_cast<uint32_t>(Interpreter::approx32(ptx::MathOp::Rsqrt, true, ptxk::flush32(x)))); }
};

enum Which : int { kMmvq = 0, kMmq = 1, kMmqFew = 2, kMisc = 3, kFlash = 4, kVec = 5, kJoin = 6, kElem = 7 };
constexpr int kKinds = 8;
inline const char* kind_name(int i) { return i == kMmvq ? "mmvq" : i == kMmq ? "mmq" : i == kMmqFew ? "mmq few" : i == kMisc ? "misc" : i == kFlash ? "flash" : i == kVec ? "vec" : i == kJoin ? "join" : "elem"; }

struct Tally {
  std::atomic<uint64_t> taken[kKinds]{}, checked_same[kKinds]{}, checked_diff[kKinds]{}, other_build[kKinds]{}, diagnostics[kKinds]{}, shape[kKinds]{},
      memory[kKinds]{}, off[kKinds]{}, card[kKinds]{};
  ~Tally() {
    if (const char* v = std::getenv("VGPU_TURBO_OLL40_TRACE"); v && *v && *v != '0')
      for (int i = 0; i < kKinds; ++i)
        std::fprintf(stderr,
                     "[vgpu][turbo] oll40 %s: %llu taken, %llu checked the same, %llu checked DIFFERENT; left to the interpreter: %llu another "
                     "build, %llu a diagnostic on, %llu shape, %llu memory, %llu turned off, %llu a card in use\n",
                     kind_name(i), (unsigned long long)taken[i].load(), (unsigned long long)checked_same[i].load(),
                     (unsigned long long)checked_diff[i].load(), (unsigned long long)other_build[i].load(),
                     (unsigned long long)diagnostics[i].load(), (unsigned long long)shape[i].load(), (unsigned long long)memory[i].load(),
                     (unsigned long long)off[i].load(), (unsigned long long)card[i].load());
  }
};
inline Tally& tally() {
  static Tally t;
  return t;
}
inline bool enabled() {
  const char* v = std::getenv("VGPU_TURBO_OLL40");
  return !(v && v[0] == '0' && v[1] == '\0');
}
// (patch 0248) Whether its kernels leave this launch to the interpreter because the process uses a card (vgpu/exec/oll40_card.hpp).
inline bool added_stay_out() {
  return vgpu::exec::oll40_added_stay_out(vgpu::hostgpu::r28_env("VGPU_TURBO_OLL40_CARD"), vgpu::exec::t_host_card);
}
inline uint64_t check_count() {
  const char* v = std::getenv("VGPU_TURBO_OLL40_CHECK");
  if (!v || !*v) return 1;
  if (std::strcmp(v, "all") == 0) return ~uint64_t{0};
  return static_cast<uint64_t>(std::strtoull(v, nullptr, 10));
}
inline bool off_print(uint64_t print, bool set = false) {
  static std::mutex mu;
  static std::vector<uint64_t> off;
  std::lock_guard<std::mutex> lock(mu);
  if (set) {
    off.push_back(print);
    return true;
  }
  return std::find(off.begin(), off.end(), print) != off.end();
}
inline Took no(Took why, int line) {
  static const bool on = [] { const char* v = std::getenv("VGPU_TURBO_OLL40_TRACE"); return v && v[0] == '2'; }();
  if (on) std::fprintf(stderr, "[vgpu][turbo] oll40: %s refused at line %d\n", why == Took::Shape ? "shape" : "memory", line);
  return why;
}
#define VGPU_O40_SHAPE() no(Took::Shape, __LINE__)
#define VGPU_O40_MEMORY() no(Took::Memory, __LINE__)

using Runs = std::vector<std::pair<uint64_t, std::vector<uint8_t>>>;

// (patch 0248) These kernels' threads: the crew (crew.hpp), or with VGPU_TURBO_CREW=0 (or VGPU_HOST_GPU_DEFAULTS=0) the interpreter's pool.
inline bool crew_on() {
  static const bool on = [] {
    const char* v = vgpu::hostgpu::r28_env("VGPU_TURBO_CREW");
    return v && *v && *v != '0';
  }();
  return on;
}
template <class Body>
inline void run_parallel(unsigned n, Body&& body) {
  if (crew_on()) crewns::crew(n, body);
  else vgpu::exec::run_parallel(n, body);
}
struct Pending {
  bool armed = false;
  int which = 0;
  uint64_t print = 0;
  std::string key;
  Runs runs;
};
inline Pending& pending() {
  static thread_local Pending p;
  return p;
}
inline std::unordered_map<std::string, uint64_t>& keys() {
  static std::unordered_map<std::string, uint64_t> k;
  return k;
}
inline std::mutex& keys_mu() {
  static std::mutex mu;
  return mu;
}

inline void verify_pending(const MemoryManager& mem) {
  Pending& p = pending();
  if (!p.armed) return;
  p.armed = false;
  uint64_t bad = 0, total = 0, first = 0;
  uint8_t fs = 0, fh = 0;
  std::vector<uint8_t> got;
  for (const auto& [addr, want] : p.runs) {
    got.resize(want.size());
    mem.read(addr, got.data(), got.size());
    for (size_t i = 0; i < want.size(); ++i)
      if (got[i] != want[i] && !bad++) first = addr + i, fs = got[i], fh = want[i];
    total += want.size();
  }
  p.runs.clear();
  Tally& t = tally();
  if (bad) {
    t.checked_diff[p.which].fetch_add(1, std::memory_order_relaxed);
    off_print(p.print, true);
    std::fprintf(stderr,
                 "[vgpu][turbo] oll40: the host result differs from the interpreter's (%llu of %llu bytes, first at 0x%llx: interpreter 0x%02x, "
                 "host 0x%02x) for %s; the host path is off for this kernel build\n",
                 (unsigned long long)bad, (unsigned long long)total, (unsigned long long)first, fs, fh, p.key.c_str());
  } else {
    t.checked_same[p.which].fetch_add(1, std::memory_order_relaxed);
  }
  if (const char* path = std::getenv("VGPU_TURBO_PTX_KERNELS_LOG"); path && *path) {
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (std::FILE* f = std::fopen(path, "a")) {
      std::fprintf(f, "%s %s bytes=%llu differing=%llu\n", bad ? "CHECK-DIFFERENT" : "check-same", p.key.c_str(), (unsigned long long)total,
                   (unsigned long long)bad);
      std::fclose(f);
    }
  }
}

// ggml's type numbers, a superblock's (Q8_0: a block's) bytes and columns
enum : int { kQ8 = 8, kQ4K = 12, kQ6K = 14 };
constexpr uint32_t type_bytes(int t) { return t == kQ4K ? 144u : t == kQ6K ? 210u : 34u; }
constexpr uint32_t type_shift(int t) { return t == kQ8 ? 5u : 8u; }

// 0 scalar, 2 AVX2, 5 AVX-512 with VNNI
inline int isa() {
#if defined(__x86_64__) && defined(__GNUC__)
  static const int cpu = [] {
    const bool a2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    const bool a5 = a2 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
                    __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vnni");
    return a5 ? 5 : a2 ? 2 : 0;
  }();
  const char* v = std::getenv("VGPU_TURBO_OLL40_ISA");
  if (!v || !*v) return cpu;
  return std::strcmp(v, "scalar") == 0 ? 0 : std::strcmp(v, "avx2") == 0 ? std::min(cpu, 2) : cpu;
#else
  return 0;
#endif
}

// A device range read in place where its chunks are real, else through load_run. (at(): the bytes, or null having failed.)
struct Matrix {
  uint64_t base = 0, len = 0;
  uint32_t unit = 2;
  bool view = false;
  uint64_t first = 0, chunk = 0;   // bytes of the first piece, of every other but the last
  std::vector<MemoryManager::ViewPiece> pieces;
  void open(const MemoryManager& mem, uint64_t addr, uint64_t n, uint32_t u) {
    base = addr, len = n, unit = u, view = false;
    if (!n || n > (uint64_t{1} << 40) || !mem.view_run(addr, n, &pieces)) return;
    first = pieces[0].len, chunk = pieces.size() > 1 ? pieces[1].len : 0;
    for (size_t i = 1; i + 1 < pieces.size(); ++i)
      if (pieces[i].len != chunk) return;
    view = true;
  }
  const uint8_t* at(const MemoryManager& mem, uint64_t addr, uint64_t n, uint8_t* buf) const {
    if (view) {
      const uint64_t off = addr - base;
      const size_t i = off < first ? 0 : 1 + static_cast<size_t>((off - first) / chunk);
      const uint64_t in = off < first ? off : (off - first) % chunk;
      if (pieces[i].host && in + n <= pieces[i].len) return pieces[i].host + in;
    }
    return ptxkp::load_split(mem, addr, buf, n, unit) ? buf : nullptr;
  }
};

// ---- mul_mat_vec_q ---------------------------------------------------------------------------------------------------------------------

// One superblock's eight y blocks as the 16 threads of a superblock take them.
struct alignas(64) YSuper {
  int8_t a[2][64], b[2][64];   // the y bytes against the low (a) and the high (b) nibbles, in the order of the weights' bytes
  float da[16], db[16];        // cvt.f32.f16 of the y blocks' first half, per thread
  union {
    struct { float pa[16], pb[16]; };     // Q4_K: d * sum(y), exact (11 bits by 11)
    struct { int32_t sa[16], sb[16]; };   // Q6_K: 32 sum(y)
  };
};

inline void y_prepare(int type, const uint8_t* y, uint32_t n, YSuper* out) {
  for (uint32_t i = 0; i < n; ++i, y += 8 * ptxk::kQ81) {
    YSuper& s = out[i];
    const auto d = [&](uint32_t b) { uint16_t h; std::memcpy(&h, y + b * ptxk::kQ81, 2); return std::bit_cast<float>(half_to_f32(h)); };
    const auto q = [&](uint32_t b) { return reinterpret_cast<const int8_t*>(y + b * ptxk::kQ81 + 4); };
    if (type == kQ4K) {
      for (uint32_t v = 0; v < 4; ++v) {
        std::memcpy(&s.a[v / 2][32 * (v & 1)], q(2 * v), 32);
        std::memcpy(&s.b[v / 2][32 * (v & 1)], q(2 * v + 1), 32);
        const float d0 = d(2 * v), d1 = d(2 * v + 1);
        for (uint32_t o = 0; o < 4; ++o) {
          int32_t s0 = 0, s1 = 0;
          for (uint32_t k = 0; k < 4; ++k) {
            s0 += q(2 * v)[4 * o + k] + q(2 * v)[16 + 4 * o + k];
            s1 += q(2 * v + 1)[4 * o + k] + q(2 * v + 1)[16 + 4 * o + k];
          }
          const uint32_t t = 4 * v + o;
          s.da[t] = d0, s.db[t] = d1;
          s.pa[t] = d0 * static_cast<float>(s0), s.pb[t] = d1 * static_cast<float>(s1);
        }
      }
    } else {
      for (uint32_t j = 0; j < 2; ++j)
        for (uint32_t u = 0; u < 2; ++u) {
          const uint32_t A = 4 * j + u, B = A + 2;
          std::memcpy(&s.a[j][32 * u], q(A), 32);
          std::memcpy(&s.b[j][32 * u], q(B), 32);
          for (uint32_t w = 0; w < 4; ++w) {
            int32_t s0 = 0, s1 = 0;
            for (uint32_t k = 0; k < 8; ++k) s0 += q(A)[8 * w + k], s1 += q(B)[8 * w + k];
            const uint32_t t = 8 * j + 4 * u + w;
            s.da[t] = d(A), s.db[t] = d(B);
            s.sa[t] = 32 * s0, s.sb[t] = 32 * s1;
          }
        }
    }
  }
}

// Q4_K's 6-bit scales (sc[0..7]) and mins (sc[8..15]) from its 12 bytes, as the kernel's masks take them.
inline void q4k_scales(const uint8_t* x, uint32_t out[4]) {
  uint32_t a[3];
  std::memcpy(a, x + 4, 12);
  out[0] = a[0] & 0x3F3F3F3Fu;
  out[1] = (a[2] & 0x0F0F0F0Fu) | ((a[0] & 0xC0C0C0C0u) >> 2);
  out[2] = a[1] & 0x3F3F3F3Fu;
  out[3] = ((a[2] >> 4) & 0x0F0F0F0Fu) | ((a[1] & 0xC0C0C0C0u) >> 2);
}

// The threads' sums over the row's n superblocks, in gm + 1 groups of 16 (8, sm_75: 4). (The kernel's operations one by one, with .ftz and canonical NaNs.)
inline void row_scalar(int type, bool contract, const uint8_t* x, const YSuper* ys, uint32_t n, uint32_t gm, uint32_t* acc) {
  const auto fb = [](float f) { return std::bit_cast<uint32_t>(f); };
  const auto fi = [](int32_t v) { return std::bit_cast<uint32_t>(static_cast<float>(v)); };
  for (uint32_t i = 0; i < n; ++i, x += type_bytes(type)) {
    const YSuper& y = ys[i];
    uint32_t* const sum = acc + 16 * (i & gm);
    if (type == kQ4K) {
      uint32_t sc[4];
      q4k_scales(x, sc);
      uint8_t s[16];
      std::memcpy(s, sc, 16);
      uint16_t h[2];
      std::memcpy(h, x, 4);
      const uint32_t d = half_to_f32(h[0]), dmin = half_to_f32(h[1]);
      for (uint32_t t = 0; t < 16; ++t) {
        const uint32_t v = t / 4, o = t % 4;
        const uint8_t* const q = x + 16 + 32 * v;
        const int8_t* const ya = &y.a[v / 2][32 * (v & 1)];
        const int8_t* const yb = &y.b[v / 2][32 * (v & 1)];
        int32_t A = 0, B = 0, a = 0, b = 0;
        for (uint32_t k = 0; k < 4; ++k)
          for (uint32_t p : {4 * o + k, 16 + 4 * o + k}) A += (q[p] & 15) * ya[p], B += (q[p] >> 4) * yb[p], a += ya[p], b += yb[p];
        const uint32_t vs = fma_ftz(fb(y.db[t]), fi(B * s[2 * v + 1]), fma_ftz(fb(y.da[t]), fi(A * s[2 * v]), 0));
        const uint32_t vm = fma_ftz(fb(y.db[t]), fi(b * s[8 + 2 * v + 1]), fma_ftz(fb(y.da[t]), fi(a * s[8 + 2 * v]), 0));
        const uint32_t m = mul_ftz(vm, dmin);
        sum[t] = add_ftz(sum[t], contract ? fma_ftz(vs, d, m ^ 0x80000000u) : sub_ftz(mul_ftz(vs, d), m));
      }
    } else {
      uint16_t h;
      std::memcpy(&h, x + 208, 2);
      const uint32_t d = half_to_f32(h);
      for (uint32_t t = 0; t < 16; ++t) {
        const uint32_t j = t / 8, u = (t % 8) / 4, w = t % 4;
        const uint8_t *ql = x + 8 * t, *qh = x + 128 + 32 * j + 8 * w;
        const int8_t *ya = &y.a[j][32 * u + 8 * w], *yb = &y.b[j][32 * u + 8 * w];
        const int8_t* const sc = reinterpret_cast<const int8_t*>(x + 192) + 8 * j + (t % 8) / 2;
        int32_t A = 0, B = 0;
        for (uint32_t k = 0; k < 8; ++k) {
          const int32_t hi = qh[k] >> (2 * u);
          A += (((ql[k] & 15) | ((hi & 3) << 4)) - 32) * ya[k];
          B += (((ql[k] >> 4) | (((hi >> 4) & 3) << 4)) - 32) * yb[k];
        }
        sum[t] = fma_ftz(d, fma_ftz(fb(y.db[t]), fi(B * sc[4]), fma_ftz(fb(y.da[t]), fi(A * sc[0]), 0)), sum[t]);
      }
    }
  }
}

#if defined(__x86_64__) && defined(__GNUC__)
#define VGPU_O40_AVX2 __attribute__((target("avx2,fma,f16c")))
#define VGPU_O40_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")))

VGPU_O40_AVX2 inline void row_q4k_avx2(const uint8_t* x, const YSuper* ys, uint32_t n, uint32_t gm, uint32_t* acc) {
  const __m256i nib = _mm256_set1_epi8(15), one = _mm256_set1_epi16(1);
  for (uint32_t i = 0; i < n; ++i, x += 144) {
    const YSuper& y = ys[i];
    uint32_t sc[4];
    q4k_scales(x, sc);
    uint8_t s[16];
    std::memcpy(s, sc, 16);
    int32_t hw;
    std::memcpy(&hw, x, 4);
    const __m128 dd = _mm_cvtph_ps(_mm_cvtsi32_si128(hw));
    const __m128 d = _mm_shuffle_ps(dd, dd, 0), dmin = _mm_shuffle_ps(dd, dd, 0x55);
    for (uint32_t v = 0; v < 4; ++v) {
      const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 16 + 32 * v));
      const __m256i ya = _mm256_load_si256(reinterpret_cast<const __m256i*>(&y.a[v / 2][32 * (v & 1)]));
      const __m256i yb = _mm256_load_si256(reinterpret_cast<const __m256i*>(&y.b[v / 2][32 * (v & 1)]));
      const __m256i pa = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(q, nib), ya), one);
      const __m256i pb = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q, 4), nib), yb), one);
      const __m128i A = _mm_add_epi32(_mm256_castsi256_si128(pa), _mm256_extracti128_si256(pa, 1));
      const __m128i B = _mm_add_epi32(_mm256_castsi256_si128(pb), _mm256_extracti128_si256(pb, 1));
      const __m128 fa = _mm_cvtepi32_ps(_mm_madd_epi16(A, _mm_set1_epi32(s[2 * v]))), fbb = _mm_cvtepi32_ps(_mm_madd_epi16(B, _mm_set1_epi32(s[2 * v + 1])));
      const __m128 vs = _mm_fmadd_ps(_mm_load_ps(y.db + 4 * v), fbb, _mm_mul_ps(_mm_load_ps(y.da + 4 * v), fa));
      const __m128 vm = _mm_fmadd_ps(_mm_load_ps(y.pb + 4 * v), _mm_set1_ps(s[8 + 2 * v + 1]), _mm_mul_ps(_mm_load_ps(y.pa + 4 * v), _mm_set1_ps(s[8 + 2 * v])));
      const __m128 m = _mm_mul_ps(vm, dmin);
      float* const sum = reinterpret_cast<float*>(acc + 16 * (i & gm) + 4 * v);
      _mm_store_ps(sum, _mm_add_ps(_mm_load_ps(sum), _mm_fmsub_ps(vs, d, m)));
    }
  }
}

VGPU_O40_AVX2 inline void row_q6k_avx2(const uint8_t* x, const YSuper* ys, uint32_t n, uint32_t gm, uint32_t* acc) {
  const __m256i nib = _mm256_set1_epi8(15), top = _mm256_set1_epi8(0x30), one = _mm256_set1_epi16(1);
  for (uint32_t i = 0; i < n; ++i, x += 210) {
    const YSuper& y = ys[i];
    uint16_t h;
    std::memcpy(&h, x + 208, 2);
    const __m128 d = _mm_set1_ps(std::bit_cast<float>(half_to_f32(h)));
    const int8_t* const sc = reinterpret_cast<const int8_t*>(x + 192);
    for (uint32_t j = 0; j < 2; ++j) {
      const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 128 + 32 * j));
      for (uint32_t u = 0; u < 2; ++u) {
        const uint32_t t = 8 * j + 4 * u;
        const __m256i ql = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 64 * j + 32 * u));
        const __m256i hs = u ? _mm256_srli_epi16(qh, 2) : qh;
        const __m256i qa = _mm256_or_si256(_mm256_and_si256(ql, nib), _mm256_and_si256(_mm256_slli_epi16(hs, 4), top));
        const __m256i qb = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql, 4), nib), _mm256_and_si256(hs, top));
        const __m256i pa = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_load_si256(reinterpret_cast<const __m256i*>(&y.a[j][32 * u]))), one);
        const __m256i pb = _mm256_madd_epi16(_mm256_maddubs_epi16(qb, _mm256_load_si256(reinterpret_cast<const __m256i*>(&y.b[j][32 * u]))), one);
        // (sums of eight bytes: pairs of neighbours, then the two lanes' first halves side by side)
        const __m256i r = _mm256_permute4x64_epi64(_mm256_hadd_epi32(pa, pb), 0xD8);   // [A0 A1 A2 A3 | B0 B1 B2 B3]
        const __m128i A = _mm_sub_epi32(_mm256_castsi256_si128(r), _mm_load_si128(reinterpret_cast<const __m128i*>(y.sa + t)));
        const __m128i B = _mm_sub_epi32(_mm256_extracti128_si256(r, 1), _mm_load_si128(reinterpret_cast<const __m128i*>(y.sb + t)));
        const int8_t* const s = sc + 8 * j + 2 * u;
        const __m128 fa = _mm_mul_ps(_mm_cvtepi32_ps(A), _mm_setr_ps(s[0], s[0], s[1], s[1]));
        const __m128 fbb = _mm_mul_ps(_mm_cvtepi32_ps(B), _mm_setr_ps(s[4], s[4], s[5], s[5]));
        const __m128 vs = _mm_fmadd_ps(_mm_load_ps(y.db + t), fbb, _mm_mul_ps(_mm_load_ps(y.da + t), fa));
        float* const sum = reinterpret_cast<float*>(acc + 16 * (i & gm) + t);
        _mm_store_ps(sum, _mm_fmadd_ps(d, vs, _mm_load_ps(sum)));
      }
    }
  }
}

VGPU_O40_AVX512 inline void row_q4k_avx512(const uint8_t* x, const YSuper* ys, uint32_t n, uint32_t gm, uint32_t* acc) {
  const __m512i nib = _mm512_set1_epi8(15), zero = _mm512_setzero_si512();
  const __m128i ka = _mm_setr_epi8(0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6), kb = _mm_add_epi8(ka, _mm_set1_epi8(1));
  const __m128i kc = _mm_add_epi8(ka, _mm_set1_epi8(8)), kd = _mm_add_epi8(ka, _mm_set1_epi8(9));
  for (uint32_t i = 0; i < n; ++i, x += 144) {
    const YSuper& y = ys[i];
    uint32_t sc[4];
    q4k_scales(x, sc);
    const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sc));
    int32_t hw;
    std::memcpy(&hw, x, 4);
    const __m128 dd = _mm_cvtph_ps(_mm_cvtsi32_si128(hw));
    const __m512 d = _mm512_broadcastss_ps(dd), dmin = _mm512_broadcastss_ps(_mm_movehdup_ps(dd));
    const __m512i q0 = _mm512_loadu_si512(x + 16), q1 = _mm512_loadu_si512(x + 80);
    const __m512i a0 = _mm512_dpbusd_epi32(zero, _mm512_and_si512(q0, nib), _mm512_load_si512(y.a[0]));
    const __m512i a1 = _mm512_dpbusd_epi32(zero, _mm512_and_si512(q1, nib), _mm512_load_si512(y.a[1]));
    const __m512i b0 = _mm512_dpbusd_epi32(zero, _mm512_and_si512(_mm512_srli_epi16(q0, 4), nib), _mm512_load_si512(y.b[0]));
    const __m512i b1 = _mm512_dpbusd_epi32(zero, _mm512_and_si512(_mm512_srli_epi16(q1, 4), nib), _mm512_load_si512(y.b[1]));
    const __m512i A = _mm512_add_epi32(_mm512_shuffle_i32x4(a0, a1, 0x88), _mm512_shuffle_i32x4(a0, a1, 0xDD));
    const __m512i B = _mm512_add_epi32(_mm512_shuffle_i32x4(b0, b1, 0x88), _mm512_shuffle_i32x4(b0, b1, 0xDD));
    // (A and B are within 16 bits, the scales within 6)
    const __m512 fa = _mm512_cvtepi32_ps(_mm512_madd_epi16(A, _mm512_cvtepu8_epi32(_mm_shuffle_epi8(s, ka))));
    const __m512 fbb = _mm512_cvtepi32_ps(_mm512_madd_epi16(B, _mm512_cvtepu8_epi32(_mm_shuffle_epi8(s, kb))));
    const __m512 ma = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_shuffle_epi8(s, kc))), mb = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_shuffle_epi8(s, kd)));
    const __m512 vs = _mm512_fmadd_ps(_mm512_load_ps(y.db), fbb, _mm512_mul_ps(_mm512_load_ps(y.da), fa));
    const __m512 vm = _mm512_fmadd_ps(_mm512_load_ps(y.pb), mb, _mm512_mul_ps(_mm512_load_ps(y.pa), ma));
    const __m512 m = _mm512_mul_ps(vm, dmin);
    float* const sum = reinterpret_cast<float*>(acc + 16 * (i & gm));
    _mm512_store_ps(sum, _mm512_add_ps(_mm512_load_ps(sum), _mm512_fmsub_ps(vs, d, m)));
  }
}

VGPU_O40_AVX512 inline void row_q6k_avx512(const uint8_t* x, const YSuper* ys, uint32_t n, uint32_t gm, uint32_t* acc) {
  const __m512i nib = _mm512_set1_epi8(15), top = _mm512_set1_epi8(0x30), zero = _mm512_setzero_si512();
  const __m512i up = _mm512_setr_epi64(0, 0, 0, 0, 2, 2, 2, 2);
  const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), odd = _mm512_add_epi32(even, _mm512_set1_epi32(1));
  const __m128i ka = _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 8, 8, 9, 9, 10, 10, 11, 11), kb = _mm_add_epi8(ka, _mm_set1_epi8(4));
  for (uint32_t i = 0; i < n; ++i, x += 210) {
    const YSuper& y = ys[i];
    uint16_t h;
    std::memcpy(&h, x + 208, 2);
    const __m512 d = _mm512_set1_ps(_cvtsh_ss(h));
    const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + 192));
    __m512i pa[2], pb[2];
    for (int j = 0; j < 2; ++j) {
      const __m512i ql = _mm512_loadu_si512(x + 64 * j);
      const __m512i hs = _mm512_srlv_epi64(_mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 128 + 32 * j))), up);
      const __m512i qa = _mm512_or_si512(_mm512_and_si512(ql, nib), _mm512_and_si512(_mm512_slli_epi16(hs, 4), top));
      const __m512i qb = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(ql, 4), nib), _mm512_and_si512(hs, top));
      pa[j] = _mm512_dpbusd_epi32(zero, qa, _mm512_load_si512(y.a[j]));
      pb[j] = _mm512_dpbusd_epi32(zero, qb, _mm512_load_si512(y.b[j]));
    }
    const __m512i A = _mm512_sub_epi32(_mm512_add_epi32(_mm512_permutex2var_epi32(pa[0], even, pa[1]), _mm512_permutex2var_epi32(pa[0], odd, pa[1])),
                                       _mm512_load_si512(y.sa));
    const __m512i B = _mm512_sub_epi32(_mm512_add_epi32(_mm512_permutex2var_epi32(pb[0], even, pb[1]), _mm512_permutex2var_epi32(pb[0], odd, pb[1])),
                                       _mm512_load_si512(y.sb));
    // (integers below 2^24 as products of two exact floats: exact)
    const __m512 fa = _mm512_mul_ps(_mm512_cvtepi32_ps(A), _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(s, ka))));
    const __m512 fbb = _mm512_mul_ps(_mm512_cvtepi32_ps(B), _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(s, kb))));
    const __m512 vs = _mm512_fmadd_ps(_mm512_load_ps(y.db), fbb, _mm512_mul_ps(_mm512_load_ps(y.da), fa));
    float* const sum = reinterpret_cast<float*>(acc + 16 * (i & gm));
    _mm512_store_ps(sum, _mm512_fmadd_ps(d, vs, _mm512_load_ps(sum)));
  }
}

// 0031's reduction, for sums that no operation can make subnormal (the K-quants' own: see the head of the file).
VGPU_O40_AVX512 inline uint32_t reduce_avx512(const uint32_t* acc) {
  const float* const f = reinterpret_cast<const float*>(acc);
  __m512 v[2];
  for (int i = 0; i < 2; ++i) {
    v[i] = _mm512_add_ps(_mm512_load_ps(f + 16 * i), _mm512_load_ps(f + 32 + 16 * i));
    v[i] = _mm512_add_ps(v[i], _mm512_load_ps(f + 64 + 16 * i));
    v[i] = _mm512_add_ps(v[i], _mm512_load_ps(f + 96 + 16 * i));
  }
  const __m512 s16 = _mm512_add_ps(v[0], v[1]);
  const __m256 s8 = _mm256_add_ps(_mm512_castps512_ps256(s16), _mm512_extractf32x8_ps(s16, 1));
  const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
  const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
  return ptxk::canon_nan32(static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_castps_si128(_mm_add_ps(s2, _mm_shuffle_ps(s2, s2, 1))))));
}
#endif

// The row's result: n superblocks of x (Q8_0: blocks) against the prepared vector.
struct YRow {
  std::vector<YSuper> ks;       // Q4_K, Q6_K
  std::vector<uint8_t> raw;     // Q8_0: the blocks and
  std::vector<uint32_t> dy;     // their scales
};
// (with 64 threads the sums of the two warps that are not there stay +0, and no sum is a -0: every one starts at +0; adding them changes nothing)
inline uint32_t row_sum(int type, int level, bool contract, const uint8_t* x, const YRow& y, uint32_t n, uint32_t gm) {
  alignas(64) uint32_t acc[128];
  std::memset(acc, 0, sizeof acc);
  if (type == kQ8) {
    ptxk::mmvq_row(x, y.raw.data(), y.dy.data(), n, acc);
    return ptxk::mmvq_reduce(acc);
  }
#if defined(__x86_64__) && defined(__GNUC__)
  if (!contract && type == kQ4K) level = 0;   // (mul, mul, sub apart: the compiler would join them again)
  if (level == 5) {
    type == kQ4K ? row_q4k_avx512(x, y.ks.data(), n, gm, acc) : row_q6k_avx512(x, y.ks.data(), n, gm, acc);
    return reduce_avx512(acc);
  }
  if (level == 2) {
    type == kQ4K ? row_q4k_avx2(x, y.ks.data(), n, gm, acc) : row_q6k_avx2(x, y.ks.data(), n, gm, acc);
    return ptxk::mmvq_reduce(acc);
  }
#endif
  row_scalar(type, contract, x, y.ks.data(), n, gm, acc);
  return ptxk::mmvq_reduce_scalar(acc);
}

// The fused activation of one row: v the product with its bias, g the gate's (the kernel's instructions, in order).
inline uint32_t glu(uint32_t op, uint32_t clamp, uint32_t v, uint32_t g) {
  constexpr uint32_t kOne = 0x3F800000u, kNegLog2e = 0xBFB8AA3Bu, kSeven = 0x40E00000u;
  const auto silu = [&](uint32_t x) { return Engine::div_approx_ftz(x, add_ftz(Engine::ex2_ftz(mul_ftz(x, kNegLog2e)), kOne)); };
  switch (op) {
    case 1: {
      const uint32_t half = mul_ftz(g, 0x3F000000u), t = fma_ftz(g, mul_ftz(g, 0x3D372713u), kOne);
      return mul_ftz(v, mul_ftz(half, add_ftz(Engine::tanh_approx(mul_ftz(mul_ftz(g, 0x3F4C422Au), t)), kOne)));
    }
    case 2: return mul_ftz(v, silu(g));
    case 3: {
      const uint32_t x = Engine::min_ftz(g, kSeven), w = Engine::max_ftz(Engine::min_ftz(v, kSeven), kSeven ^ 0x80000000u);
      const uint32_t e = Engine::ex2_ftz(mul_ftz(mul_ftz(x, 0x3FD9DB23u), kNegLog2e));
      const uint32_t s = Engine::div_approx_ftz(x, add_ftz(e, kOne));
      return mul_ftz(add_ftz(w, kOne), s);
    }
    case 6: {
      const uint32_t x = Engine::min_ftz(g, clamp), w = Engine::max_ftz(Engine::min_ftz(v, clamp), ptxk::flush32(clamp) ^ 0x80000000u);
      return mul_ftz(w, silu(x));
    }
    default: return mul_ftz(v, g);
  }
}

struct MmvqInstance {
  int type;
  bool fused;
  bool v40;      // Ollama v0.40.21's form (19 parameters, 80 bytes of fusion arguments), else v0.21.0's (18, 32)
  uint64_t print;
  const char* name;
  uint64_t print64 = 0;   // sm_75's: 64 threads a block
  uint32_t cols = 1;      // (patch 0248) y columns (two rows a block): mmvq_columns
  uint32_t rows = 1;      // (patch 0248) rows a block: mmvq_rows
  bool moe = false;       // (patch 0248) mul_mat_vec_q_moe: mmvq_moe
};
#define VGPU_O40_ARGS "EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj"
#define VGPU_O40_40(t, f, b) "_Z13mul_mat_vec_qIL9ggml_type" t "ELi1ELb" f "ELb0ELb" b VGPU_O40_ARGS "j"
#define VGPU_O40_21(t, f) "_Z13mul_mat_vec_qIL9ggml_type" t "ELi1ELb" f VGPU_O40_ARGS
// Canonical prints of the two libraries' sm_86 PTX (tests/unit/ggml_mmvq_kquant.ptx.inc).
constexpr MmvqInstance kMmvqInstances[] = {
    {kQ8, false, true, 0x5a923270c8f12c39ull, VGPU_O40_40("8", "0", "0")},
    {kQ8, true, true, 0xd9d8d3c477ff8a66ull, VGPU_O40_40("8", "1", "0")},
    {kQ8, false, true, 0x44b3d5b5a2cd5c57ull, VGPU_O40_40("8", "0", "1")},
    {kQ8, true, true, 0x9725a12f0b26ec92ull, VGPU_O40_40("8", "1", "1")},
    {kQ4K, false, true, 0x353fdce60d9025c2ull, VGPU_O40_40("12", "0", "0"), 0x60651aaf6513320aull},
    {kQ4K, true, true, 0x9d8afc88c4378706ull, VGPU_O40_40("12", "1", "0"), 0x56d5ddf5b69b56b1ull},
    {kQ4K, false, true, 0xb4e969557182e5faull, VGPU_O40_40("12", "0", "1"), 0x39843d74ffc654f4ull},
    {kQ4K, true, true, 0x37254a81cd56af7eull, VGPU_O40_40("12", "1", "1"), 0x599d6e1c7169321dull},
    {kQ6K, false, true, 0xb4267b1671180fd7ull, VGPU_O40_40("14", "0", "0"), 0x258e164f06a4cacaull},
    {kQ6K, true, true, 0x33c8a22b17001e44ull, VGPU_O40_40("14", "1", "0"), 0x466e433a14fac239ull},
    {kQ6K, false, true, 0x74fda10f9bcf322bull, VGPU_O40_40("14", "0", "1"), 0x4d9dfd86fc9c12a0ull},
    {kQ6K, true, true, 0x4798391240028a34ull, VGPU_O40_40("14", "1", "1"), 0x5be0da68fdefc639ull},
    {kQ4K, false, false, 0xaa7eafb1d2596854ull, VGPU_O40_21("12", "0")},
    {kQ4K, true, false, 0xd923905811012649ull, VGPU_O40_21("12", "1")},
};
#undef VGPU_O40_21
// (patch 0248, tests/unit/ggml_mmvqn40.ptx.inc) Two to eight columns of y at once: the last short batch of a prompt.
// Not Q8_0 over 8: 64 threads a block, and the host code for that order is the K-quants' (the test found other sums).
#define VGPU_O40_N(t, c) "_Z13mul_mat_vec_qIL9ggml_type" t "ELi" c "ELb0ELb0ELb0" VGPU_O40_ARGS "j"
constexpr MmvqInstance kMmvqColumns[] = {
    {kQ8, false, true, 0xf833bbd8ba072afcull, VGPU_O40_N("8", "2"), 0, 2},   {kQ8, false, true, 0x55572c065bd8668full, VGPU_O40_N("8", "4"), 0, 4},
    {kQ4K, false, true, 0x2a92ca8fa4166816ull, VGPU_O40_N("12", "2"), 0, 2},
    {kQ4K, false, true, 0xfbfea59e835f4eb9ull, VGPU_O40_N("12", "4"), 0, 4}, {kQ4K, false, true, 0x1bb226ac0533d275ull, VGPU_O40_N("12", "8"), 0, 8},
    {kQ6K, false, true, 0x4b7218b41f1782d6ull, VGPU_O40_N("14", "2"), 0, 2}, {kQ6K, false, true, 0xf897bf7e2f816055ull, VGPU_O40_N("14", "4"), 0, 4},
    {kQ6K, false, true, 0x61041fed0ee3a385ull, VGPU_O40_N("14", "8"), 0, 8}};
#undef VGPU_O40_N
// (patch 0248) Four rows a block: the experts of a decode step.
#define VGPU_O40_R(t, f) "_Z13mul_mat_vec_qIL9ggml_type" t "ELi1ELb" f "ELb1ELb0" VGPU_O40_ARGS "j"
constexpr MmvqInstance kMmvqRows[] = {
    {kQ8, false, true, 0x05bec0654ee78c67ull, VGPU_O40_R("8", "0"), 0, 1, 4},   {kQ8, true, true, 0xb5751623698ebeebull, VGPU_O40_R("8", "1"), 0, 1, 4},
    {kQ4K, false, true, 0x7614cb94923ee5c4ull, VGPU_O40_R("12", "0"), 0xf0155ca220994f6bull, 1, 4}, {kQ4K, true, true, 0xdf91ac8454c3d7f0ull, VGPU_O40_R("12", "1"), 0xcc680b8498f94d3full, 1, 4},
    {kQ6K, false, true, 0x7ecf17af72056e53ull, VGPU_O40_R("14", "0"), 0xeb5feca6e8ad7f34ull, 1, 4}, {kQ6K, true, true, 0x019a090af8bc9f9dull, VGPU_O40_R("14", "1"), 0x45678e3630e24f28ull, 1, 4}};
#undef VGPU_O40_R
#undef VGPU_O40_40
#undef VGPU_O40_ARGS
// (patch 0248) The product per expert: mmvq_moe.
constexpr MmvqInstance kMmvqMoe[] = {
    {kQ4K, false, true, 0x8e4f364f65837df1ull, "_Z17mul_mat_vec_q_moeIL9ggml_type12ELi2ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjjjjjjj", 0, 1, 1, true},
    {kQ4K, true, true, 0xbbc16fb9945dd0caull, "_Z17mul_mat_vec_q_moeIL9ggml_type12ELi2ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjjjjjjj", 0, 1, 1, true},
    {kQ6K, false, true, 0x5d15a78113345368ull, "_Z17mul_mat_vec_q_moeIL9ggml_type14ELi2ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjjjjjjj", 0, 1, 1, true},
    {kQ6K, true, true, 0x412d3a1fd8048d0eull, "_Z17mul_mat_vec_q_moeIL9ggml_type14ELi2ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjjjjjjj", 0, 1, 1, true}};
inline const MmvqInstance* mmvq_instance(const std::string& n) {
  static const std::unordered_map<std::string, const MmvqInstance*> by_name = [] {
    std::unordered_map<std::string, const MmvqInstance*> m;
    for (const MmvqInstance& f : kMmvqInstances) m.emplace(f.name, &f);
    for (const MmvqInstance& f : kMmvqColumns) m.emplace(f.name, &f);
    for (const MmvqInstance& f : kMmvqRows) m.emplace(f.name, &f);
    for (const MmvqInstance& f : kMmvqMoe) m.emplace(f.name, &f);
    return m;
  }();
  const auto it = by_name.find(n);
  return it == by_name.end() ? nullptr : it->second;
}

inline bool contracting() {
  const char* e = std::getenv("VGPU_PTX_CONTRACT");
  return !(e && e[0] == '0');
}

// A product's channels (patch 0248: split from the launch, for the experts' form too): what each reads and writes, and what they share.
struct MmvqChan {
  uint64_t x, g, y, dst, bias, gbias;   // addresses of the channel's first row, its gate's, its vector, its first result, bias and gate bias
};
struct MmvqShared {
  uint32_t op, clamp, gm, n, stride_row, rows;   // rows: of each channel
  bool gate;
};
inline Took mmvq_run(MemoryManager& mem, const MmvqInstance& in, const MmvqShared& sh, const std::vector<MmvqChan>& chans, const Range& r_ids, unsigned nthreads,
                     Runs& runs) {
  const uint32_t op = sh.op, clamp = sh.clamp, gm = sh.gm, n = sh.n, stride_row = sh.stride_row, gx = sh.rows;
  const bool gate = sh.gate;
  const uint32_t bs = type_bytes(in.type), per = in.type == kQ8 ? 1 : 8, xunit = in.type == kQ4K ? 4 : 2;
  const uint64_t nchan = chans.size(), rows = nchan * gx, x_bytes = (uint64_t{gx - 1} * stride_row + n) * bs;
  std::vector<std::pair<uint64_t, uint64_t>> outs, r_bias;
  outs.reserve(nchan);
  Range r_y;
  for (const MmvqChan& c : chans) {
    outs.emplace_back(c.dst, uint64_t{4} * gx);
    if (n) r_y.add(c.y, uint64_t{n} * per * ptxk::kQ81);
    for (uint64_t b : {c.bias, c.gbias})
      if (b && b != c.dst) r_bias.emplace_back(b, uint64_t{4} * gx);   // (b == c.dst: every row's own element, read before it is stored)
  }
  if (!ptxk::disjoint(outs)) return VGPU_O40_SHAPE();
  for (const Range* r : {static_cast<const Range*>(&r_y), &r_ids})
    if (ptxk::overlaps_any(outs, *r)) return VGPU_O40_SHAPE();
  for (const MmvqChan& c : chans)   // (the matrices channel by channel: a pair's two may lie either side of the results)
    if (n)
      for (uint64_t m : {c.x, c.g}) {
        Range r;
        if (m) r.add(m, x_bytes);
        if (ptxk::overlaps_any(outs, r)) return VGPU_O40_SHAPE();
      }
  for (const auto& [b, len] : r_bias) {
    Range r;
    r.add(b, len);
    if (ptxk::overlaps_any(outs, r)) return VGPU_O40_SHAPE();
  }
  for (size_t i = 0; i < nchan; ++i)   // (an in-place bias that is another channel's result)
    for (uint64_t b : {chans[i].bias, chans[i].gbias})
      if (b == chans[i].dst)
        for (size_t k = 0; k < nchan && nchan > 1; ++k)
          if (k != i && (chans[k].bias == b || chans[k].gbias == b)) return VGPU_O40_SHAPE();

  const int level = isa();
  const bool contract = contracting();
  // the vectors, one per channel (few: one in a decode step)
  std::vector<YRow> ys(nchan);
  if (n) {
    std::vector<uint8_t> raw(uint64_t{n} * per * ptxk::kQ81);
    for (uint64_t ci = 0; ci < nchan; ++ci) {
      if (!ptxkp::load_split(mem, chans[ci].y, raw.data(), raw.size(), 4)) return VGPU_O40_MEMORY();
      if (in.type == kQ8) {
        ys[ci].raw = raw;
        ys[ci].dy.resize(n);
        for (uint32_t b = 0; b < n; ++b) {
          uint16_t h;
          std::memcpy(&h, raw.data() + size_t{b} * ptxk::kQ81, 2);
          ys[ci].dy[b] = half_to_f32(h);
        }
      } else {
        ys[ci].ks.resize(n);
        y_prepare(in.type, raw.data(), n, ys[ci].ks.data());
      }
    }
  }
  std::vector<Matrix> mx(nchan), mg(gate ? nchan : 0);
  if (n)
    for (uint64_t ci = 0; ci < nchan; ++ci) {
      mx[ci].open(mem, chans[ci].x, x_bytes, xunit);
      if (gate) mg[ci].open(mem, chans[ci].g, x_bytes, xunit);
    }
  runs.resize(nchan);
  for (uint64_t ci = 0; ci < nchan; ++ci) runs[ci].first = chans[ci].dst, runs[ci].second.resize(uint64_t{4} * gx);
  std::atomic<uint64_t> next{0};
  std::atomic<bool> failed{false};
  constexpr uint64_t kChunk = 32;
  const uint64_t chunks = (rows + kChunk - 1) / kChunk;
  const uint64_t work = rows * (uint64_t{n} * per + 8) * (gate ? 2 : 1);
  const unsigned threads = static_cast<unsigned>(std::min<uint64_t>({nthreads ? nthreads : 1u, chunks, work / 16384 + 1}));
  const auto body = [&](unsigned) {
    try {
      std::vector<uint8_t> buf(uint64_t{n} * bs + 64);
      uint32_t bb[kChunk], gb[kChunk];
      for (;;) {
        const uint64_t ch = next.fetch_add(1, std::memory_order_relaxed);
        if (ch >= chunks || failed.load(std::memory_order_relaxed)) return;
        for (uint64_t row = ch * kChunk, end = std::min(rows, row + kChunk); row < end;) {
          const uint64_t ci = row / gx, stop = std::min(end, (ci + 1) * gx);
          const MmvqChan& c = chans[ci];
          const uint64_t r0 = row - ci * gx, cnt = stop - row;
          if (c.bias && !ptxkp::load_split(mem, c.bias + 4 * r0, bb, 4 * cnt, 4)) return failed.store(true);
          if (c.gbias && !ptxkp::load_split(mem, c.gbias + 4 * r0, gb, 4 * cnt, 4)) return failed.store(true);
          for (uint64_t i = 0; i < cnt; ++i) {
            const uint64_t at = (r0 + i) * stride_row * bs;
            uint32_t v = 0, g = 0;
            if (n) {
              const uint8_t* const x = mx[ci].at(mem, c.x + at, uint64_t{n} * bs, buf.data());
              if (!x) return failed.store(true);
              v = row_sum(in.type, level, contract, x, ys[ci], n, gm);
            }
            if (c.bias) v = add_ftz(bb[i], v);
            else if (in.fused) v = add_ftz(0, v);   // (the kernel adds the +0 of an absent bias)
            if (gate) {
              if (n) {
                const uint8_t* const x = mg[ci].at(mem, c.g + at, uint64_t{n} * bs, buf.data());
                if (!x) return failed.store(true);
                g = row_sum(in.type, level, contract, x, ys[ci], n, gm);
              }
              g = add_ftz(c.gbias ? gb[i] : 0, g);
              v = glu(op, clamp, v, g);
            }
            std::memcpy(runs[ci].second.data() + 4 * (r0 + i), &v, 4);
          }
          row = stop;
        }
      }
    } catch (...) {
      failed.store(true);
    }
  };
  if (threads <= 1) body(0);
  else run_parallel(threads, body);
  if (failed.load()) return VGPU_O40_MEMORY();
  return Took::Yes;
}
inline Took mmvq_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                        const MmvqInstance& in, bool half, unsigned nthreads, Runs& runs, std::string& key) {
  static constexpr uint32_t sizes40[19] = {8, 8, 8, 80, 8, 4, 12, 4, 4, 4, 12, 4, 4, 4, 12, 4, 4, 4, 4};
  static constexpr uint32_t sizes21[18] = {8, 8, 8, 32, 8, 4, 12, 4, 4, 4, 12, 4, 4, 4, 12, 4, 4, 4};
  if (!(in.v40 ? param_sizes_are(fn, args, sizes40) : param_sizes_are(fn, args, sizes21))) return VGPU_O40_SHAPE();
  const uint32_t gm = half ? 3 : 7;
  if (eff.block != std::array<uint32_t, 3>{32, half ? 2u : 4u, 1} || g_directed_rounding.load(std::memory_order_relaxed) != 0) return VGPU_O40_SHAPE();
  const uint64_t px = u64_at(args, 0), py = u64_at(args, 1), pids = u64_at(args, 2), pdst = u64_at(args, 4);
  uint64_t bias = 0, gate = 0, gate_bias = 0, lx = 0, lgate = 0, ldst = 0;
  uint32_t op = 0, clamp = 0;
  if (in.fused) {
    bias = u64_at(args, 3, 0), gate = u64_at(args, 3, 8), gate_bias = gate ? u64_at(args, 3, 16) : 0;
    op = u32_at(args, 3, in.v40 ? 40 : 24);
    if (in.v40) clamp = u32_at(args, 3, 44), lx = u64_at(args, 3, 48), lgate = u64_at(args, 3, 56), ldst = u64_at(args, 3, 64);
    if (gate && op == 6 && (clamp & 0x7FFFFFFFu) > 0x7F800000u) return VGPU_O40_SHAPE();
    if (gate && op == 6 && !in.v40) op = 0;   // (that form knows 1, 2 and 3)
    if (gate && !vgpu::mufu::enabled()) return VGPU_O40_SHAPE();   // (the approximate operations are the engine's model of the unit)
  }
  const uint32_t ncols = u32_at(args, 5), stride_row = u32_at(args, 7);
  const uint32_t ny[3] = {u32_at(args, 6, 0), u32_at(args, 6, 4), u32_at(args, 6, 8)};
  const uint32_t cr[2] = {u32_at(args, 10, 0), u32_at(args, 10, 4)}, sr[2] = {u32_at(args, 14, 0), u32_at(args, 14, 4)};
  const uint32_t s_chan_x = u32_at(args, 11), s_chan_y = u32_at(args, 12), s_chan_dst = u32_at(args, 13);
  const uint32_t s_samp_x = u32_at(args, 15), s_samp_y = u32_at(args, 16), s_samp_dst = u32_at(args, 17);
  const uint32_t gx = eff.grid[0], gy = eff.grid[1], gz = eff.grid[2];
  const uint64_t nchan = uint64_t{gy} * gz, rows = nchan * gx;
  if (rows == 0 || rows > (uint64_t{1} << 28) || ncols > (1u << 24)) return VGPU_O40_SHAPE();
  const uint32_t bs = type_bytes(in.type), n = ncols >> type_shift(in.type), per = in.type == kQ8 ? 1 : 8;   // (y blocks a superblock)
  const uint32_t xunit = in.type == kQ4K ? 4 : 2;   // the kernel's widest load of x
  if ((pdst & 3) || (pids & 3) || (py & 3) || (bias & 3) || (gate_bias & 3) || (ldst & 3)) return VGPU_O40_MEMORY();
  if (((px | gate | lx | lgate) & (xunit - 1))) return VGPU_O40_MEMORY();

  std::vector<MmvqChan> chans(nchan);
  Range r_ids;
  if (pids) r_ids.add(pids, uint64_t{4} * gy);
  const uint64_t x_blocks = uint64_t{gx - 1} * stride_row + n;
  for (uint32_t z = 0; z < gz; ++z)
    for (uint32_t yb = 0; yb < gy; ++yb) {
      MmvqChan& c = chans[uint64_t{z} * gy + yb];
      const bool last = lx != 0 && yb == gy - 1;   // (the fused pair's second product: its own matrix, gate and result)
      const uint32_t yy = last ? 0 : yb;
      uint32_t chan_x = 0, chan_y = yy, chan_b = yy;
      if (pids) {
        if (!last && !ptxkp::load_split(mem, pids + uint64_t{4} * yy, &chan_x, 4, 4)) return VGPU_O40_MEMORY();
        chan_y = yy - ptxk::fastdiv(yy, ny[0], ny[1]) * ny[2];
        chan_b = chan_x;
      } else if (!last) {
        chan_x = ptxk::fastdiv(yy, cr[0], cr[1]);
      }
      const uint32_t samp_x = ptxk::fastdiv(z, sr[0], sr[1]);
      const uint32_t x_off = samp_x * s_samp_x + chan_x * s_chan_x;
      if (uint64_t{x_off} + x_blocks + 256 > 0x7FFFFFFFull) return VGPU_O40_SHAPE();   // (a signed 32-bit index in the kernel)
      if (uint64_t{z} * s_samp_dst + uint64_t{yy} * s_chan_dst + gx > (uint64_t{1} << 32)) return VGPU_O40_SHAPE();
      const uint64_t b_idx = uint64_t{static_cast<uint32_t>(z * s_samp_dst)} + uint64_t{static_cast<uint32_t>(chan_b * s_chan_dst)};
      c.x = (last ? lx : px) + uint64_t{x_off} * bs;
      c.g = gate ? (last ? lgate : gate) + uint64_t{x_off} * bs : 0;
      c.y = py + (uint64_t{static_cast<uint32_t>(chan_y * s_chan_y)} + uint64_t{static_cast<uint32_t>(z * s_samp_y)}) * ptxk::kQ81;
      c.dst = (last ? ldst : pdst) + uint64_t{4} * (z * s_samp_dst + yy * s_chan_dst);
      c.bias = bias ? bias + 4 * b_idx : 0;
      c.gbias = gate_bias ? gate_bias + 4 * b_idx : 0;
    }
  char k[224];
  std::snprintf(k, sizeof k, "mmvq<%d%s%s> grid=%ux%ux%u ncols=%u ids=%d bias=%d gate=%d op=%u gbias=%d pair=%d", in.type, in.fused ? ",fused" : "", half ? ",64 threads" : "", gx, gy, gz,
                ncols, pids != 0, bias == 0 ? 0 : bias == pdst ? 2 : 1, gate != 0, op, gate_bias != 0, lx != 0);
  key = k;
  return mmvq_run(mem, in, {op, clamp, gm, n, stride_row, gx, gate != 0}, chans, r_ids, nthreads, runs);
}

// (patch 0248) mul_mat_vec_q<type, cols, 0, 0, 0>: gridDim.x blocks of two rows (P9 rows in all), each for every column of y (P8 blocks apart; results P9
// apart), 128 threads a block for 2 and 4 columns, 64 for 8. A thread's terms and the order of its sums are the one-column form's, so each column is that
// form's launch. Taken without expert ids, one
// channel and one sample (what ggml sends), an even number of rows.
inline Took mmvq_columns(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                         const MmvqInstance& in, unsigned nthreads, Runs& runs, std::string& key) {
  if (args.size() != 19 || args[1].size() != 8 || args[2].size() != 8 || args[4].size() != 8 || args[5].size() != 4 || args[8].size() != 4 || args[9].size() != 4) return VGPU_O40_SHAPE();
  const uint64_t py = u64_at(args, 1), pd = u64_at(args, 4);
  const uint32_t ncols = u32_at(args, 5), sy = u32_at(args, 8), rows = u32_at(args, 9);
  if (u64_at(args, 2) || eff.grid[1] != 1 || eff.grid[2] != 1 || rows != uint64_t{eff.grid[0]} * 2 || sy > (1u << 24) || ncols > (1u << 24)) return VGPU_O40_SHAPE();
  LaunchConfig one = eff;
  one.grid[0] = rows;
  // every column's y against every column's results (each launch below looks at its own)
  Range ys;
  ys.add(py, (uint64_t{in.cols - 1} * sy + ncols / 32 + 8) * ptxk::kQ81);
  if (ptxk::overlaps_any({{pd, uint64_t{4} * rows * in.cols}}, ys)) return VGPU_O40_SHAPE();
  auto col = args;
  for (uint32_t c = 0; c < in.cols; ++c) {
    const uint64_t y = py + uint64_t{c} * sy * ptxk::kQ81, d = pd + uint64_t{4} * rows * c;
    std::memcpy(col[1].data(), &y, 8), std::memcpy(col[4].data(), &d, 8);
    Runs r;
    const Took t = mmvq_launch(fn, one, col, mem, in, in.cols == 8, nthreads, r, key);
    if (t != Took::Yes) return t;
    for (auto& x : r) runs.push_back(std::move(x));
  }
  key += " cols=" + std::to_string(in.cols);
  return Took::Yes;
}

// (patch 0248) mul_mat_vec_q<type, 1, fused, 1, 0>: gridDim.x blocks of four rows (none at or past P9), or of two and 64 threads (sm_75's K-quants); each row's terms and sums are the one-row
// form's, as are the channels, the expert ids and the fused gate. Taken when every row of every block is stored.
inline Took mmvq_rows(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                      const MmvqInstance& in, bool half, unsigned nthreads, Runs& runs, std::string& key) {
  const uint32_t per = half ? 2 : in.rows;
  const uint64_t rows = uint64_t{eff.grid[0]} * per;   // (a row at or past P9, or past the pair's own count, would not be stored)
  if (args.size() != 19 || args[9].size() != 4 || u32_at(args, 9) < rows) return VGPU_O40_SHAPE();
  if (in.fused && (args[3].size() != 80 || (u64_at(args, 3, 48) && u32_at(args, 3, 72) < rows))) return VGPU_O40_SHAPE();
  LaunchConfig one = eff;
  one.grid[0] = static_cast<uint32_t>(rows);
  const Took t = mmvq_launch(fn, one, args, mem, in, half, nthreads, runs, key);
  key += " four rows a block";
  return t;
}

// (patch 0248) mul_mat_vec_q_moe<type, 2, fused>: a product per expert that a column of y uses. gridDim = {rows / 2, columns, 1}, block = {32, experts used, 1}:
// thread row j and block column c take matrix ids[j * P15 + c] and y at j * P9 + (c mod) * P12, and write at j * P10 + c * P13. A warp a row: its 32 sums
// take the superblocks in turn (gm = 1) and are added by the same butterfly. Fused: bias and gate bias by expert; the pair's second product is the last column.
inline Took mmvq_moe(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem, const MmvqInstance& in,
                     unsigned nthreads, Runs& runs, std::string& key) {
  static constexpr uint32_t sizes[16] = {8, 8, 8, 80, 8, 4, 12, 4, 4, 4, 4, 4, 4, 4, 4, 4};
  if (!param_sizes_are(fn, args, sizes) || g_directed_rounding.load(std::memory_order_relaxed) != 0) return VGPU_O40_SHAPE();
  const uint64_t px = u64_at(args, 0), py = u64_at(args, 1), pids = u64_at(args, 2), pdst = u64_at(args, 4);
  const uint32_t ncols = u32_at(args, 5), rows = u32_at(args, 7), stride_row = u32_at(args, 8), s_col_y = u32_at(args, 9), s_col_dst = u32_at(args, 10);
  const uint32_t s_chan_x = u32_at(args, 11), s_chan_y = u32_at(args, 12), s_chan_dst = u32_at(args, 13), used = u32_at(args, 14), s_ids = u32_at(args, 15);
  const uint32_t ny[3] = {u32_at(args, 6, 0), u32_at(args, 6, 4), u32_at(args, 6, 8)};
  const uint32_t gx = eff.grid[0], gy = eff.grid[1];
  if (eff.block != std::array<uint32_t, 3>{32, used, 1} || used == 0 || used > 8 || eff.grid[2] != 1 || rows != uint64_t{gx} * 2) return VGPU_O40_SHAPE();
  if (ncols > (1u << 24) || uint64_t{gy} * used * rows > (uint64_t{1} << 28) || !pids) return VGPU_O40_SHAPE();
  uint64_t bias = 0, gate = 0, gate_bias = 0, lx = 0, lgate = 0, ldst = 0;
  uint32_t op = 0, clamp = 0, l_col = 0;
  if (in.fused) {
    bias = u64_at(args, 3, 0), gate = u64_at(args, 3, 8), gate_bias = gate ? u64_at(args, 3, 16) : 0, op = u32_at(args, 3, 40), clamp = u32_at(args, 3, 44);
    lx = u64_at(args, 3, 48), lgate = u64_at(args, 3, 56), ldst = u64_at(args, 3, 64), l_col = u32_at(args, 3, 72);
    if (gate && ((op == 6 && (clamp & 0x7FFFFFFFu) > 0x7F800000u) || !vgpu::mufu::enabled())) return VGPU_O40_SHAPE();
  }
  const uint32_t bs = type_bytes(in.type), n = ncols >> type_shift(in.type);
  if (((pdst | pids | py | bias | gate_bias | ldst) & 3) || ((px | gate | lx | lgate) & (in.type == kQ4K ? 3 : 1))) return VGPU_O40_MEMORY();
  const uint64_t x_blocks = uint64_t{rows - 1} * stride_row + n;
  std::vector<MmvqChan> chans;
  chans.reserve(uint64_t{gy} * used);
  Range r_ids;
  for (uint32_t yb = 0; yb < gy; ++yb) {
    const bool last = lx != 0 && yb == gy - 1;
    const uint32_t yy = last ? 0 : yb;
    for (uint32_t j = 0; j < used; ++j) {
      uint32_t e = 0;
      if (!last) {
        const uint64_t at = pids + uint64_t{4} * static_cast<uint32_t>(j * s_ids + yy);
        if (!ptxkp::load_split(mem, at, &e, 4, 4)) return VGPU_O40_MEMORY();
        r_ids.add(at, 4);
      }
      const uint64_t x_off = uint64_t{e} * s_chan_x, d_off = uint64_t{j} * (last ? l_col : s_col_dst) + uint64_t{yy} * s_chan_dst;
      if (e > (1u << 20) || x_off + x_blocks + 256 > 0x7FFFFFFFull || d_off + rows > 0xFFFFFFFFull || uint64_t{e} * s_chan_dst + rows > 0xFFFFFFFFull) return VGPU_O40_SHAPE();
      MmvqChan c;
      c.x = (last ? lx : px) + x_off * bs;
      c.g = gate ? (last ? lgate : gate) + x_off * bs : 0;
      const uint32_t cy = yy - ptxk::fastdiv(yy, ny[0], ny[1]) * ny[2];
      c.y = py + (uint64_t{static_cast<uint32_t>(j * s_col_y)} + uint64_t{static_cast<uint32_t>(cy * s_chan_y)}) * ptxk::kQ81;
      c.dst = (last ? ldst : pdst) + 4 * d_off;
      c.bias = bias ? bias + uint64_t{4} * e * s_chan_dst : 0;
      c.gbias = gate_bias ? gate_bias + uint64_t{4} * e * s_chan_dst : 0;
      chans.push_back(c);
    }
  }
  char k[224];
  std::snprintf(k, sizeof k, "mmvq moe<%d%s> grid=%ux%u used=%u ncols=%u bias=%d gate=%d op=%u gbias=%d pair=%d", in.type, in.fused ? ",fused" : "", gx, gy, used, ncols, bias != 0,
                gate != 0, op, gate_bias != 0, lx != 0);
  key = k;
  return mmvq_run(mem, in, {op, clamp, 1, n, stride_row, rows, gate != 0}, chans, r_ids, nthreads, runs);
}

#include "vgpu/exec/ptx_host_kernels_oll40_mmq.inc"
#include "vgpu/exec/ptx_host_kernels_oll40_misc.inc"
#if defined(__x86_64__) && defined(__GNUC__)
#include "vgpu/exec/ptx_host_kernels_oll40_flash.inc"
#include "vgpu/exec/ptx_host_kernels_oll40_vec.inc"
#include "vgpu/exec/ptx_host_kernels_oll40_join.inc"
#include "vgpu/exec/ptx_host_kernels_oll40_elem.inc"
#endif

// ---- the question ------------------------------------------------------------------------------------------------------------------------

inline bool try_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                       const DeviceProfile& profile, const LaunchEnv& env, bool plain, unsigned nthreads, LaunchStats& stats) {
  const std::string& n = fn.name;
  // (every other kernel leaves after a look at a few characters)
  if (n.size() < 39 || n[0] != '_' || n[1] != 'Z') return false;
  const bool q13 = n[2] == '1' && n[3] == '3' && n[4] == 'm';   // _Z13mul_mat_vec_qI, _Z13mul_mat_q_fewI, _Z9mul_mat_qI
  const bool moe = n[2] == '1' && n[3] == '7' && n[4] == 'm' && n[16] == 'q';   // _Z17mul_mat_vec_q_moeI
  const MmvqInstance* const mv = moe || (q13 && n[16] == 'q') ? mmvq_instance(n) : nullptr;
  const FewInstance* const fw = q13 && n[16] == 'w' ? few_instance(n) : nullptr;
  const MmqInstance* const mq = n[2] == '9' && n[3] == 'm' && n[11] == 'q' ? mmq_instance(n) : nullptr;
  const MiscInstance* const ms = mv || fw || mq ? nullptr : misc_instance(n);
#if defined(__x86_64__) && defined(__GNUC__)
  const FlashInstance* const fa = n[3] == '8' && n[4] == 'f' ? flash_instance(n) : nullptr;
  const VecInstance* const ve = n[3] == '8' && n[4] == 'f' && !fa ? vec_instance(n) : nullptr;
  const JoinInstance* const jo = !mv && !fw && !mq && !ms && !fa && !ve && (n[2] == '2' || n[2] == '3' || n[3] == 'r') ? join_instance(n) : nullptr;
  const ElemInstance* const el = !mv && !fw && !mq && !ms && !fa && !ve && !jo ? elem_instance(n) : nullptr;
#else
  constexpr const MiscInstance *fa = nullptr, *ve = nullptr, *jo = nullptr, *el = nullptr;
#endif
  if (!mv && !fw && !mq && !ms && !fa && !ve && !jo && !el) return false;
  const int which = mv ? kMmvq : mq ? kMmq : fw ? kMmqFew : ms ? kMisc : fa ? kFlash : ve ? kVec : jo ? kJoin : kElem;
  const uint64_t known = mv ? mv->print : mq ? mq->print : fw ? fw->print : ms ? ms->print : fa ? fa->print : ve ? ve->print : jo ? jo->print : el->print;
  pending().armed = false;
  if (!vgpu::simd::turbo::cpu_turbo_enabled() || !enabled()) return false;
  const int m = ptxk::mode();
  if (m == 0) return false;
  Tally& t = tally();
  const bool stay_out = added_stay_out();
  const bool added = ve || jo || el || (mv && (mv->moe || mv->cols > 1 || mv->rows > 1)) || (ms && (ms->kind == kRmsNorm32 || ms->kind == kRmsScale32));
  if (added && stay_out) {
    t.card[which].fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  const uint64_t print = print_of(fn);
#if defined(__x86_64__) && defined(__GNUC__)
  const bool deep8 = fa && fa->print75 && print == fa->print75;   // (sm_75: 8-deep products)
#else
  constexpr bool deep8 = false;
#endif
  const bool proved = ptxk::same_kernel(known, print) || (mv && mv->print64 && print == mv->print64) || deep8;
  const bool half = mv && mv->print64 && !ptxk::same_kernel(known, print) && eff.block[1] == 2;   // (sm_75: 64 threads a block)
  if (stay_out && (deep8 || (mv && mv->print64 && print == mv->print64 && !ptxk::same_kernel(known, print)))) {   // (sm_75's bodies)
    t.card[which].fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  if (!proved && !ptxk::try_other_builds()) {
    ptxk::note_other_build(n, print);
    t.other_build[which].fetch_add(1, std::memory_order_relaxed);
    if (const char* v = std::getenv("VGPU_TURBO_OLL40_TRACE"); v && *v && *v != '0') {
      static std::atomic<int> said{0};
      if (said.fetch_add(1) < 8)
        std::fprintf(stderr, "[vgpu][turbo] oll40: %s has canonical print 0x%016llx, not the known build's\n", n.c_str(), (unsigned long long)print);
    }
    return false;
  }
  if (off_print(print)) {
    t.off[which].fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  if (!plain || (m == 1 && ptxkp::diagnostic_on(env, mem)) || (profile.warp_size && profile.warp_size != 32)) {
    t.diagnostics[which].fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  Runs runs;
  std::string key;
  Took took = Took::Shape;
  try {
    took = mv && mv->moe ? mmvq_moe(fn, eff, args, mem, *mv, nthreads, runs, key)
           : mv && mv->cols > 1 ? mmvq_columns(fn, eff, args, mem, *mv, nthreads, runs, key)
           : mv && mv->rows > 1 ? mmvq_rows(fn, eff, args, mem, *mv, half, nthreads, runs, key)
           : mv ? mmvq_launch(fn, eff, args, mem, *mv, half, nthreads, runs, key)
           : mq ? mmq_launch(fn, eff, args, mem, *mq, nthreads, runs, key)
           : fw ? few_launch(fn, eff, args, mem, *fw, nthreads, runs, key)
#if defined(__x86_64__) && defined(__GNUC__)
           : fa ? flash_launch(fn, eff, args, mem, *fa, deep8, nthreads, runs, key)
           : ve ? vec_launch(fn, eff, args, mem, *ve, nthreads, runs, key)
           : jo ? join_launch(fn, eff, args, mem, *jo, nthreads, runs, key)
           : el ? elem_launch(fn, eff, args, mem, *el, nthreads, runs, key)
#endif
                : misc_launch(fn, eff, args, mem, *ms, nthreads, runs, key);
  } catch (const Refuse&) {
    took = Took::Shape;
  } catch (...) {
    took = no(Took::Memory, __LINE__);
  }
  if (took != Took::Yes) {
    (took == Took::Shape ? t.shape[which] : t.memory[which]).fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  if (const char* v = std::getenv("VGPU_TURBO_OLL40_TEST_FLIP"); v && v[0] == '1' && !runs.empty() && !runs[0].second.empty())
    runs[0].second[0] ^= 1;   // (tests only: a host result made wrong on purpose, which the check must catch)
  char pk[32];
  std::snprintf(pk, sizeof pk, "print=%016llx ", (unsigned long long)print);
  key = pk + key;
  bool check = m == 3;
  if (!check) {
    std::lock_guard<std::mutex> lock(keys_mu());
    check = ptxk::check_launch(keys()[key]++, check_count(), proved);
  }
  if (check) {   // the interpreter runs the launch; verify_pending compares
    Pending& p = pending();
    p.armed = true, p.which = which, p.print = print, p.key = key, p.runs = std::move(runs);
    return false;
  }
  for (const auto& [addr, bytes] : runs)
    if (!ptxkp::store_split(mem, addr, bytes.data(), bytes.size(), 4)) {   // (a mapping lost: the interpreter stores everything again)
      no(Took::Memory, __LINE__);
      t.memory[which].fetch_add(1, std::memory_order_relaxed);
      return false;
    }
  stats = LaunchStats{};
  stats.blocks = uint64_t{eff.grid[0]} * eff.grid[1] * eff.grid[2];
  stats.warps = stats.blocks * ((uint64_t{eff.block[0]} * eff.block[1] * eff.block[2] + 31) / 32);
  t.taken[which].fetch_add(1, std::memory_order_relaxed);
  return true;
}
#undef VGPU_O40_SHAPE
#undef VGPU_O40_MEMORY

}  // namespace ptxo40
