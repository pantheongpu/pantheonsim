// Turbo (patch 0031, docs/ergo-ptxjit.md): whole PTX kernels run as host code. Included by src/exec/interpreter.cpp, at file scope,
// after the Interpreter class; launch_grid asks ptxk::try_launch() before it makes an interpreter.
//
// A PTX-only program (Ollama: llama.cpp's ggml-cuda) runs every kernel in the PTX interpreter, and after patch 0028 the interpreter is three
// quarters of a decode step, with a flat profile: there is nothing left to remove around the instructions, only the instructions. For the
// kernels that carry the time this file does not interpret at all. It knows one kernel today, in its two forms:
//
//   mul_mat_vec_q<GGML_TYPE_Q8_0, 1, has_fusion>      (ggml-cuda/mmvq.cu, the matrix-vector product of a decode step over Q8_0 weights)
//
// A launch is taken only when the kernel is that kernel to the instruction: its name and a fingerprint of its whole body (every
// instruction's text, every branch target, every parameter's size) must be the ones of the build this file was written against (Ollama
// v0.21.0, cuda_v13). Any other build of llama.cpp has another fingerprint and runs in the interpreter as before.
//
// SAME BITS. The host code computes what the kernel's instructions compute, operation for operation, in the kernel's order:
//   * per thread, sum = fma.rn.ftz(mul.ftz(cvt.f32.f16(d_x), cvt.f32.f16(d_y)), cvt.rn.f32.s32(dp4a(dp4a(0, v0, u0), v1, u1)), sum) over the
//     thread's blocks in rising order (thread t of the 128 owns bytes 8*(t%4) .. +8 of the blocks t/4, t/4 + 32, ...);
//   * per lane of warp 0, ((s0 + s1) + s2) + s3 over the four warps, then the five butterfly steps of warp_reduce_sum, all add.ftz;
//   * the fused bias (add.ftz) natively; the fused gate's activation (ex2.approx, tanh.approx, div.approx: the engine's model of the
//     card's unit) is NOT rewritten here: the kernel's own instructions for it are run by the interpreter over the rows' two sums
//     (glu_text() below is those instructions, copied from the kernel, around loads and a store).
// Every float operation is the IEEE operation with the engine's two rules applied bit for bit (a NaN result is 0x7FFFFFFF; .ftz makes a
// subnormal operand or result the zero of its sign), so there is no input for which the bits differ; the AVX2 path makes the same
// operations eight at a time. tests/unit/test_turbo_ptx_kernels.cpp runs both forms of the kernel in the interpreter and here over
// random shapes and data (NaN, infinite and subnormal scales included) and requires the same bytes.
//
// WHAT IS NOT REPRODUCED: the launch's counters. A launch taken here reports its blocks and warps and no instruction or memory counts
// (the interpreter's counts depend on how it schedules the diverged lanes of the loop's tail, which this code does not go through).
// So a launch is never taken when a diagnostic that reads them, or that needs the interpreter, is on: VGPU_COUNTERS, VGPU_COUNTERS_FILE
// (`vgpu ncu`), VGPU_MEMO while the result cache can record launches (see diagnostic_on), VGPU_TRACE, VGPU_KERNEL_DIGEST, VGPU_STRICT, VGPU_RACE, VGPU_MAX_STEPS, the fault switches, a non-default scheduler or
// lockstep mode. VGPU_TURBO_PTX_KERNELS=0 turns the host kernels off, =force keeps them on under those diagnostics (tests and the
// same-bits proof), =check runs every launch both ways and compares what the interpreter stored with what the host code computed (the
// proof on a real model: scripts/r17/ptxjit_run.sh check); VGPU_TURBO_PTX_KERNELS_TRACE=1 prints at exit how many launches were taken and
// why the others were not, and VGPU_TURBO_PTX_KERNELS_LOG=<file> writes a line per launch (a server that is killed prints no tally).
//
// ANY DOUBT IS THE INTERPRETER'S. Nothing is written to device memory until every result of the launch is in hand, and the launch is
// handed back to the interpreter untouched if anything is not exactly the ordinary case: an address that load_run / store_run will not
// serve as a kernel's own loads and stores (a fault armed, a host mapping, a range outside its allocation, a misaligned pointer), index
// arithmetic that would wrap, an output that overlaps an input or two blocks that store to one element (the order of the blocks would
// show). The interpreter then reports whatever error the kernel meets, where it meets it.

namespace ptxk {

// Patch 0039: which kernel an entry is, by canonical name and print (survives register and label renumbering).
#include "vgpu/exec/ptx_kernel_match.inc"

// ---- another build of a known kernel (patch 0228, docs/cpuollama-r38.md) --------------------------------------------------------------

// A kernel whose name has host code but whose body is none of the known ones runs in the interpreter: right, and ten to a hundred times
// slower. That was silent, and three times it was the whole of a slow model, so a turbo process that had such launches says so once, at
// exit, on stderr, by kernel, the most launched first. VGPU_TURBO_PTX_MISS=0 mutes the line.
struct Missed {
  struct Row {
    uint64_t print = 0, launches = 0;
  };
  std::mutex mu;
  std::unordered_map<std::string, Row> rows;
  static std::string short_name(const std::string& n) {   // _Z9scale_f32PKfPfffl -> scale_f32; a template keeps its mangled arguments
    size_t p = 2, len = 0;
    if (n.size() < 4 || n[0] != '_' || n[1] != 'Z') return n;
    while (p < n.size() && n[p] >= '0' && n[p] <= '9') len = len * 10 + static_cast<size_t>(n[p++] - '0');
    if (!len || p + len > n.size()) return n;
    const size_t end = p + len < n.size() && n[p + len] == 'I' ? std::min(n.find("EEv", p + len), n.size()) : p + len;
    std::string s = n.substr(p, end - p);
    return s.size() > 72 ? s.substr(0, 72) + "..." : s;
  }
  std::string line() {
    std::lock_guard<std::mutex> lock(mu);
    if (rows.empty()) return {};
    std::vector<std::pair<std::string, Row>> v(rows.begin(), rows.end());
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.launches != b.second.launches ? a.second.launches > b.second.launches : a.first < b.first; });
    uint64_t total = 0;
    for (const auto& r : v) total += r.second.launches;
    std::string s = "[vgpu][turbo] ptx_other_build: " + std::to_string(total) + " launches of " + std::to_string(v.size()) +
                    " kernels ran in the interpreter: host code has the kernel but not this build of it:";
    for (size_t i = 0; i < v.size() && i < 8; ++i) {
      char b[48];
      std::snprintf(b, sizeof b, "=%llu(0x%016llx)", (unsigned long long)v[i].second.launches, (unsigned long long)v[i].second.print);
      s += " " + short_name(v[i].first) + b;
    }
    if (v.size() > 8) s += " and " + std::to_string(v.size() - 8) + " more";
    return s;
  }
  ~Missed() {
    const char* v = std::getenv("VGPU_TURBO_PTX_MISS");
    if (v && v[0] == '0' && v[1] == '\0') return;
    if (const std::string s = line(); !s.empty()) std::fprintf(stderr, "%s\n", s.c_str());
  }
};
inline Missed& missed() {
  static Missed m;
  return m;
}
inline void note_other_build(const std::string& name, uint64_t print) {
  if (!vgpu::simd::turbo::cpu_turbo_enabled()) return;
  Missed& m = missed();
  std::lock_guard<std::mutex> lock(m.mu);
  Missed::Row& r = m.rows[name];
  r.print = print, ++r.launches;
}

// VGPU_TURBO_PTX_OTHER_BUILDS=1 (off): the host code also tries a body it does not know, on trust earned by comparison. The name and the
// parameters' sizes must match; the first four launches of every (print, shape) and every 64th after them are run by the interpreter and
// compared byte for byte (its bytes are the ones kept); one difference turns that print off for the process. Only for the files whose
// launches are checked anyway (0049, 0057, 0228). Off because it is evidence, not proof: a body that differs only on inputs that no
// compared launch had, or that also stores where the host code does not look, would pass.
inline bool try_other_builds() {
  const char* v = std::getenv("VGPU_TURBO_PTX_OTHER_BUILDS");
  return v && v[0] == '1' && v[1] == '\0';
}
inline bool check_launch(uint64_t nth, uint64_t want, bool proved) { return nth < want || (!proved && (nth < 4 || nth % 64 == 0)); }

// ---- the engine's float rules, on bits --------------------------------------------------------------------------------------------

inline uint32_t flush32(uint32_t x) { return (x & 0x7F800000u) == 0 ? (x & 0x80000000u) : x; }
inline uint32_t canon_nan32(uint32_t v) { return (v & 0x7FFFFFFFu) > 0x7F800000u ? 0x7FFFFFFFu : v; }
inline uint32_t mul_ftz(uint32_t a, uint32_t b) {
  return flush32(canon_nan32(std::bit_cast<uint32_t>(std::bit_cast<float>(flush32(a)) * std::bit_cast<float>(flush32(b)))));
}
inline uint32_t add_ftz(uint32_t a, uint32_t b) {
  return flush32(canon_nan32(std::bit_cast<uint32_t>(std::bit_cast<float>(flush32(a)) + std::bit_cast<float>(flush32(b)))));
}
inline uint32_t fma_ftz(uint32_t a, uint32_t b, uint32_t c) {
  return flush32(canon_nan32(std::bit_cast<uint32_t>(
      std::fma(std::bit_cast<float>(flush32(a)), std::bit_cast<float>(flush32(b)), std::bit_cast<float>(flush32(c))))));
}
// cvt.f32.f16 (the engine's table; a NaN is the canonical one).
inline uint32_t half_to_f32(uint32_t h) {
  h &= 0xFFFFu;
  return (h & 0x7C00u) == 0x7C00u && (h & 0x3FFu) ? 0x7FFFFFFFu : std::bit_cast<uint32_t>(kF16ToFloat[h]);
}
// shr.u32 by a register: a count of 32 or more gives zero.
inline uint32_t shr_u32(uint32_t v, uint32_t n) { return n >= 32 ? 0u : v >> n; }
// ggml's fastdiv as the kernel has it: mul.hi.u32, add.s32, shr.u32.
inline uint32_t fastdiv(uint32_t n, uint32_t mp, uint32_t l) {
  return shr_u32(static_cast<uint32_t>((uint64_t{n} * mp) >> 32) + n, l);
}

constexpr uint32_t kQ80 = 34, kQ81 = 36;   // bytes of a block_q8_0 (half d, 32 quants) and of a block_q8_1 (half d, half s, 32 quants)

// ---- one row: the 128 threads' sums ------------------------------------------------------------------------------------------------

// acc[4 * (b % 32) + q] takes block b's bytes 8q .. 8q + 8, b rising: thread t = 4 * (b % 32) + q of the block of the grid.
// x: n blocks of 34 bytes; yq: the n blocks of 36 bytes; dy: cvt.f32.f16 of each y block's first half, already made.
inline void mmvq_row_scalar(const uint8_t* x, const uint8_t* yq, const uint32_t* dy, uint32_t n, uint32_t* acc) {
  for (uint32_t b = 0; b < n; ++b) {
    const uint8_t* xb = x + size_t{b} * kQ80;
    const uint8_t* yb = yq + size_t{b} * kQ81;
    uint16_t hx;
    std::memcpy(&hx, xb, 2);
    const uint32_t scale = mul_ftz(half_to_f32(hx), dy[b]);
    for (uint32_t q = 0; q < 4; ++q) {
      int32_t s = 0;
      for (uint32_t i = 0; i < 8; ++i)
        s += static_cast<int32_t>(static_cast<int8_t>(xb[2 + 8 * q + i])) * static_cast<int32_t>(static_cast<int8_t>(yb[4 + 8 * q + i]));
      uint32_t& a = acc[4 * (b & 31u) + q];
      a = fma_ftz(scale, std::bit_cast<uint32_t>(static_cast<float>(s)), a);
    }
  }
}

// The row's result from the 128 sums: per lane ((w0 + w1) + w2) + w3, then lane 0 of the five butterfly steps (16, 8, 4, 2, 1).
inline uint32_t mmvq_reduce_scalar(const uint32_t* acc) {
  uint32_t v[32];
  for (uint32_t l = 0; l < 32; ++l) v[l] = add_ftz(add_ftz(add_ftz(acc[l], acc[32 + l]), acc[64 + l]), acc[96 + l]);
  for (uint32_t half = 16; half >= 1; half >>= 1)
    for (uint32_t l = 0; l < half; ++l) v[l] = add_ftz(v[l], v[l + half]);
  return v[0];
}

#if defined(__x86_64__) && defined(__GNUC__)
#define VGPU_PTXK_AVX2 __attribute__((target("avx2,fma")))

// (The operands of these are results of the same rules or integers made floats: never subnormal, so only the result is flushed.)
VGPU_PTXK_AVX2 inline __m128 ptxk_fix128(__m128 r) {
  const __m128i canon = _mm_set1_epi32(0x7FFFFFFF);
  __m128i ri = _mm_castps_si128(_mm_blendv_ps(r, _mm_castsi128_ps(canon), _mm_cmpunord_ps(r, r)));
  const __m128i tiny = _mm_cmpeq_epi32(_mm_and_si128(ri, _mm_set1_epi32(0x7F800000)), _mm_setzero_si128());
  return _mm_castsi128_ps(_mm_andnot_si128(_mm_and_si128(tiny, canon), ri));
}
VGPU_PTXK_AVX2 inline __m256 ptxk_fix256(__m256 r) {
  const __m256i canon = _mm256_set1_epi32(0x7FFFFFFF);
  __m256i ri = _mm256_castps_si256(_mm256_blendv_ps(r, _mm256_castsi256_ps(canon), _mm256_cmp_ps(r, r, _CMP_UNORD_Q)));
  const __m256i tiny = _mm256_cmpeq_epi32(_mm256_and_si256(ri, _mm256_set1_epi32(0x7F800000)), _mm256_setzero_si256());
  return _mm256_castsi256_ps(_mm256_andnot_si256(_mm256_and_si256(tiny, canon), ri));
}

VGPU_PTXK_AVX2 inline void mmvq_row_avx2(const uint8_t* x, const uint8_t* yq, const uint32_t* dy, uint32_t n, uint32_t* acc) {
  for (uint32_t b = 0; b < n; ++b) {
    const uint8_t* xb = x + size_t{b} * kQ80;
    const uint8_t* yb = yq + size_t{b} * kQ81;
    uint16_t hx;
    std::memcpy(&hx, xb, 2);
    const __m128 scale = _mm_castsi128_ps(_mm_set1_epi32(static_cast<int>(mul_ftz(half_to_f32(hx), dy[b]))));
    // 32 products of signed bytes, as 16 sums of two: p0 holds bytes 0..15, p1 bytes 16..31 (no sum can leave 32 bits).
    const __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 2))),
                                         _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + 4))));
    const __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 18))),
                                         _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(yb + 20))));
    // hadd: [a0 a1 b0 b1 | a2 a3 b2 b3] (a: sums of four of p0, b: of p1); again: [q0 q2 . . | q1 q3 . .]; interleaved: q0 q1 q2 q3.
    const __m256i h = _mm256_hadd_epi32(p0, p1);
    const __m256i h2 = _mm256_hadd_epi32(h, h);
    const __m128i sums = _mm_unpacklo_epi32(_mm256_castsi256_si128(h2), _mm256_extracti128_si256(h2, 1));
    float* a = reinterpret_cast<float*>(acc + 4 * (b & 31u));
    _mm_storeu_ps(a, ptxk_fix128(_mm_fmadd_ps(scale, _mm_cvtepi32_ps(sums), _mm_loadu_ps(a))));
  }
}

VGPU_PTXK_AVX2 inline uint32_t mmvq_reduce_avx2(const uint32_t* acc) {
  const float* f = reinterpret_cast<const float*>(acc);
  __m256 v[4];
  for (int i = 0; i < 4; ++i) {
    v[i] = ptxk_fix256(_mm256_add_ps(_mm256_loadu_ps(f + 8 * i), _mm256_loadu_ps(f + 32 + 8 * i)));
    v[i] = ptxk_fix256(_mm256_add_ps(v[i], _mm256_loadu_ps(f + 64 + 8 * i)));
    v[i] = ptxk_fix256(_mm256_add_ps(v[i], _mm256_loadu_ps(f + 96 + 8 * i)));
  }
  const __m256 s16a = ptxk_fix256(_mm256_add_ps(v[0], v[2])), s16b = ptxk_fix256(_mm256_add_ps(v[1], v[3]));   // lanes 0..15
  const __m256 s8 = ptxk_fix256(_mm256_add_ps(s16a, s16b));                                                    // lanes 0..7
  const __m128 s4 = ptxk_fix128(_mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1)));          // lanes 0..3
  const __m128 s2 = ptxk_fix128(_mm_add_ps(s4, _mm_movehl_ps(s4, s4)));                                         // lanes 0, 1
  const __m128 s1 = ptxk_fix128(_mm_add_ps(s2, _mm_shuffle_ps(s2, s2, 1)));
  return static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_castps_si128(s1)));
}
#undef VGPU_PTXK_AVX2
#endif

// Whether the AVX2 path may run: the CPU has AVX2 and FMA (and turbo's own level switch has not taken them away).
inline bool use_avx2() {
#if defined(__x86_64__) && defined(__GNUC__)
  static const bool on = [] {
    if (const char* v = std::getenv("VGPU_TURBO_PTX_KERNELS_SCALAR"); v && *v && *v != '0') return false;
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  }();
  return on;
#else
  return false;
#endif
}

inline void mmvq_row(const uint8_t* x, const uint8_t* yq, const uint32_t* dy, uint32_t n, uint32_t* acc) {
#if defined(__x86_64__) && defined(__GNUC__)
  if (use_avx2()) return mmvq_row_avx2(x, yq, dy, n, acc);
#endif
  mmvq_row_scalar(x, yq, dy, n, acc);
}
inline uint32_t mmvq_reduce(const uint32_t* acc) {
#if defined(__x86_64__) && defined(__GNUC__)
  if (use_avx2()) return mmvq_reduce_avx2(acc);
#endif
  return mmvq_reduce_scalar(acc);
}

// ---- the kernel's identity ---------------------------------------------------------------------------------------------------------

// FNV-1a over what decides a kernel's behaviour: every parameter's size, every instruction's text and guard, every branch's target.
inline uint64_t fingerprint(const ptx::EntryFn& fn) {
  uint64_t h = 0xcbf29ce484222325ull;
  const auto mix = [&h](const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
  };
  const auto mix32 = [&](uint32_t v) { mix(&v, 4); };
  mix32(static_cast<uint32_t>(fn.params.size()));
  for (const ptx::ParamDecl& p : fn.params) mix32(p.size);
  mix32(static_cast<uint32_t>(fn.body.size()));
  for (const ptx::Instr& ins : fn.body) {
    mix(ins.text.data(), ins.text.size());
    mix32(ins.has_pred ? (ins.pred_negated ? 2u : 1u) : 0u);
    if (const auto* bra = std::get_if<ptx::OpBra>(&ins.op)) mix32(static_cast<uint32_t>(bra->target));
  }
  return h;
}

enum class Kind { None, MmvqQ80, MmvqQ80Fusion };

// The two forms as Ollama v0.21.0's cuda_v13 libggml-cuda.so has them (llama.cpp's mmvq.cu compiled by nvcc 13 for sm_86 PTX).
constexpr char kMmvqName[] = "_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj";
constexpr char kMmvqFusionName[] = "_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjj";
// (Patch 0039: canonical prints, ptx_kernel_match.inc; the raw ones of 0031 were 0x2270f63e5f3de260 and 0x1cbf859b07b3daf7.)
constexpr uint64_t kMmvqPrint = 0x6bcb9acf8f965212ull;
constexpr uint64_t kMmvqFusionPrint = 0x3e3324ad258500c9ull;
static const bool kMmvqRegistered = register_kernels({{kMmvqName, kMmvqPrint, 1, "mmvq_q8_0"}, {kMmvqFusionName, kMmvqFusionPrint, 2, "mmvq_q8_0_fusion"}});

struct Tally {
  std::atomic<uint64_t> taken{0}, taken_fusion{0}, taken_gate{0}, other_build{0}, diagnostics{0}, shape{0}, memory{0}, rows{0};
  ~Tally() {
    if (const char* v = std::getenv("VGPU_TURBO_PTX_KERNELS_TRACE"); v && *v && *v != '0')
      std::fprintf(stderr,
                   "[vgpu][turbo] ptx host kernels: %llu launches taken (%llu fused, %llu with a gate; %llu rows), left to the interpreter: "
                   "%llu another build of the kernel, %llu a diagnostic on, %llu shape, %llu memory\n",
                   static_cast<unsigned long long>(taken.load()), static_cast<unsigned long long>(taken_fusion.load()),
                   static_cast<unsigned long long>(taken_gate.load()), static_cast<unsigned long long>(rows.load()),
                   static_cast<unsigned long long>(other_build.load()), static_cast<unsigned long long>(diagnostics.load()),
                   static_cast<unsigned long long>(shape.load()), static_cast<unsigned long long>(memory.load()));
  }
};
inline Tally& tally() {
  static Tally t;
  return t;
}

// (Patch 0039: by match_kernel; the kind numbers of every file, 0031's 1 and 2 among them.)
inline int classify(const ptx::EntryFn& fn) {
  const MatchResult m = match_kernel(fn);
  if (m.kind >= 0) return m.kind;
  if (m.other_build) {
    if (const char* v = std::getenv("VGPU_TURBO_PTX_KERNELS_TRACE"); v && *v && *v != '0') {
      static std::atomic<int> said{0};
      if (said.fetch_add(1) < 16)
        std::fprintf(stderr, "[vgpu][turbo] ptx host kernels: %s has canonical print 0x%016llx, not the known build's\n", fn.name.c_str(),
                     static_cast<unsigned long long>(m.print));
    }
    tally().other_build.fetch_add(1, std::memory_order_relaxed);
    note_other_build(fn.name, m.print);
  }
  return -1;
}

// 0: off. 1: on unless a diagnostic is. 2 (force): on whatever is. 3 (check): the interpreter runs every launch, the host code computes
// it too, and the two results are compared (verify_pending).
inline int mode() {
  const char* v = std::getenv("VGPU_TURBO_PTX_KERNELS");
  if (!v || !*v) return 1;
  if (v[0] == '0' && v[1] == '\0') return 0;
  return std::strcmp(v, "force") == 0 ? 2 : std::strcmp(v, "check") == 0 ? 3 : 1;
}

// VGPU_TURBO_PTX_KERNELS_LOG=<file>: one line per launch of a known kernel (taken, checked, or why not), appended. A program that is
// killed (a server) never prints the tally; the file has it.
inline void log_line(const char* what, const ptx::EntryFn& fn, uint64_t rows, uint32_t n, bool gate, const char* detail = "") {
  static const char* const path = std::getenv("VGPU_TURBO_PTX_KERNELS_LOG");
  if (!path || !*path) return;
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  if (std::FILE* f = std::fopen(path, "a")) {
    std::fprintf(f, "%s %s rows=%llu blocks_per_row=%u gate=%d%s\n", what, fn.name == kMmvqName ? "mmvq_q8_0" : "mmvq_q8_0_fusion",
                 static_cast<unsigned long long>(rows), n, gate ? 1 : 0, detail);
    std::fclose(f);
  }
}

// check mode: what the host code computed for the launch the interpreter is about to run.
struct Pending {
  bool armed = false;
  const ptx::EntryFn* fn = nullptr;
  uint64_t dst = 0;
  uint32_t gx = 0, n = 0;
  bool gate = false;
  std::vector<uint32_t> dst_idx, res;
};
inline Pending& pending() {
  static thread_local Pending p;
  return p;
}
inline std::atomic<uint64_t>& check_mismatches() {
  static std::atomic<uint64_t> n{0};
  return n;
}
// After the interpreter has run the launch: what it stored against what the host code computed. Says so on stderr at the first
// differences, and in the log.
inline void verify_pending_stores(const MemoryManager& mem);   // (patch 0039, ptx_host_kernels_dec.inc)
inline void verify_pending(const MemoryManager& mem) {
  verify_pending_stores(mem);
  Pending& p = pending();
  if (!p.armed) return;
  p.armed = false;
  uint64_t bad = 0, first = 0;
  std::vector<uint32_t> got(p.gx);
  for (size_t ci = 0; ci < p.dst_idx.size(); ++ci) {
    mem.read(p.dst + uint64_t{4} * p.dst_idx[ci], got.data(), uint64_t{4} * p.gx);
    for (uint32_t x = 0; x < p.gx; ++x)
      if (got[x] != p.res[ci * p.gx + x]) {
        if (!bad) first = ci * p.gx + x;
        ++bad;
        if (check_mismatches().fetch_add(1) < 8)
          std::fprintf(stderr, "[vgpu][turbo] ptx host kernels CHECK: %s row %llu: interpreter 0x%08x, host 0x%08x\n", p.fn->name.c_str(),
                       static_cast<unsigned long long>(ci * p.gx + x), got[x], p.res[ci * p.gx + x]);
      }
  }
  char detail[96];
  std::snprintf(detail, sizeof detail, " differing=%llu first=%llu", static_cast<unsigned long long>(bad), static_cast<unsigned long long>(first));
  log_line(bad ? "CHECK-DIFFERENT" : "check-same", *p.fn, p.res.size(), p.n, p.gate, detail);
}

// A diagnostic that reads the launch's counters or that only the interpreter gives. The result cache (VGPU_MEMO) stores a launch's
// counters with its bytes, so it keeps the interpreter too, but only while it can record launches: the vgpu-enterprise wrapper sets
// VGPU_MEMO=1 in both modes, and on memory the cache cannot track (virtual-memory reservations and mappings, which llama.cpp's pool
// uses, handles, shared or peer memory: MemoryManager::memo_untrackable) it refuses every launch and stores nothing, so no entry can
// carry a taken launch's missing counters into a later run. (With VGPU_MEMO on the plain list, no launch was taken under the wrapper.)
// (Patch 0039: returns which, for the log.)
inline const char* diagnostic_on(const LaunchEnv& env, const MemoryManager& mem) {
  const auto set = [](const char* v) { return v && *v && !(v[0] == '0' && v[1] == '\0'); };
  static const char* const names[] = {"VGPU_COUNTERS", "VGPU_COUNTERS_FILE", "VGPU_KERNEL_DIGEST", "VGPU_KERNEL_DIGEST_DUMP",
                                      "VGPU_HOSTGPU_CAPTURE", "VGPU_SASS_TRACE"};
  for (const char* n : names)
    if (set(std::getenv(n))) return n;
  if (set(std::getenv("VGPU_MEMO")) && !mem.memo_untrackable()) return "VGPU_MEMO";
  if (set(env.trace)) return "trace";
  if (set(env.strict)) return "strict";
  if (set(env.race)) return "race";
  if (set(env.max_steps)) return "max_steps";
  if (set(env.fail_alloc) || set(env.fail_launch) || set(env.fail_memcpy)) return "fault";
  if (set(env.lockstep)) return "lockstep";
  return nullptr;
}

// ---- the fused gate's activation, by the interpreter --------------------------------------------------------------------------------

// The kernel's own instructions between the gate's sum and the store ($L__BB36_30's tail to $L__BB36_39 in the fused form), with the
// registers they use, around two loads and a store: element i of `pmain` is the row's sum with its bias (%f145), of `pgate` the gate's
// sum with its bias (%f32), `pop` the activation (ggml_cuda_mm_fusion_args_device::glu_op).
inline const char* glu_text() {
  return R"(.version 9.0
.target sm_86
.address_size 64
.visible .entry vgpu_ptxk_glu(.param .u64 pmain, .param .u64 pgate, .param .u64 pout, .param .u32 pop, .param .u32 pn)
{
.reg .pred %p<40>;
.reg .f32 %f<146>;
.reg .b32 %r<40>;
.reg .b64 %rd<8>;
ld.param.u64 %rd1, [pmain];
ld.param.u64 %rd2, [pgate];
ld.param.u64 %rd3, [pout];
ld.param.u32 %r35, [pop];
ld.param.u32 %r1, [pn];
mov.u32 %r2, %ctaid.x;
shl.b32 %r3, %r2, 5;
mov.u32 %r4, %tid.x;
add.s32 %r5, %r3, %r4;
setp.ge.u32 %p1, %r5, %r1;
@%p1 bra $L_end;
mul.wide.u32 %rd4, %r5, 4;
add.s64 %rd5, %rd1, %rd4;
add.s64 %rd6, %rd2, %rd4;
add.s64 %rd7, %rd3, %rd4;
ld.global.f32 %f145, [%rd5];
ld.global.f32 %f32, [%rd6];
setp.eq.s32 %p35, %r35, 1;
@%p35 bra $L__BB36_37;
setp.eq.s32 %p36, %r35, 2;
@%p36 bra $L__BB36_36;
setp.ne.s32 %p37, %r35, 3;
@%p37 bra $L__BB36_38;
mov.f32 %f104, 0f40E00000;
min.ftz.f32 %f105, %f32, %f104;
min.ftz.f32 %f106, %f145, %f104;
mov.f32 %f107, 0fC0E00000;
max.ftz.f32 %f108, %f106, %f107;
mul.ftz.f32 %f109, %f105, 0f3FD9DB23;
mul.ftz.f32 %f110, %f109, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f111, %f110;
add.ftz.f32 %f112, %f111, 0f3F800000;
div.approx.ftz.f32 %f113, %f105, %f112;
add.ftz.f32 %f114, %f108, 0f3F800000;
mul.ftz.f32 %f145, %f114, %f113;
bra.uni $L__BB36_39;
$L__BB36_37:
mul.ftz.f32 %f119, %f32, 0f3F000000;
mul.ftz.f32 %f120, %f32, 0f3D372713;
fma.rn.ftz.f32 %f121, %f32, %f120, 0f3F800000;
mul.ftz.f32 %f122, %f32, 0f3F4C422A;
mul.ftz.f32 %f123, %f122, %f121;
tanh.approx.f32 %f124, %f123;
add.ftz.f32 %f125, %f124, 0f3F800000;
mul.ftz.f32 %f126, %f119, %f125;
mul.ftz.f32 %f145, %f145, %f126;
bra.uni $L__BB36_39;
$L__BB36_36:
mul.ftz.f32 %f115, %f32, 0fBFB8AA3B;
ex2.approx.ftz.f32 %f116, %f115;
add.ftz.f32 %f117, %f116, 0f3F800000;
div.approx.ftz.f32 %f118, %f32, %f117;
mul.ftz.f32 %f145, %f145, %f118;
bra.uni $L__BB36_39;
$L__BB36_38:
mul.ftz.f32 %f145, %f32, %f145;
$L__BB36_39:
st.global.f32 [%rd7], %f145;
$L_end:
ret;
}
)";
}

// ---- the launch --------------------------------------------------------------------------------------------------------------------

struct MmvqArgs {
  uint64_t vx = 0, vy = 0, ids = 0, bias = 0, gate = 0, gate_bias = 0, dst = 0;
  uint32_t glu_op = 0, ncols = 0;
  uint32_t nchan_y[3] = {}, chan_ratio[3] = {}, sample_ratio[3] = {};   // ggml's uint3 {mp, l, d}
  uint32_t stride_row_x = 0, stride_chan_x = 0, stride_chan_y = 0, stride_chan_dst = 0;
  uint32_t stride_sample_x = 0, stride_sample_y = 0, stride_sample_dst = 0;
};

inline bool read_args(const ptx::EntryFn& fn, const std::vector<std::vector<uint8_t>>& args, MmvqArgs& a) {
  static constexpr uint32_t sizes[18] = {8, 8, 8, 32, 8, 4, 12, 4, 4, 4, 12, 4, 4, 4, 12, 4, 4, 4};
  if (fn.params.size() != 18 || args.size() != 18) return false;
  for (size_t i = 0; i < 18; ++i)
    if (fn.params[i].size != sizes[i] || args[i].size() != sizes[i] || fn.params[i].local_mem) return false;
  const auto u64 = [&](size_t i, size_t off = 0) { uint64_t v; std::memcpy(&v, args[i].data() + off, 8); return v; };
  const auto u32 = [&](size_t i, size_t off = 0) { uint32_t v; std::memcpy(&v, args[i].data() + off, 4); return v; };
  a.vx = u64(0), a.vy = u64(1), a.ids = u64(2), a.dst = u64(4);
  a.bias = u64(3, 0), a.gate = u64(3, 8), a.gate_bias = u64(3, 16), a.glu_op = u32(3, 24);
  a.ncols = u32(5);
  for (int k = 0; k < 3; ++k) a.nchan_y[k] = u32(6, 4 * k), a.chan_ratio[k] = u32(10, 4 * k), a.sample_ratio[k] = u32(14, 4 * k);
  a.stride_row_x = u32(7), a.stride_chan_x = u32(11), a.stride_chan_y = u32(12), a.stride_chan_dst = u32(13);
  a.stride_sample_x = u32(15), a.stride_sample_y = u32(16), a.stride_sample_dst = u32(17);
  return true;
}

// What one (ctaid.y, ctaid.z) of the grid reads and writes, from the kernel's index arithmetic (32-bit, wrapping, as written there).
struct Channel {
  uint32_t x_off = 0;       // r13 + r14: the x block index without the row's term
  uint64_t y_block = 0;     // rd3: the first y block
  uint32_t dst_idx = 0;     // z * stride_sample_dst + y * stride_channel_dst (the row's x is added)
  uint64_t bias_idx = 0;    // zext(z * stride_sample_dst) + zext(r13 * stride_channel_dst) (the row's x is added)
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

// Runs the launch. True: every block's store is made and `stats` is the launch's. False: nothing was done (or stores were made that the
// interpreter now makes again, the same values: see the head of the file) and the launch is the interpreter's.
inline bool mmvq_launch(Kind kind, const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args,
                        MemoryManager& mem, const DeviceProfile& profile, unsigned nthreads, uint64_t grid_id, DeviceLaunches* dl,
                        bool check, LaunchStats& stats) {
  Tally& t = tally();
  const auto no = [&](std::atomic<uint64_t>& why) {
    why.fetch_add(1, std::memory_order_relaxed);
    log_line(&why == &t.shape ? "interpreter-shape" : "interpreter-memory", fn, 0, 0, false);
    return false;
  };
  MmvqArgs a;
  if (!read_args(fn, args, a)) return no(t.shape);
  if (eff.block != std::array<uint32_t, 3>{32, 4, 1} || (profile.warp_size && profile.warp_size != 32)) return no(t.shape);
  if (kind == Kind::MmvqQ80) a.bias = a.gate = a.gate_bias = 0, a.glu_op = 0;   // the plain form does not read its fusion parameter
  const uint32_t gx = eff.grid[0], gy = eff.grid[1], gz = eff.grid[2];
  const uint64_t nchan = uint64_t{gy} * gz, rows = nchan * gx;
  if (rows == 0 || rows > (uint64_t{1} << 28)) return no(t.shape);
  const uint32_t n = a.ncols >> 5;   // blocks of a row (compared as a signed number in the kernel: far below 2^31)
  const bool has_bias = a.bias != 0, has_gate = a.gate != 0, has_gate_bias = has_gate && a.gate_bias != 0;
  // The kernel's loads and stores as runs of their own width: 16-bit from x and the gate, 32-bit everywhere else.
  if ((a.vx & 1) || (a.gate & 1) || (a.vy & 3) || (a.dst & 3) || (a.bias & 3) || (a.gate_bias & 3) || (a.ids & 3)) return no(t.memory);
  // No index may wrap where the kernel's 32-bit arithmetic would: the x block index (a signed 32-bit sum there), the store's index.
  const uint64_t ssd = a.stride_sample_dst, scd = a.stride_chan_dst;
  if (uint64_t{gz - 1} * ssd + uint64_t{gy - 1} * scd + gx > (uint64_t{1} << 32)) return no(t.shape);
  // Two blocks never store to one element (their order would decide what stays).
  if ((gy > 1 && scd < gx) || (gz > 1 && ssd < uint64_t{gy - 1} * scd + gx)) return no(t.shape);

  std::vector<Channel> chans(nchan);
  Range r_out, r_x, r_gate, r_y, r_bias, r_gbias, r_ids;
  if (a.ids) r_ids.add(a.ids, uint64_t{4} * gy);
  for (uint32_t z = 0; z < gz; ++z)
    for (uint32_t y = 0; y < gy; ++y) {
      Channel& c = chans[uint64_t{z} * gy + y];
      uint32_t chan_x, chan_y, bias_chan;
      if (a.ids) {
        uint32_t id = 0;
        if (!mem.load_run(a.ids + uint64_t{4} * y, &id, 4, 4)) return no(t.memory);
        chan_x = id;
        chan_y = y - fastdiv(y, a.nchan_y[0], a.nchan_y[1]) * a.nchan_y[2];
        bias_chan = id;
      } else {
        chan_x = fastdiv(y, a.chan_ratio[0], a.chan_ratio[1]);
        chan_y = y;
        bias_chan = y;
      }
      const uint32_t sample_x = fastdiv(z, a.sample_ratio[0], a.sample_ratio[1]);
      c.y_block = uint64_t{static_cast<uint32_t>(chan_y * a.stride_chan_y)} + uint64_t{static_cast<uint32_t>(z * a.stride_sample_y)};
      c.x_off = sample_x * a.stride_sample_x + chan_x * a.stride_chan_x;
      c.dst_idx = z * a.stride_sample_dst + y * a.stride_chan_dst;
      c.bias_idx = uint64_t{static_cast<uint32_t>(z * a.stride_sample_dst)} + uint64_t{static_cast<uint32_t>(bias_chan * a.stride_chan_dst)};
      // (the kernel adds the thread's first block, at most 31, and steps of 32 to a signed 32-bit index)
      if (uint64_t{c.x_off} + uint64_t{gx - 1} * a.stride_row_x + n + 256 > 0x7FFFFFFFull) return no(t.shape);
      const uint64_t x_bytes = (uint64_t{gx - 1} * a.stride_row_x + n) * kQ80;
      r_out.add(a.dst + uint64_t{4} * c.dst_idx, uint64_t{4} * gx);
      if (n) {
        r_x.add(a.vx + uint64_t{c.x_off} * kQ80, x_bytes);
        if (has_gate) r_gate.add(a.gate + uint64_t{c.x_off} * kQ80, x_bytes);
        r_y.add(a.vy + c.y_block * kQ81, uint64_t{n} * kQ81);
      }
      if (has_bias) r_bias.add(a.bias + 4 * c.bias_idx, uint64_t{4} * gx);
      if (has_gate_bias) r_gbias.add(a.gate_bias + 4 * c.bias_idx, uint64_t{4} * gx);
    }
  for (const Range* in : {&r_x, &r_gate, &r_y, &r_bias, &r_gbias, &r_ids})
    if (r_out.overlaps(*in)) return no(t.shape);

  // Every row's sum (with its bias), and the gate's.
  std::vector<uint32_t> res(rows), gres(has_gate ? rows : 0);
  constexpr uint64_t kChunk = 32;
  const uint64_t chunks = (rows + kChunk - 1) / kChunk;
  const uint64_t work = rows * (uint64_t{n} + 8) * (has_gate ? 2 : 1);
  const unsigned threads = static_cast<unsigned>(std::min<uint64_t>({nthreads ? nthreads : 1u, chunks, work / 16384 + 1}));
  std::atomic<uint64_t> next{0};
  std::atomic<bool> failed{false};
  const auto body = [&](unsigned) {
    try {
      std::vector<uint8_t> xbuf(size_t{n} * kQ80 + 32), gbuf(has_gate ? size_t{n} * kQ80 + 32 : 0), ybuf(size_t{n} * kQ81 + 32);
      std::vector<uint32_t> dy(n);
      uint64_t have_chan = ~uint64_t{0};
      alignas(32) uint32_t acc[128];
      for (;;) {
        const uint64_t ch = next.fetch_add(1, std::memory_order_relaxed);
        if (ch >= chunks || failed.load(std::memory_order_relaxed)) return;
        for (uint64_t row = ch * kChunk, end = std::min(rows, row + kChunk); row < end; ++row) {
          const uint64_t ci = row / gx;
          const uint32_t x = static_cast<uint32_t>(row % gx);
          const Channel& c = chans[ci];
          if (ci != have_chan && n) {
            if (!mem.load_run(a.vy + c.y_block * kQ81, ybuf.data(), uint64_t{n} * kQ81, 4)) return failed.store(true);
            for (uint32_t b = 0; b < n; ++b) {
              uint16_t h;
              std::memcpy(&h, ybuf.data() + size_t{b} * kQ81, 2);   // the low half of the block's first word
              dy[b] = half_to_f32(h);
            }
            have_chan = ci;
          }
          const uint64_t x_block = uint64_t{c.x_off} + uint64_t{x} * a.stride_row_x;
          uint32_t v = 0;
          if (n) {
            if (!mem.load_run(a.vx + x_block * kQ80, xbuf.data(), uint64_t{n} * kQ80, 2)) return failed.store(true);
            std::memset(acc, 0, sizeof acc);
            mmvq_row(xbuf.data(), ybuf.data(), dy.data(), n, acc);
            v = mmvq_reduce(acc);
          }
          if (has_bias) {
            uint32_t b = 0;
            if (!mem.load_run(a.bias + 4 * (c.bias_idx + x), &b, 4, 4)) return failed.store(true);
            v = add_ftz(b, v);
          }
          res[row] = v;
          if (!has_gate) continue;
          uint32_t g = 0;
          if (n) {
            if (!mem.load_run(a.gate + x_block * kQ80, gbuf.data(), uint64_t{n} * kQ80, 2)) return failed.store(true);
            std::memset(acc, 0, sizeof acc);
            mmvq_row(gbuf.data(), ybuf.data(), dy.data(), n, acc);
            g = mmvq_reduce(acc);
          }
          if (has_gate_bias) {
            uint32_t b = 0;
            if (!mem.load_run(a.gate_bias + 4 * (c.bias_idx + x), &b, 4, 4)) return failed.store(true);
            g = add_ftz(b, g);
          }
          gres[row] = g;
        }
      }
    } catch (...) {
      failed.store(true);
    }
  };
  if (threads <= 1) body(0);
  else run_parallel(threads, body);
  if (failed.load()) return no(t.memory);

  if (has_gate) {
    // The activation: the kernel's own instructions (glu_text), run by the interpreter over the rows' pairs in a memory of their own.
    try {
      static const ptx::Module glu = ptx::parse(glu_text());
      const ptx::EntryFn& gfn = glu.entries.at(0);
      const uint64_t bytes = rows * 4;
      MemoryManager scratch{std::max<uint64_t>(uint64_t{1} << 22, 4 * bytes + (uint64_t{1} << 20))};
      const uint64_t pmain = scratch.alloc(bytes), pgate = scratch.alloc(bytes), pout = scratch.alloc(bytes);
      scratch.write(pmain, res.data(), bytes);
      scratch.write(pgate, gres.data(), bytes);
      const auto arg = [](uint64_t v, size_t size) {
        std::vector<uint8_t> b(size);
        std::memcpy(b.data(), &v, size);
        return b;
      };
      const std::vector<std::vector<uint8_t>> gargs = {arg(pmain, 8), arg(pgate, 8), arg(pout, 8), arg(a.glu_op, 4), arg(rows, 4)};
      LaunchConfig gcfg = eff;
      gcfg.grid = {static_cast<uint32_t>((rows + 31) / 32), 1, 1};
      gcfg.block = {32, 1, 1};
      gcfg.shared_bytes = 0;
      ParamBuffer pb = build_params(gfn, gargs);
      LaunchStats gstats;
      Interpreter interp(gfn, gcfg, pb, scratch, profile, nullptr, gstats, ProgressFn{});
      interp.set_grid_id(grid_id);
      interp.set_device_launches(dl);
      interp.run_grid();
      scratch.read(pout, res.data(), bytes);
    } catch (...) {
      return no(t.memory);
    }
  }

  if (check) {   // the interpreter runs the launch; verify_pending compares
    Pending& p = pending();
    p.armed = true, p.fn = &fn, p.dst = a.dst, p.gx = gx, p.n = n, p.gate = has_gate;
    p.dst_idx.resize(nchan);
    for (uint64_t ci = 0; ci < nchan; ++ci) p.dst_idx[ci] = chans[ci].dst_idx;
    p.res = std::move(res);
    return false;
  }
  for (uint64_t ci = 0; ci < nchan; ++ci)
    if (!mem.store_run(a.dst + uint64_t{4} * chans[ci].dst_idx, res.data() + ci * gx, uint64_t{4} * gx, 4)) return no(t.memory);

  stats = LaunchStats{};
  stats.blocks = rows;
  stats.warps = rows * 4;
  t.taken.fetch_add(1, std::memory_order_relaxed);
  if (kind == Kind::MmvqQ80Fusion) t.taken_fusion.fetch_add(1, std::memory_order_relaxed);
  if (has_gate) t.taken_gate.fetch_add(1, std::memory_order_relaxed);
  t.rows.fetch_add(rows, std::memory_order_relaxed);
  log_line("taken", fn, rows, n, has_gate);
  return true;
}

// Patch 0039 (docs/ergo-llamadec.md): flash_attn_stream_k_fixup, mul_mat_vec_f, quantize_q8_1.
#include "vgpu/exec/ptx_host_kernels_dec.inc"

// launch_grid's question, before it makes an interpreter: true when the launch has been run here (`stats` is then its result).
// `plain`: an ordinary launch (not cooperative, the default scheduler, no clusters).
inline bool try_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                       const DeviceProfile& profile, const LaunchEnv& env, bool plain, unsigned nthreads, uint64_t grid_id,
                       DeviceLaunches* dl, LaunchStats& stats) {
  if (!vgpu::simd::turbo::cpu_turbo_enabled()) return false;
  const int m = mode();
  if (m == 0) return false;
  const int k = classify(fn);
  if (k < 0) return false;
  if (k >= kFixup64x4x2 && !dec_enabled()) return false;   // (patch 0039: VGPU_TURBO_PTX_KERNELS_DEC=0 keeps only 0031's kernels)
  pending().armed = false;
  pending_stores().armed = false;
  const char* diag = !plain ? "not-plain" : m == 1 ? diagnostic_on(env, mem) : nullptr;
  if (diag) {
    tally().diagnostics.fetch_add(1, std::memory_order_relaxed);
    if (k >= kFixup64x4x2) dec_log("interpreter-diagnostic", fn.name.c_str(), (std::string(" ") + diag).c_str());
    else log_line("interpreter-diagnostic", fn, 0, 0, false, (std::string(" ") + diag).c_str());
    return false;
  }
  if (k >= kFixup64x4x2) return dec_launch(k, fn, eff, args, mem, profile, nthreads, m == 3, stats);
  return mmvq_launch(static_cast<Kind>(k), fn, eff, args, mem, profile, nthreads, grid_id, dl, m == 3, stats);
}

}  // namespace ptxk
