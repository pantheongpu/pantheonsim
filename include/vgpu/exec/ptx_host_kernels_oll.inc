// Turbo (patch 0057, docs/ollama-dec.md): more of the kernels Ollama's decode still ran in the interpreter after 0049 run whole as host
// code. Included by src/exec/interpreter.cpp after ptx_host_kernels_flash.inc; launch_grid asks ptxol::try_launch() after ptxfa::, and
// launch() calls ptxol::verify_pending() after the grid. 0031's float rules and canonical print, 0039's Engine, 0040's diagnostics,
// 0049's trust rules (first launch of a key checked, a difference turns the kernel's build off), unchanged.
//
// The kernels (Ollama v0.21.0, cuda_v13 libggml-cuda.so, sm_86 PTX; tests/unit/ggml_mmvf_half.ptx.inc, ggml_flash_np.ptx.inc,
// ggml_rope.ptx.inc), recognised by the mangled name and the canonical print (ptx_kernel_match.inc: a rebuild that renames registers or
// labels is taken, a changed instruction is not):
//
//   mul_mat_vec_f<half, half, 1, B, false>, B = 32, 64, ..., 256   mmvf.cu: the F16-weight matrix-vector product with an f16 accumulator
//                                                                  (smollm2:135m's decode: every projection and the output layer)
//   flash_attn_ext_f16<64, 64, 4, 2> and <64, 64, 32, 1>           fattn-mma-f16.cuh with np > 1 warps a column (granite3.1-moe:1b's
//                                                                  decode attention; smollm2's short-prompt prefill and decode)
//   rope_norm<true, false, float, float | half>                    rope.cu: the rotary embedding (every model, every layer, every step)
//
// Each kernel's own section below gives its formula. SAME BITS for mul_mat_vec_f: written from the PTX, in its order: thread t (of B) keeps an f16x2 sum from +0 and for col2 = t, t + B, ... < ncols2 does
// sum = add.f16x2(sum, mul.f16x2(x2[col2], {cvt.rn.f16.f32(y.x), cvt.rn.f16.f32(y.y)})): two separately rounded f16 operations per half,
// no fma. The interpreter makes each as the double result rounded once to f16 (double_to_f16, the canonical NaN 0x7FFF). The host makes
// them in f32 with F16C: a product of two halves is exact in f32, and for an f16 sum the f32 sum rounded again to f16 is the correctly
// rounded f16 sum (f32's 24 bits >= 2 x 11 + 2: double rounding is innocuous for +, x), so both are the interpreter's bits; a NaN's payload
// is never seen (every NaN the chain makes reaches the f32 sums below, whose add.ftz gives the canonical NaN). cvt.rn.f16.f32 of y is the
// interpreter's own (Engine::cvt_rn_f16), once per channel. Then thread t's add.ftz(f32(low), f32(high)) (cvt.f32.f16 is the engine's
// table), the warp's butterfly add.ftz 16, 8, 4, 2, 1, and with B > 32 each warp's result in data_mmv (zeros for the warps past B / 32)
// and the butterfly again; thread 0 stores. Every butterfly is of add.ftz (IEEE with canonical NaN: the same bits for both operand
// orders), so all lanes agree and the host computes lane 0's value.
//
// ANY DOUBT IS THE INTERPRETER'S, as in 0049: another print, a diagnostic, not a plain launch, the block not the kernel's (mmvf: (B, 1, 1)
// and at least 128 bytes of shared memory; each section lists its own), a directed rounding mode somewhere in the process, a host without AVX2 and F16C, an address load_run /
// store_run does not serve, two rows storing one byte, a store inside something the launch reads. Nothing is written before the whole
// launch is computed. NOT REPRODUCED: the counters (blocks and warps only); a run that reads counters is a diagnostic.
//
// Switches: VGPU_TURBO_PTX_KERNELS=0|check|force (0031's), VGPU_TURBO_OLL=0 (only this file), VGPU_TURBO_OLL_CHECK=<n>|all (default 1),
// VGPU_TURBO_OLL_TRACE=1 (a tally at exit), VGPU_TURBO_OLL_TEST_FLIP=1 (tests: a host result made wrong on purpose).

namespace ptxol {

using ptxfa::param_sizes_are;
using ptxfa::print_of;
using ptxfa::Took;
using ptxfa::u32_at;
using ptxfa::u64_at;
using ptxk::add_ftz;
using ptxk::half_to_f32;
using ptxk::Range;
using ptxk::Refuse;
using ptxk::wmul;
// 0039's helpers, and (a friend of Interpreter: patch 0057 adds the declaration) the approximate forms rope_norm uses and min.
struct Engine : ptxk::Engine {
  // lg2, sin, cos, rcp .approx.ftz.f32 (OpMath with the model on: approx32, nothing around it)
  static uint32_t approx_ftz(ptx::MathOp op, uint32_t x) { return static_cast<uint32_t>(Interpreter::approx32(op, true, x)); }
  static uint32_t min_ftz(uint32_t a, uint32_t b) { return ptxk::flush32(Interpreter::ptx_min32(ptxk::flush32(a), ptxk::flush32(b))); }
};

enum Which : int { kMmvh = 0, kFa = 1, kRope = 2, kMmvhf = 3 };   // (kMmvhf: patch 0076, ptx_host_kernels_r28_fusion.inc)
constexpr int kKinds = 4;
inline const char* kind_name(int i) { return i == kMmvh ? "mmvf half" : i == kFa ? "mma f16 np>1" : i == kRope ? "rope_norm" : "mmvf half fused"; }

struct Tally {
  std::atomic<uint64_t> taken[kKinds]{}, checked_same[kKinds]{}, checked_diff[kKinds]{}, other_build[kKinds]{}, diagnostics[kKinds]{}, shape[kKinds]{},
      memory[kKinds]{}, off[kKinds]{};
  ~Tally() {
    if (const char* v = std::getenv("VGPU_TURBO_OLL_TRACE"); v && *v && *v != '0')
      for (int i = 0; i < kKinds; ++i)
        std::fprintf(stderr,
                     "[vgpu][turbo] oll %s: %llu taken, %llu checked the same, %llu checked DIFFERENT; left to the interpreter: %llu another "
                     "build, %llu a diagnostic on, %llu shape, %llu memory, %llu turned off\n",
                     kind_name(i), (unsigned long long)taken[i].load(), (unsigned long long)checked_same[i].load(),
                     (unsigned long long)checked_diff[i].load(), (unsigned long long)other_build[i].load(),
                     (unsigned long long)diagnostics[i].load(), (unsigned long long)shape[i].load(), (unsigned long long)memory[i].load(),
                     (unsigned long long)off[i].load());
  }
};
inline Tally& tally() {
  static Tally t;
  return t;
}
inline bool enabled() {
  const char* v = std::getenv("VGPU_TURBO_OLL");
  return !(v && v[0] == '0' && v[1] == '\0');
}
inline uint64_t check_count() {
  const char* v = std::getenv("VGPU_TURBO_OLL_CHECK");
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
inline bool trace2() {
  static const bool on = [] { const char* v = std::getenv("VGPU_TURBO_OLL_TRACE"); return v && v[0] == '2'; }();
  return on;
}
inline bool miss(int line) {
  if (trace2()) std::fprintf(stderr, "[vgpu][turbo] oll: memory refused at line %d\n", line);
  return false;
}

struct Pending {
  bool armed = false;
  int which = 0;
  uint64_t print = 0;
  std::string key;
  std::vector<std::pair<uint64_t, std::vector<uint8_t>>> runs;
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
  Tally& t = tally();
  if (bad) {
    t.checked_diff[p.which].fetch_add(1, std::memory_order_relaxed);
    off_print(p.print, true);
    std::fprintf(stderr,
                 "[vgpu][turbo] oll: the host result differs from the interpreter's (%llu of %llu bytes, first at 0x%llx: interpreter 0x%02x, "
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

// ---- mul_mat_vec_f<half, half, 1, B, false> ------------------------------------------------------------------------------------------

struct MmvhInstance {
  int block;
  uint64_t print;
};
// Canonical prints of the library's sm_86 PTX (tests/unit/ggml_mmvf_half.ptx.inc).
constexpr MmvhInstance kMmvhInstances[] = {
    {32, 0x13cacb770f9d6beeull},  {64, 0x7240e2e0ceb9c916ull},  {96, 0x56f96d28a55ba660ull},  {128, 0xced223271153a236ull},
    {160, 0xe50a4da24e3c25daull}, {192, 0xcec4a44b65b55e46ull}, {224, 0x1561d8f49ac90220ull}, {256, 0xf8d9979feccb4c54ull},
};
inline std::string mmvh_name(int b) {
  return "_Z13mul_mat_vec_fI6__halfS0_Li1ELi" + std::to_string(b) + "ELb0EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii";
}
inline const MmvhInstance* mmvh_instance(const std::string& n) {
  static const std::unordered_map<std::string, const MmvhInstance*> by_name = [] {
    std::unordered_map<std::string, const MmvhInstance*> m;
    for (const MmvhInstance& f : kMmvhInstances) m.emplace(mmvh_name(f.block), &f);
    return m;
  }();
  const auto it = by_name.find(n);
  return it == by_name.end() ? nullptr : it->second;
}

#if defined(__x86_64__) && defined(__GNUC__)
#define VGPU_OLL_F16C __attribute__((target("avx2,f16c")))
// acc[i] = add.f16(acc[i], mul.f16(x[i], y[i])) for i < n (halves): eight at a time in f32 (see the head of the file), the tail one by one.
VGPU_OLL_F16C inline void mmvh_pass(uint16_t* acc, const uint16_t* x, const uint16_t* y, uint32_t n) {
  uint32_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 xv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i)));
    const __m256 yv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(y + i)));
    const __m256 pv = _mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_mul_ps(xv, yv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const __m256 av = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(acc + i)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(acc + i), _mm256_cvtps_ph(_mm256_add_ps(av, pv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  }
  for (; i < n; ++i) {
    const float p = _cvtsh_ss(_cvtss_sh(_cvtsh_ss(x[i]) * _cvtsh_ss(y[i]), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    acc[i] = _cvtss_sh(_cvtsh_ss(acc[i]) + p, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  }
}
#undef VGPU_OLL_F16C
#endif

// One row's result: the B threads' f16x2 chains over x (2 ncols2 halves) and y (the same count, already f16), then the reductions.
inline uint32_t mmvh_row(const uint16_t* x, const uint16_t* yh, uint32_t ncols2, uint32_t B, uint16_t* acc) {
  std::fill(acc, acc + 2 * B, uint16_t{0});
#if defined(__x86_64__) && defined(__GNUC__)
  for (uint32_t base = 0; base < ncols2; base += B) mmvh_pass(acc, x + 2 * base, yh + 2 * base, 2 * std::min(B, ncols2 - base));
#endif
  uint32_t s[256];
  for (uint32_t t = 0; t < B; ++t) s[t] = add_ftz(half_to_f32(acc[2 * t]), half_to_f32(acc[2 * t + 1]));
  if (B == 32) return ptxk::butterfly_lane0(s);
  uint32_t warp[32] = {};   // data_mmv: zeros, then each warp's lane 0
  for (uint32_t w = 0; w < B / 32; ++w) warp[w] = ptxk::butterfly_lane0(s + 32 * w);
  return ptxk::butterfly_lane0(warp);
}

inline Took mmvh_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                        const MmvhInstance& in, unsigned nthreads, std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& runs, std::string& key) {
  static constexpr uint32_t sizes[18] = {8, 8, 8, 32, 8, 4, 4, 4, 4, 4, 12, 4, 4, 4, 12, 4, 4, 4};
  if (!param_sizes_are(fn, args, sizes)) return Took::Shape;
  const uint32_t B = static_cast<uint32_t>(in.block);
  if (eff.block != std::array<uint32_t, 3>{B, 1, 1} || eff.cluster[0] > 1 || (B > 32 && eff.shared_bytes < 128)) return Took::Shape;
  static const bool cpu = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
  if (!cpu || g_directed_rounding.load(std::memory_order_relaxed) != 0) return Took::Shape;
  const uint64_t px = u64_at(args, 0), py = u64_at(args, 1), pids = u64_at(args, 2), pdst = u64_at(args, 4);
  const int32_t ncols2 = static_cast<int32_t>(u32_at(args, 5)), nchan_y = static_cast<int32_t>(u32_at(args, 6)),
                stride_row = static_cast<int32_t>(u32_at(args, 7));
  const uint32_t cr_mp = u32_at(args, 10, 0), cr_l = u32_at(args, 10, 4);
  const int32_t s_chan_x = static_cast<int32_t>(u32_at(args, 11)), s_chan_y = static_cast<int32_t>(u32_at(args, 12)),
                s_chan_dst = static_cast<int32_t>(u32_at(args, 13));
  const uint32_t sr_mp = u32_at(args, 14, 0), sr_l = u32_at(args, 14, 4);
  const int32_t s_samp_x = static_cast<int32_t>(u32_at(args, 15)), s_samp_y = static_cast<int32_t>(u32_at(args, 16)),
                s_samp_dst = static_cast<int32_t>(u32_at(args, 17));
  const uint32_t gx = eff.grid[0], gy = eff.grid[1], gz = eff.grid[2];
  const uint64_t rows = uint64_t{gx} * gy * gz;
  if (rows == 0 || rows > (uint64_t{1} << 28) || gx > 0x7FFFFFFFu || gy > 0x7FFFFFFFu || gz > 0x7FFFFFFFu) return Took::Shape;
  if (ncols2 > (1 << 24)) return Took::Shape;
  const uint32_t n2 = ncols2 > 0 ? static_cast<uint32_t>(ncols2) : 0;   // threads below ncols2 have a chain
  if ((pdst & 3) || (pids & 3)) return Took::Memory;
  char k[160];
  std::snprintf(k, sizeof k, "mmvf<half,half,1,%u> grid=%ux%ux%u ncols2=%d ids=%d", B, gx, gy, gz, ncols2, pids != 0);
  key = k;
  struct Chan {
    int64_t x_off, y_off;   // in elements (halves of x, floats of y), without the row's term (x) / the thread's (both)
    int64_t dst_off;        // without the row
  };
  std::vector<Chan> chans(uint64_t{gy} * gz);
  try {
    for (uint32_t z = 0; z < gz; ++z)
      for (uint32_t yb = 0; yb < gy; ++yb) {
        const int32_t r2 = static_cast<int32_t>(yb), r37 = static_cast<int32_t>(z);
        int32_t r125, r126;
        if (pids) {
          uint32_t id;
          if (!mem.load_run(pids + static_cast<uint64_t>(int64_t{r2} * 4), &id, 4, 4)) return Took::Memory;
          r125 = static_cast<int32_t>(id);
          r126 = ptxk::rem_s32(r2, nchan_y);
        } else {
          r125 = static_cast<int32_t>(ptxk::fastdiv(static_cast<uint32_t>(r2), cr_mp, cr_l));
          r126 = r2;
        }
        const int32_t r40 = static_cast<int32_t>(ptxk::fastdiv(static_cast<uint32_t>(r37), sr_mp, sr_l));
        Chan& c = chans[uint64_t{z} * gy + yb];
        // x: (rd3 * rd4 + rd5) + rd6 (the row) + 2t; y: rd7 * rd8 + rd9 + 2t; dst: sext(r1) + sext(r2 * s_chan_dst) + sext(s_samp_dst) * rd7
        c.x_off = static_cast<int64_t>(static_cast<uint64_t>(int64_t{r40}) * static_cast<uint64_t>(int64_t{s_samp_x}) +
                                       static_cast<uint64_t>(int64_t{wmul(r125, s_chan_x)}));
        c.y_off = static_cast<int64_t>(static_cast<uint64_t>(int64_t{r37}) * static_cast<uint64_t>(int64_t{s_samp_y}) +
                                       static_cast<uint64_t>(int64_t{wmul(r126, s_chan_y)}));
        c.dst_off = static_cast<int64_t>(static_cast<uint64_t>(int64_t{wmul(r2, s_chan_dst)}) +
                                         static_cast<uint64_t>(int64_t{s_samp_dst}) * static_cast<uint64_t>(int64_t{r37}));
      }
  } catch (const Refuse&) {
    return Took::Shape;
  }
  const auto sane = [](int64_t v) { return v > -(int64_t{1} << 60) && v < (int64_t{1} << 60); };
  std::vector<std::pair<uint64_t, uint64_t>> outs;
  outs.reserve(rows);
  Range r_x, r_y, r_ids;
  if (pids) r_ids.add(pids, uint64_t{4} * gy);
  for (const Chan& c : chans) {
    if (!sane(c.x_off) || !sane(c.y_off) || !sane(c.dst_off)) return Took::Shape;
    for (uint32_t r = 0; r < gx; ++r) {
      const int64_t row = int64_t{wmul(static_cast<int32_t>(r), stride_row)};
      outs.emplace_back(pdst + static_cast<uint64_t>((c.dst_off + int64_t{static_cast<int32_t>(r)}) * 4), 4);
      if (n2) r_x.add(px + static_cast<uint64_t>((c.x_off + row) * 2), uint64_t{n2} * 4);
    }
    if (n2) r_y.add(py + static_cast<uint64_t>(c.y_off * 4), uint64_t{n2} * 8);
  }
  if (!ptxk::disjoint(outs)) return Took::Shape;
  for (const Range* r : {&r_x, &r_y, &r_ids})
    if (ptxk::overlaps_any(outs, *r)) return Took::Shape;

  // y as the kernel's cvt.rn.f16.f32 makes it, once per channel (the interpreter's own conversion)
  std::vector<std::vector<uint16_t>> yh(chans.size());
  if (n2)
    for (uint64_t ci = 0; ci < chans.size(); ++ci) {
      std::vector<uint32_t> yf(size_t{n2} * 2);
      const uint64_t ya = py + static_cast<uint64_t>(chans[ci].y_off * 4);
      if ((ya & 7) || !mem.load_run(ya, yf.data(), uint64_t{n2} * 8, 8)) return miss(__LINE__), Took::Memory;
      yh[ci].resize(yf.size() + 16);
      for (size_t i = 0; i < yf.size(); ++i) yh[ci][i] = Engine::cvt_rn_f16(yf[i]);
    }
  std::vector<uint32_t> res(rows);
  std::atomic<uint64_t> next{0};
  std::atomic<bool> failed{false};
  constexpr uint64_t kChunk = 16;
  const uint64_t chunks = (rows + kChunk - 1) / kChunk;
  const uint64_t work = rows * (uint64_t{n2} * 2 + 64);
  const unsigned threads = static_cast<unsigned>(std::min<uint64_t>({nthreads ? nthreads : 1u, chunks, work / 32768 + 1}));
  const auto body = [&](unsigned) {
    try {
      std::vector<uint16_t> xb(size_t{n2} * 2 + 16), acc(2 * 256);
      for (;;) {
        const uint64_t ch = next.fetch_add(1, std::memory_order_relaxed);
        if (ch >= chunks || failed.load(std::memory_order_relaxed)) return;
        for (uint64_t i = ch * kChunk, end = std::min(rows, i + kChunk); i < end; ++i) {
          const uint64_t ci = i / gx;
          const uint32_t r = static_cast<uint32_t>(i % gx);
          if (n2) {
            const int64_t row = int64_t{wmul(static_cast<int32_t>(r), stride_row)};
            const uint64_t xa = px + static_cast<uint64_t>((chans[ci].x_off + row) * 2);
            if ((xa & 3) || !mem.load_run(xa, xb.data(), uint64_t{n2} * 4, 4)) return void(miss(__LINE__)), failed.store(true);
          }
          res[i] = mmvh_row(xb.data(), n2 ? yh[ci].data() : nullptr, n2, B, acc.data());
        }
      }
    } catch (...) {
      failed.store(true);
    }
  };
  if (threads <= 1) body(0);
  else run_parallel(threads, body);
  if (failed.load()) return Took::Memory;
  // (one run per channel: its rows' results are contiguous, dst_off + row)
  for (uint64_t ci = 0; ci < chans.size(); ++ci) {
    std::vector<uint8_t> b(uint64_t{gx} * 4);
    std::memcpy(b.data(), res.data() + ci * gx, b.size());
    runs.emplace_back(pdst + static_cast<uint64_t>(chans[ci].dst_off * 4), std::move(b));
  }
  return Took::Yes;
}

// ---- flash_attn_ext_f16<64, 64, 4, 2> and <64, 64, 32, 1>: np > 1 ---------------------------------------------------------------------
//
// fattn-mma-f16.cuh with fewer columns than 0049's: 8 (granite3.1-moe:1b's decode, ncols2 = 2) and 32 (the short prompts' prefill,
// ncols2 = 1). Then np = 4 and 2 warps share a column: warp p of the column's group owns the KV rows 16 (b np + p) + 0..15 of each KV tile
// (b = 0, 1), keeps its own max, row sums and f16 VKQ over them, and the block combines the np at the end. Per column jc and KV tile
// (nbatch_fa = 128 rows for 8 columns, 64 for 32; Ampere's configuration), written from the source with the PTX's operations:
//   Q, KQ, the mask       as 0049's (kKqChain: the f32 mma chain from +0 over k = 0..63; add.ftz of the mask)
//   warp p's max          max.ftz(old, KQ[i] + 0.6931) over its rows, then the warp's butterfly (16, 8, 4 or 2, 1): all of max's
//                         operands in any order give the same bits. <32, 1>'s bound check (the last tile, rows past the KV length) is the
//                         source's: k0 + get_j(l) < k_VKQ_sup WITHOUT the warp's offset 16 p, so warp 1 also takes the zero scores of rows
//                         past the bound into its max; the exp loop's check has the offset
//   P[i]                  ex2.approx.ftz((KQ[i] - M_p) log2 e) (0 past the bound); lane partial sums add.ftz from +0 in the lane's order:
//                         8 columns: lane a = 0..7 has rows a, a + 8 of each of its two 16-row tiles; 32: lane t = 0..3 has rows 2t, 2t + 1,
//                         8 + 2t, 9 + 2t
//   scale                 ex2((old - M_p) log2 e), 0 unless old - M_p >= -20; lane rowsum = fma.ftz(rowsum, scale, its sum)
//   VKQ_p[d]              mul.f16x2(VKQ_p[d], half(scale)), then per 16 rows of warp p (in row order) the f16 mma (kVkqChain, rounded once)
// and at the end warp p's rowsum = the lanes' butterfly (8 columns: ((r0 + r4) + (r2 + r6)) + ((r1 + r5) + (r3 + r7)); 32: (r0 + r2) +
// (r1 + r3)), the combine: cmn = max over p of M_p, cms_p = ex2((M_p - cmn) log2 e) (no threshold), crs = the butterfly of mul.ftz(cms_p,
// rowsum_p) (np = 4: (s0 + s2) + (s1 + s3); np = 2: s0 + s1), out[d] = the fma.ftz chain cms_p * float(VKQ_p[d]) from +0 over p = 0..np-1,
// div.approx.ftz by crs when the block has the whole tile, else stored raw with (cmn, crs) for the fixup (0039's <64, 4, 2>, 0049's
// <64, 32, 1>). THE MMA ORDERS are turbo's mma.sync, measured per instance by the unit test's probes (tests/unit/test_turbo_oll.cpp), and
// the path is taken only under turbo's sum (tc86::turbo_cpu()), as 0049's. Refused as 0049's: sinks, alibi, no mask with ncols2 > 1,
// gridDim.y or .z > 1, a host without AVX2/FMA/F16C.
struct FaInstance {
  int ncols1, ncols2;
  uint64_t print;
};
// Canonical prints of the library's sm_86 PTX (tests/unit/ggml_flash_np.ptx.inc).
constexpr FaInstance kFaInstances[] = {{4, 2, 0x0c88c13b01973439ull}, {32, 1, 0xe7dcff4f396beaafull}};
inline const FaInstance* fa_instance(const std::string& n) {
  static const std::unordered_map<std::string, const FaInstance*> by_name = [] {
    std::unordered_map<std::string, const FaInstance*> m;
    for (const FaInstance& f : kFaInstances) m.emplace(ptxfa::mma_name(f.ncols1, f.ncols2), &f);
    return m;
  }();
  const auto it = by_name.find(n);
  return it == by_name.end() ? nullptr : it->second;
}
// The mma chains (measured: the unit test's probes). KQ: chain position p takes k = kFaKqChain(p) of the 64; VKQ: each mma of 16 rows
// takes its row kFaVkqChain(p).
constexpr int kFaKqChain(int p) { return p; }
constexpr int kFaVkqChain(int p) { return p; }

// An instance's shape.
struct FaShape {
  int ncols, np, nb, tpw;   // columns, warps a column, KV rows a tile, 16-row tiles a warp
  bool oob, wide;           // the bound check (ncols2 = 1); 16 columns a warp (else 8)
  explicit FaShape(const FaInstance& in)
      : ncols(in.ncols1 * in.ncols2), np(ncols == 8 ? 4 : 2), nb(ncols == 8 ? 128 : 64), tpw(nb / (np * 16)), oob(in.ncols2 == 1),
        wide(ncols != 8) {}
  int row(int p, int b, int e) const { return 16 * (b * np + p) + e; }
};

// A worker's tiles: Q (halves as floats) [jc][k], K transposed [k][i], V [i][d], KQ then P [jc][i]; per warp of a column the f16 VKQ
// [p][jc][d], the max, the lanes' row sums.
struct FaWork {
  alignas(32) float q[32][64], kt[64][128], v[128][64], kq[32][128], ph[32][128];
  alignas(32) uint16_t vkq[4][32][64];
  uint32_t kqmax[4][32], rs[4][32][8];
  uint16_t mrow[32][128];
};

__attribute__((target("avx2,fma,f16c"))) inline void fa_kq(FaWork& w, const FaShape& s) {
  const __m256 nan = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  for (int jc = 0; jc < s.ncols; ++jc)
    for (int i0 = 0; i0 < s.nb; i0 += 8) {
      __m256 acc = _mm256_setzero_ps();
      for (int p = 0; p < 64; ++p) {
        const int k = kFaKqChain(p);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(w.q[jc][k]), _mm256_load_ps(&w.kt[k][i0]), acc);
      }
      _mm256_store_ps(&w.kq[jc][i0], _mm256_blendv_ps(acc, nan, _mm256_cmp_ps(acc, acc, _CMP_UNORD_Q)));
    }
}
__attribute__((target("avx2,fma,f16c"))) inline void fa_vkq(FaWork& w, const FaShape& s) {
  const __m256 nan = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  for (int p = 0; p < s.np; ++p)
    for (int jc = 0; jc < s.ncols; ++jc)
      for (int d0 = 0; d0 < 64; d0 += 8) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&w.vkq[p][jc][d0]));
        for (int b = 0; b < s.tpw; ++b) {
          __m256 acc = _mm256_cvtph_ps(h);
          for (int c = 0; c < 16; ++c) {
            const int i = s.row(p, b, kFaVkqChain(c));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(w.ph[jc][i]), _mm256_load_ps(&w.v[i][d0]), acc);
          }
          h = _mm256_cvtps_ph(_mm256_blendv_ps(acc, nan, _mm256_cmp_ps(acc, acc, _CMP_UNORD_Q)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(&w.vkq[p][jc][d0]), h);
      }
}

// One process_tile: the columns of tile jt of head group zt of `seq`, KV tiles kb0_start .. (at least one); its stores go to `runs`.
inline bool fa_tile(MemoryManager& mem, const ptxfa::MmaArgs& a, const FaShape& s, int64_t bx, int64_t seq, int64_t zt, int64_t jt,
                    int64_t kb0_start, int64_t kb0_stop, bool needs_fixup, bool is_fixup, FaWork& w, ptxfa::MmaReads& rd,
                    std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& runs) {
  using ptxfa::ok32;
  using ptxk::fma_ftz;
  using ptxk::mul_ftz;
  using ptxk::sub_ftz;
  constexpr uint32_t kMinus20 = 0xC1A00000u, kOff = 0x3F316F00u, kHalfMaxNeg = 0xFEFFFFFFu;   // SOFTMAX_FTZ_THRESHOLD, the max offset
  const int64_t n1 = a.n1, n2 = a.n2, head0 = zt * n2, NB = s.nb;
  const int ncols = s.ncols, np = s.np;
  const int64_t gqa = a.ne02 / a.ne12;
  if (gqa <= 0) throw Refuse{};
  const uint64_t qbase = a.Q + static_cast<uint64_t>(ok32(a.nb03 * seq)) + static_cast<uint64_t>(ok32(a.nb02 * head0));
  const int64_t sq1 = a.nb01 / 8, sq2 = a.nb02 / 8;
  const uint16_t sh = Engine::cvt_rn_f16(a.scale);
  uint32_t qrow[64];
  for (int jc = 0; jc < ncols; ++jc) {
    const int64_t j = jc / n2, c = jc % n2, row = ok32(jt * n1 + j);
    if (row < static_cast<int64_t>(static_cast<int32_t>(a.ne01z))) {
      const uint64_t qa = qbase + static_cast<uint64_t>(ok32(ok32(row * sq1) + ok32(c * sq2))) * 8;
      if ((qa & 7) || !mem.load_run(qa, qrow, 256, 8)) return miss(__LINE__);
      rd.q.add(qa, 256);
      for (int k = 0; k < 64; ++k) w.q[jc][k] = std::bit_cast<float>(half_to_f32(ptxfa::f16_mul(sh, Engine::cvt_rn_f16(qrow[k]))));
    } else {
      for (int k = 0; k < 64; ++k) w.q[jc][k] = 0.0f;
    }
    for (int p = 0; p < np; ++p) {
      w.kqmax[p][jc] = kHalfMaxNeg;
      for (int t = 0; t < 8; ++t) w.rs[p][jc][t] = 0;
      for (int d = 0; d < 64; ++d) w.vkq[p][jc][d] = 0;
    }
  }
  const int64_t kvh = head0 / gqa;
  const uint64_t kbase = a.K + static_cast<uint64_t>(a.nb13 * seq) + static_cast<uint64_t>(ok32(a.nb12 * kvh));
  const uint64_t vbase = a.V + static_cast<uint64_t>(a.nb23 * seq) + static_cast<uint64_t>(ok32(a.nb22 * kvh));
  const int64_t sk = a.nb11 / 4, sv = a.nb21 / 4, sm = a.nb31 / 2;
  const bool has_mask = a.mask != 0;
  const uint64_t mbase = has_mask ? a.mask + static_cast<uint64_t>(a.nb33 * (seq % a.ne33)) : 0;
  const int64_t kb0_last = std::max(kb0_start, kb0_stop - 1);
  for (int64_t kb0 = kb0_start; kb0 <= kb0_last; ++kb0) {
    const int64_t k0 = ok32(kb0 * NB);
    const int64_t sup = s.oob && kb0 == kb0_last ? a.ne11 - k0 : NB;
    const auto in = [&](int64_t i) { return !s.oob || i < sup; };
    for (int i = 0; i < NB; ++i) {
      if (!in(i)) {
        for (int k = 0; k < 64; ++k) w.kt[k][i] = 0.0f, w.v[i][k] = 0.0f;
        continue;
      }
      const uint64_t ka = kbase + static_cast<uint64_t>(k0 * sk + ok32(i * sk)) * 4, va = vbase + static_cast<uint64_t>(k0 * sv + ok32(i * sv)) * 4;
      uint16_t kr[64], vr[64];
      if ((ka & 3) || (va & 3) || !mem.load_run(ka, kr, 128, 4) || !mem.load_run(va, vr, 128, 4)) return miss(__LINE__);
      rd.k.add(ka, 128), rd.v.add(va, 128);
      for (int k = 0; k < 64; ++k) w.kt[k][i] = std::bit_cast<float>(half_to_f32(kr[k])), w.v[i][k] = std::bit_cast<float>(half_to_f32(vr[k]));
    }
    if (has_mask)
      for (int64_t j = 0; j < n1; ++j) {
        const uint32_t n = static_cast<uint32_t>(ok32(jt * n1 + j));
        const int64_t jv = n - ptxk::fastdiv(n, a.ne01_mp, a.ne01_l) * a.ne01z;
        const uint64_t ma = mbase + static_cast<uint64_t>(k0 + ok32(static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(jv))) * sm)) * 2;
        if ((ma & 1) || !mem.load_run(ma, w.mrow[j], static_cast<uint64_t>(NB) * 2, 2)) return miss(__LINE__);
        rd.mask.add(ma, static_cast<uint64_t>(NB) * 2);
        for (int i = 0; i < NB; ++i)
          if (!in(i)) w.mrow[j][i] = 0;
      }
    fa_kq(w, s);
    for (int jc = 0; jc < ncols; ++jc) {
      uint32_t* kq = reinterpret_cast<uint32_t*>(w.kq[jc]);
      if (has_mask)
        for (int i = 0; i < NB; ++i) kq[i] = add_ftz(kq[i], half_to_f32(w.mrow[jc / n2][i]));
      for (int i = 0; i < NB; ++i) w.ph[jc][i] = 0.0f;
      for (int p = 0; p < np; ++p) {
        // the max: every element the lanes of warp p take (the source's bound check: the tile's k0 + the element's row in its 16)
        uint32_t M = w.kqmax[p][jc];
        for (int b = 0; b < s.tpw; ++b)
          for (int e = 0; e < 16; ++e)
            if (!s.oob || b * np * 16 + e < sup) M = Engine::max_ftz(M, add_ftz(kq[s.row(p, b, e)], kOff));
        // P and the lanes' sums, each lane's rows in its order
        uint32_t add[8] = {};
        const int lanes = s.wide ? 4 : 8;
        for (int t = 0; t < lanes; ++t)
          for (int b = 0; b < s.tpw; ++b) {
            int es[4], ne = 0;
            if (s.wide) es[0] = 2 * t, es[1] = 2 * t + 1, es[2] = 8 + 2 * t, es[3] = 9 + 2 * t, ne = 4;
            else es[0] = t, es[1] = t + 8, ne = 2;
            for (int q = 0; q < ne; ++q) {
              const int i = s.row(p, b, es[q]);
              uint32_t pv = 0;
              if (in(i)) pv = ptxfa::ex2_of_diff(kq[i], M), add[t] = add_ftz(add[t], pv);
              w.ph[jc][i] = std::bit_cast<float>(half_to_f32(Engine::cvt_rn_f16(pv)));
            }
          }
        const uint32_t diff = sub_ftz(w.kqmax[p][jc], M);
        const uint32_t sc = ptxk::ltu_ftz(diff, kMinus20) ? 0u : Engine::ex2_ftz(mul_ftz(diff, ptxfa::kLog2e));
        for (int t = 0; t < lanes; ++t) w.rs[p][jc][t] = fma_ftz(sc, w.rs[p][jc][t], add[t]);
        w.kqmax[p][jc] = M;
        const uint16_t hs = Engine::cvt_rn_f16(sc);
        for (int d = 0; d < 64; ++d) w.vkq[p][jc][d] = ptxfa::f16_mul(w.vkq[p][jc][d], hs);
      }
    }
    fa_vkq(w, s);
  }
  // the stores
  const uint64_t dbase = a.dst + uint64_t{static_cast<uint32_t>(static_cast<uint32_t>(seq) * a.ne01z * static_cast<uint32_t>(a.ne02) +
                                                                static_cast<uint32_t>(head0)) * 32u} * 8;
  if (a.ne01z > INT32_MAX || uint64_t{static_cast<uint64_t>(seq)} * a.ne01z * static_cast<uint64_t>(a.ne02) + static_cast<uint64_t>(head0) >= (uint64_t{1} << 27))
    throw Refuse{};
  for (int jc = 0; jc < ncols; ++jc) {
    uint32_t rowsum[4], cmn = w.kqmax[0][jc];
    for (int p = 0; p < np; ++p) {
      const uint32_t* r = w.rs[p][jc];
      rowsum[p] = s.wide ? add_ftz(add_ftz(r[0], r[2]), add_ftz(r[1], r[3]))
                         : add_ftz(add_ftz(add_ftz(r[0], r[4]), add_ftz(r[2], r[6])), add_ftz(add_ftz(r[1], r[5]), add_ftz(r[3], r[7])));
      cmn = Engine::max_ftz(cmn, w.kqmax[p][jc]);
    }
    uint32_t cms[4], sp[4];
    for (int p = 0; p < np; ++p) cms[p] = ptxfa::ex2_of_diff(w.kqmax[p][jc], cmn), sp[p] = mul_ftz(rowsum[p], cms[p]);
    const uint32_t crs = np == 4 ? add_ftz(add_ftz(sp[0], sp[2]), add_ftz(sp[1], sp[3])) : add_ftz(sp[0], sp[1]);
    const uint32_t meta[2] = {cmn, crs};
    if (needs_fixup || is_fixup) {
      const uint64_t ma = a.meta + static_cast<uint64_t>(ok32(((is_fixup ? a.gx : 0) + bx) * ncols + jc)) * 8;
      runs.emplace_back(ma, std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(meta), reinterpret_cast<const uint8_t*>(meta) + 8));
    }
    const int64_t j = jc / n2, c = jc % n2, row = jt * n1 + j;
    if (!is_fixup && row >= static_cast<int64_t>(static_cast<int32_t>(a.ne01z))) continue;
    uint32_t val[64];
    for (int d = 0; d < 64; ++d) {
      uint32_t acc = 0;
      for (int p = 0; p < np; ++p) acc = fma_ftz(cms[p], half_to_f32(w.vkq[p][jc][d]), acc);
      val[d] = !needs_fixup && !is_fixup ? Engine::div_approx_ftz(acc, crs) : acc;
    }
    const uint64_t da = is_fixup ? a.meta + static_cast<uint64_t>(ok32(a.gx * 2 * ncols + bx * ncols * 32 + jc * 32)) * 8
                                 : dbase + static_cast<uint64_t>(ok32(ok32(row * a.ne02 + c) * 32)) * 8;
    runs.emplace_back(da, std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(val), reinterpret_cast<const uint8_t*>(val) + 256));
  }
  return true;
}

// The stream-k walk of one block (flash_attn_ext_f16's body), KV tiles of s.nb rows.
inline bool fa_block(MemoryManager& mem, const ptxfa::MmaArgs& a, const FaShape& s, int64_t bx, FaWork& w, ptxfa::MmaReads& rd,
                     std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& runs) {
  const int64_t r1 = a.iter_k * a.iter_j, r2 = r1 * (a.ne02 / a.n2);
  int64_t kbc = bx * a.total / a.gx;
  const int64_t kbc_stop = (bx + 1) * a.total / a.gx;
  int64_t kb0_start = kbc % a.iter_k, kb0_stop = std::min(a.iter_k, kb0_start + kbc_stop - kbc);
  const auto at = [&](int64_t& seq, int64_t& zt, int64_t& jt) {
    seq = kbc / r2;
    zt = (kbc - r2 * seq) / r1;
    jt = (kbc - r2 * seq - r1 * zt) / a.iter_k;
    if (a.kvmax) {
      const uint64_t ka = a.kvmax + static_cast<uint64_t>(ptxfa::ok32(seq * a.iter_j + jt)) * 4;
      int32_t v;
      if ((ka & 3) || !mem.load_run(ka, &v, 4, 4)) return false;
      rd.kvmax.add(ka, 4);
      kb0_stop = std::min<int64_t>(kb0_stop, v / s.nb);
    }
    return true;
  };
  while (kbc < kbc_stop && kb0_stop == a.iter_k) {
    int64_t seq, zt, jt;
    if (!at(seq, zt, jt)) return miss(__LINE__);
    if (!fa_tile(mem, a, s, bx, seq, zt, jt, kb0_start, kb0_stop, kb0_start != 0, false, w, rd, runs)) return false;
    kbc += a.iter_k;
    kbc -= kbc % a.iter_k;
    kb0_start = 0;
    kb0_stop = std::min(a.iter_k, kbc_stop - kbc);
  }
  if (kbc >= kbc_stop) return true;
  int64_t seq, zt, jt;
  if (!at(seq, zt, jt)) return miss(__LINE__);
  return fa_tile(mem, a, s, bx, seq, zt, jt, kb0_start, kb0_stop, false, true, w, rd, runs);
}

inline Took fa_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                      const FaInstance& in, unsigned nthreads, std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& runs, std::string& key) {
  using ptxfa::ok32;
  static constexpr uint32_t sizes[37] = {8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4, 12, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8, 4, 4, 8, 4, 4, 4, 4, 4, 8};
  if (!param_sizes_are(fn, args, sizes)) return Took::Shape;
  if (eff.block != std::array<uint32_t, 3>{32, 4, 1} || eff.cluster[0] > 1 || eff.grid[1] != 1 || eff.grid[2] != 1) return Took::Shape;
  static const bool cpu = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
  if (!cpu) return Took::Shape;
  const FaShape s(in);
  ptxfa::MmaArgs a;
  a.Q = u64_at(args, 0), a.K = u64_at(args, 1), a.V = u64_at(args, 2), a.mask = u64_at(args, 3), a.kvmax = u64_at(args, 5);
  a.dst = u64_at(args, 6), a.meta = u64_at(args, 7), a.scale = u32_at(args, 8);
  if (u64_at(args, 4)) return Took::Shape;   // sinks
  const auto s32 = [&](size_t i, size_t off = 0) { return static_cast<int64_t>(static_cast<int32_t>(u32_at(args, i, off))); };
  a.ne01_mp = u32_at(args, 15), a.ne01_l = u32_at(args, 15, 4), a.ne01z = u32_at(args, 15, 8);
  a.ne02 = s32(16), a.ne03 = s32(17), a.nb01 = s32(18), a.nb02 = s32(19), a.nb03 = s32(20), a.ne11 = s32(22), a.ne12 = s32(23);
  a.nb11 = s32(25), a.nb12 = s32(26), a.nb13 = static_cast<int64_t>(u64_at(args, 27)), a.nb21 = s32(28), a.nb22 = s32(29);
  a.nb23 = static_cast<int64_t>(u64_at(args, 30)), a.ne33 = s32(33), a.nb31 = s32(34), a.nb33 = static_cast<int64_t>(u64_at(args, 36));
  a.n1 = in.ncols1, a.n2 = in.ncols2, a.gx = eff.grid[0];
  if (in.ncols2 == 1 && !(std::bit_cast<float>(ptxk::flush32(u32_at(args, 9))) <= 0.0f)) return Took::Shape;   // alibi
  if (in.ncols2 > 1 && !a.mask) return Took::Shape;
  if (a.mask && a.ne33 <= 0) return Took::Shape;
  if (a.ne02 <= 0 || a.ne03 <= 0 || a.ne12 <= 0 || a.ne11 <= 0 || a.ne01z == 0 || a.ne01z > INT32_MAX || a.ne02 % a.n2 || a.gx < 1)
    return Took::Shape;
  if (a.nb01 < 0 || a.nb02 < 0 || a.nb03 < 0 || a.nb11 < 0 || a.nb12 < 0 || a.nb13 < 0 || a.nb21 < 0 || a.nb22 < 0 || a.nb23 < 0 || a.nb31 < 0 ||
      a.nb33 < 0)
    return Took::Shape;
  try {
    a.iter_k = ok32(a.ne11 + s.nb - 1) / s.nb;
    a.iter_j = (int64_t{a.ne01z} + a.n1 - 1) / a.n1;
    a.total = ok32(ok32(ok32(a.iter_k * a.iter_j) * (a.ne02 / a.n2)) * a.ne03);
  } catch (const Refuse&) {
    return Took::Shape;
  }
  if (!a.total) return Took::Shape;
  char k[200];
  std::snprintf(k, sizeof k, "mma<64,%d,%d> grid=%lld ne01=%u ne02=%lld ne03=%lld ne11=%lld mask=%d kvmax=%d", in.ncols1, in.ncols2,
                (long long)a.gx, a.ne01z, (long long)a.ne02, (long long)a.ne03, (long long)a.ne11, a.mask != 0, a.kvmax != 0);
  key = k;
  const uint64_t blocks = eff.grid[0];
  std::vector<std::vector<std::pair<uint64_t, std::vector<uint8_t>>>> outs(blocks);
  const unsigned threads = static_cast<unsigned>(std::min<uint64_t>(std::max(1u, nthreads), blocks));
  std::vector<ptxfa::MmaReads> reads(threads);
  std::atomic<uint64_t> next{0};
  std::atomic<int> failed{0};   // 1 shape, 2 memory
  const auto body = [&](unsigned wi) {
    auto w = std::make_unique<FaWork>();
    try {
      for (;;) {
        const uint64_t b = next.fetch_add(1, std::memory_order_relaxed);
        if (b >= blocks || failed.load(std::memory_order_relaxed)) return;
        if (!fa_block(mem, a, s, static_cast<int64_t>(b), *w, reads[wi], outs[b])) return void(failed.store(2));
      }
    } catch (const Refuse&) {
      failed.store(1);
    } catch (...) {
      miss(__LINE__);
      failed.store(2);
    }
  };
  if (threads <= 1) body(0);
  else run_parallel(threads, body);
  if (failed.load()) return failed.load() == 1 ? Took::Shape : Took::Memory;
  ptxfa::MmaReads all;
  for (const ptxfa::MmaReads& r : reads) all.join(r);
  std::vector<std::pair<uint64_t, uint64_t>> writes;
  for (const auto& o : outs)
    for (const auto& [addr, bytes] : o) {
      if (addr & 7) return Took::Memory;
      writes.emplace_back(addr, bytes.size());
    }
  if (!ptxk::disjoint(writes)) return Took::Shape;
  for (const Range* r : {&all.q, &all.k, &all.v, &all.mask, &all.kvmax})
    if (ptxk::overlaps_any(writes, *r)) return Took::Shape;
  for (auto& o : outs)
    for (auto& run : o) runs.push_back(std::move(run));
  return Took::Yes;
}

// ---- rope_norm<true, false, float, float | half> -------------------------------------------------------------------------------------
//
// rope.cu: the rotary embedding of Q and K, every layer of every step (the half form writes K straight into the F16 cache: ROPE + VIEW +
// SET_ROWS fused, set_rows_stride != 0). Thread (row = ntid.x ctaid.x + tid.x, i0 = 2 (ntid.y ctaid.y + tid.y) < ne0) rotates one pair.
// Written from the PTX, every integer operation in 32 bits as the kernel's (div.s32 by ne1: a zero divisor or INT_MIN / -1 is refused):
//   channel = row / ne1, r = row - channel ne1, ix = channel s2 + (r s1 + i0), idst = row ne0 + i0 (or (int) row_indices[channel]
//   set_rows_stride + (r ne0 + i0))
//   i0 >= n_dims: the pair copied (half: cvt.rn.f16 of each)
//   else theta = mul.ftz(div.approx.ftz(mul.ftz(ex2.approx.ftz(mul.ftz(div.approx.ftz(float(i0), 2), lg2.approx.ftz(theta_scale))),
//                float(pos[channel])), 1), freq_scale), mscale = attn_factor; with ext_factor != 0 the YaRN ramp (max, min, div.approx,
//                rcp.approx, lg2.approx, the kernel's fma and mul); c = mul.ftz(mscale, cos.approx.ftz(theta)), s = mul.ftz(mscale,
//                sin.approx.ftz(theta)); dst = (fma.ftz(c, x0, -mul.ftz(s, x1)), fma.rn.ftz(x0, s, mul.ftz(c, x1))) (half: cvt.rn.f16): the
//                PTX's sub.ftz(mul.ftz(c, x0), mul.ftz(s, x1)) with the first product contracted into the sub, as ptxas does it and the
//                engine's PTX frontend models it (src/ptx/contract.cpp; VGPU_PTX_CONTRACT=0: apart, and so here)
// The approximate operations are the interpreter's own functions (its model of the card's unit; VGPU_MUFU_EXACT=0 keeps the interpreter).
// c and s depend on (channel, i0) only: made once per channel and pair. Refused: block or grid z > 1, has_ff (another kernel), an address
// load_run / store_run does not serve, two pairs storing one byte, a store inside something the launch reads.
struct RopeInstance {
  bool half;
  uint64_t print;
};
constexpr char kRopeF[] = "_Z9rope_normILb1ELb0EffEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli";
constexpr char kRopeH[] = "_Z9rope_normILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiPKifff14rope_corr_dimsfPKfPKli";
// Canonical prints of the library's sm_86 PTX (tests/unit/ggml_rope.ptx.inc).
constexpr RopeInstance kRopeInstances[] = {{false, 0xbaf058188f34b068ull}, {true, 0x689d8226820a3347ull}};
inline const RopeInstance* rope_instance(const std::string& n) {
  return n == kRopeF ? &kRopeInstances[0] : n == kRopeH ? &kRopeInstances[1] : nullptr;
}

inline Took rope_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                        const RopeInstance& in, unsigned nthreads, std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& runs, std::string& key) {
  using ptxk::fma_ftz;
  using ptxk::mul_ftz;
  using ptxk::sub_ftz;
  using ptxk::wadd;
  using MathOp = ptx::MathOp;
  static constexpr uint32_t sizes[16] = {8, 8, 4, 4, 4, 4, 4, 8, 4, 4, 4, 8, 4, 8, 8, 4};
  if (!param_sizes_are(fn, args, sizes)) return Took::Shape;
  if (eff.block[2] != 1 || eff.grid[2] != 1 || eff.cluster[0] > 1 || g_directed_rounding.load(std::memory_order_relaxed) != 0) return Took::Shape;
  const uint64_t px = u64_at(args, 0), pdst = u64_at(args, 1), ppos = u64_at(args, 7), prow = u64_at(args, 14);
  const int32_t ne0 = static_cast<int32_t>(u32_at(args, 2)), ne1 = static_cast<int32_t>(u32_at(args, 3)), s1 = static_cast<int32_t>(u32_at(args, 4)),
                s2 = static_cast<int32_t>(u32_at(args, 5)), n_dims = static_cast<int32_t>(u32_at(args, 6)),
                srs = static_cast<int32_t>(u32_at(args, 15));
  const uint32_t freq_scale = u32_at(args, 8), ext_factor = u32_at(args, 9), attn_factor = u32_at(args, 10), corr0 = u32_at(args, 11, 0),
                 corr1 = u32_at(args, 11, 4), theta_scale = u32_at(args, 12);
  const uint64_t nrow = uint64_t{eff.grid[0]} * eff.block[0], npair = uint64_t{eff.grid[1]} * eff.block[1];
  if (nrow == 0 || npair == 0 || nrow > 0x7FFFFFFFu || 2 * npair > 0x7FFFFFFFu) return Took::Shape;
  const int64_t pairs = std::min<int64_t>(static_cast<int64_t>(npair), ne0 > 0 ? (int64_t{ne0} + 1) / 2 : 0);   // the i0 < ne0
  const uint32_t esz = in.half ? 2 : 4;
  const char* ce = std::getenv("VGPU_PTX_CONTRACT");
  const bool contract = !(ce && ce[0] == '0');
  char k[160];
  std::snprintf(k, sizeof k, "rope_norm<%s> grid=%ux%u block=%ux%u ne0=%d ne1=%d n_dims=%d set_rows=%d", in.half ? "half" : "float",
                eff.grid[0], eff.grid[1], eff.block[0], eff.block[1], ne0, ne1, n_dims, srs != 0);
  key = k;
  if (pairs <= 0) return Took::Yes;   // (every thread returns at once)
  const int64_t rot = std::clamp<int64_t>((int64_t{n_dims} + 1) / 2, 0, pairs);   // pairs with i0 < n_dims
  // per row: channel, x offset of i0 = 0 and dst offset of i0 = 0 (elements; the pair's i0 is added in 32 bits below)
  struct Row {
    int32_t ch, r, row;
  };
  std::vector<Row> rows(nrow);
  int32_t max_ch = -1;
  try {
    for (uint64_t i = 0; i < nrow; ++i) {
      const int32_t row = static_cast<int32_t>(i);
      const int32_t ch = ptxk::div_s32(row, ne1);
      rows[i] = {ch, wadd(row, -wmul(ch, ne1)), row};
      max_ch = std::max(max_ch, ch);
    }
  } catch (const Refuse&) {
    return Took::Shape;
  }
  // the channels' positions and row indices
  std::vector<int32_t> ridx;
  Range r_x, r_pos, r_ridx;
  if (ne1 <= 0) return Took::Shape;   // (a negative channel: an index before the arrays)
  const uint64_t nch = static_cast<uint64_t>(max_ch) + 1;
  std::vector<int32_t> pos;
  if (rot > 0) {
    pos.resize(nch);
    if ((ppos & 3) || !mem.load_run(ppos, pos.data(), nch * 4, 4)) return miss(__LINE__), Took::Memory;
    r_pos.add(ppos, nch * 4);
  }
  if (srs != 0) {
    std::vector<int64_t> ri(nch);
    if ((prow & 7) || !mem.load_run(prow, ri.data(), nch * 8, 8)) return miss(__LINE__), Took::Memory;
    r_ridx.add(prow, nch * 8);
    ridx.resize(nch);
    for (uint64_t c = 0; c < nch; ++c) ridx[c] = static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(ri[c])));
  }
  // c and s per channel and rotated pair
  std::vector<uint32_t> cs(rot > 0 ? nch * static_cast<uint64_t>(rot) * 2 : 0);
  const bool yarn = (ptxk::flush32(ext_factor) & 0x7FFFFFFFu) != 0;   // setp.eq.ftz.f32 ext_factor, 0 (a NaN is not equal)
  const uint32_t lg_ts = Engine::approx_ftz(MathOp::Lg2, theta_scale);
  for (uint64_t c = 0; c < nch && rot > 0; ++c) {
    const uint32_t p = std::bit_cast<uint32_t>(static_cast<float>(pos[c]));
    for (int64_t q = 0; q < rot; ++q) {
      const int32_t i0 = static_cast<int32_t>(2 * q);
      const uint32_t f18 = Engine::div_approx_ftz(std::bit_cast<uint32_t>(static_cast<float>(i0)), 0x40000000u);
      const uint32_t f21 = Engine::ex2_ftz(mul_ftz(f18, lg_ts));
      const uint32_t f1 = Engine::div_approx_ftz(mul_ftz(f21, p), 0x3F800000u);
      uint32_t theta = mul_ftz(f1, freq_scale), msc = attn_factor;
      if (yarn) {
        const uint32_t f24 = std::bit_cast<uint32_t>(static_cast<float>(i0 / 2));
        const uint32_t f25 = sub_ftz(f24, corr0), f26 = sub_ftz(corr1, corr0);
        const uint32_t f29 = Engine::div_approx_ftz(f25, Engine::max_ftz(0x3A83126Fu, f26));
        const uint32_t f33 = Engine::min_ftz(0x3F800000u, Engine::max_ftz(0u, f29));
        const uint32_t f35 = mul_ftz(sub_ftz(0x3F800000u, f33), ext_factor);
        const uint32_t f37 = mul_ftz(theta, sub_ftz(0x3F800000u, f35));
        theta = fma_ftz(f1, f35, f37);
        const uint32_t f40 = mul_ftz(Engine::approx_ftz(MathOp::Lg2, Engine::approx_ftz(MathOp::Rcp, freq_scale)), 0x3F317218u);
        msc = mul_ftz(fma_ftz(f40, 0x3DCCCCCDu, 0x3F800000u), msc);
      }
      uint32_t* o = &cs[(c * static_cast<uint64_t>(rot) + static_cast<uint64_t>(q)) * 2];
      o[0] = mul_ftz(msc, Engine::approx_ftz(MathOp::Cos, theta));
      o[1] = mul_ftz(msc, Engine::approx_ftz(MathOp::Sin, theta));
    }
  }
  // addresses: per row, x of pair q at ix(q) = ch s2 + (r s1 + 2q), dst at idst(q); both rising by 2 a pair unless a 32-bit sum wraps
  // between pairs (then refused: one span a row is what the stores below assume)
  const int64_t last = 2 * (pairs - 1);
  std::vector<std::pair<uint64_t, uint64_t>> outs;
  outs.reserve(nrow);
  std::vector<int64_t> xo(nrow);   // (elements)
  for (uint64_t i = 0; i < nrow; ++i) {
    const Row& w = rows[i];
    // (the PTX's sums of 32-bit terms, wrapping, then i0 added: equal to base + i0 when that does not pass INT32_MAX, else refused)
    const int32_t base_x = wadd(wmul(w.ch, s2), wmul(w.r, s1));
    const int32_t base_d = srs ? wadd(wmul(ridx[static_cast<uint64_t>(w.ch)], srs), wmul(w.r, ne0)) : wmul(w.row, ne0);
    if (int64_t{base_x} + last + 1 > INT32_MAX || int64_t{base_d} + last + 1 > INT32_MAX) return Took::Shape;
    xo[i] = base_x;
    r_x.add(px + static_cast<uint64_t>(int64_t{base_x} * 4), static_cast<uint64_t>(last + 2) * 4);
    outs.emplace_back(pdst + static_cast<uint64_t>(int64_t{base_d} * esz), static_cast<uint64_t>(last + 2) * esz);
    if (outs.back().first & 3) return Took::Memory;   // (the stores go as 4-byte runs)
  }
  if (!ptxk::disjoint(outs)) return Took::Shape;
  for (const Range* r : {&r_x, &r_pos, &r_ridx})
    if (ptxk::overlaps_any(outs, *r)) return Took::Shape;
  std::vector<std::vector<uint8_t>> res(nrow);
  std::atomic<uint64_t> next{0};
  std::atomic<bool> failed{false};
  const uint64_t work = nrow * static_cast<uint64_t>(pairs);
  const unsigned threads = static_cast<unsigned>(std::min<uint64_t>({nthreads ? nthreads : 1u, nrow, work / 16384 + 1}));
  const auto body = [&](unsigned) {
    try {
      std::vector<uint32_t> xb(static_cast<size_t>(last + 2));
      for (;;) {
        const uint64_t i = next.fetch_add(1, std::memory_order_relaxed);
        if (i >= nrow || failed.load(std::memory_order_relaxed)) return;
        const uint64_t xa = px + static_cast<uint64_t>(xo[i] * 4);
        if ((xa & 3) || !mem.load_run(xa, xb.data(), xb.size() * 4, 4)) return void(miss(__LINE__)), failed.store(true);
        std::vector<uint8_t>& out = res[i];
        out.resize(xb.size() * esz);
        const uint32_t* t = rot > 0 ? &cs[static_cast<uint64_t>(rows[i].ch) * static_cast<uint64_t>(rot) * 2] : nullptr;
        for (int64_t q = 0; q < pairs; ++q) {
          const uint32_t a0 = xb[static_cast<size_t>(2 * q)], a1 = xb[static_cast<size_t>(2 * q + 1)];
          uint32_t d0 = a0, d1 = a1;
          if (q < rot) {
            const uint32_t c = t[2 * q], s = t[2 * q + 1];
            // (the PTX's mul c x0 and the sub that takes it are contracted into one fma, as ptxas does and so the PTX frontend:
            // src/ptx/contract.cpp, the first operand's product; VGPU_PTX_CONTRACT=0 leaves them apart)
            d0 = contract ? fma_ftz(c, a0, mul_ftz(s, a1) ^ 0x80000000u) : sub_ftz(mul_ftz(c, a0), mul_ftz(s, a1));
            d1 = fma_ftz(a0, s, mul_ftz(c, a1));
          }
          if (in.half) {
            const uint16_t h[2] = {Engine::cvt_rn_f16(d0), Engine::cvt_rn_f16(d1)};
            std::memcpy(out.data() + 4 * q, h, 4);
          } else {
            const uint32_t f[2] = {d0, d1};
            std::memcpy(out.data() + 8 * q, f, 8);
          }
        }
      }
    } catch (...) {
      failed.store(true);
    }
  };
  if (threads <= 1) body(0);
  else run_parallel(threads, body);
  if (failed.load()) return Took::Memory;
  for (uint64_t i = 0; i < nrow; ++i) runs.emplace_back(outs[i].first, std::move(res[i]));
  return Took::Yes;
}

// ---- mul_mat_vec_f<half, float, 1, B, true>: ggml-cuda's fused product (patch 0076) -----------------------------------------------------
#include "vgpu/exec/ptx_host_kernels_r28_fusion.inc"

// ---- the question --------------------------------------------------------------------------------------------------------------------

inline bool try_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                       const DeviceProfile& profile, const LaunchEnv& env, bool plain, unsigned nthreads, LaunchStats& stats) {
  const std::string& n = fn.name;
  // (every other kernel leaves after a look at a few characters)
  if (n.size() < 60 || n[0] != '_' || n[1] != 'Z' || (n[2] != '1' && n[2] != '9')) return false;
  const MmvhInstance* mv = n[3] == '3' && n[4] == 'm' && n[16] == 'f' ? mmvh_instance(n) : nullptr;
  const FaInstance* fa = n[3] == '8' && n[19] == 'f' ? fa_instance(n) : nullptr;
  const RopeInstance* ro = n[2] == '9' ? rope_instance(n) : nullptr;
  const MmvhfInstance* mf = !mv && n[3] == '3' && n[4] == 'm' && n[16] == 'f' ? mmvhf_instance(n) : nullptr;   // (patch 0076: the fused form)
  if (!mv && !fa && !ro && !mf) return false;
  const int which = mv ? kMmvh : fa ? kFa : ro ? kRope : kMmvhf;
  const uint64_t known = mv ? mv->print : fa ? fa->print : ro ? ro->print : mf->print;
  pending().armed = false;
  if (!vgpu::simd::turbo::cpu_turbo_enabled() || !enabled()) return false;
  const int m = ptxk::mode();
  if (m == 0) return false;
  Tally& t = tally();
  const uint64_t print = print_of(fn);
  const bool proved = ptxk::same_kernel(known, print);
  if (!proved && !ptxk::try_other_builds()) {
    ptxk::note_other_build(n, print);
    t.other_build[which].fetch_add(1, std::memory_order_relaxed);
    if (const char* v = std::getenv("VGPU_TURBO_OLL_TRACE"); v && *v && *v != '0') {
      static std::atomic<int> said{0};
      if (said.fetch_add(1) < 8)
        std::fprintf(stderr, "[vgpu][turbo] oll: %s has canonical print 0x%016llx, not the known build's\n", n.c_str(), (unsigned long long)print);
    }
    return false;
  }
  if (off_print(print)) {
    t.off[which].fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  if (!plain || (m == 1 && ptxkp::diagnostic_on(env, mem)) || (profile.warp_size && profile.warp_size != 32) || (fa && !vgpu::exec::tc86::turbo_cpu()) ||
      (!mv && !vgpu::mufu::enabled())) {   // (the mma's sum must be turbo's; the approximate operations the engine's model of the unit)
    t.diagnostics[which].fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  std::vector<std::pair<uint64_t, std::vector<uint8_t>>> runs;
  std::string key;
  Took took = Took::Shape;
  try {
    took = mv   ? mmvh_launch(fn, eff, args, mem, *mv, nthreads, runs, key)
           : fa ? fa_launch(fn, eff, args, mem, *fa, nthreads, runs, key)
           : ro ? rope_launch(fn, eff, args, mem, *ro, nthreads, runs, key)
                : mmvhf_launch(fn, eff, args, mem, *mf, nthreads, runs, key);
  } catch (const Refuse&) {
    took = Took::Shape;
  } catch (...) {
    took = Took::Memory;
  }
  if (took != Took::Yes) {
    (took == Took::Shape ? t.shape[which] : t.memory[which]).fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  if (const char* v = std::getenv("VGPU_TURBO_OLL_TEST_FLIP"); v && v[0] == '1' && !runs.empty() && !runs[0].second.empty())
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
    if (!mem.store_run(addr, bytes.data(), bytes.size(), 4)) {   // (checked above: the first store fails or none)
      t.memory[which].fetch_add(1, std::memory_order_relaxed);
      return false;
    }
  stats = LaunchStats{};
  stats.blocks = uint64_t{eff.grid[0]} * eff.grid[1] * eff.grid[2];
  stats.warps = stats.blocks * ((uint64_t{eff.block[0]} * eff.block[1] * eff.block[2] + 31) / 32);
  t.taken[which].fetch_add(1, std::memory_order_relaxed);
  return true;
}

}  // namespace ptxol
