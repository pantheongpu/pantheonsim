// Turbo (patch 0228, docs/cpuollama-r38.md): the small kernels around the K-quant products, those that carried time once the products were host
// code. Included by ptx_host_kernels_oll40.inc inside namespace ptxo40, whose switches, checks and rules they follow. Ollama v0.40.21,
// cuda_v13, sm_86 PTX, by name and canonical print:
//
//   quantize_q8_1<float>                     the vector of mul_mat_vec_q: blocks of 32 as {f16 d, f16 d sum(q), 32 x s8}
//   quantize_mmq_q8_1<float, layout 0 | 1>   the columns of mul_mat_q: 128 values as four scales (0: f32 d; 1: f16 d, f16 d sum(q)), 128 x s8
//   rms_norm_f32<float, 1024, fused mul>     1024 threads of four elements, the RMS norm and the weight's product
//   gated_delta_net_cuda<128, ...>           Qwen3.5's recurrent attention: a 128 x 128 state a head, one step a token
//
// SAME BITS. Every .ftz operation is one IEEE operation on flushed operands with its result flushed, so the wide paths do the operation and
// then zero what is below the smallest normal number (vfl); a NaN stays a NaN and is made the canonical one where it is stored. The approximate
// operations are the engine's model of the unit, once per block, row or token.
//   the quantisers   amax = max |x| (.ftz, a NaN losing); q8_1: d = div.approx(amax, 127), t = div.approx(x, d) = x * rcp(d); mmq: id = div.approx(127,
//                    amax), t = x * id, d = rcp.approx(id); q = trunc(add.rz(t, copysign(0.5, t))) = t to the nearest integer, halves away from zero (the
//                    sum rounded toward zero has the exact sum's integer part). A block with a NaN, or with amax outside 2^-100 .. 2^120, takes the
//                    scalar form, operation by operation.
//   rms_norm         per thread x1 x1, + x0 x0, + x2 x2, + x3 x3 fused, + 0; the warp's butterfly 16, 8, 4, 2, 1; the same over the 32 warps;
//                    rsqrt.approx(div.approx(sum, ne0) + eps); x * that * w
//   gated_delta_net  per row (four a warp, eight lanes a row, lane l has elements l, l + 8, ...): dk = the lanes' fma chains of s k, then the butterfly
//                    4, 2, 1; a = ex2.approx(g log2 e); u = beta (v - a dk) (the difference contracted to one fma, src/ptx/contract.cpp);
//                    s = fma(a, s, u k); o = the same chains of s q times the output scale

enum MiscKind : int { kQuantQ81, kQuantMmq0, kQuantMmq1, kRmsNorm, kDeltaNet, kRmsNorm32, kRmsScale32 };
struct MiscInstance {
  MiscKind kind;
  const char* name;
  uint64_t print;
};
// Canonical prints of the library's sm_86 PTX (tests/unit/ggml_misc40.ptx.inc).
constexpr MiscInstance kMiscInstances[] = {
    {kQuantQ81, "_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3",
     0x665c24fbffb510cdull},
    {kQuantMmq0, "_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii",
     0xf6125f597b59d53dull},
    {kQuantMmq1, "_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii",
     0x77a8bfa88c8c1ffdull},
    {kRmsNorm, "_Z12rms_norm_f32IfLi1024ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f",
     0xf3c339e636eb38f4ull},
    {kDeltaNet, "_Z20gated_delta_net_cudaILi128ELb0ELb0ELb0ELi4EEvPKfS1_S1_S1_S1_S1_PfS2_llllllllllll5uint3S3_fli15gdn_replay_args",
     0x0a75cf246a02f1c7ull},
    // (patch 0248, tests/unit/ggml_elem40.ptx.inc) one warp of 32 threads, rows of up to 128 values: times a weight, and times a constant
    {kRmsNorm32, "_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f",
     0xe776bdbc3ee22c7cull},
    {kRmsScale32, "_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f",
     0x39707b8bc96108eeull},
};
inline const MiscInstance* misc_instance(const std::string& n) {
  for (const MiscInstance& f : kMiscInstances)
    if (n == f.name) return &f;
  return nullptr;
}

#if defined(__x86_64__) && defined(__GNUC__)
VGPU_O40_AVX2 inline __m256 vfl(__m256 v) {   // flush32 of eight
  const __m256 tiny = _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), v), _mm256_set1_ps(0x1p-126f), _CMP_LT_OQ);
  return _mm256_andnot_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), tiny), v);
}
VGPU_O40_AVX2 inline __m256 vcanon(__m256 v) {
  return _mm256_blendv_ps(v, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF)), _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
}
VGPU_O40_AVX2 inline __m256 vfma(__m256 a, __m256 b, __m256 c) { return vfl(_mm256_fmadd_ps(a, b, c)); }
#endif

// ---- the quantisers ------------------------------------------------------------------------------------------------------------------------

// 32 values to 32 bytes; *d (f32 bits) and *sum.
inline void quant32_scalar(bool mmq, const uint32_t* x, uint8_t* q, uint32_t* d, int32_t* sum) {
  constexpr uint32_t k127 = 0x42FE0000u;
  uint32_t amax = Engine::abs_ftz(x[0]);
  for (int i = 1; i < 32; ++i) amax = Engine::max_ftz(amax, Engine::abs_ftz(x[i]));
  amax = Engine::max_ftz(amax, amax);
  const uint32_t id = mmq ? Engine::div_approx_ftz(k127, amax) : 0;
  *d = mmq ? Engine::rcp_ftz(id) : Engine::div_approx_ftz(amax, k127);
  const bool zero = !mmq && ptxk::flush32(amax) << 1 == 0;
  *sum = 0;
  for (int i = 0; i < 32; ++i) {
    uint32_t t = 0;
    if (!zero) {
      t = mmq ? mul_ftz(x[i], id) : Engine::div_approx_ftz(x[i], *d);
      // add.rz.ftz of two floats: their sum in double is exact, or (a tiny t) has the exact sum's float toward zero anyway
      const double a = std::bit_cast<float>(ptxk::flush32(t)), b = std::bit_cast<float>((t & 0x80000000u) | 0x3F000000u), s = a + b;
      float r = static_cast<float>(s);
      if (std::isfinite(s) && std::fabs(static_cast<double>(r)) > std::fabs(s)) r = std::nextafterf(r, 0.0f);
      if (std::fabs(a) < 0x1p-26 && a != 0) r = std::bit_cast<float>((t & 0x80000000u) | 0x3F000000u);
      t = Engine::cvt_rzi_f32(ptxk::flush32(ptxk::canon_nan32(std::bit_cast<uint32_t>(r))));
    }
    q[i] = static_cast<uint8_t>(Engine::cvt_rzi_ftz_s32(t));
    *sum += static_cast<int8_t>(q[i]);
  }
}
#if defined(__x86_64__) && defined(__GNUC__)
VGPU_O40_AVX2 inline void quant32_avx2(bool mmq, const uint32_t* xw, uint8_t* q, uint32_t* d, int32_t* sum) {
  const float* const x = reinterpret_cast<const float*>(xw);
  const __m256 sign = _mm256_set1_ps(-0.0f);
  const __m256 a = _mm256_loadu_ps(x), b = _mm256_loadu_ps(x + 8), c = _mm256_loadu_ps(x + 16), e = _mm256_loadu_ps(x + 24);
  const __m256 nan = _mm256_or_ps(_mm256_cmp_ps(a, b, _CMP_UNORD_Q), _mm256_cmp_ps(c, e, _CMP_UNORD_Q));
  const __m256 m = _mm256_max_ps(_mm256_max_ps(_mm256_andnot_ps(sign, a), _mm256_andnot_ps(sign, b)),
                                 _mm256_max_ps(_mm256_andnot_ps(sign, c), _mm256_andnot_ps(sign, e)));
  __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
  h = _mm_max_ps(h, _mm_movehl_ps(h, h));
  h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 1));
  const float amax = _mm_cvtss_f32(h);
  if (_mm256_movemask_ps(nan) || !(amax >= 0x1p-100f && amax <= 0x1p120f)) return quant32_scalar(mmq, xw, q, d, sum);
  const uint32_t am = std::bit_cast<uint32_t>(amax), id = mmq ? Engine::div_approx_ftz(0x42FE0000u, am) : 0;
  *d = mmq ? Engine::rcp_ftz(id) : Engine::div_approx_ftz(am, 0x42FE0000u);
  const __m256 f = _mm256_set1_ps(std::bit_cast<float>(mmq ? id : Engine::rcp_ftz(*d))), half = _mm256_set1_ps(0.5f);
  __m256i r[4];
  const __m256 v[4] = {a, b, c, e};
  for (int i = 0; i < 4; ++i) {
    const __m256 t = _mm256_mul_ps(v[i], f), z = _mm256_round_ps(t, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    const __m256 fr = _mm256_sub_ps(t, z);   // (exact)
    const __m256 up = _mm256_cmp_ps(_mm256_andnot_ps(sign, fr), half, _CMP_GE_OQ);
    r[i] = _mm256_cvttps_epi32(_mm256_add_ps(z, _mm256_and_ps(up, _mm256_or_ps(_mm256_and_ps(sign, t), _mm256_set1_ps(1.0f)))));
  }
  const __m256i s = _mm256_add_epi32(_mm256_add_epi32(r[0], r[1]), _mm256_add_epi32(r[2], r[3]));
  __m128i w = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
  w = _mm_add_epi32(w, _mm_shuffle_epi32(w, 0x4E));
  *sum = _mm_cvtsi128_si32(_mm_add_epi32(w, _mm_shuffle_epi32(w, 0xB1)));   // (every |q| <= 127: rcp and the products are within an ulp or two)
  const __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(r[0], r[1]), _mm256_packs_epi32(r[2], r[3]));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(q), _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
}
#endif
inline void quant32(int level, bool mmq, const uint32_t* x, uint8_t* q, uint32_t* d, int32_t* sum) {
#if defined(__x86_64__) && defined(__GNUC__)
  if (level >= 2) return quant32_avx2(mmq, x, q, d, sum);
#endif
  quant32_scalar(mmq, x, q, d, sum);
}
inline uint32_t f16_pair(uint32_t d, int32_t sum) {
  const uint32_t m = mul_ftz(d, std::bit_cast<uint32_t>(static_cast<float>(sum)));
  return Engine::cvt_rn_f16(d) | static_cast<uint32_t>(Engine::cvt_rn_f16(m)) << 16;
}

// Rows of work over the host threads; false: one failed.
template <typename One>
inline bool each_item(uint64_t items, uint64_t work, unsigned nthreads, One&& one) {
  std::atomic<uint64_t> next{0};
  std::atomic<bool> failed{false};
  const unsigned threads = static_cast<unsigned>(std::min<uint64_t>({nthreads ? nthreads : 1u, items, work / 32768 + 1}));
  const auto body = [&](unsigned) {
    try {
      for (;;) {
        const uint64_t i = next.fetch_add(1, std::memory_order_relaxed);
        if (i >= items || failed.load(std::memory_order_relaxed)) return;
        if (!one(i)) return failed.store(true);
      }
    } catch (...) {
      failed.store(true);
    }
  };
  if (threads <= 1) body(0);
  else run_parallel(threads, body);
  return !failed.load();
}
inline bool any_overlap(const Runs& runs, std::initializer_list<const Range*> reads) {
  std::vector<std::pair<uint64_t, uint64_t>> outs;
  outs.reserve(runs.size());
  for (const auto& [a, b] : runs) outs.emplace_back(a, b.size());
  if (!ptxk::disjoint(outs)) return true;
  for (const Range* r : reads)
    if (ptxk::overlaps_any(outs, *r)) return true;
  return false;
}
constexpr int64_t kLim = int64_t{1} << 38;
inline bool small64(std::initializer_list<int64_t> v) {   // 0 <= v < 2^38
  for (int64_t x : v)
    if (x < 0 || x >= kLim) return false;
  return true;
}
inline int64_t i64_at(const std::vector<std::vector<uint8_t>>& args, size_t i) { return static_cast<int64_t>(u64_at(args, i)); }

inline Took quant_q81_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                             unsigned nthreads, Runs& runs, std::string& key) {
  static constexpr uint32_t sizes[9] = {8, 8, 8, 8, 8, 8, 8, 4, 12};
  if (!param_sizes_are(fn, args, sizes)) return VGPU_O40_SHAPE();
  const uint32_t bx = eff.block[0], gx = eff.grid[0], gy = eff.grid[1], gz = eff.grid[2];
  if (bx == 0 || bx % 32 || bx > 1024 || eff.block[1] != 1 || eff.block[2] != 1) return VGPU_O40_SHAPE();
  const uint64_t px = u64_at(args, 0), py = u64_at(args, 1);
  const int64_t ne00 = i64_at(args, 2), s1 = i64_at(args, 3), s2 = i64_at(args, 4), s3 = i64_at(args, 5), ne0 = i64_at(args, 6);
  const uint32_t ne1 = u32_at(args, 7), mp = u32_at(args, 8, 0), l = u32_at(args, 8, 4), d2 = u32_at(args, 8, 8);
  if (!small64({ne00, s1, s2, s3, ne0}) || ne0 == 0 || ne0 % 32) return VGPU_O40_SHAPE();
  if ((px & 3) || (py & 3)) return VGPU_O40_MEMORY();
  const int64_t cover = std::min<int64_t>(ne0, int64_t{gx} * bx), nread = std::min(ne00, cover);
  const uint64_t rows = uint64_t{gy} * gz;
  if (cover == 0 || rows == 0 || rows > (1u << 22)) return VGPU_O40_SHAPE();
  std::vector<uint64_t> xa(rows);
  Range r_x;
  runs.resize(rows);
  for (uint64_t r = 0; r < rows; ++r) {
    const uint32_t z = static_cast<uint32_t>(r / gy), y = static_cast<uint32_t>(r % gy), i3 = ptxk::fastdiv(z, mp, l);
    const int64_t i2 = int64_t{z} - int64_t{i3} * d2;
    if (i2 < 0 || uint64_t{ne1} * z > (1u << 24) || gy > (1u << 24)) return VGPU_O40_SHAPE();
    const unsigned __int128 at = static_cast<unsigned __int128>(i3) * s3 + static_cast<unsigned __int128>(i2) * s2 + static_cast<unsigned __int128>(y) * s1;
    if (at >> 60) return VGPU_O40_SHAPE();
    xa[r] = px + static_cast<uint64_t>(at) * 4;
    if (nread) r_x.add(xa[r], static_cast<uint64_t>(nread) * 4);
    runs[r].first = py + (uint64_t{ne1} * z + y) * static_cast<uint64_t>(ne0 / 32) * ptxk::kQ81;
    runs[r].second.resize(static_cast<size_t>(cover / 32) * ptxk::kQ81);
  }
  if (any_overlap(runs, {&r_x})) return VGPU_O40_SHAPE();
  key = "quantize_q8_1 grid=" + std::to_string(gx) + "x" + std::to_string(gy) + "x" + std::to_string(gz) + " ne0=" + std::to_string(ne0);
  const int level = isa();
  if (!each_item(rows, rows * static_cast<uint64_t>(cover), nthreads, [&](uint64_t r) {
        std::vector<uint32_t> x(static_cast<size_t>(cover) + 8);
        if (nread && !ptxkp::load_split(mem, xa[r], x.data(), static_cast<uint64_t>(nread) * 4, 4)) return false;
        for (int64_t b = 0; b < cover / 32; ++b) {
          uint8_t* const o = runs[r].second.data() + b * ptxk::kQ81;
          uint32_t d;
          int32_t sum;
          quant32(level, false, x.data() + 32 * b, o + 4, &d, &sum);
          const uint32_t w = f16_pair(d, sum);
          std::memcpy(o, &w, 4);
        }
        return true;
      }))
    return VGPU_O40_MEMORY();
  return Took::Yes;
}

inline Took quant_mmq_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                             bool pairs, unsigned nthreads, Runs& runs, std::string& key) {
  static constexpr uint32_t sizes[11] = {8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4};
  if (!param_sizes_are(fn, args, sizes)) return VGPU_O40_SHAPE();
  const uint32_t bx = eff.block[0], gx = eff.grid[0], gy = eff.grid[1], gz = eff.grid[2];
  if (bx == 0 || bx % 32 || bx > 1024 || eff.block[1] != 1 || eff.block[2] != 1) return VGPU_O40_SHAPE();
  const uint64_t px = u64_at(args, 0), pids = u64_at(args, 1), py = u64_at(args, 2);
  const int64_t ne00 = i64_at(args, 3), s1 = i64_at(args, 4), s2 = i64_at(args, 5), s3 = i64_at(args, 6), ne0 = i64_at(args, 7);
  const uint32_t ne1 = u32_at(args, 8), ne2 = u32_at(args, 9);
  if (!small64({ne00, s1, s2, s3, ne0}) || ne0 == 0 || ne2 == 0 || ne1 > 0x7FFFFFFFu || ((ne00 | s1 | s2 | s3) & 3)) return VGPU_O40_SHAPE();
  if ((px & 15) || (py & 3) || (pids & 3)) return VGPU_O40_MEMORY();
  const int64_t cover = std::min<int64_t>(ne0, int64_t{gy} * bx * 4), nread = std::min(ne00, cover);
  if (cover == 0 || cover % 128) return VGPU_O40_SHAPE();
  const uint64_t cols = uint64_t{gx} * gz, chunks = static_cast<uint64_t>(cover) / 128, plane = uint64_t{gx} * gy * bx / 32;
  if (cols == 0 || cols * chunks > (1u << 24) || gx > ne1) return VGPU_O40_SHAPE();
  std::vector<uint32_t> ids(pids ? gx : 0);
  Range r_x, r_ids;
  if (pids) {
    if (!ptxkp::load_split(mem, pids, ids.data(), uint64_t{gx} * 4, 4)) return VGPU_O40_MEMORY();
    r_ids.add(pids, uint64_t{gx} * 4);
  }
  std::vector<uint64_t> xa(cols);
  for (uint64_t c = 0; c < cols; ++c) {
    const uint32_t z = static_cast<uint32_t>(c / gx), x = static_cast<uint32_t>(c % gx);
    const unsigned __int128 at = static_cast<unsigned __int128>(z / ne2) * s3 + static_cast<unsigned __int128>(z % ne2) * s2 +
                                 static_cast<unsigned __int128>(pids ? ids[x] : x) * s1;
    if (at >> 60) return VGPU_O40_SHAPE();
    xa[c] = px + static_cast<uint64_t>(at) * 4;
    if (nread) r_x.add(xa[c], static_cast<uint64_t>(nread) * 4);
  }
  runs.resize(chunks * gz);   // one run a chunk of a channel: its columns side by side
  for (uint64_t z = 0; z < gz; ++z)
    for (uint64_t k = 0; k < chunks; ++k) {
      runs[z * chunks + k].first = py + (z * plane + k * ne1) * 144;
      runs[z * chunks + k].second.resize(uint64_t{gx} * 144);
    }
  if (any_overlap(runs, {&r_x, &r_ids})) return VGPU_O40_SHAPE();
  key = std::string("quantize_mmq ") + (pairs ? "1" : "0") + " ne0=" + std::to_string(ne0) + " ids=" + (pids ? "1" : "0");
  const int level = isa();
  if (!each_item(cols, cols * static_cast<uint64_t>(cover), nthreads, [&](uint64_t c) {
        std::vector<uint32_t> x(static_cast<size_t>(cover) + 8);
        if (nread && !ptxkp::load_split(mem, xa[c], x.data(), static_cast<uint64_t>(nread) * 4, 4)) return false;
        for (uint64_t k = 0; k < chunks; ++k) {
          uint8_t* const o = runs[c / gx * chunks + k].second.data() + c % gx * 144;
          for (uint32_t s = 0; s < 4; ++s) {
            uint32_t d;
            int32_t sum;
            quant32(level, true, x.data() + 128 * k + 32 * s, o + 16 + 32 * s, &d, &sum);
            if (pairs) d = f16_pair(d, sum);
            std::memcpy(o + 4 * s, &d, 4);
          }
        }
        return true;
      }))
    return VGPU_O40_MEMORY();
  return Took::Yes;
}

// ---- rms_norm_f32<float, 1024, 1, fused multiply> ----------------------------------------------------------------------------------------

inline uint32_t bfly_add(uint32_t* v, int n) {   // the butterfly n/2, ..., 1 as one lane sees it (add.ftz gives the same bits either way round)
  for (int k = n / 2; k >= 1; k >>= 1)
    for (int i = 0; i < k; ++i) v[i] = add_ftz(v[i], v[i + k]);
  return v[0];
}
inline void rms_row_scalar(const uint32_t* x, const uint32_t* w, uint32_t n, uint32_t eps, uint32_t* out) {
  uint32_t s[1024] = {}, warp[32];
  for (uint32_t t = 0; t < n / 4; ++t) {
    const uint32_t* const e = x + 4 * t;
    s[t] = add_ftz(fma_ftz(e[3], e[3], fma_ftz(e[2], e[2], fma_ftz(e[0], e[0], mul_ftz(e[1], e[1])))), 0);
  }
  for (int k = 0; k < 32; ++k) warp[k] = bfly_add(s + 32 * k, 32);
  const uint32_t f = Engine::rsqrt_ftz(add_ftz(Engine::div_approx_ftz(bfly_add(warp, 32), std::bit_cast<uint32_t>(static_cast<float>(n))), eps));
  for (uint32_t i = 0; i < n; ++i) out[i] = mul_ftz(mul_ftz(x[i], f), w[i]);
}
#if defined(__x86_64__) && defined(__GNUC__)
VGPU_O40_AVX2 inline void rms_row_avx2(const uint32_t* xw, const uint32_t* ww, uint32_t n, uint32_t eps, uint32_t* out) {
  const float *const x = reinterpret_cast<const float*>(xw), *const w = reinterpret_cast<const float*>(ww);
  uint32_t warp[32] = {};
  for (uint32_t k = 0; k * 128 < n; ++k) {
    __m256 s[4];
    for (uint32_t j = 0; j < 4; ++j) {
      s[j] = _mm256_setzero_ps();
      if (k * 128 + j * 32 >= n) continue;
      // threads t .. t + 7 of the warp: their elements 0, 1, 2, 3 as columns (n is a multiple of 32; the order of the lanes changes nothing below
      // as long as the butterfly pairs the same ones, so they are put back in order)
      const float* const e = x + k * 128 + j * 32;
      const __m256 a = vfl(_mm256_loadu_ps(e)), b = vfl(_mm256_loadu_ps(e + 8)), c = vfl(_mm256_loadu_ps(e + 16)), d = vfl(_mm256_loadu_ps(e + 24));
      const __m256 ac0 = _mm256_permute2f128_ps(a, c, 0x20), ac1 = _mm256_permute2f128_ps(a, c, 0x31);
      const __m256 bd0 = _mm256_permute2f128_ps(b, d, 0x20), bd1 = _mm256_permute2f128_ps(b, d, 0x31);
      // rows of four: ac0 = {t0, t4}, ac1 = {t1, t5}, bd0 = {t2, t6}, bd1 = {t3, t7}
      const __m256 p = _mm256_unpacklo_ps(ac0, ac1), q = _mm256_unpackhi_ps(ac0, ac1), r = _mm256_unpacklo_ps(bd0, bd1), u = _mm256_unpackhi_ps(bd0, bd1);
      const __m256 e0 = _mm256_shuffle_ps(p, r, 0x44), e1 = _mm256_shuffle_ps(p, r, 0xEE), e2 = _mm256_shuffle_ps(q, u, 0x44), e3 = _mm256_shuffle_ps(q, u, 0xEE);
      s[j] = vfma(e3, e3, vfma(e2, e2, vfma(e0, e0, vfl(_mm256_mul_ps(e1, e1)))));
    }
    const __m256 h = vfl(_mm256_add_ps(vfl(_mm256_add_ps(s[0], s[2])), vfl(_mm256_add_ps(s[1], s[3]))));   // 16, then 8
    alignas(32) uint32_t v[8];
    _mm256_store_ps(reinterpret_cast<float*>(v), vcanon(h));
    warp[k] = bfly_add(v, 8);
  }
  const uint32_t f = Engine::rsqrt_ftz(add_ftz(Engine::div_approx_ftz(bfly_add(warp, 32), std::bit_cast<uint32_t>(static_cast<float>(n))), eps));
  const __m256 fv = _mm256_set1_ps(std::bit_cast<float>(f));
  for (uint32_t i = 0; i < n; i += 8)
    _mm256_storeu_ps(reinterpret_cast<float*>(out + i),
                     vcanon(vfl(_mm256_mul_ps(vfl(_mm256_mul_ps(vfl(_mm256_loadu_ps(x + i)), fv)), vfl(_mm256_loadu_ps(w + i))))));
}
#endif

inline Took rms_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                       uint32_t width, bool weight, unsigned nthreads, Runs& runs, std::string& key) {
  static constexpr uint32_t sizes[26] = {8, 8, 4, 4, 4, 8, 8, 8, 4, 8, 8, 8, 8, 12, 12, 12, 12, 8, 8, 8, 8, 12, 12, 12, 12, 4};
  if (!param_sizes_are(fn, args, sizes)) return VGPU_O40_SHAPE();
  if (eff.block != std::array<uint32_t, 3>{width, 1, 1}) return VGPU_O40_SHAPE();
  const uint64_t px = u64_at(args, 0), pd = u64_at(args, 1), pw = weight ? u64_at(args, 9) : 0;
  const uint32_t n = u32_at(args, 2), ny = u32_at(args, 3), nz = u32_at(args, 4), eps = u32_at(args, 8);
  const int64_t sx = i64_at(args, 5), sy = i64_at(args, 6), sz = i64_at(args, 7), wx = i64_at(args, 10), wy = i64_at(args, 11), wz = i64_at(args, 12);
  const uint32_t gx = eff.grid[0], gy = eff.grid[1], gz = eff.grid[2];
  if (n == 0 || n > 4 * width || n % 32 || ny > (1u << 20) || nz > (1u << 20) || !small64({sx, sy, sz, wx, wy, wz})) return VGPU_O40_SHAPE();
  if ((px & 15) || (pd & 15) || (pw & 15) || ((sx | sy | sz | wx | wy | wz) & 3)) return VGPU_O40_MEMORY();
  const uint64_t rows = uint64_t{gx} * ny * nz;   // (the blocks step over rows and planes by the grid's size: every row once)
  if (rows == 0 || rows > (1u << 24) || gy == 0 || gz == 0 || rows * n > 0x7FFFFFFFu) return VGPU_O40_SHAPE();
  struct Row { uint64_t x, w; };
  std::vector<Row> rs(rows);
  const auto mod = [&](uint32_t v, size_t a) { return v - ptxk::fastdiv(v, u32_at(args, a, 0), u32_at(args, a, 4)) * u32_at(args, a, 8); };
  Range r_x, r_w;
  for (uint64_t i = 0; i < rows; ++i) {
    const uint32_t x = static_cast<uint32_t>(i % gx), y = static_cast<uint32_t>(i / gx % ny), z = static_cast<uint32_t>(i / gx / ny);
    if (!weight) {
      rs[i].x = px + 4 * (static_cast<uint64_t>(sx) * x + static_cast<uint64_t>(sy) * y + static_cast<uint64_t>(sz) * z);
      r_x.add(rs[i].x, uint64_t{n} * 4);
      continue;
    }
    const uint32_t mx = mod(x, 14), my = mod(y, 15), mz = mod(z, 16);
    if (mx > 0xFFFFFF || my > 0xFFFFFF || mz > 0xFFFFFF) return VGPU_O40_SHAPE();
    rs[i].x = px + 4 * (static_cast<uint64_t>(sx) * x + static_cast<uint64_t>(sy) * y + static_cast<uint64_t>(sz) * z);
    rs[i].w = pw + 4 * (static_cast<uint64_t>(wx) * mx + static_cast<uint64_t>(wy) * my + static_cast<uint64_t>(wz) * mz);
    r_x.add(rs[i].x, uint64_t{n} * 4), r_w.add(rs[i].w, uint64_t{n} * 4);
  }
  // (z ny + y) gx + x: the rows' results are one run
  runs.emplace_back(pd, std::vector<uint8_t>(rows * n * 4));
  bool in_place = rows == 1 || !added_stay_out();   // (a block has read its whole row before it stores: a row may be stored over itself)
  for (uint64_t i = 0; i < rows && in_place; ++i) in_place = rs[i].x == pd + i * n * 4;
  if (any_overlap(runs, {&r_w}) || (!in_place && any_overlap(runs, {&r_x}))) return VGPU_O40_SHAPE();
  key = std::string(weight ? "rms_norm n=" : "rms_scale n=") + std::to_string(n) + " rows=" + std::to_string(rows);
  const int level = isa();
  if (!each_item(rows, rows * n, nthreads, [&](uint64_t i) {
        uint32_t x[4096], w[4096];
        if (!weight) std::fill_n(w, n, u32_at(args, 25));
        if (!ptxkp::load_split(mem, rs[i].x, x, uint64_t{n} * 4, 4) || (weight && !ptxkp::load_split(mem, rs[i].w, w, uint64_t{n} * 4, 4))) return false;
        uint32_t* const o = reinterpret_cast<uint32_t*>(runs[0].second.data() + i * n * 4);
#if defined(__x86_64__) && defined(__GNUC__)
        if (level >= 2) return rms_row_avx2(x, w, n, eps, o), true;
#endif
        rms_row_scalar(x, w, n, eps, o);
        return true;
      }))
    return VGPU_O40_MEMORY();
  return Took::Yes;
}

// ---- gated_delta_net_cuda<128, false, false, false, 4> -----------------------------------------------------------------------------------

struct DeltaStep {
  uint32_t a, beta;                 // ex2(g log2 e), beta
  alignas(32) uint32_t k[128], q[128];   // flushed
};
// One row of the state over the steps: v[t] in, o[t] out.
inline void delta_row_scalar(uint32_t* s, const DeltaStep* st, const uint32_t* v, uint32_t steps, uint32_t scale, bool contract, uint32_t* o) {
  for (uint32_t t = 0; t < steps; ++t) {
    uint32_t c[8] = {};
    for (int e = 0; e < 128; ++e) c[e & 7] = fma_ftz(s[e], st[t].k[e], c[e & 7]);
    const uint32_t dk = bfly_add(c, 8);
    const uint32_t diff = contract ? fma_ftz(st[t].a ^ 0x80000000u, dk, v[t]) : sub_ftz(v[t], mul_ftz(st[t].a, dk));
    const uint32_t u = mul_ftz(st[t].beta, diff);
    for (int l = 0; l < 8; ++l) c[l] = 0;
    for (int e = 0; e < 128; ++e) {
      s[e] = fma_ftz(st[t].a, s[e], mul_ftz(u, st[t].k[e]));
      c[e & 7] = fma_ftz(s[e], st[t].q[e], c[e & 7]);
    }
    o[t] = mul_ftz(bfly_add(c, 8), scale);
  }
}
#if defined(__x86_64__) && defined(__GNUC__)
constexpr int kDeltaRows = 4;
VGPU_O40_AVX2 inline uint32_t delta_sum(__m256 v) {
  const __m128 a = _mm256_castps256_ps128(v), b = _mm256_extractf128_ps(v, 1);
  alignas(16) uint32_t w[4];
  _mm_store_ps(reinterpret_cast<float*>(w), _mm256_castps256_ps128(vcanon(vfl(_mm256_castps128_ps256(_mm_add_ps(a, b))))));
  return bfly_add(w, 4);
}
VGPU_O40_AVX2 inline void delta_rows_avx2(uint32_t* sw, const DeltaStep* st, const uint32_t* const* v, uint32_t steps, uint32_t scale, bool contract,
                                          uint32_t* const* o) {
  float* const s = reinterpret_cast<float*>(sw);   // kDeltaRows rows of 128, flushed
  for (uint32_t t = 0; t < steps; ++t) {
    const float *const k = reinterpret_cast<const float*>(st[t].k), *const q = reinterpret_cast<const float*>(st[t].q);
    __m256 c[kDeltaRows], u[kDeltaRows];
    for (int r = 0; r < kDeltaRows; ++r) c[r] = _mm256_setzero_ps();
    for (int e = 0; e < 128; e += 8) {
      const __m256 kv = _mm256_load_ps(k + e);
      for (int r = 0; r < kDeltaRows; ++r) c[r] = vfma(_mm256_loadu_ps(s + 128 * r + e), kv, c[r]);
    }
    for (int r = 0; r < kDeltaRows; ++r) {
      const uint32_t dk = delta_sum(c[r]);
      const uint32_t diff = contract ? fma_ftz(st[t].a ^ 0x80000000u, dk, v[r][t]) : sub_ftz(v[r][t], mul_ftz(st[t].a, dk));
      u[r] = _mm256_set1_ps(std::bit_cast<float>(mul_ftz(st[t].beta, diff)));
      c[r] = _mm256_setzero_ps();
    }
    const __m256 a = _mm256_set1_ps(std::bit_cast<float>(st[t].a));
    for (int e = 0; e < 128; e += 8) {
      const __m256 kv = _mm256_load_ps(k + e), qv = _mm256_load_ps(q + e);
      for (int r = 0; r < kDeltaRows; ++r) {
        const __m256 n = vfma(a, _mm256_loadu_ps(s + 128 * r + e), vfl(_mm256_mul_ps(u[r], kv)));
        _mm256_storeu_ps(s + 128 * r + e, n);
        c[r] = vfma(n, qv, c[r]);
      }
    }
    for (int r = 0; r < kDeltaRows; ++r) o[r][t] = mul_ftz(delta_sum(c[r]), scale);
  }
  for (int e = 0; e < 128 * kDeltaRows; e += 8) _mm256_storeu_ps(s + e, vcanon(_mm256_loadu_ps(s + e)));
}
#endif

inline Took delta_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                         unsigned nthreads, Runs& runs, std::string& key) {
  static constexpr uint32_t sizes[26] = {8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 12, 12, 4, 8, 4, 208};
  if (!param_sizes_are(fn, args, sizes)) return VGPU_O40_SHAPE();
  const uint32_t gx = eff.grid[0], gy = eff.grid[1], gz = eff.grid[2], by = eff.block[1], rows = gz * by * 4;
  if (eff.block[0] != 32 || by == 0 || by > 4 || eff.block[2] != 1 || gz > 32 || rows == 0 || rows > 128) return VGPU_O40_SHAPE();
  uint64_t p[8];
  for (size_t i = 0; i < 8; ++i)
    if (((p[i] = u64_at(args, i)) & 3)) return VGPU_O40_MEMORY();
  const int64_t H = i64_at(args, 8), T = i64_at(args, 9);
  int64_t v[20];
  for (size_t i = 11; i < 20; ++i) v[i] = i64_at(args, i);
  if (!small64({H, T, v[11], v[12], v[13], v[14], v[15], v[16], v[17], v[18], v[19]})) return VGPU_O40_SHAPE();
  const uint64_t heads = uint64_t{gx} * gy;
  if (H < gx || H > (1 << 16) || T < 1 || T > (1 << 20) || heads == 0 || heads > (1u << 16) || gx > (1u << 16) || gy > (1u << 16) || rows % 4) return VGPU_O40_SHAPE();
  if (static_cast<unsigned __int128>(heads) * T * rows > (1u << 30)) return VGPU_O40_SHAPE();
  const uint32_t scale = u32_at(args, 22);
  struct Head { uint64_t kq, bg, v, s_in, s_out, o; };   // byte offsets from the bases
  std::vector<Head> hs(heads);
  Range in[6];
  for (uint64_t h = 0; h < heads; ++h) {
    const uint32_t x = static_cast<uint32_t>(h % gx), y = static_cast<uint32_t>(h / gx);
    const uint32_t xm = x - ptxk::fastdiv(x, u32_at(args, 20, 0), u32_at(args, 20, 4)) * u32_at(args, 20, 8);
    const uint32_t yd = ptxk::fastdiv(y, u32_at(args, 21, 0), u32_at(args, 21, 4));
    if (xm > (1u << 16) || yd > (1u << 16)) return VGPU_O40_SHAPE();
    const auto off = [&](std::initializer_list<std::pair<int64_t, uint64_t>> f) {
      uint64_t s = 0;
      for (const auto& [a, b] : f) s += static_cast<uint64_t>(a) * b;   // (each below 2^38 x 2^16)
      return 4 * s;
    };
    hs[h] = {off({{v[13], yd}, {v[11], xm}}), off({{v[19], y}, {v[17], x}}), off({{v[16], y}, {v[14], x}}),
             0, 0, off({{H * T, 128 * uint64_t{y}}, {128, x}})};
    hs[h].s_in = hs[h].s_out = (static_cast<uint64_t>(H) * y + x) * (uint64_t{4} << 14);
    const uint64_t last = static_cast<uint64_t>(T - 1) * 4;
    for (int i : {0, 1}) in[i].add(p[i] + hs[h].kq, last * static_cast<uint64_t>(v[12]) + 512);
    in[2].add(p[2] + hs[h].v, last * static_cast<uint64_t>(v[15]) + uint64_t{rows} * 4);
    for (int i : {3, 4}) in[i].add(p[i] + hs[h].bg, last * static_cast<uint64_t>(v[18]) + 4);
    in[5].add(p[5] + hs[h].s_in, uint64_t{rows} * 512);
  }
  // the state, one run a head; the outputs, one run a token of a head
  runs.resize(heads * (1 + static_cast<uint64_t>(T)));
  for (uint64_t h = 0; h < heads; ++h) {
    runs[h] = {p[7] + hs[h].s_out, std::vector<uint8_t>(uint64_t{rows} * 512)};
    for (uint64_t t = 0; t < static_cast<uint64_t>(T); ++t)
      runs[heads + h * static_cast<uint64_t>(T) + t] = {p[6] + hs[h].o + t * static_cast<uint64_t>(H) * 512, std::vector<uint8_t>(uint64_t{rows} * 4)};
  }
  if (any_overlap(runs, {&in[0], &in[1], &in[2], &in[3], &in[4]})) return VGPU_O40_SHAPE();
  if (p[5] == p[7]) {   // the state in place: a row is read whole before it is stored, and no other touches it; the outputs are elsewhere
    std::vector<std::pair<uint64_t, uint64_t>> outs;
    for (uint64_t i = heads; i < runs.size(); ++i) outs.emplace_back(runs[i].first, runs[i].second.size());
    if (ptxk::overlaps_any(outs, in[5])) return VGPU_O40_SHAPE();
  } else if (any_overlap(runs, {&in[5]})) {
    return VGPU_O40_SHAPE();
  }
  key = "gated_delta_net heads=" + std::to_string(heads) + " rows=" + std::to_string(rows) + " in_place=" + (p[5] == p[7] ? "1" : "0");
  const int level = isa();
  const bool contract = contracting();
  const uint32_t steps = static_cast<uint32_t>(T);
  std::vector<std::vector<DeltaStep>> st(heads);
  if (!each_item(heads, heads * steps * 512, nthreads, [&](uint64_t h) {
        st[h].resize(steps);
        for (uint64_t t = 0; t < steps; ++t) {
          DeltaStep& d = st[h][t];
          uint32_t g;
          const uint64_t kq = hs[h].kq + t * static_cast<uint64_t>(v[12]) * 4, bg = hs[h].bg + t * static_cast<uint64_t>(v[18]) * 4;
          if (!ptxkp::load_split(mem, p[0] + kq, d.q, 512, 4) || !ptxkp::load_split(mem, p[1] + kq, d.k, 512, 4) ||
              !ptxkp::load_split(mem, p[3] + bg, &g, 4, 4) || !ptxkp::load_split(mem, p[4] + bg, &d.beta, 4, 4))
            return false;
          for (int e = 0; e < 128; ++e) d.k[e] = ptxk::flush32(d.k[e]), d.q[e] = ptxk::flush32(d.q[e]);
          d.a = ptxk::flush32(Engine::ex2_ftz(mul_ftz(g, 0x3FB8AA3Bu)));
        }
        return true;
      }))
    return VGPU_O40_MEMORY();
  if (!each_item(heads * (rows / 4), heads * rows * steps * 128, nthreads, [&](uint64_t i) {
        const uint64_t h = i / (rows / 4), r0 = i % (rows / 4) * 4;
        uint32_t* const s = reinterpret_cast<uint32_t*>(runs[h].second.data() + r0 * 512);
        if (!ptxkp::load_split(mem, p[5] + hs[h].s_in + r0 * 512, s, 2048, 4)) return false;
        for (int e = 0; e < 512; ++e) s[e] = ptxk::flush32(s[e]);
        std::vector<uint32_t> vs(4 * size_t{steps}), os(4 * size_t{steps});
        const uint32_t* vp[4];
        uint32_t* op[4];
        for (int r = 0; r < 4; ++r) vp[r] = vs.data() + size_t(r) * steps, op[r] = os.data() + size_t(r) * steps;
        for (uint64_t t = 0; t < steps; ++t) {
          uint32_t w[4];
          if (!ptxkp::load_split(mem, p[2] + hs[h].v + (t * static_cast<uint64_t>(v[15]) + r0) * 4, w, 16, 4)) return false;
          for (int r = 0; r < 4; ++r) vs[size_t(r) * steps + t] = w[r];
        }
#if defined(__x86_64__) && defined(__GNUC__)
        if (level >= 2) delta_rows_avx2(s, st[h].data(), vp, steps, scale, contract, op);
        else
#endif
          for (int r = 0; r < 4; ++r) delta_row_scalar(s + 128 * r, st[h].data(), vp[r], steps, scale, contract, op[r]);
        for (uint64_t t = 0; t < steps; ++t)
          for (int r = 0; r < 4; ++r) std::memcpy(runs[heads + h * steps + t].second.data() + (r0 + static_cast<uint64_t>(r)) * 4, &op[r][t], 4);
        return true;
      }))
    return VGPU_O40_MEMORY();
  return Took::Yes;
}

inline Took misc_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                        const MiscInstance& in, unsigned nthreads, Runs& runs, std::string& key) {
  if (!vgpu::mufu::enabled() || g_directed_rounding.load(std::memory_order_relaxed) != 0) return VGPU_O40_SHAPE();   // (the units are the engine's model)
  switch (in.kind) {
    case kQuantQ81: return quant_q81_launch(fn, eff, args, mem, nthreads, runs, key);
    case kQuantMmq0: return quant_mmq_launch(fn, eff, args, mem, false, nthreads, runs, key);
    case kQuantMmq1: return quant_mmq_launch(fn, eff, args, mem, true, nthreads, runs, key);
    case kRmsNorm: return rms_launch(fn, eff, args, mem, 1024, true, nthreads, runs, key);
    case kRmsNorm32: return rms_launch(fn, eff, args, mem, 32, true, nthreads, runs, key);
    case kRmsScale32: return rms_launch(fn, eff, args, mem, 32, false, nthreads, runs, key);
    case kDeltaNet: return delta_launch(fn, eff, args, mem, nthreads, runs, key);
  }
  return VGPU_O40_SHAPE();
}
