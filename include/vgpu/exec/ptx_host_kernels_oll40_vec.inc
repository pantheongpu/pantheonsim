// Turbo (patch 0248, docs/cpuollama-r39.md): the one-column flash attention of Ollama v0.40.21. Included by ptx_host_kernels_oll40.inc inside
// namespace ptxo40, whose switches, checks and rules it follows.
//
//   flash_attn_ext_vec<D, 1, F16, F16>, D = 64, 128, 256   fattn-vec.cuh: one query column, 4 warps, K and V in tiles of 128 rows
//
// ggml picks it for a decode step on the newest cards (sm_120), where the older ones take flash_attn_ext_f16<D, D, 2, 4>.
//
// The arithmetic is that of v0.21.0's <64, 1> (ptx_host_kernels_flash.inc, whose head gives every operation and order). New since then, from the
// PTX: a head of D = 64 m has m groups of eight values a lane, one chain through all of them; the offset in the maximum is 2.0793 (3 ln 2), not
// 0.6931; the strides of Q are in pairs of floats and those of the mask in halves; a mask per head (head % ne32) and sample (% ne33); the quotient
// is 0 where the sum of P and the value are both 0; (max, sum) is stored only where the KV rows are split over blocks (gridDim.y > 1); the biased
// form's arguments and a KV cell list are not read.
// SAME BITS: every operation below is the kernel's, flushed as .ftz flushes. A NaN stays one through the sums and is made the canonical one where
// it is stored or goes into an approximate operation; the maximum drops it.
// Refused: alibi (max_bias > 0, lg2.approx), a host without AVX2/FMA/F16C, the approximate operations' model off, an index past 32 bits.

struct VecInstance {
  int D;
  uint64_t print;
};
// Canonical prints of the library's sm_86 PTX.
constexpr VecInstance kVecInstances[] = {{64, 0xf51fe77f6432d76full}, {128, 0x1552adb9ea3fe911ull}, {256, 0xbfa207804349849eull}};
inline const VecInstance* vec_instance(const std::string& n) {
  static const std::unordered_map<std::string, const VecInstance*> by_name = [] {
    std::unordered_map<std::string, const VecInstance*> m;
    for (const VecInstance& f : kVecInstances)
      m.emplace("_Z18flash_attn_ext_vecILi" + std::to_string(f.D) +
                    "ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed", &f);
    return m;
  }();
  const auto it = by_name.find(n);
  return it == by_name.end() ? nullptr : it->second;
}

struct VecArgs {
  uint64_t Q, K, V, mask, sinks, kvmax, dst, meta;
  uint32_t scale;
  int64_t ne01, ne02, ne03, nb01, nb02, nb03, ne11, ne12, nb11, nb12, nb13, nb21, nb22, nb23, ne32, ne33, nb31, nb32, nb33;
  int64_t gx, gy;
  Matrix km, vm;   // the whole of K and V, read in place where they can be
};
struct VecReads : ptxfa::MmaReads {
  Range sinks;
};
struct VecWork {
  alignas(32) float q[256], vf[256], acc[4][4][256], score[32];
  uint16_t mask[128];
};

// The scores of eight key rows: per lane e one fma chain over the values 64 b + 8 e + c, then the butterfly 4, 2, 1 of the eight lanes and the mask.
__attribute__((target("avx2,fma,f16c"))) inline void vec_scores(const uint16_t* const (&row)[8], const float* q, int D, const uint16_t* mask, float* out) {
  __m256 s[8];
  for (int e = 0; e < 8; ++e) {
    __m256 a = _mm256_setzero_ps();
    for (int j = 8 * e; j < D; j += 64) {
      __m256 r[8], t[8];
      for (int i = 0; i < 8; ++i) r[i] = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row[i] + j)));
      for (int i = 0; i < 8; i += 2) t[i] = _mm256_unpacklo_ps(r[i], r[i + 1]), t[i + 1] = _mm256_unpackhi_ps(r[i], r[i + 1]);
      for (int i = 0; i < 8; i += 4)
        for (int x = 0; x < 2; ++x) {
          r[i + 2 * x] = _mm256_shuffle_ps(t[i + x], t[i + x + 2], 0x44);
          r[i + 2 * x + 1] = _mm256_shuffle_ps(t[i + x], t[i + x + 2], 0xEE);
        }
      for (int c = 0; c < 8; ++c) {   // value j + c of the eight rows
        const __m256 k = c < 4 ? _mm256_permute2f128_ps(r[c], r[c + 4], 0x20) : _mm256_permute2f128_ps(r[c - 4], r[c], 0x31);
        a = vfma(k, _mm256_set1_ps(q[j + c]), a);
      }
    }
    s[e] = a;
  }
#define VGPU_O40_ADD(a, b) vfl(_mm256_add_ps(a, b))
  __m256 v = VGPU_O40_ADD(VGPU_O40_ADD(VGPU_O40_ADD(s[0], s[4]), VGPU_O40_ADD(s[2], s[6])), VGPU_O40_ADD(VGPU_O40_ADD(s[1], s[5]), VGPU_O40_ADD(s[3], s[7])));
  if (mask) v = VGPU_O40_ADD(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mask))), v);   // (fma.ftz(1, mask, sum))
  _mm256_store_ps(out, v);
#undef VGPU_O40_ADD
}
// max(M, score + 2.0793) over a warp's 32 rows (no operand is a -0; max_ps(x, M) keeps M for a NaN x)
__attribute__((target("avx2,fma,f16c"))) inline uint32_t vec_max(const float* score, uint32_t old) {
  __m256 m = _mm256_set1_ps(std::bit_cast<float>(old));
  const __m256 off = _mm256_set1_ps(std::bit_cast<float>(0x40051340u));
  for (int i = 0; i < 32; i += 8) m = _mm256_max_ps(vfl(_mm256_add_ps(_mm256_load_ps(score + i), off)), m);
  __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
  h = _mm_max_ps(h, _mm_movehl_ps(h, h));
  h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 1));
  return std::bit_cast<uint32_t>(_mm_cvtss_f32(h));
}
// acc = first ? fma(scale, acc, p * v) : fma(p, v, acc) over the D values of a row
__attribute__((target("avx2,fma,f16c"))) inline void vec_acc(const uint16_t* v, float p, float scale, bool first, int D, float* acc) {
  const __m256 pp = _mm256_set1_ps(p), sc = _mm256_set1_ps(scale);
  for (int d = 0; d < D; d += 8) {
    const __m256 x = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v + d))), a = _mm256_load_ps(acc + d);
    _mm256_store_ps(acc + d, first ? vfma(sc, a, vfl(_mm256_mul_ps(pp, x))) : vfma(pp, x, a));
  }
}

__attribute__((target("avx2,fma,f16c"))) inline void vec_scale(float* v, int D, uint32_t s) {
  const __m256 f = _mm256_set1_ps(std::bit_cast<float>(s));
  for (int d = 0; d < D; d += 8) _mm256_store_ps(v + d, vfl(_mm256_mul_ps(f, _mm256_load_ps(v + d))));
}
// the 16 partial results of every value added from +0, warp by warp
__attribute__((target("avx2,fma,f16c"))) inline void vec_sum(const float (&acc)[4][4][256], int D, uint32_t* out) {
  for (int d = 0; d < D; d += 8) {
    __m256 v = _mm256_add_ps(_mm256_load_ps(&acc[0][0][d]), _mm256_setzero_ps());
    for (int x = 1; x < 16; ++x) v = vfl(_mm256_add_ps(v, _mm256_load_ps(&acc[x / 4][x % 4][d])));
    _mm256_storeu_ps(reinterpret_cast<float*>(out + d), vcanon(v));
  }
}

// Block (bx, by, bz): its D results and (max, sum) go to `runs`. False: a load the host path cannot make.
inline bool vec_block(const MemoryManager& mem, const VecArgs& a, int D, int64_t bx, int64_t by, int64_t bz, VecWork& w, VecReads& rd, Runs& runs) {
  using ptxfa::ex2_of_diff;
  using ptxfa::ok32;
  const int64_t seq = bz / a.ne02, head = bz % a.ne02, kvh = head / (a.ne02 / a.ne12);
  const uint64_t qa = a.Q + static_cast<uint64_t>(ok32(ok32(head * a.nb02) + ok32(seq * a.nb03) + ok32(bx * a.nb01))) * 8, rb = static_cast<uint64_t>(D) * 2;
  uint32_t qr[256];
  if ((qa & 15) || !ptxkp::load_split(mem, qa, qr, static_cast<uint64_t>(D) * 4, 8)) return false;
  rd.q.add(qa, static_cast<uint64_t>(D) * 4);
  for (int d = 0; d < D; ++d) w.q[d] = std::bit_cast<float>(mul_ftz(a.scale, qr[d]));
  int64_t kmax = a.ne11;
  if (a.kvmax) {
    const uint64_t ka = a.kvmax + static_cast<uint64_t>(ok32(seq * a.gx + bx)) * 4;
    int32_t v;
    if ((ka & 3) || !ptxkp::load_split(mem, ka, &v, 4, 4)) return false;
    rd.kvmax.add(ka, 4);
    kmax = v;
  }
  uint32_t M[4], S[4][32];
  for (uint32_t& m : M) m = ptxfa::kHalfMaxNeg;
  std::memset(S, 0, sizeof S);
  for (auto& x : w.acc)
    for (auto& y : x) std::memset(y, 0, static_cast<size_t>(D) * 4);
  const uint64_t kb = a.K + static_cast<uint64_t>(seq * a.nb13 + ok32(kvh * a.nb12)), vb = a.V + static_cast<uint64_t>(seq * a.nb23 + ok32(kvh * a.nb22));
  const uint64_t mb = a.mask + static_cast<uint64_t>(seq % a.ne33 * a.nb33 + head % a.ne32 * a.nb32 + ok32(bx * a.nb31)) * 2;
  for (int64_t r0 = by * 128; r0 < kmax; r0 += a.gy * 128) {
    ok32((r0 + 128) * a.nb11), ok32((r0 + 128) * a.nb21);
    alignas(16) uint16_t kbuf[8][256], vbuf[256];
    if (a.mask) {
      const uint64_t ma = mb + static_cast<uint64_t>(r0) * 2;
      if ((ma & 1) || !ptxkp::load_split(mem, ma, w.mask, 256, 2)) return false;
      rd.mask.add(ma, 256);
    }
    for (int wp = 0; wp < 4; ++wp) {
      const int64_t row = r0 + 32 * wp;
      for (int g = 0; g < 32; g += 8) {
        const uint16_t* k[8];
        for (int i = 0; i < 8; ++i) {
          const uint64_t ka = kb + static_cast<uint64_t>((row + g + i) * a.nb11);
          if ((ka & 15) || !(k[i] = reinterpret_cast<const uint16_t*>(a.km.at(mem, ka, rb, reinterpret_cast<uint8_t*>(kbuf[i]))))) return false;
        }
        vec_scores(k, w.q, D, a.mask ? w.mask + 32 * wp + g : nullptr, w.score + g);
      }
      const uint32_t m = vec_max(w.score, M[wp]), sc = ex2_of_diff(M[wp], m);
      uint32_t p[32];
      for (int j = 0; j < 32; ++j) {
        p[j] = ex2_of_diff(std::bit_cast<uint32_t>(w.score[j]), m);
        S[wp][j] = fma_ftz(S[wp][j], sc, p[j]);
      }
      for (int j = 0; j < 32; ++j) {   // lanes 8 (j % 4) .. + 7 take row j
        const uint64_t va = vb + static_cast<uint64_t>((row + j) * a.nb21);
        const uint16_t* v;
        if ((va & 15) || !(v = reinterpret_cast<const uint16_t*>(a.vm.at(mem, va, rb, reinterpret_cast<uint8_t*>(vbuf))))) return false;
        vec_acc(v, std::bit_cast<float>(p[j]), std::bit_cast<float>(sc), j < 4, D, w.acc[wp][j % 4]);
      }
      M[wp] = m;
    }
    rd.k.add(kb + static_cast<uint64_t>(r0 * a.nb11), static_cast<uint64_t>(127 * a.nb11) + rb);
    rd.v.add(vb + static_cast<uint64_t>(r0 * a.nb21), static_cast<uint64_t>(127 * a.nb21) + rb);
  }
  const auto scaled = [&](int wp, uint32_t s) {
    for (auto& y : w.acc[wp]) vec_scale(y, D, s);
  };
  if (by == 0 && a.sinks) {   // the sink: warp 0's lane 0
    const uint64_t sa = a.sinks + static_cast<uint64_t>(head) * 4;
    uint32_t sink;
    if ((sa & 3) || !ptxkp::load_split(mem, sa, &sink, 4, 4)) return false;
    rd.sinks.add(sa, 4);
    const uint32_t m = Engine::max_ftz(sink, M[0]), e0 = ex2_of_diff(sink, m), sc = ex2_of_diff(M[0], m);
    scaled(0, sc);
    for (int l = 0; l < 32; ++l) S[0][l] = fma_ftz(S[0][l], sc, l == 0 ? e0 : 0u);
    M[0] = m;
  }
  uint32_t xs[32], T[32] = {};
  for (int l = 0; l < 32; ++l) xs[l] = l < 4 ? M[l] : ptxfa::kHalfMaxNeg;
  const uint32_t G = ptxfa::butterfly_max_lane0(xs);
  for (int wp = 0; wp < 4; ++wp) {
    const uint32_t ks = ex2_of_diff(M[wp], G);
    scaled(wp, ks);
    for (uint32_t& s : S[wp]) s = mul_ftz(s, ks);
    T[wp] = ptxk::butterfly_lane0(S[wp]);
  }
  const uint32_t U = ptxk::butterfly_lane0(T);
  const int64_t idx = ok32(ok32(ok32(seq * a.ne01 + bx) * a.ne02 + head) * a.gy + by);
  std::vector<uint8_t> out(static_cast<size_t>(D) * 4);
  uint32_t* const val = reinterpret_cast<uint32_t*>(out.data());
  vec_sum(w.acc, D, val);
  if (a.gy == 1)
    for (int d = 0; d < D; ++d) val[d] = val[d] << 1 == 0 && U << 1 == 0 ? 0u : Engine::div_approx_ftz(val[d], U);
  runs.emplace_back(a.dst + static_cast<uint64_t>(ok32((idx + 1) * D) - D) * 4, std::move(out));
  if (a.gy != 1) {
    const uint32_t meta[2] = {G, U};
    runs.emplace_back(a.meta + static_cast<uint64_t>(idx) * 8, std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(meta), reinterpret_cast<const uint8_t*>(meta) + 8));
  }
  return true;
}

inline Took vec_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                       const VecInstance& in, unsigned nthreads, Runs& runs, std::string& key) {
  static constexpr uint32_t sizes[39] = {8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4, 12, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8, 4, 4, 8, 4, 4, 4, 4, 8, 8, 40};
  if (!param_sizes_are(fn, args, sizes)) return VGPU_O40_SHAPE();
  if (eff.block != std::array<uint32_t, 3>{32, 4, 1} || eff.cluster[0] > 1) return VGPU_O40_SHAPE();
  if (isa() < 2 || !__builtin_cpu_supports("f16c") || !vgpu::mufu::enabled() || g_directed_rounding.load(std::memory_order_relaxed) != 0) return VGPU_O40_SHAPE();
  if (!(std::bit_cast<float>(u32_at(args, 10)) <= 0.0f)) return VGPU_O40_SHAPE();   // alibi
  const auto s32 = [&](size_t i, size_t off = 0) { return static_cast<int64_t>(static_cast<int32_t>(u32_at(args, i, off))); };
  VecArgs a;
  a.Q = u64_at(args, 0), a.K = u64_at(args, 1), a.V = u64_at(args, 2), a.mask = u64_at(args, 3), a.sinks = u64_at(args, 4), a.kvmax = u64_at(args, 5);
  a.dst = u64_at(args, 7), a.meta = u64_at(args, 8), a.scale = u32_at(args, 9);
  if (u64_at(args, 6)) return VGPU_O40_SHAPE();   // a KV cell list
  a.ne01 = s32(16, 8), a.ne02 = s32(17), a.ne03 = s32(18), a.nb01 = s32(19), a.nb02 = s32(20), a.nb03 = s32(21), a.ne11 = s32(23), a.ne12 = s32(24);
  a.nb11 = s32(26), a.nb12 = s32(27), a.nb13 = i64_at(args, 28), a.nb21 = s32(29), a.nb22 = s32(30), a.nb23 = i64_at(args, 31);
  a.ne32 = s32(33), a.ne33 = s32(34), a.nb31 = s32(35), a.nb32 = i64_at(args, 36), a.nb33 = i64_at(args, 37), a.gx = eff.grid[0], a.gy = eff.grid[1];
  if (a.ne01 < 1 || a.ne02 < 1 || a.ne03 < 1 || a.ne11 < 1 || a.ne12 < 1 || a.ne32 < 1 || a.ne33 < 1 || a.ne02 % a.ne12) return VGPU_O40_SHAPE();
  if (!small64({a.nb01, a.nb02, a.nb03, a.nb11, a.nb12, a.nb13, a.nb21, a.nb22, a.nb23, a.nb31, a.nb32, a.nb33})) return VGPU_O40_SHAPE();
  const uint64_t blocks = uint64_t{eff.grid[0]} * eff.grid[1] * eff.grid[2];
  if (blocks < 1 || blocks > (uint64_t{1} << 24) || a.ne03 > (1 << 16) || a.ne11 > (1 << 24) || a.gy > (1 << 16) || eff.grid[2] > a.ne02 * a.ne03) return VGPU_O40_SHAPE();
  const int64_t rows = (a.ne11 + 127) / 128 * 128;
  a.km.open(mem, a.K, static_cast<uint64_t>((a.ne03 - 1) * a.nb13 + (a.ne12 - 1) * a.nb12 + (rows - 1) * a.nb11 + 2 * in.D), 8);
  a.vm.open(mem, a.V, static_cast<uint64_t>((a.ne03 - 1) * a.nb23 + (a.ne12 - 1) * a.nb22 + (rows - 1) * a.nb21 + 2 * in.D), 8);
  char k[200];
  std::snprintf(k, sizeof k, "vec<%d> grid=%ux%ux%u ne01=%lld ne02=%lld ne12=%lld tiles=%lld mask=%d sinks=%d kvmax=%d", in.D, eff.grid[0], eff.grid[1], eff.grid[2],
                (long long)a.ne01, (long long)a.ne02, (long long)a.ne12, (long long)(rows / 128), a.mask != 0, a.sinks != 0, a.kvmax != 0);
  key = k;
  std::vector<Runs> outs(blocks);
  const uint64_t work = blocks * static_cast<uint64_t>(rows / 128 / a.gy + 1) * static_cast<uint64_t>(in.D);
  const unsigned threads = static_cast<unsigned>(std::min<uint64_t>({std::max(1u, nthreads), blocks, work / 512 + 1}));
  std::vector<VecReads> reads(threads);
  std::atomic<uint64_t> next{0};
  std::atomic<int> failed{0};   // 1 shape, 2 memory
  const auto body = [&](unsigned wi) {
    try {
      static thread_local std::unique_ptr<VecWork> w;
      if (!w) w = std::make_unique<VecWork>();
      for (;;) {
        const uint64_t b = next.fetch_add(1, std::memory_order_relaxed);
        if (b >= blocks || failed.load(std::memory_order_relaxed)) return;
        const uint64_t yz = b / eff.grid[0];
        if (!vec_block(mem, a, in.D, static_cast<int64_t>(b % eff.grid[0]), static_cast<int64_t>(yz % eff.grid[1]), static_cast<int64_t>(yz / eff.grid[1]), *w, reads[wi], outs[b]))
          return void(failed.store(2));
      }
    } catch (const Refuse&) {
      failed.store(1);
    } catch (...) {
      failed.store(2);
    }
  };
  if (threads <= 1) body(0);
  else run_parallel(threads, body);
  if (failed.load() == 1) return VGPU_O40_SHAPE();
  if (failed.load()) return VGPU_O40_MEMORY();
  VecReads all;
  for (const VecReads& r : reads) {
    all.join(r);
    if (r.sinks.lo < r.sinks.hi) all.sinks.add(r.sinks.lo, r.sinks.hi - r.sinks.lo);
  }
  for (auto& o : outs)
    for (auto& run : o) {
      if (run.first & (run.second.size() == 8 ? 7 : 3)) return VGPU_O40_MEMORY();
      runs.push_back(std::move(run));
    }
  if (any_overlap(runs, {&all.q, &all.k, &all.v, &all.mask, &all.kvmax, &all.sinks})) return VGPU_O40_SHAPE();
  return Took::Yes;
}
