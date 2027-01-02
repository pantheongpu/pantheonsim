// Turbo (patch 0228, docs/cpuollama-r38.md): flash attention of Ollama v0.40.21. Included by ptx_host_kernels_oll40.inc inside namespace
// ptxo40, whose switches, checks and rules it follows.
//
//   flash_attn_ext_f16<D, D, n1, 4, F16, F16>, D = 64, 128, 256, n1 = 2, 4, 8, 16   fattn-mma-f16.cuh: n1 query rows of 4 heads a block
//
// The arithmetic is that of v0.21.0's kernels (ptx_host_kernels_flash.inc's mma_tile for one warp a column, ptx_host_kernels_oll.inc's fa_tile
// for np warps a column: their heads give every operation and order, and the mma chains, which the unit test of this patch compares again);
// new since then, from the PTX:
//   the arguments    strides in elements, heads grouped by the KV head they share (gqa = ne02 / ne12 heads in groups of 4: a group's missing
//                    heads are zero columns), a mask per head (head % ne32) and sample (% ne33), a list of KV cells (refused), the biased form's
//                    arguments (not read)
//   the KV tiles     a block starts a column of iter_k tiles at tile (kbc - the kbc its first block began with) % iter_k and wraps around: every
//                    column is walked from another tile, as if the blocks read one after another. With kvmax: the tiles past it left out
//   the offset       2.0793 (3 ln 2) in the maximum, not 0.6931
//   the quotient     0 where the sum of P is 0 and the value too
// SAME BITS, only under turbo's mma sum (tc86::turbo_cpu()), as those kernels. Refused as there: sinks, no mask, gridDim.y or .z > 1, a host without
// AVX2/FMA/F16C, and a KV cell list.

struct FlashInstance {
  int D, n1, nb;   // head size, query rows a block, KV rows a tile
  bool wide_block; // 256 threads
  uint64_t print;
  uint64_t print75;   // sm_75's (patch 0248): the same with m16n8k8 products, so the f16 ones round after 8 rows, not 16, and a
                      // column's tiles walked from the first up. <.., 16> is an assert there; <256, 8> takes tiles of 64 rows
};
// Canonical prints of the library's sm_86 PTX, and of its sm_75 PTX.
constexpr FlashInstance kFlashInstances[] = {
    {64, 2, 128, false, 0x90d77c3f2731303full, 0xd5dbe8cf25e8e523ull},
    {64, 4, 64, false, 0x40a3189f5f2a14ddull, 0x70afb5ce49f53fe9ull},
    {64, 8, 64, false, 0x3475dd0cb790ca1dull, 0x97e063cac2661a69ull},
    {64, 16, 64, false, 0xf1b071c1a4e8f6b0ull, 0},
    {128, 2, 128, false, 0x99008913cf641ee8ull, 0x2130c14ca887ed88ull},
    {128, 4, 64, false, 0x6af9486d17886900ull, 0x702bf6e50cdbed8aull},
    {128, 8, 64, false, 0x04d8641f4fad5537ull, 0x81bed0f4d319ec06ull},
    {128, 16, 64, false, 0xa68d3e645a303280ull, 0},
    {256, 2, 64, false, 0xfa429d0ebbed73eeull, 0x1ff5d388d89c4f39ull},
    {256, 4, 64, true, 0x6a1c244786625c1cull, 0xe3c9971aa37cbbf3ull},
    {256, 8, 32, false, 0xe0d3affb74f26956ull, 0x7e91af0eb5013255ull},
    {256, 16, 32, false, 0x804e5049baed2035ull, 0},
};
inline const FlashInstance* flash_instance(const std::string& n) {
  static const std::unordered_map<std::string, const FlashInstance*> by_name = [] {
    std::unordered_map<std::string, const FlashInstance*> m;
    for (const FlashInstance& f : kFlashInstances)
      m.emplace("_Z18flash_attn_ext_f16ILi" + std::to_string(f.D) + "ELi" + std::to_string(f.D) + "ELi" + std::to_string(f.n1) +
                    "ELi4ELb0ELb0ELb0EL9ggml_type1ELS0_1EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed", &f);
    return m;
  }();
  const auto it = by_name.find(n);
  return it == by_name.end() ? nullptr : it->second;
}

struct FlashShape {
  int D, n1, ncols, nb, np, tpw;   // np warps share a column; tpw 16-row tiles a warp
  bool wide;                       // 16 columns a warp (4 lanes a column), else 8 (8 lanes)
  int deep;                        // rows a product: 8 for sm_75, else 16
  FlashShape(const FlashInstance& f, bool sm75)
      : D(f.D), n1(f.n1), ncols(4 * f.n1), nb(sm75 && f.nb == 32 ? 64 : f.nb), np(ncols == 64 ? 1 : ncols == 32 ? 2 : 4), tpw(nb / (16 * np)), wide(ncols > 8 && !f.wide_block), deep(sm75 ? 8 : 16) {}
  int row(int p, int b, int e) const { return 16 * (b * np + p) + e; }
};
struct FlashArgs {
  uint64_t Q, K, V, mask, kvmax, dst, meta;
  uint32_t scale, ne01_mp, ne01_l;
  int64_t ne01, ne02, ne03, nb01, nb02, nb03, ne12, nb11, nb12, nb13, nb21, nb22, nb23, ne32, ne33, nb31, nb32, nb33;
  int64_t gqa, groups, gx, iter_k, iter_j, total;
};
struct FlashWork {
  alignas(64) float q[64][256], kt[256][128], v[128][256], kq[64][128], ph[64][128];
  alignas(64) uint16_t vkq[4][64][256];
  uint32_t kqmax[4][64], rs[4][64][8];
  uint16_t mrow[16][128];
};

__attribute__((target("avx2,fma,f16c"))) inline void flash_halves(const uint16_t* h, float* f, int n) {
  for (int i = 0; i < n; i += 8) _mm256_storeu_ps(f + i, vcanon(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h + i)))));
}
// KQ = the f32 mma chain of the D products from +0, k upward; then the mask (add.ftz)
__attribute__((target("avx2,fma,f16c"))) inline void flash_kq(FlashWork& w, const FlashShape& s) {
  for (int jc = 0; jc < s.ncols; ++jc)
    for (int i0 = 0; i0 < s.nb; i0 += 32) {
      __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
      for (int k = 0; k < s.D; ++k) {
        const __m256 q = _mm256_set1_ps(w.q[jc][k]);
        const float* const r = &w.kt[k][i0];
        a = _mm256_fmadd_ps(q, _mm256_load_ps(r), a), b = _mm256_fmadd_ps(q, _mm256_load_ps(r + 8), b);
        c = _mm256_fmadd_ps(q, _mm256_load_ps(r + 16), c), d = _mm256_fmadd_ps(q, _mm256_load_ps(r + 24), d);
      }
      const __m256 v[4] = {a, b, c, d};
      const uint16_t* const m = w.mrow[jc / 4] + i0;
      for (int x = 0; x < 4; ++x)
        _mm256_store_ps(&w.kq[jc][i0 + 8 * x], vcanon(vfl(_mm256_add_ps(vfl(v[x]), _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(m + 8 * x)))))));
    }
}
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c"))) inline void flash_kq512(FlashWork& w, const FlashShape& s) {
  for (int jc = 0; jc < s.ncols; ++jc)
    for (int i0 = 0; i0 < s.nb; i0 += 32) {
      __m512 a = _mm512_setzero_ps(), b = a;
      for (int k = 0; k < s.D; ++k) {
        const __m512 q = _mm512_set1_ps(w.q[jc][k]);
        a = _mm512_fmadd_ps(q, _mm512_load_ps(&w.kt[k][i0]), a), b = _mm512_fmadd_ps(q, _mm512_load_ps(&w.kt[k][i0 + 16]), b);
      }
      alignas(64) float t[32];
      _mm512_store_ps(t, a), _mm512_store_ps(t + 16, b);
      const uint16_t* const m = w.mrow[jc / 4] + i0;
      for (int x = 0; x < 32; x += 8)
        _mm256_store_ps(&w.kq[jc][i0 + x], vcanon(vfl(_mm256_add_ps(vfl(_mm256_load_ps(t + x)), _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(m + x)))))));
    }
}
// max(M, max.ftz of KQ + 2.0793 over the warp's rows): no operand below is a -0, and max_ps(x, M) keeps M for a NaN x
__attribute__((target("avx2,fma,f16c"))) inline uint32_t flash_max(const float* kq, const FlashShape& s, int p, uint32_t old) {
  __m256 m = _mm256_set1_ps(std::bit_cast<float>(old));
  const __m256 off = _mm256_set1_ps(std::bit_cast<float>(0x40051340u));
  for (int b = 0; b < s.tpw; ++b)
    for (int e = 0; e < 16; e += 8) m = _mm256_max_ps(vfl(_mm256_add_ps(_mm256_loadu_ps(kq + s.row(p, b, e)), off)), m);
  __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
  h = _mm_max_ps(h, _mm_movehl_ps(h, h));
  h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 1));
  return std::bit_cast<uint32_t>(_mm_cvtss_f32(h));
}
// x = (KQ - M) log2 e of 16 rows
__attribute__((target("avx2,fma,f16c"))) inline void flash_expo(const float* kq, uint32_t M, uint32_t* x) {
  for (int e = 0; e < 16; e += 8)
    _mm256_storeu_ps(reinterpret_cast<float*>(x + e),
                     vcanon(vfl(_mm256_mul_ps(vfl(_mm256_sub_ps(_mm256_loadu_ps(kq + e), _mm256_set1_ps(std::bit_cast<float>(M)))), _mm256_set1_ps(std::bit_cast<float>(ptxfa::kLog2e))))));
}
// VKQ *= half(scale) (mul.f16x2), then the f16 mmas of the warp's 16-row tiles (each rounded once)
__attribute__((target("avx2,fma,f16c"))) inline void flash_vkq(FlashWork& w, const FlashShape& s, int p, int jc, uint16_t hs) {
  const __m256 sc = _mm256_set1_ps(std::bit_cast<float>(half_to_f32(hs)));
  const auto half = [](__m256 v) __attribute__((target("avx2,fma,f16c"))) { return _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); };
  for (int d0 = 0; d0 < s.D; d0 += 32) {
    __m128i h[4];
    for (int x = 0; x < 4; ++x)
      h[x] = half(vcanon(_mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&w.vkq[p][jc][d0 + 8 * x]))), sc)));
    for (int b = 0; b < s.tpw; ++b) {
      __m256 a[4];
      for (int x = 0; x < 4; ++x) a[x] = _mm256_cvtph_ps(h[x]);
      for (int c = 0; c < 16; ++c) {
        const int i = s.row(p, b, c);
        const __m256 f = _mm256_set1_ps(w.ph[jc][i]);
        const float* const r = &w.v[i][d0];
        a[0] = _mm256_fmadd_ps(f, _mm256_load_ps(r), a[0]), a[1] = _mm256_fmadd_ps(f, _mm256_load_ps(r + 8), a[1]);
        a[2] = _mm256_fmadd_ps(f, _mm256_load_ps(r + 16), a[2]), a[3] = _mm256_fmadd_ps(f, _mm256_load_ps(r + 24), a[3]);
        if (c == 7 && s.deep == 8)
          for (int x = 0; x < 4; ++x) a[x] = _mm256_cvtph_ps(half(vcanon(a[x])));
      }
      for (int x = 0; x < 4; ++x) h[x] = half(vcanon(a[x]));
    }
    for (int x = 0; x < 4; ++x) _mm_storeu_si128(reinterpret_cast<__m128i*>(&w.vkq[p][jc][d0 + 8 * x]), h[x]);
  }
}

// One tile of query rows (group g of KV head kvh of sample seq) over n KV tiles from `cur`, wrapping at kmax; its stores go to `runs`.
inline bool flash_tile(const MemoryManager& mem, const FlashArgs& a, const FlashShape& s, int level, int64_t bx, int64_t seq, int64_t kvh, int64_t g,
                       int64_t jt, int64_t cur, int64_t n, int64_t kmax, bool needs_fixup, bool is_fixup, FlashWork& w, ptxfa::MmaReads& rd, Runs& runs) {
  using ptxfa::ok32;
  constexpr uint32_t kMinus20 = 0xC1A00000u;
  const int64_t head0 = kvh * a.gqa + 4 * g;
  const int D = s.D;
  const auto valid = [&](int jc) { return jt * s.n1 + jc / 4 < a.ne01 && 4 * g + jc % 4 < a.gqa; };
  const uint16_t sh = Engine::cvt_rn_f16(a.scale);
  uint32_t qrow[256];
  for (int jc = 0; jc < s.ncols; ++jc) {
    if (valid(jc)) {
      const uint64_t qa = a.Q + static_cast<uint64_t>(ok32(seq * a.nb03) + ok32(head0 * a.nb02) + ok32((jt * s.n1 + jc / 4) * a.nb01 + jc % 4 * a.nb02)) * 8;
      if ((qa & 7) || !ptxkp::load_split(mem, qa, qrow, static_cast<uint64_t>(D) * 4, 8)) return false;
      rd.q.add(qa, static_cast<uint64_t>(D) * 4);
      for (int k = 0; k < D; ++k) w.q[jc][k] = std::bit_cast<float>(half_to_f32(ptxfa::f16_mul(sh, Engine::cvt_rn_f16(qrow[k]))));
    } else {
      std::memset(w.q[jc], 0, sizeof w.q[jc]);
    }
    for (int p = 0; p < s.np; ++p) {
      w.kqmax[p][jc] = 0xFEFFFFFFu;
      std::memset(w.rs[p][jc], 0, sizeof w.rs[p][jc]), std::memset(w.vkq[p][jc], 0, static_cast<size_t>(D) * 2);
    }
  }
  const uint64_t kbase = a.K + static_cast<uint64_t>(seq * a.nb13 + ok32(kvh * a.nb12)) * 4, vbase = a.V + static_cast<uint64_t>(seq * a.nb23 + ok32(kvh * a.nb22)) * 4;
  const uint64_t mbase = a.mask + static_cast<uint64_t>(seq % a.ne33 * a.nb33 + head0 % a.ne32 * a.nb32) * 2;
  const uint64_t rb = static_cast<uint64_t>(D) * 2;
  for (; n > 0; --n) {
    const int64_t k0 = ok32(cur * s.nb);
    alignas(64) float kf[8][256];
    for (int i = 0; i < s.nb; ++i) {
      const uint64_t ka = kbase + static_cast<uint64_t>((k0 + i) * a.nb11) * 4, va = vbase + static_cast<uint64_t>((k0 + i) * a.nb21) * 4;
      uint16_t kr[256], vr[256];
      if ((ka & 15) || (va & 15) || !ptxkp::load_split(mem, ka, kr, rb, 4) || !ptxkp::load_split(mem, va, vr, rb, 4)) return false;
      rd.k.add(ka, rb), rd.v.add(va, rb);
      flash_halves(vr, w.v[i], D), flash_halves(kr, kf[i % 8], D);
      if (i % 8 == 7)
        for (int k = 0; k < D; ++k)
          for (int x = 0; x < 8; ++x) w.kt[k][i - 7 + x] = kf[x][k];
    }
    for (int j = 0; j < s.n1; ++j) {
      const uint32_t m = static_cast<uint32_t>(ok32(jt * s.n1 + j));
      const int64_t jv = static_cast<int64_t>(m) - int64_t{ptxk::fastdiv(m, a.ne01_mp, a.ne01_l)} * a.ne01;
      if (jv < 0) throw Refuse{};
      const uint64_t ma = mbase + static_cast<uint64_t>(k0 + jv * a.nb31) * 2;
      if ((ma & 15) || !ptxkp::load_split(mem, ma, w.mrow[j], static_cast<uint64_t>(s.nb) * 2, 2)) return false;
      rd.mask.add(ma, static_cast<uint64_t>(s.nb) * 2);
    }
    if (level >= 3) flash_kq512(w, s);
    else flash_kq(w, s);
    for (int jc = 0; jc < s.ncols; ++jc)
      for (int p = 0; p < s.np; ++p) {
        const uint32_t old = w.kqmax[p][jc], M = flash_max(w.kq[jc], s, p, old);
        uint32_t add[8] = {};
        for (int b = 0; b < s.tpw; ++b) {
          const int i0 = s.row(p, b, 0);
          uint32_t x[16];
          flash_expo(w.kq[jc] + i0, M, x);
          // lane t's rows upward: t, t + 8, or 2t, 2t + 1, 8 + 2t, 9 + 2t (a warp of 16 columns)
          for (int e = 0; e < 16; ++e) {
            const uint32_t pv = x[e] == 0xFF800000u ? 0u : Engine::ex2_ftz(x[e]);
            const int t = s.wide ? e % 8 / 2 : e % 8;
            add[t] = add_ftz(add[t], pv);
            w.ph[jc][i0 + e] = std::bit_cast<float>(half_to_f32(Engine::cvt_rn_f16(pv)));
          }
        }
        const uint32_t diff = sub_ftz(old, M), sc = ptxk::ltu_ftz(diff, kMinus20) ? 0u : Engine::ex2_ftz(mul_ftz(diff, ptxfa::kLog2e));
        for (int t = 0; t < (s.wide ? 4 : 8); ++t) w.rs[p][jc][t] = fma_ftz(sc, w.rs[p][jc][t], add[t]);
        w.kqmax[p][jc] = M;
        flash_vkq(w, s, p, jc, Engine::cvt_rn_f16(sc));
      }
    cur = cur + 1 == kmax ? 0 : cur + 1;
  }
  // the stores
  const uint32_t half = static_cast<uint32_t>(D) / 2;
  const uint64_t doff = static_cast<uint64_t>(ok32((a.ne01 * a.ne02 * seq + head0) * half));
  for (int jc = 0; jc < s.ncols; ++jc) {
    uint32_t rowsum[4] = {}, cms[4] = {0x3F800000u}, cmn = w.kqmax[0][jc];
    for (int p = 0; p < s.np; ++p) rowsum[p] = bfly_add(w.rs[p][jc], s.wide ? 4 : 8), cmn = Engine::max_ftz(cmn, w.kqmax[p][jc]);
    uint32_t crs = rowsum[0];
    if (s.np > 1) {
      for (int p = 0; p < s.np; ++p) cms[p] = ptxfa::ex2_of_diff(w.kqmax[p][jc], cmn);
      if (s.np == 4 && s.wide) {   // (64 values for 32 lanes: a lane has two, joined by an fma)
        crs = add_ftz(fma_ftz(cms[0], rowsum[0], mul_ftz(cms[2], rowsum[2])), fma_ftz(cms[1], rowsum[1], mul_ftz(cms[3], rowsum[3])));
      } else {
        for (int p = 0; p < s.np; ++p) rowsum[p] = mul_ftz(rowsum[p], cms[p]);
        crs = bfly_add(rowsum, s.np);
      }
    }
    if (needs_fixup || is_fixup) {
      const uint32_t meta[2] = {cmn, crs};
      runs.emplace_back(a.meta + static_cast<uint64_t>(ok32(((is_fixup ? a.gx : 0) + bx) * s.ncols + jc)) * 8,
                        std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(meta), reinterpret_cast<const uint8_t*>(meta) + 8));
    }
    if (!is_fixup && !valid(jc)) continue;
    std::vector<uint8_t> out(static_cast<size_t>(D) * 4);
    uint32_t* const val = reinterpret_cast<uint32_t*>(out.data());
    for (int d = 0; d < D; ++d) {
      uint32_t acc = 0;
      if (s.np == 1) acc = add_ftz(half_to_f32(w.vkq[0][jc][d]), 0);
      else
        for (int p = 0; p < s.np; ++p) acc = fma_ftz(cms[p], half_to_f32(w.vkq[p][jc][d]), acc);
      if (!needs_fixup && !is_fixup) acc = acc << 1 == 0 && ptxk::flush32(crs) << 1 == 0 ? 0u : Engine::div_approx_ftz(acc, crs);
      val[d] = acc;
    }
    const uint64_t da = is_fixup ? a.meta + static_cast<uint64_t>(ok32(a.gx * 2 * s.ncols + (bx * s.ncols + jc) * half)) * 8
                                 : a.dst + (doff + static_cast<uint64_t>(ok32(((jt * s.n1 + jc / 4) * a.ne02 + jc % 4) * half))) * 8;
    runs.emplace_back(da, std::move(out));
  }
  return true;
}

inline bool flash_block(const MemoryManager& mem, const FlashArgs& a, const FlashShape& s, int level, int64_t bx, FlashWork& w, ptxfa::MmaReads& rd, Runs& runs) {
  const int64_t r1 = a.iter_k * a.iter_j, r2 = r1 * a.groups, r3 = r2 * a.ne12;
  const int64_t kbc0 = a.total * bx / a.gx, stop = a.total * (bx + 1) / a.gx;
  int64_t kbc = kbc0, rem = kbc0 % a.iter_k, first = kbc0;
  if (rem) first = ((kbc0 - rem + 1) * a.gx - 1) / a.total * a.total / a.gx;   // where the block began that the column began in
  while (kbc < stop) {
    const int64_t len = std::min(a.iter_k - rem, stop - kbc);
    const bool whole = rem + (stop - kbc) >= a.iter_k;
    const int64_t seq = kbc / r3, kvh = kbc % r3 / r2, g = kbc % r2 / r1, jt = kbc % r1 / a.iter_k;
    int64_t kmax = a.iter_k;
    if (a.kvmax) {
      const uint64_t ka = a.kvmax + static_cast<uint64_t>(seq * a.iter_j + jt) * 4;
      int32_t v;
      if ((ka & 3) || !ptxkp::load_split(mem, ka, &v, 4, 4)) return false;
      rd.kvmax.add(ka, 4);
      if (v < 0) throw Refuse{};
      kmax = v / s.nb;
    }
    const int64_t start = s.deep == 8 ? rem : (kbc - first) % a.iter_k, end = start + len;   // (sm_75: from the first tile up, no wrap)
    const int64_t n1 = std::min(end, kmax) - start, n2 = std::min(end - a.iter_k, kmax);
    const int64_t n = std::max<int64_t>(std::max<int64_t>(n1, 0) + std::max<int64_t>(n2, 0), 1);
    if (!flash_tile(mem, a, s, level, bx, seq, kvh, g, jt, n1 < 1 && n2 > 0 ? 0 : start, n, kmax, whole && rem != 0, !whole, w, rd, runs)) return false;
    kbc += len, rem = 0, first = kbc0;
  }
  return true;
}

inline Took flash_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                         const FlashInstance& in, bool deep8, unsigned nthreads, Runs& runs, std::string& key) {
  static constexpr uint32_t sizes[39] = {8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4, 12, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8, 4, 4, 8, 4, 4, 4, 4, 8, 8, 40};
  if (!param_sizes_are(fn, args, sizes)) return VGPU_O40_SHAPE();
  if (eff.block != std::array<uint32_t, 3>{32, in.wide_block ? 8u : 4u, 1} || eff.cluster[0] > 1 || eff.grid[1] != 1 || eff.grid[2] != 1) return VGPU_O40_SHAPE();
  const int level = isa();
  if (level < 2 || !__builtin_cpu_supports("f16c") || !vgpu::mufu::enabled() || !vgpu::exec::tc86::turbo_cpu() ||
      g_directed_rounding.load(std::memory_order_relaxed) != 0)
    return VGPU_O40_SHAPE();
  const FlashShape s(in, deep8);
  const auto s32 = [&](size_t i, size_t off = 0) { return static_cast<int64_t>(static_cast<int32_t>(u32_at(args, i, off))); };
  FlashArgs a;
  a.Q = u64_at(args, 0), a.K = u64_at(args, 1), a.V = u64_at(args, 2), a.mask = u64_at(args, 3), a.kvmax = u64_at(args, 5);
  a.dst = u64_at(args, 7), a.meta = u64_at(args, 8), a.scale = u32_at(args, 9);
  if (u64_at(args, 4) || u64_at(args, 6) || !a.mask) return VGPU_O40_SHAPE();   // sinks, a KV cell list
  a.ne01_mp = u32_at(args, 16), a.ne01_l = u32_at(args, 16, 4), a.ne01 = s32(16, 8);
  a.ne02 = s32(17), a.ne03 = s32(18), a.nb01 = s32(19), a.nb02 = s32(20), a.nb03 = s32(21);
  const int64_t ne11 = s32(23);
  a.ne12 = s32(24), a.nb11 = s32(26), a.nb12 = s32(27), a.nb13 = i64_at(args, 28), a.nb21 = s32(29), a.nb22 = s32(30), a.nb23 = i64_at(args, 31);
  a.ne32 = s32(33), a.ne33 = s32(34), a.nb31 = s32(35), a.nb32 = i64_at(args, 36), a.nb33 = i64_at(args, 37), a.gx = eff.grid[0];
  if (a.ne01 < 1 || a.ne02 < 1 || a.ne03 < 1 || ne11 < 1 || a.ne12 < 1 || a.ne32 < 1 || a.ne33 < 1 || a.gx < 1 || a.ne02 % a.ne12) return VGPU_O40_SHAPE();
  if (!small64({a.nb01, a.nb02, a.nb03, a.nb11, a.nb12, a.nb13, a.nb21, a.nb22, a.nb23, a.nb31, a.nb32, a.nb33})) return VGPU_O40_SHAPE();
  a.gqa = a.ne02 / a.ne12, a.groups = (a.gqa + 3) / 4;
  a.iter_k = (ne11 + s.nb - 1) / s.nb, a.iter_j = (a.ne01 + s.n1 - 1) / s.n1;
  if (static_cast<unsigned __int128>(a.iter_k) * static_cast<uint64_t>(a.iter_j) * static_cast<uint64_t>(a.groups) * static_cast<uint64_t>(a.ne12) *
              static_cast<uint64_t>(a.ne03) >= INT32_MAX || a.ne03 > (1 << 16) || a.gx > (1 << 16) || ne11 > (1 << 24))
    return VGPU_O40_SHAPE();
  a.total = a.iter_k * a.iter_j * a.groups * a.ne12 * a.ne03;
  char k[200];
  std::snprintf(k, sizeof k, "mma<%d,%d,4>%s grid=%lld ne01=%lld ne02=%lld ne03=%lld ne12=%lld iter_k=%lld kvmax=%d", s.D, s.n1, deep8 ? " k8" : "", (long long)a.gx, (long long)a.ne01,
                (long long)a.ne02, (long long)a.ne03, (long long)a.ne12, (long long)a.iter_k, a.kvmax != 0);
  key = k;
  const uint64_t blocks = eff.grid[0];
  std::vector<Runs> outs(blocks);
  const unsigned threads = static_cast<unsigned>(std::min<uint64_t>(std::max(1u, nthreads), blocks));
  std::vector<ptxfa::MmaReads> reads(threads);
  std::atomic<uint64_t> next{0};
  std::atomic<int> failed{0};   // 1 shape, 2 memory
  const auto body = [&](unsigned wi) {
    try {
      static thread_local std::unique_ptr<FlashWork> w;
      if (!w) w = std::make_unique<FlashWork>();
      for (;;) {
        const uint64_t b = next.fetch_add(1, std::memory_order_relaxed);
        if (b >= blocks || failed.load(std::memory_order_relaxed)) return;
        if (!flash_block(mem, a, s, level, static_cast<int64_t>(b), *w, reads[wi], outs[b])) return void(failed.store(2));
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
  ptxfa::MmaReads all;
  for (const ptxfa::MmaReads& r : reads) all.join(r);
  for (auto& o : outs)
    for (auto& run : o) {
      if (run.first & 7) return VGPU_O40_MEMORY();
      runs.push_back(std::move(run));
    }
  if (any_overlap(runs, {&all.q, &all.k, &all.v, &all.mask, &all.kvmax})) return VGPU_O40_SHAPE();
  return Took::Yes;
}
