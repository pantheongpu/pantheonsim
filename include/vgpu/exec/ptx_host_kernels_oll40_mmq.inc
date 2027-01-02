// Turbo (patch 0228, docs/cpuollama-r38.md): llama.cpp's prompt product over K-quant weights as host code. Included by
// ptx_host_kernels_oll40.inc inside namespace ptxo40, whose switches, checks and rules it follows.
//
//   mul_mat_q<Q4_K | Q6_K, X, need_check = false, 30, fused, tiled>   (mmq.cuh, Ollama v0.40.21), X = the columns of a tile, 8 .. 128
//
// Two launches of one product. "Stream-k" (fused = tiled = 0): the grid is nsm blocks, block b takes the superblocks [b T / nsm, (b + 1) T / nsm)
// of the whole product (T = row tiles x superblocks a row x channels x samples x column tiles), so a tile may be split between blocks: a
// segment that reaches the end of its tile stores to dst, the last, partial segment of a block stores its 128 x X sums at b in the fixup
// buffer, for mul_mat_q_stream_k_fixup (the interpreter's still). Tiled (fused or tiled): block (tx, ty, z) is one whole tile. The fused form's 128 rows
// are 64 of the matrix and 64 of the gate (eight and eight in turn), and it stores the 64 activations.
//
// (patch 0248) Mixture of experts (either launch, ids and a table of tiles given): tile tx is the table's entry: expert wt and columns [lo, hi) of y, whose
// results go to the columns ids[lo .. hi) of dst; the channel's and sample's shares of the offsets into y and dst are then not added. An empty tile stores nothing, not even a partial result.
//
// SAME BITS. For row i, column j, over the superblocks kb of the segment in rising order from sum = +0, s = 0..7 the sub-blocks of 32 values:
//   Q4_K   sum = fma.ftz(mul.ftz(f32(dx), f32(dy)), float(C), sum); sum = fma.ftz(f32(mx), f32(my), sum), with dx = d * scale[s] and
//          mx = -dmin * min[s] rounded to f16 (mul.f16x2), {dy, my} the y sub-block's f16 pair, C the exact dot product of the 32 pairs
//   Q6_K   per half (s = 0..3, 4..7): t = +0; t = fma.ftz(dy, float(C0 * scale[2s] + C1 * scale[2s + 1]), t) over its four s, C0 and C1 the
//          dot products of 16 pairs of (weight - 32) and y; then sum = fma.ftz(t, f32(d), sum)
// The wide paths do the same operations sixteen (eight) columns at a time; the integers by any method. No operation can make a subnormal
// (as in ptx_host_kernels_oll40.inc's head: every f16 is a multiple of 2^-24), so .ftz never acts; a NaN stays and is made canonical at the end.

struct MmqInstance {
  int type;
  uint32_t X;
  bool fused, tiled;
  uint64_t print;
};
// Canonical prints of the library's sm_86 PTX.
constexpr MmqInstance kMmqInstances[] = {
    {kQ4K, 8, false, false, 0x8a88303ab1693412ull}, {kQ4K, 8, false, true, 0x24ab53ed97342667ull},
    {kQ4K, 8, true, false, 0x1fe0600e3ec2052bull}, {kQ4K, 8, true, true, 0x1fe0600e3ec2052bull},
    {kQ4K, 16, false, false, 0xfaab5875172a61d0ull}, {kQ4K, 16, false, true, 0xde2d1596820b0009ull},
    {kQ4K, 16, true, false, 0xf76c2467f4a6a1ecull}, {kQ4K, 16, true, true, 0xf76c2467f4a6a1ecull},
    {kQ4K, 24, false, false, 0x3bb6384557ee126bull}, {kQ4K, 24, false, true, 0xd8f3d0d7047fef34ull},
    {kQ4K, 24, true, false, 0x497100d10fac1e4eull}, {kQ4K, 24, true, true, 0x497100d10fac1e4eull},
    {kQ4K, 32, false, false, 0xf82ba3dce359053cull}, {kQ4K, 32, false, true, 0xe1f8b985adb23246ull},
    {kQ4K, 32, true, false, 0xff9744496c31f03aull}, {kQ4K, 32, true, true, 0xff9744496c31f03aull},
    {kQ4K, 40, false, false, 0x29beaf6c5115f167ull}, {kQ4K, 40, false, true, 0x771acf2020808f8aull},
    {kQ4K, 40, true, false, 0xd51f2cb99d410290ull}, {kQ4K, 40, true, true, 0xd51f2cb99d410290ull},
    {kQ4K, 48, false, false, 0x5cc3a8d30c08735cull}, {kQ4K, 48, false, true, 0xa57498fe178a75c1ull},
    {kQ4K, 48, true, false, 0xc04a1e45a82a8648ull}, {kQ4K, 48, true, true, 0xc04a1e45a82a8648ull},
    {kQ4K, 64, false, false, 0x754d3d9de22d0e14ull}, {kQ4K, 64, false, true, 0xda973313205a2cd1ull},
    {kQ4K, 64, true, false, 0xfd38585a2e19c651ull}, {kQ4K, 64, true, true, 0xfd38585a2e19c651ull},
    {kQ4K, 80, false, false, 0x1bd59bbd9a3d555full}, {kQ4K, 80, false, true, 0x0351475be5d19ac3ull},
    {kQ4K, 80, true, false, 0x242d33780ce42ffeull}, {kQ4K, 80, true, true, 0x242d33780ce42ffeull},
    {kQ4K, 96, false, false, 0xfd76e260d3fa5b8dull}, {kQ4K, 96, false, true, 0x9768646f37ed4c85ull},
    {kQ4K, 96, true, false, 0xdb001725aa479bdfull}, {kQ4K, 96, true, true, 0xdb001725aa479bdfull},
    {kQ4K, 112, false, false, 0x3396718847d9e9dbull}, {kQ4K, 112, false, true, 0x98dd110864fc089eull},
    {kQ4K, 112, true, false, 0x5af768db0458d8c1ull}, {kQ4K, 112, true, true, 0x5af768db0458d8c1ull},
    {kQ4K, 128, false, false, 0xfc2e24cd86496f1full}, {kQ4K, 128, false, true, 0xf4552e324b21c5a3ull},
    {kQ4K, 128, true, false, 0x16fd409c8f0aa4fbull}, {kQ4K, 128, true, true, 0x16fd409c8f0aa4fbull},
    {kQ6K, 8, false, false, 0xbb799a4d1b8c5703ull}, {kQ6K, 8, false, true, 0x66ae3b05f501d64bull},
    {kQ6K, 8, true, false, 0x6733b9498560743full}, {kQ6K, 8, true, true, 0x6733b9498560743full},
    {kQ6K, 16, false, false, 0xef98c0b913182ad9ull}, {kQ6K, 16, false, true, 0xd5f98ed90dd39aafull},
    {kQ6K, 16, true, false, 0xcdfc9935c285de0full}, {kQ6K, 16, true, true, 0xcdfc9935c285de0full},
    {kQ6K, 24, false, false, 0x55d8ecdb56118db6ull}, {kQ6K, 24, false, true, 0xa16ef3ac3bfe1cedull},
    {kQ6K, 24, true, false, 0x1f320e1a04751fe5ull}, {kQ6K, 24, true, true, 0x1f320e1a04751fe5ull},
    {kQ6K, 32, false, false, 0x44177eac372cd043ull}, {kQ6K, 32, false, true, 0x5090dc4516eb65cdull},
    {kQ6K, 32, true, false, 0xaf9586cd669b63d9ull}, {kQ6K, 32, true, true, 0xaf9586cd669b63d9ull},
    {kQ6K, 40, false, false, 0x18f83cb26214caebull}, {kQ6K, 40, false, true, 0x35a63f0c80de86f6ull},
    {kQ6K, 40, true, false, 0x8426cdd732c82efdull}, {kQ6K, 40, true, true, 0x8426cdd732c82efdull},
    {kQ6K, 48, false, false, 0xab21bc1d48b5cf04ull}, {kQ6K, 48, false, true, 0x507bf50cc52764f2ull},
    {kQ6K, 48, true, false, 0x7ad5abf513c3c68eull}, {kQ6K, 48, true, true, 0x7ad5abf513c3c68eull},
    {kQ6K, 64, false, false, 0x50b5e8cd3cfb38c5ull}, {kQ6K, 64, false, true, 0x0db9e6386357f99bull},
    {kQ6K, 64, true, false, 0x7511b155dc2cf21cull}, {kQ6K, 64, true, true, 0x7511b155dc2cf21cull},
    {kQ6K, 80, false, false, 0xab06dfbec68f7829ull}, {kQ6K, 80, false, true, 0xf0f570643a95247cull},
    {kQ6K, 80, true, false, 0x8044337671b4983cull}, {kQ6K, 80, true, true, 0x8044337671b4983cull},
    {kQ6K, 96, false, false, 0x9334e5b9aa07efa3ull}, {kQ6K, 96, false, true, 0x8250bcf59c433d7cull},
    {kQ6K, 96, true, false, 0x81b1f40a82001546ull}, {kQ6K, 96, true, true, 0x81b1f40a82001546ull},
    {kQ6K, 112, false, false, 0x1dbd9530d214ef5dull}, {kQ6K, 112, false, true, 0x32e2b20fc9ae3dc3ull},
    {kQ6K, 112, true, false, 0x396f7d2ca9ec39e7ull}, {kQ6K, 112, true, true, 0x396f7d2ca9ec39e7ull},
    {kQ6K, 128, false, false, 0x7a81a45c664e9692ull}, {kQ6K, 128, false, true, 0x1a7c4a8cf9943fa2ull},
    {kQ6K, 128, true, false, 0x5c87c000c36ef129ull}, {kQ6K, 128, true, true, 0x5c87c000c36ef129ull},
};
constexpr char kMmqTail40[] = "EEvPKcS3_PKiS5_PK25ggml_cuda_mm_id_tile_specPfS9_PKf11ggml_glu_opfSB_SB_5uint3iiiiiSD_SD_iiiSD_SD_iiiSD_";
inline const MmqInstance* mmq_instance(const std::string& n) {
  static const std::unordered_map<std::string, const MmqInstance*> by_name = [] {
    std::unordered_map<std::string, const MmqInstance*> m;
    for (const MmqInstance& f : kMmqInstances)
      m.emplace("_Z9mul_mat_qIL9ggml_type" + std::to_string(f.type) + "ELi" + std::to_string(f.X) + "ELb0EL9ggml_prec30ELb" + (f.fused ? "1" : "0") + "ELb" +
                    (f.tiled ? "1" : "0") + kMmqTail40,
                &f);
    return m;
  }();
  const auto it = by_name.find(n);
  return it == by_name.end() ? nullptr : it->second;
}

// The y of one column tile, over every superblock of a row: the 256 bytes a column has of a superblock as 64 words, word w of the 16
// columns of group g side by side at q[g][w]. (Columns past X are zero.)
struct YTile {
  uint32_t groups = 0;
  // Q6_K keeps its y scales as f32: below 2^-70 a sum could be subnormal, and .ftz would act: such a tile takes the scalar path.
  std::atomic<bool> tiny{false};
  struct alignas(64) Block {
    int32_t q[64][16];
    float d[8][16];                 // the sub-block's scale
    union {
      float m[8][16];               // Q4_K: its sum times its scale, as the program stored it
      int32_t s32[16][16];          // Q6_K: 32 sum(y) of every 16 values
    };
  };
  std::vector<Block> b;             // [kb * groups + g]
};
inline bool tiny_scale(uint32_t f) { return (f & 0x7FFFFFFFu) != 0 && (f & 0x7FFFFFFFu) < 0x1C800000u; }   // 0 < |f| < 2^-70
inline bool ytile_fill(int type, const uint8_t* half0, const uint8_t* half1, uint32_t X, YTile::Block* out) {
  // half0, half1: the tile's X columns of 36 words, for values 0..127 and 128..255 of the superblock; true: a tiny scale among them
  bool tiny = false;
  for (uint32_t g = 0; g * 16 < X; ++g) {
    YTile::Block& o = out[g];
    std::memset(static_cast<void*>(&o), 0, sizeof o);
    for (uint32_t c = 0; c < 16 && g * 16 + c < X; ++c)
      for (uint32_t h = 0; h < 2; ++h) {
        const uint8_t* const p = (h ? half1 : half0) + size_t{g * 16 + c} * 144;
        for (uint32_t w = 0; w < 32; ++w) std::memcpy(&o.q[32 * h + w][c], p + 16 + 4 * w, 4);
        for (uint32_t s = 0; s < 4; ++s) {
          if (type == kQ4K) {
            uint16_t f[2];
            std::memcpy(f, p + 4 * s, 4);
            o.d[4 * h + s][c] = std::bit_cast<float>(half_to_f32(f[0]));
            o.m[4 * h + s][c] = std::bit_cast<float>(half_to_f32(f[1]));
          } else {
            uint32_t f;
            std::memcpy(&f, p + 4 * s, 4);
            f = ptxk::flush32(f);   // (used only by .ftz operations)
            tiny |= tiny_scale(f);
            o.d[4 * h + s][c] = std::bit_cast<float>(f);
          }
        }
        if (type == kQ6K)
          for (uint32_t s = 0; s < 8; ++s) {
            int32_t t = 0;
            for (uint32_t k = 0; k < 16; ++k) t += static_cast<int8_t>(p[16 + 16 * s + k]);
            o.s32[8 * h + s][c] = 32 * t;
          }
      }
  }
  return tiny;
}

// One weight superblock as 256 unsigned bytes in the order of the values, and its scales.
struct alignas(64) XSuper {
  uint8_t q[256];
  float d[8], m[8];     // Q4_K: f32 of the f16 products d * scale, -dmin * min
  int32_t sc[16];       // Q6_K
  float df;             // Q6_K: d
};
inline uint32_t half_product(uint32_t h, uint32_t n) {   // cvt.f32.f16(mul.f16(h, cvt.rn.f16.s32(n))), n < 64
  return half_to_f32(static_cast<uint16_t>(Engine::cvt_rn_f16(std::bit_cast<uint32_t>(std::bit_cast<float>(half_to_f32(h)) * static_cast<float>(n)))));
}
inline void xsuper_scalar(int type, const uint8_t* x, XSuper& o) {
  if (type == kQ4K) {
    uint16_t h[2];
    std::memcpy(h, x, 4);
    uint32_t sc[4];
    q4k_scales(x, sc);
    uint8_t s[16];
    std::memcpy(s, sc, 16);
    for (uint32_t i = 0; i < 8; ++i) {
      o.d[i] = std::bit_cast<float>(half_product(h[0], s[i]));
      o.m[i] = std::bit_cast<float>(half_product(h[1] ^ 0x8000u, s[8 + i]));
    }
    for (uint32_t v = 0; v < 4; ++v)
      for (uint32_t k = 0; k < 32; ++k) {
        const uint8_t b = x[16 + 32 * v + k];
        o.q[64 * v + k] = b & 15, o.q[64 * v + 32 + k] = b >> 4;
      }
  } else {
    uint16_t h;
    std::memcpy(&h, x + 208, 2);
    o.df = std::bit_cast<float>(half_to_f32(h));
    for (uint32_t i = 0; i < 16; ++i) o.sc[i] = static_cast<int8_t>(x[192 + i]);
    for (uint32_t j = 0; j < 2; ++j)
      for (uint32_t k = 0; k < 32; ++k) {
        const uint8_t a = x[64 * j + k], b = x[64 * j + 32 + k], t = x[128 + 32 * j + k];
        uint8_t* const q = o.q + 128 * j + k;
        q[0] = static_cast<uint8_t>((a & 15) | ((t & 3) << 4)), q[32] = static_cast<uint8_t>((b & 15) | (((t >> 2) & 3) << 4));
        q[64] = static_cast<uint8_t>((a >> 4) | (((t >> 4) & 3) << 4)), q[96] = static_cast<uint8_t>((b >> 4) | (((t >> 6) & 3) << 4));
      }
  }
}

// sum[g][0..15] of one row over superblocks [k0, k1): x the row's superblocks from k0 on, y the tile's blocks from k0 on.
inline void mmq_row_scalar(int type, const uint8_t* x, const YTile::Block* y, uint32_t groups, uint32_t nkb, float* sum) {
  const auto fb = [](float f) { return std::bit_cast<uint32_t>(f); };
  const auto fi = [](int32_t v) { return std::bit_cast<uint32_t>(static_cast<float>(v)); };
  XSuper xs;
  for (uint32_t kb = 0; kb < nkb; ++kb, x += type_bytes(type), y += groups) {
    xsuper_scalar(type, x, xs);
    for (uint32_t g = 0; g < groups; ++g)
      for (uint32_t c = 0; c < 16; ++c) {
        uint32_t a = fb(sum[16 * g + c]), t = 0;
        const auto dot = [&](uint32_t from, uint32_t words) {
          int32_t v = 0;
          for (uint32_t w = from; w < from + words; ++w) {
            int8_t b[4];
            std::memcpy(b, &y[g].q[w][c], 4);
            for (uint32_t k = 0; k < 4; ++k) v += static_cast<int32_t>(xs.q[4 * w + k]) * b[k];
          }
          return v;
        };
        for (uint32_t s = 0; s < 8; ++s) {
          if (type == kQ4K) {
            a = fma_ftz(mul_ftz(fb(xs.d[s]), fb(y[g].d[s][c])), fi(dot(8 * s, 8)), a);
            a = fma_ftz(fb(xs.m[s]), fb(y[g].m[s][c]), a);
          } else {
            const uint32_t v = static_cast<uint32_t>(xs.sc[2 * s]) * static_cast<uint32_t>(dot(8 * s, 4) - y[g].s32[2 * s][c]) +
                               static_cast<uint32_t>(xs.sc[2 * s + 1]) * static_cast<uint32_t>(dot(8 * s + 4, 4) - y[g].s32[2 * s + 1][c]);
            t = fma_ftz(fb(y[g].d[s][c]), fi(static_cast<int32_t>(v)), s & 3 ? t : 0);
            if ((s & 3) == 3) a = fma_ftz(t, fb(xs.df), a);
          }
        }
        sum[16 * g + c] = std::bit_cast<float>(a);
      }
  }
}

#if defined(__x86_64__) && defined(__GNUC__)
VGPU_O40_AVX2 inline __m256i ld256(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }
VGPU_O40_AVX2 inline __m256 half_products(uint16_t h, __m128i n) {   // half_product of the eight low bytes of n
  // (the products of an f16 and an integer below 64 are exact in f32, so the f16 rounding is the one rounding of mul.f16)
  const __m256 p = _mm256_mul_ps(_mm256_set1_ps(_cvtsh_ss(h)), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(n)));
  return _mm256_cvtph_ps(_mm256_cvtps_ph(p, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}
VGPU_O40_AVX2 inline __m256i dot8_avx2(const int32_t* w, const YTile::Block& y, uint32_t c, uint32_t from, uint32_t words) {
  __m256i v = _mm256_setzero_si256();
  for (uint32_t i = from; i < from + words; ++i)
    v = _mm256_add_epi32(v, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi32(w[i]), ld256(&y.q[i][c])), _mm256_set1_epi16(1)));
  return v;
}
VGPU_O40_AVX2 inline void xsuper_avx2(int type, const uint8_t* x, XSuper& o) {
  const __m256i nib = _mm256_set1_epi8(15), top = _mm256_set1_epi8(0x30);
  if (type == kQ4K) {
    uint16_t h[2];
    std::memcpy(h, x, 4);
    uint32_t sc[4];
    q4k_scales(x, sc);
    const __m128i s = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sc));
    _mm256_storeu_ps(o.d, half_products(h[0], s));
    _mm256_storeu_ps(o.m, half_products(static_cast<uint16_t>(h[1] ^ 0x8000u), _mm_srli_si128(s, 8)));
    for (uint32_t v = 0; v < 4; ++v) {
      const __m256i b = ld256(x + 16 + 32 * v);
      _mm256_store_si256(reinterpret_cast<__m256i*>(o.q + 64 * v), _mm256_and_si256(b, nib));
      _mm256_store_si256(reinterpret_cast<__m256i*>(o.q + 64 * v + 32), _mm256_and_si256(_mm256_srli_epi16(b, 4), nib));
    }
  } else {
    uint16_t h;
    std::memcpy(&h, x + 208, 2);
    o.df = _cvtsh_ss(h);
    _mm256_store_si256(reinterpret_cast<__m256i*>(o.sc), _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(x + 192))));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(o.sc + 8), _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(x + 200))));
    for (uint32_t j = 0; j < 2; ++j) {
      const __m256i a = ld256(x + 64 * j), b = ld256(x + 64 * j + 32), t = ld256(x + 128 + 32 * j);
      _mm256_store_si256(reinterpret_cast<__m256i*>(o.q + 128 * j), _mm256_or_si256(_mm256_and_si256(a, nib), _mm256_and_si256(_mm256_slli_epi16(t, 4), top)));
      _mm256_store_si256(reinterpret_cast<__m256i*>(o.q + 128 * j + 32), _mm256_or_si256(_mm256_and_si256(b, nib), _mm256_and_si256(_mm256_slli_epi16(t, 2), top)));
      _mm256_store_si256(reinterpret_cast<__m256i*>(o.q + 128 * j + 64), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), nib), _mm256_and_si256(t, top)));
      _mm256_store_si256(reinterpret_cast<__m256i*>(o.q + 128 * j + 96), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), nib), _mm256_and_si256(_mm256_srli_epi16(t, 2), top)));
    }
  }
}

VGPU_O40_AVX2 inline void mmq_row_avx2(int type, const uint8_t* x, const YTile::Block* y, uint32_t groups, uint32_t nkb, float* sum) {
  XSuper xs;
  for (uint32_t kb = 0; kb < nkb; ++kb, x += type_bytes(type), y += groups) {
    xsuper_avx2(type, x, xs);
    int32_t w[64];
    std::memcpy(w, xs.q, 256);
    for (uint32_t g = 0; g < groups; ++g)
      for (uint32_t c = 0; c < 16; c += 8) {
        const YTile::Block& yb = y[g];
        __m256 a = _mm256_loadu_ps(sum + 16 * g + c), t = _mm256_setzero_ps();
        for (uint32_t s = 0; s < 8; ++s) {
          const __m256 dy = _mm256_load_ps(&yb.d[s][c]);
          if (type == kQ4K) {
            a = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(xs.d[s]), dy), _mm256_cvtepi32_ps(dot8_avx2(w, yb, c, 8 * s, 8)), a);
            a = _mm256_fmadd_ps(_mm256_set1_ps(xs.m[s]), _mm256_load_ps(&yb.m[s][c]), a);
          } else {
            const __m256i c0 = _mm256_sub_epi32(dot8_avx2(w, yb, c, 8 * s, 4), _mm256_load_si256(reinterpret_cast<const __m256i*>(&yb.s32[2 * s][c])));
            const __m256i c1 = _mm256_sub_epi32(dot8_avx2(w, yb, c, 8 * s + 4, 4), _mm256_load_si256(reinterpret_cast<const __m256i*>(&yb.s32[2 * s + 1][c])));
            const __m256i v = _mm256_add_epi32(_mm256_mullo_epi32(c0, _mm256_set1_epi32(xs.sc[2 * s])), _mm256_mullo_epi32(c1, _mm256_set1_epi32(xs.sc[2 * s + 1])));
            t = _mm256_fmadd_ps(dy, _mm256_cvtepi32_ps(v), s & 3 ? t : _mm256_setzero_ps());
            if ((s & 3) == 3) a = _mm256_fmadd_ps(t, _mm256_set1_ps(xs.df), a);
          }
        }
        _mm256_storeu_ps(sum + 16 * g + c, a);
      }
  }
}

// G groups of 16 columns and one row; every group's dot product is a chain of its own.
template <uint32_t G>
VGPU_O40_AVX512 inline void mmq_row_avx512(int type, const uint8_t* x, const YTile::Block* y, uint32_t nkb, float* sum) {
  __m512 a[G], t[G];
  for (uint32_t g = 0; g < G; ++g) a[g] = _mm512_loadu_ps(sum + 16 * g), t[g] = _mm512_setzero_ps();
  XSuper xs;
  const uint32_t bs = type_bytes(type);
  for (uint32_t kb = 0; kb < nkb; ++kb, x += bs, y += G) {
    _mm_prefetch(reinterpret_cast<const char*>(x + 4 * bs), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(x + 4 * bs + 64), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(x + 4 * bs + 128), _MM_HINT_T0);
    xsuper_avx2(type, x, xs);
    const int32_t* const w = reinterpret_cast<const int32_t*>(xs.q);
    if (type == kQ4K) {
      for (uint32_t s = 0; s < 8; ++s) {
        __m512i c[G];
        for (uint32_t g = 0; g < G; ++g) c[g] = _mm512_setzero_si512();
        for (uint32_t k = 8 * s; k < 8 * s + 8; ++k) {
          const __m512i q = _mm512_set1_epi32(w[k]);
          for (uint32_t g = 0; g < G; ++g) c[g] = _mm512_dpbusd_epi32(c[g], q, _mm512_load_si512(y[g].q[k]));
        }
        const __m512 dx = _mm512_set1_ps(xs.d[s]), mx = _mm512_set1_ps(xs.m[s]);
        for (uint32_t g = 0; g < G; ++g) {
          a[g] = _mm512_fmadd_ps(_mm512_mul_ps(dx, _mm512_load_ps(y[g].d[s])), _mm512_cvtepi32_ps(c[g]), a[g]);
          a[g] = _mm512_fmadd_ps(mx, _mm512_load_ps(y[g].m[s]), a[g]);
        }
      }
    } else {
      const __m512 d = _mm512_set1_ps(xs.df);
      for (uint32_t s = 0; s < 8; ++s) {
        __m512i c0[G], c1[G];
        for (uint32_t g = 0; g < G; ++g) c0[g] = c1[g] = _mm512_setzero_si512();
        for (uint32_t k = 8 * s; k < 8 * s + 4; ++k) {
          const __m512i q0 = _mm512_set1_epi32(w[k]), q1 = _mm512_set1_epi32(w[k + 4]);
          for (uint32_t g = 0; g < G; ++g) {
            c0[g] = _mm512_dpbusd_epi32(c0[g], q0, _mm512_load_si512(y[g].q[k]));
            c1[g] = _mm512_dpbusd_epi32(c1[g], q1, _mm512_load_si512(y[g].q[k + 4]));
          }
        }
        const __m512i s0 = _mm512_set1_epi32(xs.sc[2 * s]), s1 = _mm512_set1_epi32(xs.sc[2 * s + 1]);
        for (uint32_t g = 0; g < G; ++g) {
          const __m512i v = _mm512_add_epi32(_mm512_mullo_epi32(_mm512_sub_epi32(c0[g], _mm512_load_si512(y[g].s32[2 * s])), s0),
                                             _mm512_mullo_epi32(_mm512_sub_epi32(c1[g], _mm512_load_si512(y[g].s32[2 * s + 1])), s1));
          t[g] = _mm512_fmadd_ps(_mm512_load_ps(y[g].d[s]), _mm512_cvtepi32_ps(v), s & 3 ? t[g] : _mm512_setzero_ps());
          if ((s & 3) == 3) a[g] = _mm512_fmadd_ps(t[g], d, a[g]);
        }
      }
    }
  }
  for (uint32_t g = 0; g < G; ++g) _mm512_storeu_ps(sum + 16 * g, a[g]);
}
#endif

inline void mmq_row(int type, int level, const uint8_t* x, const YTile::Block* y, uint32_t groups, uint32_t nkb, float* sum) {
#if defined(__x86_64__) && defined(__GNUC__)
  if (level == 5) switch (groups) {
      case 1: return mmq_row_avx512<1>(type, x, y, nkb, sum);
      case 2: return mmq_row_avx512<2>(type, x, y, nkb, sum);
      case 3: return mmq_row_avx512<3>(type, x, y, nkb, sum);
      case 4: return mmq_row_avx512<4>(type, x, y, nkb, sum);
      case 5: return mmq_row_avx512<5>(type, x, y, nkb, sum);
      case 6: return mmq_row_avx512<6>(type, x, y, nkb, sum);
      case 7: return mmq_row_avx512<7>(type, x, y, nkb, sum);
      case 8: return mmq_row_avx512<8>(type, x, y, nkb, sum);
    }
  if (level >= 2) return mmq_row_avx2(type, x, y, groups, nkb, sum);
#endif
  mmq_row_scalar(type, x, y, groups, nkb, sum);
}

inline Took mmq_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                       const MmqInstance& in, unsigned nthreads, Runs& runs, std::string& key) {
  static constexpr uint32_t sizes[29] = {8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 8, 8, 12, 4, 4, 4, 4, 4, 12, 12, 4, 4, 4, 12, 12, 4, 4, 4, 12};
  if (!param_sizes_are(fn, args, sizes)) return VGPU_O40_SHAPE();
  const uint32_t X = in.X, groups = (X + 15) / 16, bs = type_bytes(in.type);
  if (eff.block != std::array<uint32_t, 3>{32, 8, 1} || g_directed_rounding.load(std::memory_order_relaxed) != 0) return VGPU_O40_SHAPE();
  if (eff.shared_bytes < 4 * (37 * X + 128 * 76)) return VGPU_O40_SHAPE();   // (the tiles the kernel keeps there)
  const uint64_t px = u64_at(args, 0), pgate = u64_at(args, 1), py = u64_at(args, 2), pids = u64_at(args, 3), pdst = u64_at(args, 5), pfix = u64_at(args, 6);
  const uint32_t op = u32_at(args, 8), clamp = u32_at(args, 9);
  const uint64_t ptiles = pids ? u64_at(args, 4) : 0;   // (the mixture-of-experts form)
  if (pids && ((ptiles | pids) & 3 || !ptiles || added_stay_out())) return VGPU_O40_SHAPE();
  if (in.fused && (!vgpu::mufu::enabled() || (clamp & 0x7FFFFFFFu) > 0x7F800000u)) return VGPU_O40_SHAPE();
  const bool stream = !in.fused && !in.tiled;
  if ((px & 3) && in.type == kQ4K) return VGPU_O40_MEMORY();
  if ((px & 1) || (py & 3) || (pdst & 3) || (stream && (pfix & 3)) || (in.fused && (pgate & (in.type == kQ4K ? 3 : 1)))) return VGPU_O40_MEMORY();
  const uint32_t ncb = u32_at(args, 12, 8), nrows = u32_at(args, 13), ncols = u32_at(args, 14), s_row_x = u32_at(args, 15), s_col_y = u32_at(args, 16),
                 s_col_dst = u32_at(args, 17);
  const uint32_t cr[2] = {u32_at(args, 18, 0), u32_at(args, 18, 4)}, nwt[3] = {u32_at(args, 19, 0), u32_at(args, 19, 4), u32_at(args, 19, 8)};
  const uint32_t s_wt_x = u32_at(args, 20), s_wt_y = u32_at(args, 21), s_wt_dst = u32_at(args, 22);
  const uint32_t sr[2] = {u32_at(args, 23, 0), u32_at(args, 23, 4)}, nzt = u32_at(args, 24, 8);
  const uint32_t s_zt_x = u32_at(args, 25), s_zt_y = u32_at(args, 26), s_zt_dst = u32_at(args, 27), ntx = u32_at(args, 28, 8);
  for (uint32_t v : {ncb, nrows, ncols, s_row_x, s_col_y, s_col_dst, s_wt_x, s_wt_y, s_wt_dst, s_zt_x, s_zt_y, s_zt_dst, nwt[2]})
    if (v > 0x7FFFFFFFu) return VGPU_O40_SHAPE();
  if (ncb == 0 || ncb > (1u << 16) || nwt[2] == 0 || ncols == 0) return VGPU_O40_SHAPE();
  const uint32_t gx = eff.grid[0], gy = eff.grid[1], gz = eff.grid[2];
  const uint64_t blocks = uint64_t{gx} * gy * gz;
  if (blocks == 0 || blocks > (1u << 24)) return VGPU_O40_SHAPE();

  struct Segment {
    uint32_t tx, wt, zt, ty;   // the tile: columns, channel, sample, rows
    uint32_t k0, k1;
    int64_t fix;               // the block whose partial sums these are, or -1: stored to dst
    uint32_t ytile, lo, cols;  // the tile's first column and how many it has
  };
  std::vector<Segment> segs;
  if (stream) {
    if (nzt == 0 || nzt > 0x7FFFFFFFu || ntx == 0 || gy != 1 || gz != 1 || nrows == 0 || (nrows & 127)) return VGPU_O40_SHAPE();
    const uint32_t tiles_y = nrows / 128;
    const unsigned __int128 all = static_cast<unsigned __int128>(tiles_y) * ncb * nwt[2] * nzt * ntx;
    if (all > 0x7FFFFFFFu) return VGPU_O40_SHAPE();
    const uint64_t T = static_cast<uint64_t>(all);
    // (the kernel's quotients are fastdiv's: exact for every value below 2^31 with ggml's constants; those are checked here)
    const auto exact = [](const uint32_t (&f)[3], uint64_t top) {
      for (uint64_t v : {uint64_t{0}, uint64_t{f[2]} - 1, uint64_t{f[2]}, top / 2, top - 1, top})
        if (ptxk::fastdiv(static_cast<uint32_t>(v), f[0], f[1]) != v / f[2]) return false;
      return true;
    };
    const uint32_t fcb[3] = {u32_at(args, 12, 0), u32_at(args, 12, 4), ncb}, ftx[3] = {u32_at(args, 28, 0), u32_at(args, 28, 4), ntx},
                   fzt[3] = {u32_at(args, 24, 0), u32_at(args, 24, 4), nzt};
    if (!exact(fcb, T) || !exact(ftx, T / ncb) || !exact(nwt, T / ncb / ntx) || !exact(fzt, T / ncb / ntx / nwt[2])) return VGPU_O40_SHAPE();
    for (uint64_t b = 0; b < gx; ++b) {
      uint64_t kbc = T * b / gx;
      const uint64_t stop = T * (b + 1) / gx;
      while (kbc < stop) {
        Segment s;
        const uint32_t tile = ptxk::fastdiv(static_cast<uint32_t>(kbc), fcb[0], fcb[1]);
        s.k0 = static_cast<uint32_t>(kbc - uint64_t{tile} * ncb);
        s.k1 = static_cast<uint32_t>(std::min<uint64_t>(ncb, s.k0 + (stop - kbc)));
        const uint32_t q0 = ptxk::fastdiv(tile, ftx[0], ftx[1]), q1 = ptxk::fastdiv(q0, nwt[0], nwt[1]), q2 = ptxk::fastdiv(q1, fzt[0], fzt[1]);
        s.tx = tile - q0 * ntx, s.wt = q0 - q1 * nwt[2], s.zt = q1 - q2 * nzt, s.ty = q2;
        s.fix = s.k1 == ncb ? -1 : static_cast<int64_t>(b);
        segs.push_back(s);
        kbc += s.k1 - s.k0;
      }
    }
  } else {
    for (uint32_t z = 0; z < gz; ++z)
      for (uint32_t y = 0; y < gy; ++y)
        for (uint32_t x = 0; x < gx; ++x) {
          Segment s;
          s.zt = ptxk::fastdiv(z, nwt[0], nwt[1]);
          s.wt = z - s.zt * nwt[2];
          s.tx = x, s.ty = y, s.k0 = 0, s.k1 = ncb, s.fix = -1;
          segs.push_back(s);
        }
  }
  if (segs.empty()) return VGPU_O40_SHAPE();
  Range r_ids, r_tiles;
  std::vector<uint32_t> ids;
  if (pids) {
    const uint32_t nt = stream ? ntx : gx;
    if (nt > (1u << 20)) return VGPU_O40_SHAPE();
    std::vector<std::array<uint32_t, 4>> spec(nt);   // {expert, lo, hi, -}
    if (!ptxkp::load_split(mem, ptiles, spec.data(), uint64_t{nt} * 16, 4)) return VGPU_O40_MEMORY();
    uint32_t top = 0;
    for (const auto& t : spec) {
      if (t[0] > (1u << 20) || t[1] > t[2] || t[2] - t[1] > X || t[2] > (1u << 24)) return VGPU_O40_SHAPE();
      top = std::max(top, t[2]);
    }
    ids.resize(top);
    if (!ptxkp::load_split(mem, pids, ids.data(), uint64_t{top} * 4, 4)) return VGPU_O40_MEMORY();
    for (uint32_t v : ids)
      if (uint64_t{v} * s_col_dst > 0x7FFFFFFFu) return VGPU_O40_SHAPE();
    r_ids.add(pids, uint64_t{top} * 4), r_tiles.add(ptiles, uint64_t{nt} * 16);
    for (Segment& s : segs) {
      const auto& t = spec[s.tx];
      s.wt = t[0], s.lo = t[1], s.cols = t[2] - t[1];
    }
    segs.erase(std::remove_if(segs.begin(), segs.end(), [](const Segment& s) { return s.cols == 0; }), segs.end());   // (the kernel stores nothing for these)
    if (segs.empty()) return VGPU_O40_SHAPE();
  } else {
    for (Segment& s : segs) {
      const uint64_t first = uint64_t{s.tx} * X;
      s.cols = first >= ncols ? 0 : static_cast<uint32_t>(std::min<uint64_t>(X, ncols - first));
      s.lo = static_cast<uint32_t>(first);
    }
  }

  // addresses, with every 32-bit sum the kernel makes far from wrapping
  constexpr uint64_t kMax = 0x7FFFFFFFu;
  const uint32_t tile_rows = in.fused ? 64 : 128;
  const auto x_sb = [&](const Segment& s) {
    return uint64_t{s.ty} * tile_rows * s_row_x + uint64_t{ptxk::fastdiv(s.zt, sr[0], sr[1])} * s_zt_x + uint64_t{ptxk::fastdiv(s.wt, cr[0], cr[1])} * s_wt_x;
  };
  const auto y_word = [&](const Segment& s) { return uint64_t{s.lo} * 36 + (pids ? 0 : uint64_t{s.wt} * s_wt_y + uint64_t{s.zt} * s_zt_y); };
  const auto dst_at = [&](const Segment& s) {
    return (pids ? 0 : uint64_t{s.zt} * s_zt_dst + uint64_t{s.wt} * s_wt_dst) + uint64_t{s.ty} * tile_rows;
  };
  const auto column = [&](const Segment& s, uint64_t c) { return (pids ? uint64_t{ids[s.lo + c]} : s.lo + c) * s_col_dst; };
  if (uint64_t{ncb} * 72 * s_col_y > kMax || uint64_t{X} * s_col_dst + 128 > kMax) return VGPU_O40_SHAPE();
  Range r_x, r_g, r_y;
  std::vector<std::pair<uint64_t, uint64_t>> outs;
  std::unordered_map<uint64_t, uint32_t> tiles;   // y word -> which prepared tile
  std::vector<uint64_t> tile_words;
  const uint64_t span_x = (uint64_t{tile_rows - 1} * s_row_x + ncb) * bs, half = uint64_t{s_col_y} * 144, tile_y = uint64_t{X} * 144;
  for (Segment& s : segs) {
    const uint64_t xb = x_sb(s), yw = y_word(s), d = dst_at(s);
    if (xb + uint64_t{tile_rows} * s_row_x + ncb > kMax || yw > kMax || d > (uint64_t{1} << 40)) return VGPU_O40_SHAPE();
    r_x.add(px + xb * bs, span_x);
    if (in.fused) r_g.add(pgate + xb * bs, span_x);
    r_y.add(py + yw * 4, uint64_t{2 * ncb - 1} * half + tile_y);
    const auto [it, fresh] = tiles.emplace(yw, static_cast<uint32_t>(tile_words.size()));
    if (fresh) tile_words.push_back(yw);
    s.ytile = it->second;
    if (s.fix >= 0) {
      if (uint64_t(s.fix) * X * 128 > kMax) return VGPU_O40_SHAPE();
      outs.emplace_back(pfix + uint64_t(s.fix) * X * 512, uint64_t{X} * 512);
      runs.emplace_back(outs.back().first, std::vector<uint8_t>(outs.back().second));
    } else {
      for (uint64_t c = 0; c < s.cols; ++c) {
        outs.emplace_back(pdst + 4 * (d + column(s, c)), uint64_t{tile_rows} * 4);
        runs.emplace_back(outs.back().first, std::vector<uint8_t>(outs.back().second));
      }
    }
  }
  if (!ptxk::disjoint(outs)) return VGPU_O40_SHAPE();
  for (const Range* r : {&r_x, &r_g, &r_y, &r_ids, &r_tiles})
    if (ptxk::overlaps_any(outs, *r)) return VGPU_O40_SHAPE();
  std::vector<size_t> run_of(segs.size());   // the segment's first run
  {
    size_t at = 0;
    for (size_t i = 0; i < segs.size(); ++i) {
      run_of[i] = at;
      at += segs[i].fix >= 0 ? 1 : segs[i].cols;
    }
  }
  char k[224];
  std::snprintf(k, sizeof k, "mmq<%d,%u%s> grid=%ux%ux%u ncb=%u rows=%u cols=%u op=%u%s", in.type, X, in.fused ? ",fused" : in.tiled ? ",tiled" : "", gx, gy, gz, ncb,
                nrows, ncols, in.fused ? op : 0, pids ? " experts" : "");
  key = k;

  const int level = isa();
  std::vector<YTile> yt(tile_words.size());
  Matrix mx, mg;
  const uint32_t xunit = in.type == kQ4K ? 4 : 2;
  mx.open(mem, r_x.lo, r_x.hi - r_x.lo, xunit);
  if (in.fused) mg.open(mem, r_g.lo, r_g.hi - r_g.lo, xunit);
  std::atomic<bool> failed{false};
  const auto parallel = [&](uint64_t items, uint64_t work, auto&& one) {
    std::atomic<uint64_t> next{0};
    const unsigned threads = static_cast<unsigned>(std::min<uint64_t>({nthreads ? nthreads : 1u, items, work / 16384 + 1}));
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
  };
  // the vectors: 16 superblocks at a time
  for (YTile& t : yt) t.groups = groups, t.b.resize(uint64_t{ncb} * groups);
  constexpr uint32_t kY = 16;
  const uint64_t ychunks = (ncb + kY - 1) / kY;
  if (!parallel(yt.size() * ychunks, yt.size() * ncb * X, [&](uint64_t i) {
        const uint64_t ti = i / ychunks;
        std::vector<uint8_t> h(2 * tile_y);
        for (uint32_t kb = static_cast<uint32_t>(i % ychunks) * kY, e = std::min(ncb, kb + kY); kb < e; ++kb) {
          const uint64_t a = py + tile_words[ti] * 4 + uint64_t{2 * kb} * half;
          if (!ptxkp::load_split(mem, a, h.data(), tile_y, 4) || !ptxkp::load_split(mem, a + half, h.data() + tile_y, tile_y, 4)) return false;
          if (ytile_fill(in.type, h.data(), h.data() + tile_y, X, &yt[ti].b[uint64_t{kb} * groups])) yt[ti].tiny.store(true, std::memory_order_relaxed);
        }
        return true;
      }))
    return VGPU_O40_MEMORY();
  constexpr uint32_t kRows = 16;   // rows of a work item
  const uint32_t per_seg = tile_rows / kRows;
  if (!parallel(segs.size() * per_seg, segs.size() * uint64_t{128} * ncb * X, [&](uint64_t i) {
        const size_t si = static_cast<size_t>(i / per_seg);
        const Segment& s = segs[si];
        const uint32_t cols = s.fix >= 0 ? X : s.cols;
        const uint32_t nkb = s.k1 - s.k0, len = nkb * bs;
        const uint64_t xb = x_sb(s) + s.k0;
        const YTile::Block* const y = yt[s.ytile].b.data() + uint64_t{s.k0} * groups;
        const int lv = yt[s.ytile].tiny.load(std::memory_order_relaxed) ? 0 : level;
        std::vector<uint8_t> buf(len + 64);
        alignas(64) float v[128], g[128];
        for (uint32_t r = static_cast<uint32_t>(i % per_seg) * kRows, e = r + kRows; r < e; ++r) {
          const uint64_t off = (xb + uint64_t{r} * s_row_x) * bs;
          const uint8_t* x = mx.at(mem, px + off, len, buf.data());
          if (!x) return false;
          std::memset(v, 0, sizeof v);
          mmq_row(in.type, lv, x, y, groups, nkb, v);
          if (in.fused) {
            if (!(x = mg.at(mem, pgate + off, len, buf.data()))) return false;
            std::memset(g, 0, sizeof g);
            mmq_row(in.type, lv, x, y, groups, nkb, g);
          }
          for (uint32_t c = 0; c < cols; ++c) {
            uint32_t bits = ptxk::canon_nan32(std::bit_cast<uint32_t>(v[c]));
            if (in.fused) bits = glu(op, clamp, bits, ptxk::canon_nan32(std::bit_cast<uint32_t>(g[c])));
            uint8_t* const to = s.fix >= 0 ? runs[run_of[si]].second.data() + (size_t{c} * 128 + r) * 4 : runs[run_of[si] + c].second.data() + size_t{r} * 4;
            std::memcpy(to, &bits, 4);
          }
        }
        return true;
      }))
    return VGPU_O40_MEMORY();
  return Took::Yes;
}

// ---- mul_mat_q_few<Q4_K | Q6_K, 1, 1, false, false>: up to 8 columns, a row a lane pair ------------------------------------------------------
//
// The block's four warps take the superblocks in turn (Q4_K: warp w has 2w, 2w + 1, 2w + 8, ...; Q6_K: w, w + 4, ...), each from +0:
//   Q4_K   S = fma.ftz(dy, float(C * scale[s]), S), M = fma.ftz(my, float(min[s]), M) over s = 0..7 from +0, then
//          sum = add.ftz(sum, S d - M dmin), the first product contracted as in mul_mat_vec_q
//   Q6_K   T = fma.ftz(dy, float(C0 * scale[2s] + C1 * scale[2s + 1]), T) over s = 0..7 from +0, then sum = fma.ftz(T, d, sum)
// and the results are added ((w1 + w0) + w2) + w3. dy, my: f16 pairs (Q4_K), dy an f32 (Q6_K), as the quantiser of the layout stored them.

struct FewInstance {
  int type;
  uint64_t print;
};
constexpr FewInstance kFewInstances[] = {{kQ4K, 0xd527b778b5707fe6ull}, {kQ6K, 0x77ce00f3247bb82eull}};
inline const FewInstance* few_instance(const std::string& n) {
  for (const FewInstance& f : kFewInstances)
    if (n == "_Z13mul_mat_q_fewIL9ggml_type" + std::to_string(f.type) + "ELi1ELi1ELb0ELb0EEvPKcPK4int4PKfS7_PfiiiliiliilibPKi") return &f;
  return nullptr;
}
// One superblock (2304 bytes) of the eight columns, as a YTile::Block (columns 8..15 zero). The quants of sub-blocks 2c, 2c + 1 are the 512
// bytes c, in the order of the tensor core's B fragment; the scales are the last 256 bytes, a column pair's together.
inline bool few_fill(int type, const uint8_t* p, YTile::Block& o) {
  std::memset(static_cast<void*>(&o), 0, sizeof o);
  bool tiny = false;
  for (uint32_t c = 0; c < 4; ++c)
    for (uint32_t t = 0; t < 32; ++t) {
      const uint8_t* const at = p + 512 * c + 16 * t;   // lane t: column t / 4, words t % 4 of the chunk's four runs of 16 values
      for (uint32_t h = 0; h < 4; ++h) std::memcpy(&o.q[16 * c + 4 * h + (t & 3)][t >> 2], at + 4 * h, 4);
    }
  for (uint32_t pr = 0; pr < 4; ++pr)
    for (uint32_t s = 0; s < 8; ++s)
      for (uint32_t k = 0; k < 2; ++k) {
        const uint8_t* const at = p + 2048 + 64 * pr + 8 * s + 4 * k;
        uint32_t f;
        std::memcpy(&f, at, 4);
        if (type == kQ4K) {
          o.d[s][2 * pr + k] = std::bit_cast<float>(half_to_f32(static_cast<uint16_t>(f)));
          o.m[s][2 * pr + k] = std::bit_cast<float>(half_to_f32(static_cast<uint16_t>(f >> 16)));
        } else {
          f = ptxk::flush32(f);
          tiny |= tiny_scale(f);
          o.d[s][2 * pr + k] = std::bit_cast<float>(f);
        }
      }
  if (type == kQ6K)
    for (uint32_t h = 0; h < 16; ++h)
      for (uint32_t c = 0; c < 8; ++c) {
        int32_t v = 0;
        for (uint32_t w = 0; w < 4; ++w) {
          int8_t b[4];
          std::memcpy(b, &o.q[4 * h + w][c], 4);
          v += b[0] + b[1] + b[2] + b[3];
        }
        o.s32[h][c] = 32 * v;
      }
  return tiny;
}
struct FewScales {   // Q4_K's as integers and f16s (this kernel does not round their products)
  int32_t sc[16];
  uint32_t d, m;
};
inline FewScales few_scales(const uint8_t* x) {
  FewScales f;
  uint16_t h[2];
  std::memcpy(h, x, 4);
  f.d = half_to_f32(h[0]), f.m = half_to_f32(h[1]);
  uint32_t w[4];
  q4k_scales(x, w);
  uint8_t b[16];
  std::memcpy(b, w, 16);
  for (uint32_t i = 0; i < 16; ++i) f.sc[i] = b[i];
  return f;
}
inline uint32_t few_warp(int type, uint32_t kb) { return type == kQ4K ? (kb >> 1) & 3 : kb & 3; }
inline void few_row_scalar(int type, bool contract, const uint8_t* x, const YTile::Block* y, uint32_t ncb, uint32_t (&out)[8]) {
  const auto fb = [](float f) { return std::bit_cast<uint32_t>(f); };
  const auto fi = [](uint32_t v) { return std::bit_cast<uint32_t>(static_cast<float>(static_cast<int32_t>(v))); };
  uint32_t sum[4][8] = {};
  XSuper xs;
  for (uint32_t kb = 0; kb < ncb; ++kb, x += type_bytes(type)) {
    xsuper_scalar(type, x, xs);
    const FewScales f = type == kQ4K ? few_scales(x) : FewScales{};
    for (uint32_t c = 0; c < 8; ++c) {
      const auto dot = [&](uint32_t from, uint32_t words) {
        int32_t v = 0;
        for (uint32_t w = from; w < from + words; ++w) {
          int8_t b[4];
          std::memcpy(b, &y[kb].q[w][c], 4);
          for (uint32_t k = 0; k < 4; ++k) v += static_cast<int32_t>(xs.q[4 * w + k]) * b[k];
        }
        return static_cast<uint32_t>(v);
      };
      uint32_t S = 0, M = 0;
      uint32_t& a = sum[few_warp(type, kb)][c];
      for (uint32_t s = 0; s < 8; ++s)
        if (type == kQ4K) {
          S = fma_ftz(fb(y[kb].d[s][c]), fi(dot(8 * s, 8) * static_cast<uint32_t>(f.sc[s])), S);
          M = fma_ftz(fb(y[kb].m[s][c]), fi(static_cast<uint32_t>(f.sc[8 + s])), M);
        } else {
          S = fma_ftz(fb(y[kb].d[s][c]),
                      fi((dot(8 * s, 4) - static_cast<uint32_t>(y[kb].s32[2 * s][c])) * static_cast<uint32_t>(xs.sc[2 * s]) +
                         (dot(8 * s + 4, 4) - static_cast<uint32_t>(y[kb].s32[2 * s + 1][c])) * static_cast<uint32_t>(xs.sc[2 * s + 1])),
                      S);
        }
      if (type == kQ6K) a = fma_ftz(S, fb(xs.df), a);
      else if (contract) a = add_ftz(a, fma_ftz(S, f.d, mul_ftz(M, f.m) ^ 0x80000000u));
      else a = add_ftz(a, sub_ftz(mul_ftz(S, f.d), mul_ftz(M, f.m)));
    }
  }
  for (uint32_t c = 0; c < 8; ++c) out[c] = add_ftz(sum[3][c], add_ftz(sum[2][c], add_ftz(sum[1][c], sum[0][c])));
}
#if defined(__x86_64__) && defined(__GNUC__)
// (contracted only; WIDE: the VNNI dot product)
#define VGPU_O40_FEW_ROW(NAME, TARGET, STEP)                                                                                                  \
  TARGET inline void NAME(int type, const uint8_t* x, const YTile::Block* y, uint32_t ncb, uint32_t (&out)[8]) {                              \
    const __m256i one = _mm256_set1_epi16(1);                                                                                                 \
    (void)one;                                                                                                                                \
    __m256 sum[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};                                     \
    XSuper xs;                                                                                                                                \
    for (uint32_t kb = 0; kb < ncb; ++kb, x += type_bytes(type)) {                                                                            \
      const YTile::Block& yb = y[kb];                                                                                                         \
      xsuper_avx2(type, x, xs);                                                                                                               \
      int32_t w[64];                                                                                                                          \
      std::memcpy(w, xs.q, 256);                                                                                                              \
      __m256& a = sum[few_warp(type, kb)];                                                                                                    \
      __m256 S = _mm256_setzero_ps(), M = _mm256_setzero_ps();                                                                                \
      if (type == kQ4K) {                                                                                                                     \
        const FewScales f = few_scales(x);                                                                                                    \
        for (uint32_t s = 0; s < 8; ++s) {                                                                                                    \
          __m256i v = _mm256_setzero_si256();                                                                                                 \
          for (uint32_t i = 8 * s; i < 8 * s + 8; ++i) v = STEP(v, w[i], yb.q[i]);                                                            \
          S = _mm256_fmadd_ps(_mm256_load_ps(yb.d[s]), _mm256_cvtepi32_ps(_mm256_mullo_epi32(v, _mm256_set1_epi32(f.sc[s]))), S);             \
          M = _mm256_fmadd_ps(_mm256_load_ps(yb.m[s]), _mm256_set1_ps(static_cast<float>(f.sc[8 + s])), M);                                   \
        }                                                                                                                                     \
        a = _mm256_add_ps(a, _mm256_fmsub_ps(S, _mm256_set1_ps(std::bit_cast<float>(f.d)), _mm256_mul_ps(M, _mm256_set1_ps(std::bit_cast<float>(f.m))))); \
      } else {                                                                                                                                \
        for (uint32_t s = 0; s < 8; ++s) {                                                                                                    \
          __m256i c0 = _mm256_setzero_si256(), c1 = _mm256_setzero_si256();                                                                   \
          for (uint32_t i = 8 * s; i < 8 * s + 4; ++i) c0 = STEP(c0, w[i], yb.q[i]), c1 = STEP(c1, w[i + 4], yb.q[i + 4]);                    \
          c0 = _mm256_sub_epi32(c0, _mm256_load_si256(reinterpret_cast<const __m256i*>(yb.s32[2 * s])));                                      \
          c1 = _mm256_sub_epi32(c1, _mm256_load_si256(reinterpret_cast<const __m256i*>(yb.s32[2 * s + 1])));                                  \
          S = _mm256_fmadd_ps(_mm256_load_ps(yb.d[s]),                                                                                        \
                              _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_mullo_epi32(c0, _mm256_set1_epi32(xs.sc[2 * s])),                    \
                                                                  _mm256_mullo_epi32(c1, _mm256_set1_epi32(xs.sc[2 * s + 1])))),              \
                              S);                                                                                                             \
        }                                                                                                                                     \
        a = _mm256_fmadd_ps(S, _mm256_set1_ps(xs.df), a);                                                                                     \
      }                                                                                                                                       \
    }                                                                                                                                         \
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out),                                                                                      \
                        _mm256_castps_si256(_mm256_add_ps(sum[3], _mm256_add_ps(sum[2], _mm256_add_ps(sum[1], sum[0])))));                    \
  }
#define VGPU_O40_STEP_AVX2(acc, xw, yq) \
  _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi32(xw), _mm256_load_si256(reinterpret_cast<const __m256i*>(yq))), one))
#define VGPU_O40_STEP_VNNI(acc, xw, yq) _mm256_dpbusd_epi32(acc, _mm256_set1_epi32(xw), _mm256_load_si256(reinterpret_cast<const __m256i*>(yq)))
VGPU_O40_FEW_ROW(few_row_avx2, VGPU_O40_AVX2, VGPU_O40_STEP_AVX2)
VGPU_O40_FEW_ROW(few_row_avx512, VGPU_O40_AVX512, VGPU_O40_STEP_VNNI)
#undef VGPU_O40_FEW_ROW
#undef VGPU_O40_STEP_AVX2
#undef VGPU_O40_STEP_VNNI
#endif

inline Took few_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                       const FewInstance& in, unsigned nthreads, Runs& runs, std::string& key) {
  static constexpr uint32_t sizes[18] = {8, 8, 8, 8, 8, 4, 4, 4, 8, 4, 4, 8, 4, 4, 8, 4, 1, 8};
  if (!param_sizes_are(fn, args, sizes)) return VGPU_O40_SHAPE();
  if (eff.block != std::array<uint32_t, 3>{32, 4, 1} || g_directed_rounding.load(std::memory_order_relaxed) != 0) return VGPU_O40_SHAPE();
  const uint64_t px = u64_at(args, 0), py = u64_at(args, 1), pdst = u64_at(args, 4);
  const uint32_t ncb = u32_at(args, 5), nrows = u32_at(args, 6), ncols = u32_at(args, 7), s_col = u32_at(args, 9), r2 = u32_at(args, 10),
                 s_chan = u32_at(args, 12), r3 = u32_at(args, 13), s_samp = u32_at(args, 15);
  const uint64_t nb1 = u64_at(args, 8), nb2 = u64_at(args, 11), nb3 = u64_at(args, 14);
  const uint32_t gx = eff.grid[0], gy = eff.grid[1], gz = eff.grid[2], bs = type_bytes(in.type);
  for (uint32_t v : {ncb, nrows, ncols, r2, r3})
    if (v == 0 || v > (1u << 24)) return VGPU_O40_SHAPE();
  if (in.type == kQ4K && (ncb & 1)) return VGPU_O40_SHAPE();   // (the kernel takes superblocks two by two and would read past the row)
  if (s_col > 0x7FFFFFFFu || s_chan > 0x7FFFFFFFu || s_samp > 0x7FFFFFFFu || gx > (1u << 20) || gy > (1u << 16) || gz > (1u << 16)) return VGPU_O40_SHAPE();
  if ((nb1 | nb2 | nb3) >> 40) return VGPU_O40_SHAPE();
  const uint64_t planes = uint64_t{gy} * gz;
  if (planes == 0 || gx == 0 || planes > 4096) return VGPU_O40_SHAPE();
  const uint64_t align = in.type == kQ4K ? 15 : 1;   // (Q4_K's superblocks are whole 16-byte loads; Q6_K's loads are aligned down)
  if (((px | nb1 | nb2 | nb3) & align) || (py & 15) || (pdst & 3)) return VGPU_O40_MEMORY();
  if (eff.shared_bytes < (in.type == kQ4K ? 4 * 9216u : 4 * 11520u)) return VGPU_O40_SHAPE();
  const uint32_t rows = static_cast<uint32_t>(std::min<uint64_t>(nrows, uint64_t{gx} * 16)), cols = std::min(ncols, 8u);
  const uint64_t row_bytes = uint64_t{ncb} * bs, y_plane = uint64_t{ncb} * 2304;
  Range r_x, r_y;
  r_y.add(py, y_plane * planes);
  std::vector<std::pair<uint64_t, uint64_t>> outs;
  const auto x_at = [&](uint64_t pl) { return px + pl / gy / r3 * nb3 + pl % gy / r2 * nb2; };
  for (uint64_t pl = 0; pl < planes; ++pl) {
    r_x.add(x_at(pl), uint64_t{rows - 1} * nb1 + row_bytes);
    for (uint32_t c = 0; c < cols; ++c) {
      outs.emplace_back(pdst + 4 * (pl / gy * s_samp + pl % gy * s_chan + uint64_t{c} * s_col), uint64_t{rows} * 4);
      runs.emplace_back(outs.back().first, std::vector<uint8_t>(uint64_t{rows} * 4));
    }
  }
  if (!ptxk::disjoint(outs)) return VGPU_O40_SHAPE();
  for (const Range* r : {&r_x, &r_y})
    if (ptxk::overlaps_any(outs, *r)) return VGPU_O40_SHAPE();
  char k[160];
  std::snprintf(k, sizeof k, "few<%d> grid=%ux%ux%u ncb=%u rows=%u cols=%u", in.type, gx, gy, gz, ncb, nrows, ncols);
  key = k;
  const bool contract = contracting();
  int level = in.type == kQ4K && !contract ? 0 : isa();
  std::vector<YTile::Block> y(planes * ncb);
  {
    std::vector<uint8_t> raw(y_plane);
    for (uint64_t pl = 0; pl < planes; ++pl) {
      if (!ptxkp::load_split(mem, py + pl * y_plane, raw.data(), raw.size(), 4)) return VGPU_O40_MEMORY();
      for (uint32_t kb = 0; kb < ncb; ++kb)
        if (few_fill(in.type, raw.data() + size_t{kb} * 2304, y[pl * ncb + kb])) level = 0;
    }
  }
  Matrix mx;
  mx.open(mem, r_x.lo, r_x.hi - r_x.lo, in.type == kQ4K ? 4 : 2);
  std::atomic<uint64_t> next{0};
  std::atomic<bool> failed{false};
  constexpr uint32_t kChunk = 16;
  const uint64_t per = (rows + kChunk - 1) / kChunk, items = planes * per;
  const unsigned threads = static_cast<unsigned>(std::min<uint64_t>({nthreads ? nthreads : 1u, items, planes * rows * ncb * 8 / 16384 + 1}));
  const auto body = [&](unsigned) {
    try {
      std::vector<uint8_t> buf(row_bytes + 64);
      for (;;) {
        const uint64_t i = next.fetch_add(1, std::memory_order_relaxed);
        if (i >= items || failed.load(std::memory_order_relaxed)) return;
        const uint64_t pl = i / per, xb = x_at(pl);
        for (uint32_t r = static_cast<uint32_t>(i % per) * kChunk, e = std::min(rows, r + kChunk); r < e; ++r) {
          const uint8_t* const x = mx.at(mem, xb + uint64_t{r} * nb1, row_bytes, buf.data());
          if (!x) return failed.store(true);
          uint32_t v[8];
#if defined(__x86_64__) && defined(__GNUC__)
          if (level == 5) few_row_avx512(in.type, x, y.data() + pl * ncb, ncb, v);
          else if (level >= 2) few_row_avx2(in.type, x, y.data() + pl * ncb, ncb, v);
          else
#endif
            few_row_scalar(in.type, contract, x, y.data() + pl * ncb, ncb, v);
          for (uint32_t c = 0; c < cols; ++c) {
            const uint32_t bits = ptxk::canon_nan32(v[c]);
            std::memcpy(runs[pl * cols + c].second.data() + size_t{r} * 4, &bits, 4);
          }
        }
      }
    } catch (...) {
      failed.store(true);
    }
  };
  if (threads <= 1) body(0);
  else run_parallel(threads, body);
  return failed.load() ? VGPU_O40_MEMORY() : Took::Yes;
}
