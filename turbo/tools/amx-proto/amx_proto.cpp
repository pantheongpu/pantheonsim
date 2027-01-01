// AMX prototypes for the tensor shapes the engine issues (one warp's m16n8, register-fragment layout; see lanes_turbo_tensor.cpp for the layout).
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <utility>
#include "proto.hpp"

#define T_AMX __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,amx-tile,amx-bf16,amx-int8")))
#define T_FP16 __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512dq,avx512fp16")))

namespace {
struct alignas(64) TileCfg { uint8_t palette = 1, start_row = 0, rsv[14] = {}; uint16_t colsb[16] = {}; uint8_t rows[16] = {}; };
TileCfg make_cfg(std::initializer_list<std::pair<int, int>> rc) {   // (rows, colsb) of tiles 0..
  TileCfg c; int i = 0;
  for (auto p : rc) { c.rows[i] = static_cast<uint8_t>(p.first); c.colsb[i] = static_cast<uint16_t>(p.second); ++i; }
  return c;
}
// split form: C[h][e] 8 x 4 f32 (tiles 0..3), A[h] 8 rows x 4 pairs (4, 5), B[e] 4 rows x 4 dwords (6, 7)
const TileCfg kSplit = make_cfg({{8, 16}, {8, 16}, {8, 16}, {8, 16}, {8, 16}, {8, 16}, {4, 16}, {4, 16}});
// packed form, K = 16: C 16 x 8 f32 (0), A 16 rows x 8 pairs (1), B 8 rows x 8 dwords (2); K = 8: A 16 x 4 pairs, B 4 rows
const TileCfg kPack16 = make_cfg({{16, 32}, {16, 32}, {8, 32}});
const TileCfg kPack8 = make_cfg({{16, 32}, {16, 16}, {4, 32}});
// two warps, block diagonal, K = 16 each: C 16 x 16 (0), A 16 x 16 pairs (1), B 16 x 16 (2): a full tile
const TileCfg kPair = make_cfg({{16, 64}, {16, 64}, {16, 64}});

struct Idx {
  alignas(64) int32_t split[2][16];     // [e]: row tp, dword t = word 4 (2t + e) + tp
  alignas(64) int32_t pack[2][16];      // [tp pair]: rows tp = 2 q, 2 q + 1; dword j = word 4 P[j] + tp, P = 0 2 4 6 1 3 5 7
  constexpr Idx() : split{}, pack{} {
    constexpr int P[8] = {0, 2, 4, 6, 1, 3, 5, 7};
    for (int e = 0; e < 2; ++e)
      for (int tp = 0; tp < 4; ++tp)
        for (int t = 0; t < 4; ++t) split[e][4 * tp + t] = 4 * (2 * t + e) + tp;
    for (int q = 0; q < 2; ++q)
      for (int r = 0; r < 2; ++r)
        for (int j = 0; j < 8; ++j) pack[q][8 * r + j] = 4 * P[j] + 2 * q + r;
  }
};
constexpr Idx kI;
constexpr uint32_t kCanonNaN = 0x7fffffffu;

T_AMX inline void canon_out(uint32_t* out) {
  for (int i = 0; i < 8; ++i) {
    const __m512 v = _mm512_loadu_ps(reinterpret_cast<const float*>(out + 16 * i));
    const __mmask16 nan = _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
    if (__builtin_expect(nan != 0, 0)) _mm512_mask_storeu_epi32(out + 16 * i, nan, _mm512_set1_epi32(static_cast<int>(kCanonNaN)));
  }
}
}  // namespace

T_AMX void amx_cfg_split() { _tile_loadconfig(&kSplit); }
T_AMX void amx_cfg_pack16() { _tile_loadconfig(&kPack16); }
T_AMX void amx_cfg_pack8() { _tile_loadconfig(&kPack8); }
T_AMX void amx_cfg_pair() { _tile_loadconfig(&kPair); }
T_AMX void amx_release() { _tile_release(); }

// ---- split form: tiles straight from the registers (A, C, D with stride 16), only B is permuted (one vpermt2d per chunk and parity) -------------------
// MODE 0 bf16, 1 s8 x s8, 2 u8 x s8. NC chunks: bf16 K = 8 NC; int8 K = 16 NC. SETUP: ldtilecfg and tilerelease inside the call.
template <int MODE, int NC, bool SETUP, bool CANON>
T_AMX inline void split_k(const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out) {
  alignas(64) uint32_t bb[NC][2][16];
  for (int ch = 0; ch < NC; ++ch) {
    const __m512i lo = _mm512_loadu_si512(b + ch * 32), hi = _mm512_loadu_si512(b + ch * 32 + 16);
    for (int e = 0; e < 2; ++e) _mm512_store_si512(bb[ch][e], _mm512_permutex2var_epi32(lo, _mm512_load_si512(kI.split[e]), hi));
  }
  if (SETUP) _tile_loadconfig(&kSplit);
  if (c) {
    _tile_loadd(0, c + 0 * 32, 16); _tile_loadd(1, c + 1 * 32, 16); _tile_loadd(2, c + 2 * 32, 16); _tile_loadd(3, c + 3 * 32, 16);
  } else {
    _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
  }
#pragma GCC unroll 2
  for (int ch = 0; ch < NC; ++ch) {
    _tile_loadd(4, a + (2 * ch) * 32, 16);
    _tile_loadd(5, a + (2 * ch + 1) * 32, 16);
    _tile_loadd(6, bb[ch][0], 16);
    _tile_loadd(7, bb[ch][1], 16);
    if constexpr (MODE == 0) { _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(1, 4, 7); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7); }
    else if constexpr (MODE == 1) { _tile_dpbssd(0, 4, 6); _tile_dpbssd(1, 4, 7); _tile_dpbssd(2, 5, 6); _tile_dpbssd(3, 5, 7); }
    else { _tile_dpbusd(0, 4, 6); _tile_dpbusd(1, 4, 7); _tile_dpbusd(2, 5, 6); _tile_dpbusd(3, 5, 7); }
  }
  _tile_stored(0, out + 0 * 32, 16); _tile_stored(1, out + 1 * 32, 16); _tile_stored(2, out + 2 * 32, 16); _tile_stored(3, out + 3 * 32, 16);
  if (SETUP) _tile_release();
  if (CANON) canon_out(out);
}
#define SPLIT(NAME, MODE, NC, SETUP, CANON) \
  T_AMX void NAME(const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out) { split_k<MODE, NC, SETUP, CANON>(a, b, c, out); }
SPLIT(amx_split_bf16_k16, 0, 2, false, true)
SPLIT(amx_split_bf16_k16_setup, 0, 2, true, true)
SPLIT(amx_split_bf16_k16_nocanon, 0, 2, false, false)
SPLIT(amx_split_bf16_k8, 0, 1, false, true)
SPLIT(amx_split_bf16_k8_setup, 0, 1, true, true)
SPLIT(amx_split_ss_k32, 1, 2, false, false)
SPLIT(amx_split_ss_k32_setup, 1, 2, true, false)
SPLIT(amx_split_ss_k16, 1, 1, false, false)
SPLIT(amx_split_ss_k16_setup, 1, 1, true, false)
SPLIT(amx_split_us_k32, 2, 2, false, false)
SPLIT(amx_split_us_k32_setup, 2, 2, true, false)

// ---- packed form: one tile product for the warp; A, B, C copied into row-major buffers (B's columns in the order 0 2 4 6 1 3 5 7, so a row of C is the
// 16 bytes of register 2h then those of register 2h + 1) -----------------------------------------------------------------------------------------------
// W warps side by side (W = 2: block diagonal B, K = 16 each: a full 16 x 16 x 32 tile). The buffers' row is 32 W bytes.
template <int W>
T_AMX inline void pack_rows(const uint32_t* r0, const uint32_t* r1, unsigned stride_regs, uint8_t* buf, int w) {
  // row g + 8h = 16 bytes of r0 + h * stride_regs registers at word 4g, then 16 bytes of r1 + ... (r1 null: only the first 16 bytes; rest untouched)
  for (int h = 0; h < 2; ++h)
    for (int g = 0; g < 8; ++g) {
      uint8_t* row = buf + (g + 8 * h) * (32 * W) + 32 * w;
      _mm_storeu_si128(reinterpret_cast<__m128i*>(row), _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + h * stride_regs * 32 + 4 * g)));
      if (r1) _mm_storeu_si128(reinterpret_cast<__m128i*>(row + 16), _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + h * stride_regs * 32 + 4 * g)));
    }
}
template <int MODE, int NC, bool SETUP>
T_AMX inline void pack_k(const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out) {
  alignas(64) uint8_t A[16 * 32], B[8 * 32], C[16 * 32];
  pack_rows<1>(a, NC == 2 ? a + 2 * 32 : nullptr, 1, A, 0);          // A: register h (chunk 0), register 2 + h (chunk 1)
  for (int ch = 0; ch < NC; ++ch) {
    const __m512i lo = _mm512_loadu_si512(b + ch * 32), hi = _mm512_loadu_si512(b + ch * 32 + 16);
    for (int q = 0; q < 2; ++q) _mm512_store_si512(B + (4 * ch + 2 * q) * 32, _mm512_permutex2var_epi32(lo, _mm512_load_si512(kI.pack[q]), hi));
  }
  if (SETUP) _tile_loadconfig(NC == 2 ? &kPack16 : &kPack8);
  if (c) { pack_rows<1>(c, c + 32, 2, C, 0); _tile_loadd(0, C, 32); } else _tile_zero(0);
  _tile_loadd(1, A, 32);
  _tile_loadd(2, B, 32);
  if constexpr (MODE == 0) _tile_dpbf16ps(0, 1, 2); else if constexpr (MODE == 1) _tile_dpbssd(0, 1, 2); else _tile_dpbusd(0, 1, 2);
  _tile_stored(0, C, 32);
  if (SETUP) _tile_release();
  const __m256 nanv = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(kCanonNaN)));
  for (int h = 0; h < 2; ++h)
    for (int g = 0; g < 8; ++g) {
      __m256 v = _mm256_load_ps(reinterpret_cast<const float*>(C + (g + 8 * h) * 32));
      if (MODE == 0) v = _mm256_blendv_ps(v, nanv, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
      _mm_storeu_ps(reinterpret_cast<float*>(out + (2 * h) * 32 + 4 * g), _mm256_castps256_ps128(v));
      _mm_storeu_ps(reinterpret_cast<float*>(out + (2 * h + 1) * 32 + 4 * g), _mm256_extractf128_ps(v, 1));
    }
}
#define PACK(NAME, MODE, NC, SETUP) \
  T_AMX void NAME(const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out) { pack_k<MODE, NC, SETUP>(a, b, c, out); }
PACK(amx_pack_bf16_k16, 0, 2, false)
PACK(amx_pack_bf16_k16_setup, 0, 2, true)
PACK(amx_pack_bf16_k8, 0, 1, false)
PACK(amx_pack_bf16_k8_setup, 0, 1, true)
PACK(amx_pack_ss_k32, 1, 2, false)
PACK(amx_pack_ss_k32_setup, 1, 2, true)

// Two warps in one tile product (bf16 K = 16 or int8 K = 32): A = [A0 | A1], B = diag(B0, B1), C = [C0 | C1].
template <int MODE, bool SETUP>
T_AMX inline void pair_k(const uint32_t* const a[2], const uint32_t* const b[2], const uint32_t* const c[2], uint32_t* const out[2]) {
  alignas(64) uint8_t A[16 * 64], B[16 * 64], C[16 * 64];
  const __m512i z = _mm512_setzero_si512();
  for (int w = 0; w < 2; ++w) {
    pack_rows<2>(a[w], a[w] + 2 * 32, 1, A, w);
    pack_rows<2>(c[w], c[w] + 32, 2, C, w);
    for (int ch = 0; ch < 2; ++ch) {
      const __m512i lo = _mm512_loadu_si512(b[w] + ch * 32), hi = _mm512_loadu_si512(b[w] + ch * 32 + 16);
      for (int q = 0; q < 2; ++q) {
        const __m512i rows = _mm512_permutex2var_epi32(lo, _mm512_load_si512(kI.pack[q]), hi);   // two rows of 32 bytes
        for (int r = 0; r < 2; ++r) {
          const __m256i row = r ? _mm512_extracti64x4_epi64(rows, 1) : _mm512_castsi512_si256(rows);
          const __m512i full = w ? _mm512_inserti64x4(z, row, 1) : _mm512_zextsi256_si512(row);
          _mm512_store_si512(B + (8 * w + 4 * ch + 2 * q + r) * 64, full);
        }
      }
    }
  }
  if (SETUP) _tile_loadconfig(&kPair);
  _tile_loadd(0, C, 64);
  _tile_loadd(1, A, 64);
  _tile_loadd(2, B, 64);
  if constexpr (MODE == 0) _tile_dpbf16ps(0, 1, 2); else _tile_dpbssd(0, 1, 2);
  _tile_stored(0, C, 64);
  if (SETUP) _tile_release();
  const __m256 nanv = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(kCanonNaN)));
  for (int w = 0; w < 2; ++w)
    for (int h = 0; h < 2; ++h)
      for (int g = 0; g < 8; ++g) {
        __m256 v = _mm256_load_ps(reinterpret_cast<const float*>(C + (g + 8 * h) * 64 + 32 * w));
        if (MODE == 0) v = _mm256_blendv_ps(v, nanv, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
        _mm_storeu_ps(reinterpret_cast<float*>(out[w] + (2 * h) * 32 + 4 * g), _mm256_castps256_ps128(v));
        _mm_storeu_ps(reinterpret_cast<float*>(out[w] + (2 * h + 1) * 32 + 4 * g), _mm256_extractf128_ps(v, 1));
      }
}
T_AMX void amx_pair_bf16_k16(const uint32_t* const a[2], const uint32_t* const b[2], const uint32_t* const c[2], uint32_t* const out[2]) { pair_k<0, false>(a, b, c, out); }
T_AMX void amx_pair_bf16_k16_setup(const uint32_t* const a[2], const uint32_t* const b[2], const uint32_t* const c[2], uint32_t* const out[2]) { pair_k<0, true>(a, b, c, out); }
T_AMX void amx_pair_ss_k32(const uint32_t* const a[2], const uint32_t* const b[2], const uint32_t* const c[2], uint32_t* const out[2]) { pair_k<1, false>(a, b, c, out); }

// The bare instruction on full tiles (16 x 16 x 32), nothing else: the ceiling.
T_AMX void amx_bare_full(const uint8_t* A, const uint8_t* B, uint8_t* C) {
  _tile_loadd(0, C, 64); _tile_loadd(1, A, 64); _tile_loadd(2, B, 64);
  _tile_dpbf16ps(0, 1, 2);
  _tile_stored(0, C, 64);
}

// ---- AVX512-FP16: packed f16 a * b + c in the format itself (one rounding, which is the exact kernel's definition) ------------------------------------
T_FP16 void fp16_hfma2(uint32_t* d, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint64_t mask, unsigned n, unsigned halves) {
  const __m512i low16 = _mm512_set1_epi32(0xffff);
  for (unsigned i = 0; i + 16 <= n; i += 16) {
    __m512i r = _mm512_castph_si512(_mm512_fmadd_ph(_mm512_castsi512_ph(_mm512_loadu_si512(a + i)), _mm512_castsi512_ph(_mm512_loadu_si512(b + i)),
                                                    _mm512_castsi512_ph(_mm512_loadu_si512(c + i))));
    if (halves == 1) r = _mm512_and_si512(r, low16);
    _mm512_mask_storeu_epi32(d + i, static_cast<__mmask16>(mask >> i), r);
  }
}
