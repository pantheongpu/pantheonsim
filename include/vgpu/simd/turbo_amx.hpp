// CPU turbo, round 30 part J (patch 0109, docs/cpuamx-r30.md): wide 16-bit matrix products on AMX (Sapphire Rapids and later), for the
// cuBLAS and cuBLASLt shims. VGPU_TURBO_AMX=1 (read through r28_env; off by default). Enterprise only, under `--mode turbo`.
//
// What it replaces. A product of half or bfloat16 operands with a wide batch of columns (a prefill: n tokens) ran the engine's exact host
// product (host_gemm.hpp: AVX2, product rounded then sum rounded, no FMA) because patch 0027's dot and axpy kernels lose to it there
// (cublas_api.cpp's lt_take), or 0027's four-column dot kernels (cuBLASLt). Here n >= kMinCols such products run on the tile unit.
//
// The arithmetic. tdpbf16ps multiplies bfloat16 pairs exactly in f32 and adds them to f32 accumulators.
//   bfloat16 operands: one product per term, C = sum over p of a_p * b_p, the terms added in f32 in an order of the unit's own.
//   half operands: AMX on this generation has no f16 form (AMX-FP16 is Granite Rapids), so every half x is split exactly into two bfloat16,
//     x = xh + xl (xh = x rounded to bfloat16, xl = x - xh: a half has 11 significant bits, xh keeps 8, the rest fits a bfloat16 exactly; a
//     half's whole range, subnormals included, is normal in bfloat16). Then a b = ah bh + al bh + ah bl + al bl, every product exact in f32.
//     The four go to two accumulators, C1 = sum (ah bh + al bh) and C2 = sum (ah bl + al bl) (|C2| terms are at most 2^-8 of |C1|'s), and the
//     result is C1 + C2.
// Error (the bound of turbo_gemm16.hpp, which tests/unit/test_turbo_cpuamx_r30.cpp and tools/turbo-error hold): |got - sum| <= 4 k 2^-24
// sum |a b|. An f32 accumulation of N terms is within N 2^-24 sum |terms|: N = k (bfloat16), and for halves 2k terms of C1 (sum of their
// magnitudes <= (1 + 2^-8) sum |a b|) plus C2's 2k terms of 2^-8 the size, plus the final addition: about (2k + 1) 2^-24 sum |a b|.
// What the unit does that the AVX-512 kernels do not: it reads a subnormal bfloat16 operand as zero and flushes a subnormal result (Intel
// SDM, TDPBF16PS: DAZ, FTZ). For halves no split part is subnormal in bfloat16; for bfloat16 operands this is known difference (b) of
// docs/turbo-cpu.md, already allowed for vdpbf16ps. An operand that is an infinity or a NaN (any exponent of all ones) is not taken: the
// call returns false and the caller runs its other path (the split of an infinity is not defined, and the class must be kept).
//
// The cost the customer's process pays (docs/turbo-cpu.md, "AMX: measured, not built", point 7): the tile state needs Linux's permission
// (arch_prctl ARCH_REQ_XCOMP_PERM). It is asked for once, at the first product that would use AMX, and only with VGPU_TURBO_AMX=1; once it
// is granted Linux refuses a later sigaltstack smaller than about 12 KB, and it is refused to a process that already has a smaller one (then
// AMX is simply not used). The tiles are configured at the start of each piece of work and released at its end, so no thread keeps tile
// state between products.
// The same bits for any thread count: an output is computed by one sequence of tile instructions whichever thread runs it.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#if defined(__x86_64__) && defined(__GNUC__)
#include <cpuid.h>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "vgpu/host_gpu_r28_defaults.hpp"   // r28_env
#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_gemv.hpp"      // Fmt
#include "vgpu/simd/turbo_gemv_mt.hpp"   // Pool

namespace vgpu::turbo_amx {

using turbo_gemv::Fmt;
using Caps = vgpu::simd::turbo::Caps;

inline constexpr int64_t kMinCols = 16;                     // the narrower side of a product AMX takes (a tile is 16 rows)
inline constexpr uint64_t kMaxPackedBytes = 512ull << 20;   // both packed operands together; a larger product keeps the other path

// Off unless the text is exactly "1".
inline bool switch_on(const char* v) { return v && v[0] == '1' && !v[1]; }

// Counters (the trace and the tests): products taken, products refused for an infinity or a NaN, and whether the permission was refused.
struct Stats {
  std::atomic<uint64_t> products{0}, special{0}, too_big{0}, macs{0};
};
inline Stats& stats() {
  static Stats s;
  return s;
}
// The exit summary (stderr, one line, unless VGPU_QUIET=1): registered when the switch is first read as on.
inline void print_stats();
inline bool amx_on() {
  static const bool on = [] {
    const bool o = switch_on(vgpu::hostgpu::r28_env("VGPU_TURBO_AMX"));
    if (o) std::atexit([] { print_stats(); });
    return o;
  }();
  return on;
}

#if defined(__x86_64__) && defined(__GNUC__)

// The CPU has AMX-TILE and AMX-BF16 and the operating system enabled their state (XCR0 bits 17 and 18).
inline bool hardware() {
  static const bool ok = [] {
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid(1, &a, &b, &c, &d) || !((c >> 27) & 1u)) return false;   // OSXSAVE
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return false;
    if (!((d >> 22) & 1u) || !((d >> 24) & 1u)) return false;                   // AMX-BF16, AMX-TILE
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((lo >> 17) & 3u) == 3u;
  }();
  return ok;
}

// Linux's permission for the tile data (asked once; 1 granted, -1 refused).
inline int permission() {
  static const int st = [] {
    constexpr long kArchReqXcompPerm = 0x1023, kXfeatureXtiledata = 18;
    return ::syscall(SYS_arch_prctl, kArchReqXcompPerm, kXfeatureXtiledata) == 0 ? 1 : -1;
  }();
  return st;
}

// Whether a product may use AMX now: the switch, the caps' top level (VGPU_TURBO_CPU_LEVEL lowered to avx512 or avx2 keeps the AVX paths:
// that is how the fallback rows are measured and tested), the hardware and the permission (asked here, the first time all else holds).
inline bool usable(const Caps& c) { return amx_on() && c.avx512bf16 && c.avx512bw && hardware() && permission() == 1; }
// The same without the switch (tests and tools/turbo-error, which pass the caps of each level).
inline bool usable_without_switch(const Caps& c) { return c.avx512bf16 && c.avx512bw && hardware() && permission() == 1; }

namespace detail {

#define VGPU_AMX_T __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,amx-tile,amx-bf16")))
#define VGPU_AMX_V __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512dq")))

inline constexpr int64_t kTile = 512;   // uint16 in a tile: 16 rows of 64 bytes

struct alignas(64) TileCfg {
  uint8_t palette = 1, start_row = 0, rsv[14] = {};
  uint16_t colsb[16] = {};
  uint8_t rows[16] = {};
};

// The terms of a step: 16 p for halves (each p two bfloat16, hi and lo), 32 p for bfloat16.
inline int64_t step_p(Fmt f) { return f == Fmt::F16 ? 16 : 32; }
// Tiles per step and block on the V side: halves two (hi duplicated, lo duplicated), bfloat16 one.
inline int64_t v_tiles(Fmt f) { return f == Fmt::F16 ? 2 : 1; }

// 16 halves (bits, f16 or bfloat16 per fmt) as hi and lo bfloat16 in the low 16 bits of 16 dwords; any exponent of all ones sets *bad.
template <Fmt F>
VGPU_AMX_V inline void split16(__m256i raw, __m512i* hi, __m512i* lo, __mmask16* bad) {
  if constexpr (F == Fmt::F16) {
    const __m512 f = _mm512_cvtph_ps(raw);
    const __m512i u = _mm512_castps_si512(f);
    *bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(u, _mm512_set1_epi32(0x7f800000)), _mm512_set1_epi32(0x7f800000));
    const __m512i r = _mm512_add_epi32(_mm512_add_epi32(u, _mm512_set1_epi32(0x7fff)), _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1)));
    const __m512i h = _mm512_srli_epi32(r, 16);
    const __m512 l = _mm512_sub_ps(f, _mm512_castsi512_ps(_mm512_slli_epi32(h, 16)));   // exact
    *hi = h;
    *lo = _mm512_srli_epi32(_mm512_castps_si512(l), 16);                                 // exact: l has at most 4 significant bits
  } else {
    const __m512i w = _mm512_cvtepu16_epi32(raw);
    *bad |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(w, _mm512_set1_epi32(0x7f80)), _mm512_set1_epi32(0x7f80));
    *hi = w;
    *lo = _mm512_setzero_si512();
  }
}

// U side (the tile's rows): `rows` rows of k elements, row u at src + u * ld, into blocks of 16 rows: per (block, step) one tile whose row u
// holds, for halves, (hi, lo) of the step's 16 p in turn; for bfloat16 the step's 32 p as stored. Zeros past k and past `rows`.
template <Fmt F>
VGPU_AMX_V inline bool pack_u_block(const uint16_t* src, int64_t ld, int64_t rows, int64_t u0, int64_t k, int64_t steps, uint16_t* dst) {
  __mmask16 bad = 0;
  std::memset(dst, 0, size_t(steps) * kTile * 2);
  const int64_t P = F == Fmt::F16 ? 16 : 32;
  for (int64_t r = 0; r < 16 && u0 + r < rows; ++r) {
    const uint16_t* const row = src + (u0 + r) * ld;
    for (int64_t s = 0; s < steps; ++s) {
      const int64_t p0 = s * P, np = std::min<int64_t>(P, k - p0);
      uint16_t* const t = dst + s * kTile + r * 32;
      if constexpr (F == Fmt::F16) {
        const __mmask16 m = np >= 16 ? __mmask16(0xffff) : __mmask16((1u << np) - 1u);
        __m512i h, l;
        split16<F>(_mm256_maskz_loadu_epi16(m, row + p0), &h, &l, &bad);
        _mm512_storeu_si512(t, _mm512_or_si512(h, _mm512_slli_epi32(l, 16)));
      } else {
        const __mmask32 m = np >= 32 ? __mmask32(0xffffffffu) : __mmask32((1u << np) - 1u);
        const __m512i v = _mm512_maskz_loadu_epi16(m, row + p0);
        bad |= __mmask16(_mm512_cmpeq_epi16_mask(_mm512_and_si512(v, _mm512_set1_epi16(0x7f80)), _mm512_set1_epi16(0x7f80)) != 0);
        _mm512_storeu_si512(t, v);
      }
    }
  }
  return bad == 0;
}

// V side (pairs along K, the tile's columns), one step: get(p) points at the 16 values (p, v0 .. v0 + 15), read under mask m (p < k only).
// Halves: two tiles, row r = p: dword v = hi | hi << 16, then lo | lo << 16. bfloat16: one tile, row r: dword v = w(2r) | w(2r + 1) << 16.
template <Fmt F, class Get>
VGPU_AMX_V inline void v_step(Get&& get, __mmask16 m, int64_t s, int64_t k, uint16_t* t, __mmask16* bad) {
  if constexpr (F == Fmt::F16) {
    for (int64_t r = 0; r < 16; ++r) {
      const int64_t p = s * 16 + r;
      __m512i h = _mm512_setzero_si512(), l = h;
      if (p < k) split16<F>(_mm256_maskz_loadu_epi16(m, get(p)), &h, &l, bad);
      _mm512_storeu_si512(t + r * 32, _mm512_or_si512(h, _mm512_slli_epi32(h, 16)));
      _mm512_storeu_si512(t + kTile + r * 32, _mm512_or_si512(l, _mm512_slli_epi32(l, 16)));
    }
  } else {
    for (int64_t r = 0; r < 16; ++r) {
      const int64_t p = s * 32 + 2 * r;
      __m512i a = _mm512_setzero_si512(), b = a, x;
      if (p < k) split16<F>(_mm256_maskz_loadu_epi16(m, get(p)), &a, &x, bad);
      if (p + 1 < k) split16<F>(_mm256_maskz_loadu_epi16(m, get(p + 1)), &b, &x, bad);
      _mm512_storeu_si512(t + r * 32, _mm512_or_si512(a, _mm512_slli_epi32(b, 16)));
    }
  }
}

// V side, 16 columns v0 .. v0 + 15 of an operand whose element (p, v) is at src + p * ld + v (contiguous along v), every step.
template <Fmt F>
VGPU_AMX_V inline bool pack_v_block_cols(const uint16_t* src, int64_t ld, int64_t cols, int64_t v0, int64_t k, int64_t steps, uint16_t* dst) {
  __mmask16 bad = 0;
  const int64_t nv = std::min<int64_t>(16, cols - v0);
  const __mmask16 m = nv >= 16 ? __mmask16(0xffff) : __mmask16((1u << nv) - 1u);
  for (int64_t s = 0; s < steps; ++s)
    v_step<F>([&](int64_t p) { return src + p * ld + v0; }, m, s, k, dst + s * v_tiles(F) * kTile, &bad);
  return bad == 0;
}

// V side from an operand contiguous along p (element (p, v) at src + v * ld + p): each step's block transposed first (the small operand).
template <Fmt F>
VGPU_AMX_V inline bool pack_v_block_rows(const uint16_t* src, int64_t ld, int64_t cols, int64_t v0, int64_t k, int64_t steps, uint16_t* dst) {
  alignas(64) uint16_t tmp[32 * 16];
  __mmask16 bad = 0;
  const int64_t P = step_p(F), nv = std::min<int64_t>(16, cols - v0);
  for (int64_t s = 0; s < steps; ++s) {
    std::memset(tmp, 0, sizeof(tmp));
    const int64_t np = std::min<int64_t>(P, k - s * P);
    for (int64_t v = 0; v < nv; ++v) {
      const uint16_t* const col = src + (v0 + v) * ld + s * P;
      for (int64_t q = 0; q < np; ++q) tmp[q * 16 + v] = col[q];
    }
    v_step<F>([&](int64_t p) { return tmp + (p - s * P) * 16; }, __mmask16(0xffff), s, k, dst + s * v_tiles(F) * kTile, &bad);
  }
  return bad == 0;
}

// One output block pair: rows u0 .. u0 + 31 (two U blocks; ub1 null: one) by columns v0 .. v0 + 15, every step; c receives 16 x 16 f32 per
// U block (row u, column v), C1 + C2 for halves.
template <Fmt F>
VGPU_AMX_T inline void tiles(const uint16_t* ub0, const uint16_t* ub1, const uint16_t* vb, int64_t steps, float* c0, float* c1) {
  alignas(64) static const uint16_t kZero[kTile] = {};
  const int64_t ustride = ub1 ? kTile : 0;   // (ub1 null: the second U block reads a zero tile)
  const uint16_t* const u1 = ub1 ? ub1 : kZero;
  _tile_zero(0);
  _tile_zero(1);
  if constexpr (F == Fmt::F16) {
    _tile_zero(2);
    _tile_zero(3);
    for (int64_t s = 0; s < steps; ++s) {
      _tile_loadd(4, ub0 + s * kTile, 64);
      _tile_loadd(5, u1 + s * ustride, 64);
      _tile_loadd(6, vb + s * 2 * kTile, 64);
      _tile_loadd(7, vb + s * 2 * kTile + kTile, 64);
      _tile_dpbf16ps(0, 4, 6);
      _tile_dpbf16ps(1, 5, 6);
      _tile_dpbf16ps(2, 4, 7);
      _tile_dpbf16ps(3, 5, 7);
    }
    alignas(64) float a[256], b[256];
    _tile_stored(0, c0, 64);
    _tile_stored(2, a, 64);
    _tile_stored(1, c1, 64);
    _tile_stored(3, b, 64);
    for (int i = 0; i < 256; i += 16) {
      _mm512_storeu_ps(c0 + i, _mm512_add_ps(_mm512_loadu_ps(c0 + i), _mm512_load_ps(a + i)));
      _mm512_storeu_ps(c1 + i, _mm512_add_ps(_mm512_loadu_ps(c1 + i), _mm512_load_ps(b + i)));
    }
  } else {
    for (int64_t s = 0; s < steps; ++s) {
      _tile_loadd(4, ub0 + s * kTile, 64);
      _tile_loadd(5, u1 + s * ustride, 64);
      _tile_loadd(6, vb + s * kTile, 64);
      _tile_dpbf16ps(0, 4, 6);
      _tile_dpbf16ps(1, 5, 6);
    }
    _tile_stored(0, c0, 64);
    _tile_stored(1, c1, 64);
  }
}

VGPU_AMX_T inline void tiles_begin() {
  TileCfg cfg;
  for (int t = 0; t < 8; ++t) cfg.rows[t] = 16, cfg.colsb[t] = 64;
  _tile_loadconfig(&cfg);
}
VGPU_AMX_T inline void tiles_end() { _tile_release(); }

template <class Item>
void pool_items(unsigned threads, int64_t items, Item&& item) {
  std::atomic<int64_t> next{0};
  auto body = [&] {
    for (;;) {
      const int64_t it = next.fetch_add(1, std::memory_order_relaxed);
      if (it >= items) break;
      item(it);
    }
  };
  if (threads <= 1 || items <= 1) body();
  else turbo_gemv::Pool::instance().run(unsigned(std::min<int64_t>(threads, items)), body);
}

template <Fmt F>
bool gemm_t(bool rows_a, int64_t m, int64_t n, int64_t k, const uint16_t* A, int64_t lda, const uint16_t* B, float* out, int64_t ldo, unsigned threads) {
  // U = the operand contiguous along p that is put in tile rows; V = the other, as pairs. rows_a (op(A)'s rows contiguous along p): U = A's m
  // rows, V = B's n columns (transposed while packed); else U = B's n columns (contiguous along p), V = A's columns (contiguous along i).
  const int64_t nu = rows_a ? m : n, nvv = rows_a ? n : m;
  const int64_t P = step_p(F), steps = (k + P - 1) / P;
  const int64_t ubk = (nu + 15) / 16, vbk = (nvv + 15) / 16;
  const uint64_t ubytes = uint64_t(ubk) * steps * kTile * 2, vbytes = uint64_t(vbk) * steps * v_tiles(F) * kTile * 2;
  if (ubytes + vbytes > kMaxPackedBytes) {
    stats().too_big.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  std::unique_ptr<uint16_t[]> ubuf(new uint16_t[ubytes / 2 + 32]), vbuf(new uint16_t[vbytes / 2 + 32]);
  uint16_t* const U = reinterpret_cast<uint16_t*>((reinterpret_cast<uintptr_t>(ubuf.get()) + 63) & ~uintptr_t(63));
  uint16_t* const V = reinterpret_cast<uint16_t*>((reinterpret_cast<uintptr_t>(vbuf.get()) + 63) & ~uintptr_t(63));
  std::atomic<bool> ok{true};
  const int64_t ustep = steps * kTile, vstep = steps * v_tiles(F) * kTile;
  pool_items(threads, ubk + vbk, [&](int64_t it) {
    bool good;
    if (it < ubk) good = rows_a ? pack_u_block<F>(A, lda, m, it * 16, k, steps, U + it * ustep) : pack_u_block<F>(B, k, n, it * 16, k, steps, U + it * ustep);
    else {
      const int64_t vb = it - ubk;
      good = rows_a ? pack_v_block_rows<F>(B, k, n, vb * 16, k, steps, V + vb * vstep) : pack_v_block_cols<F>(A, lda, m, vb * 16, k, steps, V + vb * vstep);
    }
    if (!good) ok.store(false, std::memory_order_relaxed);
  });
  if (!ok.load()) {
    stats().special.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  // Items: one V block (16 columns, every step: it stays in L2) against a run of up to kUPairs U block pairs, the V blocks in turn (an item
  // loads its V block once and streams the U pairs past it; the packed U side of a prefill is a few hundred KiB).
  constexpr int64_t kUPairs = 8;
  const int64_t upairs = (ubk + 1) / 2, uruns = (upairs + kUPairs - 1) / kUPairs;
  pool_items(threads, uruns * vbk, [&](int64_t it) {
    const int64_t vb = it / uruns, ur = it % uruns, v0 = vb * 16;
    const int64_t nv = std::min<int64_t>(16, nvv - v0);
    alignas(64) float c[2][256];
    tiles_begin();
    for (int64_t up = ur * kUPairs; up < std::min(upairs, (ur + 1) * kUPairs); ++up) {
      const int64_t u0 = up * 32;
      tiles<F>(U + 2 * up * ustep, 2 * up + 1 < ubk ? U + (2 * up + 1) * ustep : nullptr, V + vb * vstep, steps, c[0], c[1]);
      for (int h = 0; h < 2; ++h)
        for (int64_t r = 0; r < 16; ++r) {
          const int64_t u = u0 + h * 16 + r;
          if (u >= nu) break;
          if (rows_a)   // u = i, v = j
            for (int64_t q = 0; q < nv; ++q) out[u + (v0 + q) * ldo] = c[h][r * 16 + q];
          else          // u = j, v = i
            std::memcpy(out + u * ldo + v0, &c[h][r * 16], size_t(nv) * 4);
        }
    }
    tiles_end();
  });
  stats().products.fetch_add(1, std::memory_order_relaxed);
  stats().macs.fetch_add(uint64_t(m) * uint64_t(n) * uint64_t(k), std::memory_order_relaxed);
  return true;
}

}  // namespace detail

// out[i + j * ldo] = sum over p < k of op(A)[i, p] * B[j * k + p], i < m, j < n, f32, for operands held on the host:
//   rows_a: op(A)[i, p] = A[i * lda + p] (its rows contiguous along K); else op(A)[i, p] = A[p * lda + i] (its columns contiguous).
//   B: n columns of k elements, contiguous.
// False (out unspecified) when the host cannot (usable_without_switch), the shape is below kMinCols on either side, an operand holds an
// infinity or a NaN, or the packed operands would pass kMaxPackedBytes: the caller then runs its other path. Does not read the switch.
inline bool gemm16(Fmt fmt, bool rows_a, int64_t m, int64_t n, int64_t k, const uint16_t* A, int64_t lda, const uint16_t* B, float* out,
                   int64_t ldo, const Caps& caps, unsigned threads) {
  if (m < kMinCols || n < kMinCols || k <= 0 || !usable_without_switch(caps)) return false;
  return fmt == Fmt::F16 ? detail::gemm_t<Fmt::F16>(rows_a, m, n, k, A, lda, B, out, ldo, threads)
                         : detail::gemm_t<Fmt::Bf16>(rows_a, m, n, k, A, lda, B, out, ldo, threads);
}

inline void print_stats() {
  const char* q = std::getenv("VGPU_QUIET");
  if (q && q[0] == '1') return;
  const Stats& st = stats();
  std::fprintf(stderr, "vgpu turbo amx: on=1 hardware=%d permission=%d products=%llu gmacs=%.3f special=%llu too_big=%llu\n", int(hardware()),
               hardware() ? permission() : 0, (unsigned long long)st.products.load(), double(st.macs.load()) * 1e-9,
               (unsigned long long)st.special.load(), (unsigned long long)st.too_big.load());
}

#else
inline void print_stats() {}
inline bool hardware() { return false; }
inline int permission() { return -1; }
inline bool usable(const Caps&) { return false; }
inline bool usable_without_switch(const Caps&) { return false; }
inline bool gemm16(Fmt, bool, int64_t, int64_t, int64_t, const uint16_t*, int64_t, const uint16_t*, float*, int64_t, const Caps&, unsigned) { return false; }
#endif  // x86-64 GCC

}  // namespace vgpu::turbo_amx
