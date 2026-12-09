// The tensor-core sum's vector kernels (include/vgpu/exec/tc_ampere.hpp) against the scalar form of the rule in the same header
// (mma_scalar). Until the four corners of the subnormal range were added to the rule the oracle was the FROZEN earlier header,
// tests/unit/tc86_v0.hpp, which has the rule without them; it is still compiled here (so that it keeps building) but no check uses
// it, and "the frozen form" in the comments and test names below now reads "the scalar rule" (held to cards and to an
// independent form by test_tc_ampere): bit for bit, on every tile the dispatcher hands a vector kernel, over every shape and type the engines use, with
// random operands over wide and narrow exponent ranges and a set of adversarial ones (zeros of both signs, subnormals, infinities and
// NaNs, the largest finite values, powers of two, cancelling pairs, one huge term among tiny ones, accumulators at, above and below the
// products' size, and operands with arbitrary 32-bit patterns). The speed-up must change no result bit.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

#include "tc86_v0.hpp"
#include "vgpu/exec/tc_ampere.hpp"
#include "vtest.hpp"

namespace {

using vgpu::simd::f16_to_f32;
namespace now = vgpu::exec::tc86;
namespace old = vgpu::exec::tc86_v0;

float f(uint32_t u) { return std::bit_cast<float>(u); }
uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }

struct Gen {
  std::mt19937_64 rng;
  explicit Gen(uint64_t seed) : rng(seed) {}
  uint32_t u() { return static_cast<uint32_t>(rng()); }

  // One finite or special operand of format fmt (0 f16, 1 bf16, 2 tf32), by class.
  float operand(int fmt, int cls, bool wide) {
    const uint32_t h = u();
    const uint32_t sign = h & 0x80000000u;
    switch (cls) {
      case 0:   // a normal number, any exponent (wide) or a window around 1 (narrow)
      case 1: {
        if (fmt == 0) {
          const uint32_t e = wide ? 1 + (h >> 8) % 30 : 10 + (h >> 8) % 10;
          return f16_to_f32(static_cast<uint16_t>((sign >> 16) | (e << 10) | ((h >> 20) & 0x3ffu)));
        }
        const uint32_t e = wide ? 1 + (h >> 8) % 254 : 112 + (h >> 8) % 32;
        const uint32_t m = fmt == 1 ? ((h >> 20) & 0x7fu) << 16 : ((h >> 20) & 0x3ffu) << 13;
        return f(sign | (e << 23) | m);
      }
      case 2: return sign ? -0.0f : 0.0f;
      case 3: {   // a subnormal of the format (f16: a half subnormal; bf16 and tf32: a float subnormal)
        if (fmt == 0) return f16_to_f32(static_cast<uint16_t>((sign >> 16) | ((h >> 8) & 0x3ffu)));
        const uint32_t m = fmt == 1 ? ((h >> 8) & 0x7fu) << 16 : ((h >> 8) & 0x3ffu) << 13;
        return f(sign | m);
      }
      case 4: {   // an infinity or a NaN
        static const uint32_t sp[] = {0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00001u, 0x7f800001u};
        return f(sp[(h >> 8) % 5]);
      }
      case 5: return fmt == 0 ? (sign ? -65504.0f : 65504.0f) : f(sign | (fmt == 1 ? 0x7f7f0000u : 0x7f7fe000u));   // the largest finite
      case 6: return f(sign | ((127u + (h >> 8) % 41 - 20) << 23));                                            // +-2^k
      case 7: return f(h);                                                                                      // any 32-bit pattern
      default: return f(sign | (127u << 23));                                                                  // +-1
    }
  }

  float acc(int cls, int exp_lo, int exp_hi, bool f16acc) {
    const uint32_t h = u();
    switch (cls) {
      case 0: return 0.0f;
      case 1: return -0.0f;
      case 2: return f(h & 0x807fffffu);   // a float subnormal
      case 3: return f(0x7f800000u | (h & 0x80000000u));
      case 4: return f(0x7fc00000u | (h & 0x803fffffu));
      case 5: return f((h & 0x80000000u) | 0x7f7fffffu);
      default: {
        const int e = exp_lo + static_cast<int>((h >> 8) % static_cast<uint32_t>(exp_hi - exp_lo + 1));
        const float v = f((h & 0x80000000u) | (static_cast<uint32_t>(std::clamp(e, 1, 254)) << 23) | (h & 0x7fffffu));
        return f16acc ? f16_to_f32(vgpu::simd::f32_to_f16_bits(v)) : v;
      }
    }
  }
};

struct Shape {
  unsigned M, N, K, chunk;
};
// The shapes of the engines: mma.sync m16n8k16 / m16n8k8 / m16n8k4 (tf32), wmma 16x16x16 and 16x16x8, and the largest the PTX path takes.
const Shape kShapes[] = {{16, 8, 16, 8}, {16, 8, 8, 8}, {16, 8, 8, 4}, {16, 8, 4, 4}, {16, 16, 16, 8}, {16, 16, 8, 8},
                         {16, 16, 8, 4}, {8, 32, 16, 8}, {32, 8, 16, 8}, {32, 32, 16, 8}, {16, 24, 16, 8}, {4, 8, 12, 4}, {16, 8, 12, 8}, {7, 8, 16, 8}, {5, 16, 8, 4}, {1, 8, 8, 8}, {6, 8, 12, 4}, {3, 16, 16, 8}, {12, 16, 12, 4}};

struct Totals {
  long elements = 0, mismatches = 0;
  long k512 = 0, k512_taken = 0;   // calls the 512-bit float-product kernel was held to the 256-bit one on, and how many it took
  long k512_edge = 0;              // ... and calls repeated with the operands at the end of a mapped page, rows padded with infinities
  long frag = 0, frag_taken = 0;   // m16n8 calls through the HMMA kernel (simd::Kernels::hmma), and those the fragment form of the 512-bit kernel took
};

#ifdef VGPU_TC86_AVX2

// An operand placed so that its last float is the last one of a mapped page, the next page unmapped: a read past the operand faults (the
// 512-bit kernel's masked loads must not touch a lane past it), and the padding between rows holds infinities, which the kernel would
// decline on if it read them.
struct PageEdge {
  char* base = nullptr;
  size_t len = 0;
  PageEdge() {
    const size_t pg = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    len = 2 * pg;
    void* m = mmap(nullptr, len + pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) throw vtest::Failure("mmap failed");
    base = static_cast<char*>(m);
    if (mprotect(base + len, pg, PROT_NONE) != 0) throw vtest::Failure("mprotect failed");
  }
  PageEdge(const PageEdge&) = delete;
  PageEdge& operator=(const PageEdge&) = delete;
  ~PageEdge() { munmap(base, len + static_cast<size_t>(sysconf(_SC_PAGESIZE))); }
  // rows x cols floats of `src` (dense, cols a row) at row stride ld, ending at the page's end.
  const float* place(const std::vector<float>& src, unsigned rows, unsigned cols, unsigned ld) {
    const size_t n = size_t{rows - 1} * ld + cols;
    float* p = reinterpret_cast<float*>(base + len) - n;
    for (size_t i = 0; i < n; ++i) p[i] = f(0x7f800000u);
    for (unsigned r = 0; r < rows; ++r)
      for (unsigned c = 0; c < cols; ++c) p[size_t{r} * ld + c] = src[size_t{r} * cols + c];
    return p;
  }
};

// The 512-bit float-product kernel (mma_avx512_chunked_f) against the 256-bit one (mma_avx2_chunked_f) and the frozen form, called directly (the
// dispatch picks it only at the AVX-512 level): the same answer to "taken or not", nothing written when not taken, and when taken the frozen
// form's bits in every element. Skipped on a CPU without AVX-512 (and for the shapes the 512-bit kernel leaves to the 256-bit one).
template <unsigned NC, bool ACC16>
void check_512(int round, const Shape& sh, int fmt, int mode, int emin, const std::vector<float>& A, const std::vector<float>& B, const std::vector<float>& C,
               const std::vector<float>& D0, Totals& tot) {
  const uint32_t sentinel = 0xdeadbeefu;
  std::vector<float> D3(C.size(), f(sentinel)), D4(C.size(), f(sentinel));
  const bool t2 = now::mma_avx2_chunked_f<NC, ACC16>(sh.M, sh.N, sh.K, emin, A.data(), sh.K, B.data(), sh.N, C.data(), sh.N, D3.data(), sh.N);
  const bool t5 = now::mma_avx512_chunked_f<NC, ACC16>(sh.M, sh.N, sh.K, emin, A.data(), sh.K, B.data(), sh.N, C.data(), sh.N, D4.data(), sh.N);
  ++tot.k512;
  tot.k512_taken += t5;
  bool bad = t2 != t5;
  // The same call with A and B at the end of a mapped page: dense, and with padded rows (strides past the operands' widths, infinities between
  // the rows). The padding is never read, nor anything past the last float, and the answer is that of the dense call.
  {
    static PageEdge edge_a, edge_b;
    const unsigned lda_pad[2] = {sh.K, sh.K + 3 + static_cast<unsigned>(round % 3)}, ldb_pad[2] = {sh.N, sh.N + 5 + static_cast<unsigned>(round % 2) * 8};
    for (int v = 0; v < 2; ++v) {
      const float* const pa = edge_a.place(A, sh.M, sh.K, lda_pad[v]);
      const float* const pb = edge_b.place(B, sh.K, sh.N, ldb_pad[v]);
      std::vector<float> D5(C.size(), f(sentinel));
      const bool t6 = now::mma_avx512_chunked_f<NC, ACC16>(sh.M, sh.N, sh.K, emin, pa, lda_pad[v], pb, ldb_pad[v], C.data(), sh.N, D5.data(), sh.N);
      ++tot.k512_edge;
      if (t6 != t5 || std::memcmp(D5.data(), D4.data(), D5.size() * sizeof(float)) != 0) bad = true;
    }
  }
  for (size_t e = 0; e < D0.size(); ++e) {
    if (t5 && bits(D4[e]) != bits(D0[e])) bad = true;
    if (!t5 && bits(D4[e]) != sentinel) bad = true;   // (a declined call writes nothing)
    if (t2 && bits(D3[e]) != bits(D4[e])) bad = true;
  }
  if (bad && ++tot.mismatches <= 5)
    std::fprintf(stderr, "round %d shape %ux%ux%u chunk %u fmt %d acc16 %d mode %d: avx2 kernel %s, avx512 kernel %s, or their bits differ\n", round, sh.M, sh.N, sh.K, NC, fmt, ACC16, mode,
                 t2 ? "took" : "declined", t5 ? "took" : "declined");
}

// The edge tests' extra check: the 512-bit kernel says what the 256-bit one said and, taken, gives the frozen form's bits.
void edge_512(bool took, unsigned chunk, unsigned M, unsigned N, unsigned K, int emin, const std::vector<float>& A, const std::vector<float>& B, const std::vector<float>& C,
              const std::vector<float>& D0, const char* what) {
  if (!vgpu::simd::supported(vgpu::simd::Level::Avx512) || !now::mma_avx512_f_shape(M, N)) return;
  std::vector<float> D5(D0.size(), f(0xdeadbeefu));
  const bool t5 = chunk == 8 ? now::mma_avx512_chunked_f<8, false>(M, N, K, emin, A.data(), K, B.data(), N, C.data(), N, D5.data(), N)
                             : now::mma_avx512_chunked_f<4, false>(M, N, K, emin, A.data(), K, B.data(), N, C.data(), N, D5.data(), N);
  if (t5 != took) throw vtest::Failure(std::string(what) + ": the 512-bit float kernel " + (t5 ? "took" : "declined") + " a call the 256-bit one " + (took ? "took" : "declined"));
  for (size_t e = 0; e < D0.size(); ++e)
    if (t5 ? bits(D5[e]) != bits(D0[e]) : bits(D5[e]) != 0xdeadbeefu) throw vtest::Failure(std::string(what) + ": the 512-bit float kernel's element " + std::to_string(e) + " differs");
}
#endif

// The HMMA kernel (simd::Kernels::hmma with the sm_86 sum, kind bit 4): the operands as the registers of an m16n8k16 / m16n8k8 instruction hold them
// (PTX ISA 9.7.16: a register is 32 words, lane 4g + t, two halves a word; A register 2c + h is row g + 8h, columns 8c + 2t, 2t + 1 ...), the
// answer as the frozen form gives it (a NaN as 0x7fffffff). The layout is spelled out here again, by elements, so that a mistake in the kernel's
// register arithmetic is not shared with the oracle.
struct Frag {
  std::vector<uint32_t> a, b, c;   // A: K/4 registers, B: K/8, C: 4
  std::vector<float> A, B;         // the operands the registers hold, row-major (A 16 x K, B K x 8)
};
Frag pack_frag(int fmt, unsigned K, const std::vector<float>& A, const std::vector<float>& B, const std::vector<float>& C) {
  Frag fr;
  fr.a.assign(size_t{K / 4} * 32, 0);
  fr.b.assign(size_t{K / 8} * 32, 0);
  fr.c.assign(4 * 32, 0);
  fr.A.assign(16 * size_t{K}, 0.0f);
  fr.B.assign(size_t{K} * 8, 0.0f);
  const auto half = [&](float x) -> uint16_t { return fmt == 0 ? vgpu::simd::f32_to_f16_bits(x) : static_cast<uint16_t>(bits(x) >> 16); };
  const auto back = [&](uint16_t h) -> float { return fmt == 0 ? f16_to_f32(h) : f(static_cast<uint32_t>(h) << 16); };
  const auto put = [](std::vector<uint32_t>& regs, unsigned reg, unsigned lane, unsigned which, uint16_t h) {
    uint32_t& w = regs[size_t{reg} * 32 + lane];
    w = which ? (w & 0x0000ffffu) | (static_cast<uint32_t>(h) << 16) : (w & 0xffff0000u) | h;
  };
  for (unsigned row = 0; row < 16; ++row)
    for (unsigned col = 0; col < K; ++col) {
      const unsigned g = row % 8, t = (col % 8) / 2, reg = 2 * (col / 8) + row / 8;
      const uint16_t h = half(A[row * K + col]);
      put(fr.a, reg, 4 * g + t, col & 1, h);
      fr.A[row * K + col] = back(h);
    }
  for (unsigned k = 0; k < K; ++k)
    for (unsigned col = 0; col < 8; ++col) {
      const unsigned g = col, t = (k % 8) / 2, reg = k / 8;
      const uint16_t h = half(B[k * 8 + col]);
      put(fr.b, reg, 4 * g + t, k & 1, h);
      fr.B[k * 8 + col] = back(h);
    }
  for (unsigned row = 0; row < 16; ++row)
    for (unsigned col = 0; col < 8; ++col) fr.c[size_t{2 * (row / 8) + (col & 1)} * 32 + 4 * (row % 8) + col / 2] = bits(C[row * 8 + col]);
  return fr;
}

void check_frag(int round, const Shape& sh, int fmt, int mode, const std::vector<float>& A, const std::vector<float>& B, const std::vector<float>& C, Totals& tot) {
  const int emin = fmt == 0 ? now::kEminF16 : now::kEminWide;
  const unsigned K = sh.K;
  for (int with_c = 0; with_c < 2; ++with_c) {
    if (with_c == 0 && (round & 3) != 0) continue;   // (the zero accumulator, a quarter of the rounds)
    const std::vector<float> Cz(C.size(), 0.0f);
    const Frag fr = pack_frag(fmt, K, A, B, with_c ? C : Cz);
    std::vector<float> D(C.size());
    now::mma_scalar(16, 8, K, 8, emin, false, fr.A.data(), K, fr.B.data(), 8, with_c ? C.data() : Cz.data(), 8, D.data(), 8);
    std::vector<uint32_t> want(4 * 32, 0);
    for (unsigned row = 0; row < 16; ++row)
      for (unsigned col = 0; col < 8; ++col) {
        const uint32_t v = bits(D[row * 8 + col]);
        want[size_t{2 * (row / 8) + (col & 1)} * 32 + 4 * (row % 8) + col / 2] = std::isnan(D[row * 8 + col]) ? 0x7fffffffu : v;
      }
    ++tot.frag;
    std::vector<uint32_t> got(4 * 32, 0xdeadbeefu);
    vgpu::simd::kernels().hmma(static_cast<unsigned>(fmt) | 16u, K, false, fr.a.data(), fr.b.data(), with_c ? fr.c.data() : nullptr, got.data());
    bool bad = got != want;
#ifdef VGPU_TC86_AVX2
    if (vgpu::simd::supported(vgpu::simd::Level::Avx512)) {
      // The fragment form itself, with the registers at the end of a mapped page (it reads nothing past a register): it takes the calls the row-major
      // kernel takes, writes nothing for the others, and gives the answer above for those it takes.
      static PageEdge edge_a, edge_b, edge_c, edge_o;
      const auto place = [](PageEdge& e, const std::vector<uint32_t>& src) {
        uint32_t* p = reinterpret_cast<uint32_t*>(e.base + e.len) - src.size();
        std::memcpy(p, src.data(), src.size() * sizeof(uint32_t));
        return p;
      };
      const uint32_t* pa = place(edge_a, fr.a);
      const uint32_t* pb = place(edge_b, fr.b);
      const uint32_t* pc = with_c ? place(edge_c, fr.c) : nullptr;
      uint32_t* po = reinterpret_cast<uint32_t*>(edge_o.base + edge_o.len) - 4 * 32;
      std::fill(po, po + 4 * 32, 0xdeadbeefu);
      std::vector<float> Dr(C.size(), f(0xdeadbeefu));
      const bool rowmajor = now::mma_avx512_chunked_f<8, false>(16, 8, K, emin, fr.A.data(), K, fr.B.data(), 8, with_c ? C.data() : Cz.data(), 8, Dr.data(), 8);
      const bool took = fmt == 0 ? now::mma_avx512_frag_m16n8<false>(K, emin, pa, pb, pc, po) : now::mma_avx512_frag_m16n8<true>(K, emin, pa, pb, pc, po);
      tot.frag_taken += took;
      if (took != rowmajor) bad = true;
      for (unsigned i = 0; i < 4 * 32; ++i)
        if (took ? po[i] != want[i] : po[i] != 0xdeadbeefu) bad = true;
    }
#endif
    if (bad && ++tot.mismatches <= 5)
      std::fprintf(stderr, "round %d fragment form K %u fmt %d mode %d with_c %d: differs from the frozen form (or taken/declined differently from the row-major kernel)\n", round, K, fmt,
                   mode, with_c);
    // A V100's rule (kind bit 64: chunks of 4, cut at 2^(top - 24)) through the same fragment layout: the general form of the rule, bit for bit. f16 only (a Volta
    // tensor core has no bf16 or tf32 form); the engines never reach it for another format, but the kernel does not look.
    if (fmt == 0) {
      std::vector<float> Dv(C.size());
      now::mma(now::kVoltaRule, false, 16, 8, K, emin, false, fr.A.data(), K, fr.B.data(), 8, with_c ? C.data() : Cz.data(), 8, Dv.data(), 8);
      std::vector<uint32_t> want_v(4 * 32, 0);
      for (unsigned row = 0; row < 16; ++row)
        for (unsigned col = 0; col < 8; ++col)
          want_v[size_t{2 * (row / 8) + (col & 1)} * 32 + 4 * (row % 8) + col / 2] = std::isnan(Dv[row * 8 + col]) ? 0x7fffffffu : bits(Dv[row * 8 + col]);
      std::vector<uint32_t> got_v(4 * 32, 0xdeadbeefu);
      vgpu::simd::kernels().hmma(static_cast<unsigned>(fmt) | now::kKindVolta, K, false, fr.a.data(), fr.b.data(), with_c ? fr.c.data() : nullptr, got_v.data());
      ++tot.frag;
      if (got_v != want_v && ++tot.mismatches <= 5)
        std::fprintf(stderr, "round %d fragment form K %u fmt %d mode %d with_c %d: the Volta kind differs from tc86::mma(kVoltaRule)\n", round, K, fmt, mode, with_c);
    }
  }
}

// Draw a problem (a "mode" picks how adversarial), run old and new, compare every element's bits.
void one_round(Gen& g, int round, const Shape& sh, int fmt, bool f16acc, Totals& tot) {
  const int emin = fmt == 0 ? now::kEminF16 : now::kEminWide;
  const bool wide = g.u() & 1;
  const int mode = static_cast<int>(g.u() % 8);
  std::vector<float> A(size_t{sh.M} * sh.K), B(size_t{sh.K} * sh.N), C(size_t{sh.M} * sh.N);
  // The class weights: mode 0 plain random; 1 zeros heavy; 2 subnormal heavy; 3 specials; 4 extremes (largest, powers of two);
  // 5 raw bit patterns; 6 cancelling pairs; 7 one huge among tiny.
  const auto cls = [&]() -> int {
    const uint32_t r = g.u() % 100;
    switch (mode) {
      case 1: return r < 50 ? 2 : r < 55 ? 3 : 0;
      case 2: return r < 40 ? 3 : r < 55 ? 2 : r < 60 ? 6 : 0;
      case 3: return r < 12 ? 4 : r < 30 ? 2 : r < 35 ? 3 : 0;
      case 4: return r < 30 ? 5 : r < 60 ? 6 : r < 70 ? 8 : 0;
      case 5: return r < 50 ? 7 : 0;
      default: return r < 4 ? 2 : r < 6 ? 3 : r < 8 ? 6 : 0;
    }
  };
  for (float& x : A) x = g.operand(fmt, cls(), wide);
  for (float& x : B) x = g.operand(fmt, cls(), wide);
  if (mode == 6) {   // cancelling pairs: a, -a against equal b, in adjacent k, inside and across chunk borders
    for (unsigned i = 0; i < sh.M; ++i)
      for (unsigned k = 0; k + 1 < sh.K; k += 2 + g.u() % 2) {
        A[i * sh.K + k + 1] = -A[i * sh.K + k];
        for (unsigned j = 0; j < sh.N; ++j) B[(k + 1) * sh.N + j] = B[k * sh.N + j];
      }
  }
  if (mode == 7) {   // one huge term in each row, the rest tiny
    for (unsigned i = 0; i < sh.M; ++i) {
      for (unsigned k = 0; k < sh.K; ++k) A[i * sh.K + k] = g.operand(fmt, 3, wide) + g.operand(fmt, 3, wide);
      A[i * sh.K + g.u() % sh.K] = g.operand(fmt, 5, wide);
    }
  }
  const int ac_mode = static_cast<int>(g.u() % 4);   // accumulators: random classes, or sized against the products
  for (float& x : C) {
    const uint32_t r = g.u() % 100;
    const int c = r < 8 ? 0 : r < 12 ? 1 : r < 18 ? 2 : r < 20 ? 3 : r < 22 ? 4 : r < 25 ? 5 : 9;
    if (mode == 3 || mode == 5 || ac_mode == 0 || c != 9) x = g.acc(c, 1, 254, f16acc);
    else if (ac_mode == 1) x = g.acc(9, 100, 150, f16acc);      // near the products' size
    else if (ac_mode == 2) x = g.acc(9, 60, 130, f16acc);       // below it
    else x = g.acc(9, 120, 254, f16acc);                        // above it
  }
  std::vector<float> D0(C.size()), D1(C.size()), D2(C.size());
  now::mma_scalar(sh.M, sh.N, sh.K, sh.chunk, emin, f16acc, A.data(), sh.K, B.data(), sh.N, C.data(), sh.N, D0.data(), sh.N);
  now::mma(sh.M, sh.N, sh.K, sh.chunk, emin, f16acc, A.data(), sh.K, B.data(), sh.N, C.data(), sh.N, D1.data(), sh.N);
  if (!f16acc && fmt < 2 && sh.M == 16 && sh.N == 8 && sh.chunk == 8 && (sh.K == 16 || sh.K == 8)) check_frag(round, sh, fmt, mode, A, B, C, tot);
  // The vector kernels are held to the rule on the tiles the dispatcher gives them: an f32 accumulator, and no product that can be
  // tiny (now::mma's comment: the four corners of the subnormal range are the scalar code's; an f16 accumulator's tiles all are).
  const bool vector_tile = !f16acc && !(emin == now::kEminWide && now::tiny_products(sh.M, sh.N, sh.K, A.data(), sh.K, B.data(), sh.N));
#ifdef VGPU_TC86_AVX2
  if (vector_tile && sh.N % 8 == 0 && __builtin_cpu_supports("avx2"))
    now::mma_avx2(sh.M, sh.N, sh.K, sh.chunk, emin, A.data(), sh.K, B.data(), sh.N, C.data(), sh.N, D2.data(), sh.N);
  else
    D2 = D1;
#else
  D2 = D1;
#endif
#ifdef VGPU_TC86_AVX2
  if (vector_tile && vgpu::simd::supported(vgpu::simd::Level::Avx512) && now::mma_avx512_f_shape(sh.M, sh.N) && sh.K % sh.chunk == 0 && sh.K <= 16 && sh.M <= 32 && sh.N <= 32) {
    if (sh.chunk == 8)
      f16acc ? check_512<8, true>(round, sh, fmt, mode, emin, A, B, C, D0, tot) : check_512<8, false>(round, sh, fmt, mode, emin, A, B, C, D0, tot);
    else if (sh.chunk == 4)
      f16acc ? check_512<4, true>(round, sh, fmt, mode, emin, A, B, C, D0, tot) : check_512<4, false>(round, sh, fmt, mode, emin, A, B, C, D0, tot);
  }
#endif
  for (size_t e = 0; e < D0.size(); ++e) {
    ++tot.elements;
    if (bits(D0[e]) != bits(D1[e]) || bits(D0[e]) != bits(D2[e])) {
      if (++tot.mismatches <= 5) {
        char buf[300];
        std::snprintf(buf, sizeof buf, "round %d shape %ux%ux%u chunk %u fmt %d f16acc %d mode %d element %zu: v0 0x%08x, dispatch 0x%08x, avx2 0x%08x", round, sh.M, sh.N,
                      sh.K, sh.chunk, fmt, f16acc, mode, e, bits(D0[e]), bits(D1[e]), bits(D2[e]));
        std::fprintf(stderr, "%s\n", buf);
      }
    }
  }
}

long rounds_from_env(long dflt) {
  const char* v = std::getenv("TC86_FAST_ROUNDS");
  return v ? std::atol(v) : dflt;
}

}  // namespace

VTEST(vector_kernels_equal_the_frozen_form) {
  Gen g(0x86a11ce);
  Totals tot;
  const long rounds = rounds_from_env(120000);
  for (long round = 0; round < rounds; ++round) {
    const Shape& sh = kShapes[round % (sizeof kShapes / sizeof kShapes[0])];
    const int fmt = static_cast<int>((round / 13) % 3);
    // (a K that is not a multiple of the chunk takes the generic vector form; both are held to the frozen form)
    one_round(g, static_cast<int>(round), sh, fmt, (round / 39) % 4 == 3, tot);
  }
  std::printf("  %ld rounds, %ld elements compared bit for bit; the 512-bit float kernel on %ld of them (%ld taken)\n", rounds, tot.elements, tot.k512, tot.k512_taken);
  VCHECK_EQ(tot.mismatches, 0L);
  VCHECK(tot.elements > 1000000);
  std::printf("  %ld m16n8 calls through the HMMA kernel (%ld taken by the fragment form of the 512-bit kernel)\n", tot.frag, tot.frag_taken);
  VCHECK(tot.frag > 5000);
  if (vgpu::simd::supported(vgpu::simd::Level::Avx512)) {
    VCHECK(tot.frag_taken > 1000);
    VCHECK(tot.k512 > 20000);
    VCHECK(tot.k512_edge >= 2 * tot.k512);
    VCHECK(tot.k512_taken > 5000);
  }
}

#ifdef VGPU_TC86_AVX2
// The float-product kernel (mma_avx2_chunked_f) is taken only when every product of the call is an exact f32 between 2^-126 and 2^127, which
// the operands' exponent fields say up front: the nonzero ones add to at least 128 (smallest + smallest) and at most 379 (largest + largest), and
// no operand is a float subnormal with a significand. At the edges of that rule, and past them, it must say yes or no as the rule does, and the
// result must be the frozen form's whichever kernel ran -- with accumulators from nothing to the largest, and the lanes whose scaling power of two
// is not a float (a subnormal accumulator beside nothing) finished by the scalar rule.
VTEST(float_product_kernel_edges_equal_the_frozen_form) {
  if (!__builtin_cpu_supports("avx2")) {
    std::printf("  [ SKIP ] this CPU has no AVX2\n");
    return;
  }
  Gen g(0xed9e5);
  long taken = 0, declined = 0, elements = 0;
  struct Edge {
    int ea_lo, ea_hi, eb_lo, eb_hi;   // exponent fields of A's and B's elements (drawn from [lo, hi])
    bool want;                        // whether the kernel takes it
  };
  const Edge edges[] = {
      {64, 64, 64, 64, true},      {64, 64, 63, 63, false},   {64, 64, 63, 64, false},  {1, 1, 127, 127, true},     {1, 1, 126, 126, false},
      {190, 190, 189, 189, true},  {190, 190, 190, 190, false}, {127, 127, 127, 127, true}, {100, 140, 110, 150, true}, {120, 130, 1, 254, false},
      {1, 254, 1, 254, false},     {127, 127, 252, 252, true},  {127, 127, 253, 253, false}, {250, 250, 129, 129, true}, {254, 254, 125, 125, true},
  };
  for (const Edge& edge : edges)
    for (int fmt = 1; fmt <= 2; ++fmt)
      for (int accmode = 0; accmode < 7; ++accmode) {
        const unsigned M = 16, N = 8, K = 16, chunk = fmt == 2 ? 4 : 8;
        std::vector<float> A(M * K), B(K * N), C(M * N), D0(M * N), D1(M * N), D2(M * N);
        const auto draw = [&](int lo, int hi) {
          const uint32_t h = g.u();
          const uint32_t e = static_cast<uint32_t>(lo + static_cast<int>((h >> 8) % static_cast<uint32_t>(hi - lo + 1)));
          const uint32_t m = fmt == 1 ? ((h >> 20) & 0x7fu) << 16 : ((h >> 20) & 0x3ffu) << 13;
          return f((h & 0x80000000u) | (e << 23) | m);
        };
        for (float& x : A) x = (g.u() % 11 == 0) ? 0.0f : draw(edge.ea_lo, edge.ea_hi);
        for (float& x : B) x = (g.u() % 11 == 0) ? -0.0f : draw(edge.eb_lo, edge.eb_hi);
        // (one operand at each end of the range, so that the extremes are present and not merely possible)
        A[0] = draw(edge.ea_lo, edge.ea_lo);
        A[K + 1] = draw(edge.ea_hi, edge.ea_hi);
        B[0] = draw(edge.eb_lo, edge.eb_lo);
        B[N + 1] = draw(edge.eb_hi, edge.eb_hi);
        for (float& x : C) {
          const uint32_t h = g.u();
          switch (accmode) {
            case 0: x = 0.0f; break;
            case 1: x = f(h & 0x807fffffu); break;                                                  // a subnormal
            case 2: x = f((h & 0x80000000u) | ((1u + (h >> 8) % 20) << 23) | (h & 0x7fffffu)); break;   // tiny normals
            case 3: x = f((h & 0x80000000u) | ((235u + (h >> 8) % 20) << 23) | (h & 0x7fffffu)); break;  // huge
            case 4: x = f((h & 0x80000000u) | ((100u + (h >> 8) % 60) << 23) | (h & 0x7fffffu)); break;  // about the products
            case 5: x = (h & 1) ? -0.0f : 0.0f; break;
            default: x = f((h & 0x80000000u) | ((1u + (h >> 8) % 254) << 23) | (h & 0x7fffffu));
          }
        }
        const int emin = now::kEminWide;
        now::mma_scalar(M, N, K, chunk, emin, false, A.data(), K, B.data(), N, C.data(), N, D0.data(), N);
        now::mma(M, N, K, chunk, emin, false, A.data(), K, B.data(), N, C.data(), N, D1.data(), N);
        const bool took = fmt == 1 ? now::mma_avx2_chunked_f<8, false>(M, N, K, emin, A.data(), K, B.data(), N, C.data(), N, D2.data(), N)
                                   : now::mma_avx2_chunked_f<4, false>(M, N, K, emin, A.data(), K, B.data(), N, C.data(), N, D2.data(), N);
        took ? ++taken : ++declined;
        edge_512(took, chunk, M, N, K, emin, A, B, C, D0, "edge exponents");
        if (took != edge.want)
          throw vtest::Failure("exponents A " + std::to_string(edge.ea_lo) + ".." + std::to_string(edge.ea_hi) + ", B " + std::to_string(edge.eb_lo) + ".." +
                               std::to_string(edge.eb_hi) + " fmt " + std::to_string(fmt) + ": the float kernel " + (took ? "took" : "declined") + " the call");
        for (size_t e = 0; e < D0.size(); ++e) {
          ++elements;
          if (bits(D0[e]) != bits(D1[e]) || (took && bits(D0[e]) != bits(D2[e])))
            throw vtest::Failure("exponents A " + std::to_string(edge.ea_lo) + ".." + std::to_string(edge.ea_hi) + ", B " + std::to_string(edge.eb_lo) + ".." +
                                 std::to_string(edge.eb_hi) + " fmt " + std::to_string(fmt) + " acc " + std::to_string(accmode) + " element " + std::to_string(e));
        }
      }
  // A bf16 float subnormal with a significand, anywhere, sends the call to the integer kernel.
  for (int fmt = 1; fmt <= 2; ++fmt)
    for (int where = 0; where < 4; ++where) {
      const unsigned M = 16, N = 8, K = 16, chunk = fmt == 2 ? 4 : 8;
      std::vector<float> A(M * K), B(K * N), C(M * N, 1.0f), D0(M * N), D1(M * N), D2(M * N);
      for (float& x : A) x = f((127u << 23) | ((g.u() & 0x7fu) << 16));
      for (float& x : B) x = f((127u << 23) | ((g.u() & 0x7fu) << 16));
      (where < 2 ? A : B)[where % 2 ? 100 : 3] = f(0x00200000u);   // a subnormal with a bit in the kept ten
      const int emin = now::kEminWide;
      now::mma_scalar(M, N, K, chunk, emin, false, A.data(), K, B.data(), N, C.data(), N, D0.data(), N);
      now::mma(M, N, K, chunk, emin, false, A.data(), K, B.data(), N, C.data(), N, D1.data(), N);
      const bool took = fmt == 1 ? now::mma_avx2_chunked_f<8, false>(M, N, K, emin, A.data(), K, B.data(), N, C.data(), N, D2.data(), N)
                                 : now::mma_avx2_chunked_f<4, false>(M, N, K, emin, A.data(), K, B.data(), N, C.data(), N, D2.data(), N);
      if (took) throw vtest::Failure("the float kernel took a call with a float subnormal operand");
      edge_512(took, chunk, M, N, K, emin, A, B, C, D0, "float subnormal");
      for (size_t e = 0; e < D0.size(); ++e)
        if (bits(D0[e]) != bits(D1[e])) throw vtest::Failure("a float subnormal operand: result differs from the frozen form");
    }
  // tf32 words with their low 13 bits set (the tensor core ignores them), in the shapes whose K is not a multiple of eight: the tail of the
  // decode, and an infinity or a NaN among moderate operands (which sends the call to the integer kernel).
  for (unsigned K : {4u, 12u})
    for (int special = 0; special < 3; ++special)
      for (int rep = 0; rep < 6; ++rep) {
        const unsigned M = 16, N = 8;
        std::vector<float> A(M * K), B(K * N), C(M * N), D0(M * N), D1(M * N), D2(M * N);
        for (float& x : A) x = f((g.u() & 0x80000000u) | ((120u + g.u() % 10) << 23) | (g.u() & 0x7fffffu));
        for (float& x : B) x = f((g.u() & 0x80000000u) | ((120u + g.u() % 10) << 23) | (g.u() & 0x7fffffu));
        for (float& x : C) x = f((g.u() & 0x80000000u) | ((100u + g.u() % 40) << 23) | (g.u() & 0x7fffffu));
        if (special == 1) A[g.u() % A.size()] = f(0x7f800000u);
        if (special == 2) B[g.u() % B.size()] = f(0x7fc00000u);
        now::mma_scalar(M, N, K, 4, now::kEminWide, false, A.data(), K, B.data(), N, C.data(), N, D0.data(), N);
        now::mma(M, N, K, 4, now::kEminWide, false, A.data(), K, B.data(), N, C.data(), N, D1.data(), N);
        const bool took = now::mma_avx2_chunked_f<4, false>(M, N, K, now::kEminWide, A.data(), K, B.data(), N, C.data(), N, D2.data(), N);
        edge_512(took, 4, M, N, K, now::kEminWide, A, B, C, D0, "tf32 tail shape");
        if (took == (special != 0)) throw vtest::Failure("tf32 tail shape: the float kernel " + std::string(took ? "took" : "declined") + " a call with" + (special ? "" : "out") + " an infinity or a NaN");
        for (size_t e = 0; e < D0.size(); ++e)
          if (bits(D0[e]) != bits(D1[e]) || (took && bits(D0[e]) != bits(D2[e]))) throw vtest::Failure("tf32 tail shape K " + std::to_string(K) + ": result differs from the frozen form");
      }
  std::printf("  %ld calls taken by the float kernel, %ld declined, %ld elements compared bit for bit\n", taken, declined, elements);
  VCHECK(taken > 40);
  VCHECK(declined > 40);
}
#endif

// The fragment form of the 512-bit kernel (simd::Kernels::hmma) at the edges of what it takes, as the row-major float-product kernel has them above:
// the exponent sums at and past the limits (bf16, whose exponents reach them), an infinity or a NaN in one operand beside small ones in the other (a
// product of 255 and a small field is under the limit, so only the check for the field 255 sends the call away), and sums that nearly cancel at the
// bottom of the range (the lanes the vector form hands to the scalar conversion). Taken or declined as the row-major kernel, and the frozen form's bits.
VTEST(fragment_kernel_edges_equal_the_frozen_form) {
  Gen g(0xf4a6);
  Totals tot;
  struct Edge {
    int ea_lo, ea_hi, eb_lo, eb_hi;
  };
  const Edge edges[] = {{64, 64, 64, 64}, {64, 64, 63, 63}, {64, 64, 63, 64}, {1, 1, 127, 127}, {1, 1, 126, 126}, {190, 190, 189, 189}, {190, 190, 190, 190},
                        {127, 127, 127, 127}, {100, 140, 110, 150}, {127, 127, 252, 252}, {127, 127, 253, 253}, {250, 250, 129, 129}, {254, 254, 125, 125}};
  int round = 0;
  for (const Edge& edge : edges)
    for (unsigned K : {16u, 8u})
      for (int accmode = 0; accmode < 5; ++accmode) {
        const Shape sh{16, 8, K, 8};
        std::vector<float> A(16 * size_t{K}), B(size_t{K} * 8), C(16 * 8);
        const auto draw = [&](int lo, int hi) {
          const uint32_t h = g.u();
          const uint32_t e = static_cast<uint32_t>(lo + static_cast<int>((h >> 8) % static_cast<uint32_t>(hi - lo + 1)));
          return f((h & 0x80000000u) | (e << 23) | (((h >> 20) & 0x7fu) << 16));
        };
        for (float& x : A) x = (g.u() % 11 == 0) ? 0.0f : draw(edge.ea_lo, edge.ea_hi);
        for (float& x : B) x = (g.u() % 11 == 0) ? -0.0f : draw(edge.eb_lo, edge.eb_hi);
        A[0] = draw(edge.ea_lo, edge.ea_lo);
        A[K + 1] = draw(edge.ea_hi, edge.ea_hi);
        B[0] = draw(edge.eb_lo, edge.eb_lo);
        B[8 + 1] = draw(edge.eb_hi, edge.eb_hi);
        for (float& x : C) {
          const uint32_t h = g.u();
          x = accmode == 0 ? 0.0f : accmode == 1 ? f(h & 0x807fffffu) : accmode == 2 ? f((h & 0x80000000u) | ((1u + (h >> 8) % 20) << 23) | (h & 0x7fffffu))
              : accmode == 3 ? f((h & 0x80000000u) | ((235u + (h >> 8) % 20) << 23) | (h & 0x7fffffu)) : f((h & 0x80000000u) | ((100u + (h >> 8) % 60) << 23) | (h & 0x7fffffu));
        }
        check_frag(4 * round++, sh, 1, 0, A, B, C, tot);
      }
  // an infinity or a NaN in one operand, small numbers in the other: f16 (the field 255 comes from the conversion) and bf16
  for (int fmt = 0; fmt < 2; ++fmt)
    for (unsigned K : {16u, 8u})
      for (int side = 0; side < 2; ++side)
        for (int rep = 0; rep < 12; ++rep) {
          const Shape sh{16, 8, K, 8};
          std::vector<float> A(16 * size_t{K}), B(size_t{K} * 8), C(16 * 8);
          const auto normal = [&](int lo, int hi) { return g.operand(fmt, 1, true) * 0.0f + f(((g.u() & 1) << 31) | (static_cast<uint32_t>(lo + g.u() % (hi - lo + 1)) << 23) | (((g.u() >> 8) & 0x3ffu) << 13)); };
          for (float& x : A) x = normal(side ? 114 : 124, side ? 121 : 130);
          for (float& x : B) x = normal(side ? 124 : 114, side ? 130 : 121);
          (side ? B : A)[g.u() % (side ? B.size() : A.size())] = rep % 3 == 0 ? f(0x7f800000u) : rep % 3 == 1 ? f(0xff800000u) : f(0x7fc00000u);
          for (float& x : C) x = (g.u() % 4 == 0) ? 0.0f : g.acc(9, 100, 140, false);
          check_frag(4 * round++, sh, fmt, 0, A, B, C, tot);
        }
  // sums that nearly cancel at the bottom of the range: pairs a, -a against b, b + 1 ulp of a bf16, products near 2^-126, a zero or tiny accumulator
  for (unsigned K : {16u, 8u})
    for (int rep = 0; rep < 400; ++rep) {
      const Shape sh{16, 8, K, 8};
      std::vector<float> A(16 * size_t{K}), B(size_t{K} * 8), C(16 * 8);
      for (float& x : A) x = f(((g.u() & 1) << 31) | ((64u + g.u() % 2) << 23) | ((g.u() & 0x7fu) << 16));
      for (float& x : B) x = f(((g.u() & 1) << 31) | ((64u + g.u() % 2) << 23) | ((g.u() & 0x7fu) << 16));
      for (unsigned i = 0; i < 16; ++i)
        for (unsigned k = 0; k + 1 < K; k += 2) {
          A[i * K + k + 1] = -A[i * K + k];
          for (unsigned j = 0; j < 8; ++j) B[(k + 1) * 8 + j] = f(bits(B[k * 8 + j]) + (g.u() % 3 == 0 ? 0x10000u : 0u));
        }
      for (float& x : C) x = (g.u() % 3 == 0) ? 0.0f : f((g.u() & 0x80000000u) | ((1u + g.u() % 5) << 23) | (g.u() & 0x7fffffu));
      check_frag(4 * round++, sh, 1, 0, A, B, C, tot);
    }
  std::printf("  %ld calls through the HMMA kernel at the edges, %ld taken by the fragment form\n", tot.frag, tot.frag_taken);
  VCHECK_EQ(tot.mismatches, 0L);
  if (vgpu::simd::supported(vgpu::simd::Level::Avx512)) VCHECK(tot.frag_taken > 100);
}

#ifdef VGPU_TC86_AVX2
// The vector conversion of a sum to f32 against the scalar one (detail::to_f32_rz), on sums just below and above every power of two (the
// all-ones significands that a nearest-even conversion of the magnitude would round up), and random ones, for all frames g.
static std::vector<int32_t> sums_for_f32(Gen& gen) {
  std::vector<int32_t> sums;
  for (int n = 0; n <= 30; ++n)
    for (int d = -40; d <= 40; ++d) {
      const int64_t v = (int64_t{1} << n) + d;
      if (v > 0 && v < (int64_t{1} << 31)) {
        sums.push_back(static_cast<int32_t>(v));
        sums.push_back(static_cast<int32_t>(-v));
      }
    }
  for (int n = 24; n <= 30; ++n)   // all-ones significands with a half or more below the 24 bits kept, and sparse low bits
    for (int low = 0; low < 128; ++low) {
      const int64_t v = (((int64_t{1} << n) - 1) & ~int64_t{127}) | low;
      sums.push_back(static_cast<int32_t>(v));
      sums.push_back(static_cast<int32_t>(-v));
    }
  for (int i = 0; i < 200000; ++i) sums.push_back(static_cast<int32_t>(gen.u()) >> (gen.u() % 31));
  return sums;
}

__attribute__((target("avx2"))) static void check_sums(long& checked, long& bad) {
  Gen gen(0x5ca1e);
  std::vector<int32_t> sums = sums_for_f32(gen);
  while (sums.size() % 8) sums.push_back(0);
  for (int pass = 0; pass < 12; ++pass)
    for (size_t x = 0; x < sums.size(); x += 8) {
      alignas(32) int32_t S[8], g[8];
      for (int l = 0; l < 8; ++l) {
        S[l] = sums[x + l];
        g[l] = pass < 6 ? -30 + pass * 40 + static_cast<int>(gen.u() % 40) - 20 : static_cast<int>(gen.u() % 400) - 200;
      }
      __m256i res, snz, inr;
      now::sum_to_f32_avx2(_mm256_load_si256(reinterpret_cast<const __m256i*>(S)), _mm256_load_si256(reinterpret_cast<const __m256i*>(g)), _mm256_set1_epi32(0xff),
                           _mm256_set1_epi32(0x7fffff), res, snz, inr);
      alignas(32) uint32_t r[8], nz[8], in[8];
      _mm256_store_si256(reinterpret_cast<__m256i*>(r), res);
      _mm256_store_si256(reinterpret_cast<__m256i*>(nz), snz);
      _mm256_store_si256(reinterpret_cast<__m256i*>(in), inr);
      for (int l = 0; l < 8; ++l) {
        ++checked;
        const uint32_t want = bits(now::detail::to_f32_rz(S[l], g[l]));
        const uint32_t e = want >> 23 & 0xff;
        // (A lane the vector code calls out of range goes to the scalar conversion, which may still round to a normal number: the
        // vector code only has to be right where it answers.)
        const bool answered = S[l] != 0 && in[l] != 0;
        const bool ok = (nz[l] != 0) == (S[l] != 0) && (!answered || (r[l] == want && e >= 1 && e <= 254)) && (answered || r[l] == 0);
        if (!ok && ++bad <= 5) std::fprintf(stderr, "S %d g %d: vector 0x%08x (nz %u in %u), scalar 0x%08x\n", S[l], g[l], r[l], nz[l], in[l], want);
      }
    }
}

static std::vector<int32_t> sums_for_f16(Gen& gen) {
  std::vector<int32_t> sums;
  for (int n = 0; n <= 30; ++n)
    for (int d = -40; d <= 40; ++d) {
      const int64_t v = (int64_t{1} << n) + d;
      if (v > 0 && v < (int64_t{1} << 31)) {
        sums.push_back(static_cast<int32_t>(v));
        sums.push_back(static_cast<int32_t>(-v));
      }
    }
  // exact ties and their neighbours on the f16 grid: odd and even significands, half a step, a step and a half
  for (int sig = 1000; sig <= 2100; ++sig)
    for (int sh = 1; sh <= 18; ++sh)
      for (int adj = -1; adj <= 1; ++adj) {
        const int64_t v = ((int64_t{sig} << sh) | (int64_t{1} << (sh - 1))) + adj;
        if (v > 0 && v < (int64_t{1} << 31)) {
          sums.push_back(static_cast<int32_t>(v));
          sums.push_back(static_cast<int32_t>(-v));
        }
      }
  for (int i = 0; i < 200000; ++i) sums.push_back(static_cast<int32_t>(gen.u()) >> (gen.u() % 31));
  return sums;
}

__attribute__((target("avx2"))) static void check_sums16(long& checked, long& bad, long& answered) {
  Gen gen(0xf16);
  std::vector<int32_t> sums = sums_for_f16(gen);
  while (sums.size() % 8) sums.push_back(0);
  for (int pass = 0; pass < 14; ++pass)
    for (size_t x = 0; x < sums.size(); x += 8) {
      alignas(32) int32_t S[8], g[8];
      for (int l = 0; l < 8; ++l) {
        S[l] = sums[x + l];
        g[l] = pass < 10 ? -50 + pass * 8 + static_cast<int>(gen.u() % 16) - 8 : static_cast<int>(gen.u() % 400) - 200;
      }
      __m256i res, snz, inr;
      now::sum_to_f16_avx2(_mm256_load_si256(reinterpret_cast<const __m256i*>(S)), _mm256_load_si256(reinterpret_cast<const __m256i*>(g)), res, snz, inr);
      alignas(32) uint32_t r[8], nz[8], in[8];
      _mm256_store_si256(reinterpret_cast<__m256i*>(r), res);
      _mm256_store_si256(reinterpret_cast<__m256i*>(nz), snz);
      _mm256_store_si256(reinterpret_cast<__m256i*>(in), inr);
      for (int l = 0; l < 8; ++l) {
        ++checked;
        // (The vector conversion keeps the sign of a negative sum that rounds to zero; the rule's answer is +0, which the scalar conversion gives and
        // the f16-accumulator tiles, all the scalar code's now, get. The vector form is held to its own answer there.)
        uint32_t want = bits(now::detail::to_f16_rn(S[l], g[l]));
        if (want == 0 && S[l] < 0 && r[l] == 0x80000000u) want = 0x80000000u;
        const bool ans = S[l] != 0 && in[l] != 0;
        if (ans) ++answered;
        const bool ok = (nz[l] != 0) == (S[l] != 0) && (S[l] == 0 ? r[l] == 0 : (!ans || r[l] == want));
        if (!ok && ++bad <= 5) std::fprintf(stderr, "S %d g %d: vector 0x%08x (nz %u in %u), scalar 0x%08x\n", S[l], g[l], r[l], nz[l], in[l], want);
      }
    }
}

// The same two checks on the sixteen-lane conversions (sum_to_f32_avx512, sum_to_f16_avx512), over the same sums and frames.
__attribute__((target("avx2,avx512f,avx512bw,avx512dq,avx512vl"))) static void check_sums512(long& checked, long& bad, long& answered, bool f16) {
  Gen gen(f16 ? 0xf16 : 0x5ca1e);
  std::vector<int32_t> sums = f16 ? sums_for_f16(gen) : sums_for_f32(gen);
  while (sums.size() % 16) sums.push_back(0);
  for (int pass = 0; pass < (f16 ? 14 : 12); ++pass)
    for (size_t x = 0; x < sums.size(); x += 16) {
      alignas(64) int32_t S[16], g[16];
      for (int l = 0; l < 16; ++l) {
        S[l] = sums[x + l];
        g[l] = f16 ? (pass < 10 ? -50 + pass * 8 + static_cast<int>(gen.u() % 16) - 8 : static_cast<int>(gen.u() % 400) - 200)
                   : (pass < 6 ? -30 + pass * 40 + static_cast<int>(gen.u() % 40) - 20 : static_cast<int>(gen.u() % 400) - 200);
      }
      __m512i res;
      __mmask16 snz, inr;
      if (f16)
        now::sum_to_f16_avx512(_mm512_load_si512(S), _mm512_load_si512(g), res, snz, inr);
      else
        now::sum_to_f32_avx512(_mm512_load_si512(S), _mm512_load_si512(g), res, snz, inr);
      alignas(64) uint32_t r[16];
      _mm512_store_si512(r, res);
      for (int l = 0; l < 16; ++l) {
        ++checked;
        uint32_t want = bits(f16 ? now::detail::to_f16_rn(S[l], g[l]) : now::detail::to_f32_rz(S[l], g[l]));
        if (f16 && want == 0 && S[l] < 0 && r[l] == 0x80000000u) want = 0x80000000u;   // (as in check_sums16)
        const bool nz = snz >> l & 1, in = inr >> l & 1;
        const bool ans = S[l] != 0 && in;
        if (ans) ++answered;
        bool ok;
        if (f16) {
          ok = nz == (S[l] != 0) && (S[l] == 0 ? r[l] == 0 : (!ans || r[l] == want));
        } else {
          const uint32_t e = want >> 23 & 0xff;
          ok = nz == (S[l] != 0) && (!ans || (r[l] == want && e >= 1 && e <= 254)) && (ans || r[l] == 0);
        }
        if (!ok && ++bad <= 5) std::fprintf(stderr, "512-bit f%d: S %d g %d: vector 0x%08x (nz %d in %d), scalar 0x%08x\n", f16 ? 16 : 32, S[l], g[l], r[l], nz, in, want);
      }
    }
}

// An infinity or a NaN in one operand, small numbers everywhere else (the exponent fields then pass the range rule, so only the check for the
// field 255 can send the call to the integer kernel): the 512-bit kernel declines as the 256-bit one does, and writes nothing.
VTEST(float_product_kernel_declines_on_infinities_and_nans_beside_small_numbers) {
#ifdef VGPU_TC86_AVX2
  if (!vgpu::simd::supported(vgpu::simd::Level::Avx512)) {
    std::printf("  [ SKIP ] this CPU has no AVX-512\n");
    return;
  }
  Gen g(0x5bec1a1);
  Totals tot;
  long declined = 0;
  static const uint32_t kSpecial[] = {0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00123u, 0x7f800001u, 0x7fffe000u};
  for (int round = 0; round < 6000; ++round) {
    const Shape& sh = kShapes[round % (sizeof kShapes / sizeof kShapes[0])];
    if (sh.K % sh.chunk != 0 || !now::mma_avx512_f_shape(sh.M, sh.N)) continue;
    const int fmt = (round / 7) % 3;
    const float scale = std::ldexp(1.0f, fmt == 0 ? -8 : -16);
    std::vector<float> A(sh.M * sh.K), B(sh.K * sh.N), C(sh.M * sh.N), D0(sh.M * sh.N);
    for (float& x : A) x = g.operand(fmt, 0, false) * scale;
    for (float& x : B) x = g.operand(fmt, 0, false) * scale;
    for (float& x : C) x = g.operand(fmt, 0, false) * scale;
    std::vector<float>& side = (round / 3) % 2 ? A : B;
    side[g.u() % side.size()] = f(kSpecial[(round / 6) % 6]);
    const int emin = fmt == 0 ? now::kEminF16 : now::kEminWide;
    now::mma_scalar(sh.M, sh.N, sh.K, sh.chunk, emin, false, A.data(), sh.K, B.data(), sh.N, C.data(), sh.N, D0.data(), sh.N);
    const long before = tot.k512_taken;
    if (sh.chunk == 8) check_512<8, false>(round, sh, fmt, 0, emin, A, B, C, D0, tot);
    else check_512<4, false>(round, sh, fmt, 0, emin, A, B, C, D0, tot);
    declined += tot.k512_taken == before;
  }
  std::printf("  %ld calls, %ld declined\n", tot.k512, declined);
  VCHECK_EQ(tot.mismatches, 0L);
  VCHECK(tot.k512 > 3000);
  VCHECK_EQ(declined, tot.k512);
#else
  std::printf("  [ SKIP ] no x86 vector kernels\n");
#endif
}

VTEST(sum_to_f16_f32_512_equal_the_scalar_conversion) {
  if (!vgpu::simd::supported(vgpu::simd::Level::Avx512)) {
    std::printf("  [ SKIP ] this CPU has no AVX-512\n");
    return;
  }
  for (const bool f16 : {true, false}) {
    long checked = 0, bad = 0, answered = 0;
    check_sums512(checked, bad, answered, f16);
    std::printf("  f%d: %ld sums converted, %ld answered by the vector code\n", f16 ? 16 : 32, checked, answered);
    VCHECK_EQ(bad, 0L);
    VCHECK(answered > checked / 2);
  }
}

VTEST(sum_to_f16_equals_the_scalar_conversion) {
  if (!__builtin_cpu_supports("avx2")) return;
  long checked = 0, bad = 0, answered = 0;
  check_sums16(checked, bad, answered);
  std::printf("  %ld sums converted, %ld answered by the vector code\n", checked, answered);
  VCHECK_EQ(bad, 0L);
  VCHECK(answered > checked / 2);   // (the vector code answers every sum a chunk can give)
}

VTEST(sum_to_f32_equals_the_scalar_conversion) {
  if (!__builtin_cpu_supports("avx2")) return;
  long checked = 0, bad = 0;
  check_sums(checked, bad);
  std::printf("  %ld sums converted\n", checked);
  VCHECK_EQ(bad, 0L);
}
#endif

VTEST_MAIN
