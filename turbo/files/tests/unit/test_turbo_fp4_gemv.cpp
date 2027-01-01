// CPU turbo, the MXFP4 decode product on the host (include/vgpu/simd/turbo_fp4_gemv.hpp; patch 0030, docs/ergo-fp4mt.md).
//
// What is held here, all of it bit for bit (the host path claims the kernel's bits, not an error bound):
//  * every row function the host can run (AVX-512, AVX2) gives what the formula gives one operation at a time (row_scalar: the kernel's
//    fused multiply-adds and its five shuffle-and-add steps written out), for the Ergo shapes and for every K / 32 from 1 to 70 (whole and
//    partly filled groups of 16 and of 8 blocks, lanes with no block), with scale bytes 0 and 255, zeros of both signs, denormals, and
//    infinities; a NaN comes out as a NaN in the same rows;
//  * the value table is the engine's own unpack (exec::fp4_unpack_table, patch 0023) widened;
//  * tree32 is the kernel's butterfly: lane 0 of five steps of a[L] += a[L ^ o];
//  * gemv gives the same rows on 1, 2, 3 and 16 threads, from operands cut into pieces anywhere, with pieces that have no bytes of their
//    own (zero and one repeated byte), and refuses operands that are too short or a K that is not a multiple of 32.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "vgpu/exec/fp4_turbo.hpp"
#include "vgpu/simd/fp16.hpp"
#include "vgpu/simd/turbo.hpp"
#include "vgpu/simd/turbo_fp4_gemv.hpp"
#include "vtest.hpp"

using namespace vgpu;
using turbo_gemv::Piece;

namespace {

struct Target {
  const char* name;
  simd::turbo::Caps caps;
  bool runnable;
};
std::vector<Target> targets() {
  const simd::turbo::Caps& hw = simd::turbo::detect_hardware();
  const bool base = hw.avx2 && hw.fma;
  return {{"avx2", simd::turbo::limit(hw, simd::turbo::CpuLevel::Avx2), base},
          {"avx512", simd::turbo::limit(hw, simd::turbo::CpuLevel::Avx512), base && hw.avx512f}};
}

uint32_t bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

struct Data {
  int n, k;
  std::vector<uint8_t> w, s;
  std::vector<uint16_t> x;
};
// flavour 0: plain; 1: scale bytes 0 and small, zeros of both signs and denormals in x, runs of +0 and -0 weights; 2: also sums that
// overflow to infinity; 3: also one infinite activation; 4: a NaN in x.
Data make(int n, int k, int flavour, uint32_t seed) {
  std::mt19937 rng(seed);
  Data d{n, k, std::vector<uint8_t>(size_t(n) * (k / 2)), std::vector<uint8_t>(size_t(n) * (k / 32)), std::vector<uint16_t>(k)};
  for (auto& b : d.w) b = uint8_t(rng());
  for (auto& b : d.s) b = uint8_t(118 + rng() % 12);
  for (auto& v : d.x) v = uint16_t(bits(float(int(rng() % 8001) - 4000) / 977.f) >> 16);
  if (flavour >= 1) {
    for (size_t i = 0; i < d.s.size(); i += 1 + rng() % 5) d.s[i] = (rng() & 1) ? 0 : uint8_t(1 + rng() % 20);
    for (size_t i = 0; i < d.x.size(); i += 1 + rng() % 4) {
      const unsigned c = rng() % 4;
      d.x[i] = c == 0 ? 0x0000 : c == 1 ? 0x8000 : c == 2 ? uint16_t(1 + rng() % 0x7f) : uint16_t(0x8001 + rng() % 0x7f);
    }
    for (size_t i = 0; i < d.w.size(); i += 1 + rng() % 3) d.w[i] = (rng() & 1) ? 0x88 : 0x00;
  }
  if (flavour >= 2)   // sums that overflow: a few blocks with a scale near the top (2^123 to 2^127)
    for (size_t i = 0; i < d.s.size(); i += 37 + rng() % 90) d.s[i] = uint8_t(250 + rng() % 5);
  if (flavour == 3) d.x[rng() % d.x.size()] = (rng() & 1) ? 0x7f80 : 0xff80;   // one infinite activation (times a zero weight: NaN)
  if (flavour == 4) d.x[rng() % d.x.size()] = 0x7fc1;
  return d;
}
std::vector<float> reference(const Data& d) {
  std::vector<float> y(d.n);
  for (int r = 0; r < d.n; ++r) y[r] = turbo_fp4::row_scalar(&d.w[size_t(r) * (d.k / 2)], &d.s[size_t(r) * (d.k / 32)], d.x.data(), d.k / 32);
  return y;
}
// Every row equal in bits, a NaN counting as equal to any NaN (its bit pattern is not claimed). Returns how many rows were NaN.
int same(const std::vector<float>& want, const std::vector<float>& got) {
  int nans = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    if (want[i] != want[i]) {
      VCHECK(got[i] != got[i]);
      ++nans;
    } else {
      VCHECK_EQ(bits(got[i]), bits(want[i]));
    }
  }
  return nans;
}

// The operand's bytes cut into pieces, each in an allocation of its own that is exactly as long as the piece (so a read past a piece's end
// is outside it); a piece whose bytes are all one value may be given as a fill.
struct Cut {
  std::vector<std::unique_ptr<uint8_t[]>> own;
  std::vector<Piece> pieces;
};
Cut cut(const std::vector<uint8_t>& bytes, std::mt19937& rng, size_t max_piece) {
  Cut c;
  for (size_t at = 0; at < bytes.size();) {
    const size_t n = std::min(bytes.size() - at, size_t(1 + rng() % max_piece));
    bool uniform = true;
    for (size_t i = 1; i < n; ++i) uniform = uniform && bytes[at + i] == bytes[at];
    if (uniform && (rng() & 1)) {
      c.pieces.push_back(Piece{nullptr, n, bytes[at]});
    } else {
      c.own.emplace_back(new uint8_t[n]);
      std::memcpy(c.own.back().get(), &bytes[at], n);
      c.pieces.push_back(Piece{c.own.back().get(), n, 0});
    }
    at += n;
  }
  return c;
}

}  // namespace

VTEST(the_value_table_is_the_engines_unpack_widened) {
  const uint32_t* t = exec::fp4_unpack_table(false, false);
  for (unsigned b = 0; b < 256; ++b)
    for (unsigned h = 0; h < 2; ++h) {
      const uint16_t half = uint16_t(t[b] >> (16 * h));
      VCHECK_EQ(bits(turbo_fp4::kE2M1[(b >> (4 * h)) & 15]), simd::f16_to_f32_bits(half));
    }
  VCHECK_EQ(bits(turbo_fp4::kE2M1[8]), 0x80000000u);   // nibble 8 is -0
  VCHECK_EQ(bits(turbo_fp4::scale_of(127)), bits(1.0f));
  VCHECK_EQ(bits(turbo_fp4::scale_of(0)), 0u);
  VCHECK_EQ(bits(turbo_fp4::scale_of(255)), 0x7f800000u);
}

VTEST(tree32_is_the_butterfly) {
  std::mt19937 rng(3);
  for (int rep = 0; rep < 200; ++rep) {
    float a[32], b[32];
    for (int l = 0; l < 32; ++l) a[l] = b[l] = std::ldexp(float(int(rng() % 2001) - 1000), int(rng() % 40) - 20);
    for (int o = 16; o > 0; o >>= 1) {   // what the kernel does: every lane adds the lane L ^ o
      float n[32];
      for (int l = 0; l < 32; ++l) n[l] = a[l] + a[l ^ o];
      std::memcpy(a, n, sizeof a);
    }
    VCHECK_EQ(bits(turbo_fp4::tree32(b)), bits(a[0]));
  }
}

VTEST(row_functions_give_the_formulas_bits) {
  int ran = 0;
  for (const Target& t : targets()) {
    if (!t.runnable) {
      std::printf("  (%s: not on this host)\n", t.name);
      continue;
    }
    ++ran;
    long rows = 0, nans = 0;
    for (int nb = 1; nb <= 70; ++nb)
      for (int flavour = 0; flavour < 5; ++flavour) {
        const Data d = make(5, nb * 32, flavour, uint32_t(1000 * nb + flavour));
        const std::vector<float> want = reference(d);
        std::vector<float> got(d.n, -7.f);
        const Piece pw{d.w.data(), d.w.size(), 0}, ps{d.s.data(), d.s.size(), 0};
        VCHECK(turbo_fp4::gemv(turbo_fp4::Rows(&pw, 1), turbo_fp4::Rows(&ps, 1), d.x.data(), d.n, d.k, got.data(), t.caps, 1));
        nans += same(want, got);
        rows += d.n;
        if (flavour < 2) VCHECK(!turbo_fp4::has_nan(got.data(), d.n));
        if (flavour == 4) VCHECK(turbo_fp4::has_nan(got.data(), d.n));
      }
    // (Round 23, patch 0052: sums16 makes its dwords two at a time; two more shapes with a partial last group after whole ones.)
    // (Round 24, patch 0054: the lane sums are two named registers; two shapes whose single groups after the runs of eight include odd ones,
    // and whose partial last group is an odd one: 183 blocks = 11 whole groups and 7, 147 = 9 and 3.)
    for (const auto& [n, k] : std::vector<std::pair<int, int>>{{48, 8192}, {48, 4096}, {9, 16384 + 96}, {300, 1024}, {7, 133 * 32}, {40, 4096 + 512},
                                                               {5, 183 * 32}, {6, 147 * 32}})
      for (int flavour = 0; flavour < 4; ++flavour) {
        const Data d = make(n, k, flavour, uint32_t(n + k + flavour));
        const std::vector<float> want = reference(d);
        std::vector<float> got(d.n, -7.f);
        const Piece pw{d.w.data(), d.w.size(), 0}, ps{d.s.data(), d.s.size(), 0};
        VCHECK(turbo_fp4::gemv(turbo_fp4::Rows(&pw, 1), turbo_fp4::Rows(&ps, 1), d.x.data(), d.n, d.k, got.data(), t.caps, 1));
        nans += same(want, got);
        rows += d.n;
      }
    std::printf("  %s: %ld rows equal to the formula (%ld of them NaN in both)\n", t.name, rows, nans);
  }
  if (!ran) std::printf("  (no AVX2+FMA on this host: nothing to compare)\n");
}

VTEST(threads_and_pieces_change_nothing) {
  std::mt19937 rng(11);
  for (const Target& t : targets()) {
    if (!t.runnable) continue;
    for (const auto& [n, k] : std::vector<std::pair<int, int>>{{700, 1024}, {130, 8192}, {260, 4096}, {64, 1056}}) {
      Data d = make(n, k, 1, uint32_t(n * 3 + k));
      // some stretches of one byte value, so that a piece can be a fill
      for (size_t i = 5000; i < d.w.size() && i < 9000; ++i) d.w[i] = 0x5a;
      for (size_t i = 100; i < d.s.size() && i < 700; ++i) d.s[i] = 121;
      const std::vector<float> want = reference(d);
      for (size_t max_piece : {size_t(1) << 20, size_t(70000), size_t(4096), size_t(777), size_t(33)}) {
        const Cut cw = cut(d.w, rng, max_piece), cs = cut(d.s, rng, max_piece);
        const turbo_fp4::Rows rw(cw.pieces.data(), cw.pieces.size()), rs(cs.pieces.data(), cs.pieces.size());
        VCHECK_EQ(rw.bytes(), uint64_t(d.w.size()));
        for (unsigned threads : {1u, 2u, 3u, 16u}) {
          std::vector<float> got(d.n, -7.f);
          VCHECK(turbo_fp4::gemv(rw, rs, d.x.data(), d.n, d.k, got.data(), t.caps, threads));
          same(want, got);
        }
      }
      // too short an operand, a K that is not whole blocks, no rows
      const Piece pw{d.w.data(), d.w.size() - 1, 0}, ps{d.s.data(), d.s.size(), 0}, pw_ok{d.w.data(), d.w.size(), 0}, ps_short{d.s.data(), d.s.size() - 1, 0};
      std::vector<float> got(d.n);
      VCHECK(!turbo_fp4::gemv(turbo_fp4::Rows(&pw, 1), turbo_fp4::Rows(&ps, 1), d.x.data(), d.n, d.k, got.data(), t.caps, 1));
      VCHECK(!turbo_fp4::gemv(turbo_fp4::Rows(&pw_ok, 1), turbo_fp4::Rows(&ps_short, 1), d.x.data(), d.n, d.k, got.data(), t.caps, 1));
      VCHECK(!turbo_fp4::gemv(turbo_fp4::Rows(&pw_ok, 1), turbo_fp4::Rows(&ps, 1), d.x.data(), d.n, d.k - 16, got.data(), t.caps, 1));
      VCHECK(!turbo_fp4::gemv(turbo_fp4::Rows(&pw_ok, 1), turbo_fp4::Rows(&ps, 1), d.x.data(), 0, d.k, got.data(), t.caps, 1));
    }
  }
}

VTEST(pieces_that_follow_one_another_are_joined) {
  std::vector<uint8_t> bytes(300000);
  for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = uint8_t(i * 7);
  std::vector<Piece> p;
  for (size_t at = 0; at < bytes.size(); at += 65536) p.push_back(Piece{&bytes[at], std::min<size_t>(65536, bytes.size() - at), 0});
  const turbo_fp4::Rows r(p.data(), p.size());
  VCHECK_EQ(r.runs(), size_t(1));   // chunks carved in order from one arena: one run, every row read in place
  uint8_t buf[64];
  size_t hint = 0;
  VCHECK(r.at(65530, 20, buf, &hint) == &bytes[65530]);
  p[2] = Piece{nullptr, 65536, 9};   // a chunk without bytes of its own in the middle
  const turbo_fp4::Rows q(p.data(), p.size());
  VCHECK_EQ(q.runs(), size_t(3));
  hint = 0;
  const uint8_t* got = q.at(2 * 65536 - 4, 8, buf, &hint);
  VCHECK(got == buf);
  for (int i = 0; i < 4; ++i) VCHECK_EQ(unsigned(buf[i]), unsigned(bytes[2 * 65536 - 4 + i]));
  for (int i = 4; i < 8; ++i) VCHECK_EQ(unsigned(buf[i]), 9u);
  hint = 2;
  VCHECK(q.at(10, 5, buf, &hint) == &bytes[10]);   // a cursor ahead of the offset starts again
}

int main(int argc, char** argv) { return ::vtest::run_all(argc, argv); }
