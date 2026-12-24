// An MI300X's (gfx942) and an MI350X's (gfx950) v_mfma_f32_16x16x16_f16, recorded on cards by tools/fttn/amd_matrix_probe.cpp (#730):
// amd/tests/data/card/mi300x/matrix/ and mi350x/matrix/.
// The card's word for D[0][0] = sum_k A[0][k] x B[k][0] + C[0][0] (K = 16, binary16 inputs, binary32 accumulator) is the CDNA3 model's
// (amd/src/mfma_models.hpp, Khattak, Mikaitis and Graziani) on every recorded vector: the 16 inputs of tools/numerics/block_fma.py
// (vectors.txt / results.txt) and the random and directed inputs of tools/fttn/gen_amd_model_vectors.py (model-vectors.txt /
// model-results.txt). No rule of block_fma.py's family reproduces the first set (matrix-sum.json), so the model is the rule, not the double sum.
// The test holds the model function to the words, and gfx950's default through the instruction's own dispatch condition (cdna3_card_model).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "card_scalar.hpp"
#include "mfma_models.hpp"
#include "vgpu/amd_exec.hpp"
#include "vtest.hpp"

namespace kh = vgpu::amd::khattak;

namespace {
float from_bits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
// FNUZ fp8 (gfx942): e4m3 bias 8 ('e'), e5m2 bias 16 ('g'); no infinity, 0x80 the NaN.
double fp8(uint32_t c, char fmt) {
  if (c == 0x80) return std::nan("");
  const bool e = fmt == 'e';
  const int mb = e ? 3 : 2, ex = static_cast<int>((c >> mb) & (e ? 15 : 31)), m = static_cast<int>(c & ((1 << mb) - 1)), bias = e ? 8 : 16;
  const double v = ex == 0 ? std::ldexp(m / double(1 << mb), 1 - bias) : std::ldexp(1.0 + m / double(1 << mb), ex - bias);
  return (c & 0x80) ? -v : v;
}
// OCP fp8 (gfx950): e4m3 bias 7 (no infinity, 0x7f and 0xff NaN), e5m2 bias 15.
double ocp8(uint32_t c, char fmt) {
  const bool e = fmt == 'e';
  const int mb = e ? 3 : 2, ex = static_cast<int>((c >> mb) & (e ? 15 : 31)), m = static_cast<int>(c & ((1 << mb) - 1)), bias = e ? 7 : 15;
  if (e ? (c & 0x7f) == 0x7f : ex == 31 && m) return std::nan("");
  const double v = !e && ex == 31 ? HUGE_VAL : ex == 0 ? std::ldexp(m / double(1 << mb), 1 - bias) : std::ldexp(1.0 + m / double(1 << mb), ex - bias);
  return (c & 0x80) ? -v : v;
}
// bfloat16 ('b': the top half of a binary32) and xf32 ('F': the binary32 word itself, low bits zero).
double bf16_or_xf32(uint32_t c, char fmt) { return static_cast<double>(from_bits(fmt == 'b' ? c << 16 : c)); }
double half(uint32_t c) { const uint16_t u = static_cast<uint16_t>(c); _Float16 h; std::memcpy(&h, &u, 2); return static_cast<double>(h); }

std::vector<std::string> lines(const std::string& path) {
  std::ifstream in(std::string(VGPU_SOURCE_DIR) + "/amd/tests/data/card/" + path);
  if (!in) throw vtest::Failure("no file " + path);
  std::vector<std::string> out;
  for (std::string l; std::getline(in, l);)
    if (!l.empty() && l[0] != '#') out.push_back(l);
  return out;
}

bool is_nan(uint32_t w) { return (w & 0x7f800000u) == 0x7f800000u && (w & 0x7fffffu); }

// path: relative to amd/tests/data/card. K products, binary16 inputs (the shapes' vectors are tools/fttn/gen_amd_model_vectors.py's, 720 each, NaN and infinity
// inputs included: a NaN word is any NaN).
size_t check_k(const std::string& vpath, const std::string& rpath, int K, char fmt = 'h', char fmt_b = 0, bool ocp = false) {
  if (!fmt_b) fmt_b = fmt;
  const auto v = lines(vpath), r = lines(rpath);
  VCHECK_EQ(v.size(), r.size());
  for (size_t i = 0; i < v.size(); ++i) {
    std::string l = v[i];
    for (char& ch : l) if (ch == '|') ch = ' ';
    std::istringstream s(l);
    std::vector<double> a(K), b(K);
    std::string w;
    for (int k = 0; k < 2 * K; ++k) {
      s >> w;
      const char f = k < K ? fmt : fmt_b;
      (k < K ? a[k] : b[k - K]) = f == 'h' ? half(std::stoul(w, nullptr, 16)) : (f == 'b' || f == 'F') ? bf16_or_xf32(static_cast<uint32_t>(std::stoul(w, nullptr, 16)), f) : (ocp ? ocp8 : fp8)(static_cast<uint32_t>(std::stoul(w, nullptr, 16)), f);
    }
    s >> w;
    const uint32_t c = static_cast<uint32_t>(std::stoul(w, nullptr, 16)), want = static_cast<uint32_t>(std::stoul(r[i], nullptr, 16));
    const uint32_t got = bits(static_cast<float>(kh::dot(ocp ? kh::Model::Cdna3Ocp : kh::Model::Cdna3, fmt, fmt_b, a.data(), b.data(), 1, K, from_bits(c))));
    if (got != want && !(is_nan(got) && is_nan(want))) {
      char buf[160];
      std::snprintf(buf, sizeof buf, "%s line %zu: the CDNA3 model gives 0x%08x, the card 0x%08x", rpath.c_str(), i + 1, got, want);
      throw vtest::Failure(buf);
    }
  }
  return v.size();
}
size_t check(const std::string& card, const char* vectors, const char* results) {
  return check_k(card + "/matrix/" + vectors, card + "/matrix/" + results, 16);
}
// gfx950's binary16 shapes: vectors amd/tests/data/card/matrix-forms/f<n>.txt (data/matrix-forms), the card's words amd/tests/data/card/mi350x/matrix/forms/f<n>.res (data/forms) (form numbers of tools/fttn/amd_mfma_probe.cpp): the card's words are mi350x/matrix/forms/f<n>.res.
size_t form(int n, int K, char fmt = 'h') {
  return check_k("matrix-forms/f" + std::to_string(n) + ".txt", "mi350x/matrix/forms/f" + std::to_string(n) + ".res", K, fmt);
}
// The same on the targeted bfloat16 overflow / NaN vectors recorded in the follow-up session (matrix-forms/t<n>.txt, mi350x/matrix/forms/t<n>.res).
size_t targeted(int n, int K) {
  return check_k("matrix-forms/t" + std::to_string(n) + ".txt", "mi350x/matrix/forms/t" + std::to_string(n) + ".res", K, 'b');
}
// An MI300X's: mi300x/matrix/forms/f<n>.res, on the same vectors (matrix-forms).
size_t form300(int n, int K, char fmt = 'h') {
  return check_k("matrix-forms/f" + std::to_string(n) + ".txt", "mi300x/matrix/forms/f" + std::to_string(n) + ".res", K, fmt);
}
// v_mfma_f32_16x16x4_f32 / 32x32x2_f32: K binary32 products, one fused multiply-add after another in order, each rounded to binary32.
size_t f32_chain_form(int n, int K, const char* card = "mi300x") {
  const auto v = lines("matrix-forms/f" + std::to_string(n) + ".txt"), r = lines(std::string(card) + "/matrix/forms/f" + std::to_string(n) + ".res");
  VCHECK_EQ(v.size(), r.size());
  for (size_t i = 0; i < v.size(); ++i) {
    std::string l = v[i];
    for (char& ch : l) if (ch == '|') ch = ' ';
    std::istringstream s(l);
    std::vector<float> a(K), b(K);
    std::string w;
    for (int k = 0; k < 2 * K; ++k) { s >> w; (k < K ? a[k] : b[k - K]) = from_bits(static_cast<uint32_t>(std::stoul(w, nullptr, 16))); }
    s >> w;
    float acc = from_bits(static_cast<uint32_t>(std::stoul(w, nullptr, 16)));
    for (int k = 0; k < K; ++k) acc = std::fmaf(a[k], b[k], acc);
    const uint32_t got = bits(acc), want = static_cast<uint32_t>(std::stoul(r[i], nullptr, 16));
    if (got != want && !(is_nan(got) && is_nan(want))) {
      char buf[160];
      std::snprintf(buf, sizeof buf, "%s/matrix/forms/f%d.res line %zu: the fma chain gives 0x%08x, the card 0x%08x", card, n, i + 1, got, want);
      throw vtest::Failure(buf);
    }
  }
  return v.size();
}
// An MI300X's second session (2026-12-17): the targeted bfloat16 vectors (t<n>), and the mixed fp8 x bf8 forms (n<n>, vectors matrix-forms/n<n>.txt).
size_t targeted300(int n, int K) {
  return check_k("matrix-forms/t" + std::to_string(n) + ".txt", "mi300x/matrix/forms/t" + std::to_string(n) + ".res", K, 'b');
}
size_t mixed300(int n, int K, char fa, char fb) {
  return check_k("matrix-forms/n" + std::to_string(n) + ".txt", "mi300x/matrix/forms/n" + std::to_string(n) + ".res", K, fa, fb);
}
// v_mfma_f64_*: a fused multiply-add chain in order of k from C. Vectors matrix-forms/d<form>.txt (A | B | C, one 64-bit word each, a sample of the probe's vectors),
// the card's accumulators mi300x/matrix/forms/d<form>.res. Form 1 is 16x16x4 (lane x of A: row x % 16, k = x / 16; D(lane j, register r): row 4r + j / 16, column j % 16;
// four registers), form 2 is 4x4x4_4b (card layout: A lane i + 4b + 16k, B lane c + 4b + 16k, D lane c + 4b + 16i).
double dbl(uint64_t u) { double d; std::memcpy(&d, &u, 8); return d; }
uint64_t dbits(double d) { uint64_t u; std::memcpy(&u, &d, 8); return u; }
size_t f64_chain_form(int form) {
  const auto v = lines("matrix-forms/d" + std::to_string(form) + ".txt"), r = lines("mi300x/matrix/forms/d" + std::to_string(form) + ".res");
  VCHECK_EQ(v.size(), r.size());
  const int nreg = form == 1 ? 4 : 1;
  size_t outputs = 0;
  for (size_t i = 0; i < v.size(); ++i) {
    std::string l = v[i];
    for (char& ch : l) if (ch == '|') ch = ' ';
    std::istringstream s(l), q(r[i]);
    std::vector<double> A(64), B(64), C(64 * nreg), out(64 * nreg);
    std::string w;
    for (auto* arr : {&A, &B, &C})
      for (double& x : *arr) { s >> w; x = dbl(std::stoull(w, nullptr, 16)); }
    for (double& x : out) { q >> w; x = dbl(std::stoull(w, nullptr, 16)); }
    for (int j = 0; j < 64; ++j)
      for (int reg = 0; reg < nreg; ++reg) {
        double acc;
        int ia[4], ib[4];
        if (form == 1) {
          const int row = 4 * reg + j / 16, col = j % 16;
          for (int k = 0; k < 4; ++k) ia[k] = row + 16 * k, ib[k] = col + 16 * k;
          acc = C[j * 4 + reg];
        } else {
          const int ii = j / 16, b = (j % 16) / 4, c = j % 4;
          for (int k = 0; k < 4; ++k) ia[k] = ii + 4 * b + 16 * k, ib[k] = c + 4 * b + 16 * k;
          acc = C[j];
        }
        for (int k = 0; k < 4; ++k) acc = std::fma(A[ia[k]], B[ib[k]], acc);
        const double want = out[j * nreg + reg];
        ++outputs;
        if (dbits(acc) != dbits(want) && !(std::isnan(acc) && std::isnan(want))) {
          char buf[200];
          std::snprintf(buf, sizeof buf, "mi300x/matrix/forms/d%d.res vector %zu lane %d register %d: the fma chain gives 0x%016llx, the card 0x%016llx", form, i + 1, j, reg,
                        static_cast<unsigned long long>(dbits(acc)), static_cast<unsigned long long>(dbits(want)));
          throw vtest::Failure(buf);
        }
      }
  }
  return outputs;
}
}  // namespace

VTEST(the_cdna3_model_gives_the_mi300x_word_on_the_block_fma_inputs) { VCHECK(check("mi300x", "vectors.txt", "results.txt") >= 16); }
VTEST(the_cdna3_model_gives_the_mi300x_word_on_the_random_and_directed_inputs) { VCHECK(check("mi300x", "model-vectors.txt", "model-results.txt") >= 3000); }
VTEST(the_cdna3_model_gives_the_mi350x_word_on_the_block_fma_inputs) { VCHECK(check("mi350x", "vectors.txt", "results.txt") >= 16); }

VTEST(the_cdna3_model_gives_the_mi350x_word_on_3300_random_and_directed_inputs) { VCHECK_EQ(check_k("mi300x/matrix/model-vectors.txt", "mi350x/matrix/model-results.txt", 16), size_t{3300}); }
VTEST(the_cdna3_model_gives_the_mi350x_word_on_every_binary16_shape) {
  VCHECK_EQ(form(1, 16), size_t{720});   // v_mfma_f32_16x16x16_f16
  VCHECK_EQ(form(2, 8), size_t{720});    // 32x32x8
  VCHECK_EQ(form(3, 4), size_t{720});    // 4x4x4 (16 blocks)
  VCHECK_EQ(form(4, 4), size_t{720});    // 16x16x4 (4 blocks)
  VCHECK_EQ(form(5, 4), size_t{720});    // 32x32x4 (2 blocks)
  VCHECK_EQ(form(6, 32), size_t{720});   // 16x16x32 (gfx950)
  VCHECK_EQ(form(7, 16), size_t{720});   // 32x32x16 (gfx950)
}

// mi300x/matrix/forms/f<n>.res: the binary16 shapes (4x4x4, 16x16x4, 32x32x4, 16x16x16, 32x32x8) and the FNUZ fp8 and bf8 forms.
VTEST(the_cdna3_model_gives_the_mi300x_word_on_every_binary16_shape) {
  VCHECK_EQ(form300(1, 16), size_t{720});
  VCHECK_EQ(form300(2, 8), size_t{720});
  VCHECK_EQ(form300(3, 4), size_t{720});
  VCHECK_EQ(form300(4, 4), size_t{720});
  VCHECK_EQ(form300(5, 4), size_t{720});
}
VTEST(the_cdna3_model_gives_the_mi300x_word_on_the_fp8_and_bf8_forms) {
  VCHECK_EQ(form300(15, 32, 'e'), size_t{720});   // v_mfma_f32_16x16x32_fp8_fp8
  VCHECK_EQ(form300(16, 32, 'g'), size_t{720});   // v_mfma_f32_16x16x32_bf8_bf8
  VCHECK_EQ(form300(17, 16, 'e'), size_t{720});   // v_mfma_f32_32x32x16_fp8_fp8
}
// gfx950's fp8 and bf8 forms (OCP codes): f<n> are the first session's 720 vectors a form (NaN inputs among them), x<n> a sample of the later sessions': random
// ones, the mixed forms, vectors whose groups share one exponent, and the two (the first of x16 and of x26) that need the total rounded down below its leading bit.
VTEST(the_ocp_model_gives_the_mi350x_word_on_the_fp8_and_bf8_forms) {
  const auto ocp = [](const char* name, int K, char fa, char fb) {
    return check_k(std::string("matrix-forms/") + name + ".txt", std::string("mi350x/matrix/forms/") + name + ".res", K, fa, fb, true);
  };
  VCHECK_EQ(ocp("f15", 32, 'e', 'e'), size_t{720});   // v_mfma_f32_16x16x32_fp8_fp8
  VCHECK_EQ(ocp("f16", 32, 'g', 'g'), size_t{720});   // v_mfma_f32_16x16x32_bf8_bf8
  VCHECK_EQ(ocp("f17", 16, 'e', 'e'), size_t{720});   // v_mfma_f32_32x32x16_fp8_fp8
  VCHECK(ocp("x15", 32, 'e', 'e') >= 40);
  VCHECK(ocp("x16", 32, 'g', 'g') >= 40);
  VCHECK(ocp("x17", 16, 'e', 'e') >= 40);
  VCHECK(ocp("x25", 32, 'e', 'g') >= 20);   // fp8 x bf8
  VCHECK(ocp("x26", 32, 'g', 'e') >= 20);   // bf8 x fp8
  VCHECK(ocp("x27", 16, 'g', 'g') >= 40);   // v_mfma_f32_32x32x16_bf8_bf8
}
// gfx950's sparse forms (v_smfmac_f32_*, 2026-12-24): the products of A's stored values, in the order they are stored, summed as a dense form of that length is.
// s<form>: 24 sums a form, each A's stored values | the B values their indices name | C. (smfmac.gfx950 holds the instructions to the same rule.)
VTEST(the_dense_rule_on_the_stored_values_gives_the_mi350x_word_on_the_sparse_forms) {
  const auto sparse = [](const char* name, int stored, char fa, char fb) {
    return check_k(std::string("matrix-forms/s") + name + ".txt", std::string("mi350x/matrix/forms/s") + name + ".res", stored, fa, fb, fa == 'e' || fa == 'g');
  };
  VCHECK_EQ(sparse("32x32x16_bf16", 8, 'b', 'b'), size_t{24});
  VCHECK_EQ(sparse("16x16x64_bf16", 32, 'b', 'b'), size_t{24});
  VCHECK_EQ(sparse("32x32x32_f16", 16, 'h', 'h'), size_t{24});
  VCHECK_EQ(sparse("16x16x64_f16", 32, 'h', 'h'), size_t{24});
  VCHECK_EQ(sparse("16x16x128_fp8_fp8", 64, 'e', 'e'), size_t{24});
  VCHECK_EQ(sparse("16x16x128_fp8_bf8", 64, 'e', 'g'), size_t{24});
  VCHECK_EQ(sparse("16x16x128_bf8_fp8", 64, 'g', 'e'), size_t{24});
  VCHECK_EQ(sparse("16x16x128_bf8_bf8", 64, 'g', 'g'), size_t{24});
}
VTEST(the_mi300x_binary32_mfma_is_a_chain_of_fused_multiply_adds) {
  VCHECK_EQ(f32_chain_form(21, 2), size_t{720});   // v_mfma_f32_32x32x2_f32
  VCHECK_EQ(f32_chain_form(20, 4), size_t{720});   // v_mfma_f32_16x16x4_f32
}

// The follow-up session (2026-12-17, RunPod, tools/amd-session): bfloat16 on both cards with the two card rules of mfma_models.hpp (the infinity of an overflowing product
// has its sign over the whole row and both signs are a NaN; a sum that underflows to zero is +0), xf32 on the MI300X, binary32 K = 1 on the MI350X.
VTEST(the_cdna3_model_gives_the_mi300x_word_on_every_bfloat16_shape) {
  VCHECK_EQ(form300(8, 16, 'b'), size_t{720});   // v_mfma_f32_16x16x16_bf16
  VCHECK_EQ(form300(9, 8, 'b'), size_t{720});    // 32x32x8
  VCHECK_EQ(form300(10, 4, 'b'), size_t{720});   // 4x4x4 (16 blocks)
  VCHECK_EQ(form300(11, 4, 'b'), size_t{720});   // 16x16x4 (4 blocks)
  VCHECK_EQ(form300(12, 4, 'b'), size_t{720});   // 32x32x4 (2 blocks)
}
VTEST(the_cdna3_model_gives_the_mi350x_word_on_every_bfloat16_shape) {
  VCHECK_EQ(form(8, 16, 'b'), size_t{720});
  VCHECK_EQ(form(9, 8, 'b'), size_t{720});
  VCHECK_EQ(form(10, 4, 'b'), size_t{720});
  VCHECK_EQ(form(11, 4, 'b'), size_t{720});
  VCHECK_EQ(form(12, 4, 'b'), size_t{720});
  VCHECK_EQ(form(13, 32, 'b'), size_t{720});   // 16x16x32 (gfx950)
  VCHECK_EQ(form(14, 16, 'b'), size_t{720});   // 32x32x16 (gfx950)
}
VTEST(the_cdna3_model_gives_the_mi350x_word_on_bfloat16_products_near_the_overflow_and_nan_cases) {
  VCHECK_EQ(targeted(8, 16), size_t{720});
  VCHECK_EQ(targeted(9, 8), size_t{720});
  VCHECK_EQ(targeted(13, 32), size_t{720});
  VCHECK_EQ(targeted(14, 16), size_t{720});
}
VTEST(the_cdna3_model_gives_the_mi300x_word_on_both_xf32_shapes) {
  VCHECK_EQ(form300(18, 8, 'F'), size_t{720});   // v_mfma_f32_16x16x8_xf32
  VCHECK_EQ(form300(19, 4, 'F'), size_t{720});   // 32x32x4
}
VTEST(the_mi350x_binary32_k1_mfma_is_a_single_fused_multiply_add) {
  VCHECK_EQ(f32_chain_form(22, 1, "mi350x"), size_t{720});   // v_mfma_f32_4x4x1_16b_f32
  VCHECK_EQ(f32_chain_form(23, 1, "mi350x"), size_t{720});   // 16x16x1_4b
  VCHECK_EQ(f32_chain_form(24, 1, "mi350x"), size_t{720});   // 32x32x1_2b
}

// gfx950's v_mfma_f64_4x4x4_4b_f64: where the accumulator lanes of a one-hot A (lane x: block x / 4, row x % 4) and a one-hot B (lane y: block y / 4, column y % 4) are.
VTEST(the_mi350x_f64_4x4x4_4b_output_layout_is_lane_j_plus_4b_plus_16i) {
  const auto rows = lines("mi350x/scalar/f64_4x4x4_4b_layout.txt");
  VCHECK_EQ(rows.size(), size_t{32});
  for (const std::string& l : rows) {
    std::istringstream s(l);
    std::string kind;
    unsigned x;
    s >> kind >> x;
    unsigned n = 0, lane;
    while (s >> lane) {
      uint32_t block, row, col;
      kh::f64_4x4x4_4b_gfx950_d_position(lane, &block, &row, &col);
      VCHECK_EQ(block, x / 4);
      VCHECK_EQ(kind == "A" ? row : col, x % 4);
      ++n;
    }
    VCHECK_EQ(n, 4u);
  }
}

// v_cvt_pk_fp8_f32 / v_cvt_pk_bf8_f32 and v_cvt_rpi_i32_f32 on the MI350X (card_scalar.hpp).
VTEST(the_mi350x_fp8_and_bf8_conversions_follow_card_scalar_hpp) {
  const auto rows = lines("mi350x/scalar/cvt_pk_f8_f32.txt");
  VCHECK(rows.size() > 10000);
  for (const std::string& l : rows) {
    std::istringstream s(l);
    std::string fmt, in, out;
    s >> fmt >> in >> out;
    const float x = from_bits(static_cast<uint32_t>(std::stoul(in, nullptr, 16)));
    const uint32_t got = vgpu::amd::card::f32_to_ocp8(x, fmt == "e4m3", false, false), want = static_cast<uint32_t>(std::stoul(out, nullptr, 16));
    if (got != want) {
      char buf[160];
      std::snprintf(buf, sizeof buf, "%s of %s: 0x%02x, the card 0x%02x", fmt.c_str(), in.c_str(), got, want);
      throw vtest::Failure(buf);
    }
  }
}
VTEST(the_mi350x_cvt_rpi_i32_f32_gives_a_nan_the_saturated_value_of_its_sign) {
  const auto rows = lines("mi350x/scalar/cvt_rpi_i32_f32.txt");
  VCHECK(rows.size() > 2000);
  for (const std::string& l : rows) {
    std::istringstream s(l);
    std::string in, out;
    s >> in >> out;
    const uint32_t got = vgpu::amd::card::cvt_rpi_i32_f32(from_bits(static_cast<uint32_t>(std::stoul(in, nullptr, 16))), true), want = static_cast<uint32_t>(std::stoul(out, nullptr, 16));
    if (got != want) {
      char buf[160];
      std::snprintf(buf, sizeof buf, "v_cvt_rpi_i32_f32 of %s: 0x%08x, the card 0x%08x", in.c_str(), got, want);
      throw vtest::Failure(buf);
    }
  }
}

// The MI300X's second session (2026-12-17, RunPod, tools/amd-session): the same bfloat16 overflow / NaN vectors as the MI350X's, the binary32 K = 1 forms, the mixed fp8 x bf8
// forms, the f64 forms (numerics and the 4x4x4_4b layout, which is gfx950's), the FNUZ fp8 / bf8 conversions and v_cvt_rpi_i32_f32.
VTEST(the_cdna3_model_gives_the_mi300x_word_on_bfloat16_products_near_the_overflow_and_nan_cases) {
  VCHECK_EQ(targeted300(8, 16), size_t{720});
  VCHECK_EQ(targeted300(9, 8), size_t{720});
}
VTEST(the_mi300x_binary32_k1_mfma_is_a_single_fused_multiply_add) {
  VCHECK_EQ(f32_chain_form(22, 1, "mi300x"), size_t{720});   // v_mfma_f32_4x4x1_16b_f32
  VCHECK_EQ(f32_chain_form(23, 1, "mi300x"), size_t{720});   // 16x16x1_4b
  VCHECK_EQ(f32_chain_form(24, 1, "mi300x"), size_t{720});   // 32x32x1_2b
}
VTEST(the_cdna3_model_gives_the_mi300x_word_on_the_mixed_fp8_and_bf8_forms) {
  VCHECK_EQ(mixed300(25, 32, 'e', 'g'), size_t{880});   // v_mfma_f32_16x16x32_fp8_bf8
  VCHECK_EQ(mixed300(26, 32, 'g', 'e'), size_t{880});   // 16x16x32_bf8_fp8
  VCHECK_EQ(mixed300(27, 16, 'g', 'g'), size_t{880});   // 32x32x16_bf8_bf8
}
VTEST(the_mi300x_f64_mfma_is_a_chain_of_fused_multiply_adds) {
  VCHECK_EQ(f64_chain_form(1), size_t{23 * 256});   // v_mfma_f64_16x16x4_f64
  VCHECK_EQ(f64_chain_form(2), size_t{36 * 64});    // v_mfma_f64_4x4x4_4b_f64 (card layout)
}
VTEST(the_mi300x_f64_4x4x4_4b_output_layout_is_gfx950s) {
  const auto rows = lines("mi300x/scalar/f64_4x4x4_4b_layout.txt");
  VCHECK_EQ(rows.size(), size_t{32});
  for (const std::string& l : rows) {
    std::istringstream s(l);
    std::string kind;
    unsigned x;
    s >> kind >> x;
    unsigned n = 0, lane;
    while (s >> lane) {
      uint32_t block, row, col;
      kh::f64_4x4x4_4b_gfx950_d_position(lane, &block, &row, &col);
      VCHECK_EQ(block, x / 4);
      VCHECK_EQ(kind == "A" ? row : col, x % 4);
      ++n;
    }
    VCHECK_EQ(n, 4u);
  }
}
VTEST(the_mi300x_fp8_and_bf8_conversions_overflow_on_the_rounded_value) {
  const auto rows = lines("mi300x/scalar/cvt_pk_f8_f32.txt");
  VCHECK(rows.size() > 9000);
  for (const std::string& l : rows) {
    std::istringstream s(l);
    std::string fmt, in, out;
    s >> fmt >> in >> out;
    const float x = from_bits(static_cast<uint32_t>(std::stoul(in, nullptr, 16)));
    const uint32_t got = vgpu::amd::card::f32_to_fnuz8(x, fmt == "e4m3", false), want = static_cast<uint32_t>(std::stoul(out, nullptr, 16));
    if (got != want) {
      char buf[160];
      std::snprintf(buf, sizeof buf, "%s of %s: 0x%02x, the card 0x%02x", fmt.c_str(), in.c_str(), got, want);
      throw vtest::Failure(buf);
    }
  }
}
VTEST(the_mi300x_cvt_rpi_i32_f32_gives_a_nan_the_saturated_value_of_its_sign) {
  const auto rows = lines("mi300x/scalar/cvt_rpi_i32_f32.txt");
  VCHECK(rows.size() > 2000);
  for (const std::string& l : rows) {
    std::istringstream s(l);
    std::string in, out;
    s >> in >> out;
    const uint32_t got = vgpu::amd::card::cvt_rpi_i32_f32(from_bits(static_cast<uint32_t>(std::stoul(in, nullptr, 16))), true), want = static_cast<uint32_t>(std::stoul(out, nullptr, 16));
    if (got != want) {
      char buf[160];
      std::snprintf(buf, sizeof buf, "v_cvt_rpi_i32_f32 of %s: 0x%08x, the card 0x%08x", in.c_str(), got, want);
      throw vtest::Failure(buf);
    }
  }
}

VTEST(the_cdna3_cards_default_is_the_model_and_the_environment_can_switch_it_off) {
  vgpu::amd::set_khattak_matrix_model(-1);
  const char* e = std::getenv("VGPU_MFMA_MODEL");
  VCHECK_EQ(vgpu::amd::cdna3_card_model(), !(e && (e[0] == 'd' || e[0] == 'D')));
  vgpu::amd::set_khattak_matrix_model(0);
  VCHECK(!vgpu::amd::cdna3_card_model());
  vgpu::amd::set_khattak_matrix_model(-1);
}

VTEST_MAIN
