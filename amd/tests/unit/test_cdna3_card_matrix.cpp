// An MI300X's (gfx942) and an MI350X's (gfx950) v_mfma_f32_16x16x16_f16, recorded on cards by tools/fttn/amd_matrix_probe.cpp (#730):
// amd/tests/data/card/mi300x/matrix/ and mi350x/matrix/.
// The card's word for D[0][0] = sum_k A[0][k] x B[k][0] + C[0][0] (K = 16, binary16 inputs, binary32 accumulator) is the CDNA3 model's
// (amd/src/mfma_models.hpp, Khattak, Mikaitis and Graziani) on every recorded vector: the 16 inputs of tools/numerics/block_fma.py
// (vectors.txt / results.txt) and the random and directed inputs of tools/fttn/gen_amd_model_vectors.py (model-vectors.txt /
// model-results.txt). No rule of block_fma.py's family reproduces the first set (matrix-sum.json), so the model is the rule, not the double sum.
// The test holds the model function to the words, and gfx950's default through the instruction's own dispatch condition (cdna3_card_model).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "mfma_models.hpp"
#include "vgpu/amd_exec.hpp"
#include "vtest.hpp"

namespace kh = vgpu::amd::khattak;

namespace {
float from_bits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
double half(uint32_t c) { const uint16_t u = static_cast<uint16_t>(c); _Float16 h; std::memcpy(&h, &u, 2); return static_cast<double>(h); }

std::vector<std::string> lines(const std::string& path) {
  std::ifstream in(std::string(VGPU_SOURCE_DIR) + "/amd/tests/data/card/" + path);
  if (!in) throw vtest::Failure("no file " + path);
  std::vector<std::string> out;
  for (std::string l; std::getline(in, l);)
    if (!l.empty() && l[0] != '#') out.push_back(l);
  return out;
}

size_t check(const std::string& card, const char* vectors, const char* results) {
  const auto v = lines(card + "/matrix/" + vectors), r = lines(card + "/matrix/" + results);
  VCHECK_EQ(v.size(), r.size());
  for (size_t i = 0; i < v.size(); ++i) {
    std::string l = v[i];
    for (char& ch : l) if (ch == '|') ch = ' ';
    std::istringstream s(l);
    std::vector<double> a(16), b(16);
    std::string w;
    for (int k = 0; k < 32; ++k) { s >> w; (k < 16 ? a[k] : b[k - 16]) = half(std::stoul(w, nullptr, 16)); }
    s >> w;
    const uint32_t c = static_cast<uint32_t>(std::stoul(w, nullptr, 16)), want = static_cast<uint32_t>(std::stoul(r[i], nullptr, 16));
    const uint32_t got = bits(static_cast<float>(kh::dot(kh::Model::Cdna3, 'h', 'h', a.data(), b.data(), 1, 16, from_bits(c))));
    if (got != want) {
      char buf[160];
      std::snprintf(buf, sizeof buf, "%s/%s line %zu: the CDNA3 model gives 0x%08x, the card 0x%08x", card.c_str(), vectors, i + 1, got, want);
      throw vtest::Failure(buf);
    }
  }
  return v.size();
}
}  // namespace

VTEST(the_cdna3_model_gives_the_mi300x_word_on_the_block_fma_inputs) { VCHECK(check("mi300x", "vectors.txt", "results.txt") >= 16); }
VTEST(the_cdna3_model_gives_the_mi300x_word_on_the_random_and_directed_inputs) { VCHECK(check("mi300x", "model-vectors.txt", "model-results.txt") >= 3000); }
VTEST(the_cdna3_model_gives_the_mi350x_word_on_the_block_fma_inputs) { VCHECK(check("mi350x", "vectors.txt", "results.txt") >= 16); }

VTEST(the_cdna3_cards_default_is_the_model_and_the_environment_can_switch_it_off) {
  vgpu::amd::set_khattak_matrix_model(-1);
  const char* e = std::getenv("VGPU_MFMA_MODEL");
  VCHECK_EQ(vgpu::amd::cdna3_card_model(), !(e && (e[0] == 'd' || e[0] == 'D')));
  vgpu::amd::set_khattak_matrix_model(0);
  VCHECK(!vgpu::amd::cdna3_card_model());
  vgpu::amd::set_khattak_matrix_model(-1);
}

VTEST_MAIN
