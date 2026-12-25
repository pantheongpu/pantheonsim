// modelcheck <fmt h|b|F> <K> <vectors> <results>: the repository's CDNA3 model (mfma_models.hpp, khattak::dot) against recorded card words; NaN is any NaN.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "mfma_models.hpp"
namespace kh = vgpu::amd::khattak;
static float from_bits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static double dec(char fmt, uint32_t c) {
  if (fmt == 'h') { const uint16_t u = (uint16_t)c; _Float16 h; std::memcpy(&h, &u, 2); return (double)h; }
  if (fmt == 'b') return (double)from_bits(c << 16);
  return (double)from_bits(c);   // 'F': the binary32 word
}
int main(int argc, char** argv) {
  if (argc != 5) return 2;
  const char fmt = argv[1][0]; const int K = std::atoi(argv[2]);
  std::ifstream v(argv[3]), r(argv[4]); std::string lv, lr; int n = 0, ok = 0, shown = 0;
  while (std::getline(v, lv) && std::getline(r, lr)) {
    if (lv.empty()) continue;
    for (char& c : lv) if (c == '|') c = ' ';
    std::istringstream s(lv); std::vector<double> a(K), b(K); std::string w;
    for (int k = 0; k < 2 * K; ++k) { s >> w; (k < K ? a[k] : b[k - K]) = dec(fmt, (uint32_t)std::stoul(w, nullptr, 16)); }
    s >> w; const uint32_t c = (uint32_t)std::stoul(w, nullptr, 16), want = (uint32_t)std::stoul(lr, nullptr, 16);
    const uint32_t got = bits((float)kh::dot(kh::Model::Cdna3, fmt, fmt, a.data(), b.data(), 1, K, from_bits(c)));
    const auto nan = [](uint32_t x) { return (x & 0x7f800000u) == 0x7f800000u && (x & 0x7fffffu); };
    ++n; if (got == want || (nan(got) && nan(want))) ++ok; else if (shown++ < 3) std::printf("  line %d: model %08x card %08x\n", n, got, want);
  }
  std::printf("%s K=%d: %d of %d\n", argv[3], K, ok, n);
  return ok == n ? 0 : 1;
}
