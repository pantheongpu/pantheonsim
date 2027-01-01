// v_log_f32 (amd/src/rdna2_log.cpp), v_sin_f32 and v_cos_f32 (amd/src/rdna2_sincos.cpp) of gfx1030 and gfx1031 against an RX 6800's results, one hash per binade of one sign
// (issue #729): amd/tests/data/gfx1030.trans-binade-hashes.txt, 512 hashes of 2^23 consecutive operands for each of LOG, SIN and COS (measured; an RX 6700 XT gave the same).
// The hash is the one of tools/numerics/amd_trans_probe.cpp (4096-result blocks, FNV-1a 64 over the 32-bit results, a chunk is FNV-1a over its blocks' hashes). What is held:
// every binade of both signs of all three, that is all 2^32 operands (the hashes were written on 2026-12-08, before the sine and cosine model of rdna2_sincos.cpp existed).
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "../../src/rdna2_trans.hpp"
#include "../../src/transcendental.hpp"
#include "vtest.hpp"

namespace {

constexpr uint64_t kBasis = 0xcbf29ce484222325ull, kPrime = 0x100000001b3ull;
using Fn = float (*)(float);

uint32_t result_bits(Fn fn, uint32_t in) {
  const float r = fn(std::bit_cast<float>(in));
  if ((in & 0x7f800000u) == 0x7f800000u && (in & 0x7fffffu)) return in | 0x400000u;   // a NaN operand: the card's rule, not this function's
  return std::bit_cast<uint32_t>(r);
}

uint64_t chunk_hash(Fn fn, uint64_t first, unsigned bits = 23) {
  uint64_t chunk = kBasis;
  for (uint64_t block = first; block < first + (1ull << bits); block += 4096) {
    uint64_t h = kBasis;
    for (uint32_t i = 0; i < 4096; ++i) h = (h ^ result_bits(fn, static_cast<uint32_t>(block + i))) * kPrime;
    chunk = (chunk ^ h) * kPrime;
  }
  return chunk;
}

std::map<std::string, std::map<uint32_t, uint64_t>> card_hashes() {
  std::ifstream f(std::string(VGPU_SOURCE_DIR) + "/amd/tests/data/gfx1030.trans-binade-hashes.txt");
  if (!f) throw vtest::Failure("no hashes file");
  std::map<std::string, std::map<uint32_t, uint64_t>> out;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    char op[16], at[16];
    unsigned long long h;
    if (std::sscanf(line.c_str(), "%15s %15s %llx", op, at, &h) != 3) continue;
    out[op][static_cast<uint32_t>(std::stoul(at, nullptr, 16))] = h;
  }
  return out;
}

// (Under a sanitizer one binade in eight.)
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
constexpr unsigned kStride = 8;
#else
constexpr unsigned kStride = 1;
#endif

// The binades (exponent field, both signs) of `name` for which keep(field) holds must have the card's hash; returns how many do not, and how many were checked.
template <class Keep>
int check(const char* name, Fn fn, Keep keep, unsigned expect_checked) {
  static const auto cards = card_hashes();
  const auto& want = cards.at(name);
  VCHECK_EQ(want.size(), size_t{512});
  std::vector<unsigned> todo;
  for (unsigned c = 0; c < 512; c += kStride)
    if (keep((c & 255u))) todo.push_back(c);
  if (kStride == 1) VCHECK_EQ(todo.size(), size_t{expect_checked});
  std::vector<uint64_t> got(todo.size());
  std::atomic<unsigned> next{0};
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < std::max(1u, std::min(16u, std::thread::hardware_concurrency())); ++t)
    pool.emplace_back([&] {
      for (unsigned i; (i = next++) < todo.size();) got[i] = chunk_hash(fn, uint64_t{todo[i]} << 23);
    });
  for (auto& t : pool) t.join();
  int wrong = 0;
  for (size_t i = 0; i < todo.size(); ++i)
    if (got[i] != want.at(todo[i] << 23) && wrong++ < 8) std::fprintf(stderr, "  %s: operands from %08x: %016llx, the card %016llx\n", name, todo[i] << 23, static_cast<unsigned long long>(got[i]), static_cast<unsigned long long>(want.at(todo[i] << 23)));
  return wrong;
}

}  // namespace

VTEST(log_is_the_rx6800s_in_every_binade_of_both_signs) { VCHECK_EQ(check("LOG", vgpu::amd::rdna2::log2, [](unsigned) { return true; }, 512), 0); }
VTEST(sin_is_the_rx6800s_in_every_binade_of_both_signs) {
  VCHECK_EQ(check("SIN", vgpu::amd::rdna2::sin_turns, [](unsigned) { return true; }, 512), 0);
  // The float product of a tiny angle ends at 3 * 2^-13, half way through the binade of exponent field 115: the two halves of that binade apart, either sign (2^22 operands each).
  static const auto cards = card_hashes();
  for (uint32_t first : {0x39800000u, 0xb9800000u}) VCHECK(chunk_hash(vgpu::amd::rdna2::sin_turns, first, 22) == cards.at("SIN22").at(first));
}
VTEST(cos_is_the_rx6800s_in_every_binade_of_both_signs) { VCHECK_EQ(check("COS", vgpu::amd::rdna2::cos_turns, [](unsigned) { return true; }, 512), 0); }

VTEST_MAIN
