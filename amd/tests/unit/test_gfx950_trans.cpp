// v_rcp_f32, v_rsq_f32, v_sqrt_f32, v_exp_f32 and v_log_f32 of gfx950 (issue #729) against an MI350X's results over all 2^32 operands, measured with
// tools/numerics/amd-trans-card-run.sh (tools/numerics/amd/gfx950.hashes.txt, 64 hashes of 2^26 consecutive operands' results each; the definition of the hash
// is in tools/numerics/amd_trans_probe.cpp). The card's hashes are the RX 6800's, so the simulator's gfx950 path is the RDNA2 functions through
// rdna2::on_gfx950 (the NaN operand's quiet bit, the card's rule): this replays that very function, as gcn_exec.cpp calls it, against the card's file.
// v_sin_f32 and v_cos_f32 are modelled in part (rdna2_trans.hpp): the chunks that lie wholly in the modelled ranges are held to the card.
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
#include "vtest.hpp"

namespace {

constexpr uint64_t kBasis = 0xcbf29ce484222325ull, kPrime = 0x100000001b3ull;

using Fn = float (*)(float);

thread_local float (*g_fn)(float);
float on_card(float x) { return vgpu::amd::rdna2::on_gfx950(x, g_fn); }
uint32_t result_bits(Fn fn, uint32_t in) {
  g_fn = fn;
  return std::bit_cast<uint32_t>(on_card(std::bit_cast<float>(in)));
}

uint64_t chunk_hash(Fn fn, uint64_t first) {
  uint64_t chunk = kBasis;
  for (uint64_t block = first; block < first + (1ull << 26); block += 4096) {
    uint64_t h = kBasis;
    for (uint32_t i = 0; i < 4096; ++i) h = (h ^ result_bits(fn, static_cast<uint32_t>(block + i))) * kPrime;
    chunk = (chunk ^ h) * kPrime;
  }
  return chunk;
}

std::map<std::string, std::map<uint32_t, uint64_t>> card_hashes() {
  std::ifstream f(std::string(VGPU_SOURCE_DIR) + "/tools/numerics/amd/gfx1030.hashes.txt");
  if (!f) throw vtest::Failure("no hashes file");
  std::map<std::string, std::map<uint32_t, uint64_t>> out;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    char op[16], at[16];
    unsigned long long h;
    if (std::sscanf(line.c_str(), "%15s %15s %llx", op, at, &h) != 3 || std::string(at) == "all") continue;
    out[op][static_cast<uint32_t>(std::stoul(at, nullptr, 16))] = h;
  }
  return out;
}

// (Under a sanitizer one chunk in eight: the whole is a minute of one core natively.)
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
constexpr unsigned kStride = 8;
#else
constexpr unsigned kStride = 1;
#endif

bool every_chunk(unsigned) { return true; }

int check_operation(const char* name, Fn fn, bool (*modelled)(unsigned) = every_chunk) {
  static const auto cards = card_hashes();
  const auto& want = cards.at(name);
  VCHECK_EQ(want.size(), size_t{64});
  std::vector<uint64_t> got(64);
  std::atomic<unsigned> next{0};
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < std::max(1u, std::min(16u, std::thread::hardware_concurrency())); ++t)
    pool.emplace_back([&] {
      for (unsigned c; (c = next++ * kStride) < 64;)
        if (modelled(c)) got[c] = chunk_hash(fn, uint64_t{c} << 26);
    });
  for (auto& t : pool) t.join();
  int wrong = 0;
  for (unsigned c = 0; c < 64; c += kStride)
    if (modelled(c) && got[c] != want.at(c << 26) && wrong++ < 8) std::fprintf(stderr, "  %s: operands from %08x: %016llx, the card %016llx\n", name, c << 26, static_cast<unsigned long long>(got[c]), static_cast<unsigned long long>(want.at(c << 26)));
  return wrong;
}

}  // namespace

VTEST(rcp_is_the_mi350xs_on_all_2_to_the_32_operands) { VCHECK_EQ(check_operation("RCP", vgpu::amd::rdna2::rcp), 0); }
VTEST(rsq_is_the_mi350xs_on_all_2_to_the_32_operands) { VCHECK_EQ(check_operation("RSQ", vgpu::amd::rdna2::rsq), 0); }
VTEST(sqrt_is_the_mi350xs_on_all_2_to_the_32_operands) { VCHECK_EQ(check_operation("SQRT", vgpu::amd::rdna2::sqrt), 0); }
VTEST(exp_is_the_mi350xs_on_all_2_to_the_32_operands) { VCHECK_EQ(check_operation("EXP", vgpu::amd::rdna2::exp2), 0); }
VTEST(log_is_the_mi350xs_on_all_2_to_the_32_operands) { VCHECK_EQ(check_operation("LOG", vgpu::amd::rdna2::log2), 0); }
// A chunk is 8 exponent fields of one sign: chunk c holds the fields 8 (c % 32) to 8 (c % 32) + 7.
VTEST(sin_is_the_mi350xs_where_it_is_modelled) {   // (fields 0 to 111, and 152 up: whole turns, infinities and NaNs)
  VCHECK_EQ(check_operation("SIN", vgpu::amd::rdna2::sin_turns, [](unsigned c) { return c % 32 <= 13 || c % 32 >= 19; }), 0);
}
VTEST(cos_is_the_mi350xs_where_it_is_modelled) {   // (fields 0 to 119, and 152 up)
  VCHECK_EQ(check_operation("COS", vgpu::amd::rdna2::cos_turns, [](unsigned c) { return c % 32 <= 14 || c % 32 >= 19; }), 0);
}

// The two files are the same operation by operation (the measured fact the gfx950 path rests on), and the simulator's gfx950 path is not gfx1030's by accident.
VTEST(the_mi350x_hashes_are_the_rx6800s_for_every_operation) {
  const auto read = [](const char* name) {
    std::ifstream f(std::string(VGPU_SOURCE_DIR) + "/tools/numerics/amd/" + name);
    std::vector<std::string> lines;
    for (std::string l; std::getline(f, l);) if (!l.empty() && l[0] != '#') lines.push_back(l);
    std::sort(lines.begin(), lines.end());
    return lines;
  };
  const auto a = read("gfx1030.hashes.txt"), b = read("gfx950.hashes.txt");
  VCHECK_EQ(a.size(), size_t{520});
  VCHECK(a == b);
}

VTEST_MAIN
