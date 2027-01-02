// The simulator against what the L4 and the L40S (sm_89, AWS g6 and g6e, 2026-12-15) recorded, without a card, the shim or nvcc (issue #734, #753):
//   * every product of the 5,604-product survey of each card (nvidia/tests/data/cublas_splitk_sm89_<card>/survey.txt, classify.txt): the table the
//     profile names gives the slice length the survey measured, for each product whose slices matched the sum epilogue on random data; the products the
//     survey found of another structure ("odd") and the cut products that matched neither epilogue are NOT in the table (the plain chain: unverified);
//   * the profiles nvidia/l4 and nvidia/l40s name their tables, two tables that differ from each other and from the A10G's;
//   * tex.grad: both cards printed, byte for byte, the hashes of the RTX 3060 (nvidia/tests/e2e/texture_grad_expected.inc), which the profiles' texture
//     rule is (the same engine code for every compute capability below 9).
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <tuple>

#include "cublas_splitk.hpp"
#include "gemm_tensor_sum.hpp"
#include "vgpu/profile.hpp"
#include "vgpu/registry.hpp"
#include "vtest.hpp"

extern "C" int vgpu_tensor_sum_v2(int, unsigned* chunk, unsigned* chunk_tf32, int* cc, int* splitk) {
  *chunk = 8; *chunk_tf32 = 4; *cc = 89; *splitk = 3;
  return 1;
}
extern "C" int vgpu_tensor_sum_v1(int d, unsigned* a, unsigned* b, int* c) { int s; return vgpu_tensor_sum_v2(d, a, b, c, &s); }

using namespace vgpu::gemmtc;

namespace {
std::string slurp(const std::string& rel) {
  std::ifstream f(std::string(VGPU_SOURCE_DIR) + "/" + rel, std::ios::binary);
  if (!f) throw vtest::Failure("cannot read " + rel);
  return std::string(std::istreambuf_iterator<char>(f), {});
}

struct Counts { int listed = 0, unsplit = 0, odd = 0, dropped = 0; };

Counts check_survey(const char* card, SplitTable table) {
  const std::string dir = std::string("nvidia/tests/data/cublas_splitk_sm89_") + card;
  std::map<std::tuple<int, int, int, int, int, int>, std::string> cls;
  {
    std::istringstream in(slurp(dir + "/classify.txt"));
    int t, a, b, m, n, k, L; std::string c;
    while (in >> t >> a >> b >> m >> n >> k >> L >> c) {
      std::string rest; std::getline(in, rest);
      cls[{t, a, b, m, n, k}] = c;
    }
  }
  Counts out;
  std::istringstream in(slurp(dir + "/survey.txt"));
  std::string line;
  int rows = 0;
  while (std::getline(in, line)) {
    std::istringstream ls(line);
    std::string i, o, tag, slices, status;
    int m, n, k, ta, tb, alpha, beta, L, s;
    ls >> i >> o >> m >> n >> k >> ta >> tb >> alpha >> beta >> tag;
    if (!(ls >> L >> slices >> s >> status)) continue;
    ++rows;
    const bool out16 = o == "f16";
    const Format f = i == "f16" ? Format::F16 : i == "bf16" ? Format::Bf16 : Format::Tf32;
    const int type = i == "f16" ? (out16 ? 1 : 0) : i == "bf16" ? (out16 ? 3 : 2) : 4;
    const Plan p = plan_of(table, f, out16, ta != 0, tb != 0, m, n, k);
    const std::string where = std::string(card) + " " + line;
    if (status != "ok") {   // another structure: not a table row, the chain (unverified)
      if (p.len != 0) throw vtest::Failure("an 'odd' product is in the table: " + where);
      ++out.odd;
      continue;
    }
    if (i == "tf32" && static_cast<int64_t>(m) * n * k < (1 << 21)) continue;   // below cuBLAS's switch to the TF32 kernel: a plain FP32 kernel
    if (L >= k) {
      if (p.len != 0) throw vtest::Failure("an unsplit product is in the table: " + where);
      ++out.unsplit;
      continue;
    }
    const auto it = cls.find({type, ta, tb, m, n, k});
    const bool two = (k + L - 1) / L == 2;
    const bool dropped = (it != cls.end() && it->second != "S" && it->second != "A") || (it == cls.end() && two);
    if (dropped) {
      if (p.len != 0) throw vtest::Failure("a product that matched neither epilogue is in the table: " + where);
      ++out.dropped;
      continue;
    }
    if (p.len != L) throw vtest::Failure("slice length is not the survey's " + std::to_string(L) + ": " + where);
    if (p.serial != (it != cls.end() && it->second == "A")) throw vtest::Failure("epilogue form is not the classification's: " + where);
    ++out.listed;
  }
  if (rows != 5604) throw vtest::Failure(std::string(card) + ": the survey does not hold 5,604 products");
  return out;
}
}  // namespace

VTEST(l4_table_is_the_surveyed_products) {
  const Counts c = check_survey("l4", SplitTable::L4);
  if (c.listed != 1828) throw vtest::Failure("l4: " + std::to_string(c.listed) + " listed products, not 1,828");
  if (c.odd == 0 || c.dropped == 0) throw vtest::Failure("l4: the unverified products went missing from the count");
}

VTEST(l40s_table_is_the_surveyed_products) {
  const Counts c = check_survey("l40s", SplitTable::L40s);
  if (c.listed != 2011) throw vtest::Failure("l40s: " + std::to_string(c.listed) + " listed products, not 2,011");
  if (c.odd == 0 || c.dropped == 0) throw vtest::Failure("l40s: the unverified products went missing from the count");
}

VTEST(the_two_cards_cut_differently_from_each_other_and_from_the_a10g) {
  // 128x128x1024 f16 -> f32 NN: the products the e2e cases hold the cards to. Measured on the cards: the lengths below come from the surveys.
  int diff_l4_l40s = 0, diff_l4_a10g = 0, diff_l40s_a10g = 0;
  for (int m : {64, 128, 256}) for (int n : {64, 128, 256}) for (int k : {512, 1024, 2048, 4096}) {
    const int a = slice_len(SplitTable::L4, Format::F16, false, false, false, m, n, k);
    const int b = slice_len(SplitTable::L40s, Format::F16, false, false, false, m, n, k);
    const int c = slice_len(SplitTable::A10g, Format::F16, false, false, false, m, n, k);
    diff_l4_l40s += a != b; diff_l4_a10g += a != c; diff_l40s_a10g += b != c;
  }
  if (!diff_l4_l40s || !diff_l4_a10g || !diff_l40s_a10g) throw vtest::Failure("two of the tables agree on every probe product");
}

VTEST(profiles_carry_their_tables) {
  const vgpu::DeviceProfile l4 = vgpu::load_gpu("nvidia/l4"), l40s = vgpu::load_gpu("nvidia/l40s");
  if (l4.numerics.cublas_splitk != vgpu::CublasSplitK::L4) throw vtest::Failure("nvidia/l4 does not name the l4 table");
  if (l40s.numerics.cublas_splitk != vgpu::CublasSplitK::L40s) throw vtest::Failure("nvidia/l40s does not name the l40s table");
  // The TF32 boundary of the card (2^18, the card's first sweep point) is a profile value; every other profile keeps the RTX 3060's 2^21.
  if (l4.numerics.cublas_tf32_min_mnk != (int64_t(1) << 18) || l40s.numerics.cublas_tf32_min_mnk != (int64_t(1) << 18))
    throw vtest::Failure("the sm_89 profiles do not carry numerics.cublas_tf32_min_mnk = 2^18");
  for (const char* other : {"nvidia/a10g", "nvidia/rtx3060", "nvidia/h100"})
    if (vgpu::load_gpu(other).numerics.cublas_tf32_min_mnk != (int64_t(1) << 21)) throw vtest::Failure(std::string(other) + " changed its TF32 boundary");
  // The TF32 tie rule (issue #860): even on the compute capability 12.0 profiles, away from zero elsewhere.
  for (const char* even : {"nvidia/rtx-pro-6000-server", "nvidia/rtx-pro-6000", "nvidia/rtx-pro-6000-max-q", "nvidia/rtx-pro-4500", "nvidia/rtx5090"})
    if (!vgpu::load_gpu(even).numerics.cublas_tf32_ties_even) throw vtest::Failure(std::string(even) + " does not round TF32 ties to even");
  for (const char* away : {"nvidia/a10g", "nvidia/rtx3060", "nvidia/l4", "nvidia/h100"})
    if (vgpu::load_gpu(away).numerics.cublas_tf32_ties_even) throw vtest::Failure(std::string(away) + " changed its TF32 tie rule");
  if (l4.cc_major != 8 || l4.cc_minor != 9 || l40s.cc_major != 8 || l40s.cc_minor != 9) throw vtest::Failure("the sm_89 profiles are not compute capability 8.9");
}

// The TF32 K sweep at 128x128 NN (K = 16 .. 1024, alpha 1, beta 0): the slice length whose chain-of-chunks sum has the card's checksum
// (tools/cublas_splitk/tf32_sweep.cu --check, run on the L4 rig 2026-12-16 against both cards' sweep files: check-l4.txt, check-l40s.txt), as the table gives it.
// A slice as long as K is one chain, which the table does not list.
VTEST(the_tf32_k_sweep_follows_the_fitted_slices) {
  for (const auto& [card, table] : {std::pair<const char*, SplitTable>{"l4", SplitTable::L4}, {"l40s", SplitTable::L40s}}) {
    std::istringstream in(slurp(std::string("nvidia/tests/data/card/sm89-l4/tf32/check-") + card + ".txt"));
    std::string line;
    int seen = 0;
    while (std::getline(in, line)) {
      int K = 0, L = 0;
      unsigned long long sum = 0;
      if (std::sscanf(line.c_str(), "check 128x128x%d checksum 0x%llx L: %d", &K, &sum, &L) != 3) throw vtest::Failure(std::string(card) + ": no slice length found for " + line);
      const int got = slice_len(table, Format::Tf32, false, false, false, 128, 128, K);
      if (L >= K ? got != 0 && got < K : got != L) throw vtest::Failure(std::string(card) + " K = " + std::to_string(K) + ": table slice " + std::to_string(got) + ", fitted " + std::to_string(L));
      ++seen;
    }
    if (seen != 11) throw vtest::Failure(std::string(card) + ": the sweep file holds " + std::to_string(seen) + " TF32 lines, not 11");
  }
}

VTEST(tex_grad_of_both_cards_is_the_rtx3060s) {
  // Issue #753: the 3D tex.grad rule on sm_89. Each card's `texture_grad --print` equals the RTX 3060's expected hashes, byte for byte.
  const std::string want = slurp("nvidia/tests/e2e/texture_grad_expected.inc");
  if (want.size() < 1000) throw vtest::Failure("texture_grad_expected.inc is empty");
  for (const char* card : {"l4", "l40s"}) {
    const std::string got = slurp(std::string("nvidia/tests/data/card/sm89-") + card + "/texture_grad.print.txt");
    if (got != want) throw vtest::Failure(std::string(card) + ": texture_grad --print is not the RTX 3060's hashes");
    if (got.find("3d-divergent") == std::string::npos) throw vtest::Failure(std::string(card) + ": the print holds no 3D cases");
  }
}

VTEST_MAIN
