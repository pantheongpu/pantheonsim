// Round 33 part G (docs/amddelta-r33.md): the AMD card path's delta copies and size gate, the parts that need no card: the card's page signature
// (which the hash kernel tools/amdcard-r33/pagehash.hip must match), page runs, dirty marks, and the gate's choice. The card side runs on an MI300X.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "vgpu/amdcard_r30.hpp"
#include "vtest.hpp"

using namespace vgpu::amdcard;

namespace {
// The signature as the kernel computes it: 256 threads, each summing words tid, tid+256, ..., then a tree sum. Must equal card_sig.
uint64_t kernel_order_sig(const uint8_t* p, uint64_t n) {
  uint64_t part[256] = {};
  const uint64_t words = (n + 7) / 8;
  for (uint64_t t = 0; t < 256; ++t)
    for (uint64_t i = t; i < words; i += 256) {
      uint64_t w = 0;
      if ((i + 1) * 8 <= n) std::memcpy(&w, p + i * 8, 8);
      else
        for (uint64_t b = i * 8; b < n; ++b) w |= static_cast<uint64_t>(p[b]) << (8 * (b - i * 8));
      part[t] += vgpu::memo::mix64(w ^ (kSigK * (i + 1)));
    }
  for (unsigned k = 128; k > 0; k >>= 1)
    for (unsigned t = 0; t < k; ++t) part[t] += part[t + k];
  return part[0] + n;
}
}  // namespace

VTEST(card_sig_matches_the_kernels_order) {
  std::mt19937_64 rng(33);
  std::vector<uint8_t> page(kSigPage);
  for (uint64_t n : {uint64_t{4096}, uint64_t{4095}, uint64_t{4089}, uint64_t{8}, uint64_t{7}, uint64_t{1}, uint64_t{2048}}) {
    for (auto& b : page) b = static_cast<uint8_t>(rng());
    VCHECK_EQ(card_sig(page.data(), n), kernel_order_sig(page.data(), n));
  }
}

VTEST(card_sig_sees_every_one_word_change) {
  std::mt19937_64 rng(7);
  std::vector<uint8_t> page(kSigPage);
  for (auto& b : page) b = static_cast<uint8_t>(rng());
  const uint64_t base = card_sig(page.data(), kSigPage);
  for (uint64_t i = 0; i < kSigPage; i += 61) {
    std::vector<uint8_t> q = page;
    q[i] ^= static_cast<uint8_t>(1 + rng() % 255);
    VCHECK(card_sig(q.data(), kSigPage) != base);
  }
  // two pages with the same words in another order differ (the word's index is in its term)
  std::vector<uint8_t> a(16, 0), b(16, 0);
  a[0] = 1, b[8] = 1;
  VCHECK(card_sig(a.data(), 16) != card_sig(b.data(), 16));
  // the zero page
  std::vector<uint8_t> z(kSigPage, 0);
  VCHECK_EQ(zero_card_sig(kSigPage), card_sig(z.data(), kSigPage));
  VCHECK_EQ(zero_card_sig(100), card_sig(z.data(), 100));
  VCHECK_EQ(zero_sim_sig(kSigPage), vgpu::memo::page_hash(z.data(), kSigPage));
}

VTEST(pages_and_lengths) {
  VCHECK_EQ(pages_of(0), uint64_t{0});
  VCHECK_EQ(pages_of(1), uint64_t{1});
  VCHECK_EQ(pages_of(4096), uint64_t{1});
  VCHECK_EQ(pages_of(4097), uint64_t{2});
  VCHECK_EQ(page_len(4097, 0), uint64_t{4096});
  VCHECK_EQ(page_len(4097, 1), uint64_t{1});
}

VTEST(runs_join_short_gaps) {
  using R = std::vector<std::pair<uint64_t, uint64_t>>;
  VCHECK(runs({}, 4).empty());
  VCHECK(runs({0, 0, 0}, 4).empty());
  VCHECK(runs({1, 0, 0, 1}, 2) == (R{{0, 4}}));
  VCHECK(runs({1, 0, 0, 1}, 1) == (R{{0, 1}, {3, 1}}));
  VCHECK(runs({1, 0, 0, 1}, 0) == (R{{0, 1}, {3, 1}}));
  VCHECK(runs({0, 1, 1, 0, 1, 0, 0}, 1) == (R{{1, 4}}));
  VCHECK(runs({1, 1, 1}, 0) == (R{{0, 3}}));
  VCHECK(runs({0, 0, 1}, 16) == (R{{2, 1}}));
  // random: every marked page is in a run, runs are ordered and apart by more than the gap, and each starts and ends on a marked page
  std::mt19937_64 rng(5);
  for (int t = 0; t < 500; ++t) {
    std::vector<uint8_t> m(rng() % 200);
    for (auto& x : m) x = rng() % 4 == 0;
    const uint64_t gap = rng() % 5;
    const R r = runs(m, gap);
    std::vector<uint8_t> cov(m.size(), 0);
    for (size_t i = 0; i < r.size(); ++i) {
      VCHECK(m[r[i].first] && m[r[i].first + r[i].second - 1]);
      if (i) VCHECK(r[i].first > r[i - 1].first + r[i - 1].second + gap);
      for (uint64_t p = r[i].first; p < r[i].first + r[i].second; ++p) cov[p] = 1;
    }
    for (size_t p = 0; p < m.size(); ++p)
      if (m[p]) VCHECK(cov[p]);
  }
}

VTEST(mark_span_marks_the_pages_a_write_touches) {
  std::vector<uint8_t> m(4, 0);   // an allocation of 4 pages at 0x10000 (size 3.5 pages)
  const uint64_t base = 0x10000, size = 3 * 4096 + 2048;
  VCHECK_EQ(mark_span(m, base, size, base + 4095, base + 4097), uint64_t{2});
  VCHECK(m[0] && m[1] && !m[2] && !m[3]);
  VCHECK_EQ(mark_span(m, base, size, base + 4095, base + 4097), uint64_t{0});   // already marked
  VCHECK_EQ(mark_span(m, base, size, 0, base), uint64_t{0});                    // before it
  VCHECK_EQ(mark_span(m, base, size, base + size, base + size + 100), uint64_t{0});   // after it
  VCHECK_EQ(mark_span(m, base, size, base + size - 1, base + size + 100), uint64_t{1});   // the last byte only
  VCHECK(m[3] && !m[2]);
}

VTEST(gate_keeps_small_launches_and_takes_big_ones) {
  GateCosts c;   // the defaults
  GateInput small;
  small.items = 4u << 20, small.code_bytes = 120;   // vadd 4M: ~0.1 s of estimate is far below the start
  small.push_bytes = 48u << 20;
  VCHECK(!gate_card(small, c));
  GateInput big = small;
  big.items = 4096ull * 4096, big.code_bytes = 4000;   // a tiled SGEMM 4096
  big.push_bytes = 192u << 20;
  VCHECK(gate_card(big, c));
  // measured: a kernel the simulator ran at 1 us per item is taken at 1M items once the card runs, not at 1000
  GateInput m;
  m.sim_s_per_item = 1e-6, m.started = true, m.items = 1u << 20;
  VCHECK(gate_card(m, c));
  m.items = 1000;
  VCHECK(!gate_card(m, c));
  // the start counts only before the card runs
  GateInput s = m;
  s.items = 200000;   // 0.2 s
  VCHECK(gate_card(s, c));
  s.started = false;
  VCHECK(!gate_card(s, c));
  // copies count: 8 GB to push costs about a second
  s.started = true, s.push_bytes = 8ull << 30;
  VCHECK(!gate_card(s, c));
}

VTEST(gate_tiled_kernels_and_the_start_credit) {
  GateCosts c;
  GateInput g;   // a tiled SGEMM 2048 (MI350X: 0.79 s a launch in the simulator, 512 code bytes, LDS)
  g.items = 4u << 20, g.code_bytes = 512, g.push_bytes = 48u << 20;
  VCHECK(!gate_card(g, c));   // (without the LDS factor its straight-line estimate is 0.09 s)
  g.lds = true;
  VCHECK(gate_card(g, c));
  // softmax 2048 (524288 items, LDS, 0.024 s a launch): stays; so does SGEMM 1024 (0.11 s a launch: the start would not pay back over 3 launches)
  GateInput sm;
  sm.items = 524288, sm.code_bytes = 4000, sm.lds = true, sm.push_bytes = 8u << 20;
  VCHECK(!gate_card(sm, c));
  GateInput g1 = g;
  g1.items = 1u << 20, g1.push_bytes = 12u << 20;
  VCHECK(!gate_card(g1, c));
  // an unrolled library kernel counts at most max_insns instructions: rocBLAS 1024 (65536 items, 40 KB of code) stays
  GateInput t;
  t.items = 65536, t.code_bytes = 40000, t.lds = true, t.push_bytes = 12u << 20;
  VCHECK(!gate_card(t, c));
  // the start is paid in full until the kept launches have taken credit_after starts' worth of time
  VCHECK_EQ(start_left(c, 0.0), c.start_s);
  VCHECK_EQ(start_left(c, c.start_s * 3.9), c.start_s);
  VCHECK_EQ(start_left(c, c.start_s * 4.0), 0.0);
}

VTEST(switches_are_off_unless_set_and_gate_has_a_name) {
  // (the process environment of the test sets neither; r28_env gives no default for them)
  VCHECK(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_AMD_DELTA") == nullptr || std::getenv("VGPU_HOST_GPU_AMD_DELTA"));
  VCHECK(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_AMD_GATE") == nullptr || std::getenv("VGPU_HOST_GPU_AMD_GATE"));
  VCHECK_EQ(std::string(refusal_name(Refusal::Gate)), std::string("gate"));
}

// (round 34 part G, docs/amddelta-r34.md) a GEMM library kernel's work from its named arguments, and the gate's choice by it
VTEST(gate_gemm_flops_from_arguments) {
  std::vector<uint8_t> kb(128, 0);
  const auto put32 = [&](uint32_t at, uint32_t v) { std::memcpy(kb.data() + at, &v, 4); };
  std::vector<NamedArg> a = {{"D", 0, 8}, {"SizesFree0", 40, 4}, {"SizesFree1", 44, 4}, {"SizesFree2", 48, 4}, {"SizesSum0", 52, 4}};
  put32(40, 4096), put32(44, 4096), put32(48, 1), put32(52, 4096);
  VCHECK_EQ(gemm_flops(a, kb.data(), kb.size()), 2.0 * 4096 * 4096 * 4096);
  put32(48, 0);   // (a batch of 0 is read as 1)
  VCHECK_EQ(gemm_flops(a, kb.data(), kb.size()), 2.0 * 4096 * 4096 * 4096);
  put32(48, 3);
  VCHECK_EQ(gemm_flops(a, kb.data(), kb.size()), 3 * 2.0 * 4096 * 4096 * 4096);
  VCHECK_EQ(gemm_flops(a, kb.data(), 50), 0.0);   // arguments too short
  std::vector<NamedArg> nok = {{"SizesFree0", 40, 4}, {"SizesFree1", 44, 4}};
  VCHECK_EQ(gemm_flops(nok, kb.data(), kb.size()), 0.0);   // no K
  std::vector<NamedArg> odd = {{"SizesFree0", 40, 2}, {"SizesFree1", 44, 4}, {"SizesSum0", 52, 4}};
  VCHECK_EQ(gemm_flops(odd, kb.data(), kb.size()), 0.0);   // a size that is not whole u32 words
  // the fallback kernels' packed form: SizesFree (u96: M, N, batch) and SizesSum (K)
  std::vector<NamedArg> packed = {{"SizesFree", 120, 12}, {"SizesSum", 132, 4}};
  std::vector<uint8_t> pb(160, 0);
  const auto pput = [&](uint32_t at, uint32_t v) { std::memcpy(pb.data() + at, &v, 4); };
  pput(120, 2048), pput(124, 1024), pput(128, 0), pput(132, 512);
  VCHECK_EQ(gemm_flops(packed, pb.data(), pb.size()), 2.0 * 2048 * 1024 * 512);
  pput(128, 2);
  VCHECK_EQ(gemm_flops(packed, pb.data(), pb.size()), 2 * 2.0 * 2048 * 1024 * 512);
  pput(124, 0);   // (N = 0: no work)
  VCHECK_EQ(gemm_flops(packed, pb.data(), pb.size()), 0.0);
  std::vector<NamedArg> both = {{"SizesFree", 120, 12}, {"SizesFree0", 40, 4}, {"SizesSum", 132, 4}};
  VCHECK_EQ(gemm_flops(both, pb.data(), pb.size()), 0.0);
  // the gate: rocBLAS 4096 (137 GFLOP) goes to the card from its first launch, 1024 (2.1 GFLOP) and 2048 (17 GFLOP) stay, all with no code size
  GateCosts c;
  GateInput g;
  g.items = 65536, g.lds = true, g.push_bytes = 200u << 20;
  g.flops = 2.0 * 4096 * 4096 * 4096;
  VCHECK(gate_card(g, c));
  g.flops = 2.0 * 1024 * 1024 * 1024, g.push_bytes = 12u << 20;
  VCHECK(!gate_card(g, c));
  g.flops = 2.0 * 2048 * 2048 * 2048, g.push_bytes = 48u << 20;
  VCHECK(!gate_card(g, c));
  // a measured rate per flop wins over the default, and carries across sizes (the same kernel name serves several sizes)
  g.sim_s_per_flop = 1e-10;
  VCHECK(gate_card(g, c));
  g.flops = 0;   // not a GEMM: round 33's estimate (no code size: one instruction per item)
  VCHECK(!gate_card(g, c));
}

// (round 36 part T) a measured processor has its own start; every other keeps the default
VTEST(gate_start_by_processor) {
  VCHECK(GateCosts::start_of("gfx1030", 0.25) == 0.04);
  VCHECK(GateCosts::start_of("gfx1031", 0.25) == 0.04);
  for (const char* a : {"gfx942", "gfx950", "gfx1100", "gfx1201", "gfx10", ""}) VCHECK(GateCosts::start_of(a, 0.25) == 0.25);
}

VTEST(a_guess_is_weighed_against_the_long_start) {
  GateCosts c;
  c.start_s = 0.04;
  GateInput guess, measured, gemm;
  measured.sim_s_per_item = 1e-9;
  gemm.flops = 1e10;
  VCHECK(start_for(guess, c, 0) == 0.25);
  VCHECK(start_for(measured, c, 0) == 0.04);
  VCHECK(start_for(gemm, c, 0) == 0.04);
  VCHECK(start_for(measured, c, 0.17) == 0.0);   // (four starts' worth kept: paid)
  VCHECK(start_for(guess, c, 0.17) == 0.25);
  c.start_s = 0.25;                              // (any other card: as before)
  VCHECK(start_for(guess, c, 0) == start_left(c, 0) && start_for(measured, c, 0) == start_left(c, 0));
}

VTEST_MAIN
