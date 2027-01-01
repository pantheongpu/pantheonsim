// Round 22 (fp8batched), patch 0047: the Triton kernel w8a8_block_dynamic_fp8_matmul_batched_kernel run as host code under turbo
// (include/vgpu/exec/ptx_host_kernels_fp8b.inc) against the PTX interpreter running the same kernel.
//
// The kernel is the finegrained-fp8 Hub kernel's batched expert matmul (version 4, the `kernels` snapshot d46ff509; Apache-2.0) as Triton
// 3.8.0 compiles it for sm_90 with num_warps 2 and num_stages 2 (fp8_batched.ptx.inc: the PTX from the Triton cache of a Qwen4-35B-A3B-FP8
// generate() run, unchanged). Every case builds what the launcher builds (A as S rows of K bf16, B as E x N x K E4M3, Bs as E x N/128 x K/128
// f32, ExpertIds as S int64, C as S x N bf16; grid S by N / 128) and runs the launch twice in one process: with VGPU_TURBO_FP8_BATCHED=0 (the
// interpreter) and with the path on and trusted at once (VGPU_TURBO_FP8_BATCHED_CHECK=0). The bytes of C must be the same. Under `--mode turbo`
// the second run is the host code (the test requires that it was taken: no instructions counted); in simple mode it is the interpreter again,
// so the test is registered both ways, and with VGPU_TURBO_FP8_BATCHED_SCALAR=1 for the scalar path.
//
// Cases: one row; decode's eight rows with eight experts; rows that share an expert (more than 16, so the host splits them); expert ids at or
// over num_experts (the sentinel: the program returns, C's row keeps what it held); K of one and several blocks; several column tiles; rows of
// C wider than N; a broadcast activation row (stride_am 0); C allocated between ExpertIds and Bs; activations with zeros, signed zeros,
// subnormal and large values; every E4M3 weight byte; scales of several magnitudes.
//
// THE ORDER (turbo registrations only: simple mode's mma is the device's tensor-core model). (1) order_probe measures, in the
// interpreter, the order in which the kernel sums a block's 128 products (as 0046's test did for the grouped kernel), requires it to be
// the chain the host code uses (ptxf8::kChain, restated below as kChainRef), and requires the host path to give the probe's bytes. (2) Each shape has a cancel case whose exact dot is zero, so that C is the residue of the f32 roundings.
// order_cases_reject_wrong_orders computes those cases in the test itself, in kChainRef's order and in five wrong ones (k 0..127 in turn; each
// pair swapped; the two mma of each 32 swapped; each mma's 16 reversed; 0046's first, wrong, guess of 16 contiguous k per mma), and requires
// the interpreter's bytes to be kChainRef's and different from every wrong order's: so these cases fail on each of those orders.
// It also holds the rules: a NaN activation or weight, a kernel with one instruction changed and a diagnostic all stay in the interpreter;
// CHECK=all gives the interpreter's bytes; and (last, since it turns the path off for the process) a host result made wrong on purpose
// (VGPU_TURBO_FP8_BATCHED_TEST_FLIP) is caught by the check, which turns the path off.
//
// VGPU_FP8B_PRINT=<file.ptx>: print the canonical print of every entry of the file (how ptx_host_kernels_fp8b_prints.inc was made).
// VGPU_FP8B_PTX=<file.ptx> VGPU_FP8B_WARPS=<n> VGPU_FP8B_SHARED=<bytes>: run everything on another of the twelve builds.
#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "vgpu/error.hpp"
#include "vgpu/exec/launch.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/ptx/parser.hpp"
#include "vgpu/registry.hpp"
#include "vtest.hpp"

namespace ptxk_test {
namespace ptx = vgpu::ptx;
#include "vgpu/exec/ptx_kernel_match.inc"
}  // namespace ptxk_test

using namespace vgpu;
using vgpu::exec::LaunchConfig;

namespace {

const char* kPtx =
#ifdef VGPU_FP8_SM120   // (test_turbo_fp8_batched_sm120.cpp, patch 0233: the sm_120a build with num_warps 2 and num_stages 2)
#include "fp8_batched.sm120.ptx.inc"
#else
#include "fp8_batched.ptx.inc"
#endif
    ;
#ifdef VGPU_FP8_SM120
constexpr bool kSm120 = true;
constexpr uint32_t kShared = 16768;
constexpr const char* kGpu = "nvidia/rtx-pro-6000-server";
#else
constexpr bool kSm120 = false;
constexpr uint32_t kShared = 16896;
constexpr const char* kGpu = "nvidia/h100";
#endif

bool turbo_mode() {
  const char* mode = std::getenv("VGPU_ENTERPRISE_MODE");
  const char* opt = std::getenv("VGPU_TURBO_CPU");
  return mode && std::strcmp(mode, "turbo") == 0 && !(opt && std::strcmp(opt, "0") == 0);
}

const ptx::Module& module_of(const std::string& text) {
  static std::unordered_map<std::string, ptx::Module> mods;
  auto it = mods.find(text);
  if (it == mods.end()) it = mods.emplace(text, ptx::parse(text)).first;
  return it->second;
}
const std::string& ptx_text() {
  static const std::string t = [] {
    const char* f = std::getenv("VGPU_FP8B_PTX");
    if (!f || !*f) return std::string(kPtx);
    std::ifstream in(f);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
  }();
  return t;
}
uint32_t env_u32(const char* name, uint32_t dflt) {
  const char* v = std::getenv(name);
  return v && *v ? static_cast<uint32_t>(std::strtoul(v, nullptr, 10)) : dflt;
}
const ptx::EntryFn& kernel(const std::string& text = ptx_text()) { return module_of(text).entries.at(0); }

struct Rng {
  uint64_t x;
  uint32_t next() {
    x ^= x << 13, x ^= x >> 7, x ^= x << 17;
    return static_cast<uint32_t>(x >> 16);
  }
};

template <typename T>
std::vector<uint8_t> bytes_of(const T& v) {
  std::vector<uint8_t> b(sizeof v);
  std::memcpy(b.data(), &v, sizeof v);
  return b;
}

// The chain of ptx_host_kernels_fp8.inc (ptxf8::kChain), restated: position c of a K block's chain takes k = kChainRef(c).
constexpr uint32_t kChainRef(uint32_t c) {
  const uint32_t p = c / 32, second = (c / 16) % 2, s = c % 16;
  return 32 * p + 2 * second + 4 * (s / 2) + s % 2;
}

struct Case {
  std::vector<int64_t> ids;      // ExpertIds (S of them); an id >= E is the sentinel
  int32_t E = 4, N = 256, K = 256;
  int32_t extra_cm = 0;          // C's row stride is N + extra_cm
  uint64_t seed = 1;
  bool nan_a = false, nan_w = false;
  bool cancel = false;           // the order test: see run()
  bool c_between = false;        // C allocated between ExpertIds and Bs
  bool broadcast = false;        // stride_am 0: every row reads row 0
  std::vector<uint16_t> a_fixed;  // when not empty: the activations (and the weights b_fixed, block scales 1)
  std::vector<uint8_t> b_fixed;
};

struct Data {
  std::vector<uint16_t> A;
  std::vector<uint8_t> B;
  std::vector<float> Bs;
};

struct Outcome {
  std::vector<uint8_t> c;
  exec::LaunchStats stats;
  Data d;
};

float e4m3_of(uint8_t b) {   // (not a NaN code)
  const int e = (b >> 3) & 15, m = b & 7;
  const float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(static_cast<float>(m), -9);
  return b & 0x80 ? -v : v;
}
uint16_t bf16_of(float f) {
  const uint32_t u = std::bit_cast<uint32_t>(f);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

Data make_data(const Case& c) {
  const int32_t S = static_cast<int32_t>(c.ids.size()), E = c.E, N = c.N, K = c.K;
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 7};
  Data d;
  d.A.resize(size_t(std::max(S, 1)) * K);
  for (auto& v : d.A) {
    const uint32_t k = r.next() % 64;
    float f = (static_cast<float>(r.next() % 20001) - 10000.0f) / 1000.0f * std::ldexp(1.0f, static_cast<int>(r.next() % 9) - 4);
    if (k == 0) f = 0.0f;
    if (k == 1) f = -0.0f;
    if (k == 2) f = std::ldexp(static_cast<float>(r.next() % 100 + 1), -133);   // a subnormal bf16
    if (k == 3) f = std::ldexp(1.5f, 100) * (r.next() & 1 ? -1.0f : 1.0f);
    v = bf16_of(f);
  }
  if (c.nan_a && S) d.A[size_t(r.next() % S) * K + r.next() % K] = 0x7FC1;
  d.B.resize(size_t(E) * N * K);
  for (auto& v : d.B) {
    uint8_t b = static_cast<uint8_t>(r.next());
    if ((b & 0x7F) == 0x7F) b ^= 1;
    v = b;
  }
  if (c.nan_w) {   // in an expert some row uses
    const int64_t e = c.ids.empty() ? 0 : c.ids[0];
    d.B[size_t(e) * N * K + r.next() % (size_t(N) * K)] = 0x7F;
  }
  // The order test: every activation an E4M3 value and 448 first in each block of 128 (so the scale is 448 / 448 and the quantised row is
  // the row itself), and the second 64 of each block the first 64 again with the weights negated. The exact dot of a block is then zero
  // and what the kernel gives is the residue of its f32 roundings, which depends on the order of the products.
  if (c.cancel) {
    for (int32_t row = 0; row < S; ++row)
      for (int32_t k = 0; k < K; ++k) {
        uint8_t b = static_cast<uint8_t>(r.next());
        if ((b & 0x7F) == 0x7F) b ^= 1;
        d.A[size_t(row) * K + k] = bf16_of(k % 128 == 0 ? 448.0f : e4m3_of(b));
      }
    for (int32_t row = 0; row < S; ++row)
      for (int32_t k = 0; k < K; ++k)
        if (k % 128 >= 64) d.A[size_t(row) * K + k] = d.A[size_t(row) * K + k - 64];
    for (size_t n = 0; n < size_t(E) * N; ++n)
      for (int32_t k = 0; k < K; ++k)
        if (k % 128 >= 64) d.B[n * K + k] = d.B[n * K + k - 64] ^ 0x80;
  }
  const int32_t nb = N / 128, kb = K / 128;
  d.Bs.resize(size_t(E) * nb * kb);
  for (auto& v : d.Bs) v = std::ldexp(1.0f + static_cast<float>(r.next() % 1000) / 1000.0f, -4 - static_cast<int>(r.next() % 9));
  if (!c.a_fixed.empty()) d.A = c.a_fixed, d.B = c.b_fixed, std::fill(d.Bs.begin(), d.Bs.end(), 1.0f);
  return d;
}

Outcome run(const Case& c, const char* on, const char* check, const std::string& text = ptx_text()) {
  if (on) setenv("VGPU_TURBO_FP8_BATCHED", on, 1);
  else unsetenv("VGPU_TURBO_FP8_BATCHED");
  if (check) setenv("VGPU_TURBO_FP8_BATCHED_CHECK", check, 1);
  else unsetenv("VGPU_TURBO_FP8_BATCHED_CHECK");
  const int32_t S = static_cast<int32_t>(c.ids.size()), E = c.E, N = c.N, K = c.K;
  Outcome o;
  o.d = make_data(c);
  const Data& d = o.d;
  const int32_t nb = N / 128, kb = K / 128, stride_cm = N + c.extra_cm;

  MemoryManager mem{1ull << 28};
  DeviceProfile prof = load_gpu(kGpu);
  auto put = [&](const void* p, uint64_t len) {
    const uint64_t a = mem.alloc(len + 256);
    mem.write(a, p, len);
    return a;
  };
  const uint64_t c_bytes = uint64_t(std::max(S, 1)) * stride_cm * 2;
  const uint64_t pa = put(d.A.data(), d.A.size() * 2), pb = put(d.B.data(), d.B.size());
  const uint64_t pids = put(c.ids.data(), std::max<size_t>(c.ids.size(), 1) * 8);
  const uint64_t pc_early = c.c_between ? mem.alloc(c_bytes + 256) : 0;
  const uint64_t pbs = put(d.Bs.data(), d.Bs.size() * 4);
  const uint64_t pc = c.c_between ? pc_early : mem.alloc(c_bytes + 256);
  std::vector<uint8_t> fill(c_bytes, 0xA5);
  mem.write(pc, fill.data(), fill.size());
  const uint64_t scratch = mem.alloc(256);
  const std::vector<std::vector<uint8_t>> args = {
      bytes_of(pa), bytes_of(pb), bytes_of(pc), bytes_of(pbs), bytes_of(pids), bytes_of(S), bytes_of(N), bytes_of(K),
      bytes_of(c.broadcast ? 0 : K) /*stride_am*/, bytes_of(N * K) /*stride_be*/, bytes_of(K) /*stride_bn*/, bytes_of(stride_cm),
      bytes_of(nb * kb) /*stride_bs_e*/, bytes_of(kb) /*stride_bs_n*/, bytes_of(E) /*num_experts*/, bytes_of(scratch), bytes_of(scratch)};
  LaunchConfig cfg;
  cfg.grid = {static_cast<uint32_t>(S), static_cast<uint32_t>(nb), 1};
  cfg.block = {32 * env_u32("VGPU_FP8B_WARPS", 2), 1, 1};
  cfg.shared_bytes = env_u32("VGPU_FP8B_SHARED", kShared);
  o.stats = exec::launch(kernel(text), cfg, args, mem, prof);
  o.c.resize(c_bytes);
  mem.read(pc, o.c.data(), o.c.size());
  unsetenv("VGPU_TURBO_FP8_BATCHED");
  unsetenv("VGPU_TURBO_FP8_BATCHED_CHECK");
  return o;
}

std::string describe(const Case& c) {
  std::string s = "ids=";
  for (int64_t t : c.ids) s += std::to_string(t) + ",";
  char b[192];
  std::snprintf(b, sizeof b, " E=%d N=%d K=%d extra_cm=%d seed=%llu nan_a=%d nan_w=%d cancel=%d broadcast=%d c_between=%d", c.E, c.N, c.K,
                c.extra_cm, static_cast<unsigned long long>(c.seed), c.nan_a, c.nan_w, c.cancel, c.broadcast, c.c_between);
  return s + b;
}

void require_same(const Outcome& a, const Outcome& b, const std::string& what) {
  if (a.c != b.c) {
    size_t i = 0, bad = 0;
    while (a.c[i] == b.c[i]) ++i;
    for (size_t j = 0; j + 1 < a.c.size(); j += 2) bad += a.c[j] != b.c[j] || a.c[j + 1] != b.c[j + 1];
    char m[384];
    std::snprintf(m, sizeof m, "%s: byte %zu differs (interpreter 0x%02x, default path 0x%02x), %zu of %zu values differ", what.c_str(), i, a.c[i],
                  b.c[i], bad, a.c.size() / 2);
    throw vtest::Failure(m);
  }
}

std::vector<Case> cases() {
  std::vector<Case> v;
  uint64_t seed = 1;
  // (ids, E): one row; decode's 8 rows on 8 experts; rows sharing experts; 20 rows on one expert (two items of 16 and 4); sentinels (id >= E).
  const std::vector<std::pair<std::vector<int64_t>, int32_t>> dists = {
      {{0}, 1},
      {{3, 9, 10, 22, 37, 40, 51, 63}, 64},
      {{2, 0, 2, 1, 0, 2}, 3},
      {std::vector<int64_t>(20, 1), 2},
      {{0, 7, 1, 9, 1}, 2},
  };
  for (const auto& [ids, E] : dists)
    for (int shape = 0; shape < 3; ++shape) {
      Case c;
      c.ids = ids, c.E = E, c.seed = seed++;
      if (shape == 1) c.N = 384, c.K = 128;
      if (shape == 2) c.N = 128, c.K = 512, c.extra_cm = 64;
      v.push_back(c);
      c.cancel = true, c.seed = seed++;
      v.push_back(c);
    }
  // Decode's shapes as the model has them (gate/up N 1024 K 2048, down N 2048 K 512), a broadcast row, C between ExpertIds and Bs.
  for (int shape = 0; shape < 2; ++shape) {
    Case c;
    c.ids = {5, 1, 7, 2, 0, 6, 3, 4};
    c.E = 8, c.broadcast = shape == 0, c.c_between = shape == 1, c.seed = seed++;
    c.N = shape == 0 ? 1024 : 2048, c.K = shape == 0 ? 2048 : 512;
    v.push_back(c);
  }
  return v;
}

}  // namespace

VTEST(print_mode) {
  const char* file = std::getenv("VGPU_FP8B_PRINT");
  if (!file || !*file) return;
  std::ifstream in(file);
  std::stringstream ss;
  ss << in.rdbuf();
  const ptx::Module m = ptx::parse(ss.str());
  for (const auto& e : m.entries) std::printf("PRINT 0x%016llx %s\n", static_cast<unsigned long long>(ptxk_test::canonical_print(e)), e.name.c_str());
}

// The order probe (0046's, on this kernel): row r of 64 (all on expert 0, K 128) has activations 448 at k = 2r and 2r + 1 and 2^-9
// elsewhere, so the quantised row is that row; its 16 columns 16r + m have weights 448 and -448 at 2r, 2r + 1 (products +-448^2, cancelling
// exactly) and, at k = 8m + i, 2^(i - 9) (products 2^(i - 18)), zero elsewhere. A small product summed before the second of the pair is absorbed
// and then cancelled; one summed after both survives exactly. So bit i of column 16r + m's value (in units of 2^-18) says whether k = 8m + i
// comes after both 2r and 2r + 1 in the chain. The probe's bytes from the host path must be the interpreter's too.
VTEST(order_probe) {
  if (kSm120 || !turbo_mode()) return;   // (sm_120: sm120_sums below) (the order of turbo's mma; simple mode sums by the device's tensor-core model, which this does not measure)
  Case c;
  c.ids.assign(64, 0), c.E = 1, c.N = 1024, c.K = 128;
  c.a_fixed.assign(64 * 128, bf16_of(std::ldexp(1.0f, -9)));
  c.b_fixed.assign(1024 * 128, 0);
  for (int r = 0; r < 64; ++r) {
    c.a_fixed[r * 128 + 2 * r] = c.a_fixed[r * 128 + 2 * r + 1] = bf16_of(448.0f);
    for (int m = 0; m < 16; ++m) {
      uint8_t* w = c.b_fixed.data() + size_t(16 * r + m) * 128;
      w[2 * r] = 0x7E, w[2 * r + 1] = 0xFE;   // 448, -448
      for (int i = 0; i < 8; ++i) {
        const int k = 8 * m + i;
        if (k == 2 * r || k == 2 * r + 1) continue;
        static const uint8_t pw[8] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x18, 0x20, 0x28};   // 2^-9 .. 2^-2
        w[k] = pw[i];
      }
    }
  }
  const Outcome o = run(c, "0", nullptr);
  int pos_pair[64];
  bool later[64][128] = {};
  for (int r = 0; r < 64; ++r) {
    int n = 0;
    for (int m = 0; m < 16; ++m) {
      uint16_t h;
      std::memcpy(&h, o.c.data() + (size_t(r) * 1024 + 16 * r + m) * 2, 2);
      const double v = std::ldexp(static_cast<double>(std::bit_cast<float>(uint32_t{h} << 16)), 18);
      const long bits = std::lround(v);
      if (std::fabs(v - static_cast<double>(bits)) > 1e-3 || bits < 0 || bits > 255) std::printf("  row %d column %d: not a sum of the probes (%g)\n", r, 16 * r + m, v);
      for (int i = 0; i < 8; ++i)
        if (bits >> i & 1) later[r][8 * m + i] = true, ++n;
    }
    pos_pair[r] = 126 - n;
  }
  int chain[128];
  std::fill(chain, chain + 128, -1);
  bool ok = true;
  for (int r = 0; r < 64; ++r) {
    if (pos_pair[r] < 0 || pos_pair[r] > 126 || chain[pos_pair[r]] != -1) { ok = false; break; }
    chain[pos_pair[r]] = 2 * r, chain[pos_pair[r] + 1] = 2 * r + 1;   // (which of the two is first does not show: see the order cases)
  }
  for (int r = 0; ok && r < 64; ++r)
    for (int k = 0; k < 128; ++k)
      if (k / 2 != r && later[r][k] != (pos_pair[k / 2] > pos_pair[r])) ok = false;
  std::printf("  order probe: %s\n  chain (k by position):", ok ? "consistent" : "NOT consistent (the pairs are not neighbours, or the probe is wrong)");
  for (int i = 0; i < 128; ++i) std::printf("%s%d", i % 16 ? " " : "\n   ", chain[i]);
  std::printf("\n");
  VCHECK(ok);
  bool same = ok;
  for (int i = 0; ok && i < 128; ++i) same = same && static_cast<uint32_t>(chain[i]) == kChainRef(i);
  std::printf("  the measured chain is %s the host code's (kChain)\n", same ? "" : "NOT");
  VCHECK(same);
  const Outcome h = run(c, nullptr, "0");
  require_same(o, h, "order probe, host path");
  if (turbo_mode()) VCHECK(h.stats.instructions == 0);
}

// The cancel cases, computed here in several orders (the quantised row is the row itself and its scale 1: see make_data). The interpreter's
// bytes must be the kChainRef order's and none of the wrong orders'.
VTEST(order_cases_reject_wrong_orders) {
  if (kSm120 || !turbo_mode()) return;   // (turbo's sum: see order_probe; sm_120: sm120_sums below)
  using Order = std::function<uint32_t(uint32_t)>;
  const std::vector<std::pair<const char*, Order>> orders = {
      {"kChain (the host code's)", [](uint32_t c) { return kChainRef(c); }},
      {"k 0..127 in turn", [](uint32_t c) { return c; }},
      {"each pair swapped", [](uint32_t c) { return kChainRef(c) ^ 1u; }},
      {"the two mma of each 32 swapped", [](uint32_t c) { return kChainRef(c ^ 16u); }},
      {"each mma's 16 reversed", [](uint32_t c) { return kChainRef((c & ~15u) | (15u - (c & 15u))); }},
      // (one mma per 16 contiguous k; thread t's four k 4t .. 4t + 3 in slots 2t, 2t + 1, 8 + 2t, 9 + 2t)
      {"16 contiguous k per mma, kWidth-4 slots (0046's first guess)",
       [](uint32_t c) { const uint32_t s = c % 16; return 16 * (c / 16) + 4 * ((s % 8) / 2) + s % 2 + 2 * (s / 8); }},
  };
  int cases_seen = 0;
  std::vector<int> rejected(orders.size(), 0);
  for (const Case& c : cases()) {
    if (!c.cancel) continue;
    const Outcome o = run(c, "0", nullptr);
    const int32_t S = static_cast<int32_t>(c.ids.size()), N = c.N, K = c.K, kb = K / 128, nb = N / 128, stride_cm = N + c.extra_cm;
    for (size_t oi = 0; oi < orders.size(); ++oi) {
      bool equal = true;
      for (int32_t b = 0; b < S && equal; ++b) {
        if (c.ids[b] >= c.E) continue;
        const int64_t e = c.ids[b];
        const uint16_t* arow = o.d.A.data() + (c.broadcast ? 0 : size_t(b) * K);
        for (int32_t n = 0; n < N && equal; ++n) {
          const uint8_t* w = o.d.B.data() + (size_t(e) * N + n) * K;
          float acc = 0.0f;
          for (int32_t blk = 0; blk < kb; ++blk) {
            float d = 0.0f;
            for (uint32_t ci = 0; ci < 128; ++ci) {
              const uint32_t k = blk * 128 + orders[oi].second(ci);
              d = std::fma(e4m3_of(w[k]), std::bit_cast<float>(uint32_t{arow[k]} << 16), d);
            }
            acc = std::fma(d * 1.0f, o.d.Bs[(size_t(e) * nb + n / 128) * kb + blk], acc);
          }
          uint16_t got;
          std::memcpy(&got, o.c.data() + (size_t(b) * stride_cm + n) * 2, 2);
          equal = got == bf16_of(acc);
        }
      }
      if (oi == 0) {
        if (!equal) throw vtest::Failure("cancel case " + describe(c) + ": the interpreter's bytes are not kChain's order");
      } else {
        rejected[oi] += !equal;
      }
    }
    ++cases_seen;
  }
  for (size_t oi = 1; oi < orders.size(); ++oi) {
    std::printf("  %-62s rejected by %d of %d order cases\n", orders[oi].first, rejected[oi], cases_seen);
    VCHECK_EQ(rejected[oi], cases_seen);
  }
}

// sm_120a's builds (patch 0233): a K block is four mma.sync.m16n8k32 e4m3, each the exact sum of 32 contiguous k and the accumulator, rounded once
// toward zero. The cancel cases computed here by that rule must be the interpreter's bytes, and five other rules must not be.
VTEST(sm120_sums) {
  if (!kSm120 || !turbo_mode()) return;
  struct Rule { const char* name; int chunk; bool nearest, reversed, chain; };
  const Rule rules[] = {{"32 k exact, toward zero (the host code's)", 32, false, false, false}, {"32 k exact, to nearest", 32, true, false, false},
                        {"16 k exact, toward zero", 16, false, false, false}, {"128 k exact", 128, false, false, false},
                        {"the four mma in reverse", 32, false, true, false}, {"sm_90's chain of fused steps (kChain)", 1, true, false, true}};
  constexpr int kRules = 6;
  int rejected[kRules] = {}, seen = 0;
  const auto zero = [](double x) { const float f = static_cast<float>(x); return std::fabs(double{f}) > std::fabs(x) ? std::nextafter(f, 0.0f) : f; };
  for (const Case& c : cases()) {
    if (!c.cancel) continue;
    const Outcome o = run(c, "0", nullptr);
    const int32_t S = static_cast<int32_t>(c.ids.size()), N = c.N, K = c.K, kb = K / 128, nb = N / 128, stride_cm = N + c.extra_cm;
    for (int ri = 0; ri < kRules; ++ri) {
      const Rule& R = rules[ri];
      bool equal = true;
      for (int32_t b = 0; b < S && equal; ++b) {
        if (c.ids[b] >= c.E) continue;
        const uint16_t* arow = o.d.A.data() + (c.broadcast ? 0 : size_t(b) * K);
        for (int32_t n = 0; n < N && equal; ++n) {
          const uint8_t* w = o.d.B.data() + (size_t(c.ids[b]) * N + n) * K;
          float acc = 0.0f;
          for (int32_t blk = 0; blk < kb; ++blk) {
            float d = 0.0f;
            for (int ch = 0; ch < 128 / R.chunk; ++ch) {
              const int first = (R.reversed ? 128 / R.chunk - 1 - ch : ch) * R.chunk;
              double s = d;   // (exact: every term is a multiple of 2^-18 and the sum is below 2^26)
              for (int i = first; i < first + R.chunk; ++i) {
                const int k = blk * 128 + (R.chain ? static_cast<int>(kChainRef(i)) : i);
                s += double{e4m3_of(w[k])} * double{std::bit_cast<float>(uint32_t{arow[k]} << 16)};
              }
              d = R.nearest ? static_cast<float>(s) : zero(s);
            }
            acc = std::fma(d, o.d.Bs[(size_t(c.ids[b]) * nb + n / 128) * kb + blk], acc);
          }
          uint16_t got;
          std::memcpy(&got, o.c.data() + (size_t(b) * stride_cm + n) * 2, 2);
          equal = got == bf16_of(acc);
        }
      }
      if (ri == 0 && !equal) throw vtest::Failure("cancel case " + describe(c) + ": the interpreter's bytes are not the exact sums of 32 k, toward zero");
      rejected[ri] += !equal;
    }
    ++seen;
  }
  for (int ri = 1; ri < kRules; ++ri) {
    std::printf("  %-45s rejected by %d of %d cases\n", rules[ri].name, rejected[ri], seen);
    VCHECK_EQ(rejected[ri], seen);
  }
}

// A profile's own FP8 sum in force (VGPU_TC_EXACT unset: not how vgpu-enterprise runs turbo) is another rule: the simulator's.
VTEST(sm120_other_sum_stays_in_the_interpreter) {
  if (!kSm120 || !turbo_mode()) return;
  const char* was = std::getenv("VGPU_TC_EXACT");
  const std::string keep = was ? was : "";
  Case c;
  c.ids = {1, 0}, c.E = 2, c.seed = 31;
  unsetenv("VGPU_TC_EXACT");
  const Outcome a = run(c, "0", nullptr), b = run(c, nullptr, "0");
  if (was) setenv("VGPU_TC_EXACT", keep.c_str(), 1);
  require_same(a, b, "VGPU_TC_EXACT unset");
  VCHECK(b.stats.instructions > 0);
}

VTEST(same_bytes) {
  int taken = 0, n = 0;
  for (const Case& c : cases()) {
    const Outcome a = run(c, "0", nullptr), b = run(c, nullptr, "0");
    VCHECK(a.stats.instructions > 0);
    require_same(a, b, describe(c));
    taken += b.stats.instructions == 0;
    ++n;
  }
  std::printf("  %d cases, %d taken by the host code\n", n, taken);
  if (turbo_mode()) VCHECK_EQ(taken, n);
  else VCHECK_EQ(taken, 0);
}

VTEST(nan_stays_in_the_interpreter) {
  for (int which = 0; which < 2; ++which) {
    Case c;
    c.ids = {2, 0, 1}, c.E = 3, c.seed = 99 + which, c.nan_a = which == 0, c.nan_w = which == 1;
    const Outcome a = run(c, "0", nullptr), b = run(c, nullptr, "0");
    require_same(a, b, describe(c));
    VCHECK(b.stats.instructions > 0);
  }
}

VTEST(other_build_stays_in_the_interpreter) {
  std::string text = ptx_text();
  const size_t at = text.find("0f43E00000");   // 448, the divisor of the activation scale
  VCHECK(at != std::string::npos);
  text.replace(at, 10, "0f43E80000");
  VCHECK(ptxk_test::canonical_print(kernel(text)) != ptxk_test::canonical_print(kernel()));
  Case c;
  c.ids = {1, 0, 1};
  c.E = 2;
  const Outcome a = run(c, "0", nullptr, text), b = run(c, nullptr, "0", text);
  require_same(a, b, "changed kernel");
  VCHECK(b.stats.instructions > 0);
}

VTEST(diagnostic_stays_in_the_interpreter) {
  Case c;
  c.ids = {0, 1, 1};
  c.E = 2, c.seed = 5;
  setenv("VGPU_COUNTERS", "1", 1);
  const Outcome a = run(c, "0", nullptr), b = run(c, nullptr, "0");
  unsetenv("VGPU_COUNTERS");
  require_same(a, b, "counters on");
  VCHECK(b.stats.instructions > 0);
}

VTEST(check_mode_runs_both) {
  Case c;
  c.ids = {3, 1, 0, 2, 5};
  c.E = 4, c.seed = 11;
  const Outcome a = run(c, "0", nullptr), b = run(c, nullptr, "all");
  require_same(a, b, "check=all");
  VCHECK(b.stats.instructions > 0);   // (a checked launch is the interpreter's)
}

VTEST(zz_mismatch_turns_the_path_off) {
  if (!turbo_mode()) return;
  Case c;
  c.ids = {1, 0};
  c.E = 2, c.seed = 21, c.N = 128, c.K = 128;
  const Outcome a = run(c, "0", nullptr);
  setenv("VGPU_TURBO_FP8_BATCHED_TEST_FLIP", "1", 1);
  const Outcome b = run(c, nullptr, "1");   // checked: the interpreter's bytes stay, the difference is seen
  unsetenv("VGPU_TURBO_FP8_BATCHED_TEST_FLIP");
  require_same(a, b, "flipped and checked");
  VCHECK(b.stats.instructions > 0);
  const Outcome d = run(c, nullptr, "0");   // trusted at once, but the build is off now
  require_same(a, d, "after the mismatch");
  VCHECK(d.stats.instructions > 0);
}

VTEST_MAIN
