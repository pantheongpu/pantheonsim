// Round 21 (fp8), patch 0046: the Triton kernel w8a8_block_dynamic_fp8_matmul_grouped_kernel run as host code under turbo
// (include/vgpu/exec/ptx_host_kernels_fp8.inc) against the PTX interpreter running the same kernel.
//
// The kernel is the finegrained-fp8 Hub kernel's grouped expert matmul (snapshot d46ff509, Apache-2.0) as Triton 3.8.0 compiles it for
// sm_90 with num_warps 2 and num_stages 2 (fp8_grouped.ptx.inc: the PTX from the Triton cache of a Qwen4-35B-A3B-FP8 run, unchanged).
// Every case builds what the launcher builds (activations sorted by expert, Offsets and TileOffsets as cumulative sums, the grid
// cdiv(S, 16) + E by N / 128) and runs the launch twice in one process: with VGPU_TURBO_FP8_GROUPED=0 (the interpreter) and with the
// path on and trusted at once (VGPU_TURBO_FP8_GROUPED_CHECK=0). The bytes of C must be the same. Under `--mode turbo` the second run is
// the host code (the test also requires that it was taken: no instructions counted); in simple mode it is the interpreter again, so the
// test is registered both ways, and with VGPU_TURBO_FP8_GROUPED_SCALAR=1 for the scalar path. The cases cover experts with no rows, one
// row, more rows than a tile, K of one and several blocks, several column tiles, rows of C wider than N, activations with zeros, signed
// zeros, subnormal and large values (the satfinite clamp), weights over the whole E4M3 range, scales of several magnitudes; decode's
// shape (one token's row broadcast to 8 experts, stride_am 0; C allocated between Offsets and TileOffsets); and, for each shape, an order case whose exact dot is zero (the second
// half of every block cancels the first), so that the result is the residue of the f32 roundings and any other summation order shows
// (random data alone hides it: E4M3 products have 8 significant bits and most blocks sum exactly in f32). It also
// holds the rules: a NaN activation or weight, a kernel with one instruction changed and a diagnostic all stay in the interpreter;
// CHECK=all gives the interpreter's bytes and checks them; and (last, since it turns the path off for the process) a host result made
// wrong on purpose (VGPU_TURBO_FP8_GROUPED_TEST_FLIP) is caught by the check, which turns the path off.
//
// VGPU_FP8G_PRINT=<file.ptx>: print the canonical print of every entry of the file (how ptx_host_kernels_fp8_prints.inc was made).
// VGPU_FP8G_ORDER=1: the order probe (below), which measured the chain the host code uses.
// VGPU_FP8G_PTX=<file.ptx> VGPU_FP8G_WARPS=<n> VGPU_FP8G_SHARED=<bytes>: run everything on another of the twelve builds.
// VGPU_FP8G_BENCH=<reps> (round 23, docs/qwen4-ops.md): time the host code on decode's two shapes (median of reps launches, the caches
// flushed between them with VGPU_FP8G_BENCH_COLD=1); not a check, and nothing runs without it.
#include <algorithm>
#include <chrono>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
#ifdef VGPU_FP8_SM120   // (test_turbo_fp8_grouped_sm120.cpp, patch 0233: the sm_120a build with num_warps 2 and num_stages 2)
#include "fp8_grouped.sm120.ptx.inc"
#else
#include "fp8_grouped.ptx.inc"
#endif
    ;
#ifdef VGPU_FP8_SM120
constexpr uint32_t kShared = 22528;
constexpr const char* kGpu = "nvidia/rtx-pro-6000-server";
#else
constexpr uint32_t kShared = 24576;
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
// The build under test: fp8_grouped.ptx.inc (num_warps 2, num_stages 2), or another of the twelve with VGPU_FP8G_PTX=<file.ptx>,
// VGPU_FP8G_WARPS=<n> and VGPU_FP8G_SHARED=<bytes> (its Triton metadata's "shared").
const std::string& ptx_text() {
  static const std::string t = [] {
    const char* f = std::getenv("VGPU_FP8G_PTX");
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

struct Case {
  std::vector<int32_t> tokens;   // rows per expert
  int32_t N = 256, K = 256;
  int32_t extra_cm = 0;          // C's row stride is N + extra_cm
  uint64_t seed = 1;
  bool nan_a = false, nan_w = false;
  bool cancel = false;           // the order test: see run()
  bool c_between = false;        // C allocated between Offsets and TileOffsets (as PyTorch's allocator may place them)
  bool broadcast = false;        // stride_am 0: every row reads row 0 (decode: one token's activation for all its experts)
  bool same_rows = false;        // every row a copy of row 0 at its own address (round 23: rows quantised once by their values)
  std::vector<uint16_t> a_fixed;  // when not empty: the activations (and the weights b_fixed, block scales 1)
  std::vector<uint8_t> b_fixed;
};

struct Outcome {
  std::vector<uint8_t> c;
  exec::LaunchStats stats;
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

uint32_t bench_reps = 0;
bool bench_cold = false;
std::vector<double> bench_times;

Outcome run(const Case& c, const char* on, const char* check, const std::string& text = ptx_text()) {
  if (on) setenv("VGPU_TURBO_FP8_GROUPED", on, 1);
  else unsetenv("VGPU_TURBO_FP8_GROUPED");
  if (check) setenv("VGPU_TURBO_FP8_GROUPED_CHECK", check, 1);
  else unsetenv("VGPU_TURBO_FP8_GROUPED_CHECK");
  const int32_t E = static_cast<int32_t>(c.tokens.size()), N = c.N, K = c.K;
  int32_t S = 0;
  for (int32_t t : c.tokens) S += t;
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 7};
  // Activations: mostly normal values of several magnitudes, some zeros of either sign, a few subnormal or very large.
  std::vector<uint16_t> A(size_t(std::max(S, 1)) * K);
  for (auto& v : A) {
    const uint32_t k = r.next() % 64;
    float f = (static_cast<float>(r.next() % 20001) - 10000.0f) / 1000.0f * std::ldexp(1.0f, static_cast<int>(r.next() % 9) - 4);
    if (k == 0) f = 0.0f;
    if (k == 1) f = -0.0f;
    if (k == 2) f = std::ldexp(static_cast<float>(r.next() % 100 + 1), -133);   // a subnormal bf16
    if (k == 3) f = std::ldexp(1.5f, 100) * (r.next() & 1 ? -1.0f : 1.0f);
    v = bf16_of(f);
  }
  if (c.nan_a && S) A[size_t(r.next() % S) * K + r.next() % K] = 0x7FC1;
  // Weights: every E4M3 byte but the two NaN codes; block scales 2^-12 .. 2^-4 times a mantissa.
  std::vector<uint8_t> B(size_t(E) * N * K);
  for (auto& v : B) {
    uint8_t b = static_cast<uint8_t>(r.next());
    if ((b & 0x7F) == 0x7F) b ^= 1;
    v = b;
  }
  if (c.nan_w) B[size_t(r.next() % E) * N * K + r.next() % (size_t(N) * K)] = 0x7F;
  // The order test: every activation an E4M3 value and 448 first in each block of 128 (so the scale is 448 / 448 and the quantised row is
  // the row itself), and the second 64 of each block the first 64 again with the weights negated. The exact dot of a block is then zero
  // and what the kernel gives is the residue of its f32 roundings, which depends on the order of every product.
  if (c.cancel) {
    for (int32_t row = 0; row < S; ++row)
      for (int32_t k = 0; k < K; ++k) {
        uint8_t b = static_cast<uint8_t>(r.next());
        if ((b & 0x7F) == 0x7F) b ^= 1;
        A[size_t(row) * K + k] = bf16_of(k % 128 == 0 ? 448.0f : e4m3_of(b));
      }
    for (int32_t row = 0; row < S; ++row)
      for (int32_t k = 0; k < K; ++k)
        if (k % 128 >= 64) A[size_t(row) * K + k] = A[size_t(row) * K + k - 64];
    for (size_t n = 0; n < size_t(E) * N; ++n)
      for (int32_t k = 0; k < K; ++k)
        if (k % 128 >= 64) B[n * K + k] = B[n * K + k - 64] ^ 0x80;
  }
  if (c.same_rows)
    for (int32_t row = 1; row < S; ++row) std::copy(A.begin(), A.begin() + K, A.begin() + size_t(row) * K);
  const int32_t nb = N / 128, kb = K / 128;
  std::vector<float> Bs(size_t(E) * nb * kb);
  for (auto& v : Bs) v = std::ldexp(1.0f + static_cast<float>(r.next() % 1000) / 1000.0f, -4 - static_cast<int>(r.next() % 9));
  if (!c.a_fixed.empty()) A = c.a_fixed, B = c.b_fixed, std::fill(Bs.begin(), Bs.end(), 1.0f);
  std::vector<int32_t> offs(E), toff(E);
  int32_t acc = 0, tacc = 0;
  for (int32_t e = 0; e < E; ++e) acc += c.tokens[e], tacc += (c.tokens[e] + 15) / 16, offs[e] = acc, toff[e] = tacc;
  const int32_t stride_cm = N + c.extra_cm;

  MemoryManager mem{1ull << 28};
  DeviceProfile prof = load_gpu(kGpu);
  auto put = [&](const void* p, uint64_t len) {
    const uint64_t a = mem.alloc(len + 256);
    mem.write(a, p, len);
    return a;
  };
  const uint64_t pa = put(A.data(), A.size() * 2), pb = put(B.data(), B.size()), pbs = put(Bs.data(), Bs.size() * 4);
  const uint64_t c_bytes = uint64_t(std::max(S, 1)) * stride_cm * 2;
  const uint64_t poffs = put(offs.data(), offs.size() * 4);
  const uint64_t pc_early = c.c_between ? mem.alloc(c_bytes + 256) : 0;
  const uint64_t ptoff = put(toff.data(), toff.size() * 4);
  const uint64_t pc = c.c_between ? pc_early : mem.alloc(c_bytes + 256);
  std::vector<uint8_t> fill(c_bytes, 0xA5);
  mem.write(pc, fill.data(), fill.size());
  const uint64_t scratch = mem.alloc(256);
  const std::vector<std::vector<uint8_t>> args = {
      bytes_of(pa), bytes_of(pb), bytes_of(pc), bytes_of(pbs), bytes_of(poffs), bytes_of(ptoff), bytes_of(S), bytes_of(N), bytes_of(K),
      bytes_of(c.broadcast ? 0 : K) /*stride_am*/, bytes_of(N * K) /*stride_be*/, bytes_of(K) /*stride_bn*/, bytes_of(stride_cm), bytes_of(nb * kb) /*stride_bs_e*/,
      bytes_of(kb) /*stride_bs_n*/, bytes_of(E), bytes_of(scratch), bytes_of(scratch)};
  LaunchConfig cfg;
  cfg.grid = {static_cast<uint32_t>((S + 15) / 16 + E), static_cast<uint32_t>(nb), 1};
  cfg.block = {32 * env_u32("VGPU_FP8G_WARPS", 2), 1, 1};
  cfg.shared_bytes = env_u32("VGPU_FP8G_SHARED", kShared);
  Outcome o;
  o.stats = exec::launch(kernel(text), cfg, args, mem, prof);
  for (uint32_t rep = 0; rep < bench_reps; ++rep) {   // (VGPU_FP8G_BENCH only)
    if (bench_cold) {
      static std::vector<uint8_t> flush(size_t{512} << 20);
      for (size_t i = 0; i < flush.size(); i += 64) flush[i] += 1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    exec::launch(kernel(text), cfg, args, mem, prof);
    bench_times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
  }
  o.c.resize(c_bytes);
  mem.read(pc, o.c.data(), o.c.size());
  unsetenv("VGPU_TURBO_FP8_GROUPED");
  unsetenv("VGPU_TURBO_FP8_GROUPED_CHECK");
  return o;
}

std::string describe(const Case& c) {
  std::string s = "tokens=";
  for (int32_t t : c.tokens) s += std::to_string(t) + ",";
  char b[224];
  std::snprintf(b, sizeof b, " N=%d K=%d extra_cm=%d seed=%llu nan_a=%d nan_w=%d cancel=%d broadcast=%d c_between=%d same_rows=%d", c.N,
                c.K, c.extra_cm, static_cast<unsigned long long>(c.seed), c.nan_a, c.nan_w, c.cancel, c.broadcast, c.c_between, c.same_rows);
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
  const std::vector<std::vector<int32_t>> dists = {{1}, {0, 1, 0, 1}, {3, 0, 17, 1, 0, 2}, {16, 16}, {33, 1, 0, 0, 5}, {0, 0, 0, 2}};
  for (const auto& d : dists)
    for (int shape = 0; shape < 3; ++shape) {
      Case c;
      c.tokens = d, c.seed = seed++;
      if (shape == 1) c.N = 384, c.K = 128;
      if (shape == 2) c.N = 128, c.K = 512, c.extra_cm = 64;
      v.push_back(c);
      c.cancel = true, c.seed = seed++;
      v.push_back(c);
    }
  // Decode's shape: one token, 8 of 64 experts, its activation row broadcast (stride_am 0), the gate/up and down products.
  for (int shape = 0; shape < 2; ++shape) {
    Case c;
    c.tokens.assign(64, 0);
    for (int e : {3, 9, 10, 22, 37, 40, 51, 63}) c.tokens[e] = 1;
    c.broadcast = true, c.seed = seed++, c.c_between = shape == 1;
    if (shape == 1) c.N = 128, c.K = 512;
    v.push_back(c);
  }
  // Round 23: decode's rows as copies at their own addresses (one quantisation for all), a long K with the order test, and copies that fill
  // more than one tile of an expert.
  for (int shape = 0; shape < 3; ++shape) {
    Case c;
    c.tokens.assign(16, 0);
    for (int e : {0, 2, 5, 6, 9, 11, 12, 15}) c.tokens[e] = 1;
    if (shape == 2) c.tokens = {20, 0, 3};
    c.same_rows = true, c.cancel = shape == 1, c.seed = seed++;
    c.N = 256, c.K = shape == 1 ? 2048 : 1024;
    v.push_back(c);
  }
  return v;
}

}  // namespace

VTEST(print_mode) {
  const char* file = std::getenv("VGPU_FP8G_PRINT");
  if (!file || !*file) return;
  std::ifstream in(file);
  std::stringstream ss;
  ss << in.rdbuf();
  const ptx::Module m = ptx::parse(ss.str());
  for (const auto& e : m.entries) std::printf("PRINT 0x%016llx %s\n", static_cast<unsigned long long>(ptxk_test::canonical_print(e)), e.name.c_str());
}

// VGPU_FP8G_ORDER=1: measure, in the interpreter, the order in which the kernel sums the 128 products of a K block (what kChain in
// ptx_host_kernels_fp8.inc must be). Row r (64 rows, one expert, K 128) has activations 448 at k = 2r and 2r + 1 and 2^-9 elsewhere, so the
// quantised row is that row; its 16 columns 16r + m have weights 448 and -448 at 2r, 2r + 1 (products +-448^2, cancelling exactly) and, at
// k = 8m + i, 2^(i - 9) (products 2^(i - 18)), zero elsewhere. A small product summed before the second of the pair is absorbed (it is under
// half an ulp of 448^2) and then cancelled; one summed after both survives exactly. So bit i of column 16r + m's value (in units of 2^-18) says
// whether k = 8m + i comes after both 2r and 2r + 1 in the chain.
VTEST(order_probe) {
  const char* on = std::getenv("VGPU_FP8G_ORDER");
  if (!on || *on != '1') return;
  Case c;
  c.tokens = {64}, c.N = 1024, c.K = 128;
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
  // later[r]: the k after both of row r's pair.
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
    pos_pair[r] = 126 - n;   // the chain position of the pair's first element, if the two are neighbours in the chain
  }
  int chain[128];
  std::fill(chain, chain + 128, -1);
  bool ok = true;
  for (int r = 0; r < 64; ++r) {
    if (pos_pair[r] < 0 || pos_pair[r] > 126 || chain[pos_pair[r]] != -1) { ok = false; break; }
    chain[pos_pair[r]] = 2 * r, chain[pos_pair[r] + 1] = 2 * r + 1;   // (which of the two is first does not show: the two are k, k + 1)
  }
  // Consistency: row r's later set is exactly what the chain puts after its pair.
  for (int r = 0; ok && r < 64; ++r)
    for (int k = 0; k < 128; ++k)
      if (k / 2 != r && later[r][k] != (pos_pair[k / 2] > pos_pair[r])) ok = false;
  std::printf("  order probe: %s\n  chain (k by position):", ok ? "consistent" : "NOT consistent (the pairs are not neighbours, or the probe is wrong)");
  for (int i = 0; i < 128; ++i) std::printf("%s%d", i % 16 ? " " : "\n   ", chain[i]);
  std::printf("\n");
  VCHECK(ok);
}

VTEST(bench_mode) {
  const uint32_t reps = env_u32("VGPU_FP8G_BENCH", 0);
  if (!reps) return;
  bench_cold = env_u32("VGPU_FP8G_BENCH_COLD", 0) != 0;
  // Qwen4-35B-A3B-FP8's decode: one token's row to 8 experts (here 8 of 32), gate/up (N 1024, K 2048) and down (N 2048, K 512).
  for (int shape = 0; shape < 2; ++shape) {
    Case c;
    c.tokens.assign(32, 0);
    for (int e : {1, 4, 9, 13, 17, 22, 26, 31}) c.tokens[e] = 1;
    c.broadcast = true, c.seed = 77;
    c.N = shape ? 2048 : 1024, c.K = shape ? 512 : 2048;
    bench_reps = reps, bench_times.clear();
    run(c, nullptr, "0");
    bench_reps = 0;
    std::sort(bench_times.begin(), bench_times.end());
    std::printf("BENCH N=%d K=%d %s median %.1f us p10 %.1f us p90 %.1f us\n", c.N, c.K, bench_cold ? "cold" : "warm", bench_times[bench_times.size() / 2],
                bench_times[bench_times.size() / 10], bench_times[bench_times.size() * 9 / 10]);
  }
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
    c.tokens = {2, 0, 5}, c.seed = 99 + which, c.nan_a = which == 0, c.nan_w = which == 1;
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
  c.tokens = {1, 3};
  const Outcome a = run(c, "0", nullptr, text), b = run(c, nullptr, "0", text);
  require_same(a, b, "changed kernel");
  VCHECK(b.stats.instructions > 0);
}

VTEST(diagnostic_stays_in_the_interpreter) {
  Case c;
  c.tokens = {4, 1};
  c.seed = 5;
  setenv("VGPU_COUNTERS", "1", 1);
  const Outcome a = run(c, "0", nullptr), b = run(c, nullptr, "0");
  unsetenv("VGPU_COUNTERS");
  require_same(a, b, "counters on");
  VCHECK(b.stats.instructions > 0);
}

VTEST(check_mode_runs_both) {
  Case c;
  c.tokens = {2, 7, 0, 1};
  c.seed = 11;
  const Outcome a = run(c, "0", nullptr), b = run(c, nullptr, "all");
  require_same(a, b, "check=all");
  VCHECK(b.stats.instructions > 0);   // (a checked launch is the interpreter's)
}

// Last: a mismatch turns the path off for the kernel's build, for the rest of the process.
VTEST(zz_mismatch_turns_the_path_off) {
  if (!turbo_mode()) return;
  Case c;
  c.tokens = {3, 3};
  c.seed = 21;
  c.N = 128, c.K = 128;
  const Outcome a = run(c, "0", nullptr);
  setenv("VGPU_TURBO_FP8_GROUPED_TEST_FLIP", "1", 1);
  const Outcome b = run(c, nullptr, "1");   // checked: the interpreter's bytes stay, the difference is seen
  unsetenv("VGPU_TURBO_FP8_GROUPED_TEST_FLIP");
  require_same(a, b, "flipped and checked");
  VCHECK(b.stats.instructions > 0);
  const Outcome d = run(c, nullptr, "0");   // trusted at once, but the build is off now
  require_same(a, d, "after the mismatch");
  VCHECK(d.stats.instructions > 0);
}

VTEST_MAIN
