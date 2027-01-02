// Round 39 (part h), patch 0248 (docs/cpuollama-r39.md): flash_attn_ext_vec<D, 1, F16, F16> of Ollama v0.40.21, D = 64, 128, 256, run as host
// code under turbo (include/vgpu/exec/ptx_host_kernels_oll40_vec.inc), against the PTX interpreter running the same kernels (llama.cpp's, MIT
// licensed, as Ollama ships them: ggml_vec40.ptx.inc, the entries of the library's sm_86 PTX unchanged; test_turbo_vec40_sm120.cpp: sm_120's).
//
// Every case makes the buffers and the launch ggml_cuda_flash_attn_ext makes (Q floats, K and V halves with the heads side by side, a mask or none,
// sinks or none, KV rows split over 1 to 3 blocks) and runs it twice: VGPU_TURBO_PTX_KERNELS=0 (the interpreter) and the default with the check
// off. The stored bytes, and every byte around them, must be the same. Then the rules: a changed kernel, a diagnostic, an output over an input, alibi
// and a KV cell list stay in the interpreter, a renumbered build is taken, a checked launch agrees, and (last) a host result made wrong is caught.
//
// VGPU_O40_VEC_PTX=<file.ptx>: the same cases on that file's entries (another architecture's).
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <regex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "vgpu/exec/launch.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/ptx/parser.hpp"
#include "vgpu/registry.hpp"
#include "vgpu/exec/oll40_card.hpp"
#include "vtest.hpp"
#include "ggml_ptx_arch.hpp"

using namespace vgpu;
using vgpu::exec::LaunchConfig;

namespace {

const char* kVecPtx =
#include VGPU_GGML_PTX(ggml_vec40)
    ;

// Under turbo, and not at the scalar level: that is the interpreter's.
bool taken_here() {
  const char *mode = std::getenv("VGPU_ENTERPRISE_MODE"), *opt = std::getenv("VGPU_TURBO_CPU"), *isa = std::getenv("VGPU_TURBO_OLL40_ISA");
  return mode && std::strcmp(mode, "turbo") == 0 && !(opt && std::strcmp(opt, "0") == 0) && !(isa && std::strcmp(isa, "scalar") == 0);
}
const ptx::EntryFn& entry(const std::string& text, int D) {
  static std::mutex mu;
  static std::unordered_map<std::string, std::unique_ptr<ptx::Module>> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto& m = cache[text];
  if (!m) m = std::make_unique<ptx::Module>(ptx::parse(text));
  const std::string part = "18flash_attn_ext_vecILi" + std::to_string(D) + "ELi1EL9ggml_type1ELS0_1ELb0ELb0ELb0EE";
  for (const auto& e : m->entries)
    if (e.name.find(part) != std::string::npos) return e;
  throw vtest::Failure("no entry " + part);
}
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
  int D = 128;
  uint32_t ne01 = 1, heads = 4, kvheads = 2, samples = 1, kv = 128, gy = 1, mask_heads = 1;
  bool mask = true, sinks = false, kvmax = false, odd = false, tiny = false, out_over_v = false, cells = false, alibi = false;
  uint64_t seed = 1;
};
std::string describe(const Case& c) {
  char b[256];
  std::snprintf(b, sizeof b, "vec<%d> rows=%u heads=%u/%u samples=%u kv=%u gy=%u mask=%d/%u sinks=%d kvmax=%d odd=%d tiny=%d seed=%llu", c.D, c.ne01, c.heads, c.kvheads, c.samples,
                c.kv, c.gy, c.mask, c.mask_heads, c.sinks, c.kvmax, c.odd, c.tiny, static_cast<unsigned long long>(c.seed));
  return b;
}
struct Outcome {
  std::vector<uint8_t> out;
  exec::LaunchStats stats;
};
Outcome run(const Case& c, const char* host_kernels, const char* check = "0", const std::string& text = kVecPtx) {
  if (host_kernels) setenv("VGPU_TURBO_PTX_KERNELS", host_kernels, 1);
  else unsetenv("VGPU_TURBO_PTX_KERNELS");
  if (check) setenv("VGPU_TURBO_OLL40_CHECK", check, 1);
  else unsetenv("VGPU_TURBO_OLL40_CHECK");
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 29};
  MemoryManager mem{1ull << 28};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  const auto put = [&](const void* p, uint64_t n) { const uint64_t a = mem.alloc(n + 256); mem.write(a, p, n); return a; };
  const auto i32 = [](uint64_t v) { return bytes_of(static_cast<int32_t>(v)); };
  const auto i64 = [](uint64_t v) { return bytes_of(v); };
  const auto u = [&] { return static_cast<float>(static_cast<int64_t>(r.next() % 2000001) - 1000000) * 1e-6f; };
  const auto half = [&](float scale) {
    const uint32_t f = std::bit_cast<uint32_t>(u() * scale), e = (f >> 23) & 255;
    return static_cast<uint16_t>(((f >> 16) & 0x8000) | (e < 113 ? 0 : ((e - 112) << 10) | ((f >> 13) & 1023)));
  };
  // odd: any bit pattern now and then (NaN, infinities, signed zeros, subnormals); tiny: Q near the smallest normal number, so that sums flush
  const uint64_t D = static_cast<uint64_t>(c.D), pad = (uint64_t{c.kv} + 127) / 128 * 128, nq = D * c.heads * c.ne01 * c.samples, nk = D * c.kvheads * pad * c.samples;
  std::vector<float> q(nq);
  for (float& v : q) v = c.odd && r.next() % 997 == 0 ? std::bit_cast<float>((r.next() << 16) ^ r.next()) : c.tiny ? u() * 0x1p-122f : u() * 2.0f;
  std::vector<uint16_t> k(nk), v(nk), m(pad * c.ne01 * c.mask_heads * c.samples);
  for (uint16_t& x : k) x = c.odd && r.next() % 49999 == 0 ? static_cast<uint16_t>(r.next()) : half(2.0f);
  for (uint16_t& x : v) x = c.odd && r.next() % 997 == 0 ? static_cast<uint16_t>(r.next()) : half(1.0f);
  for (uint64_t i = 0; i < m.size(); ++i) m[i] = r.next() % 4 == 0 || i % pad >= c.kv ? 0xFC00 : c.odd && r.next() % 50 == 0 ? static_cast<uint16_t>(r.next()) : 0;
  std::vector<int32_t> kvm(uint64_t{c.ne01} * c.samples), cells(pad * c.samples);
  for (int32_t& x : kvm) x = static_cast<int32_t>(r.next() % (pad / 128 + 1) * 128);
  for (uint64_t i = 0; i < cells.size(); ++i) cells[i] = static_cast<int32_t>(i % pad % c.kv);
  std::vector<uint32_t> sk(c.heads);
  for (uint32_t& x : sk) x = c.odd && r.next() % 3 == 0 ? 0x7FC00000u : std::bit_cast<uint32_t>(u() * 8.0f);
  const uint64_t pq = put(q.data(), 4 * nq), pk = put(k.data(), 2 * nk), pv = put(v.data(), 2 * nk), pm = put(m.data(), 2 * m.size()), none = 0;
  const uint64_t ps = put(sk.data(), 4 * sk.size()), pc = put(cells.data(), 4 * cells.size()), pkm = put(kvm.data(), 4 * kvm.size());
  const uint64_t cols = uint64_t{c.ne01} * c.heads * c.samples * c.gy, nout = cols * D * 4 + 64, nmeta = cols * 8 + 64;
  const std::vector<uint8_t> fill(nout + nmeta, 0xA5);
  const uint64_t pd = c.out_over_v ? pv : put(fill.data(), nout), pf = put(fill.data(), nmeta);
  const std::array<uint32_t, 3> ne01 = {1, 0, c.ne01};   // (only its last word is read)
  const std::vector<std::vector<uint8_t>> args = {
      i64(pq), i64(pk), i64(pv), i64(c.mask ? pm : none), i64(c.sinks ? ps : none), i64(c.kvmax ? pkm : none), i64(c.cells ? pc : none), i64(pd), i64(pf),
      bytes_of(1.0f / std::sqrt(static_cast<float>(c.D))), bytes_of(c.alibi ? 8.0f : 0.0f), bytes_of(0.5f), bytes_of(0.25f), i32(2), bytes_of(0.0f), i32(0), bytes_of(ne01),
      i32(c.heads), i32(c.samples), i32(D / 2 * c.heads), i32(D / 2), i32(D / 2 * c.heads * c.ne01), i32(D), i32(c.kv), i32(c.kvheads), i32(c.samples), i32(2 * D * c.kvheads), i32(2 * D),
      i64(2 * D * c.kvheads * pad), i32(2 * D * c.kvheads), i32(2 * D), i64(2 * D * c.kvheads * pad), i32(pad), i32(c.mask_heads), i32(c.samples), i32(pad),
      i64(pad * c.ne01), i64(pad * c.ne01 * c.mask_heads), std::vector<uint8_t>(40, 0)};
  LaunchConfig cfg;
  cfg.grid = {c.ne01, c.gy, c.heads * c.samples}, cfg.block = {32, 4, 1};
  Outcome o;
  o.stats = exec::launch(entry(text, c.D), cfg, args, mem, prof);
  o.out.resize(nout + nmeta);
  mem.read(pd, o.out.data(), nout), mem.read(pf, o.out.data() + nout, nmeta);
  return o;
}
void require_same(const Outcome& a, const Outcome& b, const std::string& what) {
  if (a.out == b.out) return;
  size_t i = 0;
  while (a.out[i] == b.out[i]) ++i;
  i &= ~size_t{3};
  uint32_t x, y;
  std::memcpy(&x, &a.out[i], 4), std::memcpy(&y, &b.out[i], 4);
  char v[96];
  std::snprintf(v, sizeof v, " at element %zu: interpreter 0x%08x, host 0x%08x", i / 4, x, y);
  throw vtest::Failure("the stored bytes differ" + std::string(v) + " (" + what + ")");
}

std::vector<Case> cases(int D) {
  std::vector<Case> v;
  uint64_t seed = static_cast<uint64_t>(D) * 100;
  const auto add = [&](auto&& f) {
    Case c;
    c.D = D, c.seed = ++seed;
    f(c);
    v.push_back(c);
  };
  add([](Case&) {});
  add([](Case& c) { c.heads = 6, c.kvheads = 3, c.kv = 384, c.gy = 3; });                                // a tile a block, (max, sum) stored
  add([](Case& c) { c.kv = 640, c.gy = 2, c.heads = 2, c.odd = true, c.sinks = true; });                 // blocks of three and two tiles
  add([](Case& c) { c.mask = false, c.kv = 256, c.odd = true; });
  add([](Case& c) { c.ne01 = 3, c.heads = 4, c.kvheads = 4, c.samples = 2, c.mask_heads = 2, c.kv = 200; });
  add([](Case& c) { c.kvmax = true, c.ne01 = 4, c.kv = 384, c.gy = 2, c.samples = 2, c.heads = 2, c.kvheads = 1; });   // columns that see no tile
  add([](Case& c) { c.tiny = true, c.mask = false, c.kv = 256; });
  add([](Case& c) { c.tiny = c.odd = c.sinks = true, c.kv = 256, c.gy = 1; });
  for (uint32_t i = 0; i < 4; ++i) add([&](Case& c) { c.odd = true, c.heads = 2, c.kv = 128 + 128 * i, c.sinks = i & 1, c.gy = 1 + i / 2; });
  return v;
}

std::string renumbered(const std::string& text) {   // another allocation of the same code
  std::string s = std::regex_replace(text, std::regex(R"(%(r|f|rd|rs|p)(\d+))"), "%$1$022");
  s = std::regex_replace(s, std::regex(R"(%(r|f|rd|rs|p)<(\d+)>)"), "%$1<$023>");   // (as many as the numbers need: the parser makes every register declared)
  return std::regex_replace(s, std::regex(R"(\$L__BB(\d+)_)"), "$$L__BB7$1_");
}

}  // namespace

VTEST(vec_same_bytes) {
  std::string text = kVecPtx;
  if (const char* file = std::getenv("VGPU_O40_VEC_PTX"); file && *file) {
    std::ifstream in(file);
    std::stringstream ss;
    ss << in.rdbuf();
    text = ss.str();
  }
  int n = 0;
  for (int D : {64, 128, 256})
    for (const Case& c : cases(D)) {
      const Outcome a = run(c, "0", "0", text), b = run(c, nullptr, "0", text);
      VCHECK(a.stats.instructions > 0);
      require_same(a, b, describe(c));
      if ((b.stats.instructions == 0) != taken_here()) throw vtest::Failure("taken or not: " + describe(c));
      ++n;
    }
  std::printf("vec: %d cases\n", n);
}

VTEST(vec_rules) {
  const std::string text = kVecPtx, other = renumbered(text);
  for (int D : {64, 128, 256}) {
    Case c;
    c.D = D, c.kv = 256, c.seed = 7000 + static_cast<uint64_t>(D);
    const Outcome a = run(c, "0"), b = run(c, nullptr, "0", other);
    require_same(a, b, "renumbered " + describe(c));
    VCHECK_EQ(b.stats.instructions == 0, taken_here());
    std::string ch = text;
    const size_t at = ch.find("0f40051340", ch.find("vecILi" + std::to_string(D) + "E"));
    VCHECK(at != std::string::npos);
    ch.replace(at, 10, "0f40051341");   // another offset of the maximum
    VCHECK(run(c, nullptr, "0", ch).stats.instructions > 0);
    setenv("VGPU_COUNTERS", "1", 1);
    VCHECK(run(c, nullptr).stats.instructions > 0);
    unsetenv("VGPU_COUNTERS");
    setenv("VGPU_TURBO_OLL40", "0", 1);
    VCHECK(run(c, nullptr).stats.instructions > 0);
    unsetenv("VGPU_TURBO_OLL40");
    setenv("VGPU_THREADS", "1", 1);
    require_same(a, run(c, nullptr), "one thread");
    Case o = c;
    o.out_over_v = true;
    VCHECK(run(o, nullptr).stats.instructions > 0);
    o.out_over_v = false, o.cells = true;
    VCHECK(run(o, nullptr).stats.instructions > 0);
    o.cells = false, o.alibi = true;
    VCHECK(run(o, nullptr).stats.instructions > 0);
    unsetenv("VGPU_THREADS");
    require_same(a, run(c, "check"), "check " + describe(c));
  }
}

VTEST(vec_first_launch_checked) {
  Case c;
  c.heads = 3, c.kvheads = 1, c.kv = 512, c.seed = 99;   // a key no other test makes
  const Outcome plain = run(c, "0"), first = run(c, nullptr, nullptr), second = run(c, nullptr, nullptr);
  require_same(plain, first, "checked");
  require_same(plain, second, "trusted");
  VCHECK(first.stats.instructions > 0);
  VCHECK_EQ(second.stats.instructions == 0, taken_here());
}

// With a card in use these kernels are the interpreter's, as before patch 0248 (vgpu/exec/oll40_card.hpp); VGPU_TURBO_OLL40_CARD says otherwise.
VTEST(vec_with_a_card) {
  for (int D : {64, 128, 256}) {
    Case c;
    c.D = D, c.kv = 256, c.seed = 7100 + static_cast<uint64_t>(D);
    const Outcome a = run(c, "0");
    {
      const exec::HostCardScope card(true);
      const Outcome b = run(c, nullptr);
      require_same(a, b, "a card in use " + describe(c));
      VCHECK(b.stats.instructions > 0);
      setenv("VGPU_TURBO_OLL40_CARD", "1", 1);
      VCHECK_EQ(run(c, nullptr).stats.instructions == 0, taken_here());
    }
    setenv("VGPU_TURBO_OLL40_CARD", "0", 1);
    VCHECK(run(c, nullptr).stats.instructions > 0);
    unsetenv("VGPU_TURBO_OLL40_CARD");
    VCHECK_EQ(run(c, nullptr).stats.instructions == 0, taken_here());
  }
}

// Last: a mismatch turns the path off for the kernel's build, for the rest of the process.
VTEST(zz_mismatch_turns_the_path_off) {
  if (!taken_here()) return;
  Case c;
  c.seed = 5;
  const Outcome a = run(c, "0");
  setenv("VGPU_TURBO_OLL40_TEST_FLIP", "1", 1);
  const Outcome b = run(c, nullptr, "all");   // checked: the interpreter's bytes stay, the difference is seen
  unsetenv("VGPU_TURBO_OLL40_TEST_FLIP");
  require_same(a, b, "flipped and checked");
  VCHECK(b.stats.instructions > 0);
  const Outcome d = run(c, nullptr);
  require_same(a, d, "after the mismatch");
  VCHECK(d.stats.instructions > 0);
}

VTEST_MAIN
