// Round 39 (part h), patch 0248 (docs/cpuollama-r39.md): the kernels of Ollama v0.40.21 that join partial results (flash_attn_combine_results,
// flash_attn_stream_k_fixup_uniform, mul_mat_q_stream_k_fixup) and its rope_norm, run as host code under turbo
// (include/vgpu/exec/ptx_host_kernels_oll40_join.inc), against the PTX interpreter running the same kernels (llama.cpp's, MIT licensed, as Ollama
// ships them: ggml_join40.ptx.inc, entries of the library's sm_86 PTX unchanged; test_turbo_join40_sm120.cpp: sm_120's).
//
// Every case makes the buffers and the launch ggml-cuda makes and runs it twice: VGPU_TURBO_PTX_KERNELS=0 (the interpreter) and the default with
// the check off. The stored bytes, and every byte around them, must be the same. Then the rules, and (last) a host result made wrong is caught.
//
// VGPU_O40_JOIN_PTX=<file.ptx>: the same cases on every such entry of that file (another architecture's, and every tile width).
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

const char* kJoinPtx =
#include VGPU_GGML_PTX(ggml_join40)
    ;

bool taken_here() {
  const char *mode = std::getenv("VGPU_ENTERPRISE_MODE"), *opt = std::getenv("VGPU_TURBO_CPU");
  return mode && std::strcmp(mode, "turbo") == 0 && !(opt && std::strcmp(opt, "0") == 0);
}
const ptx::EntryFn& entry(const std::string& text, const std::string& part) {
  static std::mutex mu;
  static std::unordered_map<std::string, std::unique_ptr<ptx::Module>> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto& m = cache[text];
  if (!m) m = std::make_unique<ptx::Module>(ptx::parse(text));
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

struct Outcome {
  std::vector<uint8_t> out;
  exec::LaunchStats stats;
};
void require_same(const Outcome& a, const Outcome& b, const std::string& what) {
  if (a.out == b.out) return;
  size_t i = 0;
  while (a.out[i] == b.out[i]) ++i;
  i &= ~size_t{3};
  uint32_t x, y;
  std::memcpy(&x, &a.out[i], 4), std::memcpy(&y, &b.out[i], 4);
  char v[96];
  std::snprintf(v, sizeof v, " at word %zu: interpreter 0x%08x, host 0x%08x", i / 4, x, y);
  throw vtest::Failure("the stored bytes differ" + std::string(v) + " (" + what + ")");
}

enum Kind { Combine, Uniform, Mmq, Rope };
struct Case {
  Kind kind = Combine;
  int a = 128, b = 2, c = 4;    // Combine: D; Uniform: D, n1, n2; Mmq: type, X; Rope: 1 for half
  uint32_t seqs = 1, cols = 5, heads = 4, kvheads = 1, parts = 3;
  uint32_t rows = 256, chan = 1, blocks = 7, ncb = 3;   // Mmq
  bool odd = false, yarn = false, set_rows = false, copy = false, in_place = false, ids = false, out_over_in = false;
  uint64_t seed = 1;
};
std::string part_of(const Case& c) {
  const auto s = [](int v) { return std::to_string(v); };
  switch (c.kind) {
    case Combine: return "flash_attn_combine_resultsILi" + s(c.a) + "E";
    case Uniform: return "flash_attn_stream_k_fixup_uniformILi" + s(c.a) + "ELi" + s(c.b) + "ELi" + s(c.c) + "E";
    case Mmq: return "mul_mat_q_stream_k_fixupIL9ggml_type" + s(c.a) + "ELi" + s(c.b) + "ELb0E";
    default: return std::string("9rope_normILb1ELb1Ef") + (c.a ? "6__half" : "f") + "E";
  }
}
std::string describe(const Case& c) {
  char b[300];
  std::snprintf(b, sizeof b, "%s seqs=%u cols=%u heads=%u kvheads=%u parts=%u rows=%u chan=%u blocks=%u ncb=%u odd=%d yarn=%d set_rows=%d copy=%d seed=%llu", part_of(c).c_str(), c.seqs, c.cols,
                c.heads, c.kvheads, c.parts, c.rows, c.chan, c.blocks, c.ncb, c.odd, c.yarn, c.set_rows, c.copy, static_cast<unsigned long long>(c.seed));
  return b;
}
std::array<uint32_t, 3> fastdiv_of(uint32_t d) {   // llama.cpp's init_fastdiv_values
  uint32_t shift = 0;
  while ((uint64_t{1} << shift) < d) ++shift;
  return {static_cast<uint32_t>(((uint64_t{1} << 32) * ((uint64_t{1} << shift) - d)) / d + 1), shift, d};
}

Outcome run(const Case& c, const char* host_kernels, const char* check = "0", const std::string& text = kJoinPtx) {
  if (host_kernels) setenv("VGPU_TURBO_PTX_KERNELS", host_kernels, 1);
  else unsetenv("VGPU_TURBO_PTX_KERNELS");
  if (check) setenv("VGPU_TURBO_OLL40_CHECK", check, 1);
  else unsetenv("VGPU_TURBO_OLL40_CHECK");
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 31};
  MemoryManager mem{1ull << 28};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  const auto put = [&](const void* p, uint64_t n) { const uint64_t a = mem.alloc(n + 256); mem.write(a, p, n); return a; };
  const auto i32 = [](int64_t v) { return bytes_of(static_cast<int32_t>(v)); };
  const auto f32 = [&](float scale) {
    if (c.odd && r.next() % 61 == 0) {
      static constexpr uint32_t odd[8] = {0x7FC00000u, 0xFF812345u, 0x7F800000u, 0xFF800000u, 0x80000000u, 0x00000001u, 0x807FFFFFu, 0x00800001u};
      return odd[r.next() % 8];
    }
    return std::bit_cast<uint32_t>(static_cast<float>(static_cast<int64_t>(r.next() % 2000001) - 1000000) * 1e-6f * scale);
  };
  const auto floats = [&](uint64_t n, float scale) {
    std::vector<uint32_t> v(n);
    for (uint32_t& x : v) x = f32(scale);
    return v;
  };
  const auto put_v = [&](const auto& v) { return put(v.data(), v.size() * sizeof(v[0])); };
  // (max, row sum) pairs: some maxima far below the others, some pairs all zero (the 0 / 0 rule), an unused block's -FLT_MAX / 2
  const auto metas = [&](uint64_t n) {
    std::vector<uint32_t> v(2 * n);
    for (uint64_t i = 0; i < n; ++i) {
      const uint32_t k = r.next() % 8;
      v[2 * i] = k == 0 ? 0xFEFFFFFFu : f32(k == 1 ? 60.0f : 4.0f), v[2 * i + 1] = k == 0 ? 0u : f32(8.0f) & 0x7FFFFFFFu;
    }
    return v;
  };
  LaunchConfig cfg;
  std::vector<std::vector<uint8_t>> args;
  std::vector<uint32_t> dst;
  uint64_t pd = 0;
  if (c.kind == Combine) {
    const uint64_t D = static_cast<uint64_t>(c.a), n = uint64_t{c.seqs} * c.cols * c.heads;
    std::vector<uint32_t> p = floats(n * c.parts * D, 3.0f), m = metas(n * c.parts);
    for (uint64_t i = 0; i < n; i += 3)   // a column that saw no key
      for (uint32_t l = 0; l < c.parts; ++l) {
        m[2 * (i * c.parts + l) + 1] = 0;
        std::fill_n(p.begin() + static_cast<int64_t>((i * c.parts + l) * D), D, 0u);
      }
    dst.assign(n * D + 16, 0xA5A5A5A5u);
    const uint64_t pp = put_v(p), pm = put_v(m);
    pd = c.out_over_in ? pp : put_v(dst);
    args = {bytes_of(pp), bytes_of(pm), bytes_of(pd), i32(c.parts)};
    cfg.grid = {c.cols, c.heads, c.seqs}, cfg.block = {static_cast<uint32_t>(D), 1, 1}, cfg.shared_bytes = 8 * c.parts;
  } else if (c.kind == Uniform) {
    const uint64_t D = static_cast<uint64_t>(c.a), n1 = static_cast<uint64_t>(c.b), n2 = static_cast<uint64_t>(c.c), nc = n1 * n2;
    const uint32_t jt = static_cast<uint32_t>((c.cols + n1 - 1) / n1), ht = static_cast<uint32_t>((c.heads + n2 - 1) / n2), tiles = jt * ht * c.kvheads * c.seqs, total = tiles * c.parts;
    std::vector<uint32_t> fix = metas(uint64_t{total} * nc * 2);
    const std::vector<uint32_t> vals = floats(uint64_t{total} * nc * D, 3.0f);
    fix.insert(fix.end(), vals.begin(), vals.end());
    dst = floats(uint64_t{c.seqs} * c.cols * c.heads * c.kvheads * D + 16, 3.0f);
    for (uint64_t i = 0; i < fix.size(); i += 5 * D) std::fill_n(fix.begin() + static_cast<int64_t>(i), std::min<uint64_t>(D, fix.size() - i), 0u);
    const uint64_t pf = put_v(fix);
    pd = c.out_over_in ? pf : put_v(dst);
    args = {bytes_of(pd), bytes_of(pf), i32(c.cols), i32(c.heads * c.kvheads), i32(c.seqs), i32(total), i32(c.heads), i32(c.parts),
            bytes_of(fastdiv_of(jt * ht * c.kvheads)), bytes_of(fastdiv_of(jt * ht)), bytes_of(fastdiv_of(jt))};
    cfg.grid = {tiles, static_cast<uint32_t>(n1), static_cast<uint32_t>(n2)}, cfg.block = {static_cast<uint32_t>(D), 1, 1};
  } else if (c.kind == Mmq) {
    const uint64_t X = static_cast<uint64_t>(c.b), pad = (c.rows + 127) / 128 * 128;
    const std::vector<uint32_t> t = floats(c.blocks * X * 128, 3.0f);
    dst = floats(uint64_t{c.seqs} * c.chan * c.cols * pad + 16, 3.0f);
    const uint64_t pt = put_v(t), none = 0;
    pd = c.out_over_in ? pt : put_v(dst);
    std::vector<int32_t> idv(256);
    for (int i = 0; i < 256; ++i) idv[static_cast<size_t>(i)] = i % static_cast<int>(c.cols);
    const std::vector<int32_t> spec(4096, 0);
    const uint64_t pi = c.ids ? put_v(idv) : none, ps = c.ids ? put_v(spec) : none;
    args = {bytes_of(pi), bytes_of(ps), bytes_of(pd), bytes_of(pt), bytes_of(fastdiv_of(c.ncb)), i32(c.rows), i32(c.cols), i32(static_cast<int64_t>(pad)), bytes_of(fastdiv_of(c.chan)),
            i32(static_cast<int64_t>(pad * c.cols)), bytes_of(fastdiv_of(c.seqs)), i32(static_cast<int64_t>(pad * c.cols * c.chan)), bytes_of(fastdiv_of(static_cast<uint32_t>((c.cols + X - 1) / X)))};
    cfg.grid = {c.blocks, 4, 1}, cfg.block = {32, 4, 1};
  } else {
    const uint64_t ne0 = static_cast<uint64_t>(c.b), n = uint64_t{c.heads} * c.cols * c.seqs;
    std::vector<uint32_t> x = floats(n * ne0, 3.0f);
    std::vector<int32_t> pos(c.cols);
    for (int32_t& p : pos) p = static_cast<int32_t>(r.next() % 9000);
    std::vector<uint32_t> ff(ne0 / 2);
    for (uint32_t& f : ff) f = std::bit_cast<uint32_t>(1.0f + static_cast<float>(r.next() % 32) * 0.25f);
    std::vector<int64_t> ids(c.cols);
    for (uint32_t i = 0; i < c.cols; ++i) ids[i] = static_cast<int64_t>(c.cols + 1 - i);
    dst.assign(n * ne0 + ne0 * c.heads * 4 + 16, 0xA5A5A5A5u);
    const uint64_t px = put_v(x), pp = put_v(pos), pf = put_v(ff), pi = put_v(ids);
    pd = c.out_over_in ? px + 8 : put_v(dst);
    const std::array<float, 2> corr = {3.5f, 11.25f};
    const uint32_t bx = 32, rows_b = static_cast<uint32_t>((n + bx - 1) / bx);
    if (n % bx) throw vtest::Failure("rope cases use whole blocks");
    args = {bytes_of(px), bytes_of(pd), i32(c.b), i32(c.heads), i32(c.cols), i32(c.b), i32(c.b * static_cast<int>(c.heads)), i32(c.b * static_cast<int>(c.heads * c.cols)), i32(c.b),
            i32(c.b * static_cast<int>(c.heads)), i32(c.b * static_cast<int>(c.heads * c.cols)), i32(c.copy ? c.b / 2 : c.b), i32(c.copy ? 4 : 0), bytes_of(pp), bytes_of(c.yarn ? 0.25f : 1.0f),
            bytes_of(c.yarn ? 1.0f : 0.0f), bytes_of(1.0f), bytes_of(corr), bytes_of(std::pow(10000.0f, -2.0f / static_cast<float>(c.b))), bytes_of(pf), bytes_of(pi),
            i32(c.set_rows ? c.b * static_cast<int>(c.heads) : 0), std::vector<uint8_t>(1, c.in_place)};
    cfg.grid = {rows_b, static_cast<uint32_t>((ne0 / 2 + 7) / 8), 1}, cfg.block = {bx, 8, 1};
  }
  Outcome o;
  o.stats = exec::launch(entry(text, part_of(c)), cfg, args, mem, prof);
  o.out.resize(dst.size() * 4);
  if (!c.out_over_in) mem.read(pd, o.out.data(), o.out.size());
  return o;
}

std::vector<Case> cases(bool every_width) {
  std::vector<Case> v;
  uint64_t seed = 0;
  const auto add = [&](Kind k, int a, int b, int c, auto&& f) {
    Case x;
    x.kind = k, x.a = a, x.b = b, x.c = c, x.seed = ++seed;
    f(x);
    v.push_back(x);
  };
  for (int D : {128, 256})
    for (uint32_t p : {1u, 2u, 3u, 4u, 7u, 17u, 32u})
      for (bool odd : {false, true}) add(Combine, D, 0, 0, [&](Case& c) { c.parts = p, c.odd = odd, c.seqs = 1 + p % 2; });
  static constexpr int kUni[16][3] = {{128, 2, 1}, {128, 2, 2}, {128, 2, 4}, {128, 2, 8}, {128, 2, 16}, {128, 16, 1}, {128, 16, 2}, {128, 16, 4},
                                      {256, 2, 1}, {256, 2, 2}, {256, 2, 4}, {256, 2, 8}, {256, 2, 32}, {256, 16, 1}, {256, 16, 2}, {256, 16, 4}};
  for (const auto& u : kUni)
    for (uint32_t p : {1u, 2u, 6u})
      for (bool odd : {false, true})
        add(Uniform, u[0], u[1], u[2], [&](Case& c) { c.parts = p, c.odd = odd, c.cols = p == 1 ? 1 : 19, c.heads = p == 2 ? 3 : 8, c.kvheads = p == 6 ? 2 : 1, c.seqs = p == 2 ? 2 : 1; });
  for (int type : {12, 14})
    for (int X = every_width ? 8 : 64; X <= (every_width ? 128 : 80); X += every_width ? 8 : 16)
      for (bool odd : {false, true}) {
        add(Mmq, type, X, 0, [&](Case& c) { c.cols = 65, c.odd = odd; });
        add(Mmq, type, X, 0, [&](Case& c) { c.cols = 5, c.blocks = 16, c.rows = 512, c.ncb = 7, c.chan = 2, c.seqs = 2, c.odd = odd; });
        add(Mmq, type, X, 0, [&](Case& c) { c.cols = 90, c.blocks = 24, c.rows = 128, c.ncb = 5, c.odd = odd; });   // tiles over many blocks
      }
  for (int half : {0, 1})
    for (int ne0 : {64, 128, 200})
      for (bool yarn : {false, true})
        for (bool sr : {false, true})
          add(Rope, half, ne0, 0, [&](Case& c) { c.heads = 32, c.cols = 1 + 3 * yarn, c.yarn = yarn, c.set_rows = sr, c.odd = yarn, c.seqs = sr ? 1 : 2, c.copy = ne0 == 64; });
  return v;
}

std::string renumbered(const std::string& text) {   // another allocation of the same code
  std::string s = std::regex_replace(text, std::regex(R"(%(r|f|rd|rs|p)(\d+))"), "%$1$022");
  s = std::regex_replace(s, std::regex(R"(%(r|f|rd|rs|p)<(\d+)>)"), "%$1<$023>");   // (as many as the numbers need: the parser makes every register declared)
  return std::regex_replace(s, std::regex(R"(\$L__BB(\d+)_)"), "$$L__BB7$1_");
}
std::vector<Case> one_of_each() {
  std::vector<Case> v(5);
  v[1].kind = Uniform;
  v[2].kind = Mmq, v[2].a = 12, v[2].b = 64, v[2].cols = 65;
  v[3].kind = Rope, v[3].a = 0, v[3].b = 128, v[3].heads = 32, v[3].cols = 2;
  v[4] = v[3], v[4].a = 1, v[4].set_rows = true;
  for (Case& c : v) c.seed = 4000 + static_cast<uint64_t>(&c - v.data());
  return v;
}

}  // namespace

VTEST(join_same_bytes) {
  std::string text = kJoinPtx;
  const char* const file = std::getenv("VGPU_O40_JOIN_PTX");
  if (file && *file) {
    std::ifstream in(file);
    std::stringstream ss;
    ss << in.rdbuf();
    text = ss.str();
    const std::string at = ".address_size 64\n";
    if (text.find("b8 meta[]") == std::string::npos) text.insert(text.find(at) + at.size(), ".extern .shared .align 16 .b8 meta[];\n");
  }
  int n = 0;
  for (const Case& c : cases(file && *file)) {
    const Outcome a = run(c, "0", "0", text), b = run(c, nullptr, "0", text);
    VCHECK(a.stats.instructions > 0);
    require_same(a, b, describe(c));
    if ((b.stats.instructions == 0) != taken_here()) throw vtest::Failure("taken or not: " + describe(c));
    ++n;
  }
  std::printf("join: %d cases\n", n);
}

VTEST(join_rules) {
  const std::string other = renumbered(kJoinPtx);
  for (const Case& c : one_of_each()) {
    const Outcome a = run(c, "0"), b = run(c, nullptr, "0", other);
    require_same(a, b, "renumbered " + describe(c));
    VCHECK_EQ(b.stats.instructions == 0, taken_here());
    std::string ch = kJoinPtx;   // the kernel's last multiplication-addition (or addition) another operation
    const size_t from = ch.find(part_of(c)), end = std::min(ch.find("\n.entry", ch.find("\n{", from)), ch.size());
    const std::string op = c.kind == Mmq ? "add.ftz.f32" : "mul.ftz.f32";
    const size_t at = ch.rfind(op, end);
    VCHECK(at != std::string::npos && at > from);
    ch.replace(at, 3, "sub");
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
    o.out_over_in = true;
    VCHECK(run(o, nullptr).stats.instructions > 0);
    if (c.kind == Rope) {
      o = c, o.copy = o.in_place = true;   // pairs left alone
      VCHECK(run(o, nullptr).stats.instructions > 0);
    }
    unsetenv("VGPU_THREADS");
    require_same(a, run(c, "check"), "check " + describe(c));
  }
}

VTEST(join_first_launch_checked) {
  Case c;
  c.parts = 9, c.cols = 11, c.seed = 99;   // a key no other test makes
  const Outcome plain = run(c, "0"), first = run(c, nullptr, nullptr), second = run(c, nullptr, nullptr);
  require_same(plain, first, "checked");
  require_same(plain, second, "trusted");
  VCHECK(first.stats.instructions > 0);
  VCHECK_EQ(second.stats.instructions == 0, taken_here());
}

// With a card in use these kernels are the interpreter's, as before patch 0248 (vgpu/exec/oll40_card.hpp); VGPU_TURBO_OLL40_CARD says otherwise.
VTEST(join_with_a_card) {
  for (const Case& c : one_of_each()) {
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
  VCHECK(run(c, nullptr).stats.instructions > 0);
}

VTEST_MAIN
