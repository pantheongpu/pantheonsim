// Round 23 (flash), patch 0049: llama.cpp's flash_attn_ext_vec<64, 1, F16, F16, false> and flash_attn_combine_results<64> run as host
// code under turbo (include/vgpu/exec/ptx_host_kernels_flash.inc) against the PTX interpreter running the same kernels.
//
// The kernels are Ollama v0.21.0's cuda_v13 libggml-cuda.so's (ggml_flash_kernels.ptx.inc: the two entries of that library's sm_86 PTX,
// unchanged; llama.cpp is MIT licensed). Every case builds the buffers and the launch llama.cpp makes for a decode step (one query
// column; Q f32 [heads][64], K and V f16 [position][kv head][64], a f16 mask row, parallel_blocks rows of blocks writing partial results
// and (max, sum) pairs, or one row dividing by the sum), with data that includes NaN, infinities, signed zeros and subnormals, masks with
// -inf, sinks and the KV_max bound, and runs it twice: VGPU_TURBO_PTX_KERNELS=0 (the interpreter) and the default with the check off
// (VGPU_TURBO_FLASH_CHECK=0: under turbo the host code, taken; in simple mode the interpreter again, so the test is registered both
// ways). The stored bytes must be the same. Then the rules: a changed kernel and a diagnostic stay in the interpreter, a renamed build is
// taken, an output over an input is refused, the first launch of a key is checked, and (last, since it turns the path off) a host
// result made wrong on purpose (VGPU_TURBO_FLASH_TEST_FLIP) is caught by the check.
//
// VGPU_PTXK_PRINT=<file.ptx>: print the canonical name and print of every entry of the file and exit (how the prints were made).
#include <algorithm>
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

#include <unistd.h>

#include "vgpu/error.hpp"
#include "vgpu/exec/launch.hpp"
#include "vgpu/exec/tc_ampere.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/ptx/parser.hpp"
#include "vgpu/registry.hpp"
#include "vtest.hpp"
#include "ggml_ptx_arch.hpp"

namespace ptxk_test {
namespace ptx = vgpu::ptx;
#include "vgpu/exec/ptx_kernel_match.inc"
}  // namespace ptxk_test

using namespace vgpu;
using vgpu::exec::LaunchConfig;

namespace {

const char* kPtx =
#include VGPU_GGML_PTX(ggml_flash_kernels)
    ;
// The 21 head-size-64 instances of flash_attn_stream_k_fixup the host code takes (every <64, ncols1, ncols2> but 0039's <64, 4, 2>).
const char* kFixPtx =
#include VGPU_GGML_PTX(ggml_flash_fixup)
    ;

const std::string kLog = "/tmp/test_turbo_flash." + std::to_string(static_cast<long>(getpid())) + ".log";
[[maybe_unused]] const int kLogSet = (std::remove(kLog.c_str()), setenv("VGPU_TURBO_PTX_KERNELS_LOG", kLog.c_str(), 1));

bool turbo_mode() {
  const char* mode = std::getenv("VGPU_ENTERPRISE_MODE");
  const char* opt = std::getenv("VGPU_TURBO_CPU");
  return mode && std::strcmp(mode, "turbo") == 0 && !(opt && std::strcmp(opt, "0") == 0);
}

const ptx::Module& module_of(const std::string& text) {
  static std::mutex mu;
  static std::unordered_map<std::string, std::unique_ptr<ptx::Module>> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto& m = cache[text];
  if (!m) m = std::make_unique<ptx::Module>(ptx::parse(text));
  return *m;
}
const ptx::EntryFn& entry(const std::string& text, const char* part) {
  for (const auto& e : module_of(text).entries)
    if (e.name.find(part) != std::string::npos) return e;
  throw vtest::Failure(std::string("no entry ") + part);
}
const char* const kVec = "flash_attn_ext_vec";
const char* const kComb = "flash_attn_combine_results";

struct Rng {
  uint64_t x;
  uint32_t next() {
    x ^= x << 13, x ^= x >> 7, x ^= x << 17;
    return static_cast<uint32_t>(x >> 16);
  }
  float uni(float lo, float hi) { return lo + (hi - lo) * static_cast<float>(next() % 1000001) / 1000000.0f; }
};
// A float, now and then an odd one (one in `odd`): NaN, infinities, signed zeros, subnormals, the largest finite.
uint32_t value(Rng& r, float lo, float hi, uint32_t odd) {
  if (odd && r.next() % odd == 0) {
    static constexpr uint32_t kOdd[] = {0x7FC00000u, 0x7F800001u, 0xFFC00123u, 0x7F800000u, 0xFF800000u, 0x00000000u, 0x80000000u,
                                        0x00000001u, 0x807FFFFFu, 0x00400000u, 0x7F7FFFFFu, 0xFF7FFFFFu};
    return kOdd[r.next() % 12];
  }
  return std::bit_cast<uint32_t>(r.uni(lo, hi));
}
// An f16, now and then an odd one: NaN, infinities, signed zeros, subnormals, the largest finite.
uint16_t half_value(Rng& r, float lo, float hi, uint32_t odd) {
  if (odd && r.next() % odd == 0) {
    static constexpr uint16_t kOdd[] = {0x7E00u, 0x7C01u, 0xFC00u, 0x7C00u, 0x0000u, 0x8000u, 0x0001u, 0x83FFu, 0x7BFFu, 0xFBFFu};
    return kOdd[r.next() % 10];
  }
  const float f = r.uni(lo, hi);
  // to f16 by truncation of the mantissa (any f16 will do: the kernel reads it, the test does not compute with it)
  const uint32_t u = std::bit_cast<uint32_t>(f);
  const int32_t e = static_cast<int32_t>((u >> 23) & 0xFF) - 127 + 15;
  if (e <= 0) return static_cast<uint16_t>((u >> 16) & 0x8000u);
  return static_cast<uint16_t>(((u >> 16) & 0x8000u) | (static_cast<uint32_t>(std::min(e, 30)) << 10) | ((u >> 13) & 0x3FFu));
}
template <typename T>
std::vector<uint8_t> bytes_of(const T& v) {
  std::vector<uint8_t> b(sizeof v);
  std::memcpy(b.data(), &v, sizeof v);
  return b;
}

struct Outcome {
  std::vector<uint8_t> out;
  exec::LaunchStats stats;
  uint64_t rows_written = 0;   // (fixup cases)
};

void set_mode(const char* host_kernels, const char* check = "0") {
  if (host_kernels) setenv("VGPU_TURBO_PTX_KERNELS", host_kernels, 1);
  else unsetenv("VGPU_TURBO_PTX_KERNELS");
  if (check) setenv("VGPU_TURBO_FLASH_CHECK", check, 1);
  else unsetenv("VGPU_TURBO_FLASH_CHECK");
}

// ---- flash_attn_ext_vec<64, 1, F16, F16, false> ----

struct VecCase {
  int32_t heads = 9, kv_heads = 3, kv = 50;   // Q heads, K/V heads, the valid positions (the mask hides the rest)
  int32_t ne11 = 256;                         // the cache length the kernel walks (llama.cpp pads it to 256)
  uint32_t pb = 4;                            // parallel_blocks (gridDim.y)
  bool mask = true, sinks = false, kvmax = false;
  int32_t kvmax_value = 0;                    // with kvmax: the bound read for the block column
  float scale = 0.125f;
  uint32_t odd = 0;
  float q_spread = 3.0f;
  uint64_t seed = 1;
  bool out_over_k = false;                    // dst placed inside K (the host code must refuse)
};

Outcome run_vec(const VecCase& c, const char* host_kernels, const std::string& text = kPtx, const char* check = "0") {
  set_mode(host_kernels, check);
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 3};
  constexpr int32_t D = 64;
  // The kernel reads whole tiles of 128 rows past the bound: K and V hold every row up to the last tile's end.
  const int32_t rows = (c.ne11 + 128 * static_cast<int32_t>(c.pb) - 1) / (128 * static_cast<int32_t>(c.pb)) * 128 * static_cast<int32_t>(c.pb) + 128;
  const int32_t nb11 = c.kv_heads * D * 2, nb12 = D * 2, nb01 = c.heads * D * 4, nb02 = D * 4;
  const uint64_t kv_bytes = uint64_t(rows) * nb11;
  std::vector<uint32_t> q(uint64_t(c.heads) * D);
  for (auto& v : q) v = value(r, -c.q_spread, c.q_spread, c.odd);
  std::vector<uint16_t> k(kv_bytes / 2), vv(kv_bytes / 2), mask(uint64_t(rows) + 64);
  for (auto& h : k) h = half_value(r, -2.0f, 2.0f, c.odd);
  for (auto& h : vv) h = half_value(r, -1.0f, 1.0f, c.odd);
  for (int32_t i = 0; i < static_cast<int32_t>(mask.size()); ++i)
    mask[i] = i < c.kv ? (c.odd && r.next() % c.odd == 0 ? 0xC400u /* -4 */ : 0x0000u) : 0xFC00u /* -inf */;
  std::vector<uint32_t> sinks(uint64_t(c.heads));
  for (auto& v : sinks) v = value(r, -3.0f, 6.0f, c.odd);
  MemoryManager mem{1ull << 28};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  const uint64_t dst_elems = uint64_t(c.heads) * c.pb * D, meta_elems = uint64_t(c.heads) * c.pb * 2;
  const uint64_t pq = mem.alloc(q.size() * 4), pk = mem.alloc(kv_bytes), pv = mem.alloc(kv_bytes), pm = mem.alloc(mask.size() * 2),
                 ps = mem.alloc(sinks.size() * 4 + 16), pkm = mem.alloc(64), pmeta = mem.alloc(meta_elems * 4 + 64);
  const uint64_t pd = c.out_over_k ? pk + 4096 : mem.alloc(dst_elems * 4 + 64);
  mem.write(pq, q.data(), q.size() * 4);
  mem.write(pk, k.data(), kv_bytes);
  mem.write(pv, vv.data(), kv_bytes);
  mem.write(pm, mask.data(), mask.size() * 2);
  mem.write(ps, sinks.data(), sinks.size() * 4);
  const int32_t kvm[4] = {c.kvmax_value, c.kvmax_value, c.kvmax_value, c.kvmax_value};
  mem.write(pkm, kvm, sizeof kvm);
  std::vector<uint8_t> fill(dst_elems * 4 + 64, 0xA5), mfill(meta_elems * 4 + 64, 0x5A);
  if (!c.out_over_k) mem.write(pd, fill.data(), fill.size());
  mem.write(pmeta, mfill.data(), mfill.size());
  const uint32_t ne01[3] = {1, 0, 1};
  const float zero = 0.0f, one = 1.0f;
  const uint32_t n_head_log2 = 8;
  const int32_t ne00 = D, ne02 = c.heads, ne03 = 1, nb03 = nb01, ne10 = D, ne12 = c.kv_heads, ne13 = 1, nb21 = nb11, nb22 = nb12;
  const int64_t nb13 = int64_t(rows) * nb11, nb23 = nb13;
  const int32_t ne31 = 1, ne32 = 1, ne33 = 1, nb31 = rows * 2, nb32 = nb31;
  const int64_t nb33 = nb31;
  const std::vector<std::vector<uint8_t>> args = {
      bytes_of(pq), bytes_of(pk), bytes_of(pv), bytes_of(uint64_t{c.mask ? pm : 0}), bytes_of(uint64_t{c.sinks ? ps : 0}),
      bytes_of(uint64_t{c.kvmax ? pkm : 0}), bytes_of(pd), bytes_of(pmeta), bytes_of(c.scale), bytes_of(zero), bytes_of(one), bytes_of(one),
      bytes_of(n_head_log2), bytes_of(zero), bytes_of(ne00), bytes_of(ne01), bytes_of(ne02), bytes_of(ne03), bytes_of(nb01), bytes_of(nb02),
      bytes_of(nb03), bytes_of(ne10), bytes_of(c.ne11), bytes_of(ne12), bytes_of(ne13), bytes_of(nb11), bytes_of(nb12), bytes_of(nb13),
      bytes_of(nb21), bytes_of(nb22), bytes_of(nb23), bytes_of(ne31), bytes_of(ne32), bytes_of(ne33), bytes_of(nb31), bytes_of(nb32),
      bytes_of(nb33)};
  LaunchConfig cfg;
  cfg.grid = {1, c.pb, static_cast<uint32_t>(c.heads)};
  cfg.block = {32, 4, 1};
  Outcome o;
  o.stats = exec::launch(entry(text, kVec), cfg, args, mem, prof);
  o.out.resize(c.out_over_k ? kv_bytes : dst_elems * 4 + meta_elems * 4);
  if (c.out_over_k) mem.read(pk, o.out.data(), kv_bytes);
  else {
    mem.read(pd, o.out.data(), dst_elems * 4);
    mem.read(pmeta, o.out.data() + dst_elems * 4, meta_elems * 4);
  }
  set_mode(nullptr, nullptr);
  return o;
}

// ---- flash_attn_combine_results<64> ----

struct CombCase {
  int32_t heads = 9, pb = 4;
  uint32_t cols = 1;
  uint32_t odd = 0;
  float spread = 8.0f;   // the partial maxima: within +-spread
  bool all_masked = false;   // some blocks of partial results with (-FLT_MAX/2, 0), as llama.cpp's empty tiles give
  uint64_t seed = 1;
};

Outcome run_comb(const CombCase& c, const char* host_kernels, const std::string& text = kPtx, const char* check = "0") {
  set_mode(host_kernels, check);
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 5};
  const uint64_t rowsn = uint64_t(c.cols) * c.heads;
  std::vector<uint32_t> parts(rowsn * c.pb * 64), meta(rowsn * c.pb * 2);
  for (auto& v : parts) v = value(r, -2.0f, 2.0f, c.odd);
  for (uint64_t i = 0; i < rowsn * c.pb; ++i) {
    const bool empty = c.all_masked && i % c.pb != 0 && r.next() % 2;
    meta[2 * i] = empty ? 0xFEFFFFFFu : value(r, -c.spread, c.spread, c.odd);
    meta[2 * i + 1] = empty ? 0u : value(r, 0.5f, 40.0f, c.odd);
    if (empty)
      for (int t = 0; t < 64; ++t) parts[i * 64 + t] = 0;
  }
  MemoryManager mem{1ull << 26};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  const uint64_t pp = mem.alloc(parts.size() * 4), pm = mem.alloc(meta.size() * 4), pd = mem.alloc(rowsn * 64 * 4 + 64);
  mem.write(pp, parts.data(), parts.size() * 4);
  mem.write(pm, meta.data(), meta.size() * 4);
  std::vector<uint8_t> fill(rowsn * 64 * 4 + 64, 0xA5);
  mem.write(pd, fill.data(), fill.size());
  const std::vector<std::vector<uint8_t>> args = {bytes_of(pp), bytes_of(pm), bytes_of(pd), bytes_of(c.pb)};
  LaunchConfig cfg;
  cfg.grid = {c.cols, static_cast<uint32_t>(c.heads), 1};
  cfg.block = {64, 1, 1};
  cfg.shared_bytes = static_cast<uint32_t>(8 * c.pb);
  Outcome o;
  o.stats = exec::launch(entry(text, kComb), cfg, args, mem, prof);
  o.out.resize(rowsn * 64 * 4);
  mem.read(pd, o.out.data(), o.out.size());
  set_mode(nullptr, nullptr);
  return o;
}

// ---- flash_attn_stream_k_fixup<64, ncols1, ncols2> ----

struct FixCase {
  int n1 = 64, n2 = 1;                            // the instance
  int32_t ne01 = 181, ne02 = 9, ne03 = 1, ne11 = 256, nbatch = 64;
  uint32_t gx = 80;                               // blocks_num.x of the attention launch
  uint32_t odd = 0;
  float spread = 8.0f;
  uint64_t seed = 1;
  bool dst_over_fix = false;                      // dst placed inside the fixup buffer (the host code must refuse)
};
std::string fix_entry(int n1, int n2) {
  return "flash_attn_stream_k_fixupILi64ELi" + std::to_string(n1) + "ELi" + std::to_string(n2) + "E";
}

Outcome run_fix(const FixCase& c, const char* host_kernels, const std::string& text = kFixPtx, const char* check = "0") {
  set_mode(host_kernels, check);
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 11};
  constexpr uint64_t D = 64;
  const uint64_t ncols = uint64_t(c.n1) * c.n2;
  const uint64_t dst_elems = uint64_t(c.ne03) * c.ne02 * c.ne01 * D;
  const uint64_t meta_elems = uint64_t(c.gx) * 4 * ncols, fix_elems = meta_elems + uint64_t(c.gx) * ncols * D;
  std::vector<uint32_t> dst(dst_elems), fix(fix_elems);
  for (auto& v : dst) v = value(r, -2.0f, 2.0f, c.odd);
  for (uint64_t i = 0; i < meta_elems; i += 2) {
    fix[i] = value(r, -c.spread, c.spread, c.odd);     // max
    fix[i + 1] = value(r, 0.25f, 30.0f, c.odd);        // row sum
    if (r.next() % 9 == 0) fix[i] = 0xFEFFFFFFu, fix[i + 1] = 0;   // (an empty tile: -FLT_MAX/2, 0)
  }
  for (uint64_t i = meta_elems; i < fix_elems; ++i) fix[i] = value(r, -2.0f, 2.0f, c.odd);
  MemoryManager mem{1ull << 28};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  const uint64_t pf = mem.alloc(fix_elems * 4 + 64);
  const uint64_t pd = c.dst_over_fix ? pf + 4 * meta_elems : mem.alloc(dst_elems * 4 + 64);
  mem.write(pf, fix.data(), fix_elems * 4);
  if (!c.dst_over_fix) mem.write(pd, dst.data(), dst_elems * 4);
  const std::vector<std::vector<uint8_t>> args = {bytes_of(pd), bytes_of(pf), bytes_of(c.ne01), bytes_of(c.ne02), bytes_of(c.ne03),
                                                  bytes_of(c.ne11), bytes_of(c.nbatch)};
  LaunchConfig cfg;
  cfg.grid = {c.gx, static_cast<uint32_t>(c.n1), static_cast<uint32_t>(c.n2)};
  cfg.block = {64, 1, 1};
  Outcome o;
  o.stats = exec::launch(entry(text, fix_entry(c.n1, c.n2).c_str()), cfg, args, mem, prof);
  o.out.resize(c.dst_over_fix ? fix_elems * 4 : dst_elems * 4);
  mem.read(c.dst_over_fix ? pf : pd, o.out.data(), o.out.size());
  if (!c.dst_over_fix) {   // how many of dst's rows of 64 the launch rewrote (a case in which no block fixes up proves little)
    o.rows_written = 0;
    for (uint64_t i = 0; i < dst_elems; i += D) o.rows_written += std::memcmp(o.out.data() + 4 * i, dst.data() + i, 4 * D) != 0;
  }
  set_mode(nullptr, nullptr);
  return o;
}

// Every instance in shapes of llama.cpp's launches: prompts of a few and of a hundred-odd tokens, one token, KV lengths that end inside a
// tile, grids of 13 to 80 blocks (an SM count times the occupancy) that do not divide the tiles (so that some blocks do fix up).
std::vector<FixCase> fix_cases() {
  static constexpr int kInst[21][2] = {{1, 1}, {2, 1}, {4, 1}, {8, 1}, {16, 1}, {32, 1}, {64, 1}, {1, 2}, {2, 2}, {8, 2}, {16, 2},
                                       {32, 2}, {1, 4}, {2, 4}, {4, 4}, {8, 4}, {16, 4}, {1, 8}, {2, 8}, {4, 8}, {8, 8}};
  std::vector<FixCase> v;
  uint64_t seed = 1;
  for (const auto& in : kInst)
    for (int shape = 0; shape < 3; ++shape) {
      FixCase c;
      c.n1 = in[0], c.n2 = in[1], c.seed = seed++;
      if (shape == 0) c.ne01 = 3 * c.n1 - 1, c.ne02 = 3 * c.n2, c.ne11 = 300, c.nbatch = 64, c.gx = 80;
      if (shape == 1) c.ne01 = 181, c.ne02 = 9 * c.n2, c.ne11 = 256, c.nbatch = 64, c.gx = 72;
      if (shape == 2) c.ne01 = 1, c.ne02 = 2 * c.n2, c.ne03 = 2, c.ne11 = 1100, c.nbatch = 128, c.gx = 13;
      c.odd = seed % 3 == 0 ? 37 : 0;
      c.spread = seed % 2 ? 8.0f : 60.0f;   // (60: scales below -20 that the kernel makes 0)
      v.push_back(c);
    }
  return v;
}
std::string describe(const FixCase& c) {
  char w[200];
  std::snprintf(w, sizeof w, "fixup<64,%d,%d> ne01=%d ne02=%d ne03=%d ne11=%d nb=%d gx=%u odd=%u seed=%llu", c.n1, c.n2, c.ne01, c.ne02, c.ne03,
                c.ne11, c.nbatch, c.gx, c.odd, static_cast<unsigned long long>(c.seed));
  return w;
}

void require_same(const Outcome& a, const Outcome& b, const std::string& what) {
  if (a.out == b.out) return;
  size_t i = 0;
  while (a.out[i] == b.out[i]) ++i;
  char v[96];
  std::snprintf(v, sizeof v, " at byte %zu: interpreter 0x%02x, host 0x%02x", i, a.out[i], b.out[i]);
  throw vtest::Failure("the stored bytes differ" + std::string(v) + " (" + what + ")");
}

std::string describe(const VecCase& c) {
  char w[200];
  std::snprintf(w, sizeof w, "vec heads=%d kv_heads=%d kv=%d ne11=%d pb=%u mask=%d sinks=%d kvmax=%d(%d) odd=%u seed=%llu", c.heads, c.kv_heads,
                c.kv, c.ne11, c.pb, c.mask, c.sinks, c.kvmax, c.kvmax_value, c.odd, static_cast<unsigned long long>(c.seed));
  return w;
}

std::vector<VecCase> vec_cases() {
  std::vector<VecCase> v;
  uint64_t seed = 1;
  struct Shape {
    int32_t heads, kv_heads;
  };
  for (Shape s : {Shape{9, 3}, Shape{4, 4}, Shape{32, 32}, Shape{8, 2}})
    for (int32_t ne11 : {256, 512, 1280})
      for (uint32_t pb : {1u, 2u, 4u, 3u}) {
        VecCase c;
        c.heads = s.heads, c.kv_heads = s.kv_heads, c.ne11 = ne11, c.pb = pb, c.seed = seed++;
        c.kv = static_cast<int32_t>(seed * 37 % static_cast<uint64_t>(ne11)) + 1;
        c.mask = seed % 5 != 0;
        c.sinks = seed % 3 == 0;
        c.kvmax = seed % 7 == 0;
        c.kvmax_value = c.kvmax ? std::min(ne11, c.kv + 127) : 0;
        c.odd = seed % 4 == 0 ? 97 : 0;
        c.q_spread = seed % 2 ? 3.0f : 40.0f;   // (large scores: the scale and exp flush to zero, -inf - -inf, ...)
        v.push_back(c);
      }
  return v;
}

std::vector<CombCase> comb_cases() {
  std::vector<CombCase> v;
  uint64_t seed = 1;
  for (int32_t pb : {1, 2, 3, 4, 5, 8, 17})
    for (int shape = 0; shape < 3; ++shape) {
      CombCase c;
      c.pb = pb, c.seed = seed++;
      if (shape == 1) c.heads = 32, c.cols = 2;
      if (shape == 2) c.heads = 4, c.all_masked = true;
      c.odd = seed % 3 == 0 ? 40 : 0;
      c.spread = seed % 2 ? 8.0f : 60.0f;
      v.push_back(c);
    }
  return v;
}

}  // namespace

// ---- flash_attn_ext_f16<64, 64, ncols1, ncols2, false, false> (the prefill's mma kernel, 64 columns) ----

struct MmaCase {
  int n1 = 64, n2 = 1;                           // the instance
  int32_t ne01 = 37, ne02 = 9, ne12 = 3, ne03 = 1, ne11 = 256;
  int32_t kv = 200;                              // with the mask: positions past kv - 1 + row are -inf (causal)
  uint32_t gx = 13;                              // blocks (stream-k)
  bool mask = true, kvmax = false, q_head_major = false;
  float scale = 0.125f;
  uint32_t odd = 0;
  uint64_t seed = 1;
  bool out_over_v = false;                       // dst placed inside V (the host code must refuse)
  // explicit data (the order probes): Q [seq][row][head][64] f32, K and V [seq][row][kv head][64] f16, mask [row][ne11 + pad] f16
  const std::vector<uint32_t>* q = nullptr;
  const std::vector<uint16_t>*k = nullptr, *v = nullptr, *m = nullptr;
};
std::string mma_entry(int n1, int n2) {
  return "flash_attn_ext_f16ILi64ELi64ELi" + std::to_string(n1) + "ELi" + std::to_string(n2) + "ELb0";
}
const char* kMmaPtx =
#include VGPU_GGML_PTX(ggml_flash_mma)
    ;
// ggml's init_fastdiv_values
void fastdiv_values(uint32_t d, uint32_t (&v)[3]) {
  uint32_t L = 0;
  while (L < 32 && (uint32_t{1} << L) < d) ++L;
  v[0] = static_cast<uint32_t>((uint64_t{1} << 32) * ((uint64_t{1} << L) - d) / d + 1), v[1] = L, v[2] = d;
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wsubobject-linkage"   // Outcome is this file's own, from the matcher it includes
#endif
struct MmaOutcome : Outcome {
  uint64_t dst_bytes = 0;
};
MmaOutcome run_mma(const MmaCase& c, const char* host_kernels, const std::string& text = kMmaPtx, const char* check = "0") {
  set_mode(host_kernels, check);
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 29};
  constexpr int64_t D = 64;
  const int64_t ncols = int64_t(c.n1) * c.n2;
  const int64_t iter_k = (c.ne11 + 63) / 64, rows = iter_k * 64 + 64;   // K, V and the mask hold every row of the last tile
  const int64_t nq = int64_t(c.ne03) * c.ne01 * c.ne02 * D, nkv = int64_t(c.ne03) * rows * c.ne12 * D, mstride = rows;
  std::vector<uint32_t> q(nq);
  std::vector<uint16_t> k(nkv), vv(nkv), mask(uint64_t(c.ne01) * mstride);
  if (c.q) q = *c.q;
  else
    for (auto& x : q) x = value(r, -2.0f, 2.0f, c.odd);
  if (c.k) k = *c.k, vv = *c.v;
  else {
    for (auto& h : k) h = half_value(r, -1.5f, 1.5f, c.odd);
    for (auto& h : vv) h = half_value(r, -1.0f, 1.0f, c.odd);
  }
  if (c.m) mask = *c.m;
  else
    for (int64_t j = 0; j < c.ne01; ++j)
      for (int64_t i = 0; i < mstride; ++i)
        mask[j * mstride + i] = i < c.kv + j ? (c.odd && r.next() % c.odd == 0 ? 0xC400u /* -4 */ : 0x0000u) : 0xFC00u /* -inf */;
  MemoryManager mem{1ull << 28};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  const uint64_t dst_elems = uint64_t(c.ne03) * c.ne01 * c.ne02 * D, meta_elems = uint64_t(c.gx) * (2 * ncols + ncols * D) * 2;
  const int64_t iter_j = (c.ne01 + c.n1 - 1) / c.n1;
  std::vector<int32_t> kvm(uint64_t(c.ne03) * iter_j + 4);
  for (auto& x : kvm) x = static_cast<int32_t>(r.next() % uint32_t(c.ne11 + 64));
  const uint64_t pq = mem.alloc(nq * 4), pk = mem.alloc(nkv * 2), pv = mem.alloc(nkv * 2), pm = mem.alloc(mask.size() * 2 + 64),
                 pkm = mem.alloc(kvm.size() * 4), pmeta = mem.alloc(meta_elems * 4 + 64);
  const uint64_t pd = c.out_over_v ? pv + 4096 : mem.alloc(dst_elems * 4 + 64);
  mem.write(pq, q.data(), nq * 4);
  mem.write(pk, k.data(), nkv * 2);
  mem.write(pv, vv.data(), nkv * 2);
  mem.write(pm, mask.data(), mask.size() * 2);
  mem.write(pkm, kvm.data(), kvm.size() * 4);
  std::vector<uint8_t> fill(dst_elems * 4, 0xA5), mfill(meta_elems * 4, 0x5A);
  if (!c.out_over_v) mem.write(pd, fill.data(), fill.size());
  mem.write(pmeta, mfill.data(), mfill.size());
  uint32_t ne01[3];
  fastdiv_values(static_cast<uint32_t>(c.ne01), ne01);
  const float zero = 0.0f, one = 1.0f;
  const uint32_t n_head_log2 = 8;
  // Q as llama.cpp permutes it (row stride ne02 * 256, head stride 256) or head-major; K, V [seq][row][kv head][64]; one mask for all
  const int32_t nb01 = c.q_head_major ? D * 4 : c.ne02 * D * 4, nb02 = c.q_head_major ? c.ne01 * D * 4 : D * 4, nb03 = c.ne01 * c.ne02 * D * 4;
  const int32_t ne00 = D, ne10 = D, ne13 = c.ne03, nb11 = c.ne12 * D * 2, nb12 = D * 2, nb21 = nb11, nb22 = nb12;
  const int64_t nb13 = rows * nb11, nb23 = nb13;
  const int32_t ne31 = c.ne01, ne32 = 1, ne33 = 1, nb31 = static_cast<int32_t>(mstride * 2), nb32 = nb31 * c.ne01;
  const int64_t nb33 = nb32;
  const std::vector<std::vector<uint8_t>> args = {
      bytes_of(pq), bytes_of(pk), bytes_of(pv), bytes_of(uint64_t{c.mask ? pm : 0}), bytes_of(uint64_t{0}), bytes_of(uint64_t{c.kvmax ? pkm : 0}),
      bytes_of(pd), bytes_of(pmeta), bytes_of(c.scale), bytes_of(zero), bytes_of(one), bytes_of(one), bytes_of(n_head_log2), bytes_of(zero),
      bytes_of(ne00), bytes_of(ne01), bytes_of(c.ne02), bytes_of(c.ne03), bytes_of(nb01), bytes_of(nb02), bytes_of(nb03), bytes_of(ne10),
      bytes_of(c.ne11), bytes_of(c.ne12), bytes_of(ne13), bytes_of(nb11), bytes_of(nb12), bytes_of(nb13), bytes_of(nb21), bytes_of(nb22),
      bytes_of(nb23), bytes_of(ne31), bytes_of(ne32), bytes_of(ne33), bytes_of(nb31), bytes_of(nb32), bytes_of(nb33)};
  LaunchConfig cfg;
  cfg.grid = {c.gx, 1, 1};
  cfg.block = {32, 4, 1};
  cfg.shared_bytes = c.n2 == 1 ? 18432 : 23040;   // llama.cpp's nbytes_shared_total for these two (1 and 2 pipeline stages)
  MmaOutcome o;
  o.stats = exec::launch(entry(text, mma_entry(c.n1, c.n2).c_str()), cfg, args, mem, prof);
  o.dst_bytes = c.out_over_v ? nkv * 2 : dst_elems * 4;
  o.out.resize(o.dst_bytes + meta_elems * 4);
  mem.read(c.out_over_v ? pv : pd, o.out.data(), o.dst_bytes);
  mem.read(pmeta, o.out.data() + o.dst_bytes, meta_elems * 4);
  set_mode(nullptr, nullptr);
  return o;
}
std::string describe(const MmaCase& c) {
  char w[240];
  std::snprintf(w, sizeof w, "mma<64,%d,%d> ne01=%d ne02=%d ne12=%d ne03=%d ne11=%d kv=%d gx=%u mask=%d kvmax=%d qhm=%d odd=%u seed=%llu", c.n1,
                c.n2, c.ne01, c.ne02, c.ne12, c.ne03, c.ne11, c.kv, c.gx, c.mask, c.kvmax, c.q_head_major, c.odd,
                static_cast<unsigned long long>(c.seed));
  return w;
}
// Both instances in shapes of llama.cpp's prefills: prompts that end inside a column tile, several column tiles, a KV length that ends
// inside a KV tile, grids that split tiles between blocks (fixups) or give a block several, KV_max, two sequences, odd values.
std::vector<MmaCase> mma_cases() {
  std::vector<MmaCase> v;
  uint64_t seed = 1;
  for (const auto& in : {std::pair{64, 1}, std::pair{32, 2}})
    for (int shape = 0; shape < 6; ++shape) {
      MmaCase c;
      c.n1 = in.first, c.n2 = in.second, c.seed = seed++;
      c.ne02 = c.n2 == 1 ? 9 : 10, c.ne12 = c.n2 == 1 ? 3 : 5;
      if (shape == 0) c.ne01 = 37, c.ne11 = 256, c.kv = 200, c.gx = 13;
      if (shape == 1) c.ne01 = 130, c.ne11 = 300, c.kv = 170, c.gx = 72, c.odd = 3001;
      if (shape == 2) c.ne01 = 5, c.ne03 = 2, c.ne11 = 64, c.kv = 60, c.gx = 1, c.kvmax = true;
      if (shape == 3) c.ne01 = 70, c.ne11 = 512, c.kv = 400, c.gx = 80, c.kvmax = true, c.q_head_major = true;
      if (shape == 4) c.ne01 = 64, c.ne11 = 128, c.kv = 100, c.gx = 7, c.mask = c.n2 > 1, c.scale = 1.0f, c.odd = 1999;
      if (shape == 5) c.ne01 = 1, c.ne02 = 2 * c.n2, c.ne12 = 1, c.ne11 = 200, c.kv = 150, c.gx = 4;
      v.push_back(c);
    }
  return v;
}

VTEST(print_mode) {
  const char* file = std::getenv("VGPU_PTXK_PRINT");
  if (!file || !*file) return;
  std::ifstream in(file);
  std::stringstream ss;
  ss << in.rdbuf();
  const ptx::Module m = ptx::parse(ss.str());
  for (const auto& e : m.entries)
    std::printf("PRINT 0x%016llx %s\n", static_cast<unsigned long long>(ptxk_test::canonical_print(e)), ptxk_test::canonical_name(e.name).c_str());
}

VTEST(vec_same_bytes) {
  int taken = 0, n = 0;
  for (const VecCase& c : vec_cases()) {
    const Outcome a = run_vec(c, "0"), b = run_vec(c, nullptr);
    VCHECK(a.stats.instructions > 0);
    require_same(a, b, describe(c));
    taken += b.stats.instructions == 0;
    ++n;
  }
  std::printf("vec: %d cases, %d taken\n", n, taken);
  VCHECK_EQ(taken, turbo_mode() ? n : 0);
}

VTEST(combine_same_bytes) {
  int taken = 0, n = 0;
  for (const CombCase& c : comb_cases()) {
    const Outcome a = run_comb(c, "0"), b = run_comb(c, nullptr);
    VCHECK(a.stats.instructions > 0);
    char w[160];
    std::snprintf(w, sizeof w, "combine pb=%d heads=%d cols=%u odd=%u masked=%d seed=%llu", c.pb, c.heads, c.cols, c.odd, c.all_masked,
                  static_cast<unsigned long long>(c.seed));
    require_same(a, b, w);
    taken += b.stats.instructions == 0;
    ++n;
  }
  VCHECK_EQ(taken, turbo_mode() ? n : 0);
}

VTEST(fixup_same_bytes) {
  int taken = 0, n = 0, inst = 0, fixing = 0;
  uint64_t rows = 0;
  for (const FixCase& c : fix_cases()) {
    const Outcome a = run_fix(c, "0"), b = run_fix(c, nullptr);
    VCHECK(a.stats.instructions > 0);
    require_same(a, b, describe(c));
    taken += b.stats.instructions == 0;
    fixing += a.rows_written > 0;
    rows += a.rows_written;
    ++n;
  }
  for (const auto& e : module_of(kFixPtx).entries) inst += e.name.find("stream_k_fixup") != std::string::npos;
  std::printf("fixup: %d instances, %d cases (%d with fixups, %llu rows of 64 fixed up), %d taken\n", inst, n, fixing,
              static_cast<unsigned long long>(rows), taken);
  VCHECK(fixing >= 2 * inst);   // (every instance fixes up in at least two of its three shapes)
  VCHECK_EQ(inst, 21);
  VCHECK_EQ(taken, turbo_mode() ? n : 0);
}

VTEST(mma_same_bytes) {
  int taken = 0, n = 0, inst = 0;
  uint64_t stored = 0, finite = 0, fixup = 0;
  for (const MmaCase& c : mma_cases()) {
    const MmaOutcome a = run_mma(c, "0"), b = run_mma(c, nullptr);
    VCHECK(a.stats.instructions > 0);
    require_same(a, b, describe(c));
    taken += b.stats.instructions == 0;
    ++n;
    // what the cases hold: outputs stored (not the fill), finite ones, and fixup data / meta written
    for (uint64_t i = 0; i < a.dst_bytes; i += 4) {
      uint32_t u;
      std::memcpy(&u, a.out.data() + i, 4);
      stored += u != 0xA5A5A5A5u, finite += u != 0xA5A5A5A5u && (u & 0x7F800000u) != 0x7F800000u;
    }
    for (uint64_t i = a.dst_bytes; i < a.out.size(); i += 4) {
      uint32_t u;
      std::memcpy(&u, a.out.data() + i, 4);
      fixup += u != 0x5A5A5A5Au;
    }
  }
  for (const auto& e : module_of(kMmaPtx).entries) inst += e.name.find("flash_attn_ext_f16") != std::string::npos;
  std::printf("mma: %d instances, %d cases, %d taken; %llu outputs stored (%llu finite), %llu words of fixup data and meta\n", inst, n, taken,
              static_cast<unsigned long long>(stored), static_cast<unsigned long long>(finite), static_cast<unsigned long long>(fixup));
  VCHECK(finite > stored / 2 && fixup > 0);
  VCHECK_EQ(inst, 2);
  VCHECK_EQ(taken, turbo_mode() ? n : 0);
}

// THE ORDER PROBES: measure, in the interpreter (turbo's mma.sync), the order in which each instance sums the 64 products of a KQ entry
// and the 64 rows of a VKQ entry (kKqChain and kVkqChain in ptx_host_kernels_flash.inc must be these). As in 0046's probe: a pair of
// products +-L that cancel exactly, and small probe products that are absorbed when summed while the pair's first is in the sum and survive
// exactly when summed after both. So a probe's presence in the result says whether its k comes after both of the pair's.
//   KQ: K row 0 is 2^13 everywhere and row 1 zero, the mask hides rows 2 .. 63; column (pair r, group g) has Q = 2^12, -2^12 at k = 2r,
//       2r + 1 (products +-2^25, half an ulp 2) and 2^(b - 17) at k = 4g + b (products 2^(b - 4), b = 0..3). Its score s (0 .. 15/16) is
//       seen through the softmax (the output is P1 / (P0 + P1)), decoded by 16 calibration columns whose score is n/16 from one product.
//   VKQ: Q zero (every P the same, 0.5 as a half), two KV tiles split between two blocks so the first block's raw VKQ goes to the fixup
//       buffer: kv head h, column 8 p + g (pair r = 8 h + p): V = 2^10, -2^10 at rows 2r, 2r + 1 (products +-2^9, half an ulp 2^-15 in
//       f32) and 2^(b - 23) at row 8 g + b (products 2^(b - 24), b = 0..7: f16 subnormals, exact in the f16 accumulator).
// The chain is consistent if every pair is two neighbours and every column's later set is what the chain puts after its pair.
struct Chain {
  bool ok = true;
  int at[64];
};
Chain chain_from(const bool (&later)[32][64]) {
  Chain c;
  int pos[32];
  std::fill(c.at, c.at + 64, -1);
  for (int r = 0; r < 32; ++r) {
    int n = 0;
    for (int k = 0; k < 64; ++k) n += later[r][k];
    pos[r] = 62 - n;
    if (pos[r] < 0 || c.at[pos[r]] != -1) return c.ok = false, c;
    c.at[pos[r]] = 2 * r, c.at[pos[r] + 1] = 2 * r + 1;
  }
  for (int r = 0; r < 32; ++r)
    for (int k = 0; k < 64; ++k)
      if (k / 2 != r && later[r][k] != (pos[k / 2] > pos[r])) c.ok = false;
  return c;
}
void print_chain(const char* what, const Chain& c) {
  std::printf("  %s order: %s\n   ", what, c.ok ? "consistent" : "NOT consistent");
  for (int i = 0; i < 64; ++i) std::printf("%d%s", c.at[i], i % 32 == 31 ? "\n   " : " ");
  std::printf("\n");
}

Chain kq_order(int n1, int n2) {
  MmaCase c;
  c.n1 = n1, c.n2 = n2, c.ne01 = 64, c.ne02 = 10, c.ne12 = 5, c.ne11 = 64, c.scale = 1.0f, c.gx = static_cast<uint32_t>(c.ne02 / n2);
  const int64_t rows = 128;
  std::vector<uint32_t> q(uint64_t(c.ne01) * c.ne02 * 64, 0);
  std::vector<uint16_t> k(uint64_t(rows) * c.ne12 * 64, 0), v(k.size(), 0), m(uint64_t(c.ne01) * rows, 0xFC00u);
  for (int h = 0; h < c.ne12; ++h)
    for (int d = 0; d < 64; ++d) k[(0 * c.ne12 + h) * 64 + d] = 0x7000u /* 2^13 */, v[(1 * c.ne12 + h) * 64 + d] = 0x3C00u /* 1 */;
  for (int j = 0; j < c.ne01; ++j) m[j * rows + 0] = m[j * rows + 1] = 0;
  // column x = row * ne02 + head: probes 0 .. 511, calibration 512 .. 527
  const auto qcol = [&](int x) { return q.data() + uint64_t(x) * 64; };
  for (int x = 0; x < 512; ++x) {
    const int r = x / 16, g = x % 16;
    uint32_t* qq = qcol(x);
    qq[2 * r] = std::bit_cast<uint32_t>(4096.0f), qq[2 * r + 1] = std::bit_cast<uint32_t>(-4096.0f);
    for (int b = 0; b < 4; ++b)
      if (4 * g + b != 2 * r && 4 * g + b != 2 * r + 1) qq[4 * g + b] = std::bit_cast<uint32_t>(std::ldexp(1.0f, b - 17));
  }
  for (int n = 0; n < 16; ++n) qcol(512 + n)[5] = std::bit_cast<uint32_t>(std::ldexp(static_cast<float>(n), -17));
  c.q = &q, c.k = &k, c.v = &v, c.m = &m;
  const MmaOutcome o = run_mma(c, "0");
  const auto out = [&](int x) { uint32_t u; std::memcpy(&u, o.out.data() + uint64_t(x) * 256, 4); return u; };
  bool later[32][64] = {};
  Chain bad;
  bad.ok = false;
  for (int x = 0; x < 512; ++x) {
    int n = -1;
    for (int t = 0; t < 16; ++t)
      if (out(512 + t) == out(x)) n = t;
    if (n < 0) return bad;
    for (int b = 0; b < 4; ++b)
      if (n >> b & 1) later[x / 16][4 * (x % 16) + b] = true;
  }
  return chain_from(later);
}

Chain vkq_order(int n1, int n2) {
  MmaCase c;
  c.n1 = n1, c.n2 = n2, c.ne01 = 1, c.ne02 = 8, c.ne12 = 4, c.ne11 = 128, c.kv = 1 << 20, c.scale = 1.0f;
  c.gx = static_cast<uint32_t>(2 * (c.ne02 / n2));   // two blocks a tile: the first block's VKQ (KV tile 0) goes raw to the fixup buffer
  const int64_t rows = 192;
  std::vector<uint32_t> q(uint64_t(c.ne01) * c.ne02 * 64, 0);
  std::vector<uint16_t> k(uint64_t(rows) * c.ne12 * 64, 0), v(k.size(), 0), m(uint64_t(c.ne01) * rows, 0);
  for (int h = 0; h < 4; ++h)
    for (int p = 0; p < 8; ++p)
      for (int g = 0; g < 8; ++g) {
        const int r = 8 * h + p, d = 8 * p + g;
        const auto at = [&](int row) -> uint16_t& { return v[(uint64_t(row) * c.ne12 + h) * 64 + d]; };
        at(2 * r) = 0x6400u /* 2^10 */, at(2 * r + 1) = 0xE400u /* -2^10 */;
        for (int b = 0; b < 8; ++b)
          if (8 * g + b != 2 * r && 8 * g + b != 2 * r + 1) at(8 * g + b) = static_cast<uint16_t>(2u << b);   // the f16 subnormal 2^(b - 23)
      }
  // (P is 0.5: the products are 2^(b - 24), multiples of the smallest f16 subnormal, read back below in units of 2^-24)
  c.q = &q, c.k = &k, c.v = &v, c.m = &m;
  const MmaOutcome o = run_mma(c, "0");
  bool later[32][64] = {};
  Chain bad;
  bad.ok = false;
  for (int h = 0; h < 4; ++h) {
    // a block that ends inside its tile (blocks 2t) stores its raw VKQ at the fixup data: gx * 2 * 64 float2, then 64 * 32 float2 a block
    const int t = (h * 2) / n2;   // the tile (head group) of head 2h; with n2 = 1 head 2h, with n2 = 2 the head pair (2h, 2h + 1)
    const uint64_t at = o.dst_bytes + (uint64_t(c.gx) * 128 + uint64_t(2 * t) * 64 * 32) * 8;   // (column jc = 0: row 0, head 2h)
    for (int p = 0; p < 8; ++p)
      for (int g = 0; g < 8; ++g) {
        float f;
        std::memcpy(&f, o.out.data() + at + uint64_t(8 * p + g) * 4, 4);
        const double units = std::ldexp(static_cast<double>(f), 24);
        const long bits = std::lround(units);
        if (std::fabs(units - static_cast<double>(bits)) > 1e-6 || bits < 0 || bits > 255) return bad;
        for (int b = 0; b < 8; ++b)
          if (bits >> b & 1) later[8 * h + p][8 * g + b] = true;
      }
  }
  return chain_from(later);
}

VTEST(mma_order_probe) {
  if (!turbo_mode()) return;   // (the order is turbo's mma.sync: simple mode is the card's model and never takes the host path)
  for (const auto& in : {std::pair{64, 1}, std::pair{32, 2}}) {
    std::printf("  flash_attn_ext_f16<64, 64, %d, %d>\n", in.first, in.second);
    const Chain kq = kq_order(in.first, in.second), vkq = vkq_order(in.first, in.second);
    print_chain("KQ  (k)", kq);
    print_chain("VKQ (row)", vkq);
    VCHECK(kq.ok && vkq.ok);
    for (int i = 0; i < 64; ++i) VCHECK(kq.at[i] == i && vkq.at[i] == i);   // kKqChain, kVkqChain: in order
  }
}

VTEST(mma_output_inside_its_input_stays_in_the_interpreter) {
  setenv("VGPU_THREADS", "1", 1);   // (the blocks' order shows: one interpreter thread for both runs)
  MmaCase c;
  c.out_over_v = true, c.ne01 = 9, c.gx = 3;
  const MmaOutcome a = run_mma(c, "0"), b = run_mma(c, nullptr);
  unsetenv("VGPU_THREADS");
  VCHECK(b.stats.instructions > 0);
  require_same(a, b, "mma over its V");
}

VTEST(fixup_output_inside_its_input_stays_in_the_interpreter) {
  FixCase c;
  c.dst_over_fix = true, c.ne01 = 40, c.ne02 = 2;
  const Outcome a = run_fix(c, "0"), b = run_fix(c, nullptr);
  VCHECK(b.stats.instructions > 0);
  require_same(a, b, "fixup over its fixup buffer");
}

VTEST(one_host_thread_gives_the_same_bytes) {
  setenv("VGPU_THREADS", "1", 1);
  VecCase c;
  c.heads = 32, c.kv_heads = 8, c.ne11 = 1024, c.kv = 700, c.pb = 2, c.odd = 50;
  const Outcome one = run_vec(c, nullptr);
  unsetenv("VGPU_THREADS");
  require_same(run_vec(c, "0"), one, "vec one thread");
}

// The identity: a rebuild that renames registers and labels is the same kernel; a changed instruction is another.
std::string renumbered(std::string text) {
  // %rN becomes %r(N + 7) and the declared count %r<N> grows by 7; labels get another block number
  std::string out;
  const std::regex reg(R"(%r(<?)(\d+))");
  size_t last = 0;
  for (auto it = std::sregex_iterator(text.begin(), text.end(), reg); it != std::sregex_iterator(); ++it) {
    out.append(text, last, static_cast<size_t>(it->position()) - last);
    out += "%r" + (*it)[1].str() + std::to_string(std::stoll((*it)[2].str()) + 7);
    last = static_cast<size_t>(it->position() + it->length());
  }
  out.append(text, last, std::string::npos);
  return std::regex_replace(out, std::regex(R"(\$L__BB(\d+)_)"), "$$L__BB9$1_");
}

VTEST(renamed_registers_and_labels_are_the_same_kernel) {
  const std::string other = renumbered(kPtx);
  VCHECK(other != kPtx);
  for (const char* k : {kVec, kComb}) VCHECK_EQ(ptxk_test::canonical_print(entry(other, k)), ptxk_test::canonical_print(entry(kPtx, k)));
  {
    const std::string fother = renumbered(kFixPtx);
    FixCase f;
    const Outcome fa = run_fix(f, "0"), fb = run_fix(f, nullptr, fother);
    require_same(fa, fb, "fixup, renumbered build");
    VCHECK_EQ(fb.stats.instructions == 0, turbo_mode());
  }
  {
    const std::string mother = renumbered(kMmaPtx);
    for (const auto& in : {std::pair{64, 1}, std::pair{32, 2}}) {
      MmaCase m;
      m.n1 = in.first, m.n2 = in.second, m.ne02 = 4, m.ne12 = 2, m.seed = 5;
      const MmaOutcome ma = run_mma(m, "0"), mb = run_mma(m, nullptr, mother);
      require_same(ma, mb, "mma, renumbered build " + describe(m));
      VCHECK_EQ(mb.stats.instructions == 0, turbo_mode());
    }
  }
  VecCase c;
  const Outcome a = run_vec(c, "0"), b = run_vec(c, nullptr, other);
  require_same(a, b, "vec, renumbered build");
  VCHECK_EQ(b.stats.instructions == 0, turbo_mode());
}

VTEST(a_changed_kernel_stays_in_the_interpreter) {
  if (ptx_other()) return;   // (edits the sm_86 text by hand)
  // the vector kernel with the max offset ln 2 changed (in its first use) and the combine with its exponent's log2 e changed
  struct Change {
    const char* kernel;
    const char* from;
    const char* to;
  };
  const Change changes[] = {{kVec, "add.ftz.f32 %f204, %f203, 0f3F316F00;", "add.ftz.f32 %f204, %f203, 0f3F300000;"},
                            {kComb, "mul.ftz.f32 %f53, %f52, 0f3FB8AA3B;", "mul.ftz.f32 %f53, %f52, 0f3FB8AA3C;"}};
  {   // and a fixup instance with its -20 threshold changed
    const std::string name = fix_entry(32, 2);
    std::string text = kFixPtx;
    const size_t e = text.find(name);
    const size_t at = text.find("0fC1A00000", e);
    VCHECK(e != std::string::npos && at != std::string::npos);
    text.replace(at, 10, "0fC1A80000");
    VCHECK(ptxk_test::canonical_print(entry(text, name.c_str())) != ptxk_test::canonical_print(entry(kFixPtx, name.c_str())));
    FixCase c;
    c.n1 = 32, c.n2 = 2, c.ne02 = 6;
    VCHECK(run_fix(c, nullptr, text).stats.instructions > 0);
  }
  {   // and each mma instance with its max offset 0.6931 changed in one place
    for (const auto& in : {std::pair{64, 1}, std::pair{32, 2}}) {
      const std::string name = mma_entry(in.first, in.second);
      std::string text = kMmaPtx;
      const size_t e = text.find(name);
      const size_t at = text.find("0f3F316F00", e);
      VCHECK(e != std::string::npos && at != std::string::npos);
      text.replace(at, 10, "0f3F317000");
      VCHECK(ptxk_test::canonical_print(entry(text, name.c_str())) != ptxk_test::canonical_print(entry(kMmaPtx, name.c_str())));
      MmaCase c;
      c.n1 = in.first, c.n2 = in.second, c.ne02 = 4, c.ne12 = 2;
      VCHECK(run_mma(c, nullptr, text).stats.instructions > 0);
    }
  }
  for (const Change& ch : changes) {
    std::string text = kPtx;
    const size_t at = text.find(ch.from);
    VCHECK(at != std::string::npos);
    text.replace(at, std::strlen(ch.from), ch.to);
    VCHECK(ptxk_test::canonical_print(entry(text, ch.kernel)) != ptxk_test::canonical_print(entry(kPtx, ch.kernel)));
    const Outcome changed = ch.kernel == kVec ? run_vec({}, nullptr, text) : run_comb({}, nullptr, text);
    VCHECK(changed.stats.instructions > 0);   // not taken
  }
}

VTEST(an_output_inside_an_input_stays_in_the_interpreter) {
  setenv("VGPU_THREADS", "1", 1);
  VecCase c;
  c.out_over_k = true, c.pb = 1;
  const Outcome a = run_vec(c, "0"), b = run_vec(c, nullptr);
  unsetenv("VGPU_THREADS");
  VCHECK(b.stats.instructions > 0);
  require_same(a, b, "vec over its K");
}

VTEST(a_diagnostic_keeps_the_interpreter_and_force_overrides_it) {
  VecCase c;
  const Outcome plain = run_vec(c, "0");
  setenv("VGPU_COUNTERS", "1", 1);
  const Outcome with_diag = run_vec(c, nullptr), forced = run_vec(c, "force");
  unsetenv("VGPU_COUNTERS");
  VCHECK(with_diag.stats.instructions > 0);
  VCHECK_EQ(forced.stats.instructions == 0, turbo_mode());
  require_same(plain, with_diag, "diagnostic");
  require_same(plain, forced, "forced");
}

// The mma kernel's sums are turbo's: a VGPU_TC_EXACT the user set (the card's model kept) leaves it to the interpreter, even when forced.
VTEST(mma_under_the_cards_model_stays_in_the_interpreter) {
  MmaCase c;
  c.ne02 = 3, c.ne12 = 1, c.seed = 31;
  setenv("VGPU_TC_EXACT", "1", 1);
  vgpu::exec::tc86::refresh_exact();
  const MmaOutcome a = run_mma(c, "0"), b = run_mma(c, nullptr), f = run_mma(c, "force");
  unsetenv("VGPU_TC_EXACT");
  vgpu::exec::tc86::refresh_exact();
  VCHECK(b.stats.instructions > 0 && f.stats.instructions > 0);
  require_same(a, b, "mma, the card's model");
  require_same(a, f, "mma, the card's model, forced");
}

VTEST(the_first_launch_of_a_key_is_checked) {
  VecCase c;
  c.heads = 6, c.kv_heads = 2, c.ne11 = 768, c.pb = 3, c.seed = 77;   // a key no other test makes
  const Outcome plain = run_vec(c, "0");
  const Outcome first = run_vec(c, nullptr, kPtx, nullptr), second = run_vec(c, nullptr, kPtx, nullptr);
  require_same(plain, first, "checked");
  require_same(plain, second, "trusted");
  VCHECK(first.stats.instructions > 0);                     // the interpreter ran it, the host's bytes compared
  VCHECK_EQ(second.stats.instructions == 0, turbo_mode());  // then trusted
  int same = 0, different = 0;
  if (std::FILE* f = std::fopen(kLog.c_str(), "r")) {
    char line[512];
    while (std::fgets(line, sizeof line, f)) {
      same += std::strncmp(line, "check-same", 10) == 0;
      different += std::strncmp(line, "CHECK-DIFFERENT", 15) == 0;
    }
    std::fclose(f);
  }
  VCHECK_EQ(different, 0);
  VCHECK_EQ(same > 0, turbo_mode());
  // and VGPU_TURBO_PTX_KERNELS=check checks every launch
  for (const CombCase& k : comb_cases()) require_same(run_comb(k, "0"), run_comb(k, "check"), "combine check");
  for (const FixCase& k : fix_cases()) require_same(run_fix(k, "0"), run_fix(k, "check"), "fixup check " + describe(k));
  for (const MmaCase& k : mma_cases()) require_same(run_mma(k, "0"), run_mma(k, "check"), "mma check " + describe(k));
}

// Last: a mismatch turns the path off for the kernel's build, for the rest of the process.
VTEST(zz_mismatch_turns_the_path_off) {
  std::remove(kLog.c_str());
  if (!turbo_mode()) return;
  VecCase c;
  c.seed = 99, c.heads = 2, c.kv_heads = 1;
  const Outcome a = run_vec(c, "0");
  setenv("VGPU_TURBO_FLASH_TEST_FLIP", "1", 1);
  const Outcome b = run_vec(c, nullptr, kPtx, "1");   // checked: the interpreter's bytes stay, the difference is seen
  unsetenv("VGPU_TURBO_FLASH_TEST_FLIP");
  require_same(a, b, "flipped and checked");
  VCHECK(b.stats.instructions > 0);
  const Outcome d = run_vec(c, nullptr);   // trusted at once, but the build is off now
  require_same(a, d, "after the mismatch");
  VCHECK(d.stats.instructions > 0);
}

VTEST_MAIN
