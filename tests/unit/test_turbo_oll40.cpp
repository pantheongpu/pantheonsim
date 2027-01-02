// Round 38 (part K), patch 0228 (docs/cpuollama-r38.md): the K-quant kernels of Ollama run as host code under turbo
// (include/vgpu/exec/ptx_host_kernels_oll40.inc), against the PTX interpreter running the same kernels.
//
// The kernels are llama.cpp's (MIT licensed) as Ollama ships them, the entries of the libraries' sm_86 PTX unchanged:
// ggml_mmvq_kquant.ptx.inc (mul_mat_vec_q over Q8_0, Q4_K and Q6_K of v0.40.21's cuda_v13 library, over Q4_K of v0.21.0's, plain and
// fused; ggml_mmq_q4_k.ptx.inc and ggml_mmq_q6_k.ptx.inc: mul_mat_q's stream-k, tiled and fused forms and mul_mat_q_few;
// ggml_misc40.ptx.inc: the quantisers, rms_norm and gated_delta_net). Every case builds the buffers and the launch llama.cpp makes: weights of random bytes with random f16 scales (NaN, infinities,
// signed zeros and subnormals among them), a quantised vector of random bytes per channel, channels and samples with broadcast ratios, or
// expert ids, fused bias, gate, gate bias and every activation, and runs it twice: VGPU_TURBO_PTX_KERNELS=0 (the interpreter) and the default
// with the check off (VGPU_TURBO_OLL40_CHECK=0: under turbo the host code, taken; in simple mode the interpreter again, so the test is
// registered both ways, and under turbo also at the AVX2 and the scalar level). The stored bytes must be the same. Then the rules: a changed
// kernel, a diagnostic and an output over an input stay in the interpreter, an in-place fused sum is taken, a renumbered build is taken, the
// first launch of a shape is checked, VGPU_TURBO_PTX_KERNELS=check checks every launch, and (last, since it turns the path off) a host result
// made wrong on purpose is caught by the check.
//
// VGPU_PTXK_PRINT=<file.ptx>: print the canonical name and print of every entry of the file and exit (how the prints were made).
#include <algorithm>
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

#include <unistd.h>

#include "vgpu/error.hpp"
#include "vgpu/exec/launch.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/ptx/parser.hpp"
#include "vgpu/registry.hpp"
#include "vgpu/exec/oll40_card.hpp"
#include "vtest.hpp"
#include "ggml_ptx_arch.hpp"

namespace ptxk_test {
namespace ptx = vgpu::ptx;
#include "vgpu/exec/ptx_kernel_match.inc"
}  // namespace ptxk_test

using namespace vgpu;
using vgpu::exec::LaunchConfig;

namespace {

const char* kMmvqPtx =
#include VGPU_GGML_PTX(ggml_mmvq_kquant)
    ;
const char* kMmvqNPtx =   // (patch 0248: 2, 4 and 8 columns of y, and four rows a block)
#include VGPU_GGML_PTX(ggml_mmvqn40)
    ;
#ifdef VGPU_O40_MMVQ_SM75   // (test_turbo_oll40_sm75.cpp, patch 0248: v0.40.21's K-quant products with 64 threads a block, its attention, and only they)
constexpr bool kSm75 = true;
[[maybe_unused]] const char *kMmqQ4Ptx = "", *kMmqQ6Ptx = "", *kMiscPtx = "";
#define VGPU_O40_FLASH_N1 {2}
#else
constexpr bool kSm75 = false;
const char* kMmqQ4Ptx =
#include VGPU_GGML_PTX(ggml_mmq_q4_k)
    ;
const char* kMmqQ6Ptx =
#include VGPU_GGML_PTX(ggml_mmq_q6_k)
    ;
const char* kMiscPtx =
#include VGPU_GGML_PTX(ggml_misc40)
    ;
#define VGPU_O40_FLASH_N1 {2, 16}
#endif
const char* kFlashPtx =
#include VGPU_GGML_PTX(ggml_flash40)
    ;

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
const ptx::EntryFn& entry(const std::string& text, const std::string& part) {
  for (const auto& e : module_of(text).entries)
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
uint16_t half_value(Rng& r, uint32_t odd) {
  if (odd && r.next() % odd == 0) {
    static constexpr uint16_t kOdd[] = {0x7E00u, 0x7C01u, 0xFC00u, 0x7C00u, 0x0000u, 0x8000u, 0x0001u, 0x83FFu, 0x7BFFu, 0xFBFFu, 0x0400u, 0x8200u};
    return kOdd[r.next() % 12];
  }
  return static_cast<uint16_t>((r.next() & 0x83FFu) | ((8 + r.next() % 8) << 10));   // 2^-7 .. 2
}
uint32_t float_value(Rng& r, uint32_t odd) {
  if (odd && r.next() % odd == 0) {
    static constexpr uint32_t kOdd[] = {0x7FC00000u, 0xFFC00123u, 0x7F800000u, 0xFF800000u, 0x00000000u, 0x80000000u, 0x00000001u, 0x807FFFFFu, 0x7F7FFFFFu};
    return kOdd[r.next() % 9];
  }
  return std::bit_cast<uint32_t>(static_cast<float>(static_cast<int32_t>(r.next() % 20001) - 10000) / 1000.0f);
}
template <typename T>
std::vector<uint8_t> bytes_of(const T& v) {
  std::vector<uint8_t> b(sizeof v);
  std::memcpy(b.data(), &v, sizeof v);
  return b;
}
void fastdiv_values(uint32_t d, uint32_t (&v)[3]) {
  uint32_t L = 0;
  while (L < 32 && (uint32_t{1} << L) < d) ++L;
  v[0] = static_cast<uint32_t>((uint64_t{1} << 32) * ((uint64_t{1} << L) - d) / d + 1), v[1] = L, v[2] = d;
}

struct Outcome {
  std::vector<uint8_t> out;
  exec::LaunchStats stats;
};
void set_mode(const char* host_kernels, const char* check = "0") {
  if (host_kernels) setenv("VGPU_TURBO_PTX_KERNELS", host_kernels, 1);
  else unsetenv("VGPU_TURBO_PTX_KERNELS");
  if (check) setenv("VGPU_TURBO_OLL40_CHECK", check, 1);
  else unsetenv("VGPU_TURBO_OLL40_CHECK");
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

// ---- mul_mat_vec_q ----

uint32_t block_bytes(int type) { return type == 12 ? 144 : type == 14 ? 210 : 34; }
uint32_t block_cols(int type) { return type == 8 ? 32 : 256; }

struct MmvqCase {
  int type = 12;
  bool fused = false, v40 = true, b = false;   // b: the last template flag of v0.40.21's form
  uint32_t ncols = 512, rows = 5, chan_x = 1, chan_dst = 1, samples = 1;
  bool ids = false;
  bool bias = false, gate = false, gate_bias = false, pair = false;   // (fused) pair: the last channel is a second product
  bool in_place = false;   // the bias is the output buffer
  uint32_t op = 0;
  float clamp = 7.0f;
  uint32_t odd = 0;
  uint64_t seed = 1;
  bool out_over_x = false;
  uint32_t cols = 1;
  bool four = false;   // four rows a block
  uint32_t rows_more = 0;   // (four) the bound on the rows is larger than what is launched
  uint32_t pair_more = 0;   // (four) the second product's row count is another
};
std::string mmvq_entry(const MmvqCase& c) {
  std::string s = "mul_mat_vec_qIL9ggml_type" + std::to_string(c.type) + "ELi" + std::to_string(c.cols) + "ELb" + (c.fused ? "1" : "0") + "E";
  return s + (c.v40 ? std::string(c.four ? "Lb1ELb" : "Lb0ELb") + (c.b ? "1" : "0") + "EE" : "EvPKv");
}
std::string describe(const MmvqCase& c) {
  char b[320];
  std::snprintf(b, sizeof b,
                "mmvq<%d,%d>%s b=%d ncols=%u rows=%u chan=%u/%u samples=%u ids=%d bias=%d gate=%d gbias=%d pair=%d inplace=%d op=%u odd=%u cols=%u four=%d seed=%llu",
                c.type, c.fused, c.v40 ? "40" : "21", c.b, c.ncols, c.rows, c.chan_x, c.chan_dst, c.samples, c.ids, c.bias, c.gate, c.gate_bias, c.pair,
                c.in_place, c.op, c.odd, c.cols, c.four, static_cast<unsigned long long>(c.seed));
  return b;
}
std::vector<uint8_t> weights(Rng& r, int type, uint64_t blocks, uint32_t odd) {
  const uint32_t bs = block_bytes(type);
  std::vector<uint8_t> x(blocks * bs);
  for (auto& v : x) v = static_cast<uint8_t>(r.next());
  for (uint64_t i = 0; i < blocks; ++i) {
    const uint16_t h[2] = {half_value(r, odd), half_value(r, odd)};
    if (type == 12) std::memcpy(&x[i * bs], h, 4);
    else std::memcpy(&x[i * bs + (type == 14 ? 208 : 0)], h, 2);
  }
  return x;
}

Outcome run_mmvq(const MmvqCase& c, const char* host_kernels, const std::string& text = kMmvqPtx, const char* check = "0") {
  set_mode(host_kernels, check);
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 77};
  const uint32_t rb = c.ncols / block_cols(c.type), yb = c.ncols / 32 + 3;   // (y rows are padded)
  const uint32_t chan_y = c.ids ? 1 : c.chan_dst;
  const uint64_t xblocks = uint64_t{c.samples} * c.chan_x * c.rows * rb + 2, yblocks = uint64_t{c.samples} * chan_y * yb * c.cols + 8;
  const uint64_t nout = uint64_t{c.samples} * c.chan_dst * c.rows * c.cols;
  const uint32_t bs = block_bytes(c.type);
  std::vector<uint8_t> x = weights(r, c.type, xblocks, c.odd), g = weights(r, c.type, xblocks, c.odd), x2 = weights(r, c.type, xblocks, c.odd),
                       g2 = weights(r, c.type, xblocks, c.odd), y(yblocks * 36);
  for (auto& v : y) v = static_cast<uint8_t>(r.next() % 17 ? r.next() : 0x80);
  for (uint64_t i = 0; i < yblocks; ++i) {
    const uint16_t h = half_value(r, c.odd);
    std::memcpy(&y[i * 36], &h, 2);
  }
  std::vector<uint32_t> bias(nout + 64), gbias(nout + 64), ids(c.chan_dst + 8);
  for (auto& v : bias) v = float_value(r, c.odd);
  for (auto& v : gbias) v = float_value(r, c.odd);
  for (auto& v : ids) v = r.next() % c.chan_x;
  MemoryManager mem{1ull << 28};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  const auto put = [&](const void* p, uint64_t n) { const uint64_t a = mem.alloc(n + 64); mem.write(a, p, n); return a; };
  const uint64_t px = put(x.data(), x.size()), pg = put(g.data(), g.size()), px2 = put(x2.data(), x2.size()), pg2 = put(g2.data(), g2.size());
  const uint64_t py = put(y.data(), y.size()), pb = put(bias.data(), bias.size() * 4), pgb = put(gbias.data(), gbias.size() * 4);
  const uint64_t pids = put(ids.data(), ids.size() * 4);
  std::vector<uint8_t> fill(nout * 4 + 64, 0xA5);
  const uint64_t pd = c.out_over_x ? px + 4 * ((bs * rb + 7) / 4) : c.in_place ? pb : put(fill.data(), fill.size());
  const uint64_t pd2 = put(fill.data(), fill.size());
  std::vector<uint8_t> fusion(c.v40 ? 80 : 32, 0);
  if (c.fused) {
    const auto f = [&](size_t at, auto v) { std::memcpy(fusion.data() + at, &v, sizeof v); };
    f(0, uint64_t{c.bias ? pb : 0}), f(8, uint64_t{c.gate ? pg : 0}), f(16, uint64_t{c.gate_bias ? pgb : 0});
    if (c.v40) {
      f(40, c.op), f(44, c.clamp);
      if (c.pair) f(48, px2), f(56, uint64_t{c.gate ? pg2 : 0}), f(64, pd2), f(72, c.rows + c.pair_more);
    } else {
      f(24, c.op);
    }
  }
  uint32_t nchan_y[3], chan_ratio[3], sample_ratio[3];
  fastdiv_values(chan_y, nchan_y);
  fastdiv_values(c.ids ? 1 : c.chan_dst / c.chan_x, chan_ratio);
  fastdiv_values(1, sample_ratio);
  std::vector<std::vector<uint8_t>> args = {
      bytes_of(px), bytes_of(py), bytes_of(uint64_t{c.ids ? pids : 0}), fusion, bytes_of(pd), bytes_of(c.ncols), bytes_of(nchan_y), bytes_of(rb),
      bytes_of(yb), bytes_of(c.rows + c.rows_more), bytes_of(chan_ratio), bytes_of(c.rows * rb), bytes_of(yb), bytes_of(c.rows), bytes_of(sample_ratio),
      bytes_of(c.chan_x * c.rows * rb), bytes_of(chan_y * yb), bytes_of(c.chan_dst * c.rows)};
  if (c.v40) args.push_back(bytes_of(uint32_t{1}));
  LaunchConfig cfg;
  cfg.grid = {c.cols > 1 ? (c.rows + 1) / 2 : c.four ? c.rows / (entry(text, mmvq_entry(c)).max_ntid[0] == 64 ? 2 : 4) : c.rows, c.chan_dst, c.samples};
  cfg.block = {32, (c.cols == 1 && (c.four ? entry(text, mmvq_entry(c)).max_ntid[0] == 64 : kSm75)) || c.cols == 8 ? 2u : 4u, 1};
  Outcome o;
  o.stats = exec::launch(entry(text, mmvq_entry(c)), cfg, args, mem, prof);
  const uint64_t n = nout * 4 + 64;
  o.out.resize(2 * n);
  mem.read(pd, o.out.data(), n);
  mem.read(pd2, o.out.data() + n, n);
  return o;
}

std::vector<MmvqCase> mmvq_cases() {
  std::vector<MmvqCase> v;
  uint64_t seed = 1;
  for (int type : {8, 12, 14})
    for (int form = 0; form < 3; ++form) {   // v0.40.21 (last flag 0, 1), v0.21.0
      if (kSm75 && (type == 8 || form == 2)) continue;
      if (form == 2 && type != 12) continue;   // (v0.21.0's Q8_0 is 0031's test; its Q6_K form is not taken)
      MmvqCase base;
      base.type = type, base.v40 = form < 2, base.b = form == 1;
      const uint32_t unit = block_cols(type);
      for (uint32_t blocks : {1u, 2u, 7u, 8u, 9u, 16u, 33u, 40u})
        for (uint32_t odd : {0u, 60u}) {
          MmvqCase c = base;
          c.ncols = blocks * unit, c.rows = 1 + blocks % 5 * 9, c.odd = odd, c.seed = ++seed;
          v.push_back(c);
          c.fused = true, c.bias = blocks & 1, c.gate = true, c.gate_bias = blocks & 2, c.op = blocks % 4, c.seed = ++seed;
          v.push_back(c);
        }
      // channels, samples, broadcast, experts, a ragged width
      MmvqCase c = base;
      c.rows = 40, c.ncols = 3 * unit, c.chan_x = 2, c.chan_dst = 6, c.samples = 2, c.seed = ++seed;
      v.push_back(c);
      c.chan_x = 5, c.chan_dst = 3, c.ids = true, c.samples = 1, c.odd = 200, c.seed = ++seed;
      v.push_back(c);
      c.fused = c.bias = true, c.seed = ++seed;
      v.push_back(c);
      c = base, c.ncols = 2 * unit + 32, c.seed = ++seed;
      v.push_back(c);
      c = base, c.ncols = 0, c.seed = ++seed;
      v.push_back(c);
      // every activation, with and without odd values; the in-place sum
      for (uint32_t op : {0u, 1u, 2u, 3u, 6u, 9u})
        for (uint32_t odd : {0u, 25u}) {
          c = base, c.fused = c.gate = c.bias = c.gate_bias = true, c.op = op, c.odd = odd, c.rows = 200, c.ncols = 4 * unit, c.clamp = 1.5f;
          c.seed = ++seed;
          v.push_back(c);
        }
      c = base, c.fused = c.bias = c.in_place = true, c.rows = 70, c.seed = ++seed;
      v.push_back(c);
      if (c.v40) {   // the pair: a second matrix, gate and result as the last channel
        c = base, c.fused = c.pair = true, c.chan_dst = 2, c.chan_x = 1, c.rows = 50, c.seed = ++seed;
        v.push_back(c);
        c.gate = c.bias = true, c.op = 2, c.seed = ++seed;
        v.push_back(c);
      }
    }
  return v;
}

// ---- mul_mat_q ----

struct MmqCase {
  int type = 12;
  uint32_t X = 8;
  bool fused = false, tiled = false;
  uint32_t ncb = 2, rows = 256, cols = 20, chan_x = 1, chan_y = 1, samples = 1, blocks = 7;   // blocks: the stream-k grid
  uint32_t op = 0;
  float clamp = 1.5f;
  uint32_t odd = 0;
  bool tiny = false;   // y scales near the smallest normal number (Q6_K's are f32)
  bool out_over_x = false;
  uint64_t seed = 1;
  bool experts = false;   // (patch 0248) tiles of experts chan_x, columns by id
};
std::string mmq_entry(const MmqCase& c) {
  return "9mul_mat_qIL9ggml_type" + std::to_string(c.type) + "ELi" + std::to_string(c.X) + "ELb0EL9ggml_prec30ELb" + (c.fused ? "1" : "0") + "ELb" +
         (c.tiled ? "1" : "0") + "EE";
}
std::string describe(const MmqCase& c) {
  char b[256];
  std::snprintf(b, sizeof b, "mmq<%d,%u,%d,%d> ncb=%u rows=%u cols=%u chan=%u/%u samples=%u blocks=%u op=%u odd=%u tiny=%d seed=%llu", c.type, c.X, c.fused,
                c.tiled, c.ncb, c.rows, c.cols, c.chan_x, c.chan_y, c.samples, c.blocks, c.op, c.odd, c.tiny, static_cast<unsigned long long>(c.seed));
  return b;
}
void y_header(Rng& r, int type, uint32_t odd, bool tiny, uint8_t* to) {   // one sub-block's 4 bytes
  if (type == 12) {
    const uint16_t h[2] = {half_value(r, odd), half_value(r, odd)};
    std::memcpy(to, h, 4);
  } else {
    uint32_t f = float_value(r, odd);
    if (tiny && r.next() % 3 == 0) f = (f & 0x807FFFFFu) | ((1 + r.next() % 40) << 23);
    std::memcpy(to, &f, 4);
  }
}
Outcome run_mmq(const MmqCase& c, const char* host_kernels, const char* check = "0", const std::string* other = nullptr) {
  set_mode(host_kernels, check);
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 7};
  const std::string text = other ? *other : c.type == 12 ? kMmqQ4Ptx : kMmqQ6Ptx;
  std::vector<std::array<int32_t, 4>> spec;   // {expert, lo, hi, 0}: each expert's columns in tiles of at most X
  for (uint32_t e = 0, lo = 0; c.experts && lo < c.cols; ++e)
    for (uint32_t left = e + 1 == c.chan_x ? c.cols - lo : std::min(c.cols - lo, 1 + r.next() % (2 * c.cols / c.chan_x)); left;) {
      const uint32_t k = std::min(left, c.X);
      spec.push_back({static_cast<int32_t>(e), static_cast<int32_t>(lo), static_cast<int32_t>(lo + k), 0}), lo += k, left -= k;
      if (c.seed & 1) spec.push_back({static_cast<int32_t>(e), static_cast<int32_t>(lo), static_cast<int32_t>(lo), 0});   // (an empty tile)
    }
  std::vector<int32_t> ids(c.cols + 128);
  for (uint32_t i = 0; i < c.cols; ++i) ids[i] = static_cast<int32_t>(i);
  for (uint32_t i = c.cols; c.experts && i-- > 1;) std::swap(ids[i], ids[r.next() % (i + 1)]);
  const uint32_t ntx = c.experts ? static_cast<uint32_t>(spec.size()) : (c.cols + c.X - 1) / c.X, ycols = c.experts ? c.cols + c.X : ntx * c.X, chan_words = c.ncb * 2 * ycols * 36;
  const uint64_t xb = uint64_t{c.samples} * c.chan_x * c.rows * c.ncb, yw = uint64_t{c.samples} * c.chan_y * chan_words;
  const std::vector<uint8_t> x = weights(r, c.type, xb + 1, c.odd), g = weights(r, c.type, xb + 1, c.odd);
  std::vector<uint8_t> y(yw * 4 + 144 * 32);   // (the kernel loads a little past a narrow tile; llama.cpp pads the buffer)
  for (uint64_t at = 0; at + 144 <= y.size(); at += 144) {
    for (uint32_t s = 0; s < 4; ++s) y_header(r, c.type, c.odd, c.tiny, &y[at + 4 * s]);
    for (uint32_t i = 0; i < 128; ++i) y[at + 16 + i] = static_cast<uint8_t>(r.next() % 9 ? r.next() : r.next() & 1 ? 0x80 : 0x7F);
  }
  MemoryManager mem{1ull << 29};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  const auto put = [&](const void* p, uint64_t n) { const uint64_t a = mem.alloc(n + 256); mem.write(a, p, n); return a; };
  const uint64_t px = put(x.data(), x.size()), pg = put(g.data(), g.size()), py = put(y.data(), y.size());
  const uint64_t nout = uint64_t{c.samples} * c.chan_y * c.cols * c.rows, nfix = c.fused || c.tiled ? 0 : uint64_t{c.blocks} * c.X * 128;
  const uint64_t pids = c.experts ? put(ids.data(), ids.size() * 4) : 0, pspec = c.experts ? put(spec.data(), spec.size() * 16) : 0;
  const std::vector<uint8_t> fill((nout + nfix) * 4 + 256, 0xA5);
  const uint64_t pd = c.out_over_x ? px + 64 : put(fill.data(), nout * 4 + 64), pf = put(fill.data(), nfix * 4 + 64);
  uint32_t ncb[3], cr[3], nwt[3], sr[3], nzt[3], ftx[3];
  fastdiv_values(c.ncb, ncb), fastdiv_values(c.experts ? 1 : c.chan_y / c.chan_x, cr), fastdiv_values(c.chan_y, nwt), fastdiv_values(1, sr);
  fastdiv_values(c.samples, nzt), fastdiv_values(ntx, ftx);
  const auto i32 = [](uint64_t v) { return bytes_of(static_cast<int32_t>(v)); };
  const uint64_t none = 0;
  const std::vector<std::vector<uint8_t>> args = {
      bytes_of(px), bytes_of(c.fused ? pg : none), bytes_of(py), bytes_of(pids), bytes_of(pspec), bytes_of(pd), bytes_of(nfix ? pf : none), bytes_of(none),
      bytes_of(c.op), bytes_of(c.clamp), bytes_of(none), bytes_of(none), bytes_of(ncb), i32(c.rows), i32(c.cols), i32(c.ncb), i32(ycols), i32(c.rows),
      bytes_of(cr), bytes_of(nwt), i32(uint64_t{c.rows} * c.ncb), i32(chan_words), i32(uint64_t{c.rows} * c.cols), bytes_of(sr), bytes_of(nzt),
      i32(uint64_t{c.chan_x} * c.rows * c.ncb), i32(uint64_t{c.chan_y} * chan_words), i32(uint64_t{c.chan_y} * c.cols * c.rows), bytes_of(ftx)};
  LaunchConfig cfg;
  if (c.fused || c.tiled) cfg.grid = {ntx, c.rows / (c.fused ? 64 : 128), c.chan_y * c.samples};
  else cfg.grid = {c.blocks, 1, 1};
  cfg.block = {32, 8, 1};
  cfg.shared_bytes = c.X * 4 + 128 * 76 * 4 + (c.X * 144 + 1023) / 1024 * 1024;
  Outcome o;
  o.stats = exec::launch(entry(text, mmq_entry(c)), cfg, args, mem, prof);
  o.out.resize((nout + nfix) * 4 + 128);
  mem.read(pd, o.out.data(), nout * 4 + 64);
  mem.read(pf, o.out.data() + nout * 4 + 64, nfix * 4 + 64);
  return o;
}
void mmq_both(const MmqCase& c, int& n, const std::string* text = nullptr) {
  const Outcome a = run_mmq(c, "0", "0", text), b = run_mmq(c, nullptr, "0", text);
  VCHECK(a.stats.instructions > 0);
  require_same(a, b, describe(c));
  if ((b.stats.instructions == 0) != turbo_mode()) throw vtest::Failure((turbo_mode() ? "not taken: " : "taken in simple mode: ") + describe(c));
  ++n;
}
std::vector<MmqCase> mmq_cases() {
  std::vector<MmqCase> v;
  uint64_t seed = 100;
  for (int type : {12, 14}) {
    MmqCase base;
    base.type = type;
    // stream-k: tiles that divide among the blocks and tiles that do not, more blocks than superblocks, channels and samples
    for (uint32_t blocks : {1u, 3u, 7u, 40u})
      for (uint32_t odd : {0u, 100u}) {
        MmqCase c = base;
        c.blocks = blocks, c.odd = odd, c.ncb = 1 + blocks % 4, c.cols = 5 + blocks % 17, c.seed = ++seed;
        v.push_back(c);
      }
    MmqCase c = base;
    c.chan_x = 2, c.chan_y = 4, c.samples = 2, c.blocks = 11, c.rows = 128, c.seed = ++seed;
    v.push_back(c);
    c = base, c.tiny = true, c.odd = 50, c.seed = ++seed;
    v.push_back(c);
    // tiled
    for (uint32_t X : {8u, 32u}) {
      c = base, c.tiled = true, c.X = X, c.ncb = 3, c.cols = X + 3, c.seed = ++seed;
      v.push_back(c);
      c.odd = 100, c.chan_x = 1, c.chan_y = 2, c.samples = 2, c.rows = 128, c.seed = ++seed;
      v.push_back(c);
    }
    // the fused pair, every activation
    for (uint32_t op : {0u, 1u, 2u, 3u, 6u, 9u}) {
      c = base, c.fused = true, c.op = op, c.odd = op & 1 ? 40 : 0, c.rows = 128, c.cols = 11, c.seed = ++seed;
      v.push_back(c);
    }
    c = base, c.fused = true, c.op = 2, c.chan_x = 1, c.chan_y = 3, c.samples = 2, c.rows = 64, c.odd = 60, c.seed = ++seed;
    v.push_back(c);
    // (patch 0248) experts: stream-k, tiled, fused
    for (uint32_t blocks : {1u, 7u, 40u})
      for (uint32_t odd : {0u, 100u}) {
        c = base, c.experts = true, c.chan_x = 3 + blocks % 5, c.cols = 24, c.ncb = 2, c.blocks = blocks, c.odd = odd, c.seed = ++seed;
        v.push_back(c);
      }
    c = base, c.experts = c.tiled = true, c.chan_x = 6, c.cols = 30, c.rows = 128, c.seed = ++seed;
    v.push_back(c);
    c.X = 32, c.cols = 70, c.seed = ++seed;
    v.push_back(c);
    for (uint32_t op : {1u, 2u}) {
      c = base, c.experts = c.fused = true, c.op = op, c.chan_x = 9, c.cols = 40, c.rows = 128, c.odd = op * 30, c.seed = ++seed;
      v.push_back(c);
    }
  }
  return v;
}

// ---- mul_mat_q_few ----

struct FewCase {
  int type = 12;
  uint32_t ncb = 10, rows = 37, cols = 8, chan_x = 1, chan_y = 1, samples = 1, odd = 0;
  bool tiny = false, out_over_x = false;
  uint64_t seed = 1;
};
std::string describe(const FewCase& c) {
  char b[200];
  std::snprintf(b, sizeof b, "few<%d> ncb=%u rows=%u cols=%u chan=%u/%u samples=%u odd=%u tiny=%d seed=%llu", c.type, c.ncb, c.rows, c.cols, c.chan_x, c.chan_y,
                c.samples, c.odd, c.tiny, static_cast<unsigned long long>(c.seed));
  return b;
}
Outcome run_few(const FewCase& c, const char* host_kernels, const char* check = "0", const std::string* other = nullptr) {
  set_mode(host_kernels, check);
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 7};
  const std::string text = other ? *other : c.type == 12 ? kMmqQ4Ptx : kMmqQ6Ptx;
  const uint32_t bs = block_bytes(c.type);
  const uint64_t row = uint64_t{c.ncb} * bs, planes = uint64_t{c.samples} * c.chan_y;
  const std::vector<uint8_t> x = weights(r, c.type, uint64_t{c.samples} * c.chan_x * c.rows * c.ncb + 1, c.odd);
  std::vector<uint8_t> y(planes * c.ncb * 2304);
  for (uint64_t at = 0; at < y.size(); at += 2304) {
    for (uint32_t i = 0; i < 2048; ++i) y[at + i] = static_cast<uint8_t>(r.next() % 9 ? r.next() : r.next() & 1 ? 0x80 : 0x7F);
    for (uint32_t i = 0; i < 64; ++i) y_header(r, c.type, c.odd, c.tiny, &y[at + 2048 + 4 * i]);
  }
  MemoryManager mem{1ull << 28};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  const auto put = [&](const void* p, uint64_t n) { const uint64_t a = mem.alloc(n + 256); mem.write(a, p, n); return a; };
  const uint64_t px = put(x.data(), x.size()), py = put(y.data(), y.size()), nout = planes * c.cols * c.rows;
  const std::vector<uint8_t> fill(nout * 4 + 64, 0xA5);
  const uint64_t pd = c.out_over_x ? px + 64 : put(fill.data(), fill.size()), none = 0;
  const auto i32 = [](uint64_t v) { return bytes_of(static_cast<int32_t>(v)); };
  const std::vector<std::vector<uint8_t>> args = {
      bytes_of(px), bytes_of(py), bytes_of(none), bytes_of(none), bytes_of(pd), i32(c.ncb), i32(c.rows), i32(c.cols), bytes_of(row), i32(c.rows),
      i32(c.chan_y / c.chan_x), bytes_of(uint64_t{c.rows} * row), i32(uint64_t{c.rows} * c.cols), i32(1), bytes_of(uint64_t{c.chan_x} * c.rows * row),
      i32(uint64_t{c.chan_y} * c.rows * c.cols), bytes_of(uint8_t{0}), bytes_of(none)};
  LaunchConfig cfg;
  cfg.grid = {(c.rows + 15) / 16, c.chan_y, c.samples};
  cfg.block = {32, 4, 1};
  cfg.shared_bytes = c.type == 12 ? 4 * 9216 : 4 * 11520;
  Outcome o;
  o.stats = exec::launch(entry(text, "mul_mat_q_fewIL9ggml_type" + std::to_string(c.type) + "E"), cfg, args, mem, prof);
  o.out.resize(nout * 4 + 64);
  mem.read(pd, o.out.data(), o.out.size());
  return o;
}

// The kernels around the products (ptx_host_kernels_oll40_misc.inc): buffers of floats, the launches ggml makes.
enum Misc { kQ81, kQmmq0, kQmmq1, kRms, kDelta, kMiscKinds };
const char* misc_entry(int k) {
  static const char* const n[] = {"13quantize_q8_1If", "ds_layout0E", "ds_layout1E", "12rms_norm_f32If", "20gated_delta_net_cudaI"};
  return n[k];
}
struct MiscCase {
  int kind = kQ81;
  uint32_t n = 256, rows = 3, planes = 1, tokens = 1;
  int values = 0;   // 0: ordinary; 1: halves (ties of the rounding); 2: NaN, infinities, zeros, subnormals among them; 3: tiny; 4: huge
  bool ids = false, in_place = false, overlap = false;
  uint64_t seed = 1;
};
std::string describe(const MiscCase& c) {
  return std::string(misc_entry(c.kind)) + " n=" + std::to_string(c.n) + " rows=" + std::to_string(c.rows) + " planes=" + std::to_string(c.planes) + " tokens=" +
         std::to_string(c.tokens) + " values=" + std::to_string(c.values) + (c.ids ? " ids" : "") + (c.in_place ? " in place" : "") + (c.overlap ? " overlapping" : "");
}
std::vector<float> floats(Rng& r, uint64_t n, int values) {
  std::vector<float> v(n);
  for (uint64_t i = 0; i < n; ++i) {
    const float u = static_cast<float>(static_cast<int64_t>(r.next() % 2000001) - 1000000) * 1e-6f;
    v[i] = values == 1 ? static_cast<float>(static_cast<int64_t>(r.next() % 509) - 254) * 0.5f : values == 3 ? u * 0x1p-124f : values == 4 ? u * 0x1p126f : u * 3.0f;
    if (values == 1 && i % 32 == 7) v[i] = r.next() & 1 ? 127.0f : -127.0f;
    if (values == 2 && r.next() % 90 == 0) {
      static const uint32_t odd[] = {0x7FC00000u, 0xFFC12345u, 0x7F800000u, 0xFF800000u, 0x80000000u, 0u, 0x00000123u, 0x807FFFFFu, 0x7F7FFFFFu, 0x00800000u};
      v[i] = std::bit_cast<float>(odd[r.next() % 10]);
    }
    if (values == 2 && i / 32 % 5 == 3) v[i] = i & 1 ? 0.0f : -0.0f;   // (a block of zeros)
  }
  return v;
}
Outcome run_misc(const MiscCase& c, const char* host_kernels, const char* check = "0", const std::string* other = nullptr) {
  set_mode(host_kernels, check);
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 11};
  MemoryManager mem{1ull << 28};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  const auto put = [&](const void* p, uint64_t n) { const uint64_t a = mem.alloc(n + 256); mem.write(a, p, n); return a; };
  const auto putf = [&](uint64_t n, int values) { const std::vector<float> v = floats(r, n, values); return put(v.data(), n * 4); };
  const auto i64 = [](uint64_t v) { return bytes_of(v); };
  const auto i32 = [](uint64_t v) { return bytes_of(static_cast<int32_t>(v)); };
  const auto f32 = [](float v) { return bytes_of(v); };
  const auto u3 = [](uint32_t a, uint32_t b, uint32_t d) { return bytes_of(std::array<uint32_t, 3>{a, b, d}); };
  // (llama.cpp's init_fastdiv_values: n / d = (mulhi(n, m) + n) >> s)
  const auto fast = [&](uint32_t d) {
    uint32_t s = 0;
    while ((uint64_t{1} << s) < d) ++s;
    return u3(static_cast<uint32_t>((uint64_t{1} << 32) * ((uint64_t{1} << s) - d) / d + 1), s, d);
  };
  const uint64_t none = 0, total = uint64_t{c.n} * c.rows * c.planes;
  LaunchConfig cfg;
  std::vector<std::vector<uint8_t>> args;
  uint64_t out = 0, nout = 0, extra = 0, nextra = 0;
  if (c.kind == kQ81) {
    const uint32_t pad = (c.n + 31) / 32 * 32, stride = c.n + 5;
    const uint64_t x = putf(uint64_t{stride} * c.rows * c.planes, c.values);
    nout = uint64_t{pad} / 32 * 36 * c.rows * c.planes;
    out = c.overlap ? x : mem.alloc(nout + 256);
    args = {i64(x), i64(out), i64(c.n), i64(stride), i64(uint64_t{stride} * c.rows), i64(total * 2), i64(pad), i32(c.rows), fast(c.planes)};
    cfg.grid = {(pad + 255) / 256, c.rows, c.planes}, cfg.block = {256, 1, 1};
  } else if (c.kind == kQmmq0 || c.kind == kQmmq1) {
    const uint32_t pad = (c.n + 255) / 256 * 256, stride = (c.n + 11) / 4 * 4;   // (rows of 16-byte vectors)
    const uint64_t x = putf(uint64_t{stride} * c.rows * c.planes, c.values);
    std::vector<int32_t> ids(c.rows);
    for (uint32_t i = 0; i < c.rows; ++i) ids[i] = static_cast<int32_t>((i * 7 + 1) % c.rows);
    nout = uint64_t{(pad + 511) / 512} * 4 * 144 * c.rows * c.planes;   // (a plane is as long as the grid covers)
    out = c.overlap ? x : mem.alloc(nout + 256);
    args = {i64(x), i64(c.ids ? put(ids.data(), 4 * ids.size()) : none), i64(out), i64(c.n), i64(stride), i64(uint64_t{stride} * c.rows), i64(total * 2), i64(pad), i32(c.rows), i32(c.planes), i32(0)};
    cfg.block = {128, 1, 1}, cfg.grid = {c.rows, pad / 512 + (pad % 512 != 0), c.planes};
  } else if (c.kind == kRms) {
    const uint64_t x = putf(total, c.values), w = putf(c.n, c.values == 2 ? 2 : 0);
    nout = total * 4;
    out = c.in_place ? x : c.overlap ? x + 16 : mem.alloc(nout + 256);
    args = {i64(x), i64(out), i32(c.n), i32(c.rows), i32(c.planes), i64(c.n), i64(c.n), i64(uint64_t{c.n} * c.rows), f32(1e-6f), i64(w), i64(c.n), i64(c.n), i64(c.n),
            fast(c.n), fast(1), fast(1), fast(1), i64(0), i64(0), i64(0), i64(0), fast(1), fast(1), fast(1), fast(1), f32(0)};
    cfg.block = {1024, 1, 1}, cfg.grid = {1, c.rows, c.planes};
    cfg.shared_bytes = 128;
  } else {
    // rows = heads, planes = sequences; the state 128 x 128 a head
    const uint64_t H = c.rows, S = c.planes, T = c.tokens, D = 128;
    const uint64_t q = putf(D * H * T * S, c.values), k = putf(D * H * T * S, c.values), v = putf(D * H * T * S, c.values), g = putf(H * T * S, 0), b = putf(H * T * S, 0),
                   s = putf(D * D * H * S, c.values);
    nout = D * H * T * S * 4, nextra = D * D * H * S * 4;
    out = c.overlap ? k : mem.alloc(nout + 256), extra = c.in_place ? s : mem.alloc(nextra + 256);
    const std::vector<uint8_t> replay(208, 0);
    args = {i64(q), i64(k), i64(v), i64(g), i64(b), i64(s), i64(out), i64(extra), i64(H), i64(T), i64(S), i64(D), i64(D * H), i64(D * H * T), i64(D), i64(D * H), i64(D * H * T),
            i64(1), i64(H), i64(H * T), fast(static_cast<uint32_t>(H)), fast(1), f32(0.0884f), i64(D), i32(0), replay};
    cfg.block = {32, 4, 1}, cfg.grid = {c.rows, c.planes, 8};
  }
  Outcome o;
  o.stats = exec::launch(entry(other ? *other : std::string(kMiscPtx), misc_entry(c.kind)), cfg, args, mem, prof);
  o.out.resize(nout + nextra);
  mem.read(out, o.out.data(), nout);
  if (nextra) mem.read(extra, o.out.data() + nout, nextra);
  return o;
}
std::vector<MiscCase> misc_cases() {
  std::vector<MiscCase> v;
  uint64_t seed = 0;
  const auto add = [&](MiscCase c) { c.seed = ++seed; v.push_back(c); };
  for (int values = 0; values < 5; ++values) {
    for (int kind : {kQ81, kQmmq0, kQmmq1}) {
      add({kind, 2048, 1, 1, 1, values});
      add({kind, 1000, 7, 2, 1, values});
      add({kind, 96, 37, 3, 1, values, kind != kQ81});
    }
    for (uint32_t n : {32u, 512u, 2560u, 4096u}) add({kRms, n, n > 600 ? 9u : 3u, n == 512 ? 2u : 1u, 1, values, false, false});
    add({kRms, 1024, 1, 1, 1, values, false, true});
    add({kDelta, 128, 3, 1, 1, values, false, true});
    add({kDelta, 128, 5, 2, 7, values, false, false});
  }
  return v;
}

// flash_attn_ext_f16<D, D, n1, 4> (ptx_host_kernels_oll40_flash.inc): Q floats, K and V halves with the heads side by side, the mask, the launch
// ggml_cuda_flash_attn_ext makes, on a grid that cuts the columns.
struct FlashCase {
  int D = 128, n1 = 2;
  uint32_t ne01 = 1, heads = 8, kvheads = 2, samples = 1, kv = 128, grid = 5;
  uint32_t mask_heads = 1;
  bool kvmax = false, odd = false, out_over_v = false, cells = false;
  uint64_t seed = 1;
};
std::string describe(const FlashCase& c) {
  return "flash<" + std::to_string(c.D) + "," + std::to_string(c.n1) + "> rows=" + std::to_string(c.ne01) + " heads=" + std::to_string(c.heads) + "/" + std::to_string(c.kvheads) +
         " samples=" + std::to_string(c.samples) + " kv=" + std::to_string(c.kv) + " grid=" + std::to_string(c.grid) + " mask heads=" + std::to_string(c.mask_heads) +
         (c.kvmax ? " kvmax" : "") + (c.odd ? " odd" : "");
}
int flash_nb(int D, int n1) { return D == 256 ? (n1 <= 4 ? 64 : 32) : n1 == 2 ? 128 : 64; }
Outcome run_flash(const FlashCase& c, const char* host_kernels, const char* check = "0", const std::string* other = nullptr) {
  set_mode(host_kernels, check);
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 13};
  MemoryManager mem{1ull << 28};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  const auto put = [&](const void* p, uint64_t n) { const uint64_t a = mem.alloc(n + 256); mem.write(a, p, n); return a; };
  const auto i32 = [](uint64_t v) { return bytes_of(static_cast<int32_t>(v)); };
  const auto i64 = [](uint64_t v) { return bytes_of(v); };
  const auto u = [&] { return static_cast<float>(static_cast<int64_t>(r.next() % 2000001) - 1000000) * 1e-6f; };
  const auto half = [&](float scale) {   // a random half of about that size
    const uint32_t f = std::bit_cast<uint32_t>(u() * scale), e = (f >> 23) & 255;
    return static_cast<uint16_t>(((f >> 16) & 0x8000) | (e < 113 ? 0 : ((e - 112) << 10) | ((f >> 13) & 1023)));
  };
  const uint64_t D = static_cast<uint64_t>(c.D), nq = D * c.heads * c.ne01 * c.samples, nk = D * c.kvheads * c.kv * c.samples;
  std::vector<float> q(nq);
  for (float& v : q) v = c.odd && r.next() % 997 == 0 ? std::bit_cast<float>(0x7F800000u) : u() * 2.0f;
  std::vector<uint16_t> k(nk), v(nk);
  for (uint16_t& x : k) x = c.odd && r.next() % 9973 == 0 ? 0x7C00 : half(2.0f);
  for (uint16_t& x : v) x = c.odd && r.next() % 997 == 0 ? static_cast<uint16_t>(r.next()) : half(1.0f);
  const uint64_t pad = (uint64_t{c.kv} + 127) / 128 * 128, nm = pad * c.ne01 * c.mask_heads * c.samples;
  std::vector<uint16_t> m(nm);
  for (uint64_t i = 0; i < nm; ++i) m[i] = r.next() % 4 == 0 || i % pad >= c.kv ? 0xFC00 : c.odd && r.next() % 50 == 0 ? half(3.0f) : 0;
  const uint32_t nb = static_cast<uint32_t>(flash_nb(c.D, c.n1)), rows = (c.ne01 + static_cast<uint32_t>(c.n1) - 1) / static_cast<uint32_t>(c.n1);
  std::vector<int32_t> kvm(rows * c.samples);
  for (int32_t& x : kvm) x = static_cast<int32_t>(r.next() % (c.kv / nb + 1) * nb);
  std::vector<uint8_t> tail(pad * 2 * D * c.kvheads, 0);   // (the last tile may read past the KV rows)
  k.resize(nk + tail.size() / 2), v.resize(nk + tail.size() / 2);
  const uint64_t pq = put(q.data(), 4 * nq), pk = put(k.data(), 2 * k.size()), pv = put(v.data(), 2 * v.size()), pm = put(m.data(), 2 * nm), none = 0;
  const uint32_t ncols = 4 * static_cast<uint32_t>(c.n1);
  const uint64_t nmeta = (uint64_t{c.grid} * 2 * ncols + uint64_t{c.grid} * ncols * (D / 2)) * 8, nout = nq * 4;
  const std::vector<uint8_t> fill(std::max(nmeta, nout) + 64, 0xA5);
  const uint64_t pd = c.out_over_v ? pv : put(fill.data(), nout), pf = put(fill.data(), nmeta);
  std::vector<int32_t> cells(pad * c.samples);
  for (uint64_t i = 0; i < cells.size(); ++i) cells[i] = static_cast<int32_t>(i % pad % c.kv);
  uint32_t sh = 0;
  while ((uint64_t{1} << sh) < c.ne01) ++sh;
  const std::array<uint32_t, 3> ne01 = {static_cast<uint32_t>((uint64_t{1} << 32) * ((uint64_t{1} << sh) - c.ne01) / c.ne01 + 1), sh, c.ne01};
  const std::vector<uint8_t> bias(40, 0);
  const std::vector<std::vector<uint8_t>> args = {
      i64(pq), i64(pk), i64(pv), i64(pm), i64(none), i64(c.kvmax ? put(kvm.data(), 4 * kvm.size()) : none), i64(c.cells ? put(cells.data(), 4 * cells.size()) : none), i64(pd), i64(pf),
      bytes_of(1.0f / std::sqrt(static_cast<float>(c.D))), bytes_of(0.0f), bytes_of(0.0f), bytes_of(0.0f), i32(0), bytes_of(0.0f), i32(0), bytes_of(ne01), i32(c.heads), i32(c.samples),
      i32(D / 2 * c.heads), i32(D / 2), i32(D / 2 * c.heads * c.ne01), i32(D), i32(c.kv), i32(c.kvheads), i32(c.samples), i32(D / 2 * c.kvheads), i32(D / 2),
      i64(D / 2 * c.kvheads * c.kv), i32(D / 2 * c.kvheads), i32(D / 2), i64(D / 2 * c.kvheads * c.kv), i32(pad), i32(c.mask_heads), i32(c.samples), i32(pad),
      i64(pad * c.ne01), i64(pad * c.ne01 * c.mask_heads), bias};
  LaunchConfig cfg;
  cfg.grid = {c.grid, 1, 1}, cfg.block = {32, c.D == 256 && c.n1 == 4 ? 8u : 4u, 1}, cfg.shared_bytes = 100000;
  const std::string name = "18flash_attn_ext_f16ILi" + std::to_string(c.D) + "ELi" + std::to_string(c.D) + "ELi" + std::to_string(c.n1) + "ELi4E";
  Outcome o;
  o.stats = exec::launch(entry(other ? *other : std::string(kFlashPtx), name), cfg, args, mem, prof);
  o.out.resize(nout + nmeta);
  mem.read(pd, o.out.data(), nout), mem.read(pf, o.out.data() + nout, nmeta);
  return o;
}
std::vector<FlashCase> flash_cases(int D, int n1) {
  std::vector<FlashCase> v;
  uint64_t seed = static_cast<uint64_t>(D * 100 + n1);
  const auto add = [&](FlashCase c) { c.D = D, c.n1 = n1, c.seed = ++seed; v.push_back(c); };
  const uint32_t rows = static_cast<uint32_t>(n1);
  add({0, 0, 1, 8, 2, 1, 128, 5});
  add({0, 0, rows, 4, 4, 1, 512, 3});                              // a head a group: columns without one
  add({0, 0, 2 * rows + 1, 6, 1, 2, 512, 7, 1, false, true});      // two groups a KV head, a cut one, samples, odd values
  add({0, 0, rows - 1, 8, 2, 1, 384, 16, 8, true, false});         // more blocks than tiles; a mask a head; the longest rows known
  add({0, 0, 3 * rows, 4, 1, 1, 1024, 2, 1, true, true});
  return v;
}

std::string renumbered(const std::string& text) {
  // every %r / %f / %rd number raised and the labels renamed: another allocation of the same code
  std::string s = std::regex_replace(text, std::regex(R"(%(r|f|rd|rs|p)(\d+))"), "%$1$022");   // (%r5 -> %r52)
  s = std::regex_replace(s, std::regex(R"(%(r|f|rd|rs|p)<(\d+)>)"), "%$1<$023>");   // (as many as the numbers need: the parser makes every register declared)
  return std::regex_replace(s, std::regex(R"(\$L__BB(\d+)_)"), "$$L__BB7$1_");
}

// The same for a long kernel: every number one up.
std::string shifted(const std::string& text) {
  static const std::regex reg(R"(%(r|f|rd|rs|p)<?(\d+))");
  std::string s;
  auto from = text.cbegin();
  for (std::sregex_iterator it(text.begin(), text.end(), reg), end; it != end; ++it) {
    s.append(from, (*it)[2].first).append(std::to_string(std::stoul((*it)[2].str()) + 1));
    from = (*it)[2].second;
  }
  return s.append(from, text.cend());
}

}  // namespace

VTEST(aa_print) {
  const char* file = std::getenv("VGPU_PTXK_PRINT");
  if (!file || !*file) return;
  std::ifstream in(file);
  std::stringstream ss;
  ss << in.rdbuf();
  for (const auto& e : ptx::parse(ss.str()).entries)
    std::printf("PRINT 0x%016llx %s\n", static_cast<unsigned long long>(ptxk_test::canonical_print(e)), ptxk_test::canonical_name(e.name).c_str());
}

VTEST(mmvq_same_bytes) {
  int taken = 0, n = 0;
  for (const MmvqCase& c : mmvq_cases()) {
    const Outcome a = run_mmvq(c, "0"), b = run_mmvq(c, nullptr);
    VCHECK(a.stats.instructions > 0);
    require_same(a, b, describe(c));
    if (turbo_mode() && b.stats.instructions != 0) throw vtest::Failure("not taken: " + describe(c));
    taken += b.stats.instructions == 0;
    ++n;
  }
  std::printf("mmvq: %d cases, %d taken\n", n, taken);
  VCHECK_EQ(taken, turbo_mode() ? n : 0);
}

VTEST(mmvq_columns_same_bytes) {
  // VGPU_O40_MMVQN_PTX=<file.ptx>: another architecture's entries
  std::string text = kMmvqNPtx;
  if (const char* f = std::getenv("VGPU_O40_MMVQN_PTX"); f && *f) {
    std::ifstream in(f);
    std::stringstream ss;
    ss << in.rdbuf();
    text = ss.str();
  }
  int n = 0;
  uint64_t seed = 9000;
  for (int type : {8, 12, 14})
    for (uint32_t cols : {2u, 4u, 8u}) {
      if (type == 8 && (kSm75 || cols == 8)) continue;   // (Q8_0 over 8 columns has no host code)
      MmvqCase c;
      c.type = type, c.cols = cols;
      const uint32_t unit = block_cols(type);
      for (uint32_t blocks : {1u, 2u, 7u, 8u, 9u, 16u, 33u})
        for (uint32_t odd : {0u, 40u}) {
          c.ncols = blocks * unit, c.rows = 2 + blocks % 4 * 30, c.odd = odd, c.seed = ++seed;
          const Outcome a = run_mmvq(c, "0", text), b = run_mmvq(c, nullptr, text);
          require_same(a, b, describe(c));
          if (turbo_mode() && b.stats.instructions != 0) throw vtest::Failure("not taken: " + describe(c));
          ++n;
        }
      // an odd number of rows and results over the weights stay in the interpreter
      c.ncols = 2 * unit, c.odd = 0, c.rows = 31, c.seed = ++seed;
      require_same(run_mmvq(c, "0", text), run_mmvq(c, nullptr, text), describe(c));
      VCHECK(run_mmvq(c, nullptr, text).stats.instructions > 0);
      c.rows = 32, c.out_over_x = true;
      VCHECK(run_mmvq(c, nullptr, text).stats.instructions > 0);
    }
  std::printf("mmvq columns: %d cases\n", n);
}

VTEST(mmvq_four_rows_same_bytes) {
  std::string text = kMmvqNPtx;
  if (const char* f = std::getenv("VGPU_O40_MMVQN_PTX"); f && *f) {
    std::ifstream in(f);
    std::stringstream ss;
    ss << in.rdbuf();
    text = ss.str();
  }
  int n = 0;
  uint64_t seed = 9900;
  const auto same = [&](const MmvqCase& c) {
    const Outcome a = run_mmvq(c, "0", text), b = run_mmvq(c, nullptr, text);
    require_same(a, b, describe(c));
    if (turbo_mode() && b.stats.instructions != 0) throw vtest::Failure("not taken: " + describe(c));
    ++n;
  };
  for (int type : {8, 12, 14}) {
    if (kSm75 && type == 8) continue;
    MmvqCase base;
    base.type = type, base.four = true;
    const uint32_t unit = block_cols(type);
    for (uint32_t blocks : {1u, 2u, 7u, 8u, 9u, 16u, 33u})
      for (uint32_t odd : {0u, 40u}) {
        MmvqCase c = base;
        c.ncols = blocks * unit, c.rows = 4 + blocks % 4 * 32, c.odd = odd, c.seed = ++seed;
        same(c);
        c.fused = true, c.bias = blocks & 1, c.gate = true, c.gate_bias = blocks & 2, c.op = blocks % 4, c.seed = ++seed;
        same(c);
      }
    // experts by id, channels and samples, the pair
    MmvqCase c = base;
    c.ncols = 3 * unit, c.rows = 40, c.chan_x = 5, c.chan_dst = 3, c.ids = true, c.seed = ++seed;
    same(c);
    c.fused = c.bias = true, c.odd = 60, c.seed = ++seed;
    same(c);
    c.rows_more = 2 * c.rows, c.seed = ++seed;   // (as Ollama passes it: the rows of all experts)
    same(c);
    c = base, c.ncols = 3 * unit, c.rows = 40, c.chan_x = 2, c.chan_dst = 6, c.samples = 2, c.seed = ++seed;
    same(c);
    c = base, c.fused = c.pair = c.gate = true, c.op = 2, c.chan_dst = 2, c.rows = 48, c.seed = ++seed;
    same(c);
    // results over the weights stay in the interpreter
    c = base, c.ncols = 2 * unit, c.rows = 32, c.out_over_x = true, c.seed = ++seed;
    VCHECK(run_mmvq(c, nullptr, text).stats.instructions > 0);
    c = base, c.rows = 32, c.rows_more = 0u - 3u, c.seed = ++seed;   // (fewer rows than the blocks hold)
    require_same(run_mmvq(c, "0", text), run_mmvq(c, nullptr, text), describe(c));
    VCHECK(run_mmvq(c, nullptr, text).stats.instructions > 0);
    // and so does a pair whose second product has fewer rows
    c = base, c.fused = c.pair = true, c.chan_dst = 2, c.rows = 48, c.pair_more = 0u - 5u, c.seed = ++seed;
    require_same(run_mmvq(c, "0", text), run_mmvq(c, nullptr, text), describe(c));
    VCHECK(run_mmvq(c, nullptr, text).stats.instructions > 0);
  }
  std::printf("mmvq four rows: %d cases\n", n);
}

// ---- mul_mat_vec_q_moe (patch 0248) ----

struct MoeCase {
  int type = 12;
  bool fused = false, bias = false, gate = false, gate_bias = false, pair = false, out_over_ids = false;
  uint32_t ncols = 512, rows = 6, experts = 5, used = 3, cols = 4, op = 0, odd = 0;
  uint64_t seed = 1;
};
Outcome run_moe(const MoeCase& c, const char* host_kernels, const std::string& text) {
  set_mode(host_kernels, "0");
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 5};
  const uint32_t rb = c.ncols / 256, yb = c.ncols / 32 + 3, ids_stride = c.cols + 1;
  const uint64_t xblocks = uint64_t{c.experts} * c.rows * rb + 2, yblocks = uint64_t{c.used} * c.cols * yb + 8;
  const auto mat = [&] { return weights(r, c.type, xblocks, c.odd); };
  const std::vector<uint8_t> x = mat(), g = mat(), x2 = mat(), g2 = mat();
  std::vector<uint8_t> y(yblocks * 36);
  for (auto& v : y) v = static_cast<uint8_t>(r.next() % 17 ? r.next() : 0x80);
  for (uint64_t i = 0; i < yblocks; ++i) {
    const uint16_t h = half_value(r, c.odd);
    std::memcpy(&y[i * 36], &h, 2);
  }
  // results: [column of y][expert used][row], as ggml lays them out
  const uint32_t s_col_dst = c.rows + 2, s_chan_dst = s_col_dst * c.used, nout = s_chan_dst * c.cols;
  std::vector<uint32_t> bias(uint64_t{c.experts} * s_chan_dst + 64), gbias(bias.size()), ids(uint64_t{c.used} * ids_stride + 8);
  for (auto& v : bias) v = float_value(r, c.odd);
  for (auto& v : gbias) v = float_value(r, c.odd);
  for (auto& v : ids) v = r.next() % c.experts;
  MemoryManager mem{1ull << 28};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  const auto put = [&](const void* p, uint64_t n) { const uint64_t a = mem.alloc(n + 64); mem.write(a, p, n); return a; };
  const std::vector<uint8_t> fill(nout * 4 + 64, 0xA5);
  const uint64_t px = put(x.data(), x.size()), pg = put(g.data(), g.size()), px2 = put(x2.data(), x2.size()), pg2 = put(g2.data(), g2.size());
  const uint64_t py = put(y.data(), y.size()), pb = put(bias.data(), bias.size() * 4), pgb = put(gbias.data(), gbias.size() * 4), pids = put(ids.data(), ids.size() * 4);
  const uint64_t pd = c.out_over_ids ? pids : put(fill.data(), fill.size()), pd2 = put(fill.data(), fill.size());
  std::vector<uint8_t> fusion(80, 0);
  const auto f = [&](size_t at, auto v) { std::memcpy(fusion.data() + at, &v, sizeof v); };
  if (c.fused) {
    f(0, uint64_t{c.bias ? pb : 0}), f(8, uint64_t{c.gate ? pg : 0}), f(16, uint64_t{c.gate_bias ? pgb : 0}), f(40, c.op), f(44, 7.0f);
    if (c.pair) f(48, px2), f(56, uint64_t{c.gate ? pg2 : 0}), f(64, pd2), f(72, c.rows + 1);
  }
  uint32_t ny[3];
  fastdiv_values(c.cols, ny);
  const std::vector<std::vector<uint8_t>> args = {
      bytes_of(px), bytes_of(py), bytes_of(pids), fusion, bytes_of(pd), bytes_of(c.ncols), bytes_of(ny), bytes_of(c.rows), bytes_of(rb), bytes_of(yb), bytes_of(s_col_dst),
      bytes_of(c.rows * rb), bytes_of(yb * c.used), bytes_of(s_chan_dst), bytes_of(c.used), bytes_of(ids_stride)};
  LaunchConfig cfg;
  cfg.grid = {(c.rows + 1) / 2, c.cols, 1};
  cfg.block = {32, c.used, 1};
  Outcome o;
  o.stats = exec::launch(entry(text, "mul_mat_vec_q_moeIL9ggml_type" + std::to_string(c.type) + "ELi2ELb" + (c.fused ? "1" : "0") + "E"), cfg, args, mem, prof);
  const uint64_t n = uint64_t{nout} * 4;
  o.out.resize(2 * n);
  mem.read(pd, o.out.data(), n);
  mem.read(pd2, o.out.data() + n, n);
  return o;
}
VTEST(mmvq_experts_same_bytes) {
  std::string text = kMmvqNPtx;
  if (const char* f = std::getenv("VGPU_O40_MMVQN_PTX"); f && *f) {
    std::ifstream in(f);
    std::stringstream ss;
    ss << in.rdbuf();
    text = ss.str();
  }
  int n = 0;
  uint64_t seed = 12000;
  const auto both = [&](const MoeCase& c, bool taken) {
    char w[200];
    std::snprintf(w, sizeof w, "moe<%d,%d> ncols=%u rows=%u experts=%u used=%u cols=%u bias=%d gate=%d gbias=%d pair=%d op=%u odd=%u seed=%llu", c.type, c.fused, c.ncols, c.rows,
                  c.experts, c.used, c.cols, c.bias, c.gate, c.gate_bias, c.pair, c.op, c.odd, static_cast<unsigned long long>(c.seed));
    const Outcome a = run_moe(c, "0", text), b = run_moe(c, nullptr, text);
    require_same(a, b, w);
    if (turbo_mode() && (b.stats.instructions == 0) != taken) throw vtest::Failure(std::string(taken ? "not taken: " : "taken: ") + w);
    ++n;
  };
  for (int type : {12, 14}) {
    MoeCase base;
    base.type = type;
    for (uint32_t blocks : {1u, 2u, 3u, 8u, 17u})
      for (uint32_t odd : {0u, 50u}) {
        MoeCase c = base;
        c.ncols = blocks * 256, c.used = 1 + blocks % 8, c.cols = 1 + blocks % 5, c.rows = 2 + blocks % 3 * 32, c.odd = odd, c.seed = ++seed;
        both(c, true);
        c.fused = true, c.bias = blocks & 1, c.gate = blocks != 2, c.gate_bias = blocks & 2, c.op = blocks % 4, c.seed = ++seed;
        both(c, true);
      }
    for (uint32_t op : {0u, 1u, 2u, 3u, 6u}) {
      MoeCase c = base;
      c.fused = c.gate = true, c.pair = op & 1, c.op = op, c.used = 8, c.experts = 11, c.seed = ++seed;
      both(c, true);
    }
    MoeCase c = base;
    c.fused = c.pair = true, c.seed = ++seed;
    both(c, true);
    c = base, c.out_over_ids = true, c.cols = c.used = 1, c.rows = 2, c.seed = ++seed;   // the results over the id (one warp: read before it is stored)
    both(c, false);
    c = base, c.rows = 7, c.seed = ++seed;   // an odd number of rows
    both(c, false);
  }
  std::printf("mmvq experts: %d cases\n", n);
}

VTEST(mmvq_without_contraction) {
  // VGPU_PTX_CONTRACT=0: mul, mul, sub as written. (Read when the module is parsed: its own text, so its own module.)
  struct Env {
    Env() { setenv("VGPU_PTX_CONTRACT", "0", 1); }
    ~Env() { unsetenv("VGPU_PTX_CONTRACT"); }
  } env;
  const std::string text = std::string(kMmvqPtx) + "// no contraction\n";
  for (int type : {12, 14}) {
    MmvqCase c;
    c.type = type, c.ncols = 4096, c.rows = 60, c.seed = 5;
    const Outcome a = run_mmvq(c, "0", text), b = run_mmvq(c, nullptr, text);
    require_same(a, b, "no contraction " + describe(c));
    VCHECK_EQ(b.stats.instructions == 0, turbo_mode());
  }
  for (int type : {12, 14}) {
    MmvqCase c;
    c.type = type, c.cols = 4, c.ncols = 2048, c.rows = 60, c.seed = 6;
    const std::string n = std::string(kMmvqNPtx) + "// no contraction\n";
    require_same(run_mmvq(c, "0", n), run_mmvq(c, nullptr, n), "no contraction " + describe(c));
  }
}

// The text with the kernel's last add.ftz.f32 made a sub: other results. And with its first barrier twice: another build, the same results.
std::string last_add_changed(const std::string& name) {
  std::string text = kMmvqPtx;
  const size_t e = text.find(name), next = text.find(".entry ", e);
  const size_t at = text.rfind("add.ftz.f32", next);
  VCHECK(e != std::string::npos && at != std::string::npos && at > e);
  return text.replace(at, 3, "sub");
}
std::string barrier_twice(const std::string& name) {
  std::string text = kMmvqPtx;
  const size_t at = text.find("bar.sync", text.find(name));
  VCHECK(at != std::string::npos);
  const std::string line = text.substr(at, text.find('\n', at) + 1 - at);
  return text.insert(at, line);
}

VTEST(mmvq_rules) {
  const std::string other = renumbered(kMmvqPtx);
  for (int type : {8, 12, 14})
    for (bool fused : {false, true}) {
      if (kSm75 && type == 8) continue;
      MmvqCase c;
      c.type = type, c.fused = fused, c.bias = fused, c.rows = 37, c.seed = 40 + static_cast<uint64_t>(type);
      const std::string name = mmvq_entry(c);
      VCHECK(entry(other, name).body[40].text != entry(kMmvqPtx, name).body[40].text);
      VCHECK_EQ(ptxk_test::canonical_print(entry(other, name)), ptxk_test::canonical_print(entry(kMmvqPtx, name)));
      const Outcome a = run_mmvq(c, "0"), b = run_mmvq(c, nullptr, other);
      require_same(a, b, "renumbered " + describe(c));
      VCHECK_EQ(b.stats.instructions == 0, turbo_mode());
      // a changed kernel (the last addition made a subtraction) stays in the interpreter
      VCHECK(run_mmvq(c, nullptr, last_add_changed(name)).stats.instructions > 0);
      // a diagnostic keeps the interpreter; force does not ask
      setenv("VGPU_COUNTERS", "1", 1);
      VCHECK(run_mmvq(c, nullptr).stats.instructions > 0);
      VCHECK_EQ(run_mmvq(c, "force").stats.instructions == 0, turbo_mode());
      unsetenv("VGPU_COUNTERS");
      // the file's own switch
      setenv("VGPU_TURBO_OLL40", "0", 1);
      VCHECK(run_mmvq(c, nullptr).stats.instructions > 0);
      unsetenv("VGPU_TURBO_OLL40");
      // one host thread
      setenv("VGPU_THREADS", "1", 1);
      MmvqCase o = c;
      o.out_over_x = true;
      const Outcome p = run_mmvq(o, "0"), q = run_mmvq(o, nullptr), one = run_mmvq(c, nullptr);
      unsetenv("VGPU_THREADS");
      VCHECK(q.stats.instructions > 0);
      require_same(p, q, "output over the weights");
      require_same(a, one, "one thread");
    }
}

VTEST(mmvq_first_launch_checked_and_check_mode) {
  MmvqCase c;
  c.ncols = 2816, c.rows = 91, c.seed = 4242;   // a key no other test makes
  const Outcome plain = run_mmvq(c, "0"), first = run_mmvq(c, nullptr, kMmvqPtx, nullptr), second = run_mmvq(c, nullptr, kMmvqPtx, nullptr);
  require_same(plain, first, "checked");
  require_same(plain, second, "trusted");
  VCHECK(first.stats.instructions > 0);
  VCHECK_EQ(second.stats.instructions == 0, turbo_mode());
  for (int type : {8, 12, 14}) {
    if (kSm75 && type == 8) continue;
    c.type = type, c.ncols = 1024;
    require_same(run_mmvq(c, "0"), run_mmvq(c, "check"), "check " + describe(c));
  }
}

// VGPU_TURBO_PTX_OTHER_BUILDS=1 (off): an unknown build is tried on the evidence of its first four launches and every 64th; a build whose
// results differ is caught at its first launch and stays in the interpreter.
VTEST(other_builds_only_by_switch_and_only_while_equal) {
  MmvqCase c;
  c.ncols = 1536, c.rows = 5, c.seed = 777;
  const std::string name = mmvq_entry(c), twice = barrier_twice(name), wrong = last_add_changed(name);
  VCHECK(ptxk_test::canonical_print(entry(twice, name)) != ptxk_test::canonical_print(entry(kMmvqPtx, name)));
  const Outcome a = run_mmvq(c, "0"), off = run_mmvq(c, nullptr, twice), wa = run_mmvq(c, "0", wrong);
  require_same(a, off, "another build");
  VCHECK(off.stats.instructions > 0);
  VCHECK(a.out != wa.out);
  setenv("VGPU_TURBO_PTX_OTHER_BUILDS", "1", 1);
  for (int i = 0; i < 67; ++i) {
    const Outcome b = run_mmvq(c, nullptr, twice);
    require_same(a, b, "another build, tried");
    VCHECK_EQ(b.stats.instructions == 0, turbo_mode() && i >= 4 && i != 64);
  }
  for (int i = 0; i < 6; ++i) {
    const Outcome b = run_mmvq(c, nullptr, wrong);
    require_same(wa, b, "a kernel with other results, tried");
    VCHECK(b.stats.instructions > 0);
  }
  unsetenv("VGPU_TURBO_PTX_OTHER_BUILDS");
}

// A launch left to the interpreter as another build is named at exit (a child process of this test, which has one such launch).
VTEST(miss_child) {
  if (!std::getenv("VGPU_O40_MISS_CHILD")) return;
  MmvqCase c;
  run_mmvq(c, nullptr, barrier_twice(mmvq_entry(c)));
}
VTEST(another_build_is_named_at_exit) {
  char self[4096];
  const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
  VCHECK(n > 0);
  self[n] = 0;
  for (const bool mute : {false, true}) {
    const std::string cmd = std::string("VGPU_O40_MISS_CHILD=1 VGPU_TURBO_PTX_MISS=") + (mute ? "0" : "1") + " '" + self + "' miss_child 2>&1";
    std::FILE* p = popen(cmd.c_str(), "r");
    VCHECK(p != nullptr);
    std::string out;
    char buf[4096];
    for (size_t k; (k = std::fread(buf, 1, sizeof buf, p)) > 0;) out.append(buf, k);
    VCHECK_EQ(pclose(p), 0);
    const bool said = out.find("ptx_other_build: 1 launches of 1 kernels") != std::string::npos && out.find(" mul_mat_vec_qIL9ggml_type") != std::string::npos;
    VCHECK_EQ(said, turbo_mode() && !mute);
  }
}

#ifndef VGPU_O40_MMVQ_SM75
VTEST(mmq_same_bytes) {
  int n = 0;
  for (const MmqCase& c : mmq_cases()) mmq_both(c, n);
  std::printf("mmq: %d cases\n", n);
}

// VGPU_O40_PTX=<file.ptx>: every mul_mat_q entry of the file as well (the library's other tile widths; docs/cpuollama-r38.md).
VTEST(mmq_other_widths) {
  const char* file = std::getenv("VGPU_O40_PTX");
  if (!file || !*file) return;
  std::ifstream in(file);
  std::stringstream ss;
  ss << in.rdbuf();
  const std::string text = ss.str();
  int n = 0;
  for (int type : {12, 14})
    for (uint32_t X : {16u, 24u, 32u, 40u, 48u, 64u, 80u, 96u, 112u, 128u})
      for (int form = 0; form < 4; ++form)
        for (uint32_t odd : {0u, 150u}) {
          MmqCase c;
          c.type = type, c.X = X, c.fused = form >= 2, c.tiled = form & 1, c.ncb = 3, c.rows = 128, c.cols = X + X / 2 + 1, c.blocks = 5, c.op = 2, c.odd = odd;
          c.seed = 5000 + X * 8 + static_cast<uint32_t>(form) * 2 + (odd != 0) + static_cast<uint32_t>(type) * 10000;
          mmq_both(c, n, &text);
        }
  std::printf("mmq, other widths: %d cases\n", n);
}

VTEST(few_same_bytes) {
  int n = 0;
  uint64_t seed = 900;
  for (int type : {12, 14})
    for (uint32_t ncb : {1u, 2u, 3u, 6u, 8u, 9u, 16u, 21u, 22u})
      for (uint32_t odd : {0u, 100u}) {
        if (type == 12 && ncb % 2) continue;   // (that kernel takes superblocks two by two)
        FewCase c;
        c.type = type, c.ncb = ncb, c.odd = odd, c.cols = 1 + ncb % 8, c.rows = 3 + ncb * 5, c.seed = ++seed;
        if (ncb == 6) c.chan_y = 4, c.chan_x = 2, c.samples = 2;
        if (ncb == 8) c.tiny = true;
        const Outcome a = run_few(c, "0"), b = run_few(c, nullptr);
        VCHECK(a.stats.instructions > 0);
        require_same(a, b, describe(c));
        if ((b.stats.instructions == 0) != turbo_mode()) throw vtest::Failure("taken or not: " + describe(c));
        ++n;
      }
  std::printf("few: %d cases\n", n);
}

VTEST(mmq_rules) {
  for (int type : {12, 14}) {
    const std::string text = type == 12 ? kMmqQ4Ptx : kMmqQ6Ptx;
    const std::string other = renumbered(text);
    // a changed kernel: another rounding of the first product's sum
    const auto changed = [&](const std::string& name) {
      std::string t = text;
      const size_t at = t.find("fma.rn.ftz.f32", t.find(name));
      VCHECK(at != std::string::npos);
      t.replace(at, 14, "fma.rz.ftz.f32");
      return t;
    };
    for (int form = 0; form < 3; ++form) {
      MmqCase c;
      c.type = type, c.tiled = form == 1, c.fused = form == 2, c.rows = 128, c.op = 2, c.seed = 700 + static_cast<uint64_t>(form);
      const Outcome a = run_mmq(c, "0"), b = run_mmq(c, nullptr, "0", &other);
      require_same(a, b, "renumbered " + describe(c));
      VCHECK_EQ(b.stats.instructions == 0, turbo_mode());
      const std::string ch = changed(mmq_entry(c));
      VCHECK(run_mmq(c, nullptr, "0", &ch).stats.instructions > 0);
      setenv("VGPU_COUNTERS", "1", 1);
      VCHECK(run_mmq(c, nullptr).stats.instructions > 0);
      unsetenv("VGPU_COUNTERS");
      setenv("VGPU_TURBO_OLL40", "0", 1);
      VCHECK(run_mmq(c, nullptr).stats.instructions > 0);
      unsetenv("VGPU_TURBO_OLL40");
      setenv("VGPU_THREADS", "1", 1);
      require_same(a, run_mmq(c, nullptr), "one thread");
      MmqCase o = c;
      o.out_over_x = true;
      VCHECK(run_mmq(o, nullptr).stats.instructions > 0);
      unsetenv("VGPU_THREADS");
      require_same(a, run_mmq(c, "check"), "check " + describe(c));
    }
    FewCase f;
    f.type = type, f.seed = 800;
    const Outcome a = run_few(f, "0"), b = run_few(f, nullptr, "0", &other);
    require_same(a, b, "renumbered " + describe(f));
    VCHECK_EQ(b.stats.instructions == 0, turbo_mode());
    const std::string ch = changed("mul_mat_q_fewIL");
    VCHECK(run_few(f, nullptr, "0", &ch).stats.instructions > 0);
    f.out_over_x = true;
    VCHECK(run_few(f, nullptr).stats.instructions > 0);
    f.out_over_x = false;
    require_same(a, run_few(f, "check"), "check " + describe(f));
  }
}

VTEST(misc_same_bytes) {
  int n = 0;
  for (const MiscCase& c : misc_cases()) {
    const Outcome a = run_misc(c, "0"), b = run_misc(c, nullptr);
    VCHECK(a.stats.instructions > 0);
    require_same(a, b, describe(c));
    if ((b.stats.instructions == 0) != turbo_mode()) throw vtest::Failure("taken or not: " + describe(c));
    ++n;
  }
  std::printf("misc: %d cases\n", n);
}

VTEST(misc_rules) {
  const std::string text = kMiscPtx, other = renumbered(text);
  for (int kind = 0; kind < kMiscKinds; ++kind) {
    MiscCase c;
    c.kind = kind, c.seed = 60 + static_cast<uint64_t>(kind), c.n = kind == kDelta ? 128 : 512, c.tokens = 2;
    const Outcome a = run_misc(c, "0"), b = run_misc(c, nullptr, "0", &other);
    require_same(a, b, "renumbered " + describe(c));
    VCHECK_EQ(b.stats.instructions == 0, turbo_mode());
    // a changed kernel: one plain product not flushed
    std::string ch = text;
    const size_t at = ch.find("mul.ftz.f32", ch.find(misc_entry(kind)));
    VCHECK(at != std::string::npos);
    ch.replace(at, 11, "mul.f32");
    VCHECK(run_misc(c, nullptr, "0", &ch).stats.instructions > 0);
    setenv("VGPU_COUNTERS", "1", 1);
    VCHECK(run_misc(c, nullptr).stats.instructions > 0);
    unsetenv("VGPU_COUNTERS");
    setenv("VGPU_TURBO_OLL40", "0", 1);
    VCHECK(run_misc(c, nullptr).stats.instructions > 0);
    unsetenv("VGPU_TURBO_OLL40");
    setenv("VGPU_THREADS", "1", 1);
    require_same(a, run_misc(c, nullptr), "one thread");
    MiscCase o = c;
    o.overlap = true;
    VCHECK(run_misc(o, nullptr).stats.instructions > 0);
    unsetenv("VGPU_THREADS");
    require_same(a, run_misc(c, "check"), "check " + describe(c));
  }
}

#endif

// Not at the scalar level: that is the interpreter's.
bool flash_taken() {
  const char* v = std::getenv("VGPU_TURBO_OLL40_ISA");
  return turbo_mode() && !(v && std::strcmp(v, "scalar") == 0);
}
void flash_both(const FlashCase& c, int& n, const std::string* text = nullptr) {
  const Outcome a = run_flash(c, "0", "0", text), b = run_flash(c, nullptr, "0", text);
  VCHECK(a.stats.instructions > 0);
  require_same(a, b, describe(c));
  if ((b.stats.instructions == 0) != flash_taken()) throw vtest::Failure("taken or not: " + describe(c));
  ++n;
}
VTEST(flash_same_bytes) {
  int n = 0;
  for (int n1 : VGPU_O40_FLASH_N1)
    for (const FlashCase& c : flash_cases(128, n1)) flash_both(c, n);
  std::printf("flash: %d cases\n", n);
}
// VGPU_O40_FLASH_PTX=<file.ptx>: the other head sizes and widths.
VTEST(flash_other_shapes) {
  const char* file = std::getenv("VGPU_O40_FLASH_PTX");
  if (!file || !*file) return;
  std::ifstream in(file);
  std::stringstream ss;
  ss << in.rdbuf();
  const std::string text = ss.str();
  const bool sm75 = text.find(".target sm_75") != std::string::npos;   // (<.., 16> is an assert there)
  int n = 0;
  std::string bad;
  for (int D : {64, 128, 256})
    for (int n1 : sm75 ? std::vector<int>{2, 4, 8} : std::vector<int>{2, 4, 8, 16})
      for (const FlashCase& c : flash_cases(D, n1)) try {
          flash_both(c, n, &text);
        } catch (const std::exception& e) {
          bad += std::string(e.what()) + "\n";
        }
  std::printf("flash, other shapes: %d cases the same\n", n);
  if (!bad.empty()) throw vtest::Failure(bad);
}

VTEST(flash_rules) {
  const std::string text = kFlashPtx, other = shifted(text);
  for (int n1 : VGPU_O40_FLASH_N1) {
    FlashCase c;
    c.n1 = n1, c.ne01 = 5, c.kv = 256, c.seed = 70 + static_cast<uint64_t>(n1);
    const Outcome a = run_flash(c, "0"), b = run_flash(c, nullptr, "0", &other);
    require_same(a, b, "renumbered " + describe(c));
    VCHECK_EQ(b.stats.instructions == 0, flash_taken());
    std::string ch = text;
    const size_t at = ch.find("0f40051340", ch.find("ELi" + std::to_string(n1) + "ELi4E"));
    VCHECK(at != std::string::npos);
    ch.replace(at, 10, "0f40051341");   // another offset of the maximum
    VCHECK(run_flash(c, nullptr, "0", &ch).stats.instructions > 0);
    setenv("VGPU_COUNTERS", "1", 1);
    VCHECK(run_flash(c, nullptr).stats.instructions > 0);
    unsetenv("VGPU_COUNTERS");
    setenv("VGPU_TURBO_OLL40", "0", 1);
    VCHECK(run_flash(c, nullptr).stats.instructions > 0);
    unsetenv("VGPU_TURBO_OLL40");
    setenv("VGPU_THREADS", "1", 1);
    require_same(a, run_flash(c, nullptr), "one thread");
    FlashCase o = c;
    o.out_over_v = true;
    VCHECK(run_flash(o, nullptr).stats.instructions > 0);
    o.out_over_v = false, o.cells = true;
    VCHECK(run_flash(o, nullptr).stats.instructions > 0);
    unsetenv("VGPU_THREADS");
    require_same(a, run_flash(c, "check"), "check " + describe(c));
  }
}

// Patch 0248's kernels leave a process with a card to the interpreter, and patch 0228's do not (vgpu/exec/oll40_card.hpp: the card's rules count the
// simulator's seconds).
VTEST(only_the_first_kernels_with_a_card) {
  VCHECK(exec::card_possible(false, false, false, false));   // the start was not asked for yet
  VCHECK(exec::card_possible(true, false, false, false));    // it runs
  VCHECK(exec::card_possible(true, true, true, false));
  VCHECK(!exec::card_possible(true, true, false, false));    // it ended without a driver, and nobody has asked yet
  VCHECK(!exec::card_possible(true, false, false, true));
  VCHECK(exec::oll40_added_stay_out(nullptr, true) && exec::oll40_added_stay_out("", true) && !exec::oll40_added_stay_out(nullptr, false));
  VCHECK(exec::oll40_added_stay_out("0", false) && !exec::oll40_added_stay_out("1", true));
  const auto taken = [](const auto& run_it, bool has_code = turbo_mode()) {   // (has_code: the attention has none at the scalar level)
    const bool none = run_it().stats.instructions == 0;
    const exec::HostCardScope card(true);
    const bool with = run_it().stats.instructions == 0;
    setenv("VGPU_TURBO_OLL40_CARD", "1", 1);
    const bool asked = run_it().stats.instructions == 0;
    unsetenv("VGPU_TURBO_OLL40_CARD");
    VCHECK_EQ(none, has_code);
    VCHECK_EQ(asked, has_code);
    return with;
  };
  MmvqCase one;
  one.type = 12, one.ncols = 1024, one.rows = 32;
  VCHECK_EQ(taken([&] { return run_mmvq(one, nullptr); }), turbo_mode() && !kSm75);   // (sm_75's body is patch 0248's)
  MmvqCase cols = one, four = one;
  cols.cols = 2, four.four = true;
  VCHECK(!taken([&] { return run_mmvq(cols, nullptr, kMmvqNPtx); }));
  VCHECK(!taken([&] { return run_mmvq(four, nullptr, kMmvqNPtx); }));
  const MoeCase moe;
  VCHECK(!taken([&] { return run_moe(moe, nullptr, kMmvqNPtx); }));
#ifdef VGPU_O40_MMVQ_SM75
  VCHECK(!taken([&] { return run_flash(flash_cases(128, 2).front(), nullptr); }, flash_taken()));
#else
  VCHECK_EQ(taken([&] { return run_flash(flash_cases(128, 2).front(), nullptr); }, flash_taken()), flash_taken());
  MmqCase plain, experts;
  plain.tiled = experts.tiled = true, plain.rows = experts.rows = 128;
  experts.experts = true, experts.chan_x = 6, experts.cols = 30;
  VCHECK_EQ(taken([&] { return run_mmq(plain, nullptr); }), turbo_mode());
  VCHECK(!taken([&] { return run_mmq(experts, nullptr); }));
  for (const MiscCase& c : misc_cases())
    if (!c.in_place && !c.overlap) VCHECK_EQ(taken([&] { return run_misc(c, nullptr); }), turbo_mode());
#endif
}

// Last: a mismatch turns the path off for the kernel's build, for the rest of the process.
VTEST(zz_mismatch_turns_the_path_off) {
  if (!turbo_mode()) return;
  MmvqCase c;
  c.seed = 99, c.rows = 3;
  const Outcome a = run_mmvq(c, "0");
  setenv("VGPU_TURBO_OLL40_TEST_FLIP", "1", 1);
  const Outcome b = run_mmvq(c, nullptr, kMmvqPtx, "1");   // checked: the interpreter's bytes stay, the difference is seen
  unsetenv("VGPU_TURBO_OLL40_TEST_FLIP");
  require_same(a, b, "flipped and checked");
  VCHECK(b.stats.instructions > 0);
  const Outcome d = run_mmvq(c, nullptr);   // trusted at once, but the build is off now
  require_same(a, d, "after the mismatch");
  VCHECK(d.stats.instructions > 0);
}

VTEST_MAIN
