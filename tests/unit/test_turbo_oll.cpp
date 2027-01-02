// Round 25 (oll), patch 0057: more of llama.cpp's decode kernels run as host code under turbo (include/vgpu/exec/ptx_host_kernels_oll.inc),
// against the PTX interpreter running the same kernels.
//
// The kernels are Ollama v0.21.0's cuda_v13 libggml-cuda.so's (llama.cpp is MIT licensed), the entries of that library's sm_86 PTX
// unchanged: ggml_mmvf_half.ptx.inc (mul_mat_vec_f<half, half, 1, B, false> for the eight block sizes B = 32 .. 256), ggml_flash_np.ptx.inc
// (flash_attn_ext_f16<64, 64, 4, 2> and <64, 64, 32, 1>), ggml_rope.ptx.inc (rope_norm<true, false, float, float | half>). Every case
// builds the buffers and the launch llama.cpp makes (for mmvf: F16 rows, an f32 vector per channel, channels and samples with broadcast
// ratios, or expert ids; the others in their sections), with data that includes NaN, infinities, signed zeros, subnormals, products and sums below the smallest normal f16 and
// past the largest finite one, and runs it twice: VGPU_TURBO_PTX_KERNELS=0 (the interpreter) and the default with the check off
// (VGPU_TURBO_OLL_CHECK=0: under turbo the host code, taken; in simple mode the interpreter again, so the test is registered both ways).
// The stored bytes must be the same. The flash kernel's two mma sum orders are measured by probes (fa_order_probe). Then the rules: a changed kernel and a diagnostic stay in the interpreter, a renamed build is taken,
// an output over an input is refused, the first launch of a key is checked, VGPU_TURBO_PTX_KERNELS=check checks every launch, and (last,
// since it turns the path off) a host result made wrong on purpose (VGPU_TURBO_OLL_TEST_FLIP) is caught by the check.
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

const char* kMmvhPtx =
#include VGPU_GGML_PTX(ggml_mmvf_half)
    ;
const char* kFaPtx =
#include VGPU_GGML_PTX(ggml_flash_np)
    ;
const char* kRopePtx =
#include VGPU_GGML_PTX(ggml_rope)
    ;

const std::string kLog = "/tmp/test_turbo_oll." + std::to_string(static_cast<long>(getpid())) + ".log";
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
  float uni(float lo, float hi) { return lo + (hi - lo) * static_cast<float>(next() % 1000001) / 1000000.0f; }
};
// A float, now and then an odd one (one in `odd`): NaN, infinities, signed zeros, subnormals, the largest finite.
uint32_t value(Rng& r, float lo, float hi, uint32_t odd) {
  if (odd && r.next() % odd == 0) {
    static constexpr uint32_t kOdd[] = {0x7FC00000u, 0x7F800001u, 0xFFC00123u, 0x7F800000u, 0xFF800000u, 0x00000000u, 0x80000000u,
                                        0x00000001u, 0x807FFFFFu, 0x00400000u, 0x7F7FFFFFu, 0xFF7FFFFFu, 0x477FE000u /* 65504 */,
                                        0x387FC000u /* 6.1e-5 */, 0x33800000u /* 2^-24 */, 0xB3000000u /* -2^-25 */};
    return kOdd[r.next() % 16];
  }
  return std::bit_cast<uint32_t>(r.uni(lo, hi));
}
// An f16 near a float in [lo, hi] (rounded to nearest by the bits), now and then an odd one: NaN, infinities, signed zeros, subnormals,
// the largest finite.
uint16_t half_value(Rng& r, float lo, float hi, uint32_t odd) {
  if (odd && r.next() % odd == 0) {
    static constexpr uint16_t kOdd[] = {0x7E00u, 0x7C01u, 0xFC00u, 0x7C00u, 0x0000u, 0x8000u, 0x0001u, 0x83FFu, 0x7BFFu, 0xFBFFu, 0x0400u, 0x8200u};
    return kOdd[r.next() % 12];
  }
  // to f16, nearest even (any f16 will do: the kernel reads it, the test does not compute with it)
  const float f = r.uni(lo, hi);
  const uint32_t u = std::bit_cast<uint32_t>(f), sign = (u >> 16) & 0x8000u;
  const float a = std::fabs(f);
  if (a >= 65520.0f) return static_cast<uint16_t>(sign | 0x7C00u);
  if (a < std::ldexp(1.0f, -14)) return static_cast<uint16_t>(sign | static_cast<uint32_t>(std::nearbyint(std::ldexp(a, 24))));
  int e;
  const float m = std::frexp(a, &e);   // a = m 2^e, m in [0.5, 1)
  uint32_t mant = static_cast<uint32_t>(std::nearbyint(std::ldexp(m, 11)));   // 1024 .. 2048
  if (mant == 2048) mant = 1024, ++e;
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e + 14) << 10) | (mant - 1024));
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
  if (check) setenv("VGPU_TURBO_OLL_CHECK", check, 1);
  else unsetenv("VGPU_TURBO_OLL_CHECK");
}

void require_same(const Outcome& a, const Outcome& b, const std::string& what) {
  if (a.out == b.out) return;
  size_t i = 0;
  while (a.out[i] == b.out[i]) ++i;
  char v[96];
  std::snprintf(v, sizeof v, " at byte %zu: interpreter 0x%02x, host 0x%02x", i, a.out[i], b.out[i]);
  throw vtest::Failure("the stored bytes differ" + std::string(v) + " (" + what + ")");
}

// ---- mul_mat_vec_f<half, half, 1, B, false> ----

constexpr int kBlocks[] = {32, 64, 96, 128, 160, 192, 224, 256};
std::string mmvh_entry(int b) { return "mul_mat_vec_fI6__halfS0_Li1ELi" + std::to_string(b) + "ELb0E"; }

struct MmvhCase {
  int block = 160;
  int32_t ncols2 = 288;   // half2 pairs a row (smollm2:135m: 288 and 768)
  uint32_t rows = 6, chan_x = 1, chan_dst = 1, samples = 1;
  bool ids = false;
  float xs = 0.1f, ys = 3.0f;   // value ranges (+-)
  uint32_t odd = 0;
  uint64_t seed = 1;
  bool out_over_x = false;      // dst placed inside x (the host code must refuse)
};

Outcome run_mmvh(const MmvhCase& c, const char* host_kernels, const std::string& text = kMmvhPtx, const char* check = "0") {
  set_mode(host_kernels, check);
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 41};
  const uint32_t ncols = 2 * static_cast<uint32_t>(std::max(c.ncols2, 0));
  const uint64_t x_elems = uint64_t(c.samples) * c.chan_x * c.rows * ncols + 64;
  const uint32_t chan_y = c.ids ? 1 : c.chan_dst;
  const uint64_t y_elems = uint64_t(c.samples) * chan_y * ncols + 64;
  const uint64_t out_elems = uint64_t(c.samples) * c.chan_dst * c.rows;
  std::vector<uint16_t> x(x_elems);
  std::vector<uint32_t> y(y_elems), ids(c.chan_dst + 8);
  for (auto& v : x) v = half_value(r, -c.xs, c.xs, c.odd);
  for (auto& v : y) v = value(r, -c.ys, c.ys, c.odd);
  for (auto& v : ids) v = r.next() % c.chan_x;
  MemoryManager mem{1ull << 27};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  const uint64_t px = mem.alloc(x_elems * 2 + 64), py = mem.alloc(y_elems * 4), pids = mem.alloc(ids.size() * 4);
  const uint64_t pd = c.out_over_x ? px + 256 : mem.alloc(out_elems * 4 + 64);
  mem.write(px, x.data(), x_elems * 2);
  mem.write(py, y.data(), y_elems * 4);
  mem.write(pids, ids.data(), ids.size() * 4);
  if (!c.out_over_x) {
    std::vector<uint8_t> fill(out_elems * 4 + 64, 0xA5);
    mem.write(pd, fill.data(), fill.size());
  }
  uint8_t fusion[32] = {};
  uint32_t chan_ratio[3], sample_ratio[3];
  fastdiv_values(c.ids ? 1 : c.chan_dst / c.chan_x, chan_ratio);
  fastdiv_values(1, sample_ratio);
  const int32_t stride_row = static_cast<int32_t>(ncols), stride_col_y2 = static_cast<int32_t>(ncols / 2), stride_col_dst = static_cast<int32_t>(c.rows);
  const int32_t s_chan_x = static_cast<int32_t>(c.rows * ncols), s_chan_y = static_cast<int32_t>(ncols), s_chan_dst = static_cast<int32_t>(c.rows);
  const int32_t s_samp_x = static_cast<int32_t>(c.chan_x * c.rows * ncols), s_samp_y = static_cast<int32_t>(chan_y * ncols),
                s_samp_dst = static_cast<int32_t>(c.chan_dst * c.rows);
  const int32_t nchan_y = static_cast<int32_t>(chan_y);
  const std::vector<std::vector<uint8_t>> args = {
      bytes_of(px), bytes_of(py), bytes_of(uint64_t{c.ids ? pids : 0}), std::vector<uint8_t>(fusion, fusion + 32), bytes_of(pd),
      bytes_of(c.ncols2), bytes_of(nchan_y), bytes_of(stride_row), bytes_of(stride_col_y2), bytes_of(stride_col_dst), bytes_of(chan_ratio),
      bytes_of(s_chan_x), bytes_of(s_chan_y), bytes_of(s_chan_dst), bytes_of(sample_ratio), bytes_of(s_samp_x), bytes_of(s_samp_y),
      bytes_of(s_samp_dst)};
  LaunchConfig cfg;
  cfg.grid = {c.rows, c.chan_dst, c.samples};
  cfg.block = {static_cast<uint32_t>(c.block), 1, 1};
  cfg.shared_bytes = c.block > 32 ? 128 : 0;   // llama.cpp: warp_size * sizeof(float) when the block has more than one warp
  Outcome o;
  o.stats = exec::launch(entry(text, mmvh_entry(c.block)), cfg, args, mem, prof);
  if (c.out_over_x) {
    o.out.resize(x_elems * 2);
    mem.read(px, o.out.data(), o.out.size());
  } else {
    o.out.resize(out_elems * 4);
    mem.read(pd, o.out.data(), o.out.size());
  }
  set_mode(nullptr, nullptr);
  return o;
}
std::string describe(const MmvhCase& c) {
  char w[200];
  std::snprintf(w, sizeof w, "mmvf<half,half,1,%d> ncols2=%d rows=%u chan=%u/%u samples=%u ids=%d xs=%g ys=%g odd=%u seed=%llu", c.block, c.ncols2,
                c.rows, c.chan_x, c.chan_dst, c.samples, c.ids, c.xs, c.ys, c.odd, static_cast<unsigned long long>(c.seed));
  return w;
}
// Every block size in llama.cpp's shapes: smollm2:135m's rows (288 and 768 pairs), a row shorter than the block, one that ends inside a
// pass, channels with a broadcast ratio and samples, expert ids; values that make subnormal and overflowing f16 products and sums.
std::vector<MmvhCase> mmvh_cases() {
  std::vector<MmvhCase> v;
  uint64_t seed = 1;
  for (int b : kBlocks)
    for (int shape = 0; shape < 6; ++shape) {
      MmvhCase c;
      c.block = b, c.seed = seed++;
      if (shape == 0) c.ncols2 = 288, c.rows = 40;
      if (shape == 1) c.ncols2 = 768, c.rows = 9, c.odd = 61;
      if (shape == 2) c.ncols2 = b / 2 + 3, c.rows = 33, c.chan_x = 2, c.chan_dst = 4, c.samples = 2;
      if (shape == 3) c.ncols2 = 3 * b + 17, c.rows = 5, c.chan_x = 6, c.chan_dst = 3, c.ids = true, c.odd = 23;
      if (shape == 4) c.ncols2 = 2 * b + 1, c.rows = 7, c.xs = 0.004f, c.ys = 0.01f;   // products and sums under 2^-14: f16 subnormals
      if (shape == 5) c.ncols2 = 0 + (b == 32 ? 0 : 1000), c.rows = 3, c.xs = 300.0f, c.ys = 300.0f;   // past 65504: infinities, NaN
      v.push_back(c);
    }
  return v;
}


// ---- flash_attn_ext_f16<64, 64, 4, 2> and <64, 64, 32, 1> (np > 1) ----

struct FaCase {
  int n1 = 4, n2 = 2;                            // the instance
  int32_t ne01 = 1, ne02 = 8, ne12 = 4, ne03 = 1, ne11 = 256;
  int32_t kv = 200;                              // with the mask: positions past kv - 1 + row are -inf (causal)
  uint32_t gx = 5;                               // blocks (stream-k)
  bool mask = true, kvmax = false, q_head_major = false;
  float scale = 0.125f;
  uint32_t odd = 0;
  uint64_t seed = 1;
  bool out_over_v = false;                       // dst placed inside V (the host code must refuse)
  bool negative = false;                         // every score below 0 (Q < 0 < K): a max of 0.6931 from rows past the bound shows
  // explicit data (the order probes): Q [seq][row][head][64] f32, K and V [seq][row][kv head][64] f16, mask [row][rows] f16
  const std::vector<uint32_t>* q = nullptr;
  const std::vector<uint16_t>*k = nullptr, *v = nullptr, *m = nullptr;
};
int fa_nb(const FaCase& c) { return c.n1 * c.n2 == 8 ? 128 : 64; }
// K, V and the mask hold every row of the last KV tile and one tile more (<4, 2> reads whole tiles: no bound check)
int64_t fa_rows(const FaCase& c) { return (c.ne11 + fa_nb(c) - 1) / fa_nb(c) * fa_nb(c) + fa_nb(c); }
std::string fa_entry(int n1, int n2) {
  return "flash_attn_ext_f16ILi64ELi64ELi" + std::to_string(n1) + "ELi" + std::to_string(n2) + "ELb0";
}
struct FaOutcome : Outcome {
  uint64_t dst_bytes = 0;
};
FaOutcome run_fa(const FaCase& c, const char* host_kernels, const std::string& text = kFaPtx, const char* check = "0") {
  set_mode(host_kernels, check);
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 31};
  constexpr int64_t D = 64;
  const int64_t ncols = int64_t(c.n1) * c.n2, rows = fa_rows(c);
  const int64_t nq = int64_t(c.ne03) * c.ne01 * c.ne02 * D, nkv = int64_t(c.ne03) * rows * c.ne12 * D, mstride = rows;
  std::vector<uint32_t> q(nq);
  std::vector<uint16_t> k(nkv), vv(nkv), mask(uint64_t(c.ne01) * mstride);
  if (c.q) q = *c.q;
  else
    for (auto& x : q) x = c.negative ? value(r, -2.0f, -0.5f, 0) : value(r, -2.0f, 2.0f, c.odd);
  if (c.k) k = *c.k, vv = *c.v;
  else {
    for (auto& h : k) h = c.negative ? half_value(r, 0.5f, 1.5f, 0) : half_value(r, -1.5f, 1.5f, c.odd);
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
  for (auto& x : kvm) x = static_cast<int32_t>(r.next() % uint32_t(c.ne11 + 2 * fa_nb(c)));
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
  cfg.shared_bytes = ncols == 8 ? 37952 : 13824;   // llama.cpp's nbytes_shared_total for these two (Ampere's configuration)
  FaOutcome o;
  o.stats = exec::launch(entry(text, fa_entry(c.n1, c.n2)), cfg, args, mem, prof);
  o.dst_bytes = c.out_over_v ? nkv * 2 : dst_elems * 4;
  o.out.resize(o.dst_bytes + meta_elems * 4);
  mem.read(c.out_over_v ? pv : pd, o.out.data(), o.dst_bytes);
  mem.read(pmeta, o.out.data() + o.dst_bytes, meta_elems * 4);
  set_mode(nullptr, nullptr);
  return o;
}
std::string describe(const FaCase& c) {
  char w[240];
  std::snprintf(w, sizeof w, "mma<64,%d,%d> ne01=%d ne02=%d ne12=%d ne03=%d ne11=%d kv=%d gx=%u mask=%d kvmax=%d qhm=%d odd=%u seed=%llu", c.n1,
                c.n2, c.ne01, c.ne02, c.ne12, c.ne03, c.ne11, c.kv, c.gx, c.mask, c.kvmax, c.q_head_major, c.odd,
                static_cast<unsigned long long>(c.seed));
  return w;
}
// <4, 2> in shapes of a decode (one to a few rows, a GQA ratio of 2, a cache padded to 256, grids that split a tile between blocks or give
// a block several); <32, 1> in shapes of a short prompt (rows that end inside the column tile, a KV length that ends inside a KV tile, so
// the bound check and warp 1's max over rows past it, no mask); KV_max, two sequences, odd values.
std::vector<FaCase> fa_cases() {
  std::vector<FaCase> v;
  uint64_t seed = 1;
  for (const auto& in : {std::pair{4, 2}, std::pair{32, 1}})
    for (int shape = 0; shape < 9; ++shape) {
      FaCase c;
      c.n1 = in.first, c.n2 = in.second, c.seed = seed++;
      if (c.n2 == 2) {
        c.ne02 = 16, c.ne12 = 8;
        if (shape == 0) c.ne01 = 1, c.ne11 = 256, c.kv = 37, c.gx = 8;
        if (shape == 1) c.ne01 = 1, c.ne11 = 512, c.kv = 300, c.gx = 80, c.odd = 701;
        if (shape == 2) c.ne01 = 3, c.ne03 = 2, c.ne11 = 256, c.kv = 129, c.gx = 3, c.kvmax = true;
        if (shape == 3) c.ne01 = 1, c.ne11 = 768, c.kv = 700, c.gx = 13, c.q_head_major = true;
        if (shape == 4) c.ne01 = 6, c.ne11 = 384, c.kv = 200, c.gx = 40, c.scale = 1.0f, c.odd = 997;
        if (shape == 5) c.ne01 = 1, c.ne02 = 2, c.ne12 = 1, c.ne11 = 1024, c.kv = 1000, c.gx = 5;
        if (shape == 6) c.ne01 = 2, c.ne11 = 256, c.kv = 250, c.gx = 1, c.kvmax = true;
        if (shape == 7) c.ne01 = 1, c.ne11 = 256, c.kv = 180, c.gx = 7, c.negative = true;
        if (shape == 8) c.ne01 = 4, c.ne02 = 32, c.ne12 = 16, c.ne11 = 2048, c.kv = 1500, c.gx = 160, c.odd = 4001;
      } else {
        c.ne02 = 9, c.ne12 = 3;
        if (shape == 0) c.ne01 = 20, c.ne11 = 100, c.kv = 80, c.gx = 9;
        if (shape == 1) c.ne01 = 32, c.ne11 = 64, c.kv = 40, c.gx = 4, c.odd = 503;
        if (shape == 2) c.ne01 = 7, c.ne03 = 2, c.ne11 = 129, c.kv = 120, c.gx = 25, c.kvmax = true;
        if (shape == 3) c.ne01 = 45, c.ne11 = 300, c.kv = 260, c.gx = 50, c.q_head_major = true;
        if (shape == 4) c.ne01 = 32, c.ne11 = 70, c.kv = 70, c.gx = 7, c.mask = false, c.scale = 1.0f, c.odd = 1999;
        if (shape == 5) c.ne01 = 1, c.ne02 = 2, c.ne12 = 1, c.ne11 = 33, c.kv = 30, c.gx = 2;
        if (shape == 6) c.ne01 = 17, c.ne11 = 200, c.kv = 1 << 20, c.gx = 3, c.mask = false;
        // the bound check's missing warp offset: with every score below 0, warp 1's max over rows past the bound (0 + 0.6931) is the
        // block's, in the last KV tile (6 and 40 rows in it) and in the only one
        if (shape == 7) c.ne01 = 32, c.ne11 = 70, c.kv = 1 << 20, c.gx = 4, c.mask = false, c.negative = true;
        if (shape == 8) c.ne01 = 12, c.ne11 = 40, c.kv = 30, c.gx = 5, c.negative = true;
      }
      v.push_back(c);
    }
  return v;
}

// THE ORDER PROBES (as test_turbo_flash.cpp's for 0049's two instances; see there): measure, in the interpreter (turbo's mma.sync), the
// order in which each instance sums the 64 products of a KQ entry, and the 16 rows of one VKQ mma.
//   KQ: K row 0 is 2^13 everywhere and row 1 zero (both rows of warp 0), the mask hides every other row; column (pair r, group g) has
//       Q = 2^12, -2^12 at k = 2r, 2r + 1 and 2^(b - 17) at k = 4g + b; its score is seen through the softmax (P1 / (P0 + P1)) and decoded by
//       16 calibration columns. The other warps have no row: their max stays -FLT_MAX/2 and their weight in the combine is 0.
//   VKQ: Q zero (every P the same, 0.5 as a half; every warp's max the same, so every combine weight 1), two KV tiles split between two
//       blocks so that the first block's (unnormalised) result goes to the fixup buffer: column d = 2r + g of V has 2^10, -2^10 at rows 2r,
//       2r + 1 and the f16 subnormal 2^(b - 23) at row 8g + b, all in warp 0's first 16 rows (the other rows zero).
template <int N>
struct ChainN {
  bool ok = true;
  int at[N];
};
template <int N>
ChainN<N> chain_from(const bool (&later)[N / 2][N]) {
  ChainN<N> c;
  int pos[N / 2];
  std::fill(c.at, c.at + N, -1);
  for (int r = 0; r < N / 2; ++r) {
    int n = 0;
    for (int k = 0; k < N; ++k) n += later[r][k];
    pos[r] = N - 2 - n;
    if (pos[r] < 0 || c.at[pos[r]] != -1) return c.ok = false, c;
    c.at[pos[r]] = 2 * r, c.at[pos[r] + 1] = 2 * r + 1;
  }
  for (int r = 0; r < N / 2; ++r)
    for (int k = 0; k < N; ++k)
      if (k / 2 != r && later[r][k] != (pos[k / 2] > pos[r])) c.ok = false;
  return c;
}
template <int N>
void print_chain(const char* what, const ChainN<N>& c) {
  std::printf("  %s order: %s\n   ", what, c.ok ? "consistent" : "NOT consistent");
  for (int i = 0; i < N; ++i) std::printf("%d%s", c.at[i], i % 32 == 31 ? "\n   " : " ");
  std::printf("\n");
}

ChainN<64> fa_kq_order(int n1, int n2) {
  FaCase c;
  c.n1 = n1, c.n2 = n2, c.ne01 = 64, c.ne02 = 10, c.ne12 = 5, c.ne11 = 64, c.scale = 1.0f, c.gx = static_cast<uint32_t>(c.ne02 / n2);
  const int64_t rows = fa_rows(c);
  std::vector<uint32_t> q(uint64_t(c.ne01) * c.ne02 * 64, 0);
  std::vector<uint16_t> k(uint64_t(rows) * c.ne12 * 64, 0), v(k.size(), 0), m(uint64_t(c.ne01) * rows, 0xFC00u);
  for (int h = 0; h < c.ne12; ++h)
    for (int d = 0; d < 64; ++d) k[(0 * c.ne12 + h) * 64 + d] = 0x7000u /* 2^13 */, v[(1 * c.ne12 + h) * 64 + d] = 0x3C00u /* 1 */;
  for (int j = 0; j < c.ne01; ++j) m[j * rows + 0] = m[j * rows + 1] = 0;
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
  const FaOutcome o = run_fa(c, "0");
  const auto out = [&](int x) { uint32_t u; std::memcpy(&u, o.out.data() + uint64_t(x) * 256, 4); return u; };
  bool later[32][64] = {};
  ChainN<64> bad;
  bad.ok = false;
  for (int x = 0; x < 512; ++x) {
    int n = -1;
    for (int t = 0; t < 16; ++t)
      if (out(512 + t) == out(x)) n = t;
    if (n < 0) return bad;
    for (int b = 0; b < 4; ++b)
      if (n >> b & 1) later[x / 16][4 * (x % 16) + b] = true;
  }
  return chain_from<64>(later);
}

ChainN<16> fa_vkq_order(int n1, int n2) {
  FaCase c;
  c.n1 = n1, c.n2 = n2, c.ne01 = 1, c.ne02 = n2, c.ne12 = 1, c.ne11 = 2 * fa_nb(c), c.kv = 1 << 20, c.scale = 1.0f, c.gx = 2;
  const int64_t rows = fa_rows(c);
  std::vector<uint32_t> q(uint64_t(c.ne01) * c.ne02 * 64, 0);
  std::vector<uint16_t> k(uint64_t(rows) * 64, 0), v(k.size(), 0), m(uint64_t(c.ne01) * rows, 0);
  for (int r = 0; r < 8; ++r)
    for (int g = 0; g < 2; ++g) {
      const int d = 2 * r + g;
      v[uint64_t(2 * r) * 64 + d] = 0x6400u /* 2^10 */, v[uint64_t(2 * r + 1) * 64 + d] = 0xE400u /* -2^10 */;
      for (int b = 0; b < 8; ++b)
        if (8 * g + b != 2 * r && 8 * g + b != 2 * r + 1) v[uint64_t(8 * g + b) * 64 + d] = static_cast<uint16_t>(2u << b);
    }
  c.q = &q, c.k = &k, c.v = &v, c.m = &m;
  const FaOutcome o = run_fa(c, "0");
  bool later[8][16] = {};
  ChainN<16> bad;
  bad.ok = false;
  // block 0 ends inside the tile: its result (column 0) at the fixup data, gx * 2 * ncols float2 into the buffer
  const uint64_t at = o.dst_bytes + uint64_t(c.gx) * 2 * (n1 * n2) * 8;
  for (int r = 0; r < 8; ++r)
    for (int g = 0; g < 2; ++g) {
      float f;
      std::memcpy(&f, o.out.data() + at + uint64_t(2 * r + g) * 4, 4);
      const double units = std::ldexp(static_cast<double>(f), 24);
      const long bits = std::lround(units);
      if (std::fabs(units - static_cast<double>(bits)) > 1e-6 || bits < 0 || bits > 255) return bad;
      for (int b = 0; b < 8; ++b)
        if (bits >> b & 1) later[r][8 * g + b] = true;
    }
  return chain_from<16>(later);
}


// ---- rope_norm<true, false, float, float | half> ----

struct RopeCase {
  bool half = false;                 // dst half (the K cache form, with set_rows) or float
  int32_t ne0 = 64, heads = 9, tokens = 5, n_dims = 64;
  int32_t pad = 0;                   // x rows of ne0 + pad floats (a view)
  float freq_base = 10000.0f, freq_scale = 1.0f, ext_factor = 0.0f, attn_factor = 1.0f, corr0 = 0.0f, corr1 = 0.0f;
  int32_t pos0 = 0, pos_step = 1;    // positions pos0 + t pos_step
  bool set_rows = false;             // dst rows at row_indices[token] (slots of a cache of 2 tokens + 7)
  uint32_t bx = 1, by = 256;         // the block (llama.cpp: 1 x 256)
  uint32_t odd = 0;
  uint64_t seed = 1;
  bool out_over_x = false;
};
struct RopeOutcome : Outcome {};
RopeOutcome run_rope(const RopeCase& c, const char* host_kernels, const std::string& text = kRopePtx, const char* check = "0") {
  set_mode(host_kernels, check);
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 53};
  const int32_t s1 = c.ne0 + c.pad, s2 = s1 * c.heads, nr = c.heads * c.tokens;
  const uint64_t x_elems = uint64_t(s2) * c.tokens + 64;
  std::vector<uint32_t> x(x_elems);
  for (auto& v : x) v = value(r, -4.0f, 4.0f, c.odd);
  std::vector<int32_t> pos(c.tokens + 4);
  for (int32_t t = 0; t < static_cast<int32_t>(pos.size()); ++t) pos[t] = c.pos0 + t * c.pos_step;
  const int32_t slots = 2 * c.tokens + 7;
  std::vector<int64_t> ridx(c.tokens + 4);
  {
    std::vector<int64_t> perm(slots);
    for (int32_t i = 0; i < slots; ++i) perm[i] = i;
    for (int32_t i = slots - 1; i > 0; --i) std::swap(perm[i], perm[r.next() % uint32_t(i + 1)]);
    for (size_t t = 0; t < ridx.size(); ++t) ridx[t] = perm[t % slots];
  }
  const uint32_t esz = c.half ? 2 : 4;
  const uint64_t dst_elems = c.set_rows ? uint64_t(slots) * c.heads * c.ne0 + 64 : uint64_t(nr) * c.ne0 + 64;
  MemoryManager mem{1ull << 27};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  const uint64_t px = mem.alloc(x_elems * 4), ppos = mem.alloc(pos.size() * 4), pri = mem.alloc(ridx.size() * 8);
  const uint64_t pd = c.out_over_x ? px + 64 : mem.alloc(dst_elems * esz + 64);
  mem.write(px, x.data(), x_elems * 4);
  mem.write(ppos, pos.data(), pos.size() * 4);
  mem.write(pri, ridx.data(), ridx.size() * 8);
  if (!c.out_over_x) {
    std::vector<uint8_t> fill(dst_elems * esz, 0xA5);
    mem.write(pd, fill.data(), fill.size());
  }
  const float theta_scale = std::pow(c.freq_base, -2.0f / static_cast<float>(c.n_dims));
  const float corr[2] = {c.corr0, c.corr1};
  const int32_t srs = c.set_rows ? c.heads * c.ne0 : 0;
  const std::vector<std::vector<uint8_t>> args = {
      bytes_of(px), bytes_of(pd), bytes_of(c.ne0), bytes_of(c.heads), bytes_of(s1), bytes_of(s2), bytes_of(c.n_dims), bytes_of(ppos),
      bytes_of(c.freq_scale), bytes_of(c.ext_factor), bytes_of(c.attn_factor), bytes_of(corr), bytes_of(theta_scale), bytes_of(uint64_t{0}),
      bytes_of(uint64_t{c.set_rows ? pri : 0}), bytes_of(srs)};
  LaunchConfig cfg;
  cfg.grid = {static_cast<uint32_t>(nr) / c.bx + (static_cast<uint32_t>(nr) % c.bx != 0), (static_cast<uint32_t>(c.ne0) + 2 * c.by - 1) / (2 * c.by), 1};
  cfg.block = {c.bx, c.by, 1};
  RopeOutcome o;
  o.stats = exec::launch(entry(text, c.half ? "rope_normILb1ELb0Ef6__half" : "rope_normILb1ELb0EffEv"), cfg, args, mem, prof);
  o.out.resize(c.out_over_x ? x_elems * 4 : dst_elems * esz);
  mem.read(c.out_over_x ? px : pd, o.out.data(), o.out.size());
  set_mode(nullptr, nullptr);
  return o;
}
std::string describe(const RopeCase& c) {
  char w[260];
  std::snprintf(w, sizeof w, "rope<%s> ne0=%d heads=%d tokens=%d n_dims=%d pad=%d fs=%g ext=%g attn=%g corr=%g,%g pos=%d+%d set_rows=%d block=%ux%u odd=%u seed=%llu",
                c.half ? "half" : "float", c.ne0, c.heads, c.tokens, c.n_dims, c.pad, c.freq_scale, c.ext_factor, c.attn_factor, c.corr0, c.corr1,
                c.pos0, c.pos_step, c.set_rows, c.bx, c.by, c.odd, static_cast<unsigned long long>(c.seed));
  return w;
}
// Both forms in llama.cpp's shapes (head size 64, a decode's one token and a prefill's many, the half form writing K's cache rows), a
// partial rotation (n_dims < ne0: the copy), a view (x rows with padding), YaRN (ext_factor, freq_scale, corr dims), large and zero
// positions, odd values (NaN, infinities, subnormals), other blocks; and the launches a rows count does not divide.
std::vector<RopeCase> rope_cases() {
  std::vector<RopeCase> v;
  uint64_t seed = 1;
  for (bool half : {false, true})
    for (int shape = 0; shape < 7; ++shape) {
      RopeCase c;
      c.half = half, c.seed = seed++, c.set_rows = half;
      if (shape == 0) c.tokens = 1, c.heads = 16, c.pos0 = 37;
      if (shape == 1) c.tokens = 40, c.heads = 9, c.pos0 = 0, c.odd = 97;
      if (shape == 2) c.tokens = 3, c.n_dims = 32, c.pad = 6, c.pos0 = 1000;
      if (shape == 3) c.tokens = 6, c.ext_factor = 0.5f, c.freq_scale = 0.25f, c.corr0 = 7.5f, c.corr1 = 21.0f, c.attn_factor = 1.25f, c.pos0 = 30000, c.pos_step = 9;
      if (shape == 4) c.tokens = 2, c.ne0 = 128, c.n_dims = 128, c.pos0 = 131072, c.pos_step = 77777, c.bx = 3, c.by = 32;
      if (shape == 5) c.tokens = 5, c.ne0 = 1100, c.n_dims = 1000, c.heads = 2, c.freq_base = 1e6f;   // more than one block of pairs
      if (shape == 6) c.tokens = 4, c.ext_factor = 1.0f, c.freq_scale = 1.0f, c.corr0 = 30.0f, c.corr1 = 10.0f, c.odd = 13, c.set_rows = false;
      v.push_back(c);
    }
  return v;
}

}  // namespace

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

VTEST(mmvh_same_bytes) {
  int taken = 0, n = 0;
  uint64_t finite = 0, stored = 0, inf_nan = 0;
  for (const MmvhCase& c : mmvh_cases()) {
    const Outcome a = run_mmvh(c, "0"), b = run_mmvh(c, nullptr);
    VCHECK(a.stats.instructions > 0);
    require_same(a, b, describe(c));
    taken += b.stats.instructions == 0;
    ++n;
    for (size_t i = 0; i + 4 <= a.out.size(); i += 4) {
      uint32_t u;
      std::memcpy(&u, a.out.data() + i, 4);
      stored += u != 0xA5A5A5A5u;
      finite += u != 0xA5A5A5A5u && (u & 0x7F800000u) != 0x7F800000u;
      inf_nan += (u & 0x7F800000u) == 0x7F800000u;
    }
  }
  std::printf("mmvf half: %d cases (8 block sizes), %d taken; %llu outputs (%llu finite, %llu inf or NaN)\n", n, taken,
              static_cast<unsigned long long>(stored), static_cast<unsigned long long>(finite), static_cast<unsigned long long>(inf_nan));
  VCHECK(finite > stored / 2 && inf_nan > 0);
  VCHECK_EQ(taken, turbo_mode() ? n : 0);
}

VTEST(one_host_thread_gives_the_same_bytes) {
  setenv("VGPU_THREADS", "1", 1);
  MmvhCase c;
  c.rows = 500, c.ncols2 = 288, c.odd = 77, c.seed = 3;
  const Outcome one = run_mmvh(c, nullptr);
  unsetenv("VGPU_THREADS");
  require_same(run_mmvh(c, "0"), one, "mmvf half one thread");
  VCHECK_EQ(one.stats.instructions == 0, turbo_mode());
}

// The identity: a rebuild that renames registers and labels is the same kernel; a changed instruction is another.
std::string renumbered(std::string text) {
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
  const std::string other = renumbered(kMmvhPtx);
  VCHECK(other != kMmvhPtx);
  for (int b : kBlocks) {
    VCHECK_EQ(ptxk_test::canonical_print(entry(other, mmvh_entry(b))), ptxk_test::canonical_print(entry(kMmvhPtx, mmvh_entry(b))));
    MmvhCase c;
    c.block = b, c.seed = 100 + b;
    const Outcome a = run_mmvh(c, "0"), o = run_mmvh(c, nullptr, other);
    require_same(a, o, "renumbered build " + describe(c));
    VCHECK_EQ(o.stats.instructions == 0, turbo_mode());
  }
}

VTEST(a_changed_kernel_stays_in_the_interpreter) {
  // each block size with its f16 add made a subtraction (the first one of the entry)
  for (int b : kBlocks) {
    const std::string name = mmvh_entry(b);
    std::string text = kMmvhPtx;
    const size_t e = text.find(name);
    const size_t at = text.find("add.f16x2", e);
    VCHECK(e != std::string::npos && at != std::string::npos);
    text.replace(at, 9, "sub.f16x2");
    VCHECK(ptxk_test::canonical_print(entry(text, name)) != ptxk_test::canonical_print(entry(kMmvhPtx, name)));
    MmvhCase c;
    c.block = b;
    VCHECK(run_mmvh(c, nullptr, text).stats.instructions > 0);
  }
}

VTEST(an_output_inside_an_input_stays_in_the_interpreter) {
  setenv("VGPU_THREADS", "1", 1);
  MmvhCase c;
  c.out_over_x = true, c.rows = 64;
  const Outcome a = run_mmvh(c, "0"), b = run_mmvh(c, nullptr);
  unsetenv("VGPU_THREADS");
  VCHECK(b.stats.instructions > 0);
  require_same(a, b, "mmvf half over its x");
}

VTEST(a_diagnostic_keeps_the_interpreter_and_force_overrides_it) {
  MmvhCase c;
  const Outcome plain = run_mmvh(c, "0");
  setenv("VGPU_COUNTERS", "1", 1);
  const Outcome with_diag = run_mmvh(c, nullptr), forced = run_mmvh(c, "force");
  unsetenv("VGPU_COUNTERS");
  VCHECK(with_diag.stats.instructions > 0);
  VCHECK_EQ(forced.stats.instructions == 0, turbo_mode());
  require_same(plain, with_diag, "diagnostic");
  require_same(plain, forced, "forced");
}

VTEST(the_first_launch_of_a_key_is_checked) {
  MmvhCase c;
  c.rows = 77, c.ncols2 = 301, c.seed = 777;   // a key no other test makes
  const Outcome plain = run_mmvh(c, "0");
  const Outcome first = run_mmvh(c, nullptr, kMmvhPtx, nullptr), second = run_mmvh(c, nullptr, kMmvhPtx, nullptr);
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
  int n = 0;
  for (const MmvhCase& k : mmvh_cases())
    if (++n % 3 == 0) require_same(run_mmvh(k, "0"), run_mmvh(k, "check"), "check " + describe(k));
}

VTEST(fa_same_bytes) {
  int taken = 0, n = 0, inst = 0;
  uint64_t stored = 0, finite = 0, fixup = 0;
  for (const FaCase& c : fa_cases()) {
    const FaOutcome a = run_fa(c, "0"), b = run_fa(c, nullptr);
    VCHECK(a.stats.instructions > 0);
    require_same(a, b, describe(c));
    taken += b.stats.instructions == 0;
    ++n;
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
  for (const auto& e : module_of(kFaPtx).entries) inst += e.name.find("flash_attn_ext_f16") != std::string::npos;
  std::printf("mma np>1: %d instances, %d cases, %d taken; %llu outputs stored (%llu finite), %llu words of fixup data and meta\n", inst, n,
              taken, static_cast<unsigned long long>(stored), static_cast<unsigned long long>(finite), static_cast<unsigned long long>(fixup));
  VCHECK(finite > stored / 2 && fixup > 0);
  VCHECK_EQ(inst, 2);
  VCHECK_EQ(taken, turbo_mode() ? n : 0);
}

VTEST(fa_order_probe) {
  if (!turbo_mode()) return;   // (the order is turbo's mma.sync: simple mode is the card's model and never takes the host path)
  for (const auto& in : {std::pair{4, 2}, std::pair{32, 1}}) {
    std::printf("  flash_attn_ext_f16<64, 64, %d, %d>\n", in.first, in.second);
    const ChainN<64> kq = fa_kq_order(in.first, in.second);
    const ChainN<16> vkq = fa_vkq_order(in.first, in.second);
    print_chain("KQ  (k)", kq);
    print_chain("VKQ (row of 16)", vkq);
    VCHECK(kq.ok && vkq.ok);
    for (int i = 0; i < 64; ++i) VCHECK(kq.at[i] == i);    // kFaKqChain: in order
    for (int i = 0; i < 16; ++i) VCHECK(vkq.at[i] == i);   // kFaVkqChain: in order
  }
}

VTEST(fa_one_host_thread_gives_the_same_bytes) {
  setenv("VGPU_THREADS", "1", 1);
  FaCase c;
  c.ne01 = 1, c.ne11 = 1024, c.kv = 900, c.gx = 37, c.odd = 300, c.seed = 11;
  const FaOutcome one = run_fa(c, nullptr);
  unsetenv("VGPU_THREADS");
  require_same(run_fa(c, "0"), one, "mma np>1 one thread");
  VCHECK_EQ(one.stats.instructions == 0, turbo_mode());
}

VTEST(fa_renamed_build_taken_changed_build_not) {
  const std::string other = renumbered(kFaPtx);
  for (const auto& in : {std::pair{4, 2}, std::pair{32, 1}}) {
    const std::string name = fa_entry(in.first, in.second);
    VCHECK_EQ(ptxk_test::canonical_print(entry(other, name)), ptxk_test::canonical_print(entry(kFaPtx, name)));
    FaCase c;
    c.n1 = in.first, c.n2 = in.second, c.ne02 = 4, c.ne12 = 2, c.ne01 = in.second == 2 ? 1 : 9, c.ne11 = 150, c.gx = 3, c.seed = 5;
    const FaOutcome a = run_fa(c, "0"), b = run_fa(c, nullptr, other);
    require_same(a, b, "renumbered build " + describe(c));
    VCHECK_EQ(b.stats.instructions == 0, turbo_mode());
    // the max offset (ln 2) changed in its first use
    std::string text = kFaPtx;
    const size_t e = text.find(name), at = text.find("0f3F316F00", e);
    VCHECK(e != std::string::npos && at != std::string::npos);
    text.replace(at, 10, "0f3F300000");
    VCHECK(ptxk_test::canonical_print(entry(text, name)) != ptxk_test::canonical_print(entry(kFaPtx, name)));
    VCHECK(run_fa(c, nullptr, text).stats.instructions > 0);
  }
}

VTEST(fa_output_inside_its_input_stays_in_the_interpreter) {
  setenv("VGPU_THREADS", "1", 1);
  FaCase c;
  c.out_over_v = true, c.ne01 = 3, c.gx = 3;
  const FaOutcome a = run_fa(c, "0"), b = run_fa(c, nullptr);
  unsetenv("VGPU_THREADS");
  VCHECK(b.stats.instructions > 0);
  require_same(a, b, "mma np>1 over its V");
}

VTEST(fa_first_launch_checked_and_check_mode) {
  FaCase c;
  c.ne01 = 1, c.ne11 = 640, c.kv = 555, c.gx = 11, c.seed = 4242;   // a key no other test makes
  const FaOutcome plain = run_fa(c, "0");
  const FaOutcome first = run_fa(c, nullptr, kFaPtx, nullptr), second = run_fa(c, nullptr, kFaPtx, nullptr);
  require_same(plain, first, "checked");
  require_same(plain, second, "trusted");
  VCHECK(first.stats.instructions > 0);
  VCHECK_EQ(second.stats.instructions == 0, turbo_mode());
  for (const FaCase& k : fa_cases()) require_same(run_fa(k, "0"), run_fa(k, "check"), "check " + describe(k));
}

VTEST(rope_same_bytes) {
  int taken = 0, n = 0;
  uint64_t stored = 0;
  for (const RopeCase& c : rope_cases()) {
    const RopeOutcome a = run_rope(c, "0"), b = run_rope(c, nullptr);
    VCHECK(a.stats.instructions > 0);
    require_same(a, b, describe(c));
    taken += b.stats.instructions == 0;
    ++n;
    for (uint8_t byte : a.out) stored += byte != 0xA5;
  }
  std::printf("rope: %d cases, %d taken; %llu bytes stored\n", n, taken, static_cast<unsigned long long>(stored));
  VCHECK(stored > 0);
  VCHECK_EQ(taken, turbo_mode() ? n : 0);
}

VTEST(rope_rules) {
  // a renamed build is taken, a changed one is not (the cos made a sin), an output over x is refused, one host thread, check mode
  const std::string other = renumbered(kRopePtx);
  for (bool half : {false, true}) {
    RopeCase c;
    c.half = half, c.set_rows = half, c.seed = 70 + half;
    const RopeOutcome a = run_rope(c, "0"), b = run_rope(c, nullptr, other);
    require_same(a, b, "renumbered " + describe(c));
    VCHECK_EQ(b.stats.instructions == 0, turbo_mode());
    std::string text = kRopePtx;
    const size_t e = text.find(half ? "rope_normILb1ELb0Ef6__half" : "rope_normILb1ELb0EffEv"), at = text.find("cos.approx", e);
    VCHECK(e != std::string::npos && at != std::string::npos);
    text.replace(at, 3, "sin");
    VCHECK(run_rope(c, nullptr, text).stats.instructions > 0);
    require_same(a, run_rope(c, "check"), "check " + describe(c));
  }
  setenv("VGPU_THREADS", "1", 1);
  RopeCase o;
  o.out_over_x = true, o.tokens = 3;
  const RopeOutcome a = run_rope(o, "0"), b = run_rope(o, nullptr);
  RopeCase big;
  big.tokens = 300, big.heads = 9, big.odd = 50, big.seed = 9;
  const RopeOutcome one = run_rope(big, nullptr);
  unsetenv("VGPU_THREADS");
  VCHECK(b.stats.instructions > 0);
  require_same(a, b, "rope over its x");
  require_same(run_rope(big, "0"), one, "rope one thread");
  VCHECK_EQ(one.stats.instructions == 0, turbo_mode());
}

// Last: a mismatch turns the path off for the kernel's build, for the rest of the process.
VTEST(zz_mismatch_turns_the_path_off) {
  std::remove(kLog.c_str());
  if (!turbo_mode()) return;
  MmvhCase c;
  c.seed = 99, c.rows = 3;
  const Outcome a = run_mmvh(c, "0");
  setenv("VGPU_TURBO_OLL_TEST_FLIP", "1", 1);
  const Outcome b = run_mmvh(c, nullptr, kMmvhPtx, "1");   // checked: the interpreter's bytes stay, the difference is seen
  unsetenv("VGPU_TURBO_OLL_TEST_FLIP");
  require_same(a, b, "flipped and checked");
  VCHECK(b.stats.instructions > 0);
  const Outcome d = run_mmvh(c, nullptr);   // trusted at once, but the build is off now
  require_same(a, d, "after the mismatch");
  VCHECK(d.stats.instructions > 0);
}

VTEST_MAIN
