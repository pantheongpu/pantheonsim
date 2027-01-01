// Round 28 part T (patch 0076, docs/fusion-r28.md): llama.cpp's FUSED F16 matrix-vector product runs as host code under turbo
// (include/vgpu/exec/ptx_host_kernels_r28_fusion.inc, asked by ptx_host_kernels_oll.inc), against the PTX interpreter running the same kernel.
//
// The kernels are Ollama v0.21.0's cuda_v13 libggml-cuda.so's (llama.cpp is MIT licensed), the entries of that library's sm_86 PTX unchanged:
// ggml_mmvf_half_fused.ptx.inc (mul_mat_vec_f<half, float, 1, B, true> and <half, half, 1, B, true> for the eight block sizes B = 32 .. 256). Every case builds the buffers
// and the launch llama.cpp makes with ggml-cuda's fusion on (F16 rows of the up and the gate matrix, an f32 vector per channel, the biases,
// channels and samples with broadcast ratios, or expert ids), with data that includes NaN, infinities, signed zeros, subnormals and sums past
// the largest finite float, and runs it twice: VGPU_TURBO_PTX_KERNELS=0 (the interpreter) and the default with the check off
// (VGPU_TURBO_OLL_CHECK=0: under turbo the host code, taken; in simple mode the interpreter again, so the test is registered both ways).
// The stored bytes must be the same. Then the rules: the forms not written (GEGLU, SWIGLU_OAI, a fusion argument with nothing in it) and an
// output that lies on the vector (the launch Ollama makes: the host code takes it only once VGPU_HOST_GPU_FUSION has given it a copy) stay in
// the interpreter, a changed kernel stays there, the first launch of a key is checked, VGPU_TURBO_PTX_KERNELS=check checks every launch, one
// host thread gives the same bytes, and (last, since it turns the path off) a host result made wrong on purpose is caught by the check.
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

const char* kFusedPtx =
#include VGPU_GGML_PTX(ggml_mmvf_half_fused)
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
  float uni(float lo, float hi) { return lo + (hi - lo) * static_cast<float>(next() % 1000001) / 1000000.0f; }
};
uint32_t value(Rng& r, float lo, float hi, uint32_t odd) {
  if (odd && r.next() % odd == 0) {
    static constexpr uint32_t kOdd[] = {0x7FC00000u, 0x7F800001u, 0xFFC00123u, 0x7F800000u, 0xFF800000u, 0x00000000u, 0x80000000u, 0x00000001u,
                                        0x807FFFFFu, 0x00400000u, 0x7F7FFFFFu, 0xFF7FFFFFu, 0x477FE000u, 0x387FC000u, 0x33800000u, 0xB3000000u};
    return kOdd[r.next() % 16];
  }
  return std::bit_cast<uint32_t>(r.uni(lo, hi));
}
uint16_t half_value(Rng& r, float lo, float hi, uint32_t odd) {
  if (odd && r.next() % odd == 0) {
    static constexpr uint16_t kOdd[] = {0x7E00u, 0x7C01u, 0xFC00u, 0x7C00u, 0x0000u, 0x8000u, 0x0001u, 0x83FFu, 0x7BFFu, 0xFBFFu, 0x0400u, 0x8200u};
    return kOdd[r.next() % 12];
  }
  const float f = r.uni(lo, hi);
  const uint32_t u = std::bit_cast<uint32_t>(f), sign = (u >> 16) & 0x8000u;
  const float a = std::fabs(f);
  if (a >= 65520.0f) return static_cast<uint16_t>(sign | 0x7C00u);
  if (a < std::ldexp(1.0f, -14)) return static_cast<uint16_t>(sign | static_cast<uint32_t>(std::nearbyint(std::ldexp(a, 24))));
  int e;
  const float m = std::frexp(a, &e);
  uint32_t mant = static_cast<uint32_t>(std::nearbyint(std::ldexp(m, 11)));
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

constexpr int kBlocks[] = {32, 64, 96, 128, 160, 192, 224, 256};
// acc_half: mul_mat_vec_f<half, half, 1, B, true> (f16 sums); else <half, float, 1, B, true> (f32 sums)
std::string fused_entry(int b, bool acc_half) { return std::string("mul_mat_vec_fI6__half") + (acc_half ? "S0_" : "f") + "Li1ELi" + std::to_string(b) + "ELb1E"; }

struct Case {
  int block = 160;
  bool acc_half = false;
  int32_t ncols2 = 288;   // half2 pairs a row (smollm2:135m: 288)
  uint32_t rows = 6, chan_x = 1, chan_dst = 1, samples = 1;
  bool ids = false;
  bool gate = true, bias = false, gate_bias = false;
  uint32_t glu = 2;       // ggml_glu_op: 0 REGLU, 1 GEGLU, 2 SWIGLU, 3 SWIGLU_OAI
  float xs = 0.1f, ys = 3.0f;   // value ranges (+-)
  uint32_t odd = 0;
  uint64_t seed = 1;
  bool out_over_y = false;      // dst is y (Ollama v0.21.0's launch for smollm2:135m: the host code must refuse)
};

Outcome run(const Case& c, const char* host_kernels, const std::string& text = kFusedPtx, const char* check = "0") {
  set_mode(host_kernels, check);
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 76};
  const uint32_t ncols = 2 * static_cast<uint32_t>(std::max(c.ncols2, 0));
  const uint64_t x_elems = uint64_t(c.samples) * c.chan_x * c.rows * ncols + 64;
  const uint32_t chan_y = c.ids ? 1 : c.chan_dst;
  const uint64_t y_elems = uint64_t(c.samples) * chan_y * ncols + 64;
  const uint64_t out_elems = uint64_t(c.samples) * c.chan_dst * c.rows;
  const uint64_t bias_elems = uint64_t(c.samples) * std::max(c.chan_dst, c.chan_x) * c.rows + 64;
  std::vector<uint16_t> x(x_elems), g(x_elems);
  std::vector<uint32_t> y(y_elems), ids(c.chan_dst + 8), xb(bias_elems), gb(bias_elems);
  for (auto& v : x) v = half_value(r, -c.xs, c.xs, c.odd);
  for (auto& v : g) v = half_value(r, -c.xs, c.xs, c.odd);
  for (auto& v : y) v = value(r, -c.ys, c.ys, c.odd);
  for (auto& v : xb) v = value(r, -1.0f, 1.0f, c.odd);
  for (auto& v : gb) v = value(r, -1.0f, 1.0f, c.odd);
  for (auto& v : ids) v = r.next() % c.chan_x;
  MemoryManager mem{1ull << 27};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  const uint64_t px = mem.alloc(x_elems * 2 + 64), pg = mem.alloc(x_elems * 2 + 64), py = mem.alloc(std::max(y_elems, out_elems + 64) * 4),
                 pids = mem.alloc(ids.size() * 4), pxb = mem.alloc(bias_elems * 4), pgb = mem.alloc(bias_elems * 4);
  const uint64_t pd = c.out_over_y ? py : mem.alloc(out_elems * 4 + 64);
  mem.write(px, x.data(), x_elems * 2);
  mem.write(pg, g.data(), x_elems * 2);
  mem.write(py, y.data(), y_elems * 4);
  mem.write(pids, ids.data(), ids.size() * 4);
  mem.write(pxb, xb.data(), bias_elems * 4);
  mem.write(pgb, gb.data(), bias_elems * 4);
  if (!c.out_over_y) {
    std::vector<uint8_t> fill(out_elems * 4 + 64, 0xA5);
    mem.write(pd, fill.data(), fill.size());
  }
  // ggml_cuda_mm_fusion_args_device: x_bias, gate, gate_bias, glu_op
  uint8_t fusion[32] = {};
  const uint64_t f_bias = c.bias ? pxb : 0, f_gate = c.gate ? pg : 0, f_gbias = c.gate_bias ? pgb : 0;
  std::memcpy(fusion, &f_bias, 8);
  std::memcpy(fusion + 8, &f_gate, 8);
  std::memcpy(fusion + 16, &f_gbias, 8);
  std::memcpy(fusion + 24, &c.glu, 4);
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
  cfg.shared_bytes = 256;   // llama.cpp: warp_size * sizeof(float), twice with a fusion
  Outcome o;
  o.stats = exec::launch(entry(text, fused_entry(c.block, c.acc_half)), cfg, args, mem, prof);
  o.out.resize((c.out_over_y ? y_elems : out_elems) * 4);
  mem.read(pd, o.out.data(), o.out.size());
  set_mode(nullptr, nullptr);
  return o;
}
std::string describe(const Case& c) {
  char w[240];
  std::snprintf(w, sizeof w, "mmvf<half,%s,1,%d,fused> ncols2=%d rows=%u chan=%u/%u samples=%u ids=%d gate=%d bias=%d gate_bias=%d glu=%u xs=%g ys=%g odd=%u seed=%llu",
                c.acc_half ? "half" : "float", c.block, c.ncols2, c.rows, c.chan_x, c.chan_dst, c.samples, c.ids, c.gate, c.bias, c.gate_bias, c.glu, c.xs, c.ys, c.odd,
                static_cast<unsigned long long>(c.seed));
  return w;
}
// Every block size in llama.cpp's shapes: smollm2:135m's feed-forward rows (288 pairs) with the gate, a product with its bias, both biases,
// a row shorter than the block, one that ends inside a pass, channels with a broadcast ratio and samples, expert ids; values that overflow.
std::vector<Case> cases() {
  std::vector<Case> v;
  uint64_t seed = 1;
  for (int half = 0; half < 2; ++half)
   for (int b : kBlocks)
    for (int shape = 0; shape < 7; ++shape) {
      Case c;
      c.block = b, c.acc_half = half != 0, c.seed = seed++;
      if (shape == 0) c.ncols2 = 288, c.rows = 40;
      if (shape == 1) c.ncols2 = 768, c.rows = 9, c.odd = 61, c.bias = true, c.gate_bias = true;
      if (shape == 2) c.ncols2 = b / 2 + 3, c.rows = 33, c.chan_x = 2, c.chan_dst = 4, c.samples = 2, c.gate_bias = true;
      if (shape == 3) c.ncols2 = 3 * b + 17, c.rows = 5, c.chan_x = 6, c.chan_dst = 3, c.ids = true, c.odd = 23, c.bias = true;
      if (shape == 4) c.ncols2 = 2 * b + 1, c.rows = 7, c.gate = false, c.bias = true;                      // a product and its bias
      if (shape == 5) c.ncols2 = b == 32 ? 0 : 1000, c.rows = 3, c.xs = half ? 300.0f : 60000.0f, c.ys = half ? 300.0f : 3.0e36f, c.odd = 97;   // past the largest value
      if (shape == 6) c.ncols2 = 5, c.rows = 11, c.xs = 4.0f, c.ys = 9.0f, c.bias = true, c.gate_bias = true, c.gate = true;   // gates of both signs, large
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

VTEST(fused_same_bytes) {
  int taken = 0, n = 0;
  uint64_t finite = 0, stored = 0, inf_nan = 0;
  for (const Case& c : cases()) {
    const Outcome a = run(c, "0"), b = run(c, nullptr);
    VCHECK(a.stats.instructions > 0);
    require_same(a, b, describe(c));
    if (turbo_mode() && b.stats.instructions != 0) throw vtest::Failure("not taken by the host code: " + describe(c));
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
  std::printf("mmvf half fused: %d cases (f32 and f16 sums, 8 block sizes each), %d taken; %llu outputs (%llu finite, %llu inf or NaN)\n", n, taken,
              static_cast<unsigned long long>(stored), static_cast<unsigned long long>(finite), static_cast<unsigned long long>(inf_nan));
  VCHECK(finite > stored / 4 && inf_nan > 0);
  VCHECK_EQ(taken, turbo_mode() ? n : 0);
}

VTEST(one_host_thread_gives_the_same_bytes) {
  setenv("VGPU_THREADS", "1", 1);
  Case c;
  c.rows = 500, c.ncols2 = 288, c.odd = 77, c.seed = 3, c.gate_bias = true;
  const Outcome one = run(c, nullptr);
  unsetenv("VGPU_THREADS");
  require_same(run(c, "0"), one, "one thread");
  VCHECK_EQ(one.stats.instructions == 0, turbo_mode());
}

// What the host code does not take is the interpreter's, with the interpreter's bytes.
VTEST(forms_left_to_the_interpreter) {
  for (int form = 0; form < 10; ++form) {
    Case c;
    c.seed = 200 + static_cast<uint64_t>(form), c.rows = 4, c.acc_half = form >= 5;
    if (form >= 5) form -= 5, c.block = 256;
    if (form == 0) c.glu = 1;                       // GEGLU
    if (form == 1) c.glu = 3;                       // SWIGLU_OAI
    if (form == 2) c.glu = 0;                       // a gate that is computed and not used
    if (form == 3) c.gate = false, c.bias = false;  // a fusion argument with nothing in it
    if (form == 4) c.out_over_y = true;             // Ollama v0.21.0's launch: dst is y
    setenv("VGPU_THREADS", "1", 1);                 // (dst on y: one order of the blocks for both runs)
    const Outcome a = run(c, "0"), b = run(c, nullptr);
    unsetenv("VGPU_THREADS");
    require_same(a, b, "left to the interpreter: " + describe(c));
    if (b.stats.instructions == 0) throw vtest::Failure("taken by the host code: " + describe(c));
    if (c.acc_half) form += 5;
  }
}

// A changed instruction is another kernel; the check modes; the same launch with dst off y is taken.
VTEST(rules) {
  Case c;
  c.seed = 300, c.rows = 12, c.gate_bias = true;
  const Outcome a = run(c, "0");
  std::string text = kFusedPtx;
  const size_t e = text.find(fused_entry(160, false)), at = text.find("ex2.approx.ftz.f32", e);
  VCHECK(e != std::string::npos && at != std::string::npos);
  text.replace(at, 3, "lg2");
  VCHECK(run(c, nullptr, text).stats.instructions > 0);
  // the first launch of a key is checked (the interpreter runs it), the next is taken
  Case k = c;
  k.rows = 13;
  const Outcome first = run(k, nullptr, kFusedPtx, "1"), second = run(k, nullptr, kFusedPtx, "1");
  require_same(run(k, "0"), first, "first launch of a key");
  require_same(first, second, "second launch of a key");
  VCHECK(first.stats.instructions > 0);
  VCHECK_EQ(second.stats.instructions == 0, turbo_mode());
  const Outcome chk = run(c, "check");
  require_same(a, chk, "check mode");
  VCHECK(chk.stats.instructions > 0);
}

// Last: a mismatch turns the path off for the kernel's build, for the rest of the process.
VTEST(zz_mismatch_turns_the_path_off) {
  if (!turbo_mode()) return;
  Case c;
  c.seed = 99, c.rows = 3, c.block = 96, c.acc_half = true;
  const Outcome a = run(c, "0");
  setenv("VGPU_TURBO_OLL_TEST_FLIP", "1", 1);
  const Outcome b = run(c, nullptr, kFusedPtx, "1");   // checked: the interpreter's bytes stay, the difference is seen
  unsetenv("VGPU_TURBO_OLL_TEST_FLIP");
  require_same(a, b, "flipped and checked");
  VCHECK(b.stats.instructions > 0);
  const Outcome d = run(c, nullptr);   // trusted at once, but the build is off now
  require_same(a, d, "after the mismatch");
  VCHECK(d.stats.instructions > 0);
}

VTEST_MAIN
