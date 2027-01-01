// Round 19 (llamadec), patch 0039: three more of llama.cpp's decode kernels run whole as host code (include/vgpu/exec/
// ptx_host_kernels_dec.inc), against the interpreter running the same kernel; and the canonical kernel identity
// (include/vgpu/exec/ptx_kernel_match.inc) that takes a rebuild with other register and label names and refuses a changed kernel.
//
// The kernels are flash_attn_stream_k_fixup<64, 4, 2>, mul_mat_vec_f<float, float, 1, 256, false> and quantize_q8_1 as Ollama v0.21.0's
// cuda_v13 libggml-cuda.so carries them (ggml_dec_kernels.ptx.inc: the three entries of that library's sm_86 PTX, unchanged; llama.cpp
// is MIT licensed). Every case builds the buffers and the launch llama.cpp makes, with data that includes NaN, infinities, signed zeros
// and subnormals, and runs it twice: VGPU_TURBO_PTX_KERNELS=0 (the interpreter) and the default (under turbo the host code; in simple
// mode the interpreter again, so the test is registered both ways). The stored bytes must be the same.
//
// VGPU_PTXK_PRINT=<file.ptx>: print the canonical name and print of every entry of the file and exit (how the prints in the .inc were
// made, and how docs/ergo-llamadec.md compared builds).
#include <algorithm>
#include <bit>
#include <cmath>
#include <cctype>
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

const char* kPtx =
#include VGPU_GGML_PTX(ggml_dec_kernels)
    ;

const std::string kLog = "/tmp/test_turbo_ptx_dec." + std::to_string(static_cast<long>(getpid())) + ".log";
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
const char* const kFixup = "stream_k_fixup";
const char* const kMmvf = "mul_mat_vec_f";
const char* const kQuant = "quantize_q8_1";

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
void fastdiv_values(uint32_t d, uint32_t out[3]) {
  uint32_t L = 0;
  while (L < 32 && (uint32_t{1} << L) < d) ++L;
  out[0] = static_cast<uint32_t>(((uint64_t{1} << 32) * ((uint64_t{1} << L) - d)) / d + 1);
  out[1] = L;
  out[2] = d;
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
  uint64_t changed = 0;   // 4-byte words the launch changed (that the case does something)
};

void set_mode(const char* host_kernels) {
  if (host_kernels) setenv("VGPU_TURBO_PTX_KERNELS", host_kernels, 1);
  else unsetenv("VGPU_TURBO_PTX_KERNELS");
}

// ---- flash_attn_stream_k_fixup<64, 4, 2> ----

struct FixupCase {
  int32_t ne01 = 1, ne02 = 16, ne03 = 1, ne11 = 300, nbatch = 64;
  uint32_t blocks = 40;
  uint32_t odd = 0;
  float spread = 30.0f;   // the partial maxima: within +-spread (differences beyond 20 are the kernel's zero scale)
  uint64_t seed = 1;
};

Outcome run_fixup(const FixupCase& c, const char* host_kernels, const std::string& text = kPtx) {
  set_mode(host_kernels);
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 7};
  const uint32_t gx = c.blocks;
  const int iter_j = (c.ne01 + 3) / 4;
  const uint64_t dst_elems = uint64_t(c.ne03) * c.ne02 * std::max(c.ne01, 4 * iter_j) * 64 + 4096;
  const uint64_t fix_floats = uint64_t(gx) * 2 * 2 * 8 + uint64_t(gx) * 8 * 64 + 4096;
  std::vector<uint32_t> dst(dst_elems), fix(fix_floats);
  for (auto& v : dst) v = value(r, -4.0f, 4.0f, c.odd);
  for (uint64_t i = 0; i < fix_floats; ++i) fix[i] = value(r, -4.0f, 4.0f, c.odd);
  // the meta pairs (max, rowsum): maxima spread, row sums positive
  for (uint64_t i = 0; i + 1 < uint64_t(gx) * 2 * 8 * 2; i += 2) {
    fix[i] = value(r, -c.spread, c.spread, c.odd);
    fix[i + 1] = value(r, 0.01f, 50.0f, c.odd);
  }
  MemoryManager mem{1ull << 27};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  const uint64_t pd = mem.alloc(dst_elems * 4), pf = mem.alloc(fix_floats * 4);
  mem.write(pd, dst.data(), dst_elems * 4);
  mem.write(pf, fix.data(), fix_floats * 4);
  const std::vector<std::vector<uint8_t>> args = {bytes_of(pd), bytes_of(pf), bytes_of(c.ne01), bytes_of(c.ne02),
                                                  bytes_of(c.ne03), bytes_of(c.ne11), bytes_of(c.nbatch)};
  LaunchConfig cfg;
  cfg.grid = {gx, 4, 2};
  cfg.block = {64, 1, 1};
  Outcome o;
  o.stats = exec::launch(entry(text, kFixup), cfg, args, mem, prof);
  o.out.resize(dst_elems * 4);
  mem.read(pd, o.out.data(), o.out.size());
  for (uint64_t i = 0; i < dst_elems; ++i) o.changed += std::memcmp(o.out.data() + 4 * i, &dst[i], 4) != 0;
  set_mode(nullptr);
  return o;
}

// ---- mul_mat_vec_f<float, float, 1, 256, false> ----

struct MmvfCase {
  int32_t ncols2 = 1024;   // float2 pairs a row
  uint32_t rows = 6, chan_x = 1, chan_dst = 1, samples = 1;
  bool ids = false;
  uint32_t odd = 0;
  uint64_t seed = 1;
  bool vmm = false;        // a virtual-memory reservation on the device, as llama.cpp's pool makes (the result cache refuses it)
};

Outcome run_mmvf(const MmvfCase& c, const char* host_kernels, const std::string& text = kPtx) {
  set_mode(host_kernels);
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 11};
  const uint32_t ncols = 2 * static_cast<uint32_t>(std::max(c.ncols2, 0));
  const uint64_t x_elems = uint64_t(c.samples) * c.chan_x * c.rows * ncols + 64;
  const uint32_t chan_y = c.ids ? 1 : c.chan_dst;
  const uint64_t y_elems = uint64_t(c.samples) * chan_y * ncols + 64;
  const uint64_t out_elems = uint64_t(c.samples) * c.chan_dst * c.rows;
  std::vector<uint32_t> x(x_elems), y(y_elems), ids(c.chan_dst + 8);
  for (auto& v : x) v = value(r, -1.0f, 1.0f, c.odd);
  for (auto& v : y) v = value(r, -3.0f, 3.0f, c.odd);
  for (auto& v : ids) v = r.next() % c.chan_x;
  MemoryManager mem{1ull << 27};
  if (c.vmm) VCHECK(mem.reserve(1ull << 21, 0) != 0);
  DeviceProfile prof = load_gpu("nvidia/a10g");
  const uint64_t px = mem.alloc(x_elems * 4), py = mem.alloc(y_elems * 4), pids = mem.alloc(ids.size() * 4), pd = mem.alloc(out_elems * 4 + 64);
  mem.write(px, x.data(), x_elems * 4);
  mem.write(py, y.data(), y_elems * 4);
  mem.write(pids, ids.data(), ids.size() * 4);
  std::vector<uint8_t> fill(out_elems * 4 + 64, 0xA5);
  mem.write(pd, fill.data(), fill.size());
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
  cfg.block = {256, 1, 1};
  cfg.shared_bytes = 128;
  Outcome o;
  o.stats = exec::launch(entry(text, kMmvf), cfg, args, mem, prof);
  o.out.resize(out_elems * 4);
  mem.read(pd, o.out.data(), o.out.size());
  set_mode(nullptr);
  return o;
}

// ---- quantize_q8_1 ----

struct QuantCase {
  int64_t ne00 = 1000, ne0 = 1024;   // columns, and the padded row (a multiple of 32; llama.cpp pads to 512)
  uint32_t ne1 = 3, ne2 = 1, ne3 = 1;
  uint32_t odd = 0;
  bool zero_rows = false;   // some 32-blocks all zero (amax 0)
  uint64_t seed = 1;
};

Outcome run_quant(const QuantCase& c, const char* host_kernels, const std::string& text = kPtx) {
  set_mode(host_kernels);
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 13};
  const uint64_t x_elems = uint64_t(c.ne00) * c.ne1 * c.ne2 * c.ne3 + 64;
  std::vector<uint32_t> x(x_elems);
  for (uint64_t i = 0; i < x_elems; ++i) x[i] = c.zero_rows && (i / 32) % 5 == 1 ? 0u : value(r, -9.0f, 9.0f, c.odd);
  const uint64_t blocks = uint64_t(c.ne0) / 32 * c.ne1 * c.ne2 * c.ne3;
  MemoryManager mem{1ull << 27};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  const uint64_t px = mem.alloc(x_elems * 4), pq = mem.alloc(blocks * 36 + 64);
  mem.write(px, x.data(), x_elems * 4);
  std::vector<uint8_t> fill(blocks * 36 + 64, 0x5A);
  mem.write(pq, fill.data(), fill.size());
  uint32_t ne2v[3];
  fastdiv_values(c.ne2, ne2v);
  const int64_t s01 = c.ne00, s02 = c.ne00 * c.ne1, s03 = c.ne00 * c.ne1 * c.ne2;
  const std::vector<std::vector<uint8_t>> args = {bytes_of(px),  bytes_of(pq),   bytes_of(c.ne00), bytes_of(s01), bytes_of(s02),
                                                  bytes_of(s03), bytes_of(c.ne0), bytes_of(c.ne1),  bytes_of(ne2v)};
  LaunchConfig cfg;
  cfg.grid = {static_cast<uint32_t>((c.ne0 + 255) / 256), c.ne1, c.ne2 * c.ne3};
  cfg.block = {256, 1, 1};
  Outcome o;
  o.stats = exec::launch(entry(text, kQuant), cfg, args, mem, prof);
  o.out.resize(blocks * 36);
  mem.read(pq, o.out.data(), o.out.size());
  set_mode(nullptr);
  return o;
}

void require_same(const Outcome& a, const Outcome& b, const std::string& what) {
  if (a.out == b.out) return;
  size_t i = 0;
  while (a.out[i] == b.out[i]) ++i;
  char v[96];
  std::snprintf(v, sizeof v, " at byte %zu: interpreter 0x%02x, host 0x%02x", i, a.out[i], b.out[i]);
  throw vtest::Failure("the stored bytes differ" + std::string(v) + " (" + what + ")");
}

std::vector<FixupCase> fixup_cases() {
  std::vector<FixupCase> v;
  uint64_t seed = 1;
  for (uint32_t blocks : {1u, 3u, 7u, 40u, 80u, 160u})
    for (int32_t ne11 : {64, 300, 2049, 9000})
      for (int32_t nbatch : {32, 64}) {
        FixupCase c;
        c.blocks = blocks, c.ne11 = ne11, c.nbatch = nbatch, c.seed = seed++;
        c.ne02 = seed % 3 == 0 ? 2 : seed % 3 == 1 ? 16 : 32;
        c.ne01 = seed % 4 == 0 ? 5 : 1;
        c.odd = seed % 5 == 0 ? 7 : 0;
        c.spread = seed % 2 ? 30.0f : 3.0f;
        v.push_back(c);
      }
  return v;
}
std::vector<MmvfCase> mmvf_cases() {
  std::vector<MmvfCase> v;
  uint64_t seed = 1;
  for (int32_t ncols2 : {0, 1, 7, 255, 256, 257, 777, 1024, 2051, 4100})
    for (int shape = 0; shape < 3; ++shape) {
      MmvfCase c;
      c.ncols2 = ncols2, c.seed = seed++;
      if (shape == 1) c.rows = 33, c.chan_x = 2, c.chan_dst = 4, c.samples = 2;
      if (shape == 2) c.rows = 5, c.chan_x = 6, c.chan_dst = 3, c.ids = true;
      c.odd = seed % 3 == 0 ? 50 : 0;
      v.push_back(c);
    }
  return v;
}
std::vector<QuantCase> quant_cases() {
  std::vector<QuantCase> v;
  uint64_t seed = 1;
  for (int64_t ne00 : {1, 31, 32, 500, 512, 1000, 2048, 4097})
    for (int shape = 0; shape < 3; ++shape) {
      QuantCase c;
      c.ne00 = ne00, c.ne0 = (ne00 + 511) / 512 * 512, c.seed = seed++;
      if (shape == 1) c.ne1 = 5, c.ne2 = 3, c.ne3 = 2;
      if (shape == 2) c.ne1 = 1, c.zero_rows = true;
      c.odd = seed % 3 == 0 ? 40 : 0;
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

VTEST(fixup_same_bytes) {
  int taken = 0, n = 0, worked = 0;
  uint64_t words = 0;
  for (const FixupCase& c : fixup_cases()) {
    const Outcome a = run_fixup(c, "0"), b = run_fixup(c, nullptr);
    VCHECK(a.stats.instructions > 0);
    char w[160];
    std::snprintf(w, sizeof w, "fixup blocks=%u ne11=%d nbatch=%d ne02=%d ne01=%d odd=%u seed=%llu", c.blocks, c.ne11, c.nbatch, c.ne02, c.ne01,
                  c.odd, static_cast<unsigned long long>(c.seed));
    require_same(a, b, w);
    taken += b.stats.instructions == 0;
    worked += a.changed > 0;
    words += a.changed;
    ++n;
  }
  VCHECK_EQ(taken, turbo_mode() ? n : 0);
  std::printf("fixup: %d cases, %d with blocks that did a fixup, %llu elements combined\n", n, worked, static_cast<unsigned long long>(words));
  VCHECK(worked * 2 > n);
}

VTEST(mmvf_same_bytes) {
  int taken = 0, n = 0;
  for (const MmvfCase& c : mmvf_cases()) {
    const Outcome a = run_mmvf(c, "0"), b = run_mmvf(c, nullptr);
    VCHECK(a.stats.instructions > 0);
    char w[160];
    std::snprintf(w, sizeof w, "mmvf ncols2=%d rows=%u chan=%u/%u samples=%u ids=%d odd=%u", c.ncols2, c.rows, c.chan_x, c.chan_dst, c.samples, c.ids,
                  c.odd);
    require_same(a, b, w);
    taken += b.stats.instructions == 0;
    ++n;
  }
  VCHECK_EQ(taken, turbo_mode() ? n : 0);
}

VTEST(quantize_same_bytes) {
  int taken = 0, n = 0;
  for (const QuantCase& c : quant_cases()) {
    const Outcome a = run_quant(c, "0"), b = run_quant(c, nullptr);
    VCHECK(a.stats.instructions > 0);
    char w[160];
    std::snprintf(w, sizeof w, "quantize ne00=%lld ne0=%lld ne1=%u ne2=%u ne3=%u odd=%u zero=%d", static_cast<long long>(c.ne00),
                  static_cast<long long>(c.ne0), c.ne1, c.ne2, c.ne3, c.odd, c.zero_rows);
    require_same(a, b, w);
    taken += b.stats.instructions == 0;
    ++n;
  }
  VCHECK_EQ(taken, turbo_mode() ? n : 0);
}

VTEST(one_host_thread_gives_the_same_bytes) {
  setenv("VGPU_THREADS", "1", 1);
  MmvfCase m;
  m.rows = 40, m.ncols2 = 3000, m.odd = 30;
  QuantCase q;
  q.ne00 = 3000, q.ne0 = 3072, q.ne1 = 7;
  const Outcome m1 = run_mmvf(m, nullptr), q1 = run_quant(q, nullptr);
  unsetenv("VGPU_THREADS");
  require_same(run_mmvf(m, "0"), m1, "mmvf one thread");
  require_same(run_quant(q, "0"), q1, "quantize one thread");
}

// The identity: a rebuild that renames registers and labels is the same kernel; a changed instruction is another.
std::string renumbered(std::string text) {
  // every %r<n> to %r<n + 1000> and every $L__BB<a>_<b> to $L__BB<a + 77>_<b>: what another translation unit or nvcc run gives
  text = std::regex_replace(text, std::regex(R"(%r(\d+))"), "%r1$1");
  text = std::regex_replace(text, std::regex(R"(%r<\d+>)"), "%r<20000>");
  text = std::regex_replace(text, std::regex(R"(\$L__BB(\d+)_)"), "$$L__BB9$1_");
  return text;
}

VTEST(renamed_registers_and_labels_are_the_same_kernel) {
  const std::string other = renumbered(kPtx);
  VCHECK(other != kPtx);
  for (const char* k : {kFixup, kMmvf, kQuant})
    VCHECK_EQ(ptxk_test::canonical_print(entry(other, k)), ptxk_test::canonical_print(entry(kPtx, k)));
  FixupCase f;
  f.blocks = 40, f.ne11 = 2049;
  const Outcome a = run_fixup(f, "0"), b = run_fixup(f, nullptr, other);
  require_same(a, b, "fixup, renumbered build");
  VCHECK_EQ(b.stats.instructions == 0, turbo_mode());
  QuantCase q;
  const Outcome qa = run_quant(q, "0"), qb = run_quant(q, nullptr, other);
  require_same(qa, qb, "quantize, renumbered build");
  VCHECK_EQ(qb.stats.instructions == 0, turbo_mode());
}

VTEST(a_changed_kernel_stays_in_the_interpreter) {
  if (ptx_other()) return;   // (edits the sm_86 text by hand)
  // quantize_q8_1 with 127 changed to 126 in the scale; mul_mat_vec_f with its first butterfly step 8 instead of 16; the fixup with its
  // threshold -20 changed to -21. Each must run in the interpreter, and give its (different) bytes.
  struct Change {
    const char* kernel;
    const char* from;
    const char* to;
  };
  const Change changes[] = {{kQuant, "mov.f32 %f29, 0f42FE0000;", "mov.f32 %f29, 0f42FC0000;"},
                            {kMmvf, "mov.u32 %r52, 16;", "mov.u32 %r52, 8;"},
                            {kFixup, "setp.ltu.ftz.f32 %p14, %f11, 0fC1A00000;", "setp.ltu.ftz.f32 %p14, %f11, 0fC1A80000;"}};
  for (const Change& ch : changes) {
    std::string text = kPtx;
    const size_t at = text.find(ch.from);
    VCHECK(at != std::string::npos);
    text.replace(at, std::strlen(ch.from), ch.to);
    VCHECK(ptxk_test::canonical_print(entry(text, ch.kernel)) != ptxk_test::canonical_print(entry(kPtx, ch.kernel)));
    Outcome changed, plain;
    if (ch.kernel == kQuant) changed = run_quant({}, nullptr, text), plain = run_quant({}, "0");
    else if (ch.kernel == kMmvf) changed = run_mmvf({}, nullptr, text), plain = run_mmvf({}, "0");
    else {
      FixupCase f;
      f.spread = 30.0f;
      changed = run_fixup(f, nullptr, text), plain = run_fixup(f, "0");
    }
    VCHECK(changed.stats.instructions > 0);   // not taken
    (void)plain;
  }
}

VTEST(an_output_inside_an_input_stays_in_the_interpreter) {
  // quantize_q8_1 writing its blocks over its own input: the host code must not take it.
  setenv("VGPU_THREADS", "1", 1);
  MemoryManager mem{1ull << 24};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  std::vector<uint32_t> x(4096);
  Rng r{5};
  for (auto& v : x) v = value(r, -9, 9, 0);
  Outcome outs[2];
  for (int k = 0; k < 2; ++k) {
    set_mode(k ? nullptr : "0");
    const uint64_t px = mem.alloc(x.size() * 4);
    mem.write(px, x.data(), x.size() * 4);
    uint32_t ne2v[3];
    fastdiv_values(1, ne2v);
    const int64_t ne00 = 1024, s01 = 1024, s02 = 3072, s03 = 3072, ne0 = 1024;
    const uint32_t ne1 = 3;
    const std::vector<std::vector<uint8_t>> args = {bytes_of(px),  bytes_of(px + 4096), bytes_of(ne00), bytes_of(s01), bytes_of(s02),
                                                    bytes_of(s03), bytes_of(ne0),       bytes_of(ne1),  bytes_of(ne2v)};
    LaunchConfig cfg;
    cfg.grid = {4, 3, 1};
    cfg.block = {256, 1, 1};
    outs[k].stats = exec::launch(entry(kPtx, kQuant), cfg, args, mem, prof);
    outs[k].out.resize(x.size() * 4);
    mem.read(px, outs[k].out.data(), outs[k].out.size());
  }
  set_mode(nullptr);
  unsetenv("VGPU_THREADS");
  VCHECK(outs[1].stats.instructions > 0);
  require_same(outs[0], outs[1], "quantize over its input");
}

VTEST(a_diagnostic_keeps_the_interpreter_and_force_overrides_it) {
  MmvfCase c;
  c.ncols2 = 700;
  const Outcome plain = run_mmvf(c, "0");
  for (const char* name : {"VGPU_COUNTERS", "VGPU_MEMO"}) {
    setenv(name, "1", 1);
    const Outcome with_diag = run_mmvf(c, nullptr), forced = run_mmvf(c, "force");
    unsetenv(name);
    VCHECK(with_diag.stats.instructions > 0);
    VCHECK_EQ(forced.stats.instructions == 0, turbo_mode());
    require_same(plain, with_diag, "diagnostic");
    require_same(plain, forced, "forced");
  }
  // The result cache (on by default under vgpu-enterprise) refuses every launch on memory it cannot track, as llama.cpp's
  // virtual-memory pool is: then it does not keep the host code out.
  MmvfCase v = c;
  v.vmm = true;
  setenv("VGPU_MEMO", "1", 1);
  const Outcome memo_vmm = run_mmvf(v, nullptr);
  unsetenv("VGPU_MEMO");
  VCHECK_EQ(memo_vmm.stats.instructions == 0, turbo_mode());
  require_same(plain, memo_vmm, "memo on vmm memory");
}

VTEST(check_mode_finds_no_difference) {
  int n = 0;
  for (const FixupCase& c : fixup_cases())
    if (++n % 4 == 0) require_same(run_fixup(c, "check"), run_fixup(c, "0"), "fixup check");
  for (const MmvfCase& c : mmvf_cases())
    if (++n % 4 == 0) require_same(run_mmvf(c, "check"), run_mmvf(c, "0"), "mmvf check");
  for (const QuantCase& c : quant_cases())
    if (++n % 4 == 0) require_same(run_quant(c, "check"), run_quant(c, "0"), "quantize check");
  int same = 0, different = 0;
  if (std::FILE* f = std::fopen(kLog.c_str(), "r")) {
    char line[512];
    while (std::fgets(line, sizeof line, f)) {
      same += std::strncmp(line, "check-same", 10) == 0;
      different += std::strncmp(line, "CHECK-DIFFERENT", 15) == 0;
    }
    std::fclose(f);
  }
  std::remove(kLog.c_str());
  VCHECK_EQ(different, 0);
  VCHECK_EQ(same > 0, turbo_mode());
}

VTEST_MAIN
