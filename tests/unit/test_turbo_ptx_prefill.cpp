// Round 19 (llamapre), patch 0040: llama.cpp's prefill kernels that turbo runs whole as host code
// (include/vgpu/exec/ptx_host_kernels_prefill.inc) against the interpreter running the same kernels.
//
// The kernels are ggml-cuda's mul_mat_q<GGML_TYPE_Q8_0, mmq_x, need_check> with its mul_mat_q_stream_k_fixup (mmq_x 128 without the row
// check, 24 with it, 8 without), and quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4>, as Ollama v0.21.0's cuda_v13 library carries them
// (ggml_mmq_q8_0.ptx.inc: those entries of that library's sm_86 PTX, unchanged; llama.cpp is MIT licensed). Each case builds the operands
// and the launches llama.cpp makes (the stream-k grid of nsm blocks, its fixup buffer, the expert table of a mixture of experts) and runs
// them twice in one process: with VGPU_TURBO_PTX_KERNELS=0 (the interpreter) and without (under turbo the host code; in simple mode the
// interpreter again, so the test is registered both ways). The destination and the fixup buffer must hold the same bytes. Grids of 80
// blocks (the A10G's SMs: tiles split between blocks, so the fixup kernel has work), 7, 3 and 1; rows that are and are not a multiple of
// the 128-row tile; columns that end inside a tile; channels and samples; the expert table; scales that are NaN, infinite, zero and
// subnormal. Also: a kernel of the same name with one instruction changed, a diagnostic switch, one host thread, and check mode.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

#include "vgpu/error.hpp"
#include "vgpu/exec/launch.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/ptx/parser.hpp"
#include "vgpu/registry.hpp"
#include "vtest.hpp"
#include "ggml_ptx_arch.hpp"

using namespace vgpu;
using vgpu::exec::LaunchConfig;

namespace {

const char* kPtx =
#include VGPU_GGML_PTX(ggml_mmq_q8_0)
    ;

const std::string kLog = "/tmp/test_turbo_ptx_prefill." + std::to_string(static_cast<long>(getpid())) + ".log";
[[maybe_unused]] const int kLogSet = (std::remove(kLog.c_str()), setenv("VGPU_TURBO_PTX_KERNELS_LOG", kLog.c_str(), 1));

bool turbo_mode() {
  const char* mode = std::getenv("VGPU_ENTERPRISE_MODE");
  const char* opt = std::getenv("VGPU_TURBO_CPU");
  return mode && std::strcmp(mode, "turbo") == 0 && !(opt && std::strcmp(opt, "0") == 0);
}

const ptx::Module& module() {
  // VGPU_O21_PTX=<file>: that PTX instead (every width of the library, for some architecture: patch 0228's proof of ptx_kernel_builds.inc)
  static const ptx::Module m = [] {
    const char* file = std::getenv("VGPU_O21_PTX");
    if (!file || !*file) return ptx::parse(kPtx);
    std::ifstream in(file);
    std::stringstream ss;
    ss << in.rdbuf();
    return ptx::parse(ss.str());
  }();
  return m;
}
const ptx::EntryFn& entry(const std::string& name) {
  for (const auto& e : module().entries)
    if (e.name == name) return e;
  throw vtest::Failure("the kernel is not in the module: " + name);
}
std::string mmq_name(uint32_t x, bool nc) {
  return "_Z9mul_mat_qIL9ggml_type8ELi" + std::to_string(x) + "ELb" + (nc ? "1" : "0") + "EEvPKcPKiS4_S4_PfS5_iiiiiiiiiiiiiiiii";
}
std::string fixup_name(uint32_t x, bool nc) {
  return "_Z24mul_mat_q_stream_k_fixupIL9ggml_type8ELi" + std::to_string(x) + "ELb" + (nc ? "1" : "0") + "EEvPKiS2_PfPKfiiiiiiiii";
}
const char* kQuantName = "_Z17quantize_mmq_q8_1IL18mmq_q8_1_ds_layout0EEvPKfPKiPvlllllii";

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

uint16_t scale_half(Rng& r, uint32_t odd) {
  if (odd && r.next() % odd == 0) {
    static constexpr uint16_t kOdd[] = {0x7E00, 0x7C01, 0x7C00, 0xFC00, 0x0000, 0x8000, 0x0001, 0x83FF, 0x7BFF, 0xFBFF};
    return kOdd[r.next() % 10];
  }
  return static_cast<uint16_t>(((5 + r.next() % 13) << 10) | (r.next() & 0x3FF) | (r.next() % 16 == 0 ? 0x8000 : 0));
}
uint32_t scale_float(Rng& r, uint32_t odd) {
  if (odd && r.next() % odd == 0) {
    static constexpr uint32_t kOdd[] = {0x7FC00000, 0x7F800001, 0x7F800000, 0xFF800000, 0x00000000, 0x80000000, 0x00000001, 0x807FFFFF, 0x7F7FFFFF, 0x00800000};
    return kOdd[r.next() % 10];
  }
  return std::bit_cast<uint32_t>(std::ldexp(1.0f + static_cast<float>(r.next() % 1000) / 1000.0f, -int(r.next() % 12)) * (r.next() % 8 ? 1.0f : -1.0f));
}

// ---- mul_mat_q -------------------------------------------------------------------------------------------------------------------------

struct MmqCase {
  uint32_t mmq_x = 128;
  bool nc = false;          // need_check: rows not a multiple of 128
  int32_t nrows = 256, ncols_x = 1024, ncols = 200;   // rows of the matrix, its columns (k), the result's columns (tokens)
  uint32_t G = 80;          // the stream-k grid
  int32_t chan_x = 1, chan_y = 1, samples = 1;
  int32_t experts = 0;      // > 0: the id table of a mixture of experts with this many experts, two per token
  uint32_t odd = 0;
  uint64_t seed = 1;
  bool overlap = false;     // the destination inside the matrix's allocation
  bool vmm = false;         // a virtual-memory reservation on the device, as llama.cpp's pool makes (the result cache refuses it)
};

struct MmqOut {
  std::vector<uint8_t> dst, fix;
  exec::LaunchStats main, fixup;
};

MmqOut run_mmq(const MmqCase& c, const char* host, const ptx::EntryFn* other = nullptr) {
  if (host) setenv("VGPU_TURBO_PTX_KERNELS", host, 1);
  else unsetenv("VGPU_TURBO_PTX_KERNELS");
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 7};
  const int32_t bpr = c.ncols_x / 32, chunks = c.ncols_x / 128;
  const bool moe = c.experts > 0;
  const int32_t nchan_x = moe ? c.experts : c.chan_x, nchan_y = moe ? c.experts : c.chan_y;
  // x: nchan_x * samples matrices of nrows rows of bpr blocks.
  const uint64_t x_blocks = uint64_t(c.samples) * nchan_x * c.nrows * bpr;
  std::vector<uint8_t> x(x_blocks * 34);
  for (uint64_t b = 0; b < x_blocks; ++b) {
    const uint16_t d = scale_half(r, c.odd);
    std::memcpy(x.data() + b * 34, &d, 2);
    for (int i = 0; i < 32; ++i) x[b * 34 + 2 + i] = static_cast<uint8_t>(r.next() % 7 == 0 ? (r.next() & 1 ? 0x80 : 0x7F) : r.next());
  }
  // MoE: each token picks two experts; columns of y are grouped by expert (expert_bounds), ids_dst maps them to dst columns.
  int32_t ncols_y = c.ncols, ncols_dst = c.ncols, ncols_max = c.ncols;
  std::vector<int32_t> ids_dst, bounds;
  if (moe) {
    std::vector<std::vector<int32_t>> per(c.experts);
    for (int32_t t = 0; t < c.ncols; ++t) {
      const int32_t e0 = static_cast<int32_t>(r.next() % c.experts), e1 = (e0 + 1 + static_cast<int32_t>(r.next() % (c.experts - 1))) % c.experts;
      per[e0].push_back(2 * t), per[e1].push_back(2 * t + 1);
    }
    bounds.push_back(0);
    for (auto& v : per) {
      for (int32_t d : v) ids_dst.push_back(d);
      bounds.push_back(static_cast<int32_t>(ids_dst.size()));
    }
    ncols_y = ncols_dst = static_cast<int32_t>(ids_dst.size());
    for (int i = 0; i < 256; ++i) ids_dst.push_back(static_cast<int32_t>(r.next() % 1000));   // (read past the end: the kernel loads mmq_x ids)
  }
  // y: per channel/sample, chunks of 128 values, each a block_q8_1_mmq per column (4 float scales, 128 quants); the buffer is padded as
  // llama.cpp pads it (the kernel reads whole tiles of columns).
  const int32_t ycols = moe ? ncols_y : ncols_y;
  const uint64_t y_per = uint64_t(chunks) * ycols * 144;
  const uint64_t y_bytes = (moe ? 1 : uint64_t(c.samples) * nchan_y) * y_per + uint64_t(c.mmq_x) * 144 * 2;
  std::vector<uint8_t> y(y_bytes);
  for (uint64_t off = 0; off + 144 <= y_bytes; off += 144) {
    for (int h = 0; h < 4; ++h) {
      const uint32_t d = scale_float(r, c.odd);
      std::memcpy(y.data() + off + 4 * h, &d, 4);
    }
    for (int i = 0; i < 128; ++i) y[off + 16 + i] = static_cast<uint8_t>(r.next() % 5 == 0 ? (r.next() & 1 ? 0x80 : 0x7F) : r.next());
  }
  // dst: per sample/channel, ncols_dst columns of nrows (MoE: 2 * tokens columns).
  const int32_t dst_cols = moe ? 2 * c.ncols : ncols_dst;
  const int64_t stride_col_dst = c.nrows, stride_channel_dst = int64_t(dst_cols) * c.nrows, stride_sample_dst = stride_channel_dst * (moe ? 1 : nchan_y);
  const uint64_t dst_elems = uint64_t(stride_sample_dst) * (moe ? 1 : c.samples);

  MemoryManager mem{1ull << 29};
  if (c.vmm) VCHECK(mem.reserve(1ull << 21, 0) != 0);
  DeviceProfile prof = load_gpu("nvidia/a10g");
  auto put = [&](const void* p, uint64_t len) {
    const uint64_t a = mem.alloc(len + 256);
    mem.write(a, p, len);
    return a;
  };
  const uint64_t px = put(x.data(), x.size()), py = put(y.data(), y.size());
  const uint64_t pids = moe ? put(ids_dst.data(), ids_dst.size() * 4) : 0, peb = moe ? put(bounds.data(), bounds.size() * 4) : 0;
  const uint64_t pdst = c.overlap ? px + 64 : mem.alloc(dst_elems * 4 + 256);
  if (!c.overlap) {
    std::vector<uint8_t> fill(dst_elems * 4, 0xA5);
    mem.write(pdst, fill.data(), fill.size());
  }
  const uint64_t fix_bytes = uint64_t(c.G) * c.mmq_x * 128 * 4;
  const uint64_t pfix = mem.alloc(fix_bytes + 256);
  {
    std::vector<uint8_t> fill(fix_bytes, 0x5A);
    mem.write(pfix, fill.data(), fill.size());
  }
  const int32_t stride_row_x = bpr, stride_channel_x = c.nrows * bpr, stride_sample_x = stride_channel_x * nchan_x;
  const int32_t stride_channel_y = static_cast<int32_t>(chunks) * ycols * 36, stride_sample_y = stride_channel_y * nchan_y;
  const int32_t channel_ratio = moe ? 1 : nchan_y / nchan_x, sample_ratio = 1;
  const std::vector<std::vector<uint8_t>> args = {
      bytes_of(px), bytes_of(py), bytes_of(pids), bytes_of(peb), bytes_of(pdst), bytes_of(pfix),
      bytes_of(c.ncols_x), bytes_of(c.nrows), bytes_of(ncols_dst), bytes_of(stride_row_x), bytes_of(ncols_y),
      bytes_of(static_cast<int32_t>(stride_col_dst)), bytes_of(channel_ratio), bytes_of(nchan_y), bytes_of(stride_channel_x),
      bytes_of(stride_channel_y), bytes_of(static_cast<int32_t>(stride_channel_dst)), bytes_of(sample_ratio), bytes_of(c.samples),
      bytes_of(stride_sample_x), bytes_of(stride_sample_y), bytes_of(static_cast<int32_t>(stride_sample_dst)), bytes_of(ncols_max)};
  LaunchConfig cfg;
  cfg.grid = {c.G, 1, 1};
  cfg.block = {32, 8, 1};
  cfg.shared_bytes = c.mmq_x * 4 + 128 * 76 * 4 + (c.mmq_x * 144 + 1023) / 1024 * 1024;
  MmqOut o;
  o.main = exec::launch(other ? *other : entry(mmq_name(c.mmq_x, c.nc)), cfg, args, mem, prof);
  // The fixup kernel, as llama.cpp launches it when the tiles do not divide among the blocks.
  const int64_t ntx = (ncols_max + c.mmq_x - 1) / c.mmq_x, nty = (c.nrows + 127) / 128, ntzw = int64_t(nchan_y) * c.samples;
  if ((ntx * nty * ntzw) % c.G != 0) {
    const std::vector<std::vector<uint8_t>> fargs = {
        bytes_of(pids), bytes_of(peb), bytes_of(pdst), bytes_of(pfix), bytes_of(c.ncols_x), bytes_of(c.nrows), bytes_of(ncols_dst),
        bytes_of(static_cast<int32_t>(stride_col_dst)), bytes_of(nchan_y), bytes_of(static_cast<int32_t>(stride_channel_dst)),
        bytes_of(c.samples), bytes_of(static_cast<int32_t>(stride_sample_dst)), bytes_of(ncols_max)};
    LaunchConfig fcfg = cfg;
    fcfg.shared_bytes = 0;
    o.fixup = exec::launch(entry(fixup_name(c.mmq_x, c.nc)), fcfg, fargs, mem, prof);
  }
  o.dst.resize(dst_elems * 4);
  mem.read(pdst, o.dst.data(), o.dst.size());
  o.fix.resize(fix_bytes);
  mem.read(pfix, o.fix.data(), o.fix.size());
  unsetenv("VGPU_TURBO_PTX_KERNELS");
  return o;
}

std::string describe(const MmqCase& c) {
  char b[256];
  std::snprintf(b, sizeof b, "mmq_x=%u nc=%d nrows=%d ncols_x=%d ncols=%d G=%u chan=%d/%d samples=%d experts=%d odd=%u seed=%llu", c.mmq_x, c.nc,
                c.nrows, c.ncols_x, c.ncols, c.G, c.chan_x, c.chan_y, c.samples, c.experts, c.odd, static_cast<unsigned long long>(c.seed));
  return b;
}

void require_same(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, const char* what, const std::string& d) {
  if (a == b) return;
  VCHECK_EQ(a.size(), b.size());
  size_t i = 0;
  while (a[i] == b[i]) ++i;
  uint32_t va = 0, vb = 0;
  std::memcpy(&va, a.data() + i / 4 * 4, 4);
  std::memcpy(&vb, b.data() + i / 4 * 4, 4);
  char v[96];
  std::snprintf(v, sizeof v, " differ at word %zu: interpreter 0x%08x, host 0x%08x (", i / 4, va, vb);
  throw vtest::Failure(std::string(what) + v + d + ")");
}

// The interpreter's bytes against the default path's; how many launches the host code took (0, 1 or 2).
int same_bytes(const MmqCase& c) {
  const MmqOut a = run_mmq(c, "0"), b = run_mmq(c, nullptr);
  VCHECK(a.main.instructions > 0);
  require_same(a.dst, b.dst, "dst", describe(c));
  require_same(a.fix, b.fix, "fixup buffer", describe(c));
  return (b.main.instructions == 0) + (b.fixup.blocks && b.fixup.instructions == 0);
}

std::vector<MmqCase> mmq_cases() {
  std::vector<MmqCase> v;
  uint64_t seed = 1;
  const auto add = [&](MmqCase c) { c.seed = seed++, v.push_back(c); };
  MmqCase c;
  // granite's shape class: 128 columns per tile, the A10G's 80 blocks, two column tiles (the second partial).
  c = {}, c.nrows = 256, c.ncols_x = 1024, c.ncols = 200, add(c);
  c = {}, c.nrows = 384, c.ncols_x = 512, c.ncols = 128, c.G = 7, add(c);
  c = {}, c.nrows = 128, c.ncols_x = 2048, c.ncols = 130, c.G = 3, add(c);
  c = {}, c.nrows = 128, c.ncols_x = 256, c.ncols = 60, c.G = 1, add(c);
  c = {}, c.nrows = 256, c.ncols_x = 768, c.ncols = 160, c.G = 80, c.odd = 3, add(c);
  c = {}, c.nrows = 256, c.ncols_x = 512, c.ncols = 40, c.chan_x = 1, c.chan_y = 2, c.samples = 2, c.G = 13, add(c);
  c = {}, c.nrows = 128, c.ncols_x = 512, c.ncols = 24, c.experts = 4, c.G = 80, add(c);   // the expert table
  c = {}, c.nrows = 256, c.ncols_x = 256, c.ncols = 70, c.experts = 6, c.G = 9, c.odd = 7, add(c);
  // 24 columns per tile with the row check (rows not a multiple of 128): granularity 8, the last tile's rows clamped.
  c = {}, c.mmq_x = 24, c.nc = true, c.nrows = 200, c.ncols_x = 768, c.ncols = 50, c.G = 80, add(c);
  c = {}, c.mmq_x = 24, c.nc = true, c.nrows = 77, c.ncols_x = 512, c.ncols = 24, c.G = 5, c.odd = 4, add(c);
  c = {}, c.mmq_x = 24, c.nc = true, c.nrows = 300, c.ncols_x = 256, c.ncols = 31, c.experts = 3, c.G = 11, add(c);
  // 8 columns per tile.
  c = {}, c.mmq_x = 8, c.nrows = 384, c.ncols_x = 256, c.ncols = 5, c.G = 80, add(c);
  c = {}, c.mmq_x = 8, c.nrows = 128, c.ncols_x = 1024, c.ncols = 17, c.G = 6, c.odd = 2, add(c);
  return v;
}

// ---- quantize_mmq_q8_1 -----------------------------------------------------------------------------------------------------------------

struct QCase {
  int64_t ne00 = 1000, ne0 = 1024;
  int32_t ne1 = 9, ne2 = 1, ne3 = 1;
  bool ids = false;
  uint32_t special = 0;   // 1: some values subnormal, zero groups and -0; 2: an infinity (stays in the interpreter)
  uint64_t seed = 1;
};

struct QOut {
  std::vector<uint8_t> y;
  exec::LaunchStats st;
};

QOut run_q(const QCase& c, const char* host) {
  if (host) setenv("VGPU_TURBO_PTX_KERNELS", host, 1);
  else unsetenv("VGPU_TURBO_PTX_KERNELS");
  Rng r{c.seed * 0x9E3779B97F4A7C15ull + 3};
  const int64_t rows_src = c.ids ? c.ne1 + 5 : c.ne1;
  const int64_t s01 = c.ne00 + 4 * (c.seed % 3), s02 = s01 * rows_src, s03 = s02 * c.ne2;
  std::vector<float> x(size_t(s03 * c.ne3 + 64));
  for (size_t i = 0; i < x.size(); ++i) {
    float v = (static_cast<float>(r.next() % 20001) - 10000.0f) / static_cast<float>(1 + r.next() % 3000);
    if (c.special == 1) {
      const uint32_t k = r.next() % 40;
      if (k == 0) v = std::bit_cast<float>(0x00000007u | (r.next() & 0x80000000u));
      else if (k == 1) v = -0.0f;
      else if (k == 2) v = 0.0f;
    }
    x[i] = v;
  }
  if (c.special == 1)   // a whole 32-value group of zeros (amax 0: d_inv infinite, every product NaN)
    for (int i = 0; i < 32; ++i) x[size_t(s01 + 64 + i)] = (i & 1) ? -0.0f : 0.0f;
  if (c.special == 2) x[size_t(s01 + 3)] = std::bit_cast<float>(0x7F800000u);
  std::vector<int32_t> ids(size_t(c.ne1) + 8);
  for (auto& v : ids) v = static_cast<int32_t>(r.next() % rows_src);
  MemoryManager mem{1ull << 28};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  const uint64_t px = mem.alloc(x.size() * 4 + 256);
  mem.write(px, x.data(), x.size() * 4);
  const uint64_t pids = c.ids ? mem.alloc(ids.size() * 4) : 0;
  if (c.ids) mem.write(pids, ids.data(), ids.size() * 4);
  const int64_t gy = (c.ne0 + 511) / 512;
  const uint64_t y_bytes = uint64_t(c.ne1) * gy * 4 * 144 * c.ne2 * c.ne3;
  const uint64_t py = mem.alloc(y_bytes + 256);
  {
    std::vector<uint8_t> fill(y_bytes, 0x3C);
    mem.write(py, fill.data(), fill.size());
  }
  const int64_t ne0 = c.ne0, ne00 = c.ne00;
  const std::vector<std::vector<uint8_t>> args = {bytes_of(px), bytes_of(pids), bytes_of(py), bytes_of(ne00), bytes_of(s01), bytes_of(s02),
                                                  bytes_of(s03), bytes_of(ne0), bytes_of(c.ne1), bytes_of(c.ne2)};
  LaunchConfig cfg;
  cfg.grid = {static_cast<uint32_t>(c.ne1), static_cast<uint32_t>(gy), static_cast<uint32_t>(c.ne2 * c.ne3)};
  cfg.block = {128, 1, 1};
  QOut o;
  o.st = exec::launch(entry(kQuantName), cfg, args, mem, prof);
  o.y.resize(y_bytes);
  mem.read(py, o.y.data(), o.y.size());
  unsetenv("VGPU_TURBO_PTX_KERNELS");
  return o;
}

std::vector<QCase> q_cases() {
  std::vector<QCase> v;
  uint64_t seed = 1;
  const auto add = [&](QCase c) { c.seed = seed++, v.push_back(c); };
  QCase c;
  c = {}, add(c);
  c = {}, c.ne00 = 1024, c.ne0 = 1024, c.ne1 = 33, add(c);
  c = {}, c.ne00 = 576, c.ne0 = 1024, c.ne1 = 5, c.special = 1, add(c);
  c = {}, c.ne00 = 2048, c.ne0 = 2048, c.ne1 = 12, c.ids = true, add(c);
  c = {}, c.ne00 = 128, c.ne0 = 512, c.ne1 = 4, c.ne2 = 3, c.ne3 = 2, add(c);
  c = {}, c.ne00 = 8192, c.ne0 = 8192, c.ne1 = 3, c.special = 1, add(c);
  return v;
}

}  // namespace

VTEST(mul_mat_q_and_its_fixup_give_the_interpreters_bytes) {
  int taken = 0, launches = 0;
  for (const MmqCase& c : mmq_cases()) {
    const int got = same_bytes(c);
    const int64_t ntx = (c.ncols + c.mmq_x - 1) / c.mmq_x, nty = (c.nrows + 127) / 128,
                  ntzw = int64_t(c.experts ? c.experts : c.chan_y) * c.samples;
    const int want = 1 + ((ntx * nty * ntzw) % c.G != 0);
    if (turbo_mode() && got != want) std::fprintf(stderr, "  host code took %d of %d launches: %s\n", got, want, describe(c).c_str());
    taken += got, launches += want;
  }
  VCHECK_EQ(taken, turbo_mode() ? launches : 0);
}

VTEST(mmq_other_widths) {
  if (const char* file = std::getenv("VGPU_O21_PTX"); !file || !*file) return;
  int n = 0, taken = 0;
  for (uint32_t X : {8u, 16u, 24u, 32u, 40u, 48u, 64u, 80u, 96u, 112u, 128u})
    for (bool nc : {false, true})
      for (uint32_t odd : {0u, 3u}) {
        MmqCase c;
        c.mmq_x = X, c.nc = nc, c.nrows = nc ? 200 : 256, c.ncols_x = 512, c.ncols = static_cast<int>(X + X / 2 + 1), c.G = 7, c.odd = odd, c.seed = 900 + X * 4 + nc * 2 + (odd != 0);
        taken += same_bytes(c), ++n;
      }
  std::printf("mmq and fixup, every width: %d cases, %d launches taken\n", n, taken);
  VCHECK(!turbo_mode() || taken >= n);
}

VTEST(quantize_mmq_gives_the_interpreters_bytes) {
  int taken = 0, n = 0;
  for (const QCase& c : q_cases()) {
    const QOut a = run_q(c, "0"), b = run_q(c, nullptr);
    VCHECK(a.st.instructions > 0);
    char d[128];
    std::snprintf(d, sizeof d, "ne00=%lld ne0=%lld ne1=%d ne2=%d ne3=%d ids=%d special=%u", static_cast<long long>(c.ne00),
                  static_cast<long long>(c.ne0), c.ne1, c.ne2, c.ne3, c.ids, c.special);
    require_same(a.y, b.y, "quantized blocks", d);
    taken += b.st.instructions == 0, ++n;
  }
  VCHECK_EQ(taken, turbo_mode() ? n : 0);
}

VTEST(an_infinity_in_the_activations_keeps_the_interpreter) {
  QCase c;
  c.special = 2;
  const QOut a = run_q(c, "0"), b = run_q(c, nullptr);
  VCHECK(b.st.instructions > 0);
  VCHECK(a.y == b.y);
}

VTEST(one_host_thread_gives_the_same_bytes) {
  MmqCase c;
  c.nrows = 256, c.ncols_x = 1024, c.ncols = 150, c.seed = 99;
  const MmqOut many = run_mmq(c, nullptr);
  setenv("VGPU_THREADS", "1", 1);
  const MmqOut one = run_mmq(c, nullptr);
  unsetenv("VGPU_THREADS");
  VCHECK(many.dst == one.dst && many.fix == one.fix);
}

VTEST(a_taken_launch_reports_its_blocks_and_warps) {
  if (!turbo_mode()) return;
  MmqCase c;
  c.nrows = 128, c.ncols_x = 256, c.ncols = 60, c.G = 5;
  const MmqOut o = run_mmq(c, nullptr);
  VCHECK_EQ(o.main.blocks, uint64_t{5});
  VCHECK_EQ(o.main.warps, uint64_t{40});
  VCHECK_EQ(o.main.instructions, uint64_t{0});
}

VTEST(another_build_of_the_kernel_stays_in_the_interpreter) {
  // The same name, one instruction changed: the first scale product is a sum.
  std::string text = kPtx;
  const std::string name = mmq_name(128, false);
  const size_t start = text.find(".entry " + name);
  VCHECK(start != std::string::npos);
  const std::string from = "mul.ftz.f32";
  const size_t at = text.find(from, start);
  VCHECK(at != std::string::npos);
  text.replace(at, from.size(), "add.ftz.f32");
  const ptx::Module other = ptx::parse(text);
  const ptx::EntryFn* fn = nullptr;
  for (const auto& e : other.entries)
    if (e.name == name) fn = &e;
  VCHECK(fn != nullptr);
  MmqCase c;
  c.nrows = 128, c.ncols_x = 512, c.ncols = 100, c.G = 4;
  const MmqOut a = run_mmq(c, "0", fn), b = run_mmq(c, nullptr, fn), real = run_mmq(c, "0");
  VCHECK(b.main.instructions > 0);   // not taken
  VCHECK(a.dst == b.dst);
  VCHECK(a.dst != real.dst);         // (and the change is one that shows)
}

VTEST(an_output_inside_an_input_stays_in_the_interpreter) {
  MmqCase c;
  c.nrows = 128, c.ncols_x = 256, c.ncols = 8, c.mmq_x = 8, c.G = 16, c.overlap = true;   // (one tile per block: no fixup)
  setenv("VGPU_THREADS", "1", 1);
  const MmqOut a = run_mmq(c, "0"), b = run_mmq(c, nullptr);
  unsetenv("VGPU_THREADS");
  VCHECK(b.main.instructions > 0);
  VCHECK(a.dst == b.dst);
}

VTEST(a_diagnostic_keeps_the_interpreter_and_force_overrides_it) {
  MmqCase c;
  c.nrows = 128, c.ncols_x = 512, c.ncols = 70, c.G = 9;
  const MmqOut plain = run_mmq(c, "0");
  const std::pair<const char*, const char*> diags[] = {{"VGPU_KERNEL_DIGEST", "/dev/null"}, {"VGPU_COUNTERS", "1"}, {"VGPU_MEMO", "1"}};
  for (const auto& [name, value] : diags) {
    setenv(name, value, 1);
    const MmqOut with_diag = run_mmq(c, nullptr), forced = run_mmq(c, "force");
    unsetenv(name);
    VCHECK(with_diag.main.instructions > 0);
    VCHECK_EQ(forced.main.instructions == 0, turbo_mode());
    VCHECK(with_diag.dst == plain.dst && forced.dst == plain.dst && forced.fix == plain.fix);
  }
  // The result cache refuses every launch on memory it cannot track: then it does not keep the host code out.
  {
    MmqCase v = c;
    v.vmm = true;
    setenv("VGPU_MEMO", "1", 1);
    const MmqOut memo_vmm = run_mmq(v, nullptr);
    unsetenv("VGPU_MEMO");
    VCHECK_EQ(memo_vmm.main.instructions == 0, turbo_mode());
    VCHECK(memo_vmm.dst == plain.dst && memo_vmm.fix == plain.fix);
  }
  setenv("VGPU_TURBO_PTX_PREFILL", "0", 1);
  const MmqOut off = run_mmq(c, nullptr);
  unsetenv("VGPU_TURBO_PTX_PREFILL");
  VCHECK(off.main.instructions > 0);
  VCHECK(off.dst == plain.dst);
}

VTEST(check_mode_runs_the_interpreter_and_finds_no_difference) {
  std::remove(kLog.c_str());
  int n = 0;
  for (const MmqCase& c : mmq_cases()) {
    if (++n % 3) continue;
    const MmqOut o = run_mmq(c, "check");
    VCHECK(o.main.instructions > 0);
    const MmqOut ref = run_mmq(c, "0");
    VCHECK(o.dst == ref.dst && o.fix == ref.fix);
  }
  for (const QCase& c : q_cases()) {
    const QOut o = run_q(c, "check");
    VCHECK(o.st.instructions > 0);
  }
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
  if (turbo_mode()) VCHECK(same >= n / 3 + static_cast<int>(q_cases().size()));
  else VCHECK_EQ(same, 0);
}

VTEST_MAIN
