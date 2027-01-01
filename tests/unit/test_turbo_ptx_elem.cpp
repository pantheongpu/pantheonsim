// Round 19 (llamapre), patch 0040: the element-wise llama.cpp kernels of a prefill step that turbo runs as host code
// (include/vgpu/exec/ptx_host_kernels_elem.inc) against the interpreter running the same kernels.
//
// The kernels are ggml-cuda's k_bin_bcast<op_mul / op_add> (one src1), rms_norm_f32<256 / 1024, true, false>, scale_f32 and
// convert_unary<half, float> / <float, half>, as Ollama v0.21.0's cuda_v13 library carries them (ggml_elem.ptx.inc: those entries of
// that library's sm_86 PTX, unchanged; llama.cpp is MIT licensed). Each case builds the operands and launch llama.cpp would make and
// runs it twice in one process: with VGPU_TURBO_PTX_KERNELS=0 (the interpreter) and without (under turbo the host code; in simple mode
// the interpreter again, so the test is registered both ways). The output must hold the same bytes. Shapes: rows across the three grid
// dimensions, broadcasts, grids smaller than the data (the kernels' strided loops), in place, values that are NaN, infinite, zero,
// subnormal and on rounding ties. Also: another build of a kernel, an output over an input, and check mode.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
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
#include VGPU_GGML_PTX(ggml_elem)
    ;

const std::string kLog = "/tmp/test_turbo_ptx_elem." + std::to_string(static_cast<long>(getpid())) + ".log";
[[maybe_unused]] const int kLogSet = (std::remove(kLog.c_str()), setenv("VGPU_TURBO_PTX_KERNELS_LOG", kLog.c_str(), 1));

constexpr char kMul[] =
    "_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3_";
constexpr char kAdd[] =
    "_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3_";
constexpr char kRms1024[] = "_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_";
constexpr char kRms256[] = "_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_";
constexpr char kScale[] = "_Z9scale_f32PKfPfffl";
constexpr char kH2F[] = "_Z13convert_unaryI6__halffEvPKvPT0_llllll";
constexpr char kF2H[] = "_Z13convert_unaryIf6__halfEvPKvPT0_llllll";

bool turbo_mode() {
  const char* mode = std::getenv("VGPU_ENTERPRISE_MODE");
  const char* opt = std::getenv("VGPU_TURBO_CPU");
  return mode && std::strcmp(mode, "turbo") == 0 && !(opt && std::strcmp(opt, "0") == 0);
}

const ptx::Module& module() {
  static const ptx::Module m = ptx::parse(kPtx);
  return m;
}
const ptx::EntryFn& entry(const std::string& name) {
  for (const auto& e : module().entries)
    if (e.name == name) return e;
  throw vtest::Failure("the kernel is not in the module: " + name);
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
struct U3 {
  uint32_t mp, l, d;
};
// ggml's init_fastdiv_values.
U3 fastdiv(uint32_t d) {
  uint32_t l = 0;
  while (l < 32 && (uint64_t{1} << l) < d) ++l;
  return {static_cast<uint32_t>((uint64_t{1} << 32) * ((uint64_t{1} << l) - d) / d + 1), l, d};
}

uint32_t odd_float(Rng& r, uint32_t odd) {
  if (odd && r.next() % odd == 0) {
    static constexpr uint32_t kOdd[] = {0x7FC00000, 0x7F800001, 0x7F800000, 0xFF800000, 0x00000000, 0x80000000, 0x00000001,
                                        0x807FFFFF, 0x7F7FFFFF, 0x00800000, 0x477FF000, 0x477FEFFF, 0x33000000, 0x33000001, 0x38800000};
    return kOdd[r.next() % 15];
  }
  return std::bit_cast<uint32_t>(std::ldexp(1.0f + static_cast<float>(r.next() % 100000) / 100000.0f, int(r.next() % 20) - 10) *
                                 (r.next() % 4 ? 1.0f : -1.0f));
}

// One case: a fresh memory holding the case's data, the launch, and the bytes to compare after it.
struct Launch {
  std::string kernel;
  LaunchConfig cfg;
  std::vector<std::vector<uint8_t>> args;
  uint64_t out = 0, out_len = 0;
};
using Build = std::function<Launch(MemoryManager&)>;

struct Result {
  std::vector<uint8_t> out;
  exec::LaunchStats st;
};
Result run(const Build& b, const char* host, const ptx::EntryFn* other = nullptr) {
  if (host) setenv("VGPU_TURBO_PTX_KERNELS", host, 1);
  else unsetenv("VGPU_TURBO_PTX_KERNELS");
  MemoryManager mem{1ull << 29};
  DeviceProfile prof = load_gpu("nvidia/a10g");
  Launch l = b(mem);
  Result r;
  r.st = exec::launch(other ? *other : entry(l.kernel), l.cfg, l.args, mem, prof);
  r.out.resize(l.out_len);
  mem.read(l.out, r.out.data(), r.out.size());
  unsetenv("VGPU_TURBO_PTX_KERNELS");
  return r;
}
// Both ways; equal bytes required. 1 when the host code took the launch.
int same_bytes(const Build& b, const std::string& what) {
  Result a, h;
  try {
    a = run(b, "0"), h = run(b, nullptr);
  } catch (const std::exception& e) {
    throw vtest::Failure(what + ": " + e.what());
  }
  VCHECK(a.st.instructions > 0);
  if (a.out != h.out) {
    size_t i = 0;
    while (a.out[i] == h.out[i]) ++i;
    char m[160];
    std::snprintf(m, sizeof m, " differ at byte %zu: interpreter 0x%02x, host 0x%02x", i, a.out[i], h.out[i]);
    throw vtest::Failure(what + m);
  }
  return h.st.instructions == 0;
}

uint64_t put(MemoryManager& mem, const std::vector<uint32_t>& v) {
  const uint64_t a = mem.alloc(4 * v.size() + 256);
  mem.write(a, v.data(), 4 * v.size());
  return a;
}
std::vector<uint32_t> floats(Rng& r, size_t n, uint32_t odd) {
  std::vector<uint32_t> v(n);
  for (auto& e : v) e = odd_float(r, odd);
  return v;
}

// ---- k_bin_bcast ---------------------------------------------------------------------------------------------------------------------

struct BinCase {
  bool mul = true;
  uint32_t ne0 = 1024, ne1 = 7, ne2 = 1, ne3 = 1;
  uint32_t ne10 = 1024, ne11 = 1, ne12 = 1, ne13 = 1;   // src1's shape (each divides src0's)
  bool in_place = false, null0 = false, shift_out = false;
  uint32_t gx_cap = 0;   // > 0: fewer blocks in x than the row needs (the kernel's strided loop)
  uint32_t odd = 0;
  uint64_t seed = 1;
};
Build bin_case(const BinCase& c) {
  return [c](MemoryManager& mem) {
    Rng r{c.seed * 0x9E3779B97F4A7C15ull + 3};
    const uint64_t n = uint64_t{c.ne0} * c.ne1 * c.ne2 * c.ne3, n1 = uint64_t{c.ne10} * c.ne11 * c.ne12 * c.ne13;
    const uint64_t s0 = c.null0 ? 0 : put(mem, floats(r, n, c.odd)), s1 = put(mem, floats(r, n1, c.odd));
    uint64_t d = c.in_place ? s0 : put(mem, std::vector<uint32_t>(n + 64, 0xA5A5A5A5u));
    if (c.shift_out) d = s0 + 4 * 3;
    // contiguous strides, in elements
    const uint32_t s01 = c.ne0, s02 = c.ne0 * c.ne1, s03 = s02 * c.ne2, s11 = c.ne10, s12 = c.ne10 * c.ne11, s13 = s12 * c.ne12;
    const U3 fz = fastdiv(c.ne3), f10 = fastdiv(c.ne10), f11 = fastdiv(c.ne11), f12 = fastdiv(c.ne12), f13 = fastdiv(c.ne13);
    Launch l;
    l.kernel = c.mul ? kMul : kAdd;
    // binbcast.cu: block (min(ne0, 128), min(ne1, 128 / x), min(ne2 * ne3, 128 / x / y, 64)), grid to cover.
    const uint32_t bx = std::min<uint32_t>(c.ne0, 128), by = std::min<uint32_t>(c.ne1, 128 / bx),
                   bz = std::min<uint32_t>({c.ne2 * c.ne3, 128 / bx / by, 64});
    uint32_t gx = (c.ne0 + bx - 1) / bx;
    if (c.gx_cap) gx = std::min(gx, c.gx_cap);
    l.cfg.block = {bx, by, bz};
    l.cfg.grid = {gx, (c.ne1 + by - 1) / by, (c.ne2 * c.ne3 + bz - 1) / bz};
    l.args = {bytes_of(s0), bytes_of(s1), bytes_of(d), bytes_of(c.ne0), bytes_of(c.ne1), bytes_of(c.ne2), bytes_of(fz), bytes_of(f10),
              bytes_of(f11), bytes_of(f12), bytes_of(f13), bytes_of(s01), bytes_of(s02), bytes_of(s03), bytes_of(s01), bytes_of(s02),
              bytes_of(s03), bytes_of(s11), bytes_of(s12), bytes_of(s13), bytes_of(s1)};
    l.out = c.in_place ? s0 : d;
    l.out_len = 4 * (n + (c.in_place ? 0 : 64));
    if (c.shift_out) l.out = s0, l.out_len = 4 * (n + 16);
    return l;
  };
}
std::vector<BinCase> bin_cases() {
  std::vector<BinCase> v;
  uint64_t seed = 1;
  const auto add = [&](BinCase c) { c.seed = seed++, v.push_back(c); };
  BinCase c;
  c = {}, add(c);                                                                  // a row vector times every row (rms weights)
  c = {}, c.mul = false, c.ne10 = 1024, c.ne11 = 7, add(c);                        // the residual add
  c = {}, c.ne0 = 2048, c.ne1 = 5, c.ne2 = 3, c.ne10 = 2048, c.ne11 = 5, c.ne12 = 3, c.odd = 5, add(c);
  c = {}, c.mul = false, c.ne0 = 64, c.ne1 = 9, c.ne2 = 4, c.ne3 = 2, c.ne10 = 64, c.ne11 = 1, c.ne12 = 4, c.ne13 = 1, add(c);
  c = {}, c.ne0 = 1000, c.ne1 = 3, c.ne10 = 1, add(c);                             // a scalar per row
  c = {}, c.ne0 = 4096, c.ne1 = 2, c.ne10 = 4096, c.gx_cap = 3, c.odd = 3, add(c);   // the strided loop
  c = {}, c.in_place = true, c.ne1 = 4, add(c);                                    // dst = src0
  c = {}, c.mul = false, c.in_place = true, c.ne0 = 576, c.ne1 = 31, c.ne10 = 576, c.ne11 = 31, add(c);
  c = {}, c.null0 = true, c.ne1 = 2, add(c);                                       // no src0: 0 (op) src1
  return v;
}

// ---- rms_norm_f32 ----------------------------------------------------------------------------------------------------------------------

struct RmsCase {
  uint32_t B = 1024;
  int32_t ncols = 2048;
  uint32_t rows = 7, chans = 1, samples = 1;
  bool in_place = false;
  uint32_t odd = 0;
  uint64_t seed = 1;
};
Build rms_case(const RmsCase& c) {
  return [c](MemoryManager& mem) {
    Rng r{c.seed * 0x9E3779B97F4A7C15ull + 5};
    const uint64_t n = uint64_t(c.ncols) * c.rows * c.chans * c.samples;
    const uint64_t x = put(mem, floats(r, n, c.odd)), w = put(mem, floats(r, uint64_t(c.ncols), c.odd));
    const uint64_t d = c.in_place ? x : put(mem, std::vector<uint32_t>(n + 64, 0xA5A5A5A5u));
    const int64_t sr = c.ncols, sc = sr * c.rows, ss = sc * c.chans, zero = 0;
    const float eps = 1e-6f;
    const U3 fcol = fastdiv(uint32_t(c.ncols)), f1 = fastdiv(1);
    const uint64_t null = 0;
    Launch l;
    l.kernel = c.B == 1024 ? kRms1024 : kRms256;
    l.cfg.block = {c.B, 1, 1};
    l.cfg.grid = {c.rows, c.chans, c.samples};
    l.args = {bytes_of(x),    bytes_of(d),    bytes_of(c.ncols), bytes_of(sr),   bytes_of(sc),   bytes_of(ss),   bytes_of(eps), bytes_of(w),
              bytes_of(zero), bytes_of(zero), bytes_of(zero),    bytes_of(fcol), bytes_of(f1),   bytes_of(f1),   bytes_of(f1),  bytes_of(null),
              bytes_of(zero), bytes_of(zero), bytes_of(zero),    bytes_of(f1),   bytes_of(f1),   bytes_of(f1),   bytes_of(f1)};
    l.out = d;
    l.out_len = 4 * (n + (c.in_place ? 0 : 64));
    return l;
  };
}
std::vector<RmsCase> rms_cases() {
  std::vector<RmsCase> v;
  uint64_t seed = 1;
  const auto add = [&](RmsCase c) { c.seed = seed++, v.push_back(c); };
  RmsCase c;
  c = {}, add(c);
  c = {}, c.ncols = 1024, c.rows = 9, c.chans = 2, add(c);
  c = {}, c.ncols = 1500, c.rows = 3, c.odd = 7, add(c);   // a tail, specials
  c = {}, c.ncols = 100, c.rows = 4, add(c);               // fewer columns than threads
  c = {}, c.B = 256, c.ncols = 576, c.rows = 31, add(c);   // smollm2:135m's
  c = {}, c.B = 256, c.ncols = 200, c.rows = 5, c.samples = 2, c.odd = 5, add(c);
  c = {}, c.ncols = 2048, c.rows = 3, c.in_place = true, add(c);
  return v;
}

// ---- scale_f32 -------------------------------------------------------------------------------------------------------------------------

Build scale_case(int64_t n, uint32_t block, uint32_t grid, bool in_place, uint32_t odd, uint64_t seed) {
  return [=](MemoryManager& mem) {
    Rng r{seed * 0x9E3779B97F4A7C15ull + 9};
    const uint64_t x = put(mem, floats(r, uint64_t(n), odd));
    const uint64_t d = in_place ? x : put(mem, std::vector<uint32_t>(uint64_t(n) + 64, 0xA5A5A5A5u));
    const float sc = 0.125f, bias = -0.75f;
    Launch l;
    l.kernel = kScale;
    l.cfg.block = {block, 1, 1};
    l.cfg.grid = {grid, 1, 1};
    l.args = {bytes_of(x), bytes_of(d), bytes_of(sc), bytes_of(bias), bytes_of(n)};
    l.out = d;
    l.out_len = 4 * (uint64_t(n) + (in_place ? 0 : 64));
    return l;
  };
}

// ---- convert_unary ---------------------------------------------------------------------------------------------------------------------

Build cvt_case(bool h2f, int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03, uint32_t block, uint64_t seed, int pattern) {
  return [=](MemoryManager& mem) {
    Rng r{seed * 0x9E3779B97F4A7C15ull + 11};
    const uint64_t n = uint64_t(ne00 * ne01 * ne02 * ne03);
    std::vector<uint32_t> src;
    if (h2f) {
      std::vector<uint16_t> h(n);
      for (uint64_t i = 0; i < n; ++i) h[i] = pattern ? static_cast<uint16_t>(i * 7 + seed) : static_cast<uint16_t>(r.next());   // pattern: every half
      src.resize((n + 1) / 2);
      std::memcpy(src.data(), h.data(), 2 * n);
    } else {
      src.resize(n);
      for (uint64_t i = 0; i < n; ++i) {
        if (pattern == 1) src[i] = static_cast<uint32_t>(i * 0x9E37u * 4099u + seed * 0x1000193u);   // spread over all floats
        else if (pattern == 2) src[i] = 0x33000000u + static_cast<uint32_t>(i * 977u + seed) % 0x14800000u;   // the half range and its edges
        else src[i] = odd_float(r, 5);
      }
    }
    const uint64_t x = put(mem, src);
    const uint64_t osz = h2f ? 4 : 2;
    const uint64_t d = mem.alloc(osz * n + 256);
    {
      std::vector<uint8_t> f(osz * n + 256, 0xA5);
      mem.write(d, f.data(), f.size());
    }
    const int64_t s01 = ne00, s02 = ne00 * ne01, s03 = s02 * ne02;
    Launch l;
    l.kernel = h2f ? kH2F : kF2H;
    l.cfg.block = {block, 1, 1};
    l.cfg.grid = {static_cast<uint32_t>((ne00 + block - 1) / block), static_cast<uint32_t>(ne01), static_cast<uint32_t>(ne02 * ne03)};
    l.args = {bytes_of(x), bytes_of(d), bytes_of(ne00), bytes_of(ne01), bytes_of(ne02), bytes_of(s01), bytes_of(s02), bytes_of(s03)};
    l.out = d;
    l.out_len = osz * n + 64;
    return l;
  };
}

}  // namespace

VTEST(bin_bcast_gives_the_interpreters_bytes) {
  int taken = 0, n = 0;
  for (const BinCase& c : bin_cases()) {
    char d[160];
    std::snprintf(d, sizeof d, "bin mul=%d ne=%u,%u,%u,%u ne1x=%u,%u,%u,%u in_place=%d null0=%d", c.mul, c.ne0, c.ne1, c.ne2, c.ne3, c.ne10, c.ne11,
                  c.ne12, c.ne13, c.in_place, c.null0);
    const int got = same_bytes(bin_case(c), d);
    if (turbo_mode() && !got) std::fprintf(stderr, "  not taken: %s\n", d);
    taken += got, ++n;
  }
  VCHECK_EQ(taken, turbo_mode() ? n : 0);
}

VTEST(rms_norm_gives_the_interpreters_bytes) {
  int taken = 0, n = 0;
  for (const RmsCase& c : rms_cases()) {
    char d[128];
    std::snprintf(d, sizeof d, "rms B=%u ncols=%d rows=%u chans=%u samples=%u in_place=%d", c.B, c.ncols, c.rows, c.chans, c.samples, c.in_place);
    const int got = same_bytes(rms_case(c), d);
    if (turbo_mode() && !got) std::fprintf(stderr, "  not taken: %s\n", d);
    taken += got, ++n;
  }
  VCHECK_EQ(taken, turbo_mode() ? n : 0);
}

VTEST(scale_gives_the_interpreters_bytes) {
  int taken = 0;
  taken += same_bytes(scale_case(100000, 256, 391, false, 5, 1), "scale 100000");
  taken += same_bytes(scale_case(70001, 256, 7, false, 3, 2), "scale strided");
  taken += same_bytes(scale_case(4096, 256, 16, true, 0, 3), "scale in place");
  taken += same_bytes(scale_case(0, 256, 1, false, 0, 4), "scale empty");
  VCHECK_EQ(taken, turbo_mode() ? 4 : 0);
}

VTEST(convert_unary_gives_the_interpreters_bytes) {
  int taken = 0;
  taken += same_bytes(cvt_case(true, 65536, 1, 1, 1, 256, 1, 1), "half to float, every half");
  taken += same_bytes(cvt_case(true, 576, 9, 3, 2, 256, 2, 0), "half to float, channels");
  taken += same_bytes(cvt_case(false, 1 << 20, 1, 1, 1, 256, 3, 1), "float to half, spread");
  taken += same_bytes(cvt_case(false, 1 << 20, 1, 1, 1, 256, 4, 2), "float to half, the half range");
  taken += same_bytes(cvt_case(false, 1000, 7, 2, 3, 256, 5, 0), "float to half, channels");
  VCHECK_EQ(taken, turbo_mode() ? 5 : 0);
}

VTEST(another_build_or_an_overlap_stays_in_the_interpreter) {
  if (ptx_other()) return;   // (edits the sm_86 text by hand)
  // One instruction changed: another fingerprint.
  std::string text = kPtx;
  const std::string from = "fma.rn.ftz.f32 %f4, %f3, %f1, %f2;";   // scale_f32's first fma, its two operands swapped
  const size_t at = text.find(from);
  VCHECK(at != std::string::npos);
  text.replace(at, from.size(), "fma.rn.ftz.f32 %f4, %f3, %f2, %f1;");
  const ptx::Module other = ptx::parse(text);
  const ptx::EntryFn* fn = nullptr;
  for (const auto& e : other.entries)
    if (e.name == kScale) fn = &e;
  VCHECK(fn != nullptr);
  const Result a = run(scale_case(5000, 256, 20, false, 0, 7), nullptr, fn);
  VCHECK(a.st.instructions > 0);
  // dst three floats into src0: the blocks' order would show (the interpreter's own result then depends on its threads, so only
  // where the launch ran is checked).
  BinCase c;
  c.ne1 = 3, c.shift_out = true;
  VCHECK(run(bin_case(c), nullptr).st.instructions > 0);
}

VTEST(check_mode_runs_the_interpreter_and_finds_no_difference) {
  std::remove(kLog.c_str());
  const std::vector<Build> builds = {bin_case(bin_cases()[2]), rms_case(rms_cases()[2]), rms_case(rms_cases()[4]), scale_case(9999, 256, 5, false, 5, 8),
                                     cvt_case(true, 4096, 3, 1, 1, 256, 9, 0), cvt_case(false, 4096, 3, 1, 1, 256, 10, 2)};
  for (const Build& b : builds) {
    const Result o = run(b, "check"), ref = run(b, "0");
    VCHECK(o.st.instructions > 0);
    VCHECK(o.out == ref.out);
  }
  int same = 0, different = 0;
  if (std::FILE* f = std::fopen(kLog.c_str(), "r")) {
    char line[512];
    while (std::fgets(line, sizeof line, f)) {
      if (!std::strncmp(line, "check-same", 10)) ++same;
      if (!std::strncmp(line, "CHECK-DIFFERENT", 15)) ++different;
    }
    std::fclose(f);
  }
  std::remove(kLog.c_str());
  VCHECK_EQ(different, 0);
  VCHECK_EQ(same, turbo_mode() ? int(builds.size()) : 0);
}

VTEST_MAIN
