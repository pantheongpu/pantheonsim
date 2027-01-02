// Round 39 (part h), patch 0248 (docs/cpuollama-r39.md): the small elementwise kernels of an Ollama v0.40.21 decode step (gated silu and sigmoid,
// concat_cont, cpy_scalar, ssm_conv_f32, k_bin_bcast, the one-warp RMS norms and rms_norm_mul_rope) run as host code under turbo (include/vgpu/exec/ptx_host_kernels_oll40_elem.inc), against
// the PTX interpreter running the same kernels (llama.cpp's, MIT licensed, as Ollama ships them: ggml_elem40.ptx.inc, entries of the library's
// sm_86 PTX unchanged; test_turbo_elem40_sm120.cpp: sm_120's).
//
// Every case runs twice: VGPU_TURBO_PTX_KERNELS=0 (the interpreter) and the default with the check off. The stored bytes, and every byte around
// them, must be the same. Then the rules, and (last) a host result made wrong is caught.
//
// VGPU_O40_ELEM_PTX=<file.ptx>: the same cases on that file's entries (another architecture's).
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
#include "vgpu/exec/mufu_wide.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/ptx/parser.hpp"
#include "vgpu/registry.hpp"
#include "vgpu/exec/oll40_card.hpp"
#include "vtest.hpp"
#include "ggml_ptx_arch.hpp"

using namespace vgpu;
using vgpu::exec::LaunchConfig;

namespace {

const char* kElemPtx =
#include VGPU_GGML_PTX(ggml_elem40)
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

enum Kind { Silu, Sigmoid, Concat, Copy, Conv, Add, Mul, NormW, NormC, NormRope, NormRopeHalf, MatVecF };
struct Case {
  Kind kind = Silu;
  int64_t ne0 = 300, rows = 5, ne00 = 100;   // Concat: ne00 of src0
  int64_t pad = 0;                            // extra values between the input rows
  int64_t nt = 1, ns = 1;                     // Conv
  bool odd = false, bias = true, in_place = false, null0 = false, out_over_in = false, scattered = false;
  int threads = 256, layout = 0;             // NormRope: 0 pairs side by side, 1 halves apart, 2 mrope, 3 mrope interleaved
  bool yarn = false, set_rows = false;
  uint32_t by0 = 0, by1 = 0;   // Add, Mul: src1's sizes (0: the output's)
  uint64_t seed = 1;
};
std::string part_of(const Case& c) {
  if (c.kind == MatVecF) return "mul_mat_vec_fIffLi1ELi256ELb0ELb0E";
  if (c.kind >= NormRope) return "rms_norm_mul_rope_f32ILi" + std::to_string(c.threads) + "ELb0E" + (c.kind == NormRopeHalf ? "6__half" : "fLb");
  static const char* const parts[9] = {"7op_siluEfEEf", "10op_sigmoidEfEEf", "11concat_contIjLi0E", "12cpy_1_scalarIffE", "12ssm_conv_f32ILb1ELm128ELm4E", "6op_addEffEEfff", "6op_mulEffEEfff",
                                       "rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0E", "rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1E"};
  return parts[c.kind];
}
std::string describe(const Case& c) {
  char b[300];
  std::snprintf(b, sizeof b, "%s ne0=%lld rows=%lld ne00=%lld pad=%lld nt=%lld ns=%lld odd=%d bias=%d in_place=%d null0=%d scattered=%d by=%u,%u T=%d layout=%d yarn=%d set=%d seed=%llu", part_of(c).c_str(), (long long)c.ne0,
                (long long)c.rows, (long long)c.ne00, (long long)c.pad, (long long)c.nt, (long long)c.ns, c.odd, c.bias, c.in_place, c.null0, c.scattered, c.by0, c.by1, c.threads, c.layout, c.yarn, c.set_rows,
                static_cast<unsigned long long>(c.seed));
  return b;
}
std::array<uint32_t, 3> fastdiv_of(uint32_t d) {   // llama.cpp's init_fastdiv_values
  uint32_t shift = 0;
  while ((uint64_t{1} << shift) < d) ++shift;
  return {static_cast<uint32_t>(((uint64_t{1} << 32) * ((uint64_t{1} << shift) - d)) / d + 1), shift, d};
}

Outcome run(const Case& c, const char* host_kernels, const char* check = "0", const std::string& text = kElemPtx) {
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
  LaunchConfig cfg;
  std::vector<std::vector<uint8_t>> args;
  const uint64_t none = 0;
  const auto i64 = [](int64_t v) { return bytes_of(v); };
  std::vector<uint32_t> dst;
  uint64_t pd = 0;
  const uint64_t n = static_cast<uint64_t>(c.ne0 * c.rows);
  const auto output = [&](uint64_t words, uint64_t over) {
    dst = floats(words + 16, 3.0f);
    pd = c.out_over_in ? over + (c.kind == NormW || c.kind == NormC ? 16 : 4) : c.in_place ? over : put_v(dst);
  };
  if (c.kind == Silu || c.kind == Sigmoid) {
    const int64_t o0 = c.ne0 + c.pad, o1 = c.pad ? c.ne0 + 2 * c.pad : o0;
    const uint64_t x = put_v(floats(static_cast<uint64_t>(o0 * c.rows + 16), 8.0f)), g = put_v(floats(static_cast<uint64_t>(o1 * c.rows + 16), 3.0f));
    output(n, x);
    args = {bytes_of(x), bytes_of(g), bytes_of(pd), i64(static_cast<int64_t>(n)), i64(c.ne0), i64(o0), i64(o1)};
    cfg.grid = {static_cast<uint32_t>((n + 255) / 256), 1, 1}, cfg.block = {256, 1, 1};
  } else if (c.kind == Concat) {
    const uint64_t a = put_v(floats(n + 16, 3.0f)), b = put_v(floats(static_cast<uint64_t>((c.ne0 - c.ne00) * c.rows + 16), 3.0f));
    output(n, a);
    args = {bytes_of(a), bytes_of(b), bytes_of(pd), i64(c.ne00), i64(c.rows), i64(1), i64(c.ne0), i64(c.rows), i64(1)};
    cfg.grid = {static_cast<uint32_t>(std::min<uint64_t>(128, (n + 255) / 256)), 1, 1}, cfg.block = {256, 1, 1};
  } else if (c.kind == Copy) {   // rows of ne0 values with a pad (or values apart) to rows of ne00
    const int64_t step = c.scattered ? 3 : 1, sr = c.ne0 * step + c.pad, dr = c.ne00, m = static_cast<int64_t>(n) / dr;
    const uint64_t x = put_v(floats(static_cast<uint64_t>(sr * c.rows + 16), 3.0f));
    output(static_cast<uint64_t>((dr + c.pad) * m), x);
    args = {bytes_of(x), bytes_of(pd), i64(static_cast<int64_t>(n)), i64(c.ne0), i64(c.rows), i64(1), i64(4 * step), i64(4 * sr), i64(4 * sr * c.rows), i64(4 * sr * c.rows),
            i64(dr), i64(m), i64(1), i64(4), i64(4 * (dr + c.pad)), i64(4 * (dr + c.pad) * m), i64(4 * (dr + c.pad) * m)};
    cfg.grid = {static_cast<uint32_t>((n + 63) / 64), 1, 1}, cfg.block = {64, 1, 1};
  } else if (c.kind == Conv) {
    const int64_t nr = c.ne0, xr = c.nt + 3 + c.pad;
    const uint64_t x = put_v(floats(static_cast<uint64_t>(xr * nr * c.ns), 3.0f)), w = put_v(floats(static_cast<uint64_t>(4 * nr), 1.0f)), b = put_v(floats(static_cast<uint64_t>(nr), 1.0f));
    output(static_cast<uint64_t>(nr * c.nt * c.ns), x);
    args = {bytes_of(x), bytes_of(w), bytes_of(c.bias ? b : none), i32(4), i32(4 * xr), i32(4 * xr * nr), i32(16), bytes_of(pd), i32(4), i32(4 * nr), i32(4 * nr * c.nt), i64(c.nt)};
    cfg.grid = {static_cast<uint32_t>(c.ns), static_cast<uint32_t>(nr / 128), 1}, cfg.block = {128, 1, 1};
  } else if (c.kind == MatVecF) {   // ns rows of ne0 pairs, rows channels, nt samples; set_rows: the matrices by id
    const int64_t nx = c.ns, ny = c.rows, nz = c.nt, sx = 2 * c.ne0 + c.pad, sy = 2 * c.ne0 + 2, sd = nx + 1, ids_row = ny + 1;
    const uint64_t x = put_v(floats(static_cast<uint64_t>(sx * nx * ny * nz), 3.0f)), y = put_v(floats(static_cast<uint64_t>(sy * ny * nz), 3.0f));
    std::vector<int32_t> ids(static_cast<size_t>(ids_row * nz));
    for (int32_t& v : ids) v = static_cast<int32_t>(r.next() % static_cast<uint32_t>(ny));
    const uint64_t pi = put_v(ids);
    output(static_cast<uint64_t>(sd * ny * nz), x);
    const auto fd = [](int64_t v) { return bytes_of(fastdiv_of(static_cast<uint32_t>(v))); };
    args = {bytes_of(x), bytes_of(y), bytes_of(c.set_rows ? pi : none), std::vector<uint8_t>(80, 0), bytes_of(pd), i32(c.ne0), fd(ny), i32(sx), i32(sy), i32(sd), fd(1),
            i32(sx * nx), i32(sy), i32(sd), fd(1), i32(sx * nx * ny), i32(sy * ny), i32(sd * ny), i32(ids_row)};
    cfg.grid = {static_cast<uint32_t>(nx), static_cast<uint32_t>(ny), static_cast<uint32_t>(nz)}, cfg.block = {256, 1, 1}, cfg.shared_bytes = 128;
  } else if (c.kind >= NormW) {   // ns blocks across, rows down, 2 planes; the weight one row, or one a block, or a short one repeated
    const int64_t nx = c.ns, ny = c.rows, nz = c.set_rows ? 1 : 2, sx = c.ne0 + c.pad, all = nx * ny * nz, w0 = c.by0 ? c.by0 : c.ne0;
    const bool half = c.kind == NormRopeHalf;
    const uint64_t x = put_v(floats(static_cast<uint64_t>(sx * all + 16), 3.0f)), w = put_v(floats(static_cast<uint64_t>(w0 * nx), 2.0f));
    output(static_cast<uint64_t>(c.ne0 * all) / (half ? 2 : 1), x);
    const auto f = [](float v) { return bytes_of(v); };
    const auto fd = [](int64_t v) { return bytes_of(fastdiv_of(static_cast<uint32_t>(v))); };
    if (c.kind == NormW || c.kind == NormC) {
      args = {bytes_of(x), bytes_of(pd), i32(static_cast<int32_t>(c.ne0)), i32(static_cast<int32_t>(ny)), i32(static_cast<int32_t>(nz)), i64(sx), i64(sx * nx), i64(sx * nx * ny), f(1e-5f),
              bytes_of(w), i64(w0), i64(0), i64(0), fd(c.ne0), fd(nx), fd(1), fd(1), bytes_of(none), i64(0), i64(0), i64(0), fd(1), fd(1), fd(1), fd(1), f(0.0625f)};
      cfg.grid = {static_cast<uint32_t>(nx), static_cast<uint32_t>(ny), 1}, cfg.block = {32, 1, 1};
    } else {
      std::vector<int32_t> pos(static_cast<size_t>(4 * ny)), sec{3, 5, 4, 2};
      std::vector<int64_t> ids(static_cast<size_t>(ny));
      for (size_t i = 0; i < pos.size(); ++i) pos[i] = static_cast<int32_t>(i * 37 % 1000);
      for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int64_t>(ids.size() - 1 - i);
      const uint64_t pp = put_v(pos), pi = put_v(ids);
      const std::array<float, 2> corr{4.0f, 20.0f};
      const std::array<int32_t, 4> sections{sec[0], sec[1], sec[2], sec[3]};
      const auto flag = [](bool v) { return std::vector<uint8_t>(1, v); };
      args = {bytes_of(x), bytes_of(pd), i32(static_cast<int32_t>(c.ne0)), i32(static_cast<int32_t>(ny)), i32(static_cast<int32_t>(nz)), i64(sx), i64(sx * nx), i64(sx * nx * ny),
              i64(c.ne0), i64(c.ne0 * nx), i64(c.ne0 * nx * ny), f(1e-6f), bytes_of(w), i64(w0), i64(0), i64(0), fd(w0), fd(nx), fd(1), fd(1),
              i32(static_cast<int32_t>(c.ne00)), bytes_of(pp), f(c.yarn ? 0.5f : 1.0f), f(c.yarn ? 1.0f : 0.0f), f(1.0f), bytes_of(corr), f(1e-4f), bytes_of(none), bytes_of(sections),
              bytes_of(c.set_rows ? pi : none), i32(c.set_rows ? static_cast<int32_t>(c.ne0 * nx) : 0), flag(c.layout == 1), flag(c.layout >= 2), flag(c.layout == 3)};
      args[26] = f(std::pow(10000.0f, -2.0f / static_cast<float>(c.ne00 ? c.ne00 : 2)));
      cfg.grid = {static_cast<uint32_t>(nx), static_cast<uint32_t>(ny), 1}, cfg.block = {static_cast<uint32_t>(c.threads), 1, 1}, cfg.shared_bytes = 128;
    }
  } else {
    const uint32_t e0 = static_cast<uint32_t>(c.ne0), e1 = static_cast<uint32_t>(c.rows), e2 = 2, e3 = 3, b0 = c.by0 ? c.by0 : e0, b1 = c.by1 ? c.by1 : e1, s0 = e0 + static_cast<uint32_t>(c.pad);
    const uint64_t a = put_v(floats(uint64_t{s0} * e1 * e2 * e3, 3.0f)), b = put_v(floats(uint64_t{b0} * b1 * e2, 3.0f));
    output(uint64_t{s0} * e1 * e2 * e3, a);
    const auto u = [](uint32_t v) { return bytes_of(v); };
    args = {bytes_of(c.null0 ? none : a), bytes_of(b), bytes_of(pd), u(e0), u(e1), u(e2), bytes_of(fastdiv_of(e3)), bytes_of(fastdiv_of(b0)), bytes_of(fastdiv_of(b1)), bytes_of(fastdiv_of(e2)),
            bytes_of(fastdiv_of(1)), u(s0), u(s0 * e1), u(s0 * e1 * e2), u(1), u(s0), u(s0 * e1), u(s0 * e1 * e2), u(c.scattered ? 0 : 1), u(b0), u(b0 * b1), u(b0 * b1 * e2), bytes_of(b)};
    cfg.grid = {(e0 + 255) / 256, e1, e2 * e3}, cfg.block = {256, 1, 1};
  }
  Outcome o;
  o.stats = exec::launch(entry(text, part_of(c)), cfg, args, mem, prof);
  o.out.resize(dst.size() * 4);
  if (!c.out_over_in) mem.read(pd, o.out.data(), o.out.size() - 64);
  return o;
}

std::vector<Case> cases() {
  std::vector<Case> v;
  uint64_t seed = 0;
  const auto add = [&](Kind k, auto&& f) {
    for (const bool odd : {false, true}) {
      Case x;
      x.kind = k, x.odd = odd, x.seed = ++seed;
      f(x);
      v.push_back(x);
    }
  };
  for (Kind k : {Silu, Sigmoid}) {
    add(k, [](Case&) {});
    add(k, [](Case& c) { c.ne0 = 4096, c.rows = 1; });
    add(k, [](Case& c) { c.pad = 7, c.rows = 9; });
    add(k, [](Case& c) { c.in_place = true, c.ne0 = 5000, c.rows = 3; });
  }
  add(Concat, [](Case&) {});
  add(Concat, [](Case& c) { c.ne0 = 4, c.ne00 = 3, c.rows = 4096; });
  add(Concat, [](Case& c) { c.ne0 = 20000, c.ne00 = 1, c.rows = 5; });
  add(Concat, [](Case& c) { c.ne00 = 0; });
  add(Concat, [](Case& c) { c.ne00 = c.ne0; });
  add(Copy, [](Case&) {});
  add(Copy, [](Case& c) { c.pad = 5, c.ne0 = 64, c.rows = 30, c.ne00 = 96; });
  add(Copy, [](Case& c) { c.pad = 1, c.ne0 = 3, c.rows = 8192, c.ne00 = 3 * 8192; });   // a convolution state moved on
  add(Copy, [](Case& c) { c.pad = 1, c.ne0 = 3 * 8192, c.rows = 1, c.ne00 = 3; });
  add(Copy, [](Case& c) { c.scattered = true, c.ne0 = 64, c.rows = 30, c.ne00 = 64; });
  add(Copy, [](Case& c) { c.scattered = true, c.pad = 2, c.ne0 = 1, c.rows = 600, c.ne00 = 600; });   // one value a row
  add(Conv, [](Case& c) { c.ne0 = 256; });
  add(Conv, [](Case& c) { c.ne0 = 256, c.nt = 9, c.ns = 2, c.pad = 1; });
  add(Conv, [](Case& c) { c.ne0 = 128, c.nt = 12, c.bias = false; });
  for (Kind k : {Add, Mul}) {
    add(k, [](Case&) {});
    add(k, [](Case& c) { c.by0 = 1; });
    add(k, [](Case& c) { c.by0 = 100, c.by1 = 1, c.pad = 3; });
    add(k, [](Case& c) { c.in_place = true, c.by1 = 1; });
    add(k, [](Case& c) { c.null0 = true; });
    add(k, [](Case& c) { c.scattered = true, c.by0 = 1; });
  }
  for (Kind k : {NormW, NormC}) {
    add(k, [](Case& c) { c.ne0 = 128, c.ns = 32, c.rows = 1; });
    add(k, [](Case& c) { c.ne0 = 64, c.ns = 5, c.rows = 7, c.pad = 4; });
    add(k, [](Case& c) { c.ne0 = 128, c.ns = 16, c.rows = 3, c.in_place = true; });
    add(k, [](Case& c) { c.ne0 = 32, c.ns = 3, c.rows = 2; });
  }
  for (Kind k : {NormRope, NormRopeHalf})
    for (int threads : {64, 256})
      for (int layout = 0; layout < 4; ++layout) {
        add(k, [&](Case& c) { c.threads = threads, c.layout = layout, c.ne0 = threads == 64 ? 128 : 256, c.ne00 = c.ne0, c.ns = 4, c.rows = 3; });
        add(k, [&](Case& c) { c.threads = threads, c.layout = layout, c.ne0 = 192, c.ne00 = 128, c.ns = 3, c.rows = 5, c.pad = 8, c.yarn = true, c.by0 = 64; });
        add(k, [&](Case& c) { c.threads = threads, c.layout = layout, c.ne0 = 640, c.ne00 = 640, c.ns = 2, c.rows = 2, c.set_rows = true; });
      }
  add(NormRope, [](Case& c) { c.ne0 = 256, c.ne00 = 256, c.ns = 4, c.rows = 2, c.in_place = true; });
  for (int64_t pairs : {1, 7, 255, 256, 1024, 1029, 2600}) add(MatVecF, [&](Case& c) { c.ne0 = pairs, c.ns = 9, c.rows = 2; });
  add(MatVecF, [](Case& c) { c.ne0 = 1024, c.ns = 256, c.rows = 1; });
  add(MatVecF, [](Case& c) { c.ne0 = 300, c.ns = 3, c.rows = 4, c.nt = 3, c.pad = 6; });
  add(MatVecF, [](Case& c) { c.ne0 = 300, c.ns = 5, c.rows = 4, c.set_rows = true; });
  return v;
}

std::string renumbered(const std::string& text) {   // another allocation of the same code
  std::string s = std::regex_replace(text, std::regex(R"(%(r|f|rd|rs|p)(\d+))"), "%$1$022");
  s = std::regex_replace(s, std::regex(R"(%(r|f|rd|rs|p)<(\d+)>)"), "%$1<$023>");   // (as many as the numbers need: the parser makes every register declared)
  return std::regex_replace(s, std::regex(R"(\$L__BB(\d+)_)"), "$$L__BB7$1_");
}
std::vector<Case> one_of_each() {
  std::vector<Case> v(12);
  for (int i = 0; i < 12; ++i) v[static_cast<size_t>(i)].kind = static_cast<Kind>(i), v[static_cast<size_t>(i)].seed = 4000 + static_cast<uint64_t>(i);
  v[Conv].ne0 = 256;
  for (int i = NormW; i <= NormRopeHalf; ++i) v[static_cast<size_t>(i)].ne0 = 128, v[static_cast<size_t>(i)].ns = 4;
  return v;
}

}  // namespace

VTEST(elem_same_bytes) {
  std::string text = kElemPtx;
  const char* const file = std::getenv("VGPU_O40_ELEM_PTX");
  if (file && *file) {
    std::ifstream in(file);
    std::stringstream ss;
    ss << in.rdbuf();
    text = ss.str();
  }
  int n = 0;
  for (const Case& c : cases()) {
    const Outcome a = run(c, "0", "0", text), b = run(c, nullptr, "0", text);
    VCHECK(a.stats.instructions > 0);
    require_same(a, b, describe(c));
    if ((b.stats.instructions == 0) != taken_here()) throw vtest::Failure("taken or not: " + describe(c));
    ++n;
  }
  std::printf("elem: %d cases\n", n);
}

VTEST(elem_rules) {
  const std::string other = renumbered(kElemPtx);
  for (const Case& c : one_of_each()) {
    const Outcome a = run(c, "0"), b = run(c, nullptr, "0", other);
    require_same(a, b, "renumbered " + describe(c));
    VCHECK_EQ(b.stats.instructions == 0, taken_here());
    std::string ch = kElemPtx;   // the kernel's first instruction twice, and an addition another operation
    const size_t from = ch.find("\n{", ch.find(part_of(c)));
    const size_t at = ch.find(c.kind == Concat || c.kind == Copy ? "add.s64" : "mul.lo", from);
    VCHECK(at != std::string::npos);
    ch.insert(ch.find('\n', at) + 1, "add.s64 %rd1, %rd1, 0;\n");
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
    unsetenv("VGPU_THREADS");
    require_same(a, run(c, "check"), "check " + describe(c));
  }
}

// The wide units are the model's: every mantissa at a few exponents of each unit, both signs, and the operands' classes.
VTEST(elem_wide_units) {
#if defined(__x86_64__) && defined(__GNUC__)
  if (!__builtin_cpu_supports("avx2")) return;
  uint64_t bad = 0;
  const auto both = [&](const uint32_t (&x)[8]) {
    uint32_t r[8], e[8];
    std::memcpy(r, x, 32), std::memcpy(e, x, 32);
    vgpu::mufu::wide::rcp8(r), vgpu::mufu::wide::ex2_8(e);
    for (int l = 0; l < 8; ++l) bad += (r[l] != vgpu::mufu::eval(vgpu::mufu::OpRcp, x[l])) + (e[l] != vgpu::mufu::eval(vgpu::mufu::OpEx2, x[l]));
  };
  uint32_t x[8];
  for (uint32_t e : {126u, 133u})
    for (uint32_t m = 0; m < 0x800000u; m += 8) {
      for (uint32_t l = 0; l < 8; ++l) x[l] = (m & 8) << 28 | e << 23 | (m + l);
      both(x);
    }
  for (uint32_t h = 0; h < 0x10000u; ++h) {   // every sign, exponent and leading mantissa bits, with eight tails
    static constexpr uint32_t tails[8] = {0, 1, 0x7FFF, 0x8000, 0xFFFF, 0x1234, 0xEDCB, 2};
    for (int l = 0; l < 8; ++l) x[l] = h << 16 | tails[l];
    both(x);
  }
  VCHECK_EQ(bad, uint64_t{0});
#endif
}

VTEST(elem_first_launch_checked) {
  Case c;
  c.ne0 = 777, c.seed = 99;   // a key no other test makes
  const Outcome plain = run(c, "0"), first = run(c, nullptr, nullptr), second = run(c, nullptr, nullptr);
  require_same(plain, first, "checked");
  require_same(plain, second, "trusted");
  VCHECK(first.stats.instructions > 0);
  VCHECK_EQ(second.stats.instructions == 0, taken_here());
}

// With a card in use these kernels are the interpreter's, as before patch 0248 (vgpu/exec/oll40_card.hpp); VGPU_TURBO_OLL40_CARD says otherwise.
VTEST(elem_with_a_card) {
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
