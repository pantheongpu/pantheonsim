// Round 28 part Q (patch 0073, docs/libs2-r28.md): the driver-free part of the card's cuDNN / cuFFT / cuSOLVER / cuSPARSE path
// (vgpu/host_gpu_r28_libs2.hpp): the device memory a call reads and writes, the switches (off unless VGPU_HOST_GPU_LIBS2=1), the library files and the
// search list, the plan key and the filter format. No driver, no card.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_libs2.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
Lib2Tensor nchw(uint64_t addr, int type, int64_t n, int64_t c, int64_t h, int64_t w) {
  Lib2Tensor t;
  t.addr = addr;
  t.type = type;
  t.rank = 4;
  const int64_t d[4] = {n, c, h, w}, s[4] = {c * h * w, h * w, w, 1};
  for (int i = 0; i < 4; ++i) t.dims[i] = d[i], t.strides[i] = s[i];
  return t;
}
Lib2Tensor nhwc(uint64_t addr, int type, int64_t n, int64_t c, int64_t h, int64_t w) {   // dims stay N, C, H, W; the memory is N, H, W, C
  Lib2Tensor t = nchw(addr, type, n, c, h, w);
  t.strides[0] = h * w * c, t.strides[1] = 1, t.strides[2] = w * c, t.strides[3] = c;
  return t;
}
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
}  // namespace

VTEST(a_tensor_is_its_span_and_a_call_reads_and_writes_what_its_masks_say) {
  Lib2Call c;
  c.family = kL2Conv;
  c.op = kL2ConvFwd;
  c.t = {nchw(0x1000, kLibF32, 2, 3, 4, 5), nchw(0x9000, kLibF32, 6, 3, 3, 3), nchw(0x20000, kLibF16, 2, 6, 4, 5)};
  VCHECK(c.t[0].count() == 120 && c.t[0].span() == 120 && c.t[0].bytes() == 480 && c.t[0].packed());
  VCHECK(c.t[2].bytes() == 2u * 6 * 4 * 5 * 2);
  lib2_regions(c, 0x3u, 0x4u);   // beta 0: y is written only
  VCHECK(c.regions.size() == 3);
  VCHECK(c.regions[0].addr == 0x1000 && c.regions[0].span() == 480 && c.regions[0].read && !c.regions[0].write);
  VCHECK(c.regions[2].addr == 0x20000 && c.regions[2].write && !c.regions[2].read && c.regions[2].type == kLibF16);
  lib2_regions(c, 0x7u, 0x4u);   // beta blends y: read too
  VCHECK(c.regions.size() == 3 && c.regions[2].read && c.regions[2].write);
  // The channels-last layout has the same span; it is not packed in the order of its dims.
  const Lib2Tensor l = nhwc(0x1000, kLibF32, 2, 3, 4, 5);
  VCHECK(l.count() == 120 && l.span() == 120 && !l.packed());
}

VTEST(a_written_tensor_with_gaps_is_read_too_and_an_absent_one_has_no_region) {
  Lib2Call c;
  c.family = kL2Solver;
  c.op = kL2Getrf;
  // 3 x 4 with a leading dimension of 5: 12 elements over a span of 3 * 5 + 3.
  c.t = {lib2_matrix(0x1000, kLibF64, 3, 4, 5), lib2_span(0, kLibI32, 0), lib2_span(0x8000, kLibI32, 1)};
  VCHECK(c.t[0].count() == 12 && c.t[0].span() == 18 && c.t[0].bytes() == 144);
  lib2_regions(c, 0u, 0x7u);
  VCHECK(c.regions.size() == 2);   // (no pivots asked for)
  VCHECK(c.regions[0].read && c.regions[0].write && c.regions[0].span() == 144);
  VCHECK(c.regions[1].addr == 0x8000 && !c.regions[1].read && c.regions[1].write && c.regions[1].span() == 4);
  // A dense matrix (ld == rows) written is written only.
  c.t[0] = lib2_matrix(0x1000, kLibF64, 3, 4, 3);
  lib2_regions(c, 0u, 0x7u);
  VCHECK(!c.regions[0].read && c.regions[0].write && c.regions[0].span() == 96);
}

VTEST(the_same_memory_named_twice_is_one_region) {
  // An in-place transform: input and output are the same span.
  Lib2Call c;
  c.family = kL2Fft;
  c.op = kL2FftExec;
  c.t = {lib2_span(0x4000, kLibF32, 2048), lib2_span(0x4000, kLibF32, 2048)};
  lib2_regions(c, 0x1u, 0x2u);
  VCHECK(c.regions.size() == 1 && c.regions[0].read && c.regions[0].write && c.regions[0].span() == 8192);
  // Batch normalization in training: scale and bias are two regions, the running statistics are read and written.
  Lib2Call b;
  b.family = kL2Norm;
  b.op = kL2BnTraining;
  b.t = {nchw(0x10000, kLibF32, 2, 8, 4, 4), nchw(0x20000, kLibF32, 2, 8, 4, 4), lib2_span(0x100, kLibF32, 8), lib2_span(0x200, kLibF32, 8), lib2_span(0x300, kLibF32, 8),
         lib2_span(0x400, kLibF32, 8), Lib2Tensor{}, Lib2Tensor{}};
  lib2_regions(b, 0x1u | 0x4u | 0x8u | 0x10u | 0x20u, 0x2u | 0x10u | 0x20u | 0x40u | 0x80u);
  VCHECK(b.regions.size() == 6);
  VCHECK(b.regions[4].read && b.regions[4].write && !b.regions[1].read && b.regions[1].write);
}

VTEST(nothing_is_on_unless_the_switch_says_so) {
  g_env.clear();
  Lib2Switches s = lib2_switches(env);
  VCHECK(!s.on && !s.verify && !s.force && s.min_work == 65536.0);
  g_env["VGPU_HOST_GPU"] = "turbo";
  for (int f = 0; f < kL2Families; ++f) VCHECK(!lib2_wanted(env, f));
  g_env["VGPU_HOST_GPU_LIBS2"] = "1";
  s = lib2_switches(env);
  VCHECK(s.on);
  for (int f = 0; f < kL2Families; ++f) VCHECK(s.family[f] && lib2_wanted(env, f) && s.ceiling[f] == lib2_default_ceiling(f));
  VCHECK(!lib2_wanted(env, kL2Families) && !lib2_wanted(env, -1));
  g_env["VGPU_HOST_GPU_LIBS2_FFT"] = "0";
  g_env["VGPU_HOST_GPU_LIBS2_VERIFY"] = "1";
  g_env["VGPU_HOST_GPU_LIBS2_MIN_WORK"] = "1000";
  g_env["VGPU_HOST_GPU_LIBS2_HOST_CEIL_CONV"] = "5e9";
  s = lib2_switches(env);
  VCHECK(!s.family[kL2Fft] && s.family[kL2Conv] && s.verify && s.min_work == 1000.0 && s.ceiling[kL2Conv] == 5e9);
  VCHECK(!lib2_wanted(env, kL2Fft) && lib2_wanted(env, kL2Sparse));
  // Exact mode and simple mode never hand a call over.
  g_env["VGPU_HOST_GPU"] = "exact";
  VCHECK(!lib2_wanted(env, kL2Conv));
  g_env.erase("VGPU_HOST_GPU");
  VCHECK(!lib2_wanted(env, kL2Conv));
  VCHECK(std::string(lib2_family_name(kL2Conv)) == "conv" && std::string(lib2_family_name(kL2Sparse)) == "sparse");
}

VTEST(the_libraries_are_loaded_in_dependency_order_from_the_first_directory_that_has_them) {
  const std::vector<Lib2File> dnn = lib2_files(kL2Conv), sol = lib2_files(kL2Solver), sp = lib2_files(kL2Sparse), fft = lib2_files(kL2Fft);
  VCHECK(!dnn.empty() && std::string(dnn.back().name) == "libcudnn.so.9" && dnn.back().need && std::string(dnn.front().name) == "libcudnn_graph.so.9");
  VCHECK(lib2_files(kL2Norm).size() == dnn.size());
  VCHECK(sol.size() == 3 && std::string(sol[0].name) == "libnvJitLink.so.13" && std::string(sol[1].name) == "libcusparse.so.12" &&
         std::string(sol[2].name) == "libcusolver.so.12");
  VCHECK(sp.size() == 2 && std::string(sp.back().name) == "libcusparse.so.12" && fft.size() == 1);
  VCHECK(lib2_files(99).empty());
  const std::vector<std::string> d = lib2_dirs("/a:/b", "/c", "/cublas", "/venv/torch/lib", nullptr);
  VCHECK(d.size() >= 7);
  VCHECK(d[0] == "/a" && d[1] == "/b" && d[2] == "/c" && d[3] == "/cublas");
  VCHECK(d[4] == "/venv/torch/lib/../../nvidia/cudnn/lib" && d[5] == "/venv/torch/lib/../../nvidia/cu13/lib");
  const std::vector<std::string> u = lib2_dirs("/a:/a", "/a", "/a", "", nullptr);   // (named twice: searched once)
  VCHECK(u[0] == "/a" && (u.size() < 2 || u[1] != "/a"));
  const std::string maps =
      "7f00-7f01 r-xp 00000000 08:01 1 /usr/lib/x86_64-linux-gnu/libc.so.6\n"
      "7f02-7f03 r-xp 00000000 08:01 2 /venv/lib/python3.12/site-packages/torch/lib/libtorch_cuda.so\n"
      "7f04-7f05 rw-p 00000000 00:00 0\n";
  VCHECK(lib2_mapped_dir(maps, "libtorch_cuda.so") == "/venv/lib/python3.12/site-packages/torch/lib");
  VCHECK(lib2_mapped_dir(maps, "libtorch.so").empty() && lib2_mapped_dir("", "x").empty());
}

VTEST(a_plan_is_keyed_by_shape_and_parameters_not_by_addresses_or_scalars) {
  Lib2Call a;
  a.family = kL2Conv;
  a.op = kL2ConvFwd;
  a.t = {nchw(0x1000, kLibF32, 2, 3, 8, 8), nchw(0x9000, kLibF32, 6, 3, 3, 3), nchw(0x20000, kLibF32, 2, 6, 8, 8)};
  a.i = {2, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0};
  a.d = {1.0, 0.0};
  Lib2Call b = a;
  b.t[0].addr = 0x5000, b.t[2].addr = 0x70000, b.d = {2.0, 1.0};
  VCHECK(lib2_plan_key(a) == lib2_plan_key(b));
  b = a, b.t[0].dims[0] = 4;
  VCHECK(lib2_plan_key(a) != lib2_plan_key(b));
  b = a, b.i[4] = 0;   // (padding)
  VCHECK(lib2_plan_key(a) != lib2_plan_key(b));
  b = a, b.op = kL2ConvData;
  VCHECK(lib2_plan_key(a) != lib2_plan_key(b));
  b = a, b.t[1] = nhwc(0x9000, kLibF32, 6, 3, 3, 3);
  VCHECK(lib2_plan_key(a) != lib2_plan_key(b));
  b = a, b.t[0].type = kLibF16;
  VCHECK(lib2_plan_key(a) != lib2_plan_key(b));
  b = a, b.t[2].addr = 0;   // (an absent tensor is another call)
  VCHECK(lib2_plan_key(a) != lib2_plan_key(b));
}

VTEST(a_filters_format_is_read_from_its_strides) {
  VCHECK(lib2_filter_format(nchw(0x1000, kLibF32, 6, 3, 3, 3)) == 0);
  VCHECK(lib2_filter_format(nhwc(0x1000, kLibF32, 6, 3, 3, 3)) == 1);
  Lib2Tensor odd = nchw(0x1000, kLibF32, 6, 3, 3, 3);
  odd.strides[0] *= 2;   // (gaps between the filters: neither format)
  VCHECK(lib2_filter_format(odd) == -1);
  Lib2Tensor swapped = nchw(0x1000, kLibF32, 6, 3, 3, 5);
  std::swap(swapped.strides[2], swapped.strides[3]);
  VCHECK(lib2_filter_format(swapped) == -1);
  Lib2Tensor flat = lib2_span(0x1000, kLibF32, 64);
  VCHECK(lib2_filter_format(flat) == -1);
  // 3-D: K, C, D, H, W.
  Lib2Tensor t;
  t.addr = 0x1000, t.type = kLibF32, t.rank = 5;
  const int64_t d[5] = {4, 2, 3, 3, 3}, s[5] = {54, 27, 9, 3, 1};
  for (int i = 0; i < 5; ++i) t.dims[i] = d[i], t.strides[i] = s[i];
  VCHECK(lib2_filter_format(t) == 0);
}

VTEST(the_rules_units_are_finite_and_grow_with_the_call) {
  VCHECK(lib2_log2(1.0) >= 0.0 && lib2_log2(1024.0) > 9.9 && lib2_log2(1024.0) < 10.1);
  for (int f = 0; f < kL2Families; ++f) VCHECK(lib2_default_ceiling(f) > 0.0);
}

VTEST_MAIN
