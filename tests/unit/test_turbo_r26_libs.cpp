// Round 26 part D (patch 0061, docs/card-libs-r26.md): the driver-free part of the card's cuBLAS / cuBLASLt path (vgpu/host_gpu_r26_libs.hpp): the device
// memory a call reads and writes, the clash rule, element decoding, half rounding of the scalars, the verify comparison, the switches, the library search
// list and when the driver goes into a namespace of its own. No driver, no card.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r26_libs.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

VTEST(a_matrix_region_is_its_columns_and_dense_ones_are_one_run) {
  // 3 x 4 half matrix with ld 5: four runs of 6 bytes, 10 apart; span 3*10 + 6.
  LibRegion r = lib_matrix(0x1000, 3, 4, 5, kLibF16, true, false);
  VCHECK(r.cols == 4 && r.col_bytes == 6 && r.ld_bytes == 10);
  VCHECK(r.span() == 36 && r.bytes() == 24);
  // ld == rows: one run of the whole matrix.
  r = lib_matrix(0x1000, 3, 4, 3, kLibF32, false, true);
  VCHECK(r.cols == 1 && r.col_bytes == 48 && r.span() == 48 && r.write && !r.read);
  // one column: its bytes, whatever ld says
  r = lib_matrix(0x1000, 7, 1, 100, kLibBf16, true, false);
  VCHECK(r.cols == 1 && r.span() == 14);
}

VTEST(a_products_regions_follow_its_operations_and_batches) {
  LibGemm g;
  g.m = 4; g.n = 2; g.k = 3;
  g.atype = g.btype = kLibF16; g.ctype = kLibF32;
  g.a = 0x10000; g.b = 0x20000; g.c = 0x30000;
  g.lda = 4; g.ldb = 3; g.ldc = 4;
  std::vector<LibRegion> rs;
  lib_gemm_regions(g, rs);
  VCHECK(rs.size() == 3);
  VCHECK(rs[0].span() == 4 * 3 * 2 && rs[0].read && !rs[0].write);   // A m x k
  VCHECK(rs[1].span() == 3 * 2 * 2);                                    // B k x n
  VCHECK(rs[2].span() == 4 * 2 * 4 && rs[2].write && !rs[2].read);    // C m x n, beta 0: not read
  // Transposed A (stored k x m), beta != 0: C is read too.
  g.ta = 1; g.lda = 3; g.beta = 1;
  rs.clear();
  lib_gemm_regions(g, rs);
  VCHECK(rs[0].span() == 3 * 4 * 2 && rs[2].read && rs[2].write);
  // Strided, entries back to back: one region per operand of batch * columns.
  g.ta = 0; g.lda = 4; g.beta = 0;
  g.batch = 5; g.sa = 4 * 3; g.sb = 3 * 2; g.sc = 4 * 2;
  rs.clear();
  lib_gemm_regions(g, rs);
  VCHECK(rs.size() == 3);
  VCHECK(rs[0].span() == 5u * 4 * 3 * 2 && rs[2].span() == 5u * 4 * 2 * 4);
  // Strided with a gap: one region per entry.
  g.sc = 4 * 2 + 16;
  rs.clear();
  lib_gemm_regions(g, rs);
  VCHECK(rs.size() == 2 + 5);
  VCHECK(rs[2].addr == 0x30000 && rs[3].addr == 0x30000 + (4 * 2 + 16) * 4);
  // Broadcast A (stride 0): the same region each entry, read only (no clash).
  g.sc = 4 * 2; g.sa = 0;
  rs.clear();
  lib_gemm_regions(g, rs);
  VCHECK(rs.size() == 5 + 2);
  VCHECK(!lib_regions_clash(rs));
  // Pointer lists.
  LibGemm p = g;
  p.batch = 1;
  p.pa = {0x1000, 0x2000}; p.pb = {0x3000, 0x4000}; p.pc = {0x5000, 0x6000};
  rs.clear();
  lib_gemm_regions(p, rs);
  VCHECK(rs.size() == 6 && rs[0].addr == 0x1000 && rs[5].addr == 0x6000 && rs[5].write);
}

VTEST(a_result_over_an_operand_clashes_and_read_write_c_does_not) {
  std::vector<LibRegion> rs = {lib_matrix(0x1000, 16, 16, 16, kLibF16, true, false), lib_matrix(0x1100, 16, 16, 16, kLibF16, false, true)};
  VCHECK(lib_regions_clash(rs));   // C starts inside A
  rs = {lib_matrix(0x1000, 16, 16, 16, kLibF16, true, false), lib_matrix(0x2000, 16, 16, 16, kLibF16, true, true)};
  VCHECK(!lib_regions_clash(rs));
  // C read and written as two regions of the same matrix (cuBLASLt C == D): no clash.
  rs = {lib_matrix(0x2000, 16, 16, 32, kLibF16, true, false), lib_matrix(0x2000, 16, 16, 32, kLibF16, false, true)};
  VCHECK(!lib_regions_clash(rs));
}

VTEST(elements_decode_as_their_formats) {
  VCHECK(lib_f16(0x3c00) == 1.0 && lib_f16(0xc000) == -2.0 && lib_f16(0x7bff) == 65504.0 && lib_f16(0x0001) == std::ldexp(1.0, -24));
  VCHECK(std::isinf(lib_f16(0x7c00)) && std::isnan(lib_f16(0x7e00)));
  VCHECK(lib_bf16(0x3f80) == 1.0 && lib_bf16(0xc040) == -3.0);
  VCHECK(lib_e4m3(0x38) == 1.0 && lib_e4m3(0x7e) == 448.0 && lib_e4m3(0x01) == std::ldexp(1.0, -9) && std::isnan(lib_e4m3(0x7f)) && lib_e4m3(0xb8) == -1.0);
  VCHECK(lib_e5m2(0x3c) == 1.0 && lib_e5m2(0x7b) == 57344.0 && std::isinf(lib_e5m2(0x7c)));
  const float f = 2.5f;
  uint8_t b[4];
  std::memcpy(b, &f, 4);
  VCHECK(lib_value(kLibF32, b) == 2.5);
  VCHECK(lib_elem_bytes(kLibE4m3) == 1 && lib_elem_bytes(kLibBf16) == 2 && lib_elem_bytes(kLibF64) == 8 && lib_elem_bytes(77) == 0);
}

VTEST(half_scalars_round_to_nearest_even) {
  VCHECK(lib_to_half(1.0f) == 0x3c00 && lib_to_half(-2.0f) == 0xc000 && lib_to_half(0.0f) == 0 && lib_to_half(65504.0f) == 0x7bff);
  VCHECK(lib_to_half(1e6f) == 0x7c00 && lib_to_half(std::ldexp(1.0f, -24)) == 0x0001 && lib_to_half(std::ldexp(1.0f, -26)) == 0);
  VCHECK((lib_to_half(std::nanf("")) & 0x7c00) == 0x7c00 && (lib_to_half(std::nanf("")) & 0x3ff) != 0);
  // Every half survives the round trip, and halfway cases go to even.
  int bad = 0;
  for (uint32_t h = 0; h < 0x10000; ++h) {
    if ((h & 0x7c00) == 0x7c00 && (h & 0x3ff)) continue;   // NaN payloads
    if (lib_to_half(static_cast<float>(lib_f16(static_cast<uint16_t>(h)))) != h) ++bad;
  }
  VCHECK(bad == 0);
  VCHECK(lib_to_half(1.0f + std::ldexp(1.0f, -11)) == 0x3c00);   // halfway, to even
  VCHECK(lib_to_half(1.0f + 3 * std::ldexp(1.0f, -11)) == 0x3c02);
}

VTEST(the_verify_comparison_counts_bytes_elements_errors_and_wrong_answers) {
  std::vector<float> sim = {1.0f, 2.0f, -4.0f, 1000.0f}, card = sim;
  LibVerify v;
  lib_compare(kLibF32, reinterpret_cast<const uint8_t*>(card.data()), reinterpret_cast<const uint8_t*>(sim.data()), 16, v);
  VCHECK(v.elems == 4 && v.diff_elems == 0 && v.diff_bytes == 0 && v.worst_rel == 0 && v.wrong == 0);
  card[1] = std::nextafter(2.0f, 3.0f);   // one ulp
  LibVerify w;
  lib_compare(kLibF32, reinterpret_cast<const uint8_t*>(card.data()), reinterpret_cast<const uint8_t*>(sim.data()), 16, w);
  VCHECK(w.diff_elems == 1 && w.diff_bytes >= 1 && w.wrong == 0);
  VCHECK(std::fabs(w.worst_rel - std::ldexp(1.0, -23)) < 1e-15);   // 2^-22 absolute over 2.0
  // A value near zero is judged against the result's scale (1e-3 of its largest), not against zero.
  sim = {1000.0f, 0.0f}; card = {1000.0f, 1e-6f};
  LibVerify z;
  lib_compare(kLibF32, reinterpret_cast<const uint8_t*>(card.data()), reinterpret_cast<const uint8_t*>(sim.data()), 8, z);
  VCHECK(z.diff_elems == 1 && std::fabs(z.worst_rel - 1e-6) < 1e-9);
  // NaN where the simulator has a number: a wrong answer, not an error size.
  card = {1000.0f, std::nanf("")};
  LibVerify n;
  lib_compare(kLibF32, reinterpret_cast<const uint8_t*>(card.data()), reinterpret_cast<const uint8_t*>(sim.data()), 8, n);
  VCHECK(n.wrong == 1 && n.worst_rel == 0);
  // bf16 last bit
  const uint16_t s16[2] = {0x3f80, 0x4000}, c16[2] = {0x3f81, 0x4000};
  LibVerify b;
  lib_compare(kLibBf16, reinterpret_cast<const uint8_t*>(c16), reinterpret_cast<const uint8_t*>(s16), 4, b);
  VCHECK(b.diff_elems == 1 && std::fabs(b.worst_rel - std::ldexp(1.0, -7)) < 1e-12);
  // Totals add up.
  LibVerify t;
  t.add(w);
  t.add(n);
  VCHECK(t.diff_elems == 2 && t.wrong == 1 && t.worst_rel == w.worst_rel);
}

VTEST(the_rule_probes_the_card_first_and_skips_host_probes_the_host_cannot_win) {
  RateBook b;
  const double work = 5e8;
  LibWhy w;
  // Two card probes first, whatever the bytes.
  VCHECK(lib_choose(b, RatePath::Wide, 32, work, 0, 32 << 20, 2e11, &w) == RatePick::Card && w == LibWhy::CardProbe);
  b.note_card(RatePath::Wide, 32, work, 0.150);   // (a first call: the library's start)
  VCHECK(lib_choose(b, RatePath::Wide, 32, work, 0, 0, 2e11, &w) == RatePick::Card && w == LibWhy::CardProbe);
  b.note_card(RatePath::Wide, 32, work, 0.0001);
  // 0.1 ms (the smaller of two samples) against 2.5 ms for the fastest host: no host probe.
  VCHECK(lib_choose(b, RatePath::Wide, 32, work, 0, 0, 2e11, &w) == RatePick::Card && w == LibWhy::HostCannotWin);
  // A card no better than a host could be: the RateBook's comparison, which probes the host first.
  RateBook s;
  s.note_card(RatePath::Gemv, 1, 1e6, 1e-3);
  s.note_card(RatePath::Gemv, 1, 1e6, 1e-3);
  VCHECK(lib_choose(s, RatePath::Gemv, 1, 1e6, 0, 0, 2e11, &w) == RatePick::Host && w == LibWhy::Book);
  s.note_host(RatePath::Gemv, 1, 1e6, 1e-5);
  s.note_host(RatePath::Gemv, 1, 1e6, 1e-5);
  VCHECK(lib_choose(s, RatePath::Gemv, 1, 1e6, 0, 0, 2e11, &w) == RatePick::Host && w == LibWhy::Book);
  // A copy that takes longer than the fastest host could do the call: no card probe, the RateBook (its host probes first).
  RateBook m;
  VCHECK(lib_choose(m, RatePath::Gemv, 1, 1.6e7, 0, 32 << 20, 2e11, &w) == RatePick::Host && w == LibWhy::Book);
  // The same for an 8-bit float call with its lower ceiling: the card is probed.
  VCHECK(lib_choose(m, RatePath::Gemv, 1, 5e8, 0, 16 << 20, 2e9, &w) == RatePick::Card && w == LibWhy::CardProbe);
  // host_ceiling 0: never skipped.
  VCHECK(lib_choose(b, RatePath::Wide, 32, work, 0, 0, 0, &w) == RatePick::Host && w == LibWhy::Book);
}

VTEST(a_new_shape_patch_0029_or_the_host_can_do_cheaply_is_warmed_and_others_are_not) {
  LibCall c;
  c.kind = LibCall::kGemm;
  LibGemm g;
  g.ta = true;
  g.m = 4096, g.n = 256, g.k = 4096, g.lda = 4096, g.ldb = 4096, g.ldc = 4096;
  g.atype = g.btype = g.ctype = kLibBf16;
  g.compute = 68;
  c.gemms.push_back(g);
  c.work = 4096.0 * 256 * 4096;
  VCHECK(lib_gemm_scratch(g) == (4096ull * 4096 + 4096 * 256 + 4096 * 256) * 2);
  VCHECK(lib_warm_fits(c, 256ull << 20, 1e9));      // (patch 0029's)
  VCHECK(lib_old_card(c));
  VCHECK(!lib_warm_fits(c, 16ull << 20, 1e9));      // (over the cap)
  LibCall d = c;
  d.gemms[0].ctype = kLibF32;   // (0029 writes C in A's type only; 4.3e9 multiply-adds is too much for the host)
  VCHECK(!lib_warm_fits(d, 256ull << 20, 1e9));
  d.gemms[0].n = 32, d.work = 4096.0 * 32 * 4096;   // (small enough for the host)
  VCHECK(lib_warm_fits(d, 256ull << 20, 1e9));
  d = c;
  d.gemms[0].compute = 64;   // (CUBLAS_COMPUTE_16F, Ollama's: not 0029's)
  VCHECK(!lib_warm_fits(d, 256ull << 20, 1e9));
  VCHECK(!lib_old_card(d));
  d.gemms[0].n = 4, d.work = 4096.0 * 4 * 4096;
  VCHECK(lib_warm_fits(d, 256ull << 20, 1e9));
  d = c;
  d.gemms[0].atype = d.gemms[0].btype = kLibE4m3;   // (8-bit floats: the host is slow)
  d.work = 1e6;
  VCHECK(!lib_warm_fits(d, 256ull << 20, 1e9));
  d.work = 4096.0 * 32 * 4096;   // (8-bit floats: wait for the driver rather than take the host)
  LibRegion r8;
  r8.type = kLibE4m3;
  d.regions.push_back(r8);
  VCHECK(lib_waits_for_start(d, 2e11, 2e9));
  VCHECK(!lib_waits_for_start(c, 2e11, 2e9));   // (bf16 4096 x 256 x 4096: the host now)
  d = c;
  d.kind = LibCall::kLt;
  VCHECK(!lib_warm_fits(d, 256ull << 20, 1e9));
  d = c;
  d.gemms[0].batch = 4, d.gemms[0].sa = 4096 * 4096, d.gemms[0].sb = 4096 * 256, d.gemms[0].sc = 4096 * 256;
  VCHECK(lib_gemm_scratch(d.gemms[0]) == 4 * lib_gemm_scratch(g));
}

std::map<std::string, std::string> g_env;
const char* fake_env(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}

VTEST(the_switches_default_on_and_each_turns_off) {
  g_env.clear();
  LibSwitches s = lib_switches(fake_env);
  VCHECK(s.on && s.gemm && s.lt && !s.verify && !s.force && s.min_work == 65536.0 && s.host_ceiling == 2e11 && s.host_ceiling_fp8 == 2e9 && s.warm && s.warm_host_work == 1e9);
  g_env = {{"VGPU_HOST_GPU_LIBS", "0"}, {"VGPU_HOST_GPU_LIBS_LT", "0"}, {"VGPU_HOST_GPU_LIBS_VERIFY", "1"}, {"VGPU_HOST_GPU_LIBS_MIN_WORK", "1000"}};
  s = lib_switches(fake_env);
  VCHECK(!s.on && s.gemm && !s.lt && s.verify && s.min_work == 1000.0);
  VCHECK(lib_driver_in_namespace("turbo", nullptr) && lib_driver_in_namespace("turbo", "1"));
  VCHECK(!lib_driver_in_namespace("turbo", "0") && !lib_driver_in_namespace("exact", nullptr) && !lib_driver_in_namespace(nullptr, nullptr));
}

VTEST(the_library_search_list_is_the_variable_then_cuda_home_then_the_usual_places) {
  const std::vector<std::string> d = lib_dirs("/opt/a::/opt/b:/usr/local/cuda/lib64", "/opt/cuda");
  VCHECK(d.size() == 6);
  VCHECK(d[0] == "/opt/a" && d[1] == "/opt/b" && d[2] == "/usr/local/cuda/lib64" && d[3] == "/opt/cuda/lib64" && d[4] == "/usr/local/cuda/lib" &&
         d[5] == "/usr/lib/x86_64-linux-gnu");
  VCHECK(lib_dirs(nullptr, nullptr).size() == 3);
}

VTEST_MAIN
