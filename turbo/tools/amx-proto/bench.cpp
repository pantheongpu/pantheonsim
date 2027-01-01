// AMX / FP16 prototype microbenchmark: the engine's tensor shapes (one warp's m16n8 fragments per call), current kernels against AMX forms.
//   bench                 correctness, then the table (ns per warp instruction; median and min of REPS repetitions)
//   bench only <name> <seconds>    one kernel in a loop (for perf stat: cycles / ref-cycles = the clock it runs at)
//   bench yield           cost of a context switch with clean, released and dirty tile state
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include <x86intrin.h>
#include "proto.hpp"

static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
static uint32_t g_seed = 1;
static uint32_t rnd() { g_seed = g_seed * 1664525u + 1013904223u; return g_seed; }
static uint16_t f32_to_bf16(float f) { uint32_t u; memcpy(&u, &f, 4); return static_cast<uint16_t>((u + 0x7fff + ((u >> 16) & 1)) >> 16); }
static float bf16_to_f32(uint16_t h) { uint32_t u = static_cast<uint32_t>(h) << 16; float f; memcpy(&f, &u, 4); return f; }
static float unit() { return static_cast<float>(static_cast<int32_t>(rnd())) * (1.0f / 2147483648.0f); }

struct Frag { alignas(64) uint32_t a[4 * 32], b[2 * 32], c[4 * 32], out[4 * 32]; };
static void fill_bf16(Frag& f) {
  for (auto& w : f.a) w = f32_to_bf16(unit()) | (static_cast<uint32_t>(f32_to_bf16(unit())) << 16);
  for (auto& w : f.b) w = f32_to_bf16(unit()) | (static_cast<uint32_t>(f32_to_bf16(unit())) << 16);
  for (auto& w : f.c) { float v = unit(); memcpy(&w, &v, 4); }
}
static void fill_f16(Frag& f) {
  for (auto& w : f.a) w = _cvtss_sh(unit(), 0) | (static_cast<uint32_t>(_cvtss_sh(unit(), 0)) << 16);
  for (auto& w : f.b) w = _cvtss_sh(unit(), 0) | (static_cast<uint32_t>(_cvtss_sh(unit(), 0)) << 16);
  for (auto& w : f.c) w = _cvtss_sh(unit(), 0) | (static_cast<uint32_t>(_cvtss_sh(unit(), 0)) << 16);
}
static void fill_i8(Frag& f) {
  for (auto& w : f.a) w = rnd();
  for (auto& w : f.b) w = rnd();
  for (auto& w : f.c) w = rnd() >> 8;
}
// f64 reference of the bf16 m16n8kK sum, and the size of the terms, from the fragment layout
static void ref_bf16(const Frag& f, unsigned K, double* sum, double* mag) {
  for (unsigned i = 0; i < 16; ++i)
    for (unsigned j = 0; j < 8; ++j) {
      const unsigned g = i & 7, h = i >> 3, t = j >> 1, e = j & 1;
      float cv; memcpy(&cv, &f.c[(2 * h + e) * 32 + 4 * g + t], 4);
      double s = cv, m = std::fabs(cv);
      for (unsigned k = 0; k < K; ++k) {
        const unsigned ch = k / 8, tp = (k % 8) / 2, u = k & 1;
        const float av = bf16_to_f32(static_cast<uint16_t>(f.a[(2 * ch + h) * 32 + 4 * g + tp] >> (16 * u)));
        const float bv = bf16_to_f32(static_cast<uint16_t>(f.b[ch * 32 + 4 * j + tp] >> (16 * u)));
        s += static_cast<double>(av) * bv; m += std::fabs(static_cast<double>(av) * bv);
      }
      sum[i * 8 + j] = s; mag[i * 8 + j] = m;
    }
}
static double worst_ulp_bf16(const Frag& f, unsigned K, const uint32_t* out) {
  double sum[128], mag[128], worst = 0;
  ref_bf16(f, K, sum, mag);
  for (unsigned i = 0; i < 16; ++i)
    for (unsigned j = 0; j < 8; ++j) {
      float v; memcpy(&v, &out[(2 * (i >> 3) + (j & 1)) * 32 + 4 * (i & 7) + (j >> 1)], 4);
      worst = std::max(worst, std::fabs(v - sum[i * 8 + j]) / (mag[i * 8 + j] * 0x1p-23));
    }
  return worst;
}

static volatile uint64_t g_sink;
__attribute__((noinline)) static uint64_t scalar_work(uint64_t x, unsigned n) {   // a dependent integer chain: what interpreter code looks like to the clock
  for (unsigned i = 0; i < n; ++i) x = x * 6364136223846793005ull + 1442695040888963407ull + (x >> 29);
  return x;
}

struct Row { std::string shape, name; std::function<void()> call; double per = 1; };
static constexpr int kReps = 9;
static void time_row(const Row& r, unsigned n, double& med, double& mn) {
  std::vector<double> v;
  for (unsigned i = 0; i < n / 10; ++i) r.call();
  for (int rep = 0; rep < kReps; ++rep) {
    const double t0 = now();
    for (unsigned i = 0; i < n; ++i) r.call();
    v.push_back((now() - t0) / n / r.per);
  }
  std::sort(v.begin(), v.end());
  med = v[v.size() / 2]; mn = v[0];
}

static void* yield_thread(void* p) { volatile int* stop = static_cast<volatile int*>(p); while (!*stop) sched_yield(); return nullptr; }

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  if (syscall(SYS_arch_prctl, 0x1023, 18) != 0) { std::puts("skipped: no AMX (permission refused)"); return 0; }
  Frag fb, fh, fi, fb2;
  fill_bf16(fb); fill_bf16(fb2); fill_f16(fh); fill_i8(fi);
  static Frag chain;   // c == out, for the dependent form

  // ---- correctness ---------------------------------------------------------------------------------------------------------------------
  if (argc == 1) {
    double w_base = 0, w_split = 0, w_pack = 0, w_pair = 0; unsigned diff_bits = 0, int_bad = 0, sp_diff = 0;
    for (int it = 0; it < 2000; ++it) {
      fill_bf16(fb); fill_bf16(fb2); fill_i8(fi);
      for (unsigned K : {16u, 8u}) {
        Frag o1, o2, o3;
        base_hmma_bf16(1, K, false, fb.a, fb.b, fb.c, o1.out);
        amx_cfg_split(); (K == 16 ? amx_split_bf16_k16 : amx_split_bf16_k8)(fb.a, fb.b, fb.c, o2.out);
        K == 16 ? amx_cfg_pack16() : amx_cfg_pack8(); (K == 16 ? amx_pack_bf16_k16 : amx_pack_bf16_k8)(fb.a, fb.b, fb.c, o3.out);
        w_base = std::max(w_base, worst_ulp_bf16(fb, K, o1.out)); w_split = std::max(w_split, worst_ulp_bf16(fb, K, o2.out));
        w_pack = std::max(w_pack, worst_ulp_bf16(fb, K, o3.out));
        for (int i = 0; i < 128; ++i) diff_bits += o1.out[i] != o2.out[i];
        for (int i = 0; i < 128; ++i) sp_diff += o2.out[i] != o3.out[i];
      }
      { Frag o1, o2; const uint32_t* a[2] = {fb.a, fb2.a}; const uint32_t* b[2] = {fb.b, fb2.b}; const uint32_t* c[2] = {fb.c, fb2.c}; uint32_t* o[2] = {o1.out, o2.out};
        amx_cfg_pair(); amx_pair_bf16_k16(a, b, c, o);
        w_pair = std::max({w_pair, worst_ulp_bf16(fb, 16, o1.out), worst_ulp_bf16(fb2, 16, o2.out)}); }
      for (unsigned K : {32u, 16u}) {
        Frag o1, o2, o3;
        base_imma_ss(K, fi.a, fi.b, fi.c, o1.out);
        amx_cfg_split(); (K == 32 ? amx_split_ss_k32 : amx_split_ss_k16)(fi.a, fi.b, fi.c, o2.out);
        int_bad += memcmp(o1.out, o2.out, sizeof o1.out) != 0;
        if (K == 32) {
          amx_cfg_pack16(); amx_pack_ss_k32(fi.a, fi.b, fi.c, o3.out); int_bad += memcmp(o1.out, o3.out, sizeof o1.out) != 0;
          base_imma_us(K, fi.a, fi.b, fi.c, o1.out); amx_cfg_split(); amx_split_us_k32(fi.a, fi.b, fi.c, o2.out); int_bad += memcmp(o1.out, o2.out, sizeof o1.out) != 0;
        }
      }
      // packed f16: AVX512-FP16 against the turbo kernel (which may be 1 f16 ulp off the one-rounding result)
    }
    amx_release();
    unsigned h_diff = 0, h_n = 0;
    for (int it = 0; it < 2000; ++it) {
      fill_f16(fh); Frag o1, o2;
      base_hfma2(o1.out, fh.a, fh.b, fh.c, ~0ull, 32, 2); fp16_hfma2(o2.out, fh.a, fh.b, fh.c, ~0ull, 32, 2);
      for (int i = 0; i < 32; ++i) { h_diff += (o1.out[i] & 0xffff) != (o2.out[i] & 0xffff); h_diff += (o1.out[i] >> 16) != (o2.out[i] >> 16); h_n += 2; }
    }
    std::printf("correctness, 2000 random warps: bf16 worst error in units of 2^-23 of the size of the terms: avx512-bf16 %.2f, amx split %.2f, amx packed %.2f, amx pair %.2f;"
                " elements where amx differs from avx512-bf16 in a bit: %u of %u; int8 mismatches against the engine kernel: %u;"
                " packed f16: FP16 differs from the turbo kernel in %u of %u halves; split vs packed differing elements %u\n", w_base, w_split, w_pack, w_pair, diff_bits, 2000u * 2 * 128, int_bad, h_diff, h_n, sp_diff);
    if (int_bad) return 1;
  }

  // ---- rows ----------------------------------------------------------------------------------------------------------------------------
  std::vector<Row> rows;
  auto H = [&](const char* shape, const char* name, std::function<void()> f, double per = 1) { rows.push_back({shape, name, std::move(f), per}); };
  const uint32_t* pa[2] = {fb.a, fb2.a}; const uint32_t* pb[2] = {fb.b, fb2.b}; const uint32_t* pc[2] = {fb.c, fb2.c};
  static Frag o1, o2; uint32_t* po[2] = {o1.out, o2.out};
  static Frag ch2; const uint32_t* pcc[2] = {chain.out, ch2.out}; uint32_t* pco[2] = {chain.out, ch2.out};
  alignas(64) static uint8_t TA[1024], TB[1024], TC[1024];
#define IND(fn) [&] { fn(fb.a, fb.b, fb.c, o1.out); }
#define CHN(fn) [&] { fn(fb.a, fb.b, chain.out, chain.out); }
  H("bf16 m16n8k16", "avx512 fma (level avx512)", [&] { base_hmma_512(1, 16, false, fb.a, fb.b, fb.c, o1.out); });
  H("bf16 m16n8k16", "avx512-bf16 vdpbf16ps (current)", [&] { base_hmma_bf16(1, 16, false, fb.a, fb.b, fb.c, o1.out); });
  H("bf16 m16n8k16", "avx512-bf16, chained (D is the next C)", [&] { base_hmma_bf16(1, 16, false, fb.a, fb.b, chain.out, chain.out); });
  H("bf16 m16n8k16", "amx split, tiles configured", IND(amx_split_bf16_k16));
  H("bf16 m16n8k16", "amx split, no NaN pass", IND(amx_split_bf16_k16_nocanon));
  H("bf16 m16n8k16", "amx split, chained", CHN(amx_split_bf16_k16));
  H("bf16 m16n8k16", "amx split + ldtilecfg + tilerelease", IND(amx_split_bf16_k16_setup));
  H("bf16 m16n8k16", "amx split + setup, chained", CHN(amx_split_bf16_k16_setup));
  H("bf16 m16n8k16", "amx packed, tiles configured", IND(amx_pack_bf16_k16));
  H("bf16 m16n8k16", "amx packed, chained", CHN(amx_pack_bf16_k16));
  H("bf16 m16n8k16", "amx packed + ldtilecfg + tilerelease", IND(amx_pack_bf16_k16_setup));
  H("bf16 m16n8k16", "amx packed + setup, chained", CHN(amx_pack_bf16_k16_setup));
  H("bf16 m16n8k16 x2 warps", "amx pair (full tile), per warp", [&] { amx_pair_bf16_k16(pa, pb, pc, po); }, 2);
  H("bf16 m16n8k16 x2 warps", "amx pair, chained, per warp", [&] { amx_pair_bf16_k16(pa, pb, pcc, pco); }, 2);
  H("bf16 m16n8k16 x2 warps", "amx pair + setup, per warp", [&] { amx_pair_bf16_k16_setup(pa, pb, pc, po); }, 2);
  H("bf16 m16n8k16 x2 warps", "amx pair + setup, chained, per warp", [&] { amx_pair_bf16_k16_setup(pa, pb, pcc, pco); }, 2);
  H("full tile 16x16x32", "amx bare pair tile: tileloadd x3, tdpbf16ps, tilestored only, per warp", [&] { amx_bare_full(TA, TB, TC); }, 2);
  H("bf16 m16n8k8", "avx512-bf16 vdpbf16ps (current)", [&] { base_hmma_bf16(1, 8, false, fb.a, fb.b, fb.c, o1.out); });
  H("bf16 m16n8k8", "avx512-bf16, chained", [&] { base_hmma_bf16(1, 8, false, fb.a, fb.b, chain.out, chain.out); });
  H("bf16 m16n8k8", "amx split, tiles configured", IND(amx_split_bf16_k8));
  H("bf16 m16n8k8", "amx split + setup", IND(amx_split_bf16_k8_setup));
  H("bf16 m16n8k8", "amx split + setup, chained", CHN(amx_split_bf16_k8_setup));
  H("bf16 m16n8k8", "amx packed, tiles configured", IND(amx_pack_bf16_k8));
  H("bf16 m16n8k8", "amx packed + setup", IND(amx_pack_bf16_k8_setup));
  H("bf16 m16n8k8", "amx packed + setup, chained", CHN(amx_pack_bf16_k8_setup));
  H("f16 m16n8k16", "avx512 vcvtph2ps + fma (current; no AMX form on this CPU)", [&] { base_hmma_512(0, 16, false, fh.a, fh.b, fb.c, o1.out); });
  H("tf32 m16n8k8", "avx512 fma (current; no AMX form exists)", [&] { base_hmma_512(2, 8, false, fb.a, fb.b, fb.c, o1.out); });
#define INDI(fn) [&] { fn(fi.a, fi.b, fi.c, o1.out); }
#define CHNI(fn) [&] { fn(fi.a, fi.b, chain.out, chain.out); }
  H("s8 x s8 m16n8k32", "avx512-vnni vpdpbusd (engine, both modes)", [&] { base_imma_ss(32, fi.a, fi.b, fi.c, o1.out); });
  H("s8 x s8 m16n8k32", "avx512-vnni, chained", [&] { base_imma_ss(32, fi.a, fi.b, chain.out, chain.out); });
  H("s8 x s8 m16n8k32", "amx split tdpbssd, tiles configured", INDI(amx_split_ss_k32));
  H("s8 x s8 m16n8k32", "amx split + setup", INDI(amx_split_ss_k32_setup));
  H("s8 x s8 m16n8k32", "amx split + setup, chained", CHNI(amx_split_ss_k32_setup));
  H("s8 x s8 m16n8k32", "amx packed tdpbssd, tiles configured", INDI(amx_pack_ss_k32));
  H("s8 x s8 m16n8k32", "amx packed + setup", INDI(amx_pack_ss_k32_setup));
  H("s8 x s8 m16n8k32", "amx packed + setup, chained", CHNI(amx_pack_ss_k32_setup));
  H("s8 x s8 m16n8k32 x2 warps", "amx pair tdpbssd, per warp", [&] { amx_pair_ss_k32(pa, pb, pc, po); }, 2);
  H("s8 x s8 m16n8k16", "avx512-vnni vpdpbusd (engine)", [&] { base_imma_ss(16, fi.a, fi.b, fi.c, o1.out); });
  H("s8 x s8 m16n8k16", "amx split tdpbssd, tiles configured", INDI(amx_split_ss_k16));
  H("s8 x s8 m16n8k16", "amx split + setup", INDI(amx_split_ss_k16_setup));
  H("u8 x s8 m16n8k32", "avx512-vnni vpdpbusd (engine)", [&] { base_imma_us(32, fi.a, fi.b, fi.c, o1.out); });
  H("u8 x s8 m16n8k32", "amx split tdpbusd, tiles configured", INDI(amx_split_us_k32));
  H("u8 x s8 m16n8k32", "amx split + setup", INDI(amx_split_us_k32_setup));
  H("packed f16 HFMA2, 32 lanes x 2", "avx512 vcvtph2ps, fma, vcvtps2ph (current)", [&] { base_hfma2(o1.out, fh.a, fh.b, fh.c, ~0ull, 32, 2); });
  H("packed f16 HFMA2, 32 lanes x 2", "avx512-fp16 vfmadd231ph", [&] { fp16_hfma2(o1.out, fh.a, fh.b, fh.c, ~0ull, 32, 2); });
  H("packed f16 HFMA2, chained", "avx512 (current)", [&] { base_hfma2(chain.out, fh.a, fh.b, chain.out, ~0ull, 32, 2); });
  H("packed f16 HFMA2, chained", "avx512-fp16 vfmadd231ph", [&] { fp16_hfma2(chain.out, fh.a, fh.b, chain.out, ~0ull, 32, 2); });
  // which tile configuration a "tiles configured" row needs
  auto cfg_for = [](const Row& r) {
    if (r.name.find("setup") != std::string::npos || r.name.find("amx") == std::string::npos) { amx_release(); return; }
    if (r.name.find("split") != std::string::npos) amx_cfg_split();
    else if (r.name.find("pair") != std::string::npos) amx_cfg_pair();
    else if (r.name.find("packed") != std::string::npos) r.shape.find("k8") != std::string::npos ? amx_cfg_pack8() : amx_cfg_pack16();
  };
  auto reset_chain = [&] { memcpy(chain.out, fb.c, sizeof chain.out); memcpy(ch2.out, fb2.c, sizeof ch2.out); };

  if (argc >= 3 && !strcmp(argv[1], "only")) {
    const double secs = argc > 3 ? atof(argv[3]) : 2;
    if (!strcmp(argv[2], "scalar")) {
      const double t0 = now(); uint64_t x = 1, n = 0;
      while (now() - t0 < secs * 1e9) { x = scalar_work(x, 100000); ++n; }
      g_sink = x; std::printf("scalar: %.3f ns per step\n", (now() - t0) / (n * 100000.0)); return 0;
    }
    for (const Row& r : rows)
      if (r.shape + "|" + r.name == argv[2]) {
        cfg_for(r); reset_chain();
        const double t0 = now(); uint64_t n = 0;
        while (now() - t0 < secs * 1e9) { for (int i = 0; i < 1000; ++i) r.call(); n += 1000; }
        std::printf("%s | %s: %.1f ns\n", r.shape.c_str(), r.name.c_str(), (now() - t0) / n / r.per);
        amx_release(); return 0;
      }
    std::puts("no such row"); return 2;
  }
  if (argc >= 2 && !strcmp(argv[1], "yield")) {
    // Two threads on one CPU hand it to each other with sched_yield: each switch saves and restores this thread's extended state.
    volatile int stop = 0; pthread_t t; pthread_create(&t, nullptr, yield_thread, const_cast<int*>(&stop));
    auto run = [&](const char* what) {
      std::vector<double> v;
      for (int rep = 0; rep < 9; ++rep) { const double t0 = now(); for (int i = 0; i < 200000; ++i) sched_yield(); v.push_back((now() - t0) / 200000); }
      std::sort(v.begin(), v.end()); std::printf("| %s | %.0f | %.0f |\n", what, v[4], v[0]);
    };
    std::puts("| tile state of the yielding thread | ns per sched_yield round, median | min |\n| --- | ---: | ---: |");
    amx_release(); run("released (init state)");
    amx_cfg_pair(); amx_bare_full(TA, TB, TC); run("configured and written (16 x 64 bytes x 3 tiles used), not released");
    amx_release(); run("released again");
    stop = 1; pthread_join(t, nullptr); return 0;
  }

  std::puts("| shape | kernel | ns per warp instruction, median | min |\n| --- | --- | ---: | ---: |");
  for (const Row& r : rows) {
    cfg_for(r); reset_chain();
    double med, mn; time_row(r, 200000, med, mn);
    std::printf("| %s | %s | %.1f | %.1f |\n", r.shape.c_str(), r.name.c_str(), med, mn);
  }
  amx_release();

  // ---- the kernel between stretches of scalar code (what the interpreter does between two tensor instructions) -------------------------
  std::puts("\n| scalar steps between calls | kernel | ns per round, median | scalar alone | kernel alone | round - scalar - kernel |\n| ---: | --- | ---: | ---: | ---: | ---: |");
  for (unsigned steps : {30u, 100u, 200u, 300u, 500u, 1000u, 10000u}) {
    uint64_t x = 1;
    Row sc{"", "scalar", [&] { x = scalar_work(x, steps); }};
    double s_med, s_min; time_row(sc, steps >= 10000 ? 20000 : 200000, s_med, s_min);
    for (const char* nm : {"bf16 m16n8k16|avx512-bf16 vdpbf16ps (current)", "bf16 m16n8k16|amx split + ldtilecfg + tilerelease", "bf16 m16n8k16|amx packed + ldtilecfg + tilerelease",
                           "bf16 m16n8k16|amx split, tiles configured"})
      for (const Row& r : rows)
        if (r.shape + "|" + r.name == nm) {
          cfg_for(r);
          double k_med, k_min, m_med, m_min; time_row(r, 200000, k_med, k_min);
          Row mix{"", "", [&] { x = scalar_work(x, steps); r.call(); }};
          time_row(mix, steps >= 10000 ? 20000 : 200000, m_med, m_min);
          std::printf("| %u | %s | %.1f | %.1f | %.1f | %+.1f |\n", steps, r.name.c_str(), m_med, s_med, k_med, m_med - s_med - k_med);
          amx_release();
        }
    g_sink = x;
  }
  return 0;
}
