// Host-GPU turbo mode, round 26 part D (patch 0061, docs/card-libs-r26.md): the card's own NVIDIA libraries for the library shims' products.
//
// Until round 25 a product the cuBLAS shim gave the card ran in our own small kernel (tools/card-gemm, patch 0029) and the cuBLASLt shim only had its f32
// sums done there (tools/card-ops, patch 0034); everything else (f32 products, batched and grouped calls as one call, cuBLASLt epilogues, FP8 with scales)
// stayed on the host. With a card, turbo now calls the real cuBLAS / cuBLASLt of the machine on the simulator's own device addresses (the card's window of
// patch 0029), with the program's settings: operations, types, compute type, the handle's math mode, the matmul descriptor's attributes as the program set
// them (epilogue, bias, scale pointers, fast accumulation) and its layouts. The libraries live in the real driver's private link namespace (dlmopen), so the
// program's shims (libcuda.so.1, libcublas.so.13, libcublasLt.so.13 of the simulator) and the real ones never meet.
//
// What is here is the part with no driver in it, unit tested on any machine (tests/unit/test_turbo_r26_libs.cpp): the call a shim fills (LibCall), the
// device memory each call reads and writes (LibRegion), element decoding and the verify comparison, the library search list and the switches.
// src/runtime/host_gpu_r26_libs_members.inc (a part of host_gpu.cpp) runs the calls; nvidia/src/cublas_r26_libs.inc and cublaslt_r26_libs.inc fill them.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "vgpu/host_gpu_rates.hpp"
#include "vgpu/host_gpu_r30_libsame.hpp"   // (round 30 part I, patch 0108: VGPU_HOST_GPU_LIBS_SAME)
#include "vgpu/host_gpu_r38_warmbits.hpp"  // (round 38 part Y, patch 0234: VGPU_HOST_GPU_WARMBITS)
#include "vgpu/host_gpu_r31_sametf32.hpp"   // (round 31 part C, patch 0114: VGPU_HOST_GPU_LIBS_SAME_TF32)
#include "vgpu/host_gpu_r36_libsettings.hpp"   // (round 36, patch 0189)
#include "vgpu/host_gpu_r33_tf32warm.hpp"   // (round 33 part C, patch 0123: VGPU_HOST_GPU_LIBS_TF32_WARM)

namespace vgpu::hostgpu {

// cudaDataType values (library_types.h), so that this header needs no CUDA header.
enum LibType : int32_t {
  kLibF32 = 0, kLibF64 = 1, kLibF16 = 2, kLibI8 = 3, kLibI32 = 10, kLibBf16 = 14, kLibE4m3 = 28, kLibE5m2 = 29,
};
inline size_t lib_elem_bytes(int32_t t) {
  switch (t) {
    case kLibF32: case kLibI32: return 4;
    case kLibF64: return 8;
    case kLibF16: case kLibBf16: return 2;
    case kLibI8: case kLibE4m3: case kLibE5m2: return 1;
    default: return 0;
  }
}

// Device memory a call touches: `cols` runs of `col_bytes` bytes, `ld_bytes` apart (a column-major matrix with its leading dimension; a plain span is one
// run). Read regions are brought to the card before the call; write regions come back to the simulator after it, the runs only (never the gaps between
// them, which the library does not write and the card's copy may not hold).
struct LibRegion {
  uint64_t addr = 0, col_bytes = 0, cols = 1, ld_bytes = 0;
  int32_t type = -1;   // element type (verify), -1 unknown: compared as bytes
  bool read = true, write = false;
  uint64_t span() const { return cols ? (cols - 1) * ld_bytes + col_bytes : 0; }
  uint64_t bytes() const { return cols * col_bytes; }
};
inline LibRegion lib_matrix(uint64_t addr, uint64_t rows, uint64_t cols, uint64_t ld, int32_t type, bool read, bool write) {
  LibRegion r;
  const uint64_t eb = lib_elem_bytes(type);
  r.addr = addr;
  r.col_bytes = rows * eb;
  r.cols = cols;
  r.ld_bytes = (cols > 1 ? ld : rows) * eb;
  r.type = type;
  r.read = read;
  r.write = write;
  if (r.ld_bytes == r.col_bytes && cols > 1) {   // (dense: one run)
    r.col_bytes *= cols;
    r.ld_bytes = r.col_bytes;
    r.cols = 1;
  }
  return r;
}
inline bool lib_overlap(const LibRegion& a, const LibRegion& b) {
  return a.addr < b.addr + b.span() && b.addr < a.addr + a.span();
}

// One cuBLAS product call: cublasGemmEx (batch 1, no lists), cublasGemmStridedBatchedEx (batch > 1, strides) or cublasGemmBatchedEx (the pointer lists,
// copied to the host by the shim). Types are cudaDataType, compute a cublasComputeType_t, all as the program passed them. alpha and beta are the values
// (the shim has read them in the handle's pointer mode).
struct LibGemm {
  int32_t ta = 0, tb = 0;   // cublasOperation_t
  int64_t m = 0, n = 0, k = 0;
  int32_t atype = -1, btype = -1, ctype = -1, compute = 0, algo = -1;
  double alpha = 1, beta = 0;
  uint64_t a = 0, b = 0, c = 0;
  int64_t lda = 0, ldb = 0, ldc = 0;
  int64_t sa = 0, sb = 0, sc = 0;   // element strides between batch entries
  int32_t batch = 1;
  std::vector<uint64_t> pa, pb, pc;   // pointer-batched: one address per entry
  bool pointers() const { return !pa.empty(); }
};

// One cuBLASLt matmul: the descriptor as the program set it (every attribute, in order), the four layouts, the scalars and the operands.
struct LibLtLayout {
  int32_t type = 0;
  uint64_t rows = 0, cols = 0;
  int64_t ld = 0;
  int32_t batch = 1;
  int64_t stride = 0;
  int32_t order = 0;   // CUBLASLT_ORDER_COL
};
struct LibLt {
  int32_t compute = 0, scale = 0;
  std::vector<std::pair<int32_t, std::vector<uint8_t>>> attrs;
  LibLtLayout la, lb, lc, ld;
  bool device_scalars = false;   // the descriptor's pointer mode is not host: alpha/beta are device addresses
  uint8_t alpha[16] = {}, beta[16] = {};
  uint64_t alpha_dev = 0, beta_dev = 0;
  uint64_t a = 0, b = 0, c = 0, d = 0;
  r36ls::Choice choice;   // (round 36, patch 0189)
};

struct LibCall {
  enum Kind : int32_t { kGemm = 1, kLt = 2, kTrsm = 3 };   // (kTrsm: round 29 part B, patch 0092, host_gpu_r29_prefill4.hpp)
  int32_t kind = 0;
  int32_t math_mode = 0;   // the cuBLAS handle's (kGemm)
  int64_t ws = -1;         // the size the program gave the handle's cublasSetWorkspace, -1: never (round 36, patch 0189)
  std::vector<LibGemm> gemms;   // kGemm: one hand-over for all (a grouped call is one entry per group)
  LibLt lt;
  std::vector<LibRegion> regions;
  double work = 0;   // multiply-adds
  int32_t path = 0;  // LibPath, for the measured card/host rule
  int64_t rows = 1;  // the rule's row bucket (columns of the product)
  const void* r29 = nullptr;   // kTrsm: the r29p4::R29Trsm (the shim's, for the call's length)
};
// The measured rule's paths (vgpu/host_gpu_rates.hpp's cells, a RateBook of their own): one per kind of call.
enum LibPath : int32_t { kLibGemv = 0, kLibWide = 1, kLibLt = 2, kLibBatched = 3, kLibF32Gemm = 4 };

// The regions of a product call: A and B read, C written (and read when beta is not zero).
inline void lib_gemm_regions(const LibGemm& g, std::vector<LibRegion>& out) {
  const uint64_t ar = g.ta ? g.k : g.m, ac = g.ta ? g.m : g.k, br = g.tb ? g.n : g.k, bc = g.tb ? g.k : g.n;
  const bool read_c = g.beta != 0;
  const auto add = [&](uint64_t addr, uint64_t r, uint64_t c, int64_t ld, int32_t t, bool rd, bool wr) {
    if (r && c) out.push_back(lib_matrix(addr, r, c, static_cast<uint64_t>(ld), t, rd, wr));
  };
  if (g.pointers()) {
    for (size_t i = 0; i < g.pa.size(); ++i) {
      add(g.pa[i], ar, ac, g.lda, g.atype, true, false);
      add(g.pb[i], br, bc, g.ldb, g.btype, true, false);
      add(g.pc[i], g.m, g.n, g.ldc, g.ctype, read_c, true);
    }
    return;
  }
  // Strided: entries that follow each other with no gap make one matrix of batch * columns.
  const auto strided = [&](uint64_t addr, uint64_t r, uint64_t c, int64_t ld, int64_t s, int32_t t, bool rd, bool wr) {
    if (g.batch <= 1) return add(addr, r, c, ld, t, rd, wr);
    if (s == ld * static_cast<int64_t>(c)) return add(addr, r, c * g.batch, ld, t, rd, wr);
    const uint64_t eb = lib_elem_bytes(t);
    for (int32_t i = 0; i < g.batch; ++i) add(addr + static_cast<uint64_t>(i) * static_cast<uint64_t>(s) * eb, r, c, ld, t, rd, wr);
  };
  strided(g.a, ar, ac, g.lda, g.sa, g.atype, true, false);
  strided(g.b, br, bc, g.ldb, g.sb, g.btype, true, false);
  strided(g.c, g.m, g.n, g.ldc, g.sc, g.ctype, read_c, true);
}
// A write region that overlaps a region it is not (a result over an operand): such a call stays on the host (the library's answer is undefined).
inline bool lib_regions_clash(const std::vector<LibRegion>& rs) {
  for (size_t i = 0; i < rs.size(); ++i) {
    if (!rs[i].write) continue;
    for (size_t j = 0; j < rs.size(); ++j) {
      if (i == j) continue;
      const bool same = rs[j].addr == rs[i].addr && rs[j].span() == rs[i].span() && rs[j].ld_bytes == rs[i].ld_bytes;
      if (!same && lib_overlap(rs[i], rs[j])) return true;
    }
  }
  return false;
}

// ---- the library's first call of a shape ----
// cuBLAS loads each kernel the first time it is used (the driver's lazy module loading): on the L4 rig the first bf16 product of a new shape took 150 ms
// natively and in the shim, the next 0.06 ms. For a product patch 0029's own kernel can do (16-bit A and B, C of their type, f32 sums, 2^20 multiply-adds
// a product and more: what gemm_mixed offers it), or small enough for the shim's host path to cost less than the load (`host_work` multiply-adds, 1e9 by
// default, VGPU_HOST_GPU_LIBS_WARM_HOST_WORK: Ollama's f16 products with f16 sums, whose kernels took 85-96 ms each to load), the first call of the shape
// goes the old way and the same shape runs once on a thread of its own on scratch memory of the card; later calls find the kernel loaded. Not 8-bit floats
// (the host path is slow). The scratch is the operands' extents, `cap` bytes at most (the call goes to the library inline when it needs more).
inline uint64_t lib_matrix_bytes(int64_t ld, int64_t cols, int32_t type) { return static_cast<uint64_t>(ld) * static_cast<uint64_t>(cols) * lib_elem_bytes(type); }
inline uint64_t lib_gemm_scratch(const LibGemm& g) {
  const uint64_t a = lib_matrix_bytes(g.lda, g.ta ? g.m : g.k, g.atype), b = lib_matrix_bytes(g.ldb, g.tb ? g.k : g.n, g.btype), c = lib_matrix_bytes(g.ldc, g.n, g.ctype);
  if (g.pointers() || g.batch <= 1) return a + b + c;
  const uint64_t n = static_cast<uint64_t>(g.batch - 1);
  return a + n * lib_elem_bytes(g.atype) * static_cast<uint64_t>(g.sa) + b + n * lib_elem_bytes(g.btype) * static_cast<uint64_t>(g.sb) + c +
         n * lib_elem_bytes(g.ctype) * static_cast<uint64_t>(g.sc);
}
inline bool lib_has_fp8(const LibCall& c) {
  for (const LibRegion& r : c.regions)
    if (r.type == kLibE4m3 || r.type == kLibE5m2) return true;
  return false;
}
// A call that arrives while the driver is still starting goes to the host rather than waiting (up to 0.67 s on the L4), unless even the fastest
// host would take over 0.1 s on it (an 8-bit float product of 4096 x 32 x 4096 took 12.5 s on the host).
inline bool lib_waits_for_start(const LibCall& c, double host_ceiling, double host_ceiling_fp8) {
  return c.work / (lib_has_fp8(c) ? host_ceiling_fp8 : host_ceiling) > 0.1;
}

// Every product of the call is one patch 0029 takes (f16/bf16 with C of the same type, 32-bit compute, at least 2^20 multiply-adds).
inline bool lib_old_card(const LibCall& c, uint64_t cap = ~0ull) {
  if (c.kind != LibCall::kGemm || c.gemms.empty()) return false;
  for (const LibGemm& g : c.gemms) {
    if (g.sa < 0 || g.sb < 0 || g.sc < 0 || lib_gemm_scratch(g) > cap) return false;
    if ((g.atype != kLibF16 && g.atype != kLibBf16) || g.btype != g.atype || g.ctype != g.atype || (g.compute != 68 && g.compute != 69) ||   // (CUBLAS_COMPUTE_32F, _PEDANTIC)
        static_cast<double>(g.m) * static_cast<double>(g.n) * static_cast<double>(g.k) < 1048576.0)
      return false;
  }
  return true;
}

inline bool lib_warm_fits(const LibCall& c, uint64_t cap, double host_work) {
  if (c.kind != LibCall::kGemm || c.gemms.empty()) return false;
  for (const LibGemm& g : c.gemms) {
    if (g.atype == kLibE4m3 || g.atype == kLibE5m2 || g.btype == kLibE4m3 || g.btype == kLibE5m2) return false;
    if (g.sa < 0 || g.sb < 0 || g.sc < 0 || lib_gemm_scratch(g) > cap) return false;
  }
  return lib_old_card(c, cap) || c.work <= host_work;
}

// ---- element values (verify) ----
inline double lib_f16(uint16_t h) {
  const int s = h >> 15, e = (h >> 10) & 31, f = h & 1023;
  double v = e == 0 ? std::ldexp(f, -24) : e == 31 ? (f ? std::numeric_limits<double>::quiet_NaN() : std::numeric_limits<double>::infinity())
                                                   : std::ldexp(1024 + f, e - 25);
  return s ? -v : v;
}
inline double lib_bf16(uint16_t h) {
  const uint32_t u = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline double lib_e4m3(uint8_t b) {   // OCP E4M3 (fn): no infinities, S.1111.111 is NaN
  const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  if (e == 15 && m == 7) return std::numeric_limits<double>::quiet_NaN();
  const double v = e == 0 ? std::ldexp(m, -9) : std::ldexp(8 + m, e - 10);
  return s ? -v : v;
}
inline double lib_e5m2(uint8_t b) {   // the upper half of an IEEE half
  return lib_f16(static_cast<uint16_t>(b) << 8);
}
inline double lib_value(int32_t t, const uint8_t* p) {
  switch (t) {
    case kLibF32: { float f; std::memcpy(&f, p, 4); return f; }
    case kLibF64: { double d; std::memcpy(&d, p, 8); return d; }
    case kLibF16: { uint16_t h; std::memcpy(&h, p, 2); return lib_f16(h); }
    case kLibBf16: { uint16_t h; std::memcpy(&h, p, 2); return lib_bf16(h); }
    case kLibE4m3: return lib_e4m3(*p);
    case kLibE5m2: return lib_e5m2(*p);
    case kLibI8: return static_cast<int8_t>(*p);
    case kLibI32: { int32_t i; std::memcpy(&i, p, 4); return i; }
    default: return 0;
  }
}

// A float as IEEE half bits, round to nearest even (the scalars of a 16F compute type: the shims pass the value the program's half held, so it is exact).
inline uint16_t lib_to_half(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const uint32_t s = (u >> 16) & 0x8000u, ex = (u >> 23) & 0xffu;
  uint32_t m = u & 0x7fffffu;
  if (ex == 0xffu) return static_cast<uint16_t>(s | 0x7c00u | (m ? 0x200u : 0));
  const int e = static_cast<int>(ex) - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(s | 0x7c00u);
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(s);
    m |= 0x800000u;
    const int sh = 14 - e;
    uint32_t r = m >> sh;
    const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
    if (rem > half || (rem == half && (r & 1))) ++r;
    return static_cast<uint16_t>(s | r);
  }
  uint32_t r = (static_cast<uint32_t>(e) << 10) | (m >> 13);
  const uint32_t rem = m & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) ++r;   // (a carry into the exponent is the right answer, up to infinity)
  return static_cast<uint16_t>(s | r);
}

// The verify comparison (VGPU_HOST_GPU_LIBS_VERIFY=1): the card's result against the simulator's, element by element. The relative error of an element is
// |card - sim| / max(|sim|, floor), the floor being one unit of the type near 1 times 1e-3 of the largest |sim| in the result (so a cancelling sum near zero is
// judged against the result's scale, not against zero). A wrong answer is counted apart: one side not finite and the other finite, or different signs of
// infinity (`wrong`).
struct LibVerify {
  uint64_t calls = 0, elems = 0, diff_elems = 0, diff_bytes = 0, wrong = 0, calls_differing = 0;
  double worst_rel = 0, worst_abs = 0, sum_rel = 0;
  void add(const LibVerify& o) {
    calls += o.calls; elems += o.elems; diff_elems += o.diff_elems; diff_bytes += o.diff_bytes; wrong += o.wrong; calls_differing += o.calls_differing;
    worst_rel = std::max(worst_rel, o.worst_rel); worst_abs = std::max(worst_abs, o.worst_abs); sum_rel += o.sum_rel;
  }
};
inline void lib_compare(int32_t type, const uint8_t* card, const uint8_t* sim, uint64_t bytes, LibVerify& v) {
  for (uint64_t i = 0; i < bytes; ++i) v.diff_bytes += card[i] != sim[i];
  const size_t eb = lib_elem_bytes(type);
  if (!eb) return;
  const uint64_t n = bytes / eb;
  double scale = 0;
  for (uint64_t i = 0; i < n; ++i) {
    const double s = lib_value(type, sim + i * eb);
    if (std::isfinite(s)) scale = std::max(scale, std::fabs(s));
  }
  const double floor = std::max(scale * 1e-3, 1e-30);
  for (uint64_t i = 0; i < n; ++i) {
    ++v.elems;
    if (std::memcmp(card + i * eb, sim + i * eb, eb) == 0) continue;
    ++v.diff_elems;
    const double c = lib_value(type, card + i * eb), s = lib_value(type, sim + i * eb);
    if (std::isnan(c) && std::isnan(s)) continue;
    if (std::isfinite(c) != std::isfinite(s) || (std::isinf(c) && std::isinf(s) && (c > 0) != (s > 0))) {
      ++v.wrong;
      continue;
    }
    const double abs = std::fabs(c - s), rel = abs / std::max(std::fabs(s), floor);
    v.worst_abs = std::max(v.worst_abs, abs);
    v.worst_rel = std::max(v.worst_rel, rel);
    v.sum_rel += rel;
  }
}

// ---- card or host: the measured rule, card first ----
// Patch 0036's RateBook times both sides of a cell (path, columns, work) and picks the faster. Its order is host first, and a host probe of a call the host is
// very slow at costs what the call costs: an FP8 cuBLASLt matmul of 4096 x 32 x 4096 took 12.5 s on the host here, 0.12 ms on the card. The library calls go
// card first when the copy cannot lose the call: the card is probed (its first two samples of the cell) when the bytes still to move take less than the
// fastest host could do the call in (`host_ceiling` multiply-adds a second; VGPU_HOST_GPU_LIBS_HOST_CEIL, 2e11 by default, twice the fastest 16-bit host
// product measured on the L4 rig; the caller passes a lower one for types the host is slow at, 8-bit floats: VGPU_HOST_GPU_LIBS_HOST_CEIL_FP8, 2e9). Once
// the card has samples and its estimate with the bytes still to move is under that, the host is never probed for the cell. Otherwise the RateBook's
// comparison decides, its host probes and its rule for bytes the card never held (a program that reads its weights once keeps them on the host: moe_ergo's
// 866 MiB of experts, read once, took 0.11 s on the host and 0.31 s with the card probed first).
enum class LibWhy : uint8_t { CardProbe, HostCannotWin, Book };
inline RatePick lib_choose(RateBook& b, RatePath p, int64_t rows, double work, uint64_t push_again, uint64_t push_first, double host_ceiling, LibWhy* why = nullptr) {
  RateCell& c = b.cell(p, rows, work);
  const double move_s = b.move_seconds(push_again, push_first);
  if (c.card.n < kCardProbes && host_ceiling > 0 && move_s * b.margin <= work / host_ceiling) {
    if (why) *why = LibWhy::CardProbe;
    ++b.picks[static_cast<int>(RatePick::Card)];
    ++b.probes[static_cast<int>(RatePick::Card)];
    return RatePick::Card;
  }
  const double card_s = c.card.estimate() * work + move_s;
  if (c.card.n >= kCardProbes && host_ceiling > 0 && card_s * b.margin < work / host_ceiling) {
    if (why) *why = LibWhy::HostCannotWin;
    ++b.picks[static_cast<int>(RatePick::Card)];
    return RatePick::Card;
  }
  if (why) *why = LibWhy::Book;
  return b.choose(p, rows, work, push_again, push_first);
}

// ---- switches and where the libraries are ----
struct LibSwitches {
  bool on = true;        // VGPU_HOST_GPU_LIBS (default 1 in turbo with a card; 0: patch 0029/0034's own kernels as before)
  bool gemm = true;      // VGPU_HOST_GPU_LIBS_GEMM: cuBLAS products
  bool lt = true;        // VGPU_HOST_GPU_LIBS_LT: cuBLASLt matmuls
  bool verify = false;   // VGPU_HOST_GPU_LIBS_VERIFY: the card computes, the simulator too, the simulator's result is kept and the two are compared
  bool force = false;    // VGPU_HOST_GPU_LIBS_FORCE: every call the card can take goes there (checks, measurements), no rule
  double min_work = 0;   // VGPU_HOST_GPU_LIBS_MIN_WORK: calls under this many multiply-adds are not offered (default below)
  double host_ceiling = 2e11;   // VGPU_HOST_GPU_LIBS_HOST_CEIL: lib_choose (0: always the RateBook's comparison)
  double host_ceiling_fp8 = 2e9;   // VGPU_HOST_GPU_LIBS_HOST_CEIL_FP8: the same for calls with 8-bit float operands
  bool warm = true;      // VGPU_HOST_GPU_LIBS_WARM: a new shape goes the old way while the library's first call of it runs on a thread of its own (lib_warm_fits)
  double warm_host_work = 1e9;   // VGPU_HOST_GPU_LIBS_WARM_HOST_WORK
  bool same_tf32 = false;   // VGPU_HOST_GPU_LIBS_SAME_TF32 (round 31 part C, patch 0114): force for the reduced-precision f32 products only (lib_forced)
  int tf32_warm = 0;   // VGPU_HOST_GPU_LIBS_TF32_WARM (round 33 part C, patch 0123): r33tw::kStart | kShape, the old ways those products keep (lib_norule, lib_no_old_way)
};
inline bool lib_env_flag(const char* v, bool dflt) {
  if (!v || !*v) return dflt;
  return !(v[0] == '0' && !v[1]);
}
inline LibSwitches lib_switches(const char* (*get)(const char*)) {
  LibSwitches s;
  s.on = lib_env_flag(get("VGPU_HOST_GPU_LIBS"), true);
  s.gemm = lib_env_flag(get("VGPU_HOST_GPU_LIBS_GEMM"), true);
  s.lt = lib_env_flag(get("VGPU_HOST_GPU_LIBS_LT"), true);
  s.verify = lib_env_flag(get("VGPU_HOST_GPU_LIBS_VERIFY"), false);
  const bool r30same = r30ls::same_on(get);   // (round 30 part I, patch 0108: VGPU_HOST_GPU_LIBS_SAME, every call the card can take on its library)
  s.force = r30same || lib_env_flag(get("VGPU_HOST_GPU_LIBS_FORCE"), false);
  const char* mw = get("VGPU_HOST_GPU_LIBS_MIN_WORK");
  s.min_work = r30ls::min_work(r30same, mw, 65536.0);
  const char* hc = get("VGPU_HOST_GPU_LIBS_HOST_CEIL");
  if (hc && *hc) s.host_ceiling = std::strtod(hc, nullptr);
  const char* hc8 = get("VGPU_HOST_GPU_LIBS_HOST_CEIL_FP8");
  if (hc8 && *hc8) s.host_ceiling_fp8 = std::strtod(hc8, nullptr);
  s.warm = lib_env_flag(get("VGPU_HOST_GPU_LIBS_WARM"), true);
  const char* wh = get("VGPU_HOST_GPU_LIBS_WARM_HOST_WORK");
  if (wh && *wh) s.warm_host_work = std::strtod(wh, nullptr);
  s.same_tf32 = r31st::on(get);   // (round 31 part C, patch 0114)
  s.tf32_warm = r33tw::mode(get);   // (round 33 part C, patch 0123)
  return s;
}
// Whether call `c` skips the minimum work, the measured rule and the old way: every call under force (LIBS_FORCE, LIBS_SAME), the reduced-precision
// f32 products under VGPU_HOST_GPU_LIBS_SAME_TF32 (round 31 part C, patch 0114, vgpu/host_gpu_r31_sametf32.hpp).
template <class Call>
inline bool lib_forced(const LibSwitches& s, const Call& c) { return s.force || (s.same_tf32 && r31st::call_reduced(c)); }
// (round 33 part C, patch 0123, vgpu/host_gpu_r33_tf32warm.hpp) Whether call `c` skips the minimum work and the measured rule: a forced call, or a
// reduced-precision f32 product under VGPU_HOST_GPU_LIBS_TF32_WARM.
template <class Call>
inline bool lib_norule(const LibSwitches& s, const Call& c) { return lib_forced(s, c) || (s.tf32_warm && r31st::call_reduced(c)); }
// Whether call `c` skips the old way `which` (r33tw::kStart: while the driver starts; r33tw::kShape: while the library warms a new shape): a forced
// call, or a reduced-precision f32 product under VGPU_HOST_GPU_LIBS_TF32_WARM whose value does not keep that old way.
template <class Call>
inline bool lib_no_old_way(const LibSwitches& s, const Call& c, int which) {
  return lib_forced(s, c) || (s.tf32_warm && !(s.tf32_warm & which) && r31st::call_reduced(c));
}
// Directories searched for libcublas / libcublasLt, in order: VGPU_HOST_GPU_LIBS_DIR (colon-separated), $CUDA_HOME/lib64, /usr/local/cuda/lib64,
// /usr/local/cuda/lib, /usr/lib/x86_64-linux-gnu. A directory is used only when both libraries of one major version are in it.
inline std::vector<std::string> lib_dirs(const char* env_dirs, const char* cuda_home) {
  std::vector<std::string> d;
  if (env_dirs) {
    std::string s(env_dirs);
    size_t p = 0;
    while (p <= s.size()) {
      const size_t q = s.find(':', p);
      const std::string one = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
      if (!one.empty()) d.push_back(one);
      if (q == std::string::npos) break;
      p = q + 1;
    }
  }
  if (cuda_home && *cuda_home) d.push_back(std::string(cuda_home) + "/lib64");
  for (const char* x : {"/usr/local/cuda/lib64", "/usr/local/cuda/lib", "/usr/lib/x86_64-linux-gnu"}) d.push_back(x);
  std::vector<std::string> u;
  for (const auto& x : d)
    if (std::find(u.begin(), u.end(), x) == u.end()) u.push_back(x);
  return u;
}

// The real driver goes into a link namespace of its own only in turbo mode with the libraries on (VGPU_HOST_GPU=turbo, VGPU_HOST_GPU_LIBS not 0); exact
// mode and VGPU_HOST_GPU_LIBS=0 load it as before (dlopen, RTLD_DEEPBIND).
inline bool lib_driver_in_namespace(const char* host_gpu, const char* libs) {
  return host_gpu && std::string(host_gpu) == "turbo" && lib_env_flag(libs, true);
}

}  // namespace vgpu::hostgpu
