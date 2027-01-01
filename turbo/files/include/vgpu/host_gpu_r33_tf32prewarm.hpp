// Round 33 part C (patch 0123, docs/tf32warm-r33.md): VGPU_HOST_GPU_LIBS_TF32_PREWARM, the shapes of the reduced-precision f32 products warmed from a
// record before the program asks for them (off unless set).
//
// Under VGPU_HOST_GPU_LIBS_SAME_TF32 (0114) a TF32 product of a new shape runs on the card's library on the calling thread, and the library's first call of
// a shape loads its kernel then: about 0.13 s a shape on the RTX PRO 6000 (granite3.1-moe:1b: +0.26 s on every fresh server's first token, the whole run
// +6%; qwen3.5:35b-a3b: 0.29 s of library time for 78 calls, 0.001 s once warm). The old way (0123's VGPU_HOST_GPU_LIBS_TF32_WARM=shape) hides it but
// gives the first call of each shape the shim's bits, and that alone moves the 35b's token 14 off native's.
//
// With this switch (1) the shapes of the class (r31st::call_reduced; one product per call, not pointer-batched) are written, as the process meets them, to
// <route dir>/<program key>.tf32 (the route directory as VGPU_HOST_GPU_ROUTE_DIR names it, r27::table_dir; the key is r27::program_key of the command
// line, its --port left out, without data files: a server's runner is keyed before it opens its model). When the driver has started (the first await_start), a process that finds
// a record queues every recorded shape on the library's warm thread (the library is loaded there first), so the program's own first call of the shape
// finds its kernel loaded. The program's calls are not changed: under SAME_TF32 they still go to the card's library at once, the same bits. Without
// SAME_TF32 (or LIBS_SAME) the warmed shapes only make the default's old way end sooner. Read through r28_env. No driver in this header
// (tests/unit/test_turbo_tf32warm_r33.cpp).
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r26_libs.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r33_tf32warm.hpp"

namespace vgpu::hostgpu::r33pw {

inline constexpr size_t kMaxShapes = 64;   // a record keeps at most this many shapes (the first ones met)

inline bool on(const char* (*get)(const char*)) { return r33tw::mode_of(r28_env_with("VGPU_HOST_GPU_LIBS_TF32_PREWARM", get)) != 0; }

// One recorded shape: what lib_warm_one needs (the product without its addresses and scalars) and the runtime's shape key (lib_shape).
struct Shape {
  int32_t math = 0;
  uint64_t shape = 0;
  LibGemm g;
};

// Whether call `c` is one the record keeps: a cuBLAS call of one product of the class, not pointer-batched.
inline bool recordable(const LibCall& c) {
  return c.kind == LibCall::kGemm && c.gemms.size() == 1 && !c.gemms[0].pointers() && r31st::gemm_reduced(c.gemms[0].atype, c.gemms[0].btype, c.gemms[0].compute, c.math_mode);
}

// One line of the record (no newline).
inline std::string format(const Shape& s) {
  const LibGemm& g = s.g;
  char b[512];
  std::snprintf(b, sizeof b, "v1 %d %llu %d %d %lld %lld %lld %lld %lld %lld %d %d %d %d %d %lld %lld %lld", s.math, static_cast<unsigned long long>(s.shape), g.ta, g.tb,
                static_cast<long long>(g.m), static_cast<long long>(g.n), static_cast<long long>(g.k), static_cast<long long>(g.lda), static_cast<long long>(g.ldb),
                static_cast<long long>(g.ldc), g.atype, g.btype, g.ctype, g.compute, g.batch, static_cast<long long>(g.sa), static_cast<long long>(g.sb),
                static_cast<long long>(g.sc));
  return b;
}

// Parses a line of format(); false for anything else (a record from another version, a torn line) or a product lib_warm_one should not run.
inline bool parse(const std::string& line, Shape* out) {
  Shape s;
  LibGemm& g = s.g;
  unsigned long long shape = 0;
  long long m, n, k, lda, ldb, ldc, sa, sb, sc;
  int consumed = 0;
  if (std::sscanf(line.c_str(), "v1 %d %llu %d %d %lld %lld %lld %lld %lld %lld %d %d %d %d %d %lld %lld %lld%n", &s.math, &shape, &g.ta, &g.tb, &m, &n, &k, &lda, &ldb,
                  &ldc, &g.atype, &g.btype, &g.ctype, &g.compute, &g.batch, &sa, &sb, &sc, &consumed) != 18 || static_cast<size_t>(consumed) != line.size())
    return false;
  s.shape = shape;
  g.m = m, g.n = n, g.k = k, g.lda = lda, g.ldb = ldb, g.ldc = ldc, g.sa = sa, g.sb = sb, g.sc = sc;
  const int64_t lim = int64_t{1} << 31;
  if (g.m <= 0 || g.n <= 0 || g.k <= 0 || g.m >= lim || g.n >= lim || g.k >= lim || g.lda <= 0 || g.ldb <= 0 || g.ldc <= 0 || g.lda >= lim || g.ldb >= lim ||
      g.ldc >= lim || g.batch <= 0 || g.sa < 0 || g.sb < 0 || g.sc < 0 || (g.ta != 0 && g.ta != 1) || (g.tb != 0 && g.tb != 1))
    return false;
  if (!r31st::gemm_reduced(g.atype, g.btype, g.compute, s.math)) return false;   // (only the class is warmed from a record)
  if (lib_gemm_scratch(g) > (uint64_t{1} << 30)) return false;   // (a warm's scratch: at most 1 GiB)
  *out = s;
  return true;
}

// The record's path ("" when there is no route directory): <dir>/<16 hex digits of the key>.tf32.
inline std::string path(const std::string& dir, uint64_t key) {
  if (dir.empty()) return {};
  char hex[32];
  std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(key));
  return dir + "/" + hex + ".tf32";
}

}  // namespace vgpu::hostgpu::r33pw
