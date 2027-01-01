// Round 34 part D (patch 0130, docs/safewarm-r34.md): VGPU_HOST_GPU_SAFEWARM, the card library's warms made from a record before the program's first
// card work (off unless set).
//
// Why: patch 0125 (VGPU_HOST_GPU_WARMLOCK, docs/allids-r33.md) makes patch 0061's warm enqueue its library calls with the runtime's lock held, because a
// warm made beside the launching thread's card work gave mini-Ergo B other token ids. That costs mini-B about 0.45 s of prefill: the launching thread now
// waits at its next card call for each warm's enqueue (the library loading the shape's kernel). The warm's speed came from the overlap itself.
// This switch moves the warms to where no card work of the program can be: before it.
//
//   - Record: every shape patch 0061 queues for a warm (a cuBLAS call of one product, not pointer-batched, whose scratch fits the warm's cap) is written,
//     as the process meets it, to <route dir>/<program key>.warm (r27::table_dir and r27::program_key, as patch 0123's .tf32 record), at most
//     kMaxShapes lines, written again whole when a new shape is met (one line added with VGPU_HOST_GPU_WARMBITS, patch 0234).
//   - hold (`1`, `on`, `hold`): on the driver's start thread, once the context and the address window are made and BEFORE the start is reported
//     done, the library is loaded and every recorded shape is warmed there (patch 0061's warm, without the runtime's lock: nothing else can reach the
//     card yet, since every card path goes through await_start, which waits for the start to be done). New warms stop kBudgetS seconds after the start
//     began (the launching thread's wait for the start ends at 10 s). await_start then marks the warmed shapes seen, so the program's later calls find
//     their kernels loaded and start no warm. Whatever the program meets that the record lacks is warmed as before (with the lock).
//     With VGPU_HOST_GPU_LIBS_TF32_PREWARM (patch 0123) the shapes of its .tf32 record are warmed there too (granite's first TF32 product).
//   - queue: the same record, queued on patch 0061's warm thread from the start thread just after the start is done (with the lock, as every warm).
//     For comparison: it overlaps the program's first card work, so it can only win what the lock lets it.
// Same bits: the program's calls are unchanged (with VGPU_HOST_GPU_ROUTE2/3 each shape still takes its planned old-way calls); only when a shape's kernel
// is loaded changes. Read through r28_env. No driver in this header (tests/unit/test_turbo_safewarm_r34.cpp).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "vgpu/host_gpu_r26_libs.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r34sw {

inline constexpr size_t kMaxShapes = 1024;   // a record keeps at most this many shapes (the first ones met); mini-Ergo B warms ~190
inline constexpr double kBudgetS = 2.5;      // hold: no new warm on the start thread later than this after the start began
inline constexpr uint64_t kScratchCap = 512ull << 20;   // (patch 0061's kLibWarmCap: a shape it would not warm is not recorded)

enum Mode { kOff = 0, kHold = 1, kQueue = 2 };

inline int mode_of(const char* v) {
  if (!v || !*v || std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0) return kOff;
  if (std::strcmp(v, "queue") == 0) return kQueue;
  return kHold;   // ("1", "on", "hold", anything else)
}
inline int mode(const char* (*get)(const char*)) { return mode_of(r28_env_with("VGPU_HOST_GPU_SAFEWARM", get)); }
inline const char* mode_name(int m) { return m == kHold ? "hold" : m == kQueue ? "queue" : "off"; }

// One recorded shape: what lib_warm_one needs (the product without its addresses and scalars) and the runtime's shape key (lib_shape).
struct Shape {
  int32_t math = 0;
  uint64_t shape = 0;
  LibGemm g;
};

// Whether call `c` (one patch 0061 queues for a warm) is one the record keeps: a cuBLAS call of one product, not pointer-batched, scratch within the cap.
inline bool recordable(const LibCall& c) {
  return c.kind == LibCall::kGemm && c.gemms.size() == 1 && !c.gemms[0].pointers() && lib_gemm_scratch(c.gemms[0]) <= kScratchCap;
}

// One line of the record (no newline).
inline std::string format(const Shape& s) {
  const LibGemm& g = s.g;
  char b[512];
  std::snprintf(b, sizeof b, "w1 %d %llu %d %d %lld %lld %lld %lld %lld %lld %d %d %d %d %d %lld %lld %lld %d", s.math, static_cast<unsigned long long>(s.shape), g.ta, g.tb,
                static_cast<long long>(g.m), static_cast<long long>(g.n), static_cast<long long>(g.k), static_cast<long long>(g.lda), static_cast<long long>(g.ldb),
                static_cast<long long>(g.ldc), g.atype, g.btype, g.ctype, g.compute, g.batch, static_cast<long long>(g.sa), static_cast<long long>(g.sb),
                static_cast<long long>(g.sc), g.algo);
  return b;
}

// Parses a line of format(); false for anything else (another version, a torn line) or a product lib_warm_one should not run.
inline bool parse(const std::string& line, Shape* out) {
  Shape s;
  LibGemm& g = s.g;
  unsigned long long shape = 0;
  long long m, n, k, lda, ldb, ldc, sa, sb, sc;
  int consumed = 0;
  if (std::sscanf(line.c_str(), "w1 %d %llu %d %d %lld %lld %lld %lld %lld %lld %d %d %d %d %d %lld %lld %lld %d%n", &s.math, &shape, &g.ta, &g.tb, &m, &n, &k, &lda,
                  &ldb, &ldc, &g.atype, &g.btype, &g.ctype, &g.compute, &g.batch, &sa, &sb, &sc, &g.algo, &consumed) != 19 ||
      static_cast<size_t>(consumed) != line.size())
    return false;
  s.shape = shape;
  g.m = m, g.n = n, g.k = k, g.lda = lda, g.ldb = ldb, g.ldc = ldc, g.sa = sa, g.sb = sb, g.sc = sc;
  const int64_t lim = int64_t{1} << 31;
  if (g.m <= 0 || g.n <= 0 || g.k <= 0 || g.m >= lim || g.n >= lim || g.k >= lim || g.lda <= 0 || g.ldb <= 0 || g.ldc <= 0 || g.lda >= lim || g.ldb >= lim ||
      g.ldc >= lim || g.batch <= 0 || g.batch >= lim || g.sa < 0 || g.sb < 0 || g.sc < 0 || (g.ta != 0 && g.ta != 1) || (g.tb != 0 && g.tb != 1))
    return false;
  if (lib_gemm_scratch(g) > kScratchCap) return false;
  *out = s;
  return true;
}

// The record's path ("" when there is no route directory): <dir>/<16 hex digits of the key>.warm.
inline std::string path(const std::string& dir, uint64_t key) {
  if (dir.empty()) return {};
  char hex[32];
  std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(key));
  return dir + "/" + hex + ".warm";
}

// hold: whether one more warm may start `elapsed_s` after the start began.
inline bool in_budget(double elapsed_s) { return elapsed_s < kBudgetS; }

}  // namespace vgpu::hostgpu::r34sw
