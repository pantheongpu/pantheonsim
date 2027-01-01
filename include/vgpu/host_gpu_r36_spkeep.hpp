// Round 36 part W7 (docs/spgemm-r36.md, patch 0186): VGPU_HOST_GPU_LIBS2_MORE_SPARSE, sparse work whose state stays on the card between library calls.
//
// Patch 0174 ran a sparse product whole at cusparseSpGEMM_compute, read it back to the host and had cusparseSpGEMM_copy write it out again: the size of the
// result is only known after the symbolic phase, so the arrays it belongs in do not exist yet. The card's cuSPARSE has the same problem and solves it with
// the program's second buffer: after _compute the product is in there, and _copy reads nothing else (measured, scripts/r36-w7-spgemm/probe.py). So the
// runtime keeps that buffer and the card's descriptor under a ticket the shim's descriptor holds, and _copy writes the program's arrays on the card. The
// triangular solves are alike: the analysis fills a buffer, and a solve reads that and its right-hand side.
//
// The other generic routines (COO and CSC products, sampled products, dense <-> sparse) take descriptors but keep nothing: kOnce.
// OFF unless VGPU_HOST_GPU_LIBS2_MORE_SPARSE=1, and only with VGPU_HOST_GPU_LIBS2_MORE=1 (its _FLAT half). No driver here: tests/unit/test_turbo_spkeep_r36.cpp.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r36sk {

inline bool switch_with(const char* (*get)(const char*)) {
  const auto is = [&](const char* n, char c) {
    const char* v = r28_env_with(n, get);
    return v && v[0] == c && !v[1];
  };
  return is("VGPU_HOST_GPU_LIBS2_MORE_SPARSE", '1') && is("VGPU_HOST_GPU_LIBS2_MORE", '1') && !is("VGPU_HOST_GPU_LIBS2_MORE_FLAT", '0');
}
inline bool process_on() {
  static const bool on = switch_with([](const char* n) -> const char* { return std::getenv(n); });
  return on;
}

// A call (Lib2Call::sk, operation kL2SpKeep). The scalars are Lib2Call::d (alpha, then beta; complex: two each).
enum Step : int32_t {
  kNone,
  kGemmKeep,    // m = {A, B, C without arrays}, o = {algorithm}: the product into a buffer the ticket keeps; *nnz: its size
  kGemmCopy,    // t = {offsets, columns, values}, o = {algorithm}
  kTriKeep,     // m = {A}, v = {right-hand side, result} (addresses only), o = {1 for a matrix, opA, opB, algorithm}: the analysis
  kTriSolve,    // v = {right-hand side, result}, o as above
  kTriUpdate,   // t = {the new values}, o = {1 for a matrix, which part}
  kRelease,     // the ticket is not needed any more
  kOnce,        // `routine`
  kCopy,        // the program's device-to-device copy: regions = {source, destination} of one length
};
enum Routine : int32_t { kSpMV, kSpMM, kSDDMM, kToDense, kToSparseCount, kToSparse, kRoutines };
inline const char* routine_name(int r) {
  static const char* const n[kRoutines] = {"cusparseSpMV", "cusparseSpMM", "cusparseSDDMM", "cusparseSparseToDense", "cusparseDenseToSparse_analysis", "cusparseDenseToSparse_convert"};
  return r >= 0 && r < kRoutines ? n[r] : "?";
}
// PyTorch copies what these routines made (a sum's indices, a sampled product's structure and values) with cudaMemcpy. The simulator's memory was then the
// destination, so the source came back from the card and the destination went there again at its next use; and VGPU_HOST_GPU_THIN copies on the card only into
// memory the card holds already, which a block of PyTorch's that was once written this way never is again. A copy is offered from this length on; the runtime
// takes it once the card's cuSPARSE has run for the program and while the card holds the source.
inline constexpr uint64_t kCopyMin = 16ull << 10;
inline bool copy_wanted(uint64_t dst, uint64_t src, uint64_t len) { return len >= kCopyMin && (dst >= src + len || src >= dst + len); }
struct Mat {   // a sparse matrix descriptor; the enumerations are cuSPARSE's values
  int32_t format = 1;             // 1 CSR, 2 CSC, 3 COO
  int32_t type = 0, base = 0;
  int32_t off_type = 2, idx_type = 2;
  int32_t fill = -1, diag = -1;   // -1: not set
  int64_t rows = 0, cols = 0, nnz = 0;
  int32_t t[3] = {-1, -1, -1};    // which of Lib2Call::t are its arrays (offsets or rows, columns or rows, values); -1: null
};
struct Dense {   // a dense vector (cols < 0) or matrix
  int64_t rows = 0, cols = -1, ld = 0;
  int32_t type = 0, order = 1;    // order: 1 by column, 2 by row
  int32_t t = -1;                 // which of Lib2Call::t; -1: `addr`, which the call does not read or write
  uint64_t addr = 0;
};
struct Call {
  int32_t step = kNone, routine = -1;
  std::vector<Mat> m;
  std::vector<Dense> v;
  std::vector<int64_t> o;
  uint64_t ticket = 0;
  int64_t* nnz = nullptr;
};

// ---- the buffers tickets hold ----
// A block of card memory costs about as much to get as a small product takes, and a program makes a descriptor for each product: blocks go round. A block is
// given to a request between a quarter of its size and its size; what lies idle is bounded in number and bytes, the largest given back first.
struct Block {
  uint64_t p = 0, bytes = 0;
  bool used = false;
};
struct Pool {
  static constexpr size_t kIdleBlocks = 8;
  static constexpr uint64_t kIdleBytes = 1024ull << 20, kGrain = 64ull << 10;
  std::vector<Block> b;

  static uint64_t rounded(uint64_t want) { return (want + want / 4 + kGrain - 1) / kGrain * kGrain; }
  uint64_t take(uint64_t want) {   // the smallest idle block that does, or 0
    Block* best = nullptr;
    for (Block& x : b)
      if (!x.used && x.bytes >= want && x.bytes / 4 <= std::max(want, kGrain) && (!best || x.bytes < best->bytes)) best = &x;
    if (!best) return 0;
    best->used = true;
    return best->p;
  }
  void add(uint64_t p, uint64_t bytes) { b.push_back({p, bytes, true}); }
  // Gives block p back; `release(p)` for each block the pool then lets go.
  template <class Release> void give(uint64_t p, Release&& release) {
    for (Block& x : b)
      if (x.p == p) x.used = false;
    trim(kIdleBlocks, kIdleBytes, release);
  }
  template <class Release> void trim(size_t blocks, uint64_t bytes, Release&& release) {
    for (;;) {
      size_t n = 0, at = 0;
      uint64_t sum = 0;
      for (size_t k = 0; k < b.size(); ++k) {
        if (b[k].used) continue;
        if (!n || b[k].bytes > b[at].bytes) at = k;
        ++n;
        sum += b[k].bytes;
      }
      if (!n || (n <= blocks && sum <= bytes)) return;
      release(b[at].p);
      b.erase(b.begin() + static_cast<std::ptrdiff_t>(at));
    }
  }
};
// Tickets one program may hold at a time; past it a product takes patch 0174's way and a solve the host's.
inline constexpr size_t kMaxTickets = 256;

}  // namespace vgpu::hostgpu::r36sk
