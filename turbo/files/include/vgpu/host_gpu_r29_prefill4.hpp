// Host-GPU turbo mode, round 29 part B (patch 0092, docs/qwen4prefill-r29.md): cuBLAS triangular solves on the card's own cuBLAS.
//
// Qwen4-35B-A3B's linear-attention layers (transformers' chunked gated delta rule) solve a triangular system per chunk and head: torch.linalg's
// solve_triangular, which is cublasStrsmBatched on a card (60 calls in an 89-token prefill, batch_trsm_left_kernel natively). The cuBLAS shim computed
// them on the host (cublas_api.cpp's trsm_one), so every call pulled its operands off the card a matrix at a time (6,622 cuMemcpyDtoH in the prefill)
// and pushed the result back; it was the largest piece of the card prefill's time (nsys, docs/qwen4prefill-r29.md). With VGPU_HOST_GPU_PREFILL4=1
// (off by default) cublasStrsm_v2 / cublasDtrsm_v2 / cublasStrsmBatched / cublasDtrsmBatched are handed to patch 0061's card library as a LibCall of
// kind kTrsm (LibCall::r29 points at an R29Trsm), on the simulator's own addresses, as the products are; the measured rule is not asked (the operands
// live on the card already, and the host path would pull them).
//
// What is here has no driver in it and is unit tested on any machine (tests/unit/test_turbo_prefill4_r29.cpp): the switch, the call, its regions and work.
// src/runtime/host_gpu_r29_prefill4_members.inc runs it; nvidia/src/cublas_r29_prefill4.inc fills it.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <vector>

#include "vgpu/host_gpu_r26_libs.hpp"

namespace vgpu::hostgpu::r29p4 {

// VGPU_HOST_GPU_PREFILL4: "1" or "on" (anything else, and unset: off).
inline bool parse_switch(const char* v) {
  return v && ((v[0] == '1' && !v[1]) || (v[0] == 'o' && v[1] == 'n' && !v[2]));
}

// One cuBLAS triangular solve, single (pa empty: a, b) or pointer-batched (pa, pb: one address each per entry, copied to the host by the shim).
// op(A) X = alpha B (side left) or X op(A) = alpha B (side right); X overwrites B. Enum values are cuBLAS's, as the program passed them.
struct R29Trsm {
  int32_t side = 0, uplo = 0, trans = 0, diag = 0;
  int64_t m = 0, n = 0, lda = 0, ldb = 0;
  int32_t type = kLibF32;   // kLibF32 or kLibF64
  double alpha = 1;
  uint64_t a = 0, b = 0;
  std::vector<uint64_t> pa, pb;
  bool pointers() const { return !pa.empty(); }
  size_t entries() const { return pointers() ? pa.size() : 1; }
  int64_t k() const { return side == 0 ? m : n; }   // (CUBLAS_SIDE_LEFT = 0: A is m x m; right: n x n)
};

// A read (only its `uplo` triangle is, but the region is the k x k matrix: what the card's copy must hold), B read and written.
inline void regions(const R29Trsm& t, std::vector<LibRegion>& out) {
  const uint64_t k = static_cast<uint64_t>(t.k());
  const auto add = [&](uint64_t a, uint64_t b) {
    out.push_back(lib_matrix(a, k, k, static_cast<uint64_t>(t.lda), t.type, true, false));
    out.push_back(lib_matrix(b, static_cast<uint64_t>(t.m), static_cast<uint64_t>(t.n), static_cast<uint64_t>(t.ldb), t.type, true, true));
  };
  if (!t.pointers()) return add(t.a, t.b);
  for (size_t i = 0; i < t.pa.size(); ++i) add(t.pa[i], t.pb[i]);
}
// k^2 / 2 multiply-adds per right-hand side.
inline double work(const R29Trsm& t) {
  const double k = static_cast<double>(t.k()), rhs = static_cast<double>(t.side == 0 ? t.n : t.m);
  return 0.5 * k * k * rhs * static_cast<double>(t.entries());
}
// The shapes the card's call can take: positive sizes within int, leading dimensions that hold the matrices, real types, no conjugate transpose (the
// shim maps C to T for real types before), no entry's B the same memory as another's (the library's answer would depend on its order).
inline bool takes(const R29Trsm& t) {
  if (t.m <= 0 || t.n <= 0 || t.m > INT32_MAX || t.n > INT32_MAX || t.lda > INT32_MAX || t.ldb > INT32_MAX) return false;
  if (t.type != kLibF32 && t.type != kLibF64) return false;
  if (t.lda < t.k() || t.ldb < t.m || t.trans > 1 || t.side > 1 || t.uplo > 1 || t.diag > 1 || t.side < 0 || t.uplo < 0 || t.diag < 0 || t.trans < 0) return false;
  if (t.pointers()) {
    if (t.pb.size() != t.pa.size()) return false;
    for (size_t i = 0; i < t.pa.size(); ++i)
      if (!t.pa[i] || !t.pb[i]) return false;
  } else if (!t.a || !t.b) {
    return false;
  }
  return true;
}

struct Stats {
  uint64_t calls = 0, entries = 0, refused = 0;
  double s = 0;
};

}  // namespace vgpu::hostgpu::r29p4
