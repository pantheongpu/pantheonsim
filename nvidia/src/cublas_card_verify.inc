// Round 26, part big (patch 0063, docs/card-big-r26.md): the verify switch of the card's products. VGPU_HOST_GPU_GEMM_VERIFY=1: after a 16-bit product ran on
// a host card (patch 0029's card_gemm, or round 26's spread over several cards), the host path computes it again from the same operands, the two results
// are compared (vgpu/host_gpu_r26_big.hpp compare_products), and the host's stays in C (so each product is measured on its own, not on the card's earlier
// rounding). Products with beta != 0 are not checked (C was overwritten by the card). One line at the process's end: host_gpu_gemm_verify.
#include <cstdio>
#include <functional>
#include <mutex>
#include <vector>

#include "vgpu/host_gpu_r26_big.hpp"

namespace r26v {
struct Totals {
  std::mutex mu;
  vgpu::hostgpu::ProductDiff d;
  unsigned long long checked = 0, skipped = 0, failed = 0;
  ~Totals() {
    if (!checked && !skipped && !failed) return;
    std::fprintf(stderr,
                 "host_gpu_gemm_verify: checked=%llu skipped_beta=%llu failed=%llu elements=%llu different=%llu nonfinite=%llu max_abs=%.9g worst_rel=%.9g rel_rms=%.9g\n", checked,
                 skipped, failed, static_cast<unsigned long long>(d.elements), static_cast<unsigned long long>(d.different), static_cast<unsigned long long>(d.nonfinite),
                 d.max_abs, d.worst_rel, d.sum_h2 > 0 ? std::sqrt(d.sum_d2 / d.sum_h2) : 0.0);
  }
};
inline Totals& totals() {
  static Totals t;
  return t;
}
inline bool on() {
  static const bool v = [] {
    const char* e = std::getenv("VGPU_HOST_GPU_GEMM_VERIFY");
    return e && e[0] == '1';
  }();
  return v;
}
// C (m x n, leading dimension ldc, 16-bit) holds the card's result; `host` computes the host's into C.
inline void check(int m, int n, int ldc, bool bf16, float beta, void* C, const std::function<bool()>& host) {
  Totals& t = totals();
  if (beta != 0.0f) {
    std::lock_guard<std::mutex> g(t.mu);
    ++t.skipped;
    return;
  }
  const size_t rows = static_cast<size_t>(m), cols = static_cast<size_t>(n), ld = static_cast<size_t>(ldc);
  std::vector<uint16_t> card(rows * cols), mine(rows * cols);
  bool ok = true;
  for (size_t j = 0; j < cols && ok; ++j)
    ok = cudaMemcpy(card.data() + j * rows, static_cast<const uint16_t*>(C) + j * ld, rows * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
  ok = ok && host();
  for (size_t j = 0; j < cols && ok; ++j)
    ok = cudaMemcpy(mine.data() + j * rows, static_cast<const uint16_t*>(C) + j * ld, rows * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
  std::lock_guard<std::mutex> g(t.mu);
  if (!ok) {
    ++t.failed;
    return;
  }
  ++t.checked;
  vgpu::hostgpu::compare_products(card.data(), mine.data(), rows * cols, bf16, &t.d);
}
}  // namespace r26v
