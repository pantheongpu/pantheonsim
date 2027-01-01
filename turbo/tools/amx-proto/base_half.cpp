#include "src_half.inc"
void base_hfma2(uint32_t* d, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint64_t mask, unsigned n, unsigned halves) {
  vgpu::simd::turbo::hfma2_m_avx512(d, a, b, c, mask, n, halves);
}
