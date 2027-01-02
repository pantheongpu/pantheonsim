// The engine's current kernels, as they are: the turbo tensor file (AVX-512 and AVX512-BF16 fragment kernels) and the engine's int8 fragment kernel.
#include "src_tensor.inc"
#include "vgpu/exec/imma_frag.hpp"
void base_hmma_bf16(unsigned kind, unsigned K, bool acc16, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out) {
  vgpu::simd::turbo::hmma_bf16_entry(kind | 64u, K, acc16, a, b, c, out);
}
void base_hmma_512(unsigned kind, unsigned K, bool acc16, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out) {
  vgpu::simd::turbo::hmma_avx512_entry(kind | 64u, K, acc16, a, b, c, out);
}
void base_imma_ss(unsigned K, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out) { vgpu::exec::imma_frag_m16n8<true, true>(K, a, b, c, out); }
void base_imma_us(unsigned K, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out) { vgpu::exec::imma_frag_m16n8<false, true>(K, a, b, c, out); }
