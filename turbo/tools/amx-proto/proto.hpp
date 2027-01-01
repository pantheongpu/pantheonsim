#pragma once
#include <cstdint>
using Hmma = void (*)(const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out);
void base_hmma_bf16(unsigned kind, unsigned K, bool acc16, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out);
void base_hmma_512(unsigned kind, unsigned K, bool acc16, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out);
void base_imma_ss(unsigned K, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out);
void base_imma_us(unsigned K, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out);
void base_hfma2(uint32_t* d, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint64_t mask, unsigned n, unsigned halves);
void fp16_hfma2(uint32_t* d, const uint32_t* a, const uint32_t* b, const uint32_t* c, uint64_t mask, unsigned n, unsigned halves);
void amx_cfg_split(); void amx_cfg_pack16(); void amx_cfg_pack8(); void amx_cfg_pair(); void amx_release();
#define DECL(N) void N(const uint32_t* a, const uint32_t* b, const uint32_t* c, uint32_t* out);
DECL(amx_split_bf16_k16) DECL(amx_split_bf16_k16_setup) DECL(amx_split_bf16_k16_nocanon) DECL(amx_split_bf16_k8) DECL(amx_split_bf16_k8_setup)
DECL(amx_split_ss_k32) DECL(amx_split_ss_k32_setup) DECL(amx_split_ss_k16) DECL(amx_split_ss_k16_setup) DECL(amx_split_us_k32) DECL(amx_split_us_k32_setup)
DECL(amx_pack_bf16_k16) DECL(amx_pack_bf16_k16_setup) DECL(amx_pack_bf16_k8) DECL(amx_pack_bf16_k8_setup) DECL(amx_pack_ss_k32) DECL(amx_pack_ss_k32_setup)
#undef DECL
void amx_pair_bf16_k16(const uint32_t* const a[2], const uint32_t* const b[2], const uint32_t* const c[2], uint32_t* const out[2]);
void amx_pair_bf16_k16_setup(const uint32_t* const a[2], const uint32_t* const b[2], const uint32_t* const c[2], uint32_t* const out[2]);
void amx_pair_ss_k32(const uint32_t* const a[2], const uint32_t* const b[2], const uint32_t* const c[2], uint32_t* const out[2]);
void amx_bare_full(const uint8_t* A, const uint8_t* B, uint8_t* C);
