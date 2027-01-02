// Round 31 part C (patch 0114, docs/same35-r31.md): VGPU_HOST_GPU_LIBS_SAME_TF32, the card's bits for the reduced-precision f32 products only (off
// unless set).
//
// VGPU_HOST_GPU_LIBS_SAME (0108) sends every library call the card can take to the card's library. It makes qwen3.5:35b-a3b under Ollama bit for bit
// native, but costs mini-B (PyTorch, f16, many small products in its decode) 30% of its decode, for no output change there. The 35b's divergence comes
// from one class of call only: f32 products that the program lets run at reduced precision (Ollama's cublasSgemm with the handle in
// CUBLAS_TF32_TENSOR_OP_MATH). The shim emulates TF32 by rounding the inputs, the card's cuBLAS runs tensor-core TF32 kernels: other products, not a
// summation order. The f16/bf16 and plain f32 products differ from the card's in their last bits at most (docs/same35-r31.md, the decides table).
//
// With the switch (1), a call is "same" when it is a cuBLAS product (kGemm) with f32 A and B and either the handle's math mode allows reduced
// precision (CUBLAS_TF32_TENSOR_OP_MATH or the old CUBLAS_TENSOR_OP_MATH: bit 0, as the shim's own gemm_input_rounding reads it; not under
// CUBLAS_COMPUTE_32F_PEDANTIC) or a reduced-precision f32 compute type (CUBLAS_COMPUTE_32F_FAST_TF32, _FAST_16F, _FAST_16BF), or a cuBLASLt matmul
// with one of those compute types. A "same" call is treated as under VGPU_HOST_GPU_LIBS_SAME: no minimum work (in the
// shim and the runtime), no measured rule, no "old way" while the library warms its kernel or the driver starts. Every other call keeps the defaults.
// VGPU_HOST_GPU_LIBS_SAME=1 still means every call. Read through r28_env (VGPU_HOST_GPU_DEFAULTS=0 turns it off once it is a default).
// What it does not change, as LIBS_SAME: a call made while a stream is captured, the router's CPU policy, ALL's held product without TORCHK.
// No driver in this header (tests/unit/test_turbo_sametf32_r31.cpp).
#pragma once

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r30_libsame.hpp"

namespace vgpu::hostgpu::r31st {

// cublasComputeType_t and cudaDataType values (the header has no CUDA include).
inline constexpr int kFast16F = 74, kFast16BF = 75, kFastTf32 = 77, kPedantic32F = 69, kR32F = 0;
inline constexpr int kKindGemm = 1, kKindLt = 2;   // LibCall::kGemm, LibCall::kLt

inline bool on(const char* (*get)(const char*)) { return r30ls::on_value(r28_env_with("VGPU_HOST_GPU_LIBS_SAME_TF32", get)); }

inline bool fast_compute(int compute) { return compute == kFast16F || compute == kFast16BF || compute == kFastTf32; }

// A cuBLAS product of f32 operands that may run at reduced precision.
inline bool gemm_reduced(int atype, int btype, int compute, int math_mode) {
  return atype == kR32F && btype == kR32F && (fast_compute(compute) || ((math_mode & 1) != 0 && compute != kPedantic32F));
}

// The runtime's call (a LibCall; a template so this header needs no host_gpu_r26_libs.hpp).
template <class Call>
bool call_reduced(const Call& c) {
  if (c.kind == kKindGemm) {
    for (const auto& g : c.gemms)
      if (gemm_reduced(g.atype, g.btype, g.compute, c.math_mode)) return true;
    return false;
  }
  return c.kind == kKindLt && fast_compute(c.lt.compute);
}

}  // namespace vgpu::hostgpu::r31st
