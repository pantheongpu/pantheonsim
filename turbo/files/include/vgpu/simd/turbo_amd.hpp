// CPU turbo for the AMD engine (docs/turbo-amd.md): v_exp_f32, v_log_f32, v_sin_f32 and v_cos_f32 on the host's vector unit. Simple mode
// computes them a lane at a time with libm (exp2f, log2f, and sin and cos through a double), 64 calls for a wave; here they run on the
// special-function kernels the turbo table already has for the NVIDIA engine's MUFU (src/simd/lanes_turbo_sfu.cpp: the same functions, with the
// angle in turns as these instructions count it). No kernel is added: this file's code is the adapter (src/simd/lanes_turbo_amd.cpp).
//
// What the adapter keeps of simple mode, bit for bit: every lane whose turbo result would be a zero, an infinity or a NaN (so also a result
// below the smallest normal number, which the kernels flush), and for the sine and cosine every lane with an angle above 256 turns (the range
// the ISA guides give; the kernels are held to their error bound there, not beyond). Those lanes are computed by the exact kernel the caller
// hands in. The others are within kAmdUlp of simple mode's result (tools/turbo-error, cases amd.*).
#pragma once

#include <cstdint>

#include "vgpu/simd/simd.hpp"

namespace vgpu::simd::turbo {

// The function, numbered as the MUFU sub-operation whose turbo kernel computes it (mufu_model.hpp: OpCos, OpSin, OpEx2, OpLg2).
enum class AmdFn : unsigned { Cos = 0, Sin = 1, Exp = 2, Log = 3 };
inline constexpr unsigned kAmdFns = 4;
// The bound, in units of the last place of simple mode's result.
inline constexpr double kAmdUlp = 4;

// A lane kernel of the AMD tier (amd/src/gcn_tier.cpp, K3): n results from n operands; the one-operand functions read `a` only.
using AmdK3 = void (*)(uint32_t* r, const uint32_t* a, const uint32_t* b, const uint32_t* c, unsigned n);

// r[0..n) = fn(a[0..n)) on `mufu` (the Kernels::mufu of a turbo table), n a multiple of 32, r not a. The lanes described above are `exact`'s.
void amd_f32(AmdFn fn, void (*mufu)(unsigned kind, uint32_t* r, const uint32_t* a), AmdK3 exact, uint32_t* r, const uint32_t* a, unsigned n);

// What the AMD tier asks when it decodes one of the four instructions: the kernel to run in place of `exact`, or null to keep `exact` (CPU
// turbo is off, the lane kernels are the baseline ones, the CPU has no turbo kernels, or VGPU_MUFU_EXACT is set). Decided once per process; the
// answer for a given (fn, exact) never changes. Thread safe.
AmdK3 amd_f32_kernel(AmdFn fn, AmdK3 exact);
// Whether `k` is a kernel amd_f32_kernel returned (tests: is turbo really what the tier runs).
bool amd_is_turbo_kernel(AmdK3 k);

}  // namespace vgpu::simd::turbo
