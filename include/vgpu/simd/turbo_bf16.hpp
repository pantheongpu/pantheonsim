// CPU turbo, bf16 and conversions: the entry points the SASS executor calls (patches/0005-cpu-turbo-bf16.patch, 0007-cpu-turbo-cvt.patch) for the instructions
// that are not a slot of simd::Kernels. They are null until install_bf16 (src/simd/lanes_turbo_bf16.cpp) sets them, which only the
// turbo kernel table does (--mode turbo, a host with AVX2 + FMA + F16C): a null pointer is the exact code.
// Set when the library loads (the first turbo table), before any kernel runs; a later install of the same caps writes nothing.
#pragma once

#include <cstdint>

namespace vgpu::simd::turbo {

// F2FP.PACK_AB for 32 lanes: r[l] = (convert(a[l]) << 16) | convert(b[l]) in f16 (bf16 false) or bf16, to nearest even; `relu` first
// sends a negative value or -0 to +0 (a NaN stays one). Bit for bit what the interpreter's own loop gives, except that on a host with
// AVX512-BF16 a bf16 NaN keeps its payload (the class is the same: the interpreter writes 0x7fff).
using F2fpPackFn = void (*)(uint32_t* r, const uint32_t* a, const uint32_t* b, bool bf16, bool relu);
// F2F from f32 to f16 or bf16 for 32 lanes: r[l] = convert(x[l]) in the low half (the high half 0), `mods` bit 0 |x| and bit 1 -x first,
// in the instruction's rounding mode `rnd` (0 nearest even, 1 .RM toward -inf, 2 .RP toward +inf, 3 .RZ toward zero). A NaN is 0x7fff.
// Bit for bit the interpreter's own loop in every mode.
using F2fNarrowFn = void (*)(uint32_t* r, const uint32_t* x, unsigned mods, bool bf16, unsigned rnd);
// F2F from f16 to f32 for 32 lanes: r[l] = the half `part` (0 low, 1 high) of x[l] as an f32, then `mods` (bit 0 |x|, bit 1 -x). Every
// half is an f32, so there is no rounding; a NaN is 0x7fffffff. Bit for bit the interpreter's own loop.
using F2fWidenFn = void (*)(uint32_t* r, const uint32_t* x, unsigned part, unsigned mods);

// Hidden: libcuda and libcudart both contain these objects, and each sets its own copy (tests/lint/check_odr_globals.py).
extern F2fpPackFn f2fp_pack __attribute__((visibility("hidden")));
extern F2fNarrowFn f2f_narrow32 __attribute__((visibility("hidden")));
extern F2fWidenFn f2f_widen16 __attribute__((visibility("hidden")));

}  // namespace vgpu::simd::turbo
