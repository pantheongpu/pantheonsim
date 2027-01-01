// CPU turbo (docs/turbo-cpu.md): kernel-table entries that use the host's own instructions where the exact entries spend many
// instructions on bit-exactness. Enterprise only (turbo/), switched on by `vgpu-enterprise --mode turbo` (VGPU_ENTERPRISE_MODE=turbo),
// read once when the kernel table is chosen (src/simd/simd.cpp). Results may differ from the exact table in the last bits; they may
// never change class (zeros, infinities and NaN stay themselves).
//
// Four workstreams each own one install_* function in their own translation unit (src/simd/lanes_turbo_<name>.cpp); make_turbo
// (lanes_turbo.cpp) copies the table in use and lets each of them replace entries, exactly as make_avx512 does.
#pragma once

#include "vgpu/simd/simd.hpp"

namespace vgpu::simd::turbo {

// What this process may use, from cpuid and from xgetbv (the operating system must have enabled the register state: a virtual machine or
// WSL can show a cpuid bit and still not run the instruction, so no bit here comes from an assumption). Each field implies the ones it
// needs: avx512* imply avx512f and avx2.
//
// AMX is not here on purpose (docs/turbo-cpu.md, "AMX: measured, not built"). No kernel uses it, and asking Linux for the tile state
// (arch_prctl ARCH_REQ_XCOMP_PERM) is not free for the customer's process: once granted, sigaltstack with a stack under about 12 KB fails with
// ENOMEM, so a program with an 8 KB alternate stack would lose it. Turbo therefore never asks (tests/unit/test_turbo_core.cpp holds that).
struct Caps {
  bool fma = false, f16c = false, avx2 = false;
  bool avx512f = false, avx512bw = false, avx512vl = false, avx512dq = false;
  bool avx512bf16 = false, avx512vnni = false, avx512fp16 = false;
};

// How far a kernel may go. Each level includes the ones before: avx2 (FMA, F16C, AVX2), avx512 (F, BW, DQ, VL), bf16 (adds AVX512-BF16,
// AVX512-VNNI and AVX512-FP16 where present).
enum class CpuLevel : int { Avx2 = 0, Avx512 = 1, Bf16 = 2 };

// The highest level the caps reach (Avx2 at the least: a host below AVX2/FMA/F16C has no turbo kernels, every install_* then does nothing).
CpuLevel cpu_level_of(const Caps& c);
// The caps with everything above `l` cleared. A kernel may assume only what the caps it gets say.
Caps limit(const Caps& c, CpuLevel l);
// Parses avx2|avx512|bf16 (the values of VGPU_TURBO_CPU_LEVEL); false for anything else.
bool parse_level(const char* text, CpuLevel& out);
const char* cpu_level_name(CpuLevel l);

// The machine itself, once per process (cpuid and xgetbv only: no system call, nothing about the process changes). Thread safe.
const Caps& detect_hardware();
// What turbo uses: detect_hardware() lowered by VGPU_TURBO_CPU_LEVEL, which can only lower (a value above the hardware, or an
// unknown one, changes nothing). Read once.
const Caps& detect();

// The four hooks. Each replaces entries of `k` it can do better with `caps`, choosing its path once (here, never per call), with an AVX2
// or scalar fallback and a 256-bit sibling of every wide path. lanes_turbo.cpp does nothing for a hook whose file does not exist yet.
void install_tensor(Kernels& k, const Caps& caps);   // lanes_turbo_tensor.cpp: hmma, tile_f32, tile_f32c
void install_half(Kernels& k, const Caps& caps);     // lanes_turbo_half.cpp: packed f16 hfma2_m (f32_to_f16 is already vcvtps2ph in the exact table)
void install_bf16(Kernels& k, const Caps& caps);     // lanes_turbo_bf16.cpp: hfma2_bf_m, the F2FP and F2F entry points (turbo_bf16.hpp)
void install_sfu(Kernels& k, const Caps& caps);      // lanes_turbo_sfu.cpp: mufu (division: vgpu/exec/fchk_turbo.hpp)

// Whether CPU turbo is on: exactly when the vgpu-enterprise wrapper started the process with `--mode turbo` (it checked the license and set
// VGPU_ENTERPRISE_MODE=turbo, which host-GPU offload checks too). There is no other switch; VGPU_TURBO_CPU=0 is an undocumented debug opt-out.
// Read once, here, when the kernel table is chosen. The result-cache key holds VGPU_ENTERPRISE_MODE, so turbo and simple results never mix.
bool cpu_turbo_enabled();
// The rule behind it, on the two values (null when unset).
bool gate_allows(const char* enterprise_mode, const char* debug_opt_out);
// What src/simd/simd.cpp calls: the turbo table for the exact table `exact` when cpu_turbo_enabled() (built on first use and kept, so a run without turbo never
// probes the CPU), else `exact` itself; `exact` too on a host whose F16C conversions fail the engine's own check (simd::f16c_state). Thread safe.
const Kernels& table_for(const Kernels& exact);

// The table to use when turbo is on: `base` (the exact table in use) with the four hooks applied, under `caps` (detect() by default;
// tests and tools/turbo-error pass limit(detect_hardware(), level) to run every target the CPU has).
Kernels make_turbo(const Kernels& base);
Kernels make_turbo(const Kernels& base, const Caps& caps);

}  // namespace vgpu::simd::turbo
