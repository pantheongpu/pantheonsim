# Round 32 part M1: first real run of the AMD host-card offload (`amdcard`, patch 0110) on an MI350X

Status (2026-12-17 05:45Z): **built, run and measured** on a rented RunPod pod (`turbo-r32-m1`, 1x AMD Instinct MI350X, gfx950,
ROCm 7.2.4 image `rocm/dev-ubuntu-24.04:7.2.4-complete`, 27 CPUs of an EPYC 9755 by cgroup quota, $5.49/h; MI300X had no stock).
This is the plan of `turbo/docs/amdcard-r30.md` (written for server2's RX 6800, never run) on gfx942/gfx950 hardware. Branch `r32-amdcard-run`,
scripts in `scripts/r32-amdcard/pod.sh`, raw data in `docs/r32-amdcard-data/`.

## Answer

* **The design works on CDNA4.** `hipMemAddressReserve` gives the simulator's window at the address asked for (0x2000'0000'0000), for
  64 MiB and for the full 1 TiB, and a hipcc kernel writes the mapped memory correctly (VMM probe: `SAME`, `bad=0 PASS`).
  The registered-host-memory alternative does NOT keep the address (`hipHostGetDevicePointer` returns 0x7f..., `DIFFERENT`): the
  same-address VMM scheme is the only one of the two that works, as the r30 design assumed.
* **One bug, fixed** (below): real HIP aborts the process when `hipModuleGetGlobal` is asked for a kernel descriptor symbol. Before the fix
  every card launch crashed; after it every launch of all 15 programs went to the card (`kept={}`, `launches_sim=0`), no refusals.
* **It pays only for big kernels.** The card path costs a fixed ~0.14 s to start (dlmopen of real HIP + VMM window) plus the
  write-through copy of every live allocation both ways on every launch. The simulator on 27 cores is fast enough that at the r30
  sizes it is 3x-14x **faster** than the card path. The card wins from tiled SGEMM 1024 (1.19x) / rocBLAS sgemm 2048 (1.50x) up, and
  by **36x at SGEMM 4096** (16.9 s -> 0.47 s) and 3.9x at rocBLAS sgemm 4096. vadd 64M loses (0.49x): 3.8 GiB copied for 5 trivial launches.
* **Exactness**: the hand-written kernels (vadd, tiled SGEMM 512-4096, stencil) are bit-identical card vs simulator (verify:
  `different=0`). rocBLAS sgemm on gfx950 is **not**: every output word differs slightly (rbgemm2048: 12,582,912 of 12,582,912 C words,
  max_rel 2.9e-6), and at n=1024 236,763 words are outside the default tolerance (max_rel 2.1e-4). Transcendental kernels differ too
  (rope_fast max_rel 0.026, 5,988 words outside; gelu_tanh 180 outside). Both pass the programs' own CPU-reference checks. This is a
  simple-mode fidelity finding for the simulated MI350X (rocBLAS gfx950 kernels and v_exp/v_sin-class approximations), for the exact-mode
  oracle work (part M4 does this for MI300X), not an amdcard bug: the card result is the hardware's.

## Measurements

Wall seconds of the whole process (`vgpu run --preload --gpu amd/mi350x <prog>`), median (min-max) of 3 reps, VGPU_THREADS=32.
Rows: `native` = the same binary on the MI350X through real ROCm; `sim_simple` = simulator, no turbo; `sim_turbo` = card-less turbo
(`VGPU_ENTERPRISE_MODE=turbo`, 0090 defaults); `sim_turbo_aa` = the same again (A/A control); `turbo_defaults0` = turbo with
`VGPU_HOST_GPU_DEFAULTS=0` (control); `turbo_amdcard` = turbo + `VGPU_HOST_GPU_AMD=1`; `amdcard_verify` = + `VGPU_HOST_GPU_AMD_VERIFY=1`
(card and simulator both run; simulator result kept). sim/card = sim_turbo / turbo_amdcard. Simulated profile `amd/mi350x` (gfx950), so
the hipcc code object (built `--offload-arch=gfx950`) is the card's own processor. Every run printed PASS (program self-check).

### Size sweep (where the card pays)

| program | native | sim_simple | sim_turbo | sim_turbo_aa | turbo_defaults0 | turbo_amdcard | amdcard_verify | sim/card |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vadd64m | 0.358 (0.354-0.363) | 0.615 (0.601-0.627) | 0.632 (0.619-0.652) | 0.626 (0.607-0.645) | 0.616 (0.595-0.643) | 1.277 (1.267-1.290) | 2.500 (2.490-2.644) | 0.49x |
| gemm1024 | 0.273 (0.253-0.294) | 0.326 (0.320-0.328) | 0.318 (0.314-0.326) | 0.317 (0.316-0.317) | 0.321 (0.302-0.366) | 0.268 (0.267-0.277) | 0.585 (0.574-0.605) | 1.19x |
| gemm2048 | 0.264 (0.263-0.265) | 2.168 (2.124-2.171) | 2.157 (2.141-2.167) | 2.164 (2.130-2.190) | 2.174 (2.157-2.190) | 0.292 (0.292-0.298) | 2.644 (2.621-2.709) | 7.39x |
| gemm4096 | 0.318 (0.313-0.319) | 16.668 (16.655-16.762) | 16.873 (16.704-16.929) | 17.297 (16.761-17.446) | 16.821 (16.696-17.112) | 0.468 (0.462-0.476) | 18.130 (17.846-18.573) | 36.05x |
| rbgemm1024 | 0.316 (0.305-0.330) | 0.136 (0.135-0.142) | 0.138 (0.136-0.157) | 0.137 (0.137-0.146) | 0.136 (0.135-0.137) | 0.436 (0.433-0.438) | 0.672 (0.665-0.684) | 0.32x |
| rbgemm2048 | 0.311 (0.307-0.321) | 0.702 (0.683-0.707) | 0.707 (0.691-0.715) | 0.701 (0.677-0.707) | 0.685 (0.684-0.743) | 0.471 (0.466-0.474) | 1.257 (1.257-1.261) | 1.50x |
| rbgemm4096 | 0.345 (0.344-0.345) | 2.327 (2.293-2.352) | 2.375 (2.313-2.398) | 2.356 (2.311-2.385) | 2.384 (2.350-2.435) | 0.614 (0.609-0.623) | 3.307 (3.301-3.341) | 3.87x |

A/A: sim_turbo vs sim_turbo_aa medians agree within 2.5% on every row (worst gemm4096 16.87 vs 17.30 s).
The DEFAULTS=0 control is within noise of sim_turbo everywhere (no 0090 switch touches the AMD path).

### r30 plan sizes (start-cost bound)

| program | native | sim_simple | sim_turbo | sim_turbo_aa | turbo_defaults0 | turbo_amdcard | amdcard_verify | sim/card |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vadd | 0.254 (0.254-0.287) | 0.146 (0.145-0.150) | 0.151 (0.151-0.151) | 0.146 (0.141-0.153) | 0.145 (0.138-0.147) | 0.485 (0.477-0.485) | 0.867 (0.859-0.943) | 0.31x |
| gemm512 | 0.257 (0.256-0.264) | 0.094 (0.094-0.103) | 0.098 (0.093-0.101) | 0.097 (0.091-0.097) | 0.093 (0.091-0.093) | 0.250 (0.245-0.258) | 0.349 (0.348-0.373) | 0.39x |
| rbgemm512 | 0.304 (0.303-0.324) | 0.081 (0.078-0.085) | 0.081 (0.081-0.086) | 0.080 (0.078-0.083) | 0.082 (0.080-0.086) | 0.429 (0.422-0.431) | 0.564 (0.558-0.570) | 0.19x |
| stencil | 0.278 (0.278-0.278) | 0.022 (0.022-0.022) | 0.018 (0.018-0.018) | 0.018 (0.018-0.018) | 0.017 (0.017-0.017) | 0.253 (0.253-0.253) | 0.267 (0.267-0.267) | 0.07x |
| softmax | 0.277 (0.277-0.277) | 0.053 (0.053-0.053) | 0.054 (0.054-0.054) | 0.048 (0.048-0.048) | 0.053 (0.053-0.053) | 0.260 (0.260-0.260) | 0.315 (0.315-0.315) | 0.21x |
| rope_fast | 0.252 (0.252-0.252) | 0.034 (0.034-0.034) | 0.030 (0.030-0.030) | 0.030 (0.030-0.030) | 0.030 (0.030-0.030) | 0.277 (0.277-0.277) | 0.359 (0.359-0.359) | 0.11x |
| kernel_sums | 0.257 (0.257-0.257) | 0.020 (0.020-0.020) | 0.019 (0.019-0.019) | 0.019 (0.019-0.019) | 0.019 (0.019-0.019) | 0.250 (0.250-0.250) | 0.275 (0.275-0.275) | 0.08x |
| gelu_tanh | 0.252 (0.252-0.252) | 0.031 (0.031-0.031) | 0.029 (0.029-0.029) | 0.031 (0.031-0.031) | 0.031 (0.031-0.031) | 0.262 (0.262-0.262) | 0.320 (0.320-0.320) | 0.11x |

The HIP set (stencil..gelu_tanh) ran 1 rep (ranges are single values). Every row of every program: `launches_card` = all launches, 
`kept={}`.

### Verify, per program (card vs simulator, default tolerance)

| program | words compared | different | outside tol | max_rel |
| --- | --- | --- | --- | --- |
| vadd (4M x20) | 253,056,860 | 0 | 0 | 0 |
| vadd64m | 1,006,982,615 | 0 | 0 | 0 |
| gemm512 / 1024 / 2048 / 4096 | 2.6M / 9.6M / 38.0M / 151.2M | 0 | 0 | 0 |
| stencil | 4,021,020 | 0 | 0 | 0 |
| softmax | 8,528,886 | 582,118 | 0 | 0 (max_abs 2.8e-9) |
| kernel_sums | 83,403 | 924 | 0 | 2.9e-7 (max_abs 4.9e-4) |
| gelu_tanh | 8,668,588 | 45,052 | 180 | 6.5e-4 |
| rope_fast | 17,057,132 | 4,898,432 | 5,988 | 0.0255 |
| rbgemm512 | 127,607,499 | 742,488 | 10,764 | 1.45e-5 |
| rbgemm1024 | 134,685,387 | 3,097,773 | 236,763 | 2.1e-4 |
| rbgemm2048 | 162,996,939 | 12,582,912 | 0 | 2.9e-6 |
| rbgemm4096 | 276,243,147 | 50,331,648 | 0 | 1.4e-6 |

(rocBLAS allocates ~480 MiB of workspace, which write-through copies every launch: pushed_mib 487-1054 per run.)

## The bug fixed: kernel descriptors are not module variables

The engine's code-object parser (`engine/amd/src/codeobject.cpp`) lists every `STT_OBJECT` in a loaded section as a `GlobalVar`,
which includes each kernel's descriptor `<kernel>.kd` in `.rodata`. `module_on_card` asked the real HIP for each with
`hipModuleGetGlobal`; ROCm 7.2.4's CLR does not return an error for a descriptor, it aborts the process:
`hip_global.cpp:70 : Cannot create GlobalVar Obj for symbol: _Z4vaddPKfS0_Pfi.kd` (core dump). Fix (overlay only, no engine edit):
`vgpu::amdcard::kernel_descriptor(name)` in `turbo/files/include/vgpu/amdcard_r30.hpp`, and `module_on_card` skips those names
(`turbo/files/amd/src/amdcard_r30.inc`). Also `generic_covers` now knows `gfx9-4-generic` (gfx940/941/942/950; the MI350X advertises it).
Unit test `test_turbo_amdcard_r30` gained `kernel_descriptors_are_not_variables` and `cdna_processor_and_gfx9_4_generic`: 9/9 pass on
the pod. `turbo/tools/check.sh` passes (615 files).

## Recommendation

Keep `VGPU_HOST_GPU_AMD` **off by default** (it is). It is now proven correct (bit-identical on the hand-written kernels, no refusals,
no amdgpu/KFD faults) but it loses below roughly 1-2 GFLOP per launch, because of write-through. The next step that would make it a
default candidate is the NVIDIA path's resident chunk tracking (copy only what changed), plus a per-launch size gate (send a launch
only when its estimated simulator time exceeds the copy + launch cost), which together would turn the r30-size losses into ties.
Also: drop rocBLAS's untouched workspace from write-through (a range never written by the host since the last pull needs no push).

## Not tested

MI300X (gfx942; no stock; part M4 covers it), Ollama-ROCm, multi-GPU/peers, hipGetSymbolAddress pointers, programs whose code object
is not for the card (the `arch` refusal path), the 140-file proof and the full stub suite (only the AMD ctest subset ran, see below),
the RX 6800 of the original plan.

## Proofs run on the pod

* `test_turbo_amdcard_r30`: 9/9 pass (2 new tests).
* `turbo/tools/check.sh`: "turbo layer reproduces public resolved (615 files checked)".
* Full engine build with tests (839 steps, 63 s at -j32), then `ctest -R "amd|turbo_amdcard"`: 371/374 pass, 39 skipped (PyTorch,
  vLLM, RVS, hipSPARSELt: not installed). The 3 failures do not involve this change and come from the pod, not the code: `amd_rocprofv3`
  (`unshare: Operation not permitted` in the container), `amd_tools` (compares VirtualGPU's rocminfo with the real ROCm 7.2.4 rocminfo
  on a machine that has a real card), `amd_hiprtc_cache` (ROCm 7.2.4's own libhiprtc fails the test programs with HIPRTC_ERROR_COMPILATION).
* No amdgpu/KFD fault in dmesg during any run.

Cost: pod up 05:14-05:41Z (~27 min, ~$2.45 of the $12 cap); destroyed after the tree and data were deleted from it.
