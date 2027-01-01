# Round 30 part L: turbo GPU offload of simulated AMD (HIP) programs to a real AMD card (`amdcard`, patch 0110)

Status (2026-12-14 02:00Z): **designed and written, NOT built and NOT measured.** server2 is the only machine with AMD cards, and
it was never idle between 13:55Z and 02:00Z. Every 5-minute check found at least one GitHub Actions runner job. These were pantheonsim
CI jobs: two `ci/jobs.sh --check ollama-amd` jobs that only slept from about 16:40Z to 20:00Z, then engine builds and ASan and Ollama jobs.
The round's rule allows server2 only when no runner job runs and the 1-minute load is below 3, and main confirmed it: no running beside a
job and no pausing the runners. So nothing was compiled or run there. The source tree was copied and later deleted, and `~/r30-amdcard`
no longer exists on server2. The section "Measurement plan" lists exactly what runs once the box is idle. The scripts that do it are in
`turbo/files/tools/amdcard-r30/` (`stage1.sh` and `stage2.sh` run the whole plan unattended, each step behind the idle gate).

Restack (branch `r30-extras`): the patch was written on `r29-fold` and now sits on the whole stack through 0109 (and 0111, which touches no
AMD file). It applies there unchanged; `apply.sh` and `check.sh` pass. Its unit test `test_turbo_amdcard_r30` is in the CPU turbo test list of
`.github/workflows/turbo.yml`, so CI is the first compiler of the header, the test and (through the engine build) `amdcard_r30.inc`.

## The question

Turbo's GPU offload (`VGPU_HOST_GPU=turbo`) sends simulated NVIDIA kernels to a real NVIDIA card through the CUDA driver API.
The engine also simulates AMD GPUs: its HIP shim (`engine/amd/src/hip_api.cpp`, libamdhip64) runs the program's own GCN/RDNA code object
in the interpreter. Nothing sent an AMD program's kernels to a real AMD card. server2 has an RX 6800 (gfx1030) and an RX 6700 XT
(gfx1031), with ROCm 7.2. Can turbo offload a simulated HIP program's kernels to one of them, and does it pay?

## What an AMD host path needs, and what this part chose

Modelled on the NVIDIA path's first form (write-through, `turbo/files/src/runtime/host_gpu.cpp`, header comment):

| Need | NVIDIA path | AMD path (this part) |
| --- | --- | --- |
| The real runtime beside the shim | `dlopen` of libcuda with `RTLD_DEEPBIND`, or a `dlmopen` namespace (libs) | `dlmopen(LM_ID_NEWLM)`: libc first, then ROCm's librocprofiler-register, libhsa-runtime64, libamd_comgr and libamdhip64 **by path** (`$VGPU_HOST_GPU_AMD_ROCM`, `$ROCM_PATH` or `/opt/rocm`, `/lib/`). The shim owns the names libamdhip64 and libhsa-runtime64 in the program's namespace. Loading them by path into the new namespace means libamdhip64's `DT_NEEDED` finds the real libhsa-runtime64 already loaded, not the shim through `LD_LIBRARY_PATH`. The real HSA runtime then opens `/dev/kfd` and sysfs through its own libc, which the shim does not interpose. |
| The code | the module's cubin (or PTX) | the program's own code object: the bytes the shim loaded (kept in `report_loaded`/`load_module` while the switch is on), passed to the real `hipModuleLoadData`, kernels found by their metadata name with `hipModuleGetFunction`. **Never translated**: only a code object for the card's own processor runs as it is, or a generic target that covers it (`gfx10-3-generic` covers gfx1030..1036). A program built for gfx942 (MI300X) cannot run on an RX 6800, and neither can gfx1030 code on the RX 6700 XT (gfx1031). |
| Pointers | the simulator's device window is reserved on the card at the same virtual address (`cuMemAddressReserve`) | the same with HIP's virtual memory calls: `hipMemAddressReserve(&p, 1 TiB, 0, va_base, 0)`, which must return `va_base` (0x2000'0000'0000 for device 0). If it returns another address the card is not used, because a kernel's pointers (in arguments, and in memory) are the simulator's addresses. The part in use is backed by 2 MiB granules (`hipMemCreate` + `hipMemMap` + `hipMemSetAccess`), zeroed when first mapped. |
| Residency | write-through first, then resident (chunks tracked) | write-through only: every live allocation (`MemoryManager::live_ranges`) is copied to the card at its address before the launch, and copied back after it. Into a whole copy first, so a failed copy leaves the simulator's memory as it was. |
| Module variables | constant banks copied | each `__device__` variable: the simulator's (`Module::globals + offset`) is copied to the card module's (`hipModuleGetGlobal`) before the launch, and back after it. A variable the card's module lacks refuses the module. |
| Arguments | the cubin's parameter buffer | the program's own argument bytes (`LaunchJob::args`, up to the end of the last non-hidden argument), through `HIP_LAUNCH_PARAM_BUFFER_POINTER`. The card's HIP fills the hidden arguments (block counts, group sizes, dynamic LDS) itself. |
| Launch and sync | `cuLaunchKernel`, context sync | `hipModuleLaunchKernel` on the null stream, then `hipDeviceSynchronize`, from the stream's own worker thread. `hipSetDevice` is called first each time, because HIP's current device is per thread. All card work is under one mutex. |
| Verify | by tolerance (`host_gpu_tol.hpp`) | `VGPU_HOST_GPU_AMD_VERIFY=1`: the card runs the launch on the pushed copy and its result is pulled aside. Then the simulator runs it as usual, and every live range is compared word by word with `compare_words`, using the same `VGPU_HOST_GPU_RTOL`/`ATOL`/`TOL_TYPE` as the NVIDIA path. The simulator's result is the one kept. A summary line at exit gives the totals. |

### What stays in the simulator, and why (`Refusal`, `vgpu/amdcard_r30.hpp`)

| Reason (`kept={...}` name) | Why |
| --- | --- |
| `arch` | the code object is not for the card's processor (see above) |
| `hsa_packet` | an HSA AQL packet (its kernarg segment is the caller's, hidden arguments and all) |
| `cooperative` | grid barrier; the shim's own `mg_info` block is simulator memory |
| `hostcall` | device printf or hostcall (`hidden_hostcall_buffer`, `hidden_printf_buffer`): the buffer is the shim's, and the card's HIP would print through its own |
| `heap` | device malloc (`hidden_heap_v1`) |
| `multigrid` | `hidden_multigrid_sync_arg` |
| `grid_items` | `hipExtModuleLaunchKernel` grid that is not whole work-groups (whole ones go to the card) |
| `peers` | peer access enabled (another device's window) |
| `linked` | a `hipLinkComplete` module (its kernels are other modules') |
| `host_memory` | the device has host-mapped memory (managed or registered buffers live outside the window), or a live range lies outside the window |
| `profiler` | a rocprofiler is attached: it is told what the simulator counted |
| `no_image` | the module was loaded before the switch could keep its bytes |
| `card_load` | the card's HIP did not load the module or find the kernel (for example a variable it lacks) |
| `memory` | the card cannot back the window up to the highest live address (free memory minus 256 MiB) |
| `card_error` | the card's HIP failed to start, copy or launch; the launch runs in the simulator with its memory untouched |

## Switches (all off unless set)

| Switch | Effect |
| --- | --- |
| `VGPU_HOST_GPU_AMD=1` | the path. Read with `getenv`, **not** through `r28_env`, so `VGPU_HOST_GPU_DEFAULTS` never turns it on. Only when `VGPU_ENTERPRISE_MODE=turbo` (the `vgpu-enterprise --mode turbo` gate of patch 0002). Otherwise it says so and stays off. |
| `VGPU_HOST_GPU_AMD_VERIFY=1` | the card and the simulator on every eligible launch; compare by tolerance |
| `VGPU_HOST_GPU_AMD_DEVICE=<n>` | the card's HIP ordinal. Default: the first whose processor runs the simulated profile's code (`gcn_arch_full`) |
| `VGPU_HOST_GPU_AMD_ROCM=<dir>` | ROCm's root (default `$ROCM_PATH`, then `/opt/rocm`) |
| `VGPU_HOST_GPU_LOG=1` | a line per launch (card, or the reason it stayed) |

## Files

| File | What |
| --- | --- |
| `turbo/patches/0110-amdcard.patch` | `amd/src/hip_api.cpp`: two includes, `note_image` in `report_loaded` and in `load_module` (the ELF itself where the image was an offload bundle), `#include "amdcard_r30.inc"` before `run_launch`, `if (amdcard_r30::before(job)) return hipSuccess;` after the trace line, and `amdcard_r30::after(job)` after `vgpu::amd::execute`. When the switch is off, each hook is one read of a static bool. |
| `turbo/files/amd/src/amdcard_r30.inc` | the card side (loading, start, window, mapping, module cache, push/launch/pull, verify, summary) |
| `turbo/files/include/vgpu/amdcard_r30.hpp` | the rules that need no card: `isa_runs_on`, `shape_refusal`, `explicit_bytes`, `granule_end`, `switch_on` |
| `turbo/files/tests/unit/test_turbo_amdcard_r30.cpp` | unit test of the header (picked up by the `test_turbo_*.cpp` glob of patch 0003). Not built yet. |
| `turbo/files/tools/amdcard-r30/` | the server2 scripts (below) and the test programs |

## Measurement plan (what runs once server2 is idle)

All on server2, under `~/r30-amdcard` (removed at the end). Every step first waits for `idle.sh`: no `Runner.Worker` with a child process,
and 1-minute load below 3. The build runs at `-j4` under `nice -n 10`. After each step, dmesg is checked for amdgpu or KFD faults, and a
fault stops everything. Kernels are launched only through HIP's normal calls, with code objects that hipcc built.

1. **Health** (`stage1.sh`): hipcc vadd for gfx1030 and gfx1031, run on HIP devices 0 (RX 6800) and 1 (RX 6700 XT).
2. **Feasibility probe** (`vmmprobe.cpp`, normal HIP calls only): `hipDeviceAttributeVirtualMemoryManagementSupported`, the granularity,
   `hipMemAddressReserve` at 0x2000'0000'0000 (64 MiB, then 1 TiB), whether the address returned is the one asked for, and a kernel that
   writes the mapped memory and is read back. It also tests the other way: host memory mapped at that address and registered
   (`hipHostRegister`, is `hipHostGetDevicePointer` the same address?). **This decides the design.** If HIP does not give the window at
   the asked address, the same-address scheme cannot work on this stack. The fallback would be a host-mapped simulator window (a change
   to the public engine's memory manager), and the doc would end there.
3. **Engine build** of `origin/r29-fold` (0cba0d48) with the layer applied (`build-engine.sh`, target `vgpu_cli`).
4. **Decides** (`stage2.sh` -> `decides.sh`, 3 reps, each rep after an idle check), on the `amd/rx6800` profile with `VGPU_THREADS=8`.
   Programs built for gfx1030, so the same binary runs native and simulated: vadd (4M x 20), a tiled SGEMM 512 (x3), rocBLAS sgemm 512 (x3),
   and the round-6 HIP set (stencil, softmax, rope_fast, kernel_sums, gelu_tanh) at reduced sizes. Rows: native on the RX 6800, simulated
   simple, simulated turbo card-less (`VGPU_ENTERPRISE_MODE=turbo`), and an A/A row (turbo again). The number that decides is
   simulated-time / native-time per program, plus the share of launches that would be eligible (the logged refusals).
5. If it pays: build with patch 0110, run the test of step 4 with the rows turbo AMD card (`ROW_AMD=1`) and verify (`ROW_VERIFY=1`),
   then the proofs: `test_turbo_amdcard_r30`, the AMD unit tests and `test_amd_*` stand-ins, the 140-file proof, and `turbo/tools/check.sh`.
   Ollama-ROCm with smollm2:135m (`ollama` is installed on server2) comes last, if time allows.

## Expected (an estimate, not measured)

The round-6 rig numbers (`turbo/docs/turbo-amd.md`) put the simulator at seconds for work a card does in milliseconds. Every program in step 4
should therefore be hundreds to thousands of times slower simulated than native. For these sizes the write-through copy (tens of MiB over
PCIe 4.0, a few ms each way) is small next to that. So the path should pay wherever step 2 succeeds and the program's launches are not
refused. rocBLAS kernels are expected to qualify: plain module launches with whole work-groups, and no printf. That is a prediction for
step 4 to confirm or refute.

## Known limits of the draft (to check when it is built)

* A pointer to a module variable stored in device memory (the address from `hipGetSymbolAddress`) points into the simulator's copy of the
  module image, which the card does not use. Verify mode would show it as a difference. No program in the plan does this.
* Write-through copies all live memory both ways on every launch. A program with GiBs of buffers and many small launches would need the
  NVIDIA path's resident chunk tracking. That is not built here.
* The process exit runs the real HIP's exit handlers in its namespace. The NVIDIA path needed `settle_start` for a similar race, and this
  path has not been run yet.

## Recommendation

Keep `VGPU_HOST_GPU_AMD` off (it is off by default) until steps 2 to 5 have run on server2.
