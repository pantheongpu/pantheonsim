# Status and limitations

This is what runs today and what does not. [TODO.md](../TODO.md) has the long list of gaps. It is older than some of the code, so check an entry against the tree before relying on it.

## What does not work

- **No timing.** It models what a GPU computes, not how long it takes. `%clock` and `%clock64` count the block's instructions, one each, so a kernel that busy-waits on one for N cycles runs about N instructions: a wait of about a second reaches the default step budget (1,073,741,824 per warp, and some twenty seconds of host time), and `--max-steps 0` (or `VGPU_MAX_STEPS=0`) lifts it for longer ones. `%globaltimer` counts the same, plus 64 for every read of it (a read of the timer is slow on a card, and a spin on it would otherwise cost one instruction per ns): a wait of N ns is about N / 68 passes of a four-instruction loop, so a two-second wait is some 125 million instructions, and one has to last about seventeen seconds to reach the budget. The 64 is a modelled latency, not a measurement.
- **Launches are synchronous.** A kernel runs to completion inside the launch call. `cudaLaunchHostFunc` and the driver's `cuLaunchHostFunc` queue their function on a per-stream worker thread, so queries behind it report `cudaErrorNotReady` (`CUDA_ERROR_NOT_READY`) and a host function that waits on the caller does not hang (runtime copies, fills and launches issued behind it are queued after it, [#634](https://github.com/pantheongpu/pantheonsim/issues/634)), and an event recorded behind a kernel is complete at once ([#487](https://github.com/pantheongpu/pantheonsim/issues/487), [#523](https://github.com/pantheongpu/pantheonsim/issues/523)).
- **Bugs in v0.2.0, fixed in v0.2.1.** `shfl.sync` returned 0 for a lane of the mask that was still in a long loop, and reported nothing ([#488](https://github.com/pantheongpu/pantheonsim/issues/488)); a kernel that read another simulated GPU's memory failed with `cudaErrorIllegalAddress` after `cudaDeviceEnablePeerAccess` ([#598](https://github.com/pantheongpu/pantheonsim/issues/598)). Use v0.2.1 or later.
- Apart from these, unsupported instructions and API calls fail with an error that names them (for example `ld.param::entry`, which jax 0.12 kernels use, [#589](https://github.com/pantheongpu/pantheonsim/issues/589)).
- **Shared cudart only.** Build CUDA programs with `nvcc -cudart shared`. Hosting a static cudart needs NVIDIA's undocumented driver export tables ([TODO.md](../TODO.md), "Next milestones"). CuPy links it statically: its pip wheels do not run, but a source build made with [scripts/build-cupy.sh](../scripts/build-cupy.sh) does ([nvidia/docs/jit.md](../nvidia/docs/jit.md#cupy)).
- **Not supported:** OptiX; NVIDIA's Nsight Systems and Nsight Compute (`vgpu ncu` is our own `ncu`, and `nsys` collects no CUDA data); NVDEC for MPEG-1, MPEG-4, VC-1, VP8, VP9 and AV1.
- **Smaller gaps.** The `wmma` fragment layout is the Turing-and-later one, measured on an RTX 3060 (Volta was not measured; [ARCHITECTURE.md](../ARCHITECTURE.md), D8). Branch reconvergence is min-PC, so irreducible control flow is not handled.

## GPU profiles

There are 49 (`vgpu list-gpus`): 39 NVIDIA and 10 AMD. Fifteen NVIDIA profiles and three AMD profiles were read from a physical card (`verified: true`). The other 31 come from public documents and nothing in them was measured, but for the V100's tensor-core sum (`nvidia/v100` is `verified: false`: a Tesla V100 was run for its wmma numerics only). Rubin (`vr200`) and Thor carry placeholder PCI ids because NVIDIA has published none. Each profile's header says where its values came from.

- Verified NVIDIA: T4, A10, A10G, A100 (`a100` and `a100-sxm4-40gb`), H100, H100 PCIe, L4, L40S, RTX 3060, RTX 3080 Ti, GH200, RTX PRO 6000 Server Edition, RTX PRO 4500.
- Verified AMD: MI325X, RX 6800, RX 6700 XT.
- **"512 conformance values"** means 256 values printed by `nvidia/tests/conformance/ptx_semantics.cu` plus 256 by `control_flow.cu`, run on a card and on the simulator and diffed (`nvidia/tools/verify-profile.sh`). It is a per-card check of NVIDIA profiles only. The card references committed to the tree are `nvidia/tests/data/card/l40s/` and `nvidia/tests/data/card/rtx-pro-6000-server/`; for the earlier cards the result is recorded in [nvidia/docs/profiles.md](../nvidia/docs/profiles.md) and [docs/history/TODO-done.md](history/TODO-done.md) and the reference files were not kept. The other docs link here instead of restating the list. `tests/lint/check_profile_counts.py` checks the counts on this page against the profile files.
- Not verified: the rest, including H200, B300, GB200, RTX 4090, RTX 5090, MI250X, MI300X, MI350X, MI455X, RX 6900 XT, RX 7900 XTX and RX 9070 XT.

Details: [nvidia/docs/profiles.md](../nvidia/docs/profiles.md), [amd/README.md](../amd/README.md).

## NVIDIA and CUDA

Programs built by `nvcc` from CUDA 12 or 13 run. Kernels execute from SASS when the binary has it (sm_75 to sm_120a) and from PTX otherwise; `VGPU_SASS=0` forces PTX ([sass.md](../nvidia/docs/sass.md)). The PTX subset is large, with tensor-core, TMA and Hopper `wgmma` instructions. It is checked against CuTe and CUTLASS unit tests.

- Driver and runtime APIs, under the real sonames: contexts, memory, modules, streams, events, graphs, memory pools, `cuMem*`, multi-GPU. Every function in `cuda.h` and `cuda_runtime_api.h` is exported; unimplemented ones return "not supported". See [driver-api.md](driver-api.md) and [devices.md](../nvidia/docs/devices.md).
- Memory is sparse, so a simulated H200 reports 141 GB on a smaller host. Out-of-bounds, use-after-free, double-free and misaligned accesses are reported ([config.md](config.md)).
- Libraries: cuBLAS, cuBLASLt, cuDNN, cuFFT, cuRAND, cuSPARSE, cuSPARSELt, cuSOLVER, cuTENSOR, cuTensorNet, cuStateVec, cuDSS, NCCL, NVRTC, NPP, nvJPEG, nvJitLink, nvFatbin, cuFile, nvCOMP, NVSHMEM, NVENC and NVDEC. Where a physical GPU was available they were compared with NVIDIA's own; see [libraries.md](../nvidia/docs/libraries.md).
- PyTorch's CUDA 13 build runs, unmodified, under `vgpu run --preload` (without it, PyTorch loads NVIDIA's own CUDA runtime, which finds no driver). Its 12 whole-model checks were run on seven profiles and compared with the CPU. Numba and Triton run ([pytorch.md](../nvidia/docs/pytorch.md), [jit.md](../nvidia/docs/jit.md)).
- NVML, `nvidia-smi`, `lspci`, a PCI register model, and CUPTI's Activity and Callback APIs ([telemetry.md](telemetry.md), [registers.md](registers.md), [cupti.md](../nvidia/docs/cupti.md)).

## AMD and ROCm

`hipcc` programs from ROCm 6.4, 7.0, 7.1, 7.2 (and its point releases to 7.2.4), 7.14.0, 7.14.1, 10.0.0, 10.1.0 and 10.2.0 (the new release stream, installed by apt, pip or tarball; [docs/rocm-newer-releases.md](rocm-newer-releases.md) says what was measured for each) run on the simulator's own HIP and HSA runtimes. Supported targets are gfx90a, gfx942, gfx950, gfx1250, gfx1030, gfx1031, gfx1100 and gfx1201. rocBLAS, hipBLASLt, MIOpen, RCCL, PyTorch for ROCm, `rocprofv3`, `rocm-smi` and `amd-smi` run. rocBLAS passes 162,807 float and double tests of its own quick suite. See [amd/README.md](../amd/README.md) and [rocprofiler.md](../amd/docs/rocprofiler.md).

HIPK/kpack device code is supported and requires `librocm_kpack.so.0`.

## Open work

The main items are static cudart, asynchronous streams and host functions (#487), the `shfl.sync` wait (#488), and reading more profiles from physical cards. The full list is in [TODO.md](../TODO.md).
