# Memory mapped with cuMemMap on the card (section 25): measurements

One AWS g5.xlarge (A10G, driver 595.112.07, nvcc 13.2, 8 vCPUs), 2026-11-18, simulated profile `nvidia/a10g`, turbo mode. `VMM=0` is the rule before (any mapping keeps every
launch in the simulator), `VMM=1` is `VGPU_HOST_GPU_VMM=1`. `FIT=0` is `VGPU_HOST_GPU_FIT=0` (the size rules decide, as in exact mode). Output is the program's own text/checksum.

## A program with a VMM pool (`vmm_pool.cu`: 16 GiB reserved, 32 MiB mapped a granule at a time, 40 rounds of an integer kernel and a fold, a host read between launches)

| form | wall | launches on the card / kept | output |
|---|---|---|---|
| plain simulator | 26.30 s | 0 / 0 | total=720575998713659392 head=2286278924 171610292 2351908956 237240324 |
| turbo, VMM=0 | 26.34 s | 1 / 80 | identical |
| turbo, VMM=1 | 0.17 s | 81 / 0 | identical |
| turbo, VMM=1, FIT=0 | 1.32 s | 78 / 0 | identical |
| turbo, VMM=0, FIT=0 | 26.30 s | 1 / 80 | identical |

(one run of each; the 150x is the card against the simulator on a loop of 64 multiply-adds a thread over 8 Mi elements, which this rig's simulator takes 0.66 s a round for)

`VGPU_HOST_GPU_VERIFY=1` on the same program (1 Mi elements, 4 rounds): 8 of 8 launches on the card and in the simulator, 8,388,624 words compared including the mapped pool, 0 different, max difference 0.
The existing real-card test `run_host_gpu.sh` (no mapping, the window backing code refactored into `Backing`) still passes: 22 launches on the card in exact mode, 42 in turbo.

## CUDA Samples v13.0 `vectorAddMMAP` (driver API, cuMemMap, a fatbin, one launch)

`Result = PASS` in every form. VMM=0: 0 launches on the card ("virtual memory mappings (cuMemMap) hold device memory the card copy would lack"), 0.15 s. VMM=1: 1 launch on the
card (6.00 MiB pushed, kernel 0.126 ms), 0.16 s (the driver start is the whole run).

## Ollama 0.40.16, SmolLM2-135M (`smollm2:135m`), `cuda_v13` backend, "The capital of France is", 3 greedy tokens, one `ollama serve` under the shims

| form | wall | launches on the card / kept in the simulator | reply |
|---|---|---|---|
| plain simulator | 13.5 s | 0 / 0 | `The capital of` |
| turbo, VMM=0 | 19.2 s | 3 / 2527 | `The capital of` |
| turbo, VMM=1 | 103.2 s (89.8 s in a second run) | 1242 / 1288 | `The capital of` |
| turbo, VMM=1, FIT=0 | 15.2 s | 12 / 2500 | `The capital of` |
| turbo, VMM=0, FIT=0 | 14.4 s | 0 / 2527 | `The capital of` |

The 1,288 launches still kept in VMM=1 are the kernels that read a PTX module variable (`__unnamed_1`, `ksigns_iq2xs`, `kvalues_iq4nl`: section 20). Under `FIT=1` the card
launches alternate with simulator launches, and each change of side pulls back (after a card launch every chunk of every tracked range is the card's, `Residency::card_launched`) and
pushes again (after a simulator launch every chunk is the simulator's, `Residency::sim_launch`) the 370 MiB of live memory: `perf` on the runner shows `Runtime::Impl::pull_chunks`'s
copies and the driver's wait for them as most of the time. Under `FIT=0` the size rules see it: "sim 0.021 ms, card path 32.4 ms, 370.5 MiB" for the same kernels.
