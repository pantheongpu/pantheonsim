# Enterprise turbo changelog (round 12, 2026-11-18)

The public `engine/CHANGELOG.md` is the public engine's and is not edited here (`turbo/README.md`, rules). The bullets below are what
those edits to the public file would have said, one per workstream, in the order the layer applies them. Section numbers are those of
`docs/perf-design/12-host-gpu-turbo.md` in the built tree.

## VMM mappings on the card (section 25; patch 0008)

- **Turbo mode can run kernels while the program has memory mapped with `cuMemMap`** (off by default, `VGPU_HOST_GPU_VMM=1`; section 25 of `docs/perf-design/12-host-gpu-turbo.md`). A plain
  mapping (the only one of its handle, from offset 0, readable and writable, not exported) is part of the card copy, brought back before it is unmapped, and the card is given the window
  range by range while the program holds an address reservation. On an A10G a VMM-pool program goes from 26.3 s to 0.17 s with the same output; Ollama with SmolLM2-135M gains nothing
  (and loses 5x with the size rules off: the side changes move 370 MiB each time), so the default stays the refusal. Exact mode and the simulator's results are unchanged.

## Alternation cost (section 29; patch 0008)

- **Turbo mode stops sending every launch to the card once its launches have alternated between the card and the simulator at a cost** (`VGPU_HOST_GPU_ALT=0` turns it off; section 29 of
  `docs/perf-design/12-host-gpu-turbo.md`). After at least two changes of side that moved 64 MiB in all and 8 MiB each, the size rules decide the launches that follow. On an A10G a program
  that alternates a card kernel and a simulator kernel over 370 MiB of live memory goes from 77.9 s to 0.69 s (plain simulator 0.21 s) and Ollama with SmolLM2-135M and `VGPU_HOST_GPU_VMM=1` from
  92.7 s to 20.6 to 32.9 s (simulator 24.4 s on that rig), with the same output. Exact mode and the simulator's results are unchanged; a change of side still moves all live memory.

## Numerics, card against simulator (section 26; documentation and data only)

- **Turbo versus simulator numerics, one by one** (round 12, section 26 of `docs/perf-design/12-host-gpu-turbo.md`; measured on an A10G). HeCBench `aop`, `bh`, `attention`, `groupnorm` differ from
  the simulator only through the order of atomic operations (the card differs from itself in the same places); `atomicCost` does not differ (the earlier row was a simulator run killed for lack of
  memory); 48 of 48 (function, pass) rows of an instruction probe of `ex2`, `lg2`, `rcp`, `rsqrt`, `sqrt`, `sin`, `cos`, `tanh`, `div` and `fma` match the card bit for bit. No engine change; comparison scripts
  and the card probe in `docs/perf-design/data/numerics/`, CTest `numerics_selftest` and `numerics_mutations`.

## Driver queue count (section 27; patch 0008)

- **Turbo host-GPU mode: the driver's queue count is in the environment only while the driver starts** ([section 27](docs/perf-design/12-host-gpu-turbo.md)). Section 21 set `CUDA_DEVICE_MAX_CONNECTIONS=1` when the library loaded and left it in the process and in every child's environment. A real-GPU program the simulated program started inherited it and ran stream-dependent work slower (an A10G, kernel A, a stream that waits on A, an independent kernel issued last: 250 ms with 1, 200 ms with the driver's own count). Now the driver's start thread sets it before loading the driver and takes it out when `cuInit` has returned (the driver reads it there and nowhere later: the start, context and exit still cost 0.18 s, not 0.27 s); the user's value, an empty one included, is never touched, so `CUDA_DEVICE_MAX_CONNECTIONS=` is the opt-out (documented in `docs/cli.md`). Median wall over 49 programs of PolyBench, Rodinia and HeCBench: -0.0003 s against the old behaviour, +0.069 s against the opt-out; outputs equal; nine CUDA Samples with streams, concurrent kernels and copies unchanged. A child started within the first 0.05 to 0.08 s of the driver's start still inherits 1. Stub step 64, four mutations caught.

## ELECT register-mask form (section 28; patch 0009, the same change as public pull request 703)

- **`elect.sync` found no leader in kernels built with CUDA 12.4** (round 12, ci124). ptxas 12.4 writes `ELECT P0, URZ, ~URZ`, with a uniform-register operand where
  12.8 and 13.0 write `ELECT P0, URZ, PT`; the decoder read it as a predicate that is false, so no thread was elected (`mode=elect sum=0` in the plain simulator). The register
  form is read now and elects the lowest thread of the mask. The host-GPU stub test runs its ELECT, PTX float atomic and (from nvcc 12.4) QMMA steps on every toolchain; its
  float atomic keeps its result so that every nvcc writes `atom`, and a `red.global.add.f32` module pins the float-red class (docs/perf-design/12-host-gpu-turbo.md section 28).
