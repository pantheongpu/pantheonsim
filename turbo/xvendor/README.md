# xvendor: CUDA on AMD GPUs and ROCm/HIP on NVIDIA GPUs

Status: research prototype, imported 2026-11-18 from a spike run on 2026-11-17. Nothing here is wired into
`vgpu-enterprise` yet. Scope and milestones: `turbo/docs/xvendor-scope.md`.

| Directory | What it is |
| --- | --- |
| `cuda-on-amd/` | PTX to gfx1030 (wave32) translator (`ptx2gcn.py`, `ptxtrans/`: PTX to LLVM IR, then ROCm `opt`/`llc`/`ld.lld`), a `libcudart.so.13` / `libcuda.so.1` shim over HIP (`shim/`), a `libcublas.so.13` / `libcublasLt.so.13` shim over hipBLAS/rocBLAS, the direction-neutral forwarding tables (`table/`), tests and every recorded result. |
| `rocm-on-nvidia/` | gfx1030 code-object lifter to PTX (`amd2ptx/`) and a `libamdhip64.so.7` shim over the CUDA driver API (`shim/`). |

## What was measured (on one RX 6800 and one A10G; the A10G was the oracle)

- CUDA on AMD: 23/23 card tests, 74 warp-primitive cases, 19 PolyBench/Rodinia programs byte-identical to the A10G
  (the exception, `srad_v2`, has its own out-of-bounds read); approximate math functions (`rcp`, `rsqrt`, `sqrt`, `ex2`, `lg2`, `sin`, `cos`,
  `tanh`, `div`) bit-identical on all 2^32 inputs through a port of the engine's MUFU model; f16/bf16, device `printf`,
  static-cudart binaries, cuBLAS/cublasLt (integer-valued inputs bit-identical; random fp32 is not).
- ROCm on NVIDIA: all PolyBench and the Rodinia set identical to the RX 6800; HeCBench 56 of 129 built programs identical,
  median kernel time 1.08 times nvcc's.
- Software `mma` (Ampere tf32 m16n8k8, f16 m16n8k16) matched the real tensor core on 2.4 million operations; it is a
  spike (`cuda-on-amd/mma/`), not wired into the translator.

Per-round write-ups: `cuda-on-amd/{DESIGN,INTEGRATION,INTEGRATION2,INTEGRATION3,M1,M1b,M3_BLAS}.md`, `rocm-on-nvidia/DESIGN.md`.

## What is NOT validated

- The combined `cuda-on-amd/` tree is a merge of three validated branches (integration, static cudart, cuBLAS) plus one
  conflict resolution (`cuLibraryGetKernel` translates per kernel). It was re-run on cards on 2026-11-18 (fresh A10G,
  RX 6800, ROCm 7.2) and showed no regression: 23/23 card tests, 74/74 warp-primitive matrix cases, 11/11 M1 and 17/17
  M1b programs byte-identical to the A10G, the cuBLAS gate passed (368 strict cases, 0 failures), 61/61 math-function
  sweeps, 44/46 PolyBench/Rodinia runs (`srad_v2` and `srad_v2_out` differ because the benchmark reads out of bounds).
  Not re-run: the `mma` spike, and the un-poisoned benchmark pass. Known gaps: `cudaMemcpyToSymbol` through the static
  runtime returns `cudaErrorNotSupported` (`cuLibraryGetGlobal` is not wired), and the static `partial` test now reports
  `%gridid` as the reason it stays unsupported.
- Wave64 / CDNA is untested (no MI hardware). Only gfx1030 was used.
- One reference NVIDIA card (A10G, sm_86), one nvcc (13.2), one ROCm (7.2). Hopper and Blackwell behaviour is unmeasured.
- 309 of the forwarded cuBLAS functions have never been called by a test.
- Direction B lifts 129 of the HeCBench programs that built; 25 differ and 39 fail to lift (the list is in `rocm-on-nvidia/data/hec_final_report.txt`).

## Provenance and licences

- `cuda-on-amd/ptxtrans/mufu_tables.inc` is a copy of `engine/include/vgpu/exec/mufu_tables.inc` (Apache-2.0, same
  owner); `ptxtrans/mufu.py` is a port of `engine/include/vgpu/exec/mufu_model.hpp`. `tests/check_xvendor_sync.sh` fails if
  the copy drifts.
- The integrity-hash algorithm for the static CUDA runtime's internal tables (`shim/xv_dark_hash.hpp`) is ported from
  ZLUDA's open-source `dark_api` and validated against the real driver. **Check ZLUDA's licence and add its
  attribution before this code is distributed to anyone.**
- No third-party benchmark sources or generated PTX are committed (`scripts/ptx_corpus/` and `bench/` hold build scripts).
- The scripts assume the lab layout (an AMD host reachable over SSH, an NVIDIA host for the oracle); edit the host
  variables at the top of the scripts before use.
- Safety rules the prototype kept on the AMD card: no `ds_*_b96` / `ds_*dwordx3` ever (it wedged an RX 6700 XT once), every
  memory-family instruction must already appear in hipcc's own output for similar code (`results/vocab_hipcc.txt`),
  every launch under `flock` and `timeout -s KILL`.
