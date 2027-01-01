# Scope: CUDA on AMD GPUs, and ROCm on NVIDIA GPUs

Status: scoping draft, 2026-11-17. Nothing is built. Numbers marked (estimate) are guesses to be replaced by a spike.

## 1. The two directions

| | A. CUDA program on an AMD GPU | B. ROCm/HIP program on an NVIDIA GPU |
|---|---|---|
| Host API | CUDA driver + runtime calls become HIP/HSA calls | HIP/HSA calls become CUDA driver calls |
| Kernel code | PTX (and SASS when no PTX is shipped) becomes AMDGCN | AMDGCN code objects become PTX (fed to the driver JIT) |
| Libraries | cuBLAS, cuFFT, cuSPARSE, cuRAND, cuSOLVER, cuDNN call hipBLAS, rocBLAS, ... | rocBLAS, hipFFT, MIOpen call cuBLAS, cuFFT, cuDNN |
| Hard part | warp 32 vs wave 64 on CDNA; sm_90 features (TMA, wgmma, clusters) | there is no IR in a code object, so it is a binary lifter; scalar unit and EXEC mask |
| Source-level shortcut | none that keeps binaries | HIP headers already compile HIP *source* for NVIDIA (not binaries) |

Both are the same product shape: a **second host-GPU mode**. Today `VGPU_HOST_GPU=turbo` runs a kernel on a real NVIDIA card that matches the simulated profile. The new mode would run it on a card of the *other* vendor, through a translator. Everything else (launch routing, "does it fit" checks, verification, fallback to the simulator) is already there.

## 2. Prior art (so we do not rebuild it blind)

- ZLUDA: CUDA on AMD, PTX to AMD code, now a volunteer project without funding; library coverage incomplete (cuDNN, NCCL, TensorRT missing as of 2026 coverage).
- SCALE (Spectral Compute): CUDA compiler that targets AMD from *source*; needs the source, so it does not run binaries.
- HIPIFY / HIP-on-NVIDIA: source translation only. HIPIFY essentially ignores PTX.
- chipStar: HIP/CUDA source to SPIR-V; not checked this session.

What none of them give, and what we would: a **simulator oracle** to prove each translated kernel against, bit for bit where the semantics are defined, and counters to compare.

## 3. What we already have (from the repo tree)

- **Decoders and executors for every ISA involved:** PTX parser and AST, SASS decoder and engine, AMD GCN/RDNA/CDNA decoders, code-object loader and executor. These are the front halves of both translators.
- **CUDA front end:** driver, runtime and about 15 libraries (`nvidia/src`: cuBLAS, cuBLASLt, cuDNN, cuFFT, cuSPARSE, cuSOLVER, cuRAND, cuTensor, nvJitLink, nvRTC, CUPTI, ...).
- **HIP/ROCm front end:** HIP runtime, HSA, KFD, rocBLAS (built against the shim), ROCm SMI, rocprofiler (`amd/src`).
- **Back-end split:** front ends talk to one runtime (`Device`, memory manager, streams, events, graphs). A new back end is a new implementation behind that line, not a new front end.
- **Existing translation machinery:** closure tiers for SASS and AMD, and a generated-C++ JIT. They decode guest instructions into micro-ops, which is the same step a translator needs.
- **Host-GPU plumbing:** `VGPU_HOST_GPU`, fit checks, `VGPU_HOST_GPU_VERIFY`, `vgpu check` (run on card and simulator, compare).
- **Oracle hardware:** server2 has RX 6800 / RX 6700 XT (gfx1030, wave32); AWS can supply NVIDIA cards. No MI-series card is available to us right now.

## 4. Where the two directions overlap (build once)

1. **A common kernel IR.** Both translators want PTX-ish and AMDGCN-ish input lowered to one SSA form with explicit lane masks, then two emitters (AMDGCN asm, PTX). Direction A uses PTX-in/AMDGCN-out, B uses AMDGCN-in/PTX-out, so the IR, the divergence/mask lowering and the warp/wave mapping are shared.
2. **Warp-and-wave semantics tables.** shfl/ballot/vote/match against DPP/readlane/ballot, `bar.sync` against `s_barrier`, membermask handling. The simulator already encodes both sides' exact behaviour.
3. **Tensor-core mapping.** `mma.sync` fragment layouts against WMMA/MFMA layouts, in both directions. `tile_mma`, `imma_frag`, `mfma_math` already model both.
4. **API forwarding table.** CUDA runtime/driver against HIP is close to 1:1 for the core (memory, streams, events, modules, launch, graphs). One table drives both the A forwarder and the B forwarder.
5. **Library mapping.** cuBLAS/hipBLAS/rocBLAS, cuFFT/hipFFT, cuSPARSE/hipSPARSE, cuRAND/hipRAND, cuSOLVER/hipSOLVER, cuDNN/MIOpen: same shape, same table, reversed.
6. **Verification.** The simulator is the oracle for both. `vgpu check` generalises to "translated kernel on the other vendor's card against the simulator".
7. **Fit check and fallback.** A kernel that does not translate stays on the simulator. This is the turbo rule, and it makes both directions safe to ship incrementally.

Rough split (estimate): about 60% of the work is shared (IR, mask lowering, tables, verification), about 20% is specific to A (PTX features, SASS-only fatbins), about 20% is specific to B (lifting machine code).

## 5. Hard gaps, in order of risk

| Gap | Direction | Notes |
|---|---|---|
| Wave64 on CDNA | A | NVIDIA warps are 32. On gfx9/CDNA a wave carries two warps or half-masked lanes; shuffles and ballots must remap. RDNA (gfx10+) is wave32, so start there (we have RX 6800/6700 XT). |
| Wave64 and EXEC on NVIDIA | B | A wave64 becomes two warps with cross-warp scalar state; scalar registers and EXEC need a representation in PTX. Start with wave32 (RDNA) code objects. |
| sm_90+ features | A | TMA, wgmma, clusters, tcgen05, `cp.async.bulk` have no AMD equivalent; those kernels stay on the simulator. |
| MFMA/WMMA and `mma` | both | Layouts differ; some shapes and types have no counterpart. A subset first. |
| SASS-only binaries (closed cuBLAS/cuDNN kernels) | A | No PTX to translate. Needs a SASS lifter (we have a SASS decoder), or fall back to library forwarding (cuBLAS to rocBLAS), which is the practical route. |
| No IR in code objects | B | Prebuilt ROCm libraries ship final ISA per gfx. Lifting loses structure (loops, types). |
| Memory model and atomics | both | Scope/ordering differences; float atomics order. Same "not bit-exact" caveat as turbo. |
| Texture/surface, dynamic parallelism, printf, device malloc | both | Out of scope for v1; stay simulated. |
| Performance | both | Translated code will not match native. Goal is "runs and matches", not speed, at first. |

## 6. Proposed milestones (each ends with a number we can check)

**M0. Spike, both directions, one kernel (about one round, estimate).**
- A: `vector_add` PTX to AMDGCN for gfx1030, run on the RX 6800 on server2, compare against the simulator.
- B: the same HIP kernel's gfx1030 code object lifted to PTX, run on an A10G, compare against the simulator.
- Exit: both produce identical output; write down what the IR needed.

**M1. API forwarders (A and B), driven by one table.** Exit: the CUDA samples that only use memory, streams, events and launch run on an AMD card; the equivalent HIP set runs on an NVIDIA card.

**M2. Integer and float ALU kernels with control flow and shared memory, wave32 only.** Exit: PolyBench/GPU and a Rodinia subset (we already have the card/simulator runners) pass the self-checks on the other vendor's card.

**M3. Library forwarding.** cuBLAS to rocBLAS (A), rocBLAS to cuBLAS (B), then cuFFT, cuRAND. Exit: PyTorch inference smoke test on both.

**M4. Warp/wave primitives and tensor cores (a subset).** Exit: HeCBench reduced set, a GEMM using `mma`/WMMA.

**M5. Wave64/CDNA (A) and wave64 code objects (B).** Needs MI hardware we do not have; may stay simulated-only.

Verification at every milestone: the same-bits gate against the simulator wherever the semantics are defined; tolerance plus a printed notice elsewhere (same wording as turbo).

## 7. Cost, risks and decisions

- **Hardware:** M0-M4 need only server2 (RDNA2) and AWS NVIDIA cards, both already approved patterns. AMD cards on AWS are RDNA1 (V520) and not useful for gfx1030; server2 is the AMD target.
- **Legal (needs your decision before real work):** (1) NVIDIA's license terms on running CUDA software on non-NVIDIA hardware: one 2026 article claims a restriction, which I could not verify, so a lawyer should read the actual terms. (2) The AMD employment question you already have open: this project is AMD-adjacent in both directions and should be in the same lawyer check. (3) Keep it inside pantheonsim, separate from PantheonGPU.
- **Scope creep:** ZLUDA took years with full-time funding at one point; do not promise coverage. The honest v1 claim is "runs a defined subset and falls back to the simulator for the rest".
- **Value check:** direction A competes with ZLUDA and SCALE; direction B has almost no prior art for binaries, which makes it the more distinctive part but the riskier one.

## 8. Decisions needed from you

1. Run the M0 spike (one round, server2 plus one AWS A10G, under $5)?
2. Legal read first, or spike first and read in parallel?
3. Both directions in the spike, or A first (more prior art, easier) and B after?
