# Ergo proxy: tokens/s in simple and turbo mode (round 9)

Why: AWS announced Ergo, a 1.1T-parameter mixture-of-experts model (55B active per token, 64 layers, hidden 8192, GQA with 64 query and 8 key/value
heads of dimension 128, local attention with a 512-token window in three of every four layers and global attention in the fourth, 256 routed
experts with sigmoid top-8 routing plus one shared expert, a dense first block, MXFP4 weights, 626 GB). The whole model cannot run on a CPU
simulator. This page measures **scaled-down proxies** and says what that does and does not tell us. **The proxies are not Ergo.**

Raw data: `docs/ergo-proxy-data/`. Scripts: `scripts/ergo-proxy/` (`ollama_bench.py`, `mini_ergo.py`, `run_mini_ergo.sh`).

## Setup

| | |
| --- | --- |
| Host | AWS c7i.4xlarge, Xeon Platinum 8488C (Sapphire Rapids, AVX-512, AMX), 16 vCPU, 30 GB, no GPU (so turbo is "simple plus the tensor-core change and CPU-native arithmetic", `docs/modes.md`) |
| Build | `origin/main` 277bf7b0 of this repository, built with the CI toolchain image (`scripts/toolchain-image.sh cuda13.0`, `scripts/ci-build-engine.sh`) |
| License | test key, `--machines any` (round-9 rig only) |
| Simulated GPU | `nvidia/a10g` for Ollama, `nvidia/rtx5090` for PyTorch (the sm_120 profile PyTorch's wheels carry PTX for, as in `engine/nvidia/tests/e2e/run_pytorch.sh`) |
| Mode switch | `vgpu-enterprise --mode simple|turbo --license <file> run --gpu <gpu> ...`; threads left at the default (one per vCPU), no pinning |
| Ollama | v0.21.0 (the version the engine's CI pins), bundled CUDA 13 backend, simulator shims preloaded exactly as `engine/tests/e2e/run_ollama.sh` does |
| PyTorch | 2.14.1+cu130 |

## 1. Ollama with a small MoE

Models: `granite3.1-moe:1b` (granitemoe: 32 experts, 8 used per token, about 1.3B parameters of which about 0.4B are active; this is the model with
the same top-8 routing as Ergo) and `smollm2:135m` (dense control). Every layer was offloaded to the simulated GPU (`size == size_vram` in `/api/ps`).
Each measurement starts a fresh `ollama serve` under the wrapper, loads the model with an uncounted one-token request, then runs a prefill request
(about 240 tokens for granite, 181 for smollm2, `num_predict=1`) and a decode request (16 tokens for granite; short prompt), both greedy
(temperature 0, top_k 1, seed 1). Rates are Ollama's own `prompt_eval_count / prompt_eval_duration` and `eval_count / eval_duration`. Five runs,
alternating simple, turbo, simple, turbo, ...

Medians (range in brackets), tokens per second:

| Model | | simple | turbo | turbo / simple |
| --- | --- | --- | --- | --- |
| granite3.1-moe:1b | prefill (244 tokens) | 8.17 (7.06 to 8.32) | 8.25 (7.66 to 9.09) | 1.01 (inside the run-to-run spread) |
| granite3.1-moe:1b | decode (16 tokens) | 0.346 (0.270 to 0.361) | 0.343 (0.300 to 0.380) | 0.99 (inside the spread) |
| smollm2:135m (control) | prefill (181 tokens) | 33.2 (30.8 to 33.7) | 48.9 (47.5 to 51.2) | 1.47 |
| smollm2:135m (control) | decode | 1.43 (1.38 to 1.44) | 1.43 (1.38 to 1.44) | 1.00 |

Reading:

* The dense control gets 1.47x faster prefill in turbo and no decode change. **The MoE model gets no measurable change in either phase.** Round 10
  profiled why (section 5): Ollama's `libggml-cuda.so` ships PTX only, so every kernel runs in the PTX engine, which turbo does not change.
* smollm2 decode is only 2 tokens (the model ends its answer after "Once"), so that row is a weak control. Ollama's per-token decode time includes
  fixed per-launch cost.
* Text. smollm2: identical in all ten runs. granite: paired by run number, simple and turbo gave the same 16 tokens in 3 of 5 pairs
  ("Once upon a time, in the vast and mystical realm of Eldoria" in 8 of the 10 runs). Differences: simple run 2 gave "In the vast and mystical realm
  of Eldoria, there lived a", and turbo run 0 gave "... realm of Draconia". **Simple mode also differed from itself** (run 2). That is the
  documented behaviour of several host threads, where blocks meet on an atomic that hands a value back (`docs/modes.md`, "Host threads"): one of
  several correct results. So a text difference between modes cannot be blamed on turbo alone here; `VGPU_THREADS=1` would remove the simple-mode
  variation and was not run. The prefill reply (one token) was the same in all ten runs.
* Model load took about 17 to 18 s (granite) and 3 s (smollm2) in both modes.

## 2. Hand-written mini-Ergo in PyTorch

`scripts/ergo-proxy/mini_ergo.py`: random weights (std 0.02, fp16), RMSNorm, GQA attention with a KV cache, local (sliding window, 32 tokens) attention in
layers 0-2 of every four and global in the fourth, dense SwiGLU first block, then MoE blocks with a sigmoid router, top-8 of 16 experts with the
selected gates renormalised, SwiGLU experts looped over experts with `index_add_`, and one shared expert. Greedy decode of 8 tokens after a prompt, one
token at a time. Three runs per mode, alternating.

| | Config A | Config B |
| --- | --- | --- |
| hidden / layers | 512 / 8 | 1024 / 12 |
| q / kv heads, head dim | 8 / 2, 64 | 16 / 2, 64 |
| experts / top-k / expert ff | 16 / 8 / 256 | 16 / 8 / 512 |
| prompt tokens | 64 | 128 |
| decode tokens/s, simple (median, range) | 7.23 (6.92 to 7.29) | 2.20 (2.19 to 2.24) |
| decode tokens/s, turbo | 7.54 (7.50 to 7.79) | 2.30 (2.26 to 2.31) |
| turbo / simple | 1.04 | 1.04 |
| generated ids | identical in both modes | identical in both modes |
| sha of ids + final logits | simple `f16a3445...`, turbo `942fadd3...` (differ) | simple `39ac49f6...`, turbo `ff2064eb...` (differ) |

So the argmax tokens agree but the final logits are not bit-identical in turbo, as `docs/modes.md` says. (With random weights the generated ids
are degenerate: one id repeated in A, two alternating in B, so "same ids" is a weak check; the logits hash is the real comparison.) The prefill rate
printed by the script (about 55 tokens/s, same in both modes) is the first forward pass and includes one-off start-up work, so it is not reported
as a result. Decode here is dominated by launching many small kernels (a Python loop over 16 experts per layer), so these rates are not proportional to
parameter count.

## 3. Extrapolation to Ergo (estimate, order of magnitude only)

Only the Ollama MoE row is close to a compute-bound workload. By **active parameters only**: granite3.1-moe:1b has about 0.4B active parameters and
decodes at about 0.35 tokens/s on this host; Ergo has 55B active, 137 times more. Scaling the decode rate by that ratio gives about **0.0025 tokens/s,
that is, roughly 400 s per token, in both modes** (turbo showed no gain on the MoE proxy). Bytes per token point the same way: 55B active at MXFP4
(about 0.53 byte per parameter with block scales) is about 29 GB of weights read per token, against about 0.4 GB for granite at its quantisation, a
ratio of the same order. Caveats that make this an estimate and not a prediction: it assumes the simulator's cost scales linearly with active
parameters, it ignores the 64-layer depth, the attention window, long-context KV traffic and the cost of unpacking MXFP4 (granite's quantisation is
not MXFP4), and it ignores that the 626 GB of weights do not fit this host's 30 GB, nor 8 GPUs' worth of device memory in the simulator.
Prefill scales the same way (granite about 8 tokens/s, Ergo estimated near 0.06 tokens/s).

## 4. Kernel coverage for the real Ergo

What Ergo needs, and what the simulator documents or this round tested. "Tested" means a measurement on this page; "documented" means the engine's
own docs claim support and this round did not exercise it on Ergo-shaped data.

| Kernel | Simulator status |
| --- | --- |
| MXFP4 dequantisation GEMM (E2M1 values, UE8M0 scale per 32) | Not tested. Documented: the Blackwell profiles run `mma` with `.kind::f8f6f4` including e2m1, packed `e2m1x2/x4` conversions and arithmetic (`engine/nvidia/docs/blackwell.md`), and cuBLASLt block-scaled matmul for MXFP8 (UE8M0 per 32) and NVFP4 (UE4M3 per 16) (`engine/nvidia/docs/lowprec.md`). **MXFP4 itself (E2M1 with UE8M0 scales) is not named in the cuBLASLt list**, so a library path for it is unconfirmed. A hand-written dequantise-to-bf16 kernel uses ordinary integer and floating-point instructions and should run as any CUDA kernel, but that is an expectation, not a result. |
| Grouped MoE GEMM | Not tested at Ergo scale. cuBLAS grouped batches are documented (`engine/nvidia/docs/libraries.md`), and the `moe_router` workload and PyTorch's MoE backward run. In this round Ollama's expert matmuls (granite) ran correctly and PyTorch's per-expert loop ran, both as many ordinary GEMMs. A fused grouped-GEMM kernel (CUTLASS grouped, Triton) was not run. |
| Sigmoid top-k routing | Tested in the mini-Ergo (`torch.sigmoid`, `torch.topk`, `gather`, `index_add_`, 16 experts top-8), which ran to completion with the same argmax tokens in both modes; Ollama's granite also routes top-8 of 32 experts (its own router, not sigmoid). Not tested at 256 experts. |
| Sliding-window (local) attention with GQA | Tested in the mini-Ergo as a masked softmax-attention in PyTorch (window 32, 8 or 16 query heads over 2 kv heads), not a fused kernel. cuDNN's scaled-dot-product attention documents causal and sliding-window masks and grouped-query heads (`engine/nvidia/docs/libraries.md`, `e2e_dnn_attention`); not run on Ergo's shape (window 512, 64 query / 8 kv heads, head dim 128). |
| RMSNorm, SwiGLU, embedding, KV cache | Ran in the mini-Ergo through PyTorch. |

## 5. Round 10: where the decode time goes, and a fix that speeds both modes

Setup as above, on a c7i.4xlarge with a build of this branch. Method and raw reports: `docs/ergo-proxy-data/round10/` (`step1/FINDINGS.md`, scripts in
`scripts/r10/` and `scripts/ergo-proxy/ollama_profile.py`). `perf record -F 997` sampled only the decode (a `--control` fifo opened the window after the
first token). Shares are shares of CPU samples, not of wall time.

**Ollama granite3.1-moe:1b decode (a10g profile).** 218 CPU-seconds in 15.6 s, that is 14 of 16 vCPUs busy. PTX interpreter 47.5% (turbo) or 49.8% (simple); simulated
memory 42.6% or 39.5% (`BigReaderLock::lock_shared`/`unlock_shared` alone 16%, `find_ordinary_miss` 7.7%); everything else about 10%. No SASS instruction ran
(`VGPU_TIER_STATS` wrote nothing), because `cuobjdump -lptx` lists 126 PTX modules (sm_75 to sm_121) in the library and `-lelf` lists none. Turbo's CPU paths are in
the SASS engine and the cuBLAS shim, so there is nothing for turbo to change here: the 0.99x of round 9 is explained. The cost sits in the PTX engine and its
memory look-ups (`engine/`, not changed here).

**mini-Ergo decode (PyTorch, SASS engine), before the fix.** 2.3 of 16 vCPUs busy: it is launch bound. Per decoded token 1,210 launches, 2.2 blocks and 9.7 warps per
launch on average, 1,548 warp instructions per launch (896 of the launches are cub select kernels from the Python expert loop). Samples: SASS interpreter 38.8% (simple) or
40.3% (turbo), tier handlers 12 to 13%, lane kernels 6 to 8% (turbo's own `hfma2_m_avx512`: 1.0%), host GEMM 8%, Python and libtorch 10%, libc 7.5%, per-launch set-up
and memory 8.5%, waits 1%. The interpreter share came from **18.1% of the decode's warp instructions that the tier did not run**: `LDCU.64` 7.8%, `LDCU` 4.4%,
`IADD.64` 3.5%, `LDCU.128` 1.0%, `S2UR` 0.6%, `BREAK.RELIABLE` 0.6%, plus 2.0% straight-line forms (64-bit `ISETP`, `MOV.64`, `VIMNMX`, `UIADD3.64`). The sm_120 code
that PyTorch's wheels carry loads kernel parameters with `LDCU`; the tier had handlers for the older `ULDC` only.

**The fix** is `turbo/patches/0019-tier-uniform-loads.patch` (not turbo, on in both modes, like 0016 to 0018): `LDCU` (all sizes, indexed or not), `IADD.64` (with `.X` and
carry out), 64-bit `ISETP` (S64 and U64), `MOV.64`, `S2UR` and the plain 32-bit `VIMNMX` become tier forms. `BREAK.RELIABLE`, `UIADD3.64`, the uniform 64-bit compares
and `USEL.64`/`SEL.64` are still the interpreter's (0.9% of the decode's instructions; the tier now runs 99.1%).

Same bits: (1) mini-Ergo's ids-and-logits hash is identical before and after in both modes (the A/B below); (2) 35 whole programs and kernels compiled for sm_120
(`scripts/r6prove/prove.sh` with `ARCH=sm_120 GPU=nvidia/rtx5090`: the 19 `bench_turbo` kernels and 16 programs), in both modes, base against patched build: the hash of
every byte copied to the host and every performance counter are identical in all 70 runs (the size and SHA-256 of each of the 140 output files,
equal for both builds, are in `docs/ergo-proxy-data/round10/step2/prove-sm120/identical.tsv`); (3) `test_tier`
and `test_jit_resid` pass on the patched tree (the form table and the tier-versus-decode checks of `test_tier.cpp` were extended for the new forms). Not done: the
engine's full unit and e2e suites; no new unit test for each handler beyond (2).

A/B, 5 alternating pairs, 8 decoded tokens, median tokens/s (range), same rig, `VGPU_THREADS` default:

| | simple before | simple after | turbo before | turbo after |
| --- | --- | --- | --- | --- |
| config A (hidden 512, 8 layers) | 7.57 (6.99 to 7.81) | 9.37 (9.16 to 9.54), **1.24x** | 8.01 (7.94 to 8.09) | 10.00 (9.79 to 10.21), **1.25x** |
| config B' (hidden 1024, 12 layers, prompt 128) | 2.34 (2.23 to 2.36) | 3.02 (2.97 to 3.02), **1.29x** | 2.47 (2.40 to 2.52) | 3.18 (3.13 to 3.21), **1.29x** |

Config B' uses the arguments `--hidden 1024 --layers 12 --q-heads 16 --kv-heads 2 --head-dim 64 --expert-ff 512 --prompt 128`; the exact round-9 command line of config B
was not kept and its logits hash differs, so B' is a re-run, not the same cell. After the fix turbo is 1.07x (A) and 1.06x (B') over simple, from 1.06x and 1.05x.
The remaining time is launch overhead: `Runner::step_warp` alone is about 10% of the samples, then Python, host GEMM and libc.

**Round-9 tables re-run with the patched build** (5 alternating runs, medians, Ollama's own rates): granite prefill 7.47 simple / 7.55 turbo, decode 0.310 / 0.302
tokens/s; smollm2 prefill 30.96 / 48.07 (1.55x), decode 1.390 / 1.389. They match section 1 within the spread, as expected: those kernels run in the PTX engine,
which the patch does not touch. Raw lines: `docs/ergo-proxy-data/round10/step2/ollama/`. Texts: smollm2 identical in all ten runs; granite turbo identical in five, simple
gave "Eldoria" four times and "Draconia" once (the documented host-thread variation of simple mode).

What this means for a post: on an Ollama-shaped workload (PTX-only kernels) turbo gives nothing and this fix gives nothing; on a PyTorch-shaped workload with SASS for the card
the fix gives about 1.25x to 1.3x in both modes, measured on small proxies of Ergo, not on Ergo. The estimate in section 3 stays an order-of-magnitude estimate and
was not re-derived.

## Limits

* The proxies are small public or hand-written models; none has Ergo's weights, tokenizer, context length, MXFP4 format, 64 layers or 256 experts.
* Random-weight mini-Ergo outputs are meaningless text; only speed and mode-to-mode agreement are measured.
* Turbo on this host had no GPU. With a card, turbo sends kernels to it (`docs/modes.md`) and the numbers would differ.
* One host, one simulated GPU per run, three to five runs per cell, default host threads. Ranges are shown instead of confidence intervals.
* Round 10 added: the profile and A/B above, one host, five pairs. Not run: 256 experts, hidden 8192, MXFP4, long context, `VGPU_THREADS=1`, `--profile`, any card.
