# Real weights: four real Ergo layers and the full Qwen4-35B-A3B, simple and turbo (round 16)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r16-real` (off `r14-ergo-fold`, with `r15-gattn` and `r15-launch` merged: patches 0001 to 0023, 0025, 0026). Scripts: `scripts/r16/`. Raw data: `docs/real-models-data/`.
Earlier pages measured hand-written programs shaped like Ergo with pattern weights (`ergo-proxy.md`, `ergo-moe.md`, `ergo-fp4.md`, `ergo-swa.md`, `ergo-gattn.md`, `ergo-launch.md`).
This page runs **released weights**: part A, four consecutive decoder layers of Amazon's Ergo (the MXFP4 checkpoint); part B, the whole Qwen4-35B-A3B.

"Before" is `origin/main` 9c98e79c (patches up to 0018), "after" is this branch; both built on the rig. No weight file is in this repository.

## Rig and builds

AWS r7i.4xlarge (Xeon Platinum 8488C, 16 vCPU, 128 GiB RAM, 400 GB gp3, us-east-1), **no host GPU**: turbo here is turbo's CPU side (the host-BLAS, direct MXFP4 and direct attention paths), not a card.
CUDA 13.0 toolkit (nvcc 13.0, `compiler.36424714_0`), PyTorch 2.14.1+cu130, transformers main at fbdb715c (5.27.0.dev0), triton 3.8.0, kernels 0.19.1 (`real-models-data/meta/pip-freeze.txt`).
Settings: `VGPU_ENTERPRISE_MODE=simple` or `turbo` (turbo with `VGPU_TC_EXACT=0`), `VGPU_JIT=1 VGPU_JIT_LINK=1 VGPU_JIT_FUSE=1`, `VGPU_THREADS` 1 (pinned to core 2) or 16 (cores 0-15).
Every table is 5 alternating pairs (before-simple, before-turbo, after-simple, after-turbo, the order rotated each pair), one process per run, median with the range.

## Part A: four real Ergo layers

### What was loaded

`Amazon-FMR/Ergo` at revision 6c3135eb (license `amazon-ergo-open-weight-license`; 65 shards, 583 GiB, so the whole model does not fit this rig's disk or memory in any form).
Shard N+2 holds decoder layer N. Downloaded: shards 00006 to 00009 = **layers 4, 5, 6 (local, window 512) and 7 (global)**, 36.2 GiB, sha256 in `real-models-data/meta/ergo_sha256.txt`. Nothing else of the model was fetched except `config.json`.
From the config: 64 layers, hidden 8192, 64 query heads and 8 key/value heads of 128, a layer is global when (index+1) % 4 == 0 and has no rotary embedding, 256 experts with top-8 sigmoid routing plus one shared expert (8192 wide), expert width 4096, ReLU-squared, RMS norms with eps 1e-12, rotary theta 1e6, gated residuals.
Layer 0 is a dense MLP (32768 wide), not a mixture of experts; it is outside the four layers measured.

The layer arithmetic is taken from `ErgoForCausalLM` in transformers main (`modeling_ergo.py`, commit fbdb715c). That class cannot load this checkpoint's experts: they are stored packed (MXFP4) and transformers' only MXFP4 reader is the gpt-oss one. So the packed layout is an assumption, checked like this (`real-models-data/meta/verify_mx.txt`): a packed tensor is U8 `[experts, out, in/2]`, low nibble = even input index, 4 bits = sign + E2M1; a scale tensor is U8 `[experts, out, in/32]`, value 2^(s-127) for 32 consecutive inputs. Decoded that way, rows of three experts correlate 0.990 to 0.995 with the same rows of `Amazon-FMR/Ergo-bf16` (fetched by byte range; that repository stores experts as `[experts, in, out]`), and the BF16 tensors of the two repositories are byte-identical. A wrong nibble order, axis or scale grouping gives a correlation near 0.

### The program

`scripts/r16/ergo_real.cu` (built for sm_100a, profile `nvidia/b200`), tensor list from `scripts/r16/ergo_prep.py`. It uploads the real tensors of the four layers (36.18 GiB on the simulated GPU) and pushes **one decode token** through layers 4 to 7:

- input RMS norm (own kernel), `wqkv` product: cuBLAS `cublasGemmEx` with n = 1, BF16 weights;
- per-head q/k norm and rotary (own kernel; local layers only for rotary), append to the key/value cache;
- attention: cuDNN scaled-dot-product attention, BF16, 64 query heads on 8 key/value heads; local layers see the last 512 positions, the global layer the whole context;
- `wo` product (cuBLAS), branch norm, gated residual;
- router: cuBLAS product with float32 output, top-8 chosen on the host (as `torch.topk` would hand indices back), sigmoid weights;
- 8 routed experts: the MXFP4 dequantize-and-multiply kernel of `turbo/docs/ergo-fp4.md` (`cvt.rn.f16x2.e2m1x2`), up 8192 to 4096, ReLU squared, down 4096 to 8192; shared expert through cuBLAS;
- combine (routed sum scaled by sqrt(8) + shared), expert-output norm, gated residual.

**The input is not a real token.** Embeddings (shard 1) and layers 0 to 3 were not downloaded, so the hidden state entering layer 4 is a fixed pseudo-random float32 vector (unit RMS), and the key/value cache of every layer is filled with fixed pseudo-random BF16 values up to the context length (512 or 32768) before the token runs. The weights are real; the activations they see are not those of a real prompt. Timing does not depend on the values, except through which 8 experts the router picks (all experts have the same size).

### Check against the host in double precision

Run once per setting with `check=1` (`real-models-data/ergo/check.jsonl`), all eight PASS:

- **Stage check**: every stage's device output is recomputed on the host in double precision from that stage's own device inputs. Bound: K x 2^-23 x sum of |terms| plus one unit in the last place of the output type. Worst error/bound over all stages and layers: 0.50 (that is the rounding of the output type itself); MXFP4 products 0.0003, BF16 products 0.40 to 0.43, attention 0.37 to 0.44. The router picks the same 8 experts as the double-precision router in 4 of 4 layers in every setting.
- **Independent chain**: the four layers run end to end on the host in double precision from the same input, without looking at the device. Relative RMS difference of the final hidden state: 1.0e-2 at context 512 (simple), 5.8e-3 and 5.9e-3 (after-turbo). At context 32768 the exact modes pick one other expert than the chain in layer 7, where the 8th and 9th router scores differ by 0.0032 (a near-tie that BF16 rounding of the earlier layers flips); up to that layer the difference is 5.3e-3. This is reported, not hidden: the stage check shows the device's router is right for the device's own input.
- Output hashes: simple, before or after, and before-turbo are **bit-identical** (97e5968054f6bd49 at 512, 95dea32532a6167e at 32768). After-turbo differs in low bits (0d80478fcfee5913, 6a4107afdb257c3f), as `VGPU_TC_EXACT=0` allows, and passes the same checks; at context 32768 its layer-7 near-tie falls the other way than simple's (expert 1 instead of 98).

### Seconds per layer and per 4-layer group

Measured (median of 5; ranges and the split by stage in `real-models-data/ergo/tables.md`, raw lines in `ab.jsonl`):

| threads | context | | before-simple | before-turbo | after-simple | after-turbo | after-turbo vs before-simple |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | one local layer | 9.368 | 9.339 | 9.323 | 2.003 | |
| 1 | 512 | the global layer | 8.975 | 8.950 | 8.960 | 2.004 | |
| 1 | 512 | 4-layer group | 37.08 | 36.97 | 36.91 | 8.014 | 4.63x |
| 1 | 32768 | one local layer | 10.718 | 10.666 | 10.721 | 1.999 | |
| 1 | 32768 | the global layer | 10.478 | 10.440 | 10.472 | 2.041 | |
| 1 | 32768 | 4-layer group | 42.63 | 42.44 | 42.65 | 8.039 | 5.30x |
| 16 | 512 | one local layer | 1.317 | 1.307 | 1.303 | 0.368 | |
| 16 | 512 | the global layer | 1.293 | 1.274 | 1.269 | 0.367 | |
| 16 | 512 | 4-layer group | 5.235 | 5.195 | 5.179 | 1.470 | 3.56x |
| 16 | 32768 | one local layer | 2.611 | 2.653 | 2.604 | 0.364 | |
| 16 | 32768 | the global layer | 2.582 | 2.616 | 2.587 | 0.383 | |
| 16 | 32768 | 4-layer group | 10.43 | 10.58 | 10.41 | 1.476 | 7.06x |

The group time of every run is within 1% of its median in 13 of the 16 cells and within 2.1% in the other three (all at 16 threads, context 32768). Weight upload 9.0 s with the files in the page cache (191 s the first time, from gp3); peak resident memory 74.6 GiB.

What this says:

- **Simple is unchanged** by the branch (within 1%), and turbo on `main` equals simple for this program: `main` has none of the paths these layers need on a machine with no card (they are patches 0019 to 0026).
- **After-turbo is 3.6x to 7.1x faster for the group.** The time is the 8 routed experts: 34.9 s of 37.1 s at one thread in simple, 7.7 s in turbo (4.5x); at 16 threads 3.8 s against 1.15 s (3.3x). cuBLAS products drop 8x at one thread (2.15 s to 0.26 s for the group) and 5x at 16.
- **Attention at a 32768 context**: 5.3 to 5.7 s per group in simple at either thread count, 0.07 to 0.10 s in turbo. In simple the three *local* layers cost 4.0 to 4.3 s of it although they attend to 512 positions: the program hands cuDNN the whole cache with a band mask, as PyTorch does, and simple computes every position before masking; turbo's path (patch 0026) touches only the window. The global layer's attention alone is 1.31 to 1.40 s in simple, 0.030 to 0.061 s in turbo.
- With turbo the group's time does not depend on the context (8.01 against 8.04 s; 1.470 against 1.476 s).

### Tokens per second: a 4-layer extrapolation

**Extrapolated, not measured**: 64 layers taken as 16 x the measured group (decode, one token, batch 1).

| threads | context | before-simple | before-turbo | after-simple | after-turbo |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 0.0017 tok/s (593 s/token) | 0.0017 (592) | 0.0017 (591) | 0.0078 (128) |
| 1 | 32768 | 0.0015 (682) | 0.0015 (679) | 0.0015 (682) | 0.0078 (129) |
| 16 | 512 | 0.0119 (83.8) | 0.0120 (83.1) | 0.0121 (82.9) | 0.0425 (23.5) |
| 16 | 32768 | 0.0060 (166.8) | 0.0059 (169.2) | 0.0060 (166.5) | 0.0423 (23.6) |

What the extrapolation leaves out: the embedding lookup, the final norm and the output projection (shard 1, not downloaded); layer 0, which is a dense 32768-wide MLP and costs differently from an expert layer; the tokenizer and sampling; and any framework overhead, since this is a hand-written program and not PyTorch. It also assumes layers 4 to 7 are typical of the other 15 groups (same shapes by the config; the values differ). The whole model would need 583 GiB of simulated GPU memory; this rig holds four layers.

### The same four layers on the full round-15 fold (patches 0001 to 0029)

The build above ("after") lacks 0024 (GEMV in place and threaded), 0027 (cuBLASLt GEMM), 0028 (PTX fast path) and 0029. `origin/r15-ergo-fold` at bffc61fc stacks all of them; it was built here for the first time, as a third tree ("fold"): **it configures, applies its 25 patches and builds without error** (same cmake line as the other two; `scripts/r16/ergo_fold.sh`). Same program binary, same weights, same method: the check once per setting, then 5 alternating pairs of after-simple, after-turbo, fold-simple, fold-turbo (`real-models-data/ergo-fold/`).

| threads | context | 4-layer group, s (median of 5, range) | after-simple | after-turbo | fold-simple | fold-turbo | fold-turbo vs after-turbo |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | | 37.02 | 7.968 (7.957 to 7.986) | 36.88 | 7.993 (7.959 to 8.002) | 1.00x |
| 1 | 32768 | | 42.52 | 8.042 (8.009 to 8.073) | 42.54 | 8.055 (8.025 to 8.280) | 1.00x |
| 16 | 512 | | 5.219 | 1.488 (1.471 to 1.507) | 5.190 | 1.242 (1.227 to 1.244) | **1.20x** |
| 16 | 32768 | | 10.50 | 1.493 (1.474 to 1.497) | 10.33 | 1.241 (1.238 to 1.254) | **1.20x** |

Per layer at 16 threads: a local layer 0.311 s (0.371 before), the global layer 0.309 s at context 512 and 0.324 s at 32768 (0.372, 0.386).

- **Check**: all eight PASS, with the same figures as before; **fold-turbo's output is bit-identical to after-turbo's** (0d80478fcfee5913, 6a4107afdb257c3f) and fold-simple's to simple's (97e5968054f6bd49, 95dea32532a6167e).
- **16 threads: 1.20x**, all of it from the cuBLAS products (wqkv, wo, router, shared expert): 0.26 s per group before, 0.036 s on the fold (7x; patch 0024 runs them on all threads, they were single-threaded). The 8 routed experts are untouched (1.14 against 1.16 s) and are now 91% of the group.
- **1 thread: no change** (7.99 against 7.97 s). The cuBLAS products are 14% faster (0.225 against 0.258 s per group), which is 0.4% of a group that is 96% experts.
- Simple is unchanged by the fold (within 1.6%).
- 4-layer extrapolation to 64 layers with fold-turbo: 0.0078 tokens/s at 1 thread (128 s per token), **0.0503 tokens/s at 16 threads (19.9 s per token)**, at either context; after-turbo was 0.0420.

What is left is one thing: the MXFP4 expert kernel, 7.7 s per group on one thread and 1.14 s on 16 (a 6.8x thread scaling on 16 vCPUs).

### The same four layers with patch 0030, the direct MXFP4 expert path

`origin/r17-fp4mt` at fa97d3a7 is the fold plus patch 0030 (`turbo/docs/ergo-fp4mt.md` on that branch): in turbo, a launch of the MXFP4 kernel whose first launch per key ran in the simulator and agreed is computed on the host directly. Built here as a fourth tree ("fp4mt"; it configures, applies its 26 patches and builds without error), same program binary and weights, `scripts/r16/ergo_fp4mt.sh`, data `real-models-data/ergo-fp4mt/`. 5 alternating pairs of fold-turbo and fp4mt-turbo at 1 (pinned), 8 and 16 simulator threads.

| threads | context | fold-turbo, s per group | fp4mt-turbo, s per group (median of 5, range) | gain | local layer / global layer, s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 7.976 | **0.440** (0.439 to 0.443) | 18.1x | 0.110 / 0.110 |
| 1 | 32768 | 8.034 | **0.495** (0.493 to 0.497) | 16.2x | 0.110 / 0.166 |
| 8 | 512 | 1.296 | **0.142** (0.137 to 0.143) | 9.1x | 0.035 / 0.035 |
| 8 | 32768 | 1.328 | **0.154** (0.153 to 0.160) | 8.6x | 0.035 / 0.049 |
| 16 | 512 | 1.251 | **0.141** (0.139 to 0.142) | 8.9x | 0.035 / 0.035 |
| 16 | 32768 | 1.249 | **0.153** (0.147 to 0.168) | 8.2x | 0.035 / 0.049 |

Against simple on this rig (37.0, 42.5, 5.2 and 10.4 s): 84x and 86x at one thread, 37x and 68x at 16.

- **The real-weight launches are taken.** One run with `VGPU_TURBO_FP4_TRACE=1` (16 threads, both contexts, 256 expert launches: 2 contexts x 2 passes x 4 layers x 8 experts x 2 products): `direct=254 checked=2 mismatched=0 counters_differ=0 unproven=0 nan_fallback=0 declined=0 screened_out=0` (`trace.log`). Two checked launches fit one per product shape (up and down); the trace does not name them.
- **Every launch checked**: `VGPU_TURBO_FP4_CHECK=all` gives `direct=0 checked=128 mismatched=0 unproven=128` (`check-all.log`). The 128 "unproven" are the program's second pass at each context: it repeats the same token, so the output buffers already hold the identical bytes and a comparison proves nothing (that is what the counter means). Every launch that wrote new values was compared with the simulator: **0 mismatches in 128**.
- **Bit-identical to fold-turbo**: 0d80478fcfee5913 at context 512 and 6a4107afdb257c3f at 32768 in all 30 runs, also with `CHECK=all` and with `VGPU_TURBO_FP4_DIRECT=0`; fp4mt-simple equals simple (97e5968054f6bd49, 95dea32532a6167e). The double-precision check passes for all eight settings with the same figures as before (`check.jsonl`).
- **By stage** (seconds per group, context 512; `tables.md` has both contexts):

| stage | fold-turbo, 1 thread | fp4mt-turbo, 1 thread | fold-turbo, 8 | fp4mt-turbo, 8 | fold-turbo, 16 | fp4mt-turbo, 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 routed experts (MXFP4) | 7.686 | **0.152** (51x) | 1.192 | **0.041** (29x) | 1.143 | **0.037** (31x) |
| cuBLAS products (wqkv, wo, router, shared) | 0.225 | 0.225 | 0.039 | 0.039 | 0.035 | 0.035 |
| q/k norm, rotary, attention | 0.060 | 0.059 | 0.061 | 0.059 | 0.067 | 0.066 |
| combine, norms | 0.004 | 0.004 | 0.003 | 0.003 | 0.002 | 0.002 |

- **What dominates now**: nothing does. At 16 threads the group is attention 47% (0.066 s for q/k norm, rotary and the cuDNN call together, not split further here; it is the same at 1, 8 and 16 threads), experts 26%, cuBLAS products 25%. At one thread it is the cuBLAS products 51%, experts 35%, attention 13%. At context 32768 the global layer's attention adds 0.014 s (16 threads) to 0.056 s (1 thread).
- **8 threads equal 16** (0.142 against 0.141 s).
- **First token against later ones.** The program runs the token once uncounted, then times it. That first pass holds the two simulated-and-checked launches and the one-off plans: 0.707 s at one thread and 0.203 s at 16 for the first context of a process, against 0.440 and 0.141 s for the timed pass. For the second context in the same process (no checked launch left) the first pass is 0.502 and 0.157 s against 0.495 and 0.153 s. So the checked first launches cost about 0.27 s once per process at one thread (0.06 s at 16); fold-turbo's first pass equals its later ones (7.99 against 7.98 s).
- **4-layer extrapolation to 64 layers (16 x the group, not measured)**: 0.142 tokens/s at one thread (7.0 s per token; 0.126 at context 32768), **0.44 tokens/s at 8 or 16 threads (2.3 s per token; 0.41 at context 32768, 2.4 to 2.5 s)**. Fold-turbo was 0.0078 and 0.050. The same things are left out as above (embeddings, output head, layer 0, sampling, framework overhead), and at 2.3 s per token they are no longer negligible by assumption: an output projection over the vocabulary and a real framework's per-layer overhead were not measured.

## Part B: the full Qwen4-35B-A3B

### What the model is

`Qwen/Qwen4-35B-A3B` at revision 849378c8: Apache-2.0, not gated, `Qwen4MoeForConditionalGeneration` (`model_type` `qwen4_moe`, image-text-to-text). The name counts 35B parameters with 3B active per token; the files hold 56.8B (the language model, a 20B n-gram embedding table and a 2B multi-token-prediction head): BF16 105.85 GiB in 33 shards. The publisher's own `Qwen/Qwen4-35B-A3B-FP8` is 56.05 GiB (53.5B parameters as FP8 E4M3 with 128 x 128 block scales, 3.3B as BF16). Text model: 40 layers, hidden 2048, three linear-attention layers (a gated delta rule) then one full-attention layer, repeated; 256 experts, 8 per token, 512 wide; 16 heads on 2 key/value heads; 1,048,576 positions (`real-models-data/meta/qwen_config.json`, `qwen_api.json`).

**The FP8 checkpoint was used**: 55.18 GiB on the simulated GPU, peak resident memory of the process 115.4 GiB of the rig's 128 GiB. BF16 (106 GiB of weights plus the simulator's copy) does not fit.

### (1) PyTorch/transformers on the simulated GPU: it runs, whole

`scripts/r16/qwen_run.py` under `vgpu run --gpu nvidia/rtx-pro-6000 --preload python` (96 GiB Blackwell, sm_120), the way the engine's PyTorch tests run torch; driver `scripts/r16/qwen_ab.py`, `scripts/r16/qwen_run_all.sh`. All 40 layers, the embedding tables and the output head are on the simulated GPU. Fixed prompt "Explain in two sentences why the sky is blue." through the checkpoint's chat template with thinking off (34 prompt tokens), greedy, 8 new tokens. The tokenizer is the repository's plain `tokenizer-compat/` file; no code from the model repository runs.

One thing had to be switched off. With the defaults, transformers fetches Triton kernels from the Hub for the linear-attention layers (`kernels-community/fla`), and Triton compiles one of them for sm_120 to a mixed-precision instruction the simulator's PTX front end rejects (`real-models-data/qwen/probe2-fla-kernel-error.log`):

```
cuModuleLoadData: VirtualGPU error [unsupported-ptx]: unsupported PTX:
  fma.rn.f32.bf16 %r19, %rs1, %rs1, %r18
at line 78 in kernel 'l2norm_fwd_kernel'   (half-precision modifier '.f32')
```

The half-precision arithmetic branch of `engine/src/ptx/parser.cpp` takes `f16`, `f16x2`, `bf16`, `bf16x2` and no form with a float32 result. `engine/` is not edited in this repository, so this is an engine gap to report upstream, not something this round fixed. The runs use `from_pretrained(use_kernels=False)`: the linear-attention layers, the causal convolution and the gated norm then run transformers' own reference PyTorch code ("correct but much slower", says transformers). The FP8 linear layers keep their Triton kernels (`kernels-community/finegrained-fp8`), which the simulator compiles and runs. So the numbers below are the full model, with the slower of its two linear-attention implementations.

Timing: a streamer stamps each new token. Prefill = 34 prompt tokens / seconds to the first new token; decode = the mean gap between the 8 new tokens (7 gaps). Each process first generates 2 uncounted tokens from the same prompt, which takes 434 to 498 s, nearly all of it compilation (Triton to PTX, PTX in the simulator; the Triton disk cache was warm from the second run of a setting on and it changed this little). 16 simulator threads (the default, one per vCPU). 3 alternating pairs; raw lines `real-models-data/qwen/ab.jsonl`, logs `real-models-data/qwen/logs/`.

| median of 3 (range) | before-simple | before-turbo | after-simple | after-turbo |
| --- | ---: | ---: | ---: | ---: |
| prefill, s for the 34 tokens | 146.57 (146.52 to 147.05) | 97.54 (97.35 to 97.55) | 94.49 (93.88 to 94.53) | 94.03 (93.77 to 94.04) |
| **prefill, tokens/s** | **0.232** | **0.349** | **0.360** | **0.362** |
| decode, s per token | 14.006 (13.990 to 14.083) | 14.560 (14.537 to 14.688) | 13.762 (13.691 to 13.789) | 12.005 (11.990 to 12.058) |
| **decode, tokens/s** | **0.0714** | **0.0687** | **0.0727** | **0.0833** |
| prefill against before-simple | 1.00x | 1.50x | 1.55x | 1.56x |
| decode against before-simple | 1.00x | 0.96x | 1.02x | 1.17x |
| load, s | 104 (104 to 149) | 104 (103 to 254) | 98 (97 to 98) | 97 (96 to 97) |
| uncounted first generation, s | 492 | 444 | 437 | 435 |
| text | The sky appears blue because molecules in Earth | same | same | same |
| hash of the 8 ids | 01d6575edd1e50e8 | same | same | same |
| hash of the last step's scores | 43de7fab07c630f4 | 02be19cc5e7296cd | ebab406c1c1b5b34 | efe2b26bd7c54ed0 |

All of this is measured; nothing is extrapolated. Peak resident memory 115.4 GiB (the largest of the 12 runs; the driver does not separate them).

Reading it:

- **All four settings produce the same 8 tokens**: "The sky appears blue because molecules in Earth". The scores differ in low bits between settings (top score of the first step 24.25 to 24.875, in BF16 steps of 0.125) and are bit-identical between the 3 runs of a setting.
- **Decode: turbo is 1.15x simple on this branch** (12.0 against 13.8 s per token) and no gain at all on `main` (14.6 against 14.0). Seven tokens differ by under 1% run to run, so these small differences are real.
- **Prefill: 94 s in after-simple and after-turbo alike**; turbo adds nothing. Before-simple is 147 s.
- The model is a bad case for turbo's CPU paths: 34 tokens through 40 small layers is thousands of short kernel launches (Triton FP8 products of 2048-wide matrices, elementwise PyTorch kernels, the reference linear-attention loop), not a few large library calls. Part A is the opposite case.

#### "Before" and "after" differ in more than the overlay here

`origin/main` carries one engine commit this branch was forked before (#22, "Pull public PantheonSim simple-mode fixes"): on compute capability 12.0 it sums cuBLAS FP16/BF16 GEMM the way the measured card does (`engine/nvidia/src/gemm_tensor_sum.hpp`) instead of on the host. That is the profile used here. So on `nvidia/rtx-pro-6000`, simple mode is **not** bit-identical between the two builds (it is in part A, on sm_100, which #22 does not touch), and the 1.55x between before-simple and after-simple prefill cannot be credited to the branch's patches from this table alone. The control below repeats the run on a profile the engine difference does not touch.

#### Control on `nvidia/h100`, where the two builds' engines agree

Same runs with `--gpu nvidia/h100` (80 GiB, sm_90; `scripts/r16/qwen_control.sh`, `real-models-data/qwen/control-h100/`), 3 alternating pairs, plus this branch's turbo with `VGPU_TC_EXACT=1` (the card's tensor-core sum model kept; 2 runs).

| median of 3 (range) | before-simple | after-simple | before-turbo | after-turbo | after-turbo, `VGPU_TC_EXACT=1` |
| --- | ---: | ---: | ---: | ---: | ---: |
| prefill, s for the 34 tokens | 90.23 (89.85 to 90.74) | 90.38 (90.13 to 91.25) | 43.82 (43.63 to 44.03) | 43.22 (43.21 to 43.46) | 90.41 (90.19 to 90.62) |
| **prefill, tokens/s** | **0.377** | **0.376** | **0.776** | **0.787** | 0.376 |
| decode, s per token | 12.95 (12.86 to 13.11) | 12.95 (12.94 to 13.14) | 6.36 (6.33 to 6.42) | 4.57 (4.51 to 4.60) | 11.23 (11.22 to 11.24) |
| **decode, tokens/s** | **0.0772** | **0.0772** | **0.157** | **0.219** | 0.0891 |
| prefill / decode against before-simple | 1.00x / 1.00x | 1.00x / 1.00x | 2.06x / 2.04x | 2.09x / 2.83x | 1.00x / 1.15x |
| text | The sky appears blue because molecules in Earth | same | Sunlight reaching Earth's atmosphere is scattered | Sunlight entering the atmosphere is scattered by | Sunlight entering the atmosphere is scattered by |
| hash of the last step's scores | 529ee06dcc9e4ff5 | 529ee06dcc9e4ff5 | 3c9f1b8283f5ddcc | aabcb736cf0c12fc | e699256557e5b64f |
| top two scores of the first step ("The", "Sun") | 25.25, 23.625 | 25.25, 23.625 | 24.625, 24.75 | 24.625, 24.75 | 24.125, 24.375 |

- **Simple is bit-identical before and after, and as fast** (90.2 against 90.4 s, 12.95 against 12.95 s). So the simple-mode differences on `nvidia/rtx-pro-6000` above are engine commit #22, not this branch; the branch's patches leave simple alone for this model.
- **On this profile turbo is worth 2.1x in prefill and 2.8x in decode on this branch** (2.0x on `main`; the branch adds 1.39x in decode). Nearly all of the prefill gain and half of the decode gain is `VGPU_TC_EXACT=0`: with the card's tensor-core sum model kept, turbo is 1.00x in prefill and 1.15x in decode. On sm_90 the model's products run tensor-core instructions under the measured sum model; on `nvidia/rtx-pro-6000` with this branch's engine they do not, which is why turbo gains so little there.
- **Turbo changes the generated text on this profile.** The first new token is a near-tie ("The" against "Sun": 1.6 apart in simple, 0.125 the other way in turbo, one BF16 step), turbo's different low bits flip it, and greedy decoding then writes another sentence, equally sensible. This is turbo's documented contract (different bits where it replaces the card's arithmetic), seen on a real model: with greedy decoding a near-tie is enough to change the output. `VGPU_TC_EXACT=1` does not undo it (the flip comes from turbo's CPU-native arithmetic as well), and before-turbo and after-turbo differ from each other from the third token on. Simple mode gives the CPU reference's text on both profiles. Which of the two a real H100 would print was not measured.

### Against PyTorch on the CPU alone

`real-models-data/qwen/cpu-ref.log`: the same script with `--device cpu`, no simulator. PyTorch has no FP8 linear on the CPU, so the weights are dequantized to BF16 at load (`FineGrainedFP8Config(dequantize=True)`); that takes 121.6 GiB of resident memory, which the rig just holds. One run, no warm-up generation.

| | PyTorch on the CPU | simulated GPU, after-turbo | simulated GPU, before-simple |
| --- | ---: | ---: | ---: |
| prefill, tokens/s | 2.92 (11.6 s, first call) | 0.362 | 0.232 |
| decode, tokens/s | 3.10 (0.323 s per token) | 0.0833 | 0.0714 |
| the 8 tokens | The sky appears blue because molecules in Earth | identical | identical |

**The text is the same, token for token**, as all four simulated-GPU settings (same hash of the ids). The scores are close and not equal (top score of the first step 24.125 on the CPU, 24.25 to 24.875 on the simulated GPU): the CPU run multiplies dequantized BF16 weights, the GPU runs multiply FP8 weights with their block scales in Triton kernels, so this is a different arithmetic, not a like-for-like bit comparison.
The simulator is 37x (decode, turbo) to 43x (simple) slower than plain PyTorch on the same 16 vCPUs for this model. That is the cost of interpreting GPU kernels for a model made of many small ones.

### (2) Ollama with a GGUF

A build Ollama accepts exists. Ollama **v0.40.21** (unmodified release binary, the first release that lists this model; the engine's CI pins v0.21.0) and `ggml-org/Qwen4-35B-A3B-GGUF`, Q4_K_M (32.9 GB, architecture `qwen4exp`, 55.5B parameters).
Two obstacles, neither the simulator's: every GGUF repository of this model is split into shards, and Ollama's Hub pull refuses those ("Ollama does not yet support pulling sharded GGUF"). So the three shards were downloaded, joined by `scripts/r16/gguf_merge.py` (what `llama-gguf-split --merge` does; sha256 of the inputs and the result in `real-models-data/qwen/ollama/serve-extract.txt`) and imported with `ollama create`.

`scripts/r16/qwen_ollama.py`, as `engine/tests/e2e/run_ollama.sh` does it: a fresh `ollama serve` per run with the simulator's `libcuda`, `libcudart`, `libcublas`, `libcublasLt` preloaded, profile `nvidia/rtx-pro-6000`. Ollama finds "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 96 GiB, and puts **41 of 41 layers on it** (19.4 GiB on the simulated GPU; 11.2 GiB of embedding tables stay memory-mapped on the host, as llama.cpp does on a card). Same prompt, `/api/chat`, thinking off, temperature 0, 8 tokens, context 4096. One uncounted request ("Hi") loads the model first. llama.cpp then reuses the 13 template tokens the two prompts share, so 21 of the 34 prompt tokens are evaluated in the timed request; the rates below are llama.cpp's own (`prompt eval time`, `eval time` in the server log), not the API's count, which reports all 34. The `cpu` column is Ollama with no simulator and `num_gpu` 0. 2 alternating pairs (`real-models-data/qwen/ollama/`).

| median of 2 (range) | Ollama on the CPU | before-simple | before-turbo | after-simple | after-turbo |
| --- | ---: | ---: | ---: | ---: | ---: |
| prefill, s for 21 tokens | 0.463 | 124.6 (123.7 to 125.6) | 119.5 (118.3 to 120.6) | 121.3 (116.6 to 126.0) | 125.1 (118.9 to 131.3) |
| **prefill, tokens/s** | 45.4 | **0.169** | **0.176** | **0.173** | **0.168** |
| decode, s per token | 0.047 | 22.50 (22.43 to 22.57) | 21.99 (21.80 to 22.18) | 22.20 (21.30 to 23.11) | 22.93 (21.94 to 23.92) |
| **decode, tokens/s** | 21.3 | **0.0444** | **0.0455** | **0.0451** | **0.0437** |
| layers on the GPU | none | 41/41 | 41/41 | 41/41 | 41/41 |
| text | The sky appears blue because molecules in Earth | same | same | same | same |

- **It runs and it is right**: every setting returns the 8 tokens of Ollama's own CPU backend, which are also the 8 tokens PyTorch produces from the FP8 and the BF16 weights.
- **No difference between simple and turbo, or before and after**: the four columns overlap (two runs each, spread up to 10%). llama.cpp's CUDA backend runs its own quantized-matrix kernels; none of them is a call turbo's CPU side replaces.
- Under Ollama the simulated GPU is about 480x slower at decode than Ollama's CPU backend on the same machine (22.5 s against 0.047 s per token), and 1.6x to 1.9x slower than the PyTorch route on the simulator (22 against 12.0 to 14.0 s per token).

## Measured, extrapolated, not tested

Measured:

- Part A: four real Ergo layers (4 to 7), one decode token, seconds per layer and per group, 5 alternating pairs x 4 settings x 2 contexts x 2 thread counts; every stage against double precision. The same again for the round-15 fold against this branch, and for patch 0030 against the fold (also at 8 threads).
- Part B: the whole Qwen4-35B-A3B (FP8) under PyTorch on the simulated GPU, prefill and decode, 3 alternating pairs x 4 settings; the same model as a Q4_K_M GGUF under Ollama.

Extrapolated:

- Ergo tokens/s for 64 layers = 16 x the measured 4-layer group. Nothing else on this page is extrapolated.

Not real:

- Part A's input hidden state and key/value cache are pseudo-random (the layers before layer 4 were not downloaded). Part B uses a real prompt end to end.

Limits and not tested:

- **No real card.** Nothing here was compared with a physical GPU; the references are host double precision (part A), PyTorch on the CPU and Ollama's CPU backend (part B).
- **Ergo**: 4 of 64 layers; no embeddings, no layer 0 to 3, no output head, no real token, no PyTorch (transformers cannot load the packed experts); prefill and batch > 1 not measured; the MXFP4 layout is inferred and verified by correlation against the BF16 repository, not from a specification.
- **Qwen4**: one prompt of 34 tokens, 8 new tokens, greedy; text only (no image through the vision tower); context of tens of tokens, not the model's 1M; the multi-token-prediction head unused. The linear-attention layers ran transformers' reference code because of the `fma.rn.f32.bf16` gap; the Hub's Triton kernels for them were not measured. BF16 checkpoint not run on the simulated GPU (memory).
- **Before against after on `nvidia/rtx-pro-6000`** mixes the branch with engine commit #22 (see the control). The h100 control is the clean comparison for PyTorch.
- **Ollama**: 2 pairs, one quantization (Q4_K_M), Ollama's bundled llama.cpp only (a standalone llama.cpp was not built); the `cpu` column is Ollama's CPU backend, not a card.
- Rates include no kernel compilation (an uncounted generation runs first); a cold first request costs 7 to 8 minutes under PyTorch.
- One machine, no host GPU: turbo with a card (offload) was not measured on either model.
