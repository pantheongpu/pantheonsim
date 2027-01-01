# The final stack, measured as one (round 18, part 1)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r18-combined` (off `origin/r15-ergo-fold` at `48eb98f2`, turbo patches 0001 to 0035; **no patch of its own**, measurement only). Scripts: `scripts/r18/`
(and the earlier rounds' drivers they call, unchanged). Raw data: `docs/final-stack-data/`. Every number below comes from **one build of each tree on one
machine**, and every number traces to a raw file named next to it.

- **main** = `9c98e79c` (`origin/main` before PR #23: turbo patches 0001 to 0018). The "before" of `turbo/docs/real-models.md`.
- **final** = `48eb98f2` (`r15-ergo-fold`, patches 0001 to 0035: the stack PR #23 merged, plus round 17's fold). The final stack.

## Rig and builds

AWS r7i.4xlarge `i-0xxxxxxxxxxxxxxxx` (us-east-1): Xeon Platinum 8488C (Sapphire Rapids, AVX-512), 16 vCPU = 8 cores x 2 threads, 123 GiB, 400 GB gp3,
Ubuntu 24.04.5, **no GPU**. Turbo here is turbo's CPU side (host BLAS, the direct MXFP4 path, direct attention, the host copy and PTX-kernel paths), not a card.
CUDA 13.0 toolkit from NVIDIA's apt repository (nvcc `cuda_13.0.r13.0/compiler.36424714_0`, the r16 compiler), g++ 13.3.
Both trees: `git archive` of the commit, `cmake -B build -DVGPU_LTO=OFF` (Release), `build/engine-build` configured and built directly with `-j16`
(`vgpu_cli` and every shim except `vgpucupti` and `vgpunccl`), then the wrapper (`scripts/r18/build.sh`). **Both built with no change**; the final tree's
patches 0001 to 0035 applied without error.

## Part a: real Ergo layers 4 to 7

What is loaded and what is not is exactly `turbo/docs/real-models.md` part A: `Amazon-FMR/Ergo` revision 6c3135eb, shards 00006 to 00009 (layers 4, 5, 6 local,
layer 7 global) and `config.json`, fetched from Hugging Face; **sha256 identical to `docs/real-models-data/meta/ergo_sha256.txt`** for all five files
(`final-stack-data/ergo/ergo_sha256.txt`). `scripts/r16/ergo_prep.py` gave the same 108-tensor manifest and gate statistics as round 16.
Program `scripts/r16/ergo_real.cu`, unchanged, built once here (`nvcc -gencode arch=compute_100a,code=sm_100a`, sha256 in `final-stack-data/ergo/bin-sha.txt`)
and run against either build's shims; profile `nvidia/b200`; driver `scripts/r16/ergo_ab.py`; run script `scripts/r18/ergo_all.sh`. One decode token through
the four layers; the input hidden state and the key/value cache are pseudo-random (the layers before layer 4 are not in the program), the weights are real.

Method: 5 alternating pairs (every setting once per pair, order rotated each pair), one process per (setting, thread count), 1 simulator thread pinned to
vCPU 2, 8 on vCPUs 0-7 (one per core), 16 on 0-15; `VGPU_JIT=1 VGPU_JIT_LINK=1 VGPU_JIT_FUSE=1`, turbo with `VGPU_TC_EXACT=0`; `final-turbo-aa` is the same
build and mode run a second time (the A/A control). Median of 5 with the range; all 150 runs passed (`final-stack-data/ergo/ab.jsonl`, `ab.log`, tables with
every cell in `tables.md`).

### Seconds per 4-layer group (one decode token)

| threads | context | main simple | main turbo | final simple | **final turbo** | final turbo, A/A | final turbo vs main simple |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 32.55 (32.27 to 32.57) | 32.37 (32.19 to 33.35) | 32.70 (32.64 to 32.96) | **0.403** (0.400 to 0.405) | 0.403 (0.401 to 0.432) | **80.8x** |
| 1 | 32768 | 37.49 (37.16 to 37.56) | 37.41 (37.16 to 39.23) | 37.72 (37.52 to 38.11) | **0.447** (0.445 to 0.453) | 0.447 (0.444 to 0.459) | **84.0x** |
| 8 | 512 | 5.328 (5.292 to 5.489) | 5.310 (5.255 to 5.426) | 5.361 (5.246 to 5.429) | **0.119** (0.115 to 0.124) | 0.118 (0.117 to 0.123) | **44.9x** |
| 8 | 32768 | 9.898 (9.804 to 10.22) | 9.968 (9.791 to 10.19) | 9.922 (9.821 to 10.21) | **0.134** (0.131 to 0.136) | 0.133 (0.130 to 0.136) | **73.9x** |
| 16 | 512 | 4.551 (4.489 to 4.662) | 4.564 (4.511 to 4.641) | 4.541 (4.460 to 4.609) | **0.117** (0.116 to 0.125) | 0.114 (0.113 to 0.122) | **38.8x** |
| 16 | 32768 | 9.127 (9.060 to 9.657) | 9.073 (9.020 to 9.341) | 9.111 (8.915 to 9.206) | **0.133** (0.128 to 0.135) | 0.132 (0.128 to 0.134) | **68.5x** |

Per layer, final turbo: a local layer 0.101 s at one thread and 0.029 to 0.030 s at 8 or 16; the global layer 0.100 s (context 512) and 0.145 s (32768)
at one thread, 0.029 and 0.044 s at 8 or 16 (`tables.md`).

- **Main turbo equals simple** for this program (within 1%): main has none of the paths these layers use on a machine without a card.
- **Simple is unchanged by the final stack**: final simple against main simple is 0.99x to 1.00x in every cell, and the output is **bit-identical**
  (`97e5968054f6bd49` at context 512, `95dea32532a6167e` at 32768, in all 60 simple runs of either build; the same hashes as round 16).
- **The A/A control** differs from final turbo by 0.0% to 2.9% (median against median), so differences under about 3% between cells are not resolved.
- **8 threads equal 16** for final turbo (0.119 against 0.117 s; 0.134 against 0.133 s): the second hardware thread of a core adds nothing.
- Final turbo's output is `0d80478fcfee5913` (512) and `6a4107afdb257c3f` (32768) in all 30 runs: the bits round 16 recorded for turbo after patch 0021 and
  for fp4mt-turbo (patch 0030); the patches since have not changed this program's bits.

### Where the group's time goes (median seconds per group, summed over the 4 layers; `tables.md` has every cell)

| stage | main simple, 1 thread | final turbo, 1 | main simple, 16 | final turbo, 16 |
| --- | ---: | ---: | ---: | ---: |
| 8 routed experts (MXFP4 kernel) | 30.57 | **0.131** | 3.272 | **0.030** |
| cuBLAS products: input norm + wqkv | 0.594 | 0.064 | 0.377 | 0.009 |
| cuBLAS products: wo + norm + gate | 0.451 | 0.052 | 0.286 | 0.008 |
| cuBLAS products: router + shared expert | 0.879 | 0.106 | 0.561 | 0.016 |
| q/k norm, rotary, attention (cuDNN), context 512 | 0.051 | 0.045 | 0.053 | 0.053 |
| q/k norm, rotary, attention (cuDNN), context 32768 | 4.964 | 0.089 | 4.658 | 0.062 |
| combine, norms | 0.004 | 0.003 | 0.002 | 0.002 |

At one thread, context 512, final turbo's group is the routed experts 33%, the cuBLAS products 55%, attention 11%. At 16 threads: experts 26%, cuBLAS products
29%, attention 45% (at context 32768 attention is 47%, of which the global layer is 0.028 s). Nothing dominates any more; the largest single part at 16 threads
is the q/k-norm-rotary-attention step, which is the same 0.05 s at 1, 8 and 16 threads at context 512.

### The checks

- **Double precision** (`check=1`, one run per setting at 16 threads, `final-stack-data/ergo/check.jsonl`, `check.log`): **all 8 PASS**. Worst stage
  error over its bound 0.50 in every setting (the rounding of the output type); MXFP4 products 0.0003, BF16 products 0.40 to 0.43, attention 0.37 to 0.44;
  the router picks the same 8 experts as the double-precision router in 4 of 4 layers everywhere. Independent double-precision chain: relative RMS difference
  1.04e-2 (simple, context 512), 5.8e-3 / 5.9e-3 (final turbo); at context 32768 the simple builds take another expert than the chain in layer 7 (the 8th and 9th
  scores 0.0032 apart, the near-tie round 16 reported), 5.3e-3 up to there. These are round 16's figures, to the digit.
- **The MXFP4 path's own counts** (`VGPU_TURBO_FP4_TRACE=1`, one run, 16 threads, both contexts: 256 expert launches; `final-stack-data/ergo/trace.log`):
  `direct=254 checked=2 mismatched=0 counters_differ=0 unproven=0 nan_fallback=0 declined=0 screened_out=0 direct_s=0.078`. Every launch of the real weights but
  the first per product shape (which the simulator runs and the path checks) is taken.
- First pass of a process (uncounted in the table; median `warm_s` in `ab.jsonl`): final turbo 0.664 s at one thread and 0.177 s at 16 for the first context
  (it holds the two checked launches and the one-off plans), 0.455 and 0.138 s for the second context; main simple's first pass equals its timed pass.

### Tokens per second: the 4-layer extrapolation (extrapolated, not measured)

64 layers taken as 16 x the measured group, decode, one token, batch 1:

| threads | context | main simple | main turbo | final simple | **final turbo** |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 0.0019 tok/s (521 s/token) | 0.0019 (518) | 0.0019 (523) | **0.155 (6.4 s/token)** |
| 1 | 32768 | 0.0017 (600) | 0.0017 (599) | 0.0017 (604) | **0.140 (7.2)** |
| 8 | 512 | 0.0117 (85.2) | 0.0118 (85.0) | 0.0117 (85.8) | **0.527 (1.90)** |
| 8 | 32768 | 0.0063 (158.4) | 0.0063 (159.5) | 0.0063 (158.8) | **0.467 (2.14)** |
| 16 | 512 | 0.0137 (72.8) | 0.0137 (73.0) | 0.0138 (72.7) | **0.532 (1.88)** |
| 16 | 32768 | 0.0068 (146.0) | 0.0069 (145.2) | 0.0069 (145.8) | **0.469 (2.13)** |

What this leaves out: the embedding lookup, layer 0 (a dense 32768-wide MLP), the final norm and the output projection over 262,144 tokens, the tokenizer,
sampling and any framework overhead; it assumes layers 4 to 7 are typical of the other 15 groups. The next section measures the missing model parts.

### The parts the extrapolation leaves out, measured: the embedding, the dense layer 0 and the output head

Shards 00001 (`tok_embeddings` F32 262144 x 8192, `norm`, `output` BF16 262144 x 8192; 12.9 GB) and 00002 (layer 0: attention as every layer, then a dense
MLP `up` 32768 x 8192 and `down` 8192 x 32768, BF16; 1.4 GB) were fetched from Hugging Face at the same revision, together with shards 00003 to 00005
(layers 1 to 3, 29.1 GB): **43.4 GB of disk** (339 GB were free), sha256 of all five in `final-stack-data/ends/ergo_sha256_shards1-5.txt`. Memory: the program
below holds 13.6 GiB of weights on the simulated GPU, peak resident memory 30.9 GiB; the layers 1 to 3 run holds 27 GiB (the four-layer run 36 GiB, 74.6 GiB
resident), so neither needs more than the rig's 123 GiB, but the whole model (583 GiB) still does not fit.

Program `scripts/r18/ergo_ends.cu` (new; everything above its `main()` is `ergo_real.cu`'s, unchanged, so the kernels, the cuBLAS call, the cuDNN plan and the
double-precision references are the ones above), manifest `scripts/r18/ergo_prep_ends.py`, driver `scripts/r18/ends_ab.py`, run script `scripts/r18/ends_all.sh`.
One decode token: the embedding row of a real token id (2, the config's `bos_token_id`) gathered on the device; layer 0 (input norm, `wqkv`, q/k norm and rotary,
cuDNN attention over a 512-position window of a pseudo-random cache of 512 or 32768 positions, `wo`, gated residual, the dense MLP with ReLU squared, gated
residual); then the final norm, the output projection over all 262,144 tokens (one `cublasGemmEx`, n = 1, float32 logits: 4 GiB of weights) and an argmax
kernel. Assumed (timing does not depend on it): the embedding is used unscaled, and the dense MLP has no output-norm scale (the checkpoint has none). The
hidden state entering the head is layer 0's output, so the argmax is not a model prediction. Same method as above: the check once per setting, then 5
alternating pairs at 1, 8 and 16 threads, both contexts (`final-stack-data/ends/`; all 120 timed runs passed).

| threads | context | main simple | main turbo | final simple | **final turbo** | final turbo vs main simple |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 4.836 (4.773 to 4.900) | 4.843 (4.815 to 4.970) | 4.819 (4.796 to 4.870) | **0.546** (0.545 to 0.561) | 8.9x |
| 1 | 32768 | 6.103 (6.071 to 6.181) | 6.091 (6.054 to 6.178) | 6.052 (6.039 to 6.099) | **0.546** (0.545 to 0.559) | 11.2x |
| 8 | 512 | 3.187 (3.107 to 3.229) | 3.196 (3.173 to 3.298) | 3.183 (3.132 to 3.250) | **0.0934** (0.0912 to 0.0942) | 34.1x |
| 8 | 32768 | 4.366 (4.237 to 4.409) | 4.398 (4.283 to 4.488) | 4.367 (4.329 to 4.374) | **0.0904** (0.0880 to 0.0919) | 48.3x |
| 16 | 512 | 3.170 (3.109 to 3.203) | 3.157 (3.057 to 3.297) | 3.085 (3.077 to 3.209) | **0.0832** (0.0826 to 0.0857) | 38.1x |
| 16 | 32768 | 4.335 (4.306 to 4.423) | 4.272 (4.191 to 4.430) | 4.261 (4.206 to 4.368) | **0.0796** (0.0788 to 0.0821) | 54.5x |

Seconds per token for the three parts (median; context 512 unless said):

| part | main simple, 1 thread | final turbo, 1 | main simple, 16 | final turbo, 16 |
| --- | ---: | ---: | ---: | ---: |
| embedding lookup (gather kernel) | 0.0002 | 0.0001 | 0.0002 | 0.0002 |
| layer 0, all of it | 1.147 | 0.144 | 0.738 | 0.032 |
| of which the dense MLP (up and down products, ReLU squared) | 0.892 | 0.101 | 0.567 | 0.013 |
| of which q/k norm, rotary, attention (512 / 32768 cache) | 0.014 / 1.276 | 0.014 / 0.012 | 0.014 / 1.186 | 0.014 / 0.011 |
| output head: final norm + 262144 x 8192 product | 3.693 | 0.401 | 2.386 | 0.049 |
| output head: argmax (simulated kernel) | 0.0016 | 0.0014 | 0.0016 | 0.0014 |

- **The output head is the larger part** in every setting: in final turbo 0.40 s at one thread (it reads 4 GiB of BF16 weights: 10.7 GB/s) and 0.049 s at 16
  threads, against 0.13 and 0.03 s for the eight routed experts of a whole 4-layer group. Layer 0 costs about what one expert layer does (0.032 against 0.029 s at 16 threads).
- **Check** (`ends-check.jsonl`, all 8 PASS): the embedding row bit for bit; every stage within its bound (worst 0.50, the output type's rounding; the output
  product 0.0004 of its bound, 0.00003 in turbo); the device argmax (token 229311) equals the host argmax of the device logits and of the double-precision
  logits in every setting (reference margin 3.9 at context 512, 2.7 at 32768, against a tie bound of 0.51).
- Simple keeps its bits again: main and final simple give `47149d98262e3cae` (512) and `d8e45c93d3a6a835` (32768); final turbo `057aaec9ddd24e04` and
  `fea07f1ffc7803f6`, the same token.

## Part d: Ollama, granite3.1-moe:1b and smollm2:latest (1.7B)

Ollama v0.21.0 (the release binary `ollama-linux-amd64.tar.zst` from GitHub, sha256 `a7fc4261...`, as the engine's CI pins it), models pulled from the Ollama
registry by the user (granite3.1-moe:1b `3269ce3e31ea`, smollm2:latest `cef4a1e09247`, both Q8_0). Driver `scripts/r15/ptx_ollama_ab.py` as
`turbo/docs/ergo-ptxjit.md` ran it (`scripts/r18/ollama_all.sh`): a fresh `ollama serve` per run under `vgpu-enterprise --mode simple|turbo run --gpu nvidia/a10g`
(the wrapper, with its defaults; test licence), pinned to 14 vCPUs (0-6, 8-14), `VGPU_THREADS=14`; Ollama finds "NVIDIA A10G" and puts every layer on it;
a one-token load request, a prefill request (long prompt, 1 token), a 16-token decode request, greedy; rates are Ollama's own. 5 runs per variant in rotation,
`final-turbo-control` is the A/A control. Raw: `final-stack-data/ollama/ab.jsonl`; tables `tables.md` (made by `scripts/r18/ollama_table.py`). All 60 runs ran.

**Patch 0031 does not run under the wrapper's defaults.** The wrapper sets `VGPU_MEMO=1` (its result memo) unless the user sets it, and 0031 treats
`VGPU_MEMO` as a diagnostic switch under which its host kernels stand aside (found by round 19, part 4; **a fix to 0031 is coming**). Confirmed here, one
untimed run per model with `VGPU_TURBO_PTX_KERNELS_LOG` (`confirm-counts.txt`, `ptxlog-*.txt`): with the defaults, **444 of 444** launches of the two known
kernels went to the interpreter (`interpreter-diagnostic`), for either model; with `VGPU_MEMO=0`, **444 of 444 were taken**. So the table has one more
variant, `final-turbo-memo0` = final turbo with `VGPU_MEMO=0`, **labelled as such: it is not what PR #23 ships by default**.

| tokens/s, median of 5 (range) | main simple | final simple | main turbo | **final turbo** (wrapper defaults) | final turbo, A/A | final turbo, `VGPU_MEMO=0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| granite3.1-moe:1b, prefill (244 tokens) | 7.70 (7.57 to 8.09) | 8.03 (7.45 to 8.22) | 8.25 (7.66 to 8.88) | **13.32** (13.28 to 13.34) | 13.37 | 13.44 (13.35 to 13.49) |
| granite3.1-moe:1b, decode | 0.313 (0.310 to 0.338) | 0.336 (0.300 to 0.349) | 0.336 (0.303 to 0.373) | **0.794** (0.788 to 0.795) | 0.800 | **4.394** (4.284 to 4.432) |
| smollm2:latest, prefill (180 tokens) | 4.10 (4.01 to 4.36) | 4.16 (3.86 to 4.24) | 4.19 (4.01 to 4.37) | **6.49** (6.17 to 6.53) | 6.53 | 6.58 (6.40 to 6.58) |
| smollm2:latest, decode | 0.103 (0.094 to 0.122) | 0.101 (0.088 to 0.109) | 0.101 (0.096 to 0.112) | **0.374** (0.360 to 0.375) | 0.370 | **4.050** (3.850 to 4.097) |
| granite, decode vs main simple | 1.00x | 1.07x | 1.07x | **2.53x** | 2.55x | **14.0x** |
| smollm2, decode vs main simple | 1.00x | 0.98x | 0.97x | **3.61x** | 3.57x | **39.1x** |
| load s, granite / smollm2 | 17.6 / 16.4 | 17.5 / 16.3 | 17.4 / 16.0 | 11.6 / 10.5 | 11.3 / 10.5 | 11.2 / 10.3 |

- **As shipped (wrapper defaults), final turbo decodes 2.5x (granite) and 3.6x (smollm2) faster than main simple**, and prefills 1.7x and 1.6x faster;
  main turbo is no faster than simple here. **With `VGPU_MEMO=0` (0031 working) decode is 14x and 39x main simple**, 5.5x and 10.8x final turbo with the
  defaults, which is round 17's 0031 result again (4.15 and 3.87 tok/s on its rig; 4.39 and 4.05 here).
- Simple: main and final are the same within the spread (1.07x and 0.98x, ranges overlapping). This profile (sm_86) is not one engine commit #22 changes.
- Text: smollm2 gives the same 16 tokens in all 30 runs. granite's 16 tokens vary from run to run in **every** variant, simple included (three to four texts
  per variant, the same handful everywhere): the host-thread variation `turbo/docs/ergo-combined.md` found for this model at 16 threads ("The granite text").

## Part b: the full Qwen4-35B-A3B (FP8) under PyTorch, on nvidia/h100

As `turbo/docs/real-models.md` part B's control: `Qwen/Qwen4-35B-A3B-FP8` from Hugging Face at revision `aeea6b31` (the current one; round 16 did not record its
revision), 55.18 GiB on the simulated GPU, `scripts/r16/qwen_run.py` and `qwen_ab.py` unchanged (`scripts/r18/qwen_all.sh`): `<build>/vgpu run --gpu nvidia/h100
--preload python`, `VGPU_ENTERPRISE_MODE` set directly (turbo with `VGPU_TC_EXACT=0`), 16 simulator threads, the same prompt ("Explain in two sentences why the
sky is blue.", 34 tokens through the chat template, thinking off), greedy, an uncounted 2-token generation first, then 8 timed tokens;
`from_pretrained(use_kernels=False)` as in round 16 (the Hub's linear-attention Triton kernels hit the `fma.rn.f32.bf16` PTX gap). PyTorch 2.14.1+cu130,
transformers main fbdb715c (5.27.0.dev0), triton 3.8.0, kernels 0.19.1, installed by the user (`final-stack-data/qwen/pip-freeze.txt`). 3 alternating pairs;
raw lines `final-stack-data/qwen/ab.jsonl`, the 12 logs in `logs/`. All 12 runs completed; peak resident memory 116.9 GiB of 123.

| median of 3 (range) | main simple | final simple | main turbo | **final turbo** |
| --- | ---: | ---: | ---: | ---: |
| prefill, s for the 34 tokens | 78.93 (76.96 to 83.40) | 80.97 (79.09 to 80.99) | 37.48 (37.47 to 38.08) | **34.96** (34.69 to 35.15) |
| **prefill, tokens/s** | 0.431 | 0.420 | 0.907 | **0.973** |
| decode, s per token | 11.54 (10.98 to 12.56) | 11.59 (11.50 to 12.47) | 5.58 (5.43 to 5.70) | **3.32** (3.32 to 3.33) |
| **decode, tokens/s** | 0.0866 | 0.0863 | 0.179 | **0.301** |
| prefill / decode against main simple | 1.00x / 1.00x | 0.97x / 1.00x | 2.11x / 2.07x | **2.26x / 3.48x** |
| final turbo against main turbo | | | | 1.07x / 1.69x |
| load, s | 86 (86 to 233) | 101 (87 to 122) | 90 (84 to 97) | 132 (130 to 148) |
| uncounted 2-token generation, s | 375 | 378 | 190 | 177 |
| text of the 8 tokens | The sky appears blue because molecules in Earth | same | Sunlight reaching Earth's atmosphere is scattered | The sky appears blue because molecules in Earth |
| hash of the 8 ids | 01d6575edd1e50e8 | same | 7dfcc4a629292277 | 01d6575edd1e50e8 |
| hash of the last step's scores | 529ee06dcc9e4ff5 | 529ee06dcc9e4ff5 | 3c9f1b8283f5ddcc | 6ba3cddbe9b8a1b4 |
| top two scores of the first step ("The", "Sun") | 25.25, 23.625 | same | 24.625, 24.75 | 24.125, 24.125 |

- **Final turbo decodes 3.5x faster than main simple** (3.32 against 11.5 s per token) and 1.7x faster than main turbo; prefill 2.3x main simple, 1.07x main turbo.
  Round 16's after-turbo (patches up to 0026) was 4.57 s per token on this profile; the stack since takes it to 3.32.
- **Simple is bit-identical** between main and final (same ids, same scores hash `529ee06dcc9e4ff5`, which is also round 16's), as fast within the spread.
- **Text**: main turbo prints round 16's turbo sentence ("Sunlight reaching Earth's atmosphere is scattered", same scores hash `3c9f1b8283f5ddcc` as
  round 16's before-turbo). Final turbo prints the simple text this time, but only just: its first step is an exact tie between "The" and "Sun" (24.125 and
  24.125, one BF16 step apart in the other settings), and the lower token id wins. This is the near-tie round 16 described; turbo's other low bits decide it.
- The decode of the two simple settings spreads more than turbo's (10.98 to 12.56 s per token): the first pair of the set ran with an empty page cache (its
  load took 233 s). Final turbo's load is slower (132 against 90 s) and was not looked into.

### Layers 1 to 3, measured

Shards 00003 to 00005 through the same `ergo_real.cu` with `layers=1,2,3` (two local layers and the global layer 3; manifest by `scripts/r16/ergo_prep.py`),
`scripts/r18/l13.sh`, same method (`final-stack-data/l13/`; the first attempt inside `ends_all.sh` did not pass `layers=` and failed at once on a missing
tensor, `final-stack-data/ends/l13-first-attempt.log`; nothing was timed in it). All 8 checks PASS (worst stage 0.50 of its bound; at context 32768 the
independent chain takes another expert in layer 2, a near-tie of 0.0020, as in layer 7 above), all 120 timed runs passed. Seconds for the three layers:

| threads | context | main simple | main turbo | final simple | **final turbo** |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 24.40 (24.37 to 24.48) | 24.47 (24.40 to 24.64) | 24.53 (24.45 to 24.74) | **0.300** (0.299 to 0.314) |
| 1 | 32768 | 28.11 (28.04 to 28.89) | 28.14 (28.11 to 29.11) | 28.37 (28.21 to 29.58) | **0.346** (0.345 to 0.368) |
| 8 | 512 | 4.076 (3.977 to 4.150) | 4.069 (3.964 to 4.136) | 4.065 (3.996 to 4.176) | **0.0910** (0.0881 to 0.0957) |
| 8 | 32768 | 7.690 (7.335 to 8.105) | 7.643 (7.290 to 8.116) | 7.602 (7.409 to 8.064) | **0.107** (0.103 to 0.109) |
| 16 | 512 | 3.425 (3.410 to 3.572) | 3.446 (3.418 to 3.572) | 3.385 (3.375 to 3.497) | **0.0868** (0.0845 to 0.0985) |
| 16 | 32768 | 6.846 (6.790 to 7.579) | 6.887 (6.759 to 7.565) | 6.774 (6.724 to 7.658) | **0.101** (0.098 to 0.111) |

A layer costs what a layer of 4 to 7 costs (final turbo 0.100 s at one thread, 0.029 to 0.036 s at 8 or 16). Simple bit-identical between main and final
(`1be7983804e22dd7`, `640e792fd9d1ba1f`).

### Tokens per second for 64 layers, from measured parts (an estimate, labelled as such)

Seconds per token = (embedding + layer 0 + output head, measured) + (layers 1 to 3, measured) + 15 x (the measured group of layers 4 to 7, standing for
layers 4 to 63). Of 64 layers, 8 are measured; the other 56 are assumed to cost what layers 4 to 7 cost (same shapes by the config). Not included: the
tokenizer, sampling on the host, and any framework (this is a hand-written program, not PyTorch). In brackets, the plain 16 x group extrapolation above.

| threads | context | main simple | main turbo | final simple | **final turbo** |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 0.0019 tok/s (517 s; 521) | 0.0019 (515; 518) | 0.0019 (520; 523) | **0.145 tok/s (6.89 s; 6.44)** |
| 1 | 32768 | 0.0017 (597; 600) | 0.0017 (595; 599) | 0.0017 (600; 603) | **0.132 (7.59; 7.15)** |
| 8 | 512 | 0.0115 (87.2; 85.3) | 0.0115 (86.9; 85.0) | 0.0114 (87.7; 85.8) | **0.509 (1.96; 1.90)** |
| 8 | 32768 | 0.0062 (160.5; 158.4) | 0.0062 (161.6; 159.5) | 0.0062 (160.8; 158.8) | **0.453 (2.21; 2.14)** |
| 16 | 512 | 0.0134 (74.9; 72.8) | 0.0133 (75.1; 73.0) | 0.0134 (74.6; 72.7) | **0.518 (1.93; 1.88)** |
| 16 | 32768 | 0.0068 (148.1; 146.0) | 0.0068 (147.3; 145.2) | 0.0068 (147.7; 145.8) | **0.459 (2.18; 2.13)** |

With the missing parts measured instead of assumed away, final turbo is 0.51 to 0.52 tokens/s at 8 or 16 threads (context 512) and 0.145 at one thread, 3%
to 7% below the plain extrapolation; for final turbo at 16 threads the embedding, layer 0 and output head together are 0.083 s of the 1.93 s token (4%).
Final turbo against main simple per token (contexts 512 / 32768): 75x / 79x at one thread, 44x / 73x at 8 threads, 39x / 68x at 16.

## Part c: mini-Ergo A, B' and the larger config

`scripts/ergo-proxy/mini_ergo.py` (PyTorch 2.14.1+cu130, random weights: **a proxy with Ergo's shapes, not Ergo**, `turbo/docs/ergo-proxy.md`) under the wrapper
(`vgpu-enterprise --mode simple|turbo run`, its defaults, test licence), through `scripts/r17/ri_ab.py` (`scripts/r18/mini_all.sh`): 5 alternating pairs, the
order flipping every pair and between the modes, a result-cache directory per build and mode, one host thread on vCPU 2 or eight on vCPUs 0-7. Configs as
`turbo/docs/ergo-ri.md`: **A** (defaults, 16 new tokens), **B'** (hidden 1024, 12 layers, prompt 128, 8 new), **larger** (hidden 4096, 4 layers, 64 experts, bfloat16,
prompt 32, 4 new). An A/A control (the final build against itself) on A at each thread count. Every run of every set ran (no error line).

**Two simulated GPUs, because main and the final stack have different engines.** Main `9c98e79c` carries engine commit #22 (public simple-mode fixes,
among them the card's summation order for cuBLAS FP16/BF16 products on compute capability 12.0); `48eb98f2` was forked before it. On `nvidia/rtx5090`
(cc 12.0, the profile of the earlier mini-Ergo pages) main's simple mode therefore computes differently (other output hashes) and much more slowly, which is #22,
not the turbo stack. On `nvidia/b200` (sm_100) the two engines agree: main simple and final simple give the same hashes. **The clean comparison is b200.**

### nvidia/b200 (the clean comparison), tokens/s, median of 5 (`final-stack-data/mini-b200/`)

| config | threads | phase | main simple | main turbo | final simple | **final turbo** | final turbo vs main simple | final turbo vs final simple |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 1 | decode | 8.859 (8.650 to 8.939) | 9.365 (8.954 to 9.408) | 10.831 (10.597 to 11.094) | **19.458** (19.304 to 20.288) | **2.20x** | 1.80x |
| A | 1 | prefill | 53.51 (35.52 to 53.71) | 57.47 (38.67 to 57.63) | 58.21 (36.26 to 58.32) | **64.47** (40.69 to 64.69) | 1.20x | 1.11x |
| A | 8 | decode | 10.716 (10.177 to 10.838) | 10.975 (10.503 to 11.097) | 11.849 (11.199 to 12.160) | **20.054** (17.620 to 20.278) | **1.87x** | 1.69x |
| A | 8 | prefill | 67.83 (44.95 to 67.99) | 68.47 (45.57 to 69.10) | 69.98 (46.33 to 70.33) | **72.86** (47.08 to 73.31) | 1.07x | 1.04x |
| B' | 1 | decode | 2.220 (2.201 to 2.233) | 2.325 (2.318 to 2.338) | 2.867 (2.840 to 2.890) | **7.423** (7.228 to 7.479) | **3.34x** | 2.59x |
| B' | 1 | prefill | 26.21 (23.20 to 26.33) | 29.17 (25.55 to 29.39) | 30.07 (25.96 to 30.12) | **35.42** (30.09 to 35.55) | 1.35x | 1.18x |
| B' | 8 | decode | 3.223 (3.204 to 3.239) | 3.333 (3.040 to 3.377) | 3.520 (3.504 to 3.561) | **7.466** (7.173 to 7.492) | **2.32x** | 2.12x |
| B' | 8 | prefill | 73.24 (57.25 to 74.28) | 75.83 (58.57 to 77.46) | 77.50 (59.87 to 78.25) | **81.69** (62.52 to 84.42) | 1.12x | 1.05x |
| larger | 1 | decode | 1.933 (1.844 to 1.943) | 1.890 (1.688 to 1.937) | 1.977 (1.611 to 2.058) | **6.949** (6.518 to 6.961) | **3.60x** | 3.51x |
| larger | 1 | prefill | 13.29 (10.61 to 13.46) | 13.46 (10.88 to 13.62) | 14.19 (10.95 to 14.36) | **19.10** (13.68 to 19.50) | 1.44x | 1.35x |
| larger | 8 | decode | 2.488 (2.437 to 2.500) | 2.512 (2.472 to 2.518) | 2.566 (2.536 to 2.590) | **6.731** (6.412 to 6.849) | **2.71x** | 2.62x |
| larger | 8 | prefill | 18.73 (14.23 to 19.06) | 18.64 (14.44 to 18.91) | 19.16 (14.56 to 19.30) | **25.48** (17.88 to 25.67) | 1.36x | 1.33x |

(Main and final come from different sets of a config, A against B of `ri_ab.py`; in each set both builds alternate. Prefill ranges are wide because the first
pair of a set starts with empty caches, on both sides alike.)

- **A/A control**: final against itself 0.986x to 1.017x (decode and prefill, 1 and 8 threads; `aa-A-t1.md`, `aa-A-t8.md`).
- **Simple keeps its bits**: main and final simple give the same hash in every config (A `39b2056f7e636513`, B' `a9301eaf8a4c32fb`, larger
  `16a47a888b971ca9`). Final simple is nevertheless faster than main simple on A and B' (1.22x and 1.29x decode at one thread): patch 0019 (`LDCU`,
  `IADD.64` and four more forms in the SASS tier) is in both modes for sm_100 code, as `turbo/docs/ergo-combined.md` said.
- Turbo hashes: A and larger equal between builds; B' differs (`58e9fc66789815bf` main, `b91bcf761e9e5d0e` final), the same pair `turbo/docs/ergo-ri.md` recorded
  (turbo's low bits; the ids are not compared separately by this driver).
- **Main turbo is no faster than simple** for these PyTorch decodes (0.98x to 1.06x); final turbo is 1.7x to 3.5x final simple in decode, most on the larger
  config, little in prefill (1.04x to 1.35x).

### nvidia/rtx5090, as measured (main's simple mode includes engine commit #22; `final-stack-data/mini-rtx5090/`)

| config | threads | phase | main simple | main turbo | final simple | final turbo |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| A | 1 | decode / prefill | 6.879 / 4.86 | 7.325 / 53.02 | 10.460 / 59.11 | **18.679 / 66.12** |
| A | 8 | decode / prefill | 9.069 / 15.50 | 9.477 / 68.89 | 11.534 / 72.09 | **19.875 / 75.42** |
| B' | 1 | decode / prefill | 1.910 / 0.92 | 2.037 / 24.57 | 2.746 / 30.15 | **7.140 / 35.86** |
| B' | 8 | decode / prefill | 2.674 / 5.85 | 2.975 / 72.57 | 3.454 / 78.45 | **7.343 / 85.58** |
| larger | 1 | decode / prefill | 1.671 / 0.44 | 1.640 / 12.54 | 2.039 / 14.46 | **6.677 / 19.00** |
| larger | 8 | decode / prefill | 2.251 / 1.93 | 2.302 / 18.29 | 2.486 / 19.07 | **6.576 / 26.14** |

Ranges and hashes in the `.md` file of each set. Main simple's hashes here differ from final simple's (A `557a24b0922aee34` against `39b2056f7e636513`, B'
`3aff6268de604b46` against `a9301eaf8a4c32fb`, larger `befcc1d6fc421c38` against `16a47a888b971ca9`) and its prefill is 12x to 33x slower at one thread: that is
#22's summation model for cc 12.0 products, which the final stack does not carry. Final simple's hashes on rtx5090 equal its b200 hashes. Turbo hashes are equal
between the builds for A and larger (turbo does not use #22's model). A/A 0.988x to 1.038x. Note: the set's driver script was replaced on the rig while it ran
(an added `--gpu` argument); bash then misread one line (`mini_all.out`: "ab-B-t1: command not found"). That line belonged to a set that had already finished, so
no set was skipped or run twice: all eight sets have 20 runs (5 pairs x 2 modes x 2 builds).

## The shipped main (47d4f155, PR #23 merged) against the final stack

PR #23 was merged as `47d4f155`: engine commit #22 plus the stack. Built here the same way as the other two (no error; `scripts/r18/shipped.sh`) and
measured last, against the final stack `48eb98f2` (`final-stack-data/shipped/`):

| | unit | shipped simple | final simple | shipped turbo | final turbo |
| --- | --- | ---: | ---: | ---: | ---: |
| Real Ergo layers 4-7, 16 threads, context 512 | s | 4.512 (4.496 to 4.664) | 4.484 (4.462 to 4.511) | 0.1124 (0.1116 to 0.1139) | 0.1115 (0.1112 to 0.1132) |
| same, context 32768 | s | 9.068 (8.970 to 9.158) | 9.042 (9.015 to 9.089) | 0.1271 (0.1258 to 0.1330) | 0.1272 (0.1264 to 0.1289) |
| mini-Ergo A, nvidia/b200, 1 thread, decode | tok/s | 11.100 | 11.099 | 20.314 | 20.258 |
| mini-Ergo B', nvidia/b200, 1 thread, decode | tok/s | 2.876 | 2.872 | 7.445 | 7.442 |
| mini-Ergo larger, nvidia/b200, 1 thread, decode | tok/s | 2.060 | 2.076 | 6.937 | 6.893 |
| mini-Ergo larger, nvidia/b200, 8 threads, decode | tok/s | 2.547 | 2.588 | 6.621 | 6.490 |

5 alternating pairs each (Ergo: `ergo-ab.jsonl`; mini-Ergo: `mini-b200/`, every set and phase in its `.md`). **On these profiles the shipped main is the
final stack**: the same hashes in every cell (Ergo `97e59680...`/`95dea325...` simple, `0d80478f...`/`6a4107af...` turbo; mini-Ergo as on the final
stack) and the same speed (0.978x to 1.016x, all mini-Ergo sets and phases). Engine commit #22 only matters on compute capability 12.0 profiles, so
the shipped main was also run against the final stack on `nvidia/rtx5090` (configs A and larger, one thread, 5 alternating pairs,
`shipped/mini-rtx5090/`), tokens/s medians:

| config, mode, phase | shipped `47d4f155` | final `48eb98f2` | final / shipped | same bits? |
| --- | ---: | ---: | ---: | --- |
| A, turbo, decode | 19.773 | 19.810 | 1.002 | yes (`6cdec9ec...`) |
| A, turbo, prefill | 67.770 | 67.600 | 0.997 | yes |
| A, simple, decode | 10.598 | 10.627 | 1.003 | no (`557a24b0...` vs `39b2056f...`) |
| A, simple, prefill | 5.100 | 60.280 | 11.82 | no |
| larger, turbo, decode | 6.827 | 6.820 | 0.999 | yes (`e426ad42...`) |
| larger, turbo, prefill | 19.290 | 19.300 | 1.001 | yes |
| larger, simple, decode | 2.040 | 2.051 | 1.005 | no (`befcc1d6...` vs `16a47a88...`) |
| larger, simple, prefill | 0.450 | 14.640 | 32.53 | no |

Turbo is the same on both, in bits and speed. Simple mode on cc 12.0 is where #22 shows: different bits (its FP16/BF16 cuBLAS summation model) and
prefill 11.8x (A) to 32.5x (larger) slower in the shipped main than in the final stack without #22. Decode is not affected. The cost of #22's model
in the simple path was not profiled.

## Summary: simple, turbo on main, turbo on the final stack

One row per headline number; every cell is a median from the sections above (their raw files named there). Seconds: lower is better; tokens/s: higher is
better; ratios are speed-ups (above 1 is faster). "Main" is `9c98e79c`, "final" is `48eb98f2`; all on the one r7i.4xlarge, no GPU.

| workload | unit | main simple | main turbo | final simple | **final turbo** | final turbo vs main simple | final turbo vs main turbo |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Real Ergo, layers 4-7, one decode token, 1 thread, context 512 | s | 32.55 | 32.37 | 32.70 | **0.403** | **80.8x** | 80.3x |
| same, 16 threads, context 512 | s | 4.551 | 4.564 | 4.541 | **0.117** | **38.8x** | 39.0x |
| same, 16 threads, context 32768 | s | 9.127 | 9.073 | 9.111 | **0.133** | **68.5x** | 68.2x |
| Real Ergo, embedding + dense layer 0 + output head, 16 threads, context 512 | s | 3.170 | 3.157 | 3.085 | **0.0832** | 38.1x | 37.9x |
| Real Ergo, 64 layers from measured parts (estimate), 1 thread, context 512 | tok/s | 0.0019 | 0.0019 | 0.0019 | **0.145** | 75x | 75x |
| same, 16 threads, context 512 | tok/s | 0.0134 | 0.0133 | 0.0134 | **0.518** | **39x** | 39x |
| same, 16 threads, context 32768 | tok/s | 0.0068 | 0.0068 | 0.0068 | **0.459** | 68x | 68x |
| Qwen4-35B-A3B FP8, PyTorch, nvidia/h100, prefill (34 tokens) | tok/s | 0.431 | 0.907 | 0.420 | **0.973** | 2.26x | 1.07x |
| same, decode | tok/s | 0.0866 | 0.179 | 0.0863 | **0.301** | **3.48x** | 1.69x |
| mini-Ergo A, nvidia/b200, 1 thread, decode | tok/s | 8.859 | 9.365 | 10.831 | **19.458** | 2.20x | 2.08x |
| mini-Ergo B', nvidia/b200, 1 thread, decode | tok/s | 2.220 | 2.325 | 2.867 | **7.423** | 3.34x | 3.19x |
| mini-Ergo larger, nvidia/b200, 1 thread, decode | tok/s | 1.933 | 1.890 | 1.977 | **6.949** | 3.60x | 3.68x |
| mini-Ergo A, nvidia/b200, 1 thread, prefill | tok/s | 53.51 | 57.47 | 58.21 | **64.47** | 1.20x | 1.12x |
| Ollama granite3.1-moe:1b, decode, wrapper defaults | tok/s | 0.313 | 0.336 | 0.336 | **0.794** | 2.53x | 2.36x |
| same, final turbo with `VGPU_MEMO=0` (0031 on; not the shipped default) | tok/s | | | | **4.394** | 14.0x | 13.1x |
| Ollama granite3.1-moe:1b, prefill (244 tokens) | tok/s | 7.70 | 8.25 | 8.03 | **13.32** | 1.73x | 1.61x |
| Ollama smollm2:latest (1.7B), decode, wrapper defaults | tok/s | 0.103 | 0.101 | 0.101 | **0.374** | 3.61x | 3.71x |
| same, final turbo with `VGPU_MEMO=0` (0031 on; not the shipped default) | tok/s | | | | **4.050** | 39.1x | 40.2x |
| Ollama smollm2:latest, prefill (180 tokens) | tok/s | 4.10 | 4.19 | 4.16 | **6.49** | 1.58x | 1.55x |

In one paragraph: on a 16-vCPU host with no GPU, the final stack's turbo runs a real Ergo decode token's layers 39x to 84x faster than simple mode (and than
turbo on main, which for these layers is no faster than simple), and puts the whole 64-layer model, estimated from 8 measured layers plus the embedding and
output head, at about 0.52 tokens/s at 8 or 16 threads (0.0134 in simple). For a real PyTorch model of many small kernels (Qwen4-35B-A3B) it is 3.5x simple
in decode and 2.3x in prefill; for PyTorch mini-Ergo decodes 2.2x to 3.6x; for Ollama 2.5x to 3.6x in decode as shipped, and 14x to 39x once patch 0031 is
allowed to run under the wrapper (`VGPU_MEMO=0` today; a fix to 0031 is coming). Simple mode gives the same bits on main and on the final stack wherever the
two engines agree (every profile here except cc 12.0, where main carries engine commit #22).

## Measured, estimated, not tested

Measured, on one rig, from one build of each tree: everything in the tables above. Estimated (labelled where it appears): Ergo tokens/s for 64 layers
(16 x the group, and from 8 measured layers plus the measured ends). Nothing else is estimated.

Not tested or not real:

- **No card.** The rig has no GPU; turbo with a card (patches 0029, 0032, 0034 and the offload policy) is not in any number here; that is part 2 of this round.
- Ergo: 8 of 64 layers loaded (0 to 7) plus the embedding and head, never all at once and never as one token through the model; the key/value caches and
  (for layers 1 to 7) the input hidden states are pseudo-random; no prefill, no batch > 1, no PyTorch (transformers cannot load the packed experts); the
  MXFP4 layout is the one round 16 inferred and verified by correlation. Layer 0's MLP and the embedding scale are assumed (see that section).
- Qwen4: one prompt, 8 tokens, greedy, text only, the linear-attention layers on transformers' reference code (`use_kernels=False`, the `fma.rn.f32.bf16` PTX
  gap); nvidia/h100 only (rtx-pro-6000 not run this round). The FP8 checkpoint's revision is today's (`aeea6b31`); round 16 did not record its own.
- mini-Ergo: random-weight proxies; the larger config is one shape. Whether the wrapper's `VGPU_MEMO=1` holds back any other turbo path than 0031 was not
  checked (mini-Ergo's turbo gains here match `turbo/docs/ergo-ri.md`'s, so patch 0033 runs).
- Ollama: two Q8_0 models, one prompt pair, 16 decode tokens; granite's text varies run to run in every mode (host threads). The PTX-kernel log runs
  (`VGPU_TURBO_PTX_KERNELS_LOG`) were separate, untimed runs.
- The turbo unit tests and the engine's suites were not run (measurement only; no code changed).
