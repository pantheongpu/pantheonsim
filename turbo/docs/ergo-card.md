# Making the card pay in turbo mode (round 15, part 6)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Round 12 (`turbo/docs/ergo-proxy-offload.md`) ended with a policy that keeps the model proxies off the host GPU, because sending their small kernels there cost
more than it saved. This round asks what the card can still do for an Ergo-shaped model, and adds patch `turbo/patches/0029-card-resident.patch` (nothing in
`engine/` is edited). **The proxies are not Ergo** (`turbo/docs/ergo-proxy.md`). Raw data: `docs/ergo-card-data/`. Scripts: `scripts/r15/`.

Rig: `i-0xxxxxxxxxxxxxxxx` (us-west-2, g5.4xlarge: NVIDIA A10G, driver 620.70.06, AMD EPYC 7R32 with AVX2 only, 16 vCPU, Linux 7.0.0-1018-aws, CUDA 13.2
toolkit). `base` is `r14-ergo-fold` as it is (patches up to 0023), `card` is the same tree with 0029. Both were built on the rig from a clean copy.

## 1. Result

Five alternating rounds, every run under `taskset -c 0-15`, median (lowest to highest). `turbo base again` is the same build and setting as `turbo base`, run
as a second variant (the A/A control).

| Workload | simple | turbo base | turbo base again | turbo with 0029 | 0029 over base |
|---|---|---|---|---|---|
| mini-Ergo large, decode tok/s | 1.849 (1.823 to 1.856) | 1.879 (1.847 to 1.889) | 1.869 (1.863 to 1.875) | **8.358** (8.271 to 8.407) | **4.45x** |
| mini-Ergo large, prefill tok/s (32 tokens) | 1.75 (1.68 to 1.97) | 9.22 (9.18 to 9.25) | 9.19 (9.14 to 9.23) | **10.35** (10.32 to 10.43) | 1.12x |
| mini-Ergo large, prefill tok/s (256 tokens) | 8.34 (7.78 to 8.59) | 41.16 (41.05 to 41.30) | 41.13 (40.89 to 41.28) | **53.09** (52.88 to 53.76) | **1.29x** |
| mini-Ergo large, decode tok/s after 256 tokens (2 new) | 1.671 (1.659 to 1.676) | 1.637 (1.631 to 1.645) | 1.642 (1.630 to 1.658) | **5.312** (5.271 to 5.370) | **3.24x** |
| mixed control (`r12_mixed`), heavy launches, s | not run | 0.120 (0.118 to 0.128) | 0.120 (0.117 to 0.123) | 0.120 (0.119 to 0.125) | 1.00x |
| mixed control, 3,000 tiny launches, s | not run | 0.021 (0.021 to 0.022) | 0.021 (0.021 to 0.021) | 0.021 (0.021 to 0.021) | 1.00x |
| mini-Ergo A, decode tok/s | 8.214 (8.147 to 8.273) | 9.065 (9.020 to 9.133) | 8.980 (8.931 to 9.079) | 9.143 (9.013 to 9.195) | 1.01x (inside the A/A spread) |
| mini-Ergo A, prefill tok/s | 24.80 (24.75 to 24.97) | 25.09 (24.88 to 25.12) | 25.16 (25.02 to 25.22) | 26.34 (26.33 to 26.49) | 1.05x |
| Ollama smollm2:135m, warm prefill tok/s (200 tokens) | 30.17 (29.98 to 30.41) | 42.93 (41.34 to 43.45) | 42.88 (42.77 to 43.55) | **47.50** (45.78 to 48.90) | **1.11x** |
| Ollama smollm2:135m, warm decode tok/s (2 tokens) | 1.159 (1.130 to 1.164) | 1.157 (1.153 to 1.170) | 1.140 (1.119 to 1.184) | 1.144 (1.136 to 1.184) | 0.99x (inside the A/A spread) |
| Ollama smollm2:135m, **first** prefill tok/s (181 tokens) | 24.85 (24.76 to 25.14) | 38.23 (36.37 to 38.80) | 38.45 (38.36 to 38.68) | 36.06 (35.47 to 36.68) | **0.94x** |
| Ollama smollm2:135m, **first** decode tok/s (2 tokens) | 1.151 (1.123 to 1.167) | 1.157 (1.147 to 1.167) | 1.147 (1.137 to 1.158) | 1.032 (1.020 to 1.039) | **0.89x** |
| Ollama smollm2:135m, load s | 4.37 (4.33 to 4.43) | 4.37 (4.33 to 4.40) | 4.36 (4.34 to 4.38) | 4.87 (4.85 to 4.93) | +0.50 s |
| Ollama granite3.1-moe:1b, warm prefill tok/s (263 tokens) | 7.46 (7.30 to 7.58) | 7.79 (7.36 to 7.83) | 7.90 (7.73 to 7.95) | 7.78 (7.63 to 8.13) | 1.00x |
| Ollama granite3.1-moe:1b, warm decode tok/s (8 tokens) | 0.297 (0.285 to 0.300) | 0.292 (0.277 to 0.303) | 0.300 (0.288 to 0.304) | 0.298 (0.285 to 0.310) | 1.02x (inside the A/A spread) |
| Ollama granite3.1-moe:1b, first prefill tok/s | 6.47 (6.35 to 6.60) | 6.58 (6.23 to 6.82) | 6.81 (6.53 to 6.83) | 6.49 (6.37 to 6.69) | 0.99x (inside the A/A spread) |
| Ollama granite3.1-moe:1b, first decode tok/s (8 tokens) | 0.297 (0.290 to 0.299) | 0.295 (0.276 to 0.303) | 0.302 (0.289 to 0.304) | 0.297 (0.280 to 0.310) | 1.01x (inside the A/A spread) |
| Ollama granite3.1-moe:1b, load s | 21.74 (21.54 to 22.31) | 22.42 (22.33 to 22.86) | 22.47 (22.23 to 22.88) | 23.55 (23.22 to 24.07) | +1.1 s |

"mini-Ergo large" is `scripts/ergo-proxy/mini_ergo.py --hidden 4096 --layers 4 --q-heads 32 --kv-heads 4 --head-dim 128 --experts 64 --topk 8 --expert-ff 512
--dense-ff 4096 --vocab 4096 --window 64 --prompt 32 --new 4 --dtype bfloat16` (2.2 GiB of weights). mini-Ergo A is the script's default (hidden 512,
float16).

What the numbers say:

* **The card pays through the library path, not through the program's kernels.** In the large configuration all 6,474 launches of the program's own
  kernels are 0.55 s of simulator time in a 17 s run; the time is in the cuBLAS shim, which computes PyTorch's linear layers on the host. With 0029 the
  874 half/bfloat16 products run on the card in 0.69 s in all (0.17 s of that is the kernels; the rest is the one push of the weights and the driver's start).
* The decode gain is against an **AVX2 host**. On this CPU the matrix-vector path of patch 0021 does not make decode faster than simple mode (1.88 against
  1.85 tok/s). Round 13 measured 6.8x for that path on an AVX-512 machine (`turbo/docs/ergo-moe.md`); I did not measure the card against such a host, and the
  cost constants of section 4 are this rig's.
* Prefill of 32 tokens gains little because the run pays the push of 2.2 GiB of weights once (about 0.55 s of a 3.1 s prefill). With 256 prompt tokens the same push is a smaller part and prefill is 1.29x.
* The small configuration is unchanged within noise in decode: its products are under the size test and stay on the host (45 "small", 284 sent, 95 MiB
  pushed in the whole run).
* **Ollama pays a one-time cost for the card and gets it back only in a warm server.** "First" is round 12's measurement: a fresh server, one prefill
  request, one decode request. There the patch loses: +0.5 s of load (the driver starts at the first verdict), 0.3 s more in the first prefill and 0.2 s
  more in the first decode request (the verdict and the card image of each kernel at its first launch; none of these kernels then goes to the card).
  Base turbo paid none of it only because every launch was refused for the mappings before anything was looked at. "Warm" is the same two requests
  again in the same server with other prompts (`scripts/r15/r15_ollama.py`): prefill is 1.11x base turbo (the 16-bit products of ggml's cuBLAS path
  on the card), decode is unchanged (its kernels are PTX and stay in the simulator, section 2). With the products off (`VGPU_HOST_GPU_GEMM=0`) the
  first-request cost is there and nothing comes back (first prefill 32.99, warm prefill 43.49, load 5.10 s): mappings on the card without the products is
  a loss for Ollama. `VGPU_HOST_GPU_VMM=0` gives base turbo's behaviour.
* **granite3.1-moe:1b gets nothing from the card.** It is a 4-bit quantised model: a logged run (`docs/ergo-card-data/serve-granite-card-log.txt`) has
  no `cublasGemmEx` call at all, and its 6,015 launches stay in the simulator (2,466 for the module variables, 3,549 by the policy). The patch costs it
  1.1 s of load and changes nothing else.
* Text: smollm2 gives "Once" in every variant and run (the model stops after two tokens with this prompt, as in round 12). granite gives "Once upon a
  time, in the vast" in all 20 turbo runs, base and patched alike; simple mode gave that 2 times of 5 and "In the vast expanse of the" 3 times (simple mode
  disagreeing with itself was seen in round 12 too; not looked into here). The raw-mode decode text is the same in all turbo runs and differs from
  simple's after four words (turbo's CPU arithmetic, with or without the patch).
* The mixed control of round 12 (heavy kernels on the card, then 3,000 tiny launches) is unchanged.
* Simple mode is untouched: same logits hash with and without the patch (`6348327d684e89e6`), same speed.

## 2. (a) Why Ollama never reached the card

Measured with `VGPU_HOST_GPU_LOG=1` on smollm2:135m, base build (`docs/ergo-card-data/smoke/r12-serve-vmm0-0.log`, `r12-serve-vmm1-0.log`):

1. **Every launch was refused for the mappings.** ggml reserves an address range and maps its pools into it with `cuMemMap`. The card copy of such memory
   (design note section 25) is off by default (`VGPU_HOST_GPU_VMM`), so all 2,553 launches were refused with "virtual memory mappings (cuMemMap)" before
   any rule was asked.
2. With `VGPU_HOST_GPU_VMM=1` nothing reached the card either: 1,606 launches were refused because **the PTX module declares a module variable the kernel
   can reach** (`ksigns_iq2xs` and the other quantisation tables of ggml-cuda are `.global` arrays; the kernels are `convert_unary`, `k_set_rows`, the
   `flash_attn_*` family), and 947 were kept by the round-12 policy: too few threads, or the cost test with "450.2 MiB to push, 0 instructions". A kernel
   that exists only as PTX has no static instruction count, so the cost test can never find that it pays.

What the patch does about it:

* With the size policy on (the `--mode turbo` default since 0020), memory mapped with `cuMemMap` is part of the card copy (`VGPU_HOST_GPU_VMM=0` turns it
  off again). Without the policy the default is as before.
* Ollama's heavy prefill work on a 16-bit model is `cublasGemmEx` on half operands (ggml's cuBLAS path for batches of 32 tokens and more). These products
  now run on the card (section 3), reading the weights from the mapped pools. In the smollm2 run 621 products went to the card.
* **Not done**: the program's own PTX kernels still stay in the simulator. That needs (i) constant module variables copied to the card with the module,
  (ii) an instruction estimate for PTX kernels, and (iii) a kernel-side record of what a launch wrote, so that a launch on the card does not make every
  chunk the card's (section 5). Part 2 of this round (`r15-ptx`) makes the simulator's PTX path faster, which is the other way to the same goal.

## 3. (b) Weights that stay on the card, and products computed there

### 3.1 The rule before, and why weights were pushed again

A launch that runs in the simulator may write any memory, without telling the card logic, so `reset_for_simulator` made every chunk the simulator's alone.
The next use of the card pushed everything it needed again: for the large configuration 2.2 GiB before every product. Round 8 refused a record on the
simulator's store path (design note section 29.2: it costs every store).

### 3.2 The record is kept by the operating system

`turbo/files/include/vgpu/host_gpu_resident.hpp`:

* The host pages behind a chunk the card holds a copy of are **write-protected with userfaultfd in its asynchronous mode** (`UFFD_FEATURE_WP_ASYNC`, Linux
  6.7). The kernel resolves a write fault itself and clears the page's mark; no handler runs and the writer is not signalled. The `PAGEMAP_SCAN` ioctl
  says afterwards which pages were written. This works for the heap arenas (anonymous memory) and for the memfd mappings behind `cuMemMap`.
* When the simulator takes over (`reset_for_simulator`), a chunk whose card copy is valid is marked ("kept") instead of forgotten: the simulator owns it,
  no access asks the gate, and the mark is set **before** the gate lets the simulator through.
* Before the card is used again (`settle_keeps_for_launch` for a kernel launch, `settle_span` for a product's operands), the kept chunks are judged: a
  chunk with all pages still marked and the same host pointer is on both sides and is not pushed; a chunk with a written or discarded page, or with a new
  pointer, lapses and is pushed.
* Order of events for a push: mark first, read the bytes for the card after, so that a write that lands in between is seen at the next judgement.
* A process that cannot watch (kernel older than 6.7, a seccomp profile or sysctl that refuses userfaultfd, or the self-test at start disagreeing) keeps the
  rule before. `WriteWatch::self_test` writes, discards and leaves pages of a private mapping and requires the three answers to be right before anything
  is trusted. `VGPU_HOST_GPU_KEEP=0` turns it off (and the products of 3.3 with it: without the watch every product would push its weights again).

### 3.3 Products on the card

* The cuBLAS shim's `gemm_mixed` (`nvidia/src/cublas_api.cpp`) asks `vgpu_turbo_card_gemm_v1` (in `runtime_api.cpp`, to `Device::card_gemm`, to
  `hostgpu::Runtime::card_gemm`) for half and bfloat16 operands with the result in the operands' type and at least 2^20 multiply-adds. A refusal for any
  reason leaves the host path as it was.
* The kernels are in `turbo/files/tools/card-gemm/host_gpu_gemm.cu` and are shipped as PTX text (`src/runtime/host_gpu_gemm_ptx.inc`, made by
  `tools/card-gemm/regen.sh` with nvcc 13.2, `.version 9.2`), loaded with `cuModuleLoadData` on first use. Sums are in f32 with one rounding to the 16-bit
  type at the end, like the host path. For the transposed-weight shape of a linear layer (`A^T`) a block computes 16 rows with 16 threads per row and a
  reduction in shared memory; the first version (one thread per element) took 1.7 ms for a 512 x 4096 product, this one 0.34 ms.
* `Runtime::card_gemm` settles the operands' chunks, asks `gemm_pays` (section 4), pushes what the card does not hold, launches, pulls the result at once
  (the caller reads it next) and marks the result's chunks as the simulator's.
* Counters: `host_gpu_resident:` and `host_gpu_gemm:` lines in the summary (`VGPU_HOST_GPU_LOG=1` prints one line per product).

### 3.4 What was not sent to the card

* `cublasSgemm`/f32 products, cuBLASLt (`r15-lt` adds host paths there), batched products.
* **Global attention.** PyTorch's SDPA goes through the cuDNN shim on the host; part 4 (`r15-gattn`) makes that path fast on the host. I did not write a
  card path for it. With weights and the KV cache resident it is the natural next product to send; not measured.
* The program's own kernels in these workloads (kept by the 0020 policy, as before).

## 4. The cost rule for a product

`gemm_pays` (unit tested): host seconds = multiply-adds / host rate; card seconds = fixed cost + bytes to move / link rate + multiply-adds / card rate; the
card is asked when the host would take `margin` times longer. Bytes the card has never held are charged at 1/8 (weights are pushed once and used at
every token). Constants (`GemmCosts`): host 1.5e9 multiply-adds/s for n = 1 and 4e8/s otherwise, card 2e10/s, 150 us per call, 4e9 bytes/s, margin 1.5,
floor 2^21 multiply-adds. `VGPU_HOST_GPU_GEMM_MIN_WORK` and `VGPU_HOST_GPU_GEMM_MARGIN` change the floor and the margin; `VGPU_HOST_GPU_GEMM=0` turns the
path off.

**These constants are estimates, not a calibration.** What was measured on the rig (`VGPU_HOST_GPU_LOG=1`, whole call including the pull):

| Product (m x n x k, bfloat16, large configuration) | Calls | Whole call on the card, average |
|---|---|---|
| 512 x 1 x 4096 (decode, 2.1 M multiply-adds) | 314 | 0.35 ms |
| 4096 x 1 x 512 | 141 | 0.27 ms |
| 4096 x 1 x 4096 (16.8 M) | 49 | 0.36 ms |
| 512 x n x 4096, n = 2 to 21 | about 250 | 1.0 to 1.7 ms |
| 4096 x 32 x 4096 (prefill, 537 M; includes the first pushes of the weights) | 11 | 11.8 ms |

(`docs/ergo-card-data/gemm-shapes-big.txt`.) The host side was not timed per call. From the decode totals (0.535 s a token on the host, 0.120 s with the card,
about 4.4e8 multiply-adds a token in 126 products) the host does roughly 1e9 multiply-adds/s for n = 1 on this CPU, the order of the constant.
The card's rate in the rule is far below what the kernel does on large products, and the host rate for n > 1 is below what the AVX2 turbo path does in
prefill, so the rule errs to the host for mid-size products and to the card for none that I saw lose. A calibration per host CPU (AVX-512 in particular)
is open.

## 5. (c) The cost of tracking

`sync_tracking` walked every live range of the memory manager and looked each entry's slot up before every launch that passed the size test (0.4 ms a
launch with PyTorch's allocations). Now:

* `MemoryManager::card_layout_generation()` (patch hunk in `memory.hpp`/`memory.cpp`) counts every change of the set of ranges or of their backing. The
  table of tracked ranges is rebuilt only when the generation changed (`LayoutCache`), and the bytes a launch would push are counted per range.
* Measured, `VGPU_HOST_GPU_LOG=1`, `host_gpu_overhead:` line:

| | kept launches | launches that pass the size test | `decide_s` base | `decide_s` with 0029 |
|---|---|---|---|---|
| mini-Ergo large | 6,474 | 90 | 0.200 s (0.196 to 0.204) | 0.158 s (0.152 to 0.160) |
| mini-Ergo A | 11,249 | 56 | 0.225 s (0.224 to 0.230) | 0.202 s (0.201 to 0.206) |

  Three runs each, products off (`VGPU_HOST_GPU_GEMM=0`) so that only the launch path differs; logits hash equal to base. The difference is 0.47 ms and
  0.41 ms per launch that passes the size test: the walk is gone for those launches (11 and 7 rebuilds of the table in a run, against 90 and 56 walks).
  In these two programs that is 1% of the run or less, because the size test already keeps almost every launch; a program of many mid-size launches
  would gain more, and I did not measure one. The other 0.15 to 0.2 s of `decide_s` is the per-launch verdict and policy path of every kept launch
  (about 25 us a launch), which this patch does not touch (part 3, `r15-launch`, is about per-launch cost in the simulator).

## 6. Proof and tests

* **Unit test** `tests/unit/test_turbo_card_resident.cpp` (7 tests: the layout cache, the watch's self-test and its answers for written, discarded and
  untouched pages, keeping and lapsing of chunks, product extents and the cost rule), run by the `turbo` workflow's "CPU turbo tests" step. The watch tests
  skip themselves where the kernel has no asynchronous write-protect.
* **Simple mode and card-less turbo: same bits.** `scripts/r15/prove_card.sh` runs `scripts/r6prove/prove.sh` for both builds and compares every D2H hash
  and counter file: 70 runs per build (the 16 whole programs and the 19 `bench_turbo` kernels, each in simple and in turbo, `sm_90` code on the H100 profile), 140 files, **0 different**, no run failed (`docs/ergo-card-data/prove.txt`). `prove.sh` runs the shims without `vgpu-enterprise`, so no card is used.
* **Turbo with the card and the new paths off** (`VGPU_HOST_GPU_GEMM=0`, or with `KEEP=0` and `VMM=0` as well): the logits hash is base turbo's
  (`c399d9d0aca97734`) in all 15 runs.
* **Turbo with products on the card: last-bit differences, as turbo allows.** Large configuration, final logits against simple mode: host turbo
  max |diff| 7.0e-2, card 5.5e-2, for logits of magnitude up to 5.4; the top token is the same (`docs/ergo-card-data/smoke/logits-diff-big-smoke.txt`).
  The differences are the order of the f32 sums (the card kernel sums a row in 16 partial sums) and whatever contraction the card's code generator applies.
* `scripts/r15/card_gemm_check.sh` (needs a card; not in CI): 17 products of several shapes, types, transposes, `beta` and leading-dimension gaps, each
  checked against an f64 reference with a bound of one rounding plus the f32 sum's error, in simple, turbo on the host and turbo on the card. 17/17 pass
  in each mode and the bytes in the gaps are unchanged (`docs/ergo-card-data/card-gemm-check.txt`).
* Engine unit tests of the host-GPU logic on the rig with the patch: `test_host_gpu_logic` 149/149, `test_card_gate` 15/15, `test_host_gpu_track` 23/23,
  `test_turbo_offload_policy` 6/6.

## 7. Limits and what was not tested

* A launch of a program kernel on the card still makes every tracked chunk the card's, and the simulator's next launch pulls all of it back. With keeping
  on, the cost test prices that pull as the tracked total. A written-set from the card side would fix it; not built.
* Needs Linux 6.7 and permission for userfaultfd (`UFFD_USER_MODE_ONLY` is enough). Not tested in a container with the default Docker seccomp profile; the
  fallback is the rule before.
* Write-protecting splits transparent huge pages on the pages that are written, and the marks are set and read in runs of contiguous chunks; pool chunks
  are often not contiguous (1,235 marking calls in the large run). Cost of marking and judging was not measured separately.
* The PTX is `.version 9.2`; an older driver refuses it and the path turns itself off for the process (`failed` in the summary). Only the A10G with driver
  620.70 was tested. No test on a card with less memory than the weights.
* A `fork` of a process with a watch was not tested. Two host threads calling cuBLAS at once go through the runtime's lock; not stressed.
* Ollama: only smollm2:135m and granite3.1-moe:1b, 5 fresh servers each, two requests per kind; the counters of a server are lost when it is killed, so the count of products on the card (621 for smollm2) is from one logged run. A 16-bit model larger than smollm2 was not run; neither was a long generation.
* Engine e2e tests (`e2e_host_gpu`) were not rerun.
* `vgpunccl` and `vgpucupti` are not built on this image (the image's NCCL header is older than the shim expects); unrelated to the patch.
