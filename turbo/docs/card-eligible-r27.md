# What the card can run: images, variables of another build, and the window's size (round 27, part H, patch 0065)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Turbo mode with a host GPU only. NVIDIA L4 (sm_89, 58 SMs, 23 GB), g6.4xlarge in us-west-2, driver 620.70.10 (CUDA 13.0 toolkit for the builds).
`~/r26/base` is the branch point fc40461f (r25-fold), `~/r26/fin` is this branch, both built with `scripts/r26/build.sh`. `engine/` is untouched.
This doc was first meant to be `card-jit-r27.md`. Its scope grew past the JIT, so the patch is `turbo/patches/0065-card-eligible.patch`.

Every fix in this part is about eligibility: what the card can run. None of them changes which route a launch takes. That is part J's
per-kernel router (patch 0067).

## Summary

- **The "decides" count (section 1) says stop for image refusals.** Under the default rules, launches refused because no image runs on the card
  are 0 % of the simulator's time on every workload: mini-Ergo (l40s and h100 profiles), bench_fp4, fp4_experts, moe_ergo, swa_decode and the
  three Ollama models.
  - With `VGPU_HOST_GPU_ALL=1` (fit-only admission) they are 0.009 s (moe-cublas), 0.005 s (moe-cublas-grouped) and 0.043 s (bench_fp4-gemm).
  - The count found three other eligibility gaps, which the coordinator asked this part to take instead: (a), (b) and (c) below.
- **(1) Wider retarget and `.version` lowering, kept.**
  - Any newer PTX target (compute_90, sm_90a, sm_120, ...) is now given to an older card with its target rewritten, unless the text uses a form the
    card lacks.
  - A `.version` newer than the driver takes is lowered.
  - On moe_ergo under ALL=1, the 44 (16) launches that stayed in the simulator now run on the card. Their output is bit-identical under verify:
    0 different words in 1.0e10 (3.6e9).
  - The row is slower that way (kernel_loop_s 0.199 s against 0.175 s and 0.176 s for base and A/A). It is a size the default rules keep in the
    simulator anyway.
  - bench_fp4-gemm: its sm_120 PTX now compiles for the L4. Under verify, 16 of 950,272 words fall outside turbo's bound (max_rel 1.1e-4). Under
    ALL=1 alone the launch stays in the simulator (the size rule).
- **(b) The compiled image on disk: see section 2.** The driver's own compute cache, which turbo already plants beside the history, does this job.
  - Cold granite3.1-moe:1b load_s was 35.8 s against ~3 s warm in the count.
  - This patch's own cache of the compiled image was no faster warm (3.70 s against 3.77 s) and 3.7 s slower cold, so it was dropped.
- **(a) Variables of another build (section 3).** On a simulated H100 the card gets PyTorch's sm_86 cubins and the simulator runs the sm_90 ones.
  Their assert strings sit at other offsets, so every elementwise module was refused.
  - Each variable is now matched (named ones by name, compiler literals by their bytes), and each reference is patched to the simulator's copy.
  - The matching found that PyTorch's sm_86 build of `vectorized_elementwise_kernel<8,...>` is an assert-only stub ("supports only sm_90 and
    sm_10x"). Those kernels stay refused, one by one, by the string they read.
  - Under verify with ALL=1 on a short mini-Ergo, 1,059 more launches reach the card (2,380 against 1,321). Output hash is unchanged, 0 words
    outside the bound, max_rel 2.5e-7 (as without the change).
  - Under the default rules decode is unchanged: mini-B 9.53 against 9.46/9.46 tok/s (base and A/A), A 20.6 against 20.3/20.3, h2048 25.0 against
    24.9/24.8. Those launches are now kept by the policy and rent rules instead.
- **The ALL=1 collapse is not an image problem.** h100 mini-Ergo under ALL=1 on base runs at 0.02 to 0.1 tok/s (h2048: 836 s). The l40s rows
  collapse the same way (h1024 143 s, h2048 391 s) with no image or layout refusal at all.
  - Part J traced it to the round 26 fold bug: 0061's lib_call settles and resets for the simulator on every cuBLAS product while the card holds
    the memory.
  - It is fixed in patch 0067 (r27-route 1bdff5f2). With 0067, plain ALL=1 on the L4 gives h1024 19.3 and h2048 17.9 tok/s (part J's numbers).
  - The ALL=1 rows here are base numbers, labelled as such.
- **(c) smollm2:135m's "memory larger than the card" (section 4).** This was the round 26 spread measuring a window with address reservations by
  its span (32.4 GiB under ggml's reserved pools on a 23 GB card). Once on, the spread kept every launch in the simulator. It now measures the
  sum of the live ranges.
  - smollm2:135m warm decode went from 5.0 to 306 tok/s, and warm prefill from 137 to 562 tok/s, with the same text (5 rounds, A/A 5.0).
  - The card's error on those launches is the one round 26 measured, identical under verify in both builds: 2,991,145 words outside the bound,
    max_rel 1035, in ggml's f16-accumulating `mul_mat_vec_f`.
  - granite3.1-moe:1b and smollm2:latest are within about 3 % (section 4.3).
- **Simple mode and card-less turbo are unchanged** (section 5).

## 1. The decides count (base fc40461f, one run each)

Method: `scripts/r27/count.sh` runs each workload once with `VGPU_HOST_GPU_LOG=1`, under the default rules and with `VGPU_HOST_GPU_ALL=1`, pinned to
vCPUs 0-15. `scripts/r27/count.py` sums the `host_gpu_kept:` lines (each kept kernel's launches, simulator seconds and reason) and sorts the
image refusals by kind.

The full table is `card-eligible-r27-data/count/COUNT.md`, and the logs are in `count-logs.tgz` beside it. The Ollama servers are killed
without a summary line, so their rows come from the per-launch lines (`host_gpu: ... stays in the simulator: ...`).

| workload (GPU profile) | default: image-refused launches / share of sim_s | ALL=1: image-refused launches / sim_s / share |
|---|---|---|
| mini-Ergo h1024, h2048, h4096 decode (l40s) | 0 / 0 % | 0 / 0 % (h4096 ALL not run) |
| mini-Ergo h2048 decode, A, B (h100) | 0 / 0 % | 0 / 0 % (but see the variables row below) |
| bench_fp4 gemv / gemm (rtx5090) | 0 / 0 % | gemv 0; gemm 1 launch, 0.043 s, 100 % (sm_120/sm_120a PTX) |
| fp4_experts 4 / 16 layers (rtx5090) | 0 / 0 % | 0 / 0 % |
| moe_ergo cublas / cublas grouped (h100) | 0 / 0 % | 44 launches, 0.009 s, 100 % / 14 launches, 0.005 s, 68 % (sm_90 SASS and compute_90 PTX) |
| swa_decode 4096 / 32768 (h100) | 0 (no launch reaches the verdict: cuDNN and host paths) | 0 |
| Ollama granite3.1-moe:1b, smollm2:latest, smollm2:135m (a10g) | 0 | 0 (the card is given ggml's compute_89 PTX, compiled by the driver) |

Every workload is under the brief's 5 % threshold with the default rules, so the JIT work stops here. The count found three neighbouring gaps:

| what | where | default | ALL=1 |
|---|---|---|---|
| "module variables: __unnamed_1 is laid out differently in the card's image" (26 elementwise kernels) and "fit: more threads in a block than the kernel can run" (1 cub kernel) | mini-Ergo on h100 | mini-B 0.151 s of 0.543 s (28 %); h2048 and A 0 % | 100 % of sim_s (h2048 0.801 s, A 0.666 s, B 0.919 s) |
| the driver's JIT of ggml's PTX at load | Ollama | granite load_s 35.8 s cold, 3.3 s warm; smollm2:latest 13.2 s and 3.0 s | |
| "does not fit the card: the simulator's memory is larger than the card's" | smollm2:135m | 4,076 launches | 11,423 launches |

Decode on base, for reference. These are one run each, and the ALL=1 runs are slow because of the fold bug that 0067 fixes:

| row | default | ALL=1 (base) |
|---|---:|---:|
| h100 mini-h2048 decode | 19.3 tok/s, 5.3 s | 0.021 tok/s, 836 s |
| h100 mini-A | 15.5 tok/s, 4.0 s | 0.098 tok/s, 176 s |
| h100 mini-B | 7.9 tok/s, 5.7 s | 0.015 tok/s, 604 s |
| l40s mini-h1024 decode | 23.4 tok/s, 6.1 s | 0.132 tok/s, 143 s |
| l40s mini-h2048 decode | 19.2 tok/s, 5.3 s | 0.051 tok/s, 391 s |

The cub kernel's refusal (`DeviceSelectSweepKernel<policy_hub<...>::Policy1000, ...>`) stands. The program chose its block size from the
simulated sm_90 device's tuning policy. The sm_86 build of the kernel is compiled with the `__launch_bounds__` of the sm_86 policy, so the card
cannot launch that block size with it. Only a compute_90 PTX of the kernel would run that shape on the L4, and PyTorch cu130 ships none.

## 2. (1) The wider retarget and `.version`, and (b) the compiled image on disk

### 2.1 The change (`include/vgpu/host_gpu_r27_jit.hpp`, `src/runtime/host_gpu_r27_jit_members.inc`, hunks in `host_gpu.cpp`)

- `r27_pick_wide_retarget`: with no image the card runs as it is, any PTX whose target is newer than the card is given to it with its `.target`
  rewritten to the card's sm. Of several, the lowest target above the card is taken; a plain target before an `f` one before an `a` one.
- It is refused when the text uses a form the card's architecture lacks (`r27_retarget_refusal`): the sm_90-and-later forms `scan_ptx_for_card`
  already refused, cluster directives anywhere in a statement, and the forms ptxas rejects below sm_90, sm_89 and sm_80.
- `r27_lower_ptx_version`: a `.version` newer than the driver takes (from `cuDriverGetVersion`) is lowered to the driver's. The driver's compiler
  is the feature check: a text that uses anything newer fails to load, and the module stays in the simulator as before.
- Switch: `VGPU_HOST_GPU_JIT_WIDE=0` restores the rule before this patch (only plain `.target sm_90` on an sm_80/86/87 card). Summary line:
  `host_gpu_jit:`.

### 2.2 Measured, ALL=1 (5 alternating rounds, median (range); `fin_all_off` is `VGPU_HOST_GPU_JIT_WIDE=0`)

Final build, `card-eligible-r27-data/ab27/all-*.jsonl`. Every run's output hash matches its base runs.

| row | variant | kernel time s | wall s | launches card / sim |
|---|---|---:|---:|---|
| moe_ergo cublas (h100, kernel_loop_s) | base_all | 0.175 (0.173-0.175) | 1.60 | 0 / 44 |
| | base_all_again | 0.176 (0.176-0.177) | 1.60 | 0 / 44 |
| | fin_all | 0.199 (0.199-0.200) | 1.87 | 44 / 0 |
| | fin_all_off | 0.176 (0.174-0.177) | 1.61 | 0 / 44 |
| moe_ergo cublas grouped (h100) | base_all | 0.173 (0.171-0.175) | 1.60 | 0 / 16 |
| | base_all_again | 0.172 (0.171-0.173) | 1.60 | 0 / 16 |
| | fin_all | 0.184 (0.183-0.184) | 1.86 | 16 / 0 |
| | fin_all_off | 0.172 (0.171-0.173) | 1.60 | 0 / 16 |
| bench_fp4 gemm full (rtx5090, kernel_s) | base_all | 0.042 (0.042-0.043) | 0.166 | 0 / 1 |
| | base_all_again | 0.042 (0.042-0.044) | 0.166 | 0 / 1 |
| | fin_all | 0.041 (0.041-0.045) | 0.165 | 0 / 1 |
| | fin_all_off | 0.042 (0.041-0.042) | 0.165 | 0 / 1 |

The launches the retarget makes eligible do reach the card under ALL=1, and there they are slower: moe_ergo +0.024 s of kernel loop (+14 %) and
+0.27 s of wall time, the grouped row +0.012 s. These are small launches (0.009 s of simulator time in all), so the card's load and copies cost
more than they save. The default rules keep them in the simulator, and choosing the route is part J's router. The change only makes them eligible.

Under verify (`VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_VERIFY=1`, one run each):

| row | launches card | words compared | words different | words outside the bound | max_abs | max_rel |
|---|---:|---:|---:|---:|---:|---:|
| moe_ergo cublas | 44 | 9.99e9 | 0 | 0 | 0 | 0 |
| moe_ergo cublas grouped | 16 | 3.63e9 | 0 | 0 | 0 | 0 |
| bench_fp4 gemm full | 1 | 950,272 | 14,383 | 16 (1 kernel) | 2.3e-3 | 1.1e-4 |

The bench_fp4 launch is the one with an error. It is an sm_120 FP4 GEMM whose PTX is retargeted to sm_89 and compiled by the driver; the 16 words
past turbo's bound are reported here and are not hidden. Without verify, ALL=1 keeps that launch in the simulator (the size rule), so no run in
this doc gives the program the card's answer for it. Should a policy ever send it to the card, its error is the row above.

### 2.3 (b) The compiled image on disk: dropped

The first version of 0065 kept the card's compile of each retargeted PTX in a file of its own (keyed by the text's hash, the card's sm and the
driver's version). Turbo already plants the driver's compute cache beside the history (`CUDA_CACHE_PATH=<history>/cuda-cache`, round 26), and the
count's cold numbers (granite3.1-moe:1b load_s 35.8 s, smollm2:latest 13.2 s, against ~3 s warm) are that driver cache at work.

granite3.1-moe:1b, each variant with its own fresh history directory, 3 runs in order (run 0 cold), one round, build with the cache:
`card-eligible-r27-data/ab27-cachebuild/cache-granite.jsonl`.

| variant | run 0 (cold) load_s | run 1 load_s | run 2 load_s | decode tok/s (runs 1-2) |
|---|---:|---:|---:|---|
| this patch's cache only (`CUDA_CACHE_DISABLE=1`) | 39.36 | 3.71 | 3.70 | 233.5, 229.4 |
| the driver's cache only (this patch's off) | 35.69 | 3.77 | 3.77 | 231.0, 235.0 |
| both | 39.42 | 3.72 | 3.70 | 231.9, 235.6 |
| base (fc40461f, the driver's cache) | 35.77 | 3.72 | 3.72 | 229.1, 233.5 |

Warm, the patch's cache is within 0.07 s of the driver's (and base is between them). Cold, it is 3.7 s slower, because it compiles through the
driver's linker and then loads the result. It does not beat the driver's warm cache, so it was removed (code, switch, stand-in linker and its stub
test). `VGPU_HOST_GPU_JIT_CACHE` and `VGPU_HOST_GPU_JIT_CACHE_DIR` no longer exist.

## 3. (a) Variables of another build

### 3.1 What was refused, and why matching by layout fails

With a simulated H100 on the L4, the simulator runs PyTorch's sm_90 cubins and the card is given the sm_86 ones, the best its sm_89 can load
(`pick_card_image`). Since round sp66 the card's references to module variables are patched to the simulator's copies. That was done section by
section (`card_image_at_sim_addresses`), which is only right when both builds lay their variables out alike (`variable_layout_mismatch`).

PyTorch's builds do not. Every elementwise module holds compiler literals (`__unnamed_N`, `$str`, `$str$N`: assert messages, file names,
function names), and each build numbers and places them differently. Example: CompareEQKernel.cu has 115 literals in the sm_86 cubin and 69 in
the sm_90 cubin. The sm_86 cubin's `$str$8` is "false" (6 bytes), and the sm_90 cubin's `$str$8` is a 44-byte file name.

### 3.2 The change (`include/vgpu/host_gpu_r27_vars.hpp`, `src/runtime/host_gpu_r27_vars_members.inc`, hunks in `host_gpu_image.hpp` and `host_gpu.cpp`)

When the layouts differ, `r27_match_vars` matches every variable of the card's image with one of the simulator's:
- **Named variables:** by name, with the same section and size.
- **Literals:** by section, size and bytes. Equal duplicates are the same constant, and the one at the lowest offset is used.
- **Constant banks:** must keep their layout. The bank is still copied whole before each launch.

Each relocation is then patched with the simulator's address of the variable it falls in (the `moved` callback of
`card_image_at_sim_addresses`). A reference that falls in no variable refuses the module, and so does a named variable with no match.

The matching found something the layout check had hidden. In the sm_86 build, `at::native::vectorized_elementwise_kernel<8, ...>` is an
assert-only stub. Its whole body loads the string "false && \"Fatal! vectorized_elementwise_kernel<8,...> supports only \" \"sm_90 and
sm_10x. ...\"" from `c[0x4][0x490]` and calls `__assertfail`. That string is absent from the sm_90 build, where the kernel is real.

A simulated H100 makes PyTorch pick the vec8 kernels. Running the sm_86 stub on the card would assert. Under turbo's section 20 rule, a card
assert is the program's own failure, so that would be a wrong failure.

So a literal with no equal is not a reason to refuse the module. Its references are left to the driver (`kLeaveToDriver`: the card's own copy
holds the same bytes), and every kernel that can read it is refused alone:
- its code references the string;
- it reads the constant-bank slot holding the string's address (`c[bank][offset]` within the 8-byte slot);
- it does an indexed `LDC` of that bank, or reads a bank chosen by a register;
- it calls a function whose code is not in the module, other than the driver's externs (`__assertfail`, `vprintf`).

Each kernel is worked out when it is first judged. A first version decoded every kernel of the module up front and cost mini-B 7 % of its
prefill (79.0 against 85.0 tok/s, 5 rounds), so it was made lazy.

Switch: `VGPU_HOST_GPU_VARS_MOVE=0` restores the module refusal of round sp66. The summary line is `host_gpu_vars:` (modules, named, literals,
literal_dups, moved, unmatched, kernels_refused, kernels_kept).

### 3.3 Measured (5 alternating rounds, 1 warm-up round not kept, pinned to vCPUs 0-15, median (range))

Default rules. `fin_off` is fin with `VGPU_HOST_GPU_VARS_MOVE=0`, and `base_again` is the A/A control.
Data: `card-eligible-r27-data/ab27-cachebuild/h100-*.jsonl` and `verify-h100-mini-short.jsonl` (these rows load cubins only, so the dropped disk cache never ran in them).

| row | variant | decode tok/s | prefill tok/s | wall s | launches card / sim | vars kernels refused / kept |
|---|---|---:|---:|---:|---|---|
| h100 mini-B | base | 9.46 (9.43-9.56) | 84.9 (84.6-85.3) | 5.56 | 0 / 17,438 | |
| | base_again | 9.46 (9.41-9.54) | 85.1 (84.0-85.5) | 5.57 | 0 / 17,438 | |
| | fin | 9.53 (9.47-9.59) | 84.9 (84.5-85.2) | 5.56 | 0 / 17,438 | 2 / 4 |
| | fin_off | 9.52 (9.45-9.55) | 85.2 (84.8-85.6) | 5.56 | 0 / 17,438 | |
| h100 mini-A | base | 20.3 (20.0-20.5) | 61.2 (61.1-61.6) | 3.77 | 0 / 20,929 | |
| | base_again | 20.3 (20.1-20.4) | 61.3 (61.2-61.6) | 3.78 | 0 / 20,929 | |
| | fin | 20.6 (20.4-20.8) | 61.8 (61.1-61.8) | 3.75 | 0 / 20,929 | |
| | fin_off | 20.5 (20.3-20.8) | 61.5 (61.3-61.5) | 3.76 | 0 / 20,929 | |
| h100 mini-h2048 decode | base | 24.9 (24.6-25.3) | 30.3 (29.7-30.5) | 5.09 | 0 / 19,681 | |
| | base_again | 24.8 (24.7-25.1) | 30.2 (30.2-30.5) | 5.11 | 0 / 19,681 | |
| | fin | 25.0 (24.6-25.2) | 30.4 (30.1-30.7) | 5.09 | 0 / 19,681 | |
| | fin_off | 25.0 (24.5-25.3) | 30.4 (30.4-30.8) | 5.09 | 0 / 19,681 | |

All differences are inside the A/A spread. With the default rules no launch of these rows reaches the card: the kernels the change makes
eligible are kept by the size and rent rules instead. In mini-B, 0.12 s of simulator time moved from "safety: module variables" to "rent: the
module's card image is not paid for yet" in a smoke run.

Every run of every variant, base included, gives 2 to 5 distinct output hashes over 5 runs. Turbo is not bit-exact run to run here (the
cuBLAS products' card path is taken by history). That is not this change.

**Error, and what reaches the card (`VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_VERIFY=1`, `mini_ergo.py --prompt 16 --new 2` on h100, one run each).**
Every launch on the card is also run by the simulator and compared. A short run is used because ALL=1 on this base is slow (the fold bug, fixed
in 0067).

| variant | launches card / sim | words compared | words different | words outside the bound | kernels outside | max_abs | max_rel | output sha | host_gpu_vars |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| fin (vars on) | 2,380 / 3,891 | 9.73e10 | 3,549 | 0 | 0 | 3.8e-6 | 2.49e-7 | 8916cf70a5551353 | 15 modules, 2,441 literals (2,392 moved), 15 unmatched, 10 kernels refused, 16 kept |
| fin_off (vars off) | 1,321 / 3,891 | 5.41e10 | 3,268 | 0 | 0 | 6.0e-8 | 2.49e-7 | 8916cf70a5551353 | off |

1,059 more launches ran on the card, every one compared, with no word outside turbo's bound and the same output. The 10 refused kernels are the
vec8 stubs the run met.

## 4. (c) smollm2:135m: "the simulator's memory is larger than the card's"

### 4.1 Cause

Round 26's spread (patch 0063, `spread_take`) measures the simulator's live memory to decide whether the whole window fits the card. It took
`lay.hi - base`, the span from the window's start to its highest live byte.

ggml's CUDA backend under Ollama reserves virtual address ranges for its pools (`cuMemAddressReserve`, VMM). On the a10g profile the span reached
32.4 GiB, while the bytes live were well under the L4's 23 GB. Once the spread decided "larger than the card", every later launch was refused
with `fit_refuse(Memory)`: 4,076 launches in the count's default run, 11,423 with ALL=1.

### 4.2 The change (`r27_window_live` in `host_gpu_r27_vars.hpp`, hunks in `host_gpu_r26_big_members.inc` and `host_gpu.cpp`)

When the window holds reservations (`im.vmm && mem.reserved_ranges() != 0`), the live size is `lay.total`, the sum of the live ranges, not the
span. A window with no reservations is measured as before. Switch: `VGPU_HOST_GPU_LIVE_SUM=0` restores the span.

### 4.3 Measured (`scripts/r15/r15_ollama.py` requests, a10g profile, 5 alternating rounds, median (range))

`fin_off` is fin with `VGPU_HOST_GPU_LIVE_SUM=0`; `base_again` is the A/A control. Decode and prefill are the warm request's (the second request on
a loaded model). Data: `card-eligible-r27-data/ab27/ollama-*.jsonl`.

| model | variant | load s | warm prefill tok/s | warm decode tok/s | text |
|---|---|---:|---:|---:|---|
| smollm2:135m | base | 2.22 (2.21-2.23) | 137.4 (137.0-138.0) | 5.0 (4.98-5.02) | same in every run |
| | base_again | 2.23 (2.21-2.23) | 137.6 (111.6-138.1) | 5.0 (5.0-266.4) | |
| | fin | 2.25 (2.23-2.25) | 562.0 (559.3-571.3) | 306.4 (299.8-311.8) | |
| | fin_off | 2.25 (2.24-2.25) | 137.3 (137.0-137.8) | 5.02 (4.98-5.02) | |
| granite3.1-moe:1b | base | 3.73 (3.72-3.74) | 712.4 (691.9-738.3) | 234.3 (227.3-235.1) | same in every run |
| | base_again | 3.74 (3.73-3.75) | 694.4 (688.0-705.3) | 237.1 (233.4-239.8) | |
| | fin | 3.78 (3.78-3.79) | 716.2 (692.3-730.9) | 230.5 (226.8-235.5) | |
| | fin_off | 3.78 (3.78-3.78) | 715.5 (684.0-742.8) | 229.2 (227.0-232.8) | |
| smollm2:latest | base | 3.65 (3.63-3.66) | 3978 (3899-4030) | 124.5 (124.4-126.4) | same in every run |
| | base_again | 3.65 (3.63-3.66) | 3951 (3890-3963) | 125.0 (123.8-125.4) | |
| | fin | 3.68 (3.67-3.71) | 3926 (3917-4002) | 125.3 (124.2-125.8) | |
| | fin_off | 3.69 (3.69-3.70) | 3944 (3853-3988) | 125.4 (124.2-126.6) | |

- **smollm2:135m:** warm decode goes from 5.0 to 306 tok/s (61x) and warm prefill from 137 to 562 tok/s, with the same text in every run.
  `fin_off` gives back base's numbers, so the gain is the live sum.
  - One of base_again's five runs reached 266 tok/s. The span test depends on where ggml's reservations land, so on base it does not trigger in
    every process.
  - On the build that still had the disk cache, the same rows gave base 5.0, fin 311 and fin_off 268 (5.0-271.5), with 3 of 5 runs fast
    (`ab27-cachebuild/`).
- **granite3.1-moe:1b:** warm decode is 1.6 % to 2.8 % lower in fin than in base and base_again (230.5 against 234.3 and 237.1). The ranges
  overlap. `fin_off` is as low, so this is not the live sum, and the cause was not found. Load is 0.05 s longer, with ranges that do not overlap.
- **smollm2:latest:** decode, prefill and load are within the A/A spread (load +0.03 s).

### 4.4 Error

`scripts/r26/verify_oll.sh` (one server with `VGPU_HOST_GPU_VERIFY=1`: every launch on the card is also run by the simulator and compared):

| build | card launches | words compared | words different | words outside the bound | max_abs | max_rel | where max_rel is | warm text |
|---|---:|---:|---:|---:|---:|---:|---|---|
| base (fc40461f) | 10,449 | 1.24e12 | 5,492,658 | 2,991,145 | 0.058 | 1035 | `mul_mat_vec_f<half,...,256>` | " began to read. \"Ah, yes" |
| fin (0065) | 10,449 | 1.24e12 | 5,492,658 | 2,991,145 | 0.058 | 1035 | `mul_mat_vec_f<half,...,256>` | the same |

The two builds give identical figures. Verify turns the size policy off and sends every launch it can to the card in both builds, so the spread
never decided anything here. The error is the one round 26 reported for this model (`card-home-r26.md` section 3.3: 2,989,496 outside, max_rel
1035): ggml's f16-accumulating matrix-vector kernel on values near zero.

What 0065 changes is that the timed runs now meet this error too. Before, the span test kept them in the simulator. The text of every timed run is
the same as base's (section 4.3). Turbo is not bit-exact; `VGPU_HOST_GPU_LIVE_SUM=0` restores the old behaviour.

## 5. The ALL=1 collapse is the round 26 fold bug, fixed in 0067

The count's ALL=1 rows on base are very slow: h100 mini-h2048 0.021 tok/s (836 s), l40s h1024 0.132 tok/s (143 s), l40s h2048 0.051 tok/s
(391 s). The l40s rows have no image or variable refusal at all, so this is not an eligibility problem.

Part J traced it. On base fc40461f, 0061's `lib_call` runs `settle` and `reset_for_simulator` on every cuBLAS product while the card holds the
memory, so each product pulls all memory back from the card. Patch 0067 (branch r27-route, 1bdff5f2) fixes it. With 0067, plain ALL=1 on the L4
gives h1024 19.3 tok/s and h2048 17.9 tok/s, with every launch on the card (part J's numbers, not measured here).

The ALL=1 numbers in this doc are base (or fin over the same base) numbers and are labelled so. This branch does not carry 0067, so its own ALL=1
rows still pay that bug. That is why the variables error check in section 3.3 uses a short run.

## 6. Simple mode and card-less turbo are unchanged

On the final build (the one without the disk cache, branch head):

- **`scripts/r27/prove65.sh ~/r26 <out> 1`** (scripts/r6prove/prove.sh's way, as prove61/prove63):
  - 16 whole programs and the 19 bench_turbo kernels;
  - simple mode and turbo, with no card seen (`VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent`), base fc40461f against fin;
  - every D2H hash and counters file compared.
  - Result: `files=140 different=0 empty_hash_files=0 rc_nonzero_base=0 rc_nonzero_fin=0`.
  - Logs: `card-eligible-r27-data/prove65/`.
- **Unit tests on the rig:** `test_turbo_card_jit_r27` 5/5, `test_turbo_vars_r27` 6/6, `test_turbo_merc_image` 3/3.
  - All three are listed in `.github/workflows/turbo.yml` targets and its `-R` regex.
- **Stand-in driver** `nvidia/tests/e2e/run_host_gpu_stub.sh`: `STUB_RC=0`.
  - It covers the wide retarget to sm_75 and sm_89, `im_wide80`, `im_none` under `VGPU_HOST_GPU_JIT_WIDE=0`, and the `.version` lowering and its
    refusal with no driver version.
  - In each case the output is the same as with the mode off.
- **`turbo/tools/check.sh`:** "turbo layer reproduces public resolved (615 files checked)".

The variables change and the live sum act only where a card image is chosen or a card window is measured. The retarget and `.version` changes
act only on PTX given to a card. None of this code runs in simple mode or without a card, which the 140 files confirm.

## 7. Not tested

- The variables change and the live-sum change together with patch 0067's router. This branch is cut from fc40461f, and every ALL=1 row here
  pays the fold bug of section 5. Decode with 0067 plus 0065 was not measured.
- A simulated H100 under the default rules sends no launch to the card in either build (section 3.3). The change's gain there depends on part J's
  routing, which is not measured here.
- Cards other than the L4 (sm_89): the wider retarget's refusal list for sm_75 and sm_80/86 is unit tested and stub tested only.
- A driver older than the PTX's `.version` on a real card: only the stand-in driver (`STUB_PTX_ISA`) was tested. The L4's driver 620.70.10 takes
  every `.version` met here.
- bench_fp4 gemm on the card outside verify: its error is measured (section 2.2), but no policy run sends it there.
- smollm2:135m's error run sets `GGML_CUDA_DISABLE_FUSION=1`, as round 26's `verify_oll.sh` does for this model; its error with fusion on
  was not measured. Ollama models other than the three listed were not run.
- One run per variant for the count (section 1) and the verify rows; the cache comparison (section 2.3) is one round of three runs.

## Data and scripts

- `card-eligible-r27-data/count/`: the count (COUNT.md, count-logs.tgz), from `scripts/r27/count.sh` and `count.py`.
- `card-eligible-r27-data/ab27/`: the final build's jsonl rows (jit, oll) from `scripts/r27/ab27.sh`, tables from `scripts/r27/table27.py`.
- `card-eligible-r27-data/ab27-cachebuild/`: the vars, verify, Ollama and cache rows measured on the build that still had the disk cache. The vars
  rows load cubins only and never reach that code; the cache rows are section 2.3.
- `card-eligible-r27-data/verify135/`, `prove65/`: the error runs and the proof summaries.
