# Round 29 part B: Qwen4 prefill (patch 0092, VGPU_HOST_GPU_PREFILL4) and verify mode on large models (VGPU_HOST_GPU_VERIFY_NARROW)

Branch `r29-qwen4prefill` on `r29-stmatrix` (= `origin/r28-fold-ergo` ac5e121e with part N's stmatrix rule restored in 0070, see below). Patch
`turbo/patches/0092-qwen4-prefill.patch` (after 0086, before 0090), files `turbo/files/include/vgpu/host_gpu_r29_{prefill4,verify}.hpp`,
`turbo/files/src/runtime/host_gpu_r29_{prefill4,verify}_members.inc`, `turbo/files/nvidia/src/cublas_r29_prefill4.inc`, unit tests
`test_turbo_prefill4_r29`, `test_turbo_verify_r29`, stand-in `nvidia/tests/e2e/host_gpu_r29_trsm.cu`. Rig: AWS g7e.4xlarge us-east-2 (RTX PRO 6000
Blackwell Server Edition, sm_120, driver 620.70.10, 16 vCPU, 128 GiB), torch 2.14.1+cu130, transformers 5.27.0.dev0. Model Qwen4-35B-A3B-FP8,
89-token lighthouse prompt, 1-token warm, 8 new tokens, `--use-kernels off`, profile `nvidia/rtx-pro-6000-server`. Scripts: `scripts/r29-qwen4prefill/`.
Every number here is measured on this rig.

## 0. stmatrix (r29-stmatrix)

The fold left out part N's stmatrix admission (r28-models d731eeff). Without it, Triton's `w8a8_block_dynamic_fp8_matmul_grouped_kernel` (Qwen4's
prefill experts) was refused (`stmatrix`, class never) and simulated on the CPU: the card prefill did not finish its warm generation in 8 minutes.
Main had 0070 replaced with r28-foldn 193c0364's version on branch `r29-stmatrix` (8237d541): rule, unit checks, stand-in 49c; later patches'
context regenerated (context only). Proofs on this rig: check.sh 615 files, unit 102/102 + 11/11, all 10 stand-in suites PASS, 140 files against
ac5e121e 0 different.

## 1. Where the card prefill went (nsys, native against card)

`nsys_q4.sh`: capture from the `warm` NVTX range; native with CUDA tracing, card with NVTX + OS runtime + CPU samples on the profiling build (an NVTX
range per real-driver call, card launches named by cuFuncGetName). `prefill_split.py` cuts the `prefill` range (prompt in to token 1).

| | prefill wall (under nsys) | kernels / card launches | D2H copies | notes |
|---|---:|---:|---:|---|
| native | 197.7 ms | 9,206 | 2 | busy 39.6 ms |
| card, 0090 setting (stmatrix tree) | 625.1 ms | 7,779 | 6,622 (108 ms in copies) | 2,009 cuCtxSynchronize |
| card + PREFILL4 | 337.3 ms | 7,779 | 622 | |

Kernel by kernel (`kcompare.py`) every torch kernel count is the same on the card as natively; the native-only names are cuBLAS's internals (the
products go to the card's cuBLAS through patch 0061) and `batch_trsm_left_kernel` (60 in the prefill): cuBLAS triangular solves
(`cublasStrsmBatched`, torch.linalg.solve_triangular in transformers' chunked gated-delta rule of the 30 linear-attention layers). The cuBLAS shim
computed those on the host (`trsm_one`, double): every batch entry's A and B pulled off the card (`fetch`), the result pushed back. 24% of the main
thread's CPU samples in the prefill were inside it, plus the copies.

## 2. The fix: VGPU_HOST_GPU_PREFILL4 (off by default)

cublasStrsm_v2 / Dtrsm_v2 / StrsmBatched / DtrsmBatched become a LibCall of kind `kTrsm` handed to patch 0061's `lib_call` (operands pushed where the
card's copy is stale, B pulled back or left card-homed as for products); `lib_run` calls the card's own cuBLAS. The measured rule is not asked
(the operands live on the card; the host path would pull them), and neither is the libraries' minimum work (VGPU_HOST_GPU_LIBS_MIN_WORK). Off: the shim's host path as before. Runs only where 0061's library path is live
(under VGPU_HOST_GPU_DEFAULTS=0 the card cuBLAS is never loaded on this run: `host_gpu_libs loaded=0`, so PREFILL4 does nothing there).

## 3. Before/after (q28.py, 3 runs, variants alternated, tree p4 = 41add8ca)

| variant | prefill tok/s median (range) | x native | steady decode tok/s | whole s | text, ids_sha |
|---|---:|---:|---:|---:|---|
| native | 690.5 (684.8-692.8) | 1.00 | 11.43 (11.28-11.43) | 87.8 | "Elise Halvorsen, who had", 085a24b7 |
| a: 0090 card setting | 153.7 (152.8-156.1) | 4.49x | 5.42 (5.34-5.49) | 109.2 | "Elise Marchand, who had lost", 098d3dad |
| b: a + PREFILL4=1 | 314.4 (313.7-321.4) | 2.20x | 5.42 (5.41-5.56) | 109.3 | "Elise Halvorsen, who had", 085a24b7 (native's ids) |
| d0: DEFAULTS=0 control | 50.4 (50.1-50.5) | 13.7x | 6.68 (6.62-6.72) | 111.8 | "Elise Marchand, who had buried", 6ec06586 |
| d0b: d0 + PREFILL4=1 | 50.8 (49.5-51.0) | 13.6x | 6.73 (6.56-6.78) | 112.5 | same as d0 |

A/A: the three a runs span 2.1%. b gives native's token ids exactly (the host trsm in double gave a different 3rd token). Every b run:
`host_gpu_prefill4: on=1 trsm_calls=120 entries=7680 refused=0`. Data: `docs/qwen4prefill-r29-data/`.

What is left of the prefill gap (card + PREFILL4 under nsys, 337 ms against 198): torch + python on the host thread (as natively), 3,850
cuMemcpyDtoD (native 268), the launch path (try_launch 11% of samples), lib_call 9%, simulator copies (vgpu::exec 12%); no single piece over ~12%.

## 4. Verify mode on large models (VGPU_HOST_GPU_VERIFY_NARROW, off by default)

Why it was 7.3 s per tensor: under VGPU_HOST_GPU_VERIFY every launch copied ALL live device memory back (cuMemcpyDtoH of every range), reset every
allocation to the host, and compared all live memory after the simulator's run (19 verified launches measured: 55.4-55.7 GiB compared each, 9.3-9.8
s apart; perf: 19% in cuMemcpyDtoH, 33% in memcpy/memcmp). The weight load is transformers stacking experts (CatArrayBatchedCopy), one launch per
tensor, so the load was O(launches x live bytes).

NARROW=1: the launch's own allocations (named by an 8-byte word of its argument bytes) up to VGPU_HOST_GPU_VERIFY_NARROW_MAX MiB (default 64) are
compared as before; every other allocation keeps its card copy, and what the simulator writes there (the chunks it dirtied) is copied back from the
card and compared after the run. NARROW=check also compares the untouched chunks and counts misses. The cap is needed because PyTorch's expandable
segments hold every tensor, all 55 GiB of weights, in one allocation. Result: the Qwen4 verify load finished in 3:15 (was projected 2 h 40 min),
2-640 MB compared per launch instead of 55 GiB.

The whole Qwen4 verify run (vnar.sh, NARROW=1, the card setting, tree p4) now finishes: load 144.6 s, warm 676.8 s, prefill 182.6 s, 8 tokens in
360 s after the warm; whole run about 22 minutes. Every launch both ways (56,205 card, 56,205 simulator). Error figure (host_gpu_turbo): 111,359,524,865
words compared, 7,243,281 different (6.5e-5), 3,348 outside tolerance in 3 kernels, 910 subnormal, max_abs 0.0156, max_rel 1.04; narrow: 2,091,694
chunks the simulator wrote outside the launches' own allocations compared after the run, 1,692 differing; copy 8.2 s, compare 25.6 s. Text
"Elise Marchand, who had lost" (the simulator's results are kept: row a's text).

PREFILL4 has no effect on a VERIFY run (lib_call refuses under verify). Its own error figure, with the card's cuBLAS compared call by call
(VGPU_HOST_GPU_LIBS_VERIFY=1, row b, one run): 5,705 cuBLAS calls verified (products and the 120 trsm), 2,680 differing, 509,178,240 elements,
99,568,551 differing, worst_rel 2.80, mean relative of the differing 1.5e-3, worst_abs 2, wrong 0 (the shim's host result is kept: text
"Elise Marchand, who had lost").

## 5. Proofs

On the rig, 0092 tree at 74d5f4d5 (p4b): turbo/tools/check.sh "turbo layer reproduces public resolved (615 files checked)"; unit lists turbo
104/104 (with test_turbo_prefill4_r29 and test_turbo_verify_r29) and host_gpu 11/11; the 10 stand-in suites rc=0, 0 FAIL, including step 59c of
run_host_gpu_stub.sh (VERIFY_NARROW) and step 7 of run_host_gpu_r28_libs2_stub.sh (PREFILL4 on a stand-in cuBLAS trsm); 140-file proof
(prove92.sh, no card) against r29-stmatrix: switches unset 0 different, PREFILL4=1 + VERIFY_NARROW=1 0 different, no empty hash, no non-zero rc.
Timed rows were on tree p4 (41add8ca); p4b differs from it only in kTrsm skipping the libraries' minimum work (every Qwen4 trsm is above it) and the
stand-in step.

## 6. Not tested

Other models with trsm (only Qwen4 measured); a re-timing on the final tree (p4b); f64 trsm on the card (unit/regions only); PREFILL4 with cuBLAS graph capture (refused, host path);
the remaining prefill pieces of section 3 (not closed).
