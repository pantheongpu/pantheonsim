# Round 30 part J: card-less turbo on the CPU (AMX and a row split), patch 0109

Branch `r30-cpuamx`, off `r29-fold` 0be1d805. Patch `0109-cpuamx` (after 0095), new header `turbo/files/include/vgpu/simd/turbo_amx.hpp`, a row
split in `turbo_gemm16.hpp` / `turbo_gemm16_view.hpp`, unit test `test_turbo_cpuamx_r30`, turbo_error cases `tools/turbo-error/cases_cpuamx.cpp`.
Two new switches, both **off** by default, both read through `r28_env`. Rig: AWS c7i.4xlarge (Sapphire Rapids, 16 vCPUs = 8 cores, AMX-TILE +
AMX-BF16, no AMX-FP16, no card), us-east-1, Ubuntu 24.04, g++-13, CUDA 13.0 toolkit, Ollama 0.21.0 (`OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`).
Every number below was measured on this rig in this round. Scripts: `scripts/r30-cpuamx/`.

## 1. Where card-less time goes (the decides)

Flat `perf` profiles (`decide.sh`, `flat.py`), turbo with no card, `VGPU_MEMO=0`, `VGPU_HOST_GPU_ROUTE_DIR=off`, the 0090 defaults:

| row | phase | time | where it goes |
|---|---|---|---|
| mini-B (mini_ergo.py, 12 layers, prompt 128, 32 new) | prefill | 1.98 s, 14.3 CPU-s (7.2 threads busy) | exact `hostgemm::avx2` (HalfLoader) 45%, `__float2half` 5.9%, `parallel_for` 4.6% |
| mini-B | decode | 3.54 s / 32 tokens (110 ms/token) | on **one** thread: `axpy_avx512` 41% (gemm_nn with n = 1 runs on one thread) |
| smollm2:135m | 5 prefills | 6.7 s / 1025 tokens | hostgemm 29 + 3 + 2.7%, ptxfa `mma_tile` 11% |
| smollm2:135m | decode | 6.43 s / 64 tokens | `mmvhf` / `mmvh` f16 host gemv ~40%, `vec_block` 10%, `run_out` 9% |
| granite3.1-moe:1b | prefill | 16.5 s / 1345 tokens | `seg_avx512_4` 14% + mmq 5%, `mma_tile` 11% |
| granite3.1-moe:1b | decode | 8.11 s / 64 tokens | `mmvq_row_avx2` 25% + reduce 7%, `run_out` 15% |
| fp4_layer (Ergo real shape, 256 experts) | decode | group 29.2 ms, gemv 27.4 ms for 4 layers | 1.09 GiB read: 42 GB/s, near the rig's 16-thread read bandwidth (73.8 GB/s peak, 44 at 4 threads): no change planned |

The two matrix paths in reach of a host kernel: the 16-bit cuBLAS / cuBLASLt products that turbo_gemm16 declines (wide n) and that fall to the exact
hostgemm (prefill), and gemm_nn with one column (decode, one thread).

## 2. What was built

### `VGPU_TURBO_AMX=1`: the 16-bit products on the tile unit

`turbo_amx::gemm16`: every f16 / bf16 cuBLAS `GemmEx` / `Lt` product with at least 16 rows and 16 columns (the wide ones turbo_gemm16 declines
included) runs on `tdpbf16ps`. bf16 operands go in as they are. Sapphire Rapids has no AMX-FP16, so each f16 value is split exactly into a bf16 high
part (round to nearest even) and a bf16 low part (the rest, exact for every finite f16 including subnormals), and the product is
`C1 = sum(ah bh + al bh)` plus `C2 = sum(ah bl + al bl)` in two f32 tile accumulators (4 `tdpbf16ps` per 32-wide k step), stored as `C1 + C2`.
Both operands are packed once per product in parallel on the persistent `turbo_gemv::Pool`; items are (one 16-column V block, a run of 8 pairs of
16-row U blocks). An operand with an infinity or a NaN (exponent all ones), a product whose packed operands would pass 512 MiB, a host without
AMX-TILE + AMX-BF16 + AVX512-BF16 or without the XCR0 tile bits, and a refused permission all return false and the product keeps the path it had.

The permission (`arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)`) is asked for lazily, once, on the first product the switch takes, never
otherwise: `test_turbo_core`'s rule (turbo does not ask for it by default) still holds. Its cost (turbo/docs/turbo-cpu.md, "AMX: measured, not built",
point 7) is unchanged and is the reason this switch must stay opt-in: once granted, a later `sigaltstack` under about 12 KB fails.

**Bits rule:** not the exact path's bits. Within turbo_gemm16's documented bound `|got - sum| <= 4 k 2^-24 sum |a b|` (f32 accumulation in a
different order). Thread count does not change the bits (each output cell is summed by one item in a fixed k order). Measured worst: 0.37 of the
bound unit in `test_turbo_cpuamx_r30` (1682 products, k up to 1024, scaled f16 values), 0.18 of 2^-23 k sum|ab| in turbo_error (below).

### `VGPU_TURBO_NN_ROWS=1`: gemm_nn rows shared out

gemm_nn (axpy form) shares out only columns: a product with one column (decode) ran on one thread. With the switch, when there are fewer columns than
threads, each column's rows are also cut into parts (at most `VGPU_TURBO_NN_ROWS_PARTS`, default 4, parts of at least 64 rows, multiples of 16, and only
for products of at least 64 Ki elements (one more part per 32 Ki)), each part run by `axpy_ld` over the same segments of k in the same order, on the persistent pool.
`VGPU_TURBO_NN_ROWS_MIN` (default 64) is a measurement knob.

**Bits rule:** the same bits as the one-thread product: each output row is summed by exactly one part, over p in the same order, with the same kernel.
Held by `test_turbo_cpuamx_r30` (198 shapes, all targets, both formats, NaNs) and turbo_error `gemm16.nn_rows` (max_ulp 0) at every level.

Each switch prints one exit line on stderr when on (unless `VGPU_QUIET=1`): `vgpu turbo amx: on=1 hardware=.. permission=.. products=.. gmacs=..
special=.. too_big=..`, `vgpu turbo nn_rows: on=1 products=..`.

## 3. Error (turbo_error, every level)

`turbo_error --force-level all` (108 case runs at 3 levels: all within bounds). The new cases: `gemm16.amx_f16` / `gemm16.amx_bf16` run the tile
product at a level whose caps reach it (`bf16` on this rig; the case also checks that the tile product ran) and turbo_gemm16's `gemm_tn` (the
AVX-512 / AVX2 fallback) at the others; unit 2^-23 k sum|ab|, bound 2 (= turbo_gemm16's 4 k 2^-24). `gemm16.nn_rows`: 16 threads against one, bound 0.

| case | avx2 | avx512 | bf16 (AMX) |
|---|---|---|---|
| gemm16.amx_f16 worst / bound | 0.078 / 2 (fallback) | 0.058 / 2 (fallback) | 0.113 / 2 |
| gemm16.amx_bf16 worst / bound | 0.163 / 2 (fallback) | 0.177 / 2 (fallback) | 0.177 / 2 |
| gemm16.nn_rows worst / bound | 0 / 0 | 0 / 0 | 0 / 0 |

Every other case was unchanged and passes (full output: `docs/cpuamx-r30-data/turbo_error_amx.txt`).

## 4. A/B

`ab.sh`: one process at a time on vCPUs 0-15, one warm round not kept, then 3 kept rounds, the order rotated and reversed each round. `base` =
r29-fold as built; `dflt`, `dflt2` = this branch with nothing set (the A/A pair); `rows` = NN_ROWS=1; `amx` = AMX=1; `both`; `both512` = both with
`VGPU_TURBO_CPU_LEVEL=avx512` (no AVX512-BF16, so no AMX: the row an AVX-512 host without AMX runs); `d0` = both with `VGPU_HOST_GPU_DEFAULTS=0`
(the 0090 control: the round-28 defaults off; the two switches, set explicitly, stay on). Median [min-max] of 3, ratio to base's median. "out" = the
result hash (mini-B: sha of the ids; Ollama: hash of the decoded text; fp4: checksum).

### 16 vCPUs (`d/ab1`)

| row | variant | prefill tok/s | decode tok/s | out |
|---|---|---|---|---|
| mini-B | base | 74.09 [73.13-74.11] | 9.779 [9.754-9.816] | 80f307d4 x3 |
| mini-B | dflt | 73.49 [73.20-73.69] x0.992 | 9.643 [7.719-9.718] x0.986 | 80f307d4 x3 |
| mini-B | dflt2 (A/A) | 72.88 [72.82-73.04] x0.984 | 9.765 [9.639-9.768] x0.999 | 80f307d4 x3 |
| mini-B | rows | 73.59 [73.37-73.71] x0.993 | **8.095 [7.939-8.171] x0.828** | 80f307d4 x3 |
| mini-B | amx | **70.41 [70.29-71.36] x0.950** | 9.695 [9.655-9.710] x0.991 | 342cca82 x3 |
| mini-B | both | 70.62 [70.46-70.74] x0.953 | 8.113 [8.013-8.115] x0.830 | 342cca82 x3 |
| mini-B | both512 | 73.57 [73.32-73.66] x0.993 | 8.159 [8.025-8.246] x0.834 | 80f307d4 x3 |
| mini-B | d0 | 68.87 [68.47-69.27] x0.930 | 7.943 [7.908-8.058] x0.812 | 342cca82 x3 |
| smollm2:135m | base | 193.30 [193.27-194.21] | 11.007 [10.809-11.021] | 5fdc3803 x3 |
| smollm2:135m | dflt | 192.13 [191.16-193.40] x0.994 | 10.969 [10.878-11.030] x0.997 | same |
| smollm2:135m | dflt2 (A/A) | 193.11 [192.18-193.24] x0.999 | 10.999 [10.968-11.019] x0.999 | same |
| smollm2:135m | rows | 192.64 [191.48-192.99] x0.997 | 10.966 [10.939-11.057] x0.996 | same |
| smollm2:135m | amx | **187.48 [187.03-187.50] x0.970** | 10.955 [10.876-11.150] x0.995 | same |
| smollm2:135m | both | 186.97 [186.01-187.41] x0.967 | 11.128 [11.029-11.255] x1.011 | same |
| smollm2:135m | both512 | 193.66 [193.64-194.13] x1.002 | 10.796 [10.697-10.890] x0.981 | same |
| smollm2:135m | d0 | 184.54 [183.92-184.81] x0.955 | 1.324 [1.320-1.326] x0.120 | 283a8811 x3 |
| granite3.1-moe:1b | base | 87.95 [87.85-88.12] | 8.812 [8.697-8.822] | 4e9f6fd8 x3 |
| granite3.1-moe:1b | dflt | 87.91 [87.72-88.03] x1.000 | 8.762 [8.639-8.810] x0.994 | same |
| granite3.1-moe:1b | dflt2 (A/A) | 87.85 [86.62-88.02] x0.999 | 8.817 [8.772-8.830] x1.001 | same |
| granite3.1-moe:1b | rows | 87.68 [85.97-88.13] x0.997 | 8.728 [8.692-8.738] x0.990 | same |
| granite3.1-moe:1b | amx | 87.70 [86.72-88.31] x0.997 | 8.834 [8.658-8.854] x1.002 | same |
| granite3.1-moe:1b | both | 87.74 [87.73-87.81] x0.998 | 8.750 [8.729-8.866] x0.993 | same |
| granite3.1-moe:1b | both512 | 88.06 [88.02-88.28] x1.001 | 8.776 [8.743-8.783] x0.996 | same |
| granite3.1-moe:1b | d0 | 82.69 [82.38-82.82] x0.940 | 8.767 [8.729-8.831] x0.995 | same |

fp4_layer (Ergo real shape, `experts=256 layers=1 tokens=6`): every variant group 5.6 ms, gemv 5.2 ms, x0.998 to x1.022 of base, checksum
ebf5760f4822583b in all 24 runs. Neither switch touches the FP4 path (it is near the rig's bandwidth, section 1).

Verify: mini-B's sha of the generated ids is base's (80f307d4) in every run without AMX (both switches off, rows, both512) and 342cca82 in every
run with AMX (the tile product's last-bit differences change a greedy pick; its products are within the bound, section 3). The Ollama texts are
identical to base's in every variant except d0 on smollm2 (another text and 1.3 tok/s decode): that is the 0090 defaults being off (d0 differs from
`both` only in `VGPU_HOST_GPU_DEFAULTS=0`); which default carries smollm2's decode was not traced.

### 4 vCPUs (`d/ab4`, `CPUS=0-3`, where the CPU is the limit)

| row | variant | prefill tok/s | decode tok/s | out |
|---|---|---|---|---|
| mini-B | base | 69.43 [67.77-69.46] | 9.716 [9.705-9.797] | 80f307d4 x3 |
| mini-B | dflt | 68.03 [67.87-68.63] x0.980 | 9.546 [8.924-9.733] x0.983 | same |
| mini-B | amx | 62.48 [62.33-62.51] x0.900 | 9.709 [9.700-9.789] x0.999 | 342cca82 x3 |
| mini-B | rows | 67.50 [66.94-67.74] x0.972 | 9.839 [9.691-10.003] x1.013 | 80f307d4 x3 |
| smollm2:135m | base | 144.86 [143.79-145.40] | 7.531 [7.499-7.545] | 5fdc3803 x3 |
| smollm2:135m | dflt | 143.90 [143.49-144.53] x0.993 | 7.538 [7.492-7.556] x1.001 | same |
| smollm2:135m | amx | 145.05 [144.38-145.31] x1.001 | 7.502 [7.489-7.521] x0.996 | same |
| smollm2:135m | rows | 144.73 [143.31-145.37] x0.999 | 7.501 [7.458-7.541] x0.996 | same |

### Why there is no win

* **AMX saves CPU, not time.** System-wide `perf` over one smollm2 run (16 vCPUs): 67 K cycle samples with base, 41 K with AMX (-39%); the
  exact hostgemm (10.9% of base's samples) is replaced by the tile product (3.9% + packing about 1%). But the prompt rate does not move: the
  products ran on otherwise idle cores in parallel, and the critical path is the PTX interpreter and host kernels (`mma_tile`, `run_warp_until_yield`,
  `mmvhf`, `run_out`), which this patch does not touch. On mini-B, prefill's CPU-seconds fall from 14.3 to 9.8 at the same wall time. Standalone, the
  tile product reaches 86 to 126 GMAC/s on one thread and 340 to 450 GMAC/s on 16 (f16, packing included, `scripts/r30-cpuamx/amxb.cpp`), far under the unit's
  peak: the exact f16 split costs four `tdpbf16ps` per step and every product packs both operands. In the process it costs more than that (the whole
  operator is copied to the host first, on one thread), which is the 3% to 10% loss in the tables.
* **NN_ROWS helps only when the weights come from DRAM.** Standalone (`scripts/r30-cpuamx/nnb.cpp`, f16, n = 1): 1024 x 512 from DRAM 124.5 us on one thread, 57.7 us
  on 4 (2.2x); the same product with the weights in cache 43 to 64 us on one thread and 44 to 50 us on 4 (no gain; 128-row products lose). mini-B's
  weights (12 layers of 1024 hidden) stay in the L3 between tokens, so the split only adds the pool's hand-off: -17% decode at 16 vCPUs, +1% (in
  the noise) at 4. Waking only the threads a job needs (tried: the pool's `notify_all` made `notify_one` per slot) was slower still (6.1 and 7.5 tok/s
  against 9.6 and 9.7 off) and was taken out again. The f16 decode of the Ollama models does not go through gemm_nn (it is `mmvhf` / `mmvq`), so
  rows changes nothing there.

## 5. Proofs (the tree built from b1973e62's code; later commits are docs and scripts only)

* 140-file proof (`scripts/r28-libs2/prove.sh`, base against this branch, switches unset): `files=140 different=0 empty_hash_files=0`, no nonzero rc.
* Unit tests (`scripts/r28-fold/checks.sh`, the workflow's lists): turbo list 110/110 (109 + `test_turbo_cpuamx_r30`), host_gpu list 11/11;
  `test_turbo_gemm16` 6/6 and `test_turbo_gemm16_view` 4/4 run by hand with the new header.
* Stand-in suites: all 11 pass (multi, stub, graph, alt, vmm, warm_exit, r28_libs2, r28_settle, r28_torchk, fusion).
* `turbo/tools/check.sh`: the layer reproduces public resolved (615 files).
* turbo_error `--force-level all`: 108 case runs at 3 levels, all within bounds (section 3).

## 6. Recommended defaults

| switch | recommend | why |
|---|---|---|
| `VGPU_TURBO_AMX` | **off** | no wall-time gain on any measured row (mini-B prefill -5% at 16 vCPUs, -10% at 4; smollm2 -3% and +0.1%; granite and fp4 in the noise); last-bit changes (within the bound); and the tile permission's `sigaltstack` cost for the customer process. Worth keeping only as a CPU-time saver (-39% cycles on smollm2) for hosts where turbo shares the CPU. |
| `VGPU_TURBO_NN_ROWS` | **off** | same bits, but -17% on mini-B decode at 16 vCPUs (weights in cache), no change on the Ollama rows; a gain only for products whose weights stream from DRAM (2.2x standalone), which no measured row has. |
| `VGPU_TURBO_NN_ROWS_PARTS`, `VGPU_TURBO_NN_ROWS_MIN` | unset | measurement knobs (4 and 64). |

The AVX-512-only row (`both512`): with `VGPU_TURBO_CPU_LEVEL=avx512` the tile product is not offered (it needs AVX512-BF16 in the level's caps) and
every product keeps turbo_gemm16 / hostgemm with base's bits; prefill equals base (x0.993 to x1.002) and decode follows the rows switch.

## 7. Not tested

* A CPU with AMX-FP16 (Granite Rapids): f16 would need one `tdpfp16ps` per step instead of four, and no split; not built, no such rig.
* Copying only the operator's needed part / packing from the device view in place (the whole-operator copy before the tile product is in the
  measured cost); a tile kernel that keeps the packed weights between products (a decode-time cache).
* Real Ergo (the full model) card-less: only the one-layer `fp4_layer` real shape was timed; its FP4 gemv path is not touched.
* granite decode's `mmvq_row_avx2` (25% of decode): an AVX-512 VNNI form was planned as optional and was not built.
* A machine without AVX-512 at all: the `avx2` level is covered by turbo_error (both new cases pass there) but no timing.
* Multi-card and card-present turbo: both switches only act on the host-CPU paths; the stand-in stub suites cover that they change nothing there.
