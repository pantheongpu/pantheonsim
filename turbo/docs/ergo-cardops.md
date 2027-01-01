# More of the model on the card in turbo mode (round 17, part 7)

Round 15 (`turbo/docs/ergo-card.md`, patch 0029) left the weights on the host GPU and ran the cuBLAS shim's half/bfloat16 products there. Everything else an
Ergo-shaped model does stayed on the host CPU: the attention the cuDNN shim computes, the MXFP4 expert products the program's own kernel computes, and the
products a framework asks of cuBLASLt. This round adds patch `turbo/patches/0034-card-ops.patch` (nothing in `engine/` is edited), which sends those three to
the card over 0029's resident memory. **The programs measured here are proxies with Ergo's shapes, not Ergo** (`turbo/docs/ergo-proxy.md`). Raw data:
`docs/ergo-cardops-data/`. Scripts: `scripts/r17/`.

Rig: `i-0xxxxxxxxxxxxxxxx` (us-east-1, g5.4xlarge: NVIDIA A10G, driver 620.70.06, Linux 7.0.0-1018-aws, AMD EPYC 7R32 with AVX2 only, 16 vCPU, CUDA 13.2 toolkit, gcc 13.3, `-DVGPU_LTO=OFF`).
The tree is `r15-ergo-fold` (patches up to 0029) with 0034 on top, built on the rig. The three variants of the table are settings of that one build:

| name | setting | what it is |
|---|---|---|
| host | `VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent VGPU_MEMO=0` | turbo on the host alone (no card is opened) |
| host again | the same | the A/A control |
| card29 | `VGPU_HOST_GPU_OPS=0` | turbo with the card as patch 0029 uses it (cuBLAS products only) |
| cardops | default | turbo with the card and patch 0034 |

`scripts/r17/prove_cardops.sh` shows that with the card off the patched build gives the bits of the unpatched one (section 6), so `host` is also "before".

## 1. Result

Five alternating rounds after one unrecorded warm-up round per setting (the program history of the host-GPU mode is kept per program and setting, so a
first run differs), every run under `taskset -c 0-15`, median (lowest to highest). All 5/5 runs of every cell passed the program's own check.
`cardops over host` is the before/after the brief asks for; `cardops over card29` is what 0034 adds to 0029.

| Workload | simple | host | host again | card29 | cardops | cardops over host | cardops over card29 |
|---|---|---|---|---|---|---|---|
| Attention decode step, cuDNN SDPA, 8 layers (6 window 512, 2 global), context 4,096, s | 5.771 | 0.3797 (0.3787 to 0.3828) | 0.3843 (0.3801 to 0.386) | 0.3832 (0.3808 to 0.385) | **0.0208 (0.0207 to 0.0208)** | 18.25x | 18.42x |
| same, the 6 sliding-window layers, s | 4.356 | 0.3224 (0.3219 to 0.3254) | 0.3265 (0.3231 to 0.3286) | 0.3263 (0.3247 to 0.3276) | **0.0108 (0.0108 to 0.0109)** | 29.85x | 30.21x |
| same, the 2 global layers, s | 1.414 | 0.0574 (0.0568 to 0.0574) | 0.0574 (0.0567 to 0.0578) | 0.0569 (0.0561 to 0.0574) | **0.0099 (0.0099 to 0.01)** | 5.80x | 5.75x |
| Attention decode step, context 32,768, s | 52.18 | 0.6227 (0.6206 to 0.6236) | 0.6242 (0.6204 to 0.6284) | 0.6218 (0.6206 to 0.6234) | **0.0722 (0.0721 to 0.0723)** | 8.62x | 8.61x |
| same, the 2 global layers, s | 13.11 | 0.3005 (0.299 to 0.3011) | 0.3014 (0.2985 to 0.3018) | 0.3003 (0.2973 to 0.3019) | **0.0614 (0.0613 to 0.0614)** | 4.89x | 4.89x |
| Attention prefill, 32 query rows, context 4,096, s | not run | 0.3019 (0.3004 to 0.305) | 0.3006 (0.2981 to 0.3021) | 0.3013 (0.2993 to 0.3028) | **0.1929 (0.1911 to 0.1933)** | 1.57x | 1.56x |
| MXFP4 decode kernel, `bench_fp4 gemv full 64`, s | 4.417 | 1.389 (1.386 to 1.391) | 1.393 (1.388 to 1.401) | 1.465 (1.464 to 1.475) | **0.155 (0.15 to 0.164)** | 8.96x | 9.45x |
| MXFP4 experts, `fp4_experts` (hidden 8192, ff 4096, 8 routed experts per layer, up and down products, random packed tensors), 4 layers, s | 4.416 | 1.423 (1.409 to 1.433) | 1.425 (1.42 to 1.437) | 1.418 (1.417 to 1.432) | **0.1421 (0.139 to 0.1478)** | 10.01x | 9.98x |
| same, 16 layers, s | not run | 5.653 (5.608 to 5.684) | 5.637 (5.603 to 5.661) | 5.657 (5.628 to 5.671) | **0.1951 (0.1826 to 0.2036)** | 28.97x | 29.00x |
| MXFP4 prefill kernel, `bench_fp4 gemm full` (not taken by 0034), s | not run | 0.056 (0.042 to 0.059) | 0.055 (0.052 to 0.066) | 0.158 (0.157 to 0.169) | **0.164 (0.155 to 0.173)** | 0.34x | 0.96x |
| cuBLASLt bf16 linear + bias, 4096x4096, 1 column, 64 calls, s | not run | 0.1888 (0.1823 to 0.1904) | 0.1836 (0.1825 to 0.1875) | 0.1855 (0.1801 to 0.1913) | **0.05613 (0.05539 to 0.05701)** | 3.36x | 3.31x |
| cuBLASLt bf16 linear + bias, 32 columns, 16 calls, s | not run | 0.2214 (0.22 to 0.2226) | 0.2201 (0.2196 to 0.2217) | 0.2197 (0.2189 to 0.2198) | **0.09495 (0.09392 to 0.09599)** | 2.33x | 2.31x |
| cuBLASLt half X W + bias + GELU, 16 columns, 16 calls, s | not run | 0.2413 (0.2386 to 0.2416) | 0.2404 (0.237 to 0.2408) | 0.2418 (0.2407 to 0.2443) | **0.117 (0.1164 to 0.1178)** | 2.06x | 2.07x |
| `moe_ergo impl=cublas`, hidden 4096, 4 layers, 1 token (0029's path), s | not run | 0.1305 (0.1295 to 0.1321) | 0.13 (0.1296 to 0.1318) | 0.3579 (0.3551 to 0.3623) | **0.3576 (0.3553 to 0.3627)** | 0.36x | 1.00x |
| same, `grouped=1` (grouped batched products, 0029's path), s | not run | 0.1274 (0.1254 to 0.1289) | 0.127 (0.126 to 0.1297) | 0.2387 (0.2386 to 0.2406) | **0.2406 (0.2394 to 0.2419)** | 0.53x | 0.99x |
| same, 2 layers, 32 tokens, s | not run | 0.7217 (0.7163 to 0.7298) | 0.7166 (0.7146 to 0.719) | 0.347 (0.345 to 0.3493) | **0.3465 (0.3458 to 0.3488)** | 2.08x | 1.00x |
| `moe_ergo impl=kernels` (the program's own sm_90 kernels; nothing for 0034), s | not run | 1.119 (1.081 to 1.131) | 1.107 (1.072 to 1.129) | 1.082 (1.063 to 1.102) | **1.117 (1.064 to 1.129)** | 1.00x | 0.97x |
| mini-Ergo large (hidden 4096, bf16), decode tok/s | not run | 6.087 (6.002 to 6.105) | 5.962 (5.922 to 6.097) | 8.499 (8.341 to 8.526) | **8.486 (8.409 to 8.559)** | 1.39x | 1.00x |
| same, prefill tok/s (32 tokens) | not run | 16.38 (16.3 to 16.39) | 16.32 (16.28 to 16.37) | 10.44 (10.42 to 10.44) | **10.45 (10.44 to 10.45)** | 0.64x | 1.00x |

What the table says:

* **Attention.** A decode step over a resident key/value cache is 18x faster at 4,096 keys and 8.6x at 32,768. Most of it is the six sliding-window
  layers (30x): each is under 0026's threshold, so the host computed them on its exact path, and the card takes them in one launch each. The two global
  layers gain 5.8x and 4.9x over 0026's AVX2 path. Prefill (32 rows) gains 1.57x: the card kernel does about 7e10 multiply-adds a second against the host's
  1.2e10, and a block per row does not use the card well; a tiled kernel was not built.
* **MXFP4 experts.** 9.0x on the bench's decode loop, 10.0x on four layers of Ergo-sized experts and 29x on sixteen (the two learning launches and the
  first placement of 272 MiB of packed weights are a fixed cost, so more layers show more). Checksums are the simulator's in every run. The prefill kernel
  is not taken.
* **cuBLASLt.** 2.1x to 3.4x on 4096x4096 products with an epilogue. The single-column case printed the host's checksum in all five runs; the two wider
  cases print another one (last-bit differences, section 4).
* **Nothing for 0034 in mini-Ergo large and in `moe_ergo`.** `mini_ergo.py` computes attention by hand (matmul and softmax) and uses neither cuDNN's
  attention nor cuBLASLt, and its experts are bf16 products, not MXFP4; `moe_ergo impl=kernels` runs its own sm_90 kernels. Both are 1.00x against card29
  (A/A spread: host against host again is up to 2%). The counters of every run are in the `.jsonl` files (`host_gpu_ops`, `host_gpu_gemm`).
* **Three rows where the card as 0029 uses it is slower than the host alone on this fold**, with or without 0034: `bench_fp4 gemm` (0.34x; no kernel of
  it goes to the card), `moe_ergo impl=cublas` with one token (0.36x, grouped 0.53x) and mini-Ergo large prefill (0.64x). The host paths of the fold are
  faster than the ones 0029's cost constants were measured against in round 15 (mini-Ergo large decode on the host alone was 1.88 tok/s then and is 6.09
  here). 0034 does not change these rows and does not fix them; it is a finding for the fold and for the part that owns 0029's cost rule.

## 2. What was built

One entry for the library shims, `vgpu_turbo_card_op_v1(device, op)` -> `Device::card_op` -> `hostgpu::Runtime::card_op`, takes a `CardOp`
(`turbo/files/include/vgpu/host_gpu_cardops.hpp`): the kind, the shapes, the simulator's device addresses of the operands and a host buffer for the result.
The runtime (`turbo/files/src/runtime/host_gpu_cardops.inc`, a part of `host_gpu.cpp`) does for it what 0029 does for a product: it finds the chunks of
card memory under the operands, brings the ones the simulator wrote since the last time up to date and leaves them there, asks the cost rule, runs a kernel
of its own and returns `false` whenever anything is not as it needs it, in which case the shim goes on as before on the host. The differences from 0029:

* **The result never goes to simulator memory on the card.** Each kind writes into a scratch buffer of card memory outside the window that mirrors the
  simulator's addresses (`cuMemAddressReserve` + `cuMemCreate` + `cuMemMap`), and the result is read back from there into the shim's host buffer; the shim
  then writes its output as it always did. So no kept chunk is made stale by these operations, and the write watch needs no new case.
* **The kernels** are `turbo/files/tools/card-ops/host_gpu_ops.cu`, built once to sm_75 PTX and shipped as text
  (`turbo/files/src/runtime/host_gpu_ops_ptx.inc`, `tools/card-ops/regen.sh`), loaded with `cuModuleLoadData` on first use. The simulator never runs them.

The three kinds:

**(a) Attention** (`Runner::try_gattn` in `nvidia/src/cudnn_backend.cpp`, patch 0026's hook). The shim has already read Q; K and V are the key/value cache in
device memory, which is what stays on the card from one token to the next. The card kernel takes one block of 256 threads per query row: f32 scores (four
partial sums per thread and key, as many keys per thread as the row keeps), a softmax in double, the probability rounded to the I/O type as 0026's host
path does, then the mix with V eight elements at a time. Rows that keep only a window of keys (sliding-window layers, `lo`/`hi`) read only that window. A
non-finite score or output sets a flag and the operation is given back to the host path, which has the exact rules for those. Patch 0026 only takes
operations of 65,536 scores and more; with a card in use the hook also offers the smaller ones (the local layers of a decode step), and when the card
declines those they go the way they went before.

**(b) cuBLASLt sums** (`lt_turbo_sums` in `nvidia/src/cublaslt_api.cpp`, patch 0027's kinds 1 and 2: half or bfloat16 operands, f32 sums). The card returns
the f32 sums of a strip of columns; the bias and activation epilogue and the rounding to the output type stay in the shim on the host, unchanged. Only strips
of 2^21 multiply-adds and more are offered.

**(c) The MXFP4 expert product** (the kernel pattern of patch 0023, `mxfp4_gemv`). This one is a kernel of the program, not a library call, and the A10G
cannot be given it: its SASS is for sm_120a and uses the E2M1 conversion instruction. The card runs the same source with the conversion as an eight-entry
table (`vgpu_card_fp4_gemv`), statement for statement and in the same order, so its result is the simulator's in every bit. How a kernel of the program is
taken for that function is section 3.

**Batched and grouped cuBLAS half products** needed nothing new: the shim's batched and grouped entries reach 0029's `gemm_mixed` hook one item at a time,
so each item is asked of the card there. `nvidia/src/cublas_api.cpp` is not touched by 0034 (`moe_ergo impl=cublas grouped=1` in the table is that path).

Switches: `VGPU_HOST_GPU_OPS=0` turns all three off (the build then behaves as 0029), `VGPU_HOST_GPU_SDPA`, `VGPU_HOST_GPU_SUMS`, `VGPU_HOST_GPU_FP4`
(`0`/`1`) one each; `VGPU_HOST_GPU_OPS_MARGIN` and `VGPU_HOST_GPU_OPS_MIN_WORK` override the cost rule (the check script sets both to 0 to force every
operation the card can take). The summary line `host_gpu_ops:` (with `VGPU_HOST_GPU_LOG=1`, or when not quiet) counts, per kind, operations run on the
card / declined by the cost rule / refused, and the MXFP4 kernels seen, learned, trusted and rejected.

## 3. How the MXFP4 kernel is recognised, and what that leaves open

The simulator cannot know from a name that a kernel is `mxfp4_gemv`. The rule (`fp4_launch`, `Fp4Learn` in `host_gpu_cardops.hpp`; `fp4_before` and
`fp4_after` in `host_gpu_cardops.inc`):

1. A kernel is a **candidate** when its SASS has an `F2FP` instruction with the `E2M1` modifier, its launch has six arguments of 8, 8, 8, 8, 4 and 4 bytes,
   a one-dimensional grid and a block of whole warps that reach all N rows, K a multiple of 32, W and x on 16 bytes, and y not over an input.
2. While a candidate is **being learned** the simulator runs each launch as it would have. The card computes the same launch into its scratch buffer, and
   after the simulator's launch the two results are compared byte for byte.
3. After `kFp4Proofs` = 2 launches that agreed in every byte the kernel is **trusted**: its launches go to the card alone and the result is written to
   simulator memory by an ordinary write. A launch that differed anywhere **rejects** the kernel for the rest of the process; it stays in the simulator.

So the proof is by observation, on this program's own launches, not of the code. What it leaves open, plainly:

* A kernel that computes `mxfp4_gemv`'s result on its first two launches and something else later (a data-dependent branch not taken in those two) would be
  trusted wrongly. `scripts/r17/cardops_check.sh` runs a mutant with the same signature and every block's scale doubled and requires that it is rejected and
  still gives the simulator's result; a first mutant that only reversed the order of the blocks gave identical bits on the bench's data (its sums are
  exact there), which is the kind of difference two launches cannot see.
* A candidate that writes memory other than y, or reads y, is not detected by the comparison of y alone.
* The learning launches cost the card's time on top of the simulator's (two launches per kernel and process).

`VGPU_HOST_GPU_FP4=0` turns the kind off. The prefill form of the same kernel (`mxfp4_gemm`, seven arguments, a batch of tokens) is **not** taken: it stays in
the simulator (the `bench_fp4 gemm` row).

## 4. Bits

* **Simple mode and turbo without a card: unchanged**, proven by `scripts/r17/prove_cardops.sh` (section 6).
* **MXFP4 on the card: the simulator's bits** (same order, same f32 operations, a table for the conversion). The checksums of `bench_fp4 gemv` and
  `fp4_experts` are the same in simple mode, turbo on the host and turbo with the card, in every run of the A/B.
* **Attention on the card: last-bit differences** from the host path and from simple mode (its own order of the f32 sums; the softmax is in double as on
  the host). Against simple mode, over the 17 graphs of `scripts/ergo-swa/swa_same_bits.cu` with every operation forced to the card: all within
  `gattn_check.sh`'s bound, the worst element 54 ulp of the output type on a cancelling sum, none over the bound (`cardops_check.sh`). The same inputs
  give the same bits on every run.
* **cuBLASLt sums on the card: last-bit differences** (order of the f32 sums, as 0029's products); each `lt_bench` case passes its own check.

## 5. The cost rule

`op_pays` in `host_gpu_cardops.hpp`: an operation goes to the card when `work / host_rate > margin * (fixed + work / card_rate + bytes_to_move / 4e9)`, with
the bytes of operands not yet on the card counted at one eighth when they are being placed for the first time (weights and caches are used again), and
never under a minimum of work. Work is multiply-adds. The constants are from the first runs on this rig and are **not** tuned per machine:

| kind | host rate /s | card rate /s | fixed | minimum work |
|---|---|---|---|---|
| attention | 1.2e10 (0026's path), 6.0e8 (the exact path under 0026's threshold) | 7.0e10 | 250 us | 4.0e6 |
| cuBLASLt sums | 4.0e8 | 2.0e10 | 200 us | 2^21 |
| MXFP4 | 1.0e9 | 2.0e10 | 200 us | 2^21 |

Margin 1.5 throughout. A host with AVX-512 has higher host rates than these (0021 and 0027 have AVX-512 paths this CPU cannot run); the constants would send
too much to the card there. Not measured.

## 6. Proof and tests

* **Simple mode and turbo without a card keep their bits**: `scripts/r17/prove_cardops.sh` on the rig, `r15-ergo-fold` as it is against the same tree
  with 0034, both built there. `scripts/r6prove/prove.sh` (16 whole programs and 19 `bench_turbo` kernels, simple and turbo, D2H hashes and counters):
  **140 files, 0 different**, no empty hash file, no failed run. Then the programs of this round in simple mode and in turbo without a card on both
  builds (attention, MXFP4 decode and prefill, `fp4_experts`, `moe_ergo` single, grouped and batched, three cuBLASLt cases): **24 runs, 0 different**.
  Output: `docs/ergo-cardops-data/prove_cardops.txt`.
* **With the card**: `scripts/r17/cardops_check.sh` (needs an NVIDIA card, so it is not in CI): PASS. Attention: 16 of the 17 graphs of
  `swa_same_bits.cu` ran on the card when forced, all 17 files within the bound against simple mode (worst 54 ulp, 0 over the bound). MXFP4: the same
  checksum in simple, host and card runs, one candidate, two learning launches, trusted; the mutant rejected, with the simulator's result. cuBLASLt: every
  `lt_bench` case passes with the sums from the card. Output: `docs/ergo-cardops-data/cardops_check.txt`.
* **Unit test** `turbo/files/tests/unit/test_turbo_cardops.cpp` (7 cases, no card needed: the operand spans and the scratch layout, the cost rule, the
  spans of a strip of sums, the launch shape of the MXFP4 kernel, the trust rule, the E2M1 table against the format, the entry names in the shipped PTX),
  wired into `.github/workflows/turbo.yml`. On the rig: 7/7, and the fold's turbo tests with it (ctest, 34 of 34 passed, among them
  `test_turbo_card_resident`, `test_turbo_offload_policy`, `test_turbo_sdpa`, `test_turbo_gemm16`): `docs/ergo-cardops-data/unit-tests.txt`. The
  `turbo` workflow itself was not run for this branch (no pull request is opened).

## 7. Limits and what was not tested

* **One rig, one card**: A10G with an AVX2-only EPYC. Not measured against an AVX-512 host (higher host rates; the cost constants would then send too
  much to the card), and on no other card.
* **Not Ergo.** `scripts/r16/ergo_real.cu` with real shards was not run (no shards on this rig). The attention and expert programs have Ergo's shapes
  with random or synthetic data.
* **The key/value cache is static in every measurement.** A cache that grows by a row per token dirties the chunk it ends in, which is pushed again on the
  next step (0029's write watch, 2 MiB granularity); that cost is in the rule but was not measured.
* **The MXFP4 prefill kernel (`mxfp4_gemm`) is not taken**, and the trust rule for the decode kernel is by observation of two launches (section 3).
* **Prefill attention gains little** (1.57x at 32 rows); larger chunks were not measured.
* **mini-Ergo large, `moe_ergo` and Ollama gain nothing from 0034**; Ollama was not run.
* **The scratch buffer is never given back** (it grows by doubling, up to 1 GiB; a larger request is refused and the host computes the operation).
* **cuBLASLt**: only 0027's kinds 1 and 2 (16-bit operands, f32 sums) and strips of 2^21 multiply-adds and more. In the check's short runs (4 calls,
  which include loading the kernels and the first placement of the weight) a single column was slower with the card than on the host (0.047 s against
  0.012 s); over 64 calls it is 3.4x faster (the table). A program that makes only a few such calls loses.
* **Start-up**: the card's start and the first placement of the operands are paid once per process; the table's kernel times include the placement and
  exclude the driver start (wall times are in `docs/ergo-cardops-data/table.md`: the 4,096-key decode program as a whole is 0.239 s against 0.536 s).
* The `verify` setting of the host-GPU mode turns card ops off (they have no second result to compare with).
