# Round 30 part F: why TORCHK costs mini-B, and VGPU_HOST_GPU_LIBQ

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r30-torchk`, off `r29-fold` 0be1d805. Patch `turbo/patches/0105-torchk.patch` (after 0095), new switch `VGPU_HOST_GPU_LIBQ` (off by
default) with the sub-switch `VGPU_HOST_GPU_LIBQ_LIB2` (on when LIBQ is on).

Question (ROUND30.md, part F; turbo/docs/timing-r29.md on `r29-timing`, finding 1): with TORCHK on (the 0090 default) mini-B decodes at 12.0 tok/s,
with it off at 17.3, same ids, while ResNet-50 and Ollama prefill need TORCHK. Its three sub-switches did not reproduce the gain.

**Result.** TORCHK's mini-B loss has three parts, measured one by one on the A10G:

1. **Every cuBLAS call waits for the card** (the part LIBQ fixes). Under the card-first admission TORCHK keeps mini-B's 12,207 cuBLAS products on
   patch 0061's `lib_call` instead of 0060's held product. `lib_call` waited for the card up to three times a call: `settle()` in
   `r28settle_enter`, `settle()` again before the library, and `cuCtxSynchronize()` after it. The held product is queued behind the launches
   (LAUNCHQ, 0071) and never waits. Settles per run: 18,025 with TORCHK against 6,263 without. **LIBQ** queues a narrow `lib_call` (results
   stay on the card, SETTLE2) behind the launches on the context's stream, as LAUNCHQ queues the held product: no settle before, no sync after;
   the next settle (a host read, a pull, a sync of the program) waits for it. Settles 18,025 -> 6,392. A/B: mini-B decode 12.2 -> 13.4 tok/s
   (+9.8%; 12.6 -> 15.4, +22%, in a second pass where the run stayed under the router's gate, part 2), mini-h2048 +2.5%, ResNet-50 plain loop
   13.8 -> 11.2 ms (-19%), same ids / hashes, Ollama unchanged (prefill keeps TORCHK's gain).
2. **The router's gate** (not TORCHK's; not fixed here). Without `VGPU_HOST_GPU_ALL` the router (0067) runs mini-B's gate on the card, then,
   after `gate_units` = 2,000 units **and** `gate_s` = 2.0 s more, the record's steady policy, which for mini-B is `default` (the cold run never
   priced the card past its gate). Under `default` the size policy keeps ~3,000 small launches in the simulator. mini-B with TORCHK off ends
   its decode (1.8 s) before the 2 s are up and never leaves the card; with TORCHK on the decode is longer than 2 s and the last ~5% of the
   launches go to the simulator. Shown both ways: TORCHK off with `ROUTE_GATE_S=0.5` drops to 8.9 tok/s; LIBQ with `ROUTE_GATE_S=100` or with
   `ALL=1` rises to 15.2-15.6 (section 4). The sub-switches of round 29 did not reproduce the gain partly because of this threshold.
3. **A cuBLAS call costs more than the held kernel** on the host side (the rest: LIBQ + ALL 15.4 against TORCHK off + ALL 17.4). perf
   shows no single hot spot: cuBLASLt's own host work, `lib_call`'s per-call bookkeeping (regions, `keep_of`, `settle_keeps_for_launch`), more
   page faults and allocator work; about 25 us a call over 12,000 calls. Not fixed: the coordinator asked that products not be routed back to
   the held path (part I's `LIBS_SAME` needs card cuBLAS bits), so `lib_call` stays the path and was made cheaper by queueing only.

**Recommended default for LIBQ: on** (with LIB2), after the fold's own A/A. It was never slower on any row and faster on mini-B, mini-h2048 and
ResNet-50, with the same outputs on every row and one granite text in 40 runs (section 6). TORCHK stays on.

What the coordinator asked (and which was done): *queue `lib_call` on the stream and sync only when the host reads* (done: LIBQ), *rather than
route small products back to the held path* (not done, by design). Then *extend the queueing to 0073's `lib2_call`* (done: LIBQ_LIB2), and
*find why ResNet-50 still had one wait per cuDNN call* (section 3).

## 1. Rig and method

- AWS g5.2xlarge, NVIDIA A10G (sm_86, 24 GB), 8 vCPUs, us-east-1 (i-0xxxxxxxxxxxxxxxx), driver 620.70.10, CUDA 13.0, Ollama 0.21.0,
  torch 2.14.1+cu130. Simulated card `nvidia/a10g`. Every number here was measured on this rig in this round.
- Trees (Release, `-DVGPU_LTO=OFF`, `scripts/r30-torchk/push.sh`): `base` = r29-fold 0be1d805; `libq` = 63d8a5d8; `libq2` = 00179a0d
  (the A/B, the proofs; scripts from 4d2735e4).
- Census (`scripts/r30-torchk/census.sh`): one trained run, one kept run and one `VGPU_HOST_GPU_LOG=1` run per variant; the summary lines and
  the log's line shapes (`*-shapes.txt`).
- A/B (`scripts/r30-torchk/run.sh`, `ab.sh`): round 29's `ab_sw.sh` with a mini-h2048 row (`mini_ergo.py $(cfg h2048) --prompt 64 --new 16`)
  and a `resnet50-plain` row. One process at a time on vCPUs 0-7, 2 warm rounds not kept, 3 kept rounds, alternating, order rotated and
  reversed each round, each variant its own `VGPU_HOST_GPU_ROUTE_DIR`. Variants: `native`; `dflt`, `dflt2` (A/A); `old`
  (`VGPU_HOST_GPU_DEFAULTS=0`); `no_TORCHK`; `libq` (`VGPU_HOST_GPU_LIBQ=1`); `libq1` (`LIBQ=1 LIBQ_LIB2=0`).
- Rows: mini-B and mini-h2048 (`scripts/r26/ab26.py`); ResNet-50 (`scripts/r28-libs2/decide.py resnet50 5`, median call of 5 after a first call,
  `ROUTE_DIR=off`) with its per-leaf sync hooks (round 29's row) and `resnet50-plain` (the same script with the `leaf_times` hooks taken out by
  sed: the timed loop is the model call alone); granite3.1-moe:1b and smollm2:135m on Ollama 0.21 (`scripts/r28-fold/fold_oll.py`).
- Verify (`scripts/r30-torchk/verify.sh`, not timed): mini rows' final logits against native (`--dump`) and ids; ResNet-50 one `DECIDE_DUMP`
  per variant against native; Ollama texts against dflt's and native's in every run.
- Tables (`scripts/r30-torchk/sw_table.py`): medians [min, max]; "vs dflt" the change of the median; verdict `faster` / `slower` only when the
  change exceeds both 2% and twice the row's A/A change.

## 2. The census: where TORCHK changes mini-B

`base` tree, kept run of each (`docs/torchk-r30-data/census-base/`), one run each:

| mini-B | decode tok/s | lib_call cuBLAS (card) | held products queued | settles | ids |
|---|---|---|---|---|---|
| dflt (TORCHK on) | 15.0 | 12,207 | 1,334 | 18,025 | = |
| TORCHK=0 | 18.0 | 0 | 24,783 | 6,263 | = |

| mini-h2048 | decode tok/s | lib_call cuBLAS | held queued | settles |
|---|---|---|---|---|
| dflt | 25.1 | 2,053 | 685 | 5,391 |
| TORCHK=0 | 28.4 | 0 | 4,256 | 3,359 |

ResNet-50 (hooked) median call: 18.7 ms dflt, 619 ms TORCHK=0 (this run; 164 ms in the A/B below), out hashes differ (b7b1aab546039a99 with
TORCHK, b45fe721737c6f56 without: the convolutions on the card's cuDNN against the simulator).

With TORCHK the same products go through `lib_call` and each one settles; without it 0067 sends them to the held product, which LAUNCHQ queues.
The other summary lines (launches on the card, graph queue) are the same.

## 3. The fix: VGPU_HOST_GPU_LIBQ

`turbo/files/include/vgpu/host_gpu_r30_libq.hpp`, `turbo/files/src/runtime/host_gpu_r30_libq_members.inc`, hunks in 0105:

- A call is **queued** when LIBQ is on, it is a cuBLAS / cuBLASLt product (or, with `LIBQ_LIB2`, a 0073 conv / norm / FFT call), it is
  **narrow** (SETTLE2 on and the card alone holds memory: its results stay on the card, nothing is pulled), the library's verify is off, and a
  held product would be queued now (`r28q::product_queued`: LAUNCHQ on, `VGPU_HOST_GPU_BATCH` on, no verify, one runtime).
- A queued call skips the two settles (`r28settle_enter`'s and the one before the library) unless a write map is due (`product_settles_first`,
  as the held product), and does not `cuCtxSynchronize()` after the library: it sets `inflight` ("a cuBLAS call") so that the next settle waits
  for it and reports its error as a launch's. Launches, held products and the library run on the context's legacy stream, so their order holds.
  A queued call's time is not a sample of the measured rule (`note_card` skipped: the time is the enqueue's).
- Anything else is as before (a refused call, a host-path call, a verify run, a call that is not narrow: they settle and sync).
- `host_gpu_libq:` summary: `queued`, `queued_lib2`, `waited` (calls LIBQ saw that waited), `settles_skipped`, `map_settles`.

**ResNet-50's per-call waits** (the coordinator's question after part C's L4 run). LIBQ_LIB2 queued all 634 cuDNN calls in `lib2_call`, but
`program_settles` stayed at 1,041. A probe (bpftrace on the shim's `libcudart`) found two sources:

- The cuDNN shim's `sync_handle()` calls `cudaStreamSynchronize` at the start of every cuDNN entry, and in turbo that waits for the card
  (`card_settle_current` -> `Device::card_settle` -> `settle_queue`). Fixed in 00179a0d: with LIBQ and LIB2 on, `sync_handle` uses the new
  export `vgpu_turbo_stream_wait_sim_v1`, which waits for the simulator's stream without settling the card (the card call that follows is
  queued behind on the same stream; a host read still settles). 636 such waits per run.
- `decide.py`'s own `leaf_times` hooks: `torch.cuda.synchronize()` before and after every leaf module in every timed rep (1,903
  `cudaDeviceSynchronize` per run, from `THCPModule_cudaSynchronize`, perf call graph). Those are the program's syncs and must wait. Part C's
  2,463 waits are these. Without the hooks (`resnet50-plain`) LIBQ takes ResNet-50 from 1,030 settles to 45 (`program_settles` 1,028 -> 42),
  `queued_lib2` = 2,224, `waited` = 2, same out hash.

## 4. A/B (tree libq2, A10G)

### mini-B (A/A whole run 0.2%, decode 0.5%)

| variant | whole run s | vs dflt | decode tok/s | vs dflt | verdict | prefill s | verify: worst abs / largest logit vs native | ids = native |
|---|---|---|---|---|---|---|---|---|
| native | 5.90 [5.52, 5.92] | -26.0% | 28.0 [27.2, 28.4] | +129.6% | faster | 0.594 | 0 | yes |
| dflt | 7.98 [7.93, 8.07] | | 12.2 [12.2, 12.3] | | | 0.940 | 1.40e-03 | yes |
| dflt2 | 7.96 [7.96, 8.09] | -0.2% | 12.1 [12.1, 12.2] | -0.5% | same | 0.939 | 1.17e-03 | yes |
| old | 9.18 [9.11, 11.16] | +15.1% | 8.7 [7.0, 9.0] | -28.4% | slower | 1.137 | 1.40e-03 | yes |
| no_TORCHK | 6.84 [6.41, 6.89] | -14.3% | 17.6 [17.3, 18.4] | +44.5% | faster | 0.857 | 1.17e-03 | yes |
| libq | 7.75 [7.69, 7.94] | -2.9% | 13.4 [13.3, 13.9] | +9.8% | faster | 0.936 | 1.17e-03 | yes |
| libq1 | 7.73 [7.28, 7.81] | -3.1% | 13.5 [13.3, 13.5] | +10.8% | faster | 0.929 | 1.40e-03 | yes |

### mini-h2048 (A/A whole run 0.6%, decode 1.0%)

| variant | whole run s | vs dflt | decode tok/s | vs dflt | verdict | prefill s | verify | ids = native |
|---|---|---|---|---|---|---|---|---|
| native | 5.46 [5.41, 5.46] | -9.5% | 51.4 [50.2, 52.8] | +101.5% | faster | 0.523 | 0 | yes |
| dflt | 6.03 [5.99, 6.25] | | 25.5 [25.2, 26.6] | | | 0.901 | 1.14e-02 | yes |
| dflt2 | 6.07 [6.05, 6.18] | +0.6% | 25.3 [25.2, 26.4] | -1.0% | same | 0.903 | 1.14e-02 | yes |
| old | 6.18 [6.09, 6.23] | +2.5% | 21.2 [18.7, 21.6] | -17.1% | slower | 0.958 | 1.14e-02 | yes |
| no_TORCHK | 5.91 [5.44, 6.02] | -2.0% | 28.5 [28.5, 28.5] | +11.5% | faster | 0.823 | 1.14e-02 | yes |
| libq | 6.01 [5.59, 6.17] | -0.4% | 26.2 [26.1, 28.0] | +2.5% | faster | 0.887 | 1.14e-02 | yes |
| libq1 | 6.03 [5.59, 6.25] | -0.1% | 26.3 [26.3, 26.5] | +3.0% | faster | 0.889 | 1.14e-02 | yes |

### ResNet-50 plain loop (`resnet50-plain`; A/A process 0.7%, call 3.0%)

| variant | process s | vs dflt | median call ms | vs dflt | verdict | first call ms | out hashes |
|---|---|---|---|---|---|---|---|
| native | 2.47 [2.46, 2.47] | -4.8% | 5.1 [4.9, 5.1] | -63.2% | faster | 278.1 | 1 |
| dflt | 2.59 [2.57, 2.61] | | 13.8 [13.4, 14.0] | | | 415.3 | 1 |
| dflt2 | 2.61 [2.58, 2.61] | +0.7% | 13.4 [13.4, 13.9] | -3.0% | same | 418.8 | 1 |
| old | 6.16 [6.16, 6.24] | +138.0% | 637.8 [632.2, 650.8] | +4511% | slower | 856.6 | 1 |
| no_TORCHK | 3.44 [3.44, 3.46] | +33.0% | 156.0 [155.7, 159.2] | +1028% | slower | 509.7 | 1 |
| libq | 2.56 [2.56, 2.60] | -1.2% | 11.2 [11.1, 11.6] | -19.3% | faster | 414.6 | 1 |
| libq1 | 2.60 [2.59, 2.61] | +0.4% | 13.9 [13.5, 14.1] | +0.7% | same | 415.3 | 1 |

`libq1` (LIB2 off) is dflt: the ResNet gain is the cuDNN calls' queueing and the `sync_handle` fix. Out hash b7b1aab546039a99 in every turbo
run (the verify dump below is of the hooked row).

### ResNet-50 with decide.py's per-leaf sync hooks (round 29's row; A/A process 1.4%, call 0.3%)

| variant | process s | vs dflt | median call ms | vs dflt | verdict | first call ms | out hashes | verify: worst abs / largest vs native |
|---|---|---|---|---|---|---|---|---|
| native | 2.49 [2.48, 2.52] | -4.9% | 10.7 [10.5, 11.2] | -44.2% | faster | 281.8 | 1 | 0 |
| dflt | 2.62 [2.61, 2.64] | | 19.2 [18.7, 19.3] | | | 423.9 | 1 | 2.23e-05 |
| dflt2 | 2.66 [2.59, 2.67] | +1.4% | 19.3 [18.7, 19.4] | +0.3% | same | 428.3 | 1 | 2.23e-05 |
| old | 6.22 [6.16, 6.32] | +137.2% | 646.3 [637.5, 656.8] | +3262% | slower | 853.3 | 1 | 1.88e-04 |
| no_TORCHK | 3.49 [3.48, 3.51] | +33.1% | 164.3 [162.5, 165.4] | +754.5% | slower | 517.1 | 1 | 2.44e-05 |
| libq | 2.61 [2.60, 2.63] | -0.6% | 17.6 [17.5, 18.2] | -8.2% | faster | 420.7 | 1 | 2.23e-05 |
| libq1 | 2.62 [2.62, 2.63] | +0.1% | 19.3 [18.6, 19.6] | +0.4% | same | 422.6 | 1 | 2.23e-05 |

### granite3.1-moe:1b (Ollama 0.21; A/A whole run 13.1%, decode 0.2%)

| variant | whole run s | decode tok/s | vs dflt | verdict | prefill tok/s | first token s | texts | = dflt | = native |
|---|---|---|---|---|---|---|---|---|---|
| native | 4.86 [4.85, 4.86] | 416.1 [414.8, 416.7] | +21.1% | faster | 14535 | 1.52 | 1 | 3/3 | 3/3 |
| dflt | 6.55 [6.27, 7.40] | 343.7 [343.5, 344.5] | | | 6819 | 2.26 | 1 | 3/3 | 3/3 |
| dflt2 | 7.41 [6.26, 7.41] | 343.0 [338.6, 346.0] | -0.2% | same | 6825 | 2.05 | 1 | 3/3 | 3/3 |
| old | 10.65 [10.61, 28.80] | 157.7 [156.4, 159.8] | -54.1% | slower | 3308 | 3.74 | 1 | 0/3 | 0/3 |
| no_TORCHK | 6.66 [6.64, 7.81] | 343.4 [342.9, 344.0] | -0.1% | same | 4372 | 1.94 | 1 | 3/3 | 3/3 |
| libq | 7.34 [6.25, 7.43] | 343.9 [339.1, 343.9] | +0.1% | same | 6886 | 2.02 | 1 | 3/3 | 3/3 |
| libq1 | 6.27 [6.24, 7.46] | 344.2 [342.2, 344.5] | +0.1% | same | 6868 | 2.01 | 1 | 3/3 | 3/3 |

### smollm2:135m (Ollama 0.21; A/A whole run 6.1%, decode 0.1%)

| variant | whole run s | decode tok/s | vs dflt | verdict | prefill tok/s | first token s | texts | = dflt | = native |
|---|---|---|---|---|---|---|---|---|---|
| native | 4.09 [3.77, 4.12] | 630.4 [629.1, 631.5] | +23.0% | faster | 31563 | 1.26 | 3 | 0/3 | 3/3 |
| dflt | 4.39 [4.39, 5.00] | 512.5 [510.4, 512.8] | | | 12499 | 1.24 | 1 | 3/3 | 0/3 |
| dflt2 | 4.66 [4.42, 5.00] | 511.8 [510.1, 514.7] | -0.1% | same | 12509 | 1.49 | 1 | 3/3 | 0/3 |
| old | 7.35 [7.34, 11.05] | 314.1 [313.2, 314.5] | -38.7% | slower | 3985 | 2.29 | 1 | 3/3 | 0/3 |
| no_TORCHK | 4.90 [4.66, 5.51] | 512.5 [510.9, 512.7] | +0.0% | same | 6214 | 1.41 | 1 | 3/3 | 0/3 |
| libq | 4.57 [4.25, 4.91] | 513.9 [510.2, 515.1] | +0.3% | same | 16835 | 1.49 | 1 | 3/3 | 0/3 |
| libq1 | 4.31 [4.29, 4.94] | 511.7 [511.7, 514.2] | -0.1% | same | 16833 | 1.24 | 1 | 3/3 | 0/3 |

Whole-run times of the Ollama rows have a wide A/A (one slow round in several variants); decode is the stable figure. Ollama prefill keeps
TORCHK's gain under LIBQ (granite 6886 against 4372 with TORCHK off; smollm2 16835 against 6214). The smollm2 prefill of libq (16835) above
dflt (12499) is one figure per variant (median of 3), no A/A of prefill: not claimed as a gain. smollm2's text differs from native's in every
turbo variant (as in round 29), the same in all of them.

## 5. The three parts on mini-B (second pass, `docs/torchk-r30-data/decomp/`)

mini-B alone, 2 warm and 3 kept rounds, same method. Variants: `libq_all` = LIBQ + `VGPU_HOST_GPU_ALL=1` (card-first admission from the start,
router off); `tk_all` = TORCHK=0 + ALL=1; `libq_g100` = LIBQ + `VGPU_HOST_GPU_ROUTE_GATE_S=100` (the router's gate never ends). A/A whole
run 0.6%, decode 2.2%. No verify in this pass (ids checked in section 4).

| variant | whole run s | vs dflt | decode tok/s | vs dflt | verdict | prefill s |
|---|---|---|---|---|---|---|
| native | 5.92 [5.91, 5.93] | -25.5% | 27.8 [27.3, 28.2] | +121.0% | faster | 0.598 |
| dflt | 7.94 [7.86, 8.02] | | 12.6 [12.2, 12.6] | | | 0.950 |
| dflt2 | 7.99 [7.56, 8.01] | +0.6% | 12.3 [12.1, 12.7] | -2.2% | same | 0.952 |
| no_TORCHK | 6.80 [6.78, 6.98] | -14.5% | 17.5 [17.5, 17.9] | +39.1% | faster | 0.845 |
| libq | 7.21 [6.84, 7.42] | -9.2% | 15.4 [15.2, 15.6] | +22.4% | faster | 0.943 |
| libq_all | 7.13 [7.11, 7.22] | -10.2% | 15.8 [15.6, 16.0] | +25.9% | faster | 0.933 |
| tk_all | 6.75 [6.72, 6.80] | -15.1% | 18.1 [17.5, 18.1] | +43.8% | faster | 0.838 |
| libq_g100 | 7.25 [7.21, 7.32] | -8.8% | 15.5 [15.4, 15.5] | +23.1% | faster | 0.936 |

In this pass `libq` itself stayed under the gate (15.4, as `libq_g100` and `libq_all`). In section 4's pass it crossed it (13.4). LIBQ's
mini-B gain is +10% to +22% depending on which side of the router's 2 s gate the run's decode ends. The two kept-run census logs agree:
`default_units` 2,084 to 6,857 when it crosses (`docs/torchk-r30-data/gate/`). Single runs (gate/, training run plus kept run each):
TORCHK=0 with `ROUTE_GATE_S=0.5` drops to 8.9 tok/s (`kept_policy` 43,995 launches in the simulator). LIBQ with `ROUTE_GATE_S=100` gives
15.2, with `ALL=1` 15.6.

What is left after LIBQ and with the router out of the way is part 3: `libq_all` 15.8 against `tk_all` 18.1 (-13%), the cost of a card cuBLAS
call through `lib_call` against 0060's held kernel. perf (`docs/torchk-r30-data/prof*/`, `perf record -F 1999` of one kept run each):
~730 more samples (~0.37 s) in `libq_all`, spread over cuBLASLt (220), `lib_call` and its helpers, page faults and libc allocator / copy
work, with no single hot spot.

Next steps (not this part's): the router should price the card past its gate in the cold run, or a run that has fixed its gate on the card
should not fall to `default` at the steady switch. For the third part, either a cheaper `lib_call` front (no per-call `std::vector`s, the
regions' lookups cached by allocation) or, where bits allow, small decode products on the held kernel.

## 6. Granite text check (the coordinator's race question)

The coordinator asked whether a queued call can leave a result that the host or a later graph reads before the queue settles. Part A had seen
a second granite text in 2 of 5 rounds with LIBQ + LAUNCH, and later the same in `dflt` and `lonly`, so it is a run-to-run effect of the base,
not LIBQ (part A's own isolation: libq 5/5 = native).

**The code.** Every read of a queued result is ordered after it. Launches, held products, the library calls, the pushes
(`cuMemcpyHtoDAsync` on the legacy stream, rows patch 0050), the card graphs (`cuGraphLaunch` on the default stream; the non-blocking
`r26_stream` is used only for capture) and the pulls (`cuMemcpyDtoH`, synchronous on the legacy stream) all go to the context's legacy stream.
A host read of a chunk only the card holds goes through the gate, which pulls (and settles). A refused or host-path call pulls the
card-only chunks of what it reads (`r28settle_exit`). The batched products' pointer table (`lib_ptrs`) is rewritten with a synchronous
`cuMemcpyHtoD`, which is also ordered after the queued call that reads it. A call is queued only when it is narrow, so a call that pulls its
results is never queued. No path was found that reads a queued result out of order.

**The run** (`docs/torchk-r30-data/race/`, tree libq2): granite on Ollama 0.21, 1 warm round and 10 kept rounds, each variant with its own
route directory:

| variant | whole run s | decode tok/s | prefill tok/s | texts | = dflt's text |
|---|---|---|---|---|---|
| dflt | 6.30 [6.24, 7.44] | 343.4 [342.1, 345.0] | 6878 | 1 | 10/10 |
| libq (LIBQ=1) | 6.29 [6.22, 7.37] | 343.4 [342.4, 344.6] | 6903 | 1 | 10/10 |
| libq_card (LIBQ=1, `VGPU_HOST_GPU_ROUTE=card`) | 6.20 [6.18, 6.43] | 351.0 [350.3, 352.3] | 7122 | 1 | 10/10 |
| dflt_card (`ROUTE=card`) | 6.23 [6.16, 6.46] | 351.3 [349.3, 352.6] | 7037 | 1 | 10/10 |

One text in all 40 kept runs. With the router fixed on the card, the slow rounds go away (max 6.43 / 6.46 s against 7.44 / 7.37). That points to
the router's trial runs as the source of part A's slow rounds and their second text. `LIBQ=1 + VGPU_HOST_GPU_VERIFY=1` was not run to the end:
under `VERIFY=1`, `lib_call` refuses every call ("the mode is off") and LIBQ queues nothing, so the variant tests nothing of LIBQ. Its first
granite run also hit the 1,800 s limit, comparing every launch (`docs/torchk-r30-data/race-verify-timeout/`). No native run was in this
pass (the 3-round A/B above has granite = native 3/3 for libq).

## 7. Proofs (tree libq2 = 00179a0d)

- `turbo/tools/check.sh`: "turbo layer reproduces public resolved (615 files checked)", rc 0.
- Unit tests (`scripts/r28-fold/checks.sh libq2 us`): turbo list 110/110 (with `test_turbo_libq_r30`), host_gpu list 11/11.
- Stand-in suites, all rc=0 fails=0: multi_stub, stub, graph_stub, alt_stub, vmm_stub, warm_exit_stub, r28_libs2_stub, r28_settle_stub,
  r28_torchk_stub, fusion_stub, and the new `run_host_gpu_r30_libq_stub.sh` ("queued=4 queued_lib2=0 waited=0", driver syncs 14 -> 9; refusals,
  LIBS_VERIFY, SETTLE2=0, LAUNCHQ=0, a failing card product, exact mode, and the FFT program with LIBQ_LIB2 on / off).
- `docs/torchk-r30-data/checks/`.

## 8. Not tested

- A cuDNN stand-in for `sync_handle`'s new wait (the stand-in libraries have no cuDNN entry); it is covered by the ResNet-50 rows on the card only.
- cuSOLVER / cuSPARSE / trsm calls: not queued by LIBQ (kinds other than gemm / Lt, families other than conv / norm / FFT).
- Several devices or several runtimes (`product_queued` refuses to queue with more than one runtime).
- qwen3.5:4b (Ollama 0.40), the L4 and any sm_90+ card; part C ran 63d8a5d8 on the L4 (before the `sync_handle` fix).
- The router's gate (part 2 of the cause) and the per-call cost of `lib_call` (part 3): measured, not fixed.
