# Qwen4's decode with every kernel on the card (round 36 wave 4, part C4)

`VGPU_HOST_GPU_CARDSTAY=1` (patch 0166, off unless set) takes the settled decode of Qwen4-35B-A3B FP8 from 159.1 to 111.3 ms a token on an
RTX PRO 6000 (native: 86.0), and the weights' loading from 65.3 to 60.4 s (native: 60.0). The text is native's. 25 ms a token remain.

One RTX PRO 6000 (sm_120), driver 620.70.10, 16 cores pinned, the command of turbo/docs/qwen4-r36.md (`--warm 3 --new 64`), a trained route record,
`VGPU_HOST_GPU_EVENTTIME=1`. A token's time is the mean over tokens 5 to 64. Data: `docs/qwen4dec-r36-data/`. Scripts: `scripts/r36-w4-qwen4dec/`.

## Where a token's time went (defaults)

All of about 5,600 kernel launches a token run on the card, and turbo makes about as many driver launches as native (6,190 against 6,330). Launching is
not the difference. The difference is the calls between them. Counts and seconds are from uprobes on the real driver and on the program's API
(`calls.tsv`), so the seconds include the probe's own cost; the split in the last table is worked out from `perf` shares, not timed.

| driver calls a token | native | turbo | CARDSTAY=1 |
|---|---|---|---|
| copies card to host | 6.5 | 661 | 71 |
| copies host to card | 0 | 284 | 32 |
| copies card to card | 152 | 10 | 132 |
| waits for the card (`cuCtxSynchronize`, `cuStreamSynchronize`, `cuEventSynchronize`) | 6.5 | 345 | 35 |

The three largest costs, as time on the launching thread in one profiled run each (162.5 ms a token with the defaults, 91.1 native):

1. **Products done on the host: about 29 ms.** PyTorch's small `cublasGemmEx` products are below `VGPU_HOST_GPU_LIBS_MIN_WORK`, so the simulator's
   cuBLAS computed them on the host. It pulled the operands from the card and pushed the result back: 560 `cudaMemcpy` a token at 58 us, against 158
   when the card does the products.
2. **Card-to-card copies done through the host: about 18 ms** (157 `cudaMemcpyAsync` a token at 139 us; native 12 us). Turbo can make them on the card
   (`VGPU_HOST_GPU_THIN`, part C of round 29, off by default). With it on, a chunk that had once refused was never tried again.
3. **The launch path itself: about 37 ms, of which 16 is the driver.** Native pays the driver's part too.

The first two are what 0166 changes. Not costs, checked: tracking (`MEMTRACK=1` with `MEMTRACK_USER=1`: same counts, 160.2 ms); the mutexes, 10 ms a
token but 9 in native too (they are PyTorch's and Python's as well as ours); `cudaGetDevice`, 46,000 calls a token in both. A version of `cudaGetDevice`
without the API lock was built and measured: 167.7 ms [166.5, 172.2] beside 169.5 to 172.1 without it, inside the noise, so it is not in the patch.

## The switch

`VGPU_HOST_GPU_CARDSTAY` is `1`, or a list of parts. Both act only while launches go to the card first: under the router's card
policy, or after the admission a library call on the card starts (`VGPU_HOST_GPU_TORCHK`).

* `gemm`: a product below `LIBS_MIN_WORK` is offered to the card, and the runtime takes it only when the card already holds the memory.
* `copy`: `THIN` is on during that policy and off when the router leaves it, unless `VGPU_HOST_GPU_THIN` is set. A chunk that refused is
  tried again after 4 refused writes, then 8, up to 1,024.

| part alone, 3 runs each, tree new2 | ms a token |
|---|---|
| `gemm` | 154.1 [153.8, 154.5] |
| `copy` | 135.6 [134.0, 136.4] |
| `gemm,copy` | 122.6 [122.0, 125.0] |

(The card was slower in these hours: the defaults ran at 169.5 to 172.1 then and at 159 in the table below. Compare rows within one table only.)

## The row

5 kept runs, order rotated, medians [min, max]. Tree `new`: 0166 as first built, which also had the `cudaGetDevice` part and did not turn `THIN` off
when the router leaves the card policy (this run never leaves it). The final tree is confirmed below.

| | ms a token | tokens/s | load s | warm s | prefill s | whole s | MiB back |
|---|---|---|---|---|---|---|---|
| native | 86.0 [85.3, 89.0] | 11.62 | 60.0 | 8.9 | 0.126 | 77.1 | - |
| defaults | 159.1 [156.2, 160.1] | 6.28 | 65.3 | 10.0 | 0.249 | 88.3 | 5,963 |
| defaults (A/A) | 159.0 [156.6, 160.1] | 6.29 | 65.3 | 10.0 | 0.247 | 88.4 | 5,963 |
| **CARDSTAY=1** | **111.3 [109.8, 111.8]** | **8.98** | **60.4** | 9.8 | 0.189 | **80.2** | 256 |

Every run: the same 64 tokens and the same last scores as native, about 425,500 launches on the card, none in the simulator, none failed.

**The final 0166**, on this branch merged with r36-pr2 at 33e889e14 (its new defaults included), 3 kept runs: native 86.0 [85.7, 86.0], defaults 159.1
[158.9, 161.8], CARDSTAY=1 112.0 [111.2, 115.1] ms a token; load 60.5, 65.6 and 60.8 s; the same text and scores (`confirm-table.tsv`).

What remains, about 25 ms a token, is mostly turbo's own part of the launch path. In a profiled run with the switch on (123.5 ms a token) the launch path is
24.1% of the thread's time, about 30 ms, of which the driver's `cuLaunchKernel` is 17 and turbo about 13: 2.3 us a launch, 5,600 times. The products are
3.6% (4.5 ms) and `cudaMemcpy` 2.5% (3 ms), against about 2 ms for all of native's copies. In turbo's stage timers over a whole run the short path's
parts are the kernel lookup 1.1 us, its checks 0.6, the router 0.6 and the device's lookup 0.4. The kernel lookup is the next thing to look at. No other
single item is large.

## Loading: why it was 5 s slower

3 runs each under the driver probes (`load.tsv`), medians:

| | native | defaults | CARDSTAY=1 |
|---|---|---|---|
| load s, with probes | 66.9 | 71.4 | 67.4 |
| MiB to the card | 56,500 | 56,574 | 56,500 |
| pushes | 62,677 | 18,413 | 62,705 |
| seconds in the push calls | 6.7 | 0.14 (queued, a helper thread waits) | 6.4 |
| waits | 1.0 | 0.03 | 0.9 |
| MiB/s inside the push calls | 8,450 | not comparable | 8,880 |
| MiB read back | 0 | 93 | 0 |
| allocation calls, s | 0.03 | 0.005 | 0.005 |
| page faults, million | 5.62 | 5.73 | 5.72 |
| bytes read with read(), MiB (the weights are mapped) | 158 | 274 | 271 |

The files, the allocations and the number of bytes pushed are the same. **The cause is a second copy of the weights in host memory:** with the defaults each
tensor is first written into the simulator's own host memory (`MemoryManager::write`, 12.2% of the profile, about 8.5 s, including the first touch of
55 GiB of pages) and pushed from there; native copies straight from the file's pages (8.0%, about 5.6 s). Turbo's push adds about 0.8 s on the launching
thread. (Seconds from `perf` shares of one run each: inferred; they account for about 3.7 of the 4.5 s.)

This is **fixed, by the `copy` part**, with no change made for it: a large write goes straight to the card and the host copy is left stale until
something reads it. Over the 5 kept runs without probes: 65.3 to 60.4 s, native 60.0.

## The first run, and part M5's `VGPU_HOST_GPU_HELPKEEP` (patch 0177)

Asked for by part M5; tested on a merge of this branch and `r36-w5-torchdec` (15525be66) that is not pushed. A new empty route directory and an empty
Triton cache for each run, a driver cache filled by one native run, `EVENTTIME` and `CARDSTAY` unset (`first.sh`, `first.jsonl`).

| | unset | unset | HELPKEEP=1 | HELPKEEP=1 |
|---|---|---|---|---|
| whole s | 857 | 1,092 | 421 | 426 |
| s a token before the router's card trial | 3.3 | 3.7 | 3.8 | 3.7 |
| s a token after it | 26-27, up to 52 | 28-29, up to 61 | 3.9-4.0 | 3.7, then 4.0 |
| MEMTRACK flips | 102,092 | 134,332 | 1 (6.1 s) | 1 (6.1 s) |
| units explored | 354 | 294 | 26 | 114 |
| launches card / simulator | 6,358 / 377,047 | 6,315 / 377,090 | 5,766 / 377,639 | 5,854 / 377,551 |
| MiB back | 328,560 | 436,941 | 60,297 | 117,906 |

* **The slow tail part U found is gone.** What is left is one token of about 12 s per trial. Each time the router leaves the card policy about 57,600 MiB
  come back (worked out from the totals). The last run made two trials and paid twice.
* These four runs had `VGPU_HOST_GPU_ROUTE_BUDGET=0.04` on both sides. With the default, 0.03, four of four first runs ended (358 to 371 s) just before
  the router could afford a trial. The rows show the tail when it happens, not how often it does.
* Text: all diverge from native at step 2, where native's own top two are 0.5 ulp apart; `tieverify.py --tol 24` calls every one a tie.
* Settled runs, 2 each, alternating: unset 172.1 and 169.5 ms a token, HELPKEEP=1 168.5 and 172.9; same text, same MiB back, same launches.

## Programs it is not for

Same card, 0166 before the last merge, 5 kept runs, medians [min, max] (`noreg.tsv`).

| | native | defaults | defaults (A/A) | CARDSTAY=1 |
|---|---|---|---|---|
| qwen3.5:4b (Ollama), decode ms a token | 4.78 [4.77, 4.81] | 5.95 [5.93, 5.97] | 6.01 [5.98, 6.04] | 5.64 [5.62, 6.02] |
| resnet50, ms a batch | 5.99 [5.89, 6.03] | 6.38 [6.32, 6.42] | 6.46 [6.40, 6.53] | 6.38 [6.35, 6.40] |
| mini-B, whole s (7 warm runs first) | 4.88 [4.79, 4.97] | 5.53 [5.50, 5.56] | 5.48 [5.48, 5.54] | 5.44 [5.42, 5.54] |

mini-B had every launch on the card in all kept turbo runs. With only 2 warm runs its router is still learning (5.9 to 16.9 s in any variant), so those
runs are not in the table. qwen3.5:4b's text is native's in all 24 runs, and resnet50's output is the same with the switch as without it.

## vit_b_16 training: the other way to a card policy

Part D4's question. A PyTorch program whose first library call runs on the card gets card-first launches from TORCHK's admission (patch 0080), which
drops the router. That admission did not turn `THIN` on, and neither did 0166 as first built. It does now (one line in `r28torchk_lib`). On this card,
with part J5's `lib36.py` (batch 16, 20 steps), ms a step (`vit.tsv`):

| | ms a step | launches card / simulator, whole run | MiB back |
|---|---|---|---|
| native | 40.8 [40.8, 40.8] | - | - |
| defaults | 9,028 and 8,916 (2 runs) | 2,242 / 100 (3 steps) | 285,416 |
| CARDSTAY=1 | 8,960 and 8,984 (2 runs) | 2,242 / 100 (3 steps) | 285,416 |
| BIGCARD=1 | 150.0 [148.2, 153.4] | 14,648 / 0 | 8,869 |
| **BIGCARD, MEMTRACK, MEMTRACK_USER and CARDSTAY** | **46.5 [46.5, 46.5]** | 14,648 / 0 | 86 |

* `CARDSTAY` does its part here: 151 to 46.5 ms with the same launches.
* **On sm_120 a second thing is missing, and it matters far more.** The admission does not bring `BIGCARD` either (the router's card policy does, patch 0135),
  so `layer_norm_grad_input_kernel_vectorized` is refused for its `ENDCOLLECTIVE`. Each such launch pulls the memory back, and a step takes 9 s. **Not
  fixed here.** Proposed: call `r34kr_card_helpers()` beside the new line in `r28torchk_lib`. With HELPKEEP merged, that helper's undo has to be kept out of it.
* The losses and gradients of these runs were not compared with native's.

## Proofs

On the final tree (0f6e938cd; r36-pr2 at 33e889e14 and r36-qwen4 at 5f582bbd2 merged), on the rig:

* apply, `check.sh` (615 files) and `turbo-lint` pass.
* Unit tests: 180 of 180, `test_turbo_cardstay_r36` among them.
* Stand-in suites: 19 of 19, with the new `cardstay` suite and the `torchk` suite's new step.
* The 140-file proof, this tree against the same tree without 0166: 0 different with nothing set, with `VGPU_HOST_GPU_DEFAULTS=0` and with
  `VGPU_HOST_GPU_CARDSTAY=1`.

