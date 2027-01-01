# Round 36 part U: Qwen4-35B-A3B-FP8 on the RTX PRO 6000, and timed events (patch 0157)

Rig: AWS g7e.4xlarge, one RTX PRO 6000 Blackwell (sm_120, 96 GB), driver 620.70.10, 16 vCPUs, 124 GiB, torch 2.14.1+cu130, 2026-12-23. One program at a time.
Scripts `scripts/r36-qwen4/`, data `docs/qwen4-r36-data/`.

**New switch: `VGPU_HOST_GPU_EVENTTIME=1`, off by default.** With it a trained Qwen4 run takes 81.3 s instead of 106.8 s; native takes 73.5 s. The text is native's.

**Which code.** Sections 1 to 5 were measured on main 5b92e55dc's turbo code; most rows also have patch 0157 in the build, unused unless a row says EVENTTIME.
Parts L, N, Q, R and V were merged afterwards. Section 9 says what was repeated on a merged tree.

## 1. Qwen4 rows

"Short" is 1 warm token, the 89-token prompt and 4 new tokens (rounds 34 and 35's row). "Long" is 3 warm and 16 new. Trained means that the router's record is
kept and it has chosen the card ("choice, card"). Medians [min, max] of the kept runs.

**Trained, 5 kept runs each.** Every simulated run: 0 simulator launches, 0 failed loads, `cut_refused` 0, `cut_fallback` 0, native's text.

| short | whole s | load s | warm s | prefill tok/s | decode tok/s | launches on the card |
|---|---|---|---|---|---|---|
| native | 73.5 [73.4, 73.8] | 61.1 | 6.0 | 687 | 1.06 | - |
| defaults | 106.8 [105.9, 107.9] | 66.4 | 24.6 | 353 | 0.27 | 267k [265k, 279k] |
| defaults (A/A) | 107.3 [106.6, 108.1] | 66.4 | 25.1 | 352 | 0.27 | 272k [268k, 278k] |
| EVENTTIME=1 | **81.3 [81.2, 81.6]** | 66.4 | 6.6 | 351 | 0.87 | 76k |
| KEEPHUGE=1 | 107.2 [106.5, 107.3] | 66.5 | 24.5 | 353 | 0.27 | 269k [266k, 272k] |

| long | whole s | warm s | prefill tok/s | decode tok/s | launches on the card |
|---|---|---|---|---|---|
| native | 74.8 [74.7, 75.1] | 8.7 | 689 | 11.4 [11.0, 11.5] | - |
| defaults | 109.2 [108.5, 109.5] | 35.3 | 352 | 6.20 [6.18, 6.27] | 349k |
| defaults (A/A) | 109.5 [108.6, 109.8] | 35.9 | 350 | 6.20 [6.19, 6.22] | 351k |
| EVENTTIME=1 | **83.6 [83.5, 83.7]** | 9.9 | 356 | 6.27 [6.15, 6.31] | 155k |

The short row's decode rate is mostly the autotuner of section 2, not decoding; the long row has the real rate: **54% of native, and EVENTTIME does not change it.**

**First runs** (`ROUTE_DIR=off`), short, 3 runs each, 781 launches on the card and 33,040 in the simulator:

| variant | whole s | warm s | prefill tok/s | decode tok/s |
|---|---|---|---|---|
| defaults | 141.2 [140.9, 141.4] | 25.4 | 11.1 | 0.13 |
| EVENTTIME=1 | 141.6 [141.5, 142.0] | 25.5 | 11.1 | 0.13 |
| KEEPHUGE=1 | **128.2 [127.4, 128.6]** | 21.1 | 13.7 | 0.20 |
| KRENT=all | 261.6 and 261.4; the third stopped at 400 s | 164 | 248 | 0.27 |
| KRENT=all, KRENT_GUARD=0 | stopped at 400 s, still loading, 3 of 3 | - | - | - |

**The caches of these rows.** Triton's cache was a filled copy (385 files), and the driver's compute cache was filled by earlier runs; only the route directory was off.
So they are first runs for the router, not for a new user. With an **empty Triton cache** (route directory off, driver cache filled, one run each, tree f57):

| variant | whole s | warm s | card / simulator | autotuner calls / launches |
|---|---|---|---|---|
| defaults | 151.9 | 31.7 | 781 / 33,040 | 48 / 384 |
| EVENTTIME=1 | 155.4 | 32.1 | 782 / 33,039 | 48 / 384 |

The very first simulated run on the fresh rig (defaults, a live empty route directory, empty Triton cache) took 210.6 s, the second variant's first run 156.0 s.

**A new user's first run**: a live, empty route directory, an empty Triton cache, the driver cache filled by one native run (117 MiB), `--warm 3 --new 64`, tree f57,
**one run per row**. "No history" also removes the simulator's own cache directories and drops the page cache first (`scripts/r36-qwen4/newuser.sh`).

| run | whole s | load s | warm s | 64 tokens s | usual s/token | tokens over 10 s | the router's card trial began at token | card / simulator | lazy MEMTRACK flips / s |
|---|---|---|---|---|---|---|---|---|---|
| native, for scale | - | 62.0 | 32.5 | 5.6 | 0.09 | 0 | - | - | - |
| EVENTTIME=1 | 380 | 79.6 | 69.5 | 222.5 | 3.4 | 0 | never | 5,741 / 377,664 | - |
| defaults | 461 | 82.7 | 73.5 | 291.0 | 3.7 | 2 | 62 | 5,853 / 377,552 | 9,870 / 35 |
| defaults, no history | 759 | 124.1 | 77.9 | 531.5 | 3.5 | 12 | 52 | 5,817 / 377,588 | 63,169 / 185 |
| EVENTTIME=1, no history | 685 | 121.9 | 74.5 | 456.4 | 3.4 | 9 | 55 | 6,189 / 377,216 | 46,007 / 149 |
| **MEMTRACK=0, no history** | **450** | 120.0 | 75.3 | 235.2 | 3.4 | 1 | 55 | 5,814 / 377,591 | - |
| **KEEPHUGE=1, no history** | **329** | 121.3 | 63.7 | 126.0 | 1.9 | 0 | never | 5,742 / 377,663 | - |

0 failed launches and 0 failed loads, `cut_refused` and `cut_fallback` are 0 in every row; every output is a tie with native's (`tieverify.py`). 98% of the launches are in the
simulator: these rows show what a first run costs, not what the card gives.

Where the time goes:

- **The simulator, 3.4 to 3.7 s a token**, for the whole run. The keep walks are 165 to 183 s of each run.
- **From the router's card trial on, about 28 s a token.** The trial turns on lazy MEMTRACK (`r34kr_card_helpers`, patch 0135; it prints `host_gpu_cardhelp:`), and nothing turns it off
  when the router goes back to the simulator. Every simulator launch then tracks about 44,500 chunks again (`r28memtrack_reset`, `r28memtrack_card_side`: the top of the late profiles).
  In each of the three slow runs the message stands at the token where the slow ones begin. With MEMTRACK=0 the trial ran as well (73 units explored): one token took 16.4 s and the next
  ones 3.4 s again.
- **EVENTTIME neither causes nor cures it.** The first EVENTTIME=1 row is fast because its router made no trial in 64 tokens. When the trial comes differs from run to run, so differences
  between single rows here are mostly that. A longer first run would stay slow for longer.
- **KEEPHUGE=1 halves the usual token** (1.9 s against 3.4 to 3.7 s): the keep walks fall from 165-183 s to 60 s. Its router made no trial in 64 tokens, so its whole-run time also
  escaped the slowdown above (chance or an effect of the switch: not known); the time per token before any trial is the fair comparison.
- No history costs about 40 s more load.

What I would fix (not built): `r34kr_card_helpers` should remember what it turned on and undo it when the router leaves the card policy, or not turn MEMTRACK on for a trial in the
middle of a run. Until then `VGPU_HOST_GPU_CARDHELP=0` should avoid it too (not run), and MEMTRACK=0 does; what MEMTRACK=0 costs a trained run was not measured.

Part C4's first run with EVENTTIME=1 (918 s) had not stalled; it fits this pattern, but its log was not examined here.

**DEFAULTS=0**, long, 3 runs: 945, 3,484 and 936 s. Two of them made 7 launches on the card and 112,714 in the simulator, so they are not offload rows. The slow one made
137,594 on the card and 102,759 in the simulator; why it differs was not looked into.

**The third word.** A run in the simulator (first runs, DEFAULTS=0) still writes "Elise Marchand" where native writes "Elise Halvorsen". Native's own two best
candidates are half an ulp apart there, and `tieverify.py` accepts every such run as a tie. Every card run gives native's text.

**Refusals.** The zeros above say little about patch 0155: without part N's 0163 a sm_120 module is never cut (`cuts=0`), so there was nothing to refuse.

## 2. Where the trained run's gap went

Round 35's lead does not hold for trained runs: they make **no** keep walk. The 21 s walk is in first runs only.

The gap is Triton's autotuner. `triton.testing.do_bench` times a kernel, then repeats it for 25 ms of warm-up and 100 ms of measuring. A log of its 48 calls
(`benchlog/`, `bench-*.json`, one run each side):

| | launches | time | whole run |
|---|---|---|---|
| native | 24,356 | 5.7 s | 74.1 s |
| defaults, trained | 129,221 | 31.3 s | 106.4 s |

So 25.6 s of that pair's 32.3 s. **Cause:** turbo queues a launch on the card and returns, but `cudaEventRecord` stamped the host's clock at once. The time between
two events was the time to queue the work, not to run it. The tuner read 0.02-0.13 ms for kernels of about 0.3 ms, repeated them several times too often and then waited on a
full queue. It also ranked its configurations by those times; whether it chose worse ones was not checked.

## 3. The fix (patch 0157)

With `VGPU_HOST_GPU_EVENTTIME=1` an event that can be timed waits for the queued card work before it is stamped, in the runtime API and the driver API.

- Events made with `cudaEventDisableTiming` (torch's default) never wait, nor does a record inside a graph capture.
- Exact mode and runs without a card are unchanged.
- Not covered: a record queued behind a host function on the same stream (`cudaLaunchHostFunc`) keeps the old stamp.
- `host_gpu_eventtime: on=1 waits=N wait_s=S` is printed at exit. A trained short run has about 37,700 waits, 4.8 s in all.

Tests: `test_turbo_eventtime_r36.cpp`, and the stand-in suite `run_host_gpu_r36_eventtime_stub.sh`. On a stand-in card whose work takes 120 ms the reported time is 0 ms without the
switch and 120 ms with it, for both APIs; untimed events add no wait.

## 4. KEEPHUGE and KRENT

- **KEEPHUGE** (patch 0154) shortens a first short run by 13 s (9%) and a first long one by 33 s (17%): 157.6 s [155.5, 158.6] against 190.9 [190.3, 191.1], 3 runs each on m57,
  decode 0.51 against 0.29 tok/s, the same launches (1,901 card, 110,820 simulator) and the same known tie. In round 1 of the short row the keep walk went from 20.7 to 7.3 s with the same 685 walks. Trained runs make no walk and do not change. Part S
  found no gain on the 3080 Ti; this is the model with real walks it asked for.
- **KRENT=all** makes a first run 1.85 times as long with its guard, when it finishes; it brought 1,282,037 MiB back from the card in round 1. Without the guard it stalls in the load, as in
  round 35. Leave it off.

## 5. qwen3.5:4b, Ollama 0.40.21

Warm decode of 256 tokens, 1 warm round and 5 kept, route directory off unless said. About 244,000 launches on the card, 122-183 in the simulator, none failed, one text everywhere.

| variant | decode tok/s | prefill tok/s |
|---|---|---|
| native | 214.2 [213.6, 214.6] | 5571 |
| defaults | 167.5 [166.8, 168.0] | 2735 |
| defaults (A/A) | 167.2 [166.8, 168.3] | 2729 |
| GRAPHPRED=0 | 141.0 [140.7, 141.3] | 2714 |
| DEFAULTS=0 | 150.2 [149.9, 150.7] | 1087 |
| EVENTTIME=1 | 168.2 [166.8, 168.4] | 2686 |
| defaults, kept route directory | 170.9 [168.4, 171.3] | 2911 |

The kept-directory row has 3 trained runs (170.9-171.3, 0 simulator launches) and 2 earlier ones. **Part P's inference is confirmed on the card itself:** GRAPHPRED=0 gives back
round 35's 140.7 tok/s, 6% under DEFAULTS=0. With GRAPHPRED the defaults are 11% above it.

## 6. What EVENTTIME costs a program that times every kernel

`evbench.py`: torch products, 5 rounds, medians, `ALL=1`. The products are cuBLAS calls: 8,549 on the card, none on the host. "Each" puts an event pair around every
product, "one" a single pair around all of them. Every variant computed the same sums.

| product | variant | each: wall ms | each: events say ms | one: wall ms | one: events say ms |
|---|---|---|---|---|---|
| 256, 2000 times | native | 41.5 | 30.7 | 19.0 | 19.0 |
| | defaults | 43.5 | 34.7 | 23.6 | 23.5 |
| | EVENTTIME=1 | 51.5 | 41.6 | 23.0 | 23.0 |
| 1024, 2000 times | native | 96.8 | 95.8 | 91.3 | 91.3 |
| | defaults | 97.0 | **63.2** | 94.6 | 70.6 |
| | EVENTTIME=1 | **137.6** | 127.1 | 95.3 | 95.3 |
| 4096, 200 times | native | 361.3 | 361.1 | 364.0 | 364.0 |
| | defaults | 367.8 | **5.8** | 370.7 | 4.6 |
| | EVENTTIME=1 | 374.4 | 372.7 | 369.4 | 369.4 |

- Without the switch the times are wrong by up to 60 to 80 times (4096). With it they are within 5% of native for one pair around many products, the 256 case apart (21% over, as is its wall time).
- With a pair around every short kernel the switch costs 18% (256) and 42% (1024) of the wall time against the defaults, and the times read 33-35% too long: each wait is a round trip to the
  driver. At 1.8 ms a kernel it costs 2%.
- Real card events would avoid that cost. They were not built, because one stream here mixes work done on the card and on the host.

## 7. mini-B and mini-h2048

Merged defaults on m57, simulated card = the real one, 6 runs a variant from an empty route directory (`mini.tsv`). In every run with a count: 0 launches failed on the card, `cut_refused` 0, `cut_fallback` 0
(one defaults run of mini-h2048 printed no counts).

**These are mostly not offload rows.** The router settles on the simulator or the CPU for both. Only three runs under the defaults or EVENTTIME ran wholly on the card:

| run | wall s | decode tok/s | card / simulator |
|---|---|---|---|
| mini-B, defaults, run 5 | 5.63 (native 4.89) | 28.2 (native 48.9) | 62,438 / 0 |
| mini-B, EVENTTIME, run 4 | 7.84 | 18.5 | 62,438 / 0 |
| mini-h2048, defaults, run 5 | 6.35 (native 4.75) | 44.8 (native 79.6) | 19,793 / 0 |

Outputs were not compared with native's here: only native repeats its hash, and `verify.sh` was not run.

## 8. Recommended defaults

| switch | recommendation | why |
|---|---|---|
| EVENTTIME | on, if the price in section 6 is accepted | 24% off a trained run, and the times a program reads become those of its work. First runs: no difference in the 3-run rows, and the slow new-user run is not its doing (section 1). Price: a program that times every short kernel runs up to 42% longer |
| MEMTRACK turned on by the router's trial | fix before recommending long first runs | 25 s more a token after the trial (section 1) |
| KEEPHUGE | on for sm_120 class cards and models of this size | 9% and 17% off a first run, and about half the time per token of a new user's first run (one run); no loss in 5 trained runs |
| KRENT=all | off | 1.85 times as long, or a stall |
| GRAPHPRED | stays on | 19% of qwen3.5:4b's decode |

Both 0157 and KEEPHUGE are off in this branch.

## 9. Proofs, repeat rows, and what is not done

Tree m57 = this branch with parts L, N, R and V merged, before part Q's 0152:

- stand-in suites: 18 of 18;
- 140-file proof against the tree without 0157: 0 different, with nothing set, with DEFAULTS=0 and with EVENTTIME=1;
- `apply.sh`, `check.sh` (615 files) and `turbo-lint.sh`: ok, also after 0152.

Qwen4's short trained row again on m57, 3 kept runs each, 0 simulator launches, 0 failed, 0 refusals, native's text:

| variant | whole s | launches on the card |
|---|---|---|
| native | 73.9 [73.6, 73.9] | - |
| defaults | 108.1 [108.0, 108.2] | 274k |
| defaults (A/A) | 107.4 [107.0, 107.7] | 270k |
| EVENTTIME=1 | **81.8 [81.7, 81.8]** | 76k |
| FIRSTFWD_MERC=1 (part N's 0163; `cuts=154`) | 108.1 [108.1, 108.1] | 280k |

**On tree f57 = 95a40863e (part Q's 0152 merged too; the turbo code of this branch):** unit tests 174 of 174, stand-in suites 18 of 18, 140-file proof 0 different with nothing set,
with DEFAULTS=0 and with EVENTTIME=1. The kept Qwen4 rows were not repeated on it.

The profile runs under EVENTTIME (`et-drv.md`) are not settled: they used another Triton cache directory, and the driver spent 15.6 s finalizing 39 modules again. They are not used above.

The branch was then merged with origin/r36-pr2 at 935f29589. That changes one default of the turbo code (GRAPHWHOLE is on) and its test. `apply.sh`, `check.sh` (615 files) and
`turbo-lint.sh` are ok on the merged tree; built on the rig it passes the unit tests (174 of 174)
and the stand-in suites (18 of 18). The 140-file proof was not repeated on it, and every row in this file was measured with GRAPHWHOLE off.

Not covered: a first run with an empty driver cache; new-user rows more than once; first runs with EVENTTIME and KEEPHUGE together; another card; Ergo. Of the 8 s that remain on a trained short run, 5.3 s are in the load; neither that nor the 46% decode gap was traced.
