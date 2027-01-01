# The fold of round 38 (part X)

Branch `r38-fold`, base 53f9e0177. Rigs, 2026-12-28: AWS g7e.2xlarge with one RTX PRO 6000 Blackwell (sm_120, 96 GB, 8 vCPUs), and one L40S (sm_89, 48 GB).
All rows are from the RTX PRO 6000.
Proofs of each step: the unit tests and the 140-file exactness proof against 53f9e0177, each with nothing set and with `VGPU_HOST_GPU_DEFAULTS=0`, and the stand-in suites (`scripts/ci/standin-suites.sh`).

| step | commit | proofs on | unit tests (nothing set / DEFAULTS=0) | stand-in suites | 140 files different (nothing set / DEFAULTS=0) |
|---|---|---|---|---|---|
| N, J, D, H, E2, K, I | ad102fd81 | RTX PRO 6000 | 242 of 242 / 242 of 242 | 33 of 33 | 0 / 0 |
| S (0229) | a6bf9e03c | RTX PRO 6000 | 243 of 243 / 243 of 243 | 33 of 33 | 0 / 0 |
| C (0219) | 32f56565f | L40S | 244 of 244 / 244 of 244 | 33 of 33 | 0 / 0 |
| T (0230, 0231) | b8756d433 | L40S | 246 of 246 / 246 of 246 | 34 of 34 | 0 / 0 |
| E1 (0221) | 1e8d74c74 | not proven alone | | | |
| M (0233) | 2c0406c77 | not proven alone | | | |
| S's fix (0237) | d6f1f6b1a | not proven alone; 0237 on S's own tree (f4c17200a): six unit test files pass, RTX PRO 6000 | | | |
| A+B (0217, 0218, their 0227), and the three above | be0989041 | L40S | 254 of 254 / 254 of 254 | 37 of 37 | 0 / 0 |
| U (0232) | 227170eca | L40S | 255 of 255 / 255 of 255 | 37 of 37 | 0 / 0 |
| B's corrected 0218 | 02fc19457 (aefb8733a and documents) | L40S | 255 of 255 / 255 of 255 | 37 of 37 | 0 / 0 |
| Y (0234) | 57368d6cf | L40S | 256 of 256 / 256 of 256 | 36 of 37, `libstart` failed (see below); again: 37 of 37 | 0 / 0 |

Step T also ran part C's check on the card (`segcard.sh`, L40S): 28 of 28 result hashes equal native's with the switch off, on, and on with checking; 204 graph checks, none different; no unfilled write map asked for.
On be0989041 and on 227170eca (L40S rig) the launch lane's thread test also ran under ThreadSanitizer: 6 runs of 1,000 rounds each pass without a report, and so do the unit tests `test_turbo_lane_r37`, `test_turbo_launchpath_r36` and
`test_host_gpu_track`. All with SPLIT off.

**The stand-in suite `libstart` (part H of round 37, patch 0216) depends on timing.** It failed once in Y's step: its second run wants more than 50 of 400 products on the card's library and had 6. The library had loaded; 176 products were made while the
driver started, and the router's rule then left 218 of the last 224 to the host. A second run of all suites passed 37 of 37, and so did 15 repeats of `libstart` for each of the three variants below on the L40S. Repeated on the RTX PRO 6000 rig, three suites at a time, 15 times each: on the idle machine 02fc19457, 57368d6cf and 57368d6cf with `WARMBITS=0` passed every time;
beside 8 busy loops on its 8 CPUs they failed 2, 2 and 0 times, with the same picture (3 to 41 products). So it fails without 0234 too, and is no sign of a fault of 0234; 15 repeats cannot exclude a small difference between the builds.

**The stand-in suites with `VGPU_HOST_GPU_DEFAULTS=0`** (L40S) are no proof: they are written for the defaults. 02fc19457 and 57368d6cf give the same result, 27 of 37 pass and the same 10 fail with the same number of messages each: amd-stub, drvpath,
eventtime, lane, lanedev, lanethreads, libq, notice, sibling, split. The first messages of each ask for something that the setting turns off (the launch lane, the route record, the event times). The six of them that 53f9e0177 has fail there too; the other
four (lanedev, notice, sibling, split) are new in this round.

Every step after the first ran with a cache folder of its own for each setting (`XDG_CACHE_HOME`), so that no kernel history or router table was shared between builds or switches. The first step's runs shared one folder: it held no
kernel history afterwards, but a router table. In the rows every build and every switch setting had its own `VGPU_HOST_GPU_HISTORY` and route folder.

## What was fitted by hand

- **S (0229).** Its include list in `host_gpu.cpp`. Its `r38sb_summary` is now `r38sb_stores_summary`: part H's patch 0225 has a member of that name, and the fold did not compile.
- **C (0219), before 0220 to 0229.** The end of `r26_replay`: C's rule that a segment of copies alone defers no write map, and S's label and quick marking. The stand-in suite `stub` has a new step for C's segments with S's switches off and on.
- **T (0230, 0231).** `r36lp_unit` has both parts' arguments.
- **E1 (0221), M (0233), 0237.** Context only.
- **A+B (0217, 0218, 0227).** In 0220, `r36lp_router_ready` keeps the pair's rule for a model over the card's memory together with D's `LATESITE` rule, and `r38ls_ready` asks the same question. In 0225, `try_launch` asks
  the split's route before H's training unit. In 0230, the card's memory is noted in `try_repeat` before the split's route is asked. `r38br_forget_run` opens its file through H's route file class.
- **U (0232), before 0233 and 0237.** U's comparison of runs without the host's start (`r3::ratio`) also asks T's `comparable(a, b, c)`: runs of different lengths are not compared by it. The rest context only.
- **B's corrected 0218.** Nothing by hand: its own files are B's, the patch is the fold's with B's last hunk.
- **Y (0234), before 0237.** The three lists; the rest context only. Its bookings of one-time cost and those of S's 0237 were read side by side: they time different calls, and each second is counted once.

## Limits of the parts together

- **SPLIT=1 is off by default; a fitting model no longer settles on the CPU and the launch lane is shut while the split holds memory in host memory.** SPLIT=1's output against a real card is confirmed for a model that fits and for one too-large model
  (h8192x6 on an RTX PRO 6000 simulating itself, one launching thread: 0 units in 2 of 2 runs, with 0234). Without 0234 a first run can differ by up to 10 units, with or without the split, from the old warm-up of new cuBLAS shapes. Not covered: other models,
  several launching threads, a simulated card of another generation.
- C's segments build their own views of a graph's nodes, so S's `CARDEDGES` does not mark edges inside a segment. The results are the same; a segment does not gain from that switch.
- D's `READQ` takes reads under 64 KiB and S's `PINREAD` those from 64 KiB: no read is asked by both.
- With `VGPU_HOST_GPU_ROUTEKEY=1` (off by default), a run that gives back a borrowed record after S stopped recording stores stays on the card, whatever the record's policy says. It costs time at most; not tested.
- SPLIT=1 is measured only for a simulated card whose code the host card can run (same generation); with a newer simulated generation than the host card it can collapse (0.035 tok/s in one case). The case is part A's: h8192x6 as an RTX PRO
  6000 on an A10G. Two of PyTorch's sm_120 kernels are refused by the sm_86 card and run in the simulator (21,120 launches), while the split holds the rest on the card, so memory changes sides 21,363 times. With 0217 alone it made 4.70 tok/s.
- With `VGPU_HOST_GPU_WARMBITS=1` forced for all stand-in suites, the suite `warm-exit` fails 9 checks that need the old warm-up or the switch off (part Y). With nothing set it passes, because it sets `VGPU_HOST_GPU_DEFAULTS=0` itself. Do not run it with the
  switch forced.
- A load that falls in one of a kernel's first two launches is subtracted twice in U's early-end test (as a first use and as one-time cost). It can only let a trial of the default against the card run longer; prices and the choice do not use that test.

## Rows

Medians [min, max] of 5 kept runs after 3 warm ones, route and history folders fresh for every variant, as a first-time user has them.

**qwen3.5:4b, Ollama, decode tok/s.**

| state | native | base 53f9e0177 | the state | S's switches off |
|---|---|---|---|---|
| fold with S, a6bf9e03c | 214.9 [214.5, 215.2] | 185.9 [185.7, 186.8] | 186.1 [185.4, 186.9] | 186.7 |
| S's tree with 0237, f4c17200a | 214.6 [214.0, 214.8] | 186.1 [185.5, 187.4] | 209.9 [209.0, 210.6] | 186.4 [184.9, 186.7] |
| the fold, 227170eca | 214.3 [214.2, 214.9] | 186.9 [186.6, 187.4] | 209.6 [209.0, 210.4] | not run |

Without 0237 S's gain is absent on a fresh cache: the card's trial compiled the plain kernels for about 1.5 s, that time was not booked as a one-time cost, and the card was ruled out. S's own tree d388ee0b0 did the same, so the
merge did not cause it. 0237 books it. The second line was measured on S's tree, the third on the fold.

In the third row's runs the settled prefill (195 tokens) takes 34.6 ms [34.5, 34.8] on the fold, 57.9 [57.6, 57.9] with base, 34.2 [34.0, 34.3] native; the text equals native's in all. Of each run's ten requests the second
is slower than the settled ones: 54 to 78 ms on the fold, 71 to 72 with base, 38 to 39 native.

**Other models with 0237 (f4c17200a), decode tok/s, native / base / new:** llama3.1:8b 232.1 / 216.2 / 229.4, granite3.1-moe:1b 703.1 / 577.5 / 680.4, smollm2:135m 956.7 / 811.6 / 914.6. The text equals native's for qwen3.5,
llama3.1 and granite; smollm2's could not be compared. A first request is still slow: 112 ms against 22 native on llama3.1, 65 against 10 on granite.

**D's minis (PyTorch), decode ms per token.**

| variant | mini-B | mini-h2048 |
|---|---|---|
| native | 19.53 [19.27, 19.57] | 10.25 [10.23, 10.29] |
| base 53f9e0177 | 23.18 [22.78, 23.34] | 12.85 [12.71, 12.97] |
| be0989041, `DRVPATH=0` `LAUNCHLANE=0` | 21.89 [21.75, 22.21] | 11.84 [11.76, 11.89] |
| be0989041 | 21.15 [21.05, 21.46] | 11.36 [11.15, 11.54] |
| be0989041, repeated with a second folder | 21.16 [21.06, 21.34] | 11.20 [11.06, 11.46] |

No launch ran on the simulator and none failed. Token ids equal native's in 5 of 5 runs on mini-B; on mini-h2048 in 4 of 5 for every turbo variant, base included, and 5 of 5 for native. The cause was not looked for.

**Y's 0234, 57368d6cf against the fold before it (02fc19457).** From empty folders, 5 first runs of mini-h2048: token ids equal native's in 5 of 5 with 0234 and in 0 of 5 before; decode 20.09 ms per token, 21.37 before, native 10.35.
Settled: ids equal in 5 of 5 (before 4 of 5, base 4 of 5), decode 11.25 ms [11.17, 11.51], before 11.46, base 12.91, native 10.30. One of the three warm runs with 0234 still differed from native; the cause was not looked for.
qwen3.5:4b: 210.2 tok/s [209.5, 210.5], before 209.7, native 214.4; settled prefill 34.7 ms, 34.5, 34.2; the text equals native's. qwen3.5:35b-a3b was not run (not on the rig).

**The A+B pair's minis, be0989041.** h8192 fits the card (3 warm, 3 kept, 32 new tokens), decode tok/s: native 90.3 [89.8, 90.3], base 66.4 [66.4, 66.8], the state 73.4 [72.3, 74.6]. The gain is the whole fold's: no
variant had the pair off. The hash of ids and last logits equals native's in all kept runs; in the three warm runs it does not, in base and the state alike. The third warm run decodes at 9.5 tok/s in both.

h8192x6 with 76,000 MiB of the card held by another process, so that the model does not fit what is free (single runs, the card's own profile): base was stopped at 600 s without a rate; the state took 125.5 s and
decoded 4.79 tok/s in its first run, 104.7 s and 4.90 in its second. The two runs choose different tokens from the fourth on. `tieverify.py` (`--mant 7`) against native on two further runs: both ties, native's two best being
equal at the first differing step (7 and 3); the largest difference before it is 8 units in one run, exactly the limit of the check, and 2 in the other.

**U's row, 227170eca.** Mini h8192, 5 runs in a row from empty folders, decode tok/s, single runs:

| run | native | base | fold without U (be0989041) | with U | U switched off |
|---|---|---|---|---|---|
| 1 | 91.1 | 45.3 | 51.0 | 31.0 | 50.7 |
| 2 | 91.0 | 66.4 | 74.6 | 72.4 | 72.8 |
| 3 | 91.0 | 9.4 | 9.5 | 75.9 | 9.5 |
| 4 | 89.4 | 66.4 | 72.6 | 73.6 | 73.7 |
| 5 | 90.7 | 67.3 | 74.4 | 74.0 | 73.0 |

Run 3 is the CPU trial: 433 launches in the simulator with U, 8,191 without. A second series of 9 runs: runs 4 to 9 give base 66.5 [66.2, 66.8], the fold without U 73.1 [71.7, 74.1], with U
74.2 [72.4, 75.2]; its slowest run is 9.4 with base and the first run with both folds (50.8 and 50.7). Without U the trial of that series ended after 12 launches, because its host start happened to be 5 s slower.

The first run with U was slow, about 31 tok/s, in 2 of 12 first runs (all from empty folders); the other 10 gave 49.8 to 50.8. With U switched off or absent none of 20 was slow (49.9 to 51.0). This can be chance (p about 0.13); the cause is
not known: no counter of the logs separates the two slow runs, and U's rules act in a trial, not in a first run.

**The split, `VGPU_HOST_GPU_SPLIT=1`, 02fc19457, an RTX PRO 6000 simulated on itself (same generation).** Mini h8192, which fits, 2 warm and 3 kept runs, decode tok/s: base 66.3, unset 74.2, SPLIT=1 74.2; the same plan in every run, nothing in
host memory, the launch lane open as without it, and in the settled runs native's hash.

h8192x6 with 76,000 MiB held, so that it does not fit what is free (first and second run): 11.72 and 11.17 tok/s with all 62,421 launches on the card, 19.3 GiB on the card and 13.4 GiB in host memory; without the split 4.79 and 4.90 with 12 launches on the card.

Output against the bare card (`tieverify.py --mant 7`, limit 8 units), h8192x6:

| build | run | calls of the old cuBLAS warm-up | against native |
|---|---|---|---|
| 02fc19457, SPLIT=1, memory held | 1, 2 | 123, 122 | BAD (10 units), tie (5 units) |
| 02fc19457, SPLIT unset, the card free | 1, 2, 3, 4 | 122, 3, 0, 0 | BAD (10 units), identical, tie (7 units; the CPU trial), identical |
| 02fc19457, SPLIT unset, the card free, `VGPU_HOST_GPU_LIBS_WARM=0` | 1 | 0 | identical |
| 57368d6cf (with Y's 0234), SPLIT=1, memory held | 1, 2 | 0, 0 | identical, identical |

So the differences came from the old warm-up, whose products turbo's own kernel computes, and not from the split. With 0234 the split's two runs decode at 12.12 and 12.79 tok/s.

An older card simulated (`nvidia/a10g` on the RTX PRO 6000), h8192, which fits, one run each: 17.4 tok/s with SPLIT=1, 17.6 without. Every launch of that first run stayed in the simulator in both, so it says nothing about the split. The too-large h8192x6
as `nvidia/a10g` with 76,000 MiB held and SPLIT=1, one run, was stopped at 300 s without a rate; the same run without the split was not made. An older simulated card on a newer host card is therefore not shown to work with a model that does not fit.

**K (0228), Ollama with no card.** From part K's report (`turbo/docs/cpuollama-r38.md`: 16 vCPUs, its own tree db8bbcf4c), not measured again on the fold. Decode tok/s, base to K's build:

| model | A10G profile | RTX PRO 6000 profile |
|---|---|---|
| llama3.1:8b (Q4_K_M) | 0.098 to 9.05 | 0.096 to 5.38 |
| qwen3.5:4b (Q4_K_M) | 0.152 to 7.86 | 0.152 to 7.04 |
| granite3.1-moe:1b (Q8_0) | 15.0 to 15.1 | 0.891 to 14.4 |
| smollm2:135m (F16) | 25.9 to 26.0 | 1.02 to 25.3 |

The two K-quant models are 46 to 92 times faster, with the same text. Open: `flash_attn_ext_vec` has no host code under sm_120 (43 % of llama's decode there), and K-quants under a T4 profile are still interpreted (qwen 0.17 tok/s). K ran no row with
a card, where 0228 acts on launches that stay in the simulator. This fold's llama3.1:8b on the RTX PRO 6000 (02fc19457, 3 warm, 5 kept) does not lose by it, decode tok/s: native 232.2 [231.8, 232.4], base 216.5 [215.9, 216.7], the fold 229.4
[229.0, 229.4], with `VGPU_TURBO_OLL40=0` 229.5 [229.4, 229.6]. Settled prefill 18.9 ms, native 18.9, base 27.4; the text equals native's; the first request takes 112 ms, native 22, base 118.

**Not run:** speed rows of C and of T, a Qwen4 row (no model on the rig). The other models and qwen3.5:4b with S's switches off were not run on the fold's own build with 0237.

## For the next round

- With SPLIT=1 and memory held, the preload of recorded shapes came too late for 104 of 105 shapes on the build without 0234 (all 105 in time without the split): find why and whether time is lost.
- U's early-end test subtracts a load in a kernel's first two launches twice (see the limits).
- The first run of mini h8192 with U that decoded at about 31 tok/s instead of 50 in 2 of 12 runs: cause unknown.
- The first request of a run of llama3.1:8b takes 112 ms against native's 22.
- The stand-in suite `libstart` fails now and then on a busy machine (see the proofs): make its second run independent of the router's timing.
- One of three warm runs of mini-h2048 with 0234 differed from native: cause unknown.
