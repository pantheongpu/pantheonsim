# A first run that stays on the CPU by chance, and a run that died taken for a price (round 37, part I)

Two patches. `0211-stopped.patch` is section 6. The rest is `turbo/patches/0203-coldrun.patch`, a bug fix in the router, no switch: it acts wherever `Config::route3` is on, which is the default. `VGPU_HOST_GPU_DEFAULTS=0` is unchanged;
`VGPU_HOST_GPU_ROUTE_LOAD_BUDGET=0` gives the old rule back. Rigs: an RTX PRO 6000 (sm_120) and an A10G (sm_86), 8 vCPU each, driver 620.70.10, 2026-12-25 and 26.
Numbers are measured there unless marked otherwise. Cold = route directory, history, turbo's caches and the driver's compile cache all emptied before the series.

**Results**

1. RTX PRO 6000, 30 cold mini-B series a side: main left the first run on the CPU in **11 of 30**, with 0203 in **0 of 30**. On the merged tree (with r37-pr bdd9a2f7d and 0211) 7 of 15 against
   0 of 15. A miss costs 4.6 s over the first four runs.
2. The cause is a rule, not a race: the card's module loads, paid once, were charged to the 3 % the router may spend on a trial, and on this card they do not fit.
3. The A10G does not have the problem: 0 misses in 70 cold series on main. The "4 in 10" of round 36 was measured on the RTX PRO 6000 (`turbo/docs/cutguard-r36.md`, section 3).

## 1. The rate

`cold.py`, the two trees alternated, wall seconds, median [min, max] (`cold-blackwell.tsv`):

| RTX PRO 6000 | series | run 1 | run 2 | run 3 | run 4 | sum |
|---|---:|---|---|---|---|---|
| main, run 1 settled on the CPU | 11 | 21.23 [21.15, 21.38] | 6.54 [6.49, 6.57] | 6.56 [6.54, 6.61] | 4.86 [4.83, 5.19] | 39.25 [39.08, 39.40] |
| main, run 1 settled on the card | 19 | 20.98 [20.86, 21.19] | 4.66 [4.64, 4.69] | 4.74 [4.70, 4.78] | 4.31 [4.27, 4.59] | 34.70 [34.56, 35.00] |
| 0203, all on the card | 30 | 20.95 [20.80, 21.07] | 4.67 [4.61, 4.71] | 4.74 [4.45, 4.79] | 4.30 [4.26, 4.59] | 34.64 [34.31, 34.98] |

After the merge, main against this branch, 15 series each (`fin-blackwell.tsv`): main 7 on the CPU (sum 39.35 [39.30, 39.73]) and 8 on the card (34.78 [34.70, 35.07]); this branch 15 on the card
(34.81 [34.61, 35.00]). With the 15 of section 4 main missed 21 of 60.

| A10G | first runs | never moved to the card | first run, wall s |
|---|---:|---:|---|
| main (`a10g-repro.jsonl`) | 40 | 0 | 10.63 [10.17, 10.89] |
| main / 0203, alternated (`a10g-cold.jsonl`) | 30 / 30 | 0 / 0 | 10.69 [10.25, 11.18] / 10.66 [10.23, 10.94] |
| **emulation**, main / 0203 (`a10g-slow.jsonl`) | 30 / 30 | **13 / 0** | 11.10 [10.43, 12.03] / 10.88 [10.50, 11.11] |

The emulation is `slowload-diag.patch` in both trees, not in the product: each module load sleeps 6 ms more, so that the loads outgrow the budget as they do on the other card.
It was used to build and check the fix before an RTX PRO 6000 was free.

## 2. The cause

After 2,000 launches and 2 s a first run tries the CPU side and then the card in short windows. What the trials cost over the default may be 3 % of the run's time so far plus 5 ms
(`Router::room`). The card window opens on a machine where none of the program's modules is on the card yet:

| first card window, run 1 | RTX PRO 6000 | A10G |
|---|---|---|
| opens at | 18.5 s | 7.7 s |
| the budget's room | 0.58 s | 0.24 s |
| cost over the default until 300 launches are recorded | 0.77 s, of it 0.72 loads | 0.11 s |
| main: how it ended | over budget in 30 of 30, 1 to 125 launches recorded | complete in every run |

After an over-budget end the router decides with what was recorded. If those launches cover half of the program's recent time the card has a score, and wins; if not, it has none and the run
settles on the CPU side. Which it is depends on where in a decode step the window opened, so on milliseconds: 19 to 125 recorded launches ended on the card, 1 to 32 on the CPU.
All the while the loads that broke the budget were already paid.

Patch 0188 (`turbo/docs/firstmove-r36.md`) had taken those loads out of the card's *price*. It left them in the *budget* on purpose, and on the A10G, where it was measured, they fit.

## 3. The fix

`Router::one_time` now gets the load's seconds, and the window keeps their sum. A card window that is over the budget only by its loads goes on, while the loads are under a tenth of the
run's time so far (`Router::over_by_loads`). What bounds it:

- **In seconds:** the window's own limit, 1.5 s, plus the launch that is running. It does not grow with the run. A 60 s driver compile in one launch is paid whole, as before.
- **A dearer card:** the rule that ends a losing window early is unchanged and comes first. An earlier version of the patch also asked that the recorded launches be no dearer than the default; first uses
  other than loads failed that in 2 of 7 emulated runs, so it was taken out (`a10g-slowtry.jsonl` is that version).
- **Later trials:** the loads still count in what the exploration has spent, so the next trial waits for room as before.

With `VGPU_HOST_GPU_ROUTE_LOG=1` the window lines have `loads_ms=` and `host_gpu_route_loads:` has `load_windows=`, the windows that went on because of this rule.
Unit test: `test_turbo_coldrun_r37.cpp`, 6 cases.

## 4. With part C's fixes (branch r37-settle)

One tree with 0203 and part C's r37-settle (65458be48) on the RTX PRO 6000. `ROUTE_FIRSTUSE` is C's switch.

| 30 cold series each (`three-blackwell.tsv`) | first run on the card | sum of 4 runs, s | runs with `kept_history` > 0 |
|---|---:|---|---:|
| switch unset | 30 | 34.68 [34.53, 34.92] | 0 |
| switch =1 | 30 | 34.67 [34.40, 34.97] | 0 |

With 0203 no mini-B run is planned on the CPU, so C's fixes had nothing to do there. To see them act, the same tree with 0203's room switched off (`VGPU_HOST_GPU_ROUTE_LOAD_BUDGET=0`), 15 cold
series of 5 runs each (`three-off-blackwell.tsv`):

| | first run left on the CPU | run 3 after a miss | `kept_history` > 0 in run 3 | sum of 5 after a miss |
|---|---:|---|---:|---|
| main | 3 | 6.62 [6.57, 6.62] | 3 | 43.82 [43.65, 43.87] |
| the merged tree, switch unset | 6 | 5.93 [5.88, 5.96] | 0 | 43.01 [42.83, 43.19] |
| the merged tree, switch =1 | 4 | 5.93 [5.90, 5.95] | 0 | 43.08 [42.86, 43.28] |

C's history fix takes 0.8 s off after a miss, 0203 avoids the miss (about 4 s). The switch made no difference on mini-B. The three miss counts are the same old rule and too few to compare.
Series that do not miss sum to 39.1 to 39.2 s in all three.

## 5. Other programs

Sums over a cold series, seconds, median [min, max]. "main again" is the A/A control. Per run: `python3 -I scripts/r37-coldrun/othertab.py <file>`.

| A10G, runs 1 to 3 (`a10g-first.jsonl`) | series | main | main again | 0203 | native, one run |
|---|---:|---|---|---|---|
| mini-B | 5 | 24.04 [22.89, 24.24] | 24.05 [23.66, 24.19] | 23.84 [23.33, 24.09] | 5.93 |
| mini-h2048 | 5 | 18.28 [18.23, 18.82] | 18.38 [18.19, 18.81] | 18.72 [18.23, 18.91] | 5.47 |
| resnet50 training | 5 | 18.03 [17.99, 18.07] | 17.99 [17.97, 18.12] | 17.96 [17.88, 18.07] | 5.90 |
| 6-layer GPT | 2 | 227.17 [226.87, 227.48] | 227.15 [226.96, 227.34] | 226.40 [225.94, 226.85] | 5.42 |
| 3DCONV (short) | 5 | 1.67 [1.66, 1.71] | 1.66 [1.65, 1.72] | 1.66 [1.65, 1.67] | 0.52 |
| sc_gpu (short) | 5 | 2.19 [2.19, 2.23] | 2.19 [2.19, 2.24] | 2.23 [2.18, 2.24] | 0.58 |

- mini-h2048's first run looked slower with 0203 (6.80 against 6.40 and 6.37). No card window opens in it, and 24 series a side gave 6.79, 6.81 (main) and 6.80 (`a10g-dense-h2048.jsonl`): noise.
- The short programs end before the router tries anything, so they say nothing about 0203. Two programs of small kernels that are long enough for a card window were added:

| A10G, runs 1 to 4, 7 series (`a10g-off-*.jsonl`) | main | main again | 0203 | main, loads +20 ms (emulation) | 0203, loads +20 ms |
|---|---|---|---|---|---|
| items-long | 20.13 [19.96, 20.37] | 20.11 [19.96, 20.33] | 20.27 [20.05, 20.51] | 20.13 [19.97, 20.45] | 20.36 [20.16, 20.48] |
| tiny-long | 31.46 [31.29, 31.54] | 31.38 [31.16, 31.63] | 31.58 [31.42, 31.74] | 32.66 [32.28, 32.86] | 32.80 [32.72, 33.20] |

These are the programs where 0203 can only cost: its medians are 0.1 to 0.2 s higher (up to 1.1 %), inside the ranges. On items-long the card is the dearer side (5.4 s against 4.8 s a run); main's first run
goes there too when the loads fit the budget.

Ollama, granite3.1-moe:1b, 5 kept rounds of 3 server starts (`a10g-ollama.jsonl`), main / main again / 0203: first request of a cold start 5.43 / 5.42 / 5.45 s, whole first run 13.98 / 13.92 / 13.96 s,
decode in run 3 353.0 / 351.9 / 354.0 tok/s; every answer the same text.

Settled runs (4 and later):

| | A10G main | main again | 0203 | RTX PRO 6000 main | main again | 0203 |
|---|---|---|---|---|---|---|
| mini-B | 6.68 [6.66, 6.79] | 6.69 [6.26, 6.76] | 6.72 [6.36, 6.82] | 4.31 (run 4, section 1) | | 4.30 |
| mini-h2048 | 5.63 [5.58, 5.67] | 5.62 [5.58, 5.65] | 5.61 [5.14, 5.69] | 3.69 [3.65, 4.01] | 3.69 [3.64, 3.71] | 3.67 [3.65, 3.71] |
| resnet50 training | 5.91 [5.88, 5.99] | 5.90 [5.87, 6.03] | 5.93 [5.89, 5.95] | 3.95 [3.93, 4.04] | 3.95 [3.92, 3.99] | 3.97 [3.93, 4.00] |
| 6-layer GPT | 5.35 [5.32, 5.39] | 5.34 [5.31, 5.36] | 5.32 [5.32, 5.40] | 3.77 [3.75, 3.79] | 3.78 [3.77, 3.78] | 3.78 [3.77, 3.83] |

First runs on the RTX PRO 6000, main / main again / 0203: mini-h2048 17.35 / 17.32 / 17.31 s, resnet50 training 10.67 / 10.68 / 10.68 s (3 series each), GPT 118.5 / 118.8 / 120.3 s (one run each; no card
window opened in it).

Native on the RTX PRO 6000, median of 5 (`blackwell-native-warm.jsonl`): a first run with an empty driver cache takes 17 to 20 s, because the driver compiles; it needs up to three runs to fill the cache. Warm:
mini-B 4.84 s (runs 4 to 8 of one series, `blackwell-native-run8.jsonl`), resnet50 training 4.38, GPT 4.03; mini-h2048 was still compiling in its third run (17.1 s), so there is no warm row for it.

`VGPU_HOST_GPU_DEFAULTS=0`, one series of three runs a side (`a10g-dflt0.jsonl`), main / 0203: mini-B 11.65, 9.50, 11.54 / 11.64, 9.39, 11.48 s; mini-h2048 7.31, 6.64, 5.75 / 7.05, 6.68, 5.87 s; resnet50
training 425, 398, 401 / 425, 407, 408 s. One run each: they show that nothing breaks, not a difference.

After the first merge (r37-pr bdd9a2f7d against this branch with 0203 and 0211, A10G, mini-B, `a10g-fin-mini.jsonl`, 5 series of 6 runs): first run 10.56 [10.29, 10.83] / again 10.59 [10.54, 10.86] / this branch 10.56 [10.36, 10.81] s;
run 6: 6.72 [6.63, 6.76] / 6.61 [6.25, 6.67] / 6.68 [6.39, 6.75]. These rows ran with the router's log, which switches LAUNCHPATH's kept path off in all of them; 3 series of 7 without the log (`a10g-fin-nolog.jsonl`)
are level too: run 7 6.70, 6.72 and 6.72. After the second merge (973cfda37, part C's narrower history rule), 5 series of 6 runs again with the log (`a10g-fin3-*.jsonl`): items-long run 1 5.06 / 4.98 / 5.02 s,
run 6 4.77 / 4.85 / 4.80 s; mini-B run 1 10.66 / 10.58 / 10.68 s, run 6 6.65 / 6.65 / 6.69 s.
After the last one (63ba63434, LAUNCHPATH on by default), 5 series of 6 without the log (`a10g-fin6-mini.jsonl`), r37-pr / this branch: run 1 10.52 [10.50, 10.60] / 10.68 [10.49, 10.87] s, run 6 6.13 [6.11, 6.18] / 6.10 [6.06, 6.14] s.

**Qwen4** does not fit the RTX PRO 6000 rig (62 GB of host memory): a cold first run loads the weights on the CPU side and the engine stopped at its reserve, on both trees. No first-run number. Later runs, on
the card, not alternated: main 117.2 and 119.6 ms/token, 0203 118.7, 115.0, 116.1, native 88.0 and 86.3 (`qwen4-blackwell.tsv`). It showed the bug of the next section.

## 6. A run that died is not a price (patch 0211)

**The bug.** A program that the engine ends with an error still reaches its exit, and its time went into the router's record as a whole run. On Qwen4 main's record had `default` at 153 s after 535 of about
245,000 launches; in run 4, 153 s was near enough to the card's 142 s for another try, and the program died again.

**The signal** is what the engine knows: `acquire()` refused device memory the host could not back (the reserve, or a spill file that cannot grow), or a kernel ended with an error that ends the context.
Not used: "covered a small part of the launches known". The same command may rightly do less work the next time, and a program killed from outside does not store its exit at all.
A program that catches the error and then runs for more launches than before it is priced as ever.

**What is kept instead.**

| the run ended by | the record |
|---|---|
| a kernel's fault | as it was before the run, checkpoint saves included: the fault is the program's under any policy |
| memory | no price; the policy is set aside, and the cpu policy with the default (it keeps at least as much on the host). The next run is the card's |
| memory, under a policy that has run whole before | no price, nothing set aside: the host was short this time |
| memory, and no policy is left | the marks go and the next run starts over |

Dropping the run alone would be worse than the bug: without a record every run is a first run, and Qwen4 would die each time.

**The mark ends by itself.** With it go the memory the program had got by then and the settings in force (`VGPU_MEMORY_RAM_MB`, `_DIR`, `_HOST_RESERVE_MB`, `_HOST_GUARD`). A later start clears it when the
settings differ or when there is room for a tenth (at least 256 MiB) more than that. Only a start that finds a mark reads the host's memory. Both events print one line unless `VGPU_QUIET` is set. A mark never leaves a program
without a policy: when the card is ruled out as well the marks go, and with no usable driver the run stays in the simulator as before.

The per-program history (`hist_commit`) had the same fault: it could take the stopped run for a short program and hold the next one in the simulator, which then died too. It now ignores a stopped run.

**On the card**, `host_gpu_r37_stopped.cu` with 8 GiB of device memory in 4,096 launches (`stopped.sh`, `stopped-blackwell.tsv`; main 9b78cfb09 against this branch, one series each, so the seconds are only an indication):

| | main | with 0211 |
|---|---|---|
| run 1, room for about 3 GiB | dies; stored as a price of 1.5 s | dies; default and cpu set aside, said |
| runs 2 to 4, same shortage | card, cpu trial, card | card, card, card |
| run 5, default reserve | card | mark cleared, said; cpu trial; then the card |
| run 1 while another process holds the memory | dies; stored as a price of 1.8 s | dies; set aside |
| run 2, still held | card | card |
| run 3, memory free again, same settings | cpu trial, card | mark cleared, said; card, cpu trial, card |

The same script on the A10G's card, r37-pr 63ba63434 against this branch, gives the same picture (`stopped-a10g.tsv`): main stores 3.4 s and 2.3 s for the dead runs, this branch nothing.

In this program main happens to recover, because the card is cheaper than even the cut-off run; its record keeps the false price.

## 7. Outputs

mini-B's token ids are one of two sets, on main and with 0203 alike. Against native with `tieverify.py --mant 10` (`verify.tsv`): 881 runs are the same as native and 15 leave it at a tie (4 with 0203 alone, 3 of the merged branch, 5 of main, 2 of 0203 with part C's switch, 1 of the tree of section 4 with the room off): 0 failures. The second set leaves native's at step 12, where native's own
two best logits are 1 (RTX PRO 6000) or 2 (A10G) ulps apart. No run differs otherwise. In the A10G rows of the other programs the outputs of 0203 are those of main, run by run, but for `tiny`, whose second run differs from series
to series on main too, and one first run each of mini-B and the GPT on main.

## 8. Proofs

All on the A10G rig, this branch against the r37-pr it was merged with. "Bits" is the output of 140 files, once with the default switches and once with `VGPU_HOST_GPU_DEFAULTS=0`.

| branch | merged with | unit tests | stand-in suites | bits, default | bits, DEFAULTS=0 |
|---|---|---|---|---|---|
| b67662410 | bdd9a2f7d | 211 of 211 | 24 of 24 | 0 of 140 differ | 0 of 140 differ |
| bf19dc1eb | 973cfda37 | 211 of 211 | 24 of 24 | 0 of 140 differ | 0 of 140 differ |
| 30498dd72 | 6a6c79524 | 212 of 212 | 24 of 24 | 0 of 140 differ | 0 of 140 differ |
| f3ef549f6 | 63ba63434 (LAUNCHPATH on by default) | 212 of 212 | **23 of 24**, see below | 0 of 140 differ | not run |
| 396f87b0b | 49c911344 (parts K, B, V) | 213 of 213 | 24 of 24 | not run | not run |

**The failed suite is `stub`**, in its exact-mode check of the streak rule: all 6 launches went to the card and the output was right, but 4 instead of 6 were counted under that rule. The whole suite run again, twice on this branch and once on that r37-pr: passed each time.
The check alone, 300 times on each of the two trees, half of them with 8 busy loops beside it: 6 of 6 in all 600. Part B found the same check failing in 0.2 to 0.6 % of its runs beside other work, by two
measured times (`turbo/docs/cardmem-120-r37.md`), and patch 0197 repeats such a run. The failed run's own log was not kept, so that it was this is likely, not shown. Neither patch has code in exact mode's choice.

The stand-in suite of 0211 (`run_host_gpu_r37_stopped_stub.sh`) fails on main 9b78cfb09 and passes here.

396f87b0b is the branch head but for this document. Its merge brought part K's rule that ends a steady card run by its copies back (`copies_back`), which reads the cold run's work from the record; 0211 leaves
none of a stopped cold run there, so the rule finds nothing to go by (from reading the code; no test has the two together).

The timed rows of sections 1 to 5 ran **before** the merge (main 9b78cfb09 against e4e985943, which is main and 0203), except those that say otherwise. 0203's lines have not changed since.

## 9. Not tested

- 0203 on other cards than these two, and a real driver compile of many seconds inside a card window (bounded by one launch, as before).
- Why loads are slower on the RTX PRO 6000 (0.72 s against 0.11 s).
- Several simulated devices, and AMD.
- 0211: a spill disk that fills up, a cgroup limit, a kernel fault on a real card, and a server that is killed after it ran short. A shortage that only a policy's later part would meet is not foreseen.
- Qwen4's first run.

## 10. Files

`scripts/r37-coldrun/`: `cold.py` (cold series into a `.tsv`), `tab.py` (its table), `rows.sh`, `rate.py`, `othertab.py`, `olltab.py`, `stopped.sh`, `mkpatch.sh` (both patches), `slowload-diag.patch`, `README.md`.
Data in `docs/coldrun-r37-data/`. `a10g-budget.jsonl` is a first attempt at an emulation, by a smaller budget (`VGPU_HOST_GPU_ROUTE_BUDGET=0.009`): it kept the card window from opening at all, which is another state, and was dropped.
