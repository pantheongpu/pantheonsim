# Round 37 part C: why a program sometimes never settles on the card (patch 0198)

Rig: RTX PRO 6000 (sm_120), g7e.2xlarge, 8 vCPU, 62 GB, driver 620.70.10, PyTorch 2.14.1+cu130. Data: `settle-r37-data/` (`runs.tsv` and `runs-forms.tsv`: a line a run; the other files are the tables made from them). Scripts: `scripts/r37-settle/`.

## 1. The question

In round 36, part U7 saw one series with `VGPU_HOST_GPU_LAUNCHPATH` and `VGPU_HOST_GPU_CARDMEM` both on in which the router had not settled on the card after
six mini-h2048 runs. The switches do not cause it. It happens on main with neither of them, and most often then. Two defects of the default path cause it.

## 2. The two causes

**First-use price.** Route3 judges a policy by whole runs. With an empty driver compile cache the card's first whole run holds about 1.2 s of loads that later runs
do not pay (0.37 s or more remain). In one failing series the card was priced at 5.139 s against the default's 4.437 s, a ratio of 1.158. A policy that lost its one
priced run gets a second one only within `retry_ratio` (1.10), so the card was never run again.

**History hold.** A complete run that the router planned on the CPU never starts the driver. `r28launchq_hist` (patch 0071) takes a run that never used the driver
for a short program and marks it a candidate. The next run is then held in the simulator until 0.25 s of simulator time are spent (about 26,000 of
mini-h2048's 73,600 launches). When that run is the card's second trial, the card is priced by it for good.

A program that launches no kernel is held in every later run: it spends no simulator time, so the hold never gives up and its verdict stays "tiny" (section 5).

U7's one series was most likely an ordering effect: its variants shared one compile cache, and "both" ran first on the card. That is inferred from its script, not shown.

## 3. The fix

Patch 0198 has two halves.

**History, no switch.** A run that the router planned on the CPU marks the program as short only by its own work: its kernels took the simulator some time, less than the
history's bound for a tiny program (half the driver's start, 0.125 s), and no library call was computed on the host (`r28q::planned_cpu_short`). A first form dropped the
mark for every such run. It cost short programs the start of a driver they do not need: up to 0.06 s of a 0.15 to 0.6 s run (section 5). The narrow rule does not.

A held run also counts the time its library calls took on the host (`r28q::held_is_long`). At 0.125 s or more, simulator time included, the program becomes long and is not
held again. That mends a "tiny" record that an older build wrote; otherwise each held run would confirm it for good.

**`VGPU_HOST_GPU_ROUTE_FIRSTUSE`.** The one priced run keeps its one-time seconds beside its price (`Price::once_s`, the table's L line, written only with the switch on).
A policy that lost that run by more than `retry_ratio`, but would have won without those seconds, runs once more. The price is then the smaller of the two, as before. It
can cost one more run per program and policy, held by the trial's bound.

**Why a second run and not a price without the one-time seconds.** The simpler form needs no switch, and settles mini-h2048 as well (section 4). But it also drops loads that
come back in every run. With caches emptied it settled sc_gpu on the card in 3 of 3 series, at 0.39 s a run against 0.33 s on the CPU. The second-run form did so in 1 of 3.

## 4. mini-h2048, series of 8 runs

Every series starts from an empty route table and empty caches. Settled: the router's last choice in the series is the card. 20 series a row, order rotated, main 9b78cfb09
against main with the first form of 0198 and FIRSTUSE=1 (`h-cold.tsv`):

| Switches on | main: settled | main: last run, s | fix: settled | fix: last run, s |
|---|---|---|---|---|
| neither | 0 of 20 | 4.90 [4.85, 5.10] | 20 of 20 | 4.53 [4.47, 4.87] |
| LAUNCHPATH | 13 of 20 | 4.12 [4.05, 4.94] | 20 of 20 | 4.09 [4.04, 4.42] |
| CARDMEM | 6 of 20 | 4.87 [4.22, 5.25] | 20 of 20 | 4.25 [4.20, 4.45] |
| both | 14 of 20 | 4.08 [4.04, 4.93] | 20 of 20 | 4.08 [4.05, 4.17] |

So U7's case, both switches on and not settled, is 6 of 20 series on main. The history half alone settled 2 of 13. The simpler form of section 3 settled 13 of 13.

The fix in this table is the first form of the history half. With the narrow rule that is folded, neither switch on and no FIRSTUSE: 0 of 4 settled, no held run; with both switches on
and no FIRSTUSE: 4 of 4, and 2 of 2 in section 5's run (`hist2-h2048.tsv`, `def-h2048.tsv`).

With the compile cache kept, main settled in all 24 series (6 for each combination, `h-kept.tsv`): the first-use price needs an empty cache.

## 5. Other programs

Settled rows are the last five runs of each series: median [min, max]. `before` is `r37-histfix` (0198's history half, every other default as on main), run twice as `before` and
A/A. `defaults` has LAUNCHPATH, CARDMEM and ROUTE_FIRSTUSE on. Files `def-*.tsv`.

Two series a row, 12 runs (mini-B) or 13 (mini-h2048):

| Program, caches | native | before | A/A | defaults | defaults, FIRSTUSE=0 | DEFAULTS=0 |
|---|---|---|---|---|---|---|
| mini-B, empty, s | 4.81 | 4.28 | 4.28 | 3.92 | 3.92 | 6.84 |
| mini-B, empty, tok/s | 49.6 | 28.4 | 28.4 | 41.0 | 40.9 | 11.0 |
| mini-B, kept, s | 4.82 | 4.29 | 4.29 | 3.92 | 3.92 | 6.54 |
| mini-B, kept, tok/s | 49.9 | 28.3 | 28.4 | 40.9 | 40.9 | 14.3 |
| mini-h2048, empty, s | 5.02 | 4.89 | 4.89 | 4.09 | 4.09 | 5.19 |
| mini-h2048, empty, tok/s | 97.1 | 40.2 | 40.3 | 77.0 | 77.2 | 34.3 |
| mini-h2048, kept, s | 5.03 | 4.50 | 4.50 | 4.08 | 4.07 | not measured (section 8) |
| mini-h2048, kept, tok/s | 97.2 | 51.2 | 51.6 | 76.8 | 77.1 | not measured |

mini-h2048 with empty caches is on the card in 0 of 10 settled runs before and in 10 of 10 with the defaults. The other rows are on the card in 10 of 10 either way, except
DEFAULTS=0 (0 of 10).

**Short programs** (seven, three series of 13 runs, caches empty and kept). silu, bilateral, GEMM and pathfinder stay off the card, and ATAX stays on it, at the same time as before
within the spread. sc_gpu is the exception, and FIRSTUSE's cost: with empty caches it settles on the card in 2 of 3 series (1 of 3 with FIRSTUSE=0, 0 of 3 before), where a run
takes 0.360 s and not 0.330 s. With kept caches the card is chosen without FIRSTUSE too.

**Qwen4-35B-FP8 is not measured: it does not fit.** Loading stopped at 73% of the weights, when the simulator's copy left the 62 GB host less than its 3.8 GB reserve. Native ran it at
11.5 tok/s (one run).

**Programs of library calls alone** (200 products `m @ m`). Main held them in every run after the first few, at 614 steps/s; with 0198 they run at 3,770 (native 41,200).
A stuck record of the unfixed build heals: one run at 1,067 steps/s, then 3,866, and the record says long (`heal` in `runs.tsv`, one series). The step to native is not this patch's matter.

**Outputs.** The short programs print the same in every variant. Against native, the 1,966 mini-h2048 and 288 mini-B runs with stored ids differ only at token 41 (mini-h2048) or
token 12 (mini-B); native's own two best logits are 1 ulp apart at both. Tie-verify of the defaults tree, one series of 8 with empty caches: mini-B 8 same as native; mini-h2048 5 same,
3 at that tie, none bad (`tie-*.tsv`).

## 6. Proofs

Each on a fresh build on the rig. The 140 files are compared with r37-pr's build, with nothing set and with `VGPU_HOST_GPU_DEFAULTS=0`.

| Tree | Unit tests | Stand-in suites | 140 files, different |
|---|---|---|---|
| history half only, `r37-histfix` 95ea74c94 | 210 of 210 | 23 ok | 0 and 0 |
| all three defaults, 15157d89b: the tree of the `defaults` rows | 211 of 211 | 23 ok | 0 and 0 |
| the same on r37-pr b1c91a7e0, fe2f70b9e | 211 of 211 | 23 ok | 0 and 0 |
| the same on r37-pr 49c911344 (parts B, K, V), e71b6177f | 212 of 212 | 23 ok | 0 and 0 |
| the same on r37-pr 8cd1eb7a1 (patches 0202, 0203, 0211), 8495c3c72 | 215 of 215 | 25 ok | 0 and 0 |

`apply.sh`, `check.sh` and `turbo-lint` pass on all five. Tests of this part: step 198 of `run_host_gpu_stub.sh` (fails on main), step 9 of `run_host_gpu_r28_libs2_stub.sh`,
`test_turbo_firstuse_r37` and two cases of `test_turbo_launchq_r28`.

The rows of sections 4 and 5 were measured before parts B's and K's last changes (patches 0185 and 0205). On e71b6177f one series of 8 each, empty caches, settled on the card with FIRSTUSE on
and off alike: mini-h2048 last run 4.08 and 4.09 s (77.2 tok/s), mini-B 3.93 and 3.92 s (41.4 and 41.3 tok/s;
the FIRSTUSE=0 series has 7 runs).

On 8495c3c72, empty caches, 8 runs a series with the logits printed (so slower than the rows above): mini-h2048 settled on the card in 4 of 4 series, last run 4.11 s; mini-B in 2 of 2,
3.97 s. Against native, mini-B's 16 runs give the same tokens; of mini-h2048's 32, 19 do and 13 part at the 1-ulp tie at token 41. The logits were checked for mini-B and for two of the
four mini-h2048 series, none bad; the logs of the other two were overwritten (`last` and `nat-*` in `runs.tsv`).

## 7. The defaults

LAUNCHPATH and CARDMEM can be on together. The series that did not settle is not their doing, and with 0198's history half both on settled in every series run here: 4 of 4, 2 of 2 and,
on e71b6177f, 1 of 1.

ROUTE_FIRSTUSE is worth less once they are on. It is proposed as a default because a program that misses the card this way stays off it for good, at about half the decode speed, and the
only cost found is sc_gpu's 0.03 s a run with empty caches. No failure without it was seen in those 7 series, which is too few to say it is not needed. Leaving it off is a fair choice too.

## 8. Not done, and open

- **`VGPU_HOST_GPU_DEFAULTS=0` can take about 35 s a token** in mini-h2048's second run, on unmodified main (9b78cfb09) as on the defaults tree (`defaults0-rate.tsv`). It looks like
  a hang and ran into this campaign's 1,500 s limit; tokens keep coming. Two stack samples show `reset_for_simulator` -> `pull_chunks` before simulated launches. Part B found it first. Not
  fixed here, and the reason for the missing DEFAULTS=0 row.
- **A negative steady score drops a whole record.** When the driver's start and loads are longer than a short program's launches, `steady()` can store a negative score, and the
  table's reader then rejects the record. Seen only with the stand-in driver: none of 2,241 real tables of this campaign has one. Not fixed.
- U7's own series was not replayed; its ordering cause is inferred.
- sc_gpu on the card by the router's choice, with kept caches, although the CPU is faster by about 0.03 s: the choice is main's, not looked into.
- One card model (sm_120) and one CPU. Parts A, B, I and K have other rows.
