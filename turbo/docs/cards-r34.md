# Round 34 part V: do the defaults hold on the L4, L40S and T4? (and patch 0142, VGPU_HOST_GPU_GRAPHBOUND)

Branch `r34-cards` off origin/r34-pr. Scripts: `scripts/r34-cards/` (setup.sh, run.sh, gbrun.sh, tv.sh, proofs.sh, fetch.sh, vadd.cu, sgemm.cu,
oll_table.py, progs_table.py, cardsum.py, summary.py). Data: `docs/cards-r34-data/<card>/` (the base runs) and `docs/cards-r34-data/<card>gb/`
(patch 0142's A/B), each with `card.tsv` (one line per workload, step, variant and metric: median, min, max, kept runs; the numbers the
"Turbo performance" page lifts) and `docs/cards-r34-data/summary.md` (the cross-card table of section 2).

## 1. Machines and method

| card | instance | host CPU (8 vCPU, every run pinned to 0-7) | simulated profile | driver |
|---|---|---|---|---|
| Tesla T4 (sm_75, 16 GB) | g4dn.2xlarge us-east-1 | Xeon Platinum 8259CL | nvidia/t4 | 620.70.10 |
| L4 (sm_89, 24 GB) | g6.2xlarge us-east-2 | AMD EPYC 7R13 | nvidia/l4 | 620.70.10 |
| L40S (sm_89, 48 GB) | g6e.2xlarge us-east-1 | AMD EPYC 7R13 | nvidia/l40s | 620.70.10 |

Base build (section 2): origin/r34-pr d4c8350a6 + scripts (tree `fin`, COMMIT 8283b75b7), Release, `-DVGPU_LTO=OFF`, CUDA 13.0, built on each rig.
Variants everywhere: `native` (the program on the card, no simulator), `dflt` (the 0090 defaults, nothing set), `dflt2` (the same again: the A/A
pair), `old`/`d0` (`VGPU_HOST_GPU_DEFAULTS=0`: the control). Every cell: median [min, max] of 5 kept runs after 2 warm ones, the order of the
variants rotated and reversed per round.

- mini rows (`scripts/r30-fold/ab.sh`, each variant its own route directory): mini-B, mini-h2048 (mini-Ergo, torch), granite3.1-moe:1b (Ollama
  0.21; `old` also has `GGML_CUDA_DISABLE_FUSION=1`, as every fold since round 28, hence its other text), then `verify.sh` on the mini rows.
- Ollama 0.40.21 (`scripts/r30-ollbig/decide.sh`, `VGPU_HOST_GPU_ROUTE_DIR=off`: no record, every run is a first run): llama3.1:8b and
  qwen3.5:4b. `first` = a fresh server, requests 66a, 66b, 483a, 1899a with 32 new tokens each; `warm` = 10 warm prefills then one 256-token
  decode. Plus one CPU-only turbo run of qwen3.5:4b per card (66a, 8 new tokens, no card).
- programs (new, `scripts/r34-cards/vadd.cu`, `sgemm.cu`, built `-arch=native` on each rig): vadd 64M floats x 10 launches (exact check),
  cublasSgemm 4096 x 5 calls (64 samples against a double reference); every run prints a hash of the result.

Step 0 (L4): unit lists 136/136 (turbo) and 11/11 (host_gpu), all 10 stand-in suites PASS on the base build.

## 2. The standard table: native / defaults / DEFAULTS=0 per card

Base build (0142 not in it). Medians of 5 kept runs; `docs/cards-r34-data/summary.md` (`scripts/r34-cards/summary.py`).

| row | t4 native | t4 dflt | t4 DEFAULTS=0 | t4 dflt vs DEFAULTS=0 | l4 native | l4 dflt | l4 DEFAULTS=0 | l4 dflt vs DEFAULTS=0 | l40s native | l40s dflt | l40s DEFAULTS=0 | l40s dflt vs DEFAULTS=0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| granite warm decode tok/s | 259.3 | 152.3 | 51.8 | +194.2% | 348.9 | 318.0 | 167.4 | +89.9% | 543.9 | 455.9 | 191.9 | +137.6% |
| granite warm prefill tok/s | 7357.9 | 4259.1 | 2224.1 | +91.5% | 16459.3 | 8320.9 | 3975.9 | +109.3% | 23627.2 | 9663.3 | 4244.8 | +127.6% |
| mini-B whole run s | 6.540 | 8.341 | 13.9 | +67.2% | 4.810 | 5.912 | 7.579 | +28.2% | 4.776 | 5.949 | 7.899 | +32.8% |
| mini-B decode tok/s | 24.8 | 12.5 | 4.501 | +177.6% | 30.8 | 16.5 | 10.2 | +62.8% | 30.8 | 16.3 | 10.1 | +62.0% |
| mini-h2048 whole run s | 5.873 | 6.659 | 8.167 | +22.6% | 4.296 | 4.579 | 5.142 | +12.3% | 4.271 | 4.495 | 5.482 | +22.0% |
| mini-h2048 decode tok/s | 47.9 | 21.1 | 12.3 | +71.9% | 59.2 | 21.7 | 23.2 | -6.5% | 60.9 | 22.3 | 22.7 | -1.8% |
| llama3.1:8b first request prefill tok/s | 238.4 | 67.9 | 21.4 | +218.2% | 418.6 | 101.4 | 34.0 | +198.4% | 468.4 | 89.5 | 35.0 | +155.4% |
| llama3.1:8b first request decode tok/s | 43.8 | 39.8 | 37.3 | +6.9% | 51.5 | 45.3 | 37.7 | +20.2% | 127.8 | 95.0 | 66.3 | +43.2% |
| llama3.1:8b warm prefill tok/s | 1212.9 | 894.6 | 858.8 | +4.2% | 3029.0 | 1884.6 | 1785.2 | +5.6% | 7524.1 | 2710.2 | 2415.6 | +12.2% |
| llama3.1:8b warm decode tok/s | 42.5 | 40.5 | 38.9 | +4.2% | 50.8 | 16.3 | 16.0 | +1.5% | 130.6 | 120.3 | 19.8 | +506.3% |
| qwen3.5:4b first request prefill tok/s | 179.9 | 40.1 | 10.6 | +277.9% | 279.9 | 71.4 | 22.9 | +211.1% | 297.1 | 60.9 | 23.2 | +162.9% |
| qwen3.5:4b first request decode tok/s | 54.6 | 42.2 | 39.8 | +6.0% | 74.1 | 55.9 | 8.253 | +577.4% | 148.7 | 89.9 | 64.4 | +39.4% |
| qwen3.5:4b warm prefill tok/s | 1250.9 | 25.0 | 574.2 | -95.7% | 2548.3 | 1732.2 | 946.0 | +83.1% | 3687.6 | 2049.5 | 992.8 | +106.4% |
| qwen3.5:4b warm decode tok/s | 54.0 | 48.6 | 44.7 | +8.7% | 73.6 | 67.9 | 64.3 | +5.7% | 153.9 | 131.7 | 116.2 | +13.4% |
| vadd 64M x10 wall s | 1.205 | 1.514 | 1.516 | +0.1% | 0.988 | 0.996 | 1.002 | +0.6% | 0.974 | 0.966 | 0.961 | -0.5% |
| sgemm 4096 x5 wall s | 0.716 | 0.834 | 0.834 | +0.0% | 0.640 | 0.596 | 0.597 | +0.2% | 0.597 | 0.577 | 0.564 | -2.3% |

CPU-only turbo (qwen3.5:4b, request 66a, one run per card, no card used): prefill / decode tok/s T4 host (Xeon 8259CL) 0.444 / 0.059, L4 host
(EPYC 7R13) 0.914 / 0.076, L40S host (EPYC 7R13) 0.908 / 0.077.

"dflt vs DEFAULTS=0": positive = the defaults are better (tok/s higher, seconds lower). Per-card tables with ranges and the A/A pairs:
`docs/cards-r34-data/<card>/{mini,oll,progs}/table.md`. A/A (dflt2 against dflt) is within 0.0-1.5% on every whole-run row except L40S
mini-h2048 (3.7%), and within 2.5% on every prefill/decode row.

**Rows where the defaults lose to DEFAULTS=0 by more than 1%:**

1. **T4 qwen3.5:4b warm prefill: 25.0 tok/s against 574 (-96%)**, and on the L4 the defaults' llama3.1:8b warm decode is no better than
   DEFAULTS=0 (16.3 against 16.0 tok/s; native 50.8) where the L40S gets 120 tok/s. One cause, section 3; fixed by patch 0142.
2. mini-h2048 decode tok/s: L4 -6.5%, L40S -1.8% (A/A 0.2% / 1.1%). Not a loss: the router (ROUTE3) prices whole runs, and the
   whole run is 12.3% / 22.0% faster under the defaults. Per run (L4, `docs/cards-r34-data/l4/mini/mini-h2048.jsonl`): its runs under the CPU
   policy take 4.54 s with 21.6 tok/s decode, under the card policy 4.67 s with 27.9 tok/s, the DEFAULTS=0 runs 5.14 s with 23.2 tok/s: it picks
   the CPU policy for the shorter prefill. Nothing to fix (a decode-weighted objective would be a different product decision).
3. L40S sgemm 4096 wall: 0.577 s against 0.564 (-2.3%, A/A 0.9%; 13 ms). The defaults' own two first runs took 1.27 s (the route directory's
   card trial), the kept runs 0.57-0.58; not on the L4 (+0.2%) or the T4 (+0.0%). Not investigated (the L40S rig was gone by then).

**Correctness.** Every defaults run of every row on every card: programs' hashes = native's (vadd bit-exact, sgemm the cuBLAS kernel's own
bits), warm Ollama texts = native's in 7/7 runs, mini-h2048 ids = native's. Two notes:
- T4 mini-B: the `dflt` verify run's ids differ from native's from step 12 on (worst |diff|/largest logit 4.46e-2). Part H showed this is a
  near-tie, not an error: native's top-2 logits at decode step 12 are 2 fp16 ulps apart (tokens 1142 and 753); the T4 run's ids are
  native's up to index 12, then 753 where native has 1142 (`docs/cards-r34-data/t4/mini/verify/`). The tie-aware verify of section 4 counts
  these as ties.
- Ollama `first` texts: on the L4 and the T4 every turbo variant's first-request text differs from native's in every run (0/7, the same one
  text in every run, DEFAULTS=0 included: turbo is not bit-exact), on the L40S they match (7/7). Not a defaults effect.

**T4 (sm_75).** Everything runs: every row, every variant, rc=0, no kernel refused, no failed card launch.

## 3. Cause: a CPU challenger window that opens on a CUDA graph replay

`host_gpu_route` lines of the warm runs (decide.sh's records, `hg`):

| card / model | run | decode ms/token | explored_units | cpu_units | route spent_s |
|---|---|---|---|---|---|
| L4 llama3.1:8b dflt | 1 of 7 | 20.4 | 0 | 0 | 0 |
| L4 llama3.1:8b dflt | 6 of 7 | 61.5-68.2 | 1 | 301-315 | 10.5-12.2 |
| L4 llama3.1:8b d0 | 7 of 7 | 62.3-69.1 | 1 | 301-315 | 10.5-12.3 |
| T4 qwen3.5:4b dflt | 7 of 7 | 20.4-20.8 | 1 | 271-279 | 69.8-78.4 (warm prefill 24-27 tok/s) |
| T4 qwen3.5:4b d0 | 7 of 7 | 22.0-39.3 | 5-6 | 5-210 | 0.8-4.6 (warm prefill 567-575 tok/s) |
| L40S llama3.1:8b dflt | 7 of 7 | 8.3 | 0 | 0 | 0 (windows=2: no exploration) |

The router (patch 0067 with ROUTE2/ROUTE3, the 0090 defaults) explores a CPU window after its gate. Its first unit there is a CUDA graph
replay (llama.cpp captures each decode/prefill step as a graph): `r27_graph_begin` calls `r27->begin(graph_key, t, false, false)` with no CPU
prediction, so route2's skip of a CPU window "predicted to cost trial_ratio x the incumbent" cannot fire for a graph, and the window's budget and
early end are asked only after the unit is paid. The whole graph (one step of an 8B model, ~300 kernel nodes) then runs node by node in the
simulator: 10-12 s on the L4, 72-78 s on the T4. One unit is `explored_units=1`; its ~300 node launches are the `cpu_units`. Whether the router
gets to explore depends on timing (the gate's seconds, the budget's room), hence 6 of 7 runs on the L4, every run on the T4, none on the L40S.
(DEFAULTS=0's router pays it too on the L4, so that was never a "defaults lose" row there; on the T4 qwen DEFAULTS=0's router explores too and its
windows cost 0.8-4.6 s, 5-210 launches: they do not start on a whole graph run in the simulator.)

## 4. Patch 0142: VGPU_HOST_GPU_GRAPHBOUND

`turbo/patches/0142-graphbound.patch`, `turbo/files/include/vgpu/host_gpu_r34_graphbound.hpp`, `turbo/files/tests/unit/test_turbo_graphbound_r34.cpp`.
When a CPU challenger window (route2/route3 on, the incumbent not the CPU) runs a graph replay node by node, the replay is watched at each node
launch: once it has run longer than `ratio` (3, `VGPU_HOST_GPU_GRAPHBOUND_RATIO`) times the graph's incumbent price (its mean under the
incumbent, else the incumbent's running unit price) and at least `floor_s` (0.25 s, `_FLOOR_S`), the rest of its nodes go back to the
incumbent's rules (their products too: `r27_cpu_work` off for the rest of the replay) and the CPU policy is ruled out for the run
(`r27::Router::rule_out`: the window ends at the next unit, CPU is not explored again). No summed node prediction (a PTX-only node is priced 0,
part N's finding). The replay is split between the sides node by node, as any graph that is not replayed as one card graph: same bits as any
other route of those nodes. `host_gpu_graphbound: on ratio floor_s armed cut cut_after_s` in the summary. Read through r28_env.

### 4.1 A/B (tree `gb` = 10c771973: r34-pr f9782d27e with SAFEWARM + 0142, switch off unless set)

Same method as section 2, same rigs, one more variant `gb` = `VGPU_HOST_GPU_GRAPHBOUND=1` (`scripts/r34-cards/gbrun.sh`). Medians [min, max] of 5 kept.
Data: `docs/cards-r34-data/{l4gb,t4gb}/` (card.tsv has the `gb` rows).

| card | row | native | dflt | dflt2 (A/A) | DEFAULTS=0 | gb |
|---|---|---:|---:|---:|---:|---:|
| L4 | llama3.1:8b warm run s | 15.8 | 33.3 [31.5, 33.5] | 31.7 | 35.5 | **21.8 [21.4, 22.4]** |
| L4 | llama3.1:8b warm decode ms/token | 19.7 | 68.1 [61.6, 68.2] | 61.4 | 62.4 | **22.4 [22.1, 22.5]** |
| L4 | llama3.1:8b warm prefill tok/s | 3020 | 1901 | 1916 | 1804 | 1900 |
| L4 | llama3.1:8b first, whole s | 9.06 | 11.3 | 11.4 | 15.4 | 11.3 |
| L4 | qwen3.5:4b warm run s | 14.7 | 19.4 | 19.5 | 25.6 | 19.5 |
| L4 | qwen3.5:4b first, whole s | 8.23 | 10.7 | 10.7 | 16.7 | 10.7 |
| L4 | granite whole s | 4.19 | 5.08 | 5.08 | 10.22 | 5.09 |
| L4 | mini-B whole s | 4.85 | 5.72 | 5.75 | 7.58 | 5.72 |
| L4 | mini-h2048 whole s | 4.33 | 4.52 | 4.58 | 5.18 | 4.54 |
| T4 | qwen3.5:4b warm run s | 19.2 | 100.7 [100.1, 106.3] | 100.5 | 41.0 | **30.0 [29.9, 30.4]** |
| T4 | qwen3.5:4b warm prefill tok/s | 1249 | 26.2 | 26.3 | 572 | **493 [491, 495]** |
| T4 | qwen3.5:4b warm decode ms/token | 18.6 | 20.5 | 20.7 | 22.6 | 20.6 |
| T4 | qwen3.5:4b first, whole s | 10.8 | 15.6 | 15.7 | 20.9 | 15.7 |
| T4 | llama3.1:8b warm run s | 19.8 | 28.8 | 28.9 | 35.7 | 28.7 |
| T4 | llama3.1:8b first, whole s | 11.6 | 16.2 | 16.1 | 34.8 | 16.2 |
| T4 | granite whole s | 5.70 | 8.27 | 8.20 | 16.57 | 8.28 |
| T4 | mini-B whole s | 6.53 | 8.11 | 8.04 | 14.00 | 8.03 |
| T4 | mini-h2048 whole s | 5.90 | 6.62 | 6.58 | 8.14 | 6.55 |

Route lines: the L4 llama warm `dflt` runs opened the CPU graph window in 7/7 runs (route spent 10.5-12.6 s); `gb` cut it in 7/7 after
0.42-0.51 s (spent 0.43-0.53 s, cpu_units 8-18). T4 qwen warm: `gb` cut in 7/7 after 1.72-1.74 s (spent 0.81-0.87 s) where `dflt` paid 70-78 s.
The rows where no CPU graph window opens (L4 qwen, both firsts, granite, mini) never cut (`armed=0` or no window) and are equal within the A/A.

Every row: texts/ids as `dflt` (Ollama warm texts 7/7 = native everywhere; mini-h2048 ids = native). Tie-aware verify (part H's
`scripts/r34-keepfix/tieverify.py`, `scripts/r34-cards/tv.sh`: native once, then dflt / gb / DEFAULTS=0, 2 warm + 10 kept each, own route dirs):

| card | mini-B | mini-h2048 |
|---|---|---|
| L4 | ok=30 | ok=30 |
| T4 | ok=28, tie=2 (dflt run 1 and gb run 1: diverge at step 12, native's top-2 gap 1 ulp) | ok=30 |

Not the L40S: the rig was gone (section 7); its base runs never opened a CPU window on a graph, so there is nothing for the bound to cut.

### 4.2 The ratio

The remaining T4 qwen warm cost is the 1.72 s cut window: warm prefill 493 tok/s against DEFAULTS=0's 572 (-14%), though the whole warm run is
26% faster (30.0 s against 41.0). A ratio arm (`docs/cards-r34-data/{t4ratio,l4ratio}/`, 5 kept of 7):

| row | DEFAULTS=0 | ratio 3 (default) | ratio 1.5 | ratio 1 |
|---|---:|---:|---:|---:|
| T4 qwen3.5:4b warm run s | 40.8 | 30.2 | 29.9 | 30.2 |
| T4 qwen3.5:4b warm prefill tok/s | 572 | 494 | 493 | 491 |
| T4 cut_after_s (7 runs) | - | 1.72-1.74 (one run 0.28) | 1.72-1.74 | 1.72-1.74 |
| L4 llama3.1:8b warm run s | - | 21.8 | 22.0 | 22.0 |
| L4 cut_after_s (7 runs) | - | 0.42-0.51 | 0.42-0.51 | 0.42-0.51 |

The ratio does not move the cut: the bound is asked at each node launch, and on the T4 one node of the qwen prefill graph takes about 1.7 s on
the CPU, so the first check past the limit comes after it (in the one run whose window started on a different graph, 0.28 s and 787 tok/s). Closing
the last 14% needs a CPU price for a node before it is launched (a PTX-only node is priced 0: part N's area, 0135), not a smaller ratio.
Ratio stays 3.

## 5. Proofs

On the L4, tree `gb2` = r34-cards 7cac13f44 (patch 0142 + origin/r34-pr 3c249094a merged), against tree `fin` (r34-pr d4c8350a6), by
`scripts/r34-cards/proofs.sh gb2 fin` (output kept on the rig, numbers here):

| proof | result |
|---|---|
| apply.sh | rc 0 |
| check.sh | turbo layer reproduces public resolved (615 files checked) |
| unit tests (scripts/ci/turbo-unit-tests.py, found by name, as CI) | 155 selected, 100% passed (test_turbo_graphbound_r34 3/3) |
| stand-in suites, switches unset | 17 ok, 0 failed |
| stand-in suites, VGPU_HOST_GPU_GRAPHBOUND=1 | 17 ok, 0 failed |
| 140-file proof, unset | files=140 different=0, rc_nonzero 0/0 |
| 140-file proof, VGPU_HOST_GPU_DEFAULTS=0 | files=140 different=0, rc_nonzero 0/0 |
| 140-file proof, VGPU_HOST_GPU_GRAPHBOUND=1 | files=140 different=0, rc_nonzero 0/0 |

Also on each A/B rig before its runs (tree `gb`, 10c771973): test_turbo_graphbound_r34 3/3, test_turbo_route_r27 21/21, test_turbo_route2_r28 24/24
(L4 and T4).

## 6. Recommendation

**VGPU_HOST_GPU_GRAPHBOUND on by default** (878013e4d: in kR28DefaultOn; test_turbo_defaults_r28 lists it; `_RATIO` 3, `_FLOOR_S` 0.25).
Against the current defaults it is a pure win: two rows much better (L4 llama3.1:8b warm 33.3 -> 21.8 s, decode 68.1 -> 22.4 ms/token; T4
qwen3.5:4b warm 100.7 -> 30.0 s, prefill 26 -> 493 tok/s), every other row within its A/A, outputs unchanged (140-file proof x3, tie-aware
verify, texts), and it only acts inside a route2/route3 CPU challenger window on a graph (off with DEFAULTS=0, so the control is unchanged).

After it, the defaults still lose to DEFAULTS=0 by more than 1% on: T4 qwen3.5:4b warm prefill tok/s (493 against 572, -14%; the run is 26%
faster; section 4.2), and the mini-h2048 decode rows (L4 -6.5%, L40S -1.8%; the router's whole-run choice, section 2). Everything else holds
on all three cards. The defaults-on confirmation run on the T4 (tree `gbd` = ab9d74b8e, nothing set; `docs/cards-r34-data/t4dflt/`):
qwen3.5:4b warm, 5 kept of 7: defaults 30.2 s [30.1, 30.4], prefill 493.5 tok/s, decode 20.7 ms/token, the window cut in 7/7 runs after 1.70-1.74 s;
DEFAULTS=0 41.2 s, 552 tok/s, 22.7 ms/token (the same numbers as the `gb` arm: the default reads as GRAPHBOUND=1). The turbo unit tests on that
tree: 155 selected, 100% passed (test_turbo_defaults_r28 with GRAPHBOUND in the list, the defaults table test, test_turbo_graphbound_r34).

## 7. Not tested

- The L40S rig was terminated before patch 0142 existed: its rows are not re-measured with it. The bound only arms in a CPU challenger
  window on a graph; the L40S's base runs never opened one (windows=2 in every warm run), so nothing there can change.
- `ROUTE_DIR` on (a user's normal second and later runs, with a record): every Ollama row here is a first run (ROUTE_DIR=off). With a record
  the router starts from the last run's choice and re-checks 8x less often, so it explores less, but a re-check can still open a CPU window on a graph.
- The Ollama first-request text difference on the L4 and the T4 (section 2) was not traced to a tie.
- The L40S sgemm -2.3% (section 2, item 3).
- The defaults-on tree was confirmed only on the T4 qwen warm row and the unit tests; the other rows' default-on numbers are the `gb` arm's (the same
  code path: the default only turns the switch on).
- Other models' graphs (gpt-oss:20b, gemma4:e4b) and other cards (A10G, RTX PRO 6000) with the patch.
