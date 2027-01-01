# Round 35 part D: the T4 qwen3.5:4b warm prefill (-14% against DEFAULTS=0), and patch 0148 VGPU_HOST_GPU_GRAPHPRED

Branch `r35-t4prefill` off origin/r34-pr f46778bad (origin/r35-pr merged at the end). Rig: Tesla T4, g4dn.2xlarge us-east-1 (Xeon Platinum 8259CL,
8 vCPU, every run pinned to 0-7), simulated profile `nvidia/t4`, CUDA 13.0, Release, `-DVGPU_LTO=OFF`, set up by `scripts/r34-cards/setup.sh`.
Scripts: `scripts/r35-t4prefill/` (bisect.sh, warm_table.py, gprun.sh, proofs.sh), plus a new field in `scripts/r29-thin/thin_oll.py`
(`prefill_each_s`: each warm prefill's own time) and the `gp` variant in `scripts/r34-cards/{oll_table,progs_table}.py`.
Data: `docs/t4prefill-r35-data/` (bisect/, diag/, t4gp/ = the A/B, gpdconf/ = the defaults-on confirmation). No logs.

## 1. Where the 14% goes

turbo/docs/cards-r34.md section 4.2 left the T4 qwen3.5:4b warm prefill at ~493 tok/s under the defaults against ~572 under DEFAULTS=0. The ten warm
prefills, each timed on its own (tree `fin` = r34-pr f46778bad, one run each, `docs/t4prefill-r35-data/bisect/warm/r0/`):

| variant | the 10 warm prefills, s |
|---|---|
| defaults | 0.285 0.313 0.193 0.194 0.192 0.194 0.194 0.193 **1.948** 0.195 |
| DEFAULTS=0 | 0.352 0.393 0.322 0.323 0.324 0.324 0.323 0.324 0.324 0.323 |

Under the defaults each prefill is 40% faster (0.193 s against 0.323 s). One prefill takes 1.95 s: it carries the router's CPU challenger window
(route2/route3), which opens on that prefill's graph replay and runs it node by node in the simulator until patch 0142 (GRAPHBOUND) cuts it.

## 2. The "decides" measurement: leave-one-out over the 0090 list

`scripts/r35-t4prefill/bisect.sh`: qwen3.5:4b warm (scripts/r30-ollbig/decide.sh through r34-cards/run.sh, ROUTE_DIR=off), 2 rounds. Variants:
the defaults, DEFAULTS=0, and the defaults with each of the 32 kR28DefaultOn switches set to "0" one at a time. Warm prefill tok/s, medians of
2 (`bisect/bisect.tsv`, which also has the route and graphbound counters):

| variant | prefill tok/s | vs DEFAULTS=0 | CPU window | cut after s |
|---|---:|---:|---|---:|
| DEFAULTS=0 | 585.3 (1 run) | 0 | 5 units, 0.82 s spent | - |
| defaults | 500.1 [499.8, 500.4] | -14.5% | 1 graph, 6 nodes | 1.72 |
| 27 switches set to 0 (LAUNCHQ, LOAD, COLD, FUSION, PARSE_ONCE, PARSE1, LIBS2, SETTLE2, TORCHK, CALLABS, LEAN, ROUTE_GATEBOUND, PREFILL4, START, LAUNCH, LIBQ, LOADALL, LIBSPAN, ROUTE3_ASFIXED, MULTIPOLICY, PARSEAHEAD, SAFEWARM, LAUNCHCOST, PULLPIPE, PUSHFILL, CARDHELP, PTXLLVM) | 496.1-502.3 | -14 to -15% | the same | 1.71-1.73 |
| FIRSTFWD=0 | 488.2 [476.5, 499.9] | -16.6% | the same | 1.72-1.89 |
| WMAPSCAN=0 | 784.7 [782.9, 786.5] | +34.1% | 1 graph, 4 nodes | 0.27 |
| PASSTHRU=0 | 695.7 [695.5, 695.9] | +18.9% | none opened | - |
| GRAPHSHAPE=0 | 496.8 / 780.3 | -15% / +33% | 1 graph, 6 / 4 nodes | 1.72 / 0.29 |
| ROUTE3=0 | 24.6 | -95.8% | 1 graph, 278 nodes (route2 off: no 0142) | - |
| GRAPHBOUND=0 | 24.6 | -95.8% | 1 graph, 278 nodes | - |

No single switch is the cost. The cost is the CPU window on a graph. The switches that help (WMAPSCAN=0, PASSTHRU=0, sometimes GRAPHSHAPE=0)
only move the timing, so the window either ends before its expensive node or never opens. Turning them off is not a fix: each one costs
elsewhere, and each prefill here is still slower without them (PASSTHRU=0: 0.277 s against 0.193 s).

## 3. Why the cut comes late: one node, and its price

`VGPU_HOST_GPU_ROUTE_LOG=1` with a per-node line (patch 0148's `host_gpu_graphpred_node`, `diag/diag-before.txt`): the window's replay, node
by node, with the time spent when each node starts:

| node | grid x block | starts at s | static CPU price s (route2's prediction) |
|---|---|---:|---:|
| rms_norm_f32 | 191 x 1024 | 0.001 | 0.227-0.294 |
| fill_kernel | 96 x 256 | 0.060 | 0.0005 |
| k_get_rows_float | 96 x 256 | 0.061 | 0.0027 |
| quantize_mmq_q8_1 | 955 x 128 | 0.063 | 0.0007 |
| **mul_mat_q (q4_K, stream-k)** | **40 x 256** | **0.084** | **0.0031** |
| mul_mat_q_stream_k_fixup | 160 x 128 | 1.718: 0142 cuts here | |

The bound is 0.25 s: the graph's incumbent price is unknown, so the floor applies. 0142 asks it at each node launch with the time already spent.
The stream-k mul_mat_q launches one block per SM (40), and each block loops over its share of the whole matrix. It ran 1.63 s in the simulator,
and 0142 could only cut after it. Its static price (instructions x threads) was 3 ms: a static count says nothing about a kernel with a loop.
That is why 0142's ratio arm in r34 (3, 1.5, 1) never moved the cut.

## 4. Patch 0148: VGPU_HOST_GPU_GRAPHPRED

`turbo/patches/0148-graphpred.patch`, `turbo/files/include/vgpu/host_gpu_r35_graphpred.hpp`, `turbo/files/tests/unit/test_turbo_graphpred_r35.cpp`.
Inside a CPU challenger window's graph replay that 0142 watches (armed: route2/route3 on, incumbent not the CPU), before each node:

- the node's price: the simulator's measured time for the kernel at that grid in this run (`sim_times`), else the static price of a kernel with
  **no loop** (its count bounds its work; the kernel's verdict `loop`, from the SASS flow or the PTX scan's backward branch), else **unknown**;
- the replay is cut before the node when the price is unknown (a loop kernel never measured), or when time spent + price passes 0142's bound;
- the cut is 0142's own: the rest of the nodes follow the incumbent's rules (same bits as any split of a graph between the sides), and the CPU
  policy is ruled out for the run.

`host_gpu_graphpred: on cuts unbounded` in the summary. The node lines print under ROUTE_LOG. Read through r28_env. Off with DEFAULTS=0 (and with 0142 off).

With it (`diag/diag-after.txt`): the same window is cut before its first node (rms_norm priced 0.29 s > 0.25 s), the window's prefill takes
0.218 s instead of 1.95 s, and the warm prefill runs at 896 tok/s.

## 5. The T4 table again: A/B (tree `gp` = ecacf1bf6, the switch off unless set)

`scripts/r35-t4prefill/gprun.sh` = scripts/r34-cards/run.sh (mini, progs, oll) with one more variant `gp` = `VGPU_HOST_GPU_GRAPHPRED=1`, then the
tie-aware verify (scripts/r34-cards/tv.sh). Medians [min, max] of 5 kept runs after 2 warm ones, variant order rotated and reversed each round;
dflt2 = the A/A pair. `t4gp/{mini,progs,oll}/table.md`, `t4gp/card.tsv`.

| row | native | dflt | dflt2 (A/A) | DEFAULTS=0 | gp | gp vs dflt | gp vs DEFAULTS=0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **qwen3.5:4b warm prefill tok/s** | 1245.1 | 503.7 [501.7, 505.0] | 502.6 | 570.8 [568.9, 574.6] | **866.9 [853.6, 869.9]** | **+72.1%** | **+51.9%** |
| qwen3.5:4b warm decode ms/token | 18.4 | 20.2 | 20.3 | 38.5 | 20.2 | 0.0% | better |
| qwen3.5:4b warm run s | 18.9 | 27.2 [26.6, 27.6] | 27.4 | 43.6 | 25.5 [25.2, 25.8] | -6.2% | -41.5% |
| qwen3.5:4b first, 66a prefill tok/s | 177.7 | 43.8 | 43.3 | 10.5 | 44.2 | +1.1% | better |
| qwen3.5:4b first, whole s | 10.5 | 14.1 | 14.0 | 21.7 | 14.1 | +0.4% | better |
| llama3.1:8b warm prefill tok/s | 1204.2 | 900.9 | 902.4 | 850.9 | 899.6 | -0.1% | +5.7% |
| llama3.1:8b warm decode ms/token | 23.5 | 24.3 | 24.3 | 25.4 | 24.3 | +0.2% | better |
| llama3.1:8b warm run s | 19.3 | 25.7 | 25.7 | 34.8 | 25.9 | +0.6% | better |
| llama3.1:8b first, whole s | 11.4 | 15.0 | 15.0 | 22.8 | 14.9 | -0.7% | better |
| granite whole s | 5.68 | 7.94 [7.93, 7.98] | 7.94 | 23.32 [15.72, 58.85] | 7.97 [7.94, 8.02] | +0.4% | better |
| granite decode tok/s | 259.0 | 175.8 | 175.9 | 50.5 | 174.3 | -0.9% | better |
| mini-B whole s | 6.43 | 7.86 [7.84, 8.39] | 14.91 [14.81, 17.52] (*) | 13.15 | 7.88 [7.85, 8.35] | +0.2% | better |
| mini-h2048 whole s | 5.78 | 6.41 | 6.42 | 7.47 | 6.42 | +0.1% | better |
| vadd 64M x10 wall s | 1.21 | 1.398 | 1.400 | 1.507 | 1.400 | +0.2% | better |
| sgemm 4096 x5 wall s | 0.72 | 0.835 | 0.835 | 0.831 | 0.827 | -1.0% (A/A 0.0%) | better (0.5%) |

gp's own counters on the qwen warm row: the window is cut in 5/5 kept runs after 0.08-0.09 s (route spent 0.14 s) where dflt pays 1.70-1.72 s.
The llama3.1:8b warm row opens no CPU window on the T4 (explored 0 in every dflt and gp run), and the mini rows, granite and the programs have no
graph units. There is nothing for the switch to act on there, and they are equal within their A/A.

(*) mini-B dflt2 = the A/A pair, the same build and settings as dflt: in this campaign its own route directory settled on the CPU policy (14.9 s, the
route2 record shows `cpu n=1 ... card ended=1`). That is the router's behaviour on its own record, not 0148 (gp and dflt both kept the card policy,
7.9 s), and the same thing part A of this round works on. Not chased here.

Every row: texts and ids as before. Ollama warm texts = native's in 7/7 runs for every variant. Programs' hashes = native's in every run (vadd
8b4e2b85ef2a8383, sgemm 9fd937ba0e820a57). Tie-aware verify (2 warm + 10 kept per variant, own route directories, `t4gp/tv/`): mini-B ok=28 tie=2
(dflt run 1 and gp run 1 diverge at step 12, native's top-2 gap 1 ulp: the tie of cards-r34 section 2), mini-h2048 ok=30.

**With gp, no T4 row is worse than DEFAULTS=0.** (sgemm 4096: dflt 0.835 s against DEFAULTS=0 0.831 s, 0.5%, gp 0.827 s. dflt, dflt2 and gp
each have one 2.1 s route-trial run among their five kept runs (their max); DEFAULTS=0 does not.)

## 6. Defaults on: tree gpd, and proofs

GRAPHPRED joined kR28DefaultOn (`host_gpu_r28_defaults.hpp`, `test_turbo_defaults_r28.cpp` lists it). Tree `gpd` = 7b048de9c (that change +
origin/r35-pr 44cefcc5c merged), against tree `fin` (r34-pr f46778bad), by `scripts/r35-t4prefill/proofs.sh gpd fin`:

| proof | result |
|---|---|
| apply.sh | rc 0 (no "does not apply") |
| check.sh | turbo layer reproduces public resolved (615 files checked) |
| unit tests (scripts/ci/turbo-unit-tests.py, found by name, as CI) | 160 selected, 100% passed (test_turbo_graphpred_r35 4/4 cases, test_turbo_defaults_r28 with GRAPHPRED listed) |
| stand-in suites (scripts/ci/standin-suites.sh), switches unset | 17 ok, 0 failed |
| 140-file proof, unset (gpd: GRAPHPRED on) | files=140 different=0, rc_nonzero 0/0 |
| 140-file proof, VGPU_HOST_GPU_DEFAULTS=0 | files=140 different=0, rc_nonzero 0/0 |
| 140-file proof, VGPU_HOST_GPU_GRAPHPRED=0 | files=140 different=0, rc_nonzero 0/0 |

Also on tree gp before its A/B: test_turbo_graphpred_r35 4/4, test_turbo_graphbound_r34 3/3, test_turbo_route_r27 21/21, test_turbo_route2_r28 24/24.
On the laptop (text only): turbo/tools/check.sh (615 files checked), scripts/ci/turbo-lint.sh ok.

Defaults-on confirmation on gpd (qwen3.5:4b warm, nothing set against DEFAULTS=0, 5 kept of 7; `gpdconf/qwen-warm.tsv`):

| variant | warm prefill tok/s | vs DEFAULTS=0 | decode ms/token | window cut after s | texts = dflt |
|---|---:|---:|---:|---:|---|
| defaults (nothing set) | 864.8 [857.0, 866.2] | +52.8% | 20.39 [20.23, 20.45] | 0.08-0.09 (5/5) | 5/5 |
| DEFAULTS=0 | 566.1 [562.7, 571.3] | 0 | 39.42 [38.79, 51.71] | - | 5/5 |

The same numbers as the gp arm (866.9 tok/s): the default reads as GRAPHPRED=1.

## 7. Recommendation

**VGPU_HOST_GPU_GRAPHPRED on by default** (in kR28DefaultOn on this branch). It acts only where 0142 is armed (a route2/route3 CPU challenger window
on a graph replay). It turns the T4 qwen3.5:4b warm prefill from -12 to -15% against DEFAULTS=0 into +52% (867 against 571 tok/s; against the old
defaults +72%), with the run 6% shorter. Every other T4 row is within its A/A, and outputs are unchanged.

## 8. Not tested

- Other cards. The L4 llama3.1:8b warm window that 0142 cut after 0.42-0.51 s (cards-r34 4.1) should now be cut before its first loop node; not measured.
  The RTX PRO 6000 / A10G / L40S rows open no CPU window on a graph in the r34 data, so nothing there is expected to change. Part G's re-time and the
  L4/L40S rigs would see it.
- `ROUTE_DIR` on (a user's later runs, with a record): every Ollama row here is a first run, as in r34.
- A program whose CUDA graphs are small enough that the CPU policy would win them: with 0148 a loop kernel in such a graph, never simulated, ends
  the CPU trial on the first replay, and CPU is ruled out for the run. No row in the standard table has one (the mini rows, granite and the programs
  have no graph units). The stand-in graph suite and the 140-file proof check bits, not this choice.
- The price of a loop kernel the simulator has already run at that grid is its measured time: in these runs no node of the window had one.
- mini-B's A/A pair settling on the CPU policy (section 5 *).
