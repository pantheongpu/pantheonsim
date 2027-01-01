# Round 30 part D: atomics (patch 0103 not built)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r30-atomics`, off `origin/r29-fold` 0be1d805. There is no patch and no new switch. The decides measurement shows the brief's premise no longer
holds, so following ROUND30-AGENT.md this part stops with this write-up (main agreed, 2026-12-13). The scripts are in `scripts/r30-atomics/`, the
data in `docs/atomics-r30-data/`.

The brief (ROUND30.md, row D): "let kernels kept in the simulator only for atomic/reduction ORDER run on the card (turbo is not bit-exact; verify
mode checks)". It was motivated by "mini-B warm prefill 1.22 vs 0.053 s native, one atomics-heavy kernel kept in the sim" (turbo/docs/start-r29.md
section 6: index_add_ in `sassatom::global_lockfree`).

Rig: AWS g5.2xlarge, NVIDIA A10G (sm_86), 8 vCPUs, us-east-1, driver 620.70.10, CUDA 13.0, torch 2.14.1+cu130. Simulated card `nvidia/a10g`.
Every number here was measured on this rig in this round.

## 1. Step 0

base = r29-fold 0be1d805, built with `scripts/r28-passthru/build.sh` and laid out with `scripts/r29-timing/setup.sh`.
- `turbo/tools/check.sh`: "turbo layer reproduces public resolved (615 files checked)".
- Unit tests, the turbo workflow's lists: turbo 109/109, host_gpu 11/11.
- The 10 stand-in suites (multi, stub, graph, alt, vmm, warm_exit, r28_libs2, r28_settle, r28_torchk, fusion) all PASS: "CHECKS base: PASS"
  (`atomics-r30-data/step0/`).

## 2. Census: which kernels stay in the simulator, and why

Method: `scripts/r30-atomics/census.sh`.
- Each row runs twice with its own route directory (the router's training runs).
- A third run uses `VGPU_HOST_GPU_LOG=1`: each kernel's classes and admission, the `host_gpu_kept` lines (launches, simulator seconds, reason) and
  `host_gpu_refusals`.
- Ollama runners are killed without a summary, so their rows come from the per-launch lines ("stays in the simulator: <reason>").
- Rows run under the 0090 defaults. mini-B was also run with `VGPU_HOST_GPU_DEFAULTS=0`.

| row | kernels seen | kernels with an atomic class (atomic-int / -float / -swap) | admitted | refused_atomics | launches kept for atomic or reduction order |
|---|---:|---:|---:|---:|---:|
| mini-B (h1024, prompt 128, 32 new) | 44 | 7 (2 of them atomic-float + atomic-swap: `vectorized_scatter_add_kernel<Half>` = index_add_, and the Half ReduceAdd scatter) | 7 | 0 | 0 |
| ResNet-50 (decide.py, eval) | 5 | 1 (atomic-int) | 1 | 0 | 0 |
| granite3.1-moe:1b (Ollama 0.21) | 41 | 0 | - | 0 | 0 |
| qwen3.5:4b (Ollama 0.40.21) | 71 | 5 (atomic-int) | 5 | 0 | 0 |
| mini-B, DEFAULTS=0 | 44 | 7 | 7 | 0 | 0 |

**No kernel stays in the simulator for atomic or reduction order on any row.** Since Round sp66, turbo has admitted float atomics with a value, CAS
and EXCH unless `VGPU_HOST_GPU_ATOMICS=0` (`turbo_refusal` in host_gpu.hpp; `VGPU_HOST_GPU_WIDER=0` restores the old opt-in). Integer atomics and
float reductions were already admitted. The only refusal of that kind left is the user's own `VGPU_HOST_GPU_TURBO_OFF=atomics|red`.

What does keep kernels in the simulator (`host_gpu_kept` reasons):
- **mini-B, defaults**, logged run (the router had chosen card): 44 kernels, all "route: the CPU side is cheaper". These are launches of the
  router's exploration windows (`cpu_units=508`, `explored_units=341`). index_add_: 4 launches, 0.010 s.
- **mini-B, DEFAULTS=0** (router on policy default): 46 "route: the CPU side is cheaper", 41 "policy: under MIN_THREADS / MIN_WORK", 13 "policy:
  the bytes to move cost more", 6 "rent".
  - index_add_ is the largest kept kernel: 316 launches, 0.87 s (162 launches 0.466 s by route, 154 launches 0.408 s by the size policy).
  - The elementwise kernels follow at 0.05-0.25 s each.
- **ResNet-50**: nothing kept (`kept_launches=0`; cuDNN calls and TORCHK's card-first admission).
- **granite**: no launch kept in the logged run.
- **qwen3.5:4b**: 38 launches kept. 27 by "history: the program is known to be shorter in the simulator than the driver's start" (before the
  card is up), the rest by policy (tiny grids) and rent-or-buy while the 2.7 GiB of weights were not yet pushed.

So start-r29's "index_add_ kept in the simulator" is right about the kernel but not about the rule: the speed rules keep it (route choice and the
size policy), as they keep everything else in the same run.

## 3. Timing: mini-B warm prefill

The same harness as start-r29 (`scripts/r29-start/decide.sh`: phase.py, mini_start.py with `R29_WARM=1`, alternating rounds, rotated and
reversed). Each variant has its own fresh route directory, on vCPUs 0-7. Median [min, max] of 3 kept rounds after 2 warm rounds.

**Session 1** (`atomics-r30-data/decide/table.md`):

| row | native | dflt | dflt2 (A/A) | old (DEFAULTS=0) |
|---|---|---|---|---|
| whole run, s | 6.036 [5.976, 6.051] | 9.202 [9.148, 9.293] | 9.210 [8.834, 9.232] | 10.987 [10.934, 13.006] |
| first forward, s | 0.598 | 0.945 [0.942, 1.177] | 0.947 [0.936, 1.183] | 1.603 [1.596, 2.792] |
| warm prefill, s | 0.054 [0.053, 0.054] | 1.206 [1.199, 1.207] | 1.204 [1.192, 1.205] | 1.262 [1.261, 1.302] |
| decode, s | 1.183 [1.168, 1.202] | 2.615 [2.605, 2.660] | 2.644 [2.566, 2.672] | 3.677 [3.639, 4.614] |
| steady decode iteration, s | 0.037 | 0.069 | 0.069 | 0.096 |

**Session 2** (`atomics-r30-data/decide/table2.md`), fresh route directories again:

| row | dflt | card (`VGPU_HOST_GPU_ROUTE=card`) | route3 (`VGPU_HOST_GPU_ROUTE3=1`) |
|---|---|---|---|
| whole run, s | 7.516 [7.412, 7.662] | 7.514 [7.481, 7.556] | 8.367 [7.550, 9.701] |
| first forward, s | 0.951 [0.932, 1.181] | 0.941 [0.932, 0.942] | 1.892 [0.970, 2.042] |
| warm prefill, s | **0.111** [0.105, 0.112] | **0.110** [0.109, 0.111] | 0.114 [0.108, 0.114] |
| decode, s | 2.245 [2.191, 2.249] | 2.239 [2.191, 2.241] | 2.282 [2.239, 3.281] |
| distinct shas (3 rounds) | 3 | 1 | 3 |

Native's row, from session 1, is 0.054 s warm prefill and 1.183 s decode.

**What decides the 1.2 s is the router's cold run.** Read from each run's `host_gpu_route` line (in the jsonl files):
- **Session 1:** no dflt or dflt2 cold run explored the card (`score_card=0.000`; dflt: 9 windows, 754 units, all on the CPU side).
  - Every later run stayed on `policy=default` with no window, although the table's gate reads `card`.
  - Under policy default, the size policy kept about 62,000 of 64,838 launches ("too small"). index_add_ was among them.
  - Result: warm prefill 1.2 s in every kept round.
- **Session 2:** dflt's cold run did explore the card. It scored default 2.x against card 1.0 and switched (`switches=1`). From run 2 on, all
  64,838 launches ran on the card: warm prefill 0.111 s, the same as the fixed card policy.
  - route3's cold run did not explore the card, and its second run (`gate=default`) ran all 64,838 launches in the simulator. It reached the card
    only from its third run.
  - Its last kept round also ran 32,768 of the 64,838 launches in the simulator under `policy=card`; that was not followed up.
- The census runs (section 2) were a third case: the cold run explored the card and chose it.

The same tree, workload and harness give 0.11 s or 1.2 s of warm prefill depending on whether the cold run happened to open a card window. With
the card chosen, the warm prefill gap to native is 0.11 against 0.054 s, and index_add_ is on the card.

## 4. Why no patch

- There is no atomics rule to relax: zero kernels on the four rows are kept for atomic or reduction order, under the defaults or DEFAULTS=0.
- Two kinds of switch were considered and dropped, both measured above:
  - A switch that lets atomic kernels past the size policy would move index_add_ alone to the card. Under policy default the rest of the
    working set is in the simulator, so each of its 316 launches would push its operands and pull its result (the policy already reports "the
    bytes to move cost more" for 13 neighbouring kernels).
  - What pays is the whole program on the card, which the router's card policy already does: 0.110 s warm prefill against 1.206 s, and
    7.51 s against 9.20 s for the whole run (sessions differ: same harness, different sessions, so compare within each table).
- The fix is in the router (part G): the cold run must price the card when the program is card-eligible, and a learned `gate=card` must lead the
  next run to try the card instead of staying on default with no window. Main has passed this to part G.
- Verify mode is unchanged. Atomic kernels on the card are already compared by `VGPU_HOST_GPU_VERIFY` like any admitted kernel
  (`host_gpu_outside` / `host_gpu_verify`). No verify run was made, since there is no new timed variant.

## 5. Findings handed on

- **For part G (router), the exploration windows.** Under the learned card policy, the third run still opened 6 windows and ran 508 units on the
  CPU side (`explored_units=341`, `host_gpu_route_gatebound: cut=1`). That warm prefill was 0.319 s against 0.111 s in the run before it (census
  logs, `atomics-r30-data/census/sum-census-mini-B.txt`).
- **For part G, the cold run decides.** The non-reproducible cold-run exploration in section 3: `score_card=0.000` and policy default for good,
  versus card from run 2, on the same tree. This is the 1.1 s warm-prefill and 1.7 s whole-run difference on mini-B.
- **For part A (launch), the remaining decode gap.** With everything on the card, decode is still 2.24 s against native's 1.18 s (steady
  iteration 0.069 against 0.037 s). That is per-launch cost, as ROUND30.md row A says.

## 6. Not tested

- Cards other than the A10G.
- Programs where an atomic kernel's order is what makes turbo differ visibly. With no new switch there is no new error to measure.
- `VGPU_HOST_GPU_ATOMICS=0` and `VGPU_HOST_GPU_WIDER=0` (the old opt-in) were not timed.
- The census's Ollama rows count per-launch lines of one logged run (the summary is lost when the runner is killed).
