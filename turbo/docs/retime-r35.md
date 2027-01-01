# Round 35 part G: the standard table re-timed on merged round 34 code (and part I, RTX 5090 on Vast)

Branch `r35-retime` off origin/r34-pr. No patch. Scripts: `scripts/r35-retime/` (run.sh the phases, q4.sh Qwen4, cpu.sh the CPU-only column,
websum.py one card's page rows, webjoin.py all cards, fetch.sh, box.sh part I's Vast box). Data: `docs/retime-r35-data/<card>/` (tables,
records, verify verdicts; no logs), the page's rows in **`docs/retime-r35-data/web.tsv`**, every median in `<card>/full.tsv`.

## 1. Machines and method

| card | instance | host CPU (every run pinned to all vCPUs) | simulated profile | driver |
|---|---|---|---|---|
| RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GB) | g7e.4xlarge eu-west-2 | Xeon Platinum 8559C, 16 vCPUs (0-15) | nvidia/rtx-pro-6000-server | 620.70.10 |
| A10G (sm_86, 24 GB) | g5.2xlarge us-east-1 | EPYC 7R32, 8 vCPUs | nvidia/a10g | 620.70.10 |
| L4 (sm_89, 24 GB) | g6.2xlarge us-east-1 | EPYC 7R13, 8 vCPUs | nvidia/l4 | 620.70.10 |
| L40S (sm_89, 48 GB) | g6e.2xlarge us-east-1 | EPYC 7R13, 8 vCPUs | nvidia/l40s | 620.70.10 |

Build: origin/r34-pr **f46778bad** (the merged round 34 code, 0090 defaults), Release, CUDA 13.0, built on each rig by
`scripts/r34-cards/setup.sh` (step 0 there: all 10 stand-in suites PASS on every rig). The T4 rows: from part D, not merged in.

Variants: `native` (the program on the card, no simulator), `dflt` (the 0090 defaults, nothing set), `dflt2` (the same again: the A/A pair),
`d0` (`VGPU_HOST_GPU_DEFAULTS=0`, the control), `cpu` (turbo with no card, `VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent`: every kernel in the
simulator, cuBLAS host-computed). Rows and methods as round 34 part V (`turbo/docs/cards-r34.md` section 1, `scripts/r34-cards/run.sh` unchanged):
- mini-B, mini-h2048 (mini-Ergo, torch) and granite3.1-moe:1b (Ollama 0.21): 2 warm + 5 kept rounds, own route directory per variant, order
  rotated and reversed per round.
- llama3.1:8b, qwen3.5:4b (Ollama 0.40.21, `ROUTE_DIR=off`): 7 rounds, 5 kept. Page metrics: decode and prefill = the warm step (10 warm
  prefills, then one 256-token greedy decode); whole = the first request's whole run from a fresh server.
- qwen3.5:35b-a3b where it fits (RTX PRO 6000, L40S): the same, warm decode 64 tokens (as the page's earlier row).
- vadd 64M floats x10, cublasSgemm 4096 x5 (`-arch=native` per rig): 2 warm + 5 kept, wall s.
- Qwen4-35B-A3B-FP8 (RTX PRO 6000 only; `q4.sh` over `scripts/r34-qwen4speed/q4n.sh`): load, a **3-token** warm generate, then 89-token prefill
  and **16** timed new tokens (part N used 1 warm token and 4 new; with 1 warm token the timed decode includes Triton's decode-shape compiles:
  native "decode" was 1 tok/s). native/dflt/dflt2 7 rounds, route directories kept across rounds; kept = rounds 3-7 (trained; native rounds 2-7).
  d0: 3 runs (15-55 min each).
- CPU-only: Ollama one first request (66a, 8 new tokens) per model; mini rows 1 warm + 3 kept; programs one run.
- Tie-aware verify (`scripts/r34-keepfix/tieverify.py`): mini-B and mini-h2048 via `scripts/r34-cards/tv.sh` (native once, dflt and d0, 2 warm +
  5 kept each); Qwen4 every simulated run against native's first run at `--tol 24` (Qwen4's own spread, turbo/docs/qwen4speed-r34.md 4.2).

One overlap: 16:28-16:37 UTC a `nice -n 19` tar of the built tree ran on the RTX rig (part I's copy) during its Ollama llama3.1:8b rounds; those
rows' ranges are as tight as the others (e.g. warm prefill [3599, 3632]).

## 2. The table (medians of 5 kept runs; `web.tsv`)

"% of real": tok/s turbo / real; seconds real / turbo. "vs d0": positive = the defaults are better.

| card | row | metric | real | turbo (dflt) [range] | % of real | DEFAULTS=0 | dflt vs d0 | A/A dflt2 | CPU-only |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | Qwen4-35B-A3B-FP8 | decode tok/s | 11.50 | 6.33 [6.24, 6.35] | 55.1 | 0.119 (3 runs) | +5244% | 6.26 | - |
| RTX PRO 6000 | Qwen4-35B-A3B-FP8 | prefill tok/s | 695.5 | 356.5 [351.4, 357.0] | 51.3 | 0.593 | | 353.6 | - |
| RTX PRO 6000 | Qwen4-35B-A3B-FP8 | whole s | 75.6 | 110.6 [109.7, 125.3] | 68.4 | 944.2 | +754% | 110.7 | - |
| RTX PRO 6000 | qwen3.5:35b-a3b | decode / prefill tok/s | 202.7 / 3543 | 133.2 / 970.1 | 65.7 / 27.4 | 97.8 / 149.3 | +36% / +550% | 133.6 / 981.8 | 0.239 / 1.377 |
| RTX PRO 6000 | qwen3.5:35b-a3b | whole s | 8.83 | 17.57 | 50.3 | 29.5 | +68% | 17.51 | |
| RTX PRO 6000 | llama3.1:8b | decode / prefill tok/s | 231.3 / 9862 | 173.3 / 3608 | 74.9 / 36.6 | 147.3 / 3211 | +18% / +12% | 172.9 / 3539 | 0.126 / 1.506 |
| RTX PRO 6000 | llama3.1:8b | whole s | 5.33 | 6.78 | 78.6 | 9.41 | +39% | 6.74 | |
| RTX PRO 6000 | qwen3.5:4b | decode / prefill tok/s | 213.4 / 5519 | **140.7** / 2662 | 65.9 / 48.2 | **149.8** / 1072 | **-6.1%** / +148% | 140.5 / 2677 | 0.195 / 2.422 |
| RTX PRO 6000 | qwen3.5:4b | whole s | 5.74 | 6.79 | 84.6 | 10.37 | +53% | 6.62 | |
| RTX PRO 6000 | granite3.1-moe:1b | decode / prefill tok/s | 703.0 / 26679 | 548.2 / 11106 | 78.0 / 41.6 | 235.7 / 4319 | +133% / +157% | 546.1 / 11023 | (dropped, 4) |
| RTX PRO 6000 | granite3.1-moe:1b | whole s | 3.39 | 3.63 | 93.6 | 6.95 | +92% | 3.63 | |
| RTX PRO 6000 | mini-B | decode tok/s / whole s | 49.2 / 4.84 | 14.8 [11.9, 17.0] / 5.91 | 30.0 / 81.9 | 14.5 / 6.40 | +2% / +8% | 11.9 / 6.41 | 12.6 / 6.20 |
| RTX PRO 6000 | mini-h2048 | decode tok/s / whole s | 79.4 / 4.65 | **32.4** / 3.77 | 40.8 / 123.3 | **37.9** / 4.42 | **-14.4%** / +17% | 31.9 / 3.77 | 35.0 / 3.70 |
| RTX PRO 6000 | sgemm 4096 x5 | wall s | 0.645 | 0.664 [0.654, 1.382] | 97.1 | 0.648 | -2.3% | 0.660 | 1.77 |
| RTX PRO 6000 | vadd 64M x10 | wall s | 0.768 | 0.816 | 94.1 | 0.854 | +4.7% | 0.824 | 1.92 |
| A10G | llama3.1:8b | decode / prefill tok/s | 92.4 / 3895 | 70.4 / 1889 | 76.2 / 48.5 | 15.8 / 1747 | +344% / +8% | 70.4 / 1885 | 0.041 / 0.466 |
| A10G | llama3.1:8b | whole s | 8.54 | 11.01 | 77.5 | 16.57 | +50% | 11.10 | |
| A10G | qwen3.5:4b | decode / prefill tok/s | 98.3 / 2471 | 85.8 / 1721 | 87.2 / 69.6 | 77.2 / 886 | +11% / +94% | 85.7 / 1727 | 0.062 / 0.785 |
| A10G | qwen3.5:4b | whole s | 8.31 | 10.87 | 76.4 | 16.02 | +47% | 10.97 | |
| A10G | granite3.1-moe:1b | decode / prefill tok/s | 415.8 / 14559 | 351.2 / 7162 | 84.5 / 49.2 | 159.0 / 3392 | +121% / +111% | 351.2 / 7172 | (dropped) |
| A10G | granite3.1-moe:1b | whole s | 4.87 | 6.09 | 79.9 | 10.60 | +74% | 6.08 | |
| A10G | mini-B | decode tok/s / whole s | 26.7 / 5.98 | 16.0 / 6.80 | 60.0 / 88.0 | 8.36 / 9.38 | +91% / +38% | 15.9 / 6.83 | 8.55 / 9.91 |
| A10G | mini-h2048 | decode tok/s / whole s | 49.8 / 5.47 | 26.5 / 5.69 | 53.2 / 96.1 | 20.6 / 6.43 | +29% / +13% | 26.6 / 5.75 | 20.3 / 5.88 |
| A10G | sgemm / vadd | wall s | 0.635 / 1.002 | 0.648 / 1.005 | 98.0 / 99.6 | 0.643 / 1.061 | -0.8% / +5.6% | 0.648 / 1.013 | 3.99 / 4.57 |
| L4 | llama3.1:8b | decode / prefill tok/s | 50.8 / 3012 | 44.7 / 1893 | 88.0 / 62.8 | 16.0 / 1785 | +180% / +6% | 44.4 / 1895 | 0.051 / 0.540 |
| L4 | llama3.1:8b | whole s | 9.36 | 10.99 | 85.2 | 15.91 | +45% | 10.77 | |
| L4 | qwen3.5:4b | decode / prefill tok/s | 73.7 / 2541 | 68.1 / 1757 | 92.4 / 69.1 | 63.7 / 940 | +7% / +87% | 67.5 / 1753 | 0.076 / 0.902 |
| L4 | qwen3.5:4b | whole s | 8.30 | 10.05 | 82.6 | 17.10 | +70% | 9.85 | |
| L4 | granite3.1-moe:1b | decode / prefill tok/s | 348.8 / 16399 | 315.7 / 8431 | 90.5 / 51.4 | 161.1 / 3909 | +96% / +116% | 315.8 / 8459 | (dropped) |
| L4 | granite3.1-moe:1b | whole s | 4.19 | 5.08 | 82.4 | 7.55 | +49% | 5.07 | |
| L4 | mini-B | decode tok/s / whole s | 30.3 / 4.85 | 16.9 / 5.69 | 55.7 / 85.1 | 9.87 / 7.65 | +71% / +34% | 17.2 / 5.70 | 10.6 / 7.87 |
| L4 | mini-h2048 | decode tok/s / whole s | 58.3 / 4.38 | 28.1 / 4.56 | 48.1 / 96.1 | 22.6 / 5.25 | +24% / +15% | 28.2 / 4.61 | 23.9 / 4.60 |
| L4 | sgemm / vadd | wall s | 0.631 / 0.976 | 0.597 / 0.942 | 105.8 / 103.5 | 0.596 / 0.996 | -0.2% / +5.7% | 0.604 / 0.934 | 3.03 / 3.67 |
| L40S | qwen3.5:35b-a3b | decode / prefill tok/s | 153.7 / 2325 | 107.3 / 596.8 | 69.8 / 25.7 | 69.9 / 119.9 | +54% / +398% | 107.3 / 592.1 | 0.094 / 0.522 |
| L40S | qwen3.5:35b-a3b | whole s | 11.0 | 20.05 | 54.9 | 36.0 | +80% | 20.01 | |
| L40S | llama3.1:8b | decode / prefill tok/s | 130.6 / 7589 | 120.1 / 2724 | 92.0 / 35.9 | 17.7 / 2397 | +580% / +14% | 119.8 / 2733 | 0.051 / 0.530 |
| L40S | llama3.1:8b | whole s | 7.17 | 8.69 | 82.6 | 12.82 | +48% | 8.90 | |
| L40S | qwen3.5:4b | decode / prefill tok/s | 154.1 / 3701 | 131.1 / 2070 | 85.0 / 55.9 | 115.6 / 993 | +13% / +108% | 131.2 / 2079 | 0.077 / 0.883 |
| L40S | qwen3.5:4b | whole s | 7.21 | 8.69 | 83.0 | 13.02 | +50% | 8.72 | |
| L40S | granite3.1-moe:1b | decode / prefill tok/s | 540.7 / 24153 | 452.2 / 9784 | 83.6 / 40.5 | 184.6 / 4180 | +145% / +134% | 451.8 / 9967 | (dropped) |
| L40S | granite3.1-moe:1b | whole s | 3.81 | 4.68 | 81.5 | 8.49 | +81% | 4.66 | |
| L40S | mini-B | decode tok/s / whole s | 30.3 / 4.83 | 17.2 / 5.64 | 56.6 / 85.6 | 11.0 / 7.15 | +57% / +27% | 17.0 / 5.64 | 10.9 / 7.74 |
| L40S | mini-h2048 | decode tok/s / whole s | 61.3 / 4.35 | 28.4 / 4.52 | 46.3 / 96.3 | 23.2 / 5.16 | +22% / +14% | 28.5 / 4.58 | 24.1 / 4.59 |
| L40S | sgemm / vadd | wall s | 0.608 / 0.980 | 0.582 / 0.919 | 104.3 / 106.6 | 0.577 / 0.974 | -1.0% / +6.0% | 0.574 / 0.921 | 3.06 / 3.73 |

Ranges for every cell: `web.tsv` (turbo_min, turbo_max) and `<card>/full.tsv` (every variant); per-row tables with ranges and texts:
`<card>/std/{mini,oll,progs}/table.md`, `<card>/big/oll/table.md`, `rtx/qwen4/{fast,slow}/table.md`.

**A/A.** dflt2 against dflt is within 2% on every row except RTX mini-B (decode 14.75 vs 11.92, whole 5.91 vs 6.41: mini-B on the RTX rig is
bimodal, ranges [11.9, 17.0] tok/s; its round 34 A/A was 8.8% too) and four Ollama first-request whole-run rows (RTX qwen3.5:4b 2.5%, L40S llama 2.4%, L4 llama and qwen 2.0%).

**Rows where the defaults lose to DEFAULTS=0 by more than 1%:**
1. **RTX qwen3.5:4b warm decode: 140.7 tok/s against 149.8 (-6.1%; 7.11 vs 6.68 ms/token)**, A/A 0.1%. Every dflt and dflt2 warm run sits at
   one of two levels (6.88-6.94 or 7.10-7.17 ms/token), every d0 run at 6.60-6.73. Its prefill is +148% and its whole warm run 14.8 s against 23.8
   (`rtx/std/oll/table.md`), so the defaults are much better per run; the decode-only loss is not on the A10G (+11%), L4 (+7%) or L40S (+13%).
   Not investigated (part G is a measurement; candidate for a follow-up: which default costs 0.4 ms per decode token on sm_120).
2. RTX mini-h2048 decode: 32.4 against 37.9 (-14%), the same router choice as round 34's L4/L40S rows (turbo/docs/cards-r34.md item 2): the whole run
   is 17% faster under the defaults (3.77 vs 4.42 s), it picks the CPU policy (CPU-only decode is 35.0). Not a loss of the product objective.
3. sgemm 4096 wall: RTX 0.664 against 0.648 (-2.3%, A/A 0.5%), L40S -1.0% (A/A 1.5%): the defaults' first runs pay the route directory's card
   trial (max 1.38 s / 1.28 s), the kept medians are 6-16 ms over; as round 34's L40S item 3.

Round 34's other losses are gone on merged code: L4 llama3.1:8b warm decode is now 44.7 tok/s (round 34 base 16.3; GRAPHBOUND), L4/L40S
mini-h2048 decode now beats DEFAULTS=0 (+24% / +22%; round 34 -6.5% / -1.8%).

**Correctness.** Programs: vadd hashes = native in every run on every card; sgemm = native (the card's cuBLAS) under dflt/d0, the host cuBLAS hash
in CPU-only. Ollama warm texts = native in 7/7 runs for every model and variant on every card; first-request texts = native in 7/7 except: qwen3.5:35b-a3b
on the RTX and L40S and llama3.1:8b on the L4 (0/7 for every turbo variant, d0 included: turbo is not bit-exact, one text per variant, as
round 34 saw on the L4/T4), and A10G qwen3.5:4b d0 (2/7). No row where only the defaults differ. Tie-aware
verify: mini-B ok=10, mini-h2048 ok=10 on all four cards (dflt and d0, 5 each). Qwen4: ok=10 (every trained dflt/dflt2 run 0.0 ulps from native at
every step, i.e. all on the card), tie=7 (the cold rounds 1-2 and the 3 d0 runs: diverge at step 2, native's top-2 gap 0.5 ulp), BAD 0
(`rtx/qwen4/tie.txt`).

## 3. Against the page's current numbers (earlier build)

Same method rows (L4, from round 34 part V on r34-pr d4c8350a6): L4 llama decode 44.66 (page 44.6), qwen3.5:4b 68.1 / 1757 (page 67.9 / 1732):
equal within the A/A. RTX rows on the page came from other scripts (20 prompts, `allcard` for Qwen4); differences worth noting:
- **Qwen4 under the plain defaults is now faster than the page's `allcard` row**: decode 6.33 tok/s (page 5.42 with ALL on), prefill 356.5 (page
  314.4 with an optional setting), whole 110.6 s (page 109.3). The page's "allcard" and "qwen4" footnotes no longer apply to this row.
- RTX qwen3.5:4b turbo decode 140.7 here against 170.5 on the page, qwen3.5:35b-a3b prefill 970 against 1246: different methods (the page's rows
  averaged 20 prompts and used another decode request), not compared on one rig here. The new rows replace them.

## 4. CPU-only column

One first request per Ollama model (66a, 8 new tokens), median of 3 for the mini rows, one run for the programs. llama3.1:8b 0.04-0.13 tok/s
decode, qwen3.5:4b 0.06-0.20, qwen3.5:35b-a3b 0.09-0.24 (the RTX host's 16 Sapphire Rapids vCPUs are 2.5-3x the 8-vCPU EPYC hosts). The mini rows
run near DEFAULTS=0 (the card barely helps a model this small: CPU-only mini-h2048 on the RTX host beats the card policy's decode).
**granite3.1-moe:1b's CPU-only cells are not published**: its one request decoded 8 tokens in 0.68-0.82 s (10-12 tok/s) on the A10G, L4 and
L40S hosts but at 1.17 tok/s on the faster RTX host, while its prefill was 4.3-8.8 tok/s everywhere; a decode faster than the prefill per token
does not fit (likely an early stop with a padded count in Ollama 0.21's reply). Not traced. Qwen4 CPU-only: not run (hours a run).

## 5. Part I: RTX 5090 on Vast (container caveat; not for the page)

Vast id 66806357, desktop GeForce RTX 5090 (sm_120, 32 GB), driver 580.178.04, EPYC 7K62 (96 vCPUs shared, runs pinned to 0-7), Docker image
nvidia/cuda:13.0.0-devel-ubuntu24.04, host kernel 5.15. The built tree was copied from the RTX PRO 6000 rig (rig -> laptop -> box, no keys on the
box), `scripts/r35-retime/box.sh` set up the rest. (A first box, 66805981, turned out to be an RTX 5090 *Laptop* GPU and was swapped unused.)

**Caveat: this container has no write watch** (`host_gpu: no write watch (userfaultfd is not allowed here)`: Docker's seccomp profile and
kernel 5.15, which lacks the asynchronous write-protect features anyway). Without it turbo refuses every card library call (`host_gpu_libs:
loaded=0 dir=- cublas=0/0/5`: cuBLAS runs host-computed) and the card keeps nothing between simulator launches. Rounds 32/33's 5090 data shows
the same `loaded=0 dir=-` pattern. These rows measure the container, not sm_120.

| row (5 kept) | native | dflt [range] | dflt2 | DEFAULTS=0 | output |
|---|---:|---:|---:|---:|---|
| mini-B whole s | 7.92 | 12.74 [12.50, 15.00] | 12.76 | 13.13 | ids = native (worst 1.87e-3 of largest logit) |
| mini-B decode tok/s | 26.6 | 6.8 [4.9, 6.9] | 6.7 | 6.3 | |
| vadd 64M x10 wall s | 1.07 | 1.13 | 1.14 | 1.19 | hash = native |
| sgemm 4096 x5 wall s | 0.70 | 2.95 | 2.96 | 3.02 | host cuBLAS hash (not native's) |

The defaults are not worse than DEFAULTS=0 on any 5090 row. The Ollama rows (granite, llama3.1:8b) were not run: the box's DNS gives a non-public
198.18.x proxy address for Ollama's blob host, which ollama refuses ("redirect target not allowed"), downloads ran at 1-3 MB/s with dropped
connections, and with no write watch they would only measure the container (main's call). Box cleaned (tree, venv, models, caches) before main
destroyed it. Spend about $1.

## 6. Proofs

No patch. On the merged head (r35-retime e75a6a641 = this part + origin/r35-pr af97d4464), tree `fin2` on the RTX rig:
apply.sh rc 0, no "does not apply"; check.sh "turbo layer reproduces public resolved (615 files checked)"; `scripts/ci/turbo-lint.sh` (in the git
worktree: it needs git) "all 114 patches apply", "12 stand-in suites checked", "turbo-lint: ok". Step 0 on each rig (f46778bad): all 10
stand-in suites PASS. The 140-file proof and unit tests were not re-run (no code change).

## 7. Not tested

- T4: from part D, not merged in (main adds part D's final T4 rows to web.tsv when D finishes).
- RTX qwen3.5:4b warm decode -6% (section 2 item 1): not bisected.
- granite CPU-only (section 4); Qwen4 CPU-only.
- `ROUTE_DIR` on for Ollama (every Ollama row is a first run, as round 34).
- qwen3.5:35b-a3b on the A10G and L4 (does not fit in 24 GB with the default context).
- RTX 5090 outside a container (a VM or bare metal with userfaultfd), and its Ollama rows.
