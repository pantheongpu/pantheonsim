# Round 32 marketplace part M3: consumer cards (RTX 4090, RTX 5090), cross-card rows

Branch `r32-consumer`, build = origin/main 181180b5 plus scripts only (tree commit 6acc23a9, Release, `-DVGPU_LTO=OFF`, CUDA 13.0.2).
Scripts: `scripts/r32-consumer/` (setup.sh, build.sh, run.sh, ab.sh = `scripts/r30-fold/ab.sh` plus `SKIP` and `MINI_TIMEOUT`).
Data: `docs/consumer-r32-data/{rtx4090,rtx5090}/` (jsonl of every run, table.md, verify/, machine.txt, logs). No engine or turbo code was changed.

## Machines (Vast.ai, container `nvidia/cuda:13.0.2-devel-ubuntu24.04`)

| card | host | CPU (cgroup quota) | driver | $/h | rented (UTC) |
|---|---|---|---|---|---|
| RTX 4090 (sm_89, 24 GB, PCIe 4 x16) | Washington US, id 66357463 | AMD EPYC 7K62, 192 threads shared, 23-core quota | 620.73.04 | 0.454 | 05:14-07:37 |
| RTX 5090 (sm_120, 32 GB, PCIe 5 x16) | California US, id 66360673 | AMD EPYC 9555, 48 cores, 46-core quota | 610.57.04 | 0.661 | 05:39-07:24 |

A first 5090 (id 66357466, $0.525/h) was destroyed after about 10 minutes: it downloaded at about 2.5 MB/s, and from GitHub at about 90 KB/s.
Vast spend was about $2.5 in total, against a $10 cap. The account's credit went from $11.39 to $8.81, a figure that may include another
agent's instance. Both machines were wiped (tree, weights, venv) before they were destroyed. The ledger is in the shared folder's MARKET-LEDGER.md.

Every run is pinned to vCPUs 0-7. Both hosts are shared marketplace boxes, so card-less (CPU) times say as much about the host as about the
simulator. On the 4090 host even the native runs were 2-2.5x slower than on the 5090 host (granite native whole run 7.10 s vs 2.93 s), and
on its CPUs 0-7 other tenants were about 40% busy during the cpu rounds.

## Method

This is the cross-card row set of `scripts/r30-srv1/cross.sh` (fold-r29 section 7):
- Simulated profile: `nvidia/a10g`.
- Rounds: 2 warm + 3 kept.
- Variants:
  - native
  - dflt: the 0090 defaults.
  - dflt2: the A/A control.
  - old: `VGPU_HOST_GPU_DEFAULTS=0`, the DEFAULTS=0 control.
  - all: `ALL=1`.
  - cpu: card-less turbo, `VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent`.
- Rows: granite3.1-moe:1b and smollm2:135m on Ollama 0.21.0, qwen3.5:4b on Ollama 0.40.21, mini-B, mini-h2048, ResNet-50.

Each variant keeps its own route directory, so the 0067 router's trial runs show up in the "trials" column and in the run totals.
Verify errors come from `scripts/r30-fold/verify.sh`.

Changes from the srv1/fold set:
- Card-less qwen35-4b was not run. It had no finish within 1800 s on any card in round 29.
- `run.sh` first runs one ALL run per mini row (the probe, capped at 1500 s). If it takes more than 120 s, the ALL variant is left out of that
  row's 5 rounds, and the probe run is its only number. This is the sm_120 side-change ping-pong of turbo/docs/sm120-r31.md section 4.

## Results: medians of 3 kept rounds [min, max]

Full tables, with the verdict columns, are in `docs/consumer-r32-data/*/d/cross/table.md`.

| row | metric | 4090 native | 4090 dflt | 4090 dflt2 (A/A) | 4090 old | 4090 all | 4090 cpu | 5090 native | 5090 dflt | 5090 dflt2 | 5090 old | 5090 all | 5090 cpu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| granite | whole s | 7.10 | 11.15 [9.94, 11.71] | 10.09 | 15.44 [13.47, 58.71] | 9.78 | 521.96 | 2.93 | 3.25 [2.97, 3.40] | 3.50 | 5.12 [5.08, 39.26] | 2.96 | 69.40 |
| granite | decode tok/s | 658.7 | 504.1 | 505.9 | 141.2 | 508.2 | 5.8 | 869.3 | 686.7 | 692.2 | 284.5 | 704.8 | 18.9 |
| smollm2-135m | whole s | 6.30 | 17.56 [17.02, 26.32] | 17.88 | 22.67 | 17.64 | 65.64 | 2.47 | 6.08 [6.01, 6.58] | 6.10 | 8.78 | 6.31 | 27.88 |
| smollm2-135m | decode tok/s | 920.7 | 749.1 | 660.6 | 333.3 | 780.4 | 9.7 | 1196.0 | 1021.9 | 1013.6 | 625.2 | 1045.8 | 26.8 |
| qwen35-4b | whole s | 21.26 | 29.92 [29.32, 33.01] | 30.65 | 93.34 [87.67, 179.75] | 28.38 | not run | 8.61 | 9.97 [9.93, 10.11] | 9.73 | 17.62 [16.94, 41.38] | 9.66 | not run |
| qwen35-4b | decode tok/s | 137.3 | 116.7 | 115.6 | 98.0 | 125.2 | - | 268.3 | 224.2 | 224.4 | 192.4 | 236.7 | - |
| mini-B | whole s | 7.85 | 12.58 [12.03, 14.35] | 14.04 | 13.41 | 15.44 | 11.71 | 3.62 | 5.00 [4.98, 5.01] | 4.86 | 5.22 | **421.90 (1 probe run)** | 4.71 |
| mini-B | decode tok/s | 27.1 | 7.4 | 6.9 | 5.8 | 4.6 | 8.0 | 79.1 | 21.9 | 21.1 | 22.7 | **0.08** | 23.9 |
| mini-h2048 | whole s | 7.42 | 7.76 [7.56, 8.08] | 7.76 | 7.90 | 10.30 | 7.96 | 3.45 | 3.32 [3.28, 3.33] | 3.37 | 3.49 | **255.75 (1 probe run)** | 3.42 |
| mini-h2048 | decode tok/s | 52.9 | 16.7 | 16.0 | 16.0 | 8.2 | 17.7 | 147.8 | 46.1 | 47.4 | 47.7 | **0.07** | 51.6 |
| resnet50 | process s | 3.11 | 6.79 [6.78, 6.83] | 6.83 | 6.98 | 6.94 | 6.19 | 1.49 | 2.88 [2.79, 3.13] | 2.92 | 3.03 | 2.80 | 2.61 |
| resnet50 | median call ms | 10.2 | 690.2 | 683.0 | 694.6 | 666.1 | 633.5 | 4.0 | 270.2 | 276.2 | 288.0 | 261.8 | 254.3 |

A/A (dflt2 vs dflt), whole run: on the 4090, granite 9.5%, smollm2 1.8%, qwen 2.4%, mini-B 11.6%, mini-h2048 0.1%, resnet50 0.6%.
On the 5090: granite 7.5%, smollm2 0.2%, qwen 2.4%, mini-B 2.8%, mini-h2048 1.6%, resnet50 1.7%.

Verify error, worst abs over largest logit against native (every simulated variant has the same value):

| row | 4090 | 5090 | ids = native |
|---|---|---|---|
| mini-B | 1.67e-3 (all: 1.49e-3) | 1.64e-3 | yes, every variant |
| mini-h2048 | 8.84e-3 | 1.01e-2 | yes, every variant |
| resnet50 | 1.89e-4 | 1.13e-4 | - |

Ollama rows: every simulated variant's text is the same in all 3 kept rounds. It equals dflt's text on every row, except on granite, where old
(GGML_CUDA_DISABLE_FUSION=1) and cpu differ. No simulated text equals native's. This was also so on the A10G, L4 and RTX PRO in round 29.

### What the rows say

1. **The defaults hold on both consumer cards.** dflt is within the A/A noise of ALL on every row except the two below. It beats DEFAULTS=0 by 29-212% on
   the Ollama rows (whole run, both cards). The router's trial runs show in old's maximum and in the run totals: 4090 qwen 179.75 s, 5090 granite 39.26 s.
2. **ALL on the RTX 5090 with a cross-generation profile (a10g) is the same ping-pong as on the RTX PRO 6000** (sm120-r31 section 4):
   - mini-B 421.9 s and 0.08 tok/s, against 5.00 s for dflt;
   - mini-h2048 255.7 s against 3.32 s;
   - the summary lines: 6171 launches refused as "not admitted" (the `sbtopk` gatherTopK kernels: "pass-through left ... was not the card's"),
     `host_gpu_side: changes=12342 moved_mib=8,076,064` (about 8 TB) on mini-B, and 6630 changes and about 5 TB on mini-h2048.

   This is the case that round 32 part C (0119) is for. The RTX PRO 6000 took 1100 s and 645 s. The consumer card with PCIe 5 is about 2.5x
   less slow, but still about 85x the defaults.
3. **The router can walk into the same ping-pong under DEFAULTS=0.** The 5090's mini-B old round 1 was a route trial that ran every
   launch on the card it could: 520.7 s and 0.064 tok/s, with the same `changes=12342`. Its other 4 runs took 5.2-5.5 s. A user pays that trial
   once, so the run total for old on mini-B is 541.9 s against dflt's 25.9 s. This happens with the 0090 defaults off only, but it is the
   same cost path that part C's back-off should catch.
4. **ALL on the RTX 4090 (sm_89 card, sm_86 profile) does not ping-pong, but it loses on the mini rows.** mini-B is 15.44 s against 12.58 s, and
   mini-h2048 is 10.30 s against 7.76 s, with decode at half. It is neutral or slightly ahead on the Ollama rows (qwen -5.1%) and on resnet50.
5. **With the a10g profile, card-less turbo is as fast as or faster than the defaults on mini-B, mini-h2048 and resnet50 on both cards.**
   - 5090 mini-B: cpu 4.71 s against dflt 5.00 s. dflt ran 0 launches on the card in kept rounds 2-4 (62,438 "too small").
   - On the a10g profile the card adds almost nothing to these small torch rows on consumer boxes.
   - On the Ollama rows the card is 7-50x faster than card-less.

## The 5090 on its own generation: the FIRSTFWD problem (round 32 part A), recorded

Simulated `nvidia/rtx5090` on the RTX 5090 (the card's own sm_120), mini-B, one run each, cap 1200 s (`d/same/mini-B.jsonl`):

| variant | whole s | decode tok/s | card / sim launches | failed module loads | refused_image | side changes, moved |
|---|---|---|---|---|---|---|
| dflt | 5.09 | 21.7 | 0 / 62,438 (62,083 too small, 355 refused never) | 0 | 0 | 0 |
| all (ALL=1) | **941.35** | 0.036 | 36,475 / 25,963 | 21 | 25,942 | 26,694, 18.3 TB |
| allbc (ALL + BIGCARD) | **946.08** | 0.036 | 36,475 / 25,963 | 21 | 25,942 | 26,694, 18.3 TB |
| allbc0 (allbc + FIRSTFWD=0) | 6.36 | 12.2 | 62,438 / 0 | 0 | 0 | 0 |

- **On the consumer sm_120, the same failure gives another error code.** Each of the 21 failed loads is `host_gpu: cuModuleLoadData failed
  (200) (the image with the simulator's addresses) for the card's sm_120 cubin`. That is CUDA_ERROR_INVALID_IMAGE, not the 999 (UNKNOWN)
  that the RTX PRO 6000 Server gave on driver 620.70.10. The 5090's driver is 610.57.04.
- The path is the same: `host_gpu_firstfwd: on=1 modules=27 split=10 whole=17 cuts=21 ... card_cut=21`.
  - Every cut image handed to the card fails (21 of 21 here; 14 on the RTX PRO).
  - Their kernels stay in the simulator.
  - Every launch of them changes side.
- **Part A's fix should treat any failed load of a cut image as "retry whole", not only 999.** On this card, 200 is the code.
  - `ALL=1` alone shows `host_gpu_bigcard: on=1` and gives the same numbers as ALL+BIGCARD, so on this build ALL brings BIGCARD with it.
  - With FIRSTFWD=0, everything runs on the card (62,438 launches, 0 refused). That run is 6.36 s, but its decode (12.2 tok/s) is below dflt's
    simulator-only 21.7 tok/s: on mini-B, the per-launch cost of the card is higher than the simulator's for these small kernels.

## Not done / not tested

- Card-less qwen35-4b: not run (see above).
- ALL on the 5090's mini rows has one probe run each, not 5 rounds.
- The same-generation pass has one run per variant and no A/A pair.
- The 4090 has no same-generation (rtx4090 profile) pass. It was not asked for.
- mini-h8192 is not in this row set.
- No proofs, unit or stand-in suites were run: no code changed.
