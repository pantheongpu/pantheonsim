# Real Ergo, all 64 layers, with turbo, on one RTX PRO 6000 (round 29 part I, "ergo64")

Branch `r29-ergo64` off `origin/r29-fold` 22091a26. No engine or turbo change: scripts in `scripts/r29-ergo64/`, data in `ergo64-r29-data/`.

## What was run

- Rig: g7e.4xlarge, us-west-2. NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GB, driver 620.70.10), 16 vCPU, 124 GiB RAM.
- Shards went to the instance-store NVMe (`/opt/dlami/nvme`).
- Tree: r29-fold 22091a26, built on the rig (`scripts/r29-ergo2/setup.sh tools`, `build.sh fold`). License and programs came from `scripts/r29-ergo64/setup.sh`.
- Model: Amazon-FMR/Ergo, revision 6c3135eb (64 layers, hidden 8192, MXFP4 experts).
- The model was covered in 8 consecutive groups, one at a time, through `scripts/r29-ergo64/run.sh` (groups in `groups.sh`). Each group was:
  1. download only its shards;
  2. 3 rounds of the 3 variants, the order rotated and reversed every other round, one process at a time on vCPUs 0-15;
  3. delete its shards.
- Groups:
  - `ends`: the embedding, the dense layer 0 and the output head (262144 x 8192), through `scripts/r18/ergo_ends.cu` on shards 1-2.
  - `g1`-`g7`: the MoE layers 1-63 in groups of 9, through `scripts/r16/ergo_real.cu` (layer N = shard N+2).
  - 16 global layers ((N+1) % 4 == 0): 2 each in g1, g2, g4, g5 and g6, and 3 each in g3 and g7.
  - Nothing needed fixing in the scripts: layer 0 (dense) is ergo_ends' layer, and ergo_real handles the local/global pattern from the layer index.
- Both programs are built for sm_120a. The same binary runs natively and in the simulator (`--gpu nvidia/rtx-pro-6000-server`). Each run does ctx 512 and ctx 32768 with the program's check on (check=1).
- Variants:
  - `native`: `*_native` (CUDA 13.0 cuBLAS + cuDNN 9) on the card, no simulator.
  - `card`: turbo all-card. The fold's defaults + `VGPU_HOST_GPU_ALL=1` (on the fold this implies ERGO2 and THIN) + `BIGCARD=1 MEMTRACK=1 MEMTRACK_USER=1 ERGOCARD=1`.
    - ERGOCARD is **not** implied by ALL on r29-fold (`kR29DefaultWith` lists only ERGO2 and THIN), so it is set.
    - This is part D's "allec + ERGO2" row.
    - Every card run logged `host_gpu_ergo2: on=1 asked=36 card=36 ... failed=0` (ends: asked=4 card=4).
  - `cpu`: card-less turbo, `VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent`. No cpu run logged a `host_gpu_ergo2: on=1` line.
  - Every turbo run has `VGPU_HOST_GPU_ROUTE_DIR=off`.
- s/group:
  - ergo_real's `group_s`: the wall time of one decode token through the group's layers, after one uncounted pass, with the device synchronised after each stage;
  - for `ends`: ergo_ends' `total_s` (embedding + layer 0 + head + argmax, the sum of its synchronised stages).
- What each group's input is: every weight is real, but each group starts from a pseudo-random hidden state (ends: the real embedding row of token 2). Each layer's KV cache before the decoded position is pseudo-random. So the output is not a model output. The runs measure the cost of every layer and check its arithmetic.

## Per group (median, with min-max, over 3 runs)

| group | layers | variant | s/group ctx 512 | s/group ctx 32768 | load s | whole run s | PASS | verify (worst stage err/bound; routing; chain) |
|---|---|---|---:|---:|---:|---:|---|---|
| ends | emb+0+head | native | 0.0041 (0.0041-0.0041) | 0.0041 (0.0041-0.0041) | 1.8 (1.8-6.2) | 3 (3-10) | 3/3 | 512: err/bound 0.5, argmax dev/host/ref 229311/229311/229311; 32768: err/bound 0.5, argmax dev/host/ref 229311/229311/229311 |
| ends | emb+0+head | card | 0.0045 (0.0045-0.0045) | 0.0044 (0.0044-0.0044) | 3.1 (3.1-3.1) | 5 (5-5) | 3/3 | 512: err/bound 0.5, argmax dev/host/ref 229311/229311/229311; 32768: err/bound 0.5, argmax dev/host/ref 229311/229311/229311 |
| ends | emb+0+head | cpu | 0.0500 (0.0499-0.0500) | 0.0509 (0.0508-0.0511) | 3.1 (3.1-3.1) | 5 (5-5) | 3/3 | 512: err/bound 0.5, argmax dev/host/ref 229311/229311/229311; 32768: err/bound 0.5, argmax dev/host/ref 229311/229311/229311 |
| g1 | 1,2,3,4,5,6,7,8,9 | native | 0.0092 (0.0092-0.0092) | 0.0105 (0.0104-0.0105) | 53.4 (11.7-104.2) | 71 (38-115) | 3/3 | 512: err/bound 0.666, routing 9/9, chain 9/9, chain rms 1.66e-02; 32768: err/bound 0.5, routing 9/9, chain 6/9, chain rms 2.05e-03 |
| g1 | 1,2,3,4,5,6,7,8,9 | card | 0.0107 (0.0107-0.0107) | 0.0120 (0.0119-0.0122) | 109.0 (66.3-117.7) | 125 (86-134) | 3/3 | 512: err/bound 0.5, routing 9/9, chain 9/9, chain rms 1.85e-02; 32768: err/bound 0.5, routing 9/9, chain 6/9,7/9, chain rms 7.05e-03 |
| g1 | 1,2,3,4,5,6,7,8,9 | cpu | 0.0976 (0.0958-0.0998) | 0.1059 (0.1052-0.1070) | 64.2 (59.8-126.5) | 75 (69-138) | 3/3 | 512: err/bound 0.5, routing 9/9, chain 9/9, chain rms 2.73e-02; 32768: err/bound 0.5, routing 9/9, chain 6/9, chain rms 2.55e-03 |
| g2 | 10,11,12,13,14,15,16,17,18 | native | 0.0092 (0.0092-0.0092) | 0.0105 (0.0104-0.0105) | 65.0 (8.9-81.7) | 76 (14-93) | 3/3 | 512: err/bound 0.5, routing 9/9, chain 0/9, chain rms 0.00e+00; 32768: err/bound 0.5, routing 9/9, chain 9/9, chain rms 7.88e-03 |
| g2 | 10,11,12,13,14,15,16,17,18 | card | 0.0107 (0.0107-0.0107) | 0.0119 (0.0119-0.0119) | 91.5 (65.0-104.4) | 107 (78-123) | 3/3 | 512: err/bound 0.5, routing 9/9, chain 0/9, chain rms 0.00e+00; 32768: err/bound 0.5, routing 9/9, chain 9/9, chain rms 1.08e-02 |
| g2 | 10,11,12,13,14,15,16,17,18 | cpu | 0.0955 (0.0954-0.0957) | 0.1065 (0.1056-0.1069) | 74.5 (69.0-93.0) | 85 (81-105) | 3/3 | 512: err/bound 0.5, routing 9/9, chain 0/9, chain rms 0.00e+00; 32768: err/bound 0.5, routing 9/9, chain 9/9, chain rms 9.16e-03 |
| g3 | 19,20,21,22,23,24,25,26,27 | native | 0.0092 (0.0092-0.0093) | 0.0111 (0.0110-0.0111) | 56.1 (8.8-79.5) | 68 (16-91) | 3/3 | 512: err/bound 0.5, routing 9/9, chain 8/9, chain rms 8.54e-03; 32768: err/bound 0.5, routing 9/9, chain 9/9, chain rms 9.26e-03 |
| g3 | 19,20,21,22,23,24,25,26,27 | card | 0.0107 (0.0106-0.0109) | 0.0126 (0.0126-0.0127) | 91.3 (49.1-110.2) | 109 (65-128) | 3/3 | 512: err/bound 0.5, routing 9/9, chain 8/9, chain rms 7.35e-03; 32768: err/bound 0.5, routing 9/9, chain 9/9, chain rms 8.26e-03 |
| g3 | 19,20,21,22,23,24,25,26,27 | cpu | 0.0966 (0.0958-0.0966) | 0.1116 (0.1107-0.1123) | 64.4 (58.4-75.3) | 74 (71-86) | 3/3 | 512: err/bound 0.5, routing 9/9, chain 8/9, chain rms 6.05e-03; 32768: err/bound 0.5, routing 9/9, chain 5/9, chain rms 7.86e-03 |
| g4 | 28,29,30,31,32,33,34,35,36 | native | 0.0092 (0.0092-0.0092) | 0.0105 (0.0105-0.0105) | 50.5 (8.8-68.6) | 62 (16-80) | 3/3 | 512: err/bound 0.5, routing 9/9, chain 4/9, chain rms 3.64e-03; 32768: err/bound 0.5, routing 9/9, chain 9/9, chain rms 9.43e-03 |
| g4 | 28,29,30,31,32,33,34,35,36 | card | 0.0107 (0.0107-0.0107) | 0.0119 (0.0119-0.0120) | 89.9 (57.7-101.4) | 107 (73-116) | 3/3 | 512: err/bound 0.5, routing 9/9, chain 9/9, chain rms 9.75e-03; 32768: err/bound 0.5, routing 9/9, chain 9/9, chain rms 8.54e-03 |
| g4 | 28,29,30,31,32,33,34,35,36 | cpu | 0.0955 (0.0955-0.0966) | 0.1059 (0.1059-0.1067) | 68.6 (62.2-113.4) | 78 (74-124) | 3/3 | 512: err/bound 0.5, routing 9/9, chain 4/9, chain rms 4.43e-03; 32768: err/bound 0.5, routing 9/9, chain 9/9, chain rms 7.90e-03 |
| g5 | 37,38,39,40,41,42,43,44,45 | native | 0.0092 (0.0092-0.0092) | 0.0104 (0.0104-0.0105) | 52.7 (8.8-100.2) | 64 (16-112) | 3/3 | 512: err/bound 0.5, routing 9/9, chain 9/9, chain rms 3.65e-03; 32768: err/bound 0.5, routing 9/9, chain 9/9, chain rms 3.50e-03 |
| g5 | 37,38,39,40,41,42,43,44,45 | card | 0.0107 (0.0106-0.0107) | 0.0119 (0.0119-0.0119) | 85.4 (56.4-110.7) | 103 (72-128) | 3/3 | 512: err/bound 0.5, routing 9/9, chain 6/9, chain rms 3.88e-03; 32768: err/bound 0.5, routing 9/9, chain 8/9, chain rms 3.69e-03 |
| g5 | 37,38,39,40,41,42,43,44,45 | cpu | 0.0951 (0.0949-0.0951) | 0.1062 (0.1050-0.1068) | 85.6 (69.4-108.9) | 96 (80-120) | 3/3 | 512: err/bound 0.5, routing 9/9, chain 9/9, chain rms 3.68e-03; 32768: err/bound 0.5, routing 9/9, chain 8/9, chain rms 4.54e-03 |
| g6 | 46,47,48,49,50,51,52,53,54 | native | 0.0092 (0.0092-0.0092) | 0.0105 (0.0105-0.0105) | 51.3 (8.9-72.8) | 63 (16-84) | 3/3 | 512: err/bound 0.5, routing 9/9, chain 4/9, chain rms 1.09e-03; 32768: err/bound 0.5, routing 9/9, chain 4/9, chain rms 6.52e-03 |
| g6 | 46,47,48,49,50,51,52,53,54 | card | 0.0107 (0.0107-0.0107) | 0.0119 (0.0118-0.0119) | 71.8 (54.0-90.7) | 89 (70-105) | 3/3 | 512: err/bound 0.5, routing 9/9, chain 4/9, chain rms 4.00e-03; 32768: err/bound 0.5, routing 9/9, chain 4/9, chain rms 5.01e-03 |
| g6 | 46,47,48,49,50,51,52,53,54 | cpu | 0.0958 (0.0946-0.0993) | 0.1055 (0.1052-0.1065) | 74.0 (49.1-96.1) | 84 (62-106) | 3/3 | 512: err/bound 0.5, routing 9/9, chain 4/9, chain rms 4.00e-03; 32768: err/bound 0.5, routing 9/9, chain 4/9, chain rms 5.81e-03 |
| g7 | 55,56,57,58,59,60,61,62,63 | native | 0.0092 (0.0092-0.0092) | 0.0111 (0.0111-0.0111) | 67.0 (9.0-113.2) | 79 (17-125) | 3/3 | 512: err/bound 0.5, routing 9/9, chain 9/9, chain rms 3.29e-03; 32768: err/bound 0.5, routing 9/9, chain 9/9, chain rms 2.66e-03 |
| g7 | 55,56,57,58,59,60,61,62,63 | card | 0.0107 (0.0106-0.0107) | 0.0126 (0.0126-0.0127) | 106.0 (62.7-109.7) | 122 (78-129) | 3/3 | 512: err/bound 0.5, routing 9/9, chain 9/9, chain rms 2.61e-03; 32768: err/bound 0.5, routing 9/9, chain 9/9, chain rms 3.29e-03 |
| g7 | 55,56,57,58,59,60,61,62,63 | cpu | 0.0956 (0.0953-0.0960) | 0.1114 (0.1108-0.1117) | 83.4 (62.9-135.5) | 93 (75-147) | 3/3 | 512: err/bound 0.5, routing 9/9, chain 9/9, chain rms 2.92e-03; 32768: err/bound 0.5, routing 9/9, chain 9/9, chain rms 3.32e-03 |

All 72 runs (8 groups x 3 variants x 3 rounds) had rc=0 and PASS.

## Whole model: sum of the 8 measured groups

**This is a sum of separately measured groups, not one end-to-end run.** The 8 groups cover the embedding, all 64 layers and the head once each. The range adds the groups' minimums and maximums.

| variant | groups summed | s/token ctx 512 | s/token ctx 32768 | x native 512 | x native 32768 |
|---|---:|---:|---:|---:|---:|
| native | 8, 8 | 0.0685 (0.0685-0.0686) | 0.0787 (0.0784-0.0788) | 1.00 | 1.00 |
| card | 8, 8 | 0.0794 (0.0791-0.0796) | 0.0892 (0.0890-0.0897) | 1.16 | 1.13 |
| cpu | 8, 8 | 0.7217 (0.7172-0.7291) | 0.8039 (0.7992-0.8090) | 10.54 | 10.21 |

- Turbo all-card is 1.16x native at ctx 512 and 1.13x at ctx 32768: +0.0109 and +0.0105 s/token.
- Per 9-layer group, the card variant is 0.0107 s at 512 in every group (native 0.0092), and 0.0119-0.0126 s at 32768 (native 0.0104-0.0111; the 3-global groups g3 and g7 are the higher ones in both).
- The round 29 part D 9-layer figure (0.0106 / 0.0119 on layers 4-12) holds across the whole model.
- Card-less turbo is 10.5x native at 512 and 10.2x at 32768. Every card-less run finished: about 0.096 s per 9-layer group and 0.05 s for the ends. None needed a "slower than" entry.
- At these sums, the decode rates are:

  | variant | ctx 512 tok/s | ctx 32768 tok/s |
  |---|---:|---:|
  | native | 14.6 | 12.7 |
  | card | 12.6 | 11.2 |
  | cpu | 1.39 | 1.24 |

  These are derived from the summed groups (1 / s/token), not measured end to end.

## Load time per group

Load is ergo_real's or ergo_ends' `load_s` (weights from the mapped shards to the device). The full medians and ranges are in the per-group table.

| variant | ends | g1-g7 median load_s per group | sum of medians (8 groups) |
|---|---:|---|---:|
| native | 1.8 | 50.5-67.0 (single runs 8.8-113.2) | 398 s |
| card | 3.1 | 71.8-109.0 (single runs 49.1-117.7) | 648 s |
| cpu | 3.1 | 64.2-85.6 (single runs 49.1-135.5) | 518 s |

- Native load depends on the page cache. The first native run after a download sometimes read from cache (8.8-11.7 s); later ones, after the 81 GiB turbo runs, read from disk.
- Card turbo loads through the simulator and then pushes to the card, so it is the slowest to load.
- Download: 81.4 GiB per MoE group in 58-61 s (1.37-1.43 GiB/s: `hf download`, hf_transfer + HF_XET_HIGH_PERFORMANCE, 16 files at once) onto the NVMe. The ends were 13.3 GiB in 13 s.

| group | GiB | s | MiB/s |
|---|---:|---:|---:|
| group | GiB | s | MiB/s |
|---|---:|---:|---:|
| ends | 13.3 | 13 | 1018 |
| g1 | 81.4 | 58 | 1434 |
| g2 | 81.4 | 61 | 1374 |
| g3 | 81.4 | 59 | 1414 |
| g4 | 81.4 | 60 | 1399 |
| g5 | 81.4 | 59 | 1405 |
| g6 | 81.4 | 59 | 1415 |
| g7 | 81.4 | 59 | 1403 |

The wall time of the whole campaign was 11:43-13:22 UTC (1 h 39 min) for 8 groups.

## Verify

The check is the program's own: every stage against a double-precision host computation from the device's inputs, within float32 accumulation bounds; routing; an independent chained pass. It was run in every run.

- **Stages**:
  - The worst stage err/bound is 0.5 in every run and context, except native g1 at 512, which is 0.666 (all under 1).
  - Routing equals the reference in 9/9 layers of every MoE group, run and variant.
- **Chain**: `chain_routing_same` varies with the group: 0/9 for g2 at 512, 4/9 for g4 and g6. This happens in native as well and has the same cause each time:
  - the independent pass meets a near tie in the 8th/9th expert;
  - for example g2 layer 10 at 512: margin 8.0e-6 in the reference, 1.7e-4 on the device;
  - the program's rule then judges the chain only up to that layer, and every run passed it.
- **Ends**:
  - embedding bit-exact;
  - worst stage err/bound 0.5;
  - argmax 229311 on the device, on the host from the device's logits, and in the reference, at both contexts, in all 9 runs.

## Not run / limits

- No single end-to-end 64-layer run. Ergo is 626 GB and the card is 96 GB; the totals are a sum of groups, each with its own pseudo-random input state and KV cache.
- Decode of one token only: no prefill, no batch.
- ctx 512 and 32768 only.
- 3 rounds per variant, as asked; part D used 5.
- No DEFAULTS=0 control row, and no A/A row: this part measures the existing fold, it does not change it.
- No profile (nsys/perf) runs.
- The card variant sets ERGOCARD explicitly. A plain `VGPU_HOST_GPU_ALL=1` without ERGOCARD was not timed.
- The ergo_ends timing is the sum of its synchronised stages, while ergo_real's group_s is the wall time of the pass. Both synchronise after every stage, so both include per-stage sync cost.
- sha256 against the round 16 record was checked for shards 6-9 only. Every other shard relies on `hf download`'s own hash check.
