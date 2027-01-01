# Round 31 part F: WLOAD thread count on a real load (RTX PRO 6000)

Branch `r31-wload` off `origin/r30-extras` 1f1c4f4e; no engine or overlay change (no patch 0117). Rig f: g7e.4xlarge eu-west-2
(i-0xxxxxxxxxxxxxxxx), one RTX PRO 6000 Blackwell Server Edition, 16 vCPU, 124 GiB RAM, weights on the instance-store NVMe. Tree `w31` =
this branch built with `scripts/r29-ergo2/build.sh`. Scripts: `scripts/r31-wload/` (`run.sh` drives everything; `ab.sh` = r30-load's with a
CPUS entry, `q31.py` = q28.py with `/usr/bin/time` max RSS, `qload.sh` cold/warm Qwen4 loop, `table.py`). Data: `docs/wload-r31-data/`
(`tables.md` holds every column). Reduced plan (main, credits): 3 kept runs per variant, no warm-up runs discarded on the cold rows (each
run is its own cold load), threads 1/8/16/default, WLOAD=0, an A/A pair; no 4/32, no taskset rows, no DEFAULTS=0 row, no Qwen4 warm.

`card` = `VGPU_HOST_GPU_ROUTE_DIR=off ALL=1 BIGCARD=1 MEMTRACK=1 MEMTRACK_USER=1` (+ `ERGOCARD=1` for Ergo) on the 0090 defaults, so
WLOAD is on through kR29DefaultWith and THREADS is the default min(16, CPUs) = 16 here (the summary line says `threads=16`).
`tN` = card with `VGPU_HOST_GPU_WLOAD_THREADS=N`; `wl0` = card with `VGPU_HOST_GPU_WLOAD=0` (round 29's load path).

## Decides: the read alone (`rdbench`, Ergo g1's 83.67 GiB, no GPU, one run each)

| threads | cold s (GiB/s) | warm s (GiB/s) |
|---:|---:|---:|
| 1 | 50.64 (1.65) | 9.21 (9.08) |
| 8 | 27.79 (3.01) | 1.34 (62.4) |
| 16 | 27.78 (3.01) | 1.13 (74.4) |

The NVMe saturates at 8 threads cold; warm, 16 is 16% faster than 8 on the read alone. Nothing beyond 16 can be used by the direct path as
built (64 MiB pinned block / 4 MiB slice = at most 16 pieces per block, `threads_for`), so a cap of 16 is the most it can take.

## Ergo g1 (ctx 512, the program's check on), medians (min-max) of 3

| variant | cold load s | cold whole s | warm load s | warm whole s | peak RSS GiB (cold) | check / PASS / hash |
|---|---:|---:|---:|---:|---:|---|
| native | 50.2 (50.2-50.3) | 59.3 (58.6-73.5) | 9.6 (9.6-9.6) | 12.1 (12.1-12.2) | 82.2 | 0.666, 6/6, 73ff04e1592c9105 |
| card (default = 16) | 27.1 (27.0-27.3) | 33.1 (33.0-42.0) | 2.0 (2.0-2.0) | 4.3 (4.2-4.3) | 82.3 | 0.500, 6/6, 0f120ad18b0b3bc8 |
| card_again (A/A) | 27.3 (27.0-27.3) | 33.1 (33.0-33.2) | 2.0 (2.0-2.0) | 4.3 (4.3-4.3) | 82.3 | same |
| t1 | 50.6 (50.6-50.7) | 56.3 (56.2-60.2) | 9.2 (9.0-9.4) | 11.2 (10.9-11.3) | 82.3 | same |
| t8 | 28.3 (28.2-28.3) | 34.1 (33.9-34.3) | 2.0 (1.9-2.0) | 4.2 (4.2-4.2) | 82.3 | same |
| t16 | 27.1 (27.0-27.3) | 33.0 (33.0-33.2) | 2.0 (2.0-2.0) | 4.3 (4.3-4.3) | 82.3 | same |
| wl0 (WLOAD=0) | 60.0 (60.0-74.7) | 71.4 (71.3-86.1) | 64.4 (64.1-82.1) | 75.0 (74.6-92.8) | 120.7 | same |

A/A: 27.1 vs 27.3 s load (0.7%), whole 33.1 vs 33.1. Every card run: `direct=90 direct_mib=83340.0 left_state=0 failed=0`, the direct
path's read_s 26.6 s at 16 threads, 50.2 s at 1. The default equals t16 exactly and beats t8 by 1.2 s cold (4%); warm, 8 and 16 tie at 2.0 s
(the load is then bounded by the card copy and the program, not the read). One thread loses everything the switch gains on the read.

## Qwen4-35B-A3B-FP8 cold (q31.py, 89-token prompt, 1 warm token, 2 new; page cache dropped before each run), medians (min-max) of 3

| variant | load s | whole s | peak RSS GiB | prefill tok/s | decode tok/s | text, ids sha |
|---|---:|---:|---:|---:|---:|---|
| native | 98.2 (98.2-99.7) | 140.3 (140.1-151.3) | 56.2 | 688.2 | 0.328 | 'Elise', 044454e23e30c17a |
| card (default = 16) | 127.3 (127.0-128.0) | 395.0 (392.1-424.1) | 59.7 | 1.4 | 0.013 | same |
| card_again (A/A) | 127.0 (126.6-127.2) | 393.7 (392.1-410.9) | 59.7 | 1.4 | 0.013 | same |
| t1 | 130.1 (129.9-130.2) | 400.4 (394.5-412.4) | 59.7 | 1.4 | 0.013 | same |
| t8 | 127.1 (126.8-127.2) | 392.4 (392.1-403.1) | 59.7 | 1.4 | 0.013 | same |
| t16 | 127.0 (126.6-127.2) | 392.7 (391.8-407.6) | 59.7 | 1.4 | 0.013 | same |
| wl0 (WLOAD=0) | 144.3 (144.2-144.4) | 411.1 (409.4-421.1) | 62.2 | 1.4 | 0.013 | same |

Here the direct path takes 361 copies, 25,334 MiB (round 30 saw 9 copies, 2,020 MiB on the r29-fold base), and WLOAD saves 17 s of load
(-12%, A/A 0.3 s). Threads hardly matter (t1 +3 s; 8 and 16 tie): the load is transformers' own, not the read. Same text and ids everywhere.

**Found, not traced (out of this part's scope):** on this base the card Qwen4 run is far slower after the load than round 30 part E measured
on r29-fold (same rig type, same prompt, same variant): prefill 1.4 against 353 tok/s, decode 0.013 against 0.097 tok/s, whole 395 against
107 s. It is the same with WLOAD=0, so it is not this switch; something between r29-fold and r30-extras under ALL+BIGCARD+MEMTRACK on Qwen4
(the sm_120 refused-kernel class part B looks at is a candidate). Logs on the rig: `~/r29/out31/qwen-cold/logs/`.

## Decision

The default min(16, usable CPUs) is right on this rig: it matches the best measured count (16) on Ergo cold and warm and Qwen4, and the
direct path cannot use more than 16 per block. No patch 0117. Keep WLOAD on with ALL (Ergo cold load -55%, warm -97%, peak RSS -38 GiB;
Qwen4 load -12%; same outputs).

## Proofs

No code changed, so the 140-file proof, the stand-in suite, the unit tests and check.sh were not rerun (they are r30-extras' own, see
turbo/docs/fold-r30.md). Every timed row carries the program's own check: Ergo PASS 42/42 (worst err/bound 0.5 card, 0.666 native, one hash per
path), Qwen4 the same text and ids in all 21 runs.

## Not tested

4, 32 threads; fewer usable CPUs (taskset) where the default drops below 16 though the cold read is I/O-bound (rdbench shows 8 threads already
saturate this NVMe, so a lower default there would cost little here; other disks unknown); the DEFAULTS=0 control; Qwen4 warm; Ollama; EBS.
Ergo g1 and Qwen4 weights stay on the rig's NVMe (`~/ergo64`, `~/q4`).
