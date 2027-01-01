# Round 34 part U: overlap copies with compute on NVIDIA (VGPU_HOST_GPU_PULLPIPE, VGPU_HOST_GPU_PUSHFILL)

Branch `r34-copyoverlap` off origin/r34-pr d4c8350a6. Patch 0141 (`turbo/patches/0141-copyov.patch`) adds the hooks in `host_gpu.cpp` and
`host_gpu_rows_members.inc`, step 141 of the stand-in suite and the stand-in driver's pinned calls. The logic is in
`turbo/files/include/vgpu/host_gpu_r34_copyov.hpp` and `turbo/files/src/runtime/host_gpu_r34_copyov_members.inc`. The 0090 list
(`host_gpu_r28_defaults.hpp`) is changed in the file only.

**Rig:** AWS g5.2xlarge in us-east-2.
* NVIDIA A10G (sm_86, 24 GB), driver 620.70.10.
* 8 vCPUs; every process is pinned to vCPUs 0-7.
* CUDA 13.0 next to the AMI's 13.2-13.5.
* The simulated card is `nvidia/a10g`.

Scripts are in `scripts/r34-copyoverlap/`, data in `docs/copyoverlap-r34-data/`.

**Builds:**
* `base`: 5d48f2fe6, which is origin/r34-pr d4c8350a6 plus the scripts, with no code change.
* `fin`: this branch. ab1/ab2 ran with the switches off unless set (fdc1d373f + scripts). ab3/ab4 and the proofs ran at c1643511b, where the
  switches are defaults.

## Answer

### The brief's idea cannot pay on the A10G

The brief's idea is a separate copy stream with double buffering, so that copies and kernels overlap. The decides measurement shows why it cannot pay.

* **Pushes are already overlapped.** Round 23's push pipe (`PushPipe`, `host_gpu_rows_members.inc`) sends every copy to the card of 2 MiB or more
  through two pinned 16 MiB buffers with cuMemcpyHtoDAsync. Host threads read the next block while the DMA of the last one runs.
  * The pipe waits for DMA for 1-5% of its time. Its rate is the host threads' read of the simulator's bytes into pinned memory.
  * vadd 64M: s 0.063, read_s 0.057, wait_s 0.003.
  * llama3.1:8b first request: 6112 MiB in s 0.495, read_s 0.457, wait_s 0.025.
* **There is no idle card time to fill.** The kernels of these rows are short (vadd 0.2 ms, the first sgemm launch 0.19 ms as the launch path times
  it), and LAUNCHQ already queues launches. A second stream would only reorder copies that are already off the critical path.
* **Part H's keep tracking already avoids the repeated copies.** Round 15's write watch keeps a chunk on the card across the simulator's launches
  while its host pages stay unwritten.
  * Every row pushes its live memory about once: vadd 768 MiB, sgemm 192 MiB, llama 6119 MiB for a 4.9 GB model plus its context.
  * What is left is the first copy, plus the pull of what the program reads back.
  * Part H's fix branch (`r34-keepfix`) was not pushed while this part ran. This part reads the tracking code on r34-pr and does not touch it.

### Two copy costs remained, and patch 0141 removes them

* **`VGPU_HOST_GPU_PULLPIPE`: pulls through pinned buffers.**
  * Before: a pull (the card's chunks back into the simulator's memory, `Impl::pull_chunks`) was a synchronous cuMemcpyDtoH into a pageable
    vector per 32 MiB, then a write into the simulator's memory. The driver stages a pageable copy through its own pinned buffer, so every byte
    was copied three times, one after the other.
  * Now: a pull of 2 MiB or more goes in 16 MiB blocks through the push pipe's two pinned buffers. The cuMemcpyDtoHAsync of block i+1 runs while
    block i is written. The same bytes reach the same addresses in the same order.
  * Measured with `rates.cu`, 256 MiB on the A10G: 42.6 ms before, 21.4 ms pipelined. In the simulator the write limits it: vadd's 256 MiB pull
    takes 37.8 ms, of which pull_wait_s is 1.3 ms.
* **`VGPU_HOST_GPU_PUSHFILL`: uniform chunks are set on the card instead of copied.**
  * This is the NVIDIA side of AMD_DELTA's all-zero pages.
  * Before: a push read every byte out and copied it, including the 64 KiB chunks the program never wrote or wrote with one byte value. The
    simulator stores those chunks as a tag (`MemoryManager::view_run`).
  * Now: those chunks are set with cuMemsetD8 on the legacy stream, ordered before the launch as the pipe's copies are. Uniform runs shorter than
    64 KiB are copied with their neighbours.
  * It moves 256 MiB on vadd (the output c), 64 MiB on sgemm (C), 1669 MiB of llama3.1:8b's 6119 MiB (the KV cache and other zeroed buffers) and
    66 MiB on mini-h2048.

Both switches are read through r28_env and now sit on 0090's list. A value of `0` or `off`, or `VGPU_HOST_GPU_DEFAULTS=0`, gives the old copies
back. A range `view_run` will not describe is copied as before. Any driver failure takes the old path's error.

### Results, defaults (`dflt`, both on) against both set to 0 (`off`), final build

| row | change | dflt | off |
| --- | --- | --- | --- |
| vadd 64M | -6.8% | 0.896 s | 0.961 |
| sgemm 4096 | -5.8% | 0.484 | 0.514 |
| llama3.1:8b first request, model load | -7.9% | 5.928 | 6.436 |
| llama3.1:8b first request, whole run | -4.2% | 10.041 | 10.480 |
| llama3.1:8b, the 483- and 1899-token prefills | no change | | |
| mini-h2048 | tie: prefill_s 1.005x, wall 1.001x (ab4, 10 rounds) | 0.761 | 0.757 |

**Same bits.** Every row gives the same result under every variant of every A/B: vadd `bad=0`, sgemm sum 9fd937ba0e820a57, llama's three texts
(the same as native), and mini-h2048's final-logit sha d06753fc6561018d.

### Recommendation

Both switches on by default, as this branch makes them. They are a pure win on the copy-bound rows and a tie elsewhere: no row is worse than its
A/A pair by more than the pair's own spread (see ab4 for mini-h2048's prefill).

## Decides (base, its defaults, before any code; `docs/copyoverlap-r34-data/decide/`)

| row | wall, 3 runs | native | pushed / pulled | push time: pipe s (DMA wait) | pull time | copy share |
| --- | --- | --- | --- | --- | --- | --- |
| vadd 64M x5 | 0.95 (0.94-0.95) | 0.83 | 768 / 256 MiB | 0.063 s (0.003) | ~0.043 s (est. from rates.cu) | ~11% |
| sgemm 4096 x3 | 0.50 (0.49-0.50) | 0.52 | 192 / 64 MiB | 0.017 s (0.001) | ~0.011 s (est.) | ~5% |
| mini-h2048 | 5.87-6.28 | - | 622 / 13 MiB | pipe unused (pushes from the cuBLAS path) | small | <2% (est.) |
| llama3.1:8b first request | whole 7.2 s, load 3.6 s | load 3.3 s (warm) | 6119 / 101 MiB | 0.495 s (0.025), mostly in the load | ~0.01 s (est.) | ~7% of the run, ~0 of the prefills |

nsys could not be used: in turbo mode the wrapper loads the real driver with dlmopen (round 26), and nsys's injection then sees no CUDA calls.

## Rows

Method:
* `scripts/r34-copyoverlap/ab.sh` runs one process at a time on vCPUs 0-7.
* Each A/B has 2 warm rounds that are not kept, then 5 kept rounds (10 kept for ab2 and ab4).
* The order of the variants rotates every round and is reversed every other round.
* Each cell is the median (min-max) in seconds. vadd and sgemm are process wall times; mini-h2048 is the program's prefill_s.
* llama is `scripts/r28-prefill2/pf28.py` on Ollama 0.40.21: a fresh server, the model load, then the 66a, 483a and 1899a requests with 8 new
  tokens each, under `VGPU_HOST_GPU_ROUTE_DIR=off` (as the first rows of `r30-ollbig/decide.sh`).
* The ab.sh rows use a route directory per variant. A first llama pass with route directories was dropped: each router's CPU trial run (its
  fourth run) spent 20 min on the 66-token request on the CPU and hit the timeout (`ab1/llama-routed`, not in the table).

### ab1: the switches one at a time (fin with the switches off unless set)

Variants:
* `base` is the base build.
* `dflt` and `dflt2` are fin with nothing set: the A/A pair.
* `on` sets both switches; `pull` and `fill` set one each.
* `d0` is `VGPU_HOST_GPU_DEFAULTS=0`, the control; `d0on` is d0 plus both switches.

| row | native | base | dflt | dflt2 | on | pull | fill | d0 | d0on | on/dflt |
|---|---|---|---|---|---|---|---|---|---|---|
| vadd64m | 0.918 (0.874-0.934) | 0.974 (0.938-0.993) | 0.960 (0.955-0.969) | 0.957 (0.942-0.961) | 0.884 (0.880-0.902) | 0.912 (0.897-0.954) | 0.944 (0.923-0.981) | 0.952 (0.945-0.992) | 0.943 (0.879-0.988) | 0.921 |
| sgemm4096 | 0.638 (0.586-0.642) | 0.512 (0.509-0.514) | 0.511 (0.508-0.513) | 0.511 (0.509-0.513) | 0.482 (0.482-0.532) | 0.488 (0.482-0.542) | 0.506 (0.499-0.561) | 0.509 (0.507-0.558) | 0.479 (0.473-0.530) | 0.943 |
| mini-h2048 prefill_s | 0.517 (0.514-0.522) | 0.762 (0.756-0.975) | 0.759 (0.755-0.970) | 0.759 (0.756-0.973) | 0.761 (0.748-0.974) | 0.763 (0.756-0.977) | 0.758 (0.755-0.971) | 1.085 (0.921-1.091) | 1.135 (0.921-1.136) | 1.003 |
| mini-h2048 wall | 5.450 (5.025-5.457) | 5.875 (5.847-6.413) | 5.904 (5.442-6.420) | 5.871 (5.853-6.379) | 5.890 (5.834-6.430) | 6.008 (5.879-6.412) | 5.910 (5.870-6.378) | 6.558 (6.065-6.567) | 6.414 (6.123-6.448) | 0.998 |
| llama load_s | 3.267 (3.259-3.274) | 5.875 (5.669-6.186) | 6.178 (5.673-6.511) | 6.424 (5.810-6.430) | 5.949 (5.925-6.443) | 6.350 (6.175-6.457) | 6.149 (5.923-6.442) | 7.222 (7.195-7.238) | 7.222 (7.209-7.236) | 0.963 |
| llama prefill 66a | 0.178 (0.178-0.180) | 1.042 (1.023-1.052) | 0.912 (0.783-1.040) | 0.944 (0.822-1.019) | 0.982 (0.851-0.998) | 0.958 (0.895-1.042) | 0.911 (0.751-0.986) | 2.506 (2.500-2.511) | 2.469 (2.453-2.471) | 1.077 |
| llama prefill 483a | 0.121 (0.121-0.121) | 0.603 (0.587-0.612) | 0.585 (0.577-0.606) | 0.577 (0.575-0.616) | 0.588 (0.573-0.621) | 0.578 (0.574-0.600) | 0.599 (0.571-0.604) | 0.596 (0.589-0.600) | 0.592 (0.588-0.594) | 1.004 |
| llama prefill 1899a | 0.436 (0.435-0.436) | 0.625 (0.618-0.628) | 0.623 (0.618-0.623) | 0.623 (0.619-0.626) | 0.619 (0.619-0.625) | 0.621 (0.618-0.629) | 0.624 (0.617-0.625) | 0.725 (0.716-0.730) | 0.726 (0.718-0.729) | 0.995 |
| llama whole_s | 7.412 (7.383-7.434) | 10.062 (9.858-10.336) | 10.304 (9.873-10.468) | 10.433 (9.790-10.496) | 10.090 (10.070-10.416) | 10.416 (10.335-10.477) | 10.091 (10.043-10.379) | 13.016 (12.974-13.056) | 12.982 (12.969-12.991) | 0.979 |

**ab2: llama's first request again, 10 kept rounds, `dflt`/`dflt2`/`on` only.** ab1's 66a cell for `on` (+7.7%) sat inside its own A/A spread
(base 1.042 against dflt 0.912, the same code).

| row | dflt | dflt2 (A/A) | on | on/dflt |
|---|---|---|---|---|
| load_s | 6.181 (5.672-6.886) | 6.184 (5.676-6.857) | 6.276 (5.680-6.641) | 1.015 |
| prefill 66a | 0.877 (0.734-1.036) | 0.978 (0.720-1.039) | 0.924 (0.795-0.989) | 1.054 |
| prefill 483a | 0.579 (0.571-0.644) | 0.580 (0.573-0.634) | 0.581 (0.573-0.628) | 1.003 |
| prefill 1899a | 0.623 (0.616-0.629) | 0.621 (0.617-0.624) | 0.621 (0.618-0.628) | 0.997 |
| whole_s | 10.320 (9.678-10.723) | 10.328 (9.626-10.671) | 10.280 (9.834-10.537) | 0.996 |

The 66-token request alternates between about 0.75 s and 1.0 s in every variant, and the A/A pair alone differs by 11%. `on` falls between the two.

### ab3: final build, both switches as defaults

Variants:
* `dflt` and `dflt2` (the A/A pair) are fin with nothing set, so both switches are on.
* `off` is `VGPU_HOST_GPU_PULLPIPE=0 VGPU_HOST_GPU_PUSHFILL=0`.
* `d0` is `VGPU_HOST_GPU_DEFAULTS=0`, the control.

| row | native | base | dflt | dflt2 | off | d0 | dflt/off |
|---|---|---|---|---|---|---|---|
| vadd64m | 0.929 (0.872-0.937) | 0.960 (0.947-0.968) | 0.896 (0.882-0.937) | 0.907 (0.885-0.956) | 0.961 (0.956-0.971) | 0.957 (0.954-0.997) | 0.932 |
| sgemm4096 | 0.595 (0.590-0.643) | 0.514 (0.510-0.515) | 0.484 (0.483-0.487) | 0.486 (0.479-0.535) | 0.514 (0.510-0.561) | 0.514 (0.511-0.514) | 0.942 |
| mini-h2048 prefill_s | 0.518 (0.517-0.524) | 0.760 (0.749-0.978) | 0.767 (0.761-0.982) | 0.762 (0.753-0.974) | 0.759 (0.756-0.761) | 1.077 (0.927-1.093) | 1.011 |
| mini-h2048 wall | 5.434 (5.052-5.451) | 5.883 (5.434-6.497) | 5.903 (5.876-6.444) | 5.931 (5.874-6.425) | 5.910 (5.869-6.433) | 6.545 (6.131-6.559) | 0.999 |
| llama load_s | 3.248 (3.237-3.260) | 6.562 (6.188-6.858) | 5.928 (5.923-6.438) | 5.940 (5.928-6.618) | 6.436 (6.189-6.607) | 7.225 (7.216-7.227) | 0.921 |
| llama prefill 66a | 0.177 (0.176-0.178) | 0.836 (0.754-1.040) | 0.886 (0.856-0.989) | 0.985 (0.774-1.000) | 0.908 (0.856-0.941) | 2.506 (2.495-2.513) | 0.976 |
| llama prefill 483a | 0.121 (0.121-0.121) | 0.584 (0.580-0.588) | 0.578 (0.575-0.639) | 0.580 (0.572-0.629) | 0.578 (0.576-0.594) | 0.592 (0.591-0.596) | 1.000 |
| llama prefill 1899a | 0.435 (0.435-0.436) | 0.621 (0.618-0.622) | 0.621 (0.617-0.623) | 0.624 (0.620-0.630) | 0.621 (0.621-0.624) | 0.727 (0.718-0.728) | 1.000 |
| llama whole_s | 7.365 (7.349-7.387) | 10.497 (10.331-10.752) | 10.041 (9.968-10.418) | 10.098 (10.026-10.513) | 10.480 (10.208-10.590) | 13.019 (13.001-13.036) | 0.958 |

### ab4: mini-h2048 again, 10 kept rounds, `dflt`/`dflt2`/`off`

ab3's mini-h2048 prefill_s cell for dflt was +1.1% against off, with the A/A pair 0.7% apart.

| row | dflt | dflt2 (A/A) | off | dflt/off |
|---|---|---|---|---|
| mini-h2048 prefill_s | 0.761 (0.753-0.974) | 0.759 (0.754-0.974) | 0.757 (0.752-0.975) | 1.005 |
| mini-h2048 wall | 5.902 (5.458-6.438) | 5.877 (5.862-6.394) | 5.899 (5.875-6.372) | 1.001 |

* The difference is 4 ms on a 0.76 s median, against 2 ms between the A/A pair.
* Each variant's runs split between about 0.76 s and 0.97 s, and the three ranges overlap.
* There, 66 MiB is filled, and the pulls are small gate pulls that are not piped. The switches have nothing to gain on this row, and no loss
  beyond noise.

**What the switches do on each row** (the `host_gpu_copyov` summary line, one run):
* vadd: one pull of 256 MiB in 16 piped blocks (0.038 s, 1.3 ms of it waiting for DMA); 256 MiB filled in 8 memsets.
* sgemm: 64 MiB pulled (0.010 s); 64 MiB filled.
* mini-h2048: 3373 pulls of 211 MiB in all, each under 2 MiB (gate pulls of a chunk or a few), so nothing is piped; 66 MiB filled in 13 pushes;
  view_refused=3.
* llama3.1:8b: 191 pulls of 101.5 MiB, of which 12.9 MiB piped; 1669 MiB filled in 57 pushes; view_refused=5.

## Verify

Outputs are listed per run in the jsonl/json files of `docs/copyoverlap-r34-data/`.
* vadd 64M: `bad=0` in every run of every variant, the host check of all 67M sums.
* sgemm 4096: sum 9fd937ba0e820a57 (all of C) in every run, native included; worst_rel 8.99e-07 against the double reference.
* llama3.1:8b: the three texts are the same in every run of every variant, and the same as native's.
* mini-h2048: the final logits against native's (`scripts/r30-fold/verify.sh`, `proofs/verify`).
  * dflt, on and d0: elements 4096, differing 3376, norm_rel 9.773e-03, worst_abs 3.125e-02, wrong 0, token ids equal to native's.
  * The three give the same sha (d06753fc6561018d). The switches change no bit. The difference from native is the simulator's BF16 rounding,
    the same under DEFAULTS=0.

## Proofs

All on the rig, with the fin tree at c1643511b, where the switches are defaults. The outputs are in `docs/copyoverlap-r34-data/proofs/`.

* **140-file proof** (`scripts/r28-libs2/prove.sh`, base against fin). Each run gives files=140, different=0, empty_hash_files=0,
  rc_nonzero_base=0, rc_nonzero_fin=0, only_in_fin=0:
  * with nothing set (both on);
  * with both switches set to 1;
  * with `VGPU_HOST_GPU_DEFAULTS=0`.
* **Unit tests:** the turbo list (137 names, with the new `test_turbo_copyov_r34` and the new case `round34_copyov_default` in
  `test_turbo_defaults_r28`) passes 137/137. The host_gpu list passes 11/11.
* **Stand-in suites:** all 10 pass (`checks.sh fin us`: CHECKS fin: PASS), including the new step 141 of `run_host_gpu_stub.sh`:
  * `copyov`, a program with written, memset, untouched, partly written and scrambled buffers, prints the same under the simulator alone,
    turbo off and both switches on;
  * with the switches on, the `host_gpu_copyov` line shows piped pulls and 14.9 MiB filled;
  * `VGPU_HOST_GPU_DEFAULTS=1` with neither switch set does the same;
  * without the switches there is no line;
  * a failing cuMemcpyDtoHAsync gives the same rc, output and "reading the card's memory back failed" message as a failing synchronous pull.
* **Overlay:** `turbo/tools/apply.sh` gives rc 0, and `turbo/tools/check.sh` reports "turbo layer reproduces public resolved (615 files checked)".
* **mini-h2048 verify:** see Verify.

## Not done / not tested

* A real copy-and-kernel overlap on a separate stream: the decides show no DMA or idle-card time left to hide on these rows.
* Parallel writes in the pipelined pull. The pull is now limited by the single-threaded write into the simulator's memory (about 7 GB/s; DMA
  waits are 3% of pull time).
  * `MemoryManager::write_parallel_ok` refuses whenever any allocation has a card copy, which a pull always has. So splitting the write needs
    engine work on that test.
  * Estimate: vadd's pull would go from 38 ms to about 21 ms.
* Other cards: only the A10G was measured. A PCIe 5 card (RTX PRO 6000, H100) moves DMA faster, so the pull's write would dominate even more.
* Multi-device runs (each device's runtime has its own pipe; not run), verify mode (pulls return early, as before), and the AMD path (untouched).
* Part H's keep-tracking fix (`r34-keepfix`) was not available. These switches do not touch keep_mark/keep_settle.
