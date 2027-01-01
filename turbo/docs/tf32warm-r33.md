# Round 33 part C (patch 0123): a narrower TF32 rule, and a pre-warm for the exact one

Branch `r33-tf32warm` off origin/main 1683816d (round 32 merged). Question (ROUND33.md, part C): turbo/docs/tf32default-r32.md section 4 left an
open item. `VGPU_HOST_GPU_LIBS_SAME_TF32` (0114) gives qwen3.5:35b-a3b native's text, but it costs granite3.1-moe:1b about +60 ms on every
request and costs 3-10 s on a series' first run. Can a narrower rule keep the 35b bit for bit native and remove that cost? The narrower rule
keeps "no minimum work, no measured rule", but lets a TF32 product take the old way while the driver starts and the library warms. The
target is no row more than 1% worse than the defaults, with the 35b native.

**Answer.**
- **The narrower rule as specified cannot keep the 35b native.** The first call of each new shape computed the old way (13-15 of the
  78 TF32 products) is enough to move token 14 off native's. That holds with and without the start's old way.
- The cost it removes is exactly that first call. On the RTX PRO 6000, granite's whole SAME_TF32 cost (+6.5%, +0.26 s on the first token)
  is the library's first call of each new shape on the calling thread. The driver's start plays no part.
- Patch 0123 therefore has two switches, both **off**:
  - `VGPU_HOST_GPU_LIBS_TF32_WARM`: the narrower rule (`=1`, `=start`, `=shape`). It is fast but not exact.
  - `VGPU_HOST_GPU_LIBS_TF32_PREWARM`: records the TF32 shapes in the route directory and warms them on the library's warm thread when the
    driver has started. The calls themselves are unchanged, so the bits are SAME_TF32's.
- PREWARM halves granite's cost under SAME_TF32 (+3.8% instead of +6.5%) but does not reach the 1% bar.
- With the machine's caches warm, the series' first-run cost of round 32 did not reproduce on the RTX: the run totals of smollm2 and
  qwen3.5:4b under SAME_TF32 are within noise of the defaults. Granite is the one row that fails.
- Recommendation: leave both off (main decides; section 6).

## 1. Rig and builds

- Rig c: g7e.4xlarge eu-north-1 (i-0xxxxxxxxxxxxxxxx). NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120), driver 620.70.10, 16 vCPUs,
  CUDA 13.0, torch 2.14.1+cu130. Ollama 0.21.0 runs granite3.1-moe:1b and smollm2:135m; Ollama 0.40.21 runs qwen3.5:4b and qwen3.5:35b-a3b,
  with `OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`. Laid out by `scripts/r33-tf32warm/setup.sh` (scripts/r29-timing/setup.sh plus the 35b).
- Every simulator run uses the simulated profile `nvidia/rtx-pro-6000-server` (the card's own) and vCPUs 0-15.
- Builds (`scripts/r28-passthru/build.sh`, Release, LTO off):
  - `m33`: origin/main 1683816d.
  - `c33`: + 0123 with TF32_WARM (3150c3c7).
  - `c33b`: + TF32_PREWARM queued at the first `await_start` (the pw pass, section 4).
  - `c33c`: + PREWARM hit/inflight/miss counts (the diag runs).
  - `c33d`: PREWARM queued from the driver's start thread (dropped, section 4).
  - `c33e`: back to c33c's trigger: the branch's code (the proofs, the 35b PREWARM probe). The patch's C++ in c33e is the same as in
    c33b/c33c apart from the counters.
- Timing (`scripts/r33-tf32warm/run.sh ab`): scripts/r30-fold/ab.sh, plus a 35b row (`ab35.sh`, the same loop, 64 decode tokens). Each
  variant has its own route directory. 2 warm rounds are not kept, then 5 kept rounds, alternating and rotated. Values are medians of the 5
  with [min, max]. A/A = dflt2 against dflt; old = `VGPU_HOST_GPU_DEFAULTS=0`, the control.
- The 35b text check (`run.sh probe`) is the r30/r31 probe: a 66-token raw prompt, greedy, 20 tokens, top-5 logprobs, no warm-up, and a
  fresh server and route directory per run. It is compared with native by scripts/r30-moe35/cmp.py.

## 2. Decides (build m33, before any build of 0123; data `tf32warm-r33-data/decide/`)

The narrower rule was stood in for with existing switches: `LIBS_MIN_WORK=0` plus `LIBS_HOST_CEIL=1e-20`. With them every call skips the
minimum work and goes to the card past the measured rule, and a new shape still goes the old way while it warms. A tiny ceiling also makes
every call wait for the starting driver, so this stand-in is the narrower rule without the start's old way. All 78 of the 35b's library calls
are in the TF32 class (same35-r31), so on the 35b it is exactly that rule.

| variant | first token != native | max dev | cuBLAS on card | old way (warm_calls) |
|---|---|---:|---:|---:|
| native x2 | none | 0 | - | - |
| dflt | 14 | 0.090 | 0 / 78 | 39 |
| SAME_TF32=1 | none | 0 | 78 / 78 | 0 |
| emuw (run 1) | 14 | 0.054 | 65 | 13 |
| emuw (run 2) | 14 | 0.081 | 63 | 15 |

13-15 first calls of a new shape given the shim's bits move token 14 ("The" against "In", 0.02 apart). The start's old way can only add
calls to that. So the narrower rule cannot meet the 35b condition, and main agreed to measure it anyway, kept off.

## 3. The narrower rule built (`VGPU_HOST_GPU_LIBS_TF32_WARM`, build c33)

35b probe (`tf32warm-r33-data/probe/`):

| variant | first token != native | max dev | on card | TF32 calls that went an old way |
|---|---|---:|---:|---|
| dflt | 14 | 0.041 | 27 | - |
| SAME_TF32=1 | none | 0 | 78 | 0 |
| TF32_WARM=1 | 14 | 0.054 | 65 | shape_old=13, start_old=0 |
| TF32_WARM=shape | 14 | 0.081 | 63 | shape_old=15 |
| TF32_WARM=start (x2) | **none** | **0** | 78 | 0 (the driver had always started before the 35b's first library call) |

granite, where the cost is (`tf32warm-r33-data/split/`; A/A whole run 0.4%):

| variant | whole run s | vs dflt | first token s | decode tok/s |
|---|---|---|---:|---|
| native | 3.63 [3.62, 3.64] | -2.4% | 1.48 | 705.1 |
| dflt | 3.72 [3.69, 3.97] | 0 | 1.19 | 547.4 |
| dflt2 | 3.71 [3.70, 3.72] | -0.4% | 1.19 | 548.7 |
| SAME_TF32 | 3.95 [3.94, 3.96] | **+6.2%** | 1.45 | 549.8 |
| TF32_WARM=start | 3.96 [3.94, 3.97] | **+6.4%** | 1.46 | 549.1 |
| TF32_WARM=shape | 3.71 [3.69, 3.72] | -0.4% | 1.19 | 545.8 |

So granite's cost is the library's first call of each new shape on the calling thread (about 0.26 s on each fresh server's first request),
and not the driver's start. `=start` is the exact one (35b native) and costs what SAME_TF32 costs. `=shape` and `=1` cost nothing and are
not exact.

All rows, `=1` against SAME_TF32 and the defaults (`tf32warm-r33-data/final/`, table.md there):

Whole run s, median [min, max] of 5 kept; vs dflt; the A/A pair; texts or ids against native. `tw` = TF32_WARM=1.

| row | dflt | dflt2 (A/A) | old (DEFAULTS=0) | SAME_TF32 | tw | native |
|---|---|---|---|---|---|---|
| granite | 3.70 [3.69, 3.72] | +0.2% | +87.3% | **+6.5%** (first token 1.45 s vs 1.19) | +0.3% | 3.62 |
| smollm2-135m | 2.54 [2.53, 2.55] | +0.6% | +68.6% | +0.4% | +0.3% | 2.90 |
| qwen3.5:4b | 9.21 [9.12, 9.26] | +0.7% | +65.2% | +0.5% | +0.6% | 7.53 |
| qwen3.5:35b-a3b (64 tokens) | 15.05 [14.94, 15.21] | +1.3% | +226.8% | +1.1% | +0.0% | 9.98 |
| mini-B | 5.91 [5.87, 8.14] | +8.0% (one slow run) | +5.4% | -0.2% | -0.7% | 4.87 |
| mini-h2048 | 3.79 [3.77, 4.14] | +0.0% | +12.8% | +0.6% | +3.2% (range [3.78, 3.95]) | 4.71 |

- Decode tok/s is the same in every turbo variant except old (granite 545-547, smollm2 754-755, qwen3.5:4b 169-171, 35b 142.5-143.1).
- Texts: every turbo variant gives dflt's text 5/5 on the Ollama rows, except old on granite. With this 64-token prompt the 35b's text
  equals native's in every variant, dflt included. Only the probe prompt shows the token-14 split.
- Verify against native, mini-B: dflt 1.17e-3, dflt2 1.64e-3, old 1.17e-3, tw 1.40e-3, ids = native. SAME_TF32's one verify run gave
  4.49e-2 with wrong ids. SAME_TF32 forces 0 of mini-B's calls, and 6 reruns (3 dflt, 3 SAME_TF32) gave 1.05e-3 to 1.40e-3 with native's
  ids (`reverify-final/`). Main traced it to part F's race in 0061's warm thread (patch 0125), not to this switch. mini-h2048: 7.6e-3 to
  8.8e-3 in every variant, ids = native.
- The series' first runs (round -2) were the costly part in round 32. Here SAME_TF32's round -2 was +4.7 s on granite, +1.9 s on smollm2
  and +7.3 s on qwen3.5:4b. That was the rig's first use of those library kernels: SAME_TF32 ran first in round -2 on a fresh rig. In
  the later passes (section 4, same rig) the round -2 runs are within 0.3 s of dflt's, and the run totals of smollm2, qwen3.5:4b and the
  35b are within the A/A noise.

## 4. The exact pre-warm (`VGPU_HOST_GPU_LIBS_TF32_PREWARM`, build c33b)

The idea: the shapes are known from earlier runs, so warm them before the program asks, on the library's warm thread, and leave the calls
themselves alone.
- Record: `<route dir>/<program key>.tf32`. The route directory is VGPU_HOST_GPU_ROUTE_DIR, else the cache. The key is `r27::program_key`
  of the command line, without the port and without data files. A line per class shape (one product, not pointer-batched), at most 64,
  rewritten whole (temporary file and rename) when a new shape is met.
- Warm: at the end of the first successful `await_start`, every recorded shape not yet seen is queued on 0061's warm thread. The library is
  loaded on that thread first if nobody has loaded it yet. If it cannot be loaded, the job is dropped.
- Summary: `host_gpu_libs_tf32prewarm: on=1 record= read= queued= dropped= written= hit= inflight= miss=`. hit, inflight and miss classify
  each class shape the process called: warmed before its first call, warming then, or neither.
- Granite's record holds one shape per prompt length (m=32, k=1024, n = the prompt's tokens), so a new prompt is a new shape. The warm loads
  the kernels the family uses, and the program's own shape is still a new one.

All rows (`tf32warm-r33-data/pw/`): tfp = SAME_TF32 + PREWARM; pw = PREWARM over the defaults.

| row | dflt | dflt2 (A/A) | old | SAME_TF32 | tfp (SAME_TF32 + PREWARM) | pw (PREWARM alone) |
|---|---|---|---|---|---|---|
| granite | 3.70 [3.66, 3.93] | -0.0% | +127.1% | +6.5% (first token 1.45) | **+3.8%** (1.35) [3.81, 4.06] | -0.4% (1.19) |
| smollm2-135m | 2.54 [2.52, 2.55] | -0.6% | +66.8% | -0.4% | -0.5% | -0.3% |
| qwen3.5:4b | 9.14 [9.13, 9.24] | +0.4% | +67.4% | +0.2% | +1.1% | +0.7% |
| qwen3.5:35b-a3b | 15.14 [15.07, 15.18] | -0.5% | +221.8% | -0.7% | -0.5% | -2.1% |
| mini-B | 6.07 [5.80, 7.97] | -3.8% | +1.1% | -3.4% | -4.5% | -3.5% |
| mini-h2048 | 3.87 [3.74, 3.89] | +0.2% | +9.1% | -0.3% | -0.5% | -0.1% |

- The verify column on mini-B: one bad dflt run (4.50e-2, the 0125 race again; its rerun gave 1.05e-3 with native's ids, `reverify-pw/`).
  Every other variant: 1.17e-3 to 1.29e-3, ids = native. mini-h2048: 7.6e-3 to 1.0e-2, ids = native.
- **The 35b, SAME_TF32 against dflt** (main asked): whole run 15.04 [14.93, 15.15] against 15.14 [15.07, 15.18], -0.7% (A/A -0.5%). Decode
  144.3 against 143.6 tok/s. Run totals over 7 runs: 128.0 s against 128.8 s. Earlier pass: +1.1% (A/A +1.3%). So there is no gap. The
  single-run decide probe's 21.0 s against 15.4 s (decode 16.8 against 52 tok/s) was a fresh route directory with no warm-up request, not
  the steady state.
- Why granite keeps part of its cost (LOG=1 runs, `diag/`): SAME_TF32's first TF32 product takes 269-273 ms on the calling thread
  (library 268-272 ms), and every later one of the shape 0.07 ms. With PREWARM queued at the first `await_start`, the first product
  took 104-138 ms, because the warm was still running when the program asked (inflight).
- Tried and dropped (build c33d, granite only, data in `c33d-granite/`): queueing the record from the driver's start thread as soon as the
  driver is up. The first product then took 1.1 ms, but the whole run got worse: tfp +5.2% and pw (defaults + PREWARM) +5.1%, first token
  1.38 s. The library load and the warms then run while the program loads its own modules, and compete with them. 0123 keeps the
  `await_start` trigger.
- Granite's record has a line per prompt length (n = the prompt's tokens; 6 after 7 runs). The 35b's record has 2 lines, its two shapes
  across its 78 calls.

## 5. Proofs

All on build c33e, rig c (`tf32warm-r33-data/proofs/proofs.txt`).

- The 35b with SAME_TF32 + PREWARM (`probe35-prewarm/`): the probe with one route directory, three runs. tfpB writes the record (2
  lines, miss=2); tfpD and tfpE read it (read=2 queued=2 hit=2). All three: first_diff=None, max_dev 0, cublas=78/0/0 (every TF32 product
  on the card). Two more runs (tfpA, tfpC) did not start: Ollama timed out loading the model while another 35b server from a killed pass was
  still loading. They are not counted.
- Unit tests, with both new switches unset and with `TF32_WARM=1 TF32_PREWARM=1` set for the whole run: turbo list 126/126, host_gpu list
  11/11, both ways (test_turbo_tf32warm_r33 is in the turbo list).
- Stand-in suites, 16: off 16/16 ok. On: 15 ok, warm-exit failed. Its steps 7 and 8 check that with the switch unset nothing
  changes, and the global `TF32_WARM=1` leaked into those runs: a test fault, not a code fault. Fixed in e87f2a089 (steps 7 and 8 now pin
  the other two switches). The fixed stub then passed both ways (rc=0, 0 FAIL lines).
- 140-file prove (scripts/r6prove), off against on (`TF32_WARM=1 TF32_PREWARM=1`): DEFAULTS unset 140 files, 0 different; DEFAULTS=0
  140, 0 different. Base m33 against c33e (switches unset): 140, 0 different. No rc!=0.
- `turbo/tools/check.sh` at e87f2a089 (in a scratch git copy on the rig): rc=0, "turbo layer reproduces public resolved (615 files
  checked)".

## 6. Recommendation and what was not tested

**Recommendation: leave both switches off.** Main decides.

- `TF32_WARM` (any value) fails the brief's exactness condition: the 35b leaves native at token 14 under `=1` and `=shape`. `=start` stayed
  native, but only because the driver had always started before the first library call. `=start` then behaves like SAME_TF32 and pays
  SAME_TF32's cost (granite +6.4%).
- `SAME_TF32` alone: granite +6.5% in both passes (A/A 0.2% and 0.0%), so it fails the 1% bar. Every other row is within its A/A.
- `SAME_TF32 + TF32_PREWARM`: the 35b stays native with the record written and read; the other rows are within the A/A noise (qwen3.5:4b
  +1.1%, A/A 0.4%). Granite is +3.8% [3.81, 4.06], still above 1%. The rest is a warm that is still running (inflight) when the
  program's first product arrives. It is the best exact setting measured, but it does not meet the bar.
- The 35b, SAME_TF32 against dflt: -0.7% and +1.1% in the two passes, A/A -0.5% and +1.3%. No measurable gap at 64 decode tokens.
- Both switches add use of the library's warm thread. Until 0125 (part F) lands, that thread can meet the known race: the two bad mini-B
  verify runs in this round (4.49e-2, wrong ids) were one SAME_TF32 run and one dflt run, each fine on rerun.

Not tested:
- Any card other than the RTX PRO 6000, and the 140-file prove on a real card (it runs the stand-ins).
- PREWARM with the 0125 fix, and PREWARM's record across a model change. The key is the command line, so a different model is a
  different file.
- A record that grows past 64 shapes (it stops recording; there is a unit test for the bound, but no workload reached it).
- Granite with a fixed prompt length. Its record grows by one line per new prompt length, so a fresh length always misses.
- c33e's timed granite rerun (`c33e` pass, not in the data): it ran while a killed pass's 35b server was still up, so its A/A was 11%. It is
  not used.
