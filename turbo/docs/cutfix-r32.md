# Round 32 part A ("0118"): the FIRSTFWD cut cubin refused on the card's own generation (999)

Branch `r32-cutfix` off origin/main 181180b5. Rig a: g7e.4xlarge us-east-2 (i-0xxxxxxxxxxxxxxxx), RTX PRO 6000 Blackwell Server Edition (sm_120),
driver 620.70.10, CUDA 13.0 toolkit, torch 2.14.1+cu130. Trees: `base` = origin/main, `fin` = this branch, both built with
scripts/r28-passthru/build.sh (Release, LTO off). Scripts: `scripts/r32-cutfix/` (`run.sh` drives the measurement, `diag.py` + `diagrun.sh` the
one-off dump build, `ldlog.cpp` / `sticky.cpp` the stand-alone driver checks). Data: `docs/cutfix-r32-data/`.

## 1. Cause (traced, reproduced outside the simulator)

turbo/docs/sm120-r31.md section 1.2 blamed the patched cut image (the cut with the simulator's variable addresses). It is not the patch and not the
module that fails:

- A diagnostic build (base + `diag.py`: on a failed card load, dump the image and retry the unpatched one) on mini-B, ALL+BIGCARD, simulated
  `nvidia/rtx-pro-6000-server`: 18 modules failed with 999, each with `patched=1 same=1 sm_120 cubin`. The unpatched image of the same module,
  loaded straight after in the same process, loaded (rc 0).
- In a fresh process (`sticky.cpp`/`ldlog.cpp`, plain `cuModuleLoadData` on the dumped bytes), every one of the 18 patched images loads (rc 0, 3 tries
  each). Loaded in sequence, some fail with 999.
- `cuModuleLoadDataEx` with the JIT error log: 8 of the 18 images log
  `error: Finalization failed 'malformed annotation section in input elf'` and still return CUDA_SUCCESS (the driver falls back to the SASS).
  The **next** `cuModuleLoadData` of the process, whatever its image, returns 999 (CUDA_ERROR_UNKNOWN); the one after that works again.
  cuMemAlloc, cuMemsetD8 and cuCtxSynchronize between the two loads return 0: the leftover error hits module loads only.
- The 8 images that log the error are exactly the FIRSTFWD cuts: each has its other kernels' `.nv.capmerc.text.<K>` sections emptied (175 of 176,
  353 of 354, ...). The 10 images with no empty Mercury section (modules patch 0107 loads whole) log nothing.

So on sm_100 and later (CUDA 13 cubins carry Mercury sections, from which the driver finalizes the code), every cut given to the card leaves a
pending error, and the process's next module load fails: one of the simulator's other modules (`refused_image`, its kernels kept in the simulator,
27,627 side changes on mini-B in round 31), or a library's own load: part B's `cublasCreate failed` comes after these 999s. The simulator
address patch has nothing to do with it (the unpatched cuts log the same error).

## 2. Fix (bug fix, always on; header only: `turbo/files/include/vgpu/host_gpu_r30_firstfwd.hpp`)

`plan()` does not cut a cubin that has any `.nv.capmerc.*` or `.nv.merc.*` section ("Mercury sections (sm_100 and later): the driver cannot
finalize a cut"): the module is loaded whole, so the card gets the simulator's own image (`same_as_sim` holds and BIGCARD still admits). sm_86 /
sm_89 / sm_90 cubins have no Mercury sections, so FIRSTFWD is unchanged for every other simulated profile. No patch file: the change is in
the overlay's own header and its test (`turbo/files/tests/unit/test_turbo_firstfwd_r30.cpp`: a kernel's `.nv.capmerc.text`, a module-wide
`.nv.merc.nv.info`, and a name that only starts alike). No new switch.

Not chosen: retrying a 999 once (it would fix our own loads, not a library's load that follows a cut); retrying with the whole image (the failing
image is innocent); emptying or dropping the Mercury sections of a cut (the driver crashes on a section table with them typed NULL).

Cost: on a Blackwell profile a module is now loaded whole, and the driver finalizes its Mercury code. The first run on a machine pays it
(mini-h2048 ALL+BIGCARD: `mod_load_s` 14-16 s in the two warm runs, 1.27 s in the kept runs, after the driver's ComputeCache holds them).

## 3. Mini rows (simulated `nvidia/rtx-pro-6000-server`; scripts/r30-fold/ab.sh + verify.sh via run.sh)

Medians of 5 kept runs after 2 warm [min, max]; order rotated and reversed per round; every variant its own route directory. `r29` is the column
name ab.sh gives the base build (origin/main, nothing set). `old` = fin with VGPU_HOST_GPU_DEFAULTS=0 (the control). `allbc` = fin with
ALL=1 BIGCARD=1. Verify = worst |logit diff| / largest logit against native's final logits (one more run per variant, not timed).

| row | variant | whole s | decode tok/s | prefill s | verify | ids = native | card launches / sim | 999s | card cuBLAS |
|---|---|---|---|---|---|---|---|---|---|
| mini-B | native | 4.85 [4.84, 6.58] | 48.5 [47.4, 48.8] | 1.77 | 0 | yes | - | - | - |
| mini-B | base (r29) | 5.93 [5.91, 11.89] | 14.4 [11.4, 14.5] | 1.07 | 1.17e-3 | yes | 0 / 62,438 | **1 (refused_image=282)** | loaded=1 |
| mini-B | dflt | 6.30 [5.95, 8.19] | 14.0 [11.8, 14.6] | 1.25 | 1.40e-3 | yes | 7 / 62,431 | 0 | loaded=1 |
| mini-B | dflt2 (A/A) | 6.22 [5.93, 8.17] | 14.4 [11.8, 14.7] | 1.12 | 1.29e-3 | yes | | 0 | loaded=1 |
| mini-B | old (DEFAULTS=0) | 5.92 [5.87, 6.64] | 14.5 [11.5, 14.6] | 1.07 | 1.17e-3 | yes | | 0 | loaded=1 |
| mini-B | **allbc** | **5.74 [5.67, 5.76]** | **33.3 [32.9, 33.7]** | 2.07 | 1.40e-3 | yes | **62,438 / 0** | 0 | loaded=1 |
| mini-h2048 | native | 4.61 [4.58, 4.75] | 79.4 [78.8, 79.8] | 1.73 | 0 | yes | - | - | - |
| mini-h2048 | base (r29) | 3.77 [3.74, 3.79] | 31.1 [29.8, 31.8] | 0.71 | 8.84e-3 | yes | 0 / 19,794 | 0 | loaded=1 |
| mini-h2048 | dflt | 3.77 [3.75, 3.78] | 31.6 [30.5, 31.8] | 0.72 | 8.84e-3 | yes | 0 / 19,794 | 0 | loaded=1 |
| mini-h2048 | dflt2 (A/A) | 3.77 [3.76, 3.79] | 31.5 [30.0, 31.8] | 0.72 | 8.84e-3 | yes | | 0 | loaded=1 |
| mini-h2048 | old (DEFAULTS=0) | 3.95 [3.91, 4.32] | 37.3 [31.0, 37.7] | 0.74 | 8.84e-3 | yes | | 0 | loaded=1 |
| mini-h2048 | **allbc** | **5.19 [5.15, 5.23]** | **57.1 [56.7, 57.3]** | 2.07 | 7.58e-3 | yes | **19,786 / 0** | 0 | loaded=1 |

A/A: mini-B whole 1.3%, decode 2.8%; mini-h2048 0.0% / 0.4%. Counters (card/sim, 999s, cuBLAS) are from each variant's verify run log.

- **allbc before/after.** Round 31 (base 3b4cfaed, same rig type) measured allbc at 2,178 s on mini-B and 850 s on mini-h2048 (decode 0.0). With the fix,
  allbc is 5.74 s and 33.3 tok/s on mini-B (decode 2.4x the defaults), 5.19 s and 57.1 tok/s on mini-h2048. Every launch runs on the card,
  `host_gpu_side changes=0`, and BIGCARD still admits (`admitted_insns=61 kernels=4`). allbc on base was not rerun here (it would be 50 min).
  The ab run's warm rounds show the first-run cost of loading whole images (section 2): allbc mini-h2048 17.5-19.8 s and mini-B 18.9 s in the two warm
  runs.
- **The defaults** do not change: base and fin tie on both rows (whole and decode within the A/A). Base under its plain defaults still shows the bug on
  mini-B (one 999, 282 launches refused as image).
- **DEFAULTS=0 control:** within 6% of the defaults on mini-B; on mini-h2048 one warm run (round 1, its first with a learned route) took 617 s at
  0.03 tok/s, the rest 3.9-4.3 s. This is the history router on this profile, not this fix (DEFAULTS=0 turns FIRSTFWD off); not traced.
- Same token ids as native everywhere; allbc's logit error is no larger than the defaults'.

## 4. Qwen4-35B-A3B-FP8 cold under ALL (scripts/r31-wload/qload.sh: 89-token prompt, 1 warm token, 2 new, page cache dropped per run)

`card` = ROUTE_DIR=off ALL BIGCARD MEMTRACK MEMTRACK_USER, as turbo/docs/wload-r31.md. `cardbase` = base,
`cardfin` = fin. Medians (min-max) of 3 runs, each a cold load, order rotated.

| variant | whole s | load s | prefill tok/s | decode tok/s | peak RSS GiB | 999s | launches in the simulator | side changes, moved | text, ids sha |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| native | 114.7 (113.6-138.0) | 85.8 | 677.2 | 0.351 (0.149-0.352) | 56.2 | - | - | - | 'Elise', 044454e23e30c17a |
| cardbase | 403.8 (393.0-410.5) | 122.0 | 1.39 | 0.0123 (0.0123-0.0125) | 59.7 | 37-45 | 6,576-6,735 (refused_image 6,539-6,690) | 7,943-8,255, 294 GB | same |
| **cardfin** | **158.2 (153.6-167.2)** | **86.3** | **395.9** | **0.0910 (0.0693-0.0910)** | 57.0 | **0** | **0** | **0** | same |

The fix explains and recovers the Qwen4 slowdown that turbo/docs/wload-r31.md found and did not trace. The base build reproduces it here: prefill
1.4 tok/s, decode 0.012 tok/s, about 400 s per run, and 37-45 module loads fail with 999 in each run. With the fix, all 250,564 launches run on the card, there are
no failures, and card cuBLAS is loaded (loaded=1, 2,518 calls). Prefill is 396 tok/s, 280x base's. Decode is 0.091 tok/s, 7.4x base's and close to round
30's 0.097 on r29-fold. The whole run takes 158 s against base's 404 s, and the load takes 86 s against 122 s (native 86 s). Same text and ids in all 9 runs. The native and
cardfin decode medians come from 2-token runs, so they are noisy: native's first run was 0.149.

## 5. Proofs (fin, rig a)

- `turbo/tools/check.sh`: the layer reproduces public resolved (615 files); apply.sh rc 0.
- Unit lists (scripts/r28-fold/checks.sh u): turbo list 123/123, host_gpu list 11/11 (test_turbo_firstfwd_r30, _on and _off pass, with the new case).
- Stand-in suites (scripts/ci/standin-suites.sh, 3 at a time): 16 ok, 0 failed.
- 140-file proof (scripts/r28-libs2/prove.sh, base against fin, no card): unset 0 different, DEFAULTS=0 0 different (no rc != 0, no empty hash).

## 6. Recommendation

Keep the fix on, with no switch: it is a bug fix in a pure function. It only changes images with Mercury sections, so it has no effect off Blackwell
profiles. FIRSTFWD itself stays on, as in 0090.

## 7. Not tested

- An sm_100 / B200 card (same Mercury rule; only sm_120 was run).
- allbc on base on this rig (round 31's numbers are cited instead).
- The cross-generation (a10g) profile and the A10G rows: no Mercury sections there, so no change is expected. The 140-file proof covers the
  simulator side.
- The rig-only real-cubin test (VGPU_R30FF_CUBIN_DIR). After this change it no longer cuts sm_120 cubins.
- The ComputeCache size: whether a larger CUDA_CACHE_MAXSIZE removes the repeated 14-16 s finalization in the mini-h2048 warm runs.
