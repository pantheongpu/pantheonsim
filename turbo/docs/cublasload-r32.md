# Round 32 part B (cublasload): why the card's cuBLAS failed to load in round 31's mini-B rows

Branch `r32-cublasload`, off origin/main 181180b5. Question (ROUND32.md, part B): turbo/docs/same35-r31.md section 4 saw
`host_gpu_libs: loaded=0 ... why=cublasCreate failed` in ab26 mini-B runs on the RTX PRO 6000 under the 0090 defaults. DEFAULTS=0 loaded it, and the
same build loaded it outside ab26. Which default, which environment difference?

**Answer.** It is not ab26's environment and not one default on its own. It comes from the 0107 FIRSTFWD cut-cubin bug (part A, patch 0118): on the card's own generation, a
cut sm_120 image makes the driver's next cuModuleLoadData return 999. When cuBLAS's own module load is that next load, `cublasCreate` fails.
Part A's fix removes the failure. **No patch in part B** (no 0122).

## 1. The round 31 data: failure only after a 999

Every non-native run of `docs/same35-r31-data/check/mini-B.jsonl` and `docs/sm120-r31-data/decide-rtx/mini-B.jsonl`:

| runs | had a cuModuleLoadData 999 | `cublasCreate failed` |
|---|---:|---:|
| dflt/dflt2/tf32 round 0 (fresh route dir), same35 check | 3/3 | 3/3 |
| allx/allbc (ALL + BIGCARD), sm120 decide, rounds 0-3 | 8/8 (14-15 each) | 8/8 |
| dflt round 2, sm120 decide | 1/1 (6) | 1/1 |
| dflt2 round 2 (same35), dflt round 0 (sm120) | 2/2 (1-2 each) | 0/2 (loaded=1) |
| every other turbo run (loaded=1, or loaded=0 `dir=-`: libraries not tried because route2 chose cpu) | 0 | 0 |

All 12 failures had a 999. No run without a 999 failed. Two runs had a 999 and still loaded the library, which fits section 3: the 999 goes to
whichever module loads next, and there it was a program module, not cuBLAS's. DEFAULTS=0 turns FIRSTFWD off, so it has no 999 and no failure.
The decides run outside ab26 loaded the library because it had no 999 before the load. Whether a 999 comes first depends on the route directory
(cold or learned) and on load order, not on ab26. This fits the intermittent counts (dflt loaded 3/5, tf32 4/5).

## 2. A10G (no repro, as expected)

`scripts/r32-cublasload/repro.sh` (ab26, the r31 mini-B command, fresh route dirs, WARM=0, CUBLAS_LOGINFO_DBG + CUDA_LOG_FILE on dflt), g5.2xlarge
us-east-1, base = origin/main 181180b5, simulated `nvidia/a10g` (`docs/cublasload-r32-data/a10g/`):

| run | cuModuleLoadData 999 | card cuBLAS |
|---|---:|---|
| dflt round 0 | 0 | loaded=1, 476 card calls |
| old (DEFAULTS=0) round 0 | 0 | loaded=1, 11,329 |
| dflt round 1 | 0 | loaded=0 `dir=-`: not tried, because route2 chose policy=cpu (no card launches); not a failure |
| old round 1 | 0 | loaded=1, 3,463 |

On the A10G the cut cubin does not trip the driver (round 30/31 A10G data has no 999 either), so there is no failure here.

## 3. Root cause and fix (part A, r32-cutfix e143fffb, patch 0118)

From part A: the FIRSTFWD cut of an sm_120 cubin leaves empty `.nv.capmerc.text.*` sections. The driver's finalizer rejects that image but
returns 0. The process's **next** cuModuleLoadData then returns 999, whichever module that is. In these runs the next load was sometimes cuBLAS's
own (inside `cublasCreate`), so the library failed to load. Part A's fix on the RTX, mini-B ALL+BIGCARD on the same-generation profile, cold:
cuModuleLoadData failures 0 (round 31 base: 14), card cuBLAS loaded=1 with 12,104 card calls.

## 4. Not done / not tested

- No RTX run of repro.sh (main's call, to save credits): cublasCreate's own status code was not captured. Part A's loaded=1 result is the check.
- No patch, so no unit test, stand-in suite, 140-file proof or check.sh run for part B.
- Possible hardening (not done): log the status code in `libs_load`'s `cublasCreate failed` reason.
