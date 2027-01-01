# Round 31 part A: all-card brings its helpers (patch 0112)

Branch r31-allhelp, base origin/r30-extras 1f1c4f4e. Stopped early on the coordinator's word (credits): no separate decides run, no RTX rows.

## Change
- `host_gpu_r28_defaults.hpp`: BIGCARD, MEMTRACK and MEMTRACK_USER join `kR29DefaultWith` with VGPU_HOST_GPU_ALL. They are on when not set
  while ALL is on. A set value wins, VGPU_HOST_GPU_DEFAULTS=0 turns them off, and without ALL nothing changes.
- They are read through `r28_env` in `host_gpu_r28_bigcard.hpp` (`r28bigcard_env_on`) and `host_gpu_r28_memtrack_members.inc` (MEMTRACK,
  MEMTRACK_USER). Patch 0112 does the same for `include/vgpu/host_gpu_resident.hpp`, where the write watch chooses its userfaultfd.
- Patch 0112 also adds step 7 to `run_host_gpu_alt_stub.sh`. With ALL=1 under the defaults, the memtrack line matches
  MEMTRACK=1 + MEMTRACK_USER=1 and a bigcard line appears. With MEMTRACK=0 BIGCARD=0, with DEFAULTS=0, or without ALL, neither line appears.
- Unit cases: `test_turbo_defaults_r28` (`all_brings_its_helpers`, plus the existing cases updated) and `test_turbo_bigcard_r28`
  (`the_switch_is_on_with_all`). README row for 0112.

## Proofs (A10G g5.2xlarge, CUDA 13.0, build d4be7e86 = the code of this branch; `scripts/r30-fold/proofs.sh a31 r30x`)
- apply.sh rc=0. check.sh: 615 files.
- Unit tests: turbo list 122/122, host_gpu list 11/11.
- Stand-in suites: 16 ok, 0 failed (alt includes the new step 7).
- 140-file proof, base r30x against a31: files=140 different=0, both with the switches unset and with DEFAULTS=0.
- Data: `allhelp-r31-data/proofs/`.

## A10G table (`scripts/r31-allhelp/run.sh final`; 2 warm + 5 kept rounds, medians [min, max]; full table: `allhelp-r31-data/final/table.md`)
Variants: native; r29 = the base build r30x with its defaults; dflt and dflt2 = the a31 defaults (the A/A pair); old = DEFAULTS=0;
all0 = ALL=1 with the three set to 0 (ALL alone); allh = ALL=1 with nothing else set (the three on by default).

| row | metric | dflt | dflt2 | old | all0 (ALL alone) | allh (ALL + helpers) | allh vs all0 |
|---|---|---|---|---|---|---|---|
| granite | whole s | 6.22 | 6.19 | 10.56 | 6.16 [6.13, 6.19] | 6.15 [6.13, 6.16] | -0.2% |
| granite | decode tok/s | 351.0 | 351.1 | 159.9 | 355.6 | 359.0 | +1.0% |
| smollm2-135m | whole s | 4.57 | 4.34 | 7.39 | 4.47 [4.46, 4.51] | 4.49 [4.47, 4.50] | +0.4% |
| smollm2-135m | decode tok/s | 510.7 | 512.6 | 312.7 | 528.3 | 529.7 | +0.3% |
| qwen35-4b | whole s | 13.57 | 13.57 | 23.20 | 13.53 [13.52, 13.80] | 13.86 [13.84, 14.12] | **+2.4%** |
| qwen35-4b | decode tok/s | 87.1 | 87.0 | 75.8 | 90.8 | 89.7 | **-1.2%** |
| mini-B | whole s | 6.89 | 6.88 | 9.09 | 6.89 [6.57, 6.92] | 6.74 [6.69, 6.80] | -2.2% |
| mini-B | decode tok/s | 15.6 | 15.5 | 8.9 | 15.9 | 17.3 | +8.8% |
| mini-h2048 | whole s | 6.07 | 5.69 | 6.18 | 5.78 [5.36, 5.82] | 5.72 [5.67, 5.73] | -1.0% |
| mini-h2048 | decode tok/s | 18.9 | 25.8 | 21.1 | 26.4 | 30.9 | +17% |
| resnet50-plain | process s | 2.52 | 2.53 | 6.10 | 2.67 | 2.66 | -0.4% |
| resnet50-plain | median call ms | 11.3 | 11.2 | 626.8 | 11.5 | 11.6 | +0.9% |

The A/A pair: 0.0-0.4% on whole run for granite, qwen35-4b, mini-B and resnet50; 5-6% for smollm2 and mini-h2048 (mini-h2048 decode A/A 36%: dflt has
a slow series). Run totals over all 7 runs, allh against all0: qwen35-4b 98.8 s against 119.4 s, granite 44.0 against 49.8, smollm2 32.6 against
35.7. Equal or better elsewhere (`table.md`, "Run totals").

Verify error per timed row against native:
- mini-B: dflt/dflt2/r29 1.40e-3 (ids = native); old 1.18e-3 (ids = native); **all0 and allh 4.51e-2, ids differ from native**. This is under ALL
  with or without the helpers, so it comes from ALL itself, not from this patch.
- mini-h2048: 1.01e-2 to 1.26e-2, ids = native, every variant.
- resnet50: 2.23e-5 (old 1.88e-4).
- Ollama: every variant gives the same text as dflt in 5 of 5 runs. old is the exception on granite. smollm2 differs from native in every turbo variant, as in earlier rounds.

## Verdict
fold-r29's rule was: no A10G row under ALL more than 1% worse with the helpers. It holds on 5 of 6 rows (better on mini-B decode +9% and mini-h2048 +17%).
qwen35-4b breaks it on the kept whole run: +2.4% (13.86 against 13.53 s, ranges do not overlap), decode -1.2%. Its 7-run total is 17% lower, because
all0 had one slow early run. The sm_120 case for the change (Qwen4 under ALL alone gives no token in 2400 s; with the three, 114-120 s; mini-B 1049 s
becomes 17 s) is fold-r29's, not re-measured here.
Recommendation: take the default. ALL is opt-in and all-card, and on sm_120 it does not work without these helpers. The +2.4% on qwen3.5:4b over A10G
kept runs is the cost to note. Not measured: RTX rows (Qwen4, Ergo g1, mini-B on part F's card), a separate decides run on the base build (all0 on
a31 is ALL alone on the same code), and why mini-B ids differ under ALL on the A10G.
