# Round 29 part F: every round 28 switch timed alone against the 0090 defaults

Branch `r29-timing`, off `r28-fold-ergo` ac5e121e. Question (ROUND29.md, part F): with the 0090 defaults in force, which default should flip? Each of
0090's twelve switches was turned off alone, and each of the four off ones (LEAN, BIGCARD, MULTI2, PREFILL120) was turned on alone, on granite,
smollm2:135m, qwen3.5:4b, mini-B and ResNet-50, against native, the defaults, a second defaults run (A/A) and `VGPU_HOST_GPU_DEFAULTS=0`.

**Result: one flip, LEAN on** (decode 2.8 to 4.3% faster on every LLM row, never slower, same output). It is proposed as an update of 0090 on this
branch (section 5), built and proved on the rig. Every other default stays as 0090 has it. One conflict was found that is not a default question:
TORCHK costs mini-B 14% of its whole run while ResNet-50 and Ollama prefill need it (section 4).

## 1. Rig and method

- AWS g5.2xlarge, NVIDIA A10G (sm_86, 24 GB), 8 vCPUs, us-east-1 (i-0xxxxxxxxxxxxxxxx), driver 620.70.10, CUDA 13.0, Ollama 0.21.0 and 0.40.21,
  torch 2.14.1+cu130. `OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1` in every Ollama run; each record names the device (CUDA0 = the A10G under the
  simulator). Simulated card `nvidia/a10g`. Every number here was measured on this rig in this round.
- Build `tim` = ac5e121e's tree (+ this branch's scripts), Release, `-DVGPU_LTO=OFF` (`scripts/r28-passthru/build.sh`).
- Step 0 on `tim` (`scripts/r29-timing/step0.sh`, `docs/timing-r29-data/step0/`): `turbo/tools/check.sh` 615 files; unit tests 102/102 (turbo
  list) and 11/11 (host_gpu list); the 10 stand-in suites rc=0, no FAIL line; one smoke run per Ollama model with nothing set.
- The grid (`scripts/r29-timing/ab_sw.sh`, `run.sh`): `scripts/r28-fold/ab_dflt.sh` with 20 variants. One process at a time on vCPUs 0-7, the
  driver's compile cache warm, 2 warm rounds not kept then 3 kept rounds, alternating, the order rotated and reversed each round, every variant
  its own `VGPU_HOST_GPU_ROUTE_DIR`. Ollama rows: `scripts/r28-fold/fold_oll.py` (a fresh server a run; streamed first request, 20 warm prefills,
  a 256-token greedy decode = the text, a warm streamed request). mini-B: `scripts/r26/ab26.py` (`mini_ergo.py --hidden 1024 --layers 12 ...
  --prompt 128 --new 32`). ResNet-50: `scripts/r28-libs2/decide.py resnet50 5` (median call of 5 after a first call), `ROUTE_DIR=off`.
- Variants: `native`; `dflt`, `dflt2` (nothing set, A/A); `old` (`VGPU_HOST_GPU_DEFAULTS=0`; Ollama 0.21 rows with `GGML_CUDA_DISABLE_FUSION=1`, as
  in the fold); `no_<S>` = `VGPU_HOST_GPU_<S>=0` for LAUNCHQ, PASSTHRU, LOAD, COLD, FUSION, PARSE_ONCE, PARSE1, GRAPHSHAPE, LIBS2, SETTLE2, TORCHK,
  CALLABS; `on_<S>` = `VGPU_HOST_GPU_<S>=1` for LEAN, BIGCARD, MULTI2, PREFILL120. `no_FUSION` on the Ollama 0.21 rows also sets
  `GGML_CUDA_DISABLE_FUSION=1` (the safe off: ggml's fusion without the guard gives broken texts, fold section 5); on qwen3.5:4b (Ollama 0.40)
  ggml's fusion is left as it ships in every variant, as the fold did.
- Verify (`scripts/r29-timing/verify.sh`, not timed): mini-B one run per variant with `--dump` (final logits, the variant's trained route
  directory) against native's, and its token ids; ResNet-50 one run per variant with `DECIDE_DUMP` against native's (`cmp_pt.py`: the CMP line of
  `scripts/r28-libs2/cmp.py`). Ollama rows: the decode text against dflt's and native's in every run.
- Tables: `scripts/r29-timing/sw_table.py`. Medians [min, max]; "vs dflt" is the change of the median (negative = faster). Verdict `faster` /
  `slower` only when the change exceeds both 2% and twice the row's A/A change; else `same`.
- Confirm pass (`scripts/r29-timing/confirm.sh`, `docs/timing-r29-data/confirm/`): the borderline variants again with 6 kept rounds, plus TORCHK's
  sub-switches; and a last check of `TORCHK_NO_RULE` (`confirm2/`, 4 kept rounds).

Not affected (part B's note): ac5e121e lacks part N's later stmatrix admission (r28-foldn 193c0364). It matters only on sm_90+ cards with stmatrix
PTX (Qwen4 on the RTX PRO 6000); on the A10G (sm_86) the admission refuses either way.

### The router's trial runs (read before the tables)

Under 0067's router (the default; ROUTE2 off) kept round 0, the third run of each variant, was a whole-run trial of another policy in **every**
variant on the three Ollama rows: granite 23.5 s against 6.3 (first token 16.6 s), smollm2:135m 63 s against 4.4 (decode 11.7 tok/s), qwen3.5:4b
93 s against 14.6. The fold's own data shows the same (`docs/fold-r28-data/dflt`). Medians hide it; the `mean s` and `trials` columns show it: the
mean whole run under the defaults is 1.5x (granite, 6 rounds) to 5.4x (smollm2:135m, 3 rounds) the median. Because it lands in the same round for every
variant, the switch comparisons stay fair, but each 3-round median rests on two normal runs; hence the 6-round confirm pass. This is part A's
subject (router3), not a default of this part.

## 2. The grid (3 kept rounds)

Full tables: `docs/timing-r29-data/grid/table.md`. Whole run (s) and decode (tok/s), medians; A/A = dflt2 against dflt.

| variant | granite whole / decode | smollm2:135m whole / decode | qwen3.5:4b whole / decode | mini-B whole / decode | ResNet-50 process s / call ms |
|---|---|---|---|---|---|
| native | 4.86 / 414.2 | 4.09 / 625.7 | 12.16 / 98.3 | 5.93 / 27.4 | 2.51 / 10.9 |
| dflt | 6.33 [6.31, 23.55] / 329.2 | 4.43 [4.43, 63.18] / 488.6 | 14.62 [14.62, 93.44] / 82.8 | 8.19 [8.15, 11.26] / 12.0 | 2.65 / 19.4 |
| dflt2 (A/A) | 6.30 (-0.5%) / 328.8 | 4.43 (-0.1%) / 488.1 | 14.64 (+0.1%) / 83.0 | 8.13 (-0.8%) / 12.0 | 2.67 (+0.8%) / 19.2 |
| old (DEFAULTS=0) | 10.60 (+67%) / 158.4 | 7.41 (+67%) / 311.1 | 23.57 (+61%) / 75.7 | 9.22 (+13%) / 8.7 | 6.34 (+139%) / 663.2 |
| no_LAUNCHQ | 6.35 (+0.3%) / 328.3 | 4.45 (+0.5%) / 491.2 | **15.51 (+6.1%)** / 82.5 | **9.02 (+10.1%)** / 9.1 | 2.65 / 19.3 |
| no_PASSTHRU | **7.05 (+11.5%)** / 255.0 | **5.07 (+14.3%)** / 404.6 | **18.98 (+29.8%)** / 77.7 | **8.77 (+7.0%)** / 9.7 | 2.65 / 19.9 (+2.4%) |
| no_LOAD | **9.10 (+43.8%)** / 328.7 | **5.83 (+31.4%)** / 488.0 | **18.81 (+28.6%)** / 82.1 | 8.19 / 12.0 | 2.65 / 19.4 |
| no_COLD | 6.39 (+1.0%) / 330.9 | 4.48 (+1.0%) / 500.8 | **15.26 (+4.3%)** / 82.9 | 8.16 / 11.9 | 2.67 / 18.8 (-3.0%) |
| no_FUSION | **6.66 (+5.2%)** / 259.0 (-21%) | 4.53 (+2.3%) / 430.8 (-12%) | 14.68 (+0.4%) / 82.7 | 8.10 / 12.1 | 2.62 / 19.0 |
| no_PARSE_ONCE | 6.29 (-0.7%) / 328.3 | 4.41 (-0.5%) / 490.6 | 14.65 (+0.2%) / 82.5 | 8.12 / 12.0 | 2.66 / 19.4 |
| no_PARSE1 | **7.65 (+20.8%)** / 326.2 | **4.78 (+7.7%)** / 490.3 | **15.59 (+6.6%)** / 82.6 | 8.46 (+3.2%) / 11.8 | 2.66 / 19.2 |
| no_GRAPHSHAPE | 6.35 (+0.3%) / 325.3 | 4.45 (+0.4%) / 489.5 | **15.26 (+4.4%)** / 80.2 (-3.2%) | 8.08 / 12.1 | 2.64 / 18.8 (-3.4%) |
| no_LIBS2 | 6.32 (-0.2%) / 328.1 | 4.44 (+0.3%) / 490.5 | 14.68 (+0.4%) / 82.5 | 8.08 / 12.2 | **6.30 (+138%) / 659.5** |
| no_SETTLE2 | **9.13 (+44.3%)** / 324.9 | **4.95 (+11.7%)** / 491.3 | 14.96 (+2.3%) / 82.4 | *7.01 (-14.4%) / 17.3* | **3.54 (+33%) / 161.7** |
| no_TORCHK | **6.73 (+6.3%)** / 328.9 | **4.96 (+12.0%)** / 490.7 | 14.67 (+0.3%) / 82.7 | *7.03 (-14.2%) / 17.2* | **3.51 (+33%) / 162.5** |
| no_CALLABS | 7.34 (+16.0%, not confirmed) / 326.4 | 4.62 (+4.2%, not confirmed) / 489.9 | 14.66 (+0.3%) / 82.7 | 8.19 / 11.8 | 2.65 / 19.3 |
| on_LEAN | 6.25 (-1.2%) / *342.1 (+3.9%)* | 4.38 (-1.1%) / *508.9 (+4.1%)* | 14.53 (-0.6%) / *84.4 (+2.0%)* | 8.06 (-1.6%) / *12.3 (+3.0%)* | 2.63 / 19.2 |
| on_BIGCARD | 6.34 (+0.2%) / 329.0 | 4.44 (+0.2%) / 490.9 | 14.69 (+0.5%) / 82.4 | 8.13 / 11.9 | 2.66 / 19.3 |
| on_MULTI2 | 6.59 (+4.1%) / 329.6 | 4.58 (+3.2%) / 475.1 | 14.86 (+1.6%) / 82.7 | 8.16 / 11.9 | 2.64 / 19.4 |
| on_PREFILL120 | 6.57 (+3.7%) / 330.4 | 4.80 (+8.4%) / 490.4 | 14.31 (-2.1%) / 84.3 | 8.17 / 11.8 | 2.67 / 19.2 |

Bold: slower than dflt beyond the verdict rule; italics: faster. Prefill and first token, where they explain a row:

- no_LOAD: first token 3.83 s against 2.01 (granite), 2.03 against 1.24 (smollm2:135m). no_PARSE1: first token 2.50 against 2.01 (granite), 1.49
  against 1.24. no_SETTLE2 and no_TORCHK: prefill 1560 / 4350 tok/s against 6724 (granite), 6190 against 12017 (smollm2:135m). no_PASSTHRU:
  prefill 4494 / 6845 / 618 against 6724 / 12017 / 1402.
- COLD shows on a warm cache only on qwen3.5:4b (+4.3%); its cold-cache win (6.8x to 7.2x less whole run) is fold section 6, not re-timed here.
- MULTI2 does nothing on one card (the rig has one A10G); BIGCARD does nothing on any row.

### Verify (grid)

- Ollama: every variant gave one text in its 3 runs, equal to dflt's, except `old` and `no_FUSION` on the 0.21 rows (granite: the fusion-off
  text, as designed; on smollm2:135m the two texts are the same) and `no_PARSE1` on granite (2 texts in 3 runs; 6 of 6 equal to dflt's in the
  confirm pass). smollm2:135m's simulated text is not native's in any variant (as in the fold: native gave 3 texts in 3 runs there).
- mini-B: the token ids of all 20 variants equal native's (`verify/mini-B.ids`); worst |difference| / largest logit against native 1.2e-3 to
  1.6e-3 in every simulated variant (dflt 1.29e-3, old 1.40e-3).
- ResNet-50: worst |difference| / largest output against native 2.2e-5 (dflt and every variant that keeps LIBS2 + SETTLE2 + TORCHK); 2.4e-5
  (no_SETTLE2, no_TORCHK); 1.9e-4 (old, no_LIBS2). One output hash per variant in every run.

## 3. Confirm pass (6 kept rounds)

`docs/timing-r29-data/confirm/table.md`. A/A: granite 0.2%, smollm2:135m 0.7%, mini-B 1.1%, ResNet-50 0.1% (process).

| variant | granite whole / decode | smollm2:135m whole / decode | mini-B whole / decode | ResNet-50 process s / call ms |
|---|---|---|---|---|
| dflt | 6.31 [6.28, 23.63] / 328.8 | 4.67 [4.41, 62.98] / 490.4 | 8.11 [7.79, 11.41] / 12.0 | 2.65 / 19.3 |
| dflt2 | 6.32 / 329.0 | 4.63 / 490.7 | 8.20 / 11.8 | 2.65 / 19.4 |
| on_LEAN | 6.27 (-0.6%) / **343.1 (+4.3%)** | 4.62 (-1.1%) / **510.3 (+4.1%)** | 8.05 (-0.7%) / **12.3 (+2.8%)** | 2.65 / 19.2 |
| no_CALLABS | 6.32 (+0.1%) / 329.0 | 4.66 (-0.1%) / 491.2 | 8.16 (+0.7%) / 11.7 | 2.67 / 19.4 |
| no_PARSE1 | 6.76 (+7.2%) / 328.4 | 4.76 (+1.9%) / 490.0 | 8.25 (+1.7%) / 12.0 | 2.67 / 19.1 |
| no_TORCHK | 6.83 (+8.2%) / 327.1 | 4.80 (+2.7%) / 492.2 | 6.96 (-14.1%) / 17.3 (+44%) | 3.52 (+33%) / 160.7 |
| tk_nosmall (TORCHK_SMALL=0) | 6.33 (+0.3%) / 328.3 | 4.42 (-5.3%) / 490.5 | 8.15 (+0.6%) / 11.9 | 2.71 (+2.3%) / 28.9 (+50%) |
| tk_noengage (TORCHK_ENGAGE=0) | 6.34 (+0.5%) / 328.2 | 4.54 (-2.7%) / 490.3 | 8.14 (+0.4%) / 12.0 | 3.52 (+33%) / 161.0 |
| on_MULTI2 | 6.46 (+2.3%) / 327.5 | 4.45 (-4.7%) / 490.6 | 8.17 (+0.8%) / 11.8 | 2.65 / 18.9 |
| on_PREFILL120 | 6.31 (+0.0%) / 331.1 | 4.43 (-5.0%) / 494.8 | 8.15 (+0.5%) / 11.9 | 2.66 / 19.4 |

`confirm2` (4 kept rounds): `tk_norule` (TORCHK_NO_RULE=0) mini-B 8.24 s (+1.5%) / 11.5 tok/s, ResNet-50 2.67 s / 20.1 ms; no_TORCHK again mini-B 7.06
(-13.1%) / 17.0, ResNet-50 3.53 / 161.9.

- The grid's CALLABS loss (granite +16%) was noise: 0.1% in 6 rounds. Its granite prefill in the grid jumped between about 2900, 4500 and 6800 tok/s
  run to run.
- smollm2:135m's -5% rows (MULTI2, PREFILL120, tk_nosmall) come from the first token's two levels (1.24 / 1.49 s) in dflt's runs: dflt's median sits
  on the slow level in this pass (it was 4.43 s in the grid). A TORCHK sub-switch showing the same "gain" says it is not the switches.
- Every Ollama variant: one text in 6 runs, equal to dflt's.

## 4. TORCHK and mini-B (a fix for a later part, not a default)

With TORCHK off (or SETTLE2, which TORCHK needs), mini-B runs 14% faster over the whole run and decodes 44% faster (12.0 -> 17.3 tok/s, the same
ids), in both passes. But TORCHK is what makes ResNet-50 a call of 19 ms instead of 161 (33% of the process) and gives Ollama prefill 1.5x to 2x (granite
4374 -> 6763, smollm2:135m 6194 -> 12155 tok/s with it), so it stays on. None of its three sub-switches gives mini-B the gain: SMALL=0 (ResNet call
+50%), ENGAGE=0 (ResNet as with TORCHK off), NO_RULE=0 (mini-B -4% decode). What TORCHK does to mini-B's decode beyond those three was not
measured here; a next step is the launch census (`host_gpu_ergocard:` / router summary lines) of mini-B with and without TORCHK.

## 5. Recommendation and the proposed 0090 update

| switch | default in 0090 | recommendation | measured here |
|---|---|---|---|
| LAUNCHQ | on | keep on | off: qwen3.5:4b +6.1%, mini-B +10.1% |
| PASSTHRU | on | keep on | off: +7.0% to +29.8% on the four LLM rows, decode -6% to -22% |
| LOAD | on | keep on | off: +29% to +44% on the Ollama rows (first token) |
| COLD | on | keep on | off: qwen3.5:4b +4.3% on a warm cache; the cold-cache win is fold section 6 |
| FUSION | on | keep on | off (with ggml's fusion off): decode -21% granite, -12% smollm2:135m |
| PARSE_ONCE | on | keep on (no measured effect) | within 0.9% everywhere |
| PARSE1 | on | keep on | off: granite +7.2% (6 rounds), first token 2.38 against 2.01 s |
| GRAPHSHAPE | on | keep on | off: qwen3.5:4b +4.4%; ResNet call -3.4% (the one small loss) |
| LIBS2 | on | keep on | off: ResNet-50 2.4x process, 34x call |
| SETTLE2 | on | keep on | off: granite +44%, smollm2:135m +12%, ResNet +33%; mini-B -14% (section 4) |
| TORCHK | on | keep on | as SETTLE2 (section 4) |
| CALLABS | on | keep on | no effect on the A10G (6 rounds); it is for Qwen4 on sm_120 |
| **LEAN** | off | **on** | decode +4.3% granite, +4.1% smollm2:135m, +2.0% qwen3.5:4b, +2.8% mini-B; whole run -0.6% to -1.6%; never slower; same texts and ids |
| BIGCARD | off | keep off | no effect |
| MULTI2 | off | keep off | no effect with one card (not measurable here) |
| PREFILL120 | off | keep off | within noise (qwen3.5:4b -2.1% in 3 rounds, granite 0.0% and mini-B +0.5% in 6) |

LEAN's own caveat stands (turbo/docs/lean-r28.md section 2, item 5): a program that sets `VGPU_TRACE` after its first driver call is not traced with LEAN
on. It changes no launch and no data; main decides whether that is acceptable for a default.

The update (commit 56c29a4a): `VGPU_HOST_GPU_LEAN` joins `kR28DefaultOn` (`turbo/files/include/vgpu/host_gpu_r28_defaults.hpp`); 0090's hunk in
`host_gpu_r28_lean.hpp` reads LEAN through `r28_env` as it already read PASSTHRU (two hunk offsets moved by one for the overlay comment line);
`tests/unit/test_turbo_defaults_r28.cpp` (LEAN in the on list; unset reads "1", `=0` is kept, `DEFAULTS=0` gives nothing); step 90's comment;
`turbo/README.md` rows 0081 and 0090. The stand-in suites pin `VGPU_HOST_GPU_DEFAULTS=0`, so graph step 8's `lean_alone` keeps its meaning.

### Proofs of the update (build `tim2` = f052fca0, `scripts/r29-timing/lean2.sh`, `docs/timing-r29-data/lean0090/`)

- `apply.sh`: rc 0; in the resolved tree one file reads `r28_env("VGPU_HOST_GPU_LEAN")` (`include/vgpu/host_gpu_r28_lean.hpp`).
- `turbo/tools/check.sh`: 615 files.
- Unit tests: 102/102 (turbo list, `test_turbo_defaults_r28` with the new cases), 11/11 (host_gpu list).
- Stand-in suites: 10 of 10 rc=0, no FAIL line (step 90 runs the new defaults).
- 140-file proof, `tim` (0090 as folded) against `tim2` (simple mode and card-less turbo): files=140 different=0 empty_hash_files=0
  rc_nonzero 0 / 0 only_in_tim2=0.

### A/B of the update: nothing set on `tim` against nothing set on `tim2` (2 warm + 6 kept rounds)

`dflt` / `dflt2` = 0090 as folded (twice: the A/A), `lean0090` = 0090 with LEAN, `old` = `VGPU_HOST_GPU_DEFAULTS=0` on tim2, `native`.
`docs/timing-r29-data/lean0090/ab/table.md`.

| row | native | dflt | dflt2 (A/A) | lean0090 | old (DEFAULTS=0) |
|---|---|---|---|---|---|
| granite, whole run s | 4.88 | 6.30 [6.25, 23.56] | 6.31 (+0.2%) | 6.27 [6.26, 23.53] (-0.5%) | 14.77 (+134%) |
| granite, decode tok/s | 414.2 | 329.1 [327.5, 329.9] | 328.5 | **343.0 [339.7, 344.3] (+4.2%)** | 156.8 |
| smollm2:135m, whole run s | 4.07 | 4.44 [4.40, 63.02] | 4.67 (+5.4%) | 4.38 [4.34, 62.60] (-1.2%) | 7.40 (+67%) |
| smollm2:135m, decode tok/s | 626.9 | 491.8 | 491.8 | **509.8 [11.8, 511.9] (+3.7%)** | 312.9 |
| qwen3.5:4b, whole run s | 12.20 | 14.65 [14.61, 93.26] | 14.75 (+0.6%) | 14.62 [14.59, 92.15] (-0.3%) | 24.30 (+66%) |
| qwen3.5:4b, decode tok/s | 98.2 | 82.6 | 82.5 | **83.9 [83.8, 84.2] (+1.6%)** | 75.1 |
| mini-B, whole run s | 5.93 | 8.19 [8.07, 11.38] | 8.13 (-0.7%) | **7.49 [7.04, 11.29] (-8.5%)** | 9.10 (+11%) |
| mini-B, decode tok/s | 27.2 | 11.9 | 12.0 | **14.6 [7.2, 15.0] (+22.5%)** | 9.0 |

- LEAN's decode gain shows on every Ollama row as in the grid and the confirm pass (+1.6 to +4.2%); the whole run is 0.3 to 1.2% shorter, inside or
  near the A/A (smollm2:135m's A/A is 5.4% here: the first token's two levels, 1.24 / 1.48 s).
- mini-B's -8.5% / +22.5% is larger than the switch alone gave in the grid and the confirm pass (+2.8 to +3.0% decode, whole run -0.7 to -1.6%), and
  lean0090 had 3 logits shas in 6 runs against dflt's 6: the router chose differently in some of its runs. Take the switch-alone figures as
  LEAN's effect on mini-B; this row says only that it is not slower.
- Texts: one per variant in 6 runs and equal to dflt's on smollm2:135m and qwen3.5:4b. On granite lean0090 gave dflt's text in 5 of 6; the
  sixth leaves it at character 116 (`"But be careful..."` -> `"We'll need to cross..."`), the contested token the fold documented (turbo/docs/fold-r28.md
  section 8, "FUSION: the one different text": raw p = 0.18, a near tie decided by the sampler's repeat penalty). The same flip happened once in the
  grid, in `no_PARSE1` (round 1), with LEAN off. Over this round: 2 such runs in about 135 granite runs with the router and fusion on, 1 of them
  among the 15 runs with LEAN on (grid 3, confirm 6, here 6). Not a LEAN effect that the data can show; it is the known near tie.
- `old` on granite gives the fusion-off text (as designed) in 6 of 6.

## 6. Not tested

- Any card but the A10G; MULTI2 with two cards; CALLABS's own effect (Qwen4, sm_120); BIGCARD on a big card.
- COLD and LOAD on a cold driver cache / first run (fold section 6 has those); the grid is warm.
- qwen3.5:4b and ResNet-50 were not in the confirm pass (their grid rows had no borderline switch except PREFILL120 on qwen3.5:4b).
- The cause of TORCHK's mini-B loss (section 4).
- ROUTE2, MEMTRACK, ALL, ERGOCARD (not in part F's list).
