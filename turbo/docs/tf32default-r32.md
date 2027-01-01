# Round 32 part E: should the TF32-only exact rule be a default? (no patch)

Branch `r32-tf32default`, off origin/main 181180b5 (round 31 merged). The question (ROUND32.md, part E): `VGPU_HOST_GPU_LIBS_SAME_TF32` (0114,
turbo/docs/same35-r31.md) makes qwen3.5:35b-a3b native's text on the card path. Round 31 measured it only on mini-B on the RTX PRO 6000. Should it become a
0090 default (patch 0121), given that no A10G row may get more than 1% worse?

**Answer: no. It stays off and there is no patch 0121.** The steady-state rows are within noise except granite3.1-moe:1b: whole run +1.0%
(ranges do not overlap, A/A 0.1%) and first token +3% in every kept run. The first run of each Ollama series costs much more: granite
+5.5 s, qwen3.5:4b +9.7 s, smollm2 +3.1 s. Run totals over 7 runs are +8-12%. Main agreed to leave it off. The proofs pass with the switch on and with it off.

## 1. Rig and builds

- g5.2xlarge us-east-1 (i-0xxxxxxxxxxxxxxxx): NVIDIA A10G, driver 620.70.10, 8 vCPUs (AMD EPYC 7R32), CUDA 13.0. Ollama 0.21.0 is used for granite and
  smollm2, Ollama 0.40.21 for qwen3.5:4b, and torch 2.14.1+cu130. The rig was laid out by `scripts/r29-timing/setup.sh`.
- `m32` = origin/main 181180b5, built with `scripts/r28-passthru/build.sh` (Release, `-DVGPU_LTO=OFF`).

## 2. Decides: the A10G rows with the switch on against off (`scripts/r32-tf32default/run.sh decide`, data `tf32default-r32-data/decide/`)

`scripts/r30-fold/run.sh` runs 2 warm + 5 kept rounds per series, alternating, on vCPUs 0-7, simulated nvidia/a10g, each variant with its own route
directory. The values are medians of the 5 kept runs with [min, max]. Variants: native; dflt and dflt2 (the 0090 defaults, switch off: the A/A pair);
old (`VGPU_HOST_GPU_DEFAULTS=0`, the control); tf32 (`VGPU_HOST_GPU_LIBS_SAME_TF32=1` over the defaults). Full table: `decide/table.md`.

| row | metric | native | dflt | dflt2 (A/A) | old (DEFAULTS=0) | tf32 | tf32 vs dflt |
|---|---|---|---|---|---|---|---|
| granite | whole s | 4.85 | 6.20 [6.17, 6.20] | 6.20 [6.18, 6.22] | 10.53 | 6.26 [6.25, 6.98] | **+1.0%** |
| granite | first token s | 1.52 | 2.01 | 2.01 | 3.70 | 2.07 | **+3%** |
| granite | decode tok/s | 414.8 | 350.5 | 350.8 | 160.8 | 351.0 | +0.1% |
| smollm2-135m | whole s | 4.10 | 4.34 [4.33, 4.58] | 4.33 | 7.34 | 4.32 [4.30, 4.56] | -0.6% |
| smollm2-135m | decode tok/s | 627.5 | 511.2 | 512.3 | 313.5 | 511.7 | +0.1% |
| qwen35-4b | whole s | 12.12 | 13.73 [13.66, 13.95] | 13.73 | 23.30 | 13.72 [13.64, 13.92] | -0.1% |
| qwen35-4b | decode tok/s | 98.3 | 87.0 | 87.2 | 76.1 | 87.3 | +0.4% |
| mini-B | whole s | 5.91 | 6.97 [6.87, 7.48] | 6.88 [6.48, 7.47] | 9.64 | 6.88 [6.83, 7.49] | -1.3% (A/A -1.3%) |
| mini-B | decode tok/s | 27.4 | 15.5 | 15.6 | 8.7 | 15.5 | -0.2% |
| mini-h2048 | whole s | 5.42 | 5.70 [5.29, 6.23] | 5.76 | 6.68 | 5.71 [5.67, 6.21] | +0.1% |
| mini-h2048 | decode tok/s | 52.1 | 25.7 | 25.8 | 20.2 | 25.7 | -0.1% |
| resnet50-plain | process s | 2.44 | 2.56 | 2.53 | 6.22 | 2.54 | -0.6% |
| resnet50-plain | median call ms | 4.8 | 11.5 | 11.2 | 640.4 | 11.6 | +0.5% (A/A -2.4%) |

The first run of each series (round -2, empty route directory), and the total over all 7 runs:

| row | dflt first run s | tf32 first run s | total 7 runs, tf32 vs dflt (dflt2 vs dflt) |
|---|---:|---:|---|
| granite | 8.37 | 13.90 | +12.0% (+0.1%) |
| qwen35-4b | 17.15 | 26.85 | +9.7% (-0.6%) |
| smollm2-135m | 6.32 | 9.39 | +8.0% (-0.2%) |
| mini-B / mini-h2048 / resnet50 | | | -14.1% (-14.0%) / -0.3% (+1.2%) / -0.4% (-0.8%) |

Verify error per timed row against native:
- mini-B: dflt and dflt2 1.40e-3, old 1.17e-3, tf32 1.17e-3. The ids match native in every variant.
- mini-h2048: dflt 1.26e-2, dflt2 1.23e-2, old 1.14e-2, tf32 1.26e-2. The ids match native in every variant.
- resnet50: dflt, dflt2 and tf32 2.23e-5; old 1.88e-4.
- Ollama: every turbo variant gives dflt's text 5 of 5 times (old on granite excepted, as in round 31). smollm2 differs from native in every turbo
  variant, as in earlier rounds.

Why granite pays: in one logged run of each (`count/`, `VGPU_HOST_GPU_LOG=1`, 64 tokens), granite sent 506 cuBLAS calls to the card with the switch
and 478 without. smollm2 sent 4,528 and 4,527.
- The forced calls are Ollama's `cublasSgemm` in TF32 math. Under the switch they skip the old way while the card's driver starts and the library
  loads (0114 gives them LIBS_SAME's treatment), so they wait for it on the calling thread. Each request starts a fresh server, so every first token
  pays that wait (+60 ms on granite), and the series' first run pays the library's first load and its kernel set-up.
- qwen3.5:4b on Ollama 0.40 logged no host_gpu lines in either run (its runner's stderr does not reach the serve log), so its count is unknown. Its
  first-run cost (+9.7 s) shows the switch acts there too.
- The torch rows make no f32 product in TF32 math and are unchanged, as round 31 found for mini-B.

Cuts for part B: in these ab26 mini-B runs the card's cuBLAS loaded under the 0090 defaults (`host_gpu_libs: on=1 loaded=1 ... cublas=11083/824/0`
in dflt's round 0). Round 31's `loaded=0 why=cublasCreate failed` did not reproduce on this rig.

## 3. Proofs (build m32, `scripts/r32-tf32default/proofs_onoff.sh m32`, data `tf32default-r32-data/onoff/`)

The two passes below are the same build. "On" means `VGPU_HOST_GPU_LIBS_SAME_TF32=1` was exported to every test; "off" means it was unset.

| proof | off | on |
|---|---|---|
| unit tests, turbo workflow list (`scripts/r28-fold/checks.sh u`) | 123/123 passed | 123/123 passed |
| unit tests, host_gpu list | 11/11 passed | 11/11 passed |
| stand-in suites (`scripts/ci/standin-suites.sh`, 16 suites incl. warm-exit step 6) | 16 ok, 0 failed | 16 ok, 0 failed |

- 140-file proof (`scripts/r6prove/prove.sh`, no card), the build with the switch unset against the same build with it =1: files=140 different=0
  with the other switches unset, and files=140 different=0 under `VGPU_HOST_GPU_DEFAULTS=0`. No rc non-zero and no empty hash file in either.
- `turbo/tools/check.sh` was not re-run: this branch adds no overlay change (scripts and this doc only), so its layer is main's.
- Patch 0121's stand-in step (warm-exit step 7: the default forces the two TF32 products, and `=0` or `DEFAULTS=0` does not) was written but not
  committed or run, because the default did not change.

## 4. Recommendation and open items

- `VGPU_HOST_GPU_LIBS_SAME_TF32`: **leave it off by default** (main agreed). It fails the 1% rule on granite (first token +3%, whole run at
  +1.0%), and it adds 3-10 s to the first run of every Ollama model that makes TF32 products. Programs that need the 35b's native text can still set it.
- Open item (not tried, on main's word): a narrower force for this class. Keep "no minimum work" and "no measured rule", but let a TF32 product take
  the old way while the driver starts and the library warms, as the default does. That would likely remove granite's per-request +60 ms and most of
  the first-run cost. Whether the 35b then stays bit for bit native would need the RTX rig (its 78 calls would then go the old way during the
  driver's start).
- Not tested: the RTX PRO 6000 and L4 rows, qwen3.5:35b-a3b on the A10G (it does not fit), and PyTorch with `allow_tf32=True`.
