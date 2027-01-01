# Round 34 part R: per-program AMD routing (the gate decides from the run's own record); the gate is AMD=1's default

Branch `r34-amdroute` off origin/r34-pr 2fcfdb396. File-only (no patch; number 0138 is unused): `turbo/files/include/vgpu/amdcard_r34_route.hpp`
(new: the record and the plan, no card), `amd/src/amdcard_r33_delta.inc` and `amd/src/amdcard_r30.inc` (the card side), `vgpu/amdcard_r33.hpp`
(`route_on`), `vgpu/host_gpu_r28_defaults.hpp` (0090's defaults list). Built and unit-tested on an AWS c7i.4xlarge (ROCm 7.2.0 compiler, no card).
Timed rows on a RunPod **MI350X** (gfx950, ROCm 7.2.4, EPYC 9755 limited to 27 CPUs, `VGPU_THREADS=32`, image rocm/dev-ubuntu-24.04:7.2.4-complete);
RunPod had no MI300X. About 25 min of pod time; the pod built the same source package itself. Scripts: `scripts/r34-amdroute/`. Data: `docs/amdroute-r34-data/`.

## Answer

* Part G's gate (`VGPU_HOST_GPU_AMD_GATE`) decides per launch. rbgemm2048 makes three 17-GFLOP launches, each about 0.17-0.20 s in the
  simulator, so each one falls below the 0.25 s start and none goes to the card. The program takes 0.69 s in the simulator; the card does it in 0.36 s.
  gemm1024 (the tiled kernel, 3 launches of about 0.1 s) has the same problem: 0.32 s against 0.25 s on the card.
* **`VGPU_HOST_GPU_AMD_ROUTE`** gives the gate a per-program record (`<route dir>/<16 hex>.amd`). The route directory follows r27's rules:
  `VGPU_HOST_GPU_ROUTE_DIR`, else `$XDG_CACHE_HOME/pantheonsim/route`, else `~/.cache/pantheonsim/route`, and `off` keeps nothing. The record is keyed by
  the command line and the simulated processor. It holds one line per kernel shape (name, grid, block, GEMM work):
  * the launches the last run made of that shape;
  * the simulator's seconds per launch: measured, else the gate's estimate;
  * the card's seconds per launch: measured from after the start to the last byte back, module loads included; else the gate's estimate;
  * the measured start.
* On the next run, if the shapes where the card is faster gain more in total (launches x (simulator - card)) than the start costs, those shapes go to
  the card from their first launch. A shape measured on both sides where the card was not faster stays in the simulator. Anything else (a shape the
  record lacks, or a program the record says does not pay) is part G's per-launch gate, unchanged.
* The record is advice, never code:
  * it is versioned, and a line that does not parse makes the whole file ignored;
  * every number is checked: finite, not negative, below 1e6 s, and -1 is the only "unknown";
  * it holds at most 4096 shapes;
  * it is written to a temporary file and renamed;
  * it is not written under `VGPU_HOST_GPU_AMD_VERIFY`.
* **Defaults:** `VGPU_HOST_GPU_AMD_GATE`, `_GATE_FLOPS` and `_ROUTE` are now on when not set whenever `VGPU_HOST_GPU_AMD=1` (0090's
  `kR29DefaultWith`, like part G's `AMD_DELTA`). With a trained record (the rows' 2 warm runs), `amd_def` (AMD=1 alone) ties with the best of the
  simulator, part G's every-launch-to-the-card default, and part G's gate on every row, within the A/A noise:
  * rbgemm2048 is 1.92x faster than the gate (0.359 s against 0.691 s);
  * gemm1024 is 1.30x faster than the gate (0.248 s against 0.322 s);
  * the ten small programs are 1.8x-13x faster than part G's default `amd_nogate`, which sent every launch to the card.
* `VGPU_HOST_GPU_AMD_GATE=0`, `_ROUTE=0` or `VGPU_HOST_GPU_DEFAULTS=0` each turns its part back off. `VGPU_HOST_GPU_AMD` itself stays off.
* The first run of a program with no record is part G's gate (row `amd_gate`). rbgemm2048 and gemm1024 lose there until the record exists: one run.

## Rows (MI350X, seconds, median (min-max) of 5 kept runs after 2 warm, 7 runs per row, rows interleaved per run; `rows.tsv`)

* `sim_turbo`, `sim_turbo_aa` (A/A) and `turbo_d0` (`VGPU_HOST_GPU_DEFAULTS=0`): card-less turbo.
* `amd_nogate`: `VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_AMD_GATE=0`, which is part G's AMD=1 default (delta copies, every launch to the card).
* `amd_gate`: `VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_AMD_ROUTE=0`, which is part G's gate. It is also what a first run with no record does.
* `amd_def`: `VGPU_HOST_GPU_AMD=1` alone. That means delta, gate and route, with the record in its own directory, trained by the 2 warm runs.
* `amd_def_aa`: the same with a second record directory (the A/A of the new default).
* `amd_d0`: `VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_DEFAULTS=0`, the control (round 32's write-through).
* Every other row runs with `VGPU_HOST_GPU_ROUTE_DIR=off`.

| program | native | sim_turbo | sim_turbo_aa | turbo_d0 | amd_nogate | amd_gate | amd_def | amd_def_aa | amd_d0 | best other / amd_def | amd_nogate / amd_def | amd_gate / amd_def |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vadd64m | 0.353 (0.347-0.361) | 0.620 (0.599-0.634) | 0.620 (0.593-0.628) | 0.617 (0.594-0.619) | 0.625 (0.621-0.639) | 0.622 (0.617-0.628) | 0.625 (0.618-0.627) | 0.628 (0.620-0.638) | 1.269 (1.259-1.283) | 0.99x | 1.00x | 1.00x |
| gemm1024 | 0.258 (0.245-0.281) | 0.322 (0.320-0.330) | 0.322 (0.310-0.325) | 0.320 (0.317-0.325) | 0.246 (0.240-0.257) | 0.322 (0.322-0.327) | 0.248 (0.245-0.251) | 0.247 (0.243-0.254) | 0.266 (0.262-0.268) | 0.99x | 0.99x | 1.30x |
| gemm2048 | 0.259 (0.247-0.276) | 2.186 (2.171-2.215) | 2.166 (2.112-2.192) | 2.177 (2.163-2.210) | 0.272 (0.268-0.286) | 0.280 (0.271-0.308) | 0.275 (0.271-0.291) | 0.273 (0.270-0.281) | 0.297 (0.288-0.304) | 0.99x | 0.99x | 1.02x |
| gemm4096 | 0.311 (0.303-0.316) | 17.184 (16.905-17.572) | 17.145 (16.800-17.402) | 16.902 (16.744-17.141) | 0.383 (0.379-0.386) | 0.381 (0.373-0.382) | 0.384 (0.381-0.392) | 0.379 (0.373-0.386) | 0.458 (0.454-0.460) | 0.99x | 1.00x | 0.99x |
| rbgemm1024 | 0.316 (0.299-0.325) | 0.137 (0.136-0.141) | 0.144 (0.134-0.155) | 0.137 (0.136-0.159) | 0.335 (0.333-0.339) | 0.143 (0.135-0.149) | 0.143 (0.141-0.145) | 0.149 (0.137-0.151) | 0.430 (0.430-0.435) | 0.96x | 2.34x | 1.00x |
| rbgemm2048 | 0.313 (0.304-0.325) | 0.681 (0.674-0.686) | 0.681 (0.677-0.700) | 0.707 (0.681-0.769) | 0.355 (0.351-0.367) | 0.691 (0.686-0.704) | 0.359 (0.358-0.360) | 0.358 (0.354-0.363) | 0.466 (0.459-0.474) | 0.99x | 0.99x | 1.92x |
| rbgemm4096 | 0.343 (0.337-0.345) | 2.327 (2.299-2.443) | 2.359 (2.341-2.420) | 2.386 (2.305-2.422) | 0.443 (0.439-0.454) | 0.446 (0.442-0.454) | 0.443 (0.438-0.451) | 0.447 (0.442-0.460) | 0.607 (0.600-0.618) | 1.00x | 1.00x | 1.01x |
| vadd | 0.260 (0.251-0.284) | 0.148 (0.146-0.153) | 0.149 (0.143-0.154) | 0.145 (0.141-0.152) | 0.268 (0.264-0.274) | 0.151 (0.149-0.152) | 0.146 (0.145-0.151) | 0.147 (0.144-0.166) | 0.478 (0.473-0.481) | 1.01x | 1.84x | 1.03x |
| gemm512 | 0.247 (0.233-0.272) | 0.096 (0.092-0.101) | 0.094 (0.091-0.099) | 0.094 (0.090-0.098) | 0.238 (0.235-0.253) | 0.095 (0.093-0.112) | 0.093 (0.093-0.096) | 0.094 (0.094-0.098) | 0.239 (0.236-0.244) | 1.02x | 2.56x | 1.02x |
| rbgemm512 | 0.299 (0.291-0.324) | 0.080 (0.078-0.081) | 0.079 (0.076-0.080) | 0.077 (0.076-0.079) | 0.331 (0.323-0.338) | 0.081 (0.080-0.086) | 0.079 (0.078-0.083) | 0.083 (0.076-0.084) | 0.417 (0.412-0.418) | 1.01x | 4.19x | 1.03x |
| stencil | 0.268 (0.261-0.288) | 0.021 (0.020-0.022) | 0.019 (0.018-0.022) | 0.019 (0.017-0.021) | 0.247 (0.243-0.251) | 0.022 (0.020-0.025) | 0.020 (0.018-0.021) | 0.019 (0.017-0.023) | 0.248 (0.237-0.250) | 1.05x | 12.35x | 1.10x |
| softmax | 0.267 (0.253-0.275) | 0.052 (0.048-0.061) | 0.049 (0.046-0.057) | 0.048 (0.046-0.050) | 0.248 (0.244-0.253) | 0.051 (0.048-0.056) | 0.049 (0.047-0.056) | 0.053 (0.049-0.055) | 0.248 (0.244-0.258) | 1.04x | 5.06x | 1.04x |
| rope_fast | 0.247 (0.245-0.281) | 0.031 (0.030-0.034) | 0.029 (0.028-0.032) | 0.028 (0.027-0.029) | 0.251 (0.245-0.257) | 0.030 (0.030-0.038) | 0.029 (0.028-0.032) | 0.027 (0.027-0.028) | 0.262 (0.259-0.275) | 1.03x | 8.66x | 1.03x |
| kernel_sums | 0.252 (0.229-0.260) | 0.021 (0.019-0.021) | 0.017 (0.017-0.022) | 0.019 (0.015-0.019) | 0.224 (0.220-0.229) | 0.018 (0.016-0.019) | 0.017 (0.016-0.020) | 0.018 (0.016-0.019) | 0.236 (0.236-0.243) | 1.06x | 13.18x | 1.06x |
| gelu_tanh | 0.246 (0.242-0.254) | 0.031 (0.030-0.033) | 0.029 (0.028-0.030) | 0.029 (0.028-0.033) | 0.244 (0.240-0.247) | 0.034 (0.030-0.035) | 0.031 (0.031-0.033) | 0.033 (0.030-0.038) | 0.259 (0.250-0.264) | 1.00x | 7.87x | 1.10x |
| delta_test | 0.301 (0.288-0.305) | 0.120 (0.114-0.123) | 0.112 (0.108-0.116) | 0.122 (0.112-0.126) | 0.331 (0.325-0.339) | 0.116 (0.112-0.126) | 0.111 (0.108-0.119) | 0.110 (0.107-0.112) | 0.386 (0.381-0.393) | 1.05x | 2.98x | 1.05x |

"best other" is the fastest of `sim_turbo`, `amd_nogate` and `amd_gate`. Every ratio from 0.96x to 1.00x is inside the row's A/A spread:
* rbgemm1024: `amd_def` 0.143 against `sim_turbo` 0.137, `sim_turbo_aa` 0.144 and `amd_def_aa` 0.149;
* vadd64m: 0.625 against 0.620 and 0.628.

`amd_d0` reproduces part G's write-through on every row (for example vadd64m 1.269, rbgemm4096 0.607), and `turbo_d0` ties with the simulator.

What the trained record decided (summary `route:` fields in `rows.tsv`, the last kept run):
* **The program pays the start; every launch goes to the card:**

  | program | gain | launches |
  | --- | --- | --- |
  | rbgemm2048 | 0.46 s | 3 |
  | gemm1024 | 0.22 s | 3 |
  | gemm2048 | 1.80 s | 3 |
  | gemm4096 | 7.37 s | 3 |
  | rbgemm4096 | 3.95 s | 3 |
  | vadd64m | 1.67 s | 5 |

  Each gain is set against a measured start of 0.13-0.14 s. In rbgemm2048's record the simulator took 0.197 s a launch and the card 0.044 s.
* **Nothing goes to the card** (gain 0-0.075 s): rbgemm512/1024, gemm512, vadd, stencil, softmax, rope_fast, kernel_sums, gelu_tanh, delta_test.
* In each `amd_def` series the first warm run (no record yet) behaved as `amd_gate`, and the record took over from run 2.

## Verify error per timed row (`VGPU_HOST_GPU_AMD_VERIFY=1` under the new defaults with the trained record, default tolerance; `verify.tsv`)

Every program printed PASS.

Card launches compared, under the defaults:
* vadd64m (5 launches), gemm1024, gemm2048 and gemm4096 (3 each): 0 different.
* rbgemm2048 (now on the card): 12.6 M of 163 M words different, max_rel 2.9e-6.
* rbgemm4096: 50.3 M of 276 M words different, max_rel 1.4e-6.

The rbgemm values match part G's verify table (2.9e-6 / 1.4e-6). They come from the simulator's MFMA rounding, not from the card path.

The other programs keep every launch in the simulator, so nothing is compared.

Outputs:
* Each program prints the same line on the same side (card or simulator) under every row.
* rocBLAS's `worst_rel` is the card's or the simulator's depending on where the GEMMs ran. For rbgemm2048 that is 1.01e-6 on the card and 2.39e-6 in the
  simulator. `amd_def` prints the simulator's value on its first (no record) run and the card's from then on.

## Proofs

* Unit tests (c7i):
  * `test_turbo_amdroute_r34` 5/5 (new). It covers keys, the format and 13 bad records (torn, wrong version, no or two start lines, NaN or inf,
    negative, a duplicate key, extra fields, a foreign line), merge, and plan (rbgemm 2048's three launches, one launch, the measured start,
    card-slower, and a shape that went to the card from its first launch).
  * `test_turbo_defaults_r28` 12/12 (new case `round34_amd_gate_and_route_with_amd`; part G's case now expects GATE on with AMD).
  * `test_turbo_amdcard_r33` 9/9 and `test_turbo_amdcard_r30` 9/9.
* `turbo/tools/check.sh`: 615 files.
* Stand-in card (`tools/amdcard-r33/run_stub.sh`, c7i): PASS. Every row runs with `ROUTE_DIR=off` unless it names a record directory.
  * Changed rows:
    * `amddef` (AMD=1 alone) now copies nothing (the gate keeps every small launch);
    * `nogate` (GATE=0) copies the delta row's bytes;
    * `wt` sets GATE=0.
  * New route rows:
    * `rtrain` writes one record;
    * `rused` reads it, plans the start and sends 15 launches to the card, with the delta row's bytes;
    * `rnoroute` (ROUTE=0) and `rtorn` (a record cut short) send none;
    * `rd0` (DEFAULTS=0 with a record) copies write-through's bytes.
  * Every row has the simulator's checksum.
* 140-file proof (`scripts/r6prove/prove.sh`, origin/r34-pr 2fcfdb396 against this branch, c7i, CUDA 13.0): `.d2h` + `.counters` files=140 different=0.
  No NVIDIA path reads the new names.
* No-card behaviour (c7i, rbgemm2048, AMD=1, ROCm present, no card): the record plans the start, the start fails ("no ROCm-capable device") at about
  0.016 s, and every launch runs in the simulator with the same output.

## Recommendation

* `VGPU_HOST_GPU_AMD_GATE`, `_GATE_FLOPS` and `_ROUTE`: on with `VGPU_HOST_GPU_AMD=1` (done here). No row lost against part G's default or the
  simulator once the record exists; the small programs gain 1.8x-13x over part G's default.
* `VGPU_HOST_GPU_AMD` itself: still opt-in.

## Not done / not tested

* The MI300X (gfx942): no stock again. All rows are on an MI350X.
* The first run of a program with no record keeps part G's per-launch losses: rbgemm2048 0.69 s and gemm1024 0.32 s on that one run. Prewarming a
  record or a static program-level estimate was not tried.
* A program whose shapes change from run to run under one command line: the record keeps shapes it did not see again, and those still count in the gain.
  Their advice applies only to launches of those exact shapes; it is not measured.
* The record's sizes are the host's and the card's: a record moved to another host or card would mislead the plan until one run re-measures. The key has the
  simulated processor, not the host CPU or the real card.
* Ollama-ROCm, multi-device, peer launches and host-mapped memory (unchanged from round 33).
* `run_stub.sh` in CI (still needs a CMake hook).
* The no-card c7i A/B rows of part G were not repeated. Only the rbgemm2048 smoke run above was done.
