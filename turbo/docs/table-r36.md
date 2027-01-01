# Round 36 part P: the standard table on merged code, A10G (complete) and RTX 3080 Ti (partial)

Branch `r36-table`. No patch. Scripts: `scripts/r36-table/`. Data: `docs/table-r36-data/` (records per card, no logs); the page's rows, in
`docs/retime-r35-data/web.tsv`'s format, are in **`docs/table-r36-data/web.tsv`**; every median with its range is in `<card>/full.tsv`.

## 1. Summary

- **A10G: no row's median loses to DEFAULTS=0**, on main 5b92e55dc (patch 0155 included). No launch failed and no image was refused in any row
  that reports counts, so the FIRSTFWD cut of patch 0155 works on driver 620 (`cut_refused=0 cut_fallback=0`).
- **The RTX PRO 6000's qwen3.5:4b decode loss (-6.1%, turbo/docs/retime-r35.md) comes, on the 3080 Ti, from running without GRAPHPRED** (patch 0148), which
  became a default after that table's build. With GRAPHPRED=0 a loss comes back (-3.8% tok/s); with today's defaults decode is 7.4% faster than
  DEFAULTS=0. That it is the same cause on the RTX PRO 6000 is inferred here: this part did not re-time that card. No patch 0157 was needed.
- **Open:** a CPU trial cannot stop inside a kernel launch, so an under-priced first launch still costs up to 0.4 s in some 3080 Ti runs (section 4).
- **The 3080 Ti table is partial**: only qwen3.5:4b has its 5 kept rounds. CI jobs held the machine; overlapped runs were discarded (section 5).

## 2. Machines and method

| card | machine | CPU (runs pinned to all threads) | simulated profile | driver | build |
|---|---|---|---|---|---|
| A10G (sm_86, 24 GB) | g5.2xlarge, us-east-1 | EPYC 7R32, 8 vCPUs | nvidia/a10g | 620.70.10 | main 5b92e55dc |
| RTX 3080 Ti (sm_86, 12 GB) | server1 | Ryzen 9 5900X, 24 threads | nvidia/rtx3080ti | 595.99.02 | main b5ac3f111; torch rows also r36-keepwalk 376a7d497, whose code equals 5b92e55dc |

Release builds without LTO, CUDA 13.0, torch 2.14.1+cu130, Ollama 0.21 (granite, smollm2) and 0.40.21 (qwen3.5:4b, llama3.1:8b).

Variants: `native` (no simulator), `dflt` and `dflt2` (nothing set; the A/A pair), `d0` (`VGPU_HOST_GPU_DEFAULTS=0`), `cpu` (turbo with no card). 2 warm
rounds, 5 kept, order rotated and reversed per round. Requests and metrics are turbo/docs/retime-r35.md's: Ollama decode and prefill come from the warm
step, whole s is the first request from a fresh server, programs are the process's wall time. The Ollama 0.40 rows run with `ROUTE_DIR=off`.

- Torch rows: `dflt`, `dflt2` and `d0` keep one route directory per variant over the rounds. `first` and `first2` get a new directory every run.
- resnet50: median of 5 calls after a first one. **Earlier tables ran it with `ROUTE_DIR=off`**; `first` is the closest match.
- `d0` for granite and smollm2 also sets `GGML_CUDA_DISABLE_FUSION=1`, as in every table since round 28.
- Every run waited for a 1-minute load below 3. On server1 it also needed no CI job; a run that a CI job overlapped was discarded and repeated.

## 3. A10G

Medians of 5 kept runs [min, max]. "% of real": tok/s turbo / real; time real / turbo.

| row | metric | native | dflt | % of real | A/A dflt2 | DEFAULTS=0 | CPU-only |
|---|---|---:|---:|---:|---:|---:|---:|
| llama3.1:8b | decode tok/s | 92.3 | 83.7 [83.6, 84.1] | 90.7 | 83.7 | 14.2 [14.1, 15.9] | 0.041 |
| llama3.1:8b | prefill tok/s | 3889 | 1894 [1871, 1905] | 48.7 | 1893 | 1726 | 0.47 |
| llama3.1:8b | whole s | 8.60 | 10.85 [10.66, 11.29] | 79.3 | 10.94 | 15.82 | - |
| qwen3.5:4b | decode tok/s | 98.4 | 85.5 [85.0, 85.7] | 86.9 | 85.3 | 77.4 [76.9, 77.6] | 0.063 |
| qwen3.5:4b | prefill tok/s | 2464 | 1711 [1711, 1724] | 69.4 | 1717 | 878 | 0.79 |
| qwen3.5:4b | whole s | 8.38 | 10.72 [10.71, 10.79] | 78.2 | 10.73 | 16.01 | - |
| qwen3.5:4b, 1,024 tokens | decode ms/token | 10.06 | 11.59 [11.57, 11.59] | 86.8 | 11.61 | 12.65 [12.63, 12.66] | - |
| granite3.1-moe:1b | decode tok/s | 415.3 | 349.1 [348.9, 349.8] | 84.1 | 349.5 | 159.7 | not run |
| granite3.1-moe:1b | prefill tok/s | 14533 | 7137 [7056, 7251] | 49.1 | 7153 | 3350 | not run |
| granite3.1-moe:1b | whole s | 4.87 | 6.11 [6.05, 6.16] | 79.7 | 6.10 | 10.61 | not run |
| smollm2:135m | decode tok/s | 629.1 | 510.9 [509.0, 512.7] | 81.2 | 508.9 | 311.9 | 13.5 |
| smollm2:135m | prefill tok/s | 31532 | 16982 [16488, 17190] | 53.9 | 17025 | 3970 | 134 |
| mini-B | decode tok/s | 26.3 | 16.0 [15.8, 16.2] | 60.8 | 16.1 | 8.1 [6.5, 8.2] | 8.4 |
| mini-B | prefill tok/s | 214 | 260 [255, 261] | 121.5 | 276 | 79.4 | 55.5 |
| mini-B | whole s | 6.10 | 6.90 [6.50, 6.91] | 88.5 | 6.87 | 10.11 | 10.09 |
| mini-h2048 | decode tok/s | 49.6 | 27.2 [14.1, 27.3] | 54.8 | 27.0 | 19.5 [18.0, 20.1] | 20.2 |
| mini-h2048 | prefill tok/s | 123 | 138 [90, 139] | 112.1 | 137 | 39.8 | 72.8 |
| mini-h2048 | whole s | 5.58 | 5.79 [5.33, 6.39] | 96.4 | 5.74 | 7.06 | 5.99 |
| resnet50 | ms per call | 10.86 | 14.28 [13.76, 14.43] | 76.1 | 14.33 | 619.9 [616.5, 625.8] | 616.1 |
| resnet50 | whole s | 2.65 | 2.72 [2.70, 2.75] | 97.3 | 2.72 | 6.12 | 5.74 |
| sgemm 4096 x5 | wall s | 0.641 | 0.641 [0.639, 1.529] | 99.9 | 0.644 | 0.650 | 3.99 |
| vadd 64M x10 | wall s | 1.048 | 1.020 [1.006, 1.065] | 102.8 | 1.055 | 1.093 | 4.58 |

CPU-only: one run per row, the mini rows 3 kept. Ollama 0.40: one first request with 8 new tokens. granite's was left out, as in round 35.

**First run against a kept route directory** (torch rows, medians of 5):

| row | metric | first [range] | first2 | kept (dflt) | launches on the card: first / kept |
|---|---|---:|---:|---:|---|
| mini-B | decode tok/s | 9.50 [8.75, 9.55] | 8.96 | 15.97 | 30,006-30,133 / 62,438 of 62,438 |
| mini-B | whole s | 9.99 [9.62, 10.23] | 10.18 | 6.90 | |
| mini-h2048 | decode tok/s | 20.98 [20.96, 21.23] | 21.15 | 27.2 | 0 / 19,786 of 19,786 once settled |
| mini-h2048 | whole s | 6.33 [6.30, 6.37] | 6.29 | 5.79 | |
| resnet50 | ms per call | 14.26 [14.15, 14.37] | 14.46 | 14.28 | 404 / 404 of 404 |

**mini-h2048 needs four runs to settle.** Decode per run with the kept directory, dflt (dflt2 the same within 3%): 21.4, 26.3, **14.1**, **21.7**, 27.3,
27.2, 27.3 tok/s. Run 3 mixes card and simulator (17,739 / 2,047 launches), run 4 stays in the simulator, and from run 5 everything is on the
card. The separate verify series went through the same sequence. Runs 3 and 4 are inside the kept 5, hence the wide range. Not investigated.

**Launch counts.** 0 failed and 0 refused in every simulated run of the torch, program and Ollama 0.40 rows. qwen3.5:4b's warm step under dflt: 244,560 on the
card, 33 in the simulator. resnet50's d0 also has its 404
launches on the card in 5 of 7 runs and is as slow in those; where its time goes was not looked at here. sgemm launches no kernel itself (cuBLAS runs on the card). Ollama 0.21 prints no counts; smollm2's CPU-only decode (13.5
tok/s against 511) shows that its kernels run on the card.

**Outputs against native.**
- mini-B and mini-h2048 (`verify-*.txt`, tie-aware, separate untimed runs): ok=10 of 10 each, dflt and d0; worst 2 ulps, no token differs.
- resnet50, all 35 simulated runs with a card: largest difference 1.3e-6 under the defaults, 2.2e-5 of the largest logit (d0: 1.9e-4); same top class.
- vadd and sgemm: hashes equal native's with the card. sgemm CPU-only uses the host's cuBLAS replacement and has its own hash, worst_rel 1.2e-6.
- llama3.1:8b, qwen3.5:4b, granite: texts equal native's in every dflt and dflt2 run. d0 differs in 4 of 7 qwen3.5:4b first requests and in all
  granite runs.
- **smollm2 cannot be judged**: native gave 7 different texts in 7 runs (23 to 256 tokens), every simulated run the same 235 tokens. Its whole-run time is
  therefore not a comparison and is not in web.tsv. Why native varies was not traced.

## 4. The qwen3.5:4b decode loss

3080 Ti, warm step, 256 tokens, 1 warm + 5 kept rounds, build b5ac3f111 (`3080ti/causal-ollama-warm.jsonl`); about 244,400 launches on the card per run, 0 failed.

| variant | ms/token, median [min, max] | CPU trial per run (`spent_s`) |
|---|---|---|
| DEFAULTS=0 | 7.520 [7.474, 7.526] | 0.21-0.52 s |
| defaults | 7.004 [6.968, 8.207] | 0.06-0.37 s |
| defaults, GRAPHPRED=0 | **7.813** [7.763, 7.818] | 0.27-0.28 s |
| defaults, GRAPHBOUND_FLOOR_S=0.05 | 7.030 [6.996, 7.773] | 0.05-0.26 s |
| defaults, one kept route directory | 6.644 [6.616, 6.743] | 0 |

- The router tries the CPU for a moment during the decode. The decode time minus `spent_s` is about the same in every defaults run (6.7-6.8 ms/token in
  the main table's runs), so the trial's length decides the row.
- GRAPHPRED cuts the trial at the first launch without a price. Without it the trial runs to GRAPHBOUND's 0.25 s floor.
- The RTX PRO 6000 was timed on f46778bad, before GRAPHPRED was a default. Its round 35 records show the same pattern (decode minus `spent_s`: 5.88-5.94
  ms/token). That fits this cause but was not re-timed here.
- With the route directory kept, as a user's runs have it, there was no trial after the first run, and decode was 13% faster than DEFAULTS=0 (tok/s).

**Open item: the trial cannot be interrupted inside a launch.** 2 of the 5 kept defaults runs were slower (8.207 and 7.520). In the slow run logged per
launch, the trial's first launch (rms_norm_f32) was priced at 0.0002 s and the next one started 0.231 s later; no check can stop the trial in
between, and a lower floor does not help. In a normal run the first launch (quantize_q8_1) also took far longer than its price: 0.055 s against 0.00006 s.
The likely cause is copying card memory back to the host: over 12 runs the process's copy-back time minus `spent_s` stays at 0.348-0.370 s while
`spent_s` goes from 0.061 to 0.381 s. This is inferred from process totals. Lines and environment of both runs:
`docs/table-r36-data/slowtrial/slowtrial.md` (used by part L). On the A10G no trial opened in any of 28 defaults runs with 256 tokens or fewer.

## 5. RTX 3080 Ti (partial)

qwen3.5:4b, 5 kept rounds, build b5ac3f111:

| metric | native | dflt [range] | % of real | A/A dflt2 | DEFAULTS=0 |
|---|---:|---:|---:|---:|---:|
| decode tok/s | 169.7 | 145.8 [123.8, 146.2] | 85.9 | 145.6 | 133.2 |
| prefill tok/s | 3625 | 2156 [2101, 2189] | 59.5 | 2136 | 1142 |
| whole s | 6.36 | 7.63 [7.60, 8.57] | 83.2 | 7.74 | 10.99 |

Texts equal native's in every dflt and dflt2 run; d0 differs in 2 of 7 first requests.

**Not enough rounds, not for the page:** llama3.1:8b has one kept round of dflt and dflt2 and two of native and d0. Decode tok/s: native 143.2 and 143.7,
dflt 118.6, dflt2 119.1, d0 108.0 and 107.1.

**mini-B, one round only, every run a first run with a new route directory** (`3080ti/torch-mini-B.jsonl`). It shows the image refusal and its fix, not a timing:

| build | setting | decode tok/s | on the card / in the simulator | failed loads |
|---|---|---:|---|---:|
| - | native | 37.9 | - | - |
| b5ac3f111 | defaults, as merged in round 35 | 13.1 | 0 / 62,438 | 36 |
| b5ac3f111 | FIRSTFWD=0 | 9.6 | 18 / 62,420 | 0 |
| b5ac3f111 | DEFAULTS=0 | 13.2 | 0 / 62,438 | 0 |
| 5b92e55dc's code (patch 0155) | defaults, 4 runs | 12.2-12.6 | 9,781-12,633 / rest | 0 |

Part S timed mini-B with the fix on this card, later runs included: turbo/docs/cutload-r36.md section 3.

Not run on this card: granite, smollm2, vadd, sgemm (one smoke run each only), mini-h2048, resnet50, the 1,024-token decode, CPU-only.

## 6. Not tested

- The RTX PRO 6000 (this part had none), L4, L40S, T4 on this build.
- qwen3.5:35b-a3b and Qwen4 (too large for both cards).
- `VGPU_HOST_GPU_CONVHOT` (patch 0153, turbo/docs/resnet-r36.md): merged into the PR branch after these builds, so the resnet50 row is without it.
- Why mini-h2048's route takes four runs to settle, and why native smollm2 varies.
