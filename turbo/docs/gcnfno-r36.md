# Graph and spectral training steps: where the time beside the library calls goes (round 36, part V7)

Branch `r36-w7-gcnfno` off `r36-pr2`, patch `turbo/patches/0185-cardmem.patch`. One switch, `VGPU_HOST_GPU_CARDMEM`, **off by default** ("1" or "all", or
a list of its parts). Rig: g5.2xlarge (A10G, 8 vCPUs, driver 620.70.10, torch 2.14.1+cu130), profile `nvidia/a10g`. **Every turbo row below runs with
`VGPU_HOST_GPU_LIBS2_MORE=1`, with the new switch off and on alike** (it became one on r36-pr2 during this work); "defaults 0" is `VGPU_HOST_GPU_DEFAULTS=0` alone.
Scripts `scripts/r36-w7-gcnfno/`, data `docs/gcnfno-r36-data/`.

## Result

A training step's time in ms, median [min, max] of 5 kept runs after 2 warm ones, the order rotated (the tree merged with
r36-pr2 at 1d4ab8cdb: `rows-final.tsv`; the rows made on the three trees before it and on the two after it agree: `rows-first.tsv`, `rows-merged*.tsv`, `rows-last.tsv`):

| program | native | off | off, A/A | on | on, A/A | off/on | on/native | error off | error on | defaults 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| gcn_train | 3.78 [3.77, 3.78] | 7.25 [7.21, 7.37] | 7.23 [7.2, 7.31] | 4.07 [4.05, 4.08] | 4.06 [4.04, 4.09] | 1.78 | 1.08 | same | same | 1085 |
| gat_train | 2.68 [2.68, 2.68] | 4.28 [4.25, 4.38] | 4.33 [4.27, 4.36] | 3.06 [3.04, 3.08] | 3.05 [3.03, 3.06] | 1.4 | 1.14 | 5.0e-09 | 2.8e-09 | 1186 |
| fno_train | 0.9 [0.893, 0.901] | 1.28 [1.25, 1.31] | 1.3 [1.27, 1.31] | 1.18 [1.18, 1.23] | 1.19 [1.17, 1.22] | 1.08 | 1.31 | same | same | 163 |
| spectral_train | 4.12 [4.03, 4.14] | 6.01 [5.91, 6.07] | 5.96 [5.86, 5.98] | 5.78 [5.71, 5.87] | 5.75 [5.63, 5.9] | 1.04 | 1.40 | 1.5e-07 | 1.4e-07 | 764 |
| resnet18_train | 18.4 [18.4, 18.5] | 19.2 [19.2, 19.2] | 19.2 [19.2, 19.3] | 19.2 [19.2, 19.2] | 19.2 [19.2, 19.2] | 1 | 1.04 | 1.4e-01 | 1.3e-01 | 8846 |

"Error" is the largest relative difference of any loss or final tensor from native's ("same": the same bytes). resnet18_train is not deterministic
natively either; its error is not the switch's. A slow case makes fewer steps (lib36.py), so the errors of the slow "defaults 0" runs in the data mean
nothing. mini-B, decode tok/s (all runs gave native's 32 ids):

| native | off | off, A/A | on | on, A/A |
|---|---|---|---|---|
| 27.2 [26.4, 27.5] | 15.9 [15.8, 16.0] | 15.7 [15.6, 15.9] | 17.4 [17.2, 17.9] | 17.8 [17.3, 18.0] |

- `gcn_train`: 7.25 -> 4.07 ms (1.92 to 1.08 times native). Its first run, 26.3-26.8 ms with the switch off, is 4.06-4.09.
- `gat_train`: 4.28 -> 3.06 ms (1.60 to 1.14 times native), once the router has chosen the card (below).
- `fno_train`: 1.28 -> 1.18 ms (1.42 to 1.31 times native). `spectral_train`: 6.01 -> 5.78 ms (1.46 to 1.40): 4%, the ranges barely apart.
- `resnet18_train` unchanged; mini-B decodes 9 to 13% faster (the first tree: 16.5 / 16.4 off, 18.1 / 18.0 on; `minib-*.tsv`).
- granite3.1-moe:1b (Ollama, 7 fresh servers a variant): 2.90 / 2.91 off, 2.91 / 2.91 ms a token on (native 2.41), the same text in all 35 runs.

### The other 92 cases of part J5's set

Each ran twice natively, off and on, the second run kept (`cases.txt`: a first look, not rows). None failed, no error against native grew beyond what native runs differ by from
each other (below), and nothing was slower by more than 6% (sp_tocsr at 0.04 ms, equal in the rows). The largest movers and the slowest ones again as rows
(gpt_train, irfft2 and spmm_csc on that tree, the others on earlier ones):

| program | native | off | off, A/A | on | on, A/A | off/on | on/native | error off | error on | defaults 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| irfft2 | 0.065 [0.065, 0.066] | 3.49 [3.44, 3.52] | 3.48 [3.45, 3.5] | 0.229 [0.223, 0.235] | 0.226 [0.223, 0.233] | 15.2 | 3.52 | same | same | 18.5 |
| spmm_csc | 0.92 [0.918, 0.924] | 7.15 [7.03, 7.17] | 7.08 [7.01, 7.14] | 0.96 [0.949, 0.965] | 0.954 [0.951, 0.965] | 7.44 | 1.04 | 5.1e-10 | 3.8e-10 | 90.2 |
| matrix_exp | 0.799 [0.79, 0.802] | 1.68 [1.18, 1.72] | 1.68 [1.2, 1.68] | 1.18 [1.15, 1.22] | 1.15 [1.14, 1.24] | 1.42 | 1.47 | same | same | 3.26 |
| gpt_train | 10.4 [10.4, 10.4] | 14 [14, 14.1] | 13.9 [13.8, 14] | 11.1 [11, 11.1] | 11.1 [11, 11.1] | 1.26 | 1.07 | same | same | 3341 |
| convnext_tiny_train | 75.8 [75.7, 75.9] | 149 [149, 150] | 149 [149, 150] | 142 [142, 142] | 142 [142, 143] | 1.05 | 1.88 | 2.4e-07 | 2.3e-07 | 17272 |
| spmv_f64 | 0.054 [0.054, 0.054] | 0.213 [0.209, 0.219] | 0.216 [0.21, 0.219] | 0.214 [0.207, 0.219] | 0.214 [0.21, 0.222] | 0.995 | 3.96 | same | same | 3.24 |
| sp_tocsr | 0.029 [0.029, 0.029] | 0.042 [0.042, 0.045] | 0.044 [0.042, 0.044] | 0.043 [0.041, 0.045] | 0.042 [0.041, 0.045] | 0.977 | 1.48 | same | same | 0.044 |

gpt_train goes from 1.34 to 1.07 times native (about 16 fills a step); convnext_tiny_train gains 5% here, and 89.5 -> 81.3 ms
(native 75.9) on the head, where CONVPLAN is a default (`rows-last.tsv`, 2 warm + 2 kept). irfft2 (24 of 24 copies in a run) and spmm_csc (97 of 97) had every copy refused; with the switch 24 and 96 are made on the card.

Ten of the cases gave another error with the switch on than off in the sweep. Four runs each natively, off and on against one native run (`aa.txt`): all ten differ natively from run
to run, and the on runs lie in the same range as the off and native ones (squeezenet1_1_train 2.4e-03 to 3.2e-03 natively, 2.5e-03 to 4.8e-03 off, 1.8e-03 to 4.0e-03 on;
convnext_tiny_train up to 1.2e-06, 2.5e-06, 2.5e-06). resnet50_train (1.3 off, 1.4 on, against native) is part A7's
subject and was not repeated.

The 35.7 and 8.79 ms of turbo/docs/libaudit-r36.md were measured before CARDSTAY (patch 0166) became a default. That removed most of the gap: with
`VGPU_HOST_GPU_CARDSTAY=0` this base still gives 34.9-35.2 and 8.6-8.7 ms.

## Where the time went (base, CARDSTAY on)

Nothing was refused by the card and no kernel ran in the simulator beyond one launch at the start (a too small one in gcn_train). Per step of gcn_train: 93
launches, 8 cuSPARSE calls, 14 device-to-device copies. What cost time was memory going through the simulator:

1. **Copies refused.** Two of the 14 copies a step (2 MiB each) were refused on every step, because their chunks had once been kept across that first
   launch in the simulator (`Keep::kShared`). Refused, they came back to the host, were copied there and pushed again: 4 MiB each way a step.
2. **A bar that feeds itself.** A chunk a copy wrote on the card and somebody then read back was barred from the path. A refused copy reads chunks back,
   which bars them, which refuses the next copies: 36 MiB a step each way, 26.6 ms. In the rows it is every variant's first run with the switch off, and
   none of the later ones; what in the first run sets it off was not traced.
3. **Small fills.** `cudaMemset` had no path on the card. Thrust and cub fill temporaries of 4 and 8 bytes (2 a step in gcn_train, 1 in fno_train, 18 in
   gat_train, some of 35 KiB); each brought a 64 KiB chunk back and pushed it again before the next launch, after a wait for the card.
4. **Small reads** (`loss.item()`, an nnz) turned a chunk the card's alone into a shared one, which costs the next launch its fast path.
5. **Waits.** cuSPARSE and patch 0174's cuBLAS calls waited for the card before and after each call; cuDNN and cuFFT calls are queued since round 30.

What is left in fno_train and spectral_train is not memory: 62 and 84 MiB are pushed in a whole 25-step run, most of it at the start, and nothing is refused. It is
turbo's cost per launch and per library call (part U7's work); it was not profiled further here.

## The switch

| part | what it does | alone |
|---|---|---|
| `keep` | copies may use chunks the simulator kept; the chunks written lapse, as those a library writes do | gcn_train 7.23 -> 4.85 ms |
| `bar` | only a pull for a launch the simulator runs bars a chunk, not a read by the program | gcn_train's first run 26.5 -> 7.24 ms |
| `fill` | `cudaMemset`, `cuMemsetD8/16/32` of one repeated byte is a `cuMemsetD8` queued on the card | gat_train 4.25 -> 3.04 ms |
| `read` | a small read takes its own bytes and leaves the chunk the card's (0072's exact reads, now also after a library call's admission) | within the spread on gcn_train and gat_train |
| `queue` | cuBLAS gemm, gemmStridedBatched, gemv and dot, cuSPARSE SpMV, SpMM and coo2csr are queued behind the launches (VGPU_HOST_GPU_LIBQ) | gcn_train 4.68 -> 4.06 ms on top of the others; spectral_train 5.87 -> 5.68 |

The "alone" figures are series of 3 or 4 runs (`parts.tsv`), not rotated rows. Only calls that write no host memory are queued, by name; every other call of
patch 0174 (info, sizes, norms) is waited for as before, and so is everything when the library runs in patch 0158's helper process. mini-B's gain comes
with 5,970 exact reads and no fill; the parts were not separated on it.

Line: `host_gpu_cardmem: on= keep= bar= fill= read= queue= fills= fill_bytes= fill_left= kept_ok= not_barred= exact_reads=`.
Files: `vgpu/host_gpu_r36_cardmem.hpp`, `host_gpu_r36_cardmem_members.inc`; the unit test is `test_turbo_cardmem_r36`, the stand-in suite `cardmem`.

## gat_train's first runs

With a new route directory the first two runs keep the router's default policy: 1,726 of 2,327 launches stay in the simulator as too small, 723 ms a step, 47 GiB read back a run. The
third run is on the card. The switch changes nothing there (724, 725, 3.05 ms). With part L5's `VGPU_HOST_GPU_TORCHFIRST=1` beside it all three runs take 3.05-3.07 ms: the case is one
more for that switch (part T7), not something to fix here.

## Proofs

On the tree merged with r36-pr2 at 9931cec46 (commit a4baa3345), against that r36-pr2, on the rig:

| proof | switch unset | `VGPU_HOST_GPU_DEFAULTS=0` | `VGPU_HOST_GPU_CARDMEM=1` |
|---|---|---|---|
| unit tests | 202 of 202, `test_turbo_cardmem_r36` among them | | |
| stand-in suites | 21 ok, 0 failed | | 21 ok, 0 failed |
| 140 files (no card) | 0 different | 0 different | 0 different |

The head merges r36-pr2 once more, at acfcc7d32 (0192, 0194, 0195, CONVPLAN on by default), with one include line of 0185 moved. On it: unit tests 206 of 206, the stand-in suites
with the switch on 21 ok, and short rows of four programs (`rows-last.tsv`). Not repeated on it: the suites with the switch unset, and the 140 files.

Locally, on the head: every patch applies, `turbo/tools/check.sh` 615 files, `turbo-lint: ok`. The full set also passed on two earlier merged trees. On the first tree, before any merge, the `stub`
suite failed twice (once with the switch unset, once on), each time in another check of the streak rule in exact mode (steps 24 and 25), a rule on measured times. The suite alone passed on
that tree and on its base, step 25 repeated 40 times gave the right count on both, idle and beside 8 busy processes, and in the 9 runs of all suites on the merged trees it did not fail
again. The switch does nothing in exact mode, so it is taken for a timing failure of the suite; that was not proved.

## Not tested

- One card (A10G, sm_86), one driver, one PyTorch; no sm_120 card, no sm_90. No simulated card other than the rig's own.
- More than one simulated device, several streams in flight, programs that fork, `VGPU_HOST_GPU_LIBS2_VERIFY=1` with the switch.
- SpMV, gemv and dot have single looks (`cases.txt`: the same bytes, no gain), no rows; fills of 16- and 32-bit values have only the unit test.
- The switch with LIBS2_MORE off: no row. With patch 0186's VGPU_HOST_GPU_LIBS2_MORE_SPARSE=1: nothing run (its calls are not among those queued).

## Recommendation

`VGPU_HOST_GPU_CARDMEM=1` by default, after one confirmation on an sm_120 card (the condition the other library switches had).
`VGPU_HOST_GPU_CARDMEM=0` or DEFAULTS=0 would turn it off.
