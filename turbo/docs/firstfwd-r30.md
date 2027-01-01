# Round 30 part H: the first forward pass (patch 0107, `VGPU_HOST_GPU_FIRSTFWD`)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r30-firstfwd`, off `origin/r29-fold` 0be1d805. Patch `turbo/patches/0107-firstfwd.patch` (after 0095). New overlay files:
`turbo/files/include/vgpu/host_gpu_r30_firstfwd.hpp` and `turbo/files/tests/unit/test_turbo_firstfwd_r30.cpp`. The switch is
`VGPU_HOST_GPU_FIRSTFWD`, off unless `=1`, turbo mode only, and not in 0090's list. Scripts are in `scripts/r30-firstfwd/` and data in
`docs/firstfwd-r30-data/`.

Rig: AWS g6.2xlarge, NVIDIA L4 (sm_89, 24 GB; torch runs its sm_86 cubins), simulated as `nvidia/l4`, 8 vCPUs, eu-central-1, CUDA 13.0, torch 2.14.1+cu130. Every number below was
measured on this rig in this round, unless it is marked as an estimate. Each figure is a median with [min, max] over the kept rounds. Runs come after
2 warm rounds that are not kept, one process at a time on vCPUs 0-7, with the order rotated round by round. Each variant has its own route
directory. The decides run kept 3 rounds and the A/B kept 5.

## 1. Before building: where the first forward goes

`scripts/r30-firstfwd/ab.sh` was run with the variants native, `dflt`, `dflt2` (the A/A control) and `old` (`VGPU_HOST_GPU_DEFAULTS=0`). The output
is `decide/table.md`. On mini-h2048 the first forward took 0.805 s [0.804, 1.080] against 0.478 s native. ResNet-50's took 0.385 s against 0.217 s.

DWARF perf of the mini-h2048 prefill window (`scripts/r30-firstfwd/profd.sh`) gives the main thread's shares of about 0.80 s on the CPU. These
shares are from one profile, so read them as estimates:
- `kernel_eligible`: 16.6%. Of that, `module_card` is 14.6% and `card_image_at_sim_addresses` 7.3%.
- `function_for`: 15.2%, of which `cuModuleLoadData` is 14.8%.
- `load_cubin`: 16.2%, of which `parse_cubin` is 11.2%.
- `pick_cubin`: 15.0%, of which zstd is 8.3%.
- Page faults: about 46% of all samples.

What the run uses: it launches 44 distinct kernels from 25 sm_86 cubins of libtorch_cuda. Those 25 cubins hold 141 MB and about 5,600 kernels.
The simulator parsed, relocated and copied all of them, and the card loaded all of them.

Driver check, before writing any engine code (`scripts/r30-firstfwd/cubin_prune.py load`): each module was cut to one kernel. The other kernels'
sections stay in the section table with size 0, the file is compacted, and the program headers are recomputed. The real driver loaded every cut
(rc 0) with the same attributes as the whole image. `cuModuleLoadData` over the 25 modules took 0.115 s whole against 0.031 s cut.

## 2. What 0107 does

With the switch on, a registered module is loaded one launched kernel at a time, if it is safe to split. The cut cubin is that kernel's sections
only, with the other kernels' sections empty. It goes to `sass::load` and, as the same bytes, to the card. zstd and the "runs in full" cache check
still work on the whole image.

The split is refused (`r30ff::plan`) for any of these:
- PTX;
- a profiler;
- a `__managed__` variable;
- a module variable that is not read-only data (`$str*`, `__unnamed_*`, `__cudart_*`, or a tag of size 1 or less);
- a global object;
- a relocation that targets code;
- a call to anything except vprintf, malloc, free or `__assertfail`;
- one kernel;
- an image that is not ET_EXEC or is damaged.

More details:
- **Registered host variables** (torch registers curand tables and thrust placeholders in many modules): the module is split anyway. The program's
  first use of one of them (`symbol_address`: `cudaMemcpyToSymbol`, `cudaGetSymbolAddress`, and so on) sets the module back to whole from then on
  (`sym_whole`). In these runs it was 0.
- **Card:** a cut card source gives the card the cut when the card's capability is the simulated one and the fatbin's best cubin for the card is
  of the cut's architecture. Otherwise the card gets the fatbin's images as before.
- **Two unconditional engine hunks:** `parse_cubin` skips an empty `.nv.info.K`, and `sass::load` skips an empty `.text.K`. A real cubin never
  has either.
- **parse1:** with the switch on, `pick_cubin` keeps no copy for the card's fill (part AE's parse1), because the card is given the cut.
- **Summary line at exit:** `host_gpu_firstfwd: ...` (`ab/firstfwd-lines.txt`). Both mini rows show split=25, whole=1 (the curand module:
  `precalc_xorwow_matrix`), 48 cuts, 134.9 MiB split against 35.0 MiB cut, card_cut=45, plan 0.013 s, cut 0.009 s.

## 3. The A/B (`ab/table.md`)

Variants:
- `native`: the real card.
- `base`: the r29-fold tree with the 0090 defaults.
- `base2`: the same again (A/A).
- `ff_off`: the 0107 tree with the switch unset.
- `ff`: the 0107 tree with `VGPU_HOST_GPU_FIRSTFWD=1`.
- `old`: base with `VGPU_HOST_GPU_DEFAULTS=0`.

| row, s | native | base | base2 (A/A) | ff_off | ff | old |
|---|---|---|---|---|---|---|
| mini-h2048 first forward | 0.479 [0.477, 0.480] | 0.816 [0.810, 1.083] | 0.816 [0.807, 1.078] | 0.811 [0.808, 1.065] | **0.527** [0.521, 0.795] | 0.818 [0.769, 0.824] |
| mini-h2048 first forward paid once (prefill - warm) | 0.447 | 0.745 | 0.746 | 0.742 | **0.456** [0.450, 0.714] | 0.586 |
| mini-h2048 decode, first 2 iterations | 0.043 | 0.104 | 0.103 | 0.103 | 0.126 [0.124, 0.171] | 0.124 |
| mini-h2048 teardown | 0.444 | 0.492 | 0.496 | 0.493 | 0.464 [0.463, 0.471] | 0.604 |
| mini-h2048 whole run without the warm prefill | 4.292 [4.261, 4.297] | 4.846 [4.815, 5.003] | 4.843 [4.800, 5.004] | 4.820 [4.796, 4.977] | **4.544** [4.532, 4.744] | 4.942 [4.739, 4.955] |
| mini-B first forward | 0.529 [0.526, 0.529] | 0.855 [0.848, 1.129] | 0.853 [0.850, 1.116] | 0.851 [0.843, 1.126] | **0.566** [0.563, 0.897] | 1.020 [1.017, 1.834] |
| mini-B decode, first 2 iterations | 0.075 | 0.163 | 0.161 | 0.162 | 0.185 [0.183, 0.188] | 0.216 |
| mini-B teardown | 0.447 | 0.685 | 0.684 | 0.677 | 0.651 [0.649, 0.657] | 0.651 |
| mini-B whole run without the warm prefill | 4.763 [4.734, 4.776] | 6.614 [6.530, 6.838] | 6.573 [6.534, 6.716] | 6.543 [6.523, 6.762] | **6.279** [6.240, 6.535] | 7.572 [7.493, 9.040] |
| resnet50 first forward | 0.217 [0.215, 0.218] | 0.380 [0.378, 0.388] | 0.379 [0.377, 0.380] | 0.382 [0.377, 0.386] | **0.361** [0.356, 0.367] | 0.678 [0.672, 0.680] |
| resnet50 whole process | 2.150 [2.149, 2.165] | 2.290 [2.266, 2.303] | 2.288 [2.278, 2.294] | 2.279 [2.273, 2.320] | **2.256** [2.251, 2.259] | 4.961 [4.950, 4.965] |

What the table shows:
- **A/A:** base and base2 differ by at most 0.041 s on any whole-run row and by 0.002 s on the first forwards. ff_off is within that band of base.
- **First forward:** with the switch on, mini-h2048's drops from 0.816 to 0.527 s (-0.29 s; native 0.479). mini-B's drops from 0.855 to 0.566 s
  (-0.29 s; native 0.529). ResNet-50's drops from 0.380 to 0.361 s (-0.02 s). The once-only part of mini-h2048's first forward is now 0.456 s
  against native 0.447.
- **Cost:** the first two decode iterations are +0.022 s on both mini rows. Kernels first launched in decode now each get their own cut and card
  module, where before the module was already loaded whole.
- **Teardown:** -0.028 s (mini-h2048) and -0.034 s (mini-B). Less to free. The +0.24 s of mini-B teardown over native is not addressed here
  (round 29: mostly Python's own finalization).
- **Whole run without the warm prefill:** -0.30 s (mini-h2048), -0.34 s (mini-B), -0.034 s (resnet50 whole process).
- **CPU:** user CPU is about the same; system CPU is -0.15 to -0.23 s.

## 4. Verify error (not timed; `scripts/r30-firstfwd/verify.sh`, `ab/verify/`)

Each variant's output is compared with native's, element by element (scripts/r29-timing/cmp_pt.py). The mini rows compare the final logits with
the A/B's trained route directory. ResNet-50 compares the output with the route directory off.

| row | base | base2 | ff_off | ff | old |
|---|---|---|---|---|---|
| mini-B norm_rel / worst_abs_over_largest | 1.31e-3 / 1.31e-3 | 1.33e-3 / 1.64e-3 | 1.25e-3 / 1.40e-3 | 1.31e-3 / 1.64e-3 | 1.27e-3 / 1.17e-3 |
| mini-h2048 norm_rel / worst_abs_over_largest | 9.72e-3 / 1.01e-2 | 9.72e-3 / 1.01e-2 | 9.72e-3 / 1.01e-2 | 9.76e-3 / 1.14e-2 | 9.62e-3 / 1.01e-2 |
| resnet50 norm_rel / worst_abs_over_largest | 3.20e-5 / 3.04e-5 | same | same | same (bit-identical output hash 7c030ea9e84eb743 in every A/B run) | 1.79e-4 / 1.88e-4 |

No nonfinite values and no shape differences in any row. The generated token ids equal native's in every variant on both mini rows
(`ab/verify/*.ids`). mini sha values differ run to run in every turbo variant (3 to 5 distinct per variant in the A/B, from the router). ff's
mini-h2048 logits are not the same bits as base's. They are within base's error band against native.

## 5. Proofs

All proofs ran on the rig on the 0107 tree with `VGPU_HOST_GPU_FIRSTFWD=1` exported.
- **Unit test** `test_turbo_firstfwd_r30` (unset and `_on`):
  - the switch;
  - plan and cut of a synthetic three-kernel cubin, checking that each cut's parse equals the whole image's for that kernel, the other kernels'
    sections are empty, the module-wide sections are byte for byte, the program headers are right, and `sass::analyze` loads one kernel;
  - the refusals.

  With `VGPU_R30FF_CUBIN_DIR` set to the 25 cubins this run uses, it gave "files=25 split=25 kernels=6458 bad=0". The test is in `turbo.yml`'s
  target list and `-R` regex.
- **Turbo workflow unit lists** (`scripts/r28-fold/checks.sh ff us`): turbo list 111/111 (109 before, plus the two new), host_gpu list 11/11.
- **The 10 stand-in suites** (stub, multi, graph, alt, vmm, warm_exit, r28_libs2, r28_settle, r28_torchk, fusion): all PASS, "CHECKS ff: PASS"
  (`checks-ff.out`).
- **140-file proof** (`scripts/r28-libs2/prove.sh`, base against the 0107 tree): files=140 different=0 empty_hash_files=0, no nonzero exit codes
  (`prove-result.txt`).
- **`turbo/tools/check.sh`:** "turbo layer reproduces public resolved (615 files checked)".

## 6. Recommendation and what was not tested

**Recommendation: default ON at the fold.** It saves -0.29 s of the first forward on both mini rows and -0.02 s on ResNet-50, at +0.02 s on the
first decode steps. The error band is unchanged and no bits change on ResNet-50. It is new loader code, though, so a fold could take one more
round off by default if main prefers.

Not tested:
- **Other cards.** Only the L4 (sm_89) with `nvidia/l4` was tested. When the card's capability is not the simulated one, the cut card source
  falls back to the fatbin's images; on this rig card_fatbin was 0.
- **The `sym_whole` path.** A program that uses `cudaMemcpyToSymbol` on a variable of a module whose kernels already ran from cuts is covered
  only by construction, not by a test. Its kernels move to the whole module from then on. A kernel that wrote device state into its cut's own
  module-wide data before that point would not see that state again. plan() refuses writable module data for this reason.
- **Real cubins, beyond the 25 this run uses.** The unit test with `VGPU_R30FF_CUBIN_DIR` cut all 6,458 kernels of those 25 cubins and compared
  each cut's parse with the whole image's (bad=0). The other ~200 torch cubins were not run through it.
- **Driver-side cut loading** for every kernel. The real driver was checked on one cut per module (section 1). In the runs, 45 cuts were loaded on
  the card with no error.
- **Ollama, Ergo and multi-GPU.** None were tried. PTX modules are never split.
- **Further cuts.** The cut size is still 0.73 MiB per kernel on average, mostly the shared symbol and string tables. Trimming those (with
  symbol re-indexing) is a possible next step.
