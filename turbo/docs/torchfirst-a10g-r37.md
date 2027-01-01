# Kernels shaped by the simulated card's architecture stay off a card of another one (round 37, part D, patch 0199)

Rig: one A10G (sm_86, 24 GB), 8 vCPU, driver 620.70.10, torch 2.14.1 with CUDA 13.0, 2026-12-25. "Measured" is from this rig; anything else is marked inferred.
No switch: this is a correctness fix, and it holds with `VGPU_HOST_GPU_DEFAULTS=0` too.

## 1. The fault

cub's host side (thrust is built on it) reads the architecture of a kernel from `cudaFuncGetAttributes`, which is the SIMULATED card's image, and picks tile size, threads in a block and
temporary storage by it. Turbo mode gives the real card the module's image for the CARD's architecture, whose kernels have that architecture's policy compiled in. So the launch and the
kernel disagree whenever the two architectures do.

41 PyTorch operators at 10 sizes against the CPU (`scripts/r37-torchfirst/cubops2.py`, 410 checks; native: 0 wrong), and a thrust/cub program without PyTorch
(`thrustops.cu`, 330 checks; native: 0 wrong), before (main, 9b78cfb09) and after:

Checks that came out wrong, defaults and `ALL=1` (every launch that may go to the card goes):

| simulated card | program | main, defaults | main, ALL | 0199, defaults | 0199, ALL | 0199, TORCHFIRST |
|---|---|---|---|---|---|---|
| t4 | torch | 38, then the process ended | 314 | 0 | 0 | 0 |
| t4 | thrust | ended with an error | ended with an error | 0 | 0 | 0 |
| h100 | torch | 7 when stopped, no error; 9 of 18 (below) | 14 when stopped at 900 s | 0 | 0 | 0 |
| h100 | thrust | 16 | 52 | 0 | 0 | 0 |
| a100 | both | not run | not run | 0 | 0 | 0 |
| rtx-pro-6000-server | both | not run | not run | 0 | 0 | 0 |
| rtx4090, a10g (sm_86 image on both sides) | both | not run | not run | not run | 0 | 0 |

On the last row nothing is refused: under ALL all 2,717 and 1,585 launches ran on the card.


- On a simulated T4 the first bad launch is cub's `DeviceRadixSortOnesweepKernel` in the sm_86 cubin, from `torch.sort` of 50,000 floats, with every default in place. It ends in error 700,
  and every read-back after it fails: the process ends.
- On a simulated H100 nothing fails: `torch.sort` and `argsort` return **wrong values without an error**. At 1,000,003 floats 1,000,000 of them differ.

**Since when.** Turbo has given the card its own image since it exists, and nothing ever compared the two architectures: 6b270fbe6 (2026-11-18) in this repository, and f38a6e1b / 317ca57b in
the public one for one day (2026-11-17 to 11-18, removed by 7a029475). No public release holds it (v0.2.1 and v0.2.2 checked). SIMFLOOR (0146, round 35, on by default since 2026-12-19) did not
make it: it is there with `SIMFLOOR=0` and with `DEFAULTS=0`, from larger arrays on. SIMFLOOR brings it down to 50,000 elements on a T4. Six sorting operators at three sizes, 18 checks, wrong ones on main:

| simulated card | `DEFAULTS=0` | `SIMFLOOR=0` | defaults |
|---|---|---|---|
| t4 | 11 | 16 | 14 |
| h100 | 7 | 7 | 9 |

So every round on main was open to it, for a program that sorts, scans or selects on a simulated card of another architecture. Measurements on the card's own profile are not affected, nor
is a simulated RTX 4090 on an A10G when the module has no sm_89 image (both sides run sm_86).

## 2. The rule

Only between images of two architectures, a kernel stays in the simulator when

- **(a) its two builds are not shaped alike**: another `__launch_bounds__`, or another amount of static shared memory (`.nv.shared`). For PTX the bound of the entry (`.maxntid`) is compared,
  not the shared memory. Two differences do not count: the 1,024 bytes that sm_90 and newer builds put in front for the driver, and padding to 16 bytes;
- **(b) it is cub's or thrust's**, by the namespaces of its mangled name (a wrapping namespace like PyTorch's `at_cuda_detail` before it or not). PyTorch's own `at::cuda::cub`, whose sizes are
  fixed in its source, is not meant, and neither is a kernel with a thrust type among its arguments;
  Not refused are four cub kernels whose policy is the same for both architectures (below);
- **(c) it is ggml's `flash_attn_ext_f16`, with one architecture before Ampere and the other from it on** (section 4).

(a) alone would miss most of cub. Kernels in both builds of a library, `scripts/r37-torchfirst/census.py`:

| library | builds | kernels in both | cub or thrust | of those shaped apart | others shaped apart |
|---|---|---|---|---|---|
| libtorch_cuda.so | 75/80 | 23005 | 1067 | 233 | 0 |
| libtorch_cuda.so | 75/86 | 23005 | 1067 | 162 | 0 |
| libtorch_cuda.so | 75/90 | 23005 | 1067 | 233 | 0 |
| libtorch_cuda.so | 80/86 | 23020 | 1067 | 71 | 0 |
| libtorch_cuda.so | 86/90 | 23020 | 1067 | 140 | 0 |
| libtorch_cuda.so | 86/120 | 23020 | 1067 | 150 | 0 |
| libtorch_cuda.so | 90/120 | 23020 | 1067 | 57 | 0 |
| libggml-cuda.so | 75/80 | 4201 | 7 | 0 | 16 |
| libggml-cuda.so | 75/86 | 4201 | 7 | 0 | 16 |
| libggml-cuda.so | 75/90 | 4201 | 7 | 0 | 16 |
| libggml-cuda.so | 80/86 | 4201 | 7 | 0 | 0 |
| libggml-cuda.so | 86/90 | 4201 | 7 | 0 | 0 |
| libggml-cuda.so | 86/120 | 4201 | 7 | 0 | 0 |
| libggml-cuda.so | 90/120 | 4201 | 7 | 0 | 0 |

- Outside cub, (a) finds nothing in PyTorch between any two architectures: no kernel is kept back for nothing. The first draft compared the raw sizes and would have kept 5,103 kernels
  (FlashAttention, cutlass) of a simulated H100 or RTX PRO 6000 off an A10G for the driver's 1,024 bytes.
- What remains: a program's own kernel that reads `__CUDA_ARCH__` for a size that shows neither in its bound nor in its static shared memory, with a host side that goes by the device's architecture.
  ggml's was found by reading its source; another one would not be noticed.

### cub kernels that may run (`same_policy`)

The argument, to be checked by a reader:

1. A cub algorithm has one `policy_hub`, a chain of policies by architecture tier. The host side takes the policy of the tier of the architecture the runtime reports, the simulated one's.
   The kernel, compiled for an architecture, has the policy of that architecture's tier compiled in. This is cub's own contract between its two halves.
2. Both take it from the same hub, named in the kernel's template arguments. If two architectures have the same policy in that hub, the host's launch for the one is the launch the other's kernel expects.
3. Which architectures share a policy is read from cub's headers (`cub/device/dispatch/tuning/`), not from the kernels. A second reader confirmed the table: select, reduce and
   compact init for CUB 1.15 to 3.6.1, merge sort for the 16 tags from 3.0.0 to 3.3.4, whose hub is the same text in all of them:

| kernel | tiers of its hub | admitted between |
|---|---|---|
| `DeviceSelectSweepKernel` (`torch.nonzero`, `masked_select`; one hub also for `copy_if`, flagged select, unique but not by key, and both partitions, all meant) | 500, 800, 860, 900, 1000. 500 and 860 are both the untuned `DefaultPolicy` (128 threads, 10 items of 4 bytes); 800, 900 and 1000 are tuned by type | sm_60 to sm_79 and sm_86 to sm_89 |
| `DeviceReduceKernel`, `DeviceReduceSingleTileKernel` | 500, 600, 1000 | sm_60 to sm_99 |
| `DeviceMergeSortBlockSortKernel`, `DeviceMergeSortMergeKernel` | 500, 520, 600: the last one, 256 threads and 17 items of 4 bytes, for everything newer | sm_60 on, all |
| `DeviceMergeSortPartitionKernel` | none: the tile size is an argument, and the host's 256 threads are a constant | all |
| `DeviceCompactInitKernel` | none: it writes as many tile states as its argument says | all |

4. The hub must be the first template argument and stand in the kernel's own namespace, written as the substitution the mangling gives that namespace. A `policy_hub` of the program's own stays
   refused.
5. Launch bound and static shared memory are still compared, so a cub version with other tiers is caught when the difference shows there. It is not caught when only the items a thread takes change.

**Which versions it reaches.** The names are those of CUB 3.0 to 3.3 (CUDA 13.0 to 13.2). CUB 2.x, in CUDA 12 builds, has the kernels in `cub::` itself, compact init too; reduce from 3.3 and
select and merge sort from 3.4 on carry a policy selector instead of the hub. Those stay refused, which is safe and keeps the cost of section 5 for them. Compact init and
merge sort's partition name no policy, so from 3.4 on they still match by name; their arguments are the same in 3.4.2 and 3.5.0 (3.6.1 was not read), so that is safe too.

**If launch attributes are ever forwarded to the card**, merge sort must be read again. CUB 3.0 launches its kernels with `dependent_launch` for every architecture, and an sm_86 build has no wait inside. It is safe
because turbo's launches on the card are plain `cuLaunchKernel` without attributes.

**Do not extend the match to policy selectors with this table.** From CUB 3.5 on `reduce::policy_selector` has branches at sm_86 and sm_90 for its deterministic tuning, and the deterministic
reduce has a hub of its own (`rfa::policy_hub`) with tiers there from 3.2 on.

Every other cub and thrust kernel stays refused between two architectures, whatever its two builds look like: scans, radix sorts, reduce-by-key, histogram. Two that a graph
network's step uses were read and do not agree between sm_86 and sm_120: unique by key (sm_86: 64 threads, 11 items; sm_100: tuned by type, or sm_90's) and transform (sm_86: prefetch, 256 threads; sm_100: 128
threads and, where the inputs allow it, `ublkcp`, which takes other arguments).

Checked against the kernels of these families in PyTorch 2.14.1 (`samecode.py`, `samepolicy.tsv`): kernels with the same bound, shared memory and number of memory
operations of each width in both builds. This supports the reading of the headers; the rule does not use it.

| builds | compact init (6) | select sweep (26) | reduce single tile (61) | reduce (54) | block sort (40) | merge (40) | partition (40) |
|---|---|---|---|---|---|---|---|
| sm_75 / sm_86 | 6 | 26 | 61 | 54 | 40 | 40 | 40 |
| sm_80 / sm_86 | 6 | 0 | 61 | 54 | 36 | 40 | 40 |
| sm_86 / sm_90 | 6 | 0 | 61 | 54 | 32 | 40 | 40 |
| sm_86 / sm_120 | 6 | 0 | 32 | 27 | 0 | 0 | 40 |

An sm_120 build uses other memory instructions, so the count says little there. Bound and shared memory alone agree for all 120 merge sort kernels in every pair, sm_120's included.


The summary has a line when it acted: `host_gpu_archtile: refused_kernels=37 named=37 shaped=0`.

## 3. Other libraries

- **cuBLAS, cuDNN, cuFFT, cuSOLVER, cuSPARSE: safe.** Turbo runs them as the card's own libraries, in a link namespace of their own on the real driver (`turbo/docs/libs2-r28.md`). They ask the real card
  for its architecture and load their own image for it, so shape and kernel come from the same place.
- **CUTLASS, FlashAttention, Triton and nvrtc kernels**: launch bounds and shapes are fixed in the source or the module has one image. (a) covers the rest.
- **ggml**: section 4.
- **Libraries that carry cub inside** (RAPIDS, NPP and NCCL built statically): (b) by name where the names are kept (inferred, not run).

## 4. Ollama and plain CUDA programs

Yes, they can meet the same class. ggml chooses the batches of its FlashAttention kernel twice, from the device's architecture on the host and from `__CUDA_ARCH__` in the kernel
(`fattn-mma-f16.cuh`), with one table for Turing and another from Ampere on. With a T4 simulated on an A10G:

- Ollama 0.21's CUDA 12 library: 16 of 4,201 kernels have another launch bound (a), and others differ only in tile sizes held in dynamic shared memory. For 512 x 512 heads the host would set aside
  room for batches of 96 and 64 where the Ampere kernel uses 256 (read in the source): no image shows that, hence (c).
- The CUDA 13 library holds PTX only; (a) reads its bounds there.
- It has not happened so far, by accident: on main the kernel "stays in the simulator: a module variable's address is not known for this launch" in gemma3:270m with flash attention on. The rule
  now refuses it on purpose.

Ollama 0.21, flash attention on, tokens a second in the decode, 3 runs each, main and 0199 (`ollama.tsv`); no refused kernel was logged:

| simulated card | model | main | 0199 |
|---|---|---|---|
| t4 | gemma3:270m | 12.1, 11.9, 12.2 | 12.8, 12.2, 12.1 |
| t4 | granite3.1-moe:1b | 8.0, 8.0, 8.0 | 8.0, 7.9, 8.0 |
| h100 | gemma3:270m | 387, 392, 404 | 390, 402, 401 |
| h100 | granite3.1-moe:1b | 349, 364, 361 | 354, 362, 362 |

## 5. What it costs

Refused kernels in the round's programs, and settled whole runs (4 warm, 5 kept, order rotated; median [min, max]):

| simulated card, program | native | main | 0199, all of cub refused | A/A of it | **0199 with `same_policy`** | A/A of it |
|---|---|---|---|---|---|---|
| t4, mini-B | 5.93 [5.92, 5.98] | 7.68 [7.33, 7.73] | 11.49 [11.39, 11.54] | 11.49 [11.44, 11.50] | **7.78 [7.73, 7.78]** | 7.78 [7.38, 7.78] |
| t4, resnet50 | 4.57 [4.52, 4.62] | 4.67 [4.62, 4.82] | 4.67 [4.67, 4.82] | 4.67 [4.62, 4.67] | not run | |
| h100, mini-B | 5.92 [5.57, 5.97] | 9.94 [9.89, 10.04] | 9.94 [9.59, 9.94] | 9.94 [9.59, 9.99] | not run | |
| h100, resnet50 | 4.57 [4.57, 4.57] | 4.67 [4.67, 4.72] | 4.67 [4.67, 4.72] | 4.67 [4.67, 4.72] | not run | |

The last two columns are from a later session on another tree (2cf8caec3 with `same_policy`); "all of cub refused" was repeated in it: 11.44 [11.39, 11.49]. `DEFAULTS=0` on mini-B, 0199: 12.54 on t4, 10.79 on h100.

- **0199 as first folded cost mini-B on a simulated T4 half its speed.** Three kernels are refused, all of `torch.nonzero`: compact init, reduce single tile, select sweep. On the card each
  refused launch brings back everything the card alone holds: 133 changes of side, 43.7 GiB, one run of 21.8 s. The router then settles on the simulator.
- They were right on main: 30 checks of `nonzero` and `masked_select` with ALL=1 are exact as t4 with every launch on the card, 484 launches compared under verify have no different word, and
  mini-B's tokens pass the tie-aware check in 9 of 9 runs. So the T4 rows of mini-B in earlier rounds stand. `same_policy` lets the three run again.
- As an H100 mini-B settles in the simulator on main too, so nothing is lost there.

**A graph network** (`gcn_train`, `scripts/r36-w7-gcnfno/gf.py`: `torch.sparse.mm`, whose backward sorts by merge sort). Part B found its step slower with 0199 on an RTX PRO 6000 that simulates an A10G
or a T4. Here on the A10G, ms a step, 2 warm and 5 kept runs (`gcn.sh`, `gcn.tsv`):

| simulated card | native | main (9b78cfb09) | 0199 without merge sort (60f49bd9c) | 0199 with merge sort (058922ae7) | launches card / simulator, last column |
|---|---|---|---|---|---|
| rtx-pro-6000-server | 3.8 [3.8, 3.8] | ended with an error in 5 of 5 | 488.7 [488.3, 493.9] | 188.0 [187.7, 189.4] | 2,174 / 151 |
| t4 | 3.8 [3.8, 3.8] | 7.3 [7.3, 7.3] | 706.5 [704.5, 708.1] | 234.8 [233.7, 236.0] | 2,174 / 151 |

- As an RTX PRO 6000 main does not finish: `coalesceValuesKernel` faults on the card (error 700), in every run. With 0199 it does not. The likely cause is a cub kernel of the other architecture
  before it that left wrong indices (inferred).
- As a T4 main is right at this size (1.1e-8 of the weights from native, as 0199 is) and **0199 makes the step 32 times slower**, 97 times before merge sort was admitted. Every result with 0199 is within 1.1e-8.
- What is left is two kernels, unique by key and transform, 150 launches a run, each with the memory it touches brought back.

These rows were taken before patch 0205 (part K: MEMTRACK kept at the start), which was made for this kind of moving; they were not repeated with it.

*Next step for that T4 row, not built.* Unique by key has the select sweep's tiers (untuned below sm_80 and from sm_86 to sm_89, CUB 3.0 to 3.3), so it could be admitted by the same rule. Transform is one policy
below sm_90 in CUB 3.0, but CUB 3.2 has another from sm_80 on, and the kernel's name in a PyTorch wheel does not give the version. So sm_75 against sm_86 needs a way to tell the version first. Between sm_86 and sm_120
neither agrees. The sm_120 card itself was not measured with merge sort admitted: part B's rows should be repeated there.

**The amplifier.** Any launch the card policy sends to the simulator, whatever the reason, first brings back everything only the card holds (`before_simulated`, `reset_for_simulator`,
`pull_chunks`), because the kernel may follow any pointer it finds in memory. The next card launch makes all of it the card's again. This is how large it got here, mini-B as a T4 with all of cub
refused (0199 as first folded), under the defaults:

| run | plan | changes of side | moved | wall |
|---|---|---|---|---|
| cold run (`strict-t4`, series 1, run 1) | cold, ends on the card | 6,438 | 1.6 GiB | 15.8 s |
| the next run | steady card, no reference | 11,616 | 3,712 GiB | **869 s** (792 s of it in the copies back) |
| a card trial (`set-t4`, run 4) | trial, ended by its bound at unit 1018 | 133 | 42.7 GiB | 21.1 s |

Three things are known about it.

1. *The lazy copy back that avoids it exists and is lost at the start.* MEMTRACK (patch 0072) leaves the chunks on the card until something touches them: the cold run above had 3,408 such
   changes, left 2,170 GiB on the card, brought back 0.8 GiB, and spent 1.5 s on it. CARDHELP turns it on with the card policy. But where the plan starts on the card, `r27_init` applies the
   policy and `r28memtrack_init`, called right after it, reads the unset variables and turns it off again; the log still says `memtrack=1`. Part M5 found this
   (`turbo/docs/torchdec-r36.md`, "Lost at the start"), and `HELPKEEP=1` repairs it; it is off because mini-h2048 then settled in the simulator more often. The 869 s run is what it can cost with the
   defaults: mini-B on the same tree, held on the card policy with `ROUTE=card`, one run each, the same 45,239 launches on
   the card and 17,424 in the simulator (`amp-t4.jsonl`):

   | setting | wall, s | brought back |
   |---|---|---|
   | defaults | 902.8 | 3,712 GiB |
   | `HELPKEEP=1` | 24.4 | 0.9 GiB |
   | `MEMTRACK=1 MEMTRACK_USER=1` | 20.9 | 0.9 GiB |

2. *A steady plan has no bound.* A trial is held against the best priced policy (`Meter::behind`) and ends. A steady plan after a cold run has no priced reference (`ref=-`), so nothing stops it.
   `DEFAULTS=0` has neither MEMTRACK nor ROUTE2, so even its trial has no bound; part B's run past 300 s on the RTX PRO 6000 (mini-h2048) is that case.
3. *The size rule that knows about it is not asked.* `SideChanges::paying()` is ignored while the router's policy is active, and ALLBACK acts under `ALL=1` only.

*A cheap bound for the next round (not built).* In `before_simulated`, add up the seconds of the copies back since the card policy took over (`r34co_st.pull_s` has them already, so no estimate is
needed). When they pass max(1 s, a share of the reference's whole run; without a reference, of the seconds this run's launches took on both sides), leave the card policy by the way TORCHFIRST's rule does
(`first_back`, `go_back`: `r36tf_leave`) and record the card as lost for this program. It is about as large as `r36tf_before`, is asked only when bytes were copied, and changes no result, only the side.
In the 869 s run it would have acted within the first few steps (inferred). It must not apply under `ROUTE=card`, `ALL=1` or a user's choice, and `DEFAULTS=0` needs its own decision, as that is meant to stay the old
behaviour.

*Bringing back only what the kernel can reach (next round, not small).* What a part would need:
- A proof per kernel, from the PTX the simulator runs: every address of every `ld`, `st`, `atom`, `prefetch` and `cp.async` in global or generic space is one pointer parameter plus an integer. Walk the definitions back
  through `mov`, `add`, `mad`, `cvta`, `selp` and phi-like joins; an address that comes from a `ld.global`, from a parameter that is a struct holding a pointer to a struct of pointers, from `alloca`, a
  module variable or a call that is not inlined fails the proof, and the kernel keeps today's rule. A parameter counts as a pointer by use, not by type: thrust passes iterators by value inside structs.
- The reach of a pointer is the whole allocation it points into (not the bytes the kernel means to touch): chunks of one allocation come back, others stay `Card`. A pointer into no live allocation, or an
  integer that carries it into another one, must be caught: the simulator's bounds check sees the second only if the gate faults on a chunk that is still the card's. So the gate has to stay armed for
  the chunks left behind and pull on a touch, as MEMTRACK does. With that, a wrong proof costs time, not a result.
- That is also why MEMTRACK is the better first step: it already gives the exact set by touch and needs no proof. The proof would only save its walk over the chunks (0.4 ms a change here).

**Certainty.** One case stays open (section 2: a program's own kernel sized by `__CUDA_ARCH__`). The conservative option is cheap to build: a switch that keeps every kernel in the simulator whenever
the card's image was compiled for another architecture; it is one condition beside this rule. Mini-B in a scratch build, settled, 5 kept runs:

| simulated card | native | 0199 with `same_policy` | every kernel of another image refused |
|---|---|---|---|
| t4 | 5.92 [5.53, 5.98] | 7.78 [7.73, 7.78] | 11.09 [10.64, 11.49] |
| h100 | 5.92 [5.57, 5.97] | not run (0199 as first folded: 9.99 [9.59, 9.99]) | 9.58 [9.44, 10.89] |

On a T4 it costs mini-B 3.3 s, what 0199 cost it before `same_policy`. As an H100 there is nothing to lose: mini-B settles in the simulator anyway.

It is not built and should not be a default: with an older or newer card simulated it gives up the card for nearly everything a program compiled ahead of time. Library calls and code compiled
at run time (one image) would still go to the card.

## 6. After a card fault

Today a launch that fails after it had returned ends the process, with a message that says so ("the card holds data the simulator does not"). The simulator cannot take over for the rest of
the run in general: the newest contents of the live arrays are only on the card, and after error 700 the driver gives nothing back from that context. It could take over when nothing was card-only
at that moment, or by launching again from a copy made before every launch, which costs what residency saves. Not small, so not built.

## 7. Tests

- `test_turbo_archtile_r37`: names, shapes, the PTX scan, the choice of the simulated image.
- `run_host_gpu_r37_archtile_stub.sh`, in `scripts/ci/standin-suites.sh` as `archtile`: the simulated card and the stand-in one have different architectures (sm_80 and sm_86, both ways, cubins
  and PTX), 27 runs. On main 10 of them fail, on this tree none.
- Before it, only `run_host_gpu_stub.sh` paired a simulated card with a real one of another architecture. It checks which image the card is given and that nothing prints differently; its kernels do
  not depend on the architecture, and the stand-in card computes nothing, so it could not see this. Every other suite uses one architecture on both sides.

Proofs of this tree (before origin/r37-pr was merged):

- Unit tests: 208 of 208. Stand-in suites: 22 ok, 0 failed.
- 140 files (no card): 0 different with the switches unset and with `DEFAULTS=0`.
- With `same_policy`, on 2cf8caec3 (origin/r37-pr): unit tests 208 of 208, the `archtile` suite, and the 410 and 330 checks as t4, h100, a100 and rtx-pro-6000-server with defaults and ALL=1: 0 wrong. The other suites and
  the 140 files on that tree: section 9. After the hub test was made exact: unit tests 208 of 208, the `archtile` suite, and the checks as t4 again, 0 wrong.
- They ran on 0199 together with the one-line change of `host_gpu_r36_torchfirst_members.inc` (`r27_names` by `fn.uid.key()`, its own commit), which acts only with TORCHFIRST on.

## 8. Not tested

Only an A10G. Cards simulated on an sm_90 or sm_120 card are covered by the same rule but were not run here. RAPIDS, NPP and NCCL were not run. ggml's 512 x 512 heads (DeepSeek models) were not run.
A PyTorch wheel for CUDA 12 was not run: the rig has no CUDA 12 toolkit to build the shims with. Its cub kernels are all refused, so mini-B as a T4 should stay near 11.5 s there (inferred).

## 9. TORCHFIRST on the A10G

`VGPU_HOST_GPU_TORCHFIRST` (patches 0176 and 0183: `turbo/docs/torchfirst-r36.md`, `turbo/docs/torchfirst2-r36.md`) with 0199 in the tree. Runs 1 to 4 of a program, each series from empty caches, variants in rotated order;
seconds of the whole process, median [min, max] over the series. Tree: r37-pr 2cf8caec3 with this part's admission (the code of 60f49bd9c). `enc` is a transformer encoder, `mlp` and `gpt` (6 layers) train, `resnet18`
infers, `miniB` and `h2048` are the two mini-Ergo programs (`scripts/r36-w5-torchfirst/first36.py`, `scripts/r34-keepfix/mini_ergo_margin.py`).

| simulated card | program | native, run 1 | off, run 1 | on, run 1 | native, runs 1-4 | off, runs 1-4 | A/A, runs 1-4 | on, runs 1-4 | series |
|---|---|---|---|---|---|---|---|---|---|
| a10g | enc | 2.20 [2.18, 2.25] | 13.89 [13.77, 13.95] | 2.31 [2.30, 2.31] | 8.82 [8.76, 8.86] | 20.97 [20.84, 20.97] | 20.99 [20.93, 21.00] | 9.12 [9.08, 9.13] | 3 |
| a10g | mlp | 3.85 [3.84, 3.86] | 12.01 [11.95, 12.05] | 4.16 [4.14, 4.18] | 15.37 [15.35, 15.38] | 23.71 [23.69, 23.71] | 23.71 [23.61, 23.72] | 15.86 [15.76, 15.87] | 3 |
| a10g | miniB | 5.91 [5.91, 5.91] | 10.64 [10.28, 10.65] | 7.51 [7.48, 7.51] | 23.64 [23.26, 23.70] | 30.95 [30.56, 31.02] | 30.89 [30.67, 31.08] | 28.46 [28.15, 28.49] | 3 |
| a10g | h2048 | 5.48 [5.43, 5.52] | 7.13 [7.07, 7.14] | 6.33 [6.32, 6.35] | 21.85 [21.84, 21.87] | 24.65 [24.20, 24.67] | 24.57 [24.45, 24.63] | 23.81 [23.46, 23.87] | 3 |
| a10g | resnet18 | 3.94 [3.94, 3.99] | 4.06 [4.05, 4.06] | 4.05 [4.05, 4.11] | 15.89 [15.79, 15.97] | 16.16 [16.08, 16.16] | 16.12 [16.12, 16.35] | 16.12 [16.09, 16.16] | 3 |
| a10g | gpt | 5.60 [5.56, 5.70] | 211.26 [209.30, 212.10] | 5.85 [5.79, 5.88] | 22.34 [22.32, 22.77] | 229.62 [227.61, 230.43] | 229.63 [228.50, 229.69] | 22.36 [22.33, 22.46] | 3 |
| t4 | enc | 2.20 [2.19, 2.20] | 17.47 [17.45, 17.55] | 17.43 [17.40, 17.53] | 8.81 [8.77, 8.81] | 58.76 [58.67, 58.78] | 58.62 [58.61, 58.63] | 58.62 [58.58, 58.78] | 3 |
| t4 | mlp | 3.83 [3.83, 3.85] | 29.46 [29.43, 29.48] | 5.20 [5.20, 5.24] | 15.40 [15.30, 15.41] | 42.58 [42.49, 42.59] | 42.78 [42.67, 42.80] | 18.75 [18.72, 18.78] | 3 |
| t4 | miniB | 5.92 [5.88, 5.92] | 12.44 [12.14, 13.75] | 9.73 [9.72, 9.77] | 23.32 [22.91, 23.80] | 35.63 [35.41, 47.09] | 35.76 [35.69, 50.86] | 34.30 [34.26, 34.30] | 3 |
| t4 | h2048 | 5.45 [5.41, 5.45] | 7.72 [7.69, 7.73] | 8.46 [8.44, 8.48] | 21.77 [21.40, 21.86] | 28.38 [27.96, 28.41] | 28.36 [28.30, 28.46] | 29.11 [28.68, 29.14] | 3 |
| t4 | resnet18 | 3.95 [3.95, 3.96] | 4.10 [4.09, 4.11] | 4.08 [4.08, 4.13] | 15.81 [15.79, 15.90] | 16.27 [16.27, 16.30] | 16.26 [16.21, 16.32] | 16.28 [16.25, 16.30] | 3 |
| t4 | gpt | 5.56 [5.56, 5.56] | 376.24 [376.24, 376.24] | 343.79 [343.79, 343.79] | 22.20 [22.20, 22.20] | 1115.06 [1115.06, 1115.06] | - | 1085.31 [1085.31, 1085.31] | 1 |
| h100 | enc | 2.21 [2.19, 2.24] | 15.36 [15.34, 15.44] | 3.56 [3.56, 3.57] | 8.81 [8.78, 8.89] | 22.55 [22.53, 22.65] | 22.54 [22.48, 22.58] | 10.52 [10.50, 10.56] | 3 |
| h100 | mlp | 3.88 [3.82, 3.90] | 12.16 [12.13, 12.19] | 5.07 [5.07, 5.11] | 15.35 [15.29, 15.45] | 25.02 [25.01, 25.04] | 24.94 [24.91, 25.06] | 18.19 [18.13, 18.21] | 3 |
| h100 | miniB | 5.93 [5.93, 5.94] | 11.80 [11.76, 11.83] | 11.27 [11.19, 11.30] | 23.70 [23.70, 23.72] | 44.44 [43.94, 44.53] | 44.54 [44.49, 45.00] | 40.81 [40.58, 41.08] | 3 |
| h100 | h2048 | 5.47 [5.46, 5.47] | 7.18 [7.13, 7.20] | 7.99 [7.95, 8.00] | 21.86 [21.02, 21.92] | 28.17 [28.12, 28.61] | 28.56 [28.10, 28.67] | 25.68 [25.66, 26.17] | 3 |
| h100 | resnet18 | 3.95 [3.94, 3.98] | 4.09 [4.08, 4.13] | 4.10 [4.09, 4.11] | 15.87 [15.83, 15.89] | 16.28 [16.21, 16.34] | 16.36 [16.32, 16.37] | 16.28 [16.24, 16.32] | 3 |
| rtx-pro-6000-server | enc | 2.22 [2.22, 2.22] | 14.60 [14.57, 14.64] | 3.68 [3.67, 3.69] | 8.82 [8.79, 8.86] | 21.98 [21.93, 22.03] | - | 11.03 [11.03, 11.03] | 2 |
| rtx-pro-6000-server | mlp | 3.83 [3.82, 3.85] | 12.12 [12.10, 12.14] | 5.20 [5.18, 5.21] | 15.34 [15.34, 15.35] | 25.90 [25.83, 25.97] | - | 19.14 [19.11, 19.17] | 2 |
| rtx-pro-6000-server | miniB | 5.95 [5.94, 5.96] | 12.05 [11.96, 12.14] | 11.34 [11.34, 11.34] | 23.68 [23.63, 23.73] | 45.05 [44.80, 45.30] | - | 41.19 [41.05, 41.34] | 2 |
| rtx-pro-6000-server | h2048 | 5.43 [5.43, 5.43] | 7.04 [6.82, 7.26] | 8.04 [8.02, 8.06] | 21.81 [21.81, 21.81] | 31.45 [30.94, 31.97] | - | 26.09 [25.87, 26.32] | 2 |
| rtx-pro-6000-server | resnet18 | 3.96 [3.96, 3.97] | 4.12 [4.10, 4.14] | 4.08 [4.07, 4.08] | 15.80 [15.76, 15.85] | 16.29 [16.27, 16.30] | - | 16.25 [16.21, 16.28] | 2 |

Every one of these 940 runs ended normally, with no launch that failed on the card. By run, with plans and launch counts: `tf-<card>.md`.

- **The card's own profile: every first run is shorter**, the 6-layer GPT's 211 s becoming 5.9 s, against 5.6 s native. 0176's rows are repeated, with 0183 and 0199 in the tree.
- **Another card simulated:** the rule waits, judges the kernels and moves when it pays. The MLP and the encoder gain 7 to 24 s where their kernels are admitted. As a T4 the encoder's attention kernel
  (`fmha_cutlassF_f32_aligned_64x64_rf_sm75`) is refused by an older safety rule, so the switch stays out and changes nothing. The GPT as a T4 stays slow in every run, with or without it (240 s and more).
- **What it costs:** mini-h2048's first run is 0.74 s longer as a T4, 0.8 as an H100, 1.0 as an RTX PRO 6000: reading the card's images to judge its kernels, after which it leaves the run where it was. On the
  T4 nothing pays that back (28.38 against 29.11 s for the four runs). On the other two the card's trial in run 2 falls away and the four runs are 2.5 and 5.4 s shorter.
- **Later runs:** the router's trials move. With the switch on, the trials of the default policy and of the CPU can come in runs 3 and 4 instead of before (mini-B on the own profile: run 3 is 7.49 s
  against 6.71). That is why the sums are shown.
- **`DEFAULTS=0`:** setting the switch on top of it changes nothing (5 programs, one series, own profile): the router it needs is one of the defaults.

**Outputs** (`tf-verify-*.tsv`), every run against native's first: with the switch on they are as close to native as with it off. Encoder, GPT and resnet18 on the own profile are bit-equal to native in all runs with the switch
on. The MLP differs by at most 2.4e-3 of the final weights' norm, by 2.3e-3 with it off. The tokens of the mini programs are native's in every run but for ties within the tie rule (`tieverify.py`).

**Rows that must not move** (`noreg-*.jsonl`; own profile, the same tree, order rotated, 5 kept runs; warm runs: 4 for the PyTorch programs, 2 for the others).

| row | native | off | A/A | on | `DEFAULTS=0` |
|---|---|---|---|---|---|
| resnet50, settled run, s | 4.57 [4.52, 4.62] | 4.63 [4.62, 4.67] | 4.62 [4.62, 4.67] | 4.62 [4.62, 4.62] | - |
| resnet18, settled run, s | 3.97 [3.97, 4.02] | 4.02 [4.02, 4.03] | 4.02 [4.02, 4.07] | 4.07 [4.02, 4.07] | - |
| enc, settled run, s | 2.22 [2.22, 2.22] | 2.27 [2.27, 2.27] | 2.27 [2.27, 2.32] | 2.27 [2.27, 2.32] | - |
| mlp, settled run, s | 3.87 [3.82, 3.87] | 3.77 [3.72, 3.82] | 3.77 [3.77, 3.77] | 3.77 [3.77, 3.82] | - |
| miniB, settled run, s | 5.97 [5.88, 5.97] | 6.78 [6.43, 6.83] | 6.83 [6.78, 6.83] | 6.83 [6.43, 6.83] | - |
| h2048, settled run, s | 5.47 [5.42, 5.47] | 5.73 [5.63, 5.73] | 5.63 [5.17, 5.78] | 5.68 [5.23, 5.68] | - |
| Ollama granite3.1-moe:1b, decode tokens/s | 415.0 [414.5, 415.8] | 352.0 [346.0, 352.9] | 351.4 [349.7, 353.5] | 350.5 [349.6, 351.3] | 243.6 [240.1, 250.5] |
| Ollama granite3.1-moe:1b, prefill tokens/s | 14543 [14532, 14564] | 9743 [9709, 9772] | 9778 [9766, 10014] | 9661 [9624, 10021] | 1274 [715, 1295] |
| Ollama granite3.1-moe:1b, first token, s | 1.52 [1.52, 1.52] | 1.62 [1.60, 1.63] | 1.63 [1.60, 1.86] | 1.63 [1.60, 1.63] | 3.66 [3.64, 16.96] |
| Ollama smollm2:135m, decode tokens/s | 625.8 [624.4, 629.9] | 524.5 [519.9, 525.6] | 526.6 [523.7, 528.6] | 524.9 [523.2, 526.3] | 410.8 [405.8, 425.0] |
| Ollama smollm2:135m, prefill tokens/s | 31532 [31470, 31600] | 18393 [18288, 18599] | 18262 [18125, 18422] | 18339 [18079, 18506] | 3936 [2799, 3953] |
| Ollama smollm2:135m, first token, s | 1.27 [1.26, 1.27] | 1.16 [1.15, 1.16] | 1.16 [1.15, 1.16] | 1.15 [1.15, 1.16] | 2.30 [2.29, 2.83] |
| 2DCONV, s | 0.849 [0.839, 0.965] | 0.731 [0.691, 0.876] | 0.774 [0.698, 0.966] | 0.811 [0.701, 0.933] | 0.756 [0.726, 0.849] |
| 3DCONV, s | 0.525 [0.522, 0.534] | 0.411 [0.392, 0.555] | 0.406 [0.388, 0.553] | 0.401 [0.396, 0.557] | 0.420 [0.411, 0.618] |
| ATAX, s | 0.382 [0.380, 0.388] | 0.298 [0.295, 0.616] | 0.302 [0.300, 0.627] | 0.305 [0.299, 0.627] | 0.752 [0.749, 0.760] |
| BICG, s | 0.418 [0.415, 0.449] | 0.242 [0.240, 0.244] | 0.240 [0.240, 0.244] | 0.242 [0.240, 0.251] | 0.240 [0.238, 0.247] |
| MVT, s | 0.517 [0.512, 0.544] | 0.457 [0.430, 0.742] | 0.453 [0.429, 0.748] | 0.453 [0.428, 0.740] | 0.884 [0.883, 0.892] |
| GEMM, s | 0.720 [0.715, 0.729] | 0.511 [0.497, 0.571] | 0.511 [0.492, 0.542] | 0.530 [0.513, 0.554] | 0.516 [0.512, 0.544] |
| GESUMMV, s | 0.480 [0.468, 0.491] | 0.323 [0.322, 0.329] | 0.329 [0.321, 0.347] | 0.325 [0.324, 0.326] | 0.326 [0.321, 0.344] |
| sc_gpu, s | 0.548 [0.539, 0.555] | 0.514 [0.503, 0.776] | 0.514 [0.500, 0.785] | 0.513 [0.504, 0.785] | 0.519 [0.516, 0.720] |
| pathfinder, s | 1.198 [1.190, 1.255] | 0.954 [0.940, 0.958] | 0.949 [0.929, 0.961] | 0.953 [0.941, 0.960] | 1.129 [1.113, 1.163] |
| bilateral, s | 0.310 [0.309, 0.317] | 0.280 [0.272, 0.295] | 0.273 [0.270, 0.292] | 0.280 [0.272, 0.290] | 0.272 [0.271, 0.276] |
| silu, s | 0.306 [0.295, 0.311] | 0.193 [0.189, 0.256] | 0.242 [0.186, 0.249] | 0.198 [0.186, 0.249] | 0.247 [0.240, 0.251] |

The switch acted in no run of the eleven short programs nor under Ollama (`acted=0`): it needs `libtorch_cuda.so` in the process. Their differences are inside the spread of the off rows. The short programs' texts equal native's
in every run. granite's text equals native's in every run; smollm2's native text differs from run to run, and the turbo text is the same with the switch on and off.

## 10. T7's held second patch (CARDBUILD)

Read, not built. It admits ENDCOLLECTIVE and a bounded call through a register in the card's own build of a kernel. On this rig no kernel is refused for either: in all rows above `refused_never` and `refused_off` are 0,
and neither instruction appears in any log. Those forms come with sm_100 and newer builds, so an A10G can neither show a gain nor prove the patch. It needs an sm_120 card.

## 11. Proofs of the tree with TORCHFIRST in the default lists

The tree handed back has `VGPU_HOST_GPU_TORCHFIRST` in `kR28DefaultOn` and in `test_turbo_defaults_r28.cpp`. Against main 9b78cfb09:

| tree | unit tests | stand-in suites | 140 files, no card | 410 + 330 checks |
|---|---|---|---|---|
| 2c2f8fedb: default on, r37-pr b142d471e | 210 of 210, unset and `=0` | 23 of 23, unset and `=0` | 0 different unset, `=0` and `DEFAULTS=0` | - |
| 058922ae7: and merge sort admitted | 210 of 210 | 23 of 23 | 0 different unset and `DEFAULTS=0` | 0 wrong as t4, h100, a100, rtx-pro-6000-server, defaults and `ALL=1` |
| 5af5b5b3d: and r37-pr 6a6c79524 | 210 of 210 | 23 of 23 | 0 different unset | stopped to start the next row |
| 5f741f390: and r37-pr b1c91a7e0, LAUNCHPATH on by default | 210 of 210 | 23 of 23 | 0 different unset and `DEFAULTS=0` | 0 wrong as t4, h100, rtx-pro-6000-server, defaults and `ALL=1` |
| 0c3212a5f: and r37-pr e783139b3, part V | 211 of 211 | 23 of 23 | 0 different unset and `DEFAULTS=0` | not run |
| 6facc67e5: and r37-pr 49c911344, parts K and B | 211 of 211 | 23 of 23 | 0 different unset; `DEFAULTS=0` not run | 0 wrong as t4, defaults and `ALL=1`; other cards not run |

The last three trees were built from empty and proved against a build of the r37-pr head they contain, one step after another, nothing set:

| tree | unit tests | stand-in suites | 140 files, no card | 410 + 330 checks as t4, defaults and `ALL=1` |
|---|---|---|---|---|
| 78a86809f: r37-pr 8cd1eb7a1 (patches 0202, 0203, 0211) | 214 of 214 | 25 of 25 | 0 different unset and `DEFAULTS=0` | 0 wrong |
| 1a873eecc: r37-pr ceb3b5ce7, CARDMEM and ROUTE_FIRSTUSE on by default (the code handed back) | 217 of 217 | 27 of 28: `stopped` failed, below | 0 different unset and `DEFAULTS=0` | 0 wrong |
| ac803c8a3: r37-pr itself with this part folded, LIBSTAY and LIBS2_MORE_SPARSE on by default as well, against 095b45404 | 217 of 217 | 28 of 28 | 0 different unset and `DEFAULTS=0` | 0 wrong |

**The `stopped` suite (0211) failed by its test.** Step 4 checked which policy the router gave the fifth run, which is a matter of a few percent. Repeated 12 times a setting it failed on both trees (`stopped-repeats.tsv`):
1a873eecc 4 on a quiet host and 5 on a busy one, 8 with TORCHFIRST=0, 7 with ROUTE_FIRSTUSE=0; ceb3b5ce7 2, 4, not run, 4. With part F's corrected test (3a3acf917) 20 of 20 pass on both.

`=0` is `VGPU_HOST_GPU_TORCHFIRST=0`. In the checks merge sort ran on the card: as a T4 with `ALL=1` the thrust program sent 134 launches there instead of 76, the PyTorch one 1,442 instead of 1,236.

Rows of 058922ae7, nothing set against `VGPU_HOST_GPU_TORCHFIRST=0`, own profile, 2 series from empty caches, seconds (`final-a10g.jsonl`):

| program | native, run 1 | default, run 1 | `=0`, run 1 | native, runs 1-4 | default, runs 1-4 | `=0`, runs 1-4 |
|---|---|---|---|---|---|---|
| enc | 2.19 [2.18, 2.21] | 2.33 [2.33, 2.33] | 13.76 [13.64, 13.89] | 8.72 [8.71, 8.73] | 9.12 [9.11, 9.13] | 20.80 [20.70, 20.91] |
| mlp | 3.82 [3.82, 3.82] | 4.16 [4.14, 4.17] | 11.93 [11.90, 11.96] | 15.33 [15.32, 15.33] | 15.74 [15.69, 15.79] | 23.57 [23.53, 23.60] |
| miniB | 5.92 [5.92, 5.93] | 7.51 [7.50, 7.51] | 10.61 [10.61, 10.62] | 23.49 [23.30, 23.67] | 28.52 [28.50, 28.53] | 30.90 [30.79, 31.02] |
| h2048 | 5.44 [5.43, 5.45] | 6.34 [6.32, 6.37] | 7.08 [7.07, 7.08] | 21.54 [21.30, 21.77] | 23.88 [23.87, 23.88] | 24.63 [24.62, 24.63] |
| resnet18 | 3.98 [3.97, 3.99] | 4.08 [4.07, 4.09] | 4.05 [4.03, 4.07] | 15.90 [15.87, 15.92] | 16.13 [16.12, 16.13] | 16.15 [16.14, 16.15] |

Settled as a T4, 5 warm and 5 kept runs, seconds (`final-settled-t4.jsonl`):

| program | native | default | A/A | `=0` |
|---|---|---|---|---|
| mlp | 3.87 [3.87, 3.87] | 4.17 [4.17, 4.22] | 4.17 [4.17, 4.23] | 4.18 [4.17, 4.22] |
| miniB | 5.98 [5.88, 5.98] | 7.78 [7.38, 7.78] | 7.73 [7.73, 7.78] | 7.73 [7.68, 7.78] |
| h2048 | 5.47 [5.47, 5.47] | 6.58 [6.58, 6.68] | 6.63 [6.13, 6.63] | 6.58 [6.18, 6.63] |

Rows of 5f741f390, with LAUNCHPATH and TORCHFIRST both on by default, seconds, from empty caches (`merged-a10g.jsonl`, `merged-t4.jsonl`; outputs against native in `merged-verify-*.tsv`, within the bounds of `=0`).
2 series; the gpt and T4 rows are one series each:

| card, program | native, run 1 | default, run 1 | `=0`, run 1 | native, runs 1-4 | default, runs 1-4 | `=0`, runs 1-4 |
|---|---|---|---|---|---|---|
| a10g, enc | 2.20 [2.19, 2.20] | 2.32 [2.30, 2.33] | 13.66 [13.57, 13.74] | 8.77 [8.76, 8.78] | 9.09 [9.07, 9.11] | 20.72 [20.63, 20.81] |
| a10g, mlp | 3.84 [3.83, 3.85] | 4.15 [4.14, 4.15] | 11.96 [11.92, 12.00] | 15.40 [15.39, 15.40] | 15.75 [15.73, 15.78] | 23.65 [23.61, 23.69] |
| a10g, miniB | 5.99 [5.99, 5.99] | 7.21 [7.03, 7.39] | 10.79 [10.71, 10.87] | 23.65 [23.44, 23.85] | 26.35 [25.98, 26.73] | 29.20 [28.91, 29.50] |
| a10g, h2048 | 5.44 [5.42, 5.45] | 6.31 [6.30, 6.32] | 6.86 [6.63, 7.08] | 21.62 [21.43, 21.80] | 22.93 [22.57, 23.30] | 23.67 [23.66, 23.67] |
| a10g, resnet18 | 3.96 [3.95, 3.97] | 4.05 [4.05, 4.06] | 4.09 [4.08, 4.10] | 15.79 [15.77, 15.80] | 16.11 [16.09, 16.12] | 16.19 [16.15, 16.23] |
| a10g, gpt | 5.59 | 5.84 | 214.56 | 22.30 | 22.31 | 232.82 |
| t4, mlp | 3.86 | 5.23 | 28.00 | 15.40 | 18.77 | 41.13 |
| t4, miniB | 5.90 | 9.74 | 12.38 | 23.86 | 32.98 | 33.63 |

Rows of 6facc67e5, one series each, own profile (`last-a10g.jsonl`): run 1, then the sum of runs 1-4, seconds:

| program | native | default | `=0` |
|---|---|---|---|
| enc | 2.18, 8.76 | 2.33, 9.13 | 13.79, 20.87 |
| mlp | 3.84, 15.36 | 4.14, 15.83 | 11.99, 23.64 |
| miniB | 5.52, 23.29 | 7.46, 26.68 | 10.65, 28.44 |
| h2048 | 5.45, 21.87 | 6.35, 23.48 | 7.29, 24.57 |

Rows of 1a873eecc, the code handed back, own profile, 2 series from empty caches, seconds (`fold-a10g.jsonl`, `fold-verify-a10g.tsv`; the same for 78a86809f in `head-a10g.jsonl`, `head-verify-a10g.tsv`):

| program | native, run 1 | default, run 1 | `=0`, run 1 | native, runs 1-4 | default, runs 1-4 | `=0`, runs 1-4 |
|---|---|---|---|---|---|---|
| enc | 2.20 [2.19, 2.20] | 2.32 [2.32, 2.33] | 13.76 [13.76, 13.76] | 8.78 [8.76, 8.79] | 9.14 [9.12, 9.16] | 20.83 [20.81, 20.85] |
| mlp | 3.88 [3.86, 3.89] | 4.13 [4.12, 4.14] | 12.00 [12.00, 12.00] | 15.43 [15.37, 15.48] | 15.79 [15.74, 15.85] | 23.71 [23.67, 23.76] |
| miniB | 5.94 [5.93, 5.96] | 7.24 [7.12, 7.37] | 10.60 [10.58, 10.62] | 23.58 [23.42, 23.74] | 26.32 [26.09, 26.56] | 29.06 [28.96, 29.15] |
| h2048 | 5.46 [5.44, 5.47] | 6.34 [6.33, 6.35] | 7.10 [7.08, 7.11] | 21.88 [21.88, 21.88] | 23.37 [23.35, 23.39] | 24.16 [24.14, 24.17] |

Rows of ac803c8a3, the six defaults of the round together (`six-a10g.jsonl`, `six-verify-a10g.tsv`), medians of 2 series, gpt one first run each; seconds, run 1 and then the sum of runs 1-4:

| program | native | default | `=0` |
|---|---|---|---|
| gpt | 5.59 | 5.81 | 209.51 |
| enc | 2.21, 8.83 | 2.31, 9.11 | 13.89, 20.98 |
| mlp | 3.84, 15.42 | 4.15, 15.71 | 11.98, 23.70 |
| miniB | 5.99, 23.61 | 7.47, 26.47 | 10.58, 29.07 |
| h2048 | 5.46, 21.89 | 6.10, 22.87 | 7.09, 24.12 |

The rows of section 9 and the no-regression rows were taken before the default was set and before the later merges (tree: 2cf8caec3 with this part's admission, switch on by the environment).

Data: `docs/torchfirst-a10g-r37-data/`. Scripts: `scripts/r37-torchfirst/` (`hazard.sh`, `settled.py`, `census.py`, `proofs.sh`).
