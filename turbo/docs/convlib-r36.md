# Round 36 part E4: the card's conv library refused in a first process (patch 0168)

Part N saw processes in which convolutions ran on the host for the whole process, with the line "the card's conv library is not used (the namespace took
thread keys outside those set apart for it)" (turbo/docs/cut120-r36.md, section 6). It looked tied to an empty Triton/Inductor cache. It is not: the
**driver's compute cache** decides. Everything here was measured on one RTX PRO 6000 (sm_120, driver 620.70.10), torch 2.14.1+cu130, cuDNN 9, 16 vCPU,
glibc 2.39, unless it says "inferred". `base` is r36-pr2 at 5eaf45945; `0168` is the same tree with the patch.

## 1. How often, and what it costs

20 processes per row, 10 calls after the first, batch 8, fp16 (`rate.py`, `conv.py`; `rate-base.jsonl`, `rate-fix.jsonl`). "Empty": Triton, Inductor, XDG,
route directory and driver cache all new in each process. ms per call: median [min, max].

| row | loaded, base | ms, base | loaded, 0168 | ms, 0168 |
|---|---|---|---|---|
| resnet18 compile, empty | **0 / 20** | 854 [839, 1235] | **20 / 20** | 3.79 [3.75, 3.82] |
| resnet50 compile, empty | **0 / 20** | 2411 [2401, 2437] | **20 / 20** | 4.48 [4.43, 4.53] |
| resnet18 eager, empty | **0 / 20** | 657 [649, 1052] | **20 / 20** | 1.76 [1.74, 1.78] |
| resnet50 eager, empty | **0 / 20** | 1836 [1706, 3038] | **20 / 20** | 3.90 [3.88, 3.95] |
| resnet18 compile, 4 threads, empty | **0 / 20** | 328 [306, 362] | **20 / 20** | 1.91 [1.87, 1.96] |
| resnet50 compile, 4 threads, empty | **0 / 20** | 833 [828, 836] | **20 / 20** | 3.09 [3.04, 3.24] |
| resnet18 compile, only the driver cache empty | **0 / 20** | 1077 [796, 1081] | **20 / 20** | 3.82 [3.80, 3.92] |
| resnet18 compile, only the driver cache warm | 20 / 20 | 1.07 [1.04, 1.40] | 20 / 20 | 1.07 [1.05, 1.10] |
| resnet18 compile, warm | 20 / 20 | 1.12 [1.10, 1.44] | 20 / 20 | 1.12 [1.10, 1.14] |
| resnet50 compile, warm | 20 / 20 | 1.95 [1.92, 1.98] | 20 / 20 | 1.95 [1.93, 1.98] |
| resnet18 eager, warm | 20 / 20 | 1.93 [1.73, 2.03] | 20 / 20 | 1.73 [1.72, 1.75] |
| resnet50 eager, warm | 20 / 20 | 3.94 [3.89, 4.00] | 20 / 20 | 3.93 [3.87, 3.97] |
| resnet18 compile, 4 threads, warm | 20 / 20 | 1.26 [1.22, 1.43] | 20 / 20 | 1.26 [1.22, 1.28] |
| resnet50 compile, 4 threads, warm | 20 / 20 | 2.47 [2.43, 2.55] | 20 / 20 | 2.48 [2.42, 2.57] |

It is not a matter of chance: 0 of 140 with the driver cache empty, 140 of 140 with it warm; with 0168, 280 of 280. Other work of this part (builds, the audits
and the stress test) ran beside some rows, most of them base's; do not read small differences between warm rows as an effect. The first call (12-22 s with empty
caches) is compilation and does not get much shorter; for "only the driver cache empty" it gets longer (2.2 -> 12.9 s), probably because the card's kernels are now compiled there (inferred).
With empty caches the compiled rows take 2-4 ms more per call over these 10 calls than warm ones; not traced.

## 2. Cause

The card's driver and libraries live in a link namespace with a C library of its own. Both C libraries hand out pthread key numbers from their own tables, but
the values live in the thread, which they share. So 44 numbers are set apart for the namespace (12 under 32, and 32 to 63). `keyaudit.c`, an LD_AUDIT library,
names the owner of every key made in either table:

| owner in the namespace | keys | when |
|---|---|---|
| libcuda.so.1 (the driver) | 4 | at load |
| libcudnn_graph.so.9 | 39 | at load |
| libnvidia-ptxjitcompiler.so.1 | 1 | when the driver compiles a PTX that is not in its compute cache |
| libcudnn_engines_tensor_ir.so.9 | 3 | at its first use, after the load was checked |

- **Driver cache empty:** 4 + 39 + 1 = 44. The check after the load found none left and refused the library for the rest of the process, although no key outside
  the set had been taken.
- **Driver cache warm:** 43, one left, accepted. Then tensor_ir took 3, **two of them (64, 65) outside the set**. The program held the same two numbers (libcupti
  and libtorch_cpu). So the processes that worked were the ones with the overlap.

The PTX that brings the compiler in can be the turbo layer's own: under gdb it was a simulator kernel being compiled on the cold-start thread.
Turbo keeps the driver's compute cache under `XDG_CACHE_HOME`. Part N's script made that new per variant, which fits its first processes. Part R's script did not set it, so
its driver cache was probably warm (inferred).

The same shortage kept cuFFT, cuSOLVER and cuSPARSE off the card in any process that had loaded cuDNN.

## 3. Patch 0168

1. **108 numbers** are set apart: the 12 under 32 and 32 to 127. Logic in `vgpu/host_gpu_r36_nskeys.hpp`.
2. **No number can be on both sides:** the namespace's C library first takes every key it was not given, to the end of its table (1024). A library that asks when all 108 are used
   gets EAGAIN, as from any C library out of keys.
3. The message now says that the calls are computed on the host for the rest of the process and can be hundreds of times slower. It appears without any debug switch,
   unless `VGPU_QUIET` is set (seen by taking the numbers away on purpose). A summary line `host_gpu_nskeys:` gives the keys set apart and used.
4. **A crash this had hidden:** after the first library call on the card the router is dropped (patch 0080), but its record's session points to it; the next kernel turbo refuses
   then saved that record: segmentation fault. On base with a warm driver cache and no history: 2 of 2 runs of `families.py`. Three guards; step 9 of the torchk stand-in suite crashes
   on base and passes with the patch.

No switch: with LIBS2 off (`DEFAULTS=0`) the same 12 keys are set apart as before, and exact mode never reaches this code. No later retry was added: once the keys are gone they stay gone.

**All families at once** (`families.py`: cuBLAS, cuDNN, cuFFT, cuSOLVER, cuSPARSE): base loads none (driver cache empty) or conv and norm only (warm); with 0168 all load, 3 of 3,
**85 of 108 keys used**.

## 4. Is the overlap closed?

By construction, where LIBS2 is on, for keys made through the C library. Checked with the audit (`overlaps.sh`; `overlap-base.md`, `overlap-fix.md`):

| program | numbers on both sides, base | 0168 | most keys used, 0168 |
|---|---|---|---|
| resnet18 / resnet50, compile and eager, driver cache empty | 0 (library refused) | 0 | 47 |
| the same, warm | **2** each | 0 | 46 |
| all five families | **2** | 0 | 85 |
| mini-B | 0 | 0 | 5 |
| one qwen3.5:4b request (Ollama 0.40.21) | 0 | 0 | 4 |
| stress test | **2** | 0 | 46 |

**Stress** (`keystress.py`, `stress.md`): 200 threads at a time for 30 s, each holding values under 12 keys and a thread_local object, running convolutions between
checks, then ending. 3 runs per tree, about 32,000-35,000 threads, 95,000-104,000 convolutions and 2.3-2.5 million checks per run. **With 0168 and without it:** 0 wrong
values, every destructor once, no convolution different. So the overlap did no harm that this test can see, although 64 and 65 were among the test's own keys on base. Whether tensor_ir ever stores
a value under them on such a thread was not looked at.

The version without a card is in `test_turbo_nskeys_r36` (two real C libraries, 2,000 threads), with a control that a number held on both sides does lose the
program's value. Built by hand it also passes under ASan+UBSan and TSan.

What is left: 23 spare keys. A future library set that needs more gets EAGAIN, and how each library takes that is untested. Raising `kNsKeyBlocks` is the remedy.

## 5. No regression

5 kept rounds, `base2` and `fix2` are A/A controls.

| row | native | base | base2 | fix | fix2 |
|---|---|---|---|---|---|
| resnet50 compile, 2,000 calls, ms | 1.305 [1.291, 1.321] | 1.801 [1.781, 1.811] | 1.776 [1.773, 1.780] | 1.778 [1.769, 1.783] | 1.788 [1.764, 1.795] |
| mini-B, first run, wall s | 19.92 [19.91, 20.01] | 22.99 [22.90, 23.07] | 22.96 [22.92, 23.04] | 22.99 [22.91, 23.05] | 22.93 [22.86, 23.01] |
| qwen3.5:4b, decode tokens/s | 207.8 [207.3, 208.3] | 165.8 [165.4, 166.0] | 166.0 [165.2, 166.3] | 165.8 [165.0, 166.3] | 165.9 [165.0, 166.4] |
| qwen3.5:4b, prefill tokens/s | 5477 [5456, 5485] | 2277 [2265, 2282] | 2264 [2254, 2280] | 2479 [2453, 2498] | 2484 [2453, 2491] |
| mini-B, second run, wall s | 19.83 [19.82, 19.93] | 6.68 [6.66, 6.69] | 6.67 [6.62, 6.73] | 6.66 [6.65, 6.70] | 6.69 [6.66, 7.05] |
| mini-B, third run, wall s | 19.79 [19.76, 19.83] | 6.73 [6.67, 6.76] | 6.73 [6.67, 7.11] | 6.71 [6.70, 6.75] | 6.74 [6.71, 6.76] |

resnet50 is 5.9e-4 relative from native in all four turbo variants (as in part R). qwen3.5:4b gives native's text in every run. mini-B gives native's token ids in
every first and second run; in the third runs, 2, 1, 1 and 2 of 5 (base, base2, fix, fix2) end with other ids, so this is not the patch's; not traced. Nearly all of mini-B's launches ran in the
simulator here in every variant (6-16 of 62,662 on the card in first runs, none later), so it says little about the libraries. The qwen3.5:4b prefill
is 9% faster with 0168, the ranges do not meet, and I do not know why.

## 6. Proofs

| | 0168 on 5eaf45945 | merged with r36-pr2 at 9f02594eb |
|---|---|---|
| turbo unit tests | 174 of 174 | 176 of 176 |
| stand-in suites | 17 of 17 | 18 of 18 |
| 140 files against r36-pr2, switches unset | 0 different | 0 different |
| 140 files, DEFAULTS=0 | 0 different | 0 different |
| conv library loaded, empty caches | 140 of 140 | 15 of 15 (resnet18 compile, resnet50 eager, resnet50 compile with 4 threads) |
| stress, 1 run | - | 0 wrong values, every destructor once |

Locally: `apply.sh` clean, `check.sh` 615 files, `turbo-lint.sh` ok. The tables above are from the unmerged tree; the merged tree was timed only in `rate-mrg.jsonl`, whose times agree with
section 1. One context line of patch 0170 (part G4) follows the reworded message; 0170's change is as it was. With 0170's helper holding the libraries (its switch) nothing was measured here.

## 7. Not tested

Other cards and drivers (the key counts are this driver's and this cuDNN's), Python programs that `dlopen` the shim late, training, several cards, libraries that run out of the 108 keys.
