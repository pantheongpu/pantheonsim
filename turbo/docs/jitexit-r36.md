# A JIT compile the program does not live long enough to use (round 36 wave 4 part F, issue #4)

`VGPU_TURBO_JITEXIT=1` (patch 0169, off unless set, both modes, no card involved). Part W found that with the wrapper's JIT, programs of 1 to 6 s lose 5 to
10 % in *every* run (`turbo/docs/issue4-r36.md`, branch `r36-issue4`). Rig: c7i.4xlarge (Xeon 8488C, 8 cores / 16 vCPU), no card, simulated RTX 3060, LTO off.
Scripts: `scripts/r36-w4-jitexit/`. Data: `docs/jitexit-r36-data/`.

**Result**, default threads, 114 programs, time without the JIT over time with it: first run 0.976 to 0.992, warm runs 0.992 to 1.027; programs more than 3 % slower on warm runs 30 to 7 (10 when
the JIT is off on both sides). The outputs do not change. **Recommendation: on by default**, if a compiler running on for some seconds after the program is acceptable; else `defer,skip,late,batch`, which leaves
nothing behind: it takes away the loss but not much more (section 3, last table).

## 1. Why they lose: three causes, not one

**A compile that is cancelled at every exit (confirmed).** Runs 1 to 5 on one cache, the JIT's own log, compiler CPU from `/proc` (`evidence.tsv`, single runs, default threads):

| program | JIT off, s | with it, s | compiles started / finished / cancelled, each run | from the cache | compiler CPU a run, s | the whole compile, s |
|---|---:|---|---|---:|---|---:|
| histogram | 3.13 | 3.33 to 3.39 | 1 / 0 / 1 | 0 | 1.7 to 2.4 | 2.1 |
| radixSortThrust | 6.46 | 6.71 to 6.83 | 1 / 0 / 1 | 0 | 6.0 to 6.7 | 18.7 |
| segmentationTreeThrust | 3.41 | 3.66 to 3.80 | 1 / 0 / 1 | 0 | 2.4 to 3.4 | 10.5 |

After every run the cache held the choice of regions (`.sel`) and no object. From the second run on the compile starts at the section's first lookup and runs to the exit.
*The whole compile* is one run that waited for it (`fill.tsv`). histogram's needs 2.1 s alone but was cut off after 2.4 s beside 16 busy threads.
Objects are already kept one by one, as each section's compile ends: there is no partial progress to save.

**Counting (new).** JACOBI1D, dct8x8 and radixsort2 start no compile in any run. When a section counts towards its threshold, every thread adds to the same few counters.
In sortingNetworks' second run (first section compiled, second counting) that one function, `Unit::note`, was 24 % of the CPU samples, and the run took 4.56 s against 3.62 s.

**The sample (new).** Every section's first 50,000 warp instructions run in the slower hook loop, and its regions are looked for before it runs at all. A program of 4 to 10 ms
loses 6 to 12 % to that (`small-late.md`: 0.93 in the geometric mean of ten; 0.97 with a sample of 1,000 instructions).

## 2. What the switch does

| word | effect |
|---|---|
| `detach` | a compile running at the exit goes on after the program (own process group, nice 10, a CPU limit, no descriptor of the program's but the key's lock, no `LD_PRELOAD`). It leaves `<key>.fin`; the next lookup checks and installs it. |
| `defer` | a compile starts only after its predicted time has passed (0.3 s + 13 ms an op, fitted on this rig). A program that ends first starts it at the exit instead, at SCHED_IDLE, at most two. |
| `skip` | attempts that did not finish are noted in `<section>.try`. After two (one without `detach`) the next run waits a quarter longer than the longest attempt before it compiles, so a program of the same length starts none. This is for places where a left process is killed, such as a container. |
| `late` | a section starts on the plain loop; its regions are looked for and sampled after 400,000 warp instructions. The bar for that sample is 360 per thousand, not the engine's 400: see below. |
| `batch` | a thread adds up its counts by itself, 1,024 instructions at a time; of a waiting section one warp in eight is counted, for eight. |

`1` is all five; a list of words picks some. Two more are for measuring: `idle` (every compile at SCHED_IDLE) and `wait=N` (wait up to N ms at the exit).

**The late sample's bar.** The engine compiles a section when 400 of 1,000 instructions in its sample could run in generated code. The same section can read lower later than at its
start: jacobiCudaGraphs 407 to 424 at the start and 382 to 401 late, sortingNetworks 421 to 430 and 392 to 407. With the bar left at 400 the first of these was declined in most runs and
lost its 1.22x (found in the first full pass, `v1/`). 360 is set on those two programs only. The late sample is also the better one: bf16TensorCoreGemm reads 414 at its start and 32 later,
tf32TensorCoreGemm 523 and 202; the engine compiles both and neither gets faster (`share.tsv`).

**Alternating sections.** The engine drops a thread's part of a wait when the thread goes on to another section, so a program that goes round two kernels in launches shorter than a batch may
never compile either. With `batch` a thread keeps a remainder for each of 64 slots. Two sections that fall into one slot still have the old behaviour (10 of 80 runs of the engine's test of it).

Only when and where a compile runs changes, not what it makes. **What to know before making it a default: a compiler can outlive the user's program**, here by up to about 20 s of one core
at low priority. A process that waits for the program, or for its output to close, does not wait for the compiler (tested). The compiler is started without the program's `LD_PRELOAD` and `LD_AUDIT`: a preloaded library that writes a file as its process ends
wrote it a second time when the compiler ended, over the program's own (found by the 140-file proof, whose hash of the downloads is such a library; five files read "no downloads").

## 3. Which options pay

13 programs that compile something, default threads, geometric mean of time without the JIT over time with it (above 1 is faster), 2 to 3 runs a cell. Here `1` was still
detach+defer+skip (`late` and `batch` came after). *First*: empty cache. *Second*: straight after it. *Warm*: once no compiler is left. Data: `scan.tsv`.

| | without the JIT, again | JIT, no switch | skip | detach | detach+defer+skip | detach+idle |
|---|---:|---:|---:|---:|---:|---:|
| first | 1.010 | 0.958 | 0.961 | 0.958 | 0.991 | 0.981 |
| second |  | 0.993 | 1.022 | 1.016 | 1.022 | 1.002 |
| warm |  | 1.020 | 1.050 | 1.144 | 1.149 | 1.140 |
| programs more than 3 % slower, first / second / warm | 0 | 7 / 6 / 6 | 8 / 2 / 1 | 8 / 5 / 0 | 2 / 2 / 0 | 5 / 3 / 0 |

* `detach` is what makes the warm runs fast; `skip` alone only stops the loss. `defer` is what makes the first run cheap.
* Waiting at the exit (the task's option (a)) was built (`wait=N`) and not measured: of the eight compiles timed whole, 0.8 to 18.7 s, only histogram's was within 0.3 s of its end at the exit
  (inferred from the compile times).
* Lower priority for every compile (`idle`) helped the first run less than `defer` did and gave up the second run's gain (1.002 against 1.016), so it is not in `1`.

**Without leaving a compiler behind.** `defer,skip,late,batch` against `1`, 14 programs that compile something, 14 vCPUs while the proofs ran on another core, 3 runs a cell
(`nothing-left.tsv`; the merged tree):

| | A/A | JIT, no switch | `1` | `defer,skip,late,batch` |
|---|---:|---:|---:|---:|
| first | 1.001 | 0.969 | 0.997 | 1.000 |
| second | | 0.972 | 1.014 | 1.004 |
| warm | | 1.001 | 1.173 | 1.009 |
| more than 3 % slower, first / second / warm | 0 | 7 / 6 / 5 | 1 / 2 / 0 | 1 / 2 / 2 |

## 4. The full list

Part W's list (124 programs; those over 40 s, or 60 s at one thread, are left out), simple mode, geometric mean of time without the JIT over time with it. 5 runs a cell under 1 s, 3
under 10 s, 2 above (one thread: 3, 2, 1). Without the switch the JIT is as the wrapper sets it. Per program: `simple-td.md`, `simple-t1.md`, `turbo-t1.md`.

**Default threads (16)**

| programs | n | A/A | first: no switch | first: on | second: no switch | second: on | warm: no switch | warm: on |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 114 | 1.003 | 0.976 | 0.992 | 0.990 | 1.002 | 0.992 | 1.027 |
| under 1 s | 85 | 1.003 | 0.969 | 0.985 | 0.981 | 0.992 | 0.978 | 1.001 |
| 1 to 3 s | 14 | 0.999 | 0.990 | 0.991 | 0.984 | 0.990 | 0.996 | 1.070 |
| 3 to 10 s | 9 | 1.000 | 0.964 | 0.992 | 0.995 | 1.023 | 1.025 | 1.141 |
| 10 s and over | 6 | 1.011 | 1.080 | 1.105 | 1.141 | 1.148 | 1.144 | 1.155 |
| that compile something | 23 | 1.000 | 0.995 | 1.021 | 1.023 | 1.041 | 1.039 | 1.151 |
| that compile nothing | 91 | 1.004 | 0.972 | 0.985 | 0.982 | 0.992 | 0.980 | 0.998 |
| more than 3 % slower | 114 | 10 | 36 | 18 | 31 | 14 | 30 | 7 |
| sum of medians, s (off 218.7) |  | 217.1 | 214.6 | 210.4 | 208.9 | 205.6 | 206.1 | 198.5 |
| CPU s, with what ran on after (off 2239) |  | 2216 | 2195 | 2191 | 2152 | 2171 | 2132 | 2031 |

**One simulator thread (two physical cores a program)**

| programs | n | A/A | first: no switch | first: on | second: no switch | second: on | warm: no switch | warm: on |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 111 | 0.999 | 0.995 | 1.004 | 1.015 | 1.027 | 1.022 | 1.033 |
| under 1 s | 66 | 0.998 | 0.974 | 0.985 | 0.982 | 0.995 | 0.988 | 0.996 |
| 1 to 3 s | 20 | 0.997 | 0.996 | 0.999 | 0.996 | 0.997 | 0.997 | 0.994 |
| 3 to 10 s | 7 | 1.006 | 1.001 | 0.999 | 1.116 | 1.095 | 1.141 | 1.143 |
| 10 s and over | 18 | 1.002 | 1.074 | 1.086 | 1.126 | 1.163 | 1.139 | 1.181 |
| that compile something | 20 | 1.001 | 1.066 | 1.077 | 1.156 | 1.181 | 1.176 | 1.216 |
| that compile nothing | 91 | 0.998 | 0.981 | 0.989 | 0.986 | 0.996 | 0.990 | 0.996 |
| more than 3 % slower | 111 | 7 | 23 | 11 | 15 | 7 | 12 | 3 |
| sum of medians, s (off 495.5) |  | 494.3 | 464.9 | 466.5 | 445.3 | 439.2 | 439.7 | 431.7 |
| CPU s, with what ran on after (off 495) |  | 494 | 540 | 529 | 462 | 439 | 439 | 431 |

**Turbo mode without a card, one simulator thread** (over 40 s left out; the proofs ran on another core at the same time)

| programs | n | A/A | first: no switch | first: on | second: no switch | second: on | warm: no switch | warm: on |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 109 | 1.002 | 0.992 | 1.001 | 1.011 | 1.020 | 1.013 | 1.029 |
| under 1 s | 69 | 1.002 | 0.976 | 0.988 | 0.982 | 0.990 | 0.983 | 0.989 |
| 1 to 3 s | 17 | 0.999 | 0.994 | 0.990 | 0.991 | 0.995 | 0.992 | 0.996 |
| 3 to 10 s | 12 | 1.001 | 1.007 | 1.009 | 1.092 | 1.119 | 1.123 | 1.171 |
| 10 s and over | 11 | 1.006 | 1.079 | 1.095 | 1.146 | 1.152 | 1.131 | 1.206 |
| that compile something | 18 | 1.003 | 1.055 | 1.064 | 1.154 | 1.177 | 1.167 | 1.247 |
| that compile nothing | 91 | 1.002 | 0.980 | 0.989 | 0.985 | 0.991 | 0.986 | 0.991 |
| more than 3 % slower | 109 | 4 | 23 | 11 | 16 | 8 | 21 | 7 |
| sum of medians, s (off 335.3) |  | 333.8 | 317.3 | 314.7 | 303.0 | 299.1 | 303.4 | 289.4 |
| CPU s, with what ran on after (off 335) |  | 333 | 353 | 341 | 318 | 299 | 315 | 289 |

The programs that lost on every run, and others that move (default threads; time without the JIT, median and range of 3, s):

| program | s | first: no switch | on | second: no switch | on | warm: no switch | on | objects, warm |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| histogram | 3.046 [3.042, 3.324] | 0.929 | 0.996 | 0.920 | 1.014 | 0.924 | 1.122 | 0/2 |
| radixSortThrust | 6.088 [6.077, 6.110] | 0.933 | 0.998 | 0.919 | 0.961 | 0.918 | 1.111 | 0/1 |
| segmentationTreeThrust | 3.346 [3.339, 3.351] | 0.929 | 0.987 | 0.903 | 0.945 | 0.901 | 1.166 | 0/2 |
| mergeSort | 1.557 [1.552, 1.572] | 0.957 | 0.993 | 0.949 | 0.979 | 0.941 | 1.174 | 0/1 |
| JACOBI1D | 1.276 [1.274, 1.280] | 0.982 | 0.987 | 0.982 | 0.975 | 0.965 | 0.992 | 0/0 |
| dct8x8 | 0.268 [0.267, 0.271] | 0.994 | 0.995 | 0.991 | 0.999 | 0.999 | 1.002 | 0/0 |
| radixsort2-cuda | 0.999 [0.960, 1.083] | 1.057 | 0.970 | 0.990 | 1.012 | 1.061 | 0.963 | 0/0 |
| reduction | 1.064 [1.059, 1.067] | 1.002 | 1.000 | 1.001 | 0.975 | 1.000 | 1.470 | 0/1 |
| black-scholes-cuda | 8.757 [8.754, 8.767] | 0.980 | 0.996 | 0.980 | 0.995 | 0.976 | 1.148 | 0/1 |
| sortingNetworks | 3.533 [3.526, 3.540] | 0.983 | 0.991 | 0.795 | 1.016 | 1.005 | 1.037 | 2/2 |
| jacobiCudaGraphs | 4.570 [4.569, 4.603] | 0.967 | 0.990 | 1.231 | 1.052 | 1.219 | 1.230 | 1/1 |
| alignedTypes | 5.399 [5.374, 5.415] | 0.887 | 0.915 | 1.085 | 1.062 | 1.132 | 1.175 | 3/3 |
| LU | 5.958 [5.913, 6.049] | 1.103 | 1.061 | 1.229 | 1.225 | 1.226 | 1.231 | 1/1 |
| simpleHyperQ | 15.592 [15.569, 15.616] | 1.572 | 1.737 | 1.956 | 1.958 | 1.952 | 1.960 | 1/1 |

* Warm runs: the lowest class is 0.994 (1 to 3 s at one thread, its control 0.997); the others are 0.996 or more. The long programs keep their gain.
  In turbo mode programs under 1 s still lose about 1 % (0.989, control 1.002; 0.983 without the switch).
* First runs: the loss goes from 2.4 to 0.8 % in the mean at default threads, and from 36 to 18 programs more than 3 % slower; the control has 10, so that many are noise.
* Still open: a run straight after a first one shares the machine with the compiler the first left (segmentationTreeThrust 0.945, radixSortThrust 0.961), alignedTypes' first run (0.915),
  and atomicPerf, 7 to 9 % slower with the JIT whatever the switch says (not looked into). ADI's times fall in two groups and its control moves by 10 to 27 %, so its row says nothing.
* What `defer` gives up: a long program's compile starts later or only at the exit. LU's first run 1.103 to 1.061, jacobiCudaGraphs' second run 1.231 to 1.052.
* Outputs: the same in every run of every program whose output does not depend on the clock or on thread order. Up to six programs a pass differ between runs with no JIT as well.
  fp16ScalarProduct seeds its input from the clock. In the first full pass tf32TensorCoreGemm differed once: its own `TFLOPS` line, which rounds to 0.01 or 0.02 (checked by hash).
* The two simple-mode passes were timed before the compiler lost the program's `LD_PRELOAD` (no program here has one) and before the last merge of `r36-pr2`; the turbo pass and all proofs after both.
* The first full pass (`v1/`) ran before the late sample's bar and the counts of alternating sections were fixed, and timed first runs straight after copying the cache, which costs a program
  of some ms 3 to 5 ms with or without the switch. This pass has an untimed run in between. Part W's first-run figures for such programs (bfs 0.69) have the same flaw (inferred).


## 5. Proofs

On the final code, merged with `r36-pr2` at 5cc2fbedc (branch commit b4227d05f; the later merge was only checked to apply) (`scripts/r36-w4-jitexit/proofs.sh`; the base is the same tree without 0169):

| | switch unset | on |
|---|---|---|
| CI's unit test selection | 181 of 181 (12 checks of 0169 in one of them) | |
| the engine's JIT tests: jit, cold, threads, resid | 25, 8, 4, 7: all | all |
| the engine's test_jit_wait, test_jit_share | 3 of 3, 6 of 6 | **1 of 3, 2 of 6** |
| stand-in suites | 19 ok, 0 failed | 19 ok, 0 failed |

The six that fail with the switch on check the policy it changes: that a section is in the hook loop from its start (`late`), that every count is shared at once and that a remainder is dropped
(`batch`). With `detach,defer,skip` all nine pass. If the switch becomes a default, these tests must run with `VGPU_TURBO_JITEXIT=0`.

140 files (hash of the downloads and counters of 35 programs and kernels, simple and turbo without a card), base against this tree:

| run | different | compiled objects in the two caches after it |
|---|---:|---:|
| switch unset | 0 | 0 |
| VGPU_HOST_GPU_DEFAULTS=0 | 0 | 0 |
| on, empty cache | 0 | 1 |
| on, again: with the objects the first left | 0 | 9 |
| on, every section of 1 million instructions compiled in the run | 0 | 32 |

Without the switch these programs, like the short ones above, cancel all their compiles: the first two rows compare no compiled code. The last two do.

## 6. Not tested

* Turbo mode at default threads, and turbo with a card.
* Machines with few cores, containers that kill what a program leaves behind (only the unit test's `skip` case), many programs at once on one cache, AMD.
* Whether the 0.3 s + 13 ms an op of `defer` holds on another CPU or compiler; it was fitted on the compiles of `fill.tsv` here.
* `wait=N`, and `late` with other lengths than 100,000 and 400,000 instructions.
