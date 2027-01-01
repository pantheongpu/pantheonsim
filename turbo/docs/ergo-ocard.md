# Ollama's own PTX kernels on the host card (round 17, part 4)

Round 15 (`turbo/docs/ergo-card.md`) left the card with the cuBLAS products only: every kernel of Ollama (ggml-cuda) stayed in the simulator, because all of its
modules are PTX and three things were missing for PTX ("Not built", part (a) there). This round builds them, as patch
`turbo/patches/0032-ptx-own-kernels.patch` and `turbo/files/include/vgpu/host_gpu_ptxcard.hpp` (nothing in `engine/` is edited). Raw data:
`docs/ergo-ocard-data/`. Scripts: `scripts/r17/`.

Rig: `i-0xxxxxxxxxxxxxxxx` (us-west-2, g5.4xlarge: NVIDIA A10G 23 GiB, driver 620.70.06, AMD EPYC 7R32 with AVX2 only, 16 vCPU, Linux 7.0.0-1018-aws, CUDA
13.2 toolkit), Ollama 0.21.0. `base` is `r15-ergo-fold` as it is (patches 0001 to 0029; it built on the rig with no change, and the 15 host-GPU and turbo
unit tests selected passed), `final` is the same tree with 0032. Both were built on the rig from a clean copy.

## 1. Result

Five alternating rounds, each run a fresh server under `taskset -c 0-15`, median (lowest to highest). "first" is the first request of its kind in a fresh
server, "warm" the same kind of request again with another prompt (`scripts/r15/r15_ollama.py`, 8 decode tokens). `turbo, no card` is the wrapper on a machine
where it sees no card (`VGPU_ENTERPRISE_NVIDIA_DEV` names a file that is not there). `turbo r15` is the `base` build with the card as round 15 left it
(cuBLAS products there, every PTX kernel in the simulator); `again` is the same variant a second time (the A/A control). `0032 off` is the `final` build with
`VGPU_HOST_GPU_PTX_CARD=0`.

| Workload | simple | turbo, no card | turbo r15 | turbo r15 again | 0032 off | **turbo with 0032** | 0032 over r15 | 0032 over no card |
|---|---|---|---|---|---|---|---|---|
| Ollama granite3.1-moe:1b, warm prefill tok/s | 7.54 (7.39 to 7.70) | 11.91 (11.71 to 12.11) | 11.80 (11.75 to 11.88) | 11.83 (11.67 to 12.04) | 11.81 (11.74 to 11.89) | **864.34** (854.12 to 891.83) | 73.23x | 72.59x |
| Ollama granite3.1-moe:1b, warm decode tok/s | 0.307 (0.294 to 0.309) | 0.663 (0.659 to 0.667) | 0.660 (0.656 to 0.666) | 0.663 (0.654 to 0.671) | 0.663 (0.659 to 0.668) | **15.392** (14.679 to 15.548) | 23.32x | 23.20x |
| Ollama granite3.1-moe:1b, first prefill tok/s | 6.60 (6.48 to 6.64) | 10.18 (9.99 to 10.21) | 9.53 (9.44 to 9.70) | 9.60 (9.55 to 9.75) | 9.55 (9.38 to 9.57) | **89.54** (88.82 to 90.44) | 9.39x | 8.80x |
| Ollama granite3.1-moe:1b, first decode tok/s | 0.307 (0.295 to 0.309) | 0.663 (0.659 to 0.669) | 0.650 (0.647 to 0.654) | 0.651 (0.645 to 0.653) | 0.650 (0.642 to 0.653) | **8.862** (8.798 to 8.952) | 13.63x | 13.36x |
| Ollama granite3.1-moe:1b, load s | 21.66 (21.45 to 22.37) | 14.64 (14.48 to 14.99) | 17.24 (17.03 to 17.36) | 17.28 (16.86 to 17.48) | 17.24 (16.83 to 17.61) | **5.67** (5.64 to 5.70) | -11.57 s | -8.97 s |
| Ollama smollm2:135m, warm prefill tok/s | 30.47 (30.31 to 31.12) | 62.58 (61.72 to 63.02) | 72.92 (72.56 to 73.90) | 73.83 (73.62 to 74.86) | 73.01 (72.63 to 74.48) | **295.33** (292.88 to 299.75) | 4.05x | 4.72x |
| Ollama smollm2:135m, warm decode tok/s | 1.144 (1.123 to 1.159) | 1.414 (1.405 to 1.418) | 1.412 (1.409 to 1.422) | 1.417 (1.411 to 1.431) | 1.418 (1.406 to 1.422) | **29.496** (28.784 to 29.785) | 20.90x | 20.86x |
| Ollama smollm2:135m, first prefill tok/s | 25.11 (24.96 to 25.49) | 55.94 (55.08 to 56.21) | 50.42 (49.97 to 50.57) | 50.56 (49.85 to 50.70) | 50.43 (49.82 to 50.98) | **90.88** (90.83 to 92.19) | 1.80x | 1.62x |
| Ollama smollm2:135m, first decode tok/s | 1.146 (1.115 to 1.158) | 1.409 (1.406 to 1.417) | 1.225 (1.218 to 1.239) | 1.236 (1.232 to 1.241) | 1.225 (1.217 to 1.233) | **13.084** (12.871 to 13.199) | 10.68x | 9.28x |
| Ollama smollm2:135m, load s | 4.47 (4.37 to 4.47) | 3.10 (3.09 to 3.12) | 4.42 (4.13 to 4.43) | 4.42 (4.41 to 4.47) | 4.41 (4.39 to 4.45) | **3.93** (3.91 to 3.94) | -0.49 s | +0.83 s |

Token counts: granite 244 / 263 prompt tokens (first / warm) and 8 decode tokens in every variant; smollm2 181 / 200 prompt tokens, and 2 decode tokens
in every variant but `turbo with 0032`, which decodes 8 (the model stops after "Once" on the simulator in both modes, as rounds 12 and 15 saw; on the card it
does not, see section 4). Runs used: 5 per variant, except smollm2 `turbo r15 again` with 4: in its first run Ollama found no GPU and ran on its CPU back
end (`library=cpu` in the server log, `docs/ergo-ocard-data/backends.txt`; 115 tok/s decode), which is not a run of the simulator. That log was overwritten
before it was read. A start-up crash of the runner would explain it: one run of section 5 crashed that way before any launch
(`docs/ergo-ocard-data/crash-low_floor-granite.txt`, a segmentation fault inside `ggml_backend_load_all_from_path`), the crash round 17's patch 0035 is
about (`setenv` on the driver-start thread of base patch 0008).

What the table says:

* **Both models run on the card now.** granite3.1-moe:1b, which got nothing from the card in round 15 (4-bit weights, no cuBLAS product), goes from 0.66
  to 15.4 tok/s warm decode and from 11.8 to 864 tok/s warm prefill; smollm2:135m from 1.41 to 29.5 tok/s and from 72.9 to 295 tok/s. A logged granite
  run has all 6,015 launches on the card and none kept (`check-granite3.1-moe.txt`); a logged smollm2 run 3,762 on the card and 418 kept by the size
  policy (`check-smollm2.txt`).
* **A fresh server pays for the first use of each kernel**, as in round 15: the first prefill and decode are 89.5 and 8.9 tok/s for granite (warm: 864 and
  15.4), 90.9 and 13.1 tok/s for smollm2 (warm: 295 and 29.5). They are still 9.4x / 13.6x and 1.8x / 10.7x the round-15 build's.
* **Load is shorter**, because loading a model launches kernels too: granite 17.2 s to 5.7 s, smollm2 4.4 s to 3.9 s. That is with the driver's compile
  cache filled; section 5 has the first time ever.
* **With 0032 built and switched off the numbers are round 15's** (`0032 off` against `turbo r15` and its A/A: inside the spread in every row).
* The card's presence alone, before this patch (`turbo r15` against `turbo, no card`): +1.3 s load for smollm2 and +2.6 s for granite, first prefill 0.90x
  and 0.94x, first decode 0.87x and 0.98x; warm prefill of smollm2 1.17x (the cuBLAS products), everything else of the warm server inside 1%.
* For scale, Ollama on the same card with no simulator (`native.jsonl`, one run, not pinned): granite 16,496 tok/s prefill and 393 tok/s decode, smollm2
  35,477 and 628. Turbo with 0032 is at 5% and 4% of that for granite (prefill, decode) and 1% and 5% for smollm2: what is left is the per-launch work of
  the runtime (the cost test, the map read, pushing what the host wrote), not the kernels, which take 0.05 to 0.1 ms each on the card.

## 2. Why the kernels stayed in the simulator

Ollama 0.21.0's `libggml-cuda.so` registers 27 modules, each PTX only (`.version 9.0`, `.target sm_86`, 49 MB of text in all, the largest 3.5 MB). The
runtime gives the card such a module as text, which the driver compiles into a module of its own (patch 0019). Four things kept every launch in the simulator;
the first three are the ones `turbo/docs/ergo-card.md` named, the fourth showed up when they were gone:

1. **Module variables.** The driver gives the card's module its own copy of every `.global` variable, and two copies cannot both be the truth, so a module
   whose code names a variable was refused. ggml's quantisation kernels read 11 constant tables (`ksigns_iq2xs`, `kvalues_iq4nl`, ...) and several modules
   have unnamed constants; one module names 57 variables.
2. **No instruction count.** The size policy of patch 0020 costs a launch by the kernel's static instruction count, which only a SASS image gave. A PTX
   kernel had count 0, so the policy never found that it pays.
3. **No record of what a launch wrote.** After a launch on the card every tracked chunk became the card's alone (`card_launched`), and the next launch the
   simulator ran pulled all of it back. With a model's weights tracked that is the whole model per launch.
4. **nvcc's call statement.** nvcc writes a call over several lines (`call.uni (retval0),` then the callee on the next). The card scan of 0019 reads a
   statement a line and took such a call for a call through a pointer, class `never`. Every `flash_attn_*` kernel (the attention; it has a `vprintf` on an
   error path) was refused for it.

## 3. What patch 0032 does

All of it is in the text the card is given and in the launch path of `src/runtime/host_gpu.cpp`; the simulator's own image of the module, its interpreter and
its memory are untouched. The text part (`host_gpu_ptxcard.hpp`) has no driver in it and is what the unit test runs.

**Variables at the simulator's addresses.** The brief asked for constant globals copied to the card. What is built is more general and needs no proof that a
variable is constant: the card reads the simulator's copy. `ptx_card_rewrite` replaces every `mov.u64 %r, <variable>` by
`ld.global.u64 %r, [__vgpu_ocard_tab+8*(i+1)]`, a load from a table the rewritten module declares (`.visible .global .align 8 .u64 __vgpu_ocard_tab[N+1]`).
After the driver has loaded the module the runtime finds the table (`cuModuleGetGlobal`) and writes the SIMULATOR's address of each variable into it (from
the launch's `exec::SymbolTable`, which `try_launch` now receives). The simulator's variables live in device memory like any allocation, so the window
mirrors them and the write record covers a kernel that stores to one. The card's own copy of each variable stays declared and is never named. The table is
written again when an address changes (a module loaded twice, `table_writes` in the summary line). A variable named in any other way than a plain `mov` of
its address makes the parser refuse the module; in Ollama's 27 modules every use is such a `mov`.

**An instruction estimate.** `ptx_card_scan` counts the instruction statements of each `.entry` body and of every function it can call (each once; labels,
declarations and scopes are none), and notes a branch to an earlier label as a loop. The verdict of a PTX kernel carries the count, so `policy_pays` of 0020
costs it as it costs a SASS kernel. It is a static count of PTX statements, not of machine instructions and not a run-time count.

**A card-side record of what a launch wrote.** The rewrite puts, before every `st`, `atom` and `red` whose space is global memory (not `.local`, `.shared`
or `.param`), seven statements that set one byte of a map: `map[(address - window base) >> 16]`, if the cell is inside the map, under the store's own guard
(a store that does not happen records nothing). The map is 16 MiB on the card (one byte per 64 KiB chunk, 2^24 cells, 1 TiB of window), allocated once; its
address is entry 0 of the table. After the launch `read_wmap` reads the map's spans that cover tracked ranges (`wmap_spans` joins near ranges into few
copies), makes only the chunks it names the card's (`Where::Card`), and clears what it read. Everything else stays as it was: chunks the card was given and
did not write stay shared, so the simulator's next launch pulls only what the card changed. A module the parser cannot read, or a machine where the map
cannot be allocated, falls back to round 15's behaviour (every chunk the card's).

**The policy.** Two changes, both only for a recorded PTX kernel under the 0020/0029 policy:
* its cost test is charged what the kernel's last card launch moved (bytes pushed and bytes written, `PtxCardHistory`; nothing the first time) and not
  every tracked byte, which is what an unrecorded launch has to be charged;
* the **streak** rule: while the card holds chunks that are its alone (a recorded launch left them and the simulator has not run a launch since), the next
  eligible recorded kernel goes to the card whatever its size. Keeping it would first bring those chunks back, and a model's forward pass is a chain of
  small kernels each reading what the last wrote. `VGPU_HOST_GPU_PTX_STREAK=0` takes the rule away.

**The scan.** With the variable set given, `scan_ptx_for_card` reads the callee of a call from the next line when the call's own line has none.

Switches (all default to the size policy's state, as `VGPU_HOST_GPU_KEEP` and `_GEMM` do, so nothing changes without the wrapper's turbo mode and a card):
`VGPU_HOST_GPU_PTX_CARD=0` (all of the above off: the launch path, the scan and the card's text are round 15's), `VGPU_HOST_GPU_PTX_RECORD=0` (variables
only; a launch makes every chunk the card's), `VGPU_HOST_GPU_PTX_STREAK=0`, `VGPU_HOST_GPU_PTX_CHECK=N` (section 4), `VGPU_HOST_GPU_PTX_DUMP=<dir>` (the
original and the rewritten text of each module). The summary has one more line, `host_gpu_ptxcard:` (modules, variables relocated, store sites, launches,
launches sent by the streak rule, MiB written, map bytes read and seconds, load seconds, table writes, check counts).

## 4. Bits and correctness

* **Simple mode and card-less turbo keep their bits.** `scripts/r17/ocard_prove.sh` runs `scripts/r6prove/prove.sh` for both builds and compares every D2H
  hash and counter file: 70 runs per build (the 16 whole programs and the 19 `bench_turbo` kernels, each in simple and in turbo, `sm_90` code on the H100
  profile), 140 files, **0 different**, no run failed (`docs/ergo-ocard-data/prove.txt`). `prove.sh` runs the shims without `vgpu-enterprise`, so no card
  is used. The new code is reached only in host-GPU turbo with the size policy (`ptxcard_on`); the one hunk outside `host_gpu.cpp` that runs elsewhere
  passes a pointer.
* **Turbo with the card does not keep the simulator's bits, and with this patch most of a PTX program's arithmetic is the real card's.** That was already
  true of every SASS kernel turbo sends there. What can be said of Ollama:
  * granite3.1-moe:1b gives `'Once upon a time, in the vast'` and `' began to read. The first recipe was'` in all 5 runs with 0032 and in the 3 runs of
    each variant of section 5. That is, token for token, what Ollama gives on the A10G with no simulator (`native.jsonl`) and what simple mode gives. Turbo
    without 0032 gives another second text (`' began to read. He was ama'`) in every one of its 20 runs and another first text in 3 of them (the host threads
    of earlier patches).
  * smollm2:135m gives a different text in almost every run with 0032 (`table-smollm2.md`: five runs, four first texts, some of them broken words). **So
    does Ollama on the card with no simulator**: four native runs gave three first texts and four second texts, with the same kind of broken words
    (`native-repeat.jsonl`: `'Once upon a time in therocessing and'`, `'Once upon a time, there was a'` twice, `'Once upon a time, there were dragons'`).
    The model is not repeatable on this card at temperature 0, with or without the simulator, so its text proves nothing either way here; the simulator
    alone gives `'Once'` and stops, in both modes. Why the card is not repeatable for this model was not looked into.
* **The write record against the card's memory** (`scripts/r17/ocard_check.sh`, `VGPU_HOST_GPU_PTX_CHECK=N`): after every Nth recorded launch every tracked
  chunk the record did NOT name is read back from the card and compared with the simulator's bytes. A store the record missed, or a chunk the card was not
  given after the host wrote it, is a difference; one found is reported, counted and repaired. smollm2, every launch checked: 3,762 recorded launches, **0
  differences**. An earlier smollm2 run before the call fix (attention in the simulator): 6,937 launches, 0 differences. granite, every 25th launch checked
  (every launch takes 0.5 s there): 6,015 recorded launches, about 240 checks, **0 differences** (`check-*.txt`). A difference stays until the chunk is
  written again, so a sparse check still finds a miss; it only names the wrong kernel.
* **Unit test** `tests/unit/test_turbo_ptx_card.cpp` (8 tests, in the `turbo` workflow's CPU-turbo step; no driver or card needed): the scan's counts on a
  module laid out as nvcc lays it out (prototype and call over several lines, scopes that share a line with statements); the rewrite's text; the rewritten
  kernel against the original in the simulator's own PTX interpreter, 2 blocks of 64 threads with guarded stores, an atomic, a reduction and a store in a
  called function (same bytes, the card's own copy of the variable never read, the map naming exactly the cells stored to); the parser's refusals; the scan
  admitting a module for its variables and still refusing a `.const` one; span and chunk arithmetic; the charge of `PtxCardHistory`. It passed on the rig
  (8 of 8), with `test_host_gpu_logic` (149 of 149) on the same build.
* All 27 of Ollama's modules scan and rewrite, and all 27 rewritten texts assemble with `ptxas -arch=sm_86` as well as load in the driver.

## 5. The parts, and the first time ever

**The parts taken away one at a time** (`scripts/r17/ocard_extra.sh`, 3 alternating runs, median; `parts-*.txt` has the ranges):

| | granite warm prefill | granite warm decode | granite load s | smollm2 warm prefill | smollm2 warm decode | smollm2 load s |
|---|---|---|---|---|---|---|
| 0032 as it is | 872.7 | 15.43 | 5.65 | 298.7 | 29.29 | 3.92 |
| no write record (`VGPU_HOST_GPU_PTX_RECORD=0`) | 12.0 | 0.667 | 17.32 | 76.9 | 1.533 | 4.50 |
| no streak rule (`VGPU_HOST_GPU_PTX_STREAK=0`) | 188.4 | 1.889 | 6.06 | 209.0 | 3.515 | 4.09 |
| no cuBLAS products on the card (`VGPU_HOST_GPU_GEMM=0`) | 859.2 | 14.95 | 5.64 | 318.0 | 31.71 | 3.92 |
| the policy's floors at 1 (`VGPU_HOST_GPU_MIN_THREADS=1`, `_MIN_WORK=1`) | 856.3 | 15.57 | 5.66 | 297.1 | 29.33 | 3.92 |

* The write record is what makes it pay: without it the variables alone leave both models where round 15 left them (the policy keeps the launches, since
  each would make every tracked chunk the card's).
* The streak rule is worth 4.6x of granite's warm prefill and 8x of its decode: without it the size policy keeps the small kernels of the chain and
  every kept launch brings the last result back.
* **The cuBLAS products of patch 0029 no longer pay for smollm2**: with them kept on the host the warm prefill is 318 tok/s instead of 299 and the warm
  decode 31.7 instead of 29.3 (ranges apart). A product on the card first makes the simulator's copy current (what the card holds alone comes back), and
  its result goes back to the host at once, so the next kernel pushes it again. Leaving the result on the card when the card is ahead would remove both
  moves; that is not built (it is in `card_gemm`, which round 17's part 7 is changing).
* Lowering the policy's floors changes nothing measurable: the streak rule already sends what follows a card launch.

**The first time a machine loads the rewritten modules** the driver compiles each one, then caches it (the wrapper keeps the driver's cache in
`~/.cache/pantheonsim/host-gpu-history/cuda-cache`). One fresh server per model with that cache moved away, then one with the cache just filled
(`cold-*.txt`, one run each):

| | load s | first prefill tok/s | first decode tok/s | warm prefill | warm decode | cache written |
|---|---|---|---|---|---|---|
| smollm2, cache empty | 31.37 | 90.6 | 1.024 | 296.8 | 30.13 | 13.1 MB |
| smollm2, cache filled | 3.91 | 91.0 | 13.148 | 297.8 | 29.76 | |
| granite, cache empty | 5.66 | 89.1 | 8.935 | 891.9 | 15.34 | 1.2 MB |
| granite, cache filled | 5.61 | 89.9 | 8.984 | 881.6 | 15.57 | |

smollm2's first server on a machine pays about 27 s at load and about 7 s in its first decode; later servers pay nothing. granite's did not: its modules
compiled in time that does not show (one module took 10.8 s to compile in a logged smollm2 run, the others 0.2 to 0.9 s). An earlier single granite run,
the first after the call fix, loaded in 32 s; that was not reproduced with the cache moved away and is not explained. Rewriting the modules does not
change this cost by much in principle (the driver compiles a PTX module the first time whoever asks), but before this patch the modules were never given to
the driver at all. Compiling only the kernels a program launches instead of whole modules would cut it; that is not built.

## 6. Not done, not tested

* Only Ollama 0.21.0 with smollm2:135m and granite3.1-moe:1b, on one A10G with an AVX2 host. No other PTX program was run with the patch on a card: the
  whole programs of `prove.sh` run without a card. A larger model, a long generation and concurrent requests were not run. No other card, no multi-GPU.
* The counters of a server are lost when it is killed, so the `host_gpu_ptxcard:` summary line of an Ollama server was never seen; the counts above are
  from the logged runs' lines.
* Modules the parser refuses stay in the simulator (a block comment, a comment inside a statement, a variable used other than through a `mov` of its
  address, a store through a name it cannot place). None of Ollama's 27 is refused; hand-written PTX may be.
* The record's cost on the card (seven statements a store) was not measured apart; the kernels take 0.05 to 0.1 ms in the logged runs. The map is read
  after every launch (one copy per span of tracked ranges); its share of a launch was not profiled.
* A kernel that stores through a pointer outside the 1 TiB the map covers records nothing for that store (the simulator's window is inside it).
* `VGPU_HOST_GPU_VERIFY` with the rewritten modules was not run.
* The instruction estimate is static; it was not compared with run-time counts. With the streak rule it decides little for Ollama.
* Asked by the coordinator during the round and **not done**: re-calibrating the cost rule of the cuBLAS products (`gemm_pays`, patch 0029) against the
  fold's faster host paths, with before/after rows for `bench_fp4`, `moe_ergo` and mini-Ergo. Those constants are in `host_gpu_resident.hpp` and
  `card_gemm`, which this patch does not touch and part 7 is changing, and none of those workloads was set up on this rig. What this round measured that
  bears on it is above: the card's presence in a fresh Ollama server (section 1) and the products no longer paying for smollm2 once its other kernels are
  on the card (section 5).
* The start-up crash seen once (section 1) is not this patch's and was not fixed here.

## 7. For the fold

* Patch 0032 is hunks in `src/runtime/host_gpu.cpp` (most of it), `include/vgpu/host_gpu_rt.hpp` and `src/runtime/runtime.cpp` (`try_launch` takes
  `const exec::SymbolTable* syms = nullptr`, passed at the one call), `include/vgpu/host_gpu_source.hpp` (`scan_ptx_for_card` takes
  `const std::set<std::string>* at_sim = nullptr`). `nvidia/src/cublas_api.cpp` is **not** touched. Part 7 (0034) shares `host_gpu.cpp`: the hunks here
  sit in `module_card`, `function_for`, the launch path (around the policy tests and where `card_launched` was called), the switches and the summary, plus
  three new member functions (`sync_ptx_table`, `read_wmap`, `check_wmap`).
* New files: `turbo/files/include/vgpu/host_gpu_ptxcard.hpp`, `turbo/files/tests/unit/test_turbo_ptx_card.cpp` (picked up by the `test_turbo_*.cpp`
  glob of patch 0003; the name is added to the two lists of `.github/workflows/turbo.yml`).
* The rig's image did not have `cupti.h`, so `vgpucupti` (and anything after it in a full build) was not built here; the targets built are `vgpu`,
  `vgpucuda`, `vgpucudart`, `vgpucublas`, `vgpucublaslt`, `vgpucudnn`, `vgpunvml` and the two tests.
* `scripts/r15/r15_ollama.py` does not notice a server that fell back to Ollama's CPU back end; `scripts/r17/ocard_table.py` leaves such runs out by the
  server log.
