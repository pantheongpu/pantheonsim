# What a launch costs outside its instructions: the mini-Ergo decode (round 15, part 3)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r15-launch` (off `r14-ergo-fold` a1144b51), patch `turbo/patches/0025-launch-setup.patch`, test `turbo/files/tests/unit/test_turbo_launch_setup.cpp`.
Scripts: `scripts/r15/launch_ab.py` (alternating-pair timing), `scripts/r15/launch_overhead.py` (a profile split by call chain). Raw data: `docs/ergo-launch-data/`.
Earlier pages: `turbo/docs/ergo-proxy.md` (section 5 found the mini-Ergo decode "launch bound": 1,210 launches per token), `ergo-moe.md`, `ergo-fp4.md`, `ergo-swa.md`, `ergo-proxy-offload.md`.

## Result in one paragraph

The round asked to cache per-kernel set-up between identical launches and to cut `Runner::step_warp` and the launch bookkeeping. Measured first: on the mini-Ergo decode
**the cost of a launch outside its instructions is 13.6% of the time**, not most of it; 45% is the kernels' own instructions, 26% is the cuBLAS shim's host matrix product
and 15% is Python and libtorch. Patch 0025 removes what could be removed of the 13.6% without changing a bit, and one handler of the 45%:
**1.06x to 1.07x on config A and 1.04x on config B', in simple and in turbo alike** (one host thread, pinned, 5 alternating pairs, A/A control 0.999). The patch is not a turbo
path: it is on in both modes, like 0016 to 0019, and gives the same bits and counters. `Runner::step_warp` itself (10.6% of the samples) has no hot spot to cut; see "Not done".

## Setup

Rig `i-0xxxxxxxxxxxxxxxx` (us-east-1), c7i.2xlarge: 8 vCPU Xeon Platinum 8488C (Sapphire Rapids), 15 GB, Ubuntu 24.04 (kernel 7.0.0-1021-aws), no GPU. Engine built natively
(`cmake -B build -DVGPU_LTO=OFF`, g++ 13.3, CUDA 13.0 packages of the CI toolchain image from NVIDIA's apt repository). A = `r14-ergo-fold` a1144b51 (patches 0001 to 0023; this
is the first build of the folded tree, and it built and ran with no change). B = this branch at 02a98c7f (the rig's patched source tree was compared with `turbo/tools/apply.sh`
of that commit: no difference). License: test key, `--machines any`. PyTorch 2.14.1+cu130, simulated GPU `nvidia/rtx5090`, `scripts/ergo-proxy/mini_ergo.py`:

* config A: defaults (hidden 512, 8 layers, 16 experts top-8, prompt 64), `--new 16`;
* config B': `--hidden 1024 --layers 12 --q-heads 16 --kv-heads 2 --head-dim 64 --expert-ff 512 --prompt 128 --new 8` (the B' of `turbo/docs/ergo-proxy.md`).

Timing: `scripts/r15/launch_ab.py`, 5 alternating pairs (the order flips every pair and between the modes), `taskset`. Two settings: **one host thread** (`VGPU_THREADS=1`, pinned
to vCPU 2: everything the decode does is then on one core, and the A/A control is 0.1%) and **default threads** (one per vCPU, pinned to vCPUs 0 to 7, as round 10 measured; noisier).

## Step 1: where a decode token goes (base build, turbo, config A, one thread)

`perf record -F 1999 --call-graph dwarf`, the decode loop only (`R10_PERF_CTL`), every sample put in one bucket by its call chain (`launch_overhead.py`;
`docs/ergo-launch-data/prof/base-turbo-A-t1.launch.txt`):

| bucket | share of samples | what |
| --- | ---: | --- |
| run | 45.0% | under `Runner::block_round`: the kernels' instructions (`step_warp` itself 10.6%, the tier's handlers and lane kernels the rest) |
| gemm | 26.4% | under `cublasGemmEx`: the strict-chain host GEMM 17.3%, copying each weight matrix out of device memory 7% |
| other | 15.0% | Python, libtorch, PyTorch's allocator |
| launch | 13.6% | under `cudaLaunchKernel` but not in a block's instructions: everything a launch does before and after its blocks |

A token is 1,210 launches of 37 kernels, 2.2 blocks and 9.7 warps per launch (`counters/decode-kernels-A.txt`), about 100 ms: 82 microseconds a launch, all in. Two things in
that table are not launch overhead and were left to their owners: the 26% of `gemm` (PyTorch's `x @ W` with a one-row `x` is a `cublasGemmEx` that patch 0021's matrix-vector
path does not take, so the whole matrix is still copied and multiplied by the strict-chain GEMM: parts 1 and 5 of this round), and one kernel, the `repeat_interleave` of the KV
cache, which is 49% of the decode's warp instructions in 16 launches a token (part 4's ground, and an artefact of how `mini_ergo.py` broadcasts the kv heads).

The launch bucket, by function (% of all samples):

| | before | what it was |
| --- | ---: | --- |
| `Runner::Runner` and its `memcmp` | 2.5% | **a pass over every symbol of the module, comparing names, at every launch** (for the two Tensor Memory handshake symbols, sm_100 and later; PyTorch's modules have thousands of symbols) |
| `Runner::init_block` and its `memset` | 3.2% | a block's warps set back to a new warp's state: the register file and 256 uniform registers of every warp |
| name look-ups in `std::map<std::string, ...>` | 0.9% | the kernel's index by name (`sass::launch`), `kernel_poll_kinds` and (turbo) `kernel_sees_block_order`, each a map look-up by the mangled name, two of them under the module's lock |
| launch-level result cache (`memo::`) | 1.5% | the key, the look-up and the estimate for a launch that is then not recorded |
| the runtime shim (`guard_impl`, `find_kernel`, argument copies) | 1.3% | |
| `Device::launch`, `run_kernel`, occupancy, `malloc`, the rest | 4.2% | |

And one handler of the run bucket stood out: `h_ldc` (the tier's `LDC`, a load from a constant bank at register + offset), 3.9% of all samples, more than any other handler.
It called `Runner::cbank32` out of line for every lane, and the sm_120 code of PyTorch's kernels reads its parameters with `LDC c[0x0][R+off]` where every lane has the same `R`.

## Step 2: the patch (`0025-launch-setup.patch`; not turbo, on in both modes)

1. **Set-up kept in the kernel's statics.** `Module::KernelStatics` (made once a kernel, by its first launch) now also holds the two handshake symbols' values, whether the
   module's externs include `malloc` or `free` (a launch of such a module runs on one host thread), and the answers of `kernel_poll_kinds` and `kernel_sees_block_order`. The
   `Runner` constructor and `Runner::run` read those instead of the symbol list, the extern list and the two name maps.
2. **The kernel's place in the module.** `sass::launch` keeps, per host thread, the place it found for a (module, name string) pair and checks it by comparing the name itself, so a
   slot that is stale in any way (another module at the same address, another name) fails the check and the map is asked as before.
3. **`LDC` from bank 0.** The handler reads bank 0 from the launch's own buffer (as `cbank32` reads it: zero past the end), and when every lane that runs has the same index
   (or there is no index register) it reads the words once and stores a row. Other banks, and lanes with different indices, go lane by lane as before.

`VGPU_LAUNCH_SETUP=0` makes every launch work 1 and 2 out again as before the patch (for the test and for A/B runs in one build); it changes no result.

After the patch the launch bucket is 11.6% of the samples (from 13.6%; `Runner::Runner` 0.2% from 2.5%, the name look-ups 0.1% from 0.9%), and `h_ldc` is 1.0% (from 3.9%)
(`prof/new-turbo-A-t1.launch.txt`; `prof/new1-turbo-A-t1.launch.txt` is the patch before the shared-index case of `LDC`, 11.3% and `h_ldc` 2.3%: the two launch figures are one
number within what 3,700 samples resolve).

## Step 3: before and after

Decode tokens/s, median (range) of 5 alternating pairs. **One host thread, pinned to vCPU 2** (`docs/ergo-launch-data/ab/*-t1.*`):

| | simple before | simple after | turbo before | turbo after |
| --- | --- | --- | --- | --- |
| A/A control (config A, base against itself) | 9.491 (9.457 to 9.524) | 9.480 (9.427 to 9.517), 0.999x | 10.355 (10.194 to 10.396) | 10.349 (10.167 to 10.388), 0.999x |
| config A | 9.497 (9.468 to 9.558) | 10.064 (10.044 to 10.156), **1.060x** | 10.367 (10.346 to 10.421) | 11.099 (10.895 to 11.111), **1.071x** |
| config B' | 2.598 (2.596 to 2.603) | 2.690 (2.680 to 2.695), **1.035x** | 2.845 (2.815 to 2.869) | 2.961 (2.955 to 2.962), **1.041x** |
| config A, the patched build with `VGPU_LAUNCH_SETUP=0` against itself with the default | 9.713 (9.682 to 9.742) | 10.071 (9.993 to 10.113), 1.037x | 10.628 (10.292 to 10.665) | 11.076 (11.048 to 11.144), 1.042x |

The last row splits the gain: the kept set-up is about 4%, the `LDC` handler the other 2% to 3%. Config B' gains less because its launches are the same in number per layer but
its matrices are four times larger, so the launch bucket is a smaller share.

**Default host threads (8), pinned to vCPUs 0 to 7** (`ab/aa-A.*`, `ab-A.*`, `ab-B.*`, and a second run of 7 pairs, `*-rerun.*`). This setting is noisy on this rig: the A/A
control of the first run was 0.996x (simple) and 0.938x (turbo, range 10.3 to 11.4 against 10.6 to 11.4), so single figures here are worth about 6%.

| | simple before | simple after | turbo before | turbo after |
| --- | --- | --- | --- | --- |
| A/A control, 5 pairs | 10.793 (10.696 to 10.824) | 10.751 (10.747 to 10.824), 0.996x | 11.390 (10.646 to 11.422) | 10.689 (10.289 to 11.375), 0.938x |
| A/A control, 7 pairs (second run) | 10.281 (10.218 to 10.324) | 10.244 (10.205 to 10.374), 0.996x | 10.885 (9.912 to 10.974) | 10.838 (10.789 to 10.935), 0.996x |
| config A, 5 pairs | 10.195 (9.853 to 10.869) | 11.407 (11.393 to 11.457), 1.119x | 11.407 (11.260 to 11.441) | 12.070 (11.742 to 12.230), 1.058x |
| config A, 7 pairs (second run) | 10.279 (10.103 to 10.792) | 11.002 (9.824 to 11.474), 1.070x | 10.950 (10.113 to 11.337) | 11.633 (11.509 to 12.158), 1.062x |
| config B', 5 pairs | 3.220 (3.011 to 3.231) | 3.298 (3.168 to 3.313), 1.024x | 3.453 (3.432 to 3.471) | 3.574 (3.556 to 3.586), 1.035x |

So the default-thread figures agree with the one-thread ones (about 1.06x on A, 1.03x on B') as far as their noise lets them say; the 1.119x is not a result.
Turbo over simple after the patch, one thread: 1.10x on both configs (1.09x and 1.10x before).

## Same bits

* **mini-Ergo**: the hash of the generated ids and the final logits is the same before and after in every run of every table above (simple `39b2056f...` and turbo `6cdec9ec...`
  for config A with 16 tokens, `a9301eaf...` and `b91bcf76...` for B'), 196 runs.
* **Whole programs and kernels** (`scripts/r6prove/prove.sh`, base against patched build, simple and turbo, `VGPU_THREADS=1`, the JIT switches on): the 16 programs of
  `scripts/bench-programs/programs.txt` and the 19 `bench_turbo` kernels, compiled for **sm_120 on `nvidia/rtx5090`** and again for **sm_90 on `nvidia/h100`**: the hash of every
  byte copied to the host and every performance counter are identical in all 280 pairs of files (2 targets x 35 x 2 modes x hash and counters), and all 280 runs ended with status 0
  (`docs/ergo-launch-data/prove/`: the verdicts, the run logs and the sha256 of every hash and counter file of both builds; the files themselves, 197 MB, stay on the rig).
* **Unit tests on the patched tree** (`docs/ergo-launch-data/tests-ctest.log`, 32 of 32 pass): the new `test_turbo_launch_setup` three ways, and the simple-mode regression set of
  the turbo workflow for the code the patch edits (`test_tier`, `test_sass_alu_runs` and its variants, `test_exec3`, `test_sched`, `test_exact_threads` and its variants,
  `test_sass_mem_rows`, `test_sass_access_count`, `test_sass_generic_mem`, `test_fastpath`, `test_memfast`, `test_warp_stride_load`, `test_sass_code_at`, `test_simd`,
  `test_tc_ampere`, `test_mufu_model`) with `test_turbo_core`, `test_turbo_block_order`, `test_turbo_fp4`, `test_turbo_offload_policy`.

## The test (`test_turbo_launch_setup`, in the `turbo` workflow)

Framework-free, no nvcc: sm_86 kernels written word by word (`turbo_exec_test.hpp`).

* `LDC` of every size (U8, S8, U16, S16, 32 bits, and a 64-bit pair), aligned and not, with an index register that differs from lane to lane, with one that is the same in every
  lane, with none, with an address that wraps in the bank's 64 KiB, a negative index and a negative offset, at the launch's fields, at the parameter, across the end of bank 0 and
  far past it, in whole warps and in a warp of 8 threads, three launches each: every value against the word a plain `MOV R, c[0x0][off]` reads in the same kernel, and against
  what a launch is known to put there (block and grid sizes, zero past the end).
* Two modules whose kernels share the name `k`, launched in turns through one name string, each run their own code; a name the module does not have is refused every time; a
  module loaded after another was unloaded runs its own code.

ctest runs it three times, each making every check: as is, with `VGPU_TIER=0` (the interpreter's `LDC`, which is the rule) and with `VGPU_LAUNCH_SETUP=0`. A deliberate error in
the handler (the byte shift of a sub-word load) fails the first and third and passes the second, as it should (tried on the rig, not committed).

## Not done, and why

* **`Runner::step_warp`** (10.6% of the samples by itself, the tier's run loop inlined in it): the annotated profile is flat, the hottest instruction 4% of the function. There is no
  set-up inside it to cache; making it faster means a different run loop (the JIT tier, which did not speed this decode up: `VGPU_JIT=1` with linking and fusing gave 10.56 against 10.50 tokens/s in three quick runs, `ab/quick-jit-memo.txt`), not launch work.
* **`Runner::init_block`** (3.2%): what is left is clearing each warp's register file and its 256 uniform registers (sm_100 and later). Clearing fewer uniform registers needs to
  know which ones a kernel can write, from all the code it can reach (indirect calls included); a wrong answer changes results, so it was left.
* **The launch-level result cache** (1.5% in the launch bucket; `VGPU_MEMO=0` gave 10.60 against 10.50 tokens/s in three quick runs, inside their spread): its cost per small launch is the engine's own
  budgeted design (`dormant_after`, `dormant_fixed_share`), with tests of its own in the public repository. Not changed here; a rule that keeps launches under the offload
  policy's work threshold out of the cache would be the next thing to measure.
* **The shim's entry** (`guard_impl`, `find_kernel`, the copy of every argument into a vector: 1.3%) and the per-launch `malloc`s: not touched.
* **Launch width on several host threads**: not looked at; one thread and eight gave the same picture.
* Not run: the engine's full unit and e2e suites (the public repository's CI runs them at the pinned commit; here the 32 tests above), any card, Ollama (its kernels are PTX-only
  and never reach `sass::launch` or the tier), `--profile`, a debug build's `init_block` checks.

## What this means

On a PyTorch-shaped decode made of many tiny launches, launch set-up was worth 6% to 7% (4% at twice the hidden size), now taken, in both modes and with no change in results. The
rest of such a decode is not launch overhead: it is the instructions of the small kernels, the host matrix products behind `x @ W`, and the framework. The proxies are small
hand-written models with random weights, not Ergo (`turbo/docs/ergo-proxy.md`, "Limits").
