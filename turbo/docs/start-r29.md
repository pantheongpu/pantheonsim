# Round 29 part E: start-up (patch 0095, `VGPU_HOST_GPU_START`)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r29-start`, off `origin/r28-fold-ergo` ac5e121e. Patch `turbo/patches/0095-start.patch`, new overlay files
`turbo/files/include/vgpu/host_gpu_r29_start.hpp` and `turbo/files/tests/unit/test_turbo_start_r29.cpp`. Switch `VGPU_HOST_GPU_START` (off unless
`=1`; not in 0090's list). Scripts `scripts/r29-start/`, data `docs/start-r29-data/`.

Rig: AWS g5.2xlarge, NVIDIA A10G (sm_86, 24 GB), 8 vCPUs, us-east-1, driver 620.70.10, CUDA 13.0, torch 2.14.1+cu130. Simulated card
`nvidia/a10g`. Every number below was measured on this rig in this round. Medians, with [min, max] where they spread, of 3 kept rounds after 2 warm
rounds that are not kept. Runs alternate, one process at a time, on vCPUs 0-7, and each variant has its own route directory.

## 1. The decides measurement: where mini-Ergo's run goes (before building)

`scripts/r29-start/decide.sh`. The program is `mini_start.py`: part R's `mini_phase.py` plus three things.
- A context clock.
- Per-iteration decode times.
- With `R29_WARM=1`, a second prefill of the same prompt after the RESULT line, with every KV cache emptied.

`prefill - warm prefill` is what the first forward pays only once. The RESULT sha is mini_ergo.py's.

Variants:
- `native`: the real card.
- `dflt`: the 0090 defaults, nothing set.
- `dflt2`: the same again (the A/A control).
- `old`: `VGPU_HOST_GPU_DEFAULTS=0`.

The full table is in `decide/table.md`.

| row | native | dflt | dflt2 (A/A) | old | dflt - native: paid once | dflt - native: per step |
|---|---|---|---|---|---|---|
| mini-B whole run without the warm prefill, s | 5.943 | 8.607 | 8.581 | 9.653 | -0.056 | +2.687 |
| mini-B first forward / warm prefill, s | 0.595 / 0.053 | 1.508 / 1.217 | 1.517 / 1.213 | 1.581 / 1.274 | | |
| mini-B decode s, steady iteration s | 1.167, 0.036 | 2.690, 0.068 | 2.676, 0.068 | 3.663, 0.095 | | |
| mini-h2048 whole run without the warm prefill, s | 5.443 | 6.734 | 6.787 | 6.680 | +0.742 | +0.604 |
| mini-h2048 first forward / warm prefill, s | 0.528 / 0.037 | 1.495 / 0.080 | 1.485 / 0.076 | 1.394 / 0.278 | | |

**mini-B (dflt - native), seconds:**
- Process start +0.037, import torch +0.034, weights +0.033 (the copy to the device is faster than native's).
- cuda init plus context -0.155: the simulator's context costs nothing.
- The first forward's once-only part -0.250 (0.29 s against native's 0.54).
- Teardown +0.245.

So start-up proper on mini-B is net zero, under the brief's 0.3 s bar. mini-B's gap is per step:
- A warm 128-token forward costs 1.217 s against 0.053 s.
- Decode costs +1.52 s.

**mini-h2048** is the other way round. The first forward's once-only part is 1.386 s against 0.491 s native, which is +0.90 s and 70% of the
row's gap.

**Where the start window goes** (`prof.sh`, perf from exec to the first forward, `prof/perf-mini-B-*-start.classes.txt`): the simulator has
under 0.05 s of main-thread samples in it. The window is torch's import and its random numbers, as natively.

**Where the first forward goes** (`prof/perf-mini-h2048-dflt-prefill.classes.txt`): 1.46 s of main-thread CPU in a 1.47 s window, all of it the
loader.
- memcpy and page faults: 0.34 s each.
- zstd: 0.09 s.
- `sass::unsupported` with `decode`, `alu_src` and `okcache::key_of`: about 0.3 s.
- `parse_cubin`, `hash_bytes`, the card's module image.

mini-B's first-forward window has the same signature.

**System calls, the driver, the loader:**
- `strace -c`: 31,175 futex calls against native's 2,680. File system calls are the same as native's: Python's imports dominate, and the
  route/record directory is 40 calls taking 1.7 ms (`prof/strace-file-*.txt`).
- Dynamic loader start-up is about 1 ms (`LD_DEBUG=statistics`).
- Real driver calls in one mini-B run (uprobes on all 730 exported `cu*` functions; `prof/driver-mini-B.txt`): 74,330 `cuCtxSetCurrent`,
  49,030 `cuLaunchKernel`, 22,104 `cuCtxSynchronize`, 12,928 `cuMemcpyDtoH`.
- `ltrace` of dl calls: 65,013 `dlsym` in one run, about one per launch.

These are per-launch costs for parts A and C, not start-up costs.

## 2. Why the first forward decoded every cubin: the cache was never used

`sass::unsupported` (src/sass/ok_cache.cpp, the SASS "runs in full" cache) keeps a file of cubins already found to run, so a later process skips
decoding them. The file is `<cache>/pantheonsim/sass-ok-v1-<build id>`. The cache trusts it only in a directory nobody else can write.

That directory is made first by the host-GPU history (`host_gpu_history.hpp`, `mkdir(..., 0777)`), which under Ubuntu's umask 002 gives `0775`.
The cache refuses a group-writable directory, so it is never read or written. On the rig, `~/.cache/pantheonsim/` held the history and the JIT
cache but no `sass-ok` file after dozens of runs. Every process decoded every word of every torch cubin it loaded.

Check before building: the same run under a pre-made `0700` cache directory took the h2048 first forward from 1.52-1.58 s to 1.02-1.04 s from
its second run on.

## 3. Patch 0095

With `VGPU_HOST_GPU_START=1`:

1. **The cache moves to a directory of its own.** The file goes in `<cache>/pantheonsim/sass-ok/`, made `0700` by the cache's existing
   `dir_ok(make)`; the parent's mode no longer matters. The trust rules are unchanged: a directory or file others can write is still refused.
2. **pick_cubin decompresses one architecture.**
   - `best_elf_arch` (`nvidia/src/fatbin.cpp`) reads the entry headers only and finds the newest architecture `extract_elf_for` would return.
   - `extract_elf_best_for` then decompresses only that architecture's cubins: the plain one and the `a` one when both exist.
   - PyTorch cu130's `libtorch_cuda.so` has 475 sm_80 and 475 sm_86 cubins, so on sm_86 every module's sm_80 cubin was decompressed and thrown
     away.
   - If nothing of that architecture runs, or a header is odd, the old walk runs: an `a`-only cubin on a part it does not run on, or a damaged
     entry.

The patch changes neither what runs nor its bits.
- The cache's keys are a hash of every byte of the image, and only passes are recorded, as before.
- The cubin picked is the one the old walk picked; the unit test checks the whole matrix.
- Both pieces belong to the simulator's loader, so they act in any mode.

Engine files touched (by the patch): `nvidia/src/fatbin.cpp`, `fatbin.hpp`, `fatbin_sass.cpp`, `src/sass/ok_cache.cpp`, and `CMakeLists.txt` (the
test's registration). Not touched: 0093's `r26_replay` line (part C), or any line of 0090.

## 4. The A/B (`scripts/r29-start/ab.sh`, `ab/table.md`)

The cache directory is left as the user's machine has it: `~/.cache/pantheonsim` at 0775. Variants:
- `base`: ac5e121e built, nothing set.
- `base2`: the same again (A/A).
- `start_off`: the 0095 tree, nothing set.
- `start`: `VGPU_HOST_GPU_START=1`.
- `old`: base with `DEFAULTS=0`.
- `native`.

| row, seconds | native | base | base2 (A/A) | start_off | **start** | old |
|---|---|---|---|---|---|---|
| mini-B whole run without the warm prefill | 5.965 | 8.581 [8.505, 11.834] | 8.654 | 8.582 | **8.003** [7.827, 11.243] | 9.599 |
| mini-B whole run (with the warm prefill) | 6.017 | 9.792 | 9.868 | 9.799 | **9.220** | 10.871 |
| mini-B first forward | 0.595 | 1.508 | 1.513 | 1.507 | **0.946** | 1.586 |
| mini-B warm prefill / decode | 0.052 / 1.167 | 1.217 / 2.666 | 1.214 / 2.714 | 1.217 / 2.672 | 1.217 / 2.607 | 1.267 / 3.614 |
| mini-B teardown | 0.577 | 0.826 | 0.834 | 0.830 | 0.817 | 0.830 |
| mini-h2048 whole run without the warm prefill | 5.474 | 6.743 [6.669, 7.164] | 6.759 | 6.762 | **6.216** [6.145, 6.527] | 6.717 |
| mini-h2048 first forward | 0.527 | 1.482 | 1.493 | 1.496 | **0.939** | 1.397 |
| mini-h2048 warm prefill / decode | 0.037 / 0.314 | 0.075 / 0.886 | 0.076 / 0.890 | 0.078 / 0.880 | 0.079 / 0.855 | 0.278 / 0.790 |

**mini-B:** the whole run (without the warm prefill) drops from 8.581 to 8.003 s, -0.58 s or 6.7%. The first forward drops from 1.508 to
0.946 s, which is now under the warm prefill.

**mini-h2048:** the whole run drops from 6.743 to 6.216 s, -0.53 s or 7.8%. The first forward drops from 1.482 to 0.939 s; native's is
0.527 s.

**Controls:**
- The A/A control is within 0.9% (mini-B) and 0.2% (mini-h2048).
- `start_off` equals base: the patch with the switch unset changes nothing.
- The warm prefill and decode do not move, as expected.
- The first round of each variant also pays the empty cache: the max column, 11.2 s against 11.8 s.

**Outputs:**
- Every variant exited 0. Every simulated variant gave 3 shas in 3 rounds; that is the router's run-to-run choices (fold-r28 section 5),
  base included.
- Same bits under settings the router does not change (`same.sh`, `same/same.txt`, route directory off, two runs each):
  - Card hidden: base and start give `ea4ff02a2774dc0c` in all four runs.
  - Card-first (`ALL=1`): start gives `883d22a9634fd02e` twice. Base gives `67b3d062af1267a2` once and `883d22a9634fd02e` once; the card's own
    order of atomics varies run to run, and start's sha is one of base's.

## 5. Proofs

- Unit tests:
  - `test_turbo_start_r29` (unset) and `test_turbo_start_r29_on` (`=1`), plus `test_pick_cubin` and `test_sass_ok_cache`: 4 of 4 pass.
  - The new test pins `best_elf_arch` over 13 capabilities, the wrapper and bad headers.
  - It pins `extract_elf_best_for` byte for byte, and `pick_cubin` against the old walk's choices (both orders of plain and `a`, `a` that does not
    run, a damaged cubin).
  - It pins the cache under a 0775 directory: known again with the switch on, with the directory made 0700; refused with it off, which is the bug
    pinned as the reason.
  - The test is in `turbo.yml`'s target list and `-R` regex.
- The turbo workflow's unit lists on the 0095 tree (`scripts/r28-fold/checks.sh start us`): turbo list 104/104, host_gpu list 11/11.
- The 10 stand-in suites (stub, multi, graph, alt, vmm, warm_exit, r28_libs2, r28_settle, r28_torchk, fusion): all PASS, "CHECKS start: PASS" (`checks-start.out`).
- 140-file proof (`scripts/r28-libs2/prove.sh`, base against the 0095 tree, both with `VGPU_HOST_GPU_START=1` exported): files=140 different=0 empty_hash_files=0, no nonzero exit codes (`prove/result.txt`).
- `turbo/tools/check.sh`: "turbo layer reproduces public resolved (615 files checked)".

## 6. What is left, and what was not done

- **Recommendation: default ON.** It is a loader bug fix: -0.53 to -0.58 s per process on both rows, the same bits, no extra memory.
  - A smaller and safer alternative for main: fix the cache's directory unconditionally (part 1) and keep part 2 behind the switch.
- **What remains in the first forward** (mini-h2048, 0.94 s against native 0.53). One perf of a START run, with the uprobes of another
  measurement still loaded, so the shares below are estimates:
  - zstd of the cubins, about 0.2 s before part 2 (about half removed by it).
  - `sass::load` parsing and relocating each picked cubin, about 0.17 s.
  - Loading the card's modules (`cuModuleLoadData`, `module_card`), about 0.16 s.
  - The first cuBLAS calls on the card, about 0.16 s.
  - The kernels themselves.

  A per-kernel lazy `sass::load` (decode only the launched kernel of a torch module) is the next piece. Not built.
- **mini-B teardown (+0.25 s over native)** (`teardown/`).
  - perf on CLOCK_REALTIME after the last line: Python's own finalization is most of it.
  - The simulator's own share is about 70 ms: `backing::release` of the simulated memory, `sass::Module` and `EntryFn` destructors.
  - `strace` shows no long system call in the window.
  - Skipping that destruction at exit was judged not worth the risk for under 1%. Not built.
- **mini-B's per-step gap (warm prefill +1.16 s, decode +1.52 s)** is routing and per-launch cost, not start-up:
  - In the warm prefill, all threads are in the simulator's atomics (`sassatom::global_lockfree`, f16 conversions): index_add_ kept in the
    simulator.
  - In decode, the main thread is in the real driver and libc around 49k card launches, 22k context syncs and 13k pulls.
  - That is router and launch-layer work (parts A and C). The 65k `dlsym` calls (one per launch) are noted for part C's follow-up.
- Not tested:
  - Ollama rows (the brief's rows were mini-B and the mini-Ergo rows).
  - Cards other than the A10G.
  - A cold driver compile cache.
  - Machines whose umask is 022: there the old cache place may already work, and part 2 is then the whole gain; not measured.
