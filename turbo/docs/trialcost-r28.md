# Round 28 part AB: what a card trial costs under `VGPU_HOST_GPU_ROUTE2=1` (patch 0078), and a crash it exposed

Branch `r28-trialcost` off `origin/r28-route2` (6affc138). Rig: g6.4xlarge, NVIDIA L4 (sm_89), 16 vCPUs, driver 620.70.10, CUDA 13.0, Ollama 0.21.0
(`OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`). One process at a time, pinned to vCPUs 0-15. Single runs in a sequence (runs 1-4 from an empty
route dir), not medians: they show what each run of the sequence does. Every sequence has its own route dir.

Builds (Release, `scripts/r27/build.sh`):

* `fin`: 0078 as on r28-route2 (turbo/ identical to 6affc138 = acf8fb17's code). ROUTE2 alone.
* `tcc`: r28-route2 6affc138 plus part S's 0075 (`VGPU_HOST_GPU_COLD`, from origin/r28-cold). 0078 does not apply after 0075 as it is (the include
  line and the stand-in step sit where 0075 added its own); it was regenerated over 0075 with nothing else changed
  (`scripts/r28-trialcost/0078-over-0075.patch`, now the fixed version). `turbo/tools/apply.sh` applies it.
* `fx`: `fin` with the fix of section 4 (this branch's 0078).

## 1. The answer

* **On the L4 the card's trial has no large one-time load.** On the torch rows (mini-A, h1024 and h2048 decode, mini-B) the trial's one-time
  loads are 0.23 to 0.29 s (`onetime_s`). That is 26 image modules in 0.145 to 0.153 s (`mod_load_s`), plus the driver's start and cuBLAS. torch
  2.14.1+cu130 ships sm_86 cubins, the L4 runs them as they are, and the driver compiles no PTX. The simulated profile makes no difference:
  nvidia/l40s (the profile of the earlier L4 parts) and nvidia/a10g (sm_86) give the same modules and the same times.
* **The acf8fb17 one-time bound did not fire on any real trial I could run.** It needs one-time loads above max(the reference's whole run, 1 s).
  The torch rows reach 0.29 s against 3 to 6 s runs. On Ollama the cold compile cache does cost tens of seconds, but the reference run (run 1,
  `default`) pays it as well: with one shared compile cache the card's trial starts warm, and with a separate empty cache the reference's price is
  that cold run. Either way the trial's loads stay under the reference's whole run. The rows where part M saw 14.2 s (sm_120, RTX PRO 6000) could
  not be run here.
* **COLD (0075) makes the cold first run four times cheaper, for every policy, on Ollama. On the torch rows it has nothing to cut.** The torch rows'
  card modules are cubins (`host_gpu_cold: modules=0 compiles=0`), and every row's wall time and per-policy output hash are the same with and
  without it. On granite3.1-moe:1b from an empty compile cache, run 1 (the default) takes 52.3 s without COLD and 12.8 s with it. The trial runs
  (run 2) take 14.3 s (separate empty cache) and 10.5 s (shared cache) with COLD. Same text in every run that finished.
* **A crash, now fixed in 0078.** Without COLD, the second ROUTE2 run of granite (a cpu trial that ends and hands the rest of the run to the card)
  died with SIGSEGV in all 5 of 5 tries. Section 4 has the cause and the fix (one line in 0078), plus a stand-in step that reproduces it.
* Question 4 (cheaper trials): no change was made, because on the L4 no trial is dear for its loads (section 5 says what would be needed).

## 2. The torch rows (question 1 and question 3)

`scripts/r28-trialcost/trial.sh`. The route dir starts empty. Run 1 uses its own empty driver compile cache (`CUDA_CACHE_PATH`), and runs 2-4
share a second empty one, so the card's trial (run 2) also starts on an empty cache. Data: `docs/trialcost-r28-data/r2-l40s-*`, `r2cold-l40s-*`,
`r2-a10g-*`, `r2cold-a10g-*` (summary.txt, and every run's full log).

Profile nvidia/l40s, ROUTE2 alone (`fin`). Columns: whole-run wall s, the run's plan, then `onetime_s` / `end_unit` (0 = the trial did not end).

| row | run 1 | run 2 | run 3 | run 4 |
|---|---|---|---|---|
| mini-A | 3.67 default | 3.78 card trial, 0.230 / 0 (20,929 of 20,929 launches on the card) | 3.21 cpu trial, 0 / 0 | 3.57 default (ref cpu) |
| h1024 decode | 3.26 default | 4.13 card trial, 0.281 / **8192** (ended by the running bound, 0.19 s behind) | 2.96 cpu trial | 3.82 card again, 0.153 / 8192 (0.20 s behind) |
| h2048 decode | 4.81 default | 5.22 card trial, 0.229 / 0 | 4.48 cpu trial | 5.15 card (ref default), 0.153 / 0 |
| mini-B | 5.64 default | 4.94 card trial, 0.229 / 0 (the card wins) | 5.49 cpu trial ended at 1024 (0.38 s behind card), 0.293 | 5.50 default (ref card) |

The same with `VGPU_HOST_GPU_COLD=1` (`tcc`): mini-A 4.27 / 3.77 / 3.24 / 3.60; h1024 3.24 / 4.16 (ended at 8192) / 2.96 / 3.81 (ended at 5793);
h2048 4.83 / 5.26 / 4.46 / 4.73; mini-B 5.64 / 4.95 / 5.52 (ended at 1024) / 5.49. `onetime_s` is 0.227-0.288 in the card runs, COLD compiled
nothing, and the per-policy output hashes are the same as without COLD (e.g. the card trial of mini-A f1dfc7ba5604da0d, of h1024 bbf2ad8ca97b0697,
of mini-B 55b60d5ee0d96000). The 4.27 s first run of mini-A with COLD is one single run against 3.52-3.67 s in the three other sequences. I did not
look into it: COLD does nothing on that run.

Profile nvidia/a10g: every run within 0.15 s of the l40s table (most within 0.03 s), with the same card module count (26) and the same trial ends (h1024 at 8192 and 5793).

What ended the trials: the running-cost bound (part V's `_TRIAL_SHARE` / `_TRIAL_PACE` / `_TRIAL_HARD`), never the one-time bound. A note seen in
passing: two `default` runs of one row can have different hashes (mini-A run 1 720496db43f1fcf7 against run 4 4c7a2106bee83e64). Run 1 is a
first run (timing-dependent library choices, part V section 13) and run 4 is a trial held to the cpu profile. This part did not look further.

## 3. Ollama granite3.1-moe:1b (questions 2 and 3, and where the crash showed)

`scripts/r28-trialcost/oll-trial.sh`: four server runs in a row with `scripts/r28-route2/oll.py` (load, a 120-word prefill, an 8-token decode,
the same again warm), profile nvidia/a10g, `VGPU_HOST_GPU_LOG=1` so that the trial's end is printed (the server is killed, so no summary line).
`split`: run 1 on its own empty compile cache, runs 2-4 on a second one. `shared`: one empty cache for all four. The route2 table is copied after
every run (`runN.table.txt`).

| build, cache | run 1 | run 2 | run 3 | run 4 |
|---|---|---|---|---|
| fin (ROUTE2), split | 52.3 (load 35.8 s, decode 1.4 tok/s: compiles during decode) | **SIGSEGV** (3.9 s, HTTP 500) | 52.5 | 8.4 |
| fin, split, again with the log | 52.4 | **SIGSEGV**: "the cpu trial ends at unit 181, 1.059 s behind card" | 52.3 | 8.5 |
| fin, shared | 52.5 | **SIGSEGV** (the same line, unit 181) | 9.1 | 8.5 |
| tcc (ROUTE2 + COLD), split | 12.8 (load 5.1) | 14.3: "the cpu trial ends at unit 91, 0.333 s behind card" | 8.4 | 8.4 |
| tcc, shared | 12.8 | 10.5 (cpu trial ends at unit 91) | 8.4 | 8.3 |

(whole server wall s). Text: 'Once upon a time, in the vast' in every run that finished. Run 2 in all three ROUTE2-alone sequences was a cpu trial
against the card's price, and it died at the first card launch after the trial ended. In the "split" ROUTE2-alone runs, run 3 also pays the
cold cache because run 2 died before compiling anything into ccB.

Question 2 on this model: the bound did not fire. The reference's price includes its own cold compiles (wall 17.7-17.8 s for the runner
process in the table), and the card's trial runs after it.

## 4. The crash and its fix

Reproduced from a saved table (the table after run 1 of the shared sequence, warm cache), `scripts/r28-trialcost/crash-repro.sh`:

| test (build fin) | result |
|---|---|
| ROUTE2 run 2 replayed, twice | SIGSEGV both times, after "the cpu trial ends at unit 181" |
| the same, the trial made unable to end (`_TRIAL_HARD=100 _TRIAL_SHARE=100 _TRIAL_ONETIME=0`) | no crash (16.4 s, the cpu trial runs to the end) |
| the default policy with `VGPU_HOST_GPU_PRESTART=0`, twice | no crash |
| `VGPU_HOST_GPU_ROUTE=cpu` with `VGPU_HOST_GPU_PRESTART=0` | no crash (49.4 s) |

A gdb backtrace of the runner (`scripts/r28-trialcost/crash-gdb.sh`): `isspace(c=10)` in libc, called from the real `libcuda.so.1` inside
`cuModuleLoadData`, called from `Runtime::Impl::function_for` <- `launch` <- `cudaLaunchKernel` <- ggml's `mm_ids_helper` launch on Ollama's Go
thread. The fault is `movzwl (%rax,%rdi,2)` with the thread's character table pointer NULL (address 0x14 = 2 x '\n').

Cause. In turbo mode, 0061 loads the real driver in a dlmopen namespace. That namespace has its own C library, and its per-thread character
tables are set up only by `r26_thread_enter()`, which runs on the driver's start thread, in `Runtime::for_device`, at the gate and before the
libraries run. It does that once per thread, and only after the namespace exists. A ROUTE2 run planned on `cpu` does not prestart the driver
(acf8fb17), so when Ollama's thread passes `for_device` there is no namespace yet. The cpu trial then ends inside a launch (`r28route2_unit`),
the same launch goes to the card, `await_start()` loads the driver on the start thread, and the module load's PTX compiler runs on the launching
thread, whose tables in the namespace's C library were never set. Why the default run with no prestart does not hit it was not traced: its first card launch probably reaches the driver after the thread has
passed a path that calls `r26_thread_enter()` with the namespace already loaded. COLD does not hit it because 0075 compiles on its own worker thread. Part V's open SIGSEGV
(about 1 in 925 ROUTE2 runs, torch-linear_bf16_32, a cpu trial run) has the same shape: a cpu trial that leaves cpu. That one is likely the
same bug but was not reproduced here.

Fix (0078, one line in `src/runtime/host_gpu.cpp`): `await_start()` calls `r26_thread_enter()` right after the driver is up
(`start_ready = true`), so the thread that waited for the start, and will use the driver next, has the namespace's C library set up. It is a
no-op when that thread already has it, and when the driver is not in a namespace. acf8fb17's no-prestart rule is kept, so its 0.075 s on
`lib-gemm_bf16_small` is kept too. Simple and exact mode are not touched (the 140 files, section 6).

Test: stand-in step 78b in `nvidia/tests/e2e/run_host_gpu_stub.sh` (in 0078). The stand-in driver's `cuModuleLoadData` calls `isspace` when
`STUB_CTYPE=1`, as the real PTX compiler does. The step trains a table (a first run, a card trial), sets the card's price to nothing, and runs a
third time: a cpu trial with no prestart that is behind at its first unit, ends, and hands the run to the card. The step checks the trial ended
with ref=card, that a module was loaded on the card, and that the output is the mode-off output. On the unfixed build (`fin`) the third run dies
with "Segmentation fault"; on `fx` it passes ("PASS78b" in a run of the step alone, and in the full suite of section 6).

After the fix (build `fx`), the granite four-run sequence from an empty route dir and an empty shared compile cache, 5 times
(`docs/trialcost-r28-data/oll-fix*`): 20 of 20 runs finished, with no crash and the same text ('Once upon a time, in the vast') in every one. Run 2 is the
same cpu trial, ending at unit 181 (1.050-1.070 s behind card) and then running on the card. Whole server wall s, lowest to highest over the 5
sequences: run 1 52.31-52.59 (the cold compile cache), run 2 11.27-11.33, run 3 8.48-8.52, run 4 8.48-8.54.

## 5. Question 4: making trials cheap

Nothing was changed for it, because nothing on the L4 needs it: the torch trials' loads are 0.23-0.29 s, and on Ollama the dear part is the cold
compile cache, which every policy pays and which COLD already cuts for every policy (52.3 -> 12.8 s on run 1). What would be needed where part M
saw 14.2 s of module loads on a 3 s program (sm_120):

1. Find out what those loads are. On the L4 they are cubins (26 in 0.15 s). On the RTX PRO 6000 they were 18 image modules in 14.1 s
   (`img_modules=18 mod_load_s=14.1`), which suggests whole torch modules compiled by the driver from PTX, or a much slower cubin load on that
   card. Its `host_gpu_jit` line shows `ptx_loads=0`, so this is the image path, not turbo's own PTX. Only that card can say which.
2. If they are PTX compiles: route the card's trial through COLD's one-kernel cut and worker thread (0075) even when COLD is off. That needs
   0075 in the tree, so it belongs at the fold, not in 0078 alone, and the cut has to be extended to image-path PTX if 0075 does not already
   cover it. If they are cubin loads: per-kernel loading cannot help, and the one-time bound (or not trying the card on that program) is all there
   is.
3. Not starting a trial that is predicted to be over the bound: the record could carry the module count and load time of the last card run (the
   route2 `P` line has room), so that a second card trial on a cold cache is skipped. Nothing like this was built.

## 6. Proofs (build fx, the fixed 0078; `scripts/r28-trialcost/checks.sh`, data `docs/trialcost-r28-data/checks-fx/`)

* Unit tests of turbo.yml (both lists, `test_turbo_route2_r28` included): 11 of 11 and 81 of 81 passed.
* Stand-in driver suites: `run_host_gpu_multi_stub.sh` PASS; `run_host_gpu_stub.sh` PASS, with the new step 78b (no FAIL line); `run_host_gpu_warm_exit_stub.sh`
  PASS, and PASS again with `VGPU_HOST_GPU_ROUTE2=1`. All exited with status 0.
* The 140-file proof (`scripts/r6prove/prove.sh`, no card seen) against step 0's `pre` (r25-fold) and `base`: 0 different files in both, no empty hash
  file, no non-zero exit.
* `turbo/tools/check.sh`: "turbo layer reproduces public resolved (615 files checked)".
* Step 78b on the unfixed build: the third run dies with "Segmentation fault" (that build's stub log is not kept; the run of the step alone is described in section 4).

## 7. Not tested

* The sm_120 card (part M's 14.2 s rows), the A10G, other Ollama models with ROUTE2 from an empty table.
* COLD semantics for trials (section 5, item 2).
* The torch rows were single sequences, not 5-round medians: they show the plan of each run and its one-time cost, not small speed differences.
* Part V's 1-in-925 SIGSEGV was not reproduced, so the fix is not proven to be that crash.
* rig note: the rig's `~/r27/cold.tgz` (part V's tarball of its `cold` tree) was overwritten by mistake at the start of this part; the unpacked
  tree `~/r27/cold` is intact.
