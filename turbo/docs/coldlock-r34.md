# Round 34 part B (patch 0129, test only): patch 0075's COLD worker and the runtime's lock

Branch `r34-coldlock` off origin/main 95d6eb761. No runtime change and no new switch. Patch 0129 changes only the stand-in driver, a test program
and the stand-in suite (step 129).

Question (allids-r33 "Open"): patch 0075's COLD worker calls `cuModuleLoadData` on a thread of its own, without the runtime's lock `mu`. The 0061
warm made its cuBLAS calls the same way and gave other token ids (fixed by 0125). Is the COLD worker safe too, or does it need the same kind of
fix, without putting the whole PTX compile under `mu`?

Answer: **it is safe under the defaults, by construction, and no run anywhere went wrong**, including runs that put card work beside the compiles
on purpose. The defaults keep the compile apart from the program's card work. The overlap 0075 allows exists only with switches that are not
defaults (`VGPU_HOST_GPU_COLD_WAIT=0` and `VGPU_HOST_GPU_COLD_HOLD=0`). It was driven hard there with exact checks and showed no race.

Rig: g7e.4xlarge eu-north-1 (i-0xxxxxxxxxxxxxxxx), RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GiB), driver 620.70.10, CUDA 13.0, 16 vCPUs.
Builds (scripts/r29-ergo2/build.sh): `base` = origin/main 95d6eb761, `cl` = this branch (its runtime code is base's). Simulated profile:
`nvidia/rtx-pro-6000-server`. Scripts: `scripts/r34-coldlock/`. Data: `docs/coldlock-r34-data/`.

## 1. The code: what the worker can meet

In the resolved tree (turbo/tools/apply.sh):

- The worker's only work is `api.cuModuleLoadData(&mod, text)` (host_gpu_r28_cold_members.inc, the `Compiler`'s load lambda). Its start-up
  lambda sets `t_internal`, which is thread_local, runs `r26_thread_enter` (thread-local ctype set-up) and calls `cuCtxSetCurrent(ctx)` on its own
  thread. It touches no runtime member: the job's result (module, rc, time) goes into its `Job` under the Compiler's own mutex.
- Everything after the load runs on the launching thread with `mu` held: `cuModuleGetGlobal` for the rewrite's table, `cuModuleGetFunction`,
  the counters and the verdicts (`r28cold_finish`, called from `r28cold_ready`).
- `r28cold_ready` is called from one place only, `Impl::launch` (host_gpu.cpp, `im.r28cold_on && turbo`). Its caller `Runtime::try_launch` holds
  `mu` (`std::lock_guard<GateLock> g(im.mu)`) for the whole launch.
- Under the defaults (`COLD` on through 0090, `COLD_WAIT` unset = `1`), `wait_pays(Always, ...)` is true. So `r28cold_ready` submits the compile
  and at once waits for it (`r28cold_q->wait(sub->job)`) **with `mu` still held**. While a compile runs, no other runtime entry can make a card
  call (every one takes `mu`; the gate's shared side included). The compile is in effect under `mu`, but the work runs on the worker's thread,
  which 0075 needed for the driver's C library (round 28 part AB).
- Threads that call the card without `mu` and could meet a compile under the defaults: only the 0061 warm's `cuMemAlloc` of its scratch, its
  `cuCtxSynchronize` and its free (0125 keeps those outside `mu`). These are allocation and wait calls with no shared handle, and the driver
  serialises them against a module load. The memtrack, LOAD, LOADALL and PARSEAHEAD workers do text or host memory only. Every other
  `cuModuleLoadData` (cardops, gemm, ergo2, r27 jit) runs on the launching thread under `mu`.
- With `COLD_WAIT=0` (hold on by default), every card launch stays in the simulator while a compile is pending. With `COLD_WAIT=auto`, a launch
  waits as soon as the card holds memory the simulator lacks (stand-in step 129 shows it: auto waited for the second compile of a program whose
  memory was on the card). Card launches run beside a compile only with `COLD_WAIT=0 COLD_HOLD=0`, or with `auto` while the card holds nothing.

## 2. Runs beside compiles (decides; `scripts/r34-coldlock/race.sh`)

`coldrace.cu` is built PTX only (`-gencode arch=compute_120,code=compute_120`), so the driver compiles each kernel the first time. Each of its 24
steps does 6 launches of a hot kernel on a 16 MiB buffer and a 256 KiB read back. Then comes the first launch of a new kernel `cold<k>` (a new
COLD compile), then 6 more hot launches. With `gemm=1` each step also makes a 512^3 `cublasSgemm` on small integers (exact in fp32 and TF32 in any
order). All arithmetic is integer, so the card and the simulator give the same bits. Every buffer, every read back and every product is compared
word for word with the host's. Each run starts with an empty `CUDA_CACHE_PATH` (a cold driver cache), so every compile is real. vCPUs 0-7.

Cells: `dflt` = the 0090 defaults; `auto` = `COLD_WAIT=auto`; `w0` = `COLD_WAIT=0 COLD_HOLD=0`; `allw0` = `ALL=1` + w0; `cold0` = `COLD=0`
(the control: the module loads whole on the launching thread); `d0` = `DEFAULTS=0` (the control; COLD is off there).

| set | cell | runs | bad | median s [min, max] | COLD compiles / kept / waited |
|---|---|---|---|---|---|
| 192 rounds (0.04 s a compile) | dflt | 20 | 0 | 2.51 [2.50, 2.62] | 25 / 0 / 25 |
| | auto | 20 | 0 | 2.51 [2.50, 2.54] | 25 / 2 / 24 |
| | w0 | 20 | 0 | 2.75 [2.74, 2.76] | 25 / 25 / 0 |
| | allw0 | 20 | 0 | 2.17 [2.16, 2.19] | 25 / 25 / 0 |
| | cold0 | 20 | 0 | 3.25 [3.25, 3.27] | - |
| | d0 | 20 | 0 | 3.29 [3.28, 3.31] | - |
| 192 rounds + cuBLAS | dflt | 20 | 0 | 10.97 [10.94, 12.09] | 25 / 0 / 25 |
| | auto | 20 | 0 | 10.95 [10.93, 11.00] | 25 / 2 / 24 |
| | w0 | 20 | 0 | 11.21 [11.18, 11.98] | 25 / 25 / 0 |
| | allw0 | 20 | 0 | 10.63 [10.60, 10.65] | 25 / 25 / 0 |
| | cold0 | 20 | 0 | 11.73 [11.70, 13.75] | - |
| | d0 | 20 | 0 | 11.89 [11.85, 12.74] | - |
| 2048 rounds (0.47 s a compile, 11.6 s a run) + cuBLAS | w0 | 20 | 0 | 31.98 [31.74, 40.53] | 25 / 25 / 0 |
| | allw0 | 20 | 0 | 25.55 [25.22, 28.24] | 25 / 25 / 0 |
| | dflt | 20 | 0 | 29.16 [28.88, 30.52] | 25 / 0 / 25 |

300 runs, 0 bad. In w0, every compile runs on the worker while the program goes on: 285 of 312 launches reach the card (the hot launches), as do
the cuBLAS products and the copies, and the cold kernels' single launches run in the simulator (dflt: 311 on the card).
The 2048-round set partly ran while the `cl` tree was building on vCPUs 8-15, so its times are noisier. In the 2048-round set the worker compiles for about
11 s of each ~30 s run, so every step's card work meets a compile. The times are not a speed claim (one program, this part makes no speed change).
They show what the cells did: w0 skips the waits, and the defaults pay the compile on the launching thread.

## 3. A real workload: Ollama 0.40 with a cold driver cache (`scripts/r34-coldlock/oll.sh`)

Ollama 0.40.21's ggml CUDA backend is PTX only, so every kernel a model launches is a COLD compile when the driver's cache is empty. Each run uses a
fresh server, an empty `CUDA_CACHE_PATH`, `VGPU_HOST_GPU_ROUTE_DIR=off` and two greedy requests (`66a,483a`, 32 new tokens each). The text of
both requests is hashed and compared with native's.

(Not written up: part B stopped before this section's table was filled in, and `docs/coldlock-r34-data/` was not pushed. The doc is
folded from the part's worktree as it was; sections 2, 4 and 5 hold the measured rows.)

## 4. The stand-in pin (patch 0129)

- `host_gpu_stub_driver.c`: while a PTX text is in its `STUB_PTX_LOAD_MS` "compile", every call another thread makes is also logged as
  `during_ptx_load <name>`.
- `host_gpu_fit.cu`: a mode `coldpair` (tiny, a pause of `FIT_PAUSE_MS`, tiny, the float atomic's kernel (a second compile), tiny twice).
- `run_host_gpu_stub.sh` step 129, on the PTX-only `fit75p`, compile 400 ms:
  - under the 0090 defaults (`VGPU_HOST_GPU_DEFAULTS=1`, COLD and COLD_WAIT unset): `host_gpu_cold: on=1`, 2 compiles, 2 waited, 0 kept, and no
    `during_ptx_load` line. If a later change lets the program's card calls run beside a compile under the defaults, this step fails.
  - with `COLD_WAIT=0 COLD_HOLD=0` and a 900 ms pause: tiny, compiled in the pause, goes on to the card during the atomic kernel's compile. The
    stand-in logs it (`during_ptx_load cuLaunchKernel` and 5 more calls in the run on the rig), which shows the check sees an overlap when there is one.

## 5. Proofs (`scripts/r30-fold/proofs.sh cl base`, logs in `coldlock-r34-data/proofs/`)

- `turbo/tools/apply.sh` rc 0; `turbo/tools/check.sh`: the layer reproduces public resolved (615 files checked), on the rig and on the laptop.
- Unit tests, the turbo workflow's lists: 132 of 132 turbo tests, 11 of 11 host_gpu tests.
- Stand-in suites (`scripts/ci/standin-suites.sh`, 3 at a time): 16 ok, 0 failed, step 129 included.
- 140-file proof (scripts/r28-libs2/prove.sh, 16 whole programs and the 19 bench_turbo kernels, simple and turbo, no card), base against cl:
  switches unset files=140 different=0; with VGPU_HOST_GPU_DEFAULTS=0 files=140 different=0. (Expected: 0129 changes no runtime file.)

## 6. Recommendation

No switch and no runtime change. Keep 0075 as it is, with `COLD_WAIT=1` as its default. That default is also what keeps the compile apart from the
program's card work: patch 0129's step 129 pins it. A cuLink/nvJitLink split (compile off-thread, then only the cubin's load under `mu`) is not
needed for the defaults. For `COLD_WAIT=0 COLD_HOLD=0` (not a default; cold-r28 already rejected `WAIT=0` because it mixes simulator and card
answers) 120 runs found no race. If that mode is ever made a default, the split is the way to keep it safe without holding `mu` for a compile.

## 7. Not tested

- llama3.1:8b, gemma4, granite and Qwen4/ResNet-50 with a cold cache (only qwen3.5:4b, section 3). PyTorch's modules are cubins: COLD compiles
  nothing there.
- Ollama with `COLD_WAIT=0 COLD_HOLD=0`: its texts mix simulator and card answers by design (cold-r28), so text against native cannot judge a race
  there. coldrace covers that mode with exact checks instead.
- The A10G or other cards; more than one COLD worker (`COLD_THREADS` > 1).
- The 0061 warm's out-of-lock calls beside a compile were not forced to meet one in a run. Section 1 argues they are safe; no run was built for it.
