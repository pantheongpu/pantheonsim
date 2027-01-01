# The round 25-27 card stack on a big, new card (round 28, part M "bigcard", patch 0069)

Measurements from 2026-12-11 on the rig below; every number is measured unless labelled.

Rig: g7e.2xlarge, NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120, 188 SMs, 96 GB), driver 620.70.10, us-east-2 (i-0xxxxxxxxxxxxxxxx),
8 vCPUs, 62 GB RAM. The Deep Learning AMI had CUDA 13.2 to 13.5; the user data installed 13.0, which every build here uses. Ollama v0.21.0 (no
Vulkan backend in its lib/ollama: only cuda_v12 and cuda_v13; OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1 set anyway in the table runs).
`fin` is r28-base (5fe1a74e, then 5c4ea8bf), `base` is fc40461f (r25-fold, before 0065-0067), `bc` is this branch with patch 0069.
Scripts: `scripts/r28/`. Data: `docs/bigcard-r28-data/`. All runs pinned to vCPUs 0-7 (the whole rig).

## 0. Step 0

- r28-base b1d7623f did not compile (two `Impl` members named `r27`, 0065's counters and 0067's router); main fixed it as 5fe1a74e.
- 5fe1a74e builds on the rig. Stand-in driver suites: `run_host_gpu_stub.sh` rc=0, `run_host_gpu_multi_stub.sh` rc=0.
- Unit tests: every target whose name has host_gpu, turbo, card_gate, hostmap or enterprise (a superset of turbo.yml's lists) passes. ctest's
  `e2e_host_gpu_*_stub` entries fail when ctest runs them, because ctest does not set `VGPU_ENTERPRISE_MODE=turbo`; run as CI runs them they pass.
- prove65 (`scripts/r27/prove65.sh`, base fc40461f against fin, simple mode and card-less turbo): `files=140 different=0 empty_hash_files=0
  rc_nonzero_base=0 rc_nonzero_fin=0`.

## 1. What is refused on sm_120, by reason (one logged run per row, `scripts/r28/count.sh`)

One run of every row with `VGPU_HOST_GPU_LOG=1`, under the router (cold, `VGPU_HOST_GPU_ROUTE_DIR=off`) and under `VGPU_HOST_GPU_ALL=1`, cut at 240 s
(mini-Ergo; 600 s for the first h100 decode rows) or 900 s (Ollama). Reasons are folded by `scripts/r28/reasons.py` (kernel and variable names
dropped). Files: `docs/bigcard-r28-data/count/`.

ALL=1, launches kept in the simulator (all rows that ended; 5 of 9 mini rows per profile did not end in 240 s, see section 2):

| reason | launches | kernels | runs |
|---|---:|---:|---:|
| safety: module variables: a variable is laid out differently in the card's image than in the simulator's (a relocation of a variable the card's image places elsewhere, in Mercury code) | 21,601 | 34 | 3 (all h100 profile) |
| class never | 12,511 | 5 | 6 (both profiles) |
| not asked (the launch never reached the card's decision: `mxfp4_gemv` of bench_fp4 gemv and fp4_experts, in every variant; not looked into further) | 384 | 1 | 3 |

- `class never` is the sm_90+ private forms in three PyTorch kernel families (5 instantiations): `DeviceSelectSweepKernel` (ENDCOLLECTIVE), `gatherTopK` (ENDCOLLECTIVE),
  `tma_scatter_add_kernel` (SYNCS.CCTL.IVALL, then UTMACMDFLUSH). mini-B on the sm_120 profile: 1,845 launches of 17,438.
- `module variables ... Mercury` appears only with the h100 profile: the simulator runs PyTorch's sm_90 cubin and the card gets the sm_120 build, whose
  variable relocations sit in Mercury code (patch 0044's rule refuses them). With the card's own profile the image is the simulator's, so it never fires.
- Router (cold), launches kept: policy min threads/work 242,966 (79 kernels, 19 runs); module variables 5,406 (h100 only); rent first push 2,822;
  bytes cost more than the simulator's time 1,135; rent module image 723; not asked 384; class never 7; history 2. The cold router sent 0 mini-Ergo
  launches to the card on either profile.
- Ollama v0.21.0 (granite3.1-moe:1b, smollm2:latest, smollm2:135m, llama3.1:8b), both profiles: ALL=1 runs every ggml launch on the card (4,013 to
  5,359 per run, 0 kept). No launch is refused for griddepcontrol (part N's 0070 case): this Ollama's ggml image loads as is, so 0070 was not
  cherry-picked. Router (cold) keeps 67 to 1,150 launches per run, all `rent or buy` or `policy`.
- No launch failed on the card (`failed=0` in every summary that printed).

## 2. The exit-time abort ("free(): invalid pointer") and its fix (round 26's library warms, patch 0061)

Seen in 5 of 20 cold-router count runs (status 134, after the summary lines; both profiles; never in an ALL=1 run that ended). Not the round 27
stack: the core (count.sh's command, bw mini-A) shows
- the aborting thread is a detached `lib_warm_start` thread (patch 0061, `host_gpu_r26_libs_members.inc`), holding `lib_warm_mu`, inside
  `cublasGemmEx` -> `cublasLtHSHMatmulAlgoGetHeuristic` -> `cuLibraryLoadData` -> `free()` in libcuda;
- the main thread is in `exit` -> `_dl_fini` -> `__cxa_finalize(libcublasLt.so.13)`: the library's static destructors run while the warm uses it;
- about 60 more `lib_warm_start` threads (one per new shape) wait on `lib_warm_mu`. `libs_summary` waited 2 s for them, then exit went on.
  Crash run: `warm_calls=3711 warmed=53 warm_s=105.9`; a run that ended well: `warm_calls=203 warmed=54 warm_s=3.5`.

Rate on the card (bw mini-A, count.sh's command, `scripts/r28` crash loop `crashloop.sh` on the rig):

| build | setting | runs | aborted |
|---|---|---:|---:|
| r28-base | as count.sh (driver's compute cache warm) | 30 | 1 (the first) |
| r28-base | MALLOC_CHECK_=3 MALLOC_PERTURB_=165 | 20 | 0 |
| r28-base | VGPU_HOST_GPU_ROUTE=0 (the rules before the router) | 20 | 0 |
| r28-base | CUDA_CACHE_DISABLE=1 (every kernel load cold) | 10 | 10 |
| r28-base | ROUTE=0 + CUDA_CACHE_DISABLE=1 | 5 | 5 |
| r28-base + fix (wx) | CUDA_CACHE_DISABLE=1 | 10 | 0 |
| r28-base + fix (wx) | ROUTE=0 + CUDA_CACHE_DISABLE=1 | 5 | 0 |
| r28-base + fix (wx) | as count.sh | 10 | 0 |

The router plays no part (ROUTE=0 aborts as often with a cold cache). The cold driver cache is what makes the warms
slow enough to be running at exit (the count rows each brought new shapes).

The fix (commit 732cdd44 on r28-bigcard, in r28-base as f2484b44; follow-up fa4fbca0), all in `host_gpu_r26_libs_members.inc`:
- the warms run on one worker thread from a queue (it was a detached thread per new shape, all blocked on one mutex);
- an atexit handler of their own, `lib_warm_halt`, registered again before each warm so that it runs before whatever the library registered at
  exit in earlier calls, stops new warms, drops the queued ones and takes `lib_warm_mu`, which waits for the warm in flight and is kept to the end;
- exit() from another thread runs the same handler there; quick_exit and _exit run no handler and no finalizer, as before.

Exit can now wait for up to one warm's length: 9.8 s was seen with a cold driver cache (`warm_s=9.84`, one warm), 0.55 s for all warms of a run with
the cache warm. When that wait is over a second the process prints `host_gpu_libs_exit: the process waited N s at exit for the card library's warm in flight`.

Test: `nvidia/tests/e2e/run_host_gpu_warm_exit_stub.sh` (stand-in driver plus a stand-in cuBLAS whose products take 150 ms and abort if the library's
finalizer has run; 24 new shapes, then exit), wired in turbo.yml's stand-in driver job. r28-base: 25 of 25 exits abort. With the fix: 25 of 25 end
with status 0 (20 exits from main, 5 exit() calls from another thread), and a 1.5 s warm in flight at exit is waited for and reported.

## 3. The card table (5 alternating rounds, `scripts/r28/table.sh`)

Trees: `wx` is r28-base with the warm-exit fix (5c4ea8bf + f2484b44, fa4fbca0's .inc), and `bc2` is this branch (0069 plus the same fix). Every
variant has its own ROUTE_DIR. The router variants were trained first (three runs of each row, the table in `docs/bigcard-r28-data/table/`'s
`train` logs). Then five alternating rounds followed, with one unrecorded warm-up per variant (scripts/r18/ab.py), pinned to vCPUs 0-7. Each cell is the
median (min-max) of the row's main metric, then the whole-process wall time and the launches on the card / in the simulator. "best fixed" is the
best of `default`, `all` and `host`. Full tables: `docs/bigcard-r28-data/table/{mini-bw,mini-h100,cuda}.md` (generated by `scripts/r28/table.py`).

Variants:

| variant | settings |
|---|---|
| `route` | the router, cold (`ROUTE_DIR=off`) |
| `warm`, `warm_again` | the router on a trained table (A/A pair) |
| `default` | `VGPU_HOST_GPU_ROUTE=0`, the rules before the router |
| `all` | `VGPU_HOST_GPU_ALL=1` (dropped on mini-Ergo rows: it collapses there, see section 1; one logged run per row is in `count/`) |
| `host` | card-less turbo (`VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent`) |
| `bigcard` | cold router with `VGPU_HOST_GPU_BIGCARD=1` (mini-bw and cuda only) |
| `bigcard_warm` | trained router with `BIGCARD=1`, its own table |
| `bigcard_all` | `ALL=1 BIGCARD=1` |

### mini-Ergo, sm_120 profile (`nvidia/rtx-pro-6000-server`), decode tok/s

| row | warm | default | host | bigcard_warm | bigcard_all | card launches (bigcard_all) | best fixed | warm/best |
|---|---|---|---|---|---|---:|---|---:|
| A | 29.0 (28.5-29.1) | 28.2 (27.9-29.4) | 33.1 (31.8-33.8) | 29.0 | 32.3 (15.5-32.6) | 20,929 | host | 0.88 |
| B | 13.3 (13.2-13.4) | 13.3 (13.2-13.5) | 10.6 (10.5-10.9) | 13.2 | 16.6 (16.5-16.9) | 17,438 | default | 1.00 |
| h1024-decode | 48.1 | 45.5 | 51.1 | - | 37.8 | 19,401 | host | 0.94 |
| h1024-p256 | 23.8 | 24.5 | 26.5 | - | 15.8 | 4,246 | host | 0.90 |
| h2048-decode | 37.3 | 37.6 | 28.3 | - | 31.0 | 19,688 | default | 0.99 |
| h2048-p256 | 16.8 | 16.7 | 15.8 | - | 13.4 | 4,484 | default | 1.01 |
| h4096-decode | 28.6 | 28.7 | 10.7 | - | 27.2 | 19,912 | default | 1.00 |
| h4096-p256 | 12.9 | 12.6 | 7.90 | - | 12.6 | 4,547 | default | 1.02 |
| h8192-decode | 20.8 | 21.0 | 3.53 | - | 19.8 | 20,101 | default | 0.99 |
| h8192-p256 | 8.08 | 8.21 | 3.06 | - | 8.91 | 4,547 | default | 0.98 |
| larger | 22.6 | 22.5 | 10.0 | - | 19.6 | 6,460 | default | 1.00 |

(`-` in bigcard_warm: within 1% of warm on that row; the full table has every cell.) The router (route, warm, warm_again, bigcard,
bigcard_warm) put 0 launches on the card in every row and every round.

mini-B in detail (the row where the card wins decode). Prefill is per run, in tok/s:

| variant | decode | prefill (5 runs) | wall s |
|---|---|---|---:|
| default | 13.3 (13.2-13.5) | 82.0-84.5 | 4.74 |
| warm | 13.3 (13.2-13.4) | 82.3-84.0 | 4.76 |
| bigcard_warm | 13.2 (13.1-13.2) | 82.3-83.8 | 4.75 |
| host | 10.6 (10.5-10.9) | 71.6-73.6 | 4.84 |
| bigcard_all | 16.6 (16.5-16.9) | 9.1, 24.3, 54.2, 54.0, 52.3 | 5.49 |

With BIGCARD on, the router does not choose ALL on mini-B. bigcard_all decodes 25% faster, but its prefill is lower: about 53 tok/s steady,
and lower while the card's modules load. Its whole run is also slower (5.49 s against 4.74 s), and the router prices the whole run. The earlier
single-run figure of 9.35 tok/s default decode was fin before the warm fix; the 5-round number is 13.3.

### mini-Ergo, simulated `nvidia/h100` on the sm_120 card, decode tok/s

Within 3% of the sm_120 profile's figure row for row (`mini-h100.md`). Examples: B default 13.4, A default 28.7 and host 33.3, h8192-decode default
21.1. The router puts 0 launches on the card. warm/best: A 0.88, h1024-decode 0.87, h1024-p256 0.96, larger 0.96, and 0.99-1.00 on the rest.

### Library and CUDA proxies (kernel seconds, lower is better)

| row | profile | route | warm | default | all | host | bigcard_all | best fixed | best/warm |
|---|---|---|---|---|---|---|---|---|---:|
| moe-cublas | h100 | 0.069 | 0.112 (0.111-0.115) | 0.068 | 0.048 | 0.065 | 0.049 | all | 0.43 |
| moe-cublas-grouped | h100 | 0.113 | 0.112 | 0.111 | 0.047 | 0.065 | 0.048 | all | 0.42 |
| bench_fp4-gemm | sm_120 | 0.048 | 0.048 | 0.048 | 0.048 | 0.048 | 0.048 | default | 1.00 |
| bench_fp4-gemv | sm_120 | 0.059 | 0.054 | 0.057 | 0.058 | 0.053 | 0.058 | host | 0.98 |
| fp4x-4 | sm_120 | 0.090 | 0.089 | 0.090 | 0.090 | 0.089 | 0.089 | host | 1.00 |
| fp4x-16 | sm_120 | 0.159 | 0.158 | 0.159 | 0.160 | 0.161 | 0.162 | default | 1.00 |
| swa-4096 | sm_120 | 0.019 | 0.019 | 0.019 | 0.019 | 0.039 | 0.019 | default | 1.00 |
| swa-32768 | sm_120 | 0.064 | 0.064 | 0.064 | 0.064 | 0.087 | 0.064 | default | 1.00 |

The fp4 and swa rows put 0 launches on the card in every variant: their work runs on the CPU host paths (fp4 ops, the attention op), and
under ALL the card took none (bench_fp4's mxfp4_gemv is "not asked", section 1).

### Ollama v0.21.0, simulated `nvidia/h100` (3 rounds, a fresh server per run, `OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`)

Every variant was run once first so the driver's ComputeCache holds ggml's PTX (`oll-warm/`, not timed). Values are medians (min-max) in tok/s,
with model load in seconds. Files: `docs/bigcard-r28-data/table/oll-h100/`.

| model | metric | route | warm | default | all | host |
|---|---|---|---|---|---|---|
| granite3.1-moe:1b | prefill | 121 | 184 (183-185) | 120 | 184 | 60.6 |
| | decode | 41.8 | 40.1 | 39.7 | 40.0 | 14.9 |
| | load s | 3.88 | 2.69 | 3.86 | 2.70 | 2.91 |
| smollm2:latest | prefill | 100 | 150 (150-153) | 100 | 152 | 36.2 |
| | decode | 43.7 | 42.9 | 43.6 | 42.9 | 6.45 |
| smollm2:135m | prefill | 175 | 241 (241-251) | 175 | 241 | 76.1 |
| | decode | 43.4 | 43.5 | 43.4 | 43.0 | 17.6 |
| llama3.1:8b | prefill | 50.8 | 50.9 (50.8-50.9) | 50.8 | 88.0 (87.7-88.7) | 0.844 |
| | decode | 37.2 | 37.4 | 37.1 | 36.9 | 0.051 |
| | load s | 10.5 | 10.5 | 10.5 | 4.87 | 55.2 |

- On the three small models, warm gets `all`'s prefill and load time: +40-53% prefill over default, 1.2 s less load. That is the same as on the L4.
- llama3.1:8b: warm stays on default and misses `all`'s prefill (50.9 against 88.0, 0.58x) and load (10.5 s against 4.87 s). This is the L4's
  smollm2:latest miss again: a whole-run price diluted by the server's idle time.
- Decode is the same in every card variant (about 37-44 tok/s, the server's own pace). Card-less `host` is 2-700x slower.

### Library proxies (cuBLAS through patch 0061, sm_120 profile, median ms per call)

`docs/bigcard-r28-data/table/libs-bw.md`. warm/best ranges from 0.88 to 1.03:
- `host` wins sgemm_512 (1.39 against 1.57), mm_f32 and mm_tf32 (about 0.91x), and gemv_bf16 (0.94x);
- `all` wins lt_bias_bf16 (0.0907 against warm 0.0985), batched_bf16 (0.435 against 0.463) and linear_bias_bf16_32 (0.94x);
- moe-cublas-32 (22 kernel launches): `all` 0.066 s against warm 0.153 s, 0.43x. This is the same unpriced card win as moe-cublas above.

## 4. Router choices against the L4's (round 27, `route-r27.md`)

| finding | L4 (r27) | this card (sm_120) |
|---|---|---|
| mini-B: warm takes `all`'s prefill | yes: warm 94.9 against all 95.2 and default 68.6 | no: the card's prefill (bigcard_all about 53 steady) is below the simulator's 83; warm stays on default, correctly by whole-run time |
| decode where the card loses | warm keeps default | the same (all rows) |
| card-less `host` faster on short rows | warm 0.70-0.94x of host | the same on A, h1024 (0.87-0.94x); host loses from h2048 up (host 3.5 against 21 tok/s on h8192) |
| library proxies under 128 launches never priced | moe-cublas host 0.112 vs warm 0.173 | moe-cublas `all` 0.048 vs warm 0.112: the card's win is 2.3x and still unpriced |
| Ollama: warm takes `all`'s prefill | granite yes; smollm2:latest missed (0.69x) | granite, both smollm2 yes; llama3.1:8b missed (0.58x prefill, 2.2x load time) |
| warm slower than cold | not seen | moe-cublas: warm 0.112 against route 0.069 and default 0.068 (below) |

**Warm regression on moe-cublas (0067, measured, not fixed here).** In every warm run the learned table's gate is `default`, but the card is
started anyway (`host_gpu_start: started=1 thread_s=0.71`), and cuBLAS is loaded into the card namespace inside the timed loop (`host_gpu_libs:
loaded=1 load_s=0.044`). All 44 launches are then kept as too small (`host_gpu_policy: kept=44 kept_early=44`). The cold router and default never
start the card (`card_sm=0`, `loaded=0`). The 0.043 s gap equals load_s. Whole-run wall is 1.47 s against 1.40 s. The fix belongs to 0067: a learned
`default` gate should not start the card or load the libraries.

**Exploration collapse when training (0067, measured).** With an empty table, warm's first recorded run on mini-bw explores the card
without BIGCARD. That runs into section 1's flip storm: h1024 188 s, h2048 652 s, h4096 over 900 s (cut). The second run is learned and
normal (for example 2.9 s, 48 tok/s). bigcard_warm explores cheaply (4.6-22 s), because 0069 removes the refusals that cause the flips. Suggested for
the router: leave units that hold class-never kernels out of exploration, or count side changes as cost.

## 5. Matching the card to the simulated GPU (idea 3: sm_120 profile against h100)

- **Speed with the router or default:** no difference (section 3, within 3% row for row). Nothing goes to the card on mini-Ergo in either profile.
- **Under ALL=1** the profile decides what the card may run:
  - with `nvidia/h100`, the simulator runs PyTorch's sm_90 cubin and the card gets the sm_120 build. Module-variable relocations in Mercury code
    refuse 21,601 launches (34 kernels) for safety. Those launches cannot be admitted, because the card's code is another build.
  - with the card's own profile the image is the simulator's own (`same_as_sim`). The refusals left are class never: 1,845 launches on mini-B.
    0069 admits them, and every launch runs on the card.
- **Recommendation:** a run that wants the card for PyTorch work on an sm_120 card should simulate the card's own generation. With another
  generation's profile, ALL=1 is unsafe to widen.

## 6. Patch 0069: card-local sm_90+ forms (`VGPU_HOST_GPU_BIGCARD=1`, off by default)

What it does: `turbo/files/include/vgpu/host_gpu_r28_bigcard.hpp` turns class Never into Extra for ENDCOLLECTIVE, ELECT, SYNCS, ARRIVES,
USETMAXREG, UBLKCP, UBLKRED and UTMACMDFLUSH. It does so only when:
- the switch is exactly `1`;
- the card runs the simulator's own image (`same_as_sim`, not PTX, not retargeted);
- the form has no cluster, CTA-pair, multicast or tensor-map modifier and no undecoded modifier.

Tensor-map loads and stores, tensor memory, warpgroup MMAs and cluster barriers stay Never. The summary line is `host_gpu_bigcard: on=1 admitted_insns=N kernels=N`.

Before and after (mini-B, sm_120 profile, ALL=1):

| | launches on the card | refused | side changes | decode tok/s | prefill tok/s | source |
|---|---:|---:|---:|---|---|---|
| r28-base, ALL=1 | 15,593 | 1,845 (class never) | 3,690 (1.27 TB moved) | 0.033 | 1.74 | single uncut run (the perf investigation; the count run was cut at 240 s) |
| 0069, ALL=1 BIGCARD=1 | 17,438 | 0 | 0 | 16.6 (16.5-16.9) | 52-54 steady | table, 5 rounds |
| default (no card) | 0 | - | - | 13.3 (13.2-13.5) | 82-84 | table, 5 rounds |

Proofs:
- simple and exact mode: `scripts/r28/prove69.sh`, base fc40461f against bc and against bc with BIGCARD=1: 140 files, 0 different, both;
- unit test `tests/unit/test_turbo_bigcard_r28.cpp` (5 tests, wired in turbo.yml); all 93 host_gpu/turbo unit targets pass on the rig;
- stand-in driver step 69 in `run_host_gpu_stub.sh` (fit90 elect, BIGCARD=1 with VERIFY=1); both stub suites rc=0; `turbo/tools/check.sh` passes;
- verify: section 7.

Default: keep it off. Only mini-B gains on decode, and the router never chooses ALL on these rows. Turning it on for `ALL=1` users is safe by
the verify evidence and costs nothing when ALL is off (bigcard and bigcard_warm equal route and warm on every row).

## 7. Error against the simulator (`VGPU_HOST_GPU_VERIFY=1`, `scripts/r28/verify.sh`)

Each launch on the card is also run by the simulator, and the memory it touched is compared. One run per row, on shortened inputs (verify is
slow: it compares every touched word after each launch). Files: `docs/bigcard-r28-data/verify/`.

| row | build / profile | launches on the card | words compared | different | outside tolerance | max_abs | max_rel |
|---|---|---:|---:|---:|---:|---:|---:|
| mini-h1024 `--prompt 8 --new 2`, bigcard_all | bc2, sm_120 | 3,560 | 2.07e11 | 687 | 0 | 3.81e-6 | 2.56e-7 |
| mini-A `--prompt 8 --new 2`, bigcard_all | bc2, sm_120 | 3,849 | 1.57e11 | 1,167 | 0 | 3.81e-6 | 2.39e-7 |
| mini-B `--prompt 16 --new 2`, bigcard_all | bc2, sm_120 | 5,985 | 1.06e12 | 10,119 | 0 | 3.81e-6 | 3.45e-7 |
| moe-cublas, ALL=1 | wx, h100 | 44 | 9.99e9 | 0 | 0 | 0 | 0 |
| moe-cublas-grouped, ALL=1 | wx, h100 | 16 | 3.63e9 | 0 | 0 | 0 | 0 |
| bench_fp4 gemm, ALL=1 | wx, sm_120 | 1 | 950,272 | 13,785 | 13 | 1.95e-3 | 5.99e-5 |
| Ollama granite3.1-moe:1b, ALL=1 (partial, see below) | wx, h100 | 7,562 | 4.07e12 | 11,252 | 2,875 | 0.328 | 2.38 |

- **0069's admitted kernels** are in the three mini rows: every class-never launch ran on the card under verify. The worst error is a 1-ulp-scale
  bf16/f32 difference (max_rel 3.45e-7); no word was outside tolerance.
- **cuBLAS products** (moe-cublas): the card's results are the simulator's bit for bit.
- **bench_fp4 gemm**: one launch, 1.45% of words differ, 13 outside tolerance, max_rel 6.0e-5. This is the card's accumulation order in the
  fp4 product.
- **Ollama granite** was stopped by hand after 50 min (7,562 verified launches, the load and the first requests), to give route2 the rig time
  (section 8). The summary is of the partial log. Almost all differences are in two kernels:
  - `mul_mat_f` (23 launches with differences, max_rel 4.2e-4): the card's f32 accumulation order;
  - `topk_moe_cuda` (69 of 305 launches, max_rel 2.38): the expert choice. A near-tie between router logits that differ in the low bits picks
    another expert, and its weight then differs by O(1).
  The text of a full run was not recorded. Round 27 saw the same texts in every card variant (route-r27.md section 7).
- **Not run:** the Ollama smollm2:135m verify (dropped for route2's time). Verify was not run on the h100-profile mini rows (no launch reaches
  the card there except under ALL, where module variables refuse them) or on llama3.1:8b.

## 8. Part V's router (patch 0078, `VGPU_HOST_GPU_ROUTE2=1`) on this card (`scripts/r28/route2.sh`)

Build `r2` is origin/r28-route2 ca55cc6c (it carries the warm-exit fix). The 0067 variants use `wx`, the table's build. Every router variant has
its own emptied route dir. Training is as in the table (the warm variants: warm-up + 2 rounds), then 5 alternating rounds. Data:
`docs/bigcard-r28-data/route2/`. Because training gives only 3 runs, ROUTE2 was still trying policies in the first one or two timed rounds; the
medians include those rounds, and the per-round choice is given.

### (4) The 0067 card-trial storm rows: empty table, no BIGCARD, runs 1-4 in a row

| row | run 1 (cold: default) | run 2 (card trial) | run 3 (cpu trial) | run 4 | 0067's card exploration |
|---|---|---|---|---|---|
| bw-h1024-decode | 3.00 s, 43.8 tok/s | 17.8 s, 42.8 | 2.92 s, 47.6 | 2.87 s, 48.7 | 188 s |
| bw-h2048-decode | 4.34 s, 32.4 | 19.2 s, 36.9 | 4.21 s, 27.3 | 4.11 s, 30.4 | 652 s |

The card trial ends at unit 85 (`ended=1 end_unit=85`, 84 card launches), and card is then ruled out (`out=2`). Of the trial's card time,
14.2 s is the card's one-time module loads (`onetime_s`). The trial no longer runs into section 1's side-change storm.

### (1) Library proxies, h100 profile (kernel_loop_s, median (range); whole-run wall)

| row | default | all | 0067 warm | ROUTE2 cold | ROUTE2 warm |
|---|---|---|---|---|---|
| moe-cublas | 0.112, 1.49 s | 0.0486, 1.40 s | 0.0676, 1.42 s | 0.0688, 1.41 s | 0.0668 (0.0653-0.230), 1.34 s |
| moe-cublas-32 | 0.154, 17.3 s | 0.0662, 17.0 s | 0.155, 17.3 s | 0.155, 17.3 s | 0.0662 (0.0657-0.204), 17.0 s |

- ROUTE2 warm, moe-cublas:
  - round 2 (default trial) started the card and loaded cuBLAS in the loop (0.230);
  - rounds 3-5 chose cpu, 0.065-0.067, with `host_gpu_start: started=0` and `host_gpu_libs: loaded=0`;
  - it does not pick the card: the record has card 1.429 s against cpu 1.292 s.
- ROUTE2 warm, moe-cublas-32: rounds 3-5 chose card. All 22 launches ran on the card at 0.066, as `all` does, with started=1 and loaded=0.
- Card start and cuBLAS load, out of 5 runs:

  | variant | moe-cublas started / loaded | moe-cublas-32 started / loaded |
  |---|---|---|
  | default | 5 / 5 | 5 / 5 |
  | 0067 warm | 0 / 0 | 5 / 5 |
  | ROUTE2 cold | 0 / 0 | 5 / 5 |
  | all | 5 / 0 | 5 / 0 |

  The 44 ms cuBLAS load (`load_s=0.044`) lands in the timed loop of whichever variant starts the card while staying on the host.
- In section 3's table it was the other way round: 0067 warm started the card (0.112) and default did not (0.068). Which run starts the card is
  not stable between the two scripts. One difference seen: this run loaded the libraries from /usr/local/cuda/lib64, the table's from
  /usr/local/cuda-13.0/lib64.

### (3) The rows where card-less `host` wins, sm_120 profile (decode tok/s; whole-run wall)

| row | default | host | 0067 warm | ROUTE2 warm |
|---|---|---|---|---|
| mini-A | 29.1 (27.7-29.6), 3.17 s | 33.7 (33.1-34.1), 2.87 s | 28.8, 3.13 s | 28.6 (24.7-31.2), 3.12 s |
| h1024-decode | 46.7, 2.96 s | 50.8, 2.74 s | 47.8, 2.88 s | 47.9 (43.9-49.1), 2.88 s |

- ROUTE2 chose cpu from round 2 on mini-A and from round 3 on h1024. In those rounds the card is not started (`started=0`, `card_sm=0`): 28.4-31.2
  tok/s at 3.03-3.13 s whole-process wall on mini-A (the router's own `wall_s` says 2.82-2.91 s).
- It still trails card-less `host` by 0.1-0.25 s of wall time. That gap is not a card start; its cause was not measured.
- 0067 warm stayed on default.

### (2) Ollama llama3.1:8b, h100 profile (5 rounds after a ComputeCache pass and 3 training runs; median (range))

| variant | load s | prefill tok/s | decode tok/s | warm prefill tok/s | request time s (load + the four requests) |
|---|---|---|---|---|---|
| default | 10.5 | 50.7 (50.3-50.8) | 36.8 | 2,420 | 14.17 |
| all | 4.88 | 88.1 (87.0-88.9) | 36.9 | 2,460 | 7.14 |
| 0067 warm | 10.5 | 50.6 (50.4-50.9) | 37.0 | 2,400 | 14.17 |
| ROUTE2 warm | 4.90 | 89.4 (87.6-89.6) | 37.0 | 2,280 | 7.14 |

ROUTE2 warm matches `all` in every timed round: load 4.89-4.90 s, prefill 87.6-89.6. That fixes 0067's miss on this row (0.57x prefill, 2.1x
load). r15_ollama.py records no host_gpu summary for the server, so the policy chosen is inferred from the numbers. The process wall time of the
server was not recorded; the last column is the sum of the client's load and request times.

### Summary for the router's default

| shortfall of 0067 on this card | ROUTE2 |
|---|---|
| card trial storm on an empty table (188 s / 652 s) | fixed: the trial ends at unit 85, 17.8 s / 19.2 s (14.2 s of it is module loads) |
| moe-cublas: a default gate that still starts the card and loads cuBLAS in the loop | fixed once chosen (cpu, no start, no load); the card is not picked (card dearer by whole run) |
| moe-cublas-32: card win not priced (0.43x) | fixed: picks the card, 0.066 = `all` |
| llama3.1:8b: `all`'s prefill and load missed | fixed: 4.90 s load, 89.4 tok/s = `all` |
| card-less `host` faster on short rows | partly: picks cpu (no card start), still 0.1-0.25 s behind `host` |
| training cost | the first 1-2 runs after the 3 training runs were still trials (moe-cublas 0.230, mini-A 24.7 tok/s) |
