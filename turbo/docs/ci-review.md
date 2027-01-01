# CI review (2026-12-13)

What the CI of this repository runs, what it costs, what it misses, and what changed on branch `ci-turbo` (off `r29-fold`). Goal: more coverage, less
time. Every number marked *measured* comes from the GitHub API: the last 30 completed runs of each workflow (127 runs, 399 jobs, 2026-11-18 to
2026-12-13; fewer where a workflow ran fewer times). Numbers marked *estimate* are not measured; a CI run of this branch is what proves them.

## 1. Where the time goes

**The runner queue, not the work.** The pool is server1 (76 of the 399 jobs), server2's two runners (242) and the burst instances when they are up (81).
A job waits a median **36 min** for a runner (p75 101 min, p90 192 min, *measured*), and every job also spends a fixed **1.0 min** in "Set up runner"
(median of every job, *measured*: the runner's own hook). So the number of jobs a change starts, and how many of them wait one after another, matters
more than the minutes inside them.

Example, turbo run 49102764498 (PR #28, 2026-12-13): 32 min of work, 70 min from push to the last job, because `layer` (1 min of work) waited 10 min,
and the four jobs behind it then waited 13, 34, 41 and 48 min for the two server2 runners and ran one after another.

### Per workflow (*measured*, successful runs; wall = push to last job done)

| Workflow, event | Runs | Jobs per run | Runner-min per run (median) | Wall (median) | Wall (max) |
| --- | --- | --- | --- | --- | --- |
| turbo, pull request | 11 ok of 30 | 5 | 32.0 | 120 min | 1324 min |
| workloads, pull request | 16 ok of 30 | 5 | 28.5 | 193 min | 1329 min |
| workloads, weekly | 1 | 8 | 55.4 | 147 min | |
| portability, pull request | 10 ok | 10 | 24.5 | 151 min | 430 min |
| portability, weekly / manual | 4 ok | 10 | 19.6 to 25.6 | 97 to 99 min | 272 min |
| build, pull request | 13 ok | 1 | 4.9 | 24 min | 149 min |
| bench-modes, weekly / manual | 8 ok | 1 | 44.0 (job median) | 48 to 50 min | |
| release, manual | 2 ok of 5 | 2 | 30.7 | 36 min | 52 min |
| xvendor-text | 0 runs in the window | 1 | | | |

### Per job (*measured*, successful jobs: median / p90 minutes, queue median)

| Workflow / job | Runtime | Main step | Queue | Fail / cancelled of n |
| --- | --- | --- | --- | --- |
| turbo / layer | 1.1 / 1.2 | check.sh: 1 s (the rest is "Set up runner") | 21 | 0 / 6 of 30 |
| turbo / swa-same-bits | 7.1 / 9.5 | build ~4.5 + three cuDNN checks ~1.5 | 17 | 0 / 12 of 28 |
| turbo / lt-shim-paths | 6.4 / 7.7 | build ~4.5 + ci_lt ~0.8 | 18 | 0 / 9 of 28 |
| turbo / fp4-direct | 9.8 / 11.1 | build ~4.5, fp4 0.8, fp4pre 3.8, run_host_gpu_stub 7.1, ... | 28 | 7 / 11 of 27 |
| turbo / build-and-unit-tests | 9.2 / 10.7 | host build 3.6, CPU turbo tests 2.2, regressions 1.7 | 5 | 1 / 11 of 30 |
| workloads / build, CUDA 13.0 | 8.7 / 11.2 | ci-build-engine 7.4 | 9 | 1 / 6 of 30 |
| workloads / 1 x h100 | 8.7 / 8.9 | 47 workloads x 2 modes 7.6 | 34 | 0 / 5 of 23 |
| workloads / 8 x h100 | 9.2 / 9.2 | 8.0 | 28 | 0 / 5 of 23 |
| workloads / HIP | 1.1 / 1.3 | | 23 | 0 / 11 of 29 |
| workloads / determinism | 1.2 / 1.2 | | 15 | 0 / 10 of 29 |
| portability / build (Rocky 8) | 14.5 / 19.9 | build-baseline 11.0 | 14 | 10 / 1 of 28 |
| portability / 9 distro jobs | 0.4 to 1.4 each | the run itself 0.5 | 28 to 48 | 3 / 2 of 17 each |
| build / build | 4.9 / 6.4 | build 3.5 | 20 | 4 / 0 of 25 |
| bench-modes / bench | 44.0 / 53.3 | timing 35.2, build 7.0 | 3 | 3 / 1 of 12 |
| release / build, pack, check | 30.6 / 46.4 | build 14.7, install-and-run 15.0 | 5 | 3 / 0 of 5 |

### Failures: real or not (*measured*, every failed job in the window, from its log)

| Workflow | Failed runs | Real (code) | Infrastructure | Notes |
| --- | --- | --- | --- | --- |
| turbo | 8 | 3: a compile error (fix-0031-memo), `test_turbo_ptx_card`, the multi-card stub on r25-fold (twice; the next run passed) | 4: the libs2 suite in the container (PR #28, runs 48913026307 to 49102764498) | the libs2 failures are the container's seccomp profile, section 3 |
| workloads | 1 | 1: the same compile error | 0 | the workload jobs themselves never failed in the window |
| portability | 9 | 2: a glibc symbol (turbo-cpu-integration), three Ubuntu images (round3-b) | 7: "Artifact storage quota has been hit" at upload-artifact | |
| build | 4 | 3: `triton_ptxas_beside_wrapper` (r25-fold) | 1: no `cmake` on a burst runner (44485395239) | |
| bench-modes | 3 | 1 | 2: artifact quota at "Keep the table" | |
| release | 3 | 2: install-and-run (r3-release-run) | 1: the guard "publishing needs a tag" (a manual non-dry run, working as meant) | |

Every code failure had a real error message (a compile error, a failing check) and the branch's next run, on a later commit, passed. None was
re-run on the same commit, so a flake cannot be ruled out completely, but none looks like one. The known flakes are all infrastructure
(artifact quota, a runner without cmake), and 11 of 30 turbo runs and 6 of 30 workloads runs were cancelled by a newer push (concurrency, as meant).

## 2. Duplicated work, tests that cannot fail, gaps

**The same engine built five times per turbo pull request** (*measured*): the host build in build-and-unit-tests (3.6 min) and three container builds
(swa, lt, fp4: ~4.5 min each) in `turbo`, plus `workloads`' build (7.4 min). `portability` and `release` build a sixth and seventh time on Rocky 8,
but that build is the product build and has to stay separate.

**Silent skips** (a suite that prints `SKIP` exits 0):

* `run_host_gpu_warm_exit_stub.sh` printed `SKIP: app needs libcublas.so.13 ...` in **every** fp4-direct run: the job never built the cuBLAS shim. The
  round 28 part M fix (the warms at exit) had no CI test.
* libs2 step 7 (patch 0092, cuBLAS triangular solves) prints `(step 7 skipped: no libcublas shim)` for the same reason: **round 29's 0092 card path had no
  CI test** even once the suite passes.
* The three cuDNN checks print `SKIP: cudnn-frontend could not be fetched` on a network failure and pass.
* `test_turbo_card_resident`, `test_turbo_card_rows_r25`, `test_turbo_memtrack_r28` print `(no write watch on this machine: ...)` and check nothing else
  where userfaultfd is missing. On the host runners it is there (server1 6.8, server2 7.0), but nothing would notice if a runner lost it.

**Suites that did not run at all:**

* fp4-direct ran its suites in one `bash -e` list. From 2026-12-12 libs2 failed, so `settle`, `torchk`, `fusion` and `graph` (patches 0079, 0080, 0076,
  round 28 N) did not run in any of the last four PR #28 runs.
* `run_host_gpu_alt_stub.sh` (patch 0072's step 6, edited by 0090) and `run_host_gpu_vmm_stub.sh` are registered ctests of the layer
  (`e2e_host_gpu_alt_stub`, `e2e_host_gpu_vmm_stub`) that **no job ran**.

**Round 29 (0091 to 0095) and the 0090 defaults.** Unit tests exist and run for all of them (`test_turbo_router3_r29`, `_verify_r29`, `_prefill4_r29`,
`_thin_r29`, `_r29_ergo2`, `_start_r29`, `_defaults_r28`). The runtime side is in the stand-in suites: `run_host_gpu_stub.sh` steps 90, 91, 93, 94, and
libs2 step 7 for 0092. Before this branch: steps 90 to 94 ran (inside the 7-minute stub suite), 0092's step 7 skipped itself, and libs2 failed.

**PR #28's libs2 failure in the container.** `host_gpu_libs2: ... loaded=0 refused=2`: both calls refused before any library was loaded. The card
library path needs the write watch (userfaultfd with `UFFD_FEATURE_WP_ASYNC`). Docker's default seccomp profile has **no rule for userfaultfd at all**
(moby/profiles `seccomp/default.json`, read 2026-12-13: the CAP_SYS_PTRACE rule lists kcmp, pidfd_getfd, process_madvise, process_vm_readv,
process_vm_writev and ptrace only), so commit b4cb7cb9's `--cap-add SYS_PTRACE` changed nothing, and run 49102764498 (at b4cb7cb9) failed the same
way. The diagnostic commit 2afb2d33 prints the refuse reason; its run (49109644768) was still queued when this was written. Fix on this branch:
a seccomp profile for the stand-in container that is Docker's default plus `userfaultfd` (`scripts/ci/seccomp-userfaultfd.json`) (still the runner's uid, no added capability) and `scripts/ci/uffd-probe.c`, which
fails the job up front, with the reason, when the container has no write watch.

**Triggers that miss changes or start too much:**

* `turbo` ran the job using `scripts/r19/*.sh` but did not trigger on `scripts/r19/**` (nor `scripts/toolchain-image.sh`).
* `workloads` triggered on `scripts/**`: every round's rig scripts (`scripts/r29-*`, 40-odd directories) started the whole matrix. It did not trigger on
  `engine/**`, so a subtree pull ran no workload.
* `xvendor-text` was manual only and did not run once in the window.
* `release` ran only on a tag or by hand, so the pack and install scripts were first exercised at release time (2 of 5 runs failed there).
* `build` did not trigger on `turbo/docs/user-guide.md` or `portability.yml`, which `tests/user_guide_test.sh` reads.

## 3. Decisions, job by job

Saved time is runner-minutes per run unless it says wall. "Queue hop" = one fewer job waiting in the queue (median 36 min, p90 192 min, *measured*).

### `turbo`

| Job | Decision | Why | Time | Coverage |
| --- | --- | --- | --- | --- |
| layer | **merge** into `unit` (first step) | 1 s of work behind a 1 min setup and a queue hop that every other job waited for | -1.1 runner-min; one serial queue hop gone (median 21 min wall, *measured*) | same (configure fails anyway when the layer does not apply) |
| swa-same-bits, lt-shim-paths, fp4-direct | **merge** into `standin`: one container build, every suite through `scripts/ci/standin-suites.sh`, 3 at a time | the same engine built three times; one failing suite hid the rest | -2 builds (~9 runner-min) and -2 setups; runner-min 23.3 -> ~15 (*estimate*); wall bounded by run_host_gpu_stub.sh (7.1 min, *measured*) | +warm-exit, +libs2 step 7 (0092), +alt, +vmm; settle/torchk/fusion/graph always run |
| fp4-direct's SYS_PTRACE | **fix**: default seccomp profile + userfaultfd, uffd probe | see section 2 | 0 | libs2 (0073, 0092), and any suite that needs the watch, can pass in the container |
| silent SKIPs | **fix**: a SKIP fails (`STANDIN_ALLOW_SKIP` for a deliberate one) | a skipped suite tested nothing and stayed green | 0 | warm-exit and 0092 were skipping |
| build-and-unit-tests | **keep** as `unit`, no `needs` | host compiler, the CPU levels of the runner itself, the error bounds; it does not need nvcc | the debug `ls/grep` step dropped | **improve**: a step fails when the write-watch tests ran without a watch |
| triggers | **fix**: + `scripts/r19/**`, `scripts/ci/**`, `scripts/toolchain-image.sh`, `CMakeLists.txt` | jobs ran those files without triggering on them | | |

Turbo per pull request: 5 jobs -> 2, 4 engine builds -> 2, about 32 -> ~24 runner-min (*estimate*), wall: two serial queue hops -> one, plus ~15 min
(*estimate*, was 120 min median *measured*, most of it queue).

### `workloads`

| Job | Decision | Why | Time | Coverage |
| --- | --- | --- | --- | --- |
| build + 1x + 8x + HIP + determinism (5 jobs) | **merge** into one job per toolchain: build, determinism, HIP, then each device count, on the same build | 4 queue hops after the build and an artifact round trip each (the artifact quota failed runs) | -4 setups, no artifact upload/download; PR: 28.5 -> ~19 runner-min (*estimate*: build 8.7 + 1.2 + 1.1 + 8.0 *measured* parts) | same checks |
| 1 x h100 on pull requests | **remove** from PRs, keep weekly/manual | the 8-GPU run covers every workload the 1-GPU run does plus the two multi-GPU ones; neither failed in 23 PR runs | -8.7 runner-min and one queue hop per PR (*measured* job time) | weekly keeps 1, 2, 8 on 13.0 and 2 on 12.0 |
| "Keep the logs" | **improve**: on a PR only when something failed | the table is in the summary; quota | less artifact storage | |
| triggers | **fix**: drop `scripts/**`, add `engine/**`, `cmake/**`, `CMakeLists.txt` and the scripts it runs; skip `*.md` and `turbo/files/docs/**` | rig scripts started it; subtree pulls did not | fewer runs (*estimate*: most round PRs touch rig scripts and docs) | + engine pulls |

### `portability`

| Job | Decision | Why | Time | Coverage |
| --- | --- | --- | --- | --- |
| build + 9 distro jobs | **merge** into one job: build, then each image in a loop | each distro run is 0.4 to 1.4 min (*measured*) behind a 1 min setup and a 28 to 48 min median queue; the artifact upload failed 7 of 9 failed runs | -9 setups and -9 queue hops; runner-min ~same (~25, *estimate*); wall 151 -> ~25 min + one queue (*estimate*) | same 9 images; `tests/user_guide_test.sh` reads the list from `DISTROS:` |
| triggers | **improve**: + `cmake/**`, `CMakeLists.txt`, `turbo/docs/user-guide.md` | the glibc-2.28 pthread bug this workflow found was a cmake change | | |

### Others

| Workflow | Decision | Why |
| --- | --- | --- |
| build | **keep**; + triggers on `turbo/docs/user-guide.md`, `portability.yml` | 4.9 min, real failures caught (3); the burst runner without cmake is a runner fix, not a workflow one |
| release | **improve**: dry run on pull requests touching `scripts/release/**`, `build-baseline.sh` or the workflow; publish job skipped on PRs | the release path was first exercised at release time |
| bench-modes | **keep** weekly/manual; artifact retention 90 -> 30 days | a timing on shared runners is not a gate; 2 of its 3 failures were the artifact quota |
| xvendor-text | **improve**: run on PRs touching `xvendor/**` or the engine's MUFU table | seconds long, never ran |

## 4. Not done here (needs a decision or a rig)

* **ccache.** The toolchain image is the public engine's (`engine/.github/ci-image/Dockerfile`, a subtree: not edited here) and has no ccache. A
  derived image in this repository (`FROM` it, `apt-get install ccache`, a cache directory on the runner mounted into the container, the
  ExternalProject given `-DCMAKE_CXX_COMPILER_LAUNCHER=ccache`) would cut the remaining builds (~4.5 min each) to about a minute on a warm cache
  (*estimate*). Worth it once the two-job layout above is green.
* **Share one build between `turbo` and `workloads`.** Both build the same engine (cuda13.0). One workflow with one build job and artifacts would save
  another build, but the artifact quota (hit on 2026-11-20 and since) argues against shipping a ~60 MB tree per run until storage is sorted.
* **Card tests.** The rig drivers (`scripts/r29-*/`, `turbo/card-run/`) rent AWS cards by hand. A `card` workflow with `workflow_dispatch` only, on a
  runner labelled `gpu`, is the right tier if such a runner ever exists; no runner in the pool has a card today.
* **Runner capacity.** Two server2 runners took 242 of 399 jobs. The queue (median 36 min) is the biggest cost; fewer jobs (this branch) is half of
  the answer, the other half is runners.

## 5. What a CI run of this branch has to prove

1. `turbo / standin` green: the uffd probe says "write watch available" in the container with the userfaultfd profile; libs2 passes (steps 1 to 7),
   warm-exit runs (no SKIP), alt and vmm pass (never run in CI before; they may need fixes of their own), and 3 suites at a time stay inside
   their timing checks (run_host_gpu_stub.sh measures a first launch against a driver start; warm-exit waits 1.5 s). If a suite proves timing
   sensitive under load, run it with `STANDIN_ONLY` alone or drop the parallelism to 2.
2. `turbo / unit` green, with the write-watch step passing on server1, server2 and a burst runner.
3. `workloads` on a PR: one job, determinism + HIP + 8 x h100; a manual run for the full matrix (1 2 8 on 13.0, 2 on 12.0) in two jobs.
4. `portability` manual run: one job, nine images, the summary per image.
5. `release` on a PR touching `scripts/release/`: dry run green, publish skipped.
6. `build`: `tests/user_guide_test.sh` passes with the `DISTROS:` list.
7. The measured after-numbers (runner-min, wall) to replace the estimates above.

## 6. Old job names

Docs written before this change name the old jobs: `swa-same-bits`, `lt-shim-paths` and `fp4-direct` are now suites of `turbo / standin`
(`scripts/ci/standin-suites.sh` names each), `build-and-unit-tests` and `layer` are `turbo / unit`. The `targets="test_turbo_core ..."` line and the
CPU-turbo `ctest -R` expression that rig scripts read from `turbo.yml` were kept until round 34 (section 7).

## 7. Round 34 (branch `r34-cleanup`)

* **Unit tests found, not listed.** `scripts/ci/turbo-unit-tests.py` selects the ctests named `test_turbo_*`, `test_host_gpu_*`, `test_card_gate`,
  `test_hostmap_cache`, `test_enterprise_turbo_gate`, `turbo_error_selftest`, `hostgpu_bench_selftest`, `numerics_selftest` and
  `numerics_mutations`, asks ctest (`--show-only=json-v1`) which executables and modules they run, builds those in one `cmake --build` with the
  regression steps' targets, and runs them; it fails below a floor count. The two hand-kept lists in `turbo.yml` (a target list and a regex, both
  edited by every part and dropped from in folds) are gone. Against the resolved tree of `r34-pr` (d4c8350a6): all 147 tests the job ran before
  are selected, plus `test_turbo_core` (registered, never run), the three Python self-tests (never run by any job) and round 34's new tests.
  Rig scripts: `scripts/r28-fold/checks.sh u` uses the script when the tree has it; older rig scripts that read the lists from `turbo.yml` work
  only on trees before round 34.
* **One build** in `unit` instead of five `cmake --build` calls, each waiting for its own slowest file (*estimate*: under a minute saved).
* **`scripts/ci/turbo-lint.sh`** (text only, after `check.sh`): no patch number used twice, the whole layer applies (check.sh applies stage 1
  only), every `run_*stub*.sh` of the layer is in `standin-suites.sh`, no log (`*.log`, `*.out`, `*.err`: removed repo-wide on 2026-12-18) or editor junk tracked anywhere.
* **Stand-in suite `amd-stub`**: `tools/amdcard-r33/run_stub.sh` (the AMD card path on a stand-in libamdhip64), in no job before; `standin` now also
  builds `vgpuhip`.
* Not done: ccache (section 4; also the runners' disks are cleaned after each run), `ctest -j` in CI (several tests time worker threads).
