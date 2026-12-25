# CI review, 2026-12

What every workflow costs, which tests earn their place, and what changed on the `ci-public` branch to spend less
time on CI while running more. Written 2026-12-13 from the GitHub API record of the 500 workflow runs of
2026-12-09 00:17 to 2026-12-13 13:14 UTC (22 pull requests), the job and step timings of 115 of those runs (35 of
`ci.yml`), and the logs of 17 jobs. Nothing here was measured by running the suite on a developer machine.

Words used below:

- **pool**: the self-hosted runners named by `BURST_RUNS_ON` / `CONTAINER_RUNS_ON` (the long container jobs). Few
  machines, so a job there waits for a slot.
- **ML runner**: the self-hosted runner named by `ML_RUNS_ON`, whose image has ROCm and PyTorch.
- **hosted**: GitHub's `ubuntu-24.04` / `ubuntu-22.04` runners (4 cores, 16 GB). Queue time is seconds at the median.
- **measured**: from the runs above (median, and p90 where it matters). **estimate**: worked out from measured parts,
  not yet seen in a run; each says what it rests on.

## Where the time went (before)

### Per pull request

A pull request that touches the simulator's sources starts `ci.yml`, `CUDA toolkits`, `Action`, `ROCm libraries`,
`Fuzzing` and `External suites smoke` (others only on their own files). Job medians of successful jobs:

| workflow / job | runs on | median job (min) | p90 job | queue median / p90 (min) |
|---|---|---|---|---|
| ci.yml build + unit tests | hosted | 82.5 (build 8.0, ctest 83.5 incl. overlap) | 114.5 | 0.1 / 13 |
| ci.yml pantheon workloads | hosted | 17.4 (build 13.9, run 2.0) | 23.8 | 4 / 21 |
| ci.yml AMD code objects | hosted | 17.0 | 20.6 | 0.8 / 19 |
| ci.yml SASS on every architecture | pool | 9.5 (build 6.5, tests 1.8) | 120 | 64 / 547 |
| ci.yml ollama on every GPU (NVIDIA) | pool | 19.7 (build 6.3, test 11.3) | 31.5 | 94 / 567 |
| ci.yml ollama on amd/* (six jobs) | pool | 3.8 each (build 1.5, test 4 s) | 4.9 | 25 to 49 / 89 to 400 |
| ci.yml ASan + UBSan (three shards) | pool | 95.6 each (build 7.8, ctest 83.9) | 153 | 120 / 558 |
| ci.yml ThreadSanitizer | pool | 92.0 (build 7.1, ctest 83.1) | 193 | 38 / 640 |
| ci.yml PyTorch, ROCm and the rest (`ml`) | ML runner | 40.1 | 40.6 | 12 / 52 |
| ci.yml / others: find the toolchain images | pool | 1.1 | 1.9 | 8 / 250 |
| CUDA toolkits, three legs (12.4, 12.8, 12.9) | hosted | 119, 136, 166 (ctest 100 to 144, one test at a time) | 156 to 171 | 0.1 to 7 / 23 |
| Action, nine jobs | hosted | 10.7 to 24.1, sum 144 | | 0.1 / 28 |
| ROCm libraries (PyTorch + OpenMP/OpenCL) | hosted | 34.5 + 5.0 | 45 | 0.1 / 25 |
| External suites smoke | hosted | 7.9 | | 12 / 42 |
| Fuzzing | hosted | 10.5 | 51 | 0.1 |

Totals per pull request, from the medians: about **432 pool-minutes**, 40 ML-runner minutes and about **800
hosted minutes** (117 in ci.yml, 421 CUDA toolkits, 144 Action, 40 ROCm libraries, the rest small). The wall time of a
green `ci.yml` run on a pull request was **421 minutes at the median, 547 at p90** (16 green runs); it is the pool's
queue and the ASan shards, not the hosted jobs, that set it.

### After a merge and nightly

| workflow | when | measured | note |
|---|---|---|---|
| ci.yml (push) | every merge | 96 min wall median | build + unit tests only, as intended |
| Workloads | every merge, nightly | 18 machines x 19.5 min (build 14, run 4.3) | the same two builds made eighteen times, no compile cache |
| ci.yml (schedule) | nightly | 570 min wall median | everything, on main |
| SASS and PTX | nightly | ptx 86, interp 105, jit 62 min; 17 min of each is the build | ptx and interp failed every night |
| Lazy modules nightly | nightly | cancelled at its 120 min limit, every run | no result in the window |
| CUDA toolkits, ROCm libraries, Action, version matrix, ... | nightly | as on pull requests | |

### Failures

- `ci.yml` on pull requests: 53 runs, 26 cancelled (a newer push, or the conflict guard), 16 green, 10 failed. Every
  failure read was a real one: the skip-budget ratchet, `test_amd_gcn_same_bits` on a branch that changed the AMD
  executor, `e2e_dnn_conv_tf32` under ASan on a cuDNN branch, `amd_matrix_probe` and the NVLink topology tests in the
  `ml` job on the branches that changed them (5 of its 6 failures were one branch pushed five times), and
  `test_ras` under ThreadSanitizer (1599 of 1600 counts: a real race, fixed in #816). No infrastructure flake was
  found in the failures sampled; the cost of flakiness here is queue time, not red runs.
- SASS and PTX nightly, `ptx` leg (`VGPU_SASS=0`): 33 failures a night. 32 are tests whose subject is the SASS path
  ("its SASS did not run", a SASS-only cubin, SASS's own out-of-bounds or register rules): failures by design, so
  the leg told nobody anything. The 33rd is `lint_curl_retries`.
- SASS and PTX nightly, `interp` leg (`VGPU_TIER=0`): `lint_curl_retries` (git refuses the container's checkout:
  "dubious ownership", no `safe.directory`) and `test_memcpy_chk`'s case
  `a_sass_store_by_consecutive_lanes_writes_the_lanes_values_without_fortified_copy_calls`: the interpreter without
  the tier makes the fortified copy calls the test forbids. That one is a real finding and is left failing.
- Workloads: the `every architecture is in the matrix` check failed in 9 of 12 runs (no V100 row; fixed by #815 on
  2026-12-12). The eighteen machines passed.
- Lazy modules nightly: no result at all (the 120 minute cancellation above).
- External suites nightly: one failure in four, hip-tests "device 2" on rx7900xtx.

### Silent skips and tests that cannot fail

- `amd_ollama` passed in **4.1 seconds** for a GPU (CPU reference reply, then the same prompt on the simulated GPU),
  against about 50 seconds a GPU for the NVIDIA test. The job ran ctest with `--output-on-failure`, so a pass showed
  none of the script's per-GPU `ok` lines. It now runs `--verbose`; the first run should be read to confirm each GPU
  loads the model on the ROCm backend.
- The build + unit tests job skips 107 tests on a hosted runner (no ROCm, no rocprofiler, no NVSHMEM, CUDA 13.2-only
  tests): expected, budgeted (`ci/skip-budget.txt`), and the `ml` job and `skipped-tests-weekly.yml` run them.
- The `ptx` leg's 32 by-design failures above were the opposite problem: a check that could not pass.

## The review, job by job

Verdicts: **keep** as is, **fix** (it is broken), **improve** (same coverage, less time), **merge** (two jobs into
one), **trim** (less of it on pull requests, all of it nightly), **remove**.

### ci.yml

| job | verdict | why | time saved | coverage |
|---|---|---|---|---|
| build + unit tests | keep | the one job of every PR and merge that runs the whole plain suite; already sharded tests, ccache (99.5% hits), CUTLASS binary cache | none | none |
| pantheon workloads (3 workloads, one A10) | keep | a quick end-to-end check on a hosted runner | none | none |
| AMD code objects and CDNA decoding | keep | requires clang/llvm-objdump to be present, so it cannot skip | none | none |
| SASS on every architecture + ollama on every GPU | **merge** (done) | same image, same CUDA 13 build, same pool | one build (6.5 min, measured) and one setup per PR (the merged job also needs `changes` and runs only when it says `heavy`); one pool slot fewer (the two waited 64 and 94 min at the median, measured) | none; the ollama steps run even when the SASS tests failed, as when they were two jobs |
| ollama on amd/* (six jobs) | **merge** (done) | the script already loops over `VGPU_OLLAMA_PROFILES`; the six jobs each spent about a minute of setup, 0.8 of apt and 1.5 of build around a 4-second test | about 16 pool-minutes per PR (5 x 3.3, measured parts) and five pool slots | per-GPU lines now in the log (`ctest --verbose`) |
| which jobs this change needs, lint, CI gate | **add** (from the CI audit, docs/ci/ci-test-audit.md) | a docs-only pull request ran every heavy job | the heavy jobs (everything but `lint`) skip when only docs, templates or other workflows changed (`ci/changed_paths.sh`); `CI gate` is the one check to require and treats a skipped job as passing | the heavy jobs run on every other change, and on every push to main, schedule and dispatch |
| ASan + UBSan, three shards | **trim + improve** (done) | the three shards ran 17,800 test-seconds of which about half were the AMD same-bits digests and `e2e_differential_determinism`; the build was not cached | what a pull request runs is now chosen by label (`tests/ci/test-profile.tsv`: `asan_pr_<k>` on a pull request, `asan_full_<k>` nightly and on main), so the digest and determinism tests are left out of the pull-request set by their rows, not by a regex. ccache: about 5 of the 7.8 build minutes per shard (**estimate**, from the release build's 99.5% hits) | pull request: the tests the profile marks `asan_pr`; nightly and main: `asan_full`; the plain build job runs every digest shard on every PR |
| ThreadSanitizer | **improve** (done) | build not cached; it runs the tests labelled `tsan_pr`/`tsan_full` (the multi-threaded ones) | about 4 of 7.1 build minutes (**estimate**) | none |
| PyTorch, ROCm and the rest (`ml`) | keep | the only place ROCm's own programs and PyTorch's ROCm build run on every PR, and it fails on skips | none | none |
| find the toolchain images (ci-image-ref.yml) | **improve** (done): GitHub-hosted | a minute of registry calls that every image job of six workflows waits for; on the pool it queued 8 min at the median and over 4 hours at p90 | 8 min median, hours at p90, off the start of every run of ci.yml, Workloads, SASS and PTX, Differential, External suites smoke, Lazy modules, Card-oracle diff (measured queue, hosted queue is seconds) | none |

### Other workflows

| workflow / job | verdict | why | time saved | coverage |
|---|---|---|---|---|
| Workloads (18 machines) | **improve** (done): build once per CUDA version | 18 builds of 2 distinct trees, 14 of each job's 19.5 min, no compile cache | per run: from about 351 runner-minutes to about 117 (**estimate**: two builds of about 9 min with ccache and no tests, eighteen runs of about 5.5 min); wall about 20 to about 15 min | none; also the install step now runs from the checkout (`scripts/` was not found when no image was available) |
| CUDA toolkits, three legs | **improve + trim** (done) | `ctest` ran one test at a time and nothing was cached; the AMD tests are not compiled against the CUDA toolkit the leg is about | ctest at `-j` as in the build job; on PRs the AMD tests (about 2,500 test-s a leg) left out; ccache. From 421 to about 170 runner-minutes per PR (**estimate**) | nightly unchanged (AMD tests included, which is also where Ubuntu 22.04 meets them) |
| Action, nine jobs | **trim** (done): PR path filter | every PR ran all nine (144 runner-minutes), each building the simulator from that PR's source and caching the build, about 600 MB a job: those entries were 10.8 of the 11.1 GB in the Actions cache on 2026-12-13 and push main's compile caches out (the cache limit is 10 GB) | 144 runner-minutes on a PR that does not touch the action, its scripts, the CLI or its test programs; the compile caches stay in the cache | nightly unchanged; ci.yml builds and tests the simulator on every PR |
| ROCm libraries | **trim** (done): PR path filter `amd/**` | `ml` runs the same tests (`amd_pytorch*`, `amd_rocblas`, `amd_hipsparselt*`, `amd_libraries`) on every PR against an installed ROCm; this adds the wheel's copies of the libraries | 40 runner-minutes on a PR that does not touch `amd/` (45 PR runs in the window) | nightly unchanged; AMD PRs unchanged |
| SASS and PTX, `ptx` leg | **fix** (done) | 32 by-design failures a night | none | the leg can pass now: `ctest -LE sass_path` (a new ctest label in CMakeLists.txt) leaves out the tests whose subject is the SASS path |
| SASS and PTX, all three nightly legs | **fix + improve** (done) | `lint_curl_retries` failed in the containers (no `safe.directory`); each leg built from nothing | about 8 of 17 build minutes a leg (**estimate**, ccache) | `lint_curl_retries` and any other test that asks git now run there |
| SASS and PTX, `digest` | keep | short, on PRs that touch either engine | none | none |
| Lazy modules nightly | **fix** (done) | cancelled at 120 min every night: `ctest -R '^e2e_'` one test at a time, no compile cache, CUTLASS compiled from scratch | it produces a result again; about 60 to 90 min (**estimate**: `-j` as the build job, ccache, the CUTLASS binaries from the build job's cache) | the whole lazy-parse suite, which had not reported in the window |
| Fuzzing, External suites smoke, Differential, Card-oracle diff, Clean install, Version matrix, Packaging, rocBLAS, vLLM, PyTorch sweep, bench | keep | short, path-filtered on PRs or nightly only, and green | none | none |
| External suites nightly | keep | one failure in four (hip-tests device 2, rx7900xtx) is a finding to read, not a reason to drop it | none | none |
| Skipped tests weekly | keep | runs what every other job must skip (rocprofiler, RVS, CUDA 13.2, CUTLASS SASS) | none | none |

Nothing was removed: every test that ran before still runs, on every pull request or at least nightly.

## Expected effect (estimates until the first runs)

| | before (measured) | after (estimate) |
|---|---|---|
| pool minutes per PR | about 432 | about 200 to 230 (SASS+ollama 22, AMD ollama 5, ASan 95 to 130, TSan 87) |
| pool jobs per PR | 13 (incl. the image finder) | 6 |
| hosted minutes per typical PR (no action or `amd/` change) | about 800 | about 300 (CUDA toolkits about 170, ci.yml about 117) |
| ci.yml wall time on a PR, median | 421 min | lower, by the pool queue that half the pool minutes no longer cause; not estimated |
| Workloads per merge | about 351 runner-min, about 20 min wall | about 117 runner-min, about 15 min wall |
| nightly reds that are not findings | ptx leg (32), lint_curl_retries (2 legs), lazy timeout | none known |

## What needs a CI run to prove

1. **ASan stays at `-O0`**: the first version of this change built ASan at `-O1`; all three shards were killed by the
   out-of-memory killer in `cc1plus` (`src/ptx/parser.cpp.o`, `src/ptx/builder.cpp.o`) two to five minutes into the
   build, in run 49117337130, at 10 GiB of cgroup headroom and three compiles at once (`ci/jobs.sh -p asan`: 3 GiB a
   job, unchanged by this change). The `-O0` build of the same sources in the same container passed on main (runs
   49133947683, 49156489523). The flag is out; `-O1` would need fewer parallel compiles (`-p asan` at 4 or more GiB a
   job) and a measurement that it shortens the test step before it comes back. ThreadSanitizer keeps its `-O1`
   (main's own flag, it builds).
2. **The sanitizer scope**: by label (`asan_pr_<k>`, `asan_full_<k>`, the TSan sets), from #819; this change added no
   second mechanism. `tests/lint/check_ci_profile.py` and `check_sanitizer_shards.py` keep the rows and the matrix in step.
3. **The merged CUDA 13 job**: SASS tests then ollama in one container, under one memory reservation; its median
   should be about 22 minutes.
4. **The single AMD ollama job**: six GPUs one after the other, verbose. Confirm in its log that each GPU prints its
   `ok` lines (the 4-second pass above).
5. **Workloads' shared build**: the tar of `build/` (without `CMakeFiles` and object files) unpacked at the same path in
   a job of the same image. Check the artifact's size and that every machine passes as before; if a workload needs a
   file that was left out, the row fails at once and the fix is the exclude list.
6. **ccache keys**: `asan` and `tsan` (written by the nightly run on main, shard 1 for ASan), `cuda12.4-release`,
   `cuda12.8-release`, `cuda12.9-release` (written nightly), and the read-only users of `cuda12-release` /
   `cuda13-release`. The "ccache statistics" step of each job gives the hit rate from the second nightly run on.
7. **The `ptx` leg**: green, or failing only on a real PTX defect. A new test that requires the SASS path goes in
   the `sass_path` list in CMakeLists.txt.
8. **CUDA toolkits at `-j`**: the 12.4 leg runs on Ubuntu 22.04; check `ci/slowest_tests.sh`'s summary for a test
   near the 30-minute limit.
9. **Lazy modules**: finishes inside 180 minutes.

## Not done, and why

- **Fold the AMD ollama job into the CUDA 13 container job** (one pool job fewer per PR, and the HIP runtime is
  already built there). It needs Ollama's ROCm backend installed beside the CUDA one in the container and has not
  been tried; worth doing once the single AMD job has a few green runs.
- **Shard the build + unit tests job in two** (by family: the SASS tier/JIT and CUTLASS tests in one, the rest in
  the other). About 35 minutes off its wall time for about 10 more runner-minutes, but it is not what a pull request
  waits for (the pool is), so it is left until the pool jobs are faster.
- **ASan in two shards instead of three**, and **ASan at `-O1`**: not tried again after the out-of-memory kills above; measure with fewer parallel compiles first.
- **The Action's per-PR build cache**: with the path filter it is written only by PRs that change the action. If the
  cache is still crowded, the action could skip the save on `pull_request` events (`action.yml` is used by other
  projects, so that is a change to its behaviour and wants its own review).
- **Required checks**: `main` has none. A small required set (build + unit tests, AMD code objects, the CUDA 13 job)
  would let the slow jobs report without holding a merge, but that is a repository setting, not a file here.
- **Lazy modules and the PTX/interp legs on one build**: ccache makes the second and third builds of the same tree
  mostly links; one build shared by artifact (as Workloads now does) would save the links too, at the cost of a
  build job in front.
- **`test_memcpy_chk` under `VGPU_TIER=0`**: a real finding (the interpreter's store path makes fortified copy calls),
  left failing for whoever owns that path.

## First measured run of the merged workflow (2026-12-14, head 08842a25, run 49245512701)

Measured, on a pool with no backlog (so these are job times, not queue times): ASan shards 36, 45 and 26 minutes (before: 103, 153 and 73
on the audit's baseline), ThreadSanitizer 14.5 minutes, the merged CUDA 13 job 18.3 minutes, the AMD ollama job 4.3 minutes, build + unit tests
71 minutes, `CI gate` passing. The only failure was an apt 403 from packages.microsoft.com in the Action workflow's "build-tests false" job,
which passed on a re-run. The ASan numbers are not comparable with the earlier baseline alone: the pool was idle, and the run did not
share the host with other heavy jobs.
