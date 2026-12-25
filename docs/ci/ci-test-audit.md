# CI test audit (2026-12-13)

Goal: cut the CI time of a pull request while keeping, or widening, what is tested. This page is the audit that the change to `ci.yml` rests on. The
per-test table is `tests/ci/test-profile.tsv` (1,110 rows, one per ctest test, tab separated); this page explains its columns, where each comes from
and how sure it is, and shows the before and after of every job.

## Where the numbers come from

Measured:

- **Wall seconds per test and job** (`normal_s`, `asan_s`, `tsan_s`, `ml_s`, `amdco_s`): the `Test #N: name ... Passed S sec` lines of the logs of three
  green runs of `ci.yml`: 48954407289 (pull request, 2026-12-12 morning), 49024066377 (pull request) and 49024129630 (the nightly schedule, both 2026-12-12
  evening). The column is the median over the runs that ran the test. ASan and TSan times are at `ctest -j1` (the capped burst containers give `-j1`), so
  they add up: the three ASan shards of run 49024066377 sum to 93, 141 and 64 minutes of test time, the jobs took 102.7, 153.3 and 73.4. The unit job's
  times are at `-j4`, overlap, and depend on the host and the load of the other tests.
- **Which jobs ran a test, and which skipped it** (`jobs`, `skipped_in`): the same lines (`Passed` against `***Skipped`). 168 tests skipped in at least one of
  the jobs, 70 ran in none of the five (they need a GPU, a card file or network).
- **Job minutes and the shard split** (section "Before and after").

Derived by reading the repository (`tests/ci/ci_profile.py seed` does it again), and so only as good as the reading:

- `threads`: whether the test's own source, or the script it runs and the `.cu`, `.cpp` and `.py` files that script names (two levels), contains a thread,
  process or OpenMP primitive: `std::thread`, `std::jthread`, `std::async`, `pthread_create`, `fork()`, `#pragma omp`, `threading.Thread`,
  `multiprocessing`, `concurrent.futures`, `mpirun`, `torchrun`, or a shell `&` followed by a `wait`. The evidence (file and primitive) is in the `evidence`
  column. **This is a grep, not an analysis**: 113 tests are `yes`, 979 `no`, 18 `unknown` (no source could be found for the test's command: the ROCm
  profiler and the ROCm PyTorch graph tests, two SIMD unit tests), and `unknown` counts as `yes` where the profile decides (TSan on a pull request). It misses
  a thread that a library the test calls starts: the simulator's own worker pools (`src/exec/worker_pool.cpp`, `amd/src/gcn_pool.hpp`,
  `nvidia/src/host_parallel.hpp`, the JIT worker, the HSA queue threads) run under any test that launches a kernel. The full TSan run still covers those;
  the pull request run does not, by choice (see "What this does not cover").
- `kind`: from the test's name. `lint` (68 tests: `lint_*`, `*_selftest`, `*_shards_partition`; 7 of them, `lint_build`, read a built library and so cannot run
  in the lint-only job), `digest` (63: `same_bits`, binade and transcendental tables, matrix fast paths, the video decoders and encoder goldens, packed and MFMA math),
  `e2e` (489: a script runs programs against the shims), `unit` (447: one test binary), `tool` (43: command line tools).
  `lint` and `digest` are what this page calls **pure computation**: they compare a result with a stored digest or table, or read files, and cannot
  find a memory error or a race that the rest of the suite would not.
- `pure`, `asan_pr`, `tsan_pr`, `asan_full`, `tsan_full`: the decisions, seeded by the rules in "What each job runs" and hand-editable (a run of `seed` keeps what
  a person set).

Not measured, and said so: `peak_mib` (per-test memory) is empty. The logs have only the whole job's `memory.peak`, and every sanitizer job reports
10240 MiB, which is the container's own cap (`--memory=10g`), not a measurement: it counted the build's file cache too. The new measurement step
(`ci/peak_rss_sampler.py`) fills the column; see "Parallelism".

Per-kind totals (seconds of test time at `-j1` under each sanitizer; the unit column is `-j4` wall, overlapped):

| kind | tests | ASan min | TSan min | unit min | start threads (grep) |
|---|---:|---:|---:|---:|---:|
| e2e | 489 | 93.0 | 52.3 | 62.6 | 49 |
| unit | 447 | 52.3 | 24.7 | 22.2 | 56 |
| digest | 63 | 149.0 | 5.2 | 36.3 | 0 |
| tool | 43 | 1.1 | 0.4 | 0.5 | 8 |
| lint + lint_build | 68 | 0.8 | 0.6 | 0.8 | 0 |
| all | 1,110 | 296 | 83 | 122 | 113 |

The 20 tests that take the most ASan time (the other 1,090 are 60% of the total together): `e2e_differential_determinism` 956 s, `e2e_sass_tier_shard_2of8` 630,
`test_amd_gcn_tier_same_bits_shard_*` (8 shards, 330 to 570 s each), `test_amd_gcn_same_bits` 511, `e2e_sass_archs` 421, `e2e_xarch_ptx_shard_2of5` 414,
`e2e_ipc` 339, `test_amd_gcn_gather_same_bits_shard_*` (8, 190 to 325), `test_amd_gcn_memory_same_bits_shard_*` (8, about 260), `test_ptx_mem_runs` 260,
`test_amd_gcn_blocks_same_bits` 215, `test_amd_matrix_fast_shard_*` (8, 210), `test_amd_gcn_atomics_gfx1250` 205. Splitting these is not part of this change.

## What each job runs (item 2)

| job | before | now, pull request | now, push to main / nightly / manual |
|---|---|---|---|
| ASan + UBSan (3 jobs) | every test, 1,092 over three interleaved thirds | `asan_pr`: 965 tests | `asan_full`: all 1,110 rows (what a build registers; `pantheon_workloads` is left out as before) |
| ThreadSanitizer | 1,046 tests (all but the golden digests and `pantheon_workloads`) | `tsan_pr`: 125 tests whose programs start threads or processes | `tsan_full`: 1,067, the same set as before |
| build + unit tests, ml, amd-code-objects | unchanged | unchanged | unchanged |

Before, the two sanitizer jobs did not run on a push to main at all (`if: github.event_name != 'push'`); they ran on pull requests, the nightly schedule and manual
runs. Now a pull request runs the subset and main runs the full suite (the nightly one stays), so what a pull request no longer runs under a sanitizer, the
merge does. A repository variable, `SAN_FULL_ON_PUSH=false`, takes main's full sanitizer run away again (the nightly one stays) if merges outpace it: that
run is about 7 job-hours and is new.

Left out of a pull request's ASan run (145 tests, 160 minutes of ASan test time), by category:

| category | tests | what | still runs under ASan in |
|---|---:|---|---|
| digest | 63 | `same_bits`, binade/transcendental tables, matrix fast paths, decoders, packed and MFMA math (same bits against a stored or second computation) | `asan_full`: main, nightly |
| lint | 68 | `lint_*`, selftests, shard-partition checks (read files) | `asan_full`; and `lint` runs in the lint job and `build + unit tests` on every change |
| per-architecture duplicates | 14 | `test_amd_gcn_{memruns,atomics,narrowruns,threads}_gfx{1030,1100,1201,1250}` (11 to 205 s each), the same executor code with another architecture's tables; the architecture-less test of each stays | `asan_full` |

Left out of a pull request's TSan run (942 tests, 71 minutes): the 840 tests whose sources and scripts start no thread, the 88 pure ones and the 14 duplicates. All
of them are in `tsan_full` except the 63 golden digests and `pantheon_workloads`, which the TSan job never ran (its old `single_thread` list, now the `tsan_full` column).

Nothing is dropped silently: every test left out of a pull request job is in `asan_full` or `tsan_full`, which run on main and nightly, and every test also runs, without a
sanitizer, in `build + unit tests` (or `ml`, which runs the tests that need ROCm or PyTorch). `tests/lint/check_ci_profile.py` makes a pure test that sits in a
pull-request set, a pull-request TSan test that starts no thread, a shard that is not what the balance of the durations gives, and a `-L` label of `ci.yml`
that no test carries into failures. `lint_ci_profile` fails when a ctest test has no row (and, in a plain build, when a row has no test), and the sanitizer jobs' first
step does the first check before they spend hours.

How the sets are applied: the first columns of the profile become ctest labels at the end of `CMakeLists.txt` (`asan_pr`, `asan_pr_<k>`, `asan_full`,
`asan_full_<k>`, `tsan_pr`, `tsan_full`, `pure`, `threads`, `lint`), and the jobs say `ctest -L '^asan_pr_2$'`. No `add_test` line changed.

## Before and after (items 1, 2, 4)

Job minutes are the jobs' own durations in run 49024066377 (a pull request that changed source, green); "after" for the ASan and TSan jobs is the measured test time
at `-j1` from the profile plus the measured overhead of those jobs (checkout, container start, build: 9 to 13 minutes, 10 on average), i.e. **without any gain from
running three tests at a time**, which is a guess until the sampler has run.

| job | before | after, pull request | after, main / nightly |
|---|---|---|---|
| ASan 1/3, 2/3, 3/3, tests | 364 each; 93, 141, 64 min of tests | 321, 322, 322; 48, 48, 48 min | 370, 369, 370; 102, 102, 102 min |
| ASan 1/3, 2/3, 3/3, job | 102.7, 153.3, 73.4 min (329 job-min) | about 58 each (174 job-min) | about 112 each (336 job-min) |
| ThreadSanitizer, tests | 1,046; 84 min of tests | 125; 12 min | 1,067; 83 min |
| ThreadSanitizer, job | 93.5 min | about 22 min | about 93 min |
| all jobs of a source change, job-min | 602 (65 unit, 19 workloads, 10 SASS, 20 ollama, 24 ollama-amd, 17 AMD code objects, 40 ml, 329 ASan, 94 TSan, 1 image) | about 381 | not comparable: main used to run none of the sanitizer jobs |
| the longest job (the critical path) | 153 (ASan 2/3) | the unit job, 65 to 98 (it varies with the host) | about 112 (ASan) |
| a docs-only change | 602 | about 8: `changes` 1, `lint` about 5 (a guess: container start, configure, 68 lint tests), image 1, gate 1 | n/a |

The table above predates the merge with the CI consolidation (`docs/ci/ci-review.md`): there, the SASS and ollama rows are one CUDA 13 job
(`SASS on every architecture, ollama on every NVIDIA GPU (CUDA 13)`, one build instead of two) and the six AMD ollama jobs are one
(`ollama on every AMD GPU`). Both need `changes` and run only when it says `heavy`, so a docs-only change still skips them, and `CI gate`
lists them. The sanitizer scope is the labels of this audit; the consolidation's `ASAN_EXCLUDE` regex was dropped, and its `-O1` ASan build
too (it was killed by the out-of-memory killer, `docs/ci/ci-review.md`, "What needs a CI run to prove", 1).

The shard split before was `ctest -I N,,3` (every third test by number): 93, 141 and 64 minutes of test time, 153, 103 and 73 of job time (runs 49024066377 and 49024129630; in the older run 48954407289 the same split gave 87, 120 and 75 minutes of tests: the second third is always the longest, because the eight shards of
the AMD tier test sit together in the numbering and one third gets most of them).
Now each test is placed, heaviest first, on the shard with the least time so far (`tests/ci/ci_profile.py rebalance`, the `asan_pr_shard` and `asan_full_shard` columns): predicted
48, 48, 48 minutes for a pull request and 102, 102, 102 for the full run. The prediction is a sum of measured seconds, so it is right to the extent that a test takes as long on the
host it lands on as the median of the three runs did; a slower host moves one shard by that factor (the hosts differ; the three runs do not isolate it), and a test that is new
counts one second until a refresh.

Item 4's file is the profile itself: `ci/refresh_test_profile.sh RUN_ID...` (the nightly's run id) reads the ctest lines of a run's job logs, writes the new medians and
rebalances the shards. It is a script a person runs, not a nightly job: a job that commits needs a token with write access, which this change does not add.
`lint_ci_shards` fails if a refresh left the shard columns stale.

## Item 1: the path filter

`ci.yml` has a `changes` job (`ci/changed_paths.sh`, no third-party action: the repository's workflows use only `actions/*`, `docker/*` and two others, and
only the cache and attestation actions are pinned by SHA) that lists the pull request's files through the API and decides `heavy`. A change is **light only when every file it touches**
is `docs/**` (except `docs/config.md` and `docs/cli.md`, which `tests/e2e/run_config_cli.sh` reads), a top-level `*.md` or `LICENSE`, an issue or pull request
template, or a workflow other than `ci.yml` and `ci-image-ref.yml`. Everything else, an empty list, a file the script has not heard of and an unreadable answer from the API is
heavy; so are pushes to main, the schedule and manual runs (the job does not look at files for them). The heavy jobs have `needs: changes` and
`if: needs.changes.outputs.heavy == 'true'` besides their old conditions. The `lint` job (a configure and `ctest -L lint`: 61 tests that read the source tree) runs for every
change. The `gate` job (`CI gate`) needs all of them, runs `if: always()`, and fails if any needed job failed or was cancelled; skipped jobs pass. **Require `CI gate` and nothing
else** if branch protection is ever turned on: the repository has no required checks today (the protection API answers `enforcement_level: off`, `contexts: []`), and a
matrix job that is skipped at job level reports under its unexpanded name (`ASan + UBSan (${{ matrix.shard }}/3)`), so requiring the matrix names would wait forever on a
docs-only pull request. `tests/lint/check_changed_paths.sh` (`lint_changed_paths`) pins the rule with 40 cases.

## Item 3: parallelism and memory

What the logs say: nothing per test. The only memory number in them is the job's `memory.peak`, and for every sanitizer job it equals the container's 10 GiB cap.
So the per-test memory was **not guessed into the table**. The change:

- Every test of a build configured with `-DVGPU_CI_TEST_ENV=ON` (the unit, ASan and TSan jobs now are) has `VGPU_CI_TEST_NAME=<test>` in its environment, and the ctest
  step runs under `ci/with_peak_sampler.sh`, which runs `ci/peak_rss_sampler.py` beside it: once a second it adds up the proportional memory of every process that carries the
  variable, per test, and keeps the maximum. It works at any `-j`, because tests that overlap are told apart by the variable. The table of the largest ten is in the
  job summary and the full file is the artifact `peaks-<job>-<run>` (30 days). `tests/lint/check_peak_sampler.sh` (`lint_peak_sampler`) checks it on a process that holds 200 MiB.
- `ci/jobs.sh -g 3 -m 3` for ASan and TSan (was `-g 6 -m 4`, which is `-j1` on a 10 GiB container). **3 GiB a test is a guess**, chosen as the example in the task; on
  the capped containers it gives `-j3`, and if a test needs more than a third of 10 GiB the job dies with exit 137, which is the signal to read the sampler's file and set `mem_mib`.
  The unit job keeps `-g 6 -m 4`.
- The profile has the two columns the measurement feeds. `lock` names a `RESOURCE_LOCK` (two tests that each need most of the machine never overlap), and `mem_mib`, with
  `-DVGPU_CTEST_MEMORY=ON` and `ctest --resource-spec-file <(tests/ci/ci_profile.py ctest-resources GIB)`, makes a test ask ctest for that many gibibyte slots, so ctest packs small
  tests around big ones. Both are empty today, apart from the `nvcc_memory` lock that `CMakeLists.txt` already gives the CUTLASS and nvcc tests. `tests/ci/ci_profile.py peaks FILE...`
  writes the sampler's maxima into `peak_mib`.

**What the next measurement unlocks.** After one full run (the nightly), `peak_mib` says which tests are big. Then: set `lock` (or `mem_mib`) on the few that take a large share, raise
`-g`/`-m` to what the rest need (the lower bound is the largest unlocked test's peak, not 3 GiB), and let the many small tests run at the CPU count. Until then `-j3` is the conservative step.

## What this does not cover, and what is left for later

- Not in this change: the Workloads matrix trim, merging the six AMD Ollama jobs, splitting the 20 slowest tests, repeat-until-fail nightly, a coverage report.
- A pull request's TSan run is only as good as the grep: a test that never starts a thread of its own but drives the simulator's worker pools is `threads: no` and runs under TSan only
  on main and nightly. The race it could find is reported a merge late. The 18 `unknown` rows run in the pull request set to be safe.
- `pure` is by name pattern. A digest test that also exercises threads would need a `threads: yes` and `tsan_pr: yes` edit; `lint_ci_shards` allows it.
- The sanitizer jobs on every push to main are new load (see above).
- The lint-only job's contents (61 tests) and its time are guesses until it has run; a lint test that turns out to need a build moves to `lint_build` in `tests/ci/ci_profile.py`.
