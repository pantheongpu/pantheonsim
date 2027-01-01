# Tests and CI

Status: the wrapper tests run in the `build` workflow (self-hosted runners). They
do not run on the development WSL machine. See "Coverage" below for what each workflow runs, when, and what nothing here covers.
`bench-modes` ran as its own workflow on `main` on 2026-11-19 (run 44469351589, green, 41 minutes, nothing to fix); see "Speed and error as numbers".

## What is tested here, and what is not

This repository tests only its own code: the wrapper, the mode switch, the license check, and later
the turbo layer. The open engine has its own large suite
(unit, end-to-end, differential tests against physical cards, sanitizer legs);
it is not repeated here. Instead, CI proves that **simple mode is bit accurate, as the open
engine is**.

## Unit tests (`tests/`, framework-free shell, run by `ctest`)

| Test | Checks |
| --- | --- |
| `mode_default` | No `--mode` means simple; the child sees `VGPU_ENTERPRISE_MODE=simple`. |
| `mode_simple_matches_vgpu` | `--mode simple list-gpus` prints the same output as the real `vgpu list-gpus`. |
| `mode_bogus_rejected` | `--mode bogus` exits 2 and names the bad value. |
| `mode_missing_value` | `--mode` as the last argument exits 2 ("needs a value"). |
| `mode_equals_form` | `--mode=simple` works like `--mode simple`. |
| `mode_empty_value` | `--mode=` exits 2. |
| `mode_old_names_rejected` | `accuracy` and `speed` exit 2: there are no aliases. |
| `simple_env_and_no_license` | Simple sets `VGPU_MEMO=1`, `VGPU_MEMO_DIR` (created), the three JIT switches, not `VGPU_TC_EXACT` or `VGPU_HOST_GPU`; needs no license; prints nothing on stderr. |
| `simple_ignores_card` | Simple never sets `VGPU_HOST_GPU`, even with a card present. |
| `turbo_env_with_card` | Turbo with a card (`VGPU_ENTERPRISE_NVIDIA_DEV=/dev/null`): `VGPU_TC_EXACT=0`, `VGPU_HOST_GPU=turbo`, no cache, JIT on, and the notice names the host GPU. |
| `turbo_env_without_card` | Turbo with no card: `VGPU_TC_EXACT=0`, no host GPU, cache on, and the notice says no card was found. |
| `turbo_quiet` | `VGPU_QUIET=1` suppresses the notice. |
| `turbo_needs_license` | Turbo with no license exits 3 and never starts `vgpu`. |
| `turbo_equals_form` | `--mode=turbo` works like `--mode turbo`. |
| `turbo_keeps_user_settings`, `simple_keeps_user_settings` | `VGPU_MEMO`, `VGPU_JIT`, `VGPU_JIT_FUSE`, `VGPU_TC_EXACT` and `VGPU_HOST_GPU` set by the caller are not overwritten. |
| `simple_without_cache_location` | With no `HOME` and no `XDG_CACHE_HOME`, simple still runs (cache in memory, no `VGPU_MEMO_DIR`). |
| `args_passthrough_real_turbo` | `info --json` through turbo matches the real `vgpu` on stdout. |
| `mode_env` | The child sees `VGPU_ENTERPRISE_MODE=simple`. |
| `flags_after_first_argument_passed_on` | After the first `vgpu` argument, `--mode` and `--license` (both spellings, and a bare `--mode`) reach `vgpu` untouched and do not choose the mode. |
| `flags_in_either_order`, `flags_repeated_last_wins` | Before it, the two flags work in either order and spelling; a repeated flag: the last one wins. |
| `simple_clears_result_switches` | In simple the switches that change results (`docs/modes.md`) do not reach `vgpu`, one stderr line names them (`VGPU_QUIET` hides it), and `VGPU_JIT`, `VGPU_THREADS` and the cache are left as set. |
| `turbo_passes_result_switches_on` | Turbo clears nothing: the caller's values reach `vgpu`. |
| `mode_variable_from_caller_ignored` | `VGPU_ENTERPRISE_MODE=turbo` in the caller's environment changes nothing in simple mode: the child sees `simple`, no license is read. |
| `cache_relative_path_ignored` | A relative `XDG_CACHE_HOME` is ignored; nothing is made under the current directory. |
| `runs_through_a_link` | Started through a link (the tarball's `bin/` link) the wrapper runs the `vgpu` beside the real file, not one beside the link. |
| `args_order_and_spacing` | Arguments reach `vgpu` in order, unchanged, spaces preserved (stub `vgpu`). |
| `args_passthrough_real` | `info --gpu nvidia/h100 --json` matches the real `vgpu`. |
| `missing_vgpu` | With `vgpu` absent beside the wrapper the exit is nonzero and the message names it. |
| `license_*` (`tests/license_tests.sh`) | The license through the wrapper: flag, variable and default path; simple mode needing none; exit 3 for expired, tampered, wrong key, another machine, mode not allowed, malformed, missing, clock set back; this machine in a list accepted; the licensee line on stderr; `--license-info` and `--machine-id`; a missing or read-only state directory not breaking turbo; hostile files (an endless or oversized license, a state file that is a link or a FIFO, a planted temporary link, a relative state path, odd machine-id files); no network (no socket imports, turbo inside an empty network namespace). |
| `license_unit` (`tests/license_test.cpp`) | The check itself, case by case (signature, machine list, clock guard, versions), what the signature covers (every truncation and one-bit change of a good file), a malformed-input corpus, plus the RFC 8032 vector for the vendored Ed25519. |
| `vendored_monocypher` | The vendored files match the pinned SHA-256 list. |
| `user_guide` (`tests/user_guide_test.sh`) | The customer guide (`turbo/docs/user-guide.md`) against the code, text only: every wrapper and installer message it quotes exists, every error the wrapper prints has an entry, its flags, `VGPU_` variables, paths and exit codes are the code's, no test-only switch is named, and its distribution table is the `portability` matrix. Its first-run program is compiled and run by `portability`. |

Planned:

| Test | Checks |
| --- | --- |
| `turbo_difference_is_tensor_only` | Without a card, any output difference in turbo comes from tensor-core instructions, as `docs/modes.md` says. |
| `result_names_mode` | Reports and logs state the mode that produced them. |

## CI jobs

| Workflow | Trigger | What it does |
| --- | --- | --- |
| `build` | pull request (`src/`, `tests/`, `tools/`, `third_party/`, `turbo/docs/user-guide.md`, `portability.yml`), manual | Builds the wrapper and runs its unit tests, the license tests and the layer check (`ctest`). Then `tests/sanitize.sh` builds the wrapper, the license check and the signing tool with ASan and UBSan and runs the same wrapper and license tests on them. |
| `turbo` | pull request when `turbo/`, `engine/`, `cmake/`, the scripts its jobs run or the workflow change; manual | Two jobs in parallel (`turbo/docs/ci-review.md`). `unit`, on the runner: the layer rebuilds public turbo exactly (`turbo/tools/check.sh`); builds; the host-GPU unit tests; the CPU-turbo tests; `turbo_error --force-level all` held to the documented bounds; a simple-mode regression of the engine tests that run the patched code; the write-watch tests must have had a watch; the platform probe. `standin`, in the toolchain image: one build with every shim the suites load, the write-watch probe, then every no-card stand-in suite (`scripts/ci/standin-suites.sh`), 3 at a time, a SKIP counted as a failure. No card. |
| `workloads` | pull request (the layer, the engine, the build, its own scripts; not docs), manual, weekly | One job per toolchain, everything on one build: determinism, the checked-in HIP programs of ROCm 6.4, 7.0, 7.1 and 7.2 in both modes, then the Pantheon workloads in simple and turbo mode on simulated H100s, verdicts compared per workload: 8 GPUs (CUDA 13.0) on pull requests; the weekly and manual runs do 1, 2 and 8 GPUs on 13.0 and 2 GPUs on 12.0. |
| `portability` | pull request (it, its scripts, `cmake/`, the user guide), manual, weekly | One job: builds the product once on Rocky Linux 8 (glibc 2.28), checks the symbol versions, and runs that same tarball in nine distribution images (`DISTROS`), one after another. |
| `release` | a `v*` tag, manual (dry run by default), pull request on `scripts/release/` (always a dry run, publish skipped) | The `portability` build, packed as the customer tarball, installed and run in simple and turbo mode on two distributions, then signed and published as a release of this private repository (`turbo/docs/release.md`). |
| `xvendor-text` | pull request on `xvendor/` or the engine's MUFU table, manual | Text-only checks of the cross-vendor translators. |
| `bench-modes` | manual, weekly; never on pull requests | `scripts/bench-modes.sh`: 19 kernels in a loop, 15 whole CUDA programs (3 of this repository, 12 of HeCBench fetched at a pinned commit) and 6 whole ROCm programs (`set=hip`, checked-in binaries on a simulated MI300X), fixed work, timed in simple and in turbo (no card), one table per set (simple s, turbo s, speed-up, noise of the run) in the job summary and as an artifact. |

`parity` and `turbo-vs-simple` (manual workflows that never ran, because the runners have no nvcc) were removed: see Coverage, "Decisions".

### Artifact storage

The organisation's GitHub artifact storage is small and shared by every repository. On 2026-11-20 it was full: the last step of a `workloads` job
("Keep the logs") failed with "Artifact storage quota has been hit" after every real step had passed, and the usage figure is only recalculated every
6 to 12 hours. The build intermediates (`engine-cuda*`, `portable`, 30 to 60 MB each, one per job and per run) are used only by the jobs of the same run,
so they keep for 1 day; the workload logs keep for 7 days. If a job fails at an upload step with that message, the test results above it are valid:
read the earlier steps, delete old artifacts (`gh api -X DELETE repos/<repo>/actions/artifacts/<id>`) and rerun the failed job after the next recalculation.

### Toolchains on the shared runners

The shared runners (server1, server2, the burst instances) have no CUDA toolkit on the host. Jobs that need `nvcc` run in a docker image:
`scripts/toolchain-image.sh cuda13.0|cuda12.0` pulls the public repository's CI image (`ghcr.io/pantheongpu/pantheonsim-ci:<flavor>-<hash of
engine/.github/ci-image/Dockerfile>`) and, when this repository's token may not pull it, builds the same Dockerfile locally. The containers
run as the runner's own uid (no root-owned files are left behind), with a CPU and memory cap. Jobs remove their build trees; the image stays in the
runner's docker cache (a shared cache, not a per-job leftover).

CI is manual for now to avoid Actions spend on a repository that is mostly a
scaffold. Make `build` automatic once there is code worth gating.

Rules inherited from the open project: every change ships with a CI-wired test;
prefer tests that run on hosted runners; clean up disk on any runner you used.

## Coverage

What each workflow runs, when, what that covers, and what nothing here covers. Evidence is the workflow files in `.github/workflows/`; the
results of the runs are in the pull request that added them (#8) and in "Results of the first full round" below.

### What runs when

| Workflow | Pull request | Push to `main` | Manual | Nightly / weekly |
| --- | --- | --- | --- | --- |
| `build` (wrapper, license, layer check) | yes, on `src/`, `tests/`, `tools/`, `third_party/`, the user guide | no | yes | no |
| `turbo` (layer, host-GPU units, CPU-turbo tests, simple regression, stand-in suites) | yes, on `turbo/`, `engine/`, `cmake/`, its scripts | no (the pull request already ran it) | yes | no |
| `workloads` (Pantheon workloads simple vs turbo, HIP per ROCm, determinism) | yes, on `turbo/`, `engine/`, `cmake/`, its own scripts (8 GPUs, CUDA 13.0 only) | no | yes | weekly (full matrix) |
| `portability` (one binary, nine distributions) | yes, on its own files, `cmake/`, the user guide | no | yes | weekly |
| `xvendor-text` | yes, on `xvendor/` | no | yes | no |
| `bench-modes` (speed of simple against turbo) | no | no | yes | weekly |

`build` runs on pull requests that touch the wrapper, its tests or the user guide (the `turbo` job builds `vgpu-enterprise` too, but does not run the wrapper and license tests).

### What is covered, and by which check

| Risk | Caught by | Bug it catches |
| --- | --- | --- |
| The layer no longer applies to a new `engine/` (a subtree pull) or no longer rebuilds public turbo exactly | `turbo` / `layer` (`turbo/tools/check.sh`) | a pull that moves a hunk silently |
| A CPU-turbo kernel leaves its documented error bound, or a level (AVX2, AVX-512, BF16) selects the wrong table | `turbo` / `test_turbo_*` and `turbo_error --force-level all` | a wrong constant in a MUFU polynomial, a tensor sum that drops a lane, a bf16 path used on a CPU without it |
| Turbo is on in simple mode, or turbo is not on in turbo mode | `test_turbo_core_simple`, `_on`, `_on_avx2` | the one switch (`VGPU_ENTERPRISE_MODE`) read in the wrong place or too early |
| A patch changes a bit with turbo off | `turbo` / simple-mode regression: `test_tier`, `test_mufu_model`, `test_sass_alu_runs`, `test_tc_ampere*`, `test_exec3`, `test_simd` (and their variants) built from the patched copy | the exact path of MUFU, FCHK, packed f16/bf16 or the tensor sum edited by patches 0004 to 0006 |
| Turbo wrong in a real program, not only in a unit test: a crash, a hang, a wrong class of result | `workloads`: every Pantheon workload in simple and turbo, verdicts compared | a native kernel that raises SIGILL or returns NaN where the exact path returns a number, in code the unit tests do not reach |
| A turbo run that is not the same every time, or depends on the number of host threads; a simple run of a kernel that cannot see the order of its blocks that does | `workloads` / `determinism` (`scripts/determinism.sh`: one program, 5 runs at 1, 2, 4 and 8 threads in each mode) and `turbo` / `test_turbo_block_order` (the rule, on the instruction words nvcc writes) | patch 0014's rule lost in a subtree pull (the script fails on an engine without it: 16 different results in 20 runs), an atomic form the rule does not know |
| Multi-GPU paths in turbo (peer copies, collectives) | `workloads` at 2 and 8 GPUs: `all_reduce` and `p2p_thrasher` must run on all devices, not skip | turbo state shared between devices |
| The compiler changes the SASS the patched instructions meet | `workloads` on CUDA 12.0 as well as 13.0 | a division or packed-half idiom only one nvcc emits |
| Turbo breaks the AMD engine | `workloads` / `hip`: the checked-in HIP programs of ROCm 6.4, 7.0, 7.1, 7.2, simple and turbo, must give the same output | the shared SIMD table (see "ROCm") |
| The prebuilt binary needs a newer glibc or libstdc++ than the customer has, a shim does not load, takes static TLS, or exports the variant tables | `portability` | an undefined `pthread_create` on glibc 2.28 (found, fixed in `cmake/pantheonsim.cmake`) |
| The kernel or container does not offer what the simulator needs | `turbo/tools/platform-probe.sh`, run in `turbo` and in every `portability` image | see "Platform probe" |

### Speed and error as numbers

`workloads` shows that turbo breaks nothing: its programs are time-boxed (about 5 s each), so it compares verdicts and says nothing about speed or error. Two checks give the numbers.

* **Error** (`turbo` workflow, every pull request that touches the layer). `scripts/turbo-error-report.py` runs `turbo_error --force-level all` and fails when a kernel leaves
  its bound, when a bound in the code is not the one in `turbo/docs/turbo-cpu-results.md` ("Error bounds"), or when nothing was checked. The job summary lists, per kernel,
  the bound and the worst error measured on that runner. Measured there: the kernels, on generated inputs. Not measured: the error of a whole program.
* **Speed** (`bench-modes` workflow, weekly and manual). `scripts/bench-modes.sh` times the 19 `bench_turbo` programs, whose work is fixed and whose result is checked
  against a tolerance, in simple and in turbo: process CPU seconds, one thread, pinned, the two modes alternating, median of 5 pairs. It fails when a program fails its
  tolerance or is more than 10% slower in turbo. The shared runners are not quiet hosts (other jobs, production services), so each run measures its own noise with a
  simple-against-simple control and prints it beside the table: trust a speed-up only well outside that figure, and do not compare two runs closely. The quiet-host
  numbers are the ones in `turbo/docs/turbo-cpu-results.md`; they were taken without the JIT switches the two modes set, so they are not the same experiment.
  The result cache is off in both modes here (a repeat of fixed work would be a lookup). The second set (`set: programs`) times 15 whole programs the same way
  (`scripts/bench-programs/programs.txt`); it fails when a program fails its own check in either mode and only reports a program that is slower in turbo.
  Results: `turbo/docs/turbo-cpu-results.md`, "Whole programs".

### What is NOT covered, and whether it matters

* **The engine's own ~450 ctests.** They run in the public repository's CI at the commit `engine/` was pulled from, on its own sanitizer, differential and card legs.
  Running them again here would repeat that work and only fail when the public repository's CI also fails. What can differ here is the code the patches
  edit, and the simple-mode regression above builds exactly those tests from the patched copy. Anything else in `engine/` is byte for byte the public source
  (`turbo/tools/check.sh` proves it). Does not matter beyond the patched paths.
* **A real GPU.** There is no card in CI, deliberately: the shared runners have none, and cards are rented by the hour. Host-GPU offload is proven by hand on
  AWS card rigs (`turbo/docs/turbo-card-run.md`: one rig per card family, results recorded in the repository; terminate every rig after the run). The
  procedure is the script in `turbo/card-run/`. It matters: turbo with a card is the product's headline path and no workflow guards it, so run it before every release and after a change to `turbo/files/src/runtime/host_gpu.cpp`.
* **AMX and AVX512-FP16.** Not used, so nothing to test: both were measured on Sapphire Rapids and not built (`turbo/docs/turbo-cpu.md`, "AMX: measured, not built").
  `test_turbo_core` holds that turbo never requests the AMX tile permission (the AWS burst runners have AMX, so the check is real there; on a kernel before 5.16 it
  prints SKIP).
* **Workload self-checks that assume bit-exact results.** A workload that fails in turbo only because it compares floats bit for bit is a documented known difference
  (`turbo/docs/turbo-cpu.md`), not a bug; the comparison table lists it as a turbo-only failure and the pull request names it.
* **Profiles other than `nvidia/h100`.** One profile is enough for the turbo code paths: the CPU kernels do not read the profile. A profile changes the
  data the engine reports (memory, identity), which the public repository tests on every profile. A real bug class that needs another profile would be a turbo
  path keyed on compute capability; none exists (the tensor rule is chosen by the instruction's architecture, which `nvidia/h100` and the public matrix cover).
* **Other CUDA 12.x and 13.x toolkits.** 12.0 and 13.0 are run: they are the two shim majors. 12.4 to 12.9 differ in API guards the public `cuda-toolkits.yml` builds, and
  13.2 gives the same numerics as 13.0 on every card measured (`engine/docs/matrix-numerics.md`); none adds a turbo code path.

### Decisions

* `parity.yml` and `turbo-vs-simple.yml` were never run (no runner has nvcc) and are removed. `parity` compared the wrapper's simple mode with the layered
  engine's plain `vgpu`; the wrapper tests in `build` already check that arguments and output pass through, and the simple-mode regression checks the engine
  code. `turbo-vs-simple` compared outputs of bench programs that print only `PASS`; the `workloads` job does the same on real programs, and `scripts/portability/smoke.cu` checks
  numbers against double precision. `scripts/compare-modes.sh` stays as a manual tool.
* Turbo in CI is `VGPU_ENTERPRISE_MODE=turbo` exported to the engine's `vgpu`. That bypasses the wrapper's license check; the license is tested on its own (`tests/license_tests.sh`) and the
  `portability` job runs the real wrapper with a test license in every image.

### Toolchains

* **CUDA.** `workloads` builds and runs with 13.0 (the default shim, `libcudart.so.13`) and 12.0 (`libcudart.so.12`, Ubuntu's toolkit, a different `nvcc`).
* **ROCm.** The simulator provides its own HIP and HSA runtime, so the ROCm version only changes the programs: each release (6.4, 7.0, 7.1, 7.2) links a different
  `libamdhip64` soname and ships its own device library. The public repository checks in the binaries each release's `hipcc` built
  (`engine/amd/tests/hipcc/rocm/<release>/`); `workloads` / `hip` runs them in simple and turbo mode and requires the same output. Turbo cannot change an AMD path except through
  what the AMD interpreter shares with the CUDA one. From the code: `engine/amd/src/gcn_tier.cpp` reads only `simd::enabled()` and `simd::level()`; it never calls the lane-kernel table the
  turbo hooks replace (`simd::kernels()`), and none of `tc_ampere.hpp` (tensor sums), `mufu_model.hpp` (MUFU, FCHK) or the SASS executor is included by `engine/amd/`. So turbo is expected to be a no-op on AMD,
  and the `hip` job proves it on programs (it would fail on any output difference).
  Building a program with a hipcc of each release is not repeated here: the binaries are already checked in and rebuilding them needs a 5 GB toolchain per release for no extra signal about turbo.

### Platform probe

`turbo/tools/platform-probe.sh` prints one line per behaviour (`ok`, `WARN`, `NO`, `n/a`), changes nothing, needs only bash and (for the syscall probes) python3, and runs
anywhere; `--strict` exits 1 on any `NO`. The lines:

| Line | Why the simulator needs it |
| --- | --- |
| `identity`, `cpu-flags` | kernel, distribution, glibc; which turbo levels exist (AVX2, AVX-512, AVX512-BF16) |
| `o_tmpfile` | unnamed backing files for device memory (fallback: a named, unlinked file) |
| `sparse-file`, `fallocate-punch` | a 1 TiB file must not allocate; freeing device memory punches holes |
| `map-shared-slices` | device memory is `MAP_SHARED` slices of one file: two views must agree |
| `memfd` | exported memory handles, VMM, memory pools |
| `reserve-1TiB` | the device address space is reserved up front (`PROT_NONE`, `MAP_NORESERVE`) |
| `perf-events` | profiling hooks; absent means those are skipped |
| `seccomp` | whether a container filter is active |
| `thp` | transparent huge pages setting (affects speed, not results) |
| `cgroup` | v1 or v2 and the memory limit the job sizing reads |
| `user-namespaces` | `vgpu shell` isolation; fallback `--no-isolate` |
| `vm-limits` | overcommit, `max_map_count`, `ulimit -v` (an address-space limit stops the reservation) |
| `dev-shm`, `aslr-ptrace` | shared-memory size; ASLR and ptrace scope |

Kernel families this covers: the kernels of the machines CI runs on, and only those. Containers share their host's kernel, so the `portability` images vary
the distribution, glibc and libstdc++ but not the kernel. On server2 the probe reports kernel 7.0 (Ubuntu 24.04, cgroup v2, no AMX, no seccomp); the runner hosts
and the burst instances report theirs in the `turbo` job log (the last step prints the probe). Any other kernel family (4.18, 5.10, 5.14, 6.1 and so on) is not covered.
