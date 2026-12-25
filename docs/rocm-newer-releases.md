# ROCm releases newer than 7.2.0

Someone asked why PantheonSim lists only ROCm 6 and 7. The public promise is now ROCm 6.4 to 7.2.4, 7.14.0, 7.14.1, 10.0.0, 10.1.0 and 10.2.0. The answer is that nothing has stopped it from running newer ones,
and this page is the first check of it. It was made on 2026-12-10 on one AWS c7i.4xlarge (Ubuntu 24.04, no GPU), by
unpacking each release and running programs built by its `hipcc` on the simulated MI300X (gfx942).

## What exists

AMD now ships two release streams.

- The legacy stream, `repo.radeon.com/rocm/apt/<release>`: ROCm 7.2.0, 7.2.1, 7.2.2, 7.2.3 and 7.2.4 (2026-05-29). The 7.2
  repository directories exist for every one of them. Layout `/opt/rocm-7.2.N`.
- The new stream, built by TheRock, called the ROCm Core SDK: 7.14.0 and 7.14.1, then ROCm 10.0 (late August 2026), 10.1 and
  10.2.0 (2026-11-18). There is no 10.3 yet (its tarball names answer 404). It installs three ways: apt/dnf packages
  (`amdrocm10.2`, from `stable.repo.amd.com/rocm/core/packages/ubuntu2404/`, `amdrocm7.14` from
  `repo.amd.com/rocm/packages-multi-arch/ubuntu2404`), a pip wheel (`rocm[libraries,device-gfx1151]==10.2.0` from
  `stable.repo.amd.com/rocm/whl-next/`), or a tarball. AMD's pages say a package install goes to `/opt/rocm/core-10.2` (10.2)
  and a tarball extracts anywhere. A tarball is `therock-dist-linux-<target>-<version>.tar.gz` (multiarch, 8.8 to 10 GB; or one
  family such as `gfx94X-dcgpu`, 3.2 to 4.1 GB), from `repo.amd.com/rocm/tarball-multi-arch/` (7.14) or
  `stable.repo.amd.com/rocm/core/tarball/` (10.x). There is no `/opt/rocm/core` in a tarball: its top directory holds
  `bin/ lib/ include/ amdgcn/ llvm/`. `hipcc`, `amdclang++` and the device libraries move into the `amdrocm-llvm` package.

## What was measured

Each row below was installed and run (the gfx942 tarball for the new stream, the repository's debs for 7.2.x) unless the
last column says otherwise. "Vector-add" is `tests/version-matrix/hip_check.hip` (shared memory, a block barrier, atomics, a
stream and an event); the six programs are the ones in `amd/tests/hipcc/rocm/`.

| Release | How installed | hipcc compiles | libamdhip64 soname | Vector-add on the simulator | Six programs (`amd_rocm_versions`) | What failed | Fix or gap |
|---|---|---|---|---|---|---|---|
| 7.2.0 | repo.radeon.com apt 7.2, debs unpacked | yes | .so.7 | PASS | ok (already tested) | five 7.2.4 symbols missing from the shim | fixed (stubs) |
| 7.2.1, 7.2.2, 7.2.3 | repo.radeon.com apt, debs unpacked | yes | .so.7 | PASS | not rebuilt, same ABI as 7.2.4 | nothing at load | same as 7.2.4 |
| 7.2.4 | repo.radeon.com apt, debs unpacked | yes (clang 22, HIP 7.2.53211) | .so.7 | PASS | ok, binaries added | same 52-symbol gap below, none used by the programs | fixed (stubs) |
| 7.14.0 | tarball, pip (`whl-multi-arch`), apt (needs an apt preference pinning every `amdrocm-*` package to 7.14.0-3: without it apt takes 7.14.1 for the packages a dependency leaves unpinned and the exact pins refuse the mix) | yes (HIP 7.14.60850) | .so.7 | PASS | ok, binaries added | nothing beyond 7.14.1's | same fix |
| 7.14.1 (TheRock) | tarball, gfx94X-dcgpu | yes (clang 23, HIP 7.14.60850) | .so.7 | PASS | ok, binaries added | new version node `hip_7.14` undefined in the shim | fixed |
| 10.0.0 | tarball, gfx94X-dcgpu | yes (clang 23, HIP 7.15) | .so.7 | PASS | ok, binaries added | nodes `hip_7.14`, `hip_7.15` | fixed |
| 10.1.0 | tarball, gfx94X-dcgpu | yes | .so.7 | PASS | ok, binaries added | same nodes as 10.2 | same fix |
| 10.2.0 | tarball, gfx94X-dcgpu | yes (clang 24, HIP 7.17.26434) | .so.7 | PASS | ok, binaries added | nodes `hip_7.14` to `hip_7.18` | fixed |

Facts that held for every release measured:

- Code objects are the same: ELF ABI version 4 (code object 5) for gfx942 in 7.2.4 and in 10.2.0. No COV6 or COV7 appears by
  default, so the loader needed no change.
- The soname is `libamdhip64.so.7` in all of them, 10.x included. The shim already answers to it.
- `hipcc` finds its device library at `<root>/amdgcn/bitcode` (the new stream) or `<root>/lib/llvm/...` and compiles without
  environment variables; `amd/tests/hipcc/rocm/build.sh` needed only a way to name the new roots (`ROCM_ROOTS`).
- What the new stream's `hipcc` puts in a program differs by release and route: nothing (7.14, 10.0), a `DT_RUNPATH` (10.1, 10.2
  tarball) or a `DT_RPATH` (10.2 apt packages). `DT_RPATH` is searched before `LD_LIBRARY_PATH`, so the program reached ROCm's
  own `libamdhip64` and found no GPU. `vgpu run --preload` now preloads the shim for AMD programs too (it did only for CUDA).
- `amd_hip_abi` (the device-property and attribute layouts against each release's own headers) passes for 7.2.4, 7.14.1 and
  10.2.0.

## What broke, and what was fixed

1. A program that calls anything added after 7.2.0 failed to load, with the loader's message
   ``version `hip_7.16' not found``. Measured on the unchanged shim with a 10.2.0 program calling `hipDeviceGetLuid` and
   `hipMemGetDefaultMemPool`: the loader refused it; with the change both return `hipErrorNotSupported`. Cause: the shim's
   symbol map stopped at `hip_7.2`, and ROCm 7.14 to 10.2 add the nodes `hip_7.14` through `hip_7.18` and `hip_profiler_ext`.
   Fix: those nodes are declared, and the 52 functions that 7.2.4 and 10.2.0 export and the shim lacks are defined as
   `hipErrorNotSupported` stubs under their real version (`amd/src/libamdhip64.map`, end of `amd/src/hip_api.cpp`, the list in
   `amd/tests/data/hip-newer-symbols.txt`). `amd/tools/hip-version-script.py` gained `--also` so that a later library gives
   versions only to names the first does not define; older releases' versions do not move.
2. `libamd_smi.so.27`, the name ROCm 10 ships AMD SMI under (7.2 and 7.14 use .so.26), did not exist. It is now a symlink to
   the shim.
3. `amd/tests/e2e/run_rocm_versions.sh` compared the `runtime` program's output with a file that lacked its last line (the
   one a failed launch prints, added in #171); the checked-in 6.4 to 7.2 binaries predate that line. The new releases' binaries
   are built from the current source, so each has its own `runtime.expected`.

## Per release, by install route

Each cell was built and run on the box (simulated MI300X). Vector-add is `hip_check`; the libraries are the smallest
hipBLAS and MIOpen programs (`amd/tests/newlibs/`) and rocBLAS's `run_rocblas.sh` (10 checks). All passed unless noted.

| Release | Route | Vector-add, HSA probe | hipBLAS | MIOpen | rocBLAS |
|---|---|---|---|---|---|
| 7.2.4 | apt (repo.radeon.com) | pass | pass | pass (3.5.1) | pass (10 of 10) |
| 7.14.0 | tarball | pass | pass (3.5.0) | pass (3.5.2) | pass |
| 7.14.0 | pip | pass | pass | pass | not run |
| 7.14.1 | tarball | pass | pass | pass | pass |
| 7.14.1 | apt | pass | pass | pass | pass |
| 10.0.0 | tarball | pass | pass (3.6.0) | pass (3.6.0) | pass |
| 10.1.0 | tarball | pass | pass (3.7.0) | pass (3.6.1) | pass |
| 10.2.0 | tarball | pass | pass (3.8.0) | pass (3.6.2) | pass |
| 10.2.0 | apt | pass | pass | pass | pass after the `--preload` and RPATH fix |
| 10.2.0 | pip | pass | pass | pass | pass |

MIOpen's Find picks a different algorithm count per release (1 to 4); each result checked out. The first rocBLAS run of the
10.2.0 apt install failed because of the `DT_RPATH` above, not because of rocBLAS.

## What changed for the wider promise

- `hipRuntimeGetVersion` now answers the release the loader would have found: the HIP version in the `include/hip/hip_version.h`
  beside a library directory on the program's run path, then on `LD_LIBRARY_PATH`, then on other loaded objects' run paths
  (7.14.60850 for 7.14, 7.17.26434 for 10.2); when it finds none it answers 7.2's 70253211 (and 6.4's for a program that
  has only `.so.6`). Test: `amd_hip_version`.
- HSA: the 45 functions 10.2's `libhsa-runtime64` exports that the shim lacked are defined. Where the simulator has the
  information (executables, frozen state, profiles, rounding modes) they behave; the rest return `HSA_STATUS_ERROR_NOT_SUPPORTED`
  or the code the real library returns with no device. AMD SMI: the 68 names in `amd/tests/data/amdsmi-newer-symbols.txt` (the 70 first counted, less two that were already defined or are not functions) are defined the same way (link
  topology and NIC handles where there is data, `AMDSMI_STATUS_NOT_SUPPORTED` elsewhere). Test: `amd_hsa_smi_new`.
- `librocm_smi64.so.1` (new stream) and `.so.7` (modelled) both resolve to the shim; a program linked either way reaches it. The
  same holds for `libamd_smi.so.26` and `.so.27`. Test: `amd_hsa_smi_new`.

## Gaps that remain (measured, not fixed)

- The 52 new HIP calls answer `hipErrorNotSupported`: green contexts, device resources, kernel and library handles, memory-pool
  getters and setters, batched prefetch and discard and cluster occupancy are not modelled.
- 116 exported C names of 10.2's
  `librocm_smi64.so.1` were not compared one by one, only the names both libraries have are covered.
- pip was run for 7.14.0 and 10.2.0 only; the tarball for all five releases; apt for 7.14.0 (pinned by a preference, see the
  table), 7.14.1 and 10.2.0.
- `rocm-smi`, `amd-smi` and `rocminfo` of the new stream print "driver not loaded" with no kernel driver: their own checks run
  before any library call, so the simulator does not reach them.
- hipBLAS, MIOpen and rocBLAS were run only as small programs (and rocBLAS's own check set), not their full test suites, and
  hipBLASLt, RCCL and PyTorch from the new stream were not run.
- Not tried: any card other than gfx942, `-fgpu-rdc`, Windows, the runfile route, the `hipcc` of the multiarch tarball.

## CI

`amd_hip_new_symbols` (ctest, no ROCm needed) checks the symbol list, the version nodes, one stub call and
`libamd_smi.so.27`. `amd_rocm_versions` now runs the six programs built by 7.2.4, 7.14.1, 10.0.0 and 10.2.0 as well. The
nightly `version-matrix.yml` has a `rocm-newer` job with eleven rows (7.2.4 apt; the tarball of each new release; apt for 7.14.0,
7.14.1 and 10.2.0; pip for 7.14.0 and 10.2.0). Written from the commands run on the AWS box, it has run in GitHub Actions
(runs 48633590397, 48704839807, and by hand on branch r803-proof, 48770106626: every row green). Each row also builds the program
for gfx950 (MI350X) and gfx1100 (RX 7900 XTX) and runs it on the simulated cards, and `amd/tests/e2e/check_release_exports.sh`
reads the release's symbol tables: every HIP, HSA, AMD SMI and ROCm SMI function it exports is defined by the shim (10.2.0:
555, 282, 258 and 116 names; the gap list `amd/tests/data/release-exports-undefined.txt` is empty). The 70 AMD SMI names first
counted were a miscount: 10.2.0's `libamd_smi.so.27` exports 258, all defined, and the 68 of the data file are all among them. `tests/lint/check_version_matrix.py` keeps the rows and the pages that state the range in step. `amd_rocm_libraries_new`
runs the hipBLAS and MIOpen programs where a ROCm with those libraries is installed, and skips otherwise.
