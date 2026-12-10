# ROCm releases newer than 7.2.0

Someone asked why PantheonSim lists only ROCm 6 and 7. The answer is that nothing has stopped it from running newer ones,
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
| 7.14.0 | not installed | read from docs only | | | | | assumed like 7.14.1 |
| 7.14.1 (TheRock) | tarball, gfx94X-dcgpu | yes (clang 23, HIP 7.14.60850) | .so.7 | PASS | ok, binaries added | new version node `hip_7.14` undefined in the shim | fixed |
| 10.0.0 | tarball, gfx94X-dcgpu | yes (clang 23, HIP 7.15) | .so.7 | PASS | ok, binaries added | nodes `hip_7.14`, `hip_7.15` | fixed |
| 10.1.0 | not installed (tarball exists, 3.7 GB) | | | | | | assumed between 10.0 and 10.2 |
| 10.2.0 | tarball, gfx94X-dcgpu | yes (clang 24, HIP 7.17.26434) | .so.7 | PASS | ok, binaries added | nodes `hip_7.14` to `hip_7.18` | fixed |

Facts that held for every release measured:

- Code objects are the same: ELF ABI version 4 (code object 5) for gfx942 in 7.2.4 and in 10.2.0. No COV6 or COV7 appears by
  default, so the loader needed no change.
- The soname is `libamdhip64.so.7` in all of them, 10.x included. The shim already answers to it.
- `hipcc` finds its device library at `<root>/amdgcn/bitcode` (the new stream) or `<root>/lib/llvm/...` and compiles without
  environment variables; `amd/tests/hipcc/rocm/build.sh` needed only a way to name the new roots (`ROCM_ROOTS`).
- A program built by the new stream's `hipcc` has RUNPATH set to that install, so the shim must come first in
  `LD_LIBRARY_PATH`, which `vgpu run` already does.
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

## Gaps that remain (measured, not fixed)

- The 52 new calls answer `hipErrorNotSupported`. Green contexts, device resources, kernel and library handles, memory-pool
  getters and setters, batched prefetch and discard and cluster occupancy are not modelled.
- `hipRuntimeGetVersion` answers 70253211 (HIP 7.2.53211) whatever release the program was built with; 10.2's own is
  7.17.26434. A program that gates a feature on it takes the 7.2 path.
- HSA: 45 of the functions 10.2's `libhsa-runtime64` exports are not defined (`hsa_amd_vmem_*fabric*`, `hsa_amd_queue_*`,
  `hsa_ven_amd_pcs_*`, `hsa_amd_ais_*` and others).
- AMD SMI: 70 of the functions in 10.2's `libamd_smi.so.27` are not defined (AMPP profiles, fabric telemetry, CPU frequency
  and power controls). A program calling one fails when it binds it, not at load. The shim carries no `AMDSMI_1` version
  node; the loader accepts that.
- `librocm_smi64.so.1` of the new stream is a different library from the `.so.7` the shim models; only the names both have are
  covered. 116 exported C names of 10.2's were not compared one by one.
- ROCm's own libraries from the new stream (`librocblas.so.5`, `libhipblas.so.3`, `libMIOpen.so.1`, hipBLASLt 1.5) were not
  run on the simulator; `rocm-libraries.yml` and the rocBLAS nightly still use 7.x.
- Not tried: 7.14.0, 10.1.0, the apt/dnf, pip and runfile routes of the new stream (only its tarball), any card other than
  gfx942, hiprtc programs (the shim's exports are a superset of 10.2's by name), `-fgpu-rdc`, Windows.

## CI

`amd_hip_new_symbols` (ctest, no ROCm needed) checks the symbol list, the version nodes, one stub call and
`libamd_smi.so.27`. `amd_rocm_versions` now runs the six programs built by 7.2.4, 7.14.1, 10.0.0 and 10.2.0 as well. The
nightly `version-matrix.yml` has a new `rocm-newer` job (7.2.4 from apt; 7.14.1 and 10.2.0 from the tarball); that job was
written from the commands run on the AWS box and has not run in GitHub Actions yet.
