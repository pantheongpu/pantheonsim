# pantheonsim-turbo

Private. The commercial PantheonSim: one Linux CLI binary, `vgpu-enterprise`,
sold to enterprise customers.

## Modes

| Mode | Meaning |
| --- | --- |
| `simple` | Bit accurate, as the open PantheonSim engine; also uses the engine's result cache and SASS JIT, which keep every bit. No license. |
| `turbo` | Simple's settings plus what may change bits: sequential tensor-core sums, native CPU instructions for GPU arithmetic, and kernels run on a real NVIDIA card when one is present. Needs a license; prints a notice that results may differ. |

```
vgpu-enterprise --mode simple|turbo [--license <file>] <vgpu arguments>
```

Simple mode needs no license. Turbo mode needs a valid, unexpired license file (checked offline, no
network) and exits 3 without one: [docs/license.md](docs/license.md).

## Structure (open core)

- `engine/` is the public PantheonSim, imported as a git subtree (squashed); every feature of the open
  project is here. The upstream commit it matches is in `ENGINE_UPSTREAM`; `docs/upstream-sync.md` says
  how to pull newer open work in. It is built in its own tree by `cmake/pantheonsim.cmake`.
- Enterprise-only code (mode switch, license check) lives in `src/`; `tools/` has the license signer and
  `third_party/monocypher/` the vendored Ed25519 code.
- `xvendor/` is the cross-vendor work: CUDA programs on AMD GPUs (`xvendor/cuda-on-amd/`) and ROCm/HIP
  programs on NVIDIA GPUs (`xvendor/rocm-on-nvidia/`). See `xvendor/README.md` for what is validated.

## Status

Both modes run. Turbo is the layer in `turbo/`: host-GPU offload when a matching card is present, and CPU-native kernels
(tensor, f16, bf16 and special-function paths) on any x86-64 host, gated by the offline license check. Whole-program
speed is not measured yet (`docs/turbo-cpu-results.md` has kernel loops only). Selling is gated on an
employment-law check; nothing here authorises a sale.

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md): the open-core split, modes, repository map
- [docs/license.md](docs/license.md): the offline license file, signing tool, vendored crypto
- [docs/modes.md](docs/modes.md): what each mode promises and what turbo may change
- [docs/turbo.md](docs/turbo.md): the turbo layer (`turbo/`), how it is applied and kept in step with the open engine
- [docs/turbo-cpu.md](docs/turbo-cpu.md): CPU-native turbo (no GPU needed), state and known differences; results in [docs/turbo-cpu-results.md](docs/turbo-cpu-results.md)
- [docs/upstream-sync.md](docs/upstream-sync.md): pulling newer open work into `engine/`
- [docs/testing-and-ci.md](docs/testing-and-ci.md): test cases and CI jobs
- [docs/release.md](docs/release.md): cutting a release, signing, what the customer gets
- [docs/user-guide.md](docs/user-guide.md): the customer guide, shipped in the tarball as `USER-GUIDE.md`
- [docs/performance.md](docs/performance.md): bottlenecks and performance limits
- [docs/plan.md](docs/plan.md): next steps

## Build and test

Not on the WSL machine. Run the `build` workflow (manual dispatch) or use the AWS host. The `workloads` and `portability` workflows run on the shared runners (a CUDA toolchain image is pulled or built there); `scripts/bench-modes.sh` needs nvcc (see `docs/testing-and-ci.md`).
