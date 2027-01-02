# Turbo mode

Turbo mode is moving into this repository from the `pantheonsim-turbo` repository, on the branch `turbo-move`. Progress is tracked in
issue 849. Everything here is Apache-2.0, as the rest of the repository is. [docs/modes.md](../docs/modes.md) explains Simple and Turbo.

**State of the move: Turbo is part of the source tree and is being brought to green CI (pull request 867).**

`vgpu --mode turbo <command>` turns it on, `vgpu --mode simple <command>` asks for the bit-accurate settings with the exact
accelerators, and `vgpu` without `--mode` behaves as it always has. There is no licence check: Turbo is open source.

The engine changes Turbo needed are applied in `src/`, `include/`, `nvidia/` and `amd/`; the patch layer and the
`vgpu-enterprise` wrapper of the old repository are gone. What is left in this folder is `turbo/tools/`, benchmark and helper
scripts, and [switches.md](switches.md), the developer switches Turbo reads.

Not moved: the old repository's per-round documents, measurement scripts and raw measurement data, its workflows, and the
cross-vendor experiment. Comments in the source that name a file under `docs/perf-design/data/` refer to that data.

What is left, in order:

1. Pass this repository's CI; Simple mode must give the same results as `main`.
2. Register the remaining Turbo suites as tests.
3. Bring over what landed in the old repository after the move started.
