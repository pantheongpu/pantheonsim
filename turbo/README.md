# Turbo mode

Turbo mode is moving into this repository from the `pantheonsim-turbo` repository, on the branch `turbo-move`. Progress is tracked in
issue 849. Everything here is Apache-2.0, as the rest of the repository is. [docs/modes.md](../docs/modes.md) explains Simple and Turbo.

**State of the move: Turbo is part of the source tree; it has not been built or tested here yet.**

`vgpu --mode turbo <command>` turns it on, `vgpu --mode simple <command>` asks for the bit-accurate settings with the exact
accelerators, and `vgpu` without `--mode` behaves as it always has. There is no licence check: Turbo is open source.

The engine changes Turbo needed are applied in `src/`, `include/`, `nvidia/` and `amd/`; the patch layer and the
`vgpu-enterprise` wrapper of the old repository are gone. What is left in this folder:

| Path | What it holds |
| --- | --- |
| `turbo/docs/` | Turbo's documents, one per topic and per round. Written for the old repository: paths such as `engine/` and `turbo/patches/` are its |
| `turbo/xvendor/` | Cross-vendor work: CUDA programs on AMD cards, ROCm programs on NVIDIA cards |
| `turbo/scripts/`, `turbo/tools/`, `turbo/card-run/` | Mode comparison, benchmark and card-run scripts |
| `turbo/ci/` | The old repository's workflows, kept for reference; none of them runs here |

Not moved: the per-round measurement scripts and the raw measurement data folders of the old repository.

What is left, in order:

1. Build it and run the test suite; Simple mode must give the same results as `main`.
2. Wire Turbo's own tests and workflows into this repository's CI, and make the lints pass.
3. Rewrite the documents that still describe a separate repository, a wrapper and a licence.
4. Bring over what lands in the old repository until it is closed.
