# Turbo mode

Turbo mode is moving into this repository from the `pantheonsim-turbo` repository, on the branch `turbo-move`. Progress is tracked in
issue 849. Everything here is Apache-2.0, as the rest of the repository is. [docs/modes.md](../docs/modes.md) explains Simple and Turbo.

**State of the move: the files are here; the build does not read this folder yet.** `vgpu` on this branch is still Simple mode only.

| Path | What it holds | Came from |
| --- | --- | --- |
| `turbo/files/` | Turbo-only source, tests, tools and design notes, at the path they take in the engine | `turbo/files/` |
| `turbo/patches/` | The changes Turbo needs in the shared engine (`src/`, `include/`, `nvidia/`, `amd/`), one topic a patch | `turbo/patches/` |
| `turbo/tools/` | `apply.sh` puts the layer onto a copy of the engine; `check.sh` checks it | `turbo/tools/` |
| `turbo/card-run/` | Scripts for runs on a real card | `turbo/card-run/` |
| `turbo/wrapper/` | The `vgpu-enterprise` command (`--mode simple` or `turbo`), its licence check, tests and CMake | top level: `src/`, `tools/`, `tests/`, `cmake/`, `third_party/` |
| `turbo/xvendor/` | Cross-vendor work: CUDA programs on AMD cards, ROCm programs on NVIDIA cards | `xvendor/` |
| `turbo/scripts/` | Mode comparison, benchmark and build scripts | `scripts/` (top level only) |
| `turbo/docs/` | Its documents, one per topic and per round | `docs/`, `ARCHITECTURE.md` |
| `turbo/ci/` | The old repository's workflows, kept for reference; none of them runs here | `.github/` |

Not moved: the per-round measurement scripts (`scripts/r15` to `scripts/r34-keepfix`) and the raw measurement data folders
(`docs/*-data/`). Documents still cite them by their old paths.

What is left, in order:

1. The patches were written against the engine at commit `8eb0f6e4`. They have to apply to this branch's engine, which is newer.
2. `turbo/tools/apply.sh` and the wrapper's CMake expect the engine in `engine/`; here it is the repository root.
3. Wire Turbo's tests into this repository's CI and make the lints pass over `turbo/`.
4. Rewrite the documents that still describe a separate private repository, and decide what the licence check is for now that the
   code is open.

Rules for the split, unchanged:

- Simple mode builds and passes its tests with this folder deleted.
- The shared engine does not include or name anything under `turbo/`.
- A Turbo change never alters a Simple mode result.
