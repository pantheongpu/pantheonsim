# Turbo mode

This folder is reserved for Turbo mode. It holds no code yet: the build does not read it, and `vgpu` has no Turbo switch. Everything the simulator does
today is Simple mode. [docs/modes.md](../docs/modes.md) explains the two.

When the code arrives it goes here:

| Path | What it holds |
| --- | --- |
| `turbo/src/` | Turbo-only source files |
| `turbo/patches/` | Changes Turbo needs in the shared engine (`src/`, `include/`, `nvidia/`, `amd/`), one topic a patch |
| `turbo/tests/` | Tests of Turbo |
| `turbo/docs/` | Its documents |

Rules for the split:

- Simple mode builds and passes its tests with this folder deleted.
- The shared engine does not include or name anything under `turbo/`.
- A Turbo change never alters a Simple mode result.
