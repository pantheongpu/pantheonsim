> Written for the former `pantheonsim-turbo` repository. Paths such as `engine/`, `src/` and `docs/` are that repository's; here
> the engine is the repository root and the rest is under `turbo/` (see `turbo/README.md`). Being rewritten as the move goes on.

# Architecture

`pantheonsim-turbo` is the commercial build of PantheonSim: one Linux CLI,
`vgpu-enterprise`. It is an *open core* product. The simulation engine is the
open PantheonSim repository; this repository adds what is sold on top of it.

## The two layers

```
vgpu-enterprise            turbo/wrapper (was the private repository)
  mode switch               --mode simple | turbo
  mode table                src/mode.cpp: the engine settings each mode stands for
  license check             src/license.cpp: offline Ed25519 license file, turbo mode only
        |  execs / links
        v
pantheonsim                open repo (Apache-2.0), pinned by commit
  vgpu CLI, PTX + SASS + AMD interpreters, virtual memory,
  CUDA / HIP / vendor-library shims, device profiles
```

Rules that keep the split clean:

1. **The open engine lives in `engine/` and is not edited here.** Since 2026-11-18 it is
   imported as a git subtree (squashed) so every public feature is part of this repository. It is
   built in its own tree (`cmake/pantheonsim.cmake`), an `ExternalProject`, not `add_subdirectory`,
   because its CMake assumes it is the top-level project. It keeps its Apache-2.0 `LICENSE` and
   notices; everything outside `engine/` was proprietary until 2027-01-01 and is Apache-2.0 since the move into this repository. Turbo, which the public engine no longer has, is the
   enterprise-owned layer in `turbo/`, applied to a copy of `engine/` at build time (`turbo/docs/turbo.md`).
2. **Open work keeps flowing in.** Engine work still lands in the public repo first.
   `ENGINE_UPSTREAM` names the upstream commit `engine/` matches; pulling newer work is a
   deliberate `git subtree pull` (`turbo/docs/upstream-sync.md`): pull, run CI, merge. A change made
   inside `engine/` that is not in the public repo is a fork and must be recorded in
   `turbo/docs/upstream-sync.md` under "Local changes".
3. **Enterprise code only adds.** Simple mode must behave exactly like the
   open engine. Any difference belongs behind `--mode turbo`.
4. **Every result names its mode.** A turbo-mode result must never be mistaken
   for a simple-mode one.

## Modes

| Mode | Contract | Status |
| --- | --- | --- |
| `simple` | Same bits, counters and ordering as the open engine in `engine/`, with its bit-exact accelerators (result cache, SASS JIT) on. No license needed. | Wired. |
| `turbo` | Simple's settings plus what may change bits: sequential tensor-core sums and host-GPU offload when a card is present (the offload replaces the result cache). Needs a valid license; says on stderr that it is turbo. See `docs/modes.md`. | Wired. |

The wrapper sets `VGPU_ENTERPRISE_MODE` in the environment of the process it
starts, so a future engine seam can read the mode without a new command line.

## Repository map

```
CMakeLists.txt          top level: builds the wrapper, depends on the open engine
ENGINE_UPSTREAM         the public-repo commit engine/ matches
engine/                 the public PantheonSim (git subtree, Apache-2.0)
turbo/                  the turbo layer put back onto a copy of engine/ at build time (turbo/docs/turbo.md)
xvendor/                cross-vendor translators and shims (CUDA on AMD, ROCm on NVIDIA)
cmake/pantheonsim.cmake build the engine in engine/
src/main.cpp            argument parsing and the exec of the open vgpu binary
src/mode.{hpp,cpp}      the two modes and the engine settings each one stands for
src/license.{hpp,cpp}   the offline license check (docs/license.md)
tools/sign_license.cpp  makes and signs license files (not shipped)
third_party/monocypher/ vendored Ed25519 (BSD-2-Clause or CC-0), hashes pinned
scripts/                compare-modes.sh (manual corpus comparison of two runners), bench-modes.sh
tests/                  framework-free tests, test-only keys in tests/keys (see turbo/docs/testing-and-ci.md)
docs/                   this documentation
.github/workflows/      CI
```

Present: the private turbo layer (`turbo/`, see `turbo/docs/turbo.md` and `turbo/docs/turbo-cpu.md`), applied to a copy of the engine at build time.
Planned, not present yet: an extension seam in the open engine (a small, behavior-neutral change to
pantheonsim that lets the enterprise binary register execution tiers).

## Constraints that shape the design

* **Linux CLI only.** No library or GUI deliverable.
* **Air-gapped customers.** No network calls at run time, including licensing: the license is a signed
  local file, verified with a public key compiled into the binary (`docs/license.md`). The private key never
  enters this repository.
* **Functional only.** The product does not predict GPU performance (no timing,
  bandwidth, cache or occupancy model). Turbo mode makes the *simulator* faster;
  it does not estimate how fast a GPU would be.
* **No sale before the employment-law check** on paid work. The license code does not authorise one.
