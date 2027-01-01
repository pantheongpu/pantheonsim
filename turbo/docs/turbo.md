# Turbo: where it lives and how it survives engine updates

Decision of the owner, 2026-11-18: the public PantheonSim supports only the plain simulator ("simple": no offload to a real
card at all). Both host-GPU modes, `VGPU_HOST_GPU=turbo` (not bit exact) and `VGPU_HOST_GPU=exact` (the experimental bit-exact
offload), are removed from the public main branch and live only here. (The first decision, turbo only, was widened the same day:
the public removal has two commits, turbo first and then exact.) Released public versions keep the Apache-2.0 code they shipped,
and nobody rewrites history. In this repository "the turbo layer" is therefore all of host-GPU offload, and it is available only
in the licensed `turbo` mode of the wrapper.

This page is the design, written before the change. `turbo/README.md` is the short operating guide.

## The problem

`engine/` is a git subtree of the public repository (`turbo/docs/upstream-sync.md`). Until now it contained host-GPU offload, because
it was public. When the public repository deletes turbo, the next `git subtree pull` would delete it from `engine/` too
(files that only turbo used) or drop its hunks from shared files (`host_gpu.cpp`, `host_gpu.hpp`, `runtime.cpp`, the tests,
the CMake registration). Keeping turbo inside `engine/` as a local edit would mean a conflict on every pull, in the
largest and most edited files of the host-GPU code, and a pull that someone resolves in a hurry by taking the public side
would silently remove the product's main feature.

So turbo has to be enterprise-owned files, outside `engine/`, that are put back at build time.

## Options considered

| Option | What it is | Why not, or why |
| --- | --- | --- |
| A. Leave turbo in `engine/`, record it under "Local changes" | The current state. | Every pull conflicts in the files public keeps changing; a one-sided resolution deletes turbo. Fails the requirement. |
| B. A small `src/turbo/` plus a few hook points in `engine/` | Turbo as a plugin: new files here, a handful of calls in the engine. | Turbo is not separable that way. Its class scan, fit check, image choice, verify by tolerance, residency and sampling rules run inside `Runtime::Impl::launch` and `kernel_eligible`, in the middle of exact mode's code. Making them pluggable means redesigning the public host-GPU code first, and the public removal must stay a pure removal with no new hooks. Not available now. |
| C. A copy of the whole host-GPU files here (an overlay) | `src/turbo/host_gpu.cpp` etc. replace the engine's at build time. | Simple, but it forks 2,300 and 1,400 line files: every later public fix to exact mode, sampling or the size rule has to be merged by hand, with no tool to say what drifted. |
| **D. A patch layer applied to a copy of `engine/`** | `turbo/` holds the files public deleted (`turbo/files/`) and the reverse of the removal as a patch (`turbo/patches/`). The build applies them to a copy of `engine/` in the build tree. | **Chosen.** `engine/` stays an exact, unedited subtree. Context drift is found by `git apply` at once and fixed with a three-way merge (below). The result is checked against the public commit that still had turbo, file by file. |

D is the most maintainable because the patch is the same shape as the problem: the public removal is one commit, and its
reverse is the layer. Hunks in code public keeps changing (`host_gpu.cpp`) move with `git apply --3way`; files only turbo
used cannot drift at all.

## Layout

```
engine/                      the public engine, a squashed git subtree, never edited here (ENGINE_UPSTREAM names its commit)
turbo/
  README.md                  operating guide: apply, check, refresh, when a pull breaks the layer
  BASE                       the two public commits the layer was made from (with turbo, and the removal)
  files/                     every file the public removal deleted, restored at its engine-relative path
                             (code, tests, probes, design notes and measurement data): 514 files, 5 MB; plus the 24 CPU-turbo files
  patches/0001-restore-turbo.patch    the reverse of what the removal changed in code, tests, tools, CMakeLists.txt
  patches/0002-enterprise-gate.patch  the enterprise hook (below): host-GPU offload only under `vgpu-enterprise --mode turbo`
  patches/0003 to 0007 (cpu-turbo-*)  CPU turbo (`turbo/docs/turbo-cpu.md`; one line per patch in `turbo/docs/upstream-sync.md`)
  manifest.sha256            sha256 of every file the first layer restores or patches, as public had it
  tools/apply.sh             engine/ + files/ + patches/ into a directory (stage 1: public turbo only)
  tools/check.sh             proves the layer rebuilds public turbo exactly (text and git only; also a ctest)
  tools/make-layer.sh        regenerates files/, patches/0001 and the manifest from two public commits
  tools/refresh.sh           the same from a resolved tree, after a pull broke the layer
cmake/pantheonsim.cmake      applies turbo/ to a copy of engine/ in the build tree (engine-src/), configure time, stamped
turbo/docs/turbo.md                this page
turbo/docs/turbo/removed-public-text.md   the public documentation text that described turbo, as it was
.github/workflows/turbo.yml  layer check, build, the engine's turbo unit tests
```

Documentation edits of the public removal (README, `cli.md`, `config.md`, `CHANGELOG`) are not patched: documentation is
not part of the build. The removed text is kept in `turbo/docs/turbo/removed-public-text.md`; the turbo design note and data
are in `turbo/files/docs/`.

## The build

`cmake -B build` copies `engine/` to `build/engine-src/`, copies `turbo/files/` over it and applies the patches in order,
then the engine is built from that copy by the same `ExternalProject` as before. The copy is redone only when the tracked
content of `engine/` or `turbo/` (or a local edit to them) changed, so incremental builds keep their timestamps. After
editing `engine/` or `turbo/` by hand, run `cmake` again. `-DVGPU_TURBO=OFF` builds the public engine as it is, with no
turbo in it (the default is ON).

Accuracy is not affected: with the layer on, `simple` mode takes the same code path as the public engine (the turbo code
runs only when `VGPU_HOST_GPU=turbo`), and the layer is checked against public sources, so what differs from the open
engine is exactly the public turbo code plus the hook below.

## The hook (one, enterprise-owned)

`patches/0002-enterprise-gate.patch`, about 15 lines in `host_gpu.hpp` and `host_gpu.cpp`, a unit test and its CMake line:
the engine honours `VGPU_HOST_GPU=exact` and `=turbo` only when `VGPU_ENTERPRISE_MODE=turbo`, which the wrapper sets after it
checked the license (`src/mode.cpp`, `docs/modes.md`). Anywhere else (`vgpu` run directly, `simple` mode, a config file with
`host_gpu: exact`) it prints `host_gpu: VGPU_HOST_GPU=<value> is a PantheonSim Enterprise feature: run vgpu-enterprise --mode
turbo; mode off` and runs simulated. The choice for exact: the owner said simple means the plain simulator only, so exact needs the
licensed wrapper too. In `--mode turbo` the wrapper sets `VGPU_HOST_GPU=turbo` by default when a card is present and never
overwrites a value the user set, so `VGPU_HOST_GPU=exact vgpu-enterprise --mode turbo ...` runs the bit-exact offload. The check
is at the two places that turn the mode on (`Runtime::for_device` and `turbo_selected`, which decides whether the shim keeps
every image of a fatbin); the parse of the mode text is left as public had it. This gate is only as strong as the license check: anyone who sets `VGPU_ENTERPRISE_MODE=turbo` in the
environment by hand gets turbo from the engine binary, exactly as anyone can already set the environment variables of
`speed`. It keeps turbo out of simple runs and out of casual use; it is not copy protection.

## Order of work (as done)

1. Build the removal in the public repository (`remove-turbo`), locally: first turbo with exact mode and every non-turbo test
   untouched, then (second commit) exact mode and the machinery it shared with turbo (the launch sampler, the memory card gate).
2. Generate the layer from the two public commits (`turbo/tools/make-layer.sh`), put it here with the build integration,
   subtree-pull the removal commit into `engine/`, and run CI on this branch: the layer check, the build, the engine's
   host-GPU unit tests (`turbo` workflow), `build`.
3. Only then open the public pull request. Nobody merges it but the owner; this repository's pull request goes in with it
   (either order works for the build: before the public removal merges, `ENGINE_UPSTREAM` names the removal branch's commit;
   after it merges, the next pull is a no-op on the tree).

## What a card validation of the ported turbo needs

Nothing about turbo or exact mode changed in behaviour, so the public measurements still describe them. The A10G run of
2026-11-18 (`turbo/docs/turbo-card-run.md`) covered the first layer (turbo only, `e41b1914`). The layer now also restores exact mode
and its shared machinery (514 files); that version has been built by CI only (see the pull request), and a card run of it needs
the owner's approval again. The checks, in order, each on a machine with the NVIDIA card being simulated (or any card for turbo, which takes any
profile):

1. `turbo` workflow green (unit tests: the host-GPU logic, tolerance compare, class scan, history, multi-card, census).
2. The stand-in-driver end-to-end tests `e2e_host_gpu_stub` and `e2e_host_gpu_multi_stub` in `build/engine-build` (they need
   `nvcc`, no card). Export `VGPU_ENTERPRISE_MODE=turbo` for them, because they use `VGPU_HOST_GPU=turbo`.
3. `e2e_host_gpu` with a card, same variable.
4. `vgpu-enterprise --mode turbo` on a corpus program with `VGPU_HOST_GPU_VERIFY=1` and `VGPU_HOST_GPU_LOG=1`: the summary
   names `mode=turbo`, kernels run on the card, differences stay inside the documented tolerance. One A10G or RTX 3060 is
   enough for a first pass. This needs the owner's approval to rent a card; nothing was launched for this change.

## When a pull breaks the layer

`turbo/tools/check.sh` (also the `turbo_layer` ctest and the `turbo` workflow) fails when `engine/` after a pull no longer
takes the layer. Then, in `turbo/README.md`'s order: apply with `git apply --3way` in a scratch checkout of the pulled
engine, fix the conflicted hunks (they are in the files public edits most: `runtime.cpp`, `memory.cpp`, `memory.hpp`, the
SASS runner `exec.cpp`, `launch.hpp`, the unit tests), regenerate `patches/0001` from the resolved tree, and refresh `manifest.sha256` and `BASE`. The
manifest then describes "public as it was at the last pull plus turbo", and the check keeps proving the layer is the only
difference.
