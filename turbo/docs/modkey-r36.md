# A module loaded after another was unloaded ran the old one's kernel (round 36 part C7, patch 0193)

No switch: this is a correctness fix in the card path that ships.

## What was wrong

The tables of the card's side (which card module, which image, which verdict) knew a module by the address of its `CardSource` or `sass::Module`, and nothing told
them when the program unloaded it. The next module the program loads is often given the same address. If its kernel has the same name, the card then ran the old
module's kernel: a wrong answer with no message, or, when the two kernels differ in shape or parameters, error 1 or error 700.

A program is exposed when it unloads a module and then loads another whose kernel has the same name, in one process, with launches that go to the card. Programs
that compile as they run do this: XLA (JAX, TensorFlow) tries variants of each matmul, all named `gemm_fusion_...`. PyTorch's own kernels and ggml's stay loaded.

`nvidia/tests/e2e/host_gpu_r36_modkey.c` loads a module, runs its kernel, checks it and unloads it, again and again; each module's kernel writes its own number.
A10G (g5, driver 620.70), 48 modules, two runs each:

| build | launches on the card | wrong answers | errors or messages |
|---|---|---|---|
| native | 48 | 0 | 0 |
| before | 48 | 47 (each wrote module 1's number) | 0 |
| with the patch | 48 | 0 | 0 |

## How far back

- The table of card modules has been keyed by address since the first host-GPU code, in the public simulator: public PR #440 (merged 2026-10-29,
  `VGPU_HOST_GPU=exact`, keyed by the `sass::Module`). The public release v0.2.1 has it. Public PR #702 (2026-11-18) removed host-GPU offload, so the public main
  since then does not.
- In this repository it is in the code imported on 2026-11-17 (45d0c2734), where `module_key` and the verdict table have the same key, and has been in the turbo
  layer since PR #6 (2026-11-18). Every merged version since has it.
- Tables added later with the same fault: the MXFP4 kernel table (PR #23), the FP8 and flash "seen" tables (PR #24 and after), the translated host kernels'
  print answers (PR #25), the route table's names (PR #28), the peer-link verdicts (PR #34).

Read from the history. Only the current build was run.

## The change

`vgpu/turbo_modkey.hpp`: a `CardSource`, a `sass::Module` and an `EntryFn` each carry a number that is never used twice in the process, and the tables use it in
place of the address. The number is 8 bytes per object, and a lookup costs what it did.

Keeping the old addresses in use (holding each unloaded module) was tried first and also gives right answers, but it keeps the whole host image of every module.

With keys that never repeat, what the tables hold for an unloaded module can never be asked for, so it has to be dropped: `modkey_unloaded`
(`host_gpu_modkey_members.inc`). `cuModuleUnload` and `cuLibraryUnload` tell the card's side; once 64 keys have collected, and at a moment when no launch is
queued on the card, their entries are dropped and the card's copies unloaded in one pass. It never waits for the card.

| table | key before | exposed |
|---|---|---|
| `modules`, `module_cards`, `eligible`, `image_rent.mods`, `r36cr_known`, `r28cold_mods`, `r34ka_keys` | `module_key` | yes |
| card graph nodes and plans (their constant banks and "recorded" mark) | `module_key` | yes |
| `home_fns`, `fast_keeps`, `r28passthru_fns` | kernel address, checked by `module_key` and name | yes, through `module_key` |
| `sim_shapes`, `fp4_kernels`, `r34mp_peer` | address of the `sass::Module` | yes |
| `r27_names` (the route records' kernel name) | address of the `EntryFn` | yes: a record under another kernel's name |
| CPU turbo: the "verified" module of the copy, route and cat kernels | address of the `sass::Module` | yes |
| CPU turbo: the FP8 and flash `seen` tables, the translated kernels' print answers | address of the `EntryFn` and its sizes | yes, when the sizes agree |
| `r28_load`'s jobs | holds the source | no |
| the trimmed-image and cut records on disk, `match_kernel` | hash of the text | no |
| the memo of device calls, the launch-cost cache | cleared at each unload | no |

Exposed means that the key can repeat. Only the card module table was seen giving wrong answers.

A module with a kernel still being compiled in the background (`VGPU_HOST_GPU_COLD`) is dropped at a later pass. The card's copies stay when the driver runs in
the helper process (`VGPU_HOST_GPU_HELPER`), which has no unload call.

## What an unloaded module costs

`scripts/r36-w7-frameworks/grow.sh`: the program above, one small kernel per module, each unloaded before the next is loaded. Resident memory of the process after
the 10th module and at the end; the card's memory is the most seen. Data: `docs/modkey-r36-data/`.

| build | modules | after 10, MiB | at the end, MiB | card, MiB |
|---|---|---|---|---|
| keys only, nothing dropped | 1,000 | 150 | 173 | 260 |
| keys only, nothing dropped | 3,000 | 150 | 358 | 264 |
| the patch | 1,000 | 149 | 152 | 258 |
| the patch | 3,000 | 149 | 279 | 258 |
| the patch | 6,000 | 149 | 279 | 258 |
| the patch | 12,000 | 149 | 279 | 258 |
| before (2,999 wrong answers) | 3,000 | 149 | 276 | 258 |
| native | 3,000 | 180 | 180 | 259 |

About 23 KiB of host memory a module stayed without the drop. With it the size is flat from 3,000 to 12,000 modules. The step of about 128 MiB
between 1,000 and 2,000 modules is there before the patch too and comes once. 12,000 modules gave 0 wrong answers.

## Tests

- `tests/unit/test_turbo_modkey_r36.cpp`: an object made in the storage of a destroyed one has a new key; copies and assignments; 160,000 keys made on 8 threads.
- `run_host_gpu_r36_modkey_stub.sh` (the "modkey" stand-in suite, no card): 150 modules must give the card 150 images, and unload at least 64.
- `run_host_gpu_r36_modkey_card.sh`: the table at the top. Run by hand on a rig.

Not tested: AMD cards, several devices, the helper process. With it, XLA's errors 1 and 700 no longer come (turbo/docs/frameworks-r36.md).
