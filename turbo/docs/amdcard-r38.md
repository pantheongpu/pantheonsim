# Round 38 part I: the AMD card path on a real MI300X

**Status: every MI300X check is NOT RUN. RunPod had no MI300X on 2026-12-28 from 06:45Z.** The two-thread fix below is built and tested on the stand-in card only
(no AMD card).

## What was open

Round 37's two AMD parts ran on an MI350X (gfx950), not on an MI300X; `turbo/docs/amdverify-r37.md` and `turbo/docs/amdfeat-r37.md` say so. Open for the MI300X (gfx942):

| question | step of `scripts/r38-amdcard/pod.sh` |
|---|---|
| Are the matrix sums of public #834 the MI300X's? | `bits`, `rbtypes`, `verify`, `oracle` |
| Do rounds 33 to 37 of the card path work there: start, delta copies, router, exit, setenv, time limit? | `rows`, `route`, `exit`, `setenv`, `env`, `hangexit`, `hang` |
| ADMIT, RESIDENT, QUEUE there, and registered memory at the program's own address (the MI350X host gave another) | `vtests`, `vrows`, `vbig`, `census`, `seeds`, `mixed` |

Seen on the stand-in card only, on no real card:

| check | step |
|---|---|
| Two threads without RESIDENT, one's launch in the simulator and the other's on the card | `two` (base and changed tree), `stub_old`, `stub_new` |
| A hang once the card holds bytes of its own, or with pinned memory: status 124 and one message | `lost` |
| A launch that fails on the card (a write to an unmapped address, a failed assert) | `lost` |

## Fixed on the stand-in card: two threads without RESIDENT

`resident_test` with two threads (each its own stream and buffers) failed in every run without RESIDENT: lost bytes, or "unspecified launch failure". A card launch
lists the program's allocations, copies them to the card and copies results back; another thread could change them meanwhile. Two ways, both closed:

1. **A launch running in the simulator** did not hold the card path off. Its memory was copied and signed half written, and its own argument buffer came and went during
   the card launch. Now a launch goes to the simulator while another one runs there (`amdcard_r30.inc`), as with RESIDENT.
2. **Copies, fills, allocations, frees, pool memory and module unloads** now wait for the launch on the card. Copies and fills used the lock only with RESIDENT;
   allocations and frees never did (patch `0226`).

No switch; it acts only with `VGPU_HOST_GPU_AMD=1`, itself off by default. Tests: rows `v_two` and `v_twowt` of suite `amd-stub` (in the CI list).

Failed runs, stand-in card, ADMIT on, gate off, 300 operations a run (`docs/amdcard-r38-data/threads.tsv`). Modes: page deltas, write-through, no page signatures,
2 MiB pieces, RESIDENT; flags `vt`, `vst`, `vpst`, `vlt`:

| tree | four modes without RESIDENT | RESIDENT |
|---|---|---|
| base 53f9e0177 | 160 of 160 | 0 of 40 |
| fixed | **0 of 480** | 0 of 120 |
| fixed, without the check of point 1 | 160 of 160 | 0 of 40 |

The first version (6dd9f90bc) had point 1 and only the copies and fills of point 2; its new rows still failed on all three seeds. Do not use it.

Limits: a program whose threads always have a launch in the simulator hardly uses the card (seed 101: 147 launches on the card, 86 in the simulator, 42 of those by the
new check). Its cost in time was not measured. Verify runs of programs with several launching threads are not covered. On a real card: not run.

Proofs, all on 6d6b98f4b built from empty (later commits change documents and data only), AWS g5.2xlarge, 2026-12-28:

| proof | result |
|---|---|
| suite `amd-stub` | PASS; its new rows fail on the base, and nothing else does |
| bytes copied in the suite's one-thread rows | the base's |
| unit tests | 218 of 218 |
| stand-in suites | 29 of 29 |
| 140 files against 53f9e0177, unset | 0 different |
| the same with `VGPU_HOST_GPU_DEFAULTS=0` | 0 different |

The 140 files are NVIDIA programs: they show that nothing else changed.

## Run plan

One MI300X, image `rocm/dev-ubuntu-24.04:7.2.4-complete`, 150 GB, at most 2.5 h and $8. Pack `new-eng`, `old-eng` (`turbo/tools/apply.sh` of this branch and of
53f9e0177), `src` (`scripts/` and `turbo/files/tools`) and `s` (`scripts/r37-amdverify`) to `/root/u`; then `pod.sh all`. Results: `res/`, `out/`, `i/`. The steps that
hang the card come last. Without a card: `standin.sh` and `loop.sh`. `pod.sh clean` deletes everything.
