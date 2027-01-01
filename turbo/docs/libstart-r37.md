# A library call made while the card's libraries load (round 37 part H, patch 0216)

Patch 0216, no switch. Branch r37-libstart, one commit on r37-pr 07ca6ea87. Rig: AWS g7e.2xlarge, RTX PRO 6000 Blackwell Server Edition (sm_120), driver 620.70.10, PyTorch 2.14.1 with CUDA 13.0, 2026-12-26.

## The defect

When a program has a record of its product shapes, the thread that starts the driver also loads the card's cuBLAS and warms those shapes (patch 0130). It holds no lock, and marks the libraries "tried" when the load begins and "ok" when
it has ended. The library entry points took "tried and not ok" for "refused" and answered -2, which means *never in this process*. The shim then stops offering calls.

So one product made during the load sent every later product of the process to the host, although the driver came up a moment later. It is older than round 37. It shows

- when the driver is not started ahead of the program (`VGPU_HOST_GPU_PRESTART=0`, or a recorded route that holds the start off);
- in the router's trial of the CPU plan. The router ends such a trial after about a second and wants the rest on the card; the calls that then find the driver starting hit the window. With 100,000 products of 512 x 512 that one run took
  152 s where the next took 4 s (`docs/spmv-r37-data/long-sm120.tsv`).

It is a race: a program that makes no library call while the load runs is not affected.

## The change

The refusal is a flag of its own, set when a load has ended without the libraries. The entry points and the three other places that asked "tried and not ok" read it. A call made during the load now goes around the starting driver, as a call
just before the load always did, and the next call is offered again. A library that cannot be loaded still ends the asking.

## Test

Stand-in suite `libstart` (no card): a stand-in cuBLAS whose files take 400 ms each to load, a program that makes a product every 5 ms from its start, the driver not started ahead. The first run writes the record, the second meets the load.

| tree | products on the card's library in the second run, of 400 |
|---|---|
| 07ca6ea87 | 0 in 3 of 3 runs (the suite fails) |
| with 0216 | 221 to 223 in 5 of 5 runs (it passes) |

## Rows

`m @ m`, 512 x 512 float32, 8,000 products a process, six processes one after another on one empty record (`product-rows.tsv`; one series each, no repeats). ms a product, and seconds for the whole process. "Both on" is SPARSE and LIBSTAY
(`turbo/docs/spmv-r37.md`).

| case | 07ca6ea87 | with 0216 |
|---|---|---|
| driver not started ahead, runs 2 to 6 | 1.49 to 1.52 ms, 13.3 to 13.6 s, no product on the card | 0.26 to 0.28 ms, 3.8 s (run 3: 6.9 s) |
| the same, both on | 1.49 to 1.52 ms, 13.4 to 13.6 s, no product on the card | 0.026 ms, 1.9 to 2.0 s (run 3: 3.4 s) |
| driver ahead, run 3 (the ended CPU trial) | 1.51 ms, 13.5 s | 0.277 ms, 6.6 s |
| the same, both on | 1.51 ms, 13.5 s | 0.026 ms, 3.0 s |
| driver ahead, runs 2, 4, 5, 6 | 0.261 to 0.291 ms, 3.3 to 3.7 s | 0.268 to 0.279 ms, 3.4 to 3.5 s |
| the same, both on | 0.026 ms, 1.5 s | 0.026 ms, 1.5 s |

A process of 25 products still runs at 1.6 ms when the driver is not started ahead: it ends before the driver is up.

## Proofs

Built from empty, compared with a build of 07ca6ea87 (`proofs.md`): unit tests 215 of 215; stand-in suites 26 of 26 with the new one; 140 files 0 differ unset and 0 with `DEFAULTS=0`, no program with an error; crash hunt with both
switches on 0 of 80.

Not run with this patch: resnet18, the mini models, the sparse and library checks, an A10G, several devices, and a tree that has both this patch and the two switches in its defaults lists (the rows and the hunt set them by hand).
