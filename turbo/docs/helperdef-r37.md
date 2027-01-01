# The persistent helper without its idle card memory (round 37 part L)

Patch 0206 and the helper's overlay files. Round 36's helper (`VGPU_HOST_GPU_HELPER=1`, patch 0158, `turbo/docs/helper-r36.md`) keeps the card's driver up
between programs. It was off by default for one reason: 250 MiB of the card and 111 MB of host memory held for 60 s after the last program.
Everything here was measured on one A10G (g5.2xlarge, 8 CPUs, driver 620.70.10, persistence mode on) unless it says otherwise.
Data: `docs/helperdef-r37-data/`. Scripts: `scripts/r37-helperdef/`.

## What the 250 MiB are

`hold.c`, a process that does what an idle helper does, one step at a time (`hold.txt`):

| step | ms | card memory of the process | host memory (PSS) |
|---|---|---|---|
| (nothing but NVML) | | 0 | 24 MB |
| `cuInit` | 55-56 | **0** (the card as a whole: 3 MiB) | 26 MB |
| a context | 54-61 | **250 MiB** | 74 MB |
| 52 MiB of shared memory pinned | 42 | 250 MiB | 126 MB |
| unpinned, context released | 32 | **0** | 90 MB, 38 MB when the shared pages are dropped too |
| a context again | 48-53 | 250 MiB | 79 MB |
| pinned again | 41 (about 5 if the pages are there) | 250 MiB | 131 MB |

* **The 250 MiB are the CUDA context, all of it.** `cuInit` alone holds no card memory. The pinned staging adds nothing on the card, and there is no module cache: the
  helper frees modules with the program that loaded them.
* So the question as it was asked ("release everything but the bare context") has a short answer: that releases nothing. What can be given back is the context, and
  then all the card memory goes with it while the driver (`cuInit`) stays up.
* The next program then waits about 50 ms for a context, instead of the 110 ms and more of a driver start and its share of the teardown at exit (65-75 ms).

## What was built

| switch | meaning | unset |
|---|---|---|
| `VGPU_HOST_GPU_HELPER_CARD_S=<s>` | an idle helper gives its context back `<s>` seconds after a program and keeps the driver up; the next program waits for a new context | keeps it for its life, as patch 0158 |
| `VGPU_HOST_GPU_HELPER_AFTER=<s>` | a program starts a helper only if another short one (10 s or less) ended at most `<s>` seconds before it began | every program that started the driver starts one |
| `VGPU_HOST_GPU_HELPER_AUTO=1` | both, with 1 s and 60 s, and only while `VGPU_HOST_GPU_HELPER` is not set at all | - |

`VGPU_HOST_GPU_HELPER=1` alone does what it did in round 36, apart from the first defect fixed below and the pinning on a second thread. `VGPU_HOST_GPU_HELPER=0` turns everything off, also `AUTO`. All are read through `r28_env`.

* **Another process that comes to the card gets the memory at once.** An idle helper that still has its context looks at the card's free memory every 20 ms
  (0.15 ms a look). When more than 1 MiB has gone it gives the context back. Another process's `cuInit` takes 3 MiB, 50 ms and more before its own context is up,
  so the helper is usually gone from the card by then.
* **The pinned staging** (48 MiB) is made on a second thread when a context is made, after its pages are there. Pinning pages that are not there yet held the driver's lock
  for about 35 ms, and the program's first calls waited for it.
* **With the card's cuBLAS loaded in the helper** (`VGPU_HOST_GPU_HELPER_LIBS=1`, patch 0170) the library holds the context too, and releasing ours frees nothing.
  The helper then goes on as a new process with the same lock file.
* **Who starts a helper**: `<base>.seen` in the helper's directory, a file of one byte whose time is the last end of a short program that needed the driver. One per
  build, driver and set of `CUDA_*` variables; nothing removes them before the directory goes (`$XDG_RUNTIME_DIR`, or `/tmp`).
* **The price of a start** that the router and the history use is 50 ms while the helper has no context, 2 ms while it has one, 250 ms without a helper.
* The patch itself is two hunks in `host_gpu.cpp` (that price in `hist_init`, the kept note in `hist_commit`, below). The rest is in patch 0158's overlay files.

## Decides: how much of the gain is left

Wall seconds of the programs in a sequence, turbo without a helper divided by the variant; 2 warm + 5 kept rounds, order rotated. `h<N>`: patch 0158's helper with an
idle time of N s. `c<N>`: idle 60 s, the context given back after N s. `auto`: started by the second program, context 2 s here (1 s in the final version). On the
branch before the merge of `r37-pr`. With [min, max]: `decides.md`.

| sequence | native | d0 | aa | h60 | h10 | h3 | h1 | c10 | c3 | c1 | c0 | auto |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loop:ATAX:10 | 0.79 | 0.40 | 0.99 | 1.70 (763) | - | - | - | - | - | 1.69 (254) | 1.59 (4) | 1.56 (510) |
| loop:silu:10 | 0.82 | 1.00 | 1.00 | 2.65 (765) | - | - | - | - | - | 2.56 (258) | 1.51 (9) | 2.15 (512) |
| loop:bilateral:10 | 0.90 | 1.01 | 1.00 | 2.73 (763) | - | - | - | - | - | 2.45 (254) | 1.49 (4) | 2.08 (513) |
| loop:GEMM:10 | 0.71 | 0.97 | 0.99 | 1.43 (759) | - | - | - | - | - | 1.43 (252) | 1.29 (4) | 1.36 (508) |
| suite | 0.83 | 0.84 | 0.99 | 1.29 (814) | - | - | - | - | - | 1.24 (281) | 1.19 (10) | 1.23 (550) |
| build:5 | 0.86 | 0.96 | 0.99 | 2.76 (2075) | - | 2.77 | - | - | 2.76 | - | 2.02 (18) | 1.94 (1499) |
| gap:0.5 | - | - | 1.00 | 1.63 (1364) | 1.62 | 1.63 | 1.62 | 1.60 | 1.64 | 1.64 (873) | 1.46 (23) | 1.44 (997) |
| gap:2 | - | - | 1.02 | 1.67 (3253) | 1.65 | 1.66 | 1.08 | 1.67 | 1.68 | 1.50 (1518) | 1.48 (18) | 1.28 (2498) |
| **geomean** | 0.82 of 6 | 0.82 of 6 | 1.00 | 1.90 | 1.64 of 2 | 1.96 of 3 | 1.32 of 2 | 1.64 of 2 | 1.97 of 3 | 1.73 of 7 | 1.49 | 1.60 |

In brackets: MiB x s.

MiB x s: card memory held while no program ran, summed over the sequence and the 3 s after it (h60 goes on for another 57 s: 250 MiB x 60 s = 15000 more).

* **Idle time.** 60, 10 and 3 s are the same as long as the next program comes in time. A shorter life of the whole helper is the wrong knob: with 1 s and programs
  2 s apart, 1.08x is left. Giving only the context back keeps 1.48x to 1.50x there.
* **Giving the context back at once** (c0) keeps 1.19x to 1.59x, geomean 1.49x against 1.90x over all sequences, for 0.02 to 0.1 s of card memory.
* **Waiting 1 s** (c1) gives a shell loop and a test suite nearly all of the gain, and costs one second of 250 MiB after the last program.
* **Starting for the second short program** costs one more program at the full price: the helper serves from the third program on (from the fourth when they follow each
  other without a gap, because the helper is still starting), instead of the second (third). Ten programs in a loop keep most of the gain, two or three hardly any.
* **Chosen**: both, with 1 s. The 2 s measured here bought nothing over 1 s in a loop and held twice the memory.

## Three defects found on the way

* **A run through the helper spoiled the program's history** (also in round 36's version). The history notes when a program is shorter in the simulator than the driver's
  start, and holds it there. A run with a helper waiting cleared that note (its card path is dearer, its start free), and every later run *without* a helper started the driver
  again: pathfinder 1.03 to 1.05 s instead of 0.95 s, 4% on a loop of five. Such a run now leaves the note as it was. This holds for `VGPU_HOST_GPU_HELPER=1` too.
* **A helper with libraries lost idle time with every program**: the new process was told what was left of its idle time as if it were all of it.
  With 8 s it was gone after the fourth program.
* **A helper without a context made the router forget everything.** `parse_table2` drops the whole table, every program's record, when one line has a negative number. A program
  that waited for the driver, or for the helper's new context, and then ran its launches in the simulator wrote a negative steady time. That happened now and then in the
  samples and in `build:5`, and the programs were tried anew each time: the 48 samples took 13.8 s instead of 10.8 s, **0.78x** (`samples-before-router-fix.jsonl`). The value is
  now held at 0 where it is written (`host_gpu_r28_route2.hpp`), and the samples are at 1.19x. The defect is in the router of round 29; from the code it can also be met without a helper (not seen here).

All three have a unit test.

## The final version

`def` is the merged tree with nothing set (`VGPU_HOST_GPU_HELPER_AUTO` in the list of defaults). `off`, `aa`: `VGPU_HOST_GPU_HELPER=0`, twice. `d0`: `VGPU_HOST_GPU_DEFAULTS=0`.

`off` divided by the variant, 2 warm + 5 kept rounds, order rotated, in brackets MiB x s as above. With [min, max]: `final.md`. `build:5` and `samples` ran on f856bdef5, the others on 2076352ec, before the router fix
below; the case it is about does not occur in their logs.

Realistic sequences (`samples`: the 48 CUDA Samples that end within 2 s in the simulator, one after another):

| sequence | native | d0 | aa | h60 | def |
|---|---|---|---|---|---|
| loop:ATAX:10 | 0.79 | 0.40 | 1.00 | 1.71 (764) | 1.57 (255) |
| loop:silu:10 | 0.82 | 1.01 | 1.00 | 2.66 (764) | 2.16 (256) |
| loop:bilateral:10 | 0.89 | 1.00 | 0.99 | 2.73 (762) | 2.08 (261) |
| loop:GEMM:10 | 0.71 | 0.98 | 1.00 | 1.45 (761) | 1.38 (254) |
| suite | 0.82 | 0.83 | 1.00 | 1.32 (814) | 1.26 (282) |
| gap:0.5 | 0.82 | 0.71 | 1.01 | 1.66 (1369) | 1.45 (746) |
| gap:2 | 0.81 | 0.70 | 0.99 | 1.63 (3248) | 1.33 (1270) |
| build:5 | 0.87 | 0.96 | 1.00 | 2.79 (2083) | 1.65 (1015) |
| samples | 0.57 | 0.65 | 1.01 | 1.20 (761) | 1.19 (263) |
| **geomean** | 0.78 | 0.77 | 1.00 | 1.82 | 1.53 |

The eleven programs of round 36, five in a row:

| sequence | native | d0 | aa | h60 | def |
|---|---|---|---|---|---|
| loop:2DCONV:5 | 0.83 | 0.96 | 1.00 | 1.08 (761) | 1.06 (255) |
| loop:3DCONV:5 | 0.76 | 0.94 | 1.00 | 1.16 (759) | 1.12 (256) |
| loop:ATAX:5 | 0.78 | 0.40 | 1.00 | 1.54 (760) | 1.32 (257) |
| loop:BICG:5 | 0.57 | 1.01 | 1.00 | 1.00 (0) | 1.00 (0) |
| loop:MVT:5 | 0.87 | 0.56 | 1.06 | 1.21 (762) | 1.17 (254) |
| loop:GEMM:5 | 0.72 | 0.98 | 1.00 | 1.33 (756) | 1.18 (255) |
| loop:GESUMMV:5 | 0.68 | 1.01 | 0.99 | 1.00 (0) | 1.00 (0) |
| loop:sc_gpu:5 | 0.92 | 0.98 | 1.00 | 1.18 (762) | 1.09 (258) |
| loop:pathfinder:5 | 0.79 | 0.84 | 0.99 | 1.01 (0) | 1.00 (0) |
| loop:bilateral:5 | 0.90 | 1.01 | 1.00 | 2.08 (759) | 1.42 (257) |
| loop:silu:5 | 0.82 | 1.01 | 1.00 | 2.02 (763) | 1.49 (257) |
| **geomean** | 0.78 | 0.85 | 1.00 | 1.28 | 1.16 |

One, two and three in a row:

| sequence | aa | h60 | def |
|---|---|---|---|
| loop:silu:1 | 0.98 | 1.10 (742) | 0.97 (0) |
| loop:silu:2 | 1.34 | 1.19 (760) | 1.05 (258) |
| loop:silu:3 | 1.01 | 1.57 (766) | 1.13 (0) |
| loop:GEMM:1 | 1.01 | 1.07 (746) | 1.02 (0) |
| loop:GEMM:2 | 0.98 | 1.10 (761) | 1.01 (260) |
| loop:GEMM:3 | 1.01 | 1.24 (762) | 1.06 (0) |
| **geomean** | 1.05 | 1.20 | 1.04 |

* No sequence is slower than `off` by more than the A/A control's own spread. **Single programs are**, with either helper: `radixSortThrust` 0.60 s instead of 0.51 s and
  `simpleIPC` 0.36 s instead of 0.31 s (medians of 5), and a few that take 15 to 25 ms lose 1 to 3 ms. With a helper waiting the router sends `radixSortThrust` to the card. (silu twice in a row shows 1.34 between two identical settings: its wall time jumps between
  0.19 and 0.25 s without any helper. Do not read anything into the rows of one and two programs.)
* BICG, GESUMMV and pathfinder stay in the simulator, which is faster for them than a driver start; the helper is not used and not started.
* One or two short programs gain nothing, and a program that runs alone starts no helper at all.
* One held second is not the whole of it in a sequence with gaps: with programs 0.5 or 2 s apart the context is held for up to 1 s after each of them.

### What it holds after the last program

`idle.sh` (`idle.txt`), after four runs of ATAX:

| | round 36's helper | **the default candidate** |
|---|---|---|
| card memory | 250 MiB for 60.1 s | **250 MiB for 1.02 s, then 0** (3 MiB on the card as a whole while the driver is open) |
| host memory (PSS) | 113 MB for 60 s | 118 MB for 1 s, then **30.5 MB**, to 60.1 s |
| CPU while idle | 10 ms in 40 s | 50 ms in the first seconds (mostly the release), then under 10 ms in 40 s |
| power | 56.5 W | 56.3-56.4 W |
| left behind | nothing but two small files | the same, and one more (`.seen`) |

## When things go wrong, on the card

`cases.py` (`fcases.jsonl`, `fcases2.jsonl`, on the last tree `last-cases*.jsonl`) and round 36's `faults.py` (`faults-*.jsonl`). Every program: exit 0 and the text of a run without a helper.

| case | result |
|---|---|
| 2, 4 and 8 programs at once, 5 times each | one is served, the others start their own driver; never more than one helper |
| **another process takes the card's whole memory** while a helper idles, 20 tries | it gets 22321 MiB, as with no helper, also when it comes 0 or 100 ms after the last program, and at its first try. With patch 0158's helper: 22068 MiB, 253 less. The next program is served again |
| the card full when a program comes for the helper | the helper gets no context, the program starts its own driver; the helper serves the next one |
| a second user (`nobody`) | has a helper of its own in its own directory; the first user's directory is refused (`no_dir`) and the program runs without one |
| a container | a helper starts inside for the second program and ends with the container: `docker run` returns no later than without (2.5 s, 3 of 3 with and without `--init`), `docker stop` after `docker exec` runs takes 0.2 s |
| a container where nothing can be written, so no socket | runs as without a helper |
| a container on a host with a helper | does not see it; with the host's directory mounted it is served by it |
| no directory for the helper | runs as without a helper |
| helper killed (SIGKILL) at a random time, also while it makes a context; 480 runs of 6 programs (context 0 s: 120, 1 s: 360) on four trees, the last 8938a0a0b | 480 right texts, exit 0. 190 kills fell within a session; in 14 launches were run again from the copy |
| program killed, 24 | the next one is served; nothing left on the card |
| a helper with the card's cuBLAS, context given back after 0 or 1 s | 0 MiB in between, the same product every time (`libs.txt`) |

## Proofs

All after merging `origin/r37-pr`, with the switch in both default lists, on the A10G. Two trees: **P** = 8938a0a0b (`r37-pr` e783139b3) and **H** = 9fd1bfb3c
(`r37-pr` a4f5acd8a, with patches 0197 and 0205). **The branch's head has one more merge of `r37-pr` on top of H, with
patches 0202, 0203 and 0211 of other parts. That head applies, and passes `check.sh` and `turbo-lint.sh`, but was not built or run here: the rig's time was up.**

| proof | result |
|---|---|
| unit tests | 211 of 211 on P and on H |
| stand-in suites | 23 of 23 on P and on H |
| the helper's unit test: plain, ASan + UBSan, TSan | 53 of 53 each, 0 reports, on P (the helper's files are the same in H) |
| 140-file proof against `origin/r37-pr`: nothing set, `DEFAULTS=0`, `HELPER=0` | 140 of 140 the same, all three, on P; on H with nothing set also (against the `r37-pr` of P) |
| cases and 120 kills of the section above, again | all right on P (`last-cases*.jsonl`, `last-faults.jsonl`) |
| tables once more, on this tree | on H, off / default: silu x 10 2.15x, `build:5` 1.65x, GEMM x 10 1.37x, A/A 1.00-1.01, native 0.71-0.88, `DEFAULTS=0` 0.96-1.01 (`last-head.md`). ATAX x 10 and the suite were not run again on H: the rig's time was up |
| `check.sh`, `turbo-lint.sh` | reproduces public resolved (615 files), ok |

An earlier TSan run reported a thread leak: the thread that pins the staging was not joined before the helper went on as a new process. It is now.

## Recommendation

**Default: yes, `VGPU_HOST_GPU_HELPER_AUTO`** (not in the lists yet: a process that outlives the program is the
owner's call. The commit that took it out makes it a default when reverted; everything below was measured with it on). The objection was 250 MiB for 60 s. What remains:

| | after a program that ran alone | after the last of two or more short programs (60 s or less apart) |
|---|---|---|
| card memory | nothing | 250 MiB for 1.0 s, less when another process comes to the card; then 0 (3 MiB of the driver's on the card as a whole, to 60 s) |
| host memory | nothing | 118 MB for 1 s, then 30.5 MB, to 60 s |
| processes | nothing | one, `vgpu __turbo-helper`, for 60 s |

It keeps 1.53x of 1.82x on the realistic sequences above (the samples: 1.19x of 1.20x), and 1.16x of 1.28x on five in a row.

What speaks against it, for whoever decides:

* The two samples above that get slower.
* A process outlives the user's program. That surprises people who look at `ps`, and job systems that wait for every process (not tested, below).
* `nvidia-smi` lists 250 MiB for 1 s after a program, and a tool that samples the card's memory right after one sees it.
* For the last second of a test suite the memory is not free. A process that asks for all of it gets it; one that only *reads* the free memory without starting
  CUDA (NVML) may read 250 MiB too little.
* The helper with the card's libraries (`VGPU_HOST_GPU_HELPER_LIBS`) is not part of the default and stays off.

If a second of card memory is still too much: `VGPU_HOST_GPU_HELPER_CARD_S=0` gives the context back at once and keeps 1.49x of 1.90x (measured without the start rule).

## Not tested

* The ten CUDA Samples of more than 2 s with the final version, and gaps of 5 and 15 s between programs (dropped for time).
* Other cards and drivers. Whether a driver-only process holds no card memory there is inferred from this one card.
* Persistence mode off. There a driver-only helper keeps the card initialised for its 60 s, which it also does today.
* A GPU reset or a driver unload while a driver-only helper lives: expected to be refused for up to 60 s, as with any process that has the driver open. Inferred.
* MPS, MIG, batch systems that wait for or kill what a job leaves behind (Slurm, Kubernetes), and machines with several cards (the helper does nothing there by design).
* More than one user at the same moment beyond the one case above.
