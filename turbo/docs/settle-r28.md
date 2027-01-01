# What comes back before a library call on the card (round 28 part W, patch 0079)

Branch `r28-settle` (off `r28-libs2` 10424076 with `r28-base` ad88f02f merged), patch `turbo/patches/0079-settle.patch` on top of 0073 plus new files
under `turbo/files/`. Switch `VGPU_HOST_GPU_SETTLE2` (default **off**).

Sections 1 to 3 were written before a rig was available (the numbers quoted in section 1 are part Q's, from an A10G); sections 4 to 7 are measured,
on an L4 rig, and compare only among themselves.

## 1. The cost

A library shim's call that goes to the card's own library (`lib_call`, patch 0061: cuBLAS and cuBLASLt; `r28libs2_call`, patch 0073: cuDNN, cuFFT,
cuSOLVER, cuSPARSE) starts like this when the card alone holds any memory (`card_resident_count > 0`):

    settle();               // queued launches end
    reset_for_simulator();  // every chunk only the card holds is pulled; every chunk the card holds a copy of is write-watched and kept

Then the call's read regions are pushed (only chunks that are not kept), the library runs, and the written regions are pulled into the simulator's
memory at once. The rest of the function works on the keep marks alone, which is why everything is first made the simulator's.

Under today's default policy PyTorch's own kernels run on the card, and a launch on the card leaves every tracked chunk the card's alone (unless its
module records its stores). So a library call between two such launches pulls all the program's device memory, and the next launch pushes the call's
result back. Part Q measured it (turbo/docs/libs2-r28.md, A10G): `cholesky` 14.1 ms a call with the card default, 18.6 ms with `VGPU_HOST_GPU_LIBS2=1`,
the factorization itself 0.5 ms; 263.2 MiB came back in a 5-call run against 135.4 MiB with the solver family off.

## 2. What the switch changes

With `VGPU_HOST_GPU_SETTLE2=1`, a call that arrives while the card alone holds memory moves nothing it does not have to
(`turbo/files/include/vgpu/host_gpu_r28_settle.hpp`; chunks are the residency's 64 KiB):

| part of the call | before | with the switch |
|---|---|---|
| memory the call does not name | pulled if only the card holds it | left where it is |
| a chunk of a read region the card holds (alone or shared) | pulled if the card's alone, then kept | used where it is |
| a chunk of a read region only the simulator holds | pushed, kept | the same |
| the written regions | pulled into the simulator's memory after the call | stay on the card: their chunks are the card's alone; the gate pulls a chunk when the simulator next reads it |
| a chunk of a written region the call does not wholly overwrite (the region's first or last chunk, a matrix with gaps between its columns) that only the simulator holds | not needed (the result came back) | pushed first, because the whole chunk is the card's afterwards |
| an operand that is read and written (in place: `potrf`, `getrf`, an in-place transform) and that only the card holds | the simulator had its copy | copied aside on the card before the call (`cuMemcpyDtoD`) and copied back if the library refuses the call; `VGPU_HOST_GPU_SETTLE2_SNAP=0`, or no card memory for the copy: pulled first instead |
| the call then goes to the simulator (the measured rule answers "host", or a refusal) | everything had come back | the card-only chunks of the call's read regions are pulled in one pass; the host path's writes go through the gate as any write does |
| the verify switches (`VGPU_HOST_GPU_LIBS_VERIFY`, `VGPU_HOST_GPU_LIBS2_VERIFY`) | everything had come back | every region of the call is pulled first; the written chunks are the simulator's alone afterwards (the simulator's result is the program's) |
| nothing on the card when the call comes (`card_resident_count == 0`) | no settle | unchanged: the call is exactly the call before the patch (result pulled at once) |

The cases the brief names:

- **Aliasing operands.** Two read regions that overlap: a chunk is pushed once (the second region finds it kept). A result that is exactly an
  operand, given as two regions (the one form `lib_regions_clash` lets through) or as one region marked read and written: treated as in place. A read
  region and a written region that share a chunk but no byte: the chunk is pushed for the read, written in part by the card and is the card's after.
- **An operand that spans allocations.** `lib_call` refuses such a call ("an operand is not inside one device allocation") as before. Nothing came
  back for it, so the host path's accesses meet the gate, which pulls the chunks it touches (this is what a host path already relies on for every
  call that is refused before the settle).
- **In-place routines.** The row above. The one copy of the input is never at risk: it is on the card twice during the call, or in the simulator.
- **A call the rule sends to the simulator.** The row above: its read regions' card-only chunks, one pass, nothing else.
- **A failure on the card** (a copy or the wait fails: the context is gone). Before, nothing was the card's alone at that point and the process went
  on with the mode off. With the switch on, chunks may be the card's alone: the process ends with an error, as it does when a launch of the
  program's fails on the card with such data (`gemm_card_held`, `Impl::launch`). With none, every chunk is the simulator's again and it goes on.

Not changed: `card_gemm` (patch 0029's own product kernel, also where 0061 sends a new shape while the library warms) and `card_op` (0034) keep their
own whole settle; the router's step-aside under the card-first policy (`r27_libs_step_aside`: with `VGPU_HOST_GPU_ALL` or the router's card policy
the library calls are not made at all while the card holds memory) is as it was. Both are candidates once the measurement says where the time is.

### The hooks

The rule and the protocol are in the header, written against an `Ops` interface; `turbo/files/src/runtime/host_gpu_r28_settle_members.inc` gives it
the runtime's tracked memory. The patch itself, in each of the two call paths: `r28settle_enter(...)` in place of the two lines above (with the
switch off it is those two lines); `r28settle_held(...)` in place of `state == Keep::kKept` in the preflight and in the push; `r28settle_pre_run(...)`
before the library runs; `r28settle_stays(...)` at the top of the pull loop; and `r28settle_begin()` / `r28settle_exit(...)` around the call in
`Runtime::lib_call` / `Runtime::lib2_call`. `VGPU_HOST_GPU_SETTLE2_STAT=1` prints the `host_gpu_settle` counters with the switch off too.

## 3. The measurement plan

Step 0 (the base, before anything else): build `r28-settle` on the rig, the workflow's unit tests (`scripts/r28-settle/unit.sh`), the stand-in suites
(`scripts/r28-settle/stubs.sh`, with the new `run_host_gpu_r28_settle_stub.sh`), `turbo/tools/check.sh`, and the 140-file proof against the base
build (`scripts/r28-settle/prove.sh`).

The "decides" measurement, with the switch off (`scripts/r28-settle/decide.sh`, table by `decide_table.py`): for `cholesky`, `solve`, `lu`,
`resnet50`, `unet` (card default and `VGPU_HOST_GPU_LIBS2=1`) and `lib-gemm_bf16_small`, `_32`, `_256` (card default), per library call: the bytes
the settle brought back, the bytes the call's operands span and how much of that only the card held, the settle's time against the call's.

What it decides: if the settle is a small share of the call on every row, the idea cannot pay and the work stops here. A prediction from reading the
code, **not measured**: the `lib-gemm_*` proxies make no launch of their own, so the card never holds memory alone when their calls come and the
settle never runs for them (`held_calls=0`); if so, J's `gemm_bf16_small` regression is not the settle (part D's document attributes it to the
library's warm and the old path) and the switch cannot change those rows.

The A/B (`scripts/r28-settle/ab.sh`, `table.py`): 5 alternating rounds after a warm-up, pinned, `VGPU_HOST_GPU_ROUTE_DIR=off`, variants `card`,
`cards` (card + switch), `libs2`, `libs2b` (A/A), `settle` (libs2 + switch); the check pass compares outputs (`settle` against `libs2`, `cards`
against `card`) and runs both verify switches with the switch on. Done means: `cholesky` no slower than the card default, no row slower than the
switch off by more than 2%, the bytes table before and after.

## 4. Step 0

Rig: one g6.2xlarge (NVIDIA L4 24 GB, 8 vCPUs), CUDA 13.0, PyTorch 2.14.1+cu130, the `nvidia/a10g` profile simulated, every run pinned to vCPUs 0-7.
**Every number in this document is from this rig and compares only with other numbers here: not with part Q's A10G table.** The card-default
"before" rows were rerun here.

- Build of `r28-settle` and of its branch point (98c0eca8, `wbase`): both built; the new code compiled as written.
- Unit tests (the workflow's target list and `-R` expression): 82 of 82 passed, `test_turbo_r28_settle` among them.
- Stand-in suites: 7 of 7 passed (multi, stub, alt, vmm, warm_exit, r28_libs2, r28_settle). The new one first failed its own guard ("the program's
  launches did not reach the stand-in card", 4 of 6: the first launches stay in the simulator while the driver starts); the program now makes 8
  launches first, and the test then passed 5 runs of 5.
- `turbo/tools/check.sh`: passed (615 files).
- 140-file proof, `wbase` against `settle` (simple mode and turbo with no card): files=140 different=0 (`docs/settle-r28-data/prove.txt`).

## 5. The "decides" measurement

Switch off, one run a row, `VGPU_HOST_GPU_LOG=1` on (so the times are with logging). Raw: `docs/settle-r28-data/decide-off/`.

| case | variant | library calls | calls with the card holding memory | settled MiB, median call | operands MiB, median call | settle ms, median call | card call ms, median |
|---|---|---|---|---|---|---|---|
| cholesky | libs2 | 7 | 6 | 26.0 | 1.0 | 6.82 | 0.44 |
| solve | libs2 | 7 | 6 | 24.0 | 1.0 | 5.38 | 1.23 |
| lu | libs2 | 7 | 6 | 26.0 | 1.0 | 5.62 | 1.21 |
| resnet50 | card | 6 | 6 | 144.0 | 7.8 | 29.7 | 0.09 |
| resnet50 | libs2 | 546 | 6 | 144.0 | 7.8 | 29.8 | 0.34 |
| unet | card / libs2 | 246 / 546 | 0 | - | - | - | - |
| lib-gemm_bf16_small, _32, _256 | card | 401 each | 0 | - | - | - | - |

- `cholesky`: the settle brings back 26 times the bytes of the operands and takes about 15 times the call. The idea can pay here.
- `resnet50`: 6 of 546 calls come while the card holds memory; `unet`: none. The switch has little or nothing to change in the models.
- The three GEMM proxies: no call comes while the card holds memory (the prediction of section 3 holds). **The small-GEMM regression is not this
  settle and the switch cannot change those rows.**

## 6. The A/B, the bytes table, the errors

`scripts/r28-settle/ab.sh`: 5 alternating rounds after a warm-up round. `card`: card default; `libs2`: `VGPU_HOST_GPU_LIBS2=1`; `libs2b`: the same
again (A/A); `settle`: libs2 with the switch; `cards`: card default with the switch. Median call in ms, median of 5 rounds (range). Raw lines and all
tables (wall time, first call, bytes, check pass): `docs/settle-r28-data/ab/`.

| case | card | cards | libs2 | libs2b | settle | settle / libs2 | libs2b / libs2 (A/A) | cards / card | settle / card |
|---|---|---|---|---|---|---|---|---|---|
| cholesky | 11.4 (11.3-11.4) | 11.4 (11-11.6) | 14.9 (14.7-15.2) | 15 (14.9-15) | 7.41 (7.39-7.46) | 0.497 | 1.006 | 1.008 | 0.653 |
| solve | 17.8 (17.7-18) | 17.8 (17.6-17.9) | 9.65 (9.34-9.73) | 9.31 (9.21-9.34) | 8.97 (8.82-9.37) | 0.929 | 0.965 | 1.000 | 0.504 |
| lu | 15.8 (15.8-15.9) | 15.7 (15.5-16.1) | 7.03 (6.95-7.46) | 7.05 (6.97-7.12) | 6.51 (6.45-6.58) | 0.926 | 1.003 | 0.990 | 0.411 |
| svd | 66.3 (65.3-67.3) | 66.4 (65.6-68.6) | 7.87 (7.84-7.9) | 7.87 (7.84-7.89) | 7.86 (7.86-7.89) | 0.999 | 1.000 | 1.001 | 0.119 |
| eigh | 191 (185-199) | 192 (165-193) | 2.11 (2.1-2.13) | 2.11 (2.1-2.13) | 2.12 (2.1-2.14) | 1.004 | 0.997 | 1.005 | 0.011 |
| fft1d | 85.3 (84.7-85.8) | 85.3 (85.1-85.7) | 4.01 (3.99-4.09) | 4.03 (4.01-4.07) | 2.6 (2.6-2.62) | 0.648 | 1.007 | 1.000 | 0.030 |
| rfft2 | 21.4 (21.2-21.6) | 21.4 (21.3-21.7) | 1.15 (1.14-1.2) | 1.22 (1.16-1.24) | 1.17 (1.14-1.23) | 1.024 | 1.061 | 1.000 | 0.055 |
| conv3x3 | 10.2 (10.2-10.3) | 10.3 (10.1-10.3) | 1.33 (1.32-1.34) | 1.34 (1.32-1.34) | 0.176 (0.168-0.186) | 0.133 | 1.008 | 1.004 | 0.017 |
| conv1x1 | 9.35 (9.31-9.48) | 9.33 (9.28-9.5) | 0.319 (0.303-0.322) | 0.315 (0.311-0.32) | 0.317 (0.313-0.321) | 0.992 | 0.989 | 0.998 | 0.034 |
| bn_eval | 5.53 (5.47-5.73) | 5.57 (5.52-5.71) | 1.09 (1.01-1.11) | 1 (0.988-1.09) | 1.04 (0.993-1.14) | 0.953 | 0.918 | 1.007 | 0.188 |
| spmv | 3.36 (3.33-3.47) | 3.41 (3.33-3.5) | 0.229 (0.225-0.25) | 0.235 (0.226-0.268) | 0.0988 (0.096-0.102) | 0.431 | 1.023 | 1.014 | 0.029 |
| spmm_csr | 14.7 (13.9-15) | 14.8 (14.7-14.9) | 2.52 (2.45-3) | 2.55 (2.47-2.65) | 2.51 (2.49-2.68) | 0.996 | 1.010 | 1.008 | 0.171 |
| maxpool | 0.0901 (0.0833-0.1) | 0.0874 (0.0858-0.101) | 0.085 (0.0844-0.0862) | 0.0841 (0.082-0.0997) | 0.0861 (0.0831-0.0922) | 1.013 | 0.989 | 0.970 | 0.956 |
| qr | 3.68 (3.6-3.72) | 3.68 (3.61-3.73) | 3.7 (3.59-3.75) | 3.72 (3.56-3.8) | 3.68 (3.68-3.81) | 0.996 | 1.005 | 1.002 | 1.002 |
| resnet50 | 482 (479-486) | 480 (475-482) | 132 (129-134) | 130 (128-132) | 131 (128-132) | 0.994 | 0.988 | 0.995 | 0.272 |
| unet | 619 (616-621) | 617 (615-618) | 300 (299-303) | 296 (296-302) | 300 (295-302) | 1.002 | 0.988 | 0.996 | 0.485 |
| unet_f16 | 554 (550-556) | 554 (552-558) | 270 (270-272) | 273 (271-274) | 272 (270-274) | 1.007 | 1.010 | 1.000 | 0.491 |

| library proxy | card | cardb (A/A) | cards | cards / card | cardb / card (A/A) |
|---|---|---|---|---|---|
| lib-gemm_bf16_small | 0.0462 (0.0438-0.0584) | 0.0446 (0.0438-0.0531) | 0.0442 (0.0438-0.0462) | 0.957 | 0.965 |
| lib-gemm_bf16_32 | 0.134 (0.131-0.864) | 0.864 (0.135-0.874) | 0.133 (0.122-0.868) | 0.993 | 6.431 |
| lib-gemm_bf16_256 | 0.465 (0.464-0.466) | 0.466 (0.465-0.468) | 0.467 (0.462-0.474) | 1.005 | 1.003 |
| lib-sgemm_512 | 0.253 (0.253-0.254) | 0.254 (0.254-0.257) | 0.255 (0.253-0.257) | 1.006 | 1.003 |
| lib-lt_bias_bf16 | 0.122 (0.121-0.123) | 0.123 (0.122-0.126) | 0.122 (0.121-0.125) | 1.001 | 1.006 |

- **`cholesky`: 14.9 ms with libs2, 7.41 ms with the switch, against 11.4 ms for the card default** (0.497 of libs2, 0.653 of the card default).
- Other rows that gain: `conv3x3` 0.133, `spmv` 0.431, `fft1d` 0.648, `lu` 0.926, `solve` 0.929 of libs2.
- No row is slower than the switch off by more than 2% outside its A/A control: the largest ratio is `rfft2` 1.024, whose A/A is 1.061 and where
  no call came while the card held memory (the two variants ran the same code). `lib-gemm_bf16_32` has two speeds from run to run (range
  0.131-0.864 ms in every variant; A/A 6.4): the switch does not enter into it.
- Process wall time: every `settle / libs2` and `cards / card` ratio is between 0.973 and 1.018 (the runs are 2 to 6 s, mostly start-up).

Bytes of one run per variant (the whole table is in `table.md`):

| case | variant | calls with the card holding memory | settled before the calls, MiB | operands, MiB | stayed on the card, MiB | copied aside, MiB | pulled in the whole run, MiB | pushed in the whole run, MiB |
|---|---|---|---|---|---|---|---|---|
| cholesky | libs2 | 6 | 154.1 | 6.0 | 0 | 0 | 316.2 | 32.8 |
| cholesky | settle | 6 | 0 | 6.0 | 6.0 | 6.0 | 156.1 | 26.4 |
| solve | libs2 | 6 | 144.1 | 6.0 | 0 | 0 | 150.1 | 29.8 |
| solve | settle | 6 | 0 | 6.0 | 6.0 | 6.0 | 144.1 | 24.8 |
| lu | libs2 | 6 | 154.1 | 6.0 | 0 | 0 | 162.1 | 32.4 |
| lu | settle | 6 | 0 | 6.0 | 6.0 | 6.0 | 156.1 | 26.4 |
| fft1d | libs2 | 1 | 20.0 | 16.0 | 0 | 0 | 84.0 | 64.0 |
| fft1d | settle | 6 | 0 | 96.0 | 48.0 | 0 | 16.0 | 48.0 |
| conv3x3 | libs2 | 5 | 18.0 | 8.4 | 0 | 0 | 24.2 | 27.3 |
| conv3x3 | settle | 5 | 0 | 8.4 | 3.8 | 0 | 2.3 | 23.3 |
| spmv | libs2 | 1 | 37.6 | 13.0 | 0 | 0 | 40.8 | 41.4 |
| spmv | settle | 6 | 0 | 77.8 | 2.3 | 0 | 0.9 | 40.4 |
| resnet50 | card | 6 | 864.1 | 47.0 | 0 | 0 | 864.1 | 236.8 |
| resnet50 | cards | 6 | 0 | 47.0 | 0.0 | 0 | 833.4 | 245.7 |
| resnet50 | libs2 | 6 | 864.1 | 47.0 | 0 | 0 | 1357.3 | 630.3 |
| resnet50 | settle | 16 | 0 | 96.0 | 30.6 | 0 | 1326.7 | 622.6 |

(In `resnet50` with the switch 15.75 MiB were pulled for calls that went to the host. `unet`, `unet_f16`, `svd`, `eigh`, `rfft2`, `conv1x1`,
`bn_eval`, `spmm_csr`, `maxpool`, `qr` and the five library proxies had no call while the card held memory: their bytes are the same in both.)

Errors. The output of every case with the switch on is the output with it off to the bit: `libs2` against `settle` and `card` against `cards`,
17 cases each, differing=0; the five library proxies have the same output hash. With the verify switches on and the switch on (each card call
against the simulator's result of the same call) every run passed and every line reports wrong=0; the per-row figures are in
`docs/settle-r28-data/ab/check.txt` (they are the card library's differences from the simulator, which the switch does not change; `svd` and `eigh`
report large element differences there with wrong=0; why was not looked into here).

## 7. Proofs

140 files, different=0 (section 4); stand-in suites 7 of 7; unit tests 82 of 82; `check.sh` passed.

**Recommended default: keep `VGPU_HOST_GPU_SETTLE2` off for this round, and turn it on together with `VGPU_HOST_GPU_LIBS2`** when that family
switch becomes a default: on this rig it removes the `cholesky` regression and loses nothing measurable. It was measured on one card and on
micro cases and two small models only.

## 8. Tests in the patch

- `tests/unit/test_turbo_r28_settle.cpp` (in the workflow's unit target list and `-R` expression): the header's protocol run against a model of the
  two memories (per chunk: the simulator's bytes, the card's bytes, the holder, the keep mark; the gate; a launch on the card; the old whole settle),
  every scenario compared byte for byte with one plain memory and the model's invariants checked after every step: operands the card holds (nothing
  moves, the bystander stays the card's), partly written chunks, gaps between columns, in-place with the copy aside / pulled / no card memory, each
  under success, a library that fails after writing, the rule's host answer and verify; aliasing; an operand across two allocations; nothing on the
  card; and 40 random programs of 60 steps with the switch on and off.
- `nvidia/tests/e2e/run_host_gpu_r28_settle_stub.sh` (in the workflow's stand-in job): the runtime's side with the stand-in driver and 0073's
  stand-in cuFFT, a program that makes launches of its own around an out-of-place and an in-place transform: the switch off (everything comes back,
  counted), on (the same output, nothing comes back for the calls, the results stay, the in-place operand copied aside), `SNAP=0`, verify, a library
  that fails after writing (the host computes from the operand as it was), exact mode.

## 9. Not tested, not done

- One card (L4) with the a10g profile simulated; no A10G run, no native (no-simulator) column.
- No large model: ResNet-50 and a small UNet only, where few or no calls come while the card holds memory. No Ollama, no LLM workload.
- A context that dies during a narrowed call (the process ends with an error) was not exercised on a card or in the stand-in test.
- An operand across two allocations, aliasing and regions with gaps are covered by the unit test's model only, not by a program on a card.
- `card_gemm` (0029) and `card_op` (0034) keep their whole settle, and the card-first policy's step-aside is unchanged: not attempted.
- The small-GEMM regression is not addressed: the measurement shows it is not this settle.
- The decides table is one run a row with logging on.
