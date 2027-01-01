# The stand-in suites' intermittent failures (round 36 part K)

`stub` and `amd-stub`, two of the no-card suites CI runs (`turbo/docs/testing-and-ci.md`), failed now and then on unmodified main. Nine places failed.
All nine are test assumptions: eight about time, one about the length of a printed number. No race was found in the turbo code, and none of it was changed for this
(patch 0173, section 7, is a separate change of two exit lines).
The fixes are `turbo/patches/0160-stubflake.patch` (test files only) and five lines of `turbo/files/tools/amdcard-r33/run_stub.sh`.

## 1. Result

Host: c7i.4xlarge (16 vCPU, no card), main at 5b92e55dc. A loop is the step's text cut out of the suite (`scripts/r36-stubflake/mkloop.py`), 12 workers at
once. "Load" is that many C++ compilers running beside it; "nice" is the loops' own priority, which starves them.
Some loops ran beside others, so the load was often higher than its label (the load average was 16 to 118); no run was alone on purpose except the idle ones.

| Step | Main, failed / loops | Fixed, failed / loops |
|---|---|---|
| `stub` 129 (`COLD_WAIT=0`) | 127/204 idle; 110/204 load 16; 128/204 load 32; 119/204 load 32, 1 thread; 121/204 load 32, 16 threads | 0/504 load 32 |
| `stub` 75 (b) (never wait) | 123/204 load 32 | the same loops |
| `stub` 78 (router) | 0/204 idle; 0/204 load 16; 15/204 load 16, nice 19 | 0/504 load 16; 0/504 load 48, nice 19 |
| `stub` 78, start forced 0.7 s longer in run 2 | 10/10 | 0/10 |
| `stub` 19 (a short launch stays) | 204/204 load 32; 202/204 load 16 | 0/504 load 32 |
| `stub` 24 (the card holds the memory) | 20/204 load 0; 203/204 load 32 | 0/504 load 32 |
| `stub` 37 (many short launches) | 19/208 load 32 | 0/504 load 32 |
| `stub` 38 (a block stopped at the limit) | 24/208 load 32 | 0/504 load 32 |
| `amd-stub`, torn record | 18/208; 20/204 load 16, nice 10 | 0/504 load 16, nice 10 |
| `amd-stub`, rows that must not start the card | 0/208; 204/204 load 16, nice 10 | the same loops |

Whole suites on the fixed tree: the `stub` suite under load 32, 0 of 8 failed (main 2 of 4). All 17 stand-in suites, 5 rounds, 0 failed.

## 2. Causes

**Step 129.** The step wants one card launch logged while the second compile runs. The compile runs on a worker thread. The program queued it and launched
twice at once, and both launches were over before the worker had entered the driver. A failed run's call log:

```
cuLaunchKernel      <- tiny, the first of the last two
cuLaunchKernel      <- tiny, the second
sync on 0
module_load on 0    <- the second compile begins
cuModuleLoadData
```

The runtime did what `COLD_WAIT=0 COLD_HOLD=0` asks: nobody waited. The test took "queued" for "running". The number of threads does not matter.

**Step 75 (b).** The same assumption from the other side. The program ends after three short launches. If the worker has not taken the compile by then,
`Compiler::finish` drops it, as its comment says it should. The step expected the compile to have been started.

**Step 78.** Its second run is a trial of the card, which the router ends when the card's one-time cost is more than the whole reference run (and more than 1 s).
The stand-in's driver start sleeps 2 s. The trial waits for it, so its one-time cost is 2.00 s. The reference is the run before, which waits for the same 2 s at its
exit. The two differ by about 10 ms, so a trial held up a little longer ends:

```
host_gpu_route2: on=1 plan=trial policy=card ref=default ... pure=0 ended=1 end_by_s=2.720 wall_s=3.989 ... onetime_s=2.720
```

`scripts/r36-stubflake/cause78.sh` makes the start 0.7 s longer in the second run only; main then fails every time with this line. The rule is right (a trial
whose loads alone cost more than the reference should end) and has its own unit test (`test_turbo_route2_r28.cpp`). The later messages of the same step
(the cpu trial did not end) follow from it: the ended trial leaves no price for the card.

**Steps 19, 24, 37 and 38.** Each checks a decision the runtime makes from the simulator's measured time, with a number that a slow host moves over the line.

- 19: a short launch must not start the driver. The runtime also starts it once the simulator has spent the driver's price, 0.25 s, on such launches. On a slow host
  two launches of `big` spend that ("0.257 s of eligible launches simulated so far, 2 of this kernel").
- 24: six of eight launches must go to the card. A first launch of 0.25 s or more is trusted by itself (`kOneSampleMinSeconds`), so the driver starts one launch
  earlier, and a later launch goes back to the simulator for the second measurement. In the kept logs every run whose first launch was under 0.25 s sent 6 and
  every run over it sent 5.
- 37: the driver's price is set to 100 times the shortest launch of an earlier run, which leaves a factor of 2 before the start comes too early. The failures had an
  estimate of 2.0 times that launch or more.
- 38: a block is stopped after 15 ms, and what it did is run again and timed. The launch is sent if that takes at least 10.4 ms. A copy that loses the processor in
  its first run does less before the limit. Also, the length of the block was set from elapsed time, so after a slow calibration run the block ended before the limit.

**`amd-stub`, "rtorn read a torn record".** The test made its torn record with `head -c 40`. The record is a 23-byte header, then `start <seconds>`, then one line per kernel shape.
When the measured start prints as 10 characters instead of 11 (its last nanosecond digit is 0), byte 40 is the end of the `start` line. What is left is a
whole, valid record with no shapes, and the reader takes it:

| Byte where the `start` line ends | Loops | Failed |
|---|---|---|
| 41 | 190 | 0 |
| 40 | 18 | 18 |

**`amd-stub`, rows that must not start the card** (`amddef`, `gate`, `rnoroute`, `rtorn`). They expect the size gate to keep every small launch. The gate weighs the
simulator's measured time against the card's start, 0.25 s by default. On a starved host the same launches measure long enough to repay it:

```
rnoroute ... launches_card=4 launches_sim=11 kept={gate:11} ... gate=1 kept_s=0.626
```

The gate did its job; the checksum was right in every run.

**Could a real reader see a half-written record?** From the code, no: `route_save` writes `<file>.tmp.<pid>`, checks the write and the close, and renames it over the
record, so a reader opens the old file or the new one. `route_parse` refuses a file cut inside a line. A file cut exactly at a line end is read with the shapes
it still has. That needs something other than this writer to cut it, and costs at most a worse choice of side, since the record never changes a result.

## 3. Fixes

No timeout was raised and nothing is retried.

- **129.** Each side waits for the other's event. The stand-in driver's new `STUB_PTX_HOLD=2` makes the second compile last until a launch has come. The program
  (`FIT_WAIT_LOG`) launches again only once the driver's log says that compile has begun. If a launch wrongly waited for the compile, the hold would expire after
  30 s and the step would fail, so it still tests what it did.
- **75 (b) and (f).** The compile lasts until the program says its launches are over (`STUB_PTX_RELEASE`), which it does once the compile has begun, and 1.5 s more.
  The exit still has to wait for it.
- **78.** The runs that check the plans and the record switch the trial's time bounds off. The runs that check the end of a trial set the bounds to zero against a
  reference edited to nothing, as before.
- **19.** The start costs 1,000 s, which no measured time repays.
- **24.** The program's launch does a 16th of the work (4 rounds instead of 64), far under 0.25 s.
- **37.** The price is 40 times the shortest launch and `VGPU_HOST_GPU_START_LAUNCHES=0.01`. The start comes too early only at 80 times that launch and too late only
  under a 5th of it. (With 5 the room was 8 times, and 1 of 504 loops still failed, at 8.04 times.)
- **38.** No price for the start, as in the other runs that must send. The block's length is set from processor time.
- **Torn record.** Part O (`turbo/docs/amdwatch-r36.md`) found the same cause and cuts at 30 bytes, inside the `start` line. That version is kept. An earlier version of
  this branch cut 5 bytes before the end: 0/504 failed (6 to 8 workers, beside other loops).
- **Rows that must not start the card.** They run with a start cost of 100,000 s. A record read by mistake would still send launches, because a record brings its own
  start time. What these rows no longer show is that the default 0.25 s keeps these launches, which depends on the host.

## 4. The whole suite under load, and what still depends on time

| Whole `stub` suite, 4 copies at once | Suites | Failed | Failing steps |
|---|---|---|---|
| Main, load 32 | 4 | 2 | 129 (2 suites), 75 (b) (1) |
| Main, load 32 and the `amd-stub` loops beside it | 4 | 4 | 129, 75 (b), 19, 24, 37, 38 |
| Steps 75, 78 and 129 fixed, load 32 | 8 | 2 | 38 |
| All fixed (step 37 with `START_LAUNCHES=5`), load 32 | 8 | 0 | none |

Steps 37 and 38 are still decided by measured time, with room of 5 and 80 times (37) and any stopped block enough (38). Other steps of the kind (sampling, the start's
price) did not fail here; a slower host may still find one.

## 5. Discarded runs

A first set of loaded runs is not used: the jobs together took the host's memory, the kernel killed a compiler, and the simulator refused allocations ("below the
reserve of 1892 MB"). 31 of 504 loops of the fixed step 129 failed in that set; the error log of each of the 31 has that refusal. The load was made
lighter on memory, and the later loops record the lowest free memory (20 GB; 8.9 GB in the whole-suite runs).

## 6. Proofs

- All 17 stand-in suites: 3 rounds on this branch before patch 0173 and before the fixes of steps 19, 24, 37 and 38, 2 rounds on the merged tree with all of them;
  0 failed. `stub` and `amd-stub` once more with the final step 37: both ok.
- Merged again with `r36-pr2` at 367320517: 17 of 18 suites ok. `eventtime` fails: that commit turned `VGPU_HOST_GPU_EVENTTIME` on by default, and the suite still
  expects "the switch unset" to be off. Nothing of this branch is involved, and it was left as it is. Unit tests 175 of 175; the card-less program prints no `host_gpu` line.
- Turbo unit tests: 174 of 174 on the merged tree.
- 140-file comparison, 5b92e55dc against the merged tree before that last merge: 140 files, 0 different, with the switches unset and with `VGPU_HOST_GPU_DEFAULTS=0`.
- The loops used the engine of main (first part) or of `r36-pr2` at 0409a9019; the tests, not the engine, differ between "main" and "fixed".

- `apply.sh` applies every patch; `check.sh` 615 files; `turbo-lint` ok.

## 7. The two exit lines on a machine with no card (patch 0173)

A turbo run on a machine with no card ended with `host_gpu_lean: on=1 ...` and `host_gpu_launchcost_cut: on=1 ...`. A trivial CUDA program (three launches, no card, no
stand-in) prints these two `host_gpu` lines and no other. They are now printed only when the process started the card's driver (an attempt counts), or with
`VGPU_HOST_GPU_LOG` set; `VGPU_QUIET` hides them as before. With a card, a program that never starts the driver no longer prints them either.

| Build | plain | `VGPU_HOST_GPU_LOG=1` | `VGPU_QUIET=1` |
|---|---|---|---|
| Before | 2 lines | 2 lines | 0 |
| With 0173 | 0 | 2 lines | 0 |

Rule: `vgpu/host_gpu_r36_exitlines.hpp`. Unit test: `test_turbo_exitlines_r36`.

Numbers: `docs/stubflake-r36-data/loops.tsv`. Scripts: `scripts/r36-stubflake/`.
