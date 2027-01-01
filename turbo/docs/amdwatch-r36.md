# Round 36 part O: a time limit for launches on a real AMD card

Branch `r36-amdwatch` off origin/main 5b92e55dc. File-only: patch number 0164 is unused. Built and tested on an AWS c7i.4xlarge with no GPU, against the
stand-in card (`turbo/files/tools/amdcard-r33`). **Nothing here was run on a real AMD card.** Scripts: `scripts/r36-amdwatch/`. Data: `docs/amdwatch-r36-data/`.

## Answer

* **A launch on the AMD card now has a time limit, on by default whenever `VGPU_HOST_GPU_AMD=1`.** When the card does not finish in time, the program prints one line,
  stops using the card for the rest of its life, and runs that launch and all later ones in the simulator.
* **Every abandoned launch can be recovered.** This path writes the simulator's memory only after every byte of a launch has come back, so the state from
  before the launch is always there. There is no fatal-error case.
* On the stand-in card every hang (first launch, mid-program, either copy, page signatures, start) ended with the card-less run's checksum and a normal exit. A slow
  kernel under the limit was not abandoned.
* **Cost: 7-10 us per launch**, measured; 0.2% on a 3 ms launch. Small, but not zero.
* `VGPU_HOST_GPU_AMD` should stay opt-in until a hang has been tried on a real card.

## Before

* AMD path (`amd/src/amdcard_r30.inc`): pushes, `hipModuleLaunchKernel`, `hipDeviceSynchronize`, then copies back, all on the launching thread under one
  lock. No call had a limit, so a kernel that never ends held the program for good.
* NVIDIA path (`host_gpu.cpp`, `Watchdog`): a thread that ends the process with status 124 after `VGPU_HOST_GPU_TIMEOUT` (600 s in turbo). It does not recover:
  there the card can hold data the simulator lacks.

What AMD's public source says (ROCm/rocm-systems, tag rocm-7.2.0, `projects/clr`; read, not run):

| call | after a hang | where |
| --- | --- | --- |
| `hipDeviceSynchronize`, `hipStreamSynchronize` | wait without a limit | `Device::SyncAllStreams`, `HostQueue::finish`; `WaitForSignal` loops in 4 s steps and leaves only if the runtime has recorded a GPU error |
| `hipMemcpy` (blocking) | waits | `ihipMemcpy` ends in `finishCommand` |
| `hipFree` | waits for every stream first | `ihipFree` calls `SyncAllStreams` |
| `hipMemMap` | waits | `awaitCompletion` |
| `hipModuleLaunchKernel` | returns, but spins without a limit when the queue is full | `rocvirtual.cpp`, "Make sure the slot is free" |
| `hipStreamQuery` | normally returns `hipErrorNotReady`, but may enqueue a marker, which has the full-queue spin | `hipStreamQuery_common` |
| leaving the process through `exit()` | waits | `~RuntimeTearDown`, then `HostQueue::terminate` waits for the last command |
| `hipGetErrorString` | safe (a table) | `hip_error.cpp` |

So after a hang the path calls nothing but `hipGetErrorString`, no unload or free, and it must not let ROCm's teardown run.

## Design

1. **One helper thread makes every call that can wait** (`CardWorker`, `vgpu/amdcard_r36_watch.hpp`); the launching thread waits with a deadline. This is not
   the `hipStreamQuery` loop the brief suggested: a loop covers the kernel, but not a blocked copy, mapping or full queue. The calls and their order are
   unchanged. The launching thread spins for up to 5 ms
   before it sleeps, the helper for up to 1 ms between jobs; both yield the core while they spin (reason under Overhead).
2. **The limit** (`WatchConfig`):

   | what | limit |
   | --- | --- |
   | launch of a kernel with a measured simulator time, a known GEMM size or a card time on record | the largest of 30 s, 4x the simulator's time, 50x the card's recorded time |
   | launch known only by the static guess | 4x the guess, at least 120 s, at most 600 s (the guess does not see loops, and can be many times too high) |
   | copy, clear, mapping, module load, page signatures | 30 s plus 1 s per 50 MB |
   | the card's start | 30 s, or `VGPU_HOST_GPU_AMD_WATCHDOG_S` if that is longer |

   The factors are chosen, not measured. `VGPU_HOST_GPU_AMD_WATCHDOG_S=<seconds>` replaces the launch and copy limits; `0` or `off` removes the limit and the
   thread. It is on whenever `VGPU_HOST_GPU_AMD=1`, also under `VGPU_HOST_GPU_DEFAULTS=0`, because it is a safety net and not a speed switch.
   The wait is counted in quarters, so a program stopped for a while (a debugger) loses at most one quarter of the limit.
3. **On expiry**:
   * one line on stderr names the kernel, the step and the limit; the exit summary gains `watchdog: on=1 expired=1 in="the kernel"` and `kept={hung:<n>}`;
   * the program never calls the card's HIP again; every later launch runs in the simulator;
   * the stuck thread is left alone. What its call may still read or write (argument bytes, copy buffers) is kept until the process ends, so a call that comes
     back late cannot touch freed memory or the simulator's;
   * the simulator runs the launch that was lost;
   * the route record marks that kernel shape as lost on the card, so the program's next run keeps it in the simulator.
4. **At exit** ROCm's teardown must not run, but everything of the program's must. ROCm's libraries sit in a link namespace of their own, so on expiry the
   path overwrites the finaliser entries (`.fini_array`) of the libraries in that namespace with a function that does nothing. `exit()` then runs as usual: exit handlers,
   destructors, buffered output and the exit status are the program's own. The same is done when the program exits with a card call still out.
   (A first version used an `on_exit` hook. It did not work: the loader's teardown ran before it, and the program hung at exit.)
5. **A forked child** does not wait for its parent's helper thread: its launches run in the simulator.

## Can a launch be unrecoverable?

No, on this path. It is write-through, with or without delta copies:

* the simulator's memory has every earlier launch's result when the next one starts, so there is no data that only the card holds;
* a launch's results are written into it only after every byte has come back (`delta_pull` and the write-through copy both collect first). An expiry during
  the kernel or any copy therefore leaves it as it was before the launch;
* launches that can reach other memory (mapped or registered host memory, peers) are never sent to the card.

So the "clear fatal error" the brief asked for has no case to handle. A future residency mode, where the card keeps results, would bring that case back.

Three limits remain:

* A kernel that would also never end in the simulator still never ends; it is then the program's own bug.
* A healthy kernel that needs longer than its limit is abandoned too. The result is right, but the simulator can take many times longer. Raise the limit for such programs.
* The lost shape stays in the simulator for that command line until its record file is deleted, even if the hang was the card's fault.

## Tests

Stand-in card (`run_stub.sh`, suite `amd-stub`). The stub can now hang at a chosen launch, copy, page-signature run or at the start; it can end the hung call late,
make one launch slow, and report any call or teardown after a hang. A hung kernel first writes wrong values over the start of its output on the card. The
program is `delta_test`, 15 launches, with a 0.5 s limit unless noted.

| case | rows | result |
| --- | --- | --- |
| hang on the first launch | `h_first` | 15 launches in the simulator |
| hang mid-program | `h_mid` (8th), `h_wt` (4th, write-through) | 7 and 3 launches on the card first, the rest in the simulator |
| hang during a copy to the card | `h_h2d` | recovered |
| hang during the copy-back | `h_d2h`, `h_wtd2h`, `h_nohash`, `h_verify` | recovered; in `h_nohash` 24 MiB had already come back and is discarded |
| hang in the page signatures, or at the start (30 s) | `h_hash`, `h_start` | recovered |
| the hung call comes back late, a late copy writing 0xAB over its buffer | `h_late`, `h_latecopy`, `h_latewt`, 3 delays each | recovered; the suite checks that it did come back while the program ran |
| a 1.5 s kernel under a 5 s limit, and under the derived one | `s_fixed`, `s_derived` | not abandoned; launches and bytes copied as without it |
| limit off | `w_off` | launches and bytes copied as with it on |
| next run after a hang | `rh1`, `rh2` | the lost shape stays in the simulator, other shapes still go to the card |
| end of the process | `exit_return`, `exit_exit`, `exit_thread` | handlers, static destructors, unflushed output and status 7 all kept |
| exit while another thread's launch hangs | `exit_inflight` | ends in 6 s (5 s of it is the shim's existing wait) |
| stopped for 5 s with a 3 s limit | `exit_stopped` | not abandoned |

Every recovered `delta_test` row has the card-less run's checksum, exactly one message, `expired=1`, and no call to the card afterwards.

Unit tests: `test_turbo_amdwatch_r36`, 8 cases (the switch, the limits, the helper thread, throw, slow job, expiry, fork, the route record). Its first version (50 us
spin) also ran clean under ThreadSanitizer.

## Overhead (stand-in card, `overhead.sh`, `overhead.tsv`)

Median (min-max) of 11 interleaved rounds, 1000 launches a run (25 for the last row). Every launch goes to the card. "Card time" is what the stub takes per launch it is given; one
program launch makes several (the page signatures), so the totals are larger. `off` is `VGPU_HOST_GPU_AMD_WATCHDOG_S=0`.

| card path, us per launch; card time | off | off (A/A) | on | on (A/A) |
| --- | --- | --- | --- | --- |
| 0 | 101.0 (101.0-104.0) | 102.0 (101.0-104.0) | 112.0 (109.0-113.0) | 111.0 (109.0-112.0) |
| 40 | 411.0 (410.0-411.0) | 411.0 (409.0-412.0) | 418.0 (416.0-419.0) | 418.0 (416.0-419.0) |
| 300 | 3012.0 (3011.0-3013.0) | 3012.0 (3011.0-3013.0) | 3019.0 (3018.0-3021.0) | 3020.0 (3018.0-3020.0) |
| 8000 | 82440.0 (82440.0-82480.0) | 82440.0 (82400.0-82520.0) | 82880.0 (82840.0-82960.0) | 82880.0 (82840.0-82960.0) |

| program, us per launch; card time | off | off (A/A) | on | on (A/A) |
| --- | --- | --- | --- | --- |
| 0 | 170.2 (153.9-202.5) | 181.1 (149.8-197.6) | 222.3 (163.3-253.7) | 217.5 (203.6-248.5) |
| 40 | 590.3 (580.8-595.5) | 597.7 (583.8-607.5) | 613.8 (599.9-620.5) | 611.4 (582.3-624.1) |
| 300 | 3230.8 (3223.9-3233.1) | 3226.5 (3209.4-3231.2) | 3238.3 (3228.7-3243.1) | 3237.3 (3232.4-3246.0) |
| 8000 | 81434.7 (81381.1-81491.0) | 81415.4 (81351.6-81520.3) | 81907.6 (81855.2-81964.9) | 81907.0 (81840.7-81956.4) |

* The time limit costs 7-10 us per launch while the card is quick: 10% when the card takes no time at all, 0.2% at 3 ms. At 82 ms it costs about 0.45 ms (0.5%), because the
  waiting thread then sleeps and has to be woken. **So it is small but measurable, not zero.** A real launch has been priced at about 1.5 ms of fixed cost (the gate's `launch_s`),
  which would make it under 1%; that is inferred.
* The program's own view (second table) also contains the shim's stream thread, whose sleeps and wake-ups cause most of the spread in the first row.
* With a 50 us spin the program's time per launch went from about 170-200 to 590-830 us with a zero-time card. An idle core on this machine takes up to 190 us to wake (C6), and every hand-over paid it.
* The price is processor time: up to 5 ms of one core per card call, and 1 ms after the last.

## Proofs (c7i.4xlarge, CUDA 13.0)

* Unit tests: 168 of 168 on this branch; 170 of 170 with `r36-pr2` (238b66a06) merged in.
* Stand-in suites on the merged tree: 16 of 17. **`stub` fails at step 129** (`COLD_WAIT=0`), the known intermittent failure part K is on. It is not from this
  branch: the unchanged base build (5b92e55dc) fails at the same step. On this rig it failed 4 of 4 times (this branch twice, merged once, base once).
* `amd-stub` alone, 20 runs, the last 10 beside 16 busy loops: every time-limit row passed in all 20. Three runs failed in an older row, `rtorn`: it cut the record at byte 40, which
  is a whole valid record when the start time prints short. It now cuts at byte 30.
* 140-file proof, 5b92e55dc against this branch: files=140 different=0 with switches unset, and files=140 different=0 with `VGPU_HOST_GPU_DEFAULTS=0`. Not repeated on the merged tree.
* `apply.sh`: nothing fails to apply. `check.sh`: 615 files. `turbo-lint.sh`: ok.
* The overhead rows were taken before one last small change (the spin now counts toward the limit); they were not repeated.

## What a real card must still confirm

Nothing here ran on one. In order of importance:

1. **Can the process end while its queue is hung?** The helper thread is inside ROCm's wait, and the kernel driver has to take the queue down when the process dies. If the driver
   blocks there, the process stays as an unkillable entry, whatever this code does. It is not known here.
2. **What a GPU reset does to the process and to others.** From the source, ROCm records a GPU error, its waits return within about 4 s and later calls return that error; the
   path would then report `card_error` and the simulator would take over before the limit. Not seen.
3. **Whether dropping ROCm's finalisers is clean** in ROCm's real libraries. Here it was only the stub (and a private C++ library).
4. That making the calls from another thread than before changes nothing in ROCm (default stream, speed).
5. The factors 4 and 50 and the floors, against real kernels.

A wedged card is not repaired: other programs, and the next run of this one, can still meet it.

## Recommendation

* The time limit: on by default with `VGPU_HOST_GPU_AMD=1` (done here).
* `VGPU_HOST_GPU_AMD` itself: **still opt-in**, until item 1 has been tried on a card that may be reset. This change removes the endless wait; it does not show that a hang is harmless on a desktop.

## Not tested

* Any real AMD card, ROCm's real libraries, PyTorch, multi-device.
* The derived limits beyond 30 s in a real run (only their arithmetic, by unit test).
* A process with one CPU (the spin is then off).
