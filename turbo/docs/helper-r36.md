# The driver kept up between programs (round 36 part V, issue #3)

`VGPU_HOST_GPU_HELPER=1` (patch 0158, turbo mode, off unless set). A process that holds the card's driver up between programs, so that a program
of 0.1 to 1 s does not pay for the driver's start and teardown every time. Everything here was measured on one A10G (g5.2xlarge, driver 620.70.10,
persistence mode on) unless it says otherwise. Data: `docs/helper-r36-data/`. Scripts: `scripts/r36-helper/`.

## Step 0: what the start costs

One process, turbo's own settings (one work queue), `drvstart.c`:

| step | ms |
|---|---|
| load the library | 2 |
| cuInit | 56-59 |
| context | 53-59 (97-113 without turbo's one-queue setting) |
| pin 32 MiB of staging | 23-25 |
| first module load | 0.1-1.1 |
| after main: the driver's teardown | 65-75 |

A child forked from a process with the driver up gets error 3 (not initialized) from every call.

The issue's premise is partly out of date: turbo today sends launches of 8 of the 11 programs below to the card (the router tries it and keeps it
where it pays). What is left to win is the start itself. `ceiling.tsv` has the arithmetic (forced run, less its wait for the start, less its
teardown; inferred, not a run): 1.74x in the geomean of the 11 programs. It does not use the card-less times.

## Design

Three were possible:

* **(a) A zygote that forks a child per program**: ruled out by the measurement above; the driver does not survive a fork.
* **(c) Warm caches only**: ruled out by the breakdown; almost nothing of the cost is compiling or loading modules.
* **(b) A server that makes the driver calls for the program**: built.

`vgpu __turbo-helper` starts the driver, makes an empty context, pins 52 MiB of shared memory and waits on a Unix socket. A turbo program looks for it
where it would have started the driver. If it is there, the runtime's table of driver functions is filled with calls through the helper: arguments in
shared memory, bulk data in the pinned part, a short spin and then a futex. Nothing above that table changes.
A launch is posted and the program goes on; its next call waits for it, so one call is out at a time.

The issue's questions:

* **Lifetime.** Started at the exit of a program that had to start the driver itself, detached, with nothing of the program's but its `CUDA_*`
  variables, `HOME` and `PATH`. It exits after `VGPU_HOST_GPU_HELPER_IDLE_S` seconds (60; 1 to 3600) without a program. Nothing starts at boot or login.
* **Who may connect.** The same user only: the socket (0600) is in a directory of mode 0700, owned by the user, not a link (`$XDG_RUNTIME_DIR/vgpu-helper`,
  else `/tmp/vgpu-helper-<uid>`; anything else there and the switch does nothing), and both ends check the other's uid (`SO_PEERCRED`). The socket's name is a
  hash of the build, the driver library, the device and the `CUDA_*` variables, so a program that differs in one of them gets its own helper.
* **Memory ownership.** The helper allocates; everything belongs to one program's session and is freed when that program ends, however it ends (the
  socket hangs up). The shared memory is reused and keeps bytes of the last program until they are overwritten: only this user can map it.
* **Several programs.** One at a time. While one is served there is no socket, so another starts its own driver at once, as without the switch. A program
  that comes while the helper is still freeing the last one's memory waits for it (at most 0.1 s; usually a few ms).
* **The helper dies, also in a launch.** The program finishes with the same results. Its card memory is allocated exportable and it holds the
  descriptors, which keep the memory alive without the helper (measured: 6 of 6, no wrong word, after a SIGKILL of the owner).
  Then the program starts its own driver, maps the same memory at the same addresses, loads its modules again and goes on. The launch that was running
  has written part of its output, so:
  * if the simulator still has every byte the card has, it runs the launch (and the mode ends, as after any failed launch);
  * if not, the memory was copied aside on the card before, once for up to 512 launches and small host writes; the copy is put back and what came since is
    run again.
* **A launch that never ends.** The program's own watchdog ends the program as before; the helper ends itself 5 s after that.
* **Opt-in.** Yes. It leaves a process holding card memory after a program has exited, which no one asked for by running a program.
* **Security.** Another user can neither list, connect to nor map anything of it. A process of the same user can, as it can already debug or kill the
  program itself.

What goes to the program's own driver instead: programs with cuBLAS, cuDNN, PyTorch or ggml loaded, machines or programs with several devices, kernels
that print, trap or use mapped host memory, the runtime's own kernels, and programs past 8192 launches (each call through the helper costs a few
microseconds). The last three change over in the middle of a program.

With a helper waiting, the history does not hold a short program in the simulator and the start is priced at 2 ms instead of 0.25 s: there is no start to
repay.

## Results

11 programs (PolyBench, Rodinia, HeCBench), 2 warm and 5 kept runs each, wall seconds, medians [min, max]. The runs without the switch were timed with
no helper alive, because any process that holds the driver makes everybody's start cheaper. All with [min, max], and the launches on the card:
`helper-r36-data/summary.md`; each run: `runs.jsonl`.

| program | native | card-less | card-less, `VGPU_MEMO=0` | turbo | turbo again | **helper** | helper again | helper, all forced to the card | turbo / helper |
|---|---|---|---|---|---|---|---|---|---|
| 2DCONV | 0.849 | 0.808 | 0.807 | 0.706 [0.698, 0.874] | 0.711 [0.708, 0.871] | 0.645 [0.637, 0.875] | 0.639 [0.633, 0.869] | 0.635 | 1.09 |
| 3DCONV | 0.516 | 0.542 | 0.540 | 0.398 [0.386, 0.556] | 0.397 [0.384, 0.558] | 0.326 [0.324, 0.346] | 0.324 [0.322, 0.352] | 0.322 | 1.22 |
| ATAX | 0.384 | 0.606 | 0.602 | 0.300 [0.296, 0.614] | 0.304 [0.298, 0.608] | 0.159 [0.156, 0.400] | 0.157 [0.154, 0.396] | 0.156 | 1.89 |
| BICG | 0.421 | 0.241 | 0.239 | 0.247 [0.244, 0.247] | 0.242 [0.241, 0.246] | 0.196 [0.195, 0.243] | 0.198 [0.196, 0.239] | 0.193 | 1.26 |
| MVT | 0.513 | 0.735 | 0.735 | 0.438 [0.421, 0.742] | 0.431 [0.424, 0.740] | 0.432 [0.285, 0.756] | 0.365 [0.292, 0.743] | 0.394 | 1.01 |
| GEMM | 0.723 | 0.524 | 0.545 | 0.523 [0.516, 0.542] | 0.535 [0.493, 0.577] | 0.329 [0.317, 0.568] | 0.314 [0.311, 0.549] | 0.318 | 1.59 |
| GESUMMV | 0.480 | 0.329 | 0.327 | 0.331 [0.328, 0.334] | 0.329 [0.328, 0.351] | 0.332 [0.265, 0.348] | 0.333 [0.262, 0.334] | 0.265 | 1.00 |
| sc_gpu | 0.556 | 0.638 | 0.612 | 0.534 [0.521, 0.769] | 0.527 [0.512, 0.767] | 0.408 [0.404, 0.618] | 0.413 [0.404, 0.615] | 0.404 | 1.31 |
| pathfinder | 1.175 | 0.929 | 0.919 | 1.092 [1.089, 1.097] | 1.091 [1.090, 1.097] | 0.942 [0.923, 1.085] | 0.943 [0.923, 1.088] | 0.945 | 1.16 |
| bilateral | 0.311 | 0.060 | 0.271 | 0.275 [0.269, 0.291] | 0.279 [0.269, 0.283] | 0.067 [0.067, 0.277] | 0.069 [0.067, 0.288] | 0.066 | 4.09 |
| silu | 0.305 | 0.191 | 0.186 | 0.191 [0.184, 0.252] | 0.192 [0.189, 0.248] | 0.064 [0.063, 0.181] | 0.064 [0.064, 0.190] | 0.063 | 2.99 |
| geomean, times turbo's speed | 0.78 | 0.99 | 0.87 | 1.00 | 1.00 | 1.51 | 1.54 | 1.58 | **1.51** |

Sums of the medians: turbo 5.035 s, helper 3.901 s, helper again 3.818 s, card-less uncached 5.783 s, native 6.232 s.

* **The switch is worth 1.51x to 1.54x in the geomean** (the two A/A columns of turbo: within 0.5%); the ceiling inferred in step 0 was 1.74x, and
  everything forced through the helper gives 1.58x. No row is slower by more than the noise.
* **`VGPU_HOST_GPU_DEFAULTS=0`**: 0.84x of turbo without the switch, 1.23x with it (`off`, `helper_off` in `summary.md`).
* **Bilateral's card-less 0.060 s is a replay**, not a simulation: turbo without a card turns the result cache on (`VGPU_MEMO`), and the previous run was
  the same. Uncached it is 0.271 s, as much as turbo with the card. The other ten differ by at most 5% between the two columns. Compare with the uncached one.
* **MVT's range is its own CPU loop** (the program times a CPU version of itself): 0.146 to 0.36 s in bursts, seen in native and card-less runs too, so it is
  the rented machine's. Without that loop: 0.290 s with turbo, 0.141 s with the helper.
* **GESUMMV and most first runs**: the router keeps GESUMMV in the simulator (0.332 s) though the card through the helper takes 0.265 s. Not changed here.
* **Launches**: no launch failed on the card and none left the helper in the 308 runs with the switch. In the 220 kept ones no program that wanted the
  card had to start the driver itself. All 924 runs, native's included: the same text (times removed), exit 0.
* **Is it the start, or only a context being held?** `held` is turbo without the switch beside a process that only holds a context: 1.10x (1.12x and 1.14x in two earlier tables).
  So most of the gain needs the calls to go through the helper.
* **Pathfinder** takes 1.09 s with a card and 0.92 s card-less (uncached) when all five launches are simulated. A run with the helper waiting, all five
  simulated and no driver started in the process takes the same 1.085 s, so neither the driver's start nor its teardown explains it. The cause was not found.


### What an idle helper costs

| | |
|---|---|
| card memory | 250 MiB (`nvidia-smi`) |
| host memory | 111 MB (PSS; 60 MB of it is the shared part), 4 threads |
| CPU | 10 ms in 40 s |
| power | 57.0 W beside 56.5-56.7 W without it; the card is in P0 either way on this machine |
| lives | 60.0 s after the last program |

### When things go wrong, on the card (`faults.py`, `faults.md`)

| case | result |
|---|---|
| helper killed (SIGKILL) at a random time of a run, 240 runs of 6 programs | 240 right texts, exit 0. 114 kills fell within a session; in 18 of them launches were run again from the copy |
| program killed, 6 | the next one is served; the helper holds 250 MiB again, nothing leaked |
| two at once, 6 | one is served, the other starts its own driver; both texts right |
| socket and lock file of a killed helper | the program starts its own driver and a new helper; the next one is served |
| another user (`nobody`) | permission denied |
| idle time of 2 s | gone after 2.1 s, socket removed |

A program whose helper dies in mid-run pays for its own driver's start then (about 0.2 s).

The unit test (`test_turbo_helper_r36`, 22 cases on a stand-in driver in host memory) has these and: a failed launch reported at the next sync, kills in and
between launches with sets, copies and writes in between, no card memory for the copy aside, two programs racing. It passes plain, with ASan+UBSan and with TSan (no race reported;
TSan found a program giving up on a helper that had just begun to listen, fixed).

## Recommendation

Keep it off by default; offer it for test suites, sweeps and CI jobs of many short programs on a card that is one's own. As a default it would leave
250 MiB of the card taken for a minute after any program that used the card, which a program that sizes itself by free memory notices, for a gain that a
program of many seconds does not see (0.05 to 0.2 s a run). Whether to turn it on by default is not decided here.

## Not tested

* Other cards and drivers, and a machine with several cards (the switch does nothing there by design).
* Persistence mode off. The start is dearer there, so the gain should be larger (inferred).
* Containers. A helper started in one lives in it, and may keep it from ending.
* The whole runtime on the stand-in driver with the switch on: the unit test drives the helper and its client, not the runtime above them.
* A card nearly full: the copy aside needs as much card memory as the program's written data. Without room the program goes to its own driver
  (`no_shadow`; unit test only). If that driver cannot start either, it stays with the helper, and a helper that dies then ends the program with an error.
* MPS, MIG, and a helper alive across a driver update.

## Proofs

* 140-file proof (`scripts/r28-libs2/prove.sh`, main at 5b92e55dc against the branch; no card seen): 0 different with the switch unset, 0 different with
  `VGPU_HOST_GPU_DEFAULTS=0`. Run on the branch before it was merged with the rest of the round.
* On the branch merged with the round (3fbf23262): 169 of 169 unit tests, 17 of 17 stand-in suites, and the 11 programs on the card without and with the switch
  (110 runs: right texts, no failed launch).
* The helper's unit test: 30 of 30 under ThreadSanitizer, no race reported; ASan+UBSan clean.
