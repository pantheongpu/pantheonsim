# The card's cuBLAS and cuDNN kept loaded between programs (round 36 wave 4, part G4)

`VGPU_HOST_GPU_HELPER_LIBS=1` (patch 0170; needs `VGPU_HOST_GPU_HELPER=1`; both off unless set). Part V's helper (turbo/docs/helper-r36.md) keeps the
driver up between programs, but a program that uses cuBLAS or cuDNN does not use it. Everything here was measured on one A10G (g5.2xlarge, sm_86)
unless it says otherwise. Data: `docs/helperlibs-r36-data/`. Scripts: `scripts/r36-w4-helperlibs/`.

## Step 1: what a helper could save

`decide.sh`: base tree, 2 warm + 5 kept runs, order rotated, medians [min, max] in seconds. The parts are read from timers put into a second build
(`prof.py`). The sum is an upper bound worked out from them, not a run with a helper: the wait for the driver's start, the libraries' load with
their handles and the first call of every shape, all on the thread that launches, and what the end of the process takes longer than with no card seen.

| program | wall | wait for the start | libraries' load | first calls | end, over card-less | sum | share of the wall |
|---|---|---|---|---|---|---|---|
| sgemm 512, 5 products | 0.027 | 0 | 0 | 0 | 0 | 0 | 0% |
| sgemm 4096, 5 products | 0.646 | 0 | 0.065 | 0.062 | 0.104 | 0.231 | 36% |
| resnet18, eager, one batch | 3.940 | 0 | 0.093 | 0.257 | 0.160 | 0.511 | 13% |
| mini-B, 128 + 32 tokens | 6.743 | 0 | 0 | 0.008 | 0.160 | 0.168 | 2.4% |
| granite 3.1 MoE 1B, one Ollama request | 3.624 | 0 | 0 | 0 | not known | 0 | 0% |

(Back to back; the ranges, the A/A row, native and the card-less runs are in `decide.md`. When nothing had used the card for 20 s: the same within the noise,
so a previous process's end leaves nothing warm that matters.)

* The driver's start itself (0.14 to 0.22 s) costs nothing in most rows: it runs beside the program's own start.
* sgemm 512 is kept on the host by the router; it never starts the driver.
* mini-B is long, and its libraries load and warm on another thread. The same holds for granite, whose runner is one long process: Ollama keeps it
  between requests already. Its end could not be timed (the harness kills it).
* With nothing in the page cache the same parts are much larger (2.4 s of cuBLAS load alone for sgemm 4096). A helper's libraries stay mapped, so it would
  save that too (inferred; not measured with a helper).
* Decision: go on, for programs like sgemm 4096 and resnet18. Mini-B and granite cannot win 5%.

## Design

`VGPU_HOST_GPU_HELPER_LIBS=1` covers cuBLAS and cuBLASLt products, triangular solves, cuDNN convolutions and batch normalizations. Programs with cuBLAS,
cuDNN or PyTorch loaded use the helper; ggml (Ollama) and several cards do not.

* **What is kept.** The helper loads the same files as the program would have (directory and version come from the program), in the driver's
  namespace, makes one cuBLAS, one cuBLASLt and one cuDNN handle, gives cuBLAS its workspace, and keeps them. The kernels the libraries load stay in the
  context, which is what the first call pays for.
* **What goes over the socket.** A library call the runtime already sends to the card (patches 0061 and 0073) is written as bytes: sizes, scalars,
  card addresses, never host pointers. Every field is bounds-checked when it is read back. The helper runs it and waits for the card before it answers.
* **State per program.**
  * card memory: the session's, freed at its end as before. The libraries' own memory is outside the simulator's window of addresses;
  * the handles' stream (null) and pointer mode (host) never change; the math mode is set when a call's differs;
  * workspace: contents carry nothing between calls. It only grows, up to 1 GiB (the runtime's limit for one convolution);
  * cuDNN's descriptors and chosen algorithm are kept per shape (at most 4096). They hold no address. Two programs of the same shape get the same
    algorithm, as cuDNN ranks by shape;
  * cuBLASLt's plan is made per call, as in patch 0061.
* **Preload.** A program that used the libraries on its own driver names them to the helper it starts at its exit, which loads them before it takes the
  first program.
* **When the helper dies in a library call.** As for a launch. If the simulator has every byte the card has, the call is computed on the host. If not, the
  copy taken aside on the card is put back and everything since, launches and library calls, is run again on the program's own driver with its own
  copies of the libraries.
* **Kernels that may assert or trap.** PyTorch has many, and part V sent such a program to its own driver at the first one. Here they run in the helper; when
  one does assert, it is made again on the program's own driver, which prints the message and gives the error as ever.
* **Long programs.** A program that made 8192 launches and library calls leaves the helper, as in part V: its own driver has card graphs and the pass-through.
  Doing that in mid-run cost mini-B 0.45 s of 6.8 s, so it now leaves an empty file, named by a hash of its command line, in the helper's directory, and its
  next runs start their own driver at once. The mark is wrong only if the same command line becomes a short program; that costs time, not results.
* **Large copies** go through two halves of the shared scratch, one filled or emptied while the other is on its way (about 30 ms of sgemm 4096's run).
* **When it cannot serve.** Another library directory, a load that fails, or any `CUBLAS*` or `CUDNN_*` setting (but `CUDNN_FRONTEND_*`, which headers read): the program
  starts its own driver, as without the switch. cuFFT, cuSOLVER and cuSPARSE calls are computed on the host.
* **Who may connect, idle exit.** Unchanged from part V: the same user only; 60 s.

## Results

2 warm + 5 kept runs, order rotated, native beside, all on the same rig. `helper` is part V's switch alone, `hlibs` adds this one, `aa` is turbo again.

| program | native | turbo | aa | helper | hlibs | turbo/aa | turbo/helper | turbo/hlibs | right |
|---|---|---|---|---|---|---|---|---|---|
| sgemm512 | 0.348 [0.345, 0.352] | 0.027 [0.026, 0.028] | 0.027 [0.026, 0.028] | 0.026 [0.026, 0.028] | 0.026 [0.026, 0.028] | 1.00x | 1.01x | 1.01x | 25 of 25 |
| sgemm2048 | 0.393 [0.387, 0.395] | 0.422 [0.409, 0.599] | 0.495 [0.422, 0.602] | 0.496 [0.412, 0.598] | 0.118 [0.117, 0.402] | 0.85x | 0.85x | 3.59x | 25 of 25 |
| sgemm4096 | 0.555 [0.551, 0.562] | 0.594 [0.586, 1.421] | 0.593 [0.591, 1.414] | 0.595 [0.591, 1.420] | 0.414 [0.413, 1.145] | 1.00x | 1.00x | 1.44x | 25 of 25 |
| resnet | 3.812 [3.805, 3.833] | 3.977 [3.940, 4.005] | 3.984 [3.930, 4.006] | 3.966 [3.952, 4.008] | 3.512 [3.509, 3.536] | 1.00x | 1.00x | 1.13x | 25 of 25 |
| minib | 5.941 [5.566, 5.971] | 6.793 [6.440, 6.851] | 6.746 [6.444, 6.819] | 6.838 [6.750, 12.060] | 6.827 [6.766, 6.896] | 1.01x | 0.99x | 0.99x | 25 of 25 |
| granite | 2.439 [2.427, 2.464] | 3.599 [3.360, 3.824] | 3.627 [3.566, 3.823] | 3.619 [3.591, 3.753] | 3.621 [3.580, 3.953] | 0.99x | 0.99x | 0.99x | 25 of 25 |
| geomean | | | | | | 0.973x | 0.973x | 1.342x | |

* sgemm 2048 takes one of two times (about 0.41 or 0.60 s) without the helper, so its A/A is off by 15% and its ratio is uncertain by that much; with the
  helper it is 0.118 s in 4 of 5 runs. The slowest run of sgemm 2048 and 4096 in every variant is the router trying the host once.
* resnet18's part on the card (model to the card, one forward, result back) falls from 0.43 to 0.09 s; the rest of its 3.5 s is Python and the import of torch.
* mini-B and granite: no gain and no loss.
* The same on the branch merged with the round (988dc42ee): 3.64x, 1.45x, 1.12x and 1.00x for sgemm 2048, sgemm 4096, resnet18 and mini-B (`meas-merged.jsonl`).

Part V's 11 short programs, no regression from the libraries' switch:

| program | native | turbo | aa | helper | helper_libs | turbo/aa | turbo/helper | turbo/helper_libs | right |
|---|---|---|---|---|---|---|---|---|---|
| 2DCONV | 0.767 [0.764, 0.775] | 0.672 [0.667, 0.862] | 0.673 [0.670, 0.855] | 0.635 [0.631, 0.865] | 0.632 [0.615, 0.870] | 1.00x | 1.06x | 1.06x | 25 of 25 |
| 3DCONV | 0.445 [0.440, 0.446] | 0.356 [0.351, 0.472] | 0.353 [0.352, 0.473] | 0.324 [0.317, 0.344] | 0.324 [0.320, 0.349] | 1.01x | 1.10x | 1.10x | 25 of 25 |
| ATAX | 0.307 [0.306, 0.312] | 0.223 [0.222, 0.532] | 0.222 [0.219, 0.526] | 0.157 [0.156, 0.393] | 0.156 [0.153, 0.399] | 1.00x | 1.42x | 1.43x | 25 of 25 |
| BICG | 0.343 [0.342, 0.347] | 0.241 [0.239, 0.242] | 0.241 [0.238, 0.249] | 0.194 [0.194, 0.245] | 0.195 [0.195, 0.238] | 1.00x | 1.24x | 1.23x | 25 of 25 |
| MVT | 0.464 [0.435, 0.552] | 0.461 [0.380, 0.959] | 0.460 [0.358, 0.738] | 0.471 [0.311, 0.736] | 0.435 [0.289, 0.740] | 1.00x | 0.98x | 1.06x | 25 of 25 |
| GEMM | 0.654 [0.651, 0.656] | 0.444 [0.429, 0.544] | 0.443 [0.426, 0.525] | 0.317 [0.311, 0.541] | 0.339 [0.318, 0.555] | 1.00x | 1.40x | 1.31x | 25 of 25 |
| GESUMMV | 0.402 [0.401, 0.406] | 0.327 [0.323, 0.328] | 0.326 [0.322, 0.334] | 0.327 [0.258, 0.329] | 0.329 [0.259, 0.345] | 1.00x | 1.00x | 0.99x | 25 of 25 |
| sc_gpu | 0.483 [0.482, 0.514] | 0.443 [0.439, 0.693] | 0.438 [0.433, 0.686] | 0.413 [0.407, 0.471] | 0.414 [0.410, 0.479] | 1.01x | 1.07x | 1.07x | 25 of 25 |
| pathfinder | 1.099 [1.095, 1.127] | 1.088 [1.086, 1.090] | 1.088 [1.086, 1.092] | 0.949 [0.936, 1.090] | 0.940 [0.935, 1.088] | 1.00x | 1.15x | 1.16x | 25 of 25 |
| bilateral | 0.235 [0.234, 0.238] | 0.199 [0.199, 0.287] | 0.204 [0.198, 0.295] | 0.070 [0.068, 0.165] | 0.071 [0.067, 0.164] | 0.98x | 2.85x | 2.80x | 25 of 25 |
| silu | 0.231 [0.227, 0.233] | 0.177 [0.172, 0.314] | 0.175 [0.171, 0.315] | 0.068 [0.066, 0.107] | 0.067 [0.064, 0.104] | 1.01x | 2.59x | 2.66x | 25 of 25 |
| geomean | | | | | | 1.001x | 1.342x | 1.346x | |

The same programs on the base tree and on this one, 2 x (2 warm + 5 kept) runs: part V's helper alone is 1.37x (base) and 1.40x (this tree) over turbo in the
geomean, and helper against helper 0.99x, within the noise (MVT alone moves by 10%). Part V reported 1.51x on its own base and rig.

### Kills

`kills.py`: the helper killed (SIGKILL) at a random time of a run that uses it.

| program | kills | right, exit 0 | fell in the program's session | went on with its own driver and libraries | of these, calls run again from the copy | went on without the card |
|---|---|---|---|---|---|---|
| sgemm 4096 | 50 | 50 | 46 | 31 | 0 | 15 |
| resnet18, 40 forwards | 50 | 50 | 30 | 23 | 13 | 7 |
| sgemm 2048 | 50 | 50 | 47 | 23 | 0 | 24 |

The other kills came after the last call or before the program had connected. A first series of 50 on sgemm 2048 is not counted: its script took a starting
helper for a waiting one, so 36 of its programs never used one (all 50 were right).

"Right" is the undisturbed card result's bits, or those the host gives with no card. For resnet18 it is the output within twice the distance between the
card's and the no-card run's.

### Other programs (`extra.sh`, `trainbits.sh`)

* Three training steps of a small network with strided, grouped and transposed convolutions, batch normalization in training and a linear layer: no weight
  differs by more than 1.5e-8 from native's over 6 runs, 5 of them through the helper. (Native differs from itself by as much; turbo alone by up to 6e-8.)
* A PyTorch index out of range on the card: the helper's program prints PyTorch's own assertion text and raises the same error as natively.

### Idle cost (`idle.sh`)

| helper | card | host memory (Rss) |
|---|---|---|
| no library used | 250 MiB | 115 MB |
| cuBLAS, just started | 294 MiB | 270 MB |
| cuBLAS, after 3 runs of sgemm | 294 MiB | 364 MB |
| cuBLAS and cuDNN, just started | 296 MiB | 339 MB |
| cuBLAS and cuDNN, after 3 runs of resnet18 | 354 MiB | 620 MB |

It exits by itself (60 s without a program, as before). The host memory is the larger cost: the libraries' code and kernels stay in the process.

## Recommendation

Keep it off by default, like part V's switch and for the same reason: it leaves a process with card memory after a program has exited. Offer both for test suites
and sweeps of short programs that use cuBLAS or cuDNN.

## Not tested

* Other cards and drivers; several cards (the switch does nothing there); containers; MPS and MIG.
* cuDNN calls outside PyTorch. A triangular solve through the helper was only tested as bytes.
* An Ollama or other ggml program through the helper: they do not use it by design.* Patch 0151's kept cuDNN plans are not made in the helper; a program with many repeats of one convolution may lose their small gain there (not measured).

## Proofs

On the rig, the branch merged with origin/r36-pr2 at 4dcd61eb5 (7670e19df) unless said otherwise:

* 175 of 175 unit tests; 18 of 18 stand-in suites.
* 140-file proof (`scripts/r28-libs2/prove.sh`, r36-pr2 at 4dcd61eb5 against the branch; no card seen): 0 different with the switches unset, 0 with
  `VGPU_HOST_GPU_DEFAULTS=0`, 0 with both of the helper's switches on (which with no card seen do nothing).
* `test_turbo_helper_r36` (40 cases, 18 of them new): passes plain, with ASan+UBSan and with TSan, nothing reported (before the merge; `san.sh`).
