# Which file each name of the card's libraries is (round 37 part N, patch 0208)

No switch: a correctness fix in the card path that ships, as patch 0195 was. It closes the open item on `libnvrtc` in `turbo/docs/nsnames-r36.md`.

Turbo mode loads NVIDIA's driver and libraries in a link namespace of their own. They ask for others by name, and the loader looks in `LD_LIBRARY_PATH`, where the
simulator's libraries of the same names are, before the directories NVIDIA's files name. Patch 0195 fixed one name (`libcublasLt.so.12`, asked for by cuDNN). This is the
audit of all of them.

## What resolved wrongly (main at 9b78cfb09)

| | who asks | name | got | needs | what happened | runs |
|---|---|---|---|---|---|---|
| 1 | cuDNN 9.24 of PyTorch 2.14.1 for CUDA 13.0 | `libcublasLt.so.13` | the simulator's, and six more of its libraries behind it | a simulator built with CUDA 13, `CUDA_HOME` at a CUDA 12 toolkit | the program aborts | 3 of 3 (and once in the audit) |
| 2 | cuDNN 9.28 of PyTorch 2.13.0 for CUDA 12.9 | `libnvrtc.so.12` | the simulator's | a simulator built with CUDA 12, `cudnn.benchmark` with no limit on the engines timed | `Could not load symbol __nvrtcCPEx`, 40 times: the engines cuDNN compiles are dropped. The values are right | 3 of 3 |
| 3 | cuSOLVER 12 (a CUDA 13 library) | `libcublas.so.13`, `libcublasLt.so.13` | the simulator's | as 1 | the card's cuSOLVER is refused (`undefined symbol: cublasSetEnvironmentMode`); its calls are computed on the host. The values are right | 3 of 3 |

Native PyTorch 2.13.0 compiles with NVRTC in the program of row 2 (40 times), so the simulator's file was not meant. It is a thin forwarder that lacks that symbol.
With patch 0208 all three load NVIDIA's file: 3 of 3 runs each, no simulator file in the namespace, values as native, and the solver of row 3 runs on the card (`docs/libresolve-r37-data/cases.tsv`).

**At risk, not seen to go wrong.** `libnvrtc.so.12/.13` asked for by cuBLASLt, `libnvrtc.so.13` and `libnvJitLink.so.13` by cuFFT, `libnvJitLink.so.13` by the cuSPARSE of CUDA
13.5: the names are in the files and the simulator has libraries of them, but no program here made those libraries ask (45 one-dimensional FFTs of sizes 64 to 2^20 and three
of three dimensions, and 67 kinds of PyTorch call). They follow the same rule now.

**The reverse** (the program's own side gets NVIDIA's where the simulator's was meant):
none found. PyTorch's calls to cuBLAS, cuDNN, cuFFT, cuSPARSE, cuSOLVER and CUPTI are bound to the simulator's libraries (`vgpu run --preload` puts them first).
PyTorch and JAX also open some of NVIDIA's wheels by their path as they start, so those files are in the process, and nothing of PyTorch's is bound to them. For JAX the check is
weaker: its calls are looked up as it runs and leave no line in the log; its convolutions were seen in the simulator's cuDNN. The rig builds of earlier rounds leave
`vgpucupti` out, and there PyTorch gets NVIDIA's `libcupti`. That is the build script, not the product.

## Every library

Names from the files themselves (`names.tsv`: soname, search path, needed list, names in the text), files from the loader's log (`resolve.tsv`, one line for each library in the
namespace in each run, before and after). "Beside": the library's own directory, or the toolkit's or wheel's that turbo mode found it in.

| library on the card side | asks for | before | with patch 0208 |
|---|---|---|---|
| `libcuda.so.1` (driver 620.70.10) | `libnvidia-ptxjitcompiler.so.1` | the driver's | the same |
| `libcublasLt.so.12`, `.13` | `libnvrtc.so.12`, `.13` | not asked in any run; would be the simulator's | NVIDIA's, loaded ahead |
| `libcublas.so.12`, `.13` | `libcublasLt` of its version | already loaded by its path: NVIDIA's | the same |
| `libcudnn.so.9` | its own seven files | beside | the same |
| cuDNN for CUDA 12 (PyTorch, JAX) | `libcublasLt.so.12` | NVIDIA's (patch 0195) | the same, or the one already loaded |
| | `libnvrtc.so.12` | **the simulator's** (row 2) | NVIDIA's: the one of the program's wheels |
| cuDNN for CUDA 13 (PyTorch, JAX) | `libcublasLt.so.13` | the one already loaded; **the simulator's** when cuBLAS 12 was (row 1) | NVIDIA's |
| | `libnvrtc.so.13` | not asked in any run; would be the simulator's | NVIDIA's, loaded ahead |
| `libcufft.so.12` | `libnvJitLink.so.13`, `libnvrtc.so.13` | not asked; would be the simulator's | NVIDIA's, loaded ahead |
| `libcusparse.so.12` (13.0: needed; 13.5: by name) | `libnvJitLink.so.13` | loaded by its path before: NVIDIA's | the same |
| `libcusolver.so.12` | `libnvJitLink.so.13`, `libcusparse.so.12` | loaded by their path before: NVIDIA's | the same |
| | `libcublas.so.13`, `libcublasLt.so.13` | the ones already loaded; **the simulator's** when cuBLAS 12 was and the simulator is built with CUDA 13 (row 3) | NVIDIA's |
| `libnvrtc.so.12`, `.13` | `libnvrtc-builtins.so.<version>` | (not loaded) | NVIDIA's, loaded with it by its path |
| `libnvJitLink.so.13` | none the simulator has | | |

Never loaded on the card side: cuFFT and cuSOLVER of CUDA 12 (`.so.11`; turbo mode loads those of a CUDA 13 toolkit or wheel, if there is one), cuRAND, NPP, nvJPEG, nvCOMP,
cuTENSOR. The simulator computes those calls, or its kernels run on the card. The user's own NVRTC calls go to the simulator's `libnvrtc`, which passes them to NVIDIA's.

The driver's helper process (`VGPU_HOST_GPU_HELPER=1`, off by default) starts without `LD_LIBRARY_PATH`: the 11 CUDA libraries in its map with PyTorch are all NVIDIA's. The other
helper processes are started the same way (read in the code, not logged).

## The change

- `vgpu/host_gpu_r37_libresolve.hpp`: for each file turbo mode loads, the names it asks for; the places NVIDIA's own are looked for (for `libnvrtc` the wheels of the
  program's PyTorch first, then beside the library, the wheels beside its wheel, the directories turbo mode searches); and the rule. When a directory of `LD_LIBRARY_PATH` has a
  file of the name, and no library of it is in the namespace, NVIDIA's own is loaded by its path first. If there is none: a library that asks for cuBLAS or cuBLASLt is not used,
  and the message says why (the simulator's would bring the whole simulator with it); one that asks for NVRTC or nvJitLink is used as before.
- `host_gpu_r37_libresolve.inc`: the loading, for cuBLASLt, every later library and the helper. It replaces 0195's.
- 236 thread keys are set apart for the namespace, not 108. NVRTC and nvJitLink take 38 to 41 each when they are loaded: 81 to 128 were used in the runs here.
- NVRTC and nvJitLink are loaded ahead only when the keys over 31 are set apart. With `VGPU_HOST_GPU_LIBS2=0` or `VGPU_HOST_GPU_DEFAULTS=0` the namespace has 12, and the first
  version of this patch took cuBLASLt off the card there: the stand-in suites `libs2` and `warm-exit` caught it. In that mode only cuBLASLt and cuBLAS are loaded and the
  name `libnvrtc` resolves as before.

Why ahead and not at the first use: the search happens inside NVIDIA's library, and the only way to be found first by name is to be loaded.

## Cost

Loading the card's libraries, once for each process, as turbo mode reports it (`load_s` of one cuBLASLt program, 5 kept runs, `loadcost.tsv`):

| | without 0208, ms | with 0208, ms |
|---|---|---|
| CUDA 13.0 (`origin/r37-pr` merged) | 63.5 [61.9, 65.9] | 70.8 [69.0, 73.2] |
| CUDA 12.9 (before the merge) | 80.4 [79.3, 80.7] | 86.5 [85.8, 87.6] |

So 6 to 7 ms, and about 5 MB of memory for NVRTC (4.9 MB with 13.0, 7 MB with 13.5). The loading is on a thread of its own; the program is held only if it has to wait for the
card's libraries.

Whole programs, 2 warm and 5 kept runs, order rotated: median [lowest, highest]. "aa" is the build without the patch again. A10G, driver 620.70.10.

| program | native | without 0208 | aa | with 0208 | with 0208, `DEFAULTS=0` |
|---|---|---|---|---|---|
| CUDA 13.0: eight SGEMMs of 1024, whole run, s (a) | 0.449 [0.435, 0.452] | 0.236 [0.233, 0.240] | 0.236 [0.229, 0.238] | 0.232 [0.228, 0.236] | 0.238 [0.228, 0.246] |
| CUDA 13.0: cuBLAS, cuBLASLt, cuSOLVER, cuSPARSE, NVRTC, whole run, s | 0.580 [0.575, 0.583] | 0.643 [0.634, 0.648] | 0.637 [0.634, 0.654] | 0.646 [0.635, 0.653] | 3.790 [3.749, 3.886] |
| CUDA 13.0: PyTorch, small CNN, ms a training step | 7.665 [7.664, 7.666] | 8.238 [8.218, 8.255] | 8.236 [8.221, 8.251] | 8.214 [8.207, 8.236] | (b) |
| CUDA 13.0: PyTorch, six transformer layers, ms a step | 1.574 [1.560, 1.625] | 2.571 [2.530, 2.607] | 2.547 [2.525, 2.598] | 2.545 [2.508, 2.556] | 37.263 [37.119, 37.782] |
| CUDA 12.9: the SGEMMs, s (a) | 0.477 [0.470, 0.483] | 0.234 [0.229, 0.237] | 0.231 [0.225, 0.247] | 0.238 [0.231, 0.242] | 0.232 [0.229, 0.234] |
| CUDA 12.9: the libraries, s | 0.624 [0.620, 0.627] | 0.756 [0.745, 0.760] | 0.750 [0.749, 0.755] | 0.759 [0.756, 0.774] | 3.833 [3.808, 3.959] |
| CUDA 12.9: CNN, ms a step | 7.642 [7.637, 7.645] | 8.212 [8.189, 8.219] | 8.198 [8.177, 8.220] | 8.192 [8.183, 8.207] | not run |
| CUDA 12.9: transformer, ms a step | 1.597 [1.557, 1.615] | 2.579 [2.434, 2.617] | 2.549 [2.522, 2.572] | 2.515 [2.499, 2.543] | 37.061 [36.899, 37.740] |

(a) Not a measure of the card: turbo mode computes six or seven of the eight products on the CPU while the card's libraries load on another thread, and native waits for its own
start. The row only shows that a short program is not held up.
(b) Two runs, 571 and 585 s for a program of 4.8 s (its convolutions are then computed on the host); stopped there.

No difference is larger than the spread, but the CUDA 12.9 libraries row leans the way the load cost would: 3 ms over the first run of the old build, 9 ms over the second.


## Tests

- `test_turbo_libresolve_r37`: the rule on a made-up file system: both cuDNNs, the order, what is not loaded, the refusals, the keys, and that every library turbo mode loads has
  its names listed.
- `test_turbo_nskeys_r36`: 236 keys, and NVRTC and nvJitLink beside cuDNN.
- `run_host_gpu_r37_libresolve_card.sh` (by hand on a rig): a C++ program that calls every library and compiles two kernels with NVRTC as it runs (PTX and a cubin) and launches
  them on the card; PyTorch with cuDNN's engines compiled by NVRTC; the same with `CUDA_HOME` at the other CUDA version. Each with the loader's log on: no simulator file in the
  namespace, results as native.

| card test, A10G | built with CUDA 13.0 | built with CUDA 12.9 |
|---|---|---|
| main at 9b78cfb09 | fails: aborts with `CUDA_HOME` at 12.9 | fails: the simulator's `libnvrtc.so.12` beside the driver, `__nvrtcCPEx` missing |
| with the patch, `origin/r37-pr` merged | passes | passes |

The C++ program with its own NVRTC kernels passed before the patch too: a program's own calls to NVRTC were never wrong.

## Proofs

Everything twice: on the branch off main (9b78cfb09), and on 7436c2fc0, which has `origin/r37-pr` merged (at bdd9a2f7d: the engine pull, 0198, 0199, 0207, 0210).

| | off main | merged |
|---|---|---|
| unit tests | 208 of 208 | 210 of 210 |
| stand-in suites | 21 of 21 | 23 of 23 |
| 140 files, defaults | 0 different | 0 different |
| 140 files, `DEFAULTS=0` | 0 different | 0 different |
| audits (11 programs), the three rows 3 times, the card test | clean (a) | clean |
| values against native: PyTorch 67 results for each CUDA, twice; cuDNN's compiled engines 33; JAX 21 for each CUDA | PyTorch as native (a) | all as native |

"As native": the largest difference of an array under 1e-3 of its largest value (1e-2 for half precision); the largest is not listed. Native against itself passes too.
(a) With the first version of the patch, before the rule about the keys; that rule changes nothing in these programs.

`origin/r37-pr` then moved to 973cfda37 (the narrower rule of 0198). On that merge, 5261cd2ac, only these were run again: unit tests 210 of 210, and the card test with CUDA 13.0,
which passes. No commit after it changes code.

## Not tested

- Other cards, other drivers than 620.70.10, CuPy and TensorFlow.
- A program that makes cuBLASLt, cuFFT or the cuDNN for CUDA 13.0 ask for NVRTC: none was found, so for them only the loading ahead was seen, not the search.
- The refusal was run for cuSOLVER (NVIDIA's cuBLAS 13 files hidden: refused with the reason, no simulator file in the namespace, right values from the host). For cuDNN only the
  unit test covers it.
- PyTorch with both halves of the helper on is very slow in FFTs with and without this patch (they are computed on the host there); one run of the 67 calls ended with values as
  native, a second was stopped after about five minutes.
- The time rows were taken before `origin/r37-pr` was merged, and not again after.
- What 236 keys cost a program that starts many threads (four more blocks of 512 bytes in each thread that reaches the card) was not measured.

## Again

`scripts/r37-libresolve/`: `names_all.sh` (names), `audits.sh` (the audits of a tree), `table.py` (their table), `cases.sh` (the three rows), `refuse.sh` (NVIDIA's files hidden),
`cardtest.sh`, `jaxval.sh`, `loadcost.sh` and `rows.py` (times), `proofs.sh`, `final.sh` (all of it on the merged tree). Data: `docs/libresolve-r37-data/`.
