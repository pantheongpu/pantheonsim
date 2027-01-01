# M1b: nvcc's default build (static cudart) on the RX 6800 through the shim

Branch `m1-static-cudart`, on top of `m1-forwarder` (M1). The translator (`ptx2gcn.py`, `ptxtrans/`) is called, not edited.
M1 left one hole: a default-built nvcc binary links the CUDA runtime statically, dlopens `libcuda.so.1`, and needs seven undocumented
`cuGetExportTable` tables. This round closes it for the CUDA 13.2 runtime. Details of every slot: `EXPORT_TABLES.md`.

## What runs

Unmodified binaries built on the A10G with `nvcc -O3 -gencode arch=compute_80,code=[sm_80,compute_80] x.cu` (no `-cudart shared`; `ldd` shows no
libcudart), plus one built with plain `nvcc vectorAdd.cu -o vectorAdd_nvccdefault` (no flags at all). Copied byte for byte to server2, run with
`LD_LIBRARY_PATH` pointing at the shim, stdout compared with the same binary on the A10G (`results/compare_static.txt`).

    scripts/run_m1b.sh      # whole thing from WSL: generate, A10G build+run, server2 build+run, compare, cleanup (KEEP=1 keeps /tmp/xvendor-m1b)

| test | covers | result |
|---|---|---|
| `vectorAdd` (flags) and `vectorAdd_nvccdefault` (no flags) | malloc/memcpy/launch/sync/reset | byte-identical, fnv `225280fc7a3a4ad7` |
| `streams_events` | 2 streams, 3 events, cross-stream wait, memset async, pinned memory, `cudaMemcpyDefault`, event timing | byte-identical |
| `reduce`, `args` | block reduction with static shared memory; scalar/int64 arguments, 3-D grid | byte-identical |
| `misc` | explicit `cudaLaunchKernel`, pitched memory, 2-D copies sync+async, stream flags/priority, mapped host memory, `cudaSetDeviceFlags`, peer query | byte-identical |
| `errors` | 10 error returns and 19 codes through `cudaGetErrorName/String` | byte-identical |
| `reset_reuse` | `cudaDeviceReset` three times, fresh allocations and copies in between (context-state destructors) | byte-identical |
| `threads` | 4 host threads, own stream each, 50 round trips each | byte-identical |
| `props` | `cudaGetDeviceProperties` / attributes through the static runtime | differs by design (device values), sane: name, 7.5, 16368 MiB, 30 SMs, ... |
| `unsupported` | graph create / capture | shim answers 801 and says so once on stderr (native: 0 / 900) |
| `partial` | one module, `vadd` + a kernel with `atomicAdd` | vadd correct, atomic kernel 801 with the translator's message (native computes both): translator gap, as in M1 |
| `symbol` | `cudaMemcpyToSymbol` + `__constant__` | **does not work**: `cudaErrorNotSupported` from `cudaMemcpyToSymbol` and from the launch; stderr names `cuLibraryGetGlobal` and the translator's `operand Sym(name='coef')`. An error, not a wrong answer. |
| `dark_tables.c` (plain C, no runtime) | sizes of the seven tables, unknown UUID, integrity constants, hook buffers, context-local storage rules, reset behaviour | output identical on the real driver and on the shim |
| regression: M1's `-cudart shared` set and `driver_vadd` | the other path | all byte-identical |

Each static program was run 3 to 5 times in a row on the shim with identical output hashes and exit status.

## What had to be built

* `cuGetExportTable` with seven tables (`xv_dark.inc`): context-local storage (put/delete/get with destructors run on primary-context reset),
  the runtime-interface table (primary context), buffers and tools-state slots (nothing attached), context checks, the log sink, and the integrity check.
* The integrity value (`xv_dark_hash.hpp`): ZLUDA's algorithm, checked 40/40 against the NVIDIA 595 driver. It hashes the addresses of the tables the runtime
  was handed and the device identity the shim itself reports.
* `cuLibraryLoadData/GetKernel/Unload` (the 13.2 runtime's module API) on top of the existing PTX translator and cache, and about 25 other driver calls
  that were stubs (`xv_drv_more.inc`), all found by tracing, not guessed.
* A CUDA-style current-context model (none until set), reset/revive rules, an at-exit "driver torn down" state, a device-attribute fallback chain.

## Honest limits

* Works for the programs above, which use the translator's M0 subset (vadd, reduction, scalar-argument kernels). Everything the translator cannot do is still not done.
* CUDA 13.2 runtime only. Not tried: 12.x runtimes, cuBLAS/cuFFT/cuDNN (they are separate, and some bring their own driver-table users), Nsight/CUPTI.
* 24 of the 43 function slots are loud stubs because no program reaches them; six implemented slots of the runtime-interface table rest on ZLUDA's description and were not exercised.
* The runtime's per-context state is leaked at process exit (see `EXPORT_TABLES.md`, "Process exit").
* The three extra tools-slot calls in the shim's `props` run, absent from the real driver's trace, are unexplained.
* Machine rules were followed: no build or run on WSL, GPU runs under `flock`, files in `/tmp/xvendor-m1b` (deleted at the end), A10G work in `~/xv-m1b` (deleted at the end).

## Next steps (rounds of about one agent-day)

1. **Other runtimes** (1 round): trace CUDA 12.x and 13.0 static runtimes with `tools/etrace`, run the same tests; add `cuModuleLoadData`-style paths (T1 slot 1) and check the integrity algorithm's `version` handling.
2. **Symbols and globals** (needs translator `.global/.const`, 1 round on the shim side): `cuLibraryGetGlobal`, `cuModuleGetGlobal`, `__cudaRegisterVar`.
3. **Real libraries** (M3): cuBLAS/cuFFT static binaries call the same tables plus their own; trace one (`etrace` already handles it) before writing anything.
4. **Hardening** (1 round): version-aware `cuGetProcAddress_v2`, free the context state at exit like the real driver, understand the `props` tools-slot detour, probe the remaining slots safely.
