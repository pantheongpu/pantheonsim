# CUDA 13.1 to 13.5

What the headers and libraries of the CUDA toolkits newer than the 13.0 and 12.8 this repository is tested against say that
a program built with them needs from the simulator, and what was changed for it.

**Nothing here was built or run.** The work is a static comparison, made 2026-12-08, of the packages in NVIDIA's apt
repository for Ubuntu 24.04 (`https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/`): each
`.deb` was unpacked with `dpkg-deb -x` into an empty directory and its headers read. No toolkit was installed, no `nvcc`
ran, no test ran, and the simulator was not built with any of them (the change set was not even compiled; CI is its first
compile). A planned run on a CPU host (every toolkit side by side, the ctest set that uses `nvcc`, CUDA Samples, HeCBench,
the library paths) did not happen: the AWS account had no vCPU headroom in the permitted regions that day. Everything below is
therefore "the header says", never "measured". The simulator's own nightly checks do cover 13.1 and 13.2 at the level of
`tests/version-matrix/` (see `.github/workflows/version-matrix.yml`); 13.3, 13.4 and 13.5 were in no workflow then.

**Since 2027-01-01** the version matrix also has 13.3, 13.4 and 13.5, and all three passed it: each toolkit's `nvcc`
built the simulator's libraries and `tests/version-matrix/cuda_libs.cu` (a kernel, cuBLAS, cuFFT, cuRAND), and the program
ran on a simulated T4. Nothing else in this page has been run with these toolkits, and what is listed as missing below is still
missing.

## What can be installed

`cuda-toolkit-13-N` on Ubuntu 24.04, from the repository's `Packages.gz`: 13.0 (13.0.0 to 13.0.3), 13.1 (13.1.0 to 13.1.2),
13.2 (13.2.0 to 13.2.2), 13.3 (13.3.0, 13.3.1), 13.4 (13.4.1 to 13.4.3), 13.5 (13.5.0, 13.5.1). Packages read: the newest
of each of `cuda-cudart-dev`, `cuda-driver-dev`, `cuda-nvrtc-dev`, `cuda-nvcc`, `cuda-nvdisasm`, `cuda-nvml-dev`,
`cuda-cupti-dev`, `libcurand-dev`, `libcusolver-dev`, `libcusparse-dev`, `libnvjitlink-dev`, `libnvfatbin-dev`, `libnpp-dev`,
`libnvjpeg-dev` for 13.2, 13.3, 13.4 and 13.5, and `libcublas-dev` and `libcufft-dev` for 13.2 and 13.5 only (about 450 MB
and 130 MB each); `libnvjitlink-dev` of 13.0 and 13.1 as well.

## Per version

| | 13.1 | 13.2 | 13.3 | 13.4 | 13.5 |
|---|---|---|---|---|---|
| sonames (cudart, cublas, cublasLt, nvrtc, nvJitLink, nvfatbin, cusparse, cusolver, cufft, curand, npp, nvjpeg) | not read | `.13`, `.13`, `.13`, `.13`, `.13`, `.13`, `.12`, `.12`, `.12`, `.10`, `.13`, `.13` | the same | the same | the same |
| nvJitLink versioned imports | `__nvJitLink*_13_1` | `_13_2` | `_13_3` | `_13_4` | `_13_5` |
| driver functions added | not read | (baseline) | 13: `cuLogicalEndpoint*` (12), `cuStreamBeginRecaptureToGraph` | 7: `cuGraphAddNode_v3`, `cuGraphNodeSetParams_v2`, `cuMemGetLocationInfo`, `cuDeviceGetCliqueCount/Info`, `cuDeviceGetFabricClusterUuid`, `cuCheckpointOperationComplete` | 2: `cuFabricCpyBatchAsync`, `cuTensorMapSetAllocationClass` |
| runtime functions added (host) | not read | (baseline) | `cudaStreamBeginRecaptureToGraph` | `cudaMemGetLocationInfo` | none |
| `CUdevice_attribute` added | not read | (baseline) | 151 to 156 (D3D12 CIG streams, DMA-BUF mmap, logical endpoint unicast, multicast, counted ops, unicast on owner) | 149, 150, 157, 158, 161 (locality domains, oversized shared memory, logical endpoint handle types, RDMA with localized memory) | 159, 160 (Vulkan CIG streams, tensor-map large-tensor minimum size) |
| `cudaDevAttr*` added | not read | (baseline) | `AtomicReductionSupported` (148, already handled), `CigStreamsSupported` (151) | `LocalityDomainCount` (149), `LocalityDomainMultiprocessorCount` (157), `OversizedSharedMemoryPerBlock` (150) | `TensorMapLargeTensorMinSize` (160) |
| `cudaDeviceProp` fields | not read | (baseline) | unchanged | unchanged | unchanged (compared 13.2 with 13.5) |
| `CUresult` added | not read | (baseline) | 918 `GRAPH_RECAPTURE_FAILURE` | 919 `FABRIC_NOT_READY`, 227 `INSUFFICIENT_LOADER_VERSION`, 47 `MULTICAST_RESOURCE_FULL` | none |
| graph node types added | not read | (baseline) | none | none | `EXTERNAL_ENGINE`, `FABRIC_CPY_BATCH`, `MEMCPY_BATCH` |
| NVRTC | not read | (baseline) | `nvrtcInstallBundledHeaders`, `nvrtcGetBundledHeadersInfo`, `nvrtcRemoveBundledHeaders` | none | none |
| nvJitLink | `_13_1` names | `_13_2` names | `nvJitLinkGetLinkedLTOIR`, `nvJitLinkGetLinkedLTOIRSize` | none | none |
| cuBLAS / cuBLASLt | not read | (baseline) | not read | not read | `cublasLtMatmulAlgoGetHeuristicForStream`, `cublasLtMatmulAlgoCheckForStream` (13.2 to 13.5 compared) |
| cuSOLVER | not read | (baseline) | none | `cusolverDnXsytrf`, `Xhetrf`, `Xhetrs` and their `_bufferSize` | `cusolverDnXsygvStridedBatched` and `_bufferSize` |
| cuSPARSE | not read | (baseline) | `cusparseSpGEAM` family (5) | none | 15: `cusparseSpMVGeneric` family, `cusparseSpMatConvert` family, `cusparseSpMatGet/SetPointers`, `cusparseSpMatGetSizes` |
| CUPTI | not read | (baseline) | 9 (`_v2` activity enables and records, timestamp, device-partition info) | 4 (`cuptiClockControl*`, `cuptiGetCudaEventId`) | none |
| NVML | not read | (baseline) | 3 | 15 | 9 |
| cuRAND, cuFFT | not read | (baseline) | cuRAND none | cuRAND none | cuRAND none; cuFFT none (13.2 against 13.5) |
| PTX ISA version, new SASS, fatbin and cubin format | not read | not read | not read | not read | not read: `ptxas` of 13.5 contains the text "PTX version 9.5"; the parser takes `.version` as a word with no upper bound (`src/ptx/parser.cpp`), so a newer version is not refused by itself; whether an instruction or modifier of those PTX versions is missing was not examined |

`cudaFabricOpErrorStatusCount` and `cudaFabricOpErrorStatusGet` appear in the 13.3 headers but only in
`cuda_device_runtime_api.h`, as device-side functions; the runtime library does not export them and nothing was added.

## The finding that matters most

`nvJitLink.h` of every 13.x toolkit turns each call into an inline wrapper around a name carrying the toolkit's minor:
`nvJitLinkCreate` calls `__nvJitLinkCreate_13_1` under 13.1, `_13_2` under 13.2, and so on (read in the headers of 13.0, 13.1,
13.2, 13.3, 13.4 and 13.5). The library exported only the `_12_0` and `_13_0` families, so a program built with a 13.1 or
newer header and linked with `-lnvJitLink` imported names this library did not have and failed to load. Fixed: the
families `_13_1` to `_13_5` are exported (`nvidia/src/nvjitlink_api.cpp`).

The same reading of the 13.4 and 13.5 `cudaTypedefs.h` found that a runtime of those versions resolves `cuGraphAddNode` and
`cuGraphNodeSetParams` through `cuGetProcAddress` at its own version (13040), which `driver_proc_versions.inc` answered with
nothing (the table was made from the 13.2 headers), so the graph calls of such a runtime would have resolved to the older forms
or to nothing (what a 13.4 or newer static cudart does with the answer was not examined). Fixed: the table was regenerated from the 13.5 headers
(`scripts/gen_driver_proc_versions.py`, which only reads headers), and `cuGraphAddNode_v3` and `cuGraphNodeSetParams_v2`
exist and do what the forms before them do. The header does not say how the new forms differ; if they differ in behaviour,
that is not modelled.

## What changed, and what each answer rests on

| Change | Source of the answer |
|---|---|
| `__nvJitLink*_13_1` to `_13_5`, the two LTO-IR functions | Headers of 13.1 to 13.5. The LTO-IR calls answer `NVJITLINK_ERROR_LTO_NOT_ENABLED` without `-lto` (as the header documents) and `NVJITLINK_ERROR_INTERNAL` with it, since this library never produces LTO-IR. Not measured. |
| `cuGraphAddNode_v3`, `cuGraphNodeSetParams_v2` | Forward to the earlier forms (same parameter lists in the header). Not measured. |
| Driver `cuLogicalEndpoint*`, `cuStreamBeginRecaptureToGraph` (+ `_ptsz`), `cuCheckpointOperationComplete`, `cuDeviceGetClique*`, `cuDeviceGetFabricClusterUuid`, `cuMemGetLocationInfo`, `cuFabricCpyBatchAsync` (+ `_ptsz`), `cuTensorMapSetAllocationClass`; runtime `cudaStreamBeginRecaptureToGraph` (+ `_ptsz`), `cudaMemGetLocationInfo` | Exported, answer `NOT_SUPPORTED` once on stderr. The header gives parameter lists and no results; nothing is claimed about what a card answers. |
| NVRTC bundled headers | Info call succeeds with `available = 0`; install and remove fail with `NVRTC_ERROR_BUILTIN_OPERATION_FAILURE` and a message; null or undefined flags are `NVRTC_ERROR_INVALID_INPUT` (header's documented codes). This NVRTC bundles no headers. |
| `cublasLtMatmulAlgoGetHeuristicForStream`, `cublasLtMatmulAlgoCheckForStream` | The header says the stream is context only and gives the same status codes, so they answer what the calls without a stream answer. |
| Error names 47, 227, 917, 918, 919 | The names and numbers are the headers'; the descriptions are written here. 917 is in the 13.2 header and was missing before. |
| `driver_proc_versions.inc` | 24 rows added by the generator from the 13.5 typedef headers. |

Test: `nvidia/tests/unit/test_newer_cuda_exports.cpp` (ctest `test_newer_cuda_exports`) spells its own prototypes, so it needs
no toolkit. `nvidia/tests/data/newer_cuda_exports.txt` lists every name found, by library, with what was done. The existing
`lint_driver_proc_versions` and `lint_header_exports` fail on a toolkit newer than the table or the shim; they run when CI's
toolkit is.

## Still missing (found, not fixed)

* cuSOLVER (12 names), cuSPARSE (20), CUPTI (13) and NVML (28) are exported since 2027-01-01, so a program that names one
  loads and binds, but **none of them is implemented**: each answers its library's "not supported" code
  (`nvidia/src/newer_cuda/`). The one exception is `cuptiGetTimestamp_v2`, which answers as `cuptiGetTimestamp` does. A
  program that needs one of these results still cannot run. `cusolverDnXpolar` and `cusolverDnXstedc` (with their
  `_bufferSize`) were not in the 2026-12-08 count.
* `CUdevice_attribute` 149 to 161: still refused with `CUDA_ERROR_INVALID_VALUE` as a 13.0 driver refuses every number it does
  not know. Answering them is a choice of which driver version the simulator presents, and values for the non-boolean ones
  (locality domains, oversized shared memory, tensor-map large-tensor size) are not in the headers beyond a sentence.
* The 13.5 graph node types (`MEMCPY_BATCH`, `FABRIC_CPY_BATCH`, `EXTERNAL_ENGINE`): `cuGraphAddNode` refuses them
  (`default: return kNotSupported`).
* PTX and SASS of the newer ptxas and the cubin and fatbin format of the newer nvcc: not examined.

## What a CPU host run still has to cover

On an Ubuntu 24.04 CPU host (no driver), with `cuda-toolkit-13-1` to `-13-5` installed side by side: build the simulator once per
toolkit (the library reads `CUDART_VERSION`; `runtime_133.inc` and `nvrtc_api.cpp` compile differently from 13.3 and 13.4 on);
run the `nvcc` part of ctest, `lint_header_exports`, `lint_driver_proc_versions` and `lint_driver_arg_sizes` against each toolkit's
`include`; build and run CUDA Samples, the HeCBench subset and `tests/version-matrix/` with each toolkit's `nvcc` for
`sm_75` to `sm_120` including `sm_100a`; and add nvJitLink, NVRTC, cuSOLVER, cuSPARSE, a graph with `cudaGraphAddNode` and a
cuGetProcAddress program to the version matrix.
The version matrix rows are in place; the rest is still to do. A `ci-image` build with `CUDA_VERSION=13.5` is needed only if
an image is wanted (`docs/docker.md`).
