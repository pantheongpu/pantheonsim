# CuPy, JAX and TensorFlow under turbo (round 36 part C7, patch 0192)

`VGPU_HOST_GPU_FRAMEWORKS=1`, off unless set. Not one of the defaults. A10G (g5.2xlarge, driver 620.70), simulated card `nvidia/a10g`. CuPy 14.3.0, JAX 0.12.2
(`jax[cuda12]`; the `cuda13` wheels were also run), TensorFlow 2.22.1 (`tensorflow[and-cuda]`), each in a venv of its own. "Exact" is the simulator alone with no
card in sight. Programs: `scripts/r36-w7-frameworks/fw36.py`. Data: `docs/frameworks-r36-data/`.

## Result

All three start, see the card and run the whole correctness set under turbo:

| framework | cases that pass, exact | cases that pass, turbo | needs |
|---|---|---|---|
| CuPy, built from source | 9 of 9 | 9 of 9 | the build below |
| JAX | 8 of 8 | 8 of 8 | the switch; patches 0189, 0193 and 0195 |
| TensorFlow | 9 of 9 | 9 of 9 | patches 0189 and 0193; the switch only for its convolutions on the card |

"Pass" is that the case runs to its end; how near its values are to native's is in the table of values. CuPy's old random numbers are not the card's. No launch failed
on the card. The wheels of JAX and TensorFlow for CUDA 12 need a simulator built with CUDA 12. CuPy's own wheels still do not start.

## The first failure of each

| framework | what failed first | in exact mode too | whose | now |
|---|---|---|---|---|
| CuPy, the wheels | error 103 at `runtime.getDevice`: NVIDIA's runtime is linked into CuPy and `cuda-bindings` as a static library, so it never calls the simulator's `libcudart` | yes | public simulator | built from source against the shared runtime, it runs (below) |
| JAX, `cuda12` or `cuda13` | the process ends in `cuda_context.cc`: "Not able to get the device_ordinal for ptr" (`cuPointerGetAttribute` on memory mapped with `cuMemMap`) | yes | public simulator | answered with the switch |
| JAX, next | wrong matmul results: `cp.async` with a predicate as its fourth operand was read as a register | yes | public simulator | right with the switch |
| JAX, next | the convolution: a cuDNN plan could not be made again from its text | yes | public simulator | done with the switch |
| JAX, under turbo only | crash in `getenv` while the driver starts | no | turbo, patch 0189 (part A7) | fixed there |
| JAX and TensorFlow, under turbo only | errors 1 and 700, or silent wrong results, from a module loaded after another was unloaded | no | turbo, patch 0193 (`turbo/docs/modkey-r36.md`) | fixed, no switch |
| JAX and TensorFlow, under turbo only | their convolutions ran on the host, because cuDNN was looked for beside PyTorch only | no | turbo | found with the switch |
| JAX, after that | `Check failed: PyGILState_Check()`: cuDNN opened the simulator's cuBLAS (`turbo/docs/nsnames-r36.md`) | no | turbo, patch 0195 | fixed, no switch; CUDA 12 PyTorch had it too |
| JAX, a convolution training step | "Failed to set CUDA graph child node params" (`cuGraphExecNodeSetParams`) | yes | public simulator | done with the switch |
| TensorFlow with a simulator built with CUDA 13 | error 103: the wheels ask for `libcudart.so.12`, our library is called `.so.13`, and NVIDIA's own was loaded | yes | public simulator | build the simulator with the CUDA major version of the wheels |

TensorFlow does not link the runtime statically. I first reported that it did; its `cuda*` symbols are stubs that open `libcudart.so.12`.

## What the switch does

1. `cuPointerGetAttribute(s)` and `cuMemGetAddressRange` know memory mapped with `cuMemMap`. For an address that is no allocation the answer is the driver's 500.
2. `cp.async`: a predicate as the fourth operand (true writes zeros, false copies), and sizes that are no power of two. Both checked against the card.
3. A cuDNN execution plan is made again from its serialized text.
4. The card's cuDNN is looked for in `<site-packages>/nvidia/cudnn/lib` when TensorFlow or JAX is loaded.
5. `cuGraphExecNodeSetParams` takes a child graph. XLA gives a library call inside a graph its new addresses that way (JAX's convolution training step).
6. A launch that fails on the card also prints its grid, block, shared memory and parameter count.

## Crash in getenv, a second reproducer for patch 0189

`crash.sh`, one small program started again and again:

| program | without 0189 | with part A7's branch (3750cc666) |
|---|---|---|
| JAX `cuda12` | 7 of 8 died | 0 of 30 |
| JAX `cuda13` (earlier build) | 8 of 8 died | not counted |
| TensorFlow, one case | 0 of 8 died | 0 of 30 |

TensorFlow's full set did die of it without 0189, so its two counts say little.

## Building CuPy against the shared runtime

The recommended way to run CuPy today. No CUDA Python packages may be installed: `cuda-bindings` links the runtime statically as well.

```
git clone --recursive --branch v14.3.0 https://github.com/cupy/cupy && cd cupy
sed -i "s/\['pthread', 'rt', 'dl'\] if/['pthread', 'rt', 'dl', 'cudart'] if/; s/\['cudart_static'\]/[]/" install/cupy_builder/_features.py
export CUDA_PATH=/usr/local/cuda-13.0 CUPY_USE_CUDA_PYTHON=0 CUPY_NUM_BUILD_JOBS=5
pip install "setuptools>=77" wheel "Cython>=3.2,<3.3" "scipy<1.19" numpy fastrlock && pip install -v .
```

`CUDA_PATH` must also be set when CuPy runs.

### Not built: a proposal for the CuPy wheels

This waits for the user's decision. Nothing of it was built or run.

- The wheels carry the runtime's public functions (`cudaXxx`, `__cudaXxx`, about 458 a module) as local symbols in the symbol tables of their extension modules.
  When such a module is loaded, the first 12 bytes of each of those functions would be overwritten, in this process's memory only, with a jump to the function of
  the same name in the simulator's `libcudart`. Functions with less room than that are left alone, and NVIDIA's own libraries (`libcu*`, `libnv*`) are skipped.
- The hook would be a `__gmon_start__` in our `libcudart`, which each library's `_init` calls before its constructors.
- `cuda-bindings` is stripped. There the named pointers in its Cython table (`__pyx_capi__`) would be replaced.
- Risks: it changes NVIDIA's code in memory, it depends on symbol names NVIDIA can remove at any time, and it needs a licence review.

## Correctness against native

Equal bytes, or the largest difference (and the largest value). Native against native a second time is the floor.

| case | CuPy exact | CuPy turbo | JAX exact | JAX turbo | TensorFlow exact | TensorFlow turbo |
|---|---|---|---|---|---|---|
| elementwise | same | 1.2e-7 (1) | same | same | same | 1.2e-7 (1) |
| matmul | 1.1e-4 (110) | 1.1e-4 (110) | same | same | same | 2.9e-4 (110) |
| FFT | 5.4e-5 (210) | same | 5.4e-5 (210) | same | 5.4e-5 (210) | same |
| sort | same | same | same | same | same | same |
| reductions | same | same | 1.4e-4 (170) | 1.4e-4 (170) | same | same |
| convolution | same | same | 9.5e-6 (37) | 1.1e-5 (37) | 0.012 (37) | 0.012 (37) |
| its gradient | not in the set | not in the set | 0.98 (2.7e4) | 0.98 (2.7e4) | 7.4 (2.7e4) | 7.5 (2.7e4) |
| random numbers | other numbers (old API), same (new API) | the same as exact | same | same | same | same |
| linear algebra | 3.8e-6 (19) | 3.8e-6 (19) | 3.8e-6 (19) | 3.8e-6 (19) | 1.9e-6 (19) | 1.9e-6 (19) |
| XLA program | | | | | 1.0e-4 (2) | same |

Native against native: CuPy the same everywhere; JAX's sum 1.4e-4 (170), so its reduction row is the card's own noise; TensorFlow's gradient 0.0039 (2.7e4), so
its row is not. CuPy's convolutions are `cupyx.scipy`'s `convolve2d` and `ndimage.convolve`, kernels of its own and not cuDNN. The exact columns are from an earlier build of the same patches. A turbo
row of JAX or TensorFlow in another run can differ in the last place (1.5e-8, 1.5e-5).

CuPy's old `RandomState` draws differ because the simulator's cuRAND makes one stream of its own for every generator type (`engine/nvidia/docs/libraries.md`); the
distribution is right, the numbers are not the card's. `default_rng`, JAX's and TensorFlow's generators are kernels and give native's bytes.

## Times

Milliseconds a step: the median of 5 kept rounds after 2 warm ones, each round ended by reading a value back. Native: both runs. "First" starts with nothing learned, "second"
is the next process, which has what the first one learned about where launches run faster.

| step | native | turbo, first | turbo, second |
|---|---|---|---|
| CuPy, matmul loop | 0.163, 0.161 | 0.161 | 0.163 |
| CuPy, MLP training | 2.38, 2.37 | 2.38 | 2.39 |
| CuPy, `convolve2d` | 0.148, 0.148 | 0.149 | 0.149 |
| JAX, matmul loop | 0.100, 0.109 | 0.419 | 0.158 |
| JAX, MLP training | 1.33, 1.33 | 2.18 | 2.92 |
| JAX, convolution training | 0.505, 0.506 | 0.901 | 0.926 |
| TensorFlow, matmul loop | 0.290, 0.283 | 7.93 | 0.318 |
| TensorFlow, MLP training | 1.96, 1.96 | 6.19 | 4.26 |
| TensorFlow, convolution training | 0.860, 0.861 | 1.26 | 1.02 |

CuPy runs at native speed. JAX's convolution and MLP steps take 1.6 to 2.2 times native's time and its MLP is uneven between processes: 2.13 to 2.92 in four, 2.74 and 4.83
with `XLA_PYTHON_CLIENT_PREALLOCATE=false`. TensorFlow's MLP moved from 2.9 to 5.6 within one run. Why is not looked into.

JAX's `block_until_ready` can return under turbo before the card has done the work (rounds of 0.2 ms, where native needs 1.33). Values read afterwards are right, but a
JAX program that times itself with it reads too little.

## XLA's autotuner

XLA times several variants of each matmul, and starts each measurement with a "delay kernel" that spins until the host sets a flag. A launch is finished here before
the call returns, so the flag never comes and the kernel runs to its limit: about 8 s in the simulator, 0.12 s on the card. The first matmul of a JAX or TensorFlow
XLA program therefore takes minutes. Ways out:

- `XLA_FLAGS=--xla_gpu_autotune_level=0`: no measurements.
- `VGPU_HOST_GPU_ALL=1` sends every launch, these too.

`XLA_PYTHON_CLIENT_PREALLOCATE=false` does not help here (JAX's first matmul: 137 s with it, 140 s without). It does send more of the other launches to the card.
JAX takes 75% of the memory as one block at its start, and turbo's cost rule counts all 17 GB as bytes to copy for a launch: 264 launches on the card and 163 in
the simulator, against 374 and 53 without the block.

## For the public simulator (not changed here)

1. Pointer queries on `cuMemMap` memory (JAX ends at its start). `cuMemGetAddressRange` answers 1, not 500, for an address that is no allocation, and does not know
   registered or pinned host memory.
2. `cp.async` with a predicate operand gives wrong results without a message; sizes 3, 5, 6 and 7 are refused.
3. A program with a static CUDA runtime (the CuPy and `cuda-bindings` wheels) gets error 103.
4. The shims have the names of one CUDA major version. With wheels of another, NVIDIA's own runtime is loaded and the 103 message blames a static runtime.
5. A cuDNN execution plan cannot be made from its text (JAX's convolutions need it).
6. cuRAND: one stream for all generator types.
7. `cuPointerGetAttribute` attribute 14 is not implemented and prints a line at every question; JAX asks it often.
8. XLA's delay kernel runs about 8 s (above). A process can hang after a kernel of XLA's failed.
9. `libcudart` lacks functions of CUDA 13.5: EGL, VDPAU, `cudaExecutionCtx*`, green contexts, `cudaLaunchHostFunc_v2`, the copies with attributes.
10. `cuGraphExecNodeSetParams` refuses a child graph (CUDA_ERROR_NOT_SUPPORTED), which `cuGraphExecChildGraphNodeSetParams` takes. JAX's convolution training step ends there.
11. `launches_graphs()` in `driver_api.cpp` keeps a map by kernel address that is never cleared: the same fault as patch 0193's, in the public code.

## Proofs

Tree: c997a5918, this branch with `r36-pr2` at 11d26ef0a, clean builds with CUDA 13.0, against `r36-pr2` at 11d26ef0a. Patches 0192 and 0195 together.

| check | switch unset | `VGPU_HOST_GPU_DEFAULTS=0` | `VGPU_HOST_GPU_FRAMEWORKS=1` |
|---|---|---|---|
| turbo unit tests | 203 of 203, `test_turbo_frameworks_r36` with the switch too | | |
| stand-in suites | 20 of 20 | | 20 of 20 |
| 140 files, no card | 0 different | 0 different | 0 different |

`apply.sh` applies every patch, `check.sh` 615 files, turbo-lint ok. On the same tree built with CUDA 12.9, on the card: JAX 8 of 8, TensorFlow 9 of 9, and
`run_host_gpu_r36_nsnames_card.sh` 0 of 3 failed; CuPy 9 of 9 on the CUDA 13.0 build. The times are from the build before that merge (dda3a1646).

## Not tested

The CuPy wheels with a changed runtime (the proposal above is not built), several devices, other cards, training to an end, XLA's compilation cache between processes, JAX's
`cuda13` wheels on the last tree (they ran on an earlier one: 8 of 8), and why JAX and TensorFlow are slower than native.
