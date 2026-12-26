# Python JIT frameworks

Numba, Triton and CuPy all end up producing GPU code at runtime, and all three
produce PTX along the way. VirtualGPU consumes PTX, so the only question for
each is whether it will hand the PTX over — and the three answers are
different.

| Framework | Works | How it reaches the interpreter |
| --- | --- | --- |
| Numba | yes, unmodified | its own PTX, assembled through the driver's JIT link API |
| Triton (and `torch.compile`) | yes, unmodified under `vgpu run` / `vgpu shell` | its own PTX, passed through `vgpu-ptxas` in place of a cubin |
| CuPy | yes, built from source; not the pip wheels | NVRTC, after `scripts/build-cupy.sh` |

## Numba

Nothing to configure. Point `LD_LIBRARY_PATH` at the shim and run:

```bash
VGPU_GPU=nvidia/a10 LD_LIBRARY_PATH=/path/to/build/shim python your_program.py
```

Numba talks to `libcuda` directly and loads no CUDA runtime at all, so it
touches none of the fatbin or host-registration machinery the rest of the shim
exists for. Three things had to be true for it to work:

- **Every `cuIpc*` symbol must exist.** Numba resolves the IPC family during
  `cuInit` and fails at import if a symbol is missing — before it will report a
  device, let alone launch anything. The family is implemented: a memory handle
  names the shared file that backs the allocation, so a second process can open
  it (`cuIpcGetMemHandle`, `cuIpcOpenMemHandle`, `cuIpcCloseMemHandle`); an event
  handle carries its origin only, since every operation has finished by the time
  the call that started it returns.
- **The JIT link API must produce something loadable.** Numba compiles Python to
  PTX itself and then calls `cuLinkCreate` / `cuLinkAddData` / `cuLinkComplete`
  to turn it into a module image. On hardware that image is a cubin. Here the
  module loader consumes PTX, so `cuLinkComplete` merges its PTX inputs and
  returns the merged text — everything the caller does with the result still
  works, because the result is genuinely what the loader wants.
- **`CU_JIT_INPUT_LIBRARY` takes the device runtime, and only that.** A program whose kernels launch kernels
  links `libcudadevrt.a` (LuisaCompute does so at start-up, to test whether indirect dispatch works). The simulator
  implements the device runtime itself (`cudaGetParameterBufferV2`, `cudaLaunchDeviceV2` and the rest resolve by name
  when a kernel calls them), so the archive is recognized by its member (`cuda_device_runtime.o`) and adds nothing to
  the merged module; the kernel that launches a child then runs. Any other archive would be code to link in, and is
  refused with `CUDA_ERROR_NOT_SUPPORTED` rather than dropped. `nvidia/tests/c_harness/link_devrt.c` checks both.

Numba's PTX also needed three things the parser did not have: `.common` linkage
(a tentative definition — zero-initialised, merged at link time — which Numba
emits once per kernel), decimal integer literals above `INT64_MAX` (ptxas prints
the float sign-bit mask that way), and the extended-precision carry family
(`add.cc`/`addc`, `sub.cc`/`subc`, `mad.lo.cc`/`madc.hi`), which is how Numba
builds 64-bit index arithmetic.

## Triton

Triton runs `ptxas` itself and loads the cubin. VirtualGPU runs a cubin's SASS
(nvidia/docs/sass.md), but Triton's kernels have been checked on the PTX path,
so under `vgpu run` and `vgpu shell` they still take it, with nothing to change.
Those commands point Triton's ptxas (`TRITON_PTXAS_PATH`, and
`TRITON_PTXAS_BLACKWELL_PATH`, which Triton uses for sm_100 and later) at
`build/bin/vgpu-ptxas`, which writes the PTX, NUL terminated, where the cubin
would go; `cuModuleLoadData` loads PTX from there as from anywhere. Its
`--version` answers with the real ptxas's release, which Triton reads to pick
the PTX version it emits. A ptxas the program's environment names already is
left alone.

That is what makes `torch.compile` work: Inductor generates Triton kernels, and
they go through the same path. Checked on the simulated RTX 5090 against the
CPU: fused pointwise and reduction kernels, softmax, cross entropy, attention,
RMSNorm, LayerNorm and GELU in an MLP, fp16 and bf16, integer arithmetic,
`where`/`clamp`, transposes and cumsum/argmax. Triton's Blackwell output
brought in three PTX forms: packed single precision (`add/sub/mul/fma.f32x2`),
the cache-policy operand of `.L2::cache_hint` loads and stores, and `_` in an
unpacking `mov`.

Outside those commands, or with a Triton that should not see a different
ptxas, the older route still works -- one line in the program:

```python
import vgpu_triton; vgpu_triton.install()
```

with `nvidia/tools/` on `sys.path`. Everything after that is ordinary Triton.

`vgpu_triton.available()` says whether the installed Triton is new enough;
releases predating `knobs.runtime.add_stages_inspection_hook` can only be driven
through `ptxas`, and there is nothing to do with the cubin that produces.

The hook ends Triton's compilation pipeline at PTX instead of letting it
assemble a cubin. It uses `knobs.runtime.add_stages_inspection_hook`, Triton's
own documented extension point for rewriting stages, so it depends on one public
name and nothing else. A Triton left with the real ptxas produces cubins, which
run on their SASS.

`tl.dot` works, which means Triton's tensor-core path works: it emits
`ldmatrix.sync.aligned.m8n8.x4.shared.b16`, the form that names the shared space
in the instruction rather than converting the address first, and `mma.sync`
underneath.

## CuPy

The CuPy from `pip install cupy-cuda12x` does not work. It links the CUDA runtime
**statically** rather than loading `libcudart.so`, so `LD_LIBRARY_PATH` never
reaches it. Its embedded runtime asks the driver for the undocumented export
tables (`cuGetExportTable`) during startup and fails at `cudaGetDeviceCount`
with `cudaErrorSoftwareValidityNotEstablished`, before it has compiled a single
kernel. Passing that self-test needs values that have no public specification
([dark-api.md](dark-api.md)). A plain source build fails the same way, because
CuPy links `libcudart_static.a` by its full path.

In GitHub Actions, the action does all of this: give it `cupy: '14.3.0'` and a `cuda-toolkit` version
([github-action.md](../../docs/github-action.md)). By hand, a source build that links the shared runtime works:

```bash
python3 -m venv venv && . venv/bin/activate
/path/to/pantheonsim/scripts/build-cupy.sh 13.6.0 wheels
pip install wheels/cupy-*.whl
export CUDA_PATH=/usr/local/cuda-12.9   # your toolkit
vgpu run --preload --gpu nvidia/h100 python your_program.py
```

The script needs NVIDIA's toolkit packages (not Ubuntu's
`nvidia-cuda-toolkit`). It changes neither CuPy nor the toolkit: the build sees
the toolkit through a directory of links in which `libcudart_static.a` is a
linker script naming `libcudart.so`. `--preload` is required because CuPy's
modules carry an RPATH to the toolkit, which would otherwise win over
`LD_LIBRARY_PATH`. `CUDA_PATH` is needed because CuPy compiles kernels at run
time and looks for the CUDA headers beside `nvcc`, which in a PantheonSim job is
the simulator's. For CuPy 14 the script also sets `CUPY_USE_CUDA_PYTHON=0`, a
switch CuPy marks as deprecated, so a later CuPy may need another way.

Building takes several minutes, so cache the wheel in CI. A project's `pip
install` can replace it with the pip wheel if the project depends on
`cupy-cuda12x`: install the project without that dependency, and check with
`pip list` that only `cupy` is installed.

## Running the tests

```bash
VGPU_PY=/path/to/python-with-numba-and-triton ctest -R jit_frameworks
```

The test skips cleanly when neither framework is installed.
