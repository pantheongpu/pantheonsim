# NVIDIA's cuDNN got the simulator's cuBLAS (round 36 part C7, patch 0195)

No switch: this is a correctness fix in the card path that ships.

## What was wrong

The cuDNN of a CUDA 12 wheel opens `libcublasLt.so.12` by name at the first call that needs it. Turbo mode loads the card's libraries beside the card's driver, in a
namespace of their own, and the cuBLAS it has there is version 13. So the search for version 12 went on to `LD_LIBRARY_PATH`. A simulator built with CUDA 12 has its
own library of that name there, and it was loaded into the namespace with the rest of the simulator behind it.

Its start-up code took every thread key set apart for the namespace (108). What came after depends on the program:

- PyTorch for CUDA 12: the card's cuSOLVER is refused ("the namespace took thread keys outside those set apart for it") and its calls are computed on the host.
- JAX: a library that does not look at the error uses key 0, which is Python's: `Check failed: PyGILState_Check()` and an abort.

It needs all of: a simulator built with CUDA 12, a CUDA 12 cuDNN, turbo with the card's libraries (the default).

## Measured

`nvidia/tests/e2e/host_gpu_r36_nsnames.py`: twenty convolution steps, then Cholesky, eigenvalues, a solve and singular values of a 512 x 512 matrix, then both in four
threads. A10G, driver 620.70, defaults and `VGPU_HOST_GPU_LIBS2_FORCE=1`. The limit was 300 s; native takes seconds.

| program | build | runs | card's cuSOLVER | ended |
|---|---|---|---|---|
| PyTorch 2.13.0, CUDA 12.9 | before | 7 | refused in 7 | 0 of 7 within 300 s |
| PyTorch 2.13.0, CUDA 12.9 | with the patch | 6 | used in 6 | 6 of 6 |
| PyTorch 2.14.1, CUDA 13.0 | before | 6 | used in 6 | 6 of 6 |
| PyTorch 2.14.1, CUDA 13.0 | with the patch | 3 | used in 3 | 3 of 3 |
| JAX 0.12.2, CUDA 12 (`VGPU_HOST_GPU_FRAMEWORKS=1`), eight cases | with the patch | 10 | used | 10 of 10 |
| TensorFlow 2.22.1 (the same switch), four cases | with the patch | 10 | used | 10 of 10 |

With the patch both PyTorch programs send 44 convolution calls and 84 solver calls to the card, none refused. Against native (CUDA 12.9): the convolution and the
singular values have the same bytes; the gradient differs by 4.5e-5 (largest value 2.4), Cholesky by 9.5e-6 (34), the eigenvalues by 4.9e-4 (2600), the solve by 2.6e-9.
Six of the seven runs before were on a build with part A7's branch, one on `r36-pr2` at fb4de231b.

## The change

`vgpu/host_gpu_r36_nsnames.hpp`: before the card's cuDNN is loaded, NVIDIA's own `libcublasLt.so.12` is loaded into the namespace by its path, so the search by name finds
it. It is looked for beside cuDNN, in the wheels beside its wheel, then in the directories turbo mode searches. If it is nowhere and this cuDNN names it, the card's cuDNN
is not used, and the message says why. Nothing happens when no directory of `LD_LIBRARY_PATH` has a library of that name, as with a simulator built with CUDA 13.

## Open: libnvrtc

(Closed in round 37: patch 0208, `turbo/docs/libresolve-r37.md`. It did go wrong, with the cuDNN 9.28 of PyTorch for CUDA 12.9 when `cudnn.benchmark` times every engine.)

cuDNN (`libnvrtc.so.%d`, `.12`, `.13`), cuBLASLt and cuFFT have the name of `libnvrtc` in them too, on CUDA 12 and CUDA 13, and the simulator has a library of that name in
both. A search for it would end the same way. In the traces of the loader taken here (PyTorch for CUDA 12 and 13, JAX) it did not happen: none of these calls had them
compile a kernel. It is not fixed, because of the thread keys:

| in the namespace | keys |
|---|---|
| set apart | 108 |
| the driver, cuDNN, and cuSOLVER with its `nvJitLink` (38) | 84 (PyTorch, CUDA 13), 82 (JAX, TensorFlow), 42 (PyTorch, CUDA 12: an older cuDNN) |
| left | 24 at the least |
| `libnvrtc` at its start | 40 |

Loading `libnvrtc` ahead would need more keys set apart in every turbo program. Setting apart 236 worked in the runs where it was tried (JAX, 122 used); it has no proofs.

## Tests

- `test_turbo_nsnames_r36`: whether there is anything to do, the places looked at, and the search for the name in a file.
- `run_host_gpu_r36_nsnames_card.sh`: the program above, 3 runs. It skips without a card, a CUDA 12 PyTorch and a simulator built with CUDA 12. Run by hand on a rig.

Proofs: turbo/docs/frameworks-r36.md (unit 203 of 203, stand-in 20 of 20, 140 files 0 different, on c997a5918).

Not tested: a cuDNN 12 whose cuBLAS is missing (only the unit test covers the refusal's parts), the helper process of `VGPU_HOST_GPU_HELPER_LIBS`, other cards.
