#!/usr/bin/env bash
# The tests of the conda package, run in a clean environment after the install: the commands execute vgpu.
set -euxo pipefail

vgpu list-gpus | grep -q 'nvidia/h100'
vgpu list-gpus | grep -q 'amd/mi300x'

# The built-in vectorAdd kernel, on a simulated NVIDIA and a simulated AMD GPU (no compiler involved).
vgpu demo vectoradd --gpu nvidia/h100 | tee /dev/stderr | grep -q '^PASS'
vgpu demo vectoradd --gpu amd/mi300x | tee /dev/stderr | grep -q '^PASS'

# `vgpu run` starts a program with the simulated libraries on the library path.
vgpu run --gpu nvidia/h100 /bin/true

# The drop-ins, under their vgpu- names, and the bundled files vgpu finds beside itself.
VGPU_GPU=nvidia/h100 vgpu-nvidia-smi -L | grep -qi 'H100'
test -f "$PREFIX/lib/pantheonsim/shim/libcuda.so.1"
test ! -e "$PREFIX/lib/libcuda.so.1"
if [[ -n "${cuda_compiler_version:-}" && "${cuda_compiler_version}" != "None" ]]; then
  test -f "$PREFIX/lib/pantheonsim/shim/libcudart.so.${cuda_compiler_version%%.*}"
fi
