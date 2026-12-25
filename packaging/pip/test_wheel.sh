#!/usr/bin/env bash
# What a user does with the wheel on a bare machine, run inside a clean container (.github/workflows/packaging.yml):
#
#   test_wheel.sh <wheel> [<prebuilt driver-API program>]
#
# It installs python3 and the venv module (the only things a bare image lacks), makes a virtual environment, installs the
# wheel into it with no index (nothing comes from the network but apt's python3), and checks that the simulator runs with
# no compiler on the machine, without LD_LIBRARY_PATH, and without shadowing a real driver's tools.
set -euo pipefail
wheel="${1:?usage: test_wheel.sh <wheel> [<driver-api program>]}"
prog="${2:-}"

export DEBIAN_FRONTEND=noninteractive
for attempt in 1 2 3; do
  apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 python3-venv ca-certificates && break
  [ "$attempt" = 3 ] && exit 1
  sleep 20
done
. /etc/os-release
echo "== $PRETTY_NAME, glibc $(ldd --version | head -1 | awk '{print $NF}'), python $(python3 --version)"

# A bare machine: no compiler of any kind, no CUDA, no ROCm, no driver.
for c in gcc g++ cc c++ nvcc hipcc nvidia-smi rocm-smi; do
  if command -v "$c" > /dev/null; then echo "this machine has $c; the test wants a bare one" >&2; exit 1; fi
done

python3 -m venv /tmp/venv
/tmp/venv/bin/pip install --no-index --no-deps "$wheel"
/tmp/venv/bin/pip check
/tmp/venv/bin/pip list | grep -i pantheonsim

export PATH="/tmp/venv/bin:$PATH"
unset LD_LIBRARY_PATH VGPU_SHIM_DIR
command -v vgpu

vgpu --version
vgpu list-gpus | head -5
vgpu list-gpus | grep -q 'nvidia/h100'
vgpu list-gpus | grep -q 'amd/mi300x'

# The built-in kernel on a simulated NVIDIA and a simulated AMD GPU.
vgpu demo vectoradd --gpu nvidia/h100 | tee /dev/stderr | grep -q '^PASS'
vgpu demo vectoradd --gpu amd/mi300x | tee /dev/stderr | grep -q '^PASS'

# A program that arrives built (the CUDA driver-API vector add the repository's tests use), run by `vgpu run`.
if [ -n "$prog" ]; then
  cp "$prog" /tmp/vector_add_driver
  chmod +x /tmp/vector_add_driver
  vgpu run --gpu nvidia/h100 /tmp/vector_add_driver | tee /dev/stderr | grep -q '^PASS'
fi

# The package has the drop-ins under their own names, and a bare nvidia-smi is not in the environment's bin/.
test ! -e /tmp/venv/bin/nvidia-smi && test ! -e /tmp/venv/bin/rocm-smi && test ! -e /tmp/venv/bin/amd-smi
VGPU_GPU=nvidia/h100 vgpu-nvidia-smi -L | grep -qi h100
bindir="$(python3 -m pantheonsim --bin-dir 2>/dev/null || /tmp/venv/bin/python -m pantheonsim --bin-dir)"
VGPU_GPU=nvidia/h100 "$bindir/nvidia-smi" -L | grep -qi h100

# The libraries find one another with no LD_LIBRARY_PATH: the RUNPATH of each is its own directory.
shim="$(/tmp/venv/bin/python -m pantheonsim --shim-dir)"
n=0
for f in "$shim"/*.so.*; do
  n=$((n + 1))
  if out="$(ldd "$f" 2>&1 | grep 'not found')"; then echo "unresolved in $f: $out" >&2; exit 1; fi
done
echo "all $n shim libraries resolve their dependencies"
ls "$shim"/libcudart.so.* "$shim"/libcuda.so.1
echo "PASS: the wheel installs and runs on $PRETTY_NAME"
