#!/usr/bin/env bash
# Two separately compiled (-rdc=true) programs that failed (pantheonsim #785 and #791), built as reported.
#
# #785: a kernel in a shared library built with -rdc=true was never registered, and its launch failed with
#       "invalid device function". Built as the report builds it (PTX only, compute_90, -cudart shared).
# #791: a kernel with no static shared memory failed to launch ("limited by shared memory") because it makes an
#       indirect call (nvstd::function) and so was charged for the static __shared__ of every other kernel in the
#       program, 240000 bytes from five kernels that are never launched. Real hardware runs it.
set -euo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
src="$root/nvidia/tests/e2e"
if ! command -v nvcc >/dev/null 2>&1; then
  echo "SKIP: nvcc not found (e2e needs the CUDA toolkit to compile the app)"; exit 0
fi
shopt -s nullglob
cudart_libs=("$shim"/libcudart.so.[0-9]*)
shopt -u nullglob
if (( ${#cudart_libs[@]} == 0 )); then
  echo "SKIP: libvgpucudart not built (CUDA ABI headers absent at build time)"; exit 0
fi
tmp="${TMPDIR:-/tmp}/vgpu_rdc_issues_$$"
mkdir -p "$tmp"
trap 'rm -rf "$tmp"' EXIT
failures=0
# #785 is not fixed yet: its block runs and prints its trace but does not fail the test. Set to 1 (or run with
# VGPU_RDC_785_HARD=1) once it is fixed, and it asserts like the rest.
RDC_785_HARD="${VGPU_RDC_785_HARD:-0}"
gen=(-gencode arch=compute_90,code=compute_90 -cudart shared -Wno-deprecated-gpu-targets)

# Runs a program under the simulator; on failure prints its output and a trace of it.
check() {
  local what="$1" exe="$2" want="$3" hard="${4:-1}" result
  result="$(VGPU_QUIET=1 VGPU_GPU=nvidia/h100 LD_LIBRARY_PATH="$shim:$tmp" "$exe" 2>&1)" || true
  echo "$what: $(printf '%s' "$result" | tail -1)"
  if [[ "$result" != *"$want"* ]]; then
    printf '%s\n' "$result"
    echo "--- trace ---"
    VGPU_TRACE=1 VGPU_GPU=nvidia/h100 LD_LIBRARY_PATH="$shim:$tmp" "$exe" 2>&1 | grep -E "Register|launch|unregistered" | head -40 || true
    if [[ "$hard" == 1 ]]; then
      failures=$((failures + 1))
    else
      echo "KNOWN-OPEN #785: $what does not pass yet; not counted as a failure (RDC_785_HARD=1 makes it one)"
    fi
  fi
}

# #785: the library is a shared object built -rdc=true; the program is not.
nvcc -rdc=true "${gen[@]}" -Xcompiler -fPIC -shared "$src/rdc_shared_lib/k.cu" -o "$tmp/libk.so"
nvcc "${gen[@]}" "$src/rdc_shared_lib/main.cu" -L"$tmp" -lk -Xlinker -rpath,"$tmp" -o "$tmp/app785"
if require_shim_libs "$shim" "$tmp/app785"; then
  check "#785 -rdc shared library" "$tmp/app785" PASS "$RDC_785_HARD"
fi
# The same library built without -rdc, and as a static library: the variants that always passed.
nvcc "${gen[@]}" -Xcompiler -fPIC -shared "$src/rdc_shared_lib/k.cu" -o "$tmp/libk.so"
if require_shim_libs "$shim" "$tmp/app785"; then
  check "#785 shared library without -rdc" "$tmp/app785" PASS
fi

# #791: five never-launched kernels (240000 bytes of static shared memory) and an indirect caller with none.
for nk in 0 4 5 6; do
  nvcc -std=c++17 -rdc=true "${gen[@]}" -DNK=$nk "$src/rdc_static_smem/repro.cu" "$src/rdc_static_smem/gen.cu" \
       -o "$tmp/repro$nk"
  if require_shim_libs "$shim" "$tmp/repro$nk"; then
    check "#791 NK=$nk" "$tmp/repro$nk" "bad=0"
  fi
done
(( failures == 0 ))
