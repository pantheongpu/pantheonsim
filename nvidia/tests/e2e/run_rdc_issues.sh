#!/usr/bin/env bash
# Two separately compiled (-rdc=true) programs that failed (pantheonsim #785 and #791), built as reported.
#
# #785: a kernel in a shared library built with -rdc=true was never registered, and its launch failed with
#       "invalid device function". Built as the report builds it (PTX only, compute_90, -cudart shared). The cause is
#       nvcc's link stubs colliding at load time, not the runtime; the working link line is asserted (see below).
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
gen=(-gencode arch=compute_90,code=compute_90 -cudart shared -Wno-deprecated-gpu-targets)
# Under a sanitizer-built shim the program and the library carry the same sanitizer, as the other e2e programs do.
read -r -a san <<<"$(shim_sanitizer_nvcc_flags "$shim")"
gen+=("${san[@]}")

# Runs a program under the simulator; on failure prints its output and a trace of it.
check() {
  local what="$1" exe="$2" want="$3" result
  result="$(VGPU_QUIET=1 VGPU_GPU=nvidia/h100 LD_LIBRARY_PATH="$shim:$tmp" "$exe" 2>&1)" || true
  echo "$what: $(printf '%s' "$result" | tail -1)"
  if [[ "$result" != *"$want"* ]]; then
    printf '%s\n' "$result"
    echo "--- trace ---"
    VGPU_TRACE=1 VGPU_GPU=nvidia/h100 LD_LIBRARY_PATH="$shim:$tmp" "$exe" 2>&1 | grep -E "Register|launch|unregistered" | head -40 || true
    failures=$((failures + 1))
  fi
}

# #785: the library is a shared object built -rdc=true; the program is not. The build is the reported one, and on
# nvcc 12.0 its kernel is never registered: every -rdc library and every executable that links one defines
# __cudaRegisterLinkedBinary_<libcudadevrt's module id>, the loader binds the library's call to the executable's
# copy, and the library's own link stub (which registers once it has had both calls) is called once. That is nvcc's
# code, bound before the runtime is called, so it is not the simulator's to repair; what the simulator does is name
# the cause when the launch fails. Whether a toolkit's output still collides is the toolkit's: this build is not
# asserted to fail on 12.x, only that a failure says why; on nvcc 13.0, whose device link of the executable
# no longer includes libcudadevrt (NUM_PRELINKED_OBJECTS 0, no stub symbol of its own to collide with), it passes
# and is asserted to.
nvcc -rdc=true "${gen[@]}" -Xcompiler -fPIC -shared "$src/rdc_shared_lib/k.cu" -o "$tmp/libk.so"
nvcc "${gen[@]}" "$src/rdc_shared_lib/main.cu" -L"$tmp" -lk -Xlinker -rpath,"$tmp" -o "$tmp/app785"
if require_shim_libs "$shim" "$tmp/app785"; then
  out="$(VGPU_GPU=nvidia/h100 LD_LIBRARY_PATH="$shim:$tmp" "$tmp/app785" 2>&1)" || true
  echo "#785 -rdc shared library, as reported: $(printf '%s' "$out" | tail -1)"
  nvcc_major="$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\)\..*/\1/p' | head -1)"
  if [[ "$out" != *PASS* ]]; then
    if [[ "${nvcc_major:-0}" -ge 13 ]]; then
      # nvcc 13.0 does not put libcudadevrt into the executable's device link, so nothing collides and the
      # reported build registers its kernel; a failure here is the simulator's.
      printf '%s\n' "$out"; echo "FAIL: the reported build must pass with nvcc $nvcc_major"; failures=$((failures + 1))
    elif [[ "$out" == *"-Xlinker -Bsymbolic"* ]]; then
      echo "  the failure names the cause (-Bsymbolic)"
    else
      printf '%s\n' "$out"; echo "FAIL: the launch failed without saying why"; failures=$((failures + 1))
    fi
  fi
fi
# The build that works: the library binds its own link-stub symbols (-Bsymbolic).
nvcc -rdc=true "${gen[@]}" -Xcompiler -fPIC -shared -Xlinker -Bsymbolic "$src/rdc_shared_lib/k.cu" -o "$tmp/libk.so"
if require_shim_libs "$shim" "$tmp/app785"; then
  check "#785 -rdc shared library linked -Bsymbolic" "$tmp/app785" PASS
fi
# The same library built without -rdc: the variant that always passed.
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
