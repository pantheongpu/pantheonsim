#!/usr/bin/env bash
# hipBLAS and MIOpen (and rocBLAS through run_rocblas.sh) of a ROCm release, unmodified, on a simulated MI300X: the smallest
# programs that call each (amd/tests/newlibs/), built by that release's hipcc, checked against the host's arithmetic. The
# release is VGPU_ROCM_PATH, else ROCM_PATH, else /opt/rocm; it may be of AMD's legacy stream (/opt/rocm-7.2.4) or the new
# one (a TheRock tarball root, /opt/rocm/core-10.2, or the pip package's devel tree). Skips where there is none with the
# libraries. docs/rocm-newer-releases.md has what each release gave.
set -uo pipefail
build="${VGPU_BUILD_DIR:-build}"
root="$(cd "$(dirname "$0")/../../.." && pwd)"
[[ -x "$build/vgpu" ]] || { echo "SKIP: no $build/vgpu"; exit 0; }
[[ -e "$build/shim/libamdhip64.so.7" ]] || { echo "SKIP: no HIP shim in $build/shim"; exit 0; }
rocm=""
for c in "${VGPU_ROCM_PATH:-}" "${ROCM_PATH:-}" /opt/rocm; do
  [[ -n "$c" && -x "$c/bin/hipcc" && -e "$c/include/hipblas/hipblas.h" && -e "$c/include/miopen/miopen.h" ]] && { rocm=$c; break; }
done
[[ -n "$rocm" ]] || { echo "SKIP: no ROCm with hipBLAS and MIOpen found (set VGPU_ROCM_PATH)"; exit 0; }
export ROCM_PATH=$rocm HIP_PATH=$rocm
export HIP_CLANG_PATH=$([[ -d $rocm/lib/llvm/bin ]] && echo "$rocm/lib/llvm/bin" || echo "$rocm/llvm/bin")
export HIP_DEVICE_LIB_PATH=$([[ -d $rocm/amdgcn/bitcode ]] && echo "$rocm/amdgcn/bitcode" ||
                             ls -d "$rocm"/llvm/lib/clang/*/lib/amdgcn/bitcode "$rocm"/lib/llvm/lib/clang/*/lib/amdgcn/bitcode 2>/dev/null | head -1)
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
fail=0
for p in hipblas:hipblas miopen:MIOpen; do
  prog=${p%%:*} lib=${p#*:}
  if ! "$rocm/bin/hipcc" -O2 -std=c++17 --offload-arch=gfx942 -I"$rocm/include" "$root/amd/tests/newlibs/$prog.cpp" -o "$tmp/$prog" \
       -L"$rocm/lib" -l"$lib" -Wl,-rpath,"$rocm/lib" 2>"$tmp/err"; then
    echo "FAIL  $rocm's hipcc builds the $prog program: $(grep -m1 error "$tmp/err")"; fail=1; continue
  fi
  # --preload: the new stream's apt packages give a program a DT_RPATH, which the real libamdhip64 would win.
  out=$(LD_LIBRARY_PATH="$rocm/lib" VGPU_QUIET=1 timeout 900 "$build/vgpu" run --preload --gpu amd/mi300x "$tmp/$prog" 2>&1)
  if [[ "$(tail -1 <<<"$out")" == PASS ]]; then echo "ok    $prog of $rocm: $(grep -m1 -i version <<<"$out")"; else
    echo "FAIL  $prog of $rocm"; sed 's/^/        /' <<<"$out" | tail -8; fail=1; fi
done
exit $fail
