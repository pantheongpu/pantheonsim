#!/usr/bin/env bash
# The driver library's graph and capture calls open the runtime in its own folder first, whatever its version: with a CUDA 12 build beside an installed CUDA 13 they opened NVIDIA's libcudart.so.13.
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="$(cd "${VGPU_BUILD_DIR:-$root/build}/shim" && pwd)" || exit 1
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-runtime-own-folder.XXXXXX")"
trap 'rm -rf "$work"' EXIT
san=()   # (a sanitizer's runtime must be the first library loaded: the program is built with it too)
case "$(shim_sanitizer "$shim")" in asan) san=(-fsanitize=address,undefined) ;; tsan) san=(-fsanitize=thread) ;; esac
"$cc_bin" -O1 "${san[@]}" -o "$work/own" "$root/nvidia/tests/e2e/runtime_own_folder.c" "$shim/libcuda.so.1" || { echo "FAIL: runtime_own_folder.c does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/own"; then exit 0; fi
fails=0
# A folder with this build's libraries, its runtime under the older name only, and another libcudart.so.13 later on the path.
mkdir "$work/own-shim" "$work/other"
for f in "$shim"/*.so*; do case "${f##*/}" in libcudart.so*) ;; *) ln -s "$f" "$work/own-shim/";; esac; done
rt="$(ls "$shim"/libcudart.so.1? 2> /dev/null | head -1)"
[[ -n "$rt" ]] || { echo "FAIL: no libcudart in $shim"; exit 1; }
ln -s "$rt" "$work/own-shim/libcudart.so.12"
echo 'int nothing;' > "$work/o.c"; "$cc_bin" -shared -fPIC -Wl,-soname,libcudart.so.13 -o "$work/other/libcudart.so.13" "$work/o.c"
for a in "" graph; do got="$(env $(both_shims_env "$shim") VGPU_GPU=nvidia/rtx3060 LD_LIBRARY_PATH="$work/own-shim:$work/other" "$work/own" $a 2> "$work/own.err")"
  want="capture: 0 0"; [[ -n $a ]] && want="graph: 0"
  [[ "$got" == "$want" ]] || { echo "FAIL: beside another libcudart.so.13: '$got', not '$want'"; tail -3 "$work/own.err"; fails=1; }; done
(( fails == 0 )) && { echo "PASS: the runtime beside the driver library is the one it opens"; exit 0; }
exit 1
