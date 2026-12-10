#!/usr/bin/env bash
# The HIP calls of ROCm releases newer than the 7.2.0 this models (7.2.1 and
# later, 7.14, TheRock and ROCm 10.x) are in libamdhip64 under the version
# node the real library gives them, so a program built there that binds one
# loads and gets hipErrorNotSupported, not a loader error. The list is
# amd/tests/data/hip-newer-symbols.txt (name and version, read from ROCm
# 10.2.0's library). Needs no ROCm: it reads the shim's own symbol table,
# calls one stub, and opens the AMD SMI name ROCm 10 uses.
set -uo pipefail
build="${VGPU_BUILD_DIR:-build}"
root="$(cd "$(dirname "$0")/../../.." && pwd)"
shim="$build/shim"
[[ -e "$shim/libamdhip64.so.7" ]] || { echo "SKIP: no HIP shim in $shim"; exit 0; }
command -v readelf >/dev/null || { echo "SKIP: no readelf"; exit 0; }
fail=0
readelf --dyn-syms --wide "$shim/libamdhip64.so.7" | awk '$7 != "UND" && $8 ~ /@@/ {print $8}' | sed 's/@@/ /' | sort -u > "$build/hip-shim-versions.txt"
while read -r name ver; do
  if ! grep -qx "$name $ver" "$build/hip-shim-versions.txt"; then
    echo "FAIL  $name is not defined under $ver"; fail=1
  fi
done < "$root/amd/tests/data/hip-newer-symbols.txt"
for node in hip_7.14 hip_7.15 hip_7.16 hip_7.17 hip_7.18 hip_profiler_ext; do
  readelf -V "$shim/libamdhip64.so.7" | grep -Eq "Name: ${node}( |\$)" || { echo "FAIL  version node $node is not declared"; fail=1; }
done
out=$(python3 -I - "$shim" <<'PY'
import ctypes, sys
shim = sys.argv[1]
hip = ctypes.CDLL(shim + "/libamdhip64.so.7")
print("hipGreenCtxCreate", hip.hipGreenCtxCreate())
print("hipKernelGetName", hip.hipKernelGetName())
smi = ctypes.CDLL(shim + "/libamd_smi.so.27")
print("amdsmi_init", hasattr(smi, "amdsmi_init"))
PY
)
want=$'hipGreenCtxCreate 801\nhipKernelGetName 801\namdsmi_init True'
if [[ "$out" == "$want" ]]; then echo "ok    the new calls answer hipErrorNotSupported; libamd_smi.so.27 opens"
else echo "FAIL  stub or libamd_smi.so.27: $out"; fail=1; fi
[[ $fail -eq 0 ]] && echo "ok    every call of ROCm 10.2 that this lacked is defined under its version node"
exit $fail
