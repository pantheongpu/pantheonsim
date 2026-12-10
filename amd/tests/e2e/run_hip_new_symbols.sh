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
# (readelf's output is read into a variable first: `readelf | grep -q` under pipefail fails when grep exits early and readelf
# gets SIGPIPE, which reported every node as missing on CI.)
nodes_out=$(readelf -V "$shim/libamdhip64.so.7")
for node in hip_7.14 hip_7.15 hip_7.16 hip_7.17 hip_7.18 hip_profiler_ext; do
  grep -Eq "Name: ${node}( |\$)" <<<"$nodes_out" || { echo "FAIL  version node $node is not declared"; fail=1; }
done
# A sanitizer-instrumented shim needs its runtime loaded first (as in run_hip_version.sh); a C program, not python, so the
# preload touches nothing else.
preload=""
if command -v objdump >/dev/null; then
  preload=$(objdump -p "$shim/libamdhip64.so.7" 2>/dev/null | awk '/NEEDED/ && /lib(asan|tsan)\.so/ {print $2}')
fi
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/probe.c" <<'C'
#include <dlfcn.h>
#include <stdio.h>
int main(int argc, char** argv) {
  (void)argc;
  char path[4096];
  snprintf(path, sizeof path, "%s/libamdhip64.so.7", argv[1]);
  void* hip = dlopen(path, RTLD_NOW);
  if (!hip) { printf("no hip: %s\n", dlerror()); return 1; }
  const char* names[] = {"hipGreenCtxCreate", "hipKernelGetName"};
  for (int i = 0; i < 2; ++i) {
    int (*f)(void) = (int (*)(void))dlsym(hip, names[i]);
    printf("%s %d\n", names[i], f ? f() : -1);
  }
  snprintf(path, sizeof path, "%s/libamd_smi.so.27", argv[1]);
  void* smi = dlopen(path, RTLD_NOW);
  printf("amdsmi_init %s\n", smi && dlsym(smi, "amdsmi_init") ? "True" : "False");
  return 0;
}
C
out=""
if gcc -o "$tmp/probe" "$tmp/probe.c" -ldl; then
  out=$(LD_PRELOAD="$preload" VGPU_QUIET=1 ASAN_OPTIONS=detect_leaks=0 "$tmp/probe" "$shim" 2>/dev/null)
fi
want=$'hipGreenCtxCreate 801\nhipKernelGetName 801\namdsmi_init True'
if [[ "$out" == "$want" ]]; then echo "ok    the new calls answer hipErrorNotSupported; libamd_smi.so.27 opens"
else echo "FAIL  stub or libamd_smi.so.27: $out"; fail=1; fi
[[ $fail -eq 0 ]] && echo "ok    every call of ROCm 10.2 that this lacked is defined under its version node"
exit $fail
