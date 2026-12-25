#!/usr/bin/env bash
# hipRuntimeGetVersion answers for the ROCm release a program was built for: 6.4.43483 for one that
# asks for libamdhip64.so.6 (ROCm 6.4's name) and no .so.7, ROCm 7.2's 7.2.53211 for the rest.
#
# RCCL 2.27 (ROCm 7.1 and 7.2, and the PyTorch wheels that carry it) refuses to start on a runtime
# older than 6.4.43484 unless HSA_NO_SCRATCH_RECLAIM=1 is set: a runtime that says 6.4.43483 to a
# program built by ROCm 7 made every RCCL program fail to initialize.
#
# The programs are linked against stand-ins that carry the two names, so their DT_NEEDED is what
# hipcc's would be; at run time the simulator's library answers to both names.
set -uo pipefail
build="${VGPU_BUILD_DIR:-build}"
root="$(cd "$(dirname "$0")/../../.." && pwd)"
shim="$build/shim"
[[ -e "$shim/libamdhip64.so.7" ]] || { echo "SKIP: no HIP shim in $shim"; exit 0; }
command -v gcc >/dev/null || { echo "SKIP: no C compiler"; exit 0; }
fail=0
expect() {  # expect <name> <expected> <actual>
  if [[ "$3" == "$2" ]]; then echo "ok    $1"; else
    echo "FAIL  $1"; echo "      expected: $2"; echo "      actual:   $3"; fail=1; fi
}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# Link-time stand-ins only: the two functions the program calls, answering an error, so a run that
# reached a stand-in instead of the simulator's library could not print the expected versions.
printf '%s\n' 'int hipRuntimeGetVersion(int* v) { *v = -1; return 1; }' \
  'int hipDriverGetVersion(int* v) { *v = -1; return 1; }' > "$tmp/stand_in.c"
for n in 6 7; do
  mkdir -p "$tmp/lib$n"
  gcc -shared -fPIC -Wl,-soname,libamdhip64.so.$n -o "$tmp/lib$n/libamdhip64.so.$n" "$tmp/stand_in.c"
done
# A sanitizer-instrumented shim needs its runtime loaded first.
preload=""
if command -v objdump >/dev/null; then
  preload=$(objdump -p "$shim/libamdhip64.so.7" 2>/dev/null | awk '/NEEDED/ && /lib(asan|tsan)\.so/ {print $2}')
fi
# A program that does not link is a failure, not a check skipped.
linked() { "$@" || { echo "FAIL  could not build $3"; fail=1; return 1; }; }
run() { LD_PRELOAD="$preload" VGPU_QUIET=1 VGPU_GPU=amd/mi300x LD_LIBRARY_PATH="$shim" "$1"; }

linked gcc -o "$tmp/six" "$root/amd/tests/e2e/hip_version.c" -Wl,--no-as-needed "$tmp/lib6/libamdhip64.so.6" -Wl,-rpath,"$shim" \
  && expect "a program that needs libamdhip64.so.6 is on ROCm 6.4.43483" "runtime 60443483 driver 60443483" "$(run "$tmp/six")"
linked gcc -o "$tmp/seven" "$root/amd/tests/e2e/hip_version.c" -Wl,--no-as-needed "$tmp/lib7/libamdhip64.so.7" -Wl,-rpath,"$shim" \
  && expect "one that needs .so.7 is on ROCm 7.2's 7.2.53211" "runtime 70253211 driver 70253211" "$(run "$tmp/seven")"
linked gcc -o "$tmp/both" "$root/amd/tests/e2e/hip_version.c" -Wl,--no-as-needed "$tmp/lib6/libamdhip64.so.6" "$tmp/lib7/libamdhip64.so.7" \
  && expect "one that needs both (a ROCm 7 program with a ROCm 6 library) is on 7.2" "runtime 70253211 driver 70253211" "$(run "$tmp/both")"

# A program whose run path leads into a ROCm install learns that install's HIP_VERSION (include/hip/hip_version.h beside its lib/):
# the releases of AMD's two streams all name libamdhip64.so.7, so the name alone cannot tell 7.2.4 from 10.2.0.
fake_install() {  # fake_install <dir> <major> <minor> <patch>
  mkdir -p "$1/lib" "$1/include/hip" "$1/bin"
  printf '#define HIP_VERSION_MAJOR %s\n#define HIP_VERSION_MINOR %s\n#define HIP_VERSION_PATCH %s\n#define HIP_VERSION_GITHASH "0000000"\n' \
    "$2" "$3" "$4" > "$1/include/hip/hip_version.h"
}
fake_install "$tmp/r10_2" 7 17 26434
fake_install "$tmp/r7_14" 7 14 60850
fake_install "$tmp/r7_2_4" 7 2 53211
fake_install "$tmp/r6_3" 6 3 42134
fake_install "$tmp/r_odd" 3 1 1
linked gcc -o "$tmp/v10" "$root/amd/tests/e2e/hip_version.c" -Wl,--no-as-needed "$tmp/lib7/libamdhip64.so.7" -Wl,-rpath,"$shim:$tmp/r10_2/lib" \
  && expect "a program built by ROCm 10.2 (HIP 7.17.26434) is told 7.17.26434" "runtime 71726434 driver 71726434" "$(run "$tmp/v10")"
linked gcc -o "$tmp/v714" "$root/amd/tests/e2e/hip_version.c" -Wl,--no-as-needed "$tmp/lib7/libamdhip64.so.7" -Wl,-rpath,"$tmp/r7_14/lib" \
  && expect "one built by ROCm 7.14 is told 7.14.60850" "runtime 71460850 driver 71460850" "$(run "$tmp/v714")"
linked gcc -o "$tmp/v724" "$root/amd/tests/e2e/hip_version.c" -Wl,--no-as-needed "$tmp/lib7/libamdhip64.so.7" -Wl,-rpath,"$tmp/r7_2_4/lib" \
  && expect "one built by ROCm 7.2.4 is told 7.2.53211" "runtime 70253211 driver 70253211" "$(run "$tmp/v724")"
linked gcc -o "$tmp/v6" "$root/amd/tests/e2e/hip_version.c" -Wl,--no-as-needed "$tmp/lib6/libamdhip64.so.6" -Wl,-rpath,"$tmp/r6_3/lib" \
  && expect "one built by ROCm 6.3 is told 6.3.42134" "runtime 60342134 driver 60342134" "$(run "$tmp/v6")"
linked gcc -o "$tmp/vodd" "$root/amd/tests/e2e/hip_version.c" -Wl,--no-as-needed "$tmp/lib7/libamdhip64.so.7" -Wl,-rpath,"$tmp/r_odd/lib" \
  && expect "an install whose header names no HIP 5 to 99 is not believed (default 7.2)" "runtime 70253211 driver 70253211" "$(run "$tmp/vodd")"
linked gcc -o "$tmp/v7six" "$root/amd/tests/e2e/hip_version.c" -Wl,--no-as-needed "$tmp/lib6/libamdhip64.so.6" -Wl,-rpath,"$tmp/r10_2/lib" \
  && expect "a ROCm 6 program with a ROCm 10 run path keeps 6.4" "runtime 60443483 driver 60443483" "$(run "$tmp/v7six")"
# $ORIGIN: bin/ beside lib/ and include/, as the new stream's tarball lays them out.
fake_install "$tmp/origin" 7 15 26333
linked gcc -o "$tmp/origin/bin/prog" "$root/amd/tests/e2e/hip_version.c" -Wl,--no-as-needed "$tmp/lib7/libamdhip64.so.7" -Wl,-rpath,'$ORIGIN/../lib' \
  && expect "a run path of \$ORIGIN/../lib finds the install around the program (ROCm 10.0, HIP 7.15.26333)" "runtime 71526333 driver 71526333" "$(run "$tmp/origin/bin/prog")"
# No run path (hipcc of ROCm 7.14 and 10.0 sets none): the install is on LD_LIBRARY_PATH, as the real loader would need it, behind the
# shim's directory. ROCM_PATH and HIP_PATH are not what the loader goes by and change nothing.
linked gcc -o "$tmp/plain" "$root/amd/tests/e2e/hip_version.c" -Wl,--no-as-needed "$tmp/lib7/libamdhip64.so.7" \
  && expect "an install on LD_LIBRARY_PATH (7.14, HIP 7.14.60850) is the one the program is told" "runtime 71460850 driver 71460850" \
       "$(LD_PRELOAD="$preload" VGPU_QUIET=1 VGPU_GPU=amd/mi300x LD_LIBRARY_PATH="$shim:$tmp/r7_14/lib" "$tmp/plain")" \
  && expect "ROCM_PATH and HIP_PATH naming an install change nothing (default 7.2)" "runtime 70253211 driver 70253211" \
       "$(ROCM_PATH="$tmp/r10_2" HIP_PATH="$tmp/r10_2" run "$tmp/plain")"
# And one that loads the library by name at run time, as Python's ctypes does, needing neither.
cat > "$tmp/loads.c" <<'C'
#include <dlfcn.h>
#include <stdio.h>
int main(void) {
  void* h = dlopen("libamdhip64.so", RTLD_NOW);
  if (!h) return 2;
  int (*get)(int*) = (int (*)(int*))dlsym(h, "hipRuntimeGetVersion");
  int v = 0;
  get(&v);
  printf("runtime %d\n", v);
  return 0;
}
C
linked gcc -o "$tmp/loads" "$tmp/loads.c" -ldl && expect "one that loads the library by name is on 7.2" "runtime 70253211" "$(run "$tmp/loads")"
exit $fail
