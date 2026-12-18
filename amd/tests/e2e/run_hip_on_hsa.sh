#!/usr/bin/env bash
# ROCm's own HIP runtime on VirtualGPU's HSA runtime: the hipcc-built programs
# in amd/tests/hipcc run with each installed release's libamdhip64 (CLR)
# unmodified, and only libhsa-runtime64 is VirtualGPU's. CLR then does all
# of HIP itself -- its copies and fills are its own kernels in AQL packets,
# device printf comes back through its hostcall listener on a signal the
# kernel rings, a cooperative launch goes to a cooperative queue -- so what
# passes here is the HSA layer doing what ROCm's runtime needs of it.
#
# The releases are those found at VGPU_ROCM_LIBS (one lib directory),
# /opt/rocm/lib, or unpacked under ~/.local/share/rocm-*/opt/rocm-*/lib.
set -uo pipefail
build="${VGPU_BUILD_DIR:-build}"
root="$(cd "$(dirname "$0")/../../.." && pwd)"
shim="$(cd "$build/shim" 2>/dev/null && pwd)"
[[ -e "$shim/libhsa-runtime64.so.1" ]] || { echo "SKIP: no HSA runtime in $build/shim"; exit 0; }
if objdump -p "$shim/libhsa-runtime64.so.1" 2>/dev/null | grep -q 'NEEDED.*lib[at]san'; then
  echo "SKIP: a sanitizer build, and ROCm's HIP is not built with one"; exit 0
fi
libs=()
if [[ -n "${VGPU_ROCM_LIBS:-}" ]]; then libs=("$VGPU_ROCM_LIBS")
else
  for d in /opt/rocm/lib $(ls -d "$HOME"/.local/share/rocm-7*/opt/rocm-*/lib 2>/dev/null | sort -V); do
    [[ -e "$d/libamdhip64.so.7" ]] && libs+=("$d")
  done
fi
[[ ${#libs[@]} -gt 0 ]] || { echo "SKIP: no ROCm libamdhip64 to run (set VGPU_ROCM_LIBS)"; exit 0; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# Only libhsa-runtime64 is VirtualGPU's; ROCm's HIP comes first for the rest.
ln -s "$shim/libhsa-runtime64.so.1" "$tmp/libhsa-runtime64.so.1"
ln -s "$shim/libhsa-runtime64.so.1" "$tmp/libhsa-runtime64.so"
bin="$root/amd/tests/hipcc"
fail=0
expect() {  # expect <name> <expected> <actual>
  if [[ "$2" == "$3" ]]; then echo "ok    $1"; else
    echo "FAIL  $1"; echo "      expected: $2"; echo "      actual:   $3"; fail=1; fi
}
run() {   # run <lib dir> <program>
  VGPU_QUIET=1 VGPU_GPU=amd/mi300x VGPU_DEVICE_COUNT=2 LD_LIBRARY_PATH="$tmp:$1" timeout 300 "$bin/$2.gfx942" 2>&1
}
for lib in "${libs[@]}"; do
  release=$(ls "$lib"/libamdhip64.so.7.* 2>/dev/null | head -1 | sed 's/.*libamdhip64.so.//')
  echo "--    ROCm's HIP $release ($lib)"
  out=$(run "$lib" chevron)
  expect "  a chevron launch computes every element" "chevron launch wrong 0 of 3000" \
    "$(grep -o '^chevron launch.*' <<< "$out")"
  expect "  a capture runs nothing and each replay runs the launch once" "graph captured 0 replayed 6" \
    "$(grep -o '^graph captured.*' <<< "$out")"
  expect "  a peer is reachable, and a copy to it arrives intact" \
    "peer can 1, enabling twice says hipErrorPeerAccessAlreadyEnabled, copy intact 1" \
    "$(grep -o '^peer can.*' <<< "$out")"
  out=$(run "$lib" runtime)
  expect "  a kernel on one device reads and writes another's memory" \
    "a kernel on device 0 read and wrote device 1's memory right for 256 of 256 elements" \
    "$(grep -o '^a kernel on device 0.*' <<< "$out")"
  expect "  the last error is kept until it is read" \
    "the last error outlives a call that succeeds: hipErrorInvalidDevice, hipErrorInvalidDevice, then hipSuccess" \
    "$(grep -o '^the last error outlives.*' <<< "$out")"
  out=$(run "$lib" printf)
  expect "  device printf comes back through ROCm's hostcall listener" \
    "printf returned what it printed for 3 of 3 lanes" "$(grep -o '^printf returned.*' <<< "$out")"
  out=$(run "$lib" cooperative)
  expect "  a cooperative launch passes its grid barrier" \
    "after the grid barrier, 16 of 16 groups saw every group's value" "$(grep -o '^after the grid barrier.*' <<< "$out")"
  # What a kernel asks of the host, answered by ROCm's own hostcall listener: a host function, malloc and free
  # (ROCm's runtime serves the device-memory service and sets up the heap with the device library's own
  # initialization kernel), many lanes printing, and the fprintf interface. Not printf's conversions
  # (hostcall.cpp's "printf" part): ROCm 7.1's printf prints "%-10s|%.3s" wrongly, which the shim does not.
  out=$(VGPU_QUIET=1 VGPU_GPU=amd/mi300x LD_LIBRARY_PATH="$tmp:$lib" timeout 300 "$bin/hostcall.gfx942" call malloc crowd fprintf 2>&1)
  expect "  a kernel calls a host function, mallocs and frees, and prints" "6" "$(grep -c ': 0 of [0-9]* wrong$' <<< "$out")"
  out=$(run "$lib" fp8)
  # (10 of 16: the fp8.gfx942 executable, built 2026-12-16, checks against the header's own software conversion, which differs from the MI300X's
  # recorded rule in the band just past the largest value, so the six non-saturating narrowings are 7 or 6 of 4096 wrong, as in run_hipcc.sh;
  # 16 again when build.sh rebuilds it from hipcc/fp8.cpp on a ROCm host.)
  expect "  the 8-bit float conversions are right but in the overflow band the cards' rule differs: 10 of 16 kinds" "10" "$(grep -c ': 0 of [0-9]* wrong$' <<< "$out")"
  out=$(run "$lib" textures)
  expect "  the texture API's answers are the ones the simulator gives" "same" \
    "$(diff -q <(echo "$out") "$bin/rocm/textures.expected" >/dev/null && echo same ||
       diff <(echo "$out") "$bin/rocm/textures.expected" | head -4 | tr '\n' ' ')"
  # The last of streams' checks is a kernel that faults, which ROCm's HIP
  # answers by ending the program, as it does on a card; the six before it
  # are what is checked here.
  out=$(run "$lib" streams)
  expect "  streams run at once, wait for events and keep their order" "6" \
    "$(grep -cE '^(two kernels|a stream is busy|a stream waits|the null stream|a host function|an asynchronous copy).* 1$' <<< "$out")"
  # Textures on each Radeon generation, through HSA's images extension: ROCm's
  # HIP makes the images and samplers there, and the kernels read the
  # resources it writes (hipcc/images.cpp, the same 21 checks as on the
  # simulator's own HIP).
  # (The MI250X's has 19: it has no image_sample_l or image_gather4, so the two checks that use them do not run.)
  for gen in "gfx1030 rx6900xt 21" "gfx1030 rx6800 21" "gfx1031 rx6700xt 21" "gfx1100 rx7900xtx 21" "gfx1201 rx9070xt 21" "gfx90a mi250x 19"; do
    set -- $gen
    out=$(VGPU_QUIET=1 VGPU_GPU=amd/$2 LD_LIBRARY_PATH="$tmp:$lib" timeout 600 "$bin/images.$1" 2>&1)
    expect "  arrays, textures and surfaces on $2" "$3" "$(grep -c ': 0 of [0-9]* wrong$' <<< "$out")"
  done
done
exit $fail
