#!/usr/bin/env bash
# Round 38 part J (patch 0227, docs/notice-r38.md): the line that says why turbo runs on the CPU. host_gpu_r37_stopped.cu (64 MiB, 200 launches) on the stand-in driver, no card.
#   1. another process holds the card: no context (error 2, error 46), or too little of it free;
#   2. the program's memory is larger than the card, by the card's size and by what is free;
#   3. the router: a run that compares, a choice of the CPU; not under VGPU_HOST_GPU_ROUTE=cpu, not in a run shorter than the limit;
#   4. a card that takes the program: no line; two causes in one process are not two lines of one.
# Each line once; never on stdout; the program's output is the simulator's; VGPU_HOST_GPU_NOTICE=0, VGPU_HOST_GPU_DEFAULTS=0 and VGPU_QUIET=1 hide it, and the first two
# give the old line back where there was one.
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/rtx3060}"
yaml="$root/nvidia/profiles/${profile#nvidia/}.yaml"
[[ -f "$yaml" ]] || { echo "SKIP: no profile $profile"; exit 0; }
cc="$(sed -n 's/^compute_capability: "\([0-9]*\)\.\([0-9]*\)".*/\1\2/p' "$yaml" | head -1)"
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r38-notice.XXXXXX")"
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets "$e2e/host_gpu_r37_stopped.cu" -o "$work/prog" || { echo "FAIL: host_gpu_r37_stopped.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
fail() { echo "FAIL: $*"; fails=1; }
# <record> <tag> [env...]
run() {
  local rec=$1 tag=$2
  shift 2
  env -u VGPU_QUIET VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP=28 STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1 \
      VGPU_HOST_GPU_ROUTE_DIR="$work/$rec" VGPU_HOST_GPU_HISTORY="$work/hist-$rec" VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_SAMPLE=0 VGPU_HOST_GPU=turbo \
      VGPU_MEMO=0 VGPU_HOST_GPU_MIN_THREADS=16384 VGPU_HOST_GPU_MIN_WORK=67108864 "$@" timeout 120 "$work/prog" > "$work/$tag.out" 2> "$work/$tag.err" || fail "$tag: status $?: $(tail -2 "$work/$tag.err")"
}
count() { grep -c '^host_gpu: notice: ' "$work/$1.err"; }
same() { cmp -s "$work/$1.out" "$work/plain.out" || fail "$1: the output is not the simulator's: $(head -c 200 "$work/$1.out")"; }
# <tag> <text>: exactly one line, this one, and the simulator's output
said() {
  [[ "$(count "$1")" == 1 ]] || fail "$1: $(count "$1") lines, not 1: $(grep '^host_gpu' "$work/$1.err" | head -3)"
  grep '^host_gpu: notice: ' "$work/$1.err" | grep -qF -- "$2" || fail "$1: the line is $(grep '^host_gpu: notice: ' "$work/$1.err")"
  same "$1"
}
none() { [[ "$(count "$1")" == 0 ]] || fail "$1: a line where none belongs: $(grep '^host_gpu: notice: ' "$work/$1.err")"; }
old() { grep -q '^host_gpu: no context; mode off$' "$work/$1.err"; }
run plain plain VGPU_HOST_GPU=off
none plain

# (under the card policy, so that the launches ask for the card: this small program stays in the simulator otherwise)
card=(VGPU_HOST_GPU_ROUTE=card)
run a1 full "${card[@]}" STUB_CTX_FAIL=2
said full "another process holds the host GPU's memory"
old full && fail "step 1: the old line is there too"
run a2 excl "${card[@]}" STUB_CTX_FAIL=46
said excl "exclusive compute mode"
run a3 other "${card[@]}" STUB_CTX_FAIL=999
none other; same other
old other || fail "step 1: another error lost its line"
run a4 part "${card[@]}" STUB_TOTAL_MIB=2048 STUB_USED_MIB=1990
said part "other processes held about 1.7 GiB of the host GPU's 2.0 GiB"
grep -qE "^host_gpu: notice: this program \(prog, process [0-9]+\) uses " "$work/part.err" || fail "part: the line does not name the process"
for off in VGPU_HOST_GPU_NOTICE=0 VGPU_HOST_GPU_DEFAULTS=0 VGPU_QUIET=1; do
  run "b-$off" "$off" "${card[@]}" STUB_CTX_FAIL=2 "$off"
  none "$off"; same "$off"
  if [[ $off == VGPU_QUIET=1 ]]; then old "$off" && fail "step 1: VGPU_QUIET=1 and the old line"
  else old "$off" || fail "step 1: $off: the old line is gone"; fi
done

run c1 small "${card[@]}" STUB_TOTAL_MIB=48
said small "does not fit the host GPU"
run c2 tight "${card[@]}" STUB_TOTAL_MIB=200
said tight "(0.1 GiB so far) does not fit the host GPU (0.2 GiB, 0.2 GiB of it free)"
grep -qE "^host_gpu: notice: this program's \(prog, process [0-9]+\) GPU memory \(" "$work/tight.err" || fail "tight: the line does not name the process"
run c3 smallq "${card[@]}" STUB_TOTAL_MIB=48 VGPU_HOST_GPU_NOTICE=0
none smallq; same smallq

# The router's record is written here, so that no measured time decides: <P lines of default, card, cpu: runs, wall seconds, ruled out>
soon=(VGPU_HOST_GPU_NOTICE_AFTER_S=0)
record() {
  local t k p n w l; t=$(ls "$work"/r/*.route3 2> /dev/null | head -1)
  [[ -n $t ]] || { fail "step 3: no record"; return; }
  k=$(awk '$1 == "R" { print $2; exit }' "$t")
  { head -1 "$t"; echo "R $k 6 -1 -1 0 0 -1"
    for p in 0 1 2; do [[ $1 == - ]] || { IFS=, read -r n w l <<< "$1"; echo "P $k $p $n $n $w 200 $w 0 $l 0"; }; shift; done
    echo "X $k 0 0 0 -1 0 0 0 0 0 0"; } > "$work/t"
  cp "$work/t" "$t"
}
run r first "${soon[@]}"
record 2,5,0 0,0,1 -
run r compares "${soon[@]}"
said compares "this run is on the CPU, to compare it with the host GPU"
record 2,5,0 2,5,0 2,0.5,0
run r chosen "${soon[@]}"
said chosen "its earlier runs were faster there (0.5 s, against 5.0 s with the host GPU)"
record 2,5,0 2,5,0 2,0.5,0
run r short VGPU_HOST_GPU_NOTICE_AFTER_S=1000
none short; same short
grep -q '^host_gpu_route2: .* policy=cpu ' "$work/short.err" || fail "step 3: the short run was not the CPU's"
record 2,5,0 2,5,0 2,0.5,0
run r forced "${soon[@]}" VGPU_HOST_GPU_ROUTE=cpu
none forced; same forced
record 2,5,0 2,5,0 2,0.5,0
run r hidden "${soon[@]}" VGPU_HOST_GPU_NOTICE=0
none hidden; same hidden
grep -q '^host_gpu_route2: .* policy=cpu ' "$work/hidden.err" || fail "step 3: the hidden run was not the CPU's"

run d1 fits "${card[@]}" VGPU_HOST_GPU_NOTICE_AFTER_S=0
none fits
grep -q '^launch' "$work/fits.log" || fail "step 4: nothing ran on the card"
grep -h 'notice' "$work"/*.out && fail "a line on stdout"
(( fails == 0 )) && { echo "PASS: one line says why turbo runs on the CPU"; exit 0; }
exit 1
