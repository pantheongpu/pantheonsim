#!/usr/bin/env bash
# Round 37 part G (patch 0201, docs/fwspeed-r37.md): VGPU_HOST_GPU_FWSPEED on a card. The program's output is the same natively, in exact mode, and under turbo with
# VGPU_HOST_GPU_FRAMEWORKS=1 with FWSPEED at 0 and unset (on); then: every delay kernel is queued and released by the program, not by its time limit; events are timed by the card;
# a program's own spin kernels are not taken for XLA's; zero chunks are left out of the copy back. SKIPs without a card, nvcc or a turbo licence (VGPU_ENTERPRISE_LICENSE).
set -uo pipefail
unset LD_LIBRARY_PATH
here="$(cd "$(dirname "$0")" && pwd)"; root="$(cd "$here/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
command -v nvidia-smi >/dev/null 2>&1 || { echo "SKIP: no nvidia-smi: no GPU on this machine"; exit 0; }
name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
[[ -n "$name" ]] || { echo "SKIP: nvidia-smi reports no GPU"; exit 0; }
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/$(echo "$name" | tr 'A-Z' 'a-z' | sed -e 's/^nvidia //' -e 's/^geforce //' -e 's/ //g')}"
yaml="$root/nvidia/profiles/${profile#nvidia/}.yaml"
[[ -f "$yaml" ]] || { echo "SKIP: no simulator profile for the card ($name -> $profile)"; exit 0; }
[[ -f "${VGPU_ENTERPRISE_LICENSE:-}" ]] || { echo "SKIP: no turbo licence (VGPU_ENTERPRISE_LICENSE)"; exit 0; }
build="${VGPU_BUILD_DIR:-$root/build}"; ent="${VGPU_TEST_VGPU:-$build/../vgpu-enterprise}"
[[ -x "$ent" ]] || { echo "SKIP: no vgpu-enterprise (VGPU_TEST_VGPU)"; exit 0; }
nvcc_bin="$(pick_nvcc_for_shim "$build/shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
nvcc_host_compiler_fix
cc="$(sed -n 's/^compute_capability: "\([0-9]*\)\.\([0-9]*\)".*/\1\2/p' "$yaml" | head -1)"
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-r37-fwspeed.XXXXXX")"; trap 'rm -rf "$work"' EXIT
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w "$here/host_gpu_r37_fwspeed.cu" -lcuda -o "$work/prog" 2> "$work/cc.err" || { echo "FAIL: the program does not compile: $(tail -3 "$work/cc.err")"; exit 1; }
fails=0; fail() { echo "FAIL: $*"; fails=1; }
val() { grep -m1 '^host_gpu_fwspeed:' "$work/$1.err" | sed -n "s/.* $2=\([0-9]*\).*/\1/p"; }
turbo() {   # <tag> <case> [env...]
  local t=$1 c=$2; shift 2
  env VGPU_MEMO=0 VGPU_HOST_GPU_FRAMEWORKS=1 VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_ROUTE_DIR="$work/route-$t" "$@" timeout -s KILL 900 "$ent" --mode turbo run --gpu "$profile" "$work/prog" $c > "$work/$t.out" 2> "$work/$t.err" || fail "$t: rc $?: $(tail -2 "$work/$t.out" "$work/$t.err")"
  diff -q "$work/$c.nat" "$work/$t.out" > /dev/null || fail "$t: $(cat "$work/$t.out") (natively: $(cat "$work/$c.nat"))"
}
for c in ${VGPU_TEST_CASES:-spin user pool}; do
  "$work/prog" $c > "$work/$c.nat" 2> "$work/$c.nat.err" || fail "natively, $c: $(cat "$work/$c.nat")"
  env VGPU_MEMO=0 VGPU_HOST_GPU_FRAMEWORKS=1 timeout -s KILL 900 "$ent" --mode simple run --gpu "$profile" "$work/prog" $c > "$work/exact-$c.out" 2> "$work/exact-$c.err" || fail "exact mode, $c: $(tail -2 "$work/exact-$c.err")"
  diff -q "$work/$c.nat" "$work/exact-$c.out" > /dev/null || fail "exact mode, $c: $(cat "$work/exact-$c.out")"
  turbo $c-off $c VGPU_HOST_GPU_FWSPEED=0
  turbo $c-on $c
  grep -q '^host_gpu_fwspeed:' "$work/$c-off.err" && fail "$c-off: a host_gpu_fwspeed line with the switch at 0"
done
[[ $(val spin-on spins) == 9 && $(val spin-on spin_timeouts) == 0 ]] || fail "spin: 9 queued delay kernels and none that ran into its limit expected: $(grep host_gpu_fwspeed "$work/spin-on.err")"
grep -q '^released 8 of 8' "$work/spin-on.err" || fail "spin: $(grep released "$work/spin-on.err")"
[[ $(val spin-on elapsed) == 8 ]] || fail "spin: 8 times from the card expected"
[[ $(val user-on spins) == 0 ]] || fail "user: a program's own kernel was taken for XLA's"
(( $(val pool-on scan_skipped_mib) > 1000 )) || fail "pool: over 1000 MiB left out expected: $(grep host_gpu_fwspeed "$work/pool-on.err")"
for t in spin.nat spin-off spin-on; do echo "$t: $(grep released "$work/$t.err")"; done
grep -h host_gpu_fwspeed "$work"/*-on.err
(( fails == 0 )) && echo PASS
exit $fails
