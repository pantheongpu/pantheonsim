#!/usr/bin/env bash
# Round 26 part E (patch 0062, docs/card-graph-r26.md): CUDA graphs and queued launches on a real card in turbo mode. The program is host_gpu_graph.cu with the
# float kernel in its graph ("mix": sqrtf and expf, whose last bits are the card's own). What it pins:
#   1. turbo mode: the "int:" lines are the mode-off lines (integer kernels: any card gives the same bits); the graph's replays after the first are card graphs
#      (host_gpu_graph: replays > 0); the "float:" line is within 1e-5 relative of the mode-off line;
#   2. VGPU_HOST_GPU_GRAPH_VERIFY=2: every second card-graph replay is also run in the simulator and compared: a host_gpu_graph_verify line per check, no
#      word outside the default tolerance, and the program's output (the simulator's, on those replays) keeps the int lines;
#   2b. VGPU_HOST_GPU_GRAPH_VERIFY_SIDE=card: the checked replays run node by node on the card: the card graph's bytes are those, every one;
#   3. VGPU_HOST_GPU_GRAPH=0 VGPU_HOST_GPU_BATCH=0: the rules before round 26, same int lines, no card graph;
#   4. exact mode: the whole output is the mode-off output to the byte and no card graph is made.
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
command -v nvidia-smi >/dev/null 2>&1 || { echo "SKIP: no nvidia-smi: no GPU on this machine"; exit 0; }
name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')"
[[ -n "$name" && -n "$cc" ]] || { echo "SKIP: nvidia-smi reports no GPU"; exit 0; }
id="$(echo "$name" | tr 'A-Z' 'a-z' | sed -e 's/^nvidia //' -e 's/^geforce //' -e 's/ //g')"
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/$id}"
[[ -f "$root/nvidia/profiles/${profile#nvidia/}.yaml" ]] || { echo "SKIP: no simulator profile for the card ($name -> $profile)"; exit 0; }
shopt -s nullglob
carts=("$shim"/libcudart.so.[0-9]*)
shopt -u nullglob
(( ${#carts[@]} )) || { echo "SKIP: libvgpucudart not built"; exit 0; }
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-graph.XXXXXX")"
trap 'rm -rf "$work"' EXIT
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets "$root/nvidia/tests/e2e/host_gpu_graph.cu" -o "$work/prog" || { echo "FAIL: host_gpu_graph.cu does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
run() {   # <tag> [env...]
  local tag=$1
  shift
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$@" "$work/prog" 12 mix > "$work/$tag.out" 2> "$work/$tag.err"
}
fails=0
run off || { echo "FAIL: the run with the mode off failed"; tail -5 "$work/off.err"; exit 1; }
ints() { grep '^int:' "$work/$1.out"; }
same_ints() { diff -q <(ints off) <(ints "$1") > /dev/null || { echo "FAIL: $1: the int lines are not the mode-off lines:"; diff <(ints off) <(ints "$1") | head -6; fails=1; }; }
field() { sed -n "s/.* $2=\([^ ]*\).*/\1/p" <<< "$(grep '^host_gpu_graph: ' "$work/$1.err" | tail -1)"; }
run on VGPU_HOST_GPU=turbo VGPU_ENTERPRISE_MODE=turbo || { echo "FAIL: the turbo run failed"; tail -5 "$work/on.err"; fails=1; }
if grep -q "mode off" "$work/on.err"; then echo "SKIP: the mode did not start on this machine: $(grep -m1 'mode off' "$work/on.err")"; exit 0; fi
same_ints on
r_on="$(field on replays)"
(( ${r_on:-0} >= 10 )) || { echo "FAIL: on: $(field on replays) card graph replays, expected at least 10: $(grep '^host_gpu_graph: ' "$work/on.err")"; fails=1; }
read -r s0 x0 <<< "$(sed -n 's/^float: sum \([^ ]*\) x\[1\] \([^ ]*\)$/\1 \2/p' "$work/off.out")"
read -r s1 x1 <<< "$(sed -n 's/^float: sum \([^ ]*\) x\[1\] \([^ ]*\)$/\1 \2/p' "$work/on.out")"
awk -v a="${s0:-0}" -v b="${s1:-nan}" 'BEGIN { d = a - b; if (d < 0) d = -d; m = a < 0 ? -a : a; exit !(b == b && d <= 1e-5 * m) }' \
  || { echo "FAIL: on: the float sum ${s1:-none} is not within 1e-5 of the mode-off ${s0:-none}"; fails=1; }
run ver VGPU_HOST_GPU=turbo VGPU_ENTERPRISE_MODE=turbo VGPU_HOST_GPU_GRAPH_VERIFY=2 || { echo "FAIL: the graph verify run failed"; tail -5 "$work/ver.err"; fails=1; }
same_ints ver
nv="$(grep -c '^host_gpu_graph_verify: ' "$work/ver.err")"
(( nv >= 3 )) || { echo "FAIL: ver: $nv graph checks, expected at least 3"; fails=1; }
grep '^host_gpu_graph_verify: ' "$work/ver.err" | grep -vq ' 0 outside tolerance' && { echo "FAIL: ver: a word outside the tolerance: $(grep '^host_gpu_graph_verify: ' "$work/ver.err" | grep -v ' 0 outside tolerance' | head -2)"; fails=1; }
run vcard VGPU_HOST_GPU=turbo VGPU_ENTERPRISE_MODE=turbo VGPU_HOST_GPU_GRAPH_VERIFY=2 VGPU_HOST_GPU_GRAPH_VERIFY_SIDE=card || { echo "FAIL: the card-side graph verify run failed"; tail -5 "$work/vcard.err"; fails=1; }
same_ints vcard
nc="$(grep -c '^host_gpu_graph_verify: check [0-9]* (against the card node by node): [0-9]* bytes compared, 0 different' "$work/vcard.err")"
(( nc >= 3 )) && ! grep '^host_gpu_graph_verify: ' "$work/vcard.err" | grep -vq ', 0 different;' || { echo "FAIL: vcard: the card graph and the card's own launches differ: $(grep -m2 '^host_gpu_graph_verify: ' "$work/vcard.err")"; fails=1; }
run old VGPU_HOST_GPU=turbo VGPU_ENTERPRISE_MODE=turbo VGPU_HOST_GPU_GRAPH=0 VGPU_HOST_GPU_BATCH=0 || { echo "FAIL: the run with graphs and the batch off failed"; tail -5 "$work/old.err"; fails=1; }
same_ints old
[[ "$(field old replays)" == 0 ]] || { echo "FAIL: old: card graph replays with VGPU_HOST_GPU_GRAPH=0: $(field old replays)"; fails=1; }
run exact VGPU_HOST_GPU=exact VGPU_ENTERPRISE_MODE=turbo || { echo "FAIL: the exact run failed"; tail -5 "$work/exact.err"; fails=1; }
cmp -s "$work/off.out" "$work/exact.out" || { echo "FAIL: exact: the output is not the mode-off output:"; diff "$work/off.out" "$work/exact.out" | head -6; fails=1; }
grep -q 'card graph made' "$work/exact.err" && { echo "FAIL: exact: a card graph was made"; fails=1; }
(( fails == 0 )) && { echo "PASS: graphs on the card ($name): $(grep -m1 '^host_gpu_graph: ' "$work/on.err" | cut -c1-200); checks: $nv; float sum $s0 vs $s1"; exit 0; }
exit 1
