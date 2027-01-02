#!/usr/bin/env bash
# cuGraphAddNode_v2 with programmatic edges in the simulator. On an sm_120 device the lines must be the real driver's (RTX PRO 6000, driver 620.70.10); on an sm_86 one the programmatic edge is
# refused, as the runtime's calls refuse it there.   With CARD=1: the program on this machine's card.
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-graph-port-edges.XXXXXX")"
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
lib="$shim/libcuda.so.1"
[[ ${CARD:-0} == 1 ]] && lib=/usr/lib/x86_64-linux-gnu/libcuda.so.1
"$cc_bin" -O1 -o "$work/prog" "$e2e/graph_port_edges.c" "$lib" || { echo "FAIL: graph_port_edges.c does not compile"; exit 1; }
{ for e in "1 0 0" "0 0 1" "3 0 1" "1 1 1" "0 1 0" "1 0 2"; do echo "edge $e: 1"; done; echo "from an empty node: 1"; echo "nodes: 2"; } > "$work/want86"
{ cat "$work/want86"; printf '%s\n' "programmatic: 0" "launch order, and a plain one: 0" "dependencies: 0 b:2,0,1 empty:0,0,0" "a chain of seven: 0 refused"
  for r in 0 1 2; do echo "run $r: 0 0 0, 0 words are not the launches', 0 of the launches' wrong"; done; } > "$work/want120"
echo "programmatic: 1" >> "$work/want86"
if [[ ${CARD:-0} == 1 ]]; then "$work/prog" | diff "$work/want120" - && echo "PASS: the card's driver" && exit 0; exit 1; fi
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
run() { local n=$1 p=$2 w=$3; VGPU_GPU="$p" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" > "$work/$n.out" 2> "$work/$n.err" || { echo "FAIL: the $n run failed"; tail -5 "$work/$n.err"; fails=1; }
  diff "$work/$w" "$work/$n.out" || { echo "FAIL: the $n run's lines"; fails=1; }; }
run sm120 nvidia/rtx-pro-6000-server want120
run sm86 nvidia/rtx3060 want86
(( fails == 0 )) && { echo "PASS: edges from a kernel's other ports by cuGraphAddNode_v2 as the driver takes them, the graph's memory the launches'"; exit 0; }
exit 1
