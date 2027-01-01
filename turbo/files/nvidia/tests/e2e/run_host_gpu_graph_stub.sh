#!/usr/bin/env bash
# Round 26 part E (patch 0062, docs/card-graph-r26.md): CUDA graphs and queued launches on the card in turbo mode, tested with the stand-in driver
# (host_gpu_stub_driver.c: it records a launch on a capturing stream and "computes" every recorded launch again at each cuGraphLaunch) so that it runs on
# every machine, card or not. The program is host_gpu_graph.cu. What it pins (every output equals the mode-off output):
#   1. turbo mode: from the second replay of the graph on, a replay is one cuGraphLaunch (the first runs node by node, and the card graph is made from it);
#      the replay after the program changed a node's parameters runs node by node again and a new card graph is made;
#   2. VGPU_HOST_GPU_GRAPH=0: no graph is made, every node is a launch (the rule before round 26), same output;
#   3. VGPU_HOST_GPU_BATCH=0 (no queued launches): no card graph either, same output;
#   4. a graph launch the driver refuses (STUB_GRAPH_LAUNCH_FAIL): the card's memory comes back, the mode goes off and the simulator runs the replay: the
#      mode-off output;
#   5. exact mode makes no card graph (its bits are the simulator's), same output;
#   6. (round 28, docs/models-r28.md) on an sm_90 profile, the graph's kernels launched with programmatic stream serialization (ggml's form): the captured
#      graph holds programmatic edges and is still made a card graph, same output as its mode-off run; VGPU_HOST_GPU_GRAPH_PDL=0 runs it node by node.
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/rtx3060}"
yaml="$root/nvidia/profiles/${profile#nvidia/}.yaml"
[[ -f "$yaml" ]] || { echo "SKIP: no profile $profile"; exit 0; }
cc="$(sed -n 's/^compute_capability: "\([0-9]*\)\.\([0-9]*\)".*/\1\2/p' "$yaml" | head -1)"
mp="$(sed -n 's/^  multiprocessors: \([0-9]*\).*/\1/p' "$yaml" | head -1)"
[[ -n "$cc" && -n "$mp" ]] || { echo "FAIL: cannot read the compute capability and SM count of $yaml"; exit 1; }
shopt -s nullglob
carts=("$shim"/libcudart.so.[0-9]*)
shopt -u nullglob
(( ${#carts[@]} )) || { echo "SKIP: libvgpucudart not built"; exit 0; }
[[ -e "$shim/libcuda.so.1" ]] || { echo "SKIP: libvgpucuda not built"; exit 0; }
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-graph.XXXXXX")"
trap 'rm -rf "$work"' EXIT
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$root/nvidia/tests/e2e/host_gpu_graph.cu" -L"$shim" -lcuda -o "$work/prog" || { echo "FAIL: host_gpu_graph.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -o "$work/libstubcuda.so" "$root/nvidia/tests/e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" 12 > "$work/off.out" 2> "$work/off.err" || { echo "FAIL: the run with the mode off failed"; tail -5 "$work/off.err"; exit 1; }
grep -q '^int: after the change: c' "$work/off.out" || { echo "FAIL: the mode-off run printed no result"; cat "$work/off.out"; exit 1; }
run() {   # <tag> [env...]
  local tag=$1
  shift
  : > "$work/$tag.log"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP="$mp" \
      STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 STUB_CARD_BUMP=1 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU=turbo VGPU_ENTERPRISE_MODE=turbo \
      VGPU_HOST_GPU_LOG=1 "$@" "$work/prog" 12 > "$work/$tag.out" 2> "$work/$tag.err"
}
same() { diff -q "$work/off.out" "$work/$1.out" > /dev/null || { echo "FAIL: $1: the output is not the mode-off output:"; diff "$work/off.out" "$work/$1.out" | head -8; fails=1; }; }
count() { grep -c "^$2\$" "$work/$1.log"; }
run on || { echo "FAIL: the turbo run failed"; tail -5 "$work/on.err"; fails=1; }
same on
# 12 replays then 4 after the change: the first of each runs node by node; the others are card graphs (one is lost to the outside launch at replay 7 only if
# it changed the graph, which it does not)
g="$(count on cuGraphLaunch)"; m="$(count on cuStreamEndCapture)"
(( g >= 12 && g <= 14 )) || { echo "FAIL: on: $g card graph launches, expected 12 to 14: $(grep -m3 'host_gpu_graph' "$work/on.err" | tr '\n' '|')"; fails=1; }
(( m >= 2 && m <= 3 )) || { echo "FAIL: on: $m card graphs made, expected 2 (one per form of the graph)"; fails=1; }
grep -q '^graph_nodes 5$' "$work/on.log" || { echo "FAIL: on: a card graph does not have the five nodes: $(grep -m2 graph_nodes "$work/on.log")"; fails=1; }
grep -q '^host_gpu_graph: ' "$work/on.err" || { echo "FAIL: on: no host_gpu_graph summary line"; fails=1; }
run nograph VGPU_HOST_GPU_GRAPH=0 || { echo "FAIL: the GRAPH=0 run failed"; tail -5 "$work/nograph.err"; fails=1; }
same nograph
(( $(count nograph cuGraphLaunch) == 0 )) || { echo "FAIL: nograph: a card graph with VGPU_HOST_GPU_GRAPH=0"; fails=1; }
(( $(count nograph cuLaunchKernel) >= 100 )) || { echo "FAIL: nograph: $(count nograph cuLaunchKernel) launches reached the card, expected every node's (>= 100)"; fails=1; }
run nobatch VGPU_HOST_GPU_BATCH=0 || { echo "FAIL: the BATCH=0 run failed"; tail -5 "$work/nobatch.err"; fails=1; }
same nobatch
(( $(count nobatch cuGraphLaunch) == 0 )) || { echo "FAIL: nobatch: a card graph with VGPU_HOST_GPU_BATCH=0"; fails=1; }
run gfail STUB_GRAPH_LAUNCH_FAIL=700 || { echo "FAIL: gfail: a refused graph launch failed the program"; tail -5 "$work/gfail.err"; fails=1; }
same gfail   # (what the card alone held came back and the simulator ran the replay)
grep -q 'cuGraphLaunch' "$work/gfail.log" || { echo "FAIL: gfail: no graph launch was tried"; fails=1; }
run exact VGPU_HOST_GPU=exact
same exact
(( $(count exact cuGraphLaunch) == 0 )) || { echo "FAIL: exact: a card graph in exact mode"; fails=1; }
# 6. programmatic edges (round 28)
p90=nvidia/h100
y90="$root/nvidia/profiles/${p90#nvidia/}.yaml"
mp90="$(sed -n 's/^  multiprocessors: \([0-9]*\).*/\1/p' "$y90" | head -1)"
if "$nvcc_bin" -std=c++17 -arch=sm_90 -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$root/nvidia/tests/e2e/host_gpu_graph.cu" -L"$shim" -lcuda -o "$work/prog90"; then
  env VGPU_GPU="$p90" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog90" 12 pdl > "$work/off90.out" 2> "$work/off90.err" || { echo "FAIL: the sm_90 pdl run with the mode off failed"; tail -5 "$work/off90.err"; fails=1; }
  grep -q 'pdl launch failed' "$work/off90.out" && { echo "FAIL: a programmatic launch failed with the mode off"; fails=1; }
  run90() {   # <tag> [env...]
    local tag=$1
    shift
    : > "$work/$tag.log"
    env VGPU_GPU="$p90" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM=90 STUB_MP="$mp90" \
        STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 STUB_CARD_BUMP=1 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU=turbo VGPU_ENTERPRISE_MODE=turbo \
        VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_GRAPH_WHY=1 "$@" "$work/prog90" 12 pdl > "$work/$tag.out" 2> "$work/$tag.err"
  }
  run90 pdl || { echo "FAIL: the pdl run failed"; tail -5 "$work/pdl.err"; fails=1; }
  diff -q "$work/off90.out" "$work/pdl.out" > /dev/null || { echo "FAIL: pdl: the output is not the mode-off output:"; diff "$work/off90.out" "$work/pdl.out" | head -8; fails=1; }
  gp="$(count pdl cuGraphLaunch)"
  (( gp >= 12 && gp <= 14 )) || { echo "FAIL: pdl: $gp card graph launches, expected 12 to 14 (a graph with programmatic edges): $(grep -m3 'host_gpu_graph' "$work/pdl.err" | tr '\n' '|')"; fails=1; }
  run90 pdl_off VGPU_HOST_GPU_GRAPH_PDL=0 || { echo "FAIL: the GRAPH_PDL=0 run failed"; tail -5 "$work/pdl_off.err"; fails=1; }
  diff -q "$work/off90.out" "$work/pdl_off.out" > /dev/null || { echo "FAIL: pdl_off: the output is not the mode-off output"; fails=1; }
  (( $(count pdl_off cuGraphLaunch) == 0 )) || { echo "FAIL: pdl_off: a card graph with VGPU_HOST_GPU_GRAPH_PDL=0"; fails=1; }
  grep -q 'runs node by node: a programmatic edge' "$work/pdl_off.err" || { echo "FAIL: pdl_off: no 'a programmatic edge' reason: $(grep -m2 host_gpu_graph "$work/pdl_off.err" | tr '\n' '|')"; fails=1; }
else
  echo "FAIL: host_gpu_graph.cu does not compile for sm_90"; fails=1
fi
(( fails == 0 )) && { echo "PASS: graphs on the stand-in card: $g graph launches, $m graphs made; $(grep -m1 '^host_gpu_graph: ' "$work/on.err"); programmatic edges: ${gp:-?} graph launches"; exit 0; }
exit 1
