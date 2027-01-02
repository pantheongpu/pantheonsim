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
#   7. (round 28 part U, patch 0077, docs/passthru-r28.md) a graph with a device-to-device copy node (the program's "copy" form): node by node without
#      VGPU_HOST_GPU_PASSTHRU and with VGPU_HOST_GPU_GRAPH_COPY=0; with VGPU_HOST_GPU_PASSTHRU=1 the card graph holds the copy in its place (seven nodes,
#      "capture copy" in the stand-in's log) and its replays are graph launches; the mode-off output every way.
#   7. (round 28 part Y, patch 0081, docs/lean-r28.md) VGPU_HOST_GPU_LEAN=1 on top of VGPU_HOST_GPU_PASSTHRU=1, both forms of the program: the mode-off
#      output, and the driver sees what it sees without the switch (as many graph launches, captures and kernel launches); the graph's order was kept
#      (host_gpu_lean: order_hits) and the launches' arguments were copied in the thread's buffer (arg_leases); without VGPU_HOST_GPU_PASSTHRU the
#      switch does nothing and says nothing.
#   9. (round 28 part AE, patch 0084; its step 8 on its own branch) VGPU_HOST_GPU_GRAPHSHAPE=1: the replay with a changed value takes the card graph with the new values (step 9 below).
#  10. (round 36 part R6, patch 0181, docs/newlen-r36.md) VGPU_HOST_GPU_GRAPHFIRST=1: a new graph's first replay is a cuGraphLaunch too (one more than without), the program's plain
#      and copy forms; without queued launches no kernel is known and no graph is made. The mode-off output every way. Steps 1 to 9 pin the switch off.
#  11. (round 38 part S, patch 0229, docs/smallbig-r38.md) VGPU_HOST_GPU_GRAPHSAME=1: a graph nobody touched since its last replay is launched without being read again, and after the
#      program changed a node it is read: every form of the program, with and without the pass-through state, gives the mode-off output and as many graph launches as without the switch.
#      VGPU_HOST_GPU_CARDEDGES=1: the captured kernels keep the program's programmatic edges (cuLaunchKernelEx, on sm_90 only, and none in a program without them).
#      VGPU_HOST_GPU_PINREAD=1: the program's page-locked block is registered at its second large read and let go before it is freed (as many registrations as unregistrations).
set -uo pipefail
export VGPU_HOST_GPU_GRAPHFIRST=0 VGPU_HOST_GPU_GRAPHSAME=0 VGPU_HOST_GPU_CARDEDGES=0 VGPU_HOST_GPU_PINREAD=0 VGPU_HOST_GPU_CARDSTORES=0
export VGPU_HOST_GPU_DEFAULTS="${VGPU_HOST_GPU_DEFAULTS:-0}"   # (round 28 fold, patch 0090: each step pins its switches against the old defaults; step 90 of run_host_gpu_stub.sh runs the new ones)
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
      VGPU_HOST_GPU_LOG=1 "$@" "$work/prog" 12 ${GARG:-} > "$work/$tag.out" 2> "$work/$tag.err"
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
# 7. the copy node (the fold: step 6 on part U's branch)
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" 12 copy > "$work/off_copy.out" 2> "$work/off_copy.err" || { echo "FAIL: the copy run with the mode off failed"; tail -5 "$work/off_copy.err"; exit 1; }
grep -q '^int: after the change: d' "$work/off_copy.out" || { echo "FAIL: the mode-off copy run printed no result"; cat "$work/off_copy.out"; exit 1; }
same_copy() { diff -q "$work/off_copy.out" "$work/$1.out" > /dev/null || { echo "FAIL: $1: the output is not the mode-off output:"; diff "$work/off_copy.out" "$work/$1.out" | head -8; fails=1; }; }
GARG=copy run copy_plain VGPU_HOST_GPU_GRAPHSEG=0 || { echo "FAIL: the copy run without pass-through failed"; tail -5 "$work/copy_plain.err"; fails=1; }
same_copy copy_plain
(( $(count copy_plain cuGraphLaunch) == 0 )) || { echo "FAIL: copy_plain: a card graph of a graph with a copy node, without VGPU_HOST_GPU_PASSTHRU"; fails=1; }
GARG=copy run copy_off VGPU_HOST_GPU_PASSTHRU=1 VGPU_HOST_GPU_GRAPH_COPY=0 VGPU_HOST_GPU_GRAPHSEG=0 || { echo "FAIL: the copy run with VGPU_HOST_GPU_GRAPH_COPY=0 failed"; tail -5 "$work/copy_off.err"; fails=1; }
same_copy copy_off
(( $(count copy_off cuGraphLaunch) == 0 )) || { echo "FAIL: copy_off: a card graph with VGPU_HOST_GPU_GRAPH_COPY=0"; fails=1; }
GARG=copy run copy_on VGPU_HOST_GPU_PASSTHRU=1 || { echo "FAIL: the copy run with VGPU_HOST_GPU_PASSTHRU=1 failed"; tail -5 "$work/copy_on.err"; fails=1; }
same_copy copy_on
gc="$(count copy_on cuGraphLaunch)"
(( gc >= 12 && gc <= 14 )) || { echo "FAIL: copy_on: $gc card graph launches, expected 12 to 14: $(grep -m3 'host_gpu_graph\|host_gpu_passthru' "$work/copy_on.err" | tr '\n' '|')"; fails=1; }
grep -q '^graph_nodes 7$' "$work/copy_on.log" || { echo "FAIL: copy_on: a card graph does not have the six kernels and the copy: $(grep -m2 graph_nodes "$work/copy_on.log")"; fails=1; }
(( $(count copy_on 'capture copy') >= 2 )) || { echo "FAIL: copy_on: the copy node was not captured into the card graphs"; fails=1; }
grep -Eq '^host_gpu_passthru_graph: copy=1 copy_graphs=[1-9]' "$work/copy_on.err" || { echo "FAIL: copy_on: $(grep -m1 '^host_gpu_passthru_graph' "$work/copy_on.err")"; fails=1; }
# 8. VGPU_HOST_GPU_LEAN (round 28 part Y, patch 0081; its step 7 on its own branch: 7 is 0077's copy step in the fold)
run pt VGPU_HOST_GPU_PASSTHRU=1 || { echo "FAIL: the pass-through run failed"; tail -5 "$work/pt.err"; fails=1; }
run lean VGPU_HOST_GPU_PASSTHRU=1 VGPU_HOST_GPU_LEAN=1 || { echo "FAIL: the lean run failed"; tail -5 "$work/lean.err"; fails=1; }
same pt
same lean
for call in cuGraphLaunch cuStreamEndCapture cuLaunchKernel; do
  (( $(count lean $call) == $(count pt $call) )) || { echo "FAIL: lean: $(count lean $call) $call, $(count pt $call) without the switch"; fails=1; }
done
grep -Eq '^host_gpu_lean: on=1 order_hits=[1-9][0-9]* order_misses=[1-9][0-9]* arg_leases=[1-9]' "$work/lean.err" || { echo "FAIL: lean: $(grep -m1 '^host_gpu_lean' "$work/lean.err" || echo 'no host_gpu_lean line')"; fails=1; }
grep -q '^host_gpu_lean' "$work/pt.err" && { echo "FAIL: pt: a host_gpu_lean line without the switch"; fails=1; }
GARG=copy run copy_lean VGPU_HOST_GPU_PASSTHRU=1 VGPU_HOST_GPU_LEAN=1 || { echo "FAIL: the copy run with VGPU_HOST_GPU_LEAN=1 failed"; tail -5 "$work/copy_lean.err"; fails=1; }
same_copy copy_lean
for call in cuGraphLaunch cuStreamEndCapture cuLaunchKernel 'capture copy'; do
  (( $(count copy_lean "$call") == $(count copy_on "$call") )) || { echo "FAIL: copy_lean: $(count copy_lean "$call") $call, $(count copy_on "$call") without the switch"; fails=1; }
done
run lean_alone VGPU_HOST_GPU_LEAN=1 || { echo "FAIL: the run with VGPU_HOST_GPU_LEAN=1 alone failed"; tail -5 "$work/lean_alone.err"; fails=1; }
same lean_alone
grep -q '^host_gpu_lean' "$work/lean_alone.err" && { echo "FAIL: lean_alone: the switch acted without VGPU_HOST_GPU_PASSTHRU"; fails=1; }
(( $(count lean_alone cuGraphLaunch) == g )) || { echo "FAIL: lean_alone: $(count lean_alone cuGraphLaunch) graph launches, $g without the switch"; fails=1; }
# 9. (round 28 part AE, patch 0084, docs/prefill2-r28.md; its step 8 on its own branch: 8 is 0081's lean step in the fold) VGPU_HOST_GPU_GRAPHSHAPE=1: the replay after the program pointed the first node at another buffer
#    (only a value differs) is not run node by node: the card graph is captured again with the new values and the card's exec takes them
#    (cuGraphExecUpdate), so all four replays after the change are graph launches (one more than without the switch) and no third graph is made; a
#    driver that refuses the update (STUB_GRAPH_UPDATE_FAIL=1) gets a new exec from the same capture; the copy form with pass-through likewise; the
#    mode-off output every way. Without the switch there is no host_gpu_graphshape line.
run gs VGPU_HOST_GPU_GRAPHSHAPE=1 || { echo "FAIL: the GRAPHSHAPE=1 run failed"; tail -5 "$work/gs.err"; fails=1; }
same gs
gs_line() { grep -m1 '^host_gpu_graphshape:' "$work/$1.err"; }
(( $(count gs cuGraphLaunch) == $(count on cuGraphLaunch) + 1 )) || { echo "FAIL: gs: $(count gs cuGraphLaunch) graph launches against $(count on cuGraphLaunch) without the switch (one more expected)"; fails=1; }
(( $(count gs cuGraphExecUpdate) == 1 && $(count gs cuGraphInstantiateWithFlags) == 1 )) || { echo "FAIL: gs: $(count gs cuGraphExecUpdate) updates, $(count gs cuGraphInstantiateWithFlags) instantiations (1 and 1 expected)"; fails=1; }
gs_line gs | grep -Eq '^host_gpu_graphshape: on=1 asked=1 patched=1 updated=1 reinstantiated=0 failed=0 nodes_changed=1 .* adopted=0 ' || { echo "FAIL: gs: $(gs_line gs)"; fails=1; }
grep -Eq '^host_gpu_graph: .* mismatched=0 ' "$work/gs.err" || { echo "FAIL: gs: a mismatched replay with the switch: $(grep -m1 '^host_gpu_graph: ' "$work/gs.err")"; fails=1; }
! grep -q '^host_gpu_graphshape:' "$work/on.err" || { echo "FAIL: a host_gpu_graphshape line without the switch"; fails=1; }
run gs_fail VGPU_HOST_GPU_GRAPHSHAPE=1 STUB_GRAPH_UPDATE_FAIL=1 || { echo "FAIL: the GRAPHSHAPE=1 run with refused updates failed"; tail -5 "$work/gs_fail.err"; fails=1; }
same gs_fail
(( $(count gs_fail cuGraphLaunch) == $(count gs cuGraphLaunch) && $(count gs_fail cuGraphInstantiateWithFlags) == 2 )) || { echo "FAIL: gs_fail: $(count gs_fail cuGraphLaunch) graph launches, $(count gs_fail cuGraphInstantiateWithFlags) instantiations"; fails=1; }
gs_line gs_fail | grep -Eq ' patched=1 updated=0 reinstantiated=1 failed=0 ' || { echo "FAIL: gs_fail: $(gs_line gs_fail)"; fails=1; }
GARG=copy run gs_copy VGPU_HOST_GPU_PASSTHRU=1 VGPU_HOST_GPU_GRAPHSHAPE=1 || { echo "FAIL: the copy form with GRAPHSHAPE=1 failed"; tail -5 "$work/gs_copy.err"; fails=1; }
diff -q "$work/off_copy.out" "$work/gs_copy.out" > /dev/null || { echo "FAIL: gs_copy: the output is not the mode-off output"; diff "$work/off_copy.out" "$work/gs_copy.out" | head -6; fails=1; }
gs_line gs_copy | grep -Eq ' patched=1 ' || { echo "FAIL: gs_copy: $(gs_line gs_copy)"; fails=1; }
(( $(count gs_copy 'capture copy') >= 2 )) || { echo "FAIL: gs_copy: the copy node was not captured again with the new values"; fails=1; }
#    The twin form: a NEW exec of the same five kernels with one argument value different (llama-server's new exec for a prompt of another length):
#    with the switch it takes the first exec's card graph (adopted, one more update) and all four of its replays are graph launches; without it the
#    first replay of the new exec runs node by node and a third card graph is made. The mode-off output both ways.
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" 12 twin > "$work/off_twin.out" 2> "$work/off_twin.err" || { echo "FAIL: the twin run with the mode off failed"; fails=1; }
grep -q '^int: after the twin: b' "$work/off_twin.out" || { echo "FAIL: the twin run printed no twin result"; fails=1; }
GARG=twin run twin_ref || { echo "FAIL: the twin run failed"; tail -5 "$work/twin_ref.err"; fails=1; }
GARG=twin run twin_gs VGPU_HOST_GPU_GRAPHSHAPE=1 || { echo "FAIL: the twin run with GRAPHSHAPE=1 failed"; tail -5 "$work/twin_gs.err"; fails=1; }
for t in twin_ref twin_gs; do diff -q "$work/off_twin.out" "$work/$t.out" > /dev/null || { echo "FAIL: $t: not the mode-off output"; diff "$work/off_twin.out" "$work/$t.out" | head -6; fails=1; }; done
(( $(count twin_gs cuGraphLaunch) == $(count twin_ref cuGraphLaunch) + 2 )) || { echo "FAIL: twin_gs: $(count twin_gs cuGraphLaunch) graph launches against $(count twin_ref cuGraphLaunch) without the switch (two more expected)"; fails=1; }
(( $(count twin_gs cuGraphInstantiateWithFlags) == 1 && $(count twin_ref cuGraphInstantiateWithFlags) == 3 )) || { echo "FAIL: twin: $(count twin_gs cuGraphInstantiateWithFlags) card graphs made with the switch (1), $(count twin_ref cuGraphInstantiateWithFlags) without (3)"; fails=1; }
gs_line twin_gs | grep -Eq ' patched=2 .* adopted=1 adopted_same=0' || { echo "FAIL: twin_gs: $(gs_line twin_gs)"; fails=1; }
# 10. A graph's first replay as one card graph.
run first VGPU_HOST_GPU_GRAPHFIRST=1 || { echo "FAIL: the run with GRAPHFIRST=1 failed"; tail -5 "$work/first.err"; fails=1; }
same first
GARG=copy run first_copy VGPU_HOST_GPU_GRAPHFIRST=1 VGPU_HOST_GPU_PASSTHRU=1 || { echo "FAIL: the copy run with GRAPHFIRST=1 failed"; tail -5 "$work/first_copy.err"; fails=1; }
same_copy first_copy
for t in first:on:5 first_copy:copy_on:7; do IFS=: read -r t o n <<< "$t"
  (( $(count $t cuGraphLaunch) == $(count $o cuGraphLaunch) + 1 )) || { echo "FAIL: $t: $(count $t cuGraphLaunch) card graph launches against $(count $o cuGraphLaunch) without the switch (one more expected)"; fails=1; }
  grep -q "^host_gpu_graphfirst: on=1 asked=1 made=1 nodes=$n failed=0 refused=none" "$work/$t.err" || { echo "FAIL: $t: $(grep -m1 '^host_gpu_graphfirst' "$work/$t.err")"; fails=1; }
done
run first_nobatch VGPU_HOST_GPU_GRAPHFIRST=1 VGPU_HOST_GPU_BATCH=0 || { echo "FAIL: the run with GRAPHFIRST=1 and BATCH=0 failed"; tail -5 "$work/first_nobatch.err"; fails=1; }
same first_nobatch
(( $(count first_nobatch cuGraphLaunch) == 0 )) || { echo "FAIL: first_nobatch: a card graph was launched with VGPU_HOST_GPU_BATCH=0"; fails=1; }
# 11. The same graph, the program's edges, the page-locked block.
sb() { grep -m1 '^host_gpu_smallbig:' "$work/$1.err"; }
pass="VGPU_HOST_GPU_LOG=0 VGPU_HOST_GPU_MIN_THREADS=1 VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_PASSTHRU=1 VGPU_HOST_GPU_PASSTHRU_N=8 VGPU_HOST_GPU_LAUNCHQ=1 VGPU_HOST_GPU_GRAPHSHAPE=1"
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" 12 pin > "$work/off_pin.out" 2> "$work/off_pin.err" || { echo "FAIL: the pin run with the mode off failed"; fails=1; }
grep -q '^int: page-locked 1.3 ' "$work/off_pin.out" || { echo "FAIL: the pin run printed no result"; fails=1; }
for form in plain copy twin pin; do
  ref=off; arg=; [[ $form == plain ]] || { ref=off_$form; arg=$form; }
  for way in card pass; do
    more=VGPU_HOST_GPU_GRAPHSHAPE=1; [[ $way == card ]] || more=$pass
    for sw in 0 1; do
      # shellcheck disable=SC2086
      GARG=$arg run same_${form}_${way}_$sw $more VGPU_HOST_GPU_PASSTHRU=1 VGPU_HOST_GPU_GRAPHSAME=$sw || { echo "FAIL: the $form form ($way, GRAPHSAME=$sw) failed"; tail -5 "$work/same_${form}_${way}_$sw.err"; fails=1; }
      diff -q "$work/$ref.out" "$work/same_${form}_${way}_$sw.out" > /dev/null || { echo "FAIL: same_${form}_${way}_$sw: not the mode-off output"; diff "$work/$ref.out" "$work/same_${form}_${way}_$sw.out" | head -6; fails=1; }
    done
    t=same_${form}_${way}
    (( $(count ${t}_1 cuGraphLaunch) == $(count ${t}_0 cuGraphLaunch) )) || { echo "FAIL: $t: $(count ${t}_1 cuGraphLaunch) graph launches, $(count ${t}_0 cuGraphLaunch) without the switch"; fails=1; }
    sb ${t}_1 | grep -Eq ' graphs_same=([89]|[1-9][0-9]) ' || { echo "FAIL: $t: $(sb ${t}_1)"; fails=1; }
    [[ $way == card ]] || sb ${t}_1 | grep -Eq ' quick=[1-9]' || { echo "FAIL: $t: no replay went by the lists: $(sb ${t}_1)"; fails=1; }
    ! grep -q '^host_gpu_smallbig' "$work/${t}_0.err" || { echo "FAIL: $t: a host_gpu_smallbig line without the switches"; fails=1; }
  done
done
if [[ -x "$work/prog90" ]]; then
  run90 edges VGPU_HOST_GPU_CARDEDGES=1 VGPU_HOST_GPU_GRAPHSHAPE=1 VGPU_HOST_GPU_GRAPHSAME=1 || { echo "FAIL: the CARDEDGES run failed"; tail -5 "$work/edges.err"; fails=1; }
  diff -q "$work/off90.out" "$work/edges.out" > /dev/null || { echo "FAIL: edges: not the mode-off output"; fails=1; }
  # five kernels in the graph, four edges, captured twice (made, then given the changed value)
  (( $(count edges 'capture programmatic') == 8 && $(count edges 'capture launch') == 10 )) || { echo "FAIL: edges: $(count edges 'capture programmatic') programmatic of $(count edges 'capture launch') captured launches (8 of 10 expected)"; fails=1; }
  (( $(count pdl 'capture programmatic') == 0 )) || { echo "FAIL: pdl: programmatic edges without the switch"; fails=1; }
fi
run edges_none VGPU_HOST_GPU_CARDEDGES=1
same edges_none
(( $(count edges_none 'capture programmatic') == 0 )) || { echo "FAIL: edges_none: programmatic edges the program does not have"; fails=1; }
for sw in 0 1; do
  # shellcheck disable=SC2086
  GARG=pin run pin_$sw $pass VGPU_HOST_GPU_PREFILL120=1 VGPU_HOST_GPU_THIN=1 VGPU_HOST_GPU_GRAPHSAME=1 VGPU_HOST_GPU_PINREAD=$sw || { echo "FAIL: the pin run with PINREAD=$sw failed"; tail -5 "$work/pin_$sw.err"; fails=1; }
  diff -q "$work/off_pin.out" "$work/pin_$sw.out" > /dev/null || { echo "FAIL: pin_$sw: not the mode-off output"; diff "$work/off_pin.out" "$work/pin_$sw.out" | head -6; fails=1; }
done
(( $(count pin_0 cuMemHostRegister) == 0 )) || { echo "FAIL: pin_0: a registration without the switch"; fails=1; }
(( $(count pin_1 cuMemHostRegister) == 2 && $(count pin_1 cuMemHostUnregister) == 2 )) || { echo "FAIL: pin_1: $(count pin_1 cuMemHostRegister) registrations, $(count pin_1 cuMemHostUnregister) undone (2 and 2 expected): $(sb pin_1)"; fails=1; }
# 11. (round 38 part C, docs/prefill-r38.md) A graph with host functions between its kernels: with VGPU_HOST_GPU_GRAPHSEG=1 its two longer runs of nodes and
#     its copy alone are a card graph each (12 replays of e1, 6 of e2 beside it: 3 * (11 + 5), six graphs made, none taken from a live exec; after e1 is
#     destroyed e3 takes its two longer ones, 2 * 4, and makes the copy's, 3, and 3 for e2's last), the host function runs in its place, no write map is asked
#     for that nobody filled, and the output is the mode-off output; a refused graph launch leaves the replay to the simulator; without the switch no card
#     graph. VGPU_HOST_GPU_HOSTREG=1 makes the registered buffer's pages and changes no byte.
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" 12 host > "$work/off_host.out" 2> "$work/off_host.err" || { echo "FAIL: the host form with the mode off failed"; tail -5 "$work/off_host.err"; fails=1; }
grep -q '^int: host calls 69$' "$work/off_host.out" && grep -q '^int: registered 0 same 1 threes 5242880 unregistered 0$' "$work/off_host.out" || { echo "FAIL: the mode-off host form: $(tail -2 "$work/off_host.out" | tr '\n' '|')"; fails=1; }
hs=(VGPU_HOST_GPU_PASSTHRU=1 VGPU_HOST_GPU_GRAPHSHAPE=1 VGPU_HOST_GPU_GRAPHSEG=1)
GARG=host run seg_ref VGPU_HOST_GPU_PASSTHRU=1 VGPU_HOST_GPU_GRAPHSHAPE=1 VGPU_HOST_GPU_GRAPHSEG=0 VGPU_HOST_GPU_HOSTREG=0 || { echo "FAIL: the host form failed"; tail -5 "$work/seg_ref.err"; fails=1; }
GARG=host run seg "${hs[@]}" VGPU_HOST_GPU_HOSTREG=1 || { echo "FAIL: the host form with GRAPHSEG=1 failed"; tail -5 "$work/seg.err"; fails=1; }
GARG=host run seg_noshape VGPU_HOST_GPU_PASSTHRU=1 VGPU_HOST_GPU_GRAPHSHAPE=0 VGPU_HOST_GPU_GRAPHSEG=1 || { echo "FAIL: the host form with GRAPHSEG=1 and GRAPHSHAPE=0 failed"; tail -5 "$work/seg_noshape.err"; fails=1; }
GARG=host run seg_fail "${hs[@]}" STUB_GRAPH_LAUNCH_FAIL=700 || { echo "FAIL: the host form with refused graph launches failed"; tail -5 "$work/seg_fail.err"; fails=1; }
GARG=host run seg_exact "${hs[@]}" VGPU_HOST_GPU_HOSTREG=1 VGPU_HOST_GPU=exact || { echo "FAIL: the host form in exact mode failed"; tail -5 "$work/seg_exact.err"; fails=1; }
for t in seg_ref seg seg_noshape seg_fail seg_exact; do diff -q "$work/off_host.out" "$work/$t.out" > /dev/null || { echo "FAIL: $t: not the mode-off output"; diff "$work/off_host.out" "$work/$t.out" | head -8; fails=1; }; done
(( $(count seg_ref cuGraphLaunch) == 0 && $(count seg_exact cuGraphLaunch) == 0 )) || { echo "FAIL: a card graph of the host form without the switch or in exact mode"; fails=1; }
(( $(count seg cuGraphLaunch) == 62 && $(count seg cuGraphInstantiateWithFlags) == 7 )) || { echo "FAIL: seg: $(count seg cuGraphLaunch) graph launches, $(count seg cuGraphInstantiateWithFlags) card graphs made (62 and 7 expected)"; fails=1; }
(( $(count seg_noshape cuGraphLaunch) == 60 && $(count seg_noshape cuGraphInstantiateWithFlags) == 9 )) || { echo "FAIL: seg_noshape: $(count seg_noshape cuGraphLaunch) graph launches, $(count seg_noshape cuGraphInstantiateWithFlags) card graphs made (60 and 9 expected)"; fails=1; }
grep -q '^host_gpu_graphseg: on=1 replays=23 card=62 ' "$work/seg.err" || { echo "FAIL: seg: $(grep -m1 '^host_gpu_graphseg' "$work/seg.err")"; fails=1; }
grep -q '^host_gpu_graph: .* map_failed=0 ' "$work/seg.err" || { echo "FAIL: seg: $(grep -m1 '^host_gpu_graph:' "$work/seg.err")"; fails=1; }
grep -Eq '^host_gpu_hostreg: on=1 registered=1 mib=5\.0 ' "$work/seg.err" || { echo "FAIL: seg: $(grep -m1 '^host_gpu_hostreg' "$work/seg.err")"; fails=1; }
! grep -Eq '^host_gpu_(graphseg|hostreg):' "$work/seg_ref.err" "$work/seg_exact.err" || { echo "FAIL: a graphseg or hostreg line without the switches"; fails=1; }
# 12. (round 38 fold) Steps 11's two together: segments with the switches of patch 0229, without and with the pass-through state: the mode-off output, as many card graphs and graph launches as
#     without them, and no programmatic edge inside a segment (the segments make their own node views, which are not marked).
sbs=(VGPU_HOST_GPU_GRAPHSAME=1 VGPU_HOST_GPU_CARDEDGES=1 VGPU_HOST_GPU_PINREAD=1 VGPU_HOST_GPU_CARDSTORES=1)
for way in card pass; do
  more=; [[ $way == card ]] || more=$pass
  # shellcheck disable=SC2086
  GARG=host run seg_sb0_$way $more "${hs[@]}" VGPU_HOST_GPU_HOSTREG=1 || { echo "FAIL: the host form ($way) failed"; tail -5 "$work/seg_sb0_$way.err"; fails=1; }
  # shellcheck disable=SC2086
  GARG=host run seg_sb1_$way $more "${hs[@]}" VGPU_HOST_GPU_HOSTREG=1 "${sbs[@]}" || { echo "FAIL: the host form ($way) with patch 0229's switches failed"; tail -5 "$work/seg_sb1_$way.err"; fails=1; }
  for t in seg_sb0_$way seg_sb1_$way; do diff -q "$work/off_host.out" "$work/$t.out" > /dev/null || { echo "FAIL: $t: not the mode-off output"; diff "$work/off_host.out" "$work/$t.out" | head -8; fails=1; }; done
  for c in cuGraphLaunch cuGraphInstantiateWithFlags; do
    (( $(count seg_sb0_$way $c) > 0 && $(count seg_sb1_$way $c) == $(count seg_sb0_$way $c) )) || { echo "FAIL: seg_sb1_$way: $(count seg_sb1_$way $c) $c, $(count seg_sb0_$way $c) without patch 0229's switches"; fails=1; }
  done
  # (the segment of the copy alone, which has no kernel that could write a map: none is asked for)
  for t in seg_sb0_$way seg_sb1_$way; do grep -q '^host_gpu_graph: .* map_failed=0 ' "$work/$t.err" || { echo "FAIL: $t: $(grep -m1 '^host_gpu_graph:' "$work/$t.err")"; fails=1; }; done
  (( $(count seg_sb1_$way 'capture programmatic') == 0 )) || { echo "FAIL: seg_sb1_$way: a programmatic edge inside a segment"; fails=1; }
done
(( fails == 0 )) && { echo "PASS: graphs on the stand-in card: $g graph launches, $m graphs made; $(grep -m1 '^host_gpu_graph: ' "$work/on.err"); programmatic edges: ${gp:-?} graph launches"; exit 0; }
exit 1
