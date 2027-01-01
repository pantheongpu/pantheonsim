#!/usr/bin/env bash
# Round 28 part T (patch 0076, docs/fusion-r28.md): a ggml-cuda fused kernel launched with its output on its input (host_gpu_fusion.cu: the name, the
# arguments and the overlap of Ollama v0.21.0's topk_moe_cuda launch), with VGPU_HOST_GPU_FUSION, on the CPU side and against the stand-in driver
# (host_gpu_stub_driver.c), so that it runs on every machine, card or not. What it pins:
#   1. the premise: with the blocks run one after another (one simulator thread) the program's result is not the "every load before any store" result,
#      in simple mode and in turbo mode with the switch unset; simple mode is the same with the switch set (the mode is never touched);
#   2. turbo mode, no card, VGPU_HOST_GPU_FUSION=1: the result is the "every load before any store" one, at 1 thread and at 4 (three runs), and the
#      host_gpu_fusion_cpu line counts one copy; =report copies nothing and names the launch on stderr;
#   3. a card that refuses the module (the simulator runs the launch): the same result, the copy made on the CPU side;
#   4. a card that takes the launch (STUB_CARD_OK=1 STUB_KEEP_MEMORY=1): with the switch set the driver is given one queued device-to-device copy ahead of
#      the kernel and the kernel's first argument is not the program's pointer (the scratch); with it unset there is no copy and the argument is the program's;
#   5. a verify run (VGPU_HOST_GPU_VERIFY=1): the copy is made before the card is offered the launch (no copy on the card, the card is given the copy's
#      address), and the program's result is the simulator's: "every load before any store";
#   6. a CUDA graph of the launch replayed: the card graph made from it has the copy as a node ("capture copy", "graph_copies 1" at each graph launch);
#      with the switch unset it has none.
set -uo pipefail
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
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-fusion.XXXXXX")"
trap 'rm -rf "$work"' EXIT
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$root/nvidia/tests/e2e/host_gpu_fusion.cu" -L"$shim" -lcuda -o "$work/prog" || { echo "FAIL: host_gpu_fusion.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -o "$work/libstubcuda.so" "$root/nvidia/tests/e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
# cpu <tag> <threads> <mode> [env...] [-- prog args]: no card
cpu() {
  local tag=$1 threads=$2 mode=$3
  shift 3
  env -u VGPU_HOST_GPU -u VGPU_HOST_GPU_FUSION VGPU_GPU="$profile" VGPU_THREADS="$threads" VGPU_ENTERPRISE_MODE="$mode" LD_LIBRARY_PATH="$shim" "$@" "$work/prog" > "$work/$tag.out" 2> "$work/$tag.err"
}
# card <tag> <prog arg> [env...]: turbo mode with the stand-in driver, every launch sent
card() {
  local tag=$1 arg=$2
  shift 2
  : > "$work/$tag.log"
  env -u VGPU_HOST_GPU_FUSION VGPU_GPU="$profile" VGPU_THREADS=1 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP="$mp" STUB_LOG_ARG0=1 \
      VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU=turbo VGPU_ENTERPRISE_MODE=turbo VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_ROUTE=card \
      VGPU_HOST_GPU_MIN_THREADS=1 VGPU_HOST_GPU_MIN_WORK=1 VGPU_HOST_GPU_ROUTE_DIR=off "$@" "$work/prog" $arg > "$work/$tag.out" 2> "$work/$tag.err"
}
result() { sed -n 's/^fusion: launch 0 result=\([a-z]*\) ids=ok$/\1/p' "$work/$1.out"; }
count() { grep -c "^$2\$" "$work/$1.log"; }
want() { [[ "$(result "$1")" == "$2" ]] || { echo "FAIL: $1: result '$(result "$1")', expected '$2': $(tail -2 "$work/$1.out" | tr '\n' '|') $(tail -3 "$work/$1.err" | tr '\n' '|')"; fails=1; }; }
# 1. the premise
cpu simple 1 simple || { echo "FAIL: the simple-mode run failed"; tail -5 "$work/simple.err"; exit 1; }
want simple other
cpu simple_on 1 simple VGPU_HOST_GPU_FUSION=1; want simple_on other
diff -q "$work/simple.out" "$work/simple_on.out" > /dev/null || { echo "FAIL: VGPU_HOST_GPU_FUSION=1 changes simple mode's output"; fails=1; }
cpu turbo_unset 1 turbo; want turbo_unset other
cpu turbo_zero 1 turbo VGPU_HOST_GPU_FUSION=0; want turbo_zero other
# 2. the CPU side's copy
cpu turbo_on 1 turbo VGPU_HOST_GPU_FUSION=1; want turbo_on first
grep -q '^host_gpu_fusion_cpu: mode=guard seen=1 overlaps=1 copies=1 ' "$work/turbo_on.err" || { echo "FAIL: turbo_on: $(grep -m1 host_gpu_fusion "$work/turbo_on.err")"; fails=1; }
for i in 1 2 3; do cpu turbo_on4_$i 4 turbo VGPU_HOST_GPU_FUSION=1; want turbo_on4_$i first; done
cpu turbo_report 1 turbo VGPU_HOST_GPU_FUSION=report; want turbo_report other
grep -q '^host_gpu_fusion: overlap (cpu) topk_moe_cuda ' "$work/turbo_report.err" || { echo "FAIL: turbo_report: no overlap line: $(grep -m1 host_gpu_fusion "$work/turbo_report.err")"; fails=1; }
# 3. a card that refuses the module: the simulator runs the launch on the CPU side's copy
card refuse plain VGPU_HOST_GPU_FUSION=1; want refuse first
(( $(count refuse cuMemcpyDtoDAsync) == 0 )) || { echo "FAIL: refuse: a copy on a card that ran nothing"; fails=1; }
# 4. a card that takes the launch
logits="$(sed -n 's/^fusion: logits=\(0x[0-9a-f]*\) .*/\1/p' "$work/simple.out")"
card take_on plain VGPU_HOST_GPU_FUSION=1 STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 || { echo "FAIL: take_on failed"; tail -5 "$work/take_on.err"; fails=1; }
(( $(count take_on cuLaunchKernel) == 1 )) || { echo "FAIL: take_on: $(count take_on cuLaunchKernel) launches reached the card, expected 1: $(grep -m3 'stays in the simulator' "$work/take_on.err" | tr '\n' '|')"; fails=1; }
(( $(count take_on cuMemcpyDtoDAsync) == 1 )) || { echo "FAIL: take_on: $(count take_on cuMemcpyDtoDAsync) queued copies on the card, expected 1"; fails=1; }
grep -B1 -m1 '^cuLaunchKernel$' "$work/take_on.log" | grep -q '^cuMemcpyDtoDAsync$' || { echo "FAIL: take_on: the copy is not right ahead of the kernel: $(grep -B2 -m1 '^cuLaunchKernel$' "$work/take_on.log" | tr '\n' '|')"; fails=1; }
arg0="$(sed -n 's/^arg0 \(0x[0-9a-f]*\)$/\1/p' "$work/take_on.log" | head -1)"
[[ -n "$arg0" && "$arg0" != "$(sed -n 's/^fusion: logits=\(0x[0-9a-f]*\) .*/\1/p' "$work/take_on.out")" ]] || { echo "FAIL: take_on: the kernel was given '$arg0', the program's own pointer"; fails=1; }
grep -q '^host_gpu_fusion: mode=guard card_seen=1 card_overlaps=1 card_copies=1 card_copied_bytes=8448 card_kept=0 ' "$work/take_on.err" || { echo "FAIL: take_on: $(grep -m1 '^host_gpu_fusion' "$work/take_on.err")"; fails=1; }
card take_off plain STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 || { echo "FAIL: take_off failed"; fails=1; }
(( $(count take_off cuLaunchKernel) == 1 && $(count take_off cuMemcpyDtoDAsync) == 0 )) || { echo "FAIL: take_off: $(count take_off cuLaunchKernel) launches, $(count take_off cuMemcpyDtoDAsync) copies, expected 1 and 0"; fails=1; }
arg0="$(sed -n 's/^arg0 \(0x[0-9a-f]*\)$/\1/p' "$work/take_off.log" | head -1)"
[[ "$arg0" == "$(sed -n 's/^fusion: logits=\(0x[0-9a-f]*\) .*/\1/p' "$work/take_off.out")" ]] || { echo "FAIL: take_off: the kernel was given '$arg0', not the program's pointer"; fails=1; }
# 5. a verify run
card verify plain VGPU_HOST_GPU_FUSION=1 VGPU_HOST_GPU_VERIFY=1 STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 || { echo "FAIL: verify failed"; tail -5 "$work/verify.err"; fails=1; }
want verify first
(( $(count verify cuLaunchKernel) == 1 && $(count verify cuMemcpyDtoDAsync) == 0 )) || { echo "FAIL: verify: $(count verify cuLaunchKernel) launches, $(count verify cuMemcpyDtoDAsync) copies on the card, expected 1 and 0"; fails=1; }
arg0="$(sed -n 's/^arg0 \(0x[0-9a-f]*\)$/\1/p' "$work/verify.log" | head -1)"
[[ -n "$arg0" && "$arg0" != "$(sed -n 's/^fusion: logits=\(0x[0-9a-f]*\) .*/\1/p' "$work/verify.out")" ]] || { echo "FAIL: verify: the card was given '$arg0', the program's own pointer"; fails=1; }
# 6. a CUDA graph of the launch
card graph_on "graph 4" VGPU_HOST_GPU_FUSION=1 STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 || { echo "FAIL: graph_on failed"; tail -5 "$work/graph_on.err"; fails=1; }
(( $(count graph_on cuGraphLaunch) >= 2 )) || { echo "FAIL: graph_on: $(count graph_on cuGraphLaunch) card graph launches, expected 2 or more: $(grep -m3 'host_gpu_graph' "$work/graph_on.err" | tr '\n' '|')"; fails=1; }
(( $(count graph_on 'capture copy') >= 1 )) || { echo "FAIL: graph_on: the card graph has no copy node"; fails=1; }
(( $(count graph_on 'graph_copies 1') == $(count graph_on cuGraphLaunch) )) || { echo "FAIL: graph_on: $(count graph_on 'graph_copies 1') of $(count graph_on cuGraphLaunch) graph launches made the copy"; fails=1; }
card graph_off "graph 4" STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 || { echo "FAIL: graph_off failed"; fails=1; }
(( $(count graph_off cuGraphLaunch) >= 2 && $(count graph_off 'capture copy') == 0 )) || { echo "FAIL: graph_off: $(count graph_off cuGraphLaunch) graph launches, $(count graph_off 'capture copy') copy nodes, expected 2 or more and 0"; fails=1; }
(( fails == 0 )) && { echo "PASS: the copy on the CPU side (1 and 4 threads, a refusing card, a verify run), on the card (queued ahead of the kernel) and in a card graph ($(count graph_on cuGraphLaunch) graph launches)"; exit 0; }
exit 1
