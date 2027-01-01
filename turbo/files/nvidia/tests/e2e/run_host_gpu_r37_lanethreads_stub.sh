#!/usr/bin/env bash
# Round 37 part J (patch 0204, docs/qwen4bypass-r37.md): VGPU_HOST_GPU_LAUNCHLANE=1 on the stand-in driver (no card) with several launching threads while others load and unload modules,
# allocate and free, make and destroy streams and texture objects (host_gpu_r37_lanethreads.cu), and with CUPTI's callbacks and kernel records switched on and off between launches, an
# _exit and an abort() (host_gpu_r37_lanetrace.cu). What the programs print must be the same with the lane and without. CARD=1: on this machine's card, the memory compared too.
# A build with ThreadSanitizer runs the first program under it (VGPU_R37_TSAN=1, a build whose host_gpu_r26_libs_ns.inc opens the driver without RTLD_DEEPBIND, which the sanitizer refuses: scripts/r37-qwen4bypass/tsan.sh): any report is a failure.
set -uo pipefail
unset VGPU_HOST_GPU_LAUNCHPATH VGPU_HOST_GPU_DRVPATH VGPU_HOST_GPU_LAUNCHLANE   # (every run names its own; one exported by the caller would switch the "old" run on)
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/rtx3060}"
yaml="$root/nvidia/profiles/${profile#nvidia/}.yaml"
[[ -f "$yaml" ]] || { echo "SKIP: no profile $profile"; exit 0; }
cc="$(sed -n 's/^compute_capability: "\([0-9]*\)\.\([0-9]*\)".*/\1\2/p' "$yaml" | head -1)"
mp="$(sed -n 's/^  multiprocessors: \([0-9]*\).*/\1/p' "$yaml" | head -1)"
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
cc_bin="$(command -v cc || command -v gcc)"
san=""
[[ ${VGPU_R37_TSAN:-0} == 1 ]] && san="-fsanitize=thread"
[[ -n "$san" || -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r37-lanethreads.XXXXXX")"
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
cuda_lib="$(cd "$(dirname "$nvcc_bin")/../lib64" 2>/dev/null && pwd)"
build() { "$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets ${san:+-Xcompiler $san -Xcompiler -g} -c "$e2e/$1.cu" -o "$work/$1.o" && c++ $san -o "$work/$1" "$work/$1.o" -L"$cuda_lib" -L"$cuda_lib/stubs" "${@:2}" -lcudart -lcuda -lpthread -ldl; }
build host_gpu_r37_lanethreads || { echo "FAIL: host_gpu_r37_lanethreads.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 ${san:+-Wl,-Bsymbolic} -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/host_gpu_r37_lanethreads"; then exit 0; fi
card=(${san:+VGPU_HOST_GPU_LIBS=0} VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1)
[[ ${CARD:-0} == 1 ]] && card=()
fails=0
aslr=(timeout -k 5 "${LIMIT:-300}"); ulimit -c 0   # (a deadlock is a failure, not a hang)
# (this ThreadSanitizer needs setarch. Not ours: the stubs nvcc writes keep the launch's handle in a static every thread writes)
[[ -n "$san" ]] && { aslr+=(setarch -R); printf 'race_top:__device_stub__\n' > "$work/supp"; export TSAN_OPTIONS="suppressions=$work/supp second_deadlock_stack=1"; }
run() { local n=$1 want=$2 p=$3 a=$4; shift 4; env VGPU_GPU="$profile" VGPU_THREADS=4 VGPU_QUIET=0 LD_LIBRARY_PATH="$shim" "${card[@]}" VGPU_HOST_GPU_ROUTE_DIR=off VGPU_HOST_GPU_SAMPLE=0 VGPU_HOST_GPU=turbo \
  VGPU_HOST_GPU_MIN_THREADS=1 VGPU_HOST_GPU_MIN_WORK=1 VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_PASSTHRU_N=4 VGPU_HOST_GPU_LAUNCHPATH=1 "$@" "${aslr[@]}" "$work/$p" $a > "$work/$n.out" 2> "$work/$n.err"; local rc=$?
  [[ $rc == "$want" ]] || { echo "FAIL: the $n run ended with $rc, not $want"; tail -n 25 "$work/$n.out"; grep -v "^host_gpu" "$work/$n.err" | tail -n 5; fails=1; }; }
line() { grep -m1 '^host_gpu_launchlane:' "$work/$1.err"; }
sent() { line "$1" | sed -nE 's/.* sent=([0-9]+).*/\1/p'; }
same() { diff "$work/$1.out" "$work/$2.out" > "$work/diff" || { echo "FAIL: the $2 run prints other lines than $1: $(cat "$work/diff")"; fails=1; }; }
rounds=${ROUNDS:-400}
run threads_off 0 host_gpu_r37_lanethreads "$rounds ${CARD:-0}" VGPU_HOST_GPU_LAUNCHLANE=0
run threads_on 0 host_gpu_r37_lanethreads "$rounds ${CARD:-0}" VGPU_HOST_GPU_LAUNCHLANE=1
same threads_off threads_on
(( $(sent threads_on) >= 100 )) || { echo "FAIL: the lane sent $(sent threads_on) launches of the threads: $(line threads_on)"; fails=1; }
for n in threads_off threads_on; do
  c=$(grep -c "WARNING: ThreadSanitizer" "$work/$n.err"); [[ $c == 0 ]] || { echo "FAIL: $c ThreadSanitizer reports in the $n run"; fails=1; }
  [[ -z "${KEEP:-}" ]] || { mkdir -p "$KEEP"; cp "$work/$n".{out,err} "$KEEP"/; }
done
cupti="$(ls "$shim"/libcupti.so.[0-9]* 2>/dev/null | head -1)"
inc="$(dirname "$nvcc_bin")/../include"
if [[ -z "$san" && -f "$inc/cupti.h" && -n "$cupti" ]]; then
  build host_gpu_r37_lanetrace "$cupti" -Wl,--allow-shlib-undefined || { echo "FAIL: host_gpu_r37_lanetrace.cu does not compile"; exit 1; }
  for v in 0 1; do
    run "trace_$v" 0 host_gpu_r37_lanetrace "" VGPU_HOST_GPU_LAUNCHLANE=$v
    run "exit_$v" 0 host_gpu_r37_lanetrace "37" VGPU_HOST_GPU_LAUNCHLANE=$v
    run "abort_$v" 134 host_gpu_r37_lanetrace "37 1" VGPU_HOST_GPU_LAUNCHLANE=$v
  done
  for n in trace exit abort; do
    same "${n}_0" "${n}_1"
    [[ "$(grep -c '^host_gpu' "$work/${n}_0.err")" -gt 0 || $n != trace ]] || { echo "FAIL: no exit lines"; fails=1; }
  done
  a=$(grep -m1 -oE '[0-9]+ launches ran on the card, [0-9]+ in the simulator' "$work/trace_0.err"); b=$(grep -m1 -oE '[0-9]+ launches ran on the card, [0-9]+ in the simulator' "$work/trace_1.err")
  [[ -n "$a" && "$a" == "$b" ]] || { echo "FAIL: counted '$b' with the lane, '$a' without"; fails=1; }
  (( $(sent trace_1) >= 100 )) || { echo "FAIL: the lane sent $(sent trace_1) launches of the traced program: $(line trace_1)"; fails=1; }
  [[ -z "${KEEP:-}" ]] || cp "$work"/{trace,exit,abort}_?.{out,err} "$KEEP"/
  smi=()
  if vgpu="$(ls "${VGPU_BUILD_DIR:-$root/build}"/{vgpu,engine-build/vgpu} 2>/dev/null | head -1)" && [[ -n "$vgpu" ]]; then   # the counts another process reads while the program runs
    for v in 0 1; do
      mkfifo "$work/in$v"
      run "smi_$v" 0 host_gpu_r37_lanetrace "wait 2037" VGPU_HOST_GPU_LAUNCHLANE=$v < "$work/in$v" & pid=$!
      exec 7> "$work/in$v"
      for at in sent waited; do
        for _ in $(seq 600); do grep -q "^$at" "$work/smi_$v.out" 2>/dev/null && break; sleep 0.1; done
        smi+=("$("$vgpu" smi --details | sed -nE 's/.*Kernels +: ([0-9]+).*/\1/p' | head -1)")
        echo >&7
      done
      exec 7>&-
      wait $pid
    done
    [[ "${smi[1]}" == 2037 && "${smi[3]}" == 2037 ]] || { echo "FAIL: vgpu smi says ${smi[1]} launches after a wait without the lane, ${smi[3]} with it, not 2037"; fails=1; }
    (( 2037 - ${smi[2]:-0} < 128 )) || { echo "FAIL: vgpu smi says ${smi[2]} of 2037 launches before a wait with the lane"; fails=1; }
  fi
  traced="; traced program: $b, $(sent trace_1) by the lane; vgpu smi before and after a wait: ${smi[*]:0:2} without, ${smi[*]:2:2} with"
else
  traced="; no traced program (a sanitizer, or no libcupti in this build)"
fi
(( fails == 0 )) && { echo "PASS: threads: $(line threads_on)${traced:-}"; exit 0; }
exit 1
