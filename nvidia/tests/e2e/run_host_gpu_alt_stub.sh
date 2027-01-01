#!/usr/bin/env bash
# Turbo mode with launches that alternate between the card and the simulator while much memory is live (docs/perf-design/12-host-gpu-turbo.md section 29), tested with the
# stand-in driver (host_gpu_stub_driver.c) so that it runs on every machine, card or not. The program (host_gpu_alt.cu) launches `bump` (the card can run it) and `bump2`
# (kept in the simulator with VGPU_HOST_GPU_TURBO_OFF=mufu) in turn, and the stand-in card computes `bump` for any launch it is sent, so every form prints the same lines.
# What it pins (every output equals the mode-off output):
#   1. 80 MiB live, default policy: after the first changes of side, which moved the 80 MiB each, the size rules decide and the launches of `bump` stay in the simulator
#      (at most 3 of the 12 reach the card);
#   2. the same with VGPU_HOST_GPU_ALT=0: every launch of `bump` goes to the card (12), the rule before section 29;
#   3. 1 MiB live (a change of side costs next to nothing): every launch of `bump` goes to the card, with the rule on;
#   4. exact mode and the plain simulator are not touched (their outputs are the mode-off output; nothing reaches the card in exact mode, which has no `bump2` verdict to alter);
#   5. VGPU_HOST_GPU_ALT_MIB=1,1 makes the 1 MiB program trip too (the thresholds are the rule's own, not a special case).
#   6. (round 28 part P, patch 0072, docs/memtrack-r28.md) VGPU_HOST_GPU_MEMTRACK=1 with VGPU_HOST_GPU_ALT=0: every launch of `bump` goes to the card as in 2, and a
#      launch of the simulator's leaves on the card what only the card holds: far fewer bytes are read back than in 2 (only the chunks `bump2` and the program
#      touch), the program's small reads take their own bytes, and the output is the mode-off output; =lazy and =exact each alone, and =0, likewise.
#   7. (round 31 part A, patch 0112, docs/allhelp-r31.md) VGPU_HOST_GPU_ALL=1 under the 0090 defaults (VGPU_HOST_GPU_DEFAULTS=1), MEMTRACK, MEMTRACK_USER and
#      BIGCARD unset: all three on (kR29DefaultWith), the memtrack line as with VGPU_HOST_GPU_MEMTRACK=1 VGPU_HOST_GPU_MEMTRACK_USER=1, a host_gpu_bigcard line,
#      the mode-off output; a set value wins (MEMTRACK=0, BIGCARD=0: no line); VGPU_HOST_GPU_DEFAULTS=0 or ALL unset: neither line.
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
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-alt.XXXXXX")"
trap 'rm -rf "$work"' EXIT
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$root/nvidia/tests/e2e/host_gpu_alt.cu" -L"$shim" -lcuda -o "$work/prog" || { echo "FAIL: host_gpu_alt.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -o "$work/libstubcuda.so" "$root/nvidia/tests/e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
off() { env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" $1 > "$work/off_${1// /_}.out" 2> "$work/off_${1// /_}.err" || { echo "FAIL: the $1 run with the mode off failed"; tail -5 "$work/off_${1// /_}.err"; exit 1; }; }
run() {   # <tag> "<mib> <rounds>" [env...]
  local tag=$1 arg=$2
  shift 2
  : > "$work/$tag.log"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP="$mp" \
      STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 STUB_CARD_BUMP=1 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU=turbo \
      VGPU_HOST_GPU_TURBO_OFF=mufu VGPU_HOST_GPU_LOG=1 "$@" "$work/prog" $arg > "$work/$tag.out" 2> "$work/$tag.err" || { echo "FAIL: the $tag run failed"; tail -5 "$work/$tag.err"; fails=1; }
}
same() { diff -q "$work/off_${2// /_}.out" "$work/$1.out" > /dev/null || { echo "FAIL: $1: the output is not the mode-off output:"; diff "$work/off_${2// /_}.out" "$work/$1.out" | head -6; fails=1; }; }
launches() { grep -c '^cuLaunchKernel$' "$work/$1.log"; }
want() {   # <tag> <min> <max> <why>
  local n; n="$(launches "$1")"
  (( n >= $2 && n <= $3 )) || { echo "FAIL: $1: $n launches reached the card, expected $2 to $3 ($4): $(grep -m4 'host_gpu' "$work/$1.err" | tr '\n' '|')"; fails=1; }
}
off "80 12"; off "1 12"
run big "80 12"
same big "80 12"; want big 1 3 "80 MiB moved by each change of side: the size rules decide after two"
grep -q 'host_gpu_side: .*paying=1' "$work/big.err" || { echo "FAIL: big: the summary does not say the rule tripped: $(grep host_gpu_side "$work/big.err")"; fails=1; }
run big_off "80 12" VGPU_HOST_GPU_ALT=0
same big_off "80 12"; want big_off 12 12 "VGPU_HOST_GPU_ALT=0"
run small "1 12"
same small "1 12"; want small 12 12 "1 MiB a change is not worth a policy"
grep -q 'host_gpu_side: .*paying=0' "$work/small.err" || { echo "FAIL: small: the rule tripped on 1 MiB: $(grep host_gpu_side "$work/small.err")"; fails=1; }
run small_low "1 12" VGPU_HOST_GPU_ALT_MIB=1,1
same small_low "1 12"; want small_low 1 3 "thresholds of 1 MiB"
run exact "80 12" VGPU_HOST_GPU=exact
same exact "80 12"
# 6. lazy pulls and exact reads (the summary's host_gpu_memtrack line). Lazy pulls need the write watch; with a userfaultfd that answers no touch made by
#    the kernel (the usual unprivileged one) they are used only with VGPU_HOST_GPU_MEMTRACK_USER=1, which the forms below set but mt_plain.
back() { sed -n 's/^host_gpu: .* MiB went to the card, \([0-9]*\)\.[0-9]* MiB came back$/\1/p' "$work/$1.err" | head -1; }
mtline() { grep -m1 '^host_gpu_memtrack' "$work/$1.err"; }
for v in 1 lazy exact 0; do
  run mt_$v "80 12" VGPU_HOST_GPU_ALT=0 VGPU_HOST_GPU_MEMTRACK=$v VGPU_HOST_GPU_MEMTRACK_USER=1
  same mt_$v "80 12"; want mt_$v 12 12 "VGPU_HOST_GPU_ALT=0 with VGPU_HOST_GPU_MEMTRACK=$v"
done
! grep -q '^host_gpu_memtrack:' "$work/mt_0.err" || { echo "FAIL: VGPU_HOST_GPU_MEMTRACK=0 prints the memtrack line"; fails=1; }
! grep -q '^host_gpu_memtrack:' "$work/big_off.err" || { echo "FAIL: the memtrack line is printed with the switch unset"; fails=1; }
grep -q '^host_gpu_memtrack: ' "$work/mt_1.err" || { echo "FAIL: VGPU_HOST_GPU_MEMTRACK=1: no host_gpu_memtrack line"; fails=1; }
grep -Eq '^host_gpu_memtrack: lazy=0 exact=1 ' "$work/mt_exact.err" || { echo "FAIL: VGPU_HOST_GPU_MEMTRACK=exact: $(mtline mt_exact)"; fails=1; }
#    with `bump2` on the card too (no class off that it has) the program's two reads of 16 bytes at the end are of chunks only the card holds: each
#    takes its 16 bytes, where the gate pulled a 64 KiB chunk for each
run mt_reads "80 12" VGPU_HOST_GPU_ALT=0 VGPU_HOST_GPU_TURBO_OFF=call VGPU_HOST_GPU_MEMTRACK=exact
same mt_reads "80 12"; want mt_reads 24 24 "every launch on the card"
grep -Eq '^host_gpu_memtrack: lazy=0 exact=1 .* exact_reads=2 exact_bytes=32 ' "$work/mt_reads.err" || { echo "FAIL: VGPU_HOST_GPU_MEMTRACK=exact, reads of card-only chunks: $(mtline mt_reads)"; fails=1; }
#    without VGPU_HOST_GPU_MEMTRACK_USER: lazy only where the kernel's touches are answered too, else everything is pulled as before; never a failure
run mt_plain "80 12" VGPU_HOST_GPU_ALT=0 VGPU_HOST_GPU_MEMTRACK=lazy
same mt_plain "80 12"; want mt_plain 12 12 "VGPU_HOST_GPU_MEMTRACK=lazy alone"
grep -Eq '^host_gpu_memtrack: (lazy=1 .* kernel_touches=1|lazy=0 .* kernel_touches=0) ' "$work/mt_plain.err" || { echo "FAIL: VGPU_HOST_GPU_MEMTRACK=lazy without the user switch: $(mtline mt_plain)"; fails=1; }
if grep -q '^host_gpu_memtrack: lazy=1 ' "$work/mt_lazy.err"; then
  # every change of side left the 80 MiB on the card, the launches of `bump` that followed pushed next to nothing, and the run ended with chunks never read
  grep -Eq '^host_gpu_memtrack: lazy=1 exact=0 flips=[1-9][0-9]* left_on_card_bytes=[1-9][0-9]{7,} .* filled_chunks=[1-9][0-9]* .* strays=0 .* lost=0 ' "$work/mt_lazy.err" || { echo "FAIL: VGPU_HOST_GPU_MEMTRACK=lazy: $(mtline mt_lazy)"; fails=1; }
  b_old=$(back big_off); b_new=$(back mt_lazy)
  [[ -n $b_old && -n $b_new ]] && (( b_new * 4 < b_old )) || { echo "FAIL: VGPU_HOST_GPU_MEMTRACK=lazy read back ${b_new:-?} MiB against ${b_old:-?} MiB without it"; fails=1; }
  # the card stops answering reads of its memory while chunks are still on it: the program ends with the error of a failed pull, inside the time limit
  # a card launch that itself reads lazy chunks (the test's knob: they are not handed back to the card first, so the launch pushes them, and each read
  # of one, on the launch path under the gate's lock, waits for the service thread's read of the card): same output, and it ends
  run mt_noside "80 12" VGPU_HOST_GPU_ALT=0 VGPU_HOST_GPU_MEMTRACK=lazy VGPU_HOST_GPU_MEMTRACK_USER=1 VGPU_HOST_GPU_MEMTRACK_TEST=noside
  same mt_noside "80 12"; want mt_noside 12 12 "lazy chunks read by card launches"
  f_side=$(sed -n 's/.* filled_chunks=\([0-9]*\).*/\1/p' "$work/mt_lazy.err"); f_noside=$(sed -n 's/.* filled_chunks=\([0-9]*\).*/\1/p' "$work/mt_noside.err")
  (( ${f_noside:-0} > ${f_side:-0} )) || { echo "FAIL: lazy chunks read by card launches: $f_noside chunks answered, $f_side without the knob: $(mtline mt_noside)"; fails=1; }
  : > "$work/mt_fail.log"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/mt_fail.log" STUB_SM="$cc" STUB_MP="$mp" STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 STUB_CARD_BUMP=1 \
      VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU=turbo VGPU_HOST_GPU_TURBO_OFF=mufu VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_ALT=0 VGPU_HOST_GPU_MEMTRACK=lazy \
      VGPU_HOST_GPU_MEMTRACK_USER=1 STUB_DTOH_FAIL_AFTER=0 timeout 120 "$work/prog" 80 12 > "$work/mt_fail.out" 2> "$work/mt_fail.err"
  rc=$?
  (( rc != 124 )) || { echo "FAIL: a card that stops answering reads: the program hung"; fails=1; }
  grep -q 'cudaLaunchKernel: .*data only the card held is lost' "$work/mt_fail.err" || { echo "FAIL: a card that stops answering reads: no launch failed with the loss: $(tail -2 "$work/mt_fail.err")"; fails=1; }
  grep -Eq '^host_gpu_memtrack: lazy=1 .* lost=[1-9]' "$work/mt_fail.err" || { echo "FAIL: a card that stops answering reads: $(mtline mt_fail)"; fails=1; }
else
  echo "note: no lazy pulls on this machine ($(grep -m1 'no lazy pulls' "$work/mt_lazy.err" | cut -c1-140)): step 6 checked the outputs only"
fi
# 7. (round 31 part A, patch 0112) all-card brings its helpers: BIGCARD, MEMTRACK and MEMTRACK_USER on when not set while ALL is on, under the defaults only.
mtkind() { grep -m1 -o '^host_gpu_memtrack: lazy=[01] exact=[01]' "$work/$1.err"; }
for t in "a7_on" "a7_set VGPU_HOST_GPU_MEMTRACK=0 VGPU_HOST_GPU_BIGCARD=0" "a7_old VGPU_HOST_GPU_DEFAULTS=0" "a7_noall VGPU_HOST_GPU_ALL=0"; do
  tag=${t%% *}; ex=(); [[ $t == *" "* ]] && read -ra ex <<< "${t#* }"
  al=(VGPU_HOST_GPU_ALL=1); [[ $tag == a7_noall ]] && al=()
  run $tag "80 12" VGPU_HOST_GPU_DEFAULTS=1 VGPU_HOST_GPU_ROUTE_DIR=off "${al[@]}" "${ex[@]}"
  same $tag "80 12"
done
[[ -n "$(mtkind a7_on)" && "$(mtkind a7_on)" == "$(mtkind mt_1)" ]] || { echo "FAIL: step 7: ALL=1 under the defaults: memtrack '$(mtkind a7_on)', with MEMTRACK=1 MEMTRACK_USER=1 '$(mtkind mt_1)'"; fails=1; }
grep -q '^host_gpu_bigcard: on=1 ' "$work/a7_on.err" || { echo "FAIL: step 7: ALL=1 under the defaults: no host_gpu_bigcard line"; fails=1; }
for tag in a7_set a7_old a7_noall; do
  ! grep -Eq '^host_gpu_(memtrack|bigcard):' "$work/$tag.err" || { echo "FAIL: step 7: $tag: $(grep -E '^host_gpu_(memtrack|bigcard):' "$work/$tag.err" | cut -c1-80 | tr '\n' '|')"; fails=1; }
done
(( fails == 0 )) && { echo "PASS: changes of side that move much memory: $(sort "$work/big.log" | uniq -c | tr -s ' ' | tr '\n' ';')"; exit 0; }
exit 1
