#!/usr/bin/env bash
# Round 28 part X (patch 0080, docs/torchk-r28.md): a program that hands library calls to the card runs its own kernels there too
# (VGPU_HOST_GPU_TORCHK=1), with no card: the stand-in driver with memory (host_gpu_stub_driver.c, STUB_KEEP_MEMORY=1) whose launches succeed and
# compute nothing (STUB_CARD_OK=1), and patch 0073's stand-in libraries (host_gpu_r28_libs2_stub_lib.c: the cuFFT "transform" is out = in + 1). The
# program is patch 0079's (host_gpu_r28_settle.cu): 11 launches of a kernel that leaves memory as it was, a transform out of place, 2 launches, a
# transform in place, 1 launch. The size policy here keeps every one of its launches in the simulator (VGPU_HOST_GPU_MIN_THREADS over their size), as
# it keeps PyTorch's small kernels.
#   1. the switch unset, VGPU_HOST_GPU_LIBS2=1 VGPU_HOST_GPU_SETTLE2=1: both transforms run in the stand-in library, no launch reaches the card;
#   2. VGPU_HOST_GPU_TORCHK=1: the same output; the first transform starts the card-first admission (host_gpu_torchk: engaged=1 engaged_at=11), the 3
#      launches after it run on the stand-in card, and the second transform, which arrives with the card holding memory, stays in the library
#      (libs_stayed=1, card=2) and is settled by its operands (narrow_calls=1);
#   3. ... without VGPU_HOST_GPU_SETTLE2: nothing changes from step 1 with that switch unset (engaged=0, no launch on the card);
#   4. VGPU_HOST_GPU_ALL=1 (the user's own card-first admission): without the switch both transforms step aside to the host (card=0, patch 0067); with
#      it both stay in the library (card=2, libs_stayed=2), every launch on the card, and the switch does not start anything itself (engaged=0);
#   5. VGPU_HOST_GPU_ALL=0, or a fixed VGPU_HOST_GPU_ROUTE: the user's choice stands (engaged=0, no launch on the card);
#   6. ... with VGPU_HOST_GPU_LIBS2_VERIFY=1: the simulator's result is the program's (the mode-off output), nothing starts;
#   7. the library fails after writing its output (STUB_LIBS2_EXEC_FAIL): the host computes both transforms (the mode-off output), nothing starts;
#      failing only on the second, in-place transform, after the admission started: the first result is the library's, the second the host's from
#      the operand as it was;
#   8. exact mode with the switches set: the mode-off output;
#   9. (round 36, patch 0168) the round 30 defaults with a route directory, and a kernel turbo refuses (SETTLE_REFUSED) after the admission has started: the
#      router is gone by then, and its record's session, which points to it, is left alone. Before the patch this was a segmentation fault.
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
shopt -s nullglob
carts=("$shim"/libcudart.so.[0-9]*); ffts=("$shim"/libcufft.so.[0-9]*)
shopt -u nullglob
(( ${#carts[@]} && ${#ffts[@]} )) || { echo "SKIP: libvgpucudart or libvgpucufft not built"; exit 0; }
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-r28-torchk.XXXXXX")"
export VGPU_HOST_GPU_ROUTE_DIR=off
trap 'rm -rf "$work"' EXIT
e2e="$root/nvidia/tests/e2e"
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$e2e/host_gpu_r28_settle.cu" -o "$work/prog" -L"$shim" -lcufft \
  || { echo "FAIL: host_gpu_r28_settle.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -DSTUB_CARD_ALLOC -o "$work/libstubcuda.so" "$e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
mkdir -p "$work/libs"
for so in libcublasLt.so.13 libcublas.so.13 libcufft.so.12; do
  "$cc_bin" -shared -fPIC -O1 -Wl,-soname,$so -o "$work/libs/$so" "$e2e/host_gpu_r28_libs2_stub_lib.c" -ldl || { echo "FAIL: the stand-in library does not compile"; exit 1; }
done
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
# The size policy keeps every launch of the program's (the largest is 1,048,576 threads) unless something lifts it; the router is on (no fixed route:
# a fixed one is the user's choice, step 5) and too short a run for it to leave today's rules.
run() {   # <tag> [env...]
  local tag=$1
  shift
  : > "$work/$tag.log"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1 \
      VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_LIBS_DIR="$work/libs" VGPU_HOST_GPU_LIBS2_DIR="$work/libs" \
      VGPU_HOST_GPU_MIN_THREADS=1000000000 VGPU_HOST_GPU_MIN_WORK=1000000000000000 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 \
      VGPU_HOST_GPU_SAMPLE=0 VGPU_HOST_GPU_SETTLE2_STAT=1 "$@" "$work/prog" > "$work/$tag.out" 2> "$work/$tag.err"
}
torchk() { grep -m1 "^host_gpu_torchk: on=" "$work/$1.err"; }
settle() { grep -m1 "^host_gpu_settle: on=" "$work/$1.err"; }
libs2() { grep -m1 "^host_gpu_libs2: family=fft" "$work/$1.err"; }
launches() { grep -c '^launch on' "$work/$1.log"; }
env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$work/prog" > "$work/off.out" 2> "$work/off.err" || { echo "FAIL: the run with the mode off failed"; tail -5 "$work/off.err"; exit 1; }
grep -q '^settle out_plus_one=0 inplace_plus_one=0 in_same=1 bystander_same=1 ' "$work/off.out" || { echo "FAIL: the mode-off output: $(cat "$work/off.out")"; exit 1; }
same() { diff -q "$work/$1.out" "$work/$2.out" > /dev/null || { echo "FAIL: $3: $(cat "$work/$2.out") (expected: $(cat "$work/$1.out"))"; fails=1; }; }
lib=(VGPU_HOST_GPU=turbo VGPU_HOST_GPU_LIBS2=1 VGPU_HOST_GPU_LIBS2_FORCE=1)
# 1.
run before "${lib[@]}" VGPU_HOST_GPU_SETTLE2=1 || { echo "FAIL: the run with the switch unset failed"; tail -5 "$work/before.err"; fails=1; }
grep -q '^settle out_plus_one=1 inplace_plus_one=1 in_same=1 bystander_same=1 ' "$work/before.out" || { echo "FAIL: the switch unset: $(cat "$work/before.out"); $(libs2 before)"; fails=1; }
(( $(launches before) == 0 )) || { echo "FAIL: the switch unset: $(launches before) launches reached the stand-in card under a policy that keeps them all: this test would test nothing"; fails=1; }
libs2 before | grep -q ' card=2 host_by_rule=0 refused=0 lib_refused=0 ' || { echo "FAIL: the switch unset: $(libs2 before)"; fails=1; }
! grep -q '^host_gpu_torchk' "$work/before.err" || { echo "FAIL: a host_gpu_torchk line with the switch unset"; fails=1; }
# 2.
run on "${lib[@]}" VGPU_HOST_GPU_SETTLE2=1 VGPU_HOST_GPU_TORCHK=1 || { echo "FAIL: the run with VGPU_HOST_GPU_TORCHK=1 failed"; tail -5 "$work/on.err"; fails=1; }
same before on "VGPU_HOST_GPU_TORCHK=1 changes the output"
torchk on | grep -q ' on=1 settle2=1 engage=1 small=1 engaged=1 engaged_at=11 libs_stayed=1 ' || { echo "FAIL: VGPU_HOST_GPU_TORCHK=1: $(torchk on)"; fails=1; }
(( $(launches on) == 3 )) || { echo "FAIL: VGPU_HOST_GPU_TORCHK=1: $(launches on) launches on the stand-in card, 3 expected (the ones after the first transform)"; fails=1; }
libs2 on | grep -q ' card=2 host_by_rule=0 refused=0 lib_refused=0 ' || { echo "FAIL: VGPU_HOST_GPU_TORCHK=1: $(libs2 on)"; fails=1; }
settle on | grep -q ' on=1 .* held_calls=1 narrow_calls=1 .* settled_mib=0.000 ' || { echo "FAIL: VGPU_HOST_GPU_TORCHK=1: the second transform was not settled by its operands: $(settle on)"; fails=1; }
# 3.
run nosettle "${lib[@]}" VGPU_HOST_GPU_TORCHK=1 || { echo "FAIL: the run with VGPU_HOST_GPU_TORCHK=1 and no VGPU_HOST_GPU_SETTLE2 failed"; fails=1; }
same before nosettle "VGPU_HOST_GPU_TORCHK=1 without VGPU_HOST_GPU_SETTLE2 changes the output"
torchk nosettle | grep -q ' on=1 settle2=0 .* engaged=0 engaged_at=0 libs_stayed=0 small_to_card=0 ' || { echo "FAIL: without VGPU_HOST_GPU_SETTLE2: $(torchk nosettle)"; fails=1; }
(( $(launches nosettle) == 0 )) || { echo "FAIL: without VGPU_HOST_GPU_SETTLE2: $(launches nosettle) launches on the stand-in card"; fails=1; }
# 4.
run all "${lib[@]}" VGPU_HOST_GPU_SETTLE2=1 VGPU_HOST_GPU_ALL=1 || { echo "FAIL: the run with VGPU_HOST_GPU_ALL=1 failed"; tail -5 "$work/all.err"; fails=1; }
same off all "VGPU_HOST_GPU_ALL=1 without the switch: the transforms should have stepped aside to the host"
# (a library that took no call prints no line of its own)
[[ -z "$(libs2 all)" ]] || libs2 all | grep -q ' card=0 ' || { echo "FAIL: VGPU_HOST_GPU_ALL=1 without the switch: $(libs2 all)"; fails=1; }
(( $(launches all) == 14 )) || { echo "FAIL: VGPU_HOST_GPU_ALL=1: $(launches all) launches on the stand-in card, 14 expected"; fails=1; }
run allon "${lib[@]}" VGPU_HOST_GPU_SETTLE2=1 VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_TORCHK=1 || { echo "FAIL: the run with VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_TORCHK=1 failed"; tail -5 "$work/allon.err"; fails=1; }
same before allon "VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_TORCHK=1 changes the output"
torchk allon | grep -q ' engaged=0 engaged_at=0 libs_stayed=2 ' || { echo "FAIL: VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_TORCHK=1: $(torchk allon)"; fails=1; }
libs2 allon | grep -q ' card=2 host_by_rule=0 refused=0 lib_refused=0 ' || { echo "FAIL: VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_TORCHK=1: $(libs2 allon)"; fails=1; }
(( $(launches allon) == 14 )) || { echo "FAIL: VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_TORCHK=1: $(launches allon) launches on the stand-in card, 14 expected"; fails=1; }
settle allon | grep -q ' held_calls=2 narrow_calls=2 .* settled_mib=0.000 ' || { echo "FAIL: VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_TORCHK=1: $(settle allon)"; fails=1; }
# 5.
for choice in VGPU_HOST_GPU_ALL=0 VGPU_HOST_GPU_ROUTE=default VGPU_HOST_GPU_ROUTE=0; do
  run user "${lib[@]}" VGPU_HOST_GPU_SETTLE2=1 VGPU_HOST_GPU_TORCHK=1 $choice || { echo "FAIL: the run with $choice failed"; fails=1; }
  same before user "$choice with the switch changes the output"
  torchk user | grep -q ' engaged=0 engaged_at=0 libs_stayed=0 ' || { echo "FAIL: $choice: $(torchk user)"; fails=1; }
  (( $(launches user) == 0 )) || { echo "FAIL: $choice: $(launches user) launches on the stand-in card"; fails=1; }
done
# 5b. (round 36, patch 0166) VGPU_HOST_GPU_CARDSTAY=1: the admission of step 2 turns the direct copies on (a host_gpu_thin line); without the admission
#     (no VGPU_HOST_GPU_SETTLE2) it does not. The output is step 1's.
run stay "${lib[@]}" VGPU_HOST_GPU_SETTLE2=1 VGPU_HOST_GPU_TORCHK=1 VGPU_HOST_GPU_CARDSTAY=1 || { echo "FAIL: the run with VGPU_HOST_GPU_CARDSTAY=1 failed"; tail -5 "$work/stay.err"; fails=1; }
same before stay "VGPU_HOST_GPU_CARDSTAY=1 changes the output"
torchk stay | grep -q ' engaged=1 engaged_at=11 ' || { echo "FAIL: VGPU_HOST_GPU_CARDSTAY=1: $(torchk stay)"; fails=1; }
grep -q '^host_gpu_thin: on=1 ' "$work/stay.err" || { echo "FAIL: VGPU_HOST_GPU_CARDSTAY=1: the admission did not turn the direct copies on"; fails=1; }
run staydflt "${lib[@]}" VGPU_HOST_GPU_SETTLE2=1 VGPU_HOST_GPU_TORCHK=1 VGPU_HOST_GPU_DEFAULTS=1 || { echo "FAIL: the run with the defaults failed"; tail -5 "$work/staydflt.err"; fails=1; }
same before staydflt "VGPU_HOST_GPU_CARDSTAY unset (a default) changes the output"
grep -q '^host_gpu_thin: on=1 ' "$work/staydflt.err" || { echo "FAIL: VGPU_HOST_GPU_CARDSTAY unset (a default): the admission did not turn the direct copies on"; fails=1; }
run stayoff "${lib[@]}" VGPU_HOST_GPU_SETTLE2=1 VGPU_HOST_GPU_TORCHK=1 VGPU_HOST_GPU_CARDSTAY=0 || { echo "FAIL: the run with VGPU_HOST_GPU_CARDSTAY=0 failed"; tail -5 "$work/stayoff.err"; fails=1; }
same before stayoff "VGPU_HOST_GPU_CARDSTAY=0 changes the output"
! grep -q '^host_gpu_thin: ' "$work/stayoff.err" || { echo "FAIL: direct copies with VGPU_HOST_GPU_CARDSTAY=0"; fails=1; }
! grep -q '^host_gpu_thin: ' "$work/on.err" || { echo "FAIL: direct copies without VGPU_HOST_GPU_CARDSTAY"; fails=1; }
run staynot "${lib[@]}" VGPU_HOST_GPU_TORCHK=1 VGPU_HOST_GPU_CARDSTAY=1 || { echo "FAIL: the run with VGPU_HOST_GPU_CARDSTAY=1 and no VGPU_HOST_GPU_SETTLE2 failed"; fails=1; }
! grep -q '^host_gpu_thin: ' "$work/staynot.err" || { echo "FAIL: VGPU_HOST_GPU_CARDSTAY=1 turned the direct copies on without a card policy"; fails=1; }
# 5c. (round 36 part Q6, patch 0180) VGPU_HOST_GPU_TORCHHELP=1: the admission of step 2 brings BIGCARD, MEMTRACK and MEMTRACK_USER; not without the
#     admission, not where the user set the variable, not with VGPU_HOST_GPU_CARDHELP=0. The output is step 1's.
help() { grep -m1 '^host_gpu_torchhelp: ' "$work/$1.err"; }
for t in "help_on|bigcard=1 memtrack=1 memtrack_user=1 |" "help_user|bigcard=0 memtrack=0 memtrack_user=1 |VGPU_HOST_GPU_BIGCARD=0 VGPU_HOST_GPU_MEMTRACK=0" \
         "help_no||VGPU_HOST_GPU_CARDHELP=0" "help_unset||VGPU_HOST_GPU_TORCHHELP=0" "help_noadm||VGPU_HOST_GPU_ALL=0"; do
  IFS='|' read -r tag want extra <<< "$t"
  run "$tag" "${lib[@]}" VGPU_QUIET=0 VGPU_HOST_GPU_SETTLE2=1 VGPU_HOST_GPU_TORCHK=1 VGPU_HOST_GPU_CARDHELP=1 VGPU_HOST_GPU_TORCHHELP=1 $extra || { echo "FAIL: the $tag run failed"; tail -5 "$work/$tag.err"; fails=1; }
  same before "$tag" "VGPU_HOST_GPU_TORCHHELP=1 $extra changes the output"
  if [[ -n "$want" ]]; then help "$tag" | grep -q "turned on $want" || { echo "FAIL: VGPU_HOST_GPU_TORCHHELP=1 $extra: '$(help "$tag")', wanted '$want'"; fails=1; }
  else [[ -z "$(help "$tag")" ]] || { echo "FAIL: VGPU_HOST_GPU_TORCHHELP=1 $extra: $(help "$tag")"; fails=1; }; fi
done
# 5d. The same program with an ELECT in its kernel (class Never without BIGCARD), the simulated H100 and an sm_90 stand-in card: every launch is refused, the
#     ones before the admission too; with the switch those refusals are decided again and the three launches after the admission reach the card.
if "$nvcc_bin" -std=c++17 -arch=sm_90 -DSETTLE_ELECT -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$e2e/host_gpu_r28_settle.cu" -o "$work/prog90" -L"$shim" -lcufft; then
  run90() {   # <tag> [env...]
    local tag=$1
    shift
    : > "$work/$tag.log"
    env VGPU_GPU=nvidia/h100 VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM=90 STUB_MP=132 STUB_INIT_MS=0 STUB_KEEP_MEMORY=1 STUB_CARD_OK=1 \
        VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_LIBS_DIR="$work/libs" VGPU_HOST_GPU_LIBS2_DIR="$work/libs" \
        VGPU_HOST_GPU_MIN_THREADS=1 VGPU_HOST_GPU_MIN_WORK=0 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 \
        VGPU_HOST_GPU_SAMPLE=0 VGPU_QUIET=0 "${lib[@]}" VGPU_HOST_GPU_SETTLE2=1 VGPU_HOST_GPU_TORCHK=1 "$@" "$work/prog90" > "$work/$tag.out" 2> "$work/$tag.err"
  }
  run90 e90 || { echo "FAIL: the ELECT run failed"; tail -5 "$work/e90.err"; fails=1; }
  same before e90 "the ELECT program"
  torchk e90 | grep -q ' engaged=1 engaged_at=11 ' && (( $(launches e90) == 0 )) || { echo "FAIL: the ELECT run: $(torchk e90), $(launches e90) launches on the stand-in card, 0 expected"; fails=1; }
  run90 e90h VGPU_HOST_GPU_CARDHELP=1 VGPU_HOST_GPU_TORCHHELP=1 || { echo "FAIL: the ELECT run with VGPU_HOST_GPU_TORCHHELP=1 failed"; tail -5 "$work/e90h.err"; fails=1; }
  same before e90h "the ELECT program with VGPU_HOST_GPU_TORCHHELP=1"
  help e90h | grep -q ' judged_again=1$' && (( $(launches e90h) == 3 )) || { echo "FAIL: the ELECT run with VGPU_HOST_GPU_TORCHHELP=1: '$(help e90h)', $(launches e90h) launches on the stand-in card, 3 expected"; fails=1; }
else echo "FAIL: host_gpu_r28_settle.cu does not compile for sm_90"; fails=1; fi
# 6.
run verify "${lib[@]}" VGPU_HOST_GPU_SETTLE2=1 VGPU_HOST_GPU_TORCHK=1 VGPU_HOST_GPU_LIBS2_VERIFY=1 || { echo "FAIL: the verify run failed"; tail -5 "$work/verify.err"; fails=1; }
same off verify "verify with the switch does not give the simulator's result"
torchk verify | grep -q ' engaged=0 ' || { echo "FAIL: verify: $(torchk verify)"; fails=1; }
libs2 verify | grep -q ' card=0 .* verified=2 ' || { echo "FAIL: verify: $(libs2 verify)"; fails=1; }
# 7.
run fail "${lib[@]}" VGPU_HOST_GPU_SETTLE2=1 VGPU_HOST_GPU_TORCHK=1 STUB_LIBS2_EXEC_FAIL=11 || { echo "FAIL: the run with a library that fails after writing failed"; tail -5 "$work/fail.err"; fails=1; }
same off fail "a library that fails after writing its output"
torchk fail | grep -q ' engaged=0 ' || { echo "FAIL: a failing library: $(torchk fail)"; fails=1; }
run fail2 "${lib[@]}" VGPU_HOST_GPU_SETTLE2=1 VGPU_HOST_GPU_TORCHK=1 STUB_LIBS2_EXEC_FAIL=11 STUB_LIBS2_EXEC_FAIL_FROM=2 || { echo "FAIL: the run with a library that fails on its second call failed"; tail -5 "$work/fail2.err"; fails=1; }
grep -q '^settle out_plus_one=1 inplace_plus_one=0 in_same=1 bystander_same=1 ' "$work/fail2.out" || { echo "FAIL: a library that fails on its second call: $(cat "$work/fail2.out")"; fails=1; }
[[ "$(sed -n 's/.* inplace_sum=//p' "$work/fail2.out")" == "$(sed -n 's/.* inplace_sum=//p' "$work/off.out")" ]] \
  || { echo "FAIL: the in-place transform the host computed after the library failed is not the simulator's: $(cat "$work/fail2.out") (mode off: $(cat "$work/off.out"))"; fails=1; }
torchk fail2 | grep -q ' engaged=1 engaged_at=11 libs_stayed=1 ' || { echo "FAIL: a library that fails on its second call: $(torchk fail2)"; fails=1; }
# 8.
run exact VGPU_HOST_GPU=exact VGPU_HOST_GPU_LIBS2=1 VGPU_HOST_GPU_LIBS2_FORCE=1 VGPU_HOST_GPU_SETTLE2=1 VGPU_HOST_GPU_TORCHK=1 || { echo "FAIL: the exact-mode run failed"; fails=1; }
same off exact "exact mode with the switches set"
# 9.
run refused "${lib[@]}" VGPU_HOST_GPU_DEFAULTS=1 VGPU_HOST_GPU_ROUTE_DIR="$work/route" SETTLE_REFUSED=1 || { echo "FAIL: a refused kernel after the admission started: rc=$?"; tail -5 "$work/refused.err"; fails=1; }
same before refused "a refused kernel after the admission started changes the output"
torchk refused | grep -q ' engaged=1 ' || { echo "FAIL: a refused kernel after the admission started: the admission did not start, this step tests nothing: $(torchk refused)"; fails=1; }
grep -q '^host_gpu_refusals: refused_never=1 ' "$work/refused.err" || { echo "FAIL: a refused kernel after the admission started: $(grep -m1 '^host_gpu_refusals' "$work/refused.err")"; fails=1; }
(( fails == 0 )) && { echo "PASS: the program's launches follow its library calls to the stand-in card: $(torchk on | cut -d' ' -f2-)"; exit 0; }
exit 1
