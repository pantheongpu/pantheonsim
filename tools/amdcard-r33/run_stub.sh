#!/usr/bin/env bash
# Round 33 part G (docs/amddelta-r33.md): the AMD card path's delta copies and size gate on a stand-in card (stub_hip.cpp), no AMD card needed.
#   run_stub.sh <engine build dir> <engine source dir (resolved)> [delta_test binary]
# delta_test.gfx942 (checked in; delta_test.cpp built by amdclang++ --offload-arch=gfx942) runs under `vgpu run --gpu amd/mi300x`:
#   1. the simulator alone; 2. the card path as round 32 left it (write-through, AMD_DELTA=0); 2b. AMD=1 alone (round 34: DELTA is its default); 3. + DELTA; 4. + DELTA without the hash kernel; 5. + DELTA + GATE
#   (every launch small: the card never starts); 6. + DELTA + GATE with a static estimate that sends the big launches to the card; 7. VERIFY + DELTA.
# Round 34 part R (docs/amdroute-r34.md): AMD=1 alone now means DELTA + GATE + ROUTE (the gate's per-program record): `amddef` copies nothing (the
# card never starts), `nogate` (GATE=0) copies the delta row's bytes. Route rows (records in $w/rt, every other row VGPU_HOST_GPU_ROUTE_DIR=off):
# `rtrain` = gatebig writing a record; `rused` = AMD=1 alone reading it: the record sends the shapes the card took to the card (the plain gate keeps
# them); `rnoroute` = the same with ROUTE=0 (none); `rd0` = DEFAULTS=0 (write-through, as wtd0); `rtorn` = a record that does not parse (ignored).
# Round 36 part O (docs/amdwatch-r36.md), the time limit: `h_*` rows make the stand-in card hang (STUB_HIP_HANG, stub_hip.cpp) at the first launch, a later
# one, a copy in either direction, the page signatures or the start; each must end with the simulator's checksum, one message, expired=1, no call to the
# card afterwards and no wait for it at exit. `s_*`: a kernel that takes 1.5 s is waited for. `w_off`: WATCHDOG_S=0 copies what nogate does.
# hang_exit.cpp (built here against the HIP shim): exit handlers, buffered output and the exit status survive the end after a hang.
# Round 37 part V (docs/amdfeat-r37.md): `v_*` rows run resident_test.gfx942 (resident_test.cpp by hipcc --offload-arch=gfx942, stripped): a pseudo-random mix of
# card launches, simulator launches, copies, fills, frees and allocations, checked by the program against its own model, with AMD_RESIDENT, _QUEUE, _ADMIT.
# Every row must print PASS with the simulator's checksum; row 3 must copy fewer bytes both ways than row 2, row 5 none.
set -uo pipefail
B=${1:?build dir}; S=${2:?resolved engine source}; here=$(cd "$(dirname "$0")" && pwd); P=${3:-$here/delta_test.gfx942}
V=$B/vgpu; [[ -x $V ]] || V=$(find "$B" -maxdepth 2 -name vgpu -type f -perm -u+x | head -1)
w=$(mktemp -d); trap 'rm -rf "$w"' EXIT
mkdir -p "$w/rocm/lib"
${CXX:-c++} -std=c++20 -O2 -shared -fPIC -I"$S/include" -I"$S/amd/include" "$here/stub_hip.cpp" -o "$w/rocm/lib/libamdhip64.so.7" || { echo "FAIL: stub build"; exit 1; }
fail=0
row() {   # row <name> <env...>: runs the program, prints its line and the two summaries
  local name=$1; shift
  env VGPU_ENTERPRISE_MODE=turbo VGPU_HOST_GPU_AMD_ROCM="$w/rocm" VGPU_HOST_GPU_ROUTE_DIR=off "$@" timeout -s KILL 60 "$V" run --preload --gpu amd/mi300x "$P" >"$w/$name.out" 2>"$w/$name.err"
  local rc=$?
  out=$(tail -1 "$w/$name.out"); card=$(grep -h '^amdcard: card=' "$w/$name.err" | tail -1); stub=$(grep -h '^stub_hip:' "$w/$name.err" | tail -1)
  echo "$name rc=$rc | $out | $card | $stub"
  [[ $rc == 0 && $out == *PASS ]] || { echo "FAIL: $name"; tail -5 "$w/$name.err"; fail=1; }
  sum=$(sed -n 's/.*checksum=\([0-9a-f]*\).*/\1/p' <<<"$out"); eval "sum_$name=\$sum"
  h2d=$(sed -n 's/.*h2d=\([0-9]*\).*/\1/p' <<<"$stub"); d2h=$(sed -n 's/.*d2h=\([0-9]*\).*/\1/p' <<<"$stub")
  eval "h2d_$name=\${h2d:-0}; d2h_$name=\${d2h:-0}"
}
row sim
# (round 36 part K, docs/stubflake-r36.md) The gate weighs the simulator's MEASURED time against the card's start (0.25 s): on a starved host the small
# launches took long enough to send some. The rows that must never start the card get a start nothing measured repays; a record read by mistake still
# shows, since a record brings its own start time (route_plan).
never="VGPU_HOST_GPU_AMD_GATE_START_S=100000"
row wt VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_AMD_DELTA=0 VGPU_HOST_GPU_AMD_GATE=0
row amddef VGPU_HOST_GPU_AMD=1 $never
row wtd0 VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_DEFAULTS=0
row nogate VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_AMD_GATE=0
row delta VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_AMD_DELTA=1 VGPU_HOST_GPU_AMD_GATE=0
# (round 36 part T) the window in 2 MiB pieces: allocations span many, one is made after the first launch, and the bytes are the delta row's
row chunk VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_AMD_GATE=0 VGPU_HOST_GPU_AMD_CHUNK_MIB=2
row nohash VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_AMD_DELTA=1 VGPU_HOST_GPU_AMD_NOHASH=1 VGPU_HOST_GPU_AMD_GATE=0
row gate VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_AMD_DELTA=1 VGPU_HOST_GPU_AMD_GATE=1 $never
row gatebig VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_AMD_DELTA=1 VGPU_HOST_GPU_AMD_GATE=1 VGPU_HOST_GPU_AMD_GATE_NS=100000 VGPU_HOST_GPU_AMD_GATE_START_S=0
row verify VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_AMD_DELTA=1 VGPU_HOST_GPU_AMD_GATE=0 VGPU_HOST_GPU_AMD_VERIFY=1 VGPU_HOST_GPU_RTOL=0 VGPU_HOST_GPU_ATOL=0
# (round 37 part U, docs/amdverify-r37.md) a code object whose metadata names no target, as every one of hipBLASLt's: the ELF header says what it is for
sed 's/amdhsa\.target/amdhsa.tarnot/' "$P" > "$w/notarget.prog"; chmod +x "$w/notarget.prog"
cmp -s "$P" "$w/notarget.prog" && { echo "FAIL: no amdhsa.target in $P, the notarget row would test nothing"; fail=1; }
P0=$P; P="$w/notarget.prog"; row notarget VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_AMD_GATE=0; P=$P0
# (round 34 part R) the per-program record
rt="$w/rt"
row rtrain VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_AMD_GATE_NS=100000 VGPU_HOST_GPU_AMD_GATE_START_S=0 VGPU_HOST_GPU_ROUTE_DIR="$rt"
nrec=$(ls "$rt"/*.amd 2>/dev/null | wc -l)
[[ $nrec == 1 ]] || { echo "FAIL: rtrain wrote $nrec route records"; fail=1; }
cp "$rt"/*.amd "$w/record.keep" 2>/dev/null
row rused VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_ROUTE_DIR="$rt"
for f in "$rt"/*.amd; do cp "$w/record.keep" "$f"; done
row rnoroute VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_AMD_ROUTE=0 VGPU_HOST_GPU_ROUTE_DIR="$rt" $never
row rd0 VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_DEFAULTS=0 VGPU_HOST_GPU_ROUTE_DIR="$rt"
for f in "$rt"/*.amd; do head -c 30 "$w/record.keep" > "$f"; done   # (inside the "start <seconds>" line: at 40 a short number left whole lines, a valid record)
row rtorn VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_ROUTE_DIR="$rt" $never
for r in notarget wt amddef nogate wtd0 delta chunk nohash gate gatebig verify rtrain rused rnoroute rd0 rtorn; do
  eval "s=\$sum_$r"; [[ $s == "$sum_sim" ]] || { echo "FAIL: $r checksum $s != simulator's $sum_sim"; fail=1; }
done
grep -q 'launches_card=0 ' "$w/wt.err" && { echo "FAIL: write-through row sent nothing to the stand-in card"; fail=1; }
grep -q 'launches_card=0 ' "$w/delta.err" && { echo "FAIL: delta row sent nothing to the stand-in card"; fail=1; }
grep -q 'launches_card=0 ' "$w/gatebig.err" && { echo "FAIL: gatebig row sent nothing to the stand-in card"; fail=1; }
grep -q 'launches_card=0 ' "$w/rused.err" && { echo "FAIL: rused: the route record sent nothing to the stand-in card"; fail=1; }
grep -q 'route: record=1 .* start=1 ' "$w/rused.err" || { echo "FAIL: rused did not read the record or did not plan the start"; grep -h 'route' "$w/rused.err" | tail -3; fail=1; }
grep -q 'launches_card=0 ' "$w/rnoroute.err" || { echo "FAIL: rnoroute (ROUTE=0) sent launches to the card"; fail=1; }
grep -q 'launches_card=0 ' "$w/rtorn.err" || { echo "FAIL: rtorn: a record that does not parse sent launches to the card"; fail=1; }
grep -q 'route: record=0 ' "$w/rtorn.err" || { echo "FAIL: rtorn read a torn record"; fail=1; }
(( h2d_rd0 == h2d_wt && d2h_rd0 == d2h_wt )) || { echo "FAIL: DEFAULTS=0 with a record copied h2d=$h2d_rd0 d2h=$d2h_rd0, not write-through's"; fail=1; }
(( h2d_delta < h2d_wt && d2h_delta < d2h_wt )) || { echo "FAIL: delta copied h2d=$h2d_delta d2h=$d2h_delta, write-through h2d=$h2d_wt d2h=$d2h_wt"; fail=1; }
for r in wt delta chunk; do grep -q 'memory:' "$w/$r.err" && { echo "FAIL: $r: a launch was refused for memory"; fail=1; }; done
(( h2d_notarget == h2d_nogate && d2h_notarget == d2h_nogate )) && ! grep -q 'arch:' "$w/notarget.err" || { echo "FAIL: notarget: kernels without a target in their metadata were kept from the card"; fail=1; }
(( h2d_chunk == h2d_delta && d2h_chunk == d2h_delta )) || { echo "FAIL: chunk copied h2d=$h2d_chunk d2h=$d2h_chunk, not the delta row's"; fail=1; }
(( h2d_nogate == h2d_delta && d2h_nogate == d2h_delta )) || { echo "FAIL: AMD=1 GATE=0 copied h2d=$h2d_nogate d2h=$d2h_nogate, not the delta row's"; fail=1; }
(( h2d_amddef == 0 && d2h_amddef == 0 )) || { echo "FAIL: AMD=1 alone (gate on: every launch small) copied h2d=$h2d_amddef d2h=$d2h_amddef"; fail=1; }
(( h2d_wtd0 == h2d_wt && d2h_wtd0 == d2h_wt )) || { echo "FAIL: DEFAULTS=0 copied h2d=$h2d_wtd0 d2h=$d2h_wtd0, not write-through's"; fail=1; }
(( d2h_nohash <= d2h_wt && h2d_nohash < h2d_wt )) || { echo "FAIL: nohash copied h2d=$h2d_nohash d2h=$d2h_nohash"; fail=1; }
(( h2d_gate == 0 && d2h_gate == 0 )) || { echo "FAIL: gate row copied (h2d=$h2d_gate d2h=$d2h_gate): the card should not start"; fail=1; }
# ---- round 36 part O: the time limit
on="VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_AMD_GATE=0"
hrow() {   # hrow <name> <what the message names> <env...>
  local name=$1 what=$2 t0=$SECONDS; shift 2
  row "$name" $on VGPU_HOST_GPU_AMD_WATCHDOG_S=0.5 "$@"
  local s; eval "s=\$sum_$name"; [[ $s == "$sum_sim" ]] || { echo "FAIL: $name checksum $s != simulator's $sum_sim"; fail=1; }
  [[ $(grep -c "did not finish $what within" "$w/$name.err") == 1 && $(grep -c 'did not finish' "$w/$name.err") == 1 ]] || { echo "FAIL: $name: not one message naming $what"; fail=1; }
  grep -q 'watchdog: on=1 expired=1 ' "$w/$name.err" || { echo "FAIL: $name: the summary does not say expired=1"; fail=1; }
  grep -q 'AFTER HANG' "$w/$name.err" && { echo "FAIL: $name: the card's HIP was called after the hang"; fail=1; }
  (( SECONDS - t0 < 45 )) || { echo "FAIL: $name took $((SECONDS - t0)) s"; fail=1; }
}
hrow h_first "the kernel" STUB_HIP_HANG=launch:1
hrow h_mid "the kernel" STUB_HIP_HANG=launch:8
hrow h_h2d "a copy to the card" STUB_HIP_HANG=h2d:3
hrow h_d2h "a copy from the card" STUB_HIP_HANG=d2h:2
hrow h_hash "the page signatures" STUB_HIP_HANG=hash:9
hrow h_wt "the kernel" STUB_HIP_HANG=launch:4 VGPU_HOST_GPU_AMD_DELTA=0
hrow h_wtd2h "a copy from the card" STUB_HIP_HANG=d2h:5 VGPU_HOST_GPU_AMD_DELTA=0
hrow h_nohash "a copy from the card" STUB_HIP_HANG=d2h:5 VGPU_HOST_GPU_AMD_NOHASH=1
hrow h_verify "a copy from the card" STUB_HIP_HANG=d2h:5 VGPU_HOST_GPU_AMD_VERIFY=1
hrow h_start "its start" STUB_HIP_HANG=start   # (the start always has the 30 s floor)
# ... the hung call comes back while the program is still running (a late copy writes 0xAB over the buffer it was given)
for t in 0.54 0.56 0.6; do   # (40 ms and more past the limit: sooner, a busy machine may see the call end in time)
  hrow h_late "the kernel" STUB_HIP_HANG=launch:2 STUB_HIP_LATE_S=$t
  hrow h_latecopy "a copy from the card" STUB_HIP_HANG=d2h:2 STUB_HIP_LATE_S=$t
  hrow h_latewt "a copy from the card" STUB_HIP_HANG=d2h:5 STUB_HIP_LATE_S=$t VGPU_HOST_GPU_AMD_DELTA=0
  grep -h "LATE CALL ENDS" "$w/h_late.err" >> "$w/late.seen"; grep -h "LATE CALL ENDS" "$w/h_latecopy.err" "$w/h_latewt.err" | sed "s/CALL ENDS/COPY/" >> "$w/late.seen"
done
grep -q "LATE CALL ENDS" "$w/late.seen" || { echo "FAIL: no late kernel wait came back while its program ran: the late rows tested nothing"; fail=1; }
grep -q "LATE COPY" "$w/late.seen" || { echo "FAIL: no late copy came back while its program ran"; fail=1; }
card_n() { sed -n 's/.*launches_card=\([0-9]*\).*/\1/p' "$w/$1.err" | tail -1; }
row s_fixed $on STUB_HIP_SLOW=4:1.5 VGPU_HOST_GPU_AMD_WATCHDOG_S=5
row s_derived $on STUB_HIP_SLOW=4:1.5
row w_off $on VGPU_HOST_GPU_AMD_WATCHDOG_S=0
for r in s_fixed s_derived w_off; do
  eval "s=\$sum_$r h=\$h2d_$r d=\$d2h_$r"
  [[ $s == "$sum_sim" ]] || { echo "FAIL: $r checksum $s != simulator's $sum_sim"; fail=1; }
  grep -q 'watchdog: on=[01] expired=0' "$w/$r.err" && ! grep -q 'did not finish' "$w/$r.err" || { echo "FAIL: $r: a launch under the limit was abandoned"; fail=1; }
  [[ $(card_n $r) == $(card_n nogate) && $h == "$h2d_nogate" && $d == "$d2h_nogate" ]] || { echo "FAIL: $r: $(card_n $r) card launches h2d=$h d2h=$d, not nogate's"; fail=1; }
done
grep -q 'watchdog: on=0 ' "$w/w_off.err" || { echo "FAIL: w_off: the limit is on"; fail=1; }
grep -q 'watchdog: on=1 ' "$w/wtd0.err" || { echo "FAIL: wtd0: DEFAULTS=0 turned the limit off"; fail=1; }
[[ $(card_n h_first) == 0 && $(card_n h_mid) == 7 ]] || { echo "FAIL: card launches before the hang: h_first $(card_n h_first), h_mid $(card_n h_mid)"; fail=1; }
# ... the shape that hung is the simulator's in the program's next run
rm -rf "$w/rh"; big="VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_AMD_GATE_NS=100000 VGPU_HOST_GPU_AMD_GATE_START_S=0 VGPU_HOST_GPU_ROUTE_DIR=$w/rh VGPU_HOST_GPU_LOG=1"
row rh1 $big VGPU_HOST_GPU_AMD_WATCHDOG_S=0.5 STUB_HIP_HANG=launch:1
row rh2 $big
grep -q 'expired=1 ' "$w/rh1.err" || { echo "FAIL: rh1 did not expire"; fail=1; }
grep -q 'gate .*scale.* -> simulator (route record: the card was slower)' "$w/rh2.err" || { echo "FAIL: rh2 sent the shape that hung to the card again"; grep 'gate .*scale' "$w/rh2.err" | head -3; fail=1; }
# ... the end of the process: exit handlers, output still in buffers, the status
shim=$(find "$B" -name 'libamdhip64.so*' \( -type f -o -type l \) | head -1)
if ${CXX:-c++} -std=c++20 -O2 -I"$S/include" -I"$S/amd/include" -I"$S/amd/src" "$here/hang_exit.cpp" "$shim" -Wl,-rpath,"$(dirname "$shim")" -o "$w/hang_exit"; then
  for how in return exit thread; do
    env VGPU_GPU=amd/mi300x VGPU_ENTERPRISE_MODE=turbo VGPU_HOST_GPU_AMD_ROCM="$w/rocm" VGPU_HOST_GPU_ROUTE_DIR=off $on VGPU_HOST_GPU_AMD_WATCHDOG_S=0.5 STUB_HIP_HANG=hash:3 \
      timeout -s KILL 40 "$w/hang_exit" 5 $how >"$w/x.out" 2>"$w/x.err"; rc=$?
    got=$(tr '\n' ' ' <"$w/x.out"); echo "exit_$how rc=$rc | $got"
    [[ $rc == 7 && $got == "launches=5 wrong=0 atexit static " ]] || { echo "FAIL: exit_$how"; tail -5 "$w/x.err"; fail=1; }
    grep -q 'expired=1 ' "$w/x.err" && ! grep -q 'AFTER HANG' "$w/x.err" || { echo "FAIL: exit_$how: no expiry, or the card was called after it"; tail -5 "$w/x.err"; fail=1; }
  done
  # exit() while another thread's launch hangs, long before the limit: the shim gives that thread 5 s (stop_work_at_exit), and ROCm's teardown is not run
  t0=$SECONDS
  env VGPU_GPU=amd/mi300x VGPU_ENTERPRISE_MODE=turbo VGPU_HOST_GPU_AMD_ROCM="$w/rocm" VGPU_HOST_GPU_ROUTE_DIR=off $on STUB_HIP_HANG=hash:3 \
    timeout -s KILL 40 "$w/hang_exit" 5 inflight >"$w/x.out" 2>"$w/x.err"; rc=$?
  got=$(tr '\n' ' ' <"$w/x.out"); echo "exit_inflight rc=$rc $((SECONDS - t0)) s | $got"
  [[ $rc == 7 && $got == "atexit static " ]] && (( SECONDS - t0 < 20 )) && ! grep -q 'AFTER HANG' "$w/x.err" || { echo "FAIL: exit_inflight"; tail -5 "$w/x.err"; fail=1; }
  # (round 39 part m, docs/amdcard2-r39.md) return from main while another thread launches, nothing hung: ROCm's teardown must not run, or the next launch crashes in it
  bad=0
  for i in 1 2 3 4 5 6 7 8 9 10; do
    env VGPU_GPU=amd/mi300x VGPU_ENTERPRISE_MODE=turbo VGPU_HOST_GPU_AMD_ROCM="$w/rocm" VGPU_HOST_GPU_ROUTE_DIR=off $on timeout -s KILL 40 "$w/hang_exit" 2000000 inflight >"$w/x.out" 2>"$w/x.err"; rc=$?
    [[ $rc == 7 && $(tr '\n' ' ' <"$w/x.out") == "atexit static " ]] && ! grep -q 'AFTER TEARDOWN\|^stub_hip: h2d=' "$w/x.err" && grep -q 'launches_card=[1-9]' "$w/x.err" || { bad=$((bad + 1)); [[ $bad == 1 ]] && tail -3 "$w/x.err"; }
  done
  echo "exit_launching: $bad of 10 runs ended wrongly"; [[ $bad == 0 ]] || { echo "FAIL: exit_launching"; fail=1; }
  # ... and with launches from the exiting thread alone it runs as before (round 39 part a: the launches are made by the stream's thread, which is not a second thread of the program)
  env VGPU_GPU=amd/mi300x VGPU_ENTERPRISE_MODE=turbo VGPU_HOST_GPU_AMD_ROCM="$w/rocm" VGPU_HOST_GPU_ROUTE_DIR=off $on timeout -s KILL 40 "$w/hang_exit" 5 return >"$w/x.out" 2>"$w/x.err"; rc=$?
  got=$(tr '\n' ' ' <"$w/x.out"); echo "exit_plain rc=$rc | $got | $(grep -h '^stub_hip: h2d=' "$w/x.err")"
  [[ $rc == 7 && $got == "launches=5 wrong=0 atexit static " ]] && grep -q '^stub_hip: h2d=' "$w/x.err" && ! grep -q 'AFTER TEARDOWN' "$w/x.err" || { echo "FAIL: exit_plain"; tail -5 "$w/x.err"; fail=1; }
  # a program stopped for longer than the limit (a debugger, Ctrl-Z) with 0.3 s launches on the card is not taken for a hang
  env VGPU_GPU=amd/mi300x VGPU_ENTERPRISE_MODE=turbo VGPU_HOST_GPU_AMD_ROCM="$w/rocm" VGPU_HOST_GPU_ROUTE_DIR=off $on VGPU_HOST_GPU_AMD_WATCHDOG_S=3 \
    STUB_HIP_LAUNCH_US=300000 "$w/hang_exit" 4 return >"$w/x.out" 2>"$w/x.err" & p=$!
  sleep 1.5; kill -STOP $p; sleep 5; kill -CONT $p; wait $p; rc=$?
  got=$(tr '\n' ' ' <"$w/x.out"); echo "exit_stopped rc=$rc | $got"
  [[ $rc == 7 && $got == "launches=4 wrong=0 atexit static " ]] && grep -q 'expired=0' "$w/x.err" || { echo "FAIL: exit_stopped"; tail -5 "$w/x.err"; fail=1; }
else echo "FAIL: hang_exit build"; fail=1; fi
# ---- round 37 part V: results kept on the card, queued launches, pinned memory and printing kernels
RT=$here/resident_test.gfx942
vrow() {   # vrow <name> <expected status> <seed> <operations> <flags> <env...>
  local name=$1 want=$2 seed=$3 ops=$4 fl=$5 rc; shift 5
  env VGPU_ENTERPRISE_MODE=turbo VGPU_HOST_GPU_AMD_ROCM="$w/rocm" VGPU_HOST_GPU_ROUTE_DIR=off "$@" timeout -s KILL 90 "$V" run --preload --gpu amd/mi300x "$RT" "$seed" "$ops" $fl >"$w/$name.out" 2>"$w/$name.err"; rc=$?
  out=$(tail -1 "$w/$name.out"); echo "$name rc=$rc | $out | $(grep -ho 'launches_card=.*kept={[^}]*}' "$w/$name.err" | tail -1) $(grep -ho ' admit:.*' "$w/$name.err" | sed 's/ watchdog.*//' | tail -1)"
  [[ $rc == "$want" ]] && { [[ $want != 0 ]] || [[ $out == *PASS ]]; } || { echo "FAIL: $name (status $rc, want $want)"; tail -5 "$w/$name.err"; fail=1; }
  grep -h 'stub_hip: BAD' "$w/$name.err" && { echo "FAIL: $name: a wrong call to the card's HIP"; fail=1; }
  eval "vsum_$name=\$(sed -n 's/.*checksum=\([0-9a-f]*\).*/\1/p' <<<"\$out")"
}
has() { grep -q -- "$2" "$w/$1.err" || { echo "FAIL: $1: no '$2'"; grep -h '^amdcard' "$w/$1.err" | tail -2; fail=1; }; }
hasnt() { grep -q -- "$2" "$w/$1.err" && { echo "FAIL: $1: '$2'"; fail=1; }; }
res="$on VGPU_HOST_GPU_AMD_RESIDENT=1"; que="$res VGPU_HOST_GPU_AMD_QUEUE=1 STUB_HIP_DEFER=1"; adm="VGPU_HOST_GPU_AMD_ADMIT=1"
for seed in 11 12 13; do
  vrow v_sim 0 $seed 300 v
  vrow v_res 0 $seed 300 v $res;  has v_res 'resident: on=1 launches=[1-9]'; has v_res ' settles=[1-9]'; has v_res 'copies_in=[1-9]'; has v_res 'copies_dd=[1-9]'; has v_res ' fills=[1-9]'; has v_res 'var_pulls=[1-9]'
  vrow v_que 0 $seed 300 v $que;  has v_que 'queue=1 waits=[1-9]'
  vrow v_chunk 0 $seed 300 v $que VGPU_HOST_GPU_AMD_CHUNK_MIB=2
  vrow v_nowd 0 $seed 300 v $res VGPU_HOST_GPU_AMD_WATCHDOG_S=0
  for r in v_res v_que v_chunk v_nowd; do eval "s=\$vsum_$r"; [[ $s == "$vsum_v_sim" ]] || { echo "FAIL: $r checksum $s, simulator $vsum_v_sim"; fail=1; }; done
  vrow v_psim 0 $seed 300 vps
  vrow v_adm 0 $seed 300 vps $on $adm;  has v_adm 'same_address=1 span_launches=[1-9][0-9]* print_launches=[1-9]'; hasnt v_adm 'host_memory:'; hasnt v_adm 'hostcall:'
  vrow v_all 0 $seed 300 vps $que $adm; has v_all 'resident: on=1 launches=[1-9]'
  for r in v_adm v_all; do   # (what the kernels print comes between the program's own lines around the launch)
    cmp -s "$w/v_psim.out" "$w/$r.out" || { echo "FAIL: $r: its output is not the simulator's"; diff "$w/v_psim.out" "$w/$r.out" | head -5; fail=1; }
  done
  vrow v_thr 0 $seed 300 vpst $que $adm
  # (round 38 part I, docs/amdcard-r38.md) two threads without RESIDENT, one's launch in the simulator while the other's is on the card: bytes were lost
  vrow v_tsim 0 $seed 300 vt
  vrow v_two 0 $seed 300 vt $on $adm; vrow v_twowt 0 $seed 300 vt $on $adm VGPU_HOST_GPU_AMD_DELTA=0
  for r in v_two v_twowt; do has $r 'launches_card=[1-9]'; eval "s=\$vsum_$r"; [[ $s == "$vsum_v_tsim" ]] || { echo "FAIL: $r checksum $s, simulator $vsum_v_tsim"; fail=1; }; done
  vrow v_alloc 0 $seed 300 vl $on $adm; has v_alloc 'launches_card=[1-9]'   # (page deltas: memory allocated while a launch is prepared; a deadlock before)
done
# (the gate on: every launch is too small for the card by itself; the program's total repays a short start, and never one of 100000 s)
vrow v_pays 0 11 300 v VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_AMD_RESIDENT=1 VGPU_HOST_GPU_AMD_GATE_START_S=0.002; has v_pays 'resident: on=1 launches=[1-9]'
vrow v_paysnot 0 11 300 v VGPU_HOST_GPU_AMD=1 VGPU_HOST_GPU_AMD_RESIDENT=1 $never; has v_paysnot 'launches_card=0 '
vrow v_off 0 11 300 vps $on; has v_off 'host_memory:[1-9]'; hasnt v_off ' admit: '; hasnt v_off ' resident: '; has v_off 'card_load:[1-9]'   # (the switches unset: such launches stay in the simulator)
vrow v_other 0 11 300 vps $on $adm STUB_HIP_HOSTPTR=other; has v_other 'host_memory:[1-9]'; has v_other 'same_address=0 span_launches=[1-9]'
vrow v_verify 0 11 100 vps $on $adm VGPU_HOST_GPU_AMD_RESIDENT=1 VGPU_HOST_GPU_AMD_VERIFY=1; has v_verify 'host_memory:[1-9]'; hasnt v_verify ' resident: '
row v_delta $res VGPU_HOST_GPU_AMD_QUEUE=1 STUB_HIP_DEFER=1; [[ $sum_v_delta == "$sum_sim" ]] || { echo "FAIL: v_delta checksum"; fail=1; }
(( h2d_v_delta < h2d_wt && d2h_v_delta < d2h_wt )) || { echo "FAIL: v_delta copied h2d=$h2d_v_delta d2h=$d2h_v_delta"; fail=1; }
# ... a card that hangs or fails. While the simulator has every byte the launch is recovered there; once the card holds bytes of its own, or the program's own
# memory may be half written, the program ends: status 124, one message, no more calls to the card, no PASS.
lost() {   # lost <name> <what the message says>
  [[ $(grep -c 'the program ends here (status 124)' "$w/$1.err") == 1 ]] && grep -q -- "$2" "$w/$1.err" || { echo "FAIL: $1: not one message saying '$2'"; tail -3 "$w/$1.err"; fail=1; }
  hasnt "$1" 'AFTER HANG'; grep -q PASS "$w/$1.out" && { echo "FAIL: $1 printed PASS"; fail=1; }
}
h="VGPU_HOST_GPU_AMD_WATCHDOG_S=0.5"
vrow v_h1 0 11 60 v $res $h STUB_HIP_HANG=launch:1; has v_h1 'expired=1'; has v_h1 'hung:[1-9]'
vrow v_h9 124 11 300 v $res $h STUB_HIP_HANG=launch:9; lost v_h9 'did not finish the kernel in time'
vrow v_hq 124 11 300 v $que $h STUB_HIP_HANG=launch:9; lost v_hq 'did not finish the kernel in time'   # (round 39 part m: the kernel itself, not a later copy after the limits of everything queued)
vrow v_hd2h 124 11 300 v $res $h STUB_HIP_HANG=d2h:3; lost v_hd2h 'did not finish a copy from the card in time'
vrow v_f9 124 11 300 v $res STUB_HIP_FAIL=launch:9; lost v_f9 'the kernel failed on the card'
vrow v_fd2h 124 11 300 v $res STUB_HIP_FAIL=d2h:3; lost v_fd2h 'a copy'
vrow v_fh2d 0 11 300 v $res STUB_HIP_FAIL=h2d:1
vrow v_hpin 124 12 300 p $on $adm $h STUB_HIP_HANG=launch:60; lost v_hpin 'has pinned, registered or managed memory'
vrow v_fpin 124 12 300 p $on $adm STUB_HIP_FAIL=launch:60; lost v_fpin 'has pinned, registered or managed memory'
echo "bytes: write-through h2d=$h2d_wt d2h=$d2h_wt; delta h2d=$h2d_delta d2h=$d2h_delta; nohash h2d=$h2d_nohash d2h=$d2h_nohash; gatebig h2d=$h2d_gatebig d2h=$d2h_gatebig; rused h2d=$h2d_rused d2h=$d2h_rused"
[[ $fail == 0 ]] && echo "run_stub: PASS" || echo "run_stub: FAIL"
exit $fail
