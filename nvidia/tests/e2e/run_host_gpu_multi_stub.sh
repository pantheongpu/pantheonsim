#!/usr/bin/env bash
# Turbo mode on a machine with several cards (docs/perf-design/12-host-gpu-turbo.md section 17; include/vgpu/host_gpu_cards.hpp, src/runtime/host_gpu.cpp), tested with the
# stand-in driver (host_gpu_stub_driver.c, told to show several cards) so that it runs on every machine, card or not. The stand-in card keeps the memory it is
# sent and "computes" host_gpu_multi.cu's `bump` (STUB_CARD_BUMP=1), so the program prints the same lines whether a launch ran on a card or in the simulator, and
# any memory mixed up between devices, cards or the simulator changes them. What it pins (every output equals the mode-off output of the same program):
#   1. four simulated devices on four cards: each device's launches run on its own card (the stand-in's context of that card), in its own window
#      (cuMemAddressReserve at kDeviceVaBase + slot * 1 TiB on the card of that slot), and each card gets its device's memory;
#   2. four devices on two cards: devices 2 and 3 stay in the simulator, said once each, and nothing reaches a card for them;
#   3. one card: only device 0 uses it, as before multi-card;
#   4. CUDA_VISIBLE_DEVICES=2,3: the program sees two devices, which are the machine's cards 2 and 3 on the real driver's devices 0 and 1;
#   5. VGPU_HOST_GPU_DEVICES=3,1 picks the real devices; a list that repeats a card turns the mode off with a message and nothing reaches the driver;
#   6. cudaMemcpyPeer between devices on two cards: card 0's result reaches the copy (the simulator pulls it first), and card 1 is sent the copy;
#   7. a launch that passes another device's pointer (no peer access) never reaches a card;
#   8. peer access between devices 0 and 1 keeps their launches in the simulator (devices 2 and 3 still use their cards);
#   9. a copy from a device with no card to one with a card (4 devices, 3 cards);
#  10. exact mode serves device 0 only, on the driver's device 0, whatever the machine holds;
#  11. the summary: one host_gpu_card line for each device that used a card;
#  12. launches on the cards of several devices are queued, not waited for (so the cards run at the same time); a single device's launches are
#      queued too since round 26 (patch 0062), and each waited for with VGPU_HOST_GPU_BATCH=0.
#  13. patch 0064: a single device's queued launches, the host's reads and its own write between them (the "home" program): same output as the mode off,
#      one wait per read-back, made by the program's cudaDeviceSynchronize before it; the kernel's card function looked up once.
#  14. patch 0071 (VGPU_HOST_GPU_LAUNCHQ=1): the marks after a launch made on the allocations that changed since the last one (the "many" program: eight
#      allocations, reads, writes, a free and a new allocation between the launches): the mode-off output, marks made from the list, and no miscount; the
#      "home" program keeps step 13's launches and waits.
#  15. a queued launch that fails (the stand-in fails the wait after it, STUB_SYNC_FAIL=719): the program's cudaDeviceSynchronize returns the error the
#      simulator gives when the kernel traps there, and it is sticky (patch 0064's path, with and without VGPU_HOST_GPU_LAUNCHQ).
#  16. patch 0082 (VGPU_HOST_GPU_MULTI2=1, docs/multi2-r28.md): a copy between two devices' cards is made card to card (cuMemcpyPeer on the stand-in, with
#      each address in its own card's window) when the source is on its card; a destination chunk the copy covers in part is pushed first; a source only
#      the host wrote is the simulator's copy; a refused card copy falls back to the simulator's; nothing changes with the switch off. With peer access
#      enabled the launches stay in the simulator unless VGPU_HOST_GPU_MULTI2_PEER=trust, which lets them go to the cards (not one whose argument is the
#      peer's pointer) and the copies between them go card to card. Every output equals the mode-off output.
set -uo pipefail
export VGPU_HOST_GPU_DEFAULTS="${VGPU_HOST_GPU_DEFAULTS:-0}"   # (round 28 fold, patch 0090: each step pins its switches against the old defaults; step 90 of run_host_gpu_stub.sh runs the new ones)
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/a100}"
yaml="$root/nvidia/profiles/${profile#nvidia/}.yaml"
[[ -f "$yaml" ]] || { echo "SKIP: no profile $profile"; exit 0; }
cc="$(sed -n 's/^compute_capability: "\([0-9]*\)\.\([0-9]*\)".*/\1\2/p' "$yaml" | head -1)"
mp="$(sed -n 's/^  multiprocessors: \([0-9]*\).*/\1/p' "$yaml" | head -1)"
[[ -n "$cc" && -n "$mp" ]] || { echo "FAIL: cannot read the compute capability and SM count of $yaml"; exit 1; }
shopt -s nullglob
carts=("$shim"/libcudart.so.[0-9]*)
shopt -u nullglob
(( ${#carts[@]} )) || { echo "SKIP: libvgpucudart not built"; exit 0; }
nvcc_bin="$(pick_nvcc_for_shim "$shim")"
[[ -n "$nvcc_bin" ]] || { echo "SKIP: no nvcc matching this shim's toolkit"; exit 0; }
cc_bin="$(command -v cc || command -v gcc)"
[[ -n "$cc_bin" ]] || { echo "SKIP: no C compiler"; exit 0; }
[[ -z "$(shim_sanitizer "$shim")" ]] || { echo "SKIP: the sanitizer runtimes refuse a RTLD_DEEPBIND dlopen"; exit 0; }
nvcc_host_compiler_fix
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-multi.XXXXXX")"
trap 'rm -rf "$work"' EXIT
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$root/nvidia/tests/e2e/host_gpu_multi.cu" -o "$work/prog" || { echo "FAIL: host_gpu_multi.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -o "$work/libstubcuda.so" "$root/nvidia/tests/e2e/host_gpu_stub_driver.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
# The simulated machine: $1 devices. The program's own CUDA_VISIBLE_DEVICES, when a step sets one, is passed to the mode-off run and the mode-on run alike.
off() {   # <tag> <program argument> <devices> [env...]
  local tag=$1 arg=$2 devs=$3
  shift 3
  env VGPU_GPU="$profile" VGPU_DEVICE_COUNT="$devs" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" "$@" "$work/prog" "$arg" > "$work/off_$tag.out" 2> "$work/off_$tag.err" || { echo "FAIL: the $tag run with the mode off failed"; tail -5 "$work/off_$tag.err"; exit 1; }
}
run() {   # <tag> <program argument> <devices> <stand-in cards> [env...]: the turbo run; stdout $work/<tag>.out, stderr .err, driver calls .log
  local tag=$1 arg=$2 devs=$3 cards=$4
  shift 4
  : > "$work/$tag.log"
  env VGPU_GPU="$profile" VGPU_DEVICE_COUNT="$devs" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_SM="$cc" STUB_MP="$mp" STUB_DEVICES="$cards" \
      STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 STUB_CARD_BUMP=1 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU=turbo "$@" "$work/prog" "$arg" > "$work/$tag.out" 2> "$work/$tag.err" || { echo "FAIL: the $tag run failed"; tail -5 "$work/$tag.err"; fails=1; }
}
same() { diff -q "$work/off_$2.out" "$work/$1.out" > /dev/null || { echo "FAIL: $1: the output is not the mode-off output:"; diff "$work/off_$2.out" "$work/$1.out" | head -6; fails=1; }; }
has() { grep -qx -- "$2" "$work/$1.log" || { echo "FAIL: $1: the driver was never told '$2': $(sort "$work/$1.log" | uniq -c | tr -s ' ' | tr '\n' ';')"; fails=1; }; }
lacks() { ! grep -q -- "$2" "$work/$1.log" || { echo "FAIL: $1: the driver was told '$2' ($3)"; fails=1; }; }
base=0x200000000000
win() { printf '0x%x' $(( base + $1 * 0x10000000000 )); }   # slot N's window
off dp dp 4
off copy copy 4
off peerptr peerptr 4
off peeron peeron 4
off mixed mixed 4
# 1. four devices, four cards.
run dp4 dp 4 4
same dp4 dp
for d in 0 1 2 3; do
  has dp4 "ctx_retain $d"; has dp4 "launch on $d"; has dp4 "reserve $(win $d) on $d"; has dp4 "mem_create on $d for $d"; has dp4 "module_load on $d"
done
lacks dp4 "reserve $(win 1) on 0" "device 1's window was reserved on card 0"
# 11. the summary (the first device's lines are the ones scripts read; with several devices each one that started a card adds a host_gpu_card line).
n="$(grep -c '^host_gpu_card: ' "$work/dp4.err")"
(( n == 4 )) || { echo "FAIL: expected 4 host_gpu_card lines (one per device), got $n: $(grep -m4 '^host_gpu' "$work/dp4.err")"; fails=1; }
grep -q '^host_gpu_card: device_slot=0 card=0 launches_card=3 ' "$work/dp4.err" || { echo "FAIL: device 0's summary line is wrong: $(grep '^host_gpu_card: device_slot=0' "$work/dp4.err")"; fails=1; }
grep -q '^host_gpu_card: device_slot=2 card=2 launches_card=3 ' "$work/dp4.err" || { echo "FAIL: device 2's summary line is wrong: $(grep '^host_gpu_card: device_slot=2' "$work/dp4.err")"; fails=1; }
# 2. four devices, two cards.
run dp2 dp 4 2
same dp2 dp
has dp2 "launch on 0"; has dp2 "launch on 1"
lacks dp2 "launch on 2" "a device with no card"; lacks dp2 "ctx_retain 2" "a device with no card"; lacks dp2 "ctx_retain 3" "a device with no card"
for d in 2 3; do grep -q "simulated device $d has no host card" "$work/dp2.err" || { echo "FAIL: dp2: no message for device $d, which has no card: $(grep host_gpu "$work/dp2.err" | head -3)"; fails=1; }; done
[[ "$(grep -c 'has no host card' "$work/dp2.err")" == 2 ]] || { echo "FAIL: dp2: the no-card message is not said once per device"; fails=1; }
# 3. one card.
run dp1 dp 4 1
same dp1 dp
has dp1 "launch on 0"; lacks dp1 "launch on 1" "one card serves device 0 only"; lacks dp1 "ctx_retain 1" "one card serves device 0 only"
# 4. CUDA_VISIBLE_DEVICES=2,3 on a machine of four cards (the simulated machine too has four, the program sees two).
off cvd dp 4 CUDA_VISIBLE_DEVICES=2,3
run cvd dp 4 4 CUDA_VISIBLE_DEVICES=2,3
same cvd cvd
grep -qx 'devices 2' "$work/cvd.out" || { echo "FAIL: CUDA_VISIBLE_DEVICES=2,3 did not show two devices"; fails=1; }
has cvd "ctx_retain 2"; has cvd "ctx_retain 3"; lacks cvd "ctx_retain 0" "a card CUDA_VISIBLE_DEVICES hides"; lacks cvd "ctx_retain 1" "a card CUDA_VISIBLE_DEVICES hides"
has cvd "reserve $(win 2) on 2"; has cvd "reserve $(win 3) on 3"; has cvd "launch on 2"; has cvd "launch on 3"
# 5. VGPU_HOST_GPU_DEVICES.
run list dp 4 4 VGPU_HOST_GPU_DEVICES=3,1
same list dp
has list "reserve $(win 0) on 3"; has list "reserve $(win 1) on 1"; has list "launch on 3"; has list "launch on 1"; lacks list "launch on 0" "a card the list does not name"; lacks list "ctx_retain 2" "a card the list does not name"
run listbad dp 4 4 VGPU_HOST_GPU_DEVICES=1,1
same listbad dp
grep -q 'VGPU_HOST_GPU_DEVICES=1,1 is not a list of different device numbers' "$work/listbad.err" || { echo "FAIL: a repeated card in VGPU_HOST_GPU_DEVICES was not refused"; fails=1; }
[[ ! -s "$work/listbad.log" ]] || { echo "FAIL: a refused VGPU_HOST_GPU_DEVICES reached the driver"; fails=1; }
# 6. cudaMemcpyPeer between devices on two cards.
run copy copy 4 2
same copy copy
has copy "launch on 0"; has copy "launch on 1"
# 7. a peer pointer without peer access.
run peerptr peerptr 4 4
same peerptr peerptr
lacks peerptr "launch on" "a launch whose argument is another device's pointer"
# 8. peer access between devices 0 and 1.
run peeron peeron 4 4
same peeron peeron
lacks peeron "launch on 0" "device 0 has a peer link"; lacks peeron "launch on 1" "device 1 has a peer link"; has peeron "launch on 2"; has peeron "launch on 3"
# 9. a copy from the device with no card (device 3 of 4 with three cards) to device 0.
run mixed mixed 4 3
same mixed mixed
has mixed "launch on 0"; has mixed "launch on 2"; lacks mixed "launch on 3" "a device with no card"
# 10. exact mode.
run ex dp 4 4 VGPU_HOST_GPU=exact VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0
same ex dp
lacks ex "ctx_retain 1" "exact mode serves device 0 only"; lacks ex "launch on 1" "exact mode serves device 0 only"; lacks ex "reserve $(win 1)" "exact mode serves device 0 only"
# 12. several devices queue their launches on the cards and do not wait (the cards run at the same time); one device waits for each launch, as before. The stand-in logs
# every cuCtxSynchronize: with four devices none comes before the last launch (the read-backs, at the end, are where the queue is waited for), with one device each launch is
# followed by its own.
first_sync="$(grep -n '^sync on' "$work/dp4.log" | head -1 | cut -d: -f1)"
last_launch="$(grep -n '^launch on' "$work/dp4.log" | tail -1 | cut -d: -f1)"
[[ -n "$first_sync$last_launch" && "${first_sync:-0}" -gt "${last_launch:-0}" ]] || { echo "FAIL: dp4: a launch was waited for although four devices queue theirs (first sync at line ${first_sync:-none}, last launch at line ${last_launch:-none})"; fails=1; }
off solo solo 1
run solo solo 1 1 VGPU_HOST_GPU_BATCH=0
same solo solo
seq="$(grep -E '^(launch|sync) on' "$work/solo.log" | tr '\n' ',')"
[[ "$seq" == "launch on 0,sync on 0,launch on 0,sync on 0,launch on 0,sync on 0," ]] || { echo "FAIL: VGPU_HOST_GPU_BATCH=0: a single device's launches were not each waited for: $seq"; fails=1; }
# (round 26, patch 0062: one device queues its launches too, by default; the read at the end waits for them)
run solo_q solo 1 1
same solo_q solo
seq="$(grep -E '^(launch|sync) on' "$work/solo_q.log" | tr '\n' ',')"
[[ "$seq" == "launch on 0,launch on 0,launch on 0,sync on 0," ]] || { echo "FAIL: a single device's launches were not queued (round 26): $seq"; fails=1; }
off home home 1
run home home 1 1
same home home
grep -qx 'home dev 0: 102 202 302 402' "$work/home.out" || { echo "FAIL: home: the host's write did not reach the card's launches: $(tr '\n' ';' < "$work/home.out")"; fails=1; }
seq="$(grep -E '^(launch|sync) on' "$work/home.log" | tr '\n' ',')"
[[ "$seq" == "launch on 0,launch on 0,launch on 0,sync on 0,launch on 0,launch on 0,sync on 0," ]] || { echo "FAIL: home: the queue was not waited for once per read-back: $seq"; fails=1; }
grep -Eq '^host_gpu_home: fast=1 .* program_settles=2 fn_hits=[1-9][0-9]* ' "$work/home.err" || { echo "FAIL: home: the program's synchronize did not wait for the queue, or every launch looked its card function up again: $(grep '^host_gpu_home' "$work/home.err")"; fails=1; }
# 14. patch 0071: the marks on the changed allocations.
off many many 1
run many many 1 1
same many many
run many_q many 1 1 VGPU_HOST_GPU_LAUNCHQ=1
same many_q many
grep -Eq '^host_gpu_launchq: on=1 .* listed_marks=[1-9][0-9]* full_marks=[1-9][0-9]* miscounts=0 ' "$work/many_q.err" || { echo "FAIL: many: VGPU_HOST_GPU_LAUNCHQ=1 made no marks from the list, or the list missed a change: $(grep '^host_gpu_launchq' "$work/many_q.err")"; fails=1; }
grep -Eq '^host_gpu_launchq: on=0 .* listed_marks=0 ' "$work/many.err" || { echo "FAIL: many: marks were made from the list with the switch off: $(grep '^host_gpu_launchq' "$work/many.err")"; fails=1; }
[[ "$(grep -c '^launch on' "$work/many.log")" == "$(grep -c '^launch on' "$work/many_q.log")" && "$(grep -c '^launch on' "$work/many_q.log")" -ge 40 ]] || { echo "FAIL: many: the launches on the card differ with VGPU_HOST_GPU_LAUNCHQ=1: $(grep -c '^launch on' "$work/many.log") against $(grep -c '^launch on' "$work/many_q.log")"; fails=1; }
run many_qa many 1 1 VGPU_HOST_GPU_LAUNCHQ=1 VGPU_HOST_GPU_ALL=1
same many_qa many
grep -Eq '^host_gpu_launchq: on=1 .* listed_marks=[1-9][0-9]* .* miscounts=0 ' "$work/many_qa.err" || { echo "FAIL: many with VGPU_HOST_GPU_ALL=1: $(grep '^host_gpu_launchq' "$work/many_qa.err")"; fails=1; }
run home_q home 1 1 VGPU_HOST_GPU_LAUNCHQ=1
same home_q home
seq="$(grep -E '^(launch|sync) on' "$work/home_q.log" | tr '\n' ',')"
[[ "$seq" == "launch on 0,launch on 0,launch on 0,sync on 0,launch on 0,launch on 0,sync on 0," ]] || { echo "FAIL: home with VGPU_HOST_GPU_LAUNCHQ=1: $seq"; fails=1; }
# 15. a queued launch that fails on the card.
off qfire qfire 1
grep -q 'queued failure: sync=cudaErrorLaunchFailure ' "$work/off_qfire.out" || { echo "FAIL: qfire: the simulator's own trap was not reported at the synchronize: $(cat "$work/off_qfire.out")"; fails=1; }
for v in "" VGPU_HOST_GPU_LAUNCHQ=1; do
  t=qfail${v:+_q}
  : > "$work/$t.log"
  env VGPU_GPU="$profile" VGPU_DEVICE_COUNT=1 VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$t.log" STUB_SM="$cc" STUB_MP="$mp" STUB_DEVICES=1 STUB_CARD_OK=1 \
      STUB_KEEP_MEMORY=1 STUB_CARD_BUMP=1 STUB_SYNC_FAIL=719 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU=turbo $v "$work/prog" qfail > "$work/$t.out" 2> "$work/$t.err"
  diff -q <(grep '^queued failure' "$work/off_qfire.out") <(grep '^queued failure' "$work/$t.out") > /dev/null || { echo "FAIL: $t: a queued launch's failure on the card is not the error the program sees from the simulator: $(grep '^queued failure' "$work/off_qfire.out") against $(grep '^queued failure' "$work/$t.out"; tail -3 "$work/$t.err")"; fails=1; }
  seq="$(grep -E '^(launch|sync) on' "$work/$t.log" | tr '\n' ',')"
  [[ "$seq" == "launch on 0,launch on 0,sync on 0,"* ]] || { echo "FAIL: $t: the two launches were not queued and then waited for by the program's synchronize: $seq"; fails=1; }
  grep -q 'a kernel queued on the card trapped' "$work/$t.err" || { echo "FAIL: $t: the mode did not say that a queued kernel trapped: $(tail -3 "$work/$t.err")"; fails=1; }
done
# 16. patch 0082: copies between two devices' cards, and peer links.
m2line() { grep '^host_gpu_multi2: ' "$work/$1.err"; }
m2has() { m2line "$1" | grep -Eq -- "$2" || { echo "FAIL: $1: the host_gpu_multi2 line does not match '$2': $(m2line "$1")"; fails=1; }; }
off copy2 copy2 2
run copy2 copy2 2 2 VGPU_HOST_GPU_MULTI2=1
same copy2 copy2
has copy2 "launch on 0"; has copy2 "launch on 1"; has copy2 "peer copy 0 to 1 16"; has copy2 "peer copy 1 to 0 16"
lacks copy2 "peer copy wrong card" "a card copy was issued with another card's context"; lacks copy2 "peer copy unbacked" "a card copy reached memory the card does not back"
[[ "$(grep -c '^peer copy [0-9]' "$work/copy2.log")" == 2 ]] || { echo "FAIL: copy2: expected 2 card copies (the host-only source is the simulator's): $(grep '^peer copy' "$work/copy2.log" | tr '\n' ';')"; fails=1; }
m2has copy2 ' asked=3 card=2 card_mib=[0-9.]+ edge_pushes=1 '
m2has copy2 ' why_src_host=1( |$)'
run copy2_off copy2 2 2
same copy2_off copy2
lacks copy2_off "peer copy" "VGPU_HOST_GPU_MULTI2 is off"
[[ -z "$(m2line copy2_off)" ]] || { echo "FAIL: copy2_off: a host_gpu_multi2 line with the switch off"; fails=1; }
run copy2_fail copy2 2 2 VGPU_HOST_GPU_MULTI2=1 STUB_PEER_FAIL=999
same copy2_fail copy2
m2has copy2_fail ' card=0 .* why_failed=2( |$)'
off p2p p2p 2
run p2p p2p 2 2 VGPU_HOST_GPU_MULTI2=1
same p2p p2p
lacks p2p "launch on" "peer access keeps the launches in the simulator without VGPU_HOST_GPU_MULTI2_PEER=trust"; lacks p2p "peer copy" "nothing is on a card"
run p2p_t p2p 2 2 VGPU_HOST_GPU_MULTI2=1 VGPU_HOST_GPU_MULTI2_PEER=trust
same p2p_t p2p
has p2p_t "launch on 0"; has p2p_t "launch on 1"; has p2p_t "peer copy 0 to 1 16"; has p2p_t "peer copy 1 to 0 16"
m2has p2p_t ' peer=trust asked=6 card=6 .* edge_pushes=1 .* peer_admitted=[1-9]'
run p2p_t_only p2p 2 2 VGPU_HOST_GPU_MULTI2_PEER=trust
same p2p_t_only p2p
lacks p2p_t_only "launch on" "VGPU_HOST_GPU_MULTI2_PEER=trust without VGPU_HOST_GPU_MULTI2"
off p2pptr p2pptr 2
run p2pptr p2pptr 2 2 VGPU_HOST_GPU_MULTI2=1 VGPU_HOST_GPU_MULTI2_PEER=trust
same p2pptr p2pptr
lacks p2pptr "launch on 1" "a launch whose argument is the peer's pointer, under the trust switch"
# 17. patch 0111 (VGPU_HOST_GPU_MULTI3=1, docs/multi3-r29.md): cards with a peer path (STUB_P2P=1, or VGPU_HOST_GPU_MULTI3_P2P=1) get each other's window
#     granted (cuMemSetAccess, "peer grant a to b") before the first card copy between them, and copy card to card as 0082 does; with no peer path the copy
#     into a destination that holds nothing on its card is the simulator's (no_p2p_sim), no grant is made; a refused grant changes no output; MULTI2 alone
#     grants nothing. Every output equals the mode-off output.
m3line() { grep '^host_gpu_multi3: ' "$work/$1.err"; }
m3has() { m3line "$1" | grep -Eq -- "$2" || { echo "FAIL: $1: the host_gpu_multi3 line does not match '$2': $(m3line "$1")"; fails=1; }; }
run m3p copy2 2 2 VGPU_HOST_GPU_MULTI3=1 STUB_P2P=1
same m3p copy2
has m3p "peer grant 0 to 1"; has m3p "peer grant 1 to 0"; has m3p "peer copy 0 to 1 16"; has m3p "peer copy 1 to 0 16"
m2has m3p ' asked=3 card=2 card_mib=[0-9.]+ edge_pushes=1 '
m3has m3p ' pairs_p2p=1 pairs_no_p2p=0 grants=[1-9][0-9]* grant_mib=[0-9.]+ grant_failed=0 .* no_p2p_sim=0 endpoints=2 '
run m3n copy2 2 2 VGPU_HOST_GPU_MULTI3=1
same m3n copy2
lacks m3n "peer grant" "no peer path between the cards"; lacks m3n "peer copy 0 to 1" "the destination held nothing on card 1 and there is no peer path"
has m3n "peer copy 1 to 0 16"
m2has m3n ' asked=3 card=1 '
m3has m3n ' pairs_p2p=0 pairs_no_p2p=1 grants=0 .* no_p2p_sim=1 '
run m3o copy2 2 2 VGPU_HOST_GPU_MULTI3=1 VGPU_HOST_GPU_MULTI3_P2P=1
same m3o copy2
has m3o "peer grant 0 to 1"; m3has m3o ' p2p=1 .* pairs_p2p=1 '
run m3f copy2 2 2 VGPU_HOST_GPU_MULTI3=1 STUB_P2P=1 STUB_PEER_GRANT_FAIL=999 VGPU_HOST_GPU_MULTI3_CHECK=0
same m3f copy2
m3has m3f ' grant_failed=[1-9]'
run m3g copy2 2 2 VGPU_HOST_GPU_MULTI3=1 STUB_P2P=1 VGPU_HOST_GPU_MULTI3_GRANT=0
same m3g copy2
lacks m3g "peer grant" "VGPU_HOST_GPU_MULTI3_GRANT=0"; m2has m3g ' asked=3 card=2 '
run m2p copy2 2 2 VGPU_HOST_GPU_MULTI2=1 STUB_P2P=1
same m2p copy2
lacks m2p "peer grant" "VGPU_HOST_GPU_MULTI3 is off"; [[ -z "$(m3line m2p)" ]] || { echo "FAIL: m2p: a host_gpu_multi3 line with the switch off"; fails=1; }
run m3t p2p 2 2 VGPU_HOST_GPU_MULTI3=1 VGPU_HOST_GPU_MULTI2_PEER=trust STUB_P2P=1
same m3t p2p
has m3t "launch on 0"; has m3t "launch on 1"; has m3t "peer grant 0 to 1"
m2has m3t ' peer=trust asked=6 card=6 '
run m3c p2p 2 2 VGPU_HOST_GPU_MULTI3=1 VGPU_HOST_GPU_MULTI2_PEER=trust STUB_P2P=1 VGPU_HOST_GPU_MIN_THREADS=1
same m3c p2p
m3has m3c ' endpoints=2 '
# 18. patch 0127 (docs/multi3-r33.md): before 0111 grants a pair's windows, the peer path is checked with two scratch blocks (granted "peer grant scratch
#     a to b", a pattern copied each way "peer check copy a to b 1048576", read back). A good pair is granted as in step 17 (m3p above: one check, ok). A
#     pair whose check copies come back wrong (STUB_PEER_BAD=1, the A6000 host of docs/multi3-r32.md), that never end (STUB_PEER_HANG=1, with a 50 ms
#     wait), whose read-back is spoiled on purpose (VGPU_HOST_GPU_MULTI3_CHECK_FAULT=1) or whose scratch grant is refused is a "no peer path" pair: its
#     windows are never granted and its copies go as step 17's m3n (0111 (c), then 0082's staged card copy). VGPU_HOST_GPU_MULTI3_CHECK=0 grants as 0111
#     did. Every output equals the mode-off output.
ckline() { grep '^host_gpu_multi3_check: ' "$work/$1.err"; }
ckhas() { ckline "$1" | grep -Eq -- "$2" || { echo "FAIL: $1: the host_gpu_multi3_check line does not match '$2': $(ckline "$1")"; fails=1; }; }
has m3p "peer grant scratch 0 to 1"; has m3p "peer grant scratch 1 to 0"; has m3p "peer check copy 0 to 1 1048576"; has m3p "peer check copy 1 to 0 1048576"
ckhas m3p '^host_gpu_multi3_check: checks=1 ok=1 bad=0 '
has m3o "peer check copy 0 to 1 1048576"; ckhas m3o ' ok=1 bad=0 '
lacks m3n "peer check copy" "no peer path: nothing to check"; [[ -z "$(ckline m3n)" ]] || { echo "FAIL: m3n: a check line with no peer pair"; fails=1; }
lacks m3g "peer check copy" "VGPU_HOST_GPU_MULTI3_GRANT=0: no grant, no check"
lacks m2p "peer check copy" "VGPU_HOST_GPU_MULTI3 is off"
for t in bad:STUB_PEER_BAD=1:mismatch hang:STUB_PEER_HANG=1:timeout fault:VGPU_HOST_GPU_MULTI3_CHECK_FAULT=1:mismatch refused:STUB_PEER_GRANT_FAIL=999:driver_error; do
  IFS=: read -r tag e why <<< "$t"
  run ck$tag copy2 2 2 VGPU_HOST_GPU_MULTI3=1 STUB_P2P=1 VGPU_HOST_GPU_MULTI3_CHECK_MS=50 $e
  same ck$tag copy2
  lacks ck$tag "peer grant 0 to 1" "the check failed ($why): the windows must not be granted"; lacks ck$tag "peer grant 1 to 0" "the check failed ($why)"
  lacks ck$tag "peer copy 0 to 1" "a no-peer pair, destination untouched: the simulator's copy"; has ck$tag "peer copy 1 to 0 16"
  ckhas ck$tag " checks=1 ok=0 bad=1 .*$why=1 "
  m3has ck$tag ' pairs_p2p=0 pairs_no_p2p=1 grants=0 .* no_p2p_sim=1 '
  grep -q "peer check of cards 0 and 1: $why" "$work/ck$tag.err" || { echo "FAIL: ck$tag: no message for the failed check"; fails=1; }
done
run cknone copy2 2 2 VGPU_HOST_GPU_MULTI3=1 STUB_P2P=1 STUB_PEER_BAD=1 VGPU_HOST_GPU_MULTI3_CHECK=0
same cknone copy2
lacks cknone "peer check copy" "VGPU_HOST_GPU_MULTI3_CHECK=0"; has cknone "peer grant 0 to 1"; [[ -z "$(ckline cknone)" ]] || { echo "FAIL: cknone: a check line with the check off"; fails=1; }
# 19. patch 0131 (VGPU_HOST_GPU_MULTIPOLICY=1, docs/multipol-r34.md): behind a peer link, a kernel whose SASS addresses come from its parameters and
#     thread ids only (`bump`) goes to the cards without VGPU_HOST_GPU_MULTI2_PEER=trust, and the copies between them go card to card (the switch turns 0082's
#     copy path on); a kernel that dereferences a pointer read from memory (`bump_via`, program p2pload) is refused by the check and stays in the simulator,
#     said once ("peer_safe=0"); a launch whose argument is the peer's pointer stays there as under trust; _PEER=0 keeps every launch there. Every output
#     equals the mode-off output.
mpline() { grep '^host_gpu_multipolicy: ' "$work/$1.err"; }
mphas() { mpline "$1" | grep -Eq -- "$2" || { echo "FAIL: $1: the host_gpu_multipolicy line does not match '$2': $(mpline "$1")"; fails=1; }; }
run mp p2p 2 2 VGPU_HOST_GPU_MULTIPOLICY=1
same mp p2p
has mp "launch on 0"; has mp "launch on 1"; has mp "peer copy 0 to 1 16"; has mp "peer copy 1 to 0 16"
m2has mp ' peer=0 asked=6 card=6 '
mphas mp ' kernels=2 safe=2 refused=0 peer_admitted=[1-9][0-9]* peer_gated=0 '
grep -q '^host_gpu_multipolicy_kernel: kernel=_Z4bumpPii peer_safe=1 ' "$work/mp.err" || { echo "FAIL: mp: bump not found safe"; fails=1; }
off p2pload p2pload 2
run mpload p2pload 2 2 VGPU_HOST_GPU_MULTIPOLICY=1
same mpload p2pload
grep -q '^host_gpu_multipolicy_kernel: kernel=_Z8bump_viaPKPii peer_safe=0 why=an address computed from a value read from memory ' "$work/mpload.err" || { echo "FAIL: mpload: bump_via was not refused by the address check: $(grep multipolicy_kernel "$work/mpload.err" | tr '\n' ';')"; fails=1; }
mphas mpload ' kernels=3 safe=2 refused=1 peer_admitted=[1-9][0-9]* peer_gated=[1-9] '
has mpload "launch on 1"
[[ "$(grep -c '^launch on 0' "$work/mpload.log")" == 2 ]] || { echo "FAIL: mpload: expected the 2 bumps of device 0 on card 0, not bump_via: $(grep -c '^launch on 0' "$work/mpload.log")"; fails=1; }
run mpload_off p2pload 2 2 VGPU_HOST_GPU_MULTI2=1
same mpload_off p2pload
lacks mpload_off "launch on" "no MULTIPOLICY, no trust: the peer link keeps every launch in the simulator"
run mpptr p2pptr 2 2 VGPU_HOST_GPU_MULTIPOLICY=1
same mpptr p2pptr
lacks mpptr "launch on 1" "a launch whose argument is the peer's pointer, under MULTIPOLICY"
run mpnp p2p 2 2 VGPU_HOST_GPU_MULTIPOLICY=1 VGPU_HOST_GPU_MULTIPOLICY_PEER=0
same mpnp p2p
lacks mpnp "launch on" "VGPU_HOST_GPU_MULTIPOLICY_PEER=0"
if (( fails )); then echo "FAIL: the multi-card stand-in tests"; exit 1; fi
echo "PASS: turbo mode on several cards (stand-in driver)"
