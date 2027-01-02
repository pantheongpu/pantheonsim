#!/usr/bin/env bash
# The card library's warms at exit (patch 0061's lib_warm_start; the fix of round 28 part M, docs/bigcard-r28.md), tested with the stand-in driver
# (host_gpu_stub_driver.c) and a stand-in cuBLAS (host_gpu_stub_blas.c, as libcublas.so.13 and libcublasLt.so.13 in VGPU_HOST_GPU_LIBS_DIR) whose products
# take STUB_BLAS_MS and abort the process if one runs during or after the library's finalizer, as the real cuBLASLt did ("free(): invalid pointer").
# host_gpu_warm_exit.cu makes products of 24 new shapes (each one warmed on the card while the call goes the old way) and ends at once, so warms are
# still queued when the process exits. What it pins:
#   1. returning from main with warms running and queued ends with status 0, 20 times in a row, and no product starts after the finalizer;
#   2. exit() from another thread than main, while warms run, the same (5 times);
#   3. the warms ran (the stand-in library saw products), so the exit really found them;
#   4. a warm of 1.5 s in flight at exit: the process waits for it and says so (host_gpu_libs_exit), and a warm of 150 ms is waited for silently;
#   5. (round 30 part I, patch 0108) VGPU_HOST_GPU_LIBS_SAME=1: every product goes to the card's library, the new shapes too (no old way while they warm)
#      and a 16 x 16 x 16 one under the minimum work; without it that one and the new shapes' first calls do not.
#   6. (round 31 part C, patch 0114) VGPU_HOST_GPU_LIBS_SAME_TF32=1: the two f32 products in TF32 math (16^3 under the minimum work, 48^3 of a new
#      shape) go to the card's library, and only they: the f16 new shapes still go the old way while they warm. Without it the 16^3 one is not offered.
#   7. (round 33 part C, patch 0123) VGPU_HOST_GPU_LIBS_TF32_WARM: the same two TF32 products are offered (the 16^3 one under the minimum work too) and
#      each keeps an old way: =1 both (every one of the two goes the start's or the new shape's old way), =start never the new shape's, =shape never the
#      start's; the f16 shapes keep theirs.
#   8. (round 33 part C, patch 0123) VGPU_HOST_GPU_LIBS_TF32_PREWARM=1 with LIBS_SAME_TF32=1 and a route directory: the first run writes the two TF32
#      shapes to its record, the second reads them and queues both on the warm thread when the driver has started (and writes nothing new).
#   9. (round 33 part F, patch 0125, docs/allids-r33.md) VGPU_HOST_GPU_WARMLOCK: on by default (VGPU_HOST_GPU_DEFAULTS=0 included), the warms'
#      products are enqueued with the runtime's lock held (host_gpu_warmlock: on=1, locked > 0) and nothing else changes (products=5, status 0);
#      WARMLOCK=0 says on=0 locked=0. Steps 1-3 run with the lock (exits with locked warms running or queued); step 4's 1.5 s warm runs with
#      WARMLOCK=0, since with the lock the program waits for each 1.5 s product that holds it and none is left in flight at exit.
#  10. (round 34 part D, patch 0130, docs/safewarm-r34.md) VGPU_HOST_GPU_SAFEWARM=1 with a route directory: the first run records the shapes it warms
#      (new = written > 0, nothing read); the second reads them, warms every one on the driver's start thread before the start is done (warmed = read,
#      no warm thread's call: warm_calls=0, the shapes are seen) and records nothing new; =queue queues them on the warm thread instead (at most the shapes read).
#      Status 0 and products=5 every time; no safewarm line without the switch.
#  11. (round 38 part Y, patch 0234, docs/warmbits-r38.md) VGPU_HOST_GPU_WARMBITS=1: no call of a new shape goes the old way (warm_calls=0) and no warm thread's warm is made; the shapes are in
#      SAFEWARM's record all the same, so a second run loads them on the start thread and has no first call left. With LIBS_WARM=1 set it does nothing.
#  12. (round 39, patch 0235 over 0234, docs/round39-base.md) VGPU_HOST_GPU_WARMBITS=1 with VGPU_HOST_GPU_WARMAPPEND=1: a record with 64 refused lines gets the new shapes added
#      at its end and keeps those lines; one with 65 is written again whole, without them (0234's own append must not take that over).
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
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-host-gpu-warm-exit.XXXXXX")"
trap 'rm -rf "$work"' EXIT
"$nvcc_bin" -std=c++17 -arch="sm_$cc" -cudart shared -w -Wno-deprecated-gpu-targets $(shim_sanitizer_nvcc_flags "$shim") "$root/nvidia/tests/e2e/host_gpu_warm_exit.cu" -lcublas -o "$work/prog" \
  || { echo "FAIL: host_gpu_warm_exit.cu does not compile"; exit 1; }
"$cc_bin" -shared -fPIC -O1 -o "$work/libstubcuda.so" "$root/nvidia/tests/e2e/host_gpu_stub_driver.c" "$root/nvidia/tests/e2e/host_gpu_stub_alloc.c" || { echo "FAIL: the stand-in driver does not compile"; exit 1; }
mkdir -p "$work/libs"
"$cc_bin" -shared -fPIC -O1 -o "$work/libs/libcublas.so.13" "$root/nvidia/tests/e2e/host_gpu_stub_blas.c" || { echo "FAIL: the stand-in cuBLAS does not compile"; exit 1; }
cp "$work/libs/libcublas.so.13" "$work/libs/libcublasLt.so.13"
if ! require_shim_libs "$shim" "$work/prog"; then exit 0; fi
fails=0
run() {   # <tag> <how: 0 return from main, 1 exit() from another thread>
  local tag=$1 how=$2
  : > "$work/$tag.log"; : > "$work/$tag.blas"
  env ${WARMLOCK:+VGPU_HOST_GPU_WARMLOCK=$WARMLOCK} VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_LOG="$work/$tag.log" STUB_BLAS_LOG="$work/$tag.blas" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=10 \
      STUB_CARD_OK=1 STUB_KEEP_MEMORY=1 STUB_BLAS_MS="${STUB_BLAS_MS:-150}" VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_LIBS_DIR="$work/libs" \
      VGPU_HOST_GPU=turbo VGPU_HOST_GPU_KEEP=1 VGPU_HOST_GPU_GEMM=1 VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 timeout 120 "$work/prog" 24 "$how" > "$work/$tag.out" 2> "$work/$tag.err"
  local rc=$?
  [[ $rc == 0 ]] || { echo "FAIL: $tag ended with status $rc: $(grep -m2 -E 'stub cuBLAS|free\(\)|Abort' "$work/$tag.err")"; fails=1; return; }
  grep -qx 'products=25' "$work/$tag.out" || { echo "FAIL: $tag printed: $(cat "$work/$tag.out")"; fails=1; }
  ! sed -n '/^finalized$/,$p' "$work/$tag.blas" | grep -q '^product$' || { echo "FAIL: $tag: a product started after the library's finalizer"; fails=1; }
}
for i in $(seq 1 20); do run "ret$i" 0; done
for i in $(seq 1 5); do run "thr$i" 1; done
# 3. the warms ran: the stand-in library saw products, and the runtime said it warmed shapes (or had them queued at exit).
n="$(cat "$work"/ret*.blas | grep -c '^product$')"
(( n > 0 )) || { echo "FAIL: no warm reached the stand-in library: $(grep -m3 -E '^host_gpu_libs|cuBLAS' "$work/ret1.err")"; fails=1; }
grep -q '^host_gpu_libs: on=1 loaded=1 ' "$work/ret1.err" || { echo "FAIL: the stand-in libraries were not loaded: $(grep -m1 '^host_gpu_libs' "$work/ret1.err")"; fails=1; }
# 4.
WARMLOCK=0 STUB_BLAS_MS=1500 run slow 0
grep -q '^host_gpu_libs_exit: the process waited [0-9.]* s at exit' "$work/slow.err" || { echo "FAIL: a 1.5 s warm at exit was not reported: $(grep -m2 -E '^host_gpu_libs' "$work/slow.err")"; fails=1; }
! grep -q '^host_gpu_libs_exit' "$work/ret1.err" || { echo "FAIL: a short wait at exit was reported: $(grep -m1 '^host_gpu_libs_exit' "$work/ret1.err")"; fails=1; }
# 5.
for same in 0 1; do
  : > "$work/same$same.blas"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_BLAS_LOG="$work/same$same.blas" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=10 STUB_CARD_OK=1 \
      STUB_KEEP_MEMORY=1 STUB_BLAS_MS=5 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_LIBS_DIR="$work/libs" VGPU_HOST_GPU=turbo VGPU_HOST_GPU_KEEP=1 \
      VGPU_HOST_GPU_GEMM=1 VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_LIBS_SAME=$same timeout 120 "$work/prog" 4 0 16 \
      > "$work/same$same.out" 2> "$work/same$same.err" || { echo "FAIL: the LIBS_SAME=$same run failed: $(tail -2 "$work/same$same.err")"; fails=1; }
  grep -qx 'products=6' "$work/same$same.out" || { echo "FAIL: LIBS_SAME=$same printed: $(cat "$work/same$same.out")"; fails=1; }
done
grep -Eq '^host_gpu_libs: on=1 loaded=1 dir=[^ ]+ cublas=6/0/0 .* warm_calls=0 ' "$work/same1.err" || { echo "FAIL: LIBS_SAME=1 did not give every product to the card's library: $(grep -m1 '^host_gpu_libs:' "$work/same1.err")"; fails=1; }
grep -Eq '^host_gpu_libs: on=1 loaded=1 dir=[^ ]+ cublas=[0-5]/' "$work/same0.err" || { echo "FAIL: without LIBS_SAME every product reached the card's library (step 5 pins nothing): $(grep -m1 '^host_gpu_libs:' "$work/same0.err")"; fails=1; }
# 6.
for tf in 0 1; do
  : > "$work/tf$tf.blas"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_BLAS_LOG="$work/tf$tf.blas" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=10 STUB_CARD_OK=1 \
      STUB_KEEP_MEMORY=1 STUB_BLAS_MS=5 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_LIBS_DIR="$work/libs" VGPU_HOST_GPU=turbo VGPU_HOST_GPU_KEEP=1 \
      VGPU_HOST_GPU_GEMM=1 VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_LIBS_SAME_TF32=$tf VGPU_HOST_GPU_LIBS_TF32_WARM=0 VGPU_HOST_GPU_LIBS_TF32_PREWARM=0 timeout 120 "$work/prog" 4 0 0 1 \
      > "$work/tf$tf.out" 2> "$work/tf$tf.err" || { echo "FAIL: the LIBS_SAME_TF32=$tf run failed: $(tail -2 "$work/tf$tf.err")"; fails=1; }
  grep -qx 'products=7' "$work/tf$tf.out" || { echo "FAIL: LIBS_SAME_TF32=$tf printed: $(cat "$work/tf$tf.out")"; fails=1; }
done
grep -qx 'host_gpu_libsame_tf32: on=1 force=0 calls=2' "$work/tf1.err" || { echo "FAIL: LIBS_SAME_TF32=1 did not force the two TF32 products: $(grep -m1 '^host_gpu_libsame_tf32' "$work/tf1.err")"; fails=1; }
grep -Eq '^host_gpu_libs: on=1 loaded=1 dir=[^ ]+ cublas=[2-6]/' "$work/tf1.err" || { echo "FAIL: LIBS_SAME_TF32=1 gave the card's library a count other than the TF32 two plus some f16 ones: $(grep -m1 '^host_gpu_libs:' "$work/tf1.err")"; fails=1; }
grep -Eq '^host_gpu_libs: .* warm_calls=[1-9]' "$work/tf1.err" || { echo "FAIL: LIBS_SAME_TF32=1 also stopped the f16 shapes' old way (not narrow): $(grep -m1 '^host_gpu_libs:' "$work/tf1.err")"; fails=1; }
! grep -q '^host_gpu_libsame_tf32' "$work/tf0.err" || { echo "FAIL: a libsame_tf32 line without the switch"; fails=1; }
grep -q 'cuBLAS call (4.1e+03 multiply-adds)' "$work/tf1.err" || { echo "FAIL: LIBS_SAME_TF32=1: no card line for the 16^3 product"; fails=1; }
grep -q 'cuBLAS call (4.1e+03 multiply-adds)' "$work/tf0.err" && { echo "FAIL: without LIBS_SAME_TF32 the 16^3 product was offered"; fails=1; }
# 7.
for tw in 1 start shape; do
  : > "$work/tw$tw.blas"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_BLAS_LOG="$work/tw$tw.blas" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=10 STUB_CARD_OK=1 \
      STUB_KEEP_MEMORY=1 STUB_BLAS_MS=5 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_LIBS_DIR="$work/libs" VGPU_HOST_GPU=turbo VGPU_HOST_GPU_KEEP=1 \
      VGPU_HOST_GPU_GEMM=1 VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_LIBS_TF32_WARM=$tw VGPU_HOST_GPU_LIBS_TF32_PREWARM=0 timeout 120 "$work/prog" 4 0 0 1 \
      > "$work/tw$tw.out" 2> "$work/tw$tw.err" || { echo "FAIL: the LIBS_TF32_WARM=$tw run failed: $(tail -2 "$work/tw$tw.err")"; fails=1; }
  grep -qx 'products=7' "$work/tw$tw.out" || { echo "FAIL: LIBS_TF32_WARM=$tw printed: $(cat "$work/tw$tw.out")"; fails=1; }
  line=$(grep -m1 '^host_gpu_libs_tf32warm:' "$work/tw$tw.err")
  [[ $line =~ ^host_gpu_libs_tf32warm:\ on=1\ mode=$tw\ forced=0\ calls=2\ start_old=([0-9]+)\ shape_old=([0-9]+)$ ]] || { echo "FAIL: LIBS_TF32_WARM=$tw: $line"; fails=1; continue; }
  so=${BASH_REMATCH[1]}; wo=${BASH_REMATCH[2]}
  case $tw in
    1) (( so + wo == 2 )) || { echo "FAIL: LIBS_TF32_WARM=1: the two TF32 products did not both go an old way: $line"; fails=1; } ;;
    start) (( wo == 0 )) || { echo "FAIL: LIBS_TF32_WARM=start: a TF32 product went the new shape's old way: $line"; fails=1; } ;;
    shape) (( so == 0 )) || { echo "FAIL: LIBS_TF32_WARM=shape: a TF32 product went around the starting driver: $line"; fails=1; } ;;
  esac
  grep -q '4.1e+03 multiply-adds' "$work/tw$tw.err" || { echo "FAIL: LIBS_TF32_WARM=$tw: the 16^3 product was not offered"; fails=1; }
  grep -Eq '^host_gpu_libs: .* warm_calls=[1-9]' "$work/tw$tw.err" || { echo "FAIL: LIBS_TF32_WARM=$tw stopped the f16 shapes' old way: $(grep -m1 '^host_gpu_libs:' "$work/tw$tw.err")"; fails=1; }
done
! grep -q '^host_gpu_libs_tf32warm' "$work/tf1.err" "$work/tf0.err" || { echo "FAIL: a libs_tf32warm line without the switch"; fails=1; }
# 8.
rm -rf "$work/pwroute"
for pw in 1 2; do
  : > "$work/pw$pw.blas"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_BLAS_LOG="$work/pw$pw.blas" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=10 STUB_CARD_OK=1 \
      STUB_KEEP_MEMORY=1 STUB_BLAS_MS=5 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_LIBS_DIR="$work/libs" VGPU_HOST_GPU=turbo VGPU_HOST_GPU_KEEP=1 \
      VGPU_HOST_GPU_GEMM=1 VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_LIBS_SAME_TF32=1 VGPU_HOST_GPU_LIBS_TF32_PREWARM=1 VGPU_HOST_GPU_LIBS_TF32_WARM=0 \
      VGPU_HOST_GPU_ROUTE_DIR="$work/pwroute" timeout 120 "$work/prog" 4 0 0 1 > "$work/pw$pw.out" 2> "$work/pw$pw.err" || { echo "FAIL: the LIBS_TF32_PREWARM run $pw failed: $(tail -2 "$work/pw$pw.err")"; fails=1; }
  grep -qx 'products=7' "$work/pw$pw.out" || { echo "FAIL: LIBS_TF32_PREWARM run $pw printed: $(cat "$work/pw$pw.out")"; fails=1; }
done
grep -qx 'host_gpu_libs_tf32prewarm: on=1 record=1 read=0 queued=0 dropped=0 written=2 hit=0 inflight=0 miss=2' "$work/pw1.err" || { echo "FAIL: LIBS_TF32_PREWARM run 1: $(grep -m1 '^host_gpu_libs_tf32prewarm' "$work/pw1.err")"; fails=1; }
grep -Eqx 'host_gpu_libs_tf32prewarm: on=1 record=1 read=2 queued=2 dropped=0 written=0 hit=[0-2] inflight=[0-2] miss=0' "$work/pw2.err" || { echo "FAIL: LIBS_TF32_PREWARM run 2: $(grep -m1 '^host_gpu_libs_tf32prewarm' "$work/pw2.err")"; fails=1; }
[ "$(cat "$work"/pwroute/*.tf32 2> /dev/null | wc -l)" = 2 ] || { echo "FAIL: LIBS_TF32_PREWARM: the record does not hold 2 shapes: $(cat "$work"/pwroute/*.tf32 2> /dev/null)"; fails=1; }
grep -qx 'host_gpu_libsame_tf32: on=1 force=0 calls=2' "$work/pw2.err" || { echo "FAIL: LIBS_TF32_PREWARM changed which calls SAME_TF32 forces: $(grep -m1 '^host_gpu_libsame_tf32' "$work/pw2.err")"; fails=1; }
! grep -q '^host_gpu_libs_tf32prewarm' "$work/tf1.err" || { echo "FAIL: a libs_tf32prewarm line without the switch"; fails=1; }
# 9.
for wl in 1 0; do
  : > "$work/wl$wl.blas"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_BLAS_LOG="$work/wl$wl.blas" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=10 STUB_CARD_OK=1 \
      STUB_KEEP_MEMORY=1 STUB_BLAS_MS=400 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_LIBS_DIR="$work/libs" VGPU_HOST_GPU=turbo VGPU_HOST_GPU_KEEP=1 \
      VGPU_HOST_GPU_GEMM=1 VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 $([[ $wl == 0 ]] && echo VGPU_HOST_GPU_WARMLOCK=0) timeout 120 "$work/prog" 4 0 \
      > "$work/wl$wl.out" 2> "$work/wl$wl.err" || { echo "FAIL: the WARMLOCK=$wl run failed: $(tail -2 "$work/wl$wl.err")"; fails=1; }
  grep -qx 'products=5' "$work/wl$wl.out" || { echo "FAIL: WARMLOCK=$wl printed: $(cat "$work/wl$wl.out")"; fails=1; }
done
grep -Eqx 'host_gpu_warmlock: on=1 locked=[1-9][0-9]*' "$work/wl1.err" || { echo "FAIL: WARMLOCK on: no warm product was locked: $(grep -m1 '^host_gpu_warmlock' "$work/wl1.err")"; fails=1; }
grep -qx 'host_gpu_warmlock: on=0 locked=0' "$work/wl0.err" || { echo "FAIL: WARMLOCK=0: $(grep -m1 '^host_gpu_warmlock' "$work/wl0.err")"; fails=1; }
# 10.
rm -rf "$work/swroute"
for sw in 1 1 queue; do
  n10=$(( ${n10:-0} + 1 ))
  : > "$work/sw$n10.blas"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_BLAS_LOG="$work/sw$n10.blas" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=10 STUB_CARD_OK=1 \
      STUB_KEEP_MEMORY=1 STUB_BLAS_MS=5 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_LIBS_DIR="$work/libs" VGPU_HOST_GPU=turbo VGPU_HOST_GPU_KEEP=1 \
      VGPU_HOST_GPU_GEMM=1 VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_SAFEWARM=$sw VGPU_HOST_GPU_ROUTE_DIR="$work/swroute" \
      timeout 120 "$work/prog" 4 0 > "$work/sw$n10.out" 2> "$work/sw$n10.err" || { echo "FAIL: the SAFEWARM=$sw run $n10 failed: $(tail -2 "$work/sw$n10.err")"; fails=1; }
  grep -qx 'products=5' "$work/sw$n10.out" || { echo "FAIL: SAFEWARM=$sw run $n10 printed: $(cat "$work/sw$n10.out")"; fails=1; }
done
l1=$(grep -m1 '^host_gpu_safewarm' "$work/sw1.err"); l2=$(grep -m1 '^host_gpu_safewarm' "$work/sw2.err"); l3=$(grep -m1 '^host_gpu_safewarm' "$work/sw3.err")
[[ $l1 =~ ^host_gpu_safewarm:\ mode=hold\ record=1\ read=0\ tf32=0\ warmed=0\ failed=0\ late=0\ queued=0\ written=([1-9][0-9]*)\ new=([0-9]+)\ held_s= && ${BASH_REMATCH[1]} == "${BASH_REMATCH[2]}" ]] \
  || { echo "FAIL: SAFEWARM run 1 (the record written): $l1"; fails=1; }
nrec=$(cat "$work"/swroute/*.warm 2> /dev/null | wc -l)
(( nrec > 0 )) || { echo "FAIL: SAFEWARM: no record in the route directory"; fails=1; }
[[ $l2 =~ ^host_gpu_safewarm:\ mode=hold\ record=1\ read=$nrec\ tf32=0\ warmed=$nrec\ failed=0\ late=0\ queued=0\ written=0\ new=0\ held_s= ]] || { echo "FAIL: SAFEWARM run 2 (the record warmed on the start thread, $nrec shapes): $l2"; fails=1; }
grep -Eq '^host_gpu_libs: .* warm_calls=0 ' "$work/sw2.err" || { echo "FAIL: SAFEWARM run 2: the program's calls still went the old way: $(grep -m1 '^host_gpu_libs:' "$work/sw2.err")"; fails=1; }
[[ $l3 =~ ^host_gpu_safewarm:\ mode=queue\ record=1\ read=$nrec\ tf32=0\ warmed=0\ failed=0\ late=0\ queued=([0-9]+)\ written=0 ]] && (( BASH_REMATCH[1] <= nrec )) \
  || { echo "FAIL: SAFEWARM=queue (queued on the warm thread; a shape the program reached first is not queued again): $l3"; fails=1; }
! grep -q '^host_gpu_safewarm' "$work/ret1.err" "$work/wl1.err" || { echo "FAIL: a safewarm line without the switch"; fails=1; }
# 11.
rm -rf "$work/wbroute" "$work/wbroute2"
for wb in 1 2 warm; do
  : > "$work/wb$wb.blas"
  old=(VGPU_HOST_GPU_ROUTE_DIR="$work/wbroute"); [[ $wb != warm ]] || old=(VGPU_HOST_GPU_ROUTE_DIR="$work/wbroute2" VGPU_HOST_GPU_LIBS_WARM=1)
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_BLAS_LOG="$work/wb$wb.blas" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=10 STUB_CARD_OK=1 \
      STUB_KEEP_MEMORY=1 STUB_BLAS_MS=5 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_LIBS_DIR="$work/libs" VGPU_HOST_GPU=turbo VGPU_HOST_GPU_KEEP=1 \
      VGPU_HOST_GPU_GEMM=1 VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_SAFEWARM=1 VGPU_HOST_GPU_WARMBITS=1 "${old[@]}" \
      timeout 120 "$work/prog" 4 0 > "$work/wb$wb.out" 2> "$work/wb$wb.err" || { echo "FAIL: the WARMBITS run $wb failed: $(tail -2 "$work/wb$wb.err")"; fails=1; }
  grep -qx 'products=5' "$work/wb$wb.out" || { echo "FAIL: WARMBITS run $wb printed: $(cat "$work/wb$wb.out")"; fails=1; }
done
nwb=$(cat "$work"/wbroute/*.warm 2> /dev/null | wc -l)
(( nwb > 0 )) && grep -Eq "^host_gpu_warmbits: on=1 calls=[0-9]+ first_calls=$nwb once_s=" "$work/wb1.err" && grep -Eq '^host_gpu_libs: .* warm_calls=0 warmed=0 ' "$work/wb1.err" \
  || { echo "FAIL: WARMBITS run 1 ($nwb shapes recorded): $(grep -E '^host_gpu_(libs|warmbits):' "$work/wb1.err")"; fails=1; }
grep -Eq "^host_gpu_libs: .* warm_calls=0 warmed=$nwb " "$work/wb2.err" && ! grep -q '^host_gpu_warmbits: .* first_calls=[1-9]' "$work/wb2.err" \
  || { echo "FAIL: WARMBITS run 2 (the $nwb recorded shapes loaded on the start thread, no first call left): $(grep -E '^host_gpu_(libs|warmbits):' "$work/wb2.err")"; fails=1; }
grep -Eq '^host_gpu_libs: .* warm_calls=[1-9]' "$work/wbwarm.err" && ! grep -q '^host_gpu_warmbits' "$work/wbwarm.err" "$work/ret1.err" \
  || { echo "FAIL: WARMBITS did not step aside for LIBS_WARM=1, or acted without the switch: $(grep -E '^host_gpu_(libs|warmbits):' "$work/wbwarm.err")"; fails=1; }
# 12.
rec=$(cd "$work/wbroute" 2> /dev/null && ls -- *.warm 2> /dev/null | head -1)
[[ -n $rec ]] || { echo "FAIL: step 12: no record of step 11 to take the name from"; fails=1; }
for bad in 64 65; do
  dir="$work/wbroute-$bad"; rm -rf "$dir"; mkdir -p "$dir"
  for (( i = 0; i < bad; ++i )); do echo "refused $i"; done > "$dir/${rec:-none.warm}"
  env VGPU_GPU="$profile" VGPU_THREADS=4 LD_LIBRARY_PATH="$shim" STUB_BLAS_LOG="$work/wa$bad.blas" STUB_SM="$cc" STUB_MP="$mp" STUB_INIT_MS=10 STUB_CARD_OK=1 \
      STUB_KEEP_MEMORY=1 STUB_BLAS_MS=5 VGPU_HOST_GPU_LIBCUDA="$work/libstubcuda.so" VGPU_HOST_GPU_LIBS_DIR="$work/libs" VGPU_HOST_GPU=turbo VGPU_HOST_GPU_KEEP=1 \
      VGPU_HOST_GPU_GEMM=1 VGPU_HOST_GPU_LOG=1 VGPU_HOST_GPU_NO_FIRST_LAUNCH=1 VGPU_HOST_GPU_START_COST=0 VGPU_HOST_GPU_SAFEWARM=1 VGPU_HOST_GPU_WARMBITS=1 VGPU_HOST_GPU_WARMAPPEND=1 \
      VGPU_HOST_GPU_ROUTE_DIR="$dir" timeout 120 "$work/prog" 4 0 > "$work/wa$bad.out" 2> "$work/wa$bad.err" || { echo "FAIL: the WARMAPPEND run with $bad refused lines failed: $(tail -2 "$work/wa$bad.err")"; fails=1; }
  grep -qx 'products=5' "$work/wa$bad.out" || { echo "FAIL: WARMAPPEND run $bad printed: $(cat "$work/wa$bad.out")"; fails=1; }
  kept=$(cat "$dir"/*.warm | grep -c '^refused '); shapes=$(cat "$dir"/*.warm | grep -vc '^refused ')
  want=$(( bad > 64 ? 0 : bad ))
  (( kept == want && shapes == nwb )) || { echo "FAIL: a record with $bad refused lines: $kept of them left (want $want), $shapes shapes (want $nwb): $(grep -m1 '^host_gpu_safewarm' "$work/wa$bad.err")"; fails=1; }
done
if (( fails )); then exit 1; fi
echo "PASS: 25 exits with the card library's warms running or queued ended with status 0 ($n warm products in the 20 runs from main; $(grep -m1 -o 'warm_calls=[0-9]* warmed=[0-9]*' "$work/ret1.err") in the first; $(grep -m1 '^host_gpu_warmlock' "$work/wl1.err"))"
