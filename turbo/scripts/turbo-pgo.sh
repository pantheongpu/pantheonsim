#!/usr/bin/env bash
# Profile-guided (and optionally BOLT) build of the turbo product: the engine with the turbo layer, its shims, vgpu and vgpu-enterprise.
# Round 34 part P; method, measurements and the decision: docs/pgo-r34.md. Opt-in: the default build is plain.
#
#   scripts/turbo-pgo.sh [options] [stage...]            stages run in the order given; default: generate train use
#
#   generate   configure <build> with -DVGPU_PGO=generate and build the release targets (instrumented)
#   train      run the FIXED training set against that build; the profile lands in <build>/pgo (+ PROFILE-INFO)
#   use        reconfigure the same directory with -DVGPU_PGO=use (strict, partial training) and rebuild the release targets
#   bolt       (after use, with --bolt-relocs at generate) re-lay out the hottest shim libraries with llvm-bolt from a perf profile of the
#              CPU-only part of the training set; the originals are kept as <lib>.prebolt
#
# The training set (scripts/turbo-pgo/train.sh): mini-B and mini-h2048 (scripts/ergo-proxy/mini_ergo.py through the wrapper, turbo defaults,
# needs --py), the sgemm library call (scripts/r26/lib_bench.cpp sgemm_512, turbo defaults), and the CPU-only stub (scripts/turbo-pgo/stub.cu) in
# turbo with VGPU_HOST_GPU=off and in simple mode. Without a card (or with --no-card) the card rows are skipped and only the stub trains.
#
# options
#   --build DIR       build directory (default <src>/build-pgo). Every stage must see the same absolute path: GCC names a profile file after the
#                     object file's path.
#   --jobs N          build jobs (default: nproc)
#   --py PYTHON       python with PyTorch for CUDA 13 (the mini rows); without it they are skipped (a warning)
#   --gpu PROFILE     simulated card for training (default nvidia/a10g)
#   --cuda DIR        CUDA toolkit for nvcc and the headers (default /usr/local/cuda-13.0, else /usr/local/cuda)
#   --lto ON|OFF      VGPU_LTO of the build (default OFF, as the round builds)
#   --no-card         train without the card rows
#   --bolt-relocs     link with --emit-relocs (needed by the bolt stage)
#   --keep-hot-profile  keep the profile of the engine's layout-fixed hot units src/sass/exec.cpp, src/simd/simd.cpp, src/simd/lanes.cpp.
#                     Dropped by default: with exec.cpp's profile, held-out programs were up to 18 % slower (conv_f16, ml_mix, hfma2_f16:
#                     docs/pgo-r34.md); with simd/lanes', the exact tensor sums 8-70 % (docs/build-performance.md).
# Exit: 0 ok, 1 a step failed, 2 usage, 4 the use build reported a profile that does not match its source.
set -euo pipefail
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BUILD=""; JOBS=$(nproc); PY=""; GPU=nvidia/a10g; CUDA=""; LTO=OFF; NOCARD=0; RELOCS=OFF; KEEPHOT=0; STAGES=()
die() { echo "turbo-pgo: $*" >&2; exit "${2:-1}"; }
note() { echo "turbo-pgo: $(date -u +%T) $*"; }
while [[ $# -gt 0 ]]; do
  case $1 in
    --build) BUILD=$2; shift 2 ;;
    --jobs) JOBS=$2; shift 2 ;;
    --py) PY=$2; shift 2 ;;
    --gpu) GPU=$2; shift 2 ;;
    --cuda) CUDA=$2; shift 2 ;;
    --lto) LTO=$2; shift 2 ;;
    --no-card) NOCARD=1; shift ;;
    --bolt-relocs) RELOCS=ON; shift ;;
    --keep-hot-profile) KEEPHOT=1; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    generate|train|use|bolt) STAGES+=("$1"); shift ;;
    all) STAGES+=(generate train use); shift ;;
    *) die "unknown argument $1 (try --help)" 2 ;;
  esac
done
[[ ${#STAGES[@]} -gt 0 ]] || STAGES=(generate train use)
[[ -n $BUILD ]] || BUILD=$SRC/build-pgo
mkdir -p "$BUILD"; BUILD=$(cd "$BUILD" && pwd)
[[ -n $CUDA ]] || { CUDA=/usr/local/cuda-13.0; [[ -x $CUDA/bin/nvcc ]] || CUDA=/usr/local/cuda; }
export PATH=$CUDA/bin:$PATH CUDA_HOME=$CUDA
PGO=$BUILD/pgo; EB=$BUILD/engine-build

configure() {  # <generate|use>
  local log=$BUILD.configure-$1.log
  cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DVGPU_LTO="$LTO" -DVGPU_PGO="$1" -DVGPU_PGO_DIR="$PGO" -DVGPU_PGO_STRICT=ON \
    -DVGPU_PGO_PARTIAL=ON -DVGPU_BOLT_RELOCS="$RELOCS" > "$log" 2>&1 || { tail -20 "$log" >&2; die "configure ($1) failed: $log"; }
  # The engine's own configure (ExternalProject runs it again with the same arguments at build time); done here so its targets are known.
  local lf="-pthread"; [[ $RELOCS == ON ]] && lf="-pthread -Wl,--emit-relocs"
  local extra=(); [[ $1 == use ]] && extra=(-DCMAKE_CXX_FLAGS=-fprofile-partial-training -DCMAKE_C_FLAGS=-fprofile-partial-training)
  cmake -S "$BUILD/engine-src" -B "$EB" -DCMAKE_BUILD_TYPE=Release -DVGPU_LTO="$LTO" -DVGPU_PGO="$1" -DVGPU_PGO_DIR="$PGO" -DVGPU_PGO_STRICT=ON \
    "-DCMAKE_EXE_LINKER_FLAGS=$lf" "-DCMAKE_SHARED_LINKER_FLAGS=$lf" "-DCMAKE_MODULE_LINKER_FLAGS=$lf" "${extra[@]}" >> "$log" 2>&1 \
    || { tail -20 "$log" >&2; die "engine configure ($1) failed: $log"; }
}

build() {  # <generate|use>: vgpu_cli and every shim (as the round builds: not vgpucupti, vgpunccl), then the wrapper and sign-license
  local log=$BUILD.build-$1.log shims
  shims=$(cmake --build "$EB" --target help | sed -nE 's/^\.\.\. (vgpu[a-z0-9_]*)$/\1/p' | grep -vE '_objs$|^vgpu_cli$|^vgpu$|^vgpucupti$|^vgpunccl$' | tr '\n' ' ')
  note "building ($1): vgpu_cli + $(wc -w <<< "$shims") shims, log $log"
  # shellcheck disable=SC2086
  cmake --build "$EB" -j"$JOBS" --target vgpu_cli $shims > "$log" 2>&1 || { tail -30 "$log" >&2; die "engine build ($1) failed: $log"; }
  # The wrapper's POST_BUILD step copies engine-build/vgpu beside it, but only when the wrapper itself relinks: without this the use stage
  # left the INSTRUMENTED vgpu (from generate) in <build>/vgpu, and every `vgpu-enterprise run` paid for it (mini-B +3 %, docs/pgo-r34.md).
  rm -f "$BUILD/vgpu-enterprise"
  cmake --build "$BUILD" -j"$JOBS" --target vgpu-enterprise sign-license >> "$log" 2>&1 || { tail -30 "$log" >&2; die "wrapper build ($1) failed: $log"; }
  cmp -s "$EB/vgpu" "$BUILD/vgpu" || die "$BUILD/vgpu is not the vgpu just built in $EB"
  if grep -E -i 'coverage-mismatch|profile data may be corrupted|control flow checksum|number of counters' "$log" > /dev/null; then
    grep -E -i -m5 'coverage-mismatch|profile data may be corrupted|control flow checksum|number of counters' "$log" >&2
    die "the build reports a source that does not match its profile ($log): the profile is stale; run generate and train again" 4
  fi
}

stage_generate() { rm -rf "$PGO"; mkdir -p "$PGO"; configure generate; build generate; }

stage_train() {
  grep -q '^VGPU_PGO:STRING=generate' "$EB/CMakeCache.txt" 2> /dev/null || die "$EB is not an instrumented build: run the generate stage" 2
  rm -rf "$PGO"; mkdir -p "$PGO"
  local t0; t0=$(date +%s)
  NOCARD=$NOCARD PY=$PY GPU=$GPU CUDA=$CUDA bash "$SRC/scripts/turbo-pgo/train.sh" "$SRC" "$BUILD" || die "training failed (logs in $BUILD/pgo-train)"
  if [[ $KEEPHOT == 0 ]]; then rm -f "$PGO"/*'#src#simd#simd.cpp.gcda' "$PGO"/*'#src#simd#lanes.cpp.gcda' "$PGO"/*'#src#sass#exec.cpp.gcda'; fi
  local n; n=$(find "$PGO" -name '*.gcda' | wc -l)
  [[ $n -gt 0 ]] || die "training wrote no profile under $PGO"
  { echo "compiler=$(c++ -dumpfullversion) $(c++ -dumpmachine)"; echo "build_dir=$BUILD"; echo "gcda_files=$n"; echo "keep_hot_profile=$KEEPHOT"
    echo "trained_at=$(date -u +%FT%TZ)"; echo "training_seconds=$(( $(date +%s) - t0 ))"; git -C "$SRC" rev-parse HEAD 2> /dev/null | sed 's/^/commit=/' || true
  } > "$PGO/PROFILE-INFO"
  note "profile: $n files, $(du -sk "$PGO" | cut -f1) KB, trained in $(( $(date +%s) - t0 )) s"
}

stage_use() {
  [[ -f $PGO/PROFILE-INFO ]] || die "no profile in $PGO: run the train stage" 2
  [[ $(sed -n 's/^build_dir=//p' "$PGO/PROFILE-INFO") == "$BUILD" ]] || die "the profile was trained in another build directory" 2
  configure use; build use
  local have=0 total=0 o stem
  while IFS= read -r o; do total=$((total + 1)); stem=${o%.o}; [[ -f $PGO/${stem//\//#}.gcda ]] && have=$((have + 1)); done \
    < <(find "$EB/CMakeFiles" -name '*.o' \( -path '*/vgpu.dir/*' -o -path '*/vgpucuda.dir/*' -o -path '*/vgpucudart.dir/*' \) 2> /dev/null)
  note "translation units of vgpu, vgpucuda, vgpucudart with a profile: $have of $total"
  note "done: $BUILD (vgpu-enterprise, shim/)"
}

stage_bolt() { NOCARD=$NOCARD PY=$PY GPU=$GPU CUDA=$CUDA bash "$SRC/scripts/turbo-pgo/bolt.sh" "$SRC" "$BUILD"; }

for s in "${STAGES[@]}"; do note "stage $s"; "stage_$s"; done
