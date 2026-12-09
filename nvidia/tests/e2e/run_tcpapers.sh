#!/usr/bin/env bash
# The tensor-core numerics papers on the simulator (tools/tcpapers, docs/matrix-numerics.md, "The three papers"): what the simulator
# prints is held to what an RTX 3060 prints, and to the results recorded on other cards in the published validation vectors.
#
#   nvidia/tests/data/tcpapers/fprev.rtx3060.txt        FPRev's summation trees (Xie et al., arXiv 2411.00442) for the f32 kernels and the
#                                                       wmma f16 / bf16 / tf32 loops: an RTX 3060's lines, measured. The simulator agrees on
#                                                       both engines, and from an sm_80 cubin on the a100 profile.
#   nvidia/tests/data/tcpapers/fprev.h100.txt           the same programs on the h100 profile (the Hopper rule: sums of 16 products); the
#                                                       simulator's lines, no H100 of ours has run the program. The b200 profile prints
#                                                       them too, by default since 2026-11-16 (RE-RECORDED: it needed VGPU_TC_EXACT=published).
#   nvidia/tests/data/tcpapers/tc_features.*.txt        the features of Fasi et al. (PeerJ CS 2021) and Khattak and Mikaitis (arXiv 2512.07004):
#                                                       rtx3060 measured, h100 the simulator's.
#   nvidia/tests/data/tcpapers/valpey.rtx3060.txt      inputs that tell truncation from round-to-zero (Valpey et al., arXiv 2502.15999, table 3) and the order of the
#                                                       products: an RTX 3060's lines, measured 2026-11-19; the simulator agrees on both engines.
#   nvidia/tests/data/tcpapers/<card>.<fmt>.<out>.txt   24 recorded test vectors each of an A100, an H100 and a B200 (Khattak and Mikaitis's
#                                                       model_validation, BSD-2, see NOTICE): the simulator must reproduce them bit for bit with the
#                                                       profile of the card (b200 by default since 2026-11-16; before, with VGPU_TC_EXACT=published), and the wrong rule must not.
#   nvidia/tests/data/tcpapers/fp8/<card>.<fmt>.<out>.txt   24 recorded e4m3 / e5m2 mma.sync m16n8k32 vectors each (f32 and f16 accumulators) of an RTX 1000 Ada, a B200 and (f16
#                                                       accumulator) an H100, same source and notice. The simulator must reproduce them with the profile of the card on both engines
#                                                       (l40s for Ada, b200, h100), and the sequential sum (VGPU_TC_EXACT=0) must not. FP8 sums: include/vgpu/exec/tc_fp8.hpp.
#   nvidia/tests/data/tcpapers/fp8/RTXPRO6000.<fmt>.<out>.txt   24 vectors each from the 5,000 recorded on an RTX PRO 6000 Blackwell Server Edition (2026-12-08, ours; the full files are
#                                                       in fp8-card/ and tests/unit/test_tc_fp8_sm120.cpp holds all of them to the rule): the rtx-pro-6000-server profile on both engines.
#   VGPU_KHATTAK_VECTORS=<dir>   the full sets (tools/tcpapers/khattak-fetch.sh <x> then <x>/vectors): 5,000 vectors a file, 28 files.
#   VGPU_TCPAPERS_BIN=<dir>      programs already built: <dir>/sm<NN>/{fprev_probe,tc_features,khattak_vectors,valpey_probe} (skips nvcc).
# The sum is the device's, not the cubin's architecture, so each profile runs the program built for its own architecture.
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
data="$root/nvidia/tests/data/tcpapers"
tool="$root/tools/tcpapers"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
shopt -s nullglob
cudart_libs=("$shim"/libcudart.so.[0-9]*)
shopt -u nullglob
if (( ${#cudart_libs[@]} == 0 )); then
  echo "SKIP: libvgpucudart not built (CUDA ABI headers absent at build time)"; exit 0
fi
out="$(mktemp -d "${TMPDIR:-/tmp}/vgpu_tcpapers.XXXXXX")"
trap 'rm -rf "$out"' EXIT
bin="${VGPU_TCPAPERS_BIN:-$out/bin}"
if [[ -z "${VGPU_TCPAPERS_BIN:-}" ]]; then
  if ! command -v nvcc >/dev/null 2>&1; then echo "SKIP: nvcc not found (e2e needs the CUDA toolkit to compile the app)"; exit 0; fi
  for a in 86 80 90 100 120; do
    mkdir -p "$bin/sm$a"
    ok=1
    nvcc -std=c++17 -O1 -arch=sm_$a -cudart shared -w -DNO_CUBLAS $(shim_sanitizer_nvcc_flags "$shim") "$tool/fprev_probe.cu" -o "$bin/sm$a/fprev_probe" 2> "$out/b.txt" || ok=0
    nvcc -std=c++17 -O1 -arch=sm_$a -cudart shared -w $(shim_sanitizer_nvcc_flags "$shim") "$tool/tc_features.cu" -o "$bin/sm$a/tc_features" 2>> "$out/b.txt" || ok=0
    nvcc -std=c++17 -O1 -arch=sm_$a -cudart shared -w $(shim_sanitizer_nvcc_flags "$shim") "$tool/khattak_vectors.cu" -o "$bin/sm$a/khattak_vectors" 2>> "$out/b.txt" || ok=0
    if [[ $a == 86 || $a == 80 ]]; then
      nvcc -std=c++17 -O1 -arch=sm_$a -cudart shared -w $(shim_sanitizer_nvcc_flags "$shim") "$tool/valpey_probe.cu" -o "$bin/sm$a/valpey_probe" 2>> "$out/b.txt" || ok=0
    fi
    if (( ! ok )); then
      if [[ $a == 86 ]]; then echo "FAIL: the programs do not build for sm_86"; cat "$out/b.txt"; exit 1; fi
      echo "SKIP sm_$a: this toolkit does not build it ($(head -1 "$out/b.txt"))"; rm -rf "$bin/sm$a"
    fi
  done
fi
# The FP8 program (mma.sync e4m3 / e5m2 needs sm_89 or newer).
if [[ -z "${VGPU_TCPAPERS_BIN:-}" ]]; then
  for a in 89 90 100 120; do
    mkdir -p "$bin/sm$a"
    nvcc -std=c++17 -O1 -arch=sm_$a -cudart shared -w $(shim_sanitizer_nvcc_flags "$shim") "$tool/khattak_fp8_vectors.cu" -o "$bin/sm$a/khattak_fp8_vectors" 2> "$out/b8.txt" \
      || { echo "SKIP fp8 sm_$a: this toolkit does not build it ($(head -1 "$out/b8.txt"))"; rm -f "$bin/sm$a/khattak_fp8_vectors"; }
    # (the wmma vectors of the Ada and L40S sets of the full run are built for sm_89 too)
    [[ $a == 89 && ! -x "$bin/sm89/khattak_vectors" ]] && nvcc -std=c++17 -O1 -arch=sm_89 -cudart shared -w $(shim_sanitizer_nvcc_flags "$shim") "$tool/khattak_vectors.cu" -o "$bin/sm89/khattak_vectors" 2> "$out/b8.txt"
  done
fi
if ! require_shim_libs "$shim" "$bin/sm86/tc_features"; then exit 0; fi
fails=0
# run <program> <sm> <profile> <engine> <outfile> [ENV=value] [args...]   (the environment words are those with an =, before the first -- )
run() {
  local prog="$1" a="$2" gpu="$3" eng="$4" of="$5"; shift 5
  local envs=() args=()
  while (( $# )); do if [[ "$1" == *=* && ${#args[@]} == 0 ]]; then envs+=("$1"); else args+=("$1"); fi; shift; done
  env ${envs[@]+"${envs[@]}"} VGPU_QUIET=1 VGPU_GPU="nvidia/$gpu" VGPU_SASS=$([[ $eng == sass ]] && echo 1 || echo 0) LD_LIBRARY_PATH="$shim" \
    timeout 600 "$bin/sm$a/$prog" ${args[@]+"${args[@]}"} > "$of" 2> "$of.err" || true
}
expect() {   # <label> <want file> <got file>
  if diff "$2" "$3" > "$out/d.txt"; then echo "ok   $1"; else echo "FAIL $1: differs from $(basename "$2")"; head -6 "$out/d.txt" | cut -c1-200; fails=1; fi
}
# 1 and 2: the trees and the features.
for prog in fprev_probe tc_features; do
  name="${prog/_probe/}"; [[ $prog == tc_features ]] && name=tc_features
  for eng in sass ptx; do
    run $prog 86 rtx3060 $eng "$out/o.txt";            expect "$name sm_86 rtx3060 $eng" "$data/$name.rtx3060.txt" "$out/o.txt"
    [[ -x "$bin/sm80/$prog" ]] && { run $prog 80 a100 $eng "$out/o.txt"; expect "$name sm_80 a100 $eng (the RTX 3060's lines)" "$data/$name.rtx3060.txt" "$out/o.txt"; }
    [[ -x "$bin/sm90/$prog" ]] && { run $prog 90 h100 $eng "$out/o.txt"; expect "$name sm_90 h100 $eng" "$data/$name.h100.txt" "$out/o.txt"; }
    [[ -x "$bin/sm100/$prog" ]] && { run $prog 100 b200 $eng "$out/o.txt"; expect "$name sm_100 b200 (default: the Hopper rule, inferred from a B200's recorded vectors) $eng (the h100's lines)" "$data/$name.h100.txt" "$out/o.txt"; }
    # (RE-RECORDED 2026-11-17: the sm_120 profiles sum by the Hopper rule by default, measured on an RTX PRO 6000 Blackwell Server Edition; it needed VGPU_TC_EXACT=published.)
    [[ -x "$bin/sm120/$prog" ]] && { run $prog 120 rtx-pro-6000-server $eng "$out/o.txt"; expect "$name sm_120 rtx-pro-6000-server (default: the Hopper rule, measured on the card) $eng (the h100's lines)" "$data/$name.h100.txt" "$out/o.txt"; }
  done
done
# Valpey et al.'s truncation inputs (table 3) and the order of the products: an RTX 3060's lines; the a100 profile prints them too.
for eng in sass ptx; do
  run valpey_probe 86 rtx3060 $eng "$out/o.txt"; expect "valpey_probe sm_86 rtx3060 $eng" "$data/valpey.rtx3060.txt" "$out/o.txt"
  [[ -x "$bin/sm80/valpey_probe" ]] && { run valpey_probe 80 a100 $eng "$out/o.txt"; expect "valpey_probe sm_80 a100 $eng (the RTX 3060's lines)" "$data/valpey.rtx3060.txt" "$out/o.txt"; }
done
# the switches reach the programs: the sequential sum is not the card's, and b200 with VGPU_TC_EXACT=0 (the way back to the earlier
# sequential results) is not Hopper's
for prog in fprev_probe tc_features; do
  name="${prog/_probe/}"; [[ $prog == tc_features ]] && name=tc_features
  run $prog 86 rtx3060 sass "$out/o.txt" VGPU_TC_EXACT=0
  if cmp -s "$data/$name.rtx3060.txt" "$out/o.txt"; then echo "FAIL $name: VGPU_TC_EXACT=0 prints the card's lines (the switch does not reach the program)"; fails=1; else echo "ok   $name VGPU_TC_EXACT=0 differs from the card's lines"; fi
  if [[ -x "$bin/sm100/$prog" ]]; then
    run $prog 100 b200 sass "$out/o.txt" VGPU_TC_EXACT=0
    if cmp -s "$data/$name.h100.txt" "$out/o.txt"; then echo "FAIL $name: b200 prints the Hopper lines with VGPU_TC_EXACT=0"; fails=1; else echo "ok   $name b200 with VGPU_TC_EXACT=0 is not the Hopper rule"; fi
  fi
done
# FPRev's non-tensor kernels do not depend on the matrix rule: the RTX 3060's lines for them are the same with the sequential sum
grep -v '^wmma' "$data/fprev.rtx3060.txt" > "$out/want.txt"
run fprev_probe 86 rtx3060 sass "$out/o.txt" VGPU_TC_EXACT=0; grep -v '^wmma' "$out/o.txt" > "$out/got.txt"
expect "fprev non-wmma kernels with VGPU_TC_EXACT=0" "$out/want.txt" "$out/got.txt"
# 3. The recorded vectors.
mism() { sed -n 's/.*mismatches=\([0-9]*\).*/\1/p' "$1" | tail -1; }
kv() {   # <sm> <profile> <engine> <file> [ENV=value]   prints the mismatch count of one vector file
  local a="$1" gpu="$2" eng="$3" f="$4"; shift 4
  local base; base="$(basename "$f" .txt)"; local card fmt o; IFS=. read -r card fmt o <<< "$base"
  local k=$(( ($(head -1 "$f" | wc -w) - 2) / 2 ))
  run khattak_vectors "$a" "$gpu" "$eng" "$out/kv.txt" "$@" "$fmt" "$k" "$o" "$f" --show 0
  mism "$out/kv.txt"
}
for eng in sass ptx; do
  for f in "$data"/A100.*.txt; do
    for pair in 86:rtx3060 80:a100; do
      a="${pair%%:*}"; gpu="${pair##*:}"; [[ -x "$bin/sm$a/khattak_vectors" ]] || continue
      m="$(kv "$a" "$gpu" $eng "$f")"; if [[ "$m" == 0 ]]; then echo "ok   $(basename "$f" .txt) on $gpu $eng: 0 mismatches"; else echo "FAIL $(basename "$f" .txt) on $gpu $eng: mismatches=${m:-?}"; fails=1; fi
    done
  done
  if [[ -x "$bin/sm90/khattak_vectors" ]]; then
    for f in "$data"/H100.*.txt; do
      m="$(kv 90 h100 $eng "$f")"; if [[ "$m" == 0 ]]; then echo "ok   $(basename "$f" .txt) on h100 $eng: 0 mismatches"; else echo "FAIL $(basename "$f" .txt) on h100 $eng: mismatches=${m:-?}"; fails=1; fi
      m="$(kv 86 rtx3060 $eng "$f")"; if [[ "$m" =~ ^[0-9]+$ ]] && (( m >= 16 )); then echo "ok   $(basename "$f" .txt) on rtx3060 $eng: $m mismatches (the Ampere rule is not Hopper's)"; else echo "FAIL $(basename "$f" .txt) on rtx3060 $eng: expected at least 16 mismatches, got ${m:-?}"; fails=1; fi
    done
    for f in "$data"/A100.fp16.fp32.txt "$data"/A100.bf16.fp32.txt; do
      m="$(kv 90 h100 $eng "$f")"; if [[ "$m" =~ ^[0-9]+$ ]] && (( m >= 1 )); then echo "ok   $(basename "$f" .txt) on h100 $eng: $m mismatches (the Hopper rule is not Ampere's)"; else echo "FAIL $(basename "$f" .txt) on h100 $eng: expected mismatches, got ${m:-?}"; fails=1; fi
    done
  fi
  if [[ -x "$bin/sm100/khattak_vectors" ]]; then
    for f in "$data"/B200.*.txt; do
      m="$(kv 100 b200 $eng "$f")"; if [[ "$m" == 0 ]]; then echo "ok   $(basename "$f" .txt) on b200 (default, the Hopper rule) $eng: 0 mismatches"; else echo "FAIL $(basename "$f" .txt) on b200 (default, the Hopper rule) $eng: mismatches=${m:-?}"; fails=1; fi
      [[ "$f" == */B200.fp16.fp16.txt ]] && continue   # the sequential sum is the B200's on 4,998 of its 5,000 binary16-accumulator vectors
      m="$(kv 100 b200 $eng "$f" VGPU_TC_EXACT=0)"; if [[ "$m" =~ ^[0-9]+$ ]] && (( m >= 16 )); then echo "ok   $(basename "$f" .txt) on b200 (VGPU_TC_EXACT=0) $eng: $m mismatches (sequential sum, not the B200's)"; else echo "FAIL $(basename "$f" .txt) on b200 (VGPU_TC_EXACT=0) $eng: expected at least 16 mismatches, got ${m:-?}"; fails=1; fi
    done
  fi
done
# 3b. The FP8 vectors (mma.sync m16n8k32, the vector in row 0 of A and column 0 of B).
fp8mism() {   # <sm> <profile> <engine> <file> [ENV=value]   the mismatch count of one FP8 vector file
  local a="$1" gpu="$2" eng="$3" f="$4"; shift 4
  local base; base="$(basename "$f" .txt)"; local card fmt o; IFS=. read -r card fmt o <<< "$base"
  run khattak_fp8_vectors "$a" "$gpu" "$eng" "$out/kv8.txt" "$@" "$fmt" "$o" "$f" --show 0
  mism "$out/kv8.txt"
}
fp8check() {   # <sm> <profile> <file glob> <what> <engines the sequential sum must fail on>
  local a="$1" gpu="$2" glob="$3" what="$4" negeng="$5"
  [[ -x "$bin/sm$a/khattak_fp8_vectors" ]] || { echo "skip fp8 $gpu: no sm_$a build"; return; }
  for eng in sass ptx; do
    for f in $glob; do
      m="$(fp8mism "$a" "$gpu" $eng "$f")"; if [[ "$m" == 0 ]]; then echo "ok   fp8 $(basename "$f" .txt) on $gpu $eng: 0 mismatches ($what)"; else echo "FAIL fp8 $(basename "$f" .txt) on $gpu $eng: mismatches=${m:-?} ($what)"; fails=1; fi
      [[ " $negeng " == *" $eng "* ]] || continue   # (on sm_90 and sm_100 the SASS engine runs the cubin's HMMA chain and FADD, whose sequential sum is close to the card's: the PTX engine tells the sums apart)
      m="$(fp8mism "$a" "$gpu" $eng "$f" VGPU_TC_EXACT=0)"; if [[ "$m" =~ ^[0-9]+$ ]] && (( m >= 1 )); then echo "ok   fp8 $(basename "$f" .txt) on $gpu $eng (VGPU_TC_EXACT=0): $m mismatches (the sequential sum is not the card's)"; else echo "FAIL fp8 $(basename "$f" .txt) on $gpu $eng (VGPU_TC_EXACT=0): expected mismatches, got ${m:-?}"; fails=1; fi
    done
  done
}
fp8check 89 l40s "$data/fp8/Ada.*.txt" "Ada's own sum: chunks of 16, cut 13 bits down, result cut to 13 bits" "sass ptx"
fp8check 90 h100 "$data/fp8/H100.*.txt" "ptxas lowers it to f16 and HMMA: the device's f16 rule" "ptx"
fp8check 100 b200 "$data/fp8/B200.*.txt" "ptxas lowers it to f16 and HMMA: the device's f16 rule" "ptx"
# An RTX PRO 6000 (sm_120): one chunk of 32 products and C cut 25 bits down, an f32 result cut toward zero, an f16 one rounded to nearest even (numerics.tensor_sum_fp8: sm120).
# 24 vectors a file, chosen from the 5,000 recorded on the card where the exact sum (the narrow-float rule, what VGPU_TC_EXACT=0 gives) is not its result; the f16 sample
# has too few of those (e4m3: 5) to promise the sequential sum fails it, so only the f32 files carry that negative check.
fp8check 120 rtx-pro-6000-server "$data/fp8/RTXPRO6000.*.fp32.txt" "sm_120: one chunk of 32, cut 25 bits down, result cut toward zero" "sass ptx"
fp8check 120 rtx-pro-6000-server "$data/fp8/RTXPRO6000.*.fp16.txt" "sm_120: one chunk of 32, cut 25 bits down, result rounded to nearest even" ""
# 3c. mma.m8n8k4 (Volta's f16 form) and the sparse forms (mma.sp): results of a Tesla T4 and an A10G (docs/numerics/m8n8k4-and-sparse.md). m8n8k4_vectors and
# sparse_vectors read inputs and the card's results; the simulator must give the same bits. The V100 files are the vectors Khattak and Mikaitis recorded on a V100.
#   m8n8k4.t4.fp32.txt, m8n8k4.t4.fp16.txt   800 inputs of ours each, a T4's results: a Turing m8n8k4 is one step of 4 products and C (Volta's rule), PTX engine on the t4 profile
#                                            (the sm_75 cubin holds HMMA.884, which the SASS engine does not decode)
#   V100.fp16.fp32.txt, V100.fp16.fp16.txt   24 recorded V100 vectors each, the same
#   m8n8k4.a10g.fp32.txt                     800 inputs, an A10G's results: ptxas's emulation (products added in order, C last), both engines
#   sparse/a10g.<mode>.txt                   300 inputs a mode, an A10G's results for mma.sp: the Ampere rule over the stored products, both engines
mk() {   # <sm> <program>: builds tools/tcpapers/<program>.cu for <sm> into $bin/sm<sm>/ (false when this toolkit cannot)
  local a="$1" prog="$2"
  [[ -x "$bin/sm$a/$prog" ]] && return 0
  mkdir -p "$bin/sm$a"
  nvcc -std=c++17 -O1 -arch=sm_$a -cudart shared -w $(shim_sanitizer_nvcc_flags "$shim") "$tool/$prog.cu" -o "$bin/sm$a/$prog" 2> "$out/b9.txt" \
    || { echo "SKIP $prog sm_$a: this toolkit does not build it ($(head -1 "$out/b9.txt"))"; rm -f "$bin/sm$a/$prog"; return 1; }
}
vec() {   # <program> <sm> <profile> <engine> <mode> <file> [ENV=value]   the mismatch count of one file
  local prog="$1" a="$2" gpu="$3" eng="$4" mode="$5" f="$6"; shift 6
  run "$prog" "$a" "$gpu" "$eng" "$out/v.txt" "$@" "$mode" "$f" --show 0
  mism "$out/v.txt"
}
vexpect() {   # <label> <want: 0 or ">=1"> <count>
  local ok=0
  if [[ "$2" == 0 ]]; then [[ "$3" == 0 ]] && ok=1; else [[ "$3" =~ ^[0-9]+$ ]] && (( $3 >= 1 )) && ok=1; fi
  if (( ok )); then echo "ok   $1: $3 mismatches"; else echo "FAIL $1: expected $2 mismatches, got ${3:-none}"; fails=1; fi
}
if mk 75 m8n8k4_vectors; then
  for o in fp32 fp16; do
    vexpect "m8n8k4 T4 $o results on the t4 profile (ptx)" 0 "$(vec m8n8k4_vectors 75 t4 ptx $o "$data/m8n8k4.t4.$o.txt")"
    vexpect "m8n8k4 recorded V100 $o vectors on the t4 profile (ptx)" 0 "$(vec m8n8k4_vectors 75 t4 ptx $o "$data/V100.fp16.$o.txt")"
  done
  vexpect "m8n8k4 T4 fp32 results with VGPU_TC_EXACT=0 (the sequential sum is not the card's)" ">=1" "$(vec m8n8k4_vectors 75 t4 ptx fp32 "$data/m8n8k4.t4.fp32.txt" VGPU_TC_EXACT=0)"
fi
if mk 86 m8n8k4_vectors; then
  for eng in sass ptx; do
    vexpect "m8n8k4 A10G fp32 results on the a10g profile ($eng)" 0 "$(vec m8n8k4_vectors 86 a10g $eng fp32 "$data/m8n8k4.a10g.fp32.txt")"
  done
  vexpect "m8n8k4 A10G fp32 results with VGPU_TC_EXACT=0 (ptx: the sequential sum is not the emulation's)" ">=1" "$(vec m8n8k4_vectors 86 a10g ptx fp32 "$data/m8n8k4.a10g.fp32.txt" VGPU_TC_EXACT=0)"
fi
if mk 86 sparse_vectors; then
  for f in "$data"/sparse/a10g.*.txt; do
    mode="$(basename "$f" .txt)"; mode="${mode#a10g.}"
    for eng in sass ptx; do
      vexpect "sparse $mode A10G results on the a10g profile ($eng)" 0 "$(vec sparse_vectors 86 a10g $eng "$mode" "$f")"
    done
    vexpect "sparse $mode with VGPU_TC_EXACT=0 (ptx: the sequential sum is not the card's)" ">=1" "$(vec sparse_vectors 86 a10g ptx "$mode" "$f" VGPU_TC_EXACT=0)"
  done
fi
# 4. Optionally the full sets.
if [[ -n "${VGPU_KHATTAK_VECTORS:-}" ]]; then
  for f in "$VGPU_KHATTAK_VECTORS"/*.e[45]m*.txt; do
    base="$(basename "$f" .txt)"; card="${base%%.*}"
    case $card in Ada) a=89; gpu=rtx6000-ada;; L40S) a=89; gpu=l40s;; H100) a=90; gpu=h100;; H200) a=90; gpu=h200;; B200) a=100; gpu=b200;; *) continue;; esac
    [[ "$card" == H* && "$base" == *.fp32 ]] && continue   # (recorded through wgmma with a zero accumulator: not mma.sync)
    [[ -x "$bin/sm$a/khattak_fp8_vectors" ]] || { echo "skip $base: no sm_$a build"; continue; }
    for eng in sass ptx; do
      m="$(fp8mism "$a" "$gpu" $eng "$f")"; if [[ "$m" == 0 ]]; then echo "ok   full $base on $gpu $eng: 0 mismatches"; else echo "FAIL full $base on $gpu $eng: mismatches=${m:-?}"; fails=1; fi
    done
  done
  for f in "$VGPU_KHATTAK_VECTORS"/*.fp16.f*.txt "$VGPU_KHATTAK_VECTORS"/*.bf16.*.txt "$VGPU_KHATTAK_VECTORS"/*.tf32.*.txt; do
    base="$(basename "$f" .txt)"; card="${base%%.*}"
    case $card in A100) a=80; gpu=a100;; A2) a=86; gpu=rtx3060;; Ada) a=89; gpu=rtx6000-ada;; L40S) a=89; gpu=l40s;; H100) a=90; gpu=h100;; H200) a=90; gpu=h200;; B200) a=100; gpu=b200;; *) continue;; esac
    [[ -x "$bin/sm$a/khattak_vectors" ]] || { echo "skip $base: no sm_$a build"; continue; }
    m="$(kv "$a" "$gpu" sass "$f")"; if [[ "$m" == 0 ]]; then echo "ok   full $base on $gpu: 0 mismatches"; else echo "FAIL full $base on $gpu: mismatches=${m:-?}"; fails=1; fi
  done
fi
(( fails == 0 )) && echo PASS || { echo FAIL; exit 1; }
