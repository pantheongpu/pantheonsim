#!/usr/bin/env bash
# The plain e4m3 / e5m2 mma.sync m16n8k32 of an H100, held to the vectors an H100 80GB HBM3 of ours recorded on 2026-12-15 (Lambda, driver 570.148.08, nvcc 13.0.88;
# tools/tcpapers/fp8-card-run.sh; nvidia/tests/data/tcpapers/fp8-card/h100.mma.<fmt>.<acc>.txt.gz, 5,000 vectors a file, nonzero C three times in four),
# through a real mma.sync on the h100 profile, SASS engine (ptxas's two HMMA and FADD) and PTX engine.
#   * the f32-accumulator files (numerics.tensor_sum_fp8: via_f16) must match bit for bit: 0 mismatches of 5,000, both engines. Until these vectors the f32
#     form on sm_90 was inferred from B200 data and the SASS only (docs/numerics/fp8-vectors.md); a Python port of the rule reproduces all four files' f32 vectors.
#   * the f16-accumulator files are REPORTED, not enforced: the card gives a NaN where the sum of the two f16 HMMA halves overflows to opposite infinities (144 e4m3 and
#     344 e5m2 vectors), and whether the simulator does is not known (the Python port skips non-finite vectors). docs/accuracy/followups-h100-native-checks.md has the count to beat.
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
data="$root/nvidia/tests/data/tcpapers/fp8-card"
src="$root/tools/tcpapers/khattak_fp8_vectors.cu"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
if ! command -v nvcc >/dev/null 2>&1; then echo "SKIP: nvcc not found (e2e needs the CUDA toolkit to compile the app)"; exit 0; fi
if ! command -v gzip >/dev/null 2>&1; then echo "SKIP: gzip not found"; exit 0; fi
shopt -s nullglob
cudart_libs=("$shim"/libcudart.so.[0-9]*)
shopt -u nullglob
if (( ${#cudart_libs[@]} == 0 )); then
  echo "SKIP: libvgpucudart not built (CUDA ABI headers absent at build time)"; exit 0
fi
out="$(mktemp -d "${TMPDIR:-/tmp}/vgpu_fp8_h100_card.XXXXXX")"
trap 'rm -rf "$out"' EXIT
if ! nvcc -std=c++17 -O1 -arch=sm_90 -cudart shared -w $(shim_sanitizer_nvcc_flags "$shim") "$src" -o "$out/prog" 2> "$out/b.txt"; then
  echo "SKIP: this toolkit does not build the FP8 program for sm_90 ($(head -1 "$out/b.txt"))"; exit 0
fi
if ! require_shim_libs "$shim" "$out/prog"; then exit 0; fi

fail=0
mism() {   # <engine: 1 SASS, 0 PTX> <fmt> <acc> <file>   the mismatch count of one file
  VGPU_QUIET=1 VGPU_GPU=nvidia/h100 VGPU_SASS="$1" LD_LIBRARY_PATH="$shim" "$out/prog" "$2" "$3" "$4" --show 0 2>&1 | sed -n 's/.*mismatches=\([0-9]*\)$/\1/p'
}
for fmt in e4m3 e5m2; do
  for acc in fp32 fp16; do
    f="$out/h100.mma.$fmt.$acc.txt"
    gzip -dc "$data/h100.mma.$fmt.$acc.txt.gz" > "$f" || { echo "FAIL: cannot read h100.mma.$fmt.$acc.txt.gz"; fail=1; continue; }
    for eng in 1 0; do
      name=$([[ $eng == 1 ]] && echo sass || echo ptx)
      m="$(mism $eng $fmt $acc "$f")"
      if [[ "$acc" == fp32 ]]; then
        if [[ "$m" == 0 ]]; then echo "ok   mma.sync $fmt $acc $name: 0 of 5000 mismatches"; else echo "FAIL mma.sync $fmt $acc $name: mismatches=${m:-none}"; fail=1; fi
      else
        echo "info mma.sync $fmt $acc $name: mismatches=${m:-none} of 5000 (reported, not enforced)"
      fi
    done
  done
done
(( fail == 0 )) && echo PASS
exit $fail
