#!/usr/bin/env bash
# The plain e4m3 / e5m2 mma.sync m16n8k32 of a B200, held to the vectors a B200 of ours recorded on 2026-12-17 (RunPod secure pod, driver 595.112.07, nvcc 13.0.48;
# tools/tcpapers/fp8-card-run.sh; nvidia/tests/data/tcpapers/fp8-card/b200.mma.<fmt>.<acc>.txt.gz, 5,000 vectors a file, nonzero C three times in four),
# through a real mma.sync on the b200 profile, SASS engine (ptxas's two HMMA and FADD) and PTX engine. Same program and rule as run_fp8_h100_card.sh.
#   * the f32-accumulator files (numerics.tensor_sum_fp8: via_f16) must match bit for bit: 0 mismatches of 5,000, both engines. Before these vectors the form on
#     sm_100 rested on vectors recorded by others (Khattak and Mikaitis) and the SASS; the Python port (tools/tcpapers/khattak_fp8_model.py, model via_f16)
#     reproduces both f32 files 5000/5000 and the finite f16 vectors of the f16 files (e4m3 2720/2720, e5m2 1164/1164), as on the H100.
#   * the f16-accumulator files are REPORTED, not enforced: the card gives a NaN where the sum of the two f16 HMMA halves overflows to opposite infinities, and the
#     Python port skips non-finite vectors.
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
out="$(mktemp -d "${TMPDIR:-/tmp}/vgpu_fp8_b200_card.XXXXXX")"
trap 'rm -rf "$out"' EXIT
if ! nvcc -std=c++17 -O1 -arch=sm_100 -cudart shared -w $(shim_sanitizer_nvcc_flags "$shim") "$src" -o "$out/prog" 2> "$out/b.txt"; then
  echo "SKIP: this toolkit does not build the FP8 program for sm_100 ($(head -1 "$out/b.txt"))"; exit 0
fi
if ! require_shim_libs "$shim" "$out/prog"; then exit 0; fi

fail=0
mism() {   # <engine: 1 SASS, 0 PTX> <fmt> <acc> <file>   the mismatch count of one file
  VGPU_QUIET=1 VGPU_GPU=nvidia/b200 VGPU_SASS="$1" LD_LIBRARY_PATH="$shim" "$out/prog" "$2" "$3" "$4" --show 0 2>&1 | sed -n 's/.*mismatches=\([0-9]*\)$/\1/p'
}
for fmt in e4m3 e5m2; do
  for acc in fp32 fp16; do
    f="$out/b200.mma.$fmt.$acc.txt"
    gzip -dc "$data/b200.mma.$fmt.$acc.txt.gz" > "$f" || { echo "FAIL: cannot read b200.mma.$fmt.$acc.txt.gz"; fail=1; continue; }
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
