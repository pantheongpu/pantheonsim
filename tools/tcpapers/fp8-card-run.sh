#!/usr/bin/env bash
# Records the FP8 (e4m3, e5m2) tensor-core sums of the card in this machine, for docs/matrix-numerics.md. Needs an NVIDIA card of sm_89 or newer, nvcc,
# python3 and this repository; makes no cloud call. Copy <out-dir> back.
#
#   tools/tcpapers/fp8-card-run.sh <out-dir> [<khattak vectors dir>]
#
# <out-dir>/mma.<fmt>.<out>.txt     5,000 vectors each of mma.sync m16n8k32 (fmt e4m3 e5m2, accumulator fp32 fp16): inputs from fp8_gen_inputs.py, d = the card's
# <out-dir>/wgmma.<fmt>.fp32.txt    (sm_90a only) the same through wgmma m64n8k32 with a zero accumulator
# <out-dir>/replay.txt              with a vectors dir (tools/tcpapers/khattak-fetch.sh <x>, then <x>/vectors): the paper's e4m3 / e5m2 files through the
#                                   card, one line a file with its mismatch count (mma.sync, and wgmma for H100 and H200 files on sm_90a)
# <out-dir>/gpu.txt                 the card, driver, toolkit, date
# Fit a rule to a file with tools/tcpapers/fit_fp8.py (python3 -I).
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
out="$(mkdir -p "${1:?usage: $0 <out-dir> [vectors dir]}" && cd "$1" && pwd)"
vec="${2:-}"
command -v nvidia-smi > /dev/null && nvidia-smi -L > /dev/null 2>&1 || { echo "no card"; exit 1; }
nvcc_bin="${NVCC:-$(command -v nvcc || ls /usr/local/cuda*/bin/nvcc 2>/dev/null | tail -1)}"
[[ -n "$nvcc_bin" ]] || { echo "no nvcc"; exit 1; }
cuda_root="$(dirname "$(dirname "$(readlink -f "$nvcc_bin")")")"
export LD_LIBRARY_PATH="$cuda_root/lib64:${LD_LIBRARY_PATH:-}"
cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')"
{ nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader | head -1; "$nvcc_bin" --version | tail -2; date -u +%Y-%m-%d; } > "$out/gpu.txt"
cat "$out/gpu.txt"
t="$root/tools/tcpapers"
"$nvcc_bin" -std=c++17 -O1 -arch="sm_$cap" -cudart shared -w "$t/khattak_fp8_vectors.cu" -o "$out/fp8_mma" || exit 1
gen() { python3 -I "$t/fp8_gen_inputs.py" "$@"; }
for fmt in e4m3 e5m2; do
  gen $fmt 5000 20261208 > "$out/in.$fmt.txt"
  for o in fp32 fp16; do
    "$out/fp8_mma" $fmt $o "$out/in.$fmt.txt" --record > "$out/mma.$fmt.$o.txt"; echo "mma $fmt $o rc=$? $(wc -l < "$out/mma.$fmt.$o.txt") lines"
  done
done
wg=0
if (( cap == 90 )) && "$nvcc_bin" -std=c++17 -O1 -gencode "arch=compute_90a,code=sm_90a" -cudart shared -w "$t/khattak_fp8_wgmma_vectors.cu" -o "$out/fp8_wgmma"; then
  wg=1
  for fmt in e4m3 e5m2; do
    gen $fmt 5000 20261209 --zero-c > "$out/in.wgmma.$fmt.txt"
    "$out/fp8_wgmma" $fmt "$out/in.wgmma.$fmt.txt" --record > "$out/wgmma.$fmt.fp32.txt"; echo "wgmma $fmt rc=$? $(wc -l < "$out/wgmma.$fmt.fp32.txt") lines"
  done
fi
if [[ -n "$vec" ]]; then
  : > "$out/replay.txt"
  for f in "$vec"/*.e4m3.*.txt "$vec"/*.e5m2.*.txt; do
    [[ -f "$f" ]] || continue
    IFS=. read -r card fmt o < <(basename "$f" .txt)
    zc=(); [[ "$card" == H100 || "$card" == H200 ]] && zc=(--zero-c)
    echo "mma   $(basename "$f" .txt) ${zc[*]:-} $("$out/fp8_mma" "$fmt" "$o" "$f" --show 0 ${zc[@]+"${zc[@]}"} | tail -1)" | tee -a "$out/replay.txt"
    if (( wg )) && [[ "$o" == fp32 && ( "$card" == H100 || "$card" == H200 ) ]]; then echo "wgmma $(basename "$f" .txt) $("$out/fp8_wgmma" "$fmt" "$f" --show 0 | tail -1)" | tee -a "$out/replay.txt"; fi
  done
fi
echo "done: $out"
