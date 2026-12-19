#!/usr/bin/env bash
# Runs ON the rented B200 (nvidia/cuda:13.0.0-cudnn-devel-ubuntu24.04). usage: remote.sh <jobdir> <outdir>
set -uo pipefail
J="$1"; O="$2"; mkdir -p "$O"; cd "$J"
st() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$O/steps.txt"; }
st start
nvidia-smi > "$O/nvidia-smi.txt" 2>&1; nvcc --version > "$O/nvcc.txt" 2>&1
CUDNN_H="$(find /usr -name cudnn.h 2>/dev/null | head -1)"; CUDNN_SO="$(find /usr -name 'libcudnn.so' 2>/dev/null | head -1)"
echo "cudnn_h=$CUDNN_H cudnn_so=$CUDNN_SO" >> "$O/steps.txt"
nvcc -std=c++17 -arch=sm_100a -w split_probe.cu -o /tmp/sp -lcublas > "$O/splitk-build.log" 2>&1; st "splitk build rc=$?"
if ! grep -rq SDPA_FWD_DESCALE_QDESC "$(dirname "$CUDNN_H")"; then
  st "no SDPA descriptor in image cudnn; trying wheel"
  (apt-get update -qq && apt-get install -y -qq python3-pip) > "$O/apt.log" 2>&1; (pip3 install --break-system-packages --target /tmp/wheels nvidia-cudnn-cu13 > "$O/pip.log" 2>&1) ; st "pip rc=$?"
  CUDNN_H="$(find /tmp/wheels -name cudnn.h | head -1)"; CUDNN_SO="$(find /tmp/wheels -name 'libcudnn.so*' | head -1)"
  [ -n "$CUDNN_SO" ] && ln -sf "$CUDNN_SO" "$(dirname "$CUDNN_SO")/libcudnn.so"
  echo "wheel cudnn_h=$CUDNN_H cudnn_so=$CUDNN_SO" >> "$O/steps.txt"
fi
nvcc -std=c++17 -cudart shared -arch=sm_100a -w -I"$(dirname "$CUDNN_H")" dnn_fp8_attention_probe.cu -o /tmp/fp8p -L"$(dirname "$CUDNN_SO")" -lcudnn > "$O/fp8-build.log" 2>&1; st "fp8 build rc=$?"
# (b) FP8 attention first: cheap and the main unknown
mkdir -p "$O/fp8attn"
LD_LIBRARY_PATH="$(dirname "$CUDNN_SO")":${LD_LIBRARY_PATH:-} CUDNN_VER=1 PROBE_DUMP="$O/fp8attn" PROBE_SWEEP=1 PROBE_SS=1 timeout 600 /tmp/fp8p > "$O/fp8attn-probe.log" 2>&1; st "fp8 probe rc=$?"
[ -n "${SKIP_SPLITK:-}" ] && { st DONE; touch "$O/DONE"; exit 0; }
# (a) split-K: survey lines of the chosen shapes, then the raw scans
export PROBE_CHUNK=16 PROBE_CHUNK_TF32=8
cat > "$O/shapes.txt" <<'S'
f16 f32 64 128 16384 0 1
bf16 f32 64 64 16384 0 1
tf32 f32 256 256 4096 0 1
f16 f32 1024 1024 16384 0 1
f16 f32 128 512 16384 0 1
bf16 f32 2048 64 16384 0 1
tf32 f32 128 64 8192 0 0
S
while read i o m n k ta tb; do echo "$i $o $m $n $k $ta $tb 1 0"; done < "$O/shapes.txt" | timeout 900 /tmp/sp survey > "$O/survey.txt" 2>&1; st "survey rc=$?"
mkdir -p "$O/scan"
while read i o m n k ta tb; do
  for a in 0 1000 8191 $((k-1)); do
    timeout 600 /tmp/sp shape $i $o $m $n $k $ta $tb $a 0 $((k-1)) > "$O/scan/${i}_${o}_${m}x${n}x${k}_t${ta}${tb}_a${a}.txt" 2>>"$O/scan/err.txt"
  done
  st "scan $i $o $m $n $k done"
done < "$O/shapes.txt"
(cd "$O/scan" && for f in *.txt; do [ "$f" = err.txt ] || xz -9e "$f"; done)
du -sh "$O"; st DONE; touch "$O/DONE"
