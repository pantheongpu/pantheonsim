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
if [ -z "${SKIP_FP8:-}" ]; then
if ! grep -rq SDPA_FWD_DESCALE_QDESC "$(dirname "$CUDNN_H")"; then
  st "no SDPA descriptor in image cudnn; trying wheel"
  (apt-get update -qq && apt-get install -y -qq python3-pip) > "$O/apt.log" 2>&1; (pip3 install --break-system-packages --target /tmp/wheels nvidia-cudnn-cu13==9.29.0.40 > "$O/pip.log" 2>&1) ; st "pip rc=$?"
  CUDNN_H="$(find /tmp/wheels -name cudnn.h | head -1)"; CUDNN_SO="$(find /tmp/wheels -name 'libcudnn.so*' | head -1)"
  [ -n "$CUDNN_SO" ] && ln -sf "$CUDNN_SO" "$(dirname "$CUDNN_SO")/libcudnn.so"
  echo "wheel cudnn_h=$CUDNN_H cudnn_so=$CUDNN_SO" >> "$O/steps.txt"
fi
nvcc -std=c++17 -cudart shared -arch=sm_100a -w -I"$(dirname "$CUDNN_H")" dnn_fp8_attention_probe.cu -o /tmp/fp8p -L"$(dirname "$CUDNN_SO")" -lcudnn > "$O/fp8-build.log" 2>&1; st "fp8 build rc=$?"
# (b) FP8 attention first: cheap and the main unknown. 2026-12-19 second session: PROBE_TIE (scale_S 100 tie rows with the card's denominator, and scale_S 1..10), not the sweep
mkdir -p "$O/fp8attn"
LD_LIBRARY_PATH="$(dirname "$CUDNN_SO")":${LD_LIBRARY_PATH:-} CUDNN_VER=1 PROBE_DUMP="$O/fp8attn" PROBE_TIE=1 timeout 900 /tmp/fp8p > "$O/fp8attn-probe.log" 2>&1; st "fp8 probe rc=$?"
rm -f "$O"/fp8attn/*.bin; (cd "$O/fp8attn" && cat fp8attn_*.txt | xz -9e > ../fp8attn_tie_dumps.txt.xz); st "fp8 dumps $(ls "$O"/fp8attn | wc -l) files"
fi
[ -n "${SKIP_SPLITK:-}" ] && { st DONE; touch "$O/DONE"; exit 0; }
# (a) split-K: survey lines of the chosen shapes, then scans with a at every slice start and end (+-1) and a = k-1, printed as runs "a b-first b-last count"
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
  L="$(awk -v i=$i -v o=$o -v m=$m -v n=$n -v k=$k -v ta=$ta -v tb=$tb '$1==i&&$2==o&&$3==m&&$4==n&&$5==k&&$6==ta&&$7==tb{print $11}' "$O/survey.txt")"
  awk -v k=$k -v L=$L 'BEGIN{ for(s=0;s*L<k;s++){ st=s*L; en=(s+1)*L; if(en>k)en=k; en--; v[st-1]=v[st]=v[st+1]=v[en-1]=v[en]=v[en+1]=1; if(k/L<=64) v[st+int(L/2)]=1 } v[k-1]=1; v[1000]=1; for(a in v) if((a+0)>=0&&(a+0)<k) print a+0 }' | sort -n > "$O/scan/alist_${i}_${o}_${m}x${n}x${k}_t${ta}${tb}.txt"
  f="$O/scan/${i}_${o}_${m}x${n}x${k}_t${ta}${tb}_runs.txt"
  timeout 900 /tmp/sp shape $i $o $m $n $k $ta $tb @"$O/scan/alist_${i}_${o}_${m}x${n}x${k}_t${ta}${tb}.txt" 0 $((k-1)) > "$f" 2>>"$O/scan/err.txt"
  st "scan $i $o $m $n $k L=$L a-values $(wc -l < "$O/scan/alist_${i}_${o}_${m}x${n}x${k}_t${ta}${tb}.txt") rows $(wc -l < "$f")"
done < "$O/shapes.txt"
(cd "$O/scan" && for f in *_runs.txt alist_*.txt; do xz -9e "$f"; done)
du -sh "$O"; st DONE; touch "$O/DONE"
