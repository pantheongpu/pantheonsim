#!/usr/bin/env bash
# Runs ON a rented H100 (Lambda, driver 570.x) from the repository root; the three open probes of docs/accuracy/followups-h100-native-checks.md (#733, #664), every raw log to <out>.
#   nvidia/tools/h100_probes/remote2.sh <out-dir>
# (a) lt_paths and the 324-cell FP8-output sweep (lt_fp8d_sweep.cu); (b) dnn_attention with cuDNN's own error log; (c) the FP8 attention probe, fixed and sweep.
set -uo pipefail
O="$(mkdir -p "$1" && cd "$1" && pwd)"; root="$(cd "$(dirname "$0")/../../.." && pwd)"; cd "$root"
st() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$O/steps.txt"; }
st start
export DEBIAN_FRONTEND=noninteractive
S=""; [[ $(id -u) != 0 ]] && S=sudo
if ! ls /usr/local/cuda-13.0/bin/nvcc >/dev/null 2>&1; then
  if ! apt-cache policy cuda-toolkit-13-0 2>/dev/null | grep -q Candidate:.*[0-9]; then
    . /etc/os-release; r="ubuntu${VERSION_ID//./}"
    wget -q "https://developer.download.nvidia.com/compute/cuda/repos/$r/x86_64/cuda-keyring_1.1-1_all.deb" -O /tmp/k.deb && $S dpkg -i /tmp/k.deb
  fi
  $S apt-get update -qq > "$O/apt-update.log" 2>&1
  $S apt-get install -y -qq cuda-toolkit-13-0 > "$O/apt-toolkit.log" 2>&1
fi
$S apt-get install -y -qq cuda-compat-13-0 > "$O/apt-compat.log" 2>&1
echo /usr/local/cuda-13.0/compat | $S tee /etc/ld.so.conf.d/00-cuda-compat.conf >/dev/null; $S ldconfig
export PATH=/usr/local/cuda-13.0/bin:$PATH
nvidia-smi > "$O/nvidia-smi.txt" 2>&1; nvcc --version > "$O/nvcc.txt" 2>&1; st "toolkit ready"
wheels=/tmp/wheels
python3 -m pip install -q --target "$wheels" nvidia-cudnn-cu13 > "$O/pip.log" 2>&1 &
python3 -m pip install -q --target "$wheels/cublas133" "nvidia-cublas==13.3.*" >> "$O/pip.log" 2>&1 &
wait; st "pip done"
findlib() { find "$wheels" -name "$1" 2>/dev/null | head -1; }
cudnn_lib="$(dirname "$(findlib 'libcudnn.so.9')")"; cudnn_inc="$(dirname "$(findlib 'cudnn.h')")"
cublas_lib="$(dirname "$(find "$wheels/cublas133" -name 'libcublasLt.so.13' | head -1)")"
for d in "$cudnn_lib" "$cublas_lib"; do for f in "$d"/lib*.so.[0-9]*; do b="${f##*/}"; base="${b%%.so.*}"; [[ -e "$d/$base.so" ]] || ln -s "$b" "$d/$base.so" 2>/dev/null; done; done
echo "cudnn_lib=$cudnn_lib cudnn_inc=$cudnn_inc cublas_lib=$cublas_lib" > "$O/wheel-dirs.txt"
fe="$(nvidia/tests/e2e/fetch_cudnn_frontend.sh 2>"$O/fetch-frontend.log")"; echo "fe=$fe" >> "$O/wheel-dirs.txt"
e2e=nvidia/tests/e2e; A=sm_90a
# (a)
nvcc -std=c++17 -O1 -cudart shared -arch=$A -w --expt-relaxed-constexpr -I$e2e -Invidia/include $e2e/lt_paths.cu -o /tmp/ltp -lcuda -L"$cublas_lib" -lcublasLt > "$O/lt_paths-build.log" 2>&1
LD_LIBRARY_PATH="$cublas_lib:/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}" timeout 300 /tmp/ltp > "$O/lt_paths.txt" 2>&1; st "lt_paths rc=$?"
nvcc -std=c++17 -arch=$A -w nvidia/tools/h100_probes/lt_fp8d_sweep.cu -o /tmp/f8d -L"$cublas_lib" -lcublasLt > "$O/fp8d-build.log" 2>&1
LD_LIBRARY_PATH="$cublas_lib:/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}" timeout 300 /tmp/f8d > "$O/lt_fp8d_sweep.txt" 2>&1; st "fp8d sweep rc=$? $(tail -n 1 "$O/lt_fp8d_sweep.txt")"
# (b)
nvcc -std=c++17 -cudart shared -arch=$A -w -I"$cudnn_inc" -I"$fe" $e2e/dnn_attention.cpp -o /tmp/dna -L"$cudnn_lib" -lcudnn -ldl -lcuda > "$O/dnn_attention-build.log" 2>&1
LD_LIBRARY_PATH="$cudnn_lib:${LD_LIBRARY_PATH:-}" timeout 600 /tmp/dna > "$O/dnn_attention.txt" 2>&1; st "dnn_attention plain rc=$?"
CUDNN_LOGERR_DBG=1 CUDNN_LOGWARN_DBG=1 CUDNN_LOGDEST_DBG=stderr LD_LIBRARY_PATH="$cudnn_lib:${LD_LIBRARY_PATH:-}" timeout 600 /tmp/dna > "$O/dnn_attention_log.out" 2> "$O/dnn_attention_log.err"; st "dnn_attention logged rc=$?"
CUDNN_LOGINFO_DBG=1 CUDNN_LOGDEST_DBG=stderr LD_LIBRARY_PATH="$cudnn_lib:${LD_LIBRARY_PATH:-}" timeout 900 /tmp/dna > "$O/dnn_attention_info.out" 2> "$O/dnn_attention_info.err"; st "dnn_attention info rc=$?"; tail -n 600 "$O/dnn_attention_info.err" > "$O/dnn_attention_info_tail.err"; rm -f "$O/dnn_attention_info.err"
# (c)
nvcc -std=c++17 -cudart shared -arch=$A -w -I"$cudnn_inc" $e2e/dnn_fp8_attention_probe.cu -o /tmp/fp8p -L"$cudnn_lib" -lcudnn > "$O/fp8p-build.log" 2>&1
mkdir -p "$O/fp8attn" "$O/fp8sweep"
PROBE_DUMP="$O/fp8attn" LD_LIBRARY_PATH="$cudnn_lib:${LD_LIBRARY_PATH:-}" timeout 300 /tmp/fp8p > "$O/fp8attn-probe.log" 2>&1; st "fp8 probe rc=$?"
PROBE_SWEEP=1 PROBE_DUMP="$O/fp8sweep" LD_LIBRARY_PATH="$cudnn_lib:${LD_LIBRARY_PATH:-}" timeout 600 /tmp/fp8p > "$O/fp8sweep.log" 2>&1; st "fp8 sweep rc=$?"
nvidia-smi --query-gpu=name,driver_version,uuid --format=csv,noheader | sed 's/GPU-.*//' >> "$O/nvidia-smi.txt"
touch "$O/DONE"; st done
