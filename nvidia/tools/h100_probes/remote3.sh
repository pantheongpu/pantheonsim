#!/usr/bin/env bash
# Runs ON a rented H100 (Lambda, driver 570.x) from the repository root; re-runs only the dnn_attention check after the sink-backward workspace fix (#733, #664).
#   nvidia/tools/h100_probes/remote3.sh <out-dir>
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
# (b) only: dnn_attention, plain and with cuDNN's error log
e2e=nvidia/tests/e2e; A=sm_90a

nvcc -std=c++17 -cudart shared -arch=$A -w -I"$cudnn_inc" -I"$fe" $e2e/dnn_attention.cpp -o /tmp/dna -L"$cudnn_lib" -lcudnn -ldl -lcuda > "$O/dnn_attention-build.log" 2>&1
LD_LIBRARY_PATH="$cudnn_lib:${LD_LIBRARY_PATH:-}" timeout 600 /tmp/dna > "$O/dnn_attention.txt" 2>&1; st "dnn_attention plain rc=$?"
CUDNN_LOGERR_DBG=1 CUDNN_LOGWARN_DBG=1 CUDNN_LOGDEST_DBG=stderr LD_LIBRARY_PATH="$cudnn_lib:${LD_LIBRARY_PATH:-}" timeout 600 /tmp/dna > "$O/dnn_attention_log.out" 2> "$O/dnn_attention_log.err"; st "dnn_attention logged rc=$?"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader >> "$O/nvidia-smi.txt"
gzip -f "$O/dnn_attention_log.err"
touch "$O/DONE"; st done
