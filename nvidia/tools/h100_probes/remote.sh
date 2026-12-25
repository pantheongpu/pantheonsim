#!/usr/bin/env bash
# Runs ON a rented H100 (Lambda, driver 570.x older than CUDA 13.0) from the repository root; every raw log goes to <out>.
#   nvidia/tools/h100_probes/remote.sh <out-dir>
# 1 toolkit + cuda-compat-13-0 on the loader path, 2 the standard card session (card-session-remote.sh h100: every native check, the
# 13 fp8 attention dumps, lt_blockscaled n=3 status, the sink backward status), 3 the row-wise cuBLASLt sweep, 4 the FP8 attention
# sweep (PROBE_SWEEP), 5 lowprec-lt and lowprec-sparselt under gdb, 6 mma_forms hashes of all forms.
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
$S apt-get install -y -qq cuda-compat-13-0 gdb > "$O/apt-compat.log" 2>&1
echo /usr/local/cuda-13.0/compat | $S tee /etc/ld.so.conf.d/00-cuda-compat.conf >/dev/null; $S ldconfig
export VGPU_SESSION_CUDA=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$PATH
nvidia-smi > "$O/nvidia-smi.txt" 2>&1; nvcc --version > "$O/nvcc.txt" 2>&1; st "toolkit ready"
mkdir -p "$O/session"; timeout 1800 nvidia/tools/card-session-remote.sh h100 "$O/session" > "$O/session.log" 2>&1; st "session rc=$?"
wd="$(cat "$O/session/wheel-dirs.txt" 2>/dev/null)"
cublas_lib="$(echo "$wd" | sed -n 's/^cublas_lib=//p')"; cudnn_lib="$(echo "$wd" | sed -n 's/^cudnn_lib=//p')"; cudnn_inc="$(echo "$wd" | sed -n 's/^cudnn_inc=//p')"
sparselt_lib="$(echo "$wd" | sed -n 's/^sparselt_lib=//p')"; sparselt_inc="$(echo "$wd" | sed -n 's/^sparselt_inc=//p')"
e2e=nvidia/tests/e2e
export LD_LIBRARY_PATH="${cublas_lib:+$cublas_lib:}/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}"
# 3 row-wise sweep
nvcc -std=c++17 -arch=sm_90a -w nvidia/tools/h100_probes/lt_rowwise_sweep.cu -o /tmp/rw ${cublas_lib:+-L$cublas_lib} -lcublasLt > "$O/rowwise-build.log" 2>&1
timeout 300 /tmp/rw > "$O/lt_rowwise_sweep.txt" 2>&1; st "rowwise rc=$?"
# 4 fp8 attention sweep
mkdir -p "$O/fp8sweep"
nvcc -std=c++17 -cudart shared -arch=sm_90a -w -I"$cudnn_inc" $e2e/dnn_fp8_attention_probe.cu -o /tmp/fp8p -L"$cudnn_lib" -lcudnn > "$O/fp8sweep-build.log" 2>&1
PROBE_SWEEP=1 PROBE_DUMP="$O/fp8sweep" LD_LIBRARY_PATH="$cudnn_lib:$LD_LIBRARY_PATH" timeout 600 /tmp/fp8p > "$O/fp8sweep.log" 2>&1; st "fp8sweep rc=$?"
# 5 gdb backtraces: compile with -g, run the groups that aborted
nvcc -std=c++17 -cudart shared -arch=sm_90a -w -g -Xcompiler -rdynamic $e2e/lowprec_lt.cu -o /tmp/llt ${cublas_lib:+-L$cublas_lib} -lcublasLt > "$O/gdb-build-lt.log" 2>&1
nvcc -std=c++17 -cudart shared -arch=sm_90a -w -g -Xcompiler -rdynamic -I"$sparselt_inc" -Invidia/include $e2e/lowprec_sparselt.cpp -o /tmp/lsp -L"$sparselt_lib" -lcusparseLt > "$O/gdb-build-sp.log" 2>&1
timeout 300 gdb -batch -ex run -ex bt -ex "info sharedlibrary" --args /tmp/llt > "$O/gdb-lowprec-lt.txt" 2>&1; st "gdb lt rc=$?"
LD_LIBRARY_PATH="$sparselt_lib:$LD_LIBRARY_PATH" timeout 300 gdb -batch -ex run -ex bt --args /tmp/lsp > "$O/gdb-lowprec-sparselt.txt" 2>&1; st "gdb sparselt rc=$?"
timeout 300 /tmp/llt --group scalemix > "$O/lowprec-lt-scalemix.out" 2> "$O/lowprec-lt-scalemix.err"; st "lt scalemix plain rc=$?"
LD_LIBRARY_PATH="$sparselt_lib:$LD_LIBRARY_PATH" timeout 300 /tmp/lsp --group alphabeta > "$O/lowprec-sparselt-alphabeta.out" 2> "$O/lowprec-sparselt-alphabeta.err"; st "sparselt alphabeta plain rc=$?"
# 6 every mma form's hash
nvcc -std=c++17 -O1 -cudart shared -arch=sm_90a -w $e2e/mma_forms.cu -o /tmp/mf > "$O/mma-build.log" 2>&1
MMA_FORMS_RECORD=1 /tmp/mf > "$O/mma_forms_hashes.txt" 2>&1; st "mma_forms hashes rc=$? $(grep -c . "$O/mma_forms_hashes.txt") lines"
touch "$O/DONE"; st done
