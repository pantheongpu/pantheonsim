#!/usr/bin/env bash
# One Ollama run under the shims (section 29). usage: run_ollama.sh <tag> [VAR=value ...]   (the variables go to `ollama serve` and so to its runner)
# Prints "<tag> wall=<seconds of the generate call> reply=<text>"; the runner's host_gpu summary lines go to $OUT/<tag>.log.
# Needs: Ollama 0.40.16 unpacked in $OL (bin/ollama), the model smollm2:135m in $OLLAMA_MODELS, the engine built in $BUILD.
set -uo pipefail
tag=$1; shift
OL=${OL:-$HOME/ent-altcost/ollama}
BUILD=${BUILD:-$HOME/ent-altcost/engine/build}
OUT=${OUT:-$HOME/ent-altcost/ollama-runs}
mkdir -p "$OUT"
shim=$BUILD/shim
major=$(ls "$shim"/libcudart.so.[0-9]* | head -1 | sed 's/.*\.so\.//')
preload="$shim/libcuda.so.1:$shim/libcudart.so.$major:$shim/libcublas.so.$major:$shim/libcublasLt.so.$major"
port=$((20000 + RANDOM % 20000))
export OLLAMA_MODELS=${OLLAMA_MODELS:-$HOME/ent-altcost/models}
env OLLAMA_HOST=127.0.0.1:$port OLLAMA_DEBUG=1 LD_PRELOAD="$preload" LD_LIBRARY_PATH="$shim" VGPU_GPU=nvidia/a10g VGPU_QUIET=1 \
    VGPU_TELEMETRY_PATH=$OUT/$tag.run VGPU_STATE_DIR=$OUT/$tag.state "$@" "$OL/bin/ollama" serve > "$OUT/$tag.log" 2>&1 &
pid=$!
for _ in $(seq 150); do curl -s -m 2 "http://127.0.0.1:$port/api/version" > /dev/null && break; sleep 0.2; done
t0=$(date +%s.%N)
reply=$(curl -s -m 1800 "http://127.0.0.1:$port/api/generate" -d '{"model":"smollm2:135m","prompt":"The capital of France is","stream":false,"options":{"num_predict":3,"temperature":0,"seed":1}}' |
  python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("response") if "response" in d else "ERROR: " + d.get("error", "?"))')
t1=$(date +%s.%N)
kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
echo "$tag wall=$(echo "$t1 - $t0" | bc) reply='$reply'" | tee -a "$OUT/results.txt"
grep -h "host_gpu_turbo:\|host_gpu_side\|host_gpu_streak\|host_gpu_fit:\|pushed\|pulled" "$OUT/$tag.log" | tail -5 >> "$OUT/$tag.summary" 2>/dev/null
