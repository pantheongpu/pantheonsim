#!/usr/bin/env bash
# Round 36 part A7 (docs/addmm-r36.md, patch 0189): a program may set variables at any time after turbo has begun to start the card's driver. Before the patch the driver's
# own C library read the program's array of variables after setenv had freed it, and the process died in getenv. Needs a card, a CUDA PyTorch and a turbo licence
# (VGPU_TEST_PYTHON, VGPU_ENTERPRISE_LICENSE, VGPU_TEST_VGPU, as run_host_gpu_r36_train_card.sh), and SKIPs without. VGPU_TEST_RUNS (10): runs. VGPU_TEST_SETENV=thread:
# another thread sets variables without a pause as well; CUDA programs on the card alone die of that too now and then (getenv takes no lock), so it is a measurement, not a pass.
set -uo pipefail
unset LD_LIBRARY_PATH   # (another cuDNN on it would mix with PyTorch's own, natively too; vgpu-enterprise run puts the simulator there)
here="$(cd "$(dirname "$0")" && pwd)"; root="$(cd "$here/../../.." && pwd)"
command -v nvidia-smi >/dev/null 2>&1 || { echo "SKIP: no nvidia-smi: no GPU on this machine"; exit 0; }
name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
[[ -n "$name" ]] || { echo "SKIP: nvidia-smi reports no GPU"; exit 0; }
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/$(echo "$name" | tr 'A-Z' 'a-z' | sed -e 's/^nvidia //' -e 's/^geforce //' -e 's/ //g')}"
[[ -f "$root/nvidia/profiles/${profile#nvidia/}.yaml" ]] || { echo "SKIP: no simulator profile for the card ($name -> $profile)"; exit 0; }
py="${VGPU_TEST_PYTHON:-python3}"
"$py" -c 'import sys, torch; sys.exit(0 if torch.version.cuda else 1)' 2>/dev/null || { echo "SKIP: no CUDA PyTorch ($py; VGPU_TEST_PYTHON)"; exit 0; }
[[ -f "${VGPU_ENTERPRISE_LICENSE:-}" ]] || { echo "SKIP: no turbo licence (VGPU_ENTERPRISE_LICENSE)"; exit 0; }
ent="${VGPU_TEST_VGPU:-${VGPU_BUILD_DIR:-$root/build}/../vgpu-enterprise}"
[[ -x "$ent" ]] || { echo "SKIP: no vgpu-enterprise (VGPU_TEST_VGPU)"; exit 0; }
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-r36-setenv.XXXXXX")"; trap 'rm -rf "$work"' EXIT
n=${VGPU_TEST_RUNS:-10} bad=0 card=0
ulimit -c 0
for ((i = 0; i < n; ++i)); do
  env VGPU_HOST_GPU_ROUTE_DIR="$work/route-$i" VGPU_HOST_GPU_LIBS_SAME=1 timeout -s KILL 300 "$ent" --mode turbo run --gpu "$profile" --preload "$py" "$here/host_gpu_r36_setenv.py" "${VGPU_TEST_SETENV:-same}" > "$work/$i.txt" 2>&1
  rc=$?
  (( rc == 0 )) && grep -q '^ok$' "$work/$i.txt" || { bad=$((bad + 1)); echo "run $i: rc $rc: $(tail -1 "$work/$i.txt" | cut -c1-200)"; }
  grep -Eq '^host_gpu_libs: on=1 loaded=1' "$work/$i.txt" && card=$((card + 1))
done
echo "$bad of $n runs failed; the driver started in $card"
(( bad == 0 )) || { echo FAIL; exit 1; }
(( card == n )) || { echo "FAIL: the driver did not start in every run"; exit 1; }
echo PASS
