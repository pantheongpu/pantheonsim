#!/usr/bin/env bash
# Round 36 part C7 (docs/nsnames-r36.md, patch 0195): the cuDNN of a CUDA 12 PyTorch opens libcublasLt.so.12 by name, and a simulator built with CUDA 12 has a library of that name.
# Before the patch that one was loaded beside the card's driver, took all its thread keys, and the card's cuSOLVER was refused. Needs a card, a CUDA 12 PyTorch, a simulator
# built with CUDA 12 and a turbo licence (VGPU_TEST_PYTHON, VGPU_ENTERPRISE_LICENSE, VGPU_TEST_VGPU, as run_host_gpu_r36_setenv_card.sh), and SKIPs without. VGPU_TEST_RUNS (3): runs.
set -uo pipefail
unset LD_LIBRARY_PATH
here="$(cd "$(dirname "$0")" && pwd)"; root="$(cd "$here/../../.." && pwd)"
command -v nvidia-smi >/dev/null 2>&1 || { echo "SKIP: no nvidia-smi: no GPU on this machine"; exit 0; }
name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
[[ -n "$name" ]] || { echo "SKIP: nvidia-smi reports no GPU"; exit 0; }
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/$(echo "$name" | tr 'A-Z' 'a-z' | sed -e 's/^nvidia //' -e 's/^geforce //' -e 's/ //g')}"
[[ -f "$root/nvidia/profiles/${profile#nvidia/}.yaml" ]] || { echo "SKIP: no simulator profile for the card ($name -> $profile)"; exit 0; }
py="${VGPU_TEST_PYTHON:-python3}"
"$py" -c 'import sys, torch; sys.exit(0 if (torch.version.cuda or "").startswith("12.") else 1)' 2>/dev/null || { echo "SKIP: no CUDA 12 PyTorch ($py; VGPU_TEST_PYTHON)"; exit 0; }
[[ -f "${VGPU_ENTERPRISE_LICENSE:-}" ]] || { echo "SKIP: no turbo licence (VGPU_ENTERPRISE_LICENSE)"; exit 0; }
ent="${VGPU_TEST_VGPU:-${VGPU_BUILD_DIR:-$root/build}/../vgpu-enterprise}"
[[ -x "$ent" ]] || { echo "SKIP: no vgpu-enterprise (VGPU_TEST_VGPU)"; exit 0; }
[[ -e "$(dirname "$ent")/shim/libcublasLt.so.12" ]] || { echo "SKIP: the simulator was not built with CUDA 12"; exit 0; }
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-r36-nsnames.XXXXXX")"; trap 'rm -rf "$work"' EXIT
n=${VGPU_TEST_RUNS:-3} bad=0
for ((i = 0; i < n; ++i)); do
  env VGPU_HOST_GPU_ROUTE_DIR="$work/route-$i" VGPU_HOST_GPU_LIBS2_FORCE=1 timeout -s KILL 300 "$ent" --mode turbo run --gpu "$profile" --preload "$py" "$here/host_gpu_r36_nsnames.py" > "$work/$i.txt" 2>&1
  rc=$?
  (( rc == 0 )) && grep -q '^END$' "$work/$i.txt" && ! grep -q 'library is not used' "$work/$i.txt" && continue
  bad=$((bad + 1)); echo "run $i: rc $rc: $(grep -m1 'library is not used' "$work/$i.txt" || tail -1 "$work/$i.txt")" | cut -c1-260
done
echo "$bad of $n runs failed"
(( bad == 0 )) || { echo FAIL; exit 1; }
echo PASS
