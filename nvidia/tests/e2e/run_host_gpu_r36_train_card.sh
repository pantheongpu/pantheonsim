#!/usr/bin/env bash
# Round 36 part A7 (docs/addmm-r36.md, patch 0189): deterministic training under turbo gives the weights the card alone gives. host_gpu_r36_train.py trains a resnet18
# for 3 steps, TF32 off and on. Needs the card, a CUDA PyTorch with torchvision and a turbo licence, so it SKIPs without one of them:
#   VGPU_TEST_PYTHON=<python with torch>  VGPU_ENTERPRISE_LICENSE=<licence>  VGPU_TEST_VGPU=<the vgpu-enterprise program>  run_host_gpu_r36_train_card.sh
#   1. the card alone, twice: the same bytes (otherwise nothing can be said, and the test SKIPs);
#   2. turbo with every library call on the card (VGPU_HOST_GPU_LIBS_SAME=1) and PyTorch's own choice of convolution (VGPU_HOST_GPU_CONVPLAN=1): the card's bytes in
#      every tensor and every loss. The program sets CUBLAS_WORKSPACE_CONFIG itself, and one more variable than usual is set around it: before patch 0189 the driver's
#      start then read an environment the program had freed;
#   3. turbo as it comes: the first step's loss is the card's to 1e-5 (its other sums may be taken in another order, docs/addmm-r36.md).
set -uo pipefail
unset LD_LIBRARY_PATH   # (another cuDNN on it would mix with PyTorch's own, natively too; vgpu-enterprise run puts the simulator there)
here="$(cd "$(dirname "$0")" && pwd)"; root="$(cd "$here/../../.." && pwd)"
command -v nvidia-smi >/dev/null 2>&1 || { echo "SKIP: no nvidia-smi: no GPU on this machine"; exit 0; }
name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
[[ -n "$name" ]] || { echo "SKIP: nvidia-smi reports no GPU"; exit 0; }
id="$(echo "$name" | tr 'A-Z' 'a-z' | sed -e 's/^nvidia //' -e 's/^geforce //' -e 's/ //g')"
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/$id}"
[[ -f "$root/nvidia/profiles/${profile#nvidia/}.yaml" ]] || { echo "SKIP: no simulator profile for the card ($name -> $profile)"; exit 0; }
py="${VGPU_TEST_PYTHON:-python3}"
"$py" -c 'import sys, torch, torchvision; sys.exit(0 if torch.version.cuda else 1)' 2>/dev/null || { echo "SKIP: no CUDA PyTorch with torchvision ($py; VGPU_TEST_PYTHON)"; exit 0; }
[[ -f "${VGPU_ENTERPRISE_LICENSE:-}" ]] || { echo "SKIP: no turbo licence (VGPU_ENTERPRISE_LICENSE)"; exit 0; }
ent="${VGPU_TEST_VGPU:-${VGPU_BUILD_DIR:-$root/build}/../vgpu-enterprise}"
[[ -x "$ent" ]] || { echo "SKIP: no vgpu-enterprise (VGPU_TEST_VGPU)"; exit 0; }
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-r36-train.XXXXXX")"
trap 'rm -rf "$work"' EXIT
fails=0
compare() {   # <native> <other>: "same" or what differs
  "$py" - "$1" "$2" <<'P'
import sys, torch
a, b = (torch.load(f) for f in sys.argv[1:3])
d = [k for k in a if not torch.equal(a[k], b[k])]
print(f"{len(d)} of {len(a)} differ, first {d[0]}" if d else "same")
P
}
turbo() {   # <name> <tf32> [K=V ...]
  local n=$1 t=$2; shift 2
  env VGPU_HOST_GPU_ROUTE_DIR="$work/route-$n" VGPU_TEST_ONE_MORE=1 "$@" timeout -s KILL 900 "$ent" --mode turbo run --gpu "$profile" --preload "$py" "$here/host_gpu_r36_train.py" "$work/$n.pt" "$t" > "$work/$n.txt" 2>&1 \
    || { echo "FAIL: $n did not finish"; tail -5 "$work/$n.txt"; fails=1; return 1; }
}
for t in 0 1; do
  for i in a b; do "$py" "$here/host_gpu_r36_train.py" "$work/native-$i-$t.pt" $t > "$work/native.txt" 2>&1 || { echo "FAIL: the program fails on the card alone"; tail -5 "$work/native.txt"; exit 1; }; done
  r="$(compare "$work/native-a-$t.pt" "$work/native-b-$t.pt")"
  [[ "$r" == same ]] || { echo "SKIP: the card alone does not repeat itself (TF32 $t): $r"; exit 0; }
  if turbo "card-$t" $t VGPU_HOST_GPU_LIBS_SAME=1 VGPU_HOST_GPU_CONVPLAN=1; then
    r="$(compare "$work/native-a-$t.pt" "$work/card-$t.pt")"
    [[ "$r" == same ]] && echo "ok: TF32 $t, every library call on the card: the card's bytes" || { echo "FAIL: TF32 $t, every library call on the card: $r"; fails=1; }
    grep -Eq '^host_gpu: [1-9][0-9]* launches ran on the card' "$work/card-$t.txt" || { echo "FAIL: TF32 $t: nothing ran on the card"; fails=1; }
  fi
  if turbo "plain-$t" $t; then
    "$py" - "$work/native-a-$t.pt" "$work/plain-$t.pt" <<'P' || { echo "FAIL: TF32 $t, turbo as it comes: the first loss is off"; fails=1; }
import sys, torch
a, b = (float(torch.load(f)["loss 0"]) for f in sys.argv[1:3])
sys.exit(abs(a - b) > 1e-5 * abs(a))
P
    echo "TF32 $t, turbo as it comes: $(compare "$work/native-a-$t.pt" "$work/plain-$t.pt")"
  fi
done
(( fails )) && exit 1
echo "PASS"
