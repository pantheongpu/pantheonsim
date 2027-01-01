#!/usr/bin/env bash
# Round 37 part N (patch 0208, docs/libresolve-r37.md): with the loader's log on, no file of the simulator may be loaded into the namespace of the card's driver, and the
# programs must give native's results. (1) A C++ program that calls every CUDA library turbo sends to the card and compiles two kernels with NVRTC as it runs; (2) PyTorch, whose cuDNN
# compiles with NVRTC; (3) the same with CUDA_HOME at a toolkit of the other CUDA major version, when there is one. Needs a card, the toolkit the simulator was built with
# (VGPU_TEST_CUDA, /usr/local/cuda) and a turbo licence (VGPU_ENTERPRISE_LICENSE, VGPU_TEST_VGPU as run_host_gpu_r36_nsnames_card.sh); SKIPs without. (2) and (3) need a PyTorch
# for the same CUDA (VGPU_TEST_PYTHON); (3) VGPU_TEST_CUDA_OTHER.
set -uo pipefail
unset LD_LIBRARY_PATH
here="$(cd "$(dirname "$0")" && pwd)"; root="$(cd "$here/../../.." && pwd)"
command -v nvidia-smi >/dev/null 2>&1 || { echo "SKIP: no nvidia-smi: no GPU on this machine"; exit 0; }
name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
[[ -n "$name" ]] || { echo "SKIP: nvidia-smi reports no GPU"; exit 0; }
profile="${VGPU_HOST_GPU_TEST_PROFILE:-nvidia/$(echo "$name" | tr 'A-Z' 'a-z' | sed -e 's/^nvidia //' -e 's/^geforce //' -e 's/ //g')}"
[[ -f "$root/nvidia/profiles/${profile#nvidia/}.yaml" ]] || { echo "SKIP: no simulator profile for the card ($name -> $profile)"; exit 0; }
[[ -f "${VGPU_ENTERPRISE_LICENSE:-}" ]] || { echo "SKIP: no turbo licence (VGPU_ENTERPRISE_LICENSE)"; exit 0; }
ent="${VGPU_TEST_VGPU:-${VGPU_BUILD_DIR:-$root/build}/../vgpu-enterprise}"
[[ -x "$ent" ]] || { echo "SKIP: no vgpu-enterprise (VGPU_TEST_VGPU)"; exit 0; }
shim="$(dirname "$ent")/shim"; cuda="${VGPU_TEST_CUDA:-/usr/local/cuda}"
major="$(basename "$(ls "$shim"/libcudart.so.* 2>/dev/null | head -1)")"; major="${major##*.}"
[[ -e "$cuda/lib64/libnvrtc.so.$major" ]] || { echo "SKIP: the simulator was built with CUDA $major, $cuda is another (VGPU_TEST_CUDA)"; exit 0; }
work="$(mktemp -d "${TMPDIR:-/tmp}/vgpu-r37-libresolve.XXXXXX")"; trap 'rm -rf "$work"' EXIT
bad=0
fail() { bad=$((bad + 1)); echo "FAIL $*" | cut -c1-300; }
turbo() {   # turbo <name> <CUDA_HOME> <program...>
  local n=$1 home=$2; shift 2; mkdir -p "$work/$n"
  env VGPU_QUIET=0 CUDA_HOME="$home" LD_LIBRARY_PATH="$shim" VGPU_HOST_GPU_ROUTE_DIR="$work/$n/route" VGPU_HOST_GPU_LIBS2_FORCE=1 LD_DEBUG=files,libs LD_DEBUG_OUTPUT="$work/$n/ld" \
    timeout -s KILL 600 "$ent" --mode turbo run --gpu "$profile" --preload "$@" > "$work/$n.txt" 2>&1
  local rc=$?
  (( rc == 0 )) && grep -q '^END$' "$work/$n.txt" || fail "$n: rc $rc: $(tail -1 "$work/$n.txt")"
  # The files loaded into any namespace but the program's own. (A library asked for by its name has the bare name in the loader's "generating link map" line; its file is the last one tried.)
  awk '/file=.*; +(needed by|dynamically loaded by) /{tried = ""} /trying file=/{sub(/.*trying file=/, ""); tried = $0; next}
       /generating link map/ && match($0, /file=[^ ]* \[[1-9][0-9]*\]/){f = substr($0, RSTART + 5, RLENGTH - 5); sub(/ .*/, "", f); if (f !~ /\// && tried != "") f = tried; print f; tried = ""}' "$work/$n"/ld.* > "$work/$n.ns"
  grep -q '/libcuda\.so' "$work/$n.ns" || fail "$n: the card's driver was not loaded"
  grep -q "^$shim/" "$work/$n.ns" && fail "$n: simulator libraries beside the card's driver: $(grep "^$shim/" "$work/$n.ns" | sort -u | sed 's#.*/##' | tr '\n' ' ')"
  grep -q 'library is not used' "$work/$n.txt" && fail "$n: $(grep -m1 'library is not used' "$work/$n.txt")"
  grep -q 'Could not load symbol' "$work/$n.txt" && fail "$n: $(grep -m1 'Could not load symbol' "$work/$n.txt")"
  grep -qE 'host_gpu: [1-9][0-9]* launches ran on the card' "$work/$n.txt" || fail "$n: no launch on the card"
}
g++ -O1 -w -I"$cuda/include" "$here/host_gpu_r37_libresolve.cpp" -L"$cuda/lib64" -L"$cuda/lib64/stubs" -lcublas -lcublasLt -lcufft -lcusolver -lcusparse -lcurand -lnvrtc -lcuda -lcudart -o "$work/libs.bin" || { echo FAIL; exit 1; }
LD_LIBRARY_PATH="$cuda/lib64" "$work/libs.bin" > "$work/libs-native.txt" 2>&1 || fail "native: $(tail -1 "$work/libs-native.txt")"
turbo libs "$cuda" "$work/libs.bin"
# (sums to five digits; random numbers are a stream of the simulator's own)
sums() { grep -E '^(blas|lt|fft|solver|sparse|nvrtc) ' "$1" | awk '{for (i = 1; i <= NF; ++i) printf "%s ", ($i ~ /^[0-9.e+-]+$/ ? sprintf("%.4e", $i) : $i); print ""}'; }
[[ "$(sums "$work/libs-native.txt" | wc -l)" == 7 ]] || fail "native: not every part ran"
diff <(sums "$work/libs-native.txt") <(sums "$work/libs.txt") || fail "libs: other results than native"
(( bad == 0 )) && grep -q 'nvrtc cubin' "$work/libs.txt" && echo "NVRTC program and libraries (CUDA $major): done"
py="${VGPU_TEST_PYTHON:-python3}"
if "$py" -c "import sys, torch; sys.exit(0 if (torch.version.cuda or '').startswith('$major.') else 1)" 2>/dev/null; then
  "$py" "$here/host_gpu_r37_libresolve.py" "$work/native.npz" > "$work/torch-native.txt" 2>&1 || fail "native PyTorch: $(tail -1 "$work/torch-native.txt")"
  other="${VGPU_TEST_CUDA_OTHER:-}"
  for home in "$cuda" $other; do
    n="torch-$(basename "$home")"; turbo "$n" "$home" "$py" "$here/host_gpu_r37_libresolve.py" "$work/$n.npz"
    "$py" - "$work/native.npz" "$work/$n.npz" <<'P' || fail "$n: other results than native"
import sys, numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
bad = [k for k in a.files if not np.abs(a[k].astype(complex) - b[k]).max() <= (1e-2 if "half" in k else 1e-3) * np.abs(a[k].astype(complex)).max()]
print("arrays", len(a.files), "different", bad); sys.exit(bool(bad))
P
  done
else echo "no PyTorch for CUDA $major ($py; VGPU_TEST_PYTHON): only the program was run"; fi
(( bad == 0 )) || { echo "FAIL: $bad"; exit 1; }
echo PASS
