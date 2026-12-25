#!/usr/bin/env bash
# NCCL communicator management -- split, shrink, non-blocking communicators,
# scalable init, windows -- and the newer collectives (pre-multiplied sums,
# all-to-all, gather, scatter), in the single-process form over several virtual
# devices. nccl_comm_ops.cu is self-verifying and also passes against NVIDIA's
# libnccl on two physical GPUs, which is where its error codes come from.
#
#   nvidia/tests/e2e/run_nccl_comm_ops.sh [nranks] [nvswitch]     (default 4 ranks, A10s with no topology file)
#
# With "nvswitch" the ranks are H100s joined pairwise by 18 NVLinks behind NVSwitch (VGPU_TOPOLOGY, `fabric nvswitch`), and
# the program also checks (NCCL_EXPECT_FILE_TRANSPORT=1) that the library still reports what its file transport can do:
# no multimem, no device API, one LSA team. A topology says what the machine has; the library says what this transport
# can give a program, and the second does not change with the first (docs/design/nvlink-traffic.md, step 4).
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
shim="${VGPU_BUILD_DIR:-$root/build}/shim"
ranks="${1:-4}"
mode="${2:-}"
out="${TMPDIR:-/tmp}/vgpu-nccl-ops.$$"

command -v nvcc >/dev/null || { echo "SKIP: nvcc not found"; exit 0; }
[[ -e "$shim/libnccl.so.2" ]] || { echo "SKIP: libvgpunccl not built"; exit 0; }

mkdir -p "$out"
trap 'rm -rf "$out"' EXIT
arch=(-arch=sm_86); gpu=nvidia/a10; topo=()
if [[ "$mode" == nvswitch ]]; then
  arch=(-gencode arch=compute_90,code=compute_90); gpu=nvidia/h100
  {
    echo "# every pair of the machine's H100s is joined by 18 NVLinks through NVSwitch (an HGX board)"
    echo "fabric nvswitch"
    for ((a = 0; a < ranks; ++a)); do for ((b = a + 1; b < ranks; ++b)); do echo "link $a $b NV18"; done; done
  } > "$out/topology"
  topo=(VGPU_TOPOLOGY="$out/topology" NCCL_EXPECT_FILE_TRANSPORT=1)
fi
nvcc -std=c++17 "${arch[@]}" -Wno-deprecated-gpu-targets -cudart shared \
     $(shim_sanitizer_nvcc_flags "$shim") \
     -I"$root/nvidia/third_party/nccl_include" "$root/nvidia/tests/e2e/nccl_comm_ops.cu" \
     -L"$shim" -lnccl -o "$out/ops" || { echo "FAIL: compile"; exit 1; }
require_shim_libs "$shim" "$out/ops" || exit 0

env ${topo[@]+"${topo[@]}"} VGPU_QUIET=1 VGPU_GPU="$gpu" VGPU_VRAM_MB=256 VGPU_DEVICE_COUNT="$ranks" \
VGPU_NCCL_RANKS="$ranks" VGPU_NCCL_DIR="$out/rendezvous" VGPU_NCCL_TIMEOUT=120 \
LD_LIBRARY_PATH="$shim" "$out/ops"
