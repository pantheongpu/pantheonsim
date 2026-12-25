#!/usr/bin/env bash
# NVML's topology and peer queries under VGPU_TOPOLOGY; see nvml_topology.py.
set -uo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
. "$root/tests/shim_guard.sh"
build="$(cd "${VGPU_BUILD_DIR:-$root/build}" && pwd)"
[[ -x "$build/vgpu" ]] || { echo "SKIP: vgpu not built"; exit 0; }
[[ -e "$build/shim/libnvidia-ml.so.1" ]] || { echo "SKIP: NVML shim not built"; exit 0; }
command -v python3 >/dev/null || { echo "SKIP: no python3"; exit 0; }
san="$(shim_sanitizer "$build/shim")"
if [[ -n "$san" ]]; then echo "SKIP: $san shim cannot load into python"; exit 0; fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/topology" <<'TOPO'
# 0-1 are NVLink-joined behind one PCIe switch; 0-2 are across sockets with no peer path; 1-3 are left out.
fabric nvswitch
link 0 1 NV12 pcie=PIX
link 0 2 SYS p2p=0
link 0 3 NODE
link 1 2 PXB
TOPO
rc=0
VGPU_TELEMETRY_PATH="$tmp/run" VGPU_STATE_DIR="$tmp/state" VGPU_GPU=nvidia/a100 VGPU_DEVICE_COUNT=4 \
  VGPU_TOPOLOGY="$tmp/topology" python3 "$root/nvidia/tests/e2e/nvml_topology.py" "$build/shim" nvidia/a100 || rc=1
# A profile without NVLinks has no NVLink traffic fields.
VGPU_TELEMETRY_PATH="$tmp/run-nolinks" VGPU_STATE_DIR="$tmp/state-nolinks" VGPU_GPU=nvidia/a10 VGPU_DEVICE_COUNT=2 \
  python3 "$root/nvidia/tests/e2e/nvml_topology.py" "$build/shim" nvidia/a10 nolinks || rc=1
exit $rc
