#!/usr/bin/env bash
# The translator's MUFU table is a copy of the engine's: fail if they drift.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
cmp "$root/engine/include/vgpu/exec/mufu_tables.inc" "$root/xvendor/cuda-on-amd/ptxtrans/mufu_tables.inc" \
  && echo "xvendor MUFU tables match the engine"
