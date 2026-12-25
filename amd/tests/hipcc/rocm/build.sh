#!/usr/bin/env bash
# Rebuilds the HIP programs in ../ (chevron, printf, runtime, cooperative,
# pointers, textures)
# with every ROCm release installed, one directory each, for
# amd/tests/e2e/run_rocm_versions.sh to run on the shim. A release is found
# at ~/.local/share/rocm-<version>/opt/rocm-* or /opt/rocm-<version>*.
#
# The releases are the last of ROCm 6, every ROCm 7.0-7.2 and, from the new
# stream (TheRock, which unpacks to one directory with bin/, lib/ and amdgcn/
# at its top), 7.14 and 10.x. Name the new stream's roots in ROCM_ROOTS, e.g.
#   ROCM_ROOTS="7.14.0=$HOME/r/7.14.0 7.14=$HOME/r/7.14.1 10.0=$HOME/r/10.0.0 10.1=$HOME/r/10.1.0 10.2=$HOME/r/10.2.0" build.sh
# (the directory 7.14 holds 7.14.1's programs, 7.14.0 has its own; both name HIP 7.14.60850)
set -uo pipefail
cd "$(dirname "$0")"
declare -A root
for kv in ${ROCM_ROOTS:-}; do root[${kv%%=*}]=${kv#*=}; done
for v in 6.4 7.0 7.1 7.2 7.2.4 "${!root[@]}"; do
  rocm=${root[$v]:-$(ls -d "$HOME"/.local/share/rocm-$v/opt/rocm-* /opt/rocm-$v* 2>/dev/null | head -1)}
  [[ -n "$rocm" && -x "$rocm/bin/hipcc" ]] || { echo "ROCm $v: not installed, kept as it is"; continue; }
  export ROCM_PATH=$rocm HIP_PATH=$rocm
  export HIP_CLANG_PATH=$([[ -d $rocm/lib/llvm/bin ]] && echo "$rocm/lib/llvm/bin" || echo "$rocm/llvm/bin")
  export HIP_DEVICE_LIB_PATH=$([[ -d $rocm/amdgcn/bitcode ]] && echo "$rocm/amdgcn/bitcode" ||
                               ls -d "$rocm"/llvm/lib/clang/*/lib/amdgcn/bitcode 2>/dev/null | head -1)
  mkdir -p "$v"
  for p in chevron printf runtime cooperative pointers textures; do
    if "$rocm/bin/hipcc" -O2 -std=c++17 --offload-arch=gfx942 "../$p.cpp" -o "$v/$p.gfx942" 2>/dev/null; then
      echo "ROCm $v: built $p"
    else
      rm -f "$v/$p.gfx942"
      echo "ROCm $v: its compiler does not build $p"
    fi
  done
done
