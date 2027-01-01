#!/usr/bin/env bash
# Builds the engine tree enterprise compiles: a copy of engine/ with the turbo layer on it.
#
#   turbo/tools/apply.sh <engine-dir> <dest-dir> [stage]
#
# stage 1: the layer that restores public turbo (files/ + patches/0001) and nothing else (what the manifest describes);
# stage 2 (default): all patches, the enterprise hook(s) included.
# <dest-dir> is replaced. Needs bash, git (only for `git apply`, which works outside a repository), and cp.
set -euo pipefail
turbo=$(cd "$(dirname "$0")/.." && pwd)
engine=$(cd "${1:?engine dir}" && pwd); dest=${2:?dest dir}; stage=${3:-2}
rm -rf "$dest"; mkdir -p "$dest"; dest=$(cd "$dest" && pwd)
# `git apply` inside a git repository ignores patch paths outside the directory it is run in, relative to the repository ROOT (the build tree
# is inside this repository's checkout), and says nothing. So stop git from finding a repository above <dest-dir>: then it applies relative to it.
export GIT_CEILING_DIRECTORIES=$(dirname "$dest")
cp -a "$engine/." "$dest/"
cp -a "$turbo/files/." "$dest/"
for p in "$turbo"/patches/*.patch; do
  n=$(basename "$p" | cut -c1-4); [[ $stage == 1 && $((10#$n)) -gt 1 ]] && continue
  git -C "$dest" apply --whitespace=nowarn --verbose "$p" > /dev/null 2>&1 || { echo "turbo: $p does not apply to $engine (see turbo/README.md, 'When a pull breaks the layer')" >&2; exit 1; }
done
# A patch that applied to nothing would leave a quietly turbo-less (or gate-less) engine: look for the marks of each stage.
grep -q 'Mode::Turbo' "$dest/include/vgpu/host_gpu.hpp" || { echo "turbo: patches/0001 did not take effect in $dest" >&2; exit 1; }
if [[ $stage != 1 ]]; then grep -q 'enterprise_turbo_allowed' "$dest/include/vgpu/host_gpu.hpp" || { echo "turbo: patches/0002 did not take effect in $dest" >&2; exit 1; }; fi
