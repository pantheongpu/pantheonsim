#!/usr/bin/env bash
# Every function a ROCm release exports from the libraries the simulator stands in for is defined by the shim: HIP (hip*),
# HSA (hsa_*), AMD SMI (amdsmi_*) and ROCm SMI (rsmi_*). Run against an installed release (a TheRock tree or /opt/rocm-<n>),
# beside the shim of the build: check_release_exports.sh <rocm root> [<shim dir>]. A name the release exports and the shim
# lacks fails unless amd/tests/data/release-exports-undefined.txt lists it (a measured gap: one name per line, # comments).
# Reads symbol tables only (nm -D); runs nothing from the release. Skips where the release or nm is missing.
set -uo pipefail
root="${1:-${ROCM_PATH:-/opt/rocm}}"
shim="${2:-${VGPU_SHIM_DIR:-build/shim}}"
here="$(cd "$(dirname "$0")" && pwd)"
allow="$here/../data/release-exports-undefined.txt"
command -v nm >/dev/null || { echo "SKIP: no nm"; exit 0; }
[[ -d "$root/lib" ]] || { echo "SKIP: no ROCm at $root"; exit 0; }
[[ -d "$shim" ]] || { echo "SKIP: no shim directory $shim"; exit 0; }
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
# The shim's own names: every shared object in its directory (the symlinks resolve to the real files).
for f in "$shim"/lib*.so*; do nm -D --defined-only "$f" 2>/dev/null; done | awk '$2 ~ /^[TWiDBR]$/ {sub(/@.*/, "", $3); print $3}' | sort -u > "$tmp/shim"
[[ -s "$tmp/shim" ]] || { echo "SKIP: no symbols read from $shim"; exit 0; }
grep -vE '^\s*(#|$)' "$allow" 2>/dev/null | sed 's/\s*#.*//' | sort -u > "$tmp/allow"
fail=0
check() {  # <library file name prefix> <name regex> <label>
  local lib
  lib=$(ls "$root"/lib/$1* 2>/dev/null | grep -vE '\.(a|la)$' | head -1)
  [[ -n "$lib" ]] || { echo "skip  $3: the release has no $1"; return; }
  nm -D --defined-only "$(readlink -f "$lib")" | awk '$2 ~ /^[TWi]$/ {sub(/@.*/, "", $3); print $3}' | grep -E "$2" | sort -u > "$tmp/rel"
  comm -23 "$tmp/rel" "$tmp/shim" > "$tmp/lacks"
  local total lacking unlisted
  total=$(wc -l < "$tmp/rel"); lacking=$(wc -l < "$tmp/lacks")
  unlisted=$(comm -23 "$tmp/lacks" "$tmp/allow")
  if [[ -n "$unlisted" ]]; then
    echo "FAIL  $3: $(grep -c . <<<"$unlisted") of $total exported names are not defined by the shim and not listed:"
    sed 's/^/        /' <<<"$unlisted"; fail=1
  else
    echo "ok    $3: all $total exported names are defined by the shim ($lacking listed as gaps)"
  fi
}
check libamdhip64.so '^hip[A-Z]' "HIP"
check libhsa-runtime64.so '^hsa_' "HSA"
check libamd_smi.so '^amdsmi_' "AMD SMI"
check librocm_smi64.so '^rsmi_' "ROCm SMI"
exit $fail
