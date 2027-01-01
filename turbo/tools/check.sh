#!/usr/bin/env bash
# Proves the layer rebuilds public turbo exactly: engine/ + files/ + patches/0001 must equal, file by file, the public commit that still had turbo
# (manifest.sha256). Text and git only; run it after every subtree pull and in CI.
#
#   turbo/tools/check.sh [engine-dir]
set -euo pipefail
turbo=$(cd "$(dirname "$0")/.." && pwd)
engine=${1:-$turbo/../engine}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
"$turbo/tools/apply.sh" "$engine" "$tmp/tree" 1
bad=0
while read -r sum path; do
  if [[ $sum == ABSENT ]]; then [[ ! -e $tmp/tree/$path ]] || { echo "turbo check: $path should not exist"; bad=1; }
  else got=$(sha256sum < "$tmp/tree/$path" 2>/dev/null | cut -d' ' -f1) || got=missing
       [[ $got == "$sum" ]] || { echo "turbo check: $path differs from public $(awk '/with-turbo/{print $2}' "$turbo/BASE" | cut -c1-8)"; bad=1; }; fi
done < "$turbo/manifest.sha256"
[[ $bad == 0 ]] && echo "turbo layer reproduces public $(awk '/with-turbo/{print $2}' "$turbo/BASE" | cut -c1-8) ($(wc -l < "$turbo/manifest.sha256") files checked)"
exit $bad
