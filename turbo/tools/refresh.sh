#!/usr/bin/env bash
# After a subtree pull broke the layer: regenerates files/, patches/0001 and the manifest from a hand-resolved tree.
#
#   turbo/tools/refresh.sh <pulled-engine-dir> <resolved-tree>
#
# <resolved-tree> is the pulled engine with public turbo put back and conflicts fixed by hand (stage 1: no enterprise hook); a scratch
# copy of the pulled engine with `git apply --3way` of the old patches is the usual start (turbo/README.md). The layer then restores
# exactly the difference between the two trees. patches/0002 and later are not touched: check they still apply.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
pulled=$(cd "${1:?pulled engine dir}" && pwd); resolved=$(cd "${2:?resolved tree}" && pwd)
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
git -C "$tmp" init -q; git -C "$tmp" config user.name refresh; git -C "$tmp" config user.email refresh@localhost
(cd "$resolved" && tar cf - --exclude=.git .) | (cd "$tmp" && tar xf -); git -C "$tmp" add -A -f; git -C "$tmp" commit -q -m with-turbo
a=$(git -C "$tmp" rev-parse HEAD)
git -C "$tmp" rm -rq --ignore-unmatch . ; (cd "$pulled" && tar cf - --exclude=.git .) | (cd "$tmp" && tar xf -); git -C "$tmp" add -A -f; git -C "$tmp" commit -q -m removal
b=$(git -C "$tmp" rev-parse HEAD)
"$here/make-layer.sh" "$tmp" "$a" "$b"
printf 'with-turbo resolved-%s\nremoval    the engine at %s\n' "$(git -C "$here/../.." rev-parse --short HEAD)" "$(cat "$here/../../ENGINE_UPSTREAM")" > "$here/../BASE"
