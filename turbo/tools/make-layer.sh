#!/usr/bin/env bash
# Regenerates the turbo layer from the public repository: the commit that still has turbo and the commit that removed it.
#
#   turbo/tools/make-layer.sh <public-clone> <with-turbo-commit> <removal-commit>
#
# * files/     every file the removal DELETED, restored from <with-turbo-commit> at its engine-relative path (code, tests, tools, docs, data)
# * patches/0001-restore-turbo.patch   the reverse of what the removal CHANGED in code, tests, tools and CMakeLists.txt
#   (documentation edits are not patched: docs are not part of the build; the removed text is kept in docs/turbo/)
# * manifest.sha256   the sha256 of every restored or patched file as it is in <with-turbo-commit>, to prove the layer rebuilds it
# * BASE      the two commits
# Text and git only: no build, no network.
set -euo pipefail
repo=$(cd "${1:?public clone}" && pwd); A=$(git -C "$repo" rev-parse "${2:?commit with turbo}"); B=$(git -C "$repo" rev-parse "${3:?removal commit}")
here=$(cd "$(dirname "$0")/.." && pwd)
rm -rf "$here/files" "$here/manifest.sha256" "$here/patches/0001-restore-turbo.patch"
mkdir -p "$here/files" "$here/patches"
is_doc() { case "$1" in docs/*|README.md|CHANGELOG.md|TODO.md|pantheonsim.example.yaml) return 0;; esac; return 1; }
paths=()
: > "$here/manifest.sha256.tmp"
while IFS=$'\t' read -r st path; do
  case "$st" in
    D)  mkdir -p "$here/files/$(dirname "$path")"
        git -C "$repo" show "$A:$path" > "$here/files/$path"
        [[ $(git -C "$repo" ls-tree "$A" -- "$path" | cut -c1-6) == 100755 ]] && chmod +x "$here/files/$path"
        printf '%s  %s\n' "$(sha256sum < "$here/files/$path" | cut -d' ' -f1)" "$path" >> "$here/manifest.sha256.tmp" ;;
    M|A) if ! is_doc "$path"; then
           paths+=("$path")
           if [[ $st == M ]]; then printf '%s  %s\n' "$(git -C "$repo" show "$A:$path" | sha256sum | cut -d' ' -f1)" "$path" >> "$here/manifest.sha256.tmp"
           else printf 'ABSENT  %s\n' "$path" >> "$here/manifest.sha256.tmp"; fi
         fi ;;
    *)  echo "unexpected status $st $path" >&2; exit 1 ;;
  esac
done < <(git -C "$repo" diff --no-renames --name-status "$A" "$B")
git -C "$repo" diff --full-index --no-renames --binary "$B" "$A" -- "${paths[@]}" > "$here/patches/0001-restore-turbo.patch"
sort -k2 "$here/manifest.sha256.tmp" > "$here/manifest.sha256"; rm "$here/manifest.sha256.tmp"
printf 'with-turbo %s\nremoval    %s\n' "$A" "$B" > "$here/BASE"
echo "files: $(find "$here/files" -type f | wc -l)  patched paths: ${#paths[@]}  patch: $(wc -l < "$here/patches/0001-restore-turbo.patch") lines"
