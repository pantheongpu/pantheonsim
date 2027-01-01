#!/usr/bin/env bash
# Keeps docs/user-guide.md (shipped to customers) in step with the code. Text only: no build, no binary.
#   tests/user_guide_test.sh [repository root]
# It fails when:
#   * a message the wrapper or the installer prints is renamed and the guide still quotes the old text, or a new error message has no entry;
#   * the guide names a flag or a VGPU_ variable that no longer exists, or one of the test-only switches;
#   * a path the guide gives (license, state, cache, machine id) or an exit code is no longer the code's;
#   * the distributions the guide lists are not the ones the `portability` workflow runs.
# shellcheck disable=SC2013,SC2015,SC2016
set -u
root=$(cd "${1:-$(dirname "$0")/..}" && pwd)
guide=$root/docs/user-guide.md
wrapper=("$root"/src/main.cpp "$root"/src/mode.cpp "$root"/src/license.cpp)
installer=$root/scripts/release/tarball/install.sh
fail=0
bad() { echo "FAIL $*"; fail=1; }
[ -s "$guide" ] || { echo "FAIL no $guide"; exit 1; }

# A message is compared in pieces: it is cut at punctuation, and pieces too short to mean anything are dropped.
pieces() { sed -e 's/[:(),;]/\n/g' | sed -E -e 's/^[^[:alnum:]/-]+//' -e 's/[^[:alnum:]]+$//' | awk -v min="$1" 'length($0) >= min' | sort -u; }

# 1. Guide to code: every quoted `vgpu-enterprise: ...` or `install.sh: ...` message. It is also cut where the code puts a value in at run
#    time: a <placeholder>, the mode's name, and "the license for <customer> (<id>)".
quoted() { grep -o "\`$1: [^\`]*\`" "$guide" | sed -e 's/^`[a-z.-]*: //' -e 's/`$//' -e 's/<[^>]*>/\n/g' -e 's/the license for /\n/g' -e 's/\b\(turbo\|simple\) mode\b/\n/g' | pieces 8; }
n=0
while IFS= read -r piece; do
  n=$((n + 1)); grep -qF -- "$piece" "${wrapper[@]}" || bad "the guide quotes a wrapper message the code does not print: '$piece'"
done < <(quoted vgpu-enterprise)
[ "$n" -ge 30 ] || bad "only $n pieces of wrapper messages found in the guide: the troubleshooting section or this test changed shape"
while IFS= read -r piece; do
  grep -qF -- "$piece" "$installer" || bad "the guide quotes an installer message install.sh does not print: '$piece'"
done < <(quoted 'install\.sh')

# 2. Code to guide: the text of every error the wrapper can print (the string literals on the lines that set or print one, cut at printf
#    conversions too), so a new error without an entry in the guide fails here.
n=0
while IFS= read -r piece; do
  n=$((n + 1)); grep -qF -- "$piece" "$guide" || bad "the wrapper prints a message the guide has no entry for: '$piece'"
done < <(grep -hE 'error \+?= |fprintf\(stderr|perror\(' "${wrapper[@]}" | grep -o '"[^"]*"' \
         | sed -e 's/^"//' -e 's/"$//' -e 's/\\n//g' -e 's/^vgpu-enterprise: //' -e 's/%[a-z]/\n/g' | pieces 10)
[ "$n" -ge 30 ] || bad "only $n error texts found in src/: this test no longer reads the wrapper's messages"

# 3. Flags: every --flag in the guide is one the wrapper, the installer or the engine's CLI reads (docker's --rm is the one outsider).
for flag in $(grep -o -- '--[a-z][a-z-]*' "$guide" | sort -u); do
  [ "$flag" = --rm ] && continue
  grep -rqF -- "\"$flag\"" "$root/src/main.cpp" "$root/engine/src/cli" || grep -qF -- "$flag)" "$installer" || bad "the guide uses $flag, which no command reads"
done

# 4. Variables: each exists in the code, and none is a test-only or debug switch.
for var in $(grep -o 'VGPU_[A-Z0-9_]\+' "$guide" | sort -u); do
  case $var in VGPU_ENTERPRISE_NVIDIA_DEV|VGPU_TURBO_CPU|VGPU_TURBO_CPU_LEVEL) bad "the guide exposes the internal switch $var"; continue ;; esac
  grep -rqF -- "\"$var\"" "$root/src" "$root/engine/src" "$root/engine/include" "$root/turbo/files/src" "$root/turbo/files/include" || bad "the guide names $var, which no code reads"
done

# 5. Paths and exit codes the guide states.
for path in /.config/pantheonsim-turbo/license /pantheonsim-turbo/license /pantheonsim-turbo/memo /etc/machine-id \
            /var/lib/dbus/machine-id /dev/nvidiactl license-state; do
  grep -qF -- "$path" "$guide" && grep -qF -- "$path" "${wrapper[@]}" || bad "$path is not in both the guide and src/"
done
grep -q 'kLicenseExit = 3;' "$root/src/license.hpp" && grep -q 'kUsage = 2;' "$root/src/main.cpp" || bad "the wrapper's exit codes are no longer 2 (usage) and 3 (license): update the guide's table and this test"
grep -q '^| 3 | Turbo was refused' "$guide" && grep -q '^| 2 | Usage error' "$guide" || bad "the guide's exit code table lost the rows for 2 and 3"

# 6. The distributions: the guide's table is the `portability` matrix, no more and no less.
images() { grep -oE "[a-z./]+:[a-z0-9.]+" | sort -u; }
in_guide=$(sed -n '/^<!-- distros -->$/,/^<!-- \/distros -->$/p' "$guide" | grep -o '`[^`]*`' | images)
in_ci=$(grep -E "^ +DISTROS: " "$root/.github/workflows/portability.yml" | images)
[ -n "$in_ci" ] && [ "$in_guide" = "$in_ci" ] || bad "the guide's distribution table and the portability matrix differ:
$(diff <(echo "$in_guide") <(echo "$in_ci"))"

# 7. The first-run program is where scripts/portability/build-baseline.sh takes it from (it is compiled and run there).
[ "$(sed -n '/^<!-- hello.cu -->$/,/^```$/p' "$guide" | grep -c 'cuda_runtime.h')" = 1 ] || bad "the hello.cu block is not where build-baseline.sh looks for it"

[ $fail -eq 0 ] && echo "ok   user guide matches the code"
exit $fail
