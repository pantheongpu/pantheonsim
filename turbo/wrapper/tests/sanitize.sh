#!/usr/bin/env bash
# The wrapper, the license check and the signing tool built with AddressSanitizer and
# UndefinedBehaviorSanitizer (three small programs, no engine build), then the same tests run on them.
# Usage: tests/sanitize.sh <build-dir>   (for its vgpu, shim and bin, which the wrapper tests run beside the wrapper)
set -euo pipefail
build=$(cd "${1:?usage: sanitize.sh <build-dir>}" && pwd)
src=$(cd "$(dirname "$0")/.." && pwd)
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

# shellcheck disable=SC2054   # the comma belongs to the flag
san=(-g -O1 -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
key=$(head -1 "$src/tests/keys/test-public-key.hex")
version=$(sed -nE 's/^project\(.* VERSION ([0-9.]+).*/\1/p' "$src/CMakeLists.txt")
for c in monocypher monocypher-ed25519; do "${CC:-cc}" "${san[@]}" -c "$src/third_party/monocypher/$c.c" -o "$out/$c.o"; done
cxx=("${CXX:-c++}" -std=c++20 "${san[@]}" -I"$src/src" -I"$src/third_party/monocypher"
     -DVGPU_LICENSE_PUBKEY_HEX="\"$key\"" -DVGPU_ENTERPRISE_VERSION="\"$version\"")
lib=("$src/src/license.cpp" "$src/src/mode.cpp" "$out/monocypher.o" "$out/monocypher-ed25519.o")
"${cxx[@]}" "$src/tests/license_test.cpp" "${lib[@]}" -o "$out/license_test"
"${cxx[@]}" "$src/tools/sign_license.cpp" "${lib[@]}" -o "$out/sign-license"
"${cxx[@]}" "$src/src/main.cpp" "${lib[@]}" -o "$out/vgpu-enterprise"
ln -s "$build/vgpu" "$build/shim" "$build/bin" "$out/"

# A report goes to a file as well, so one that a test hides (stderr thrown away, any non-zero exit accepted) still fails the run.
# Leaks are not looked for: these programs run for a moment and exit or exec.
export ASAN_OPTIONS="detect_leaks=0:log_path=$out/report" UBSAN_OPTIONS="print_stacktrace=1:log_path=$out/report"
rc=0
"$out/license_test" || rc=1
"$src/tests/license_tests.sh" "$out" || rc=1
"$src/tests/run_tests.sh" "$out" || rc=1
if compgen -G "$out/report.*" >/dev/null; then cat "$out"/report.*; rc=1; fi
[ $rc -eq 0 ] && echo "sanitize: no report, all tests passed"
exit $rc
