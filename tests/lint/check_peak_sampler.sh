#!/usr/bin/env bash
# ci/peak_rss_sampler.py on a program that holds about 200 MiB under VGPU_CI_TEST_NAME: the sampler finds it, names it, and reports a peak
# near what it held, keeps the exit status of the command it runs, and ignores a process without the variable.
set -uo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/peak-sampler.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
fail=0
VGPU_CI_TEST_NAME=holder python3 -I "$root/ci/peak_rss_sampler.py" run "$tmp/out.tsv" -- \
  python3 -I -c 'import time; b = bytearray(200 * 1024 * 1024); b[::4096] = b"x" * len(b[::4096]); time.sleep(3); raise SystemExit(7)' >"$tmp/log" 2>&1
rc=$?
[[ $rc == 7 ]] && echo "ok: the command's exit status is kept" || { echo "FAIL: exit status $rc, wanted 7"; fail=1; }
# the sampler itself runs without the variable in its environment only if we scrub it; the child above got it from this shell's prefix
mib=$(awk -F'\t' '$1 == "holder" { print int($2) }' "$tmp/out.tsv" 2>/dev/null)
if [[ -n $mib && $mib -ge 150 && $mib -le 400 ]]; then echo "ok: holder peaked at $mib MiB"; else echo "FAIL: holder peak '$mib' MiB, wanted 150..400"; cat "$tmp/out.tsv" "$tmp/log" 2>/dev/null; fail=1; fi
# Other tests of the same ctest run (this one runs under -j, and in the unit job under the sampler itself) carry their own
# VGPU_CI_TEST_NAME, so the file can list them too. What this checks is that the tagged process is listed once, named by the
# variable, and that the untagged python the holder's shell started is not a row of its own.
rows=$(awk -F'\t' 'NR > 1 && $1 == "holder" { n++ } END { print n + 0 }' "$tmp/out.tsv")
[[ $rows == 1 ]] && echo "ok: the tagged process is listed once" || { echo "FAIL: $rows rows named holder"; fail=1; }
untagged=$(awk -F'\t' 'NR > 1 && ($1 == "" || $1 == "python3") { n++ } END { print n + 0 }' "$tmp/out.tsv")
[[ $untagged == 0 ]] && echo "ok: a process without the variable is ignored" || { echo "FAIL: $untagged untagged rows"; fail=1; }
exit $fail
