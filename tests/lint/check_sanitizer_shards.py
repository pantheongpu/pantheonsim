#!/usr/bin/env python3
"""The ASan + UBSan job runs the suite in N shards that together cover every test, chosen by label.

A shard is the tests labelled asan_pr_<k> (pull requests) or asan_full_<k> (everything else), from the asan_pr_shard and asan_full_shard columns of
tests/ci/test-profile.tsv (tests/lint/check_ci_profile.py checks the columns). The shards 1..N cover the list exactly once only when the matrix
lists every k from 1 to N and the profile has no other shard: a matrix entry that is dropped silently stops running a third of the suite under the
sanitizer. The job also needs its own timeout-minutes (below GitHub's 6 h), and ctest a per-test --timeout and --no-tests=error (a label that selects
nothing is a failure, not a green run), so a hang fails in minutes instead of eating the whole limit (PR #765, run 46060515719).

Reads .github/workflows/ci.yml as text (the standard library only).
usage: check_sanitizer_shards.py [ci.yml]
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / ".github/workflows/ci.yml"
text = path.read_text()
m = re.search(r"^  sanitizers:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n)", text, re.S | re.M)
errors = []
if not m:
    sys.exit("check_sanitizer_shards: no `sanitizers` job in %s" % path)
job = m.group(1)

mm = re.search(r"^\s+shard:\s*\[([^\]]*)\]", job, re.M)
shards = [int(x) for x in re.findall(r"\d+", mm.group(1))] if mm else []
n = len(shards)
if not shards:
    errors.append("no `shard: [1, 2, ...]` matrix in the sanitizers job")
elif sorted(shards) != list(range(1, n + 1)):
    errors.append("matrix shards %s are not exactly 1..%d" % (shards, n))

runs = re.findall(r"^\s+(ctest .*)$", job, re.M)
if len(runs) != 1:
    errors.append("expected one `ctest ...` line in the sanitizers job, found %d" % len(runs))
for r in runs:
    if not re.search(r'-L "\^\$\{set\}_\$\{\{ matrix\.shard \}\}\$"', r):
        errors.append('ctest does not select by -L "^${set}_${{ matrix.shard }}$": %s' % r)
    if not re.search(r"--timeout \d+", r):
        errors.append("ctest has no --timeout (a hung test would run to the job's limit)")
    if "--no-tests=error" not in r:
        errors.append("ctest has no --no-tests=error (a label that selects nothing would pass)")
sets = re.findall(r"set=(asan_\w+)", job)
if sorted(set(sets)) != ["asan_full", "asan_pr"]:
    errors.append("the job must choose between the sets asan_pr and asan_full, found %s" % sets)

for name in re.findall(r"^    name: (.*)$", job, re.M)[:1]:
    if "matrix.shard" not in name or "/%d)" % n not in name:
        errors.append("job name `%s` does not show shard/%d" % (name, n))

t = re.search(r"^    timeout-minutes: (\d+)\s*$", job, re.M)
if not t:
    errors.append("the sanitizers job has no timeout-minutes")
elif int(t.group(1)) >= 360:
    errors.append("timeout-minutes %s is not below GitHub's 360 default" % t.group(1))

if errors:
    print("check_sanitizer_shards: FAIL")
    for e in errors:
        print("  " + e)
    sys.exit(1)
print("check_sanitizer_shards: ok (%d shards, chosen by label)" % n)
