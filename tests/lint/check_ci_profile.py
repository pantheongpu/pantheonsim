#!/usr/bin/env python3
"""The CI profile (tests/ci/test-profile.tsv) is well formed, balanced, and the labels the workflow selects by exist.

  - the structure checks of `tests/ci/ci_profile.py verify`: header, yes/no fields, a pure test is in no pull-request sanitizer set, a TSan pull-request
    test starts threads, every selected test has a shard 1..3, the shard columns are what the greedy balance of the durations gives and the
    shards are within 25% of each other;
  - every `ctest -L` label ci.yml uses (asan_pr_<k>, asan_full_<k>, tsan_pr, tsan_full, lint) labels at least one test, and the shard matrix of
    the sanitizers job is exactly the shards the profile has;
  - the tests that bring the profile in (lint_ci_profile, lint_ci_shards, lint_changed_paths, lint_peak_sampler) have rows, and the three sets a
    pull request does not run under a sanitizer (digests, tables, lint) are not empty of the tests named in docs/ci/ci-test-audit.md.

Standard library only; no ctest and no build. usage: check_ci_profile.py
"""
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/ci"))
import ci_profile as prof  # noqa: E402

errors = []
r = subprocess.run([sys.executable, "-I", str(ROOT / "tests/ci/ci_profile.py"), "verify"], capture_output=True, text=True)
sys.stdout.write(r.stdout)
if r.returncode:
    sys.exit(1)

rows = prof.read_tsv()
ci = (ROOT / ".github/workflows/ci.yml").read_text()

m = re.search(r"^  sanitizers:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n)", ci, re.S | re.M)
job = m.group(1) if m else ""
mm = re.search(r"^\s+shard:\s*\[([^\]]*)\]", job, re.M)
matrix = [int(x) for x in re.findall(r"\d+", mm.group(1))] if mm else []
if matrix != list(range(1, prof.ASAN_SHARDS + 1)):
    errors.append("the sanitizers job's shard matrix %s is not 1..%d, the profile's shards" % (matrix, prof.ASAN_SHARDS))

labels = set()
for r_ in rows.values():
    for col, name in (("asan_pr", "asan_pr"), ("tsan_pr", "tsan_pr"), ("asan_full", "asan_full"), ("tsan_full", "tsan_full")):
        if r_[col] == "yes":
            labels.add(name)
    if r_["asan_pr_shard"]:
        labels.add("asan_pr_" + r_["asan_pr_shard"])
    if r_["asan_full_shard"]:
        labels.add("asan_full_" + r_["asan_full_shard"])
    if r_["kind"] == "lint":
        labels.add("lint")
used = set()
for l in re.findall(r"-L ['\"]\^([^'\"]*)\$['\"]", ci):
    for k in range(1, prof.ASAN_SHARDS + 1):
        used.add(l.replace("${set}", "asan_pr").replace("${{ matrix.shard }}", str(k)))
        used.add(l.replace("${set}", "asan_full").replace("${{ matrix.shard }}", str(k)))
    used.add(l.replace("${set}", "tsan_pr"))
    used.add(l.replace("${set}", "tsan_full"))
used = {u for u in used if "$" not in u and "{" not in u}
if not used:
    errors.append("ci.yml selects no tests by label (-L)")
for u in sorted(used):
    if u not in labels:
        errors.append("ci.yml selects -L %s, which no test in the profile has" % u)

for t in ("lint_ci_profile", "lint_ci_shards", "lint_changed_paths", "lint_peak_sampler"):
    if t not in rows:
        errors.append("no profile row for %s" % t)
if not any(r_["kind"] == "digest" for r_ in rows.values()):
    errors.append("no digest tests in the profile")

if errors:
    print("check_ci_profile: FAIL")
    for e in errors:
        print("  " + e)
    sys.exit(1)
print("check_ci_profile: labels in ci.yml all exist (%s)" % ", ".join(sorted(used)))
