#!/usr/bin/env python3
"""Keeps the repository lean (standard library only; run from anywhere inside a git checkout).

Fails on:
  * editor, OS and crash leftovers that tests/lint/check_tracked_junk.sh does not name (.DS_Store, Thumbs.db, core.<pid>, *.swo);
  * a tracked file over 1 MiB that is not listed, with a reason, in tests/lint/large_files_allow.txt;
  * an allowlist line that names a file that is gone or no longer over the limit (so the list cannot rot).
Outside a git checkout (a source tarball) there is nothing to check.
"""
import os
import re
import subprocess
import sys

LIMIT = 1 << 20
JUNK = re.compile(r"(^|/)(\.DS_Store|Thumbs\.db|core\.[0-9]+)$|\.swo$")


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    try:
        files = subprocess.check_output(["git", "ls-files", "-z"], cwd=root, stderr=subprocess.DEVNULL).decode().split("\0")[:-1]
    except (OSError, subprocess.CalledProcessError):
        print("not a git checkout: nothing to check")
        return 0
    allow = {}
    with open(os.path.join(root, "tests/lint/large_files_allow.txt")) as f:
        for n, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            path, _, reason = line.partition("\t")
            if not reason.strip():
                print(f"large_files_allow.txt:{n}: {path}: a reason is required (path<TAB>reason)")
                return 1
            allow[path] = reason
    bad = []
    tracked = set(files)
    for p in files:
        if JUNK.search(p):
            bad.append(f"{p}: editor/OS/crash leftover, git rm it")
            continue
        try:
            size = os.path.getsize(os.path.join(root, p))
        except OSError:
            continue
        if size > LIMIT and p not in allow:
            bad.append(f"{p}: {size} bytes is over 1 MiB; shrink or gzip it, or add it to tests/lint/large_files_allow.txt with a reason")
    for p in allow:
        if p not in tracked or os.path.getsize(os.path.join(root, p)) <= LIMIT:
            bad.append(f"large_files_allow.txt: {p} is not tracked or is no longer over 1 MiB; remove the line")
    if bad:
        print("\n".join(bad))
        return 1
    print("repo is lean: no leftovers, every file over 1 MiB is allowlisted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
