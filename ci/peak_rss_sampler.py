#!/usr/bin/env python3
"""Peak memory of each ctest test, measured while the tests run (standard library only).

Every test of a build configured with -DVGPU_CI_TEST_ENV=ON has VGPU_CI_TEST_NAME=<test> in its environment, and its processes (and their
children) inherit it. Once a second this reads /proc, adds up the resident memory (proportional set size where readable, else VmRSS) of
all processes that carry the variable, per test, and keeps the largest sum seen. It needs no -j1: tests that run side by side are told apart
by the variable. Shared memory that two processes of one test map is counted once per share (Pss), memory a test leaves in tmpfs is not seen.

  ci/peak_rss_sampler.py run OUT -- COMMAND...   run COMMAND with the sampler beside it; OUT is a TSV (test, peak_mib, processes);
                                                  exits with COMMAND's status; prints the largest ten at the end
  ci/peak_rss_sampler.py sample OUT               the sampler alone, until SIGTERM
  ci/peak_rss_sampler.py top FILE [N]             the largest N of a result file

OUT is what `tests/ci/ci_profile.py peaks` folds into the profile's peak_mib column, which is what a RESOURCE_LOCK or a memory slot is chosen from.
"""
import os
import signal
import subprocess
import sys
import time

KEY = b"VGPU_CI_TEST_NAME="


def process_memory_kib(pid):
    try:
        with open("/proc/%d/smaps_rollup" % pid) as f:
            for line in f:
                if line.startswith("Pss:"):
                    return int(line.split()[1])
    except (OSError, ValueError):
        pass
    try:
        with open("/proc/%d/status" % pid) as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return 0


def test_of(pid):
    try:
        with open("/proc/%d/environ" % pid, "rb") as f:
            env = f.read()
    except OSError:
        return None
    i = env.find(KEY)
    if i < 0 or (i and env[i - 1:i] != b"\0"):
        return None
    return env[i + len(KEY):].split(b"\0", 1)[0].decode("utf-8", "replace")


def scan(peaks, me):
    now = {}
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == me:
            continue
        name = test_of(int(d))
        if name:
            kib, n = now.get(name, (0, 0))
            now[name] = (kib + process_memory_kib(int(d)), n + 1)
    for name, (kib, n) in now.items():
        old = peaks.get(name, (0, 0))
        peaks[name] = (max(old[0], kib), max(old[1], n))


def write(peaks, out):
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        f.write("test\tpeak_mib\tprocesses\n")
        for name in sorted(peaks):
            f.write("%s\t%.1f\t%d\n" % (name, peaks[name][0] / 1024.0, peaks[name][1]))
    os.replace(tmp, out)


def sample(out, interval=1.0):
    peaks, stop = {}, []
    signal.signal(signal.SIGTERM, lambda *a: stop.append(1))
    signal.signal(signal.SIGINT, lambda *a: stop.append(1))
    last = 0.0
    while not stop:
        scan(peaks, os.getpid())
        if time.time() - last > 30:
            write(peaks, out)
            last = time.time()
        time.sleep(interval)
    scan(peaks, os.getpid())
    write(peaks, out)


def top(path, n=10):
    rows = [l.rstrip("\n").split("\t") for l in open(path).read().splitlines()[1:]]
    rows.sort(key=lambda r: -float(r[1]))
    print("largest peak memory of %d tests (MiB, processes):" % len(rows))
    for r in rows[:n]:
        print("  %8s  %3s  %s" % (r[1], r[2], r[0]))
    if os.environ.get("GITHUB_STEP_SUMMARY") and rows:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write("### Peak memory per test (largest %d of %d)\n\n| MiB | processes | test |\n|---:|---:|---|\n" % (min(n, len(rows)), len(rows)))
            for r in rows[:n]:
                f.write("| %s | %s | `%s` |\n" % (r[1], r[2], r[0]))
            f.write("\n")


def main():
    a = sys.argv[1:]
    if len(a) >= 3 and a[0] == "run" and "--" in a:
        out, cmd = a[1], a[a.index("--") + 1:]
        sampler = subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__), "sample", out])
        try:
            rc = subprocess.call(cmd)
        finally:
            sampler.terminate()
            try:
                sampler.wait(30)
            except subprocess.TimeoutExpired:
                sampler.kill()
        if os.path.exists(out):
            top(out)
        sys.exit(rc)
    if len(a) == 2 and a[0] == "sample":
        sample(a[1])
    elif len(a) in (2, 3) and a[0] == "top":
        top(a[1], int(a[2]) if len(a) == 3 else 10)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
