#!/usr/bin/env python3
"""Whole-program A/B of several engine builds, alternating, pinned (round 13). Where cpu-bench.py compares two settings of one build, this compares builds
(for "with and without the patch": the same mode and program, two shim directories).

  ab-builds.py --pairs 5 --cpu 2 --gpu nvidia/rtx5090 --mode turbo --prog "gemv=bin/bench_fp4 gemv full" --prog "gemm=bin/bench_fp4 gemm full" \
      name1=path/to/shim name2=path/to/shim ...

A build may carry its own mode: name=path/to/shim:turbo (or :simple), so that one invocation alternates modes as well as builds.

Each round runs every build once per program, builds in a rotating order (so no build is always first), one process per run, VGPU_THREADS=1, `taskset -c <cpu>`.
A run counts when the program exits 0 and prints PASS and no FAIL. Reported per program and build: median process CPU time (user+sys, wait4), median `kernel_s=`
if the program prints it, the range over the rounds, the median of the per-round ratio to the first build, and the set of `checksum=` values seen (equal values
across builds are the same-bits evidence for the program's output). stdlib only.
"""
import argparse
import os
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import time


def run(argv, shim, args, mode):
    env = {k: v for k, v in os.environ.items() if not k.startswith("VGPU_")}
    env.update(LD_LIBRARY_PATH=os.path.abspath(shim), VGPU_QUIET="1", VGPU_GPU=args.gpu, VGPU_THREADS=str(args.threads), VGPU_ENTERPRISE_MODE=mode)
    if args.env:
        for kv in args.env.split(","):
            k, v = kv.split("=", 1)
            env[k] = v
    cmd = (["taskset", "-c", str(args.cpu)] if args.cpu is not None else []) + argv
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        t0 = time.monotonic()
        p = subprocess.Popen(cmd, env=env, stdout=out, stderr=err, stdin=subprocess.DEVNULL)
        _, status, ru = os.wait4(p.pid, 0)
        wall = time.monotonic() - t0
        out.seek(0)
        so = out.read().decode("utf-8", "replace")
    rc = os.waitstatus_to_exitcode(status)
    ok = rc == 0 and re.search(r"\bPASS\b", so) and not re.search(r"\bFAIL\b", so)
    ks = re.search(r"kernel_s=([0-9.]+)", so)
    cs = re.search(r"checksum=([0-9a-f]+)", so)
    return ok, ru.ru_utime + ru.ru_stime, wall, float(ks.group(1)) if ks else None, cs.group(1) if cs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=5)
    ap.add_argument("--cpu", type=int, default=None)
    ap.add_argument("--gpu", default="nvidia/rtx5090")
    ap.add_argument("--mode", default="turbo", help="VGPU_ENTERPRISE_MODE (simple or turbo)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--env", default="", help="extra VAR=value,VAR=value for every run")
    ap.add_argument("--prog", action="append", required=True, help='"name=command line"')
    ap.add_argument("builds", nargs="+", help="name=shim-dir")
    args = ap.parse_args()
    builds = []
    for b in args.builds:
        name, spec = b.split("=", 1)
        shim, _, mode = spec.partition(":")
        builds.append((name, shim, mode or args.mode))
    progs = [(p.split("=", 1)[0], shlex.split(p.split("=", 1)[1])) for p in args.prog]
    res = {(pn, bn): [] for pn, _ in progs for bn, _, _ in builds}
    for r in range(args.pairs):
        order = builds[r % len(builds):] + builds[:r % len(builds)]
        for pn, argv in progs:
            for bn, shim, mode in order:
                ok, cpu, wall, ks, cs = run(argv, shim, args, mode)
                if not ok:
                    print("FAILED run: %s %s round %d" % (pn, bn, r), file=sys.stderr)
                    continue
                res[(pn, bn)].append((cpu, wall, ks, cs, r))
    print("| program | build | median CPU s | range | median kernel s | kernel range | median ratio to %s (CPU) | ratio (kernel) | checksums |" % builds[0][0])
    print("| --- | --- | ---: | --- | ---: | --- | ---: | ---: | --- |")
    for pn, _ in progs:
        base = {x[4]: x for x in res[(pn, builds[0][0])]}
        for bn, _, _ in builds:
            v = res[(pn, bn)]
            if not v:
                print("| %s | %s | no valid run |" % (pn, bn))
                continue
            cpus = [x[0] for x in v]
            kss = [x[2] for x in v if x[2] is not None]
            rc = [x[0] / base[x[4]][0] for x in v if x[4] in base]
            rk = [x[2] / base[x[4]][2] for x in v if x[4] in base and x[2] and base[x[4]][2]]
            cs = sorted({x[3] for x in v if x[3]})
            print("| %s | %s | %.3f | %.3f-%.3f | %s | %s | %.3f | %s | %s |" % (
                pn, bn, statistics.median(cpus), min(cpus), max(cpus),
                "%.3f" % statistics.median(kss) if kss else "-", "%.3f-%.3f" % (min(kss), max(kss)) if kss else "-",
                statistics.median(rc) if rc else float("nan"), "%.3f" % statistics.median(rk) if rk else "-", " ".join(cs)))


if __name__ == "__main__":
    main()
