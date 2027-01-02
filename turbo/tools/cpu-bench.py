#!/usr/bin/env python3
"""CPU-turbo benchmark: each bench_turbo workload under two switch settings, alternating, pinned, median of N pairs.

Run through turbo/tools/cpu-bench.sh (which uses `python3 -I`); stdlib only. Method, in short:

  * one process per run: `bench_turbo <workload> full` (turbo/files/tools/bench/kernels/bench_turbo.cu, tolerance-checked,
    PASS or the run does not count), on the engine in --build (its shim/ directory), one simulator thread, pinned to one CPU;
  * the two settings (A and B) alternate A B A B ... for --pairs pairs, so drift in the machine hits both alike;
  * the per-pair ratio B/A is what is reported (median, min and max over the pairs), next to each side's median wall time,
    process CPU time, and warp-instructions per CPU second (instructions from one VGPU_COUNTERS run per side: they are exact
    and deterministic, and they may differ between A and B when a sequence is collapsed);
  * an A/A control (--a exact --b exact) is the noise floor: a difference is believed only when it is well outside it.

Settings (--a / --b): a name below, or a comma separated list of VAR=value.
  exact    nothing set: the default exact engine
  tc0      VGPU_TC_EXACT=0           sequential tensor sums (the interim "turbo" for tensor workloads)
  mufu0    VGPU_MUFU_EXACT=0         host-precision math in place of the MUFU model
  interim  VGPU_TC_EXACT=0,VGPU_MUFU_EXACT=0     what turbo means until the CPU-turbo kernels land
  turbo    VGPU_ENTERPRISE_MODE=turbo,VGPU_TC_EXACT=0   CPU turbo (the new kernels; what --mode turbo sets)

--programs FILE times other programs with the same method: FILE is a JSON list of {"name", "argv", "cwd"[, "gpu"]} (already built; "gpu" is
VGPU_GPU for that program, as the HIP set needs). A run
counts when the program exits 0, prints PASS at least once and never prints FAIL (its own check); `worst_err_over_bound=` is read
when the program prints it. scripts/bench-modes.sh builds the list for the whole-program set.
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(ROOT, "turbo", "files", "tools", "bench", "kernels", "bench_turbo.cu")
NVCC_ARCH = "sm_90"  # default: the default profile is nvidia/h100; the engine runs this SASS under the Hopper tensor rule

MODES = {
    "exact": {},
    "tc0": {"VGPU_TC_EXACT": "0"},
    "mufu0": {"VGPU_MUFU_EXACT": "0"},
    "interim": {"VGPU_TC_EXACT": "0", "VGPU_MUFU_EXACT": "0"},
    "turbo": {"VGPU_ENTERPRISE_MODE": "turbo", "VGPU_TC_EXACT": "0"},
}
GROUPS = [
    ("tensor", ["wmma_f16", "wmma_bf16", "wmma_tf32", "mma_f16", "mma_bf16", "mma_tf32"]),
    ("half", ["hfma2_f16", "hfma2_bf16", "cvt"]),
    ("sfu", ["rcp", "rsqrt", "sqrt", "ex2", "lg2", "sin", "cos", "tanh", "fdiv"]),
    ("mix", ["ml_mix"]),
]
ALL = [w for _, ws in GROUPS for w in ws]
PROGRAMS = {}  # --programs: name -> {"argv": [...], "cwd": dir}
MIX = ("fp16", "fp32", "fp64", "int", "cvt", "ctrl", "mem", "tensor", "misc")  # the instruction classes of a VGPU_COUNTERS run


def die(msg):
    print("cpu-bench: " + msg, file=sys.stderr)
    sys.exit(2)


def parse_mode(spec):
    if spec in MODES:
        return dict(MODES[spec])
    env = {}
    for item in spec.split(","):
        if "=" not in item:
            die("unknown setting '%s' (names: %s, or VAR=value,...)" % (spec, ", ".join(MODES)))
        k, v = item.split("=", 1)
        env[k] = v
    return env


def binary(args):
    """The cached bench_turbo for this source (built once with nvcc, no GPU needed), like ~/.cache/vgpu-bench."""
    with open(SRC, "rb") as f:
        key = hashlib.sha256(f.read() + args.arch.encode()).hexdigest()[:16]
    cache = args.cache or os.environ.get("VGPU_BENCH_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "vgpu-bench")
    out = os.path.join(cache, "bench_turbo." + key)
    if args.bin:
        return args.bin
    if os.path.exists(out):
        return out
    nvcc = os.environ.get("VGPU_NVCC") or shutil.which("nvcc")
    if not nvcc:
        die("no cached binary %s and no nvcc to build it (build on a host with nvcc, copy it here)" % out)
    os.makedirs(cache, exist_ok=True)
    cmd = [nvcc, "-std=c++17", "-O2", "-arch=" + args.arch, "-cudart", "shared", "-Xcompiler", "-ffp-contract=off",
           "-Wno-deprecated-gpu-targets", SRC, "-o", out + ".tmp"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        die("nvcc failed:\n" + r.stdout + r.stderr)
    os.replace(out + ".tmp", out)
    return out


def clean_env(args, mode):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("VGPU_", "BENCH_TURBO"))}
    env["LD_LIBRARY_PATH"] = os.path.join(os.path.abspath(args.build), "shim")
    env["VGPU_QUIET"] = "1"
    env["VGPU_GPU"] = args.gpu
    env["VGPU_THREADS"] = str(args.threads)
    if args.scale != 1.0:
        env["BENCH_TURBO_SCALE"] = repr(args.scale)
    env.update(mode)
    return env


def run_once(args, binpath, workload, mode, counters=False):
    env = clean_env(args, mode)
    if PROGRAMS.get(workload, {}).get("gpu"):  # a program of another vendor (the HIP set: amd/mi300x)
        env["VGPU_GPU"] = PROGRAMS[workload]["gpu"]
    if counters:
        env["VGPU_COUNTERS"] = "1"
        env["VGPU_SASS_LOG"] = "1"
    prog = PROGRAMS.get(workload)
    argv = ([] if args.cpu is None else ["taskset", "-c", str(args.cpu)]) + ([] if not args.nice else ["nice", "-n", "19"]) \
        + (prog["argv"] if prog else [binpath, workload, args.size])
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        t0 = time.monotonic()
        p = subprocess.Popen(argv, env=env, stdout=out, stderr=err, stdin=subprocess.DEVNULL, cwd=prog["cwd"] if prog else None)
        timer = threading.Timer(args.timeout, p.kill)
        timer.start()
        _, status, ru = os.wait4(p.pid, 0)
        wall = time.monotonic() - t0
        timer.cancel()
        rc = os.waitstatus_to_exitcode(status)
        out.seek(0)
        err.seek(0)
        so, se = out.read().decode("utf-8", "replace"), err.read().decode("utf-8", "replace")
    if prog:  # the program's own verdict, counted as the public engine's suite runner counts it: PASS(ED) and FAIL(ED), any case
        verdicts = [v.upper()[:4] for v in re.findall(r"\b(PASS(?:ED)?|FAIL(?:ED)?)\b", so + se, re.I)]
        ok = rc == 0 and "PASS" in verdicts and "FAIL" not in verdicts
        e = re.search(r"worst_err_over_bound=([0-9.eE+-]+)", so)
        return {"ok": ok, "rc": rc, "wall": wall, "cpu": ru.ru_utime + ru.ru_stime, "dev_cpu": None,
                "err": float(e.group(1)) if e else None, "stdout": so, "stderr": se}
    ok = rc == 0 and so.rstrip().endswith("PASS")
    m = re.search(r"device_cpu_s=([0-9.]+) device_wall_s=([0-9.]+).*worst_err_over_bound=([0-9.]+)", so)
    return {"ok": ok, "rc": rc, "wall": wall, "cpu": ru.ru_utime + ru.ru_stime,
            "dev_cpu": float(m.group(1)) if m else None, "err": float(m.group(3)) if m else None,
            "stdout": so, "stderr": se}


def instructions(stderr):
    """Warp instructions: the sum of inst_executed over every kernel block of a VGPU_COUNTERS run (not thread_inst_executed, which
    the same line prints: until 2026-11-19 this summed both, so older tables show warp + thread instructions under this name)."""
    return sum(int(x) for x in re.findall(r"(?<!thread_)inst_executed=(\d+)", stderr))


def mix(stderr):
    """Thread instructions by class (the `mix` lines of a VGPU_COUNTERS run), summed over every launch, and the tensor issues."""
    out = {c: sum(int(x) for x in re.findall(r"\b%s=(\d+)" % c, stderr)) for c in MIX}
    out["tensor_issues"] = sum(int(x) for x in re.findall(r"tensor issues=(\d+)", stderr))
    return out


def path(stderr):
    """Which engine ran the kernels (the VGPU_SASS_LOG lines of the counters run): the card's machine code (SASS, where the turbo
    kernels are) or the fatbin's PTX, and why. A program whose binary is not built for the simulated card's architecture runs as PTX."""
    sass = sorted(set(re.findall(r"running SASS: an (sm_\d+) cubin", stderr)))
    ptx = sorted(set(re.findall(r"running PTX instead of SASS: (.*)", stderr)))
    if sass and ptx:
        return "SASS (%s) and PTX (%s)" % (", ".join(sass), "; ".join(ptx)[:120])
    # Neither line: the fatbin holds no cubin this card can run (nvidia/src/fatbin_sass.cpp returns before it logs), so its PTX ran.
    return "SASS (%s)" % ", ".join(sass) if sass else "PTX (%s)" % ("; ".join(ptx)[:120] if ptx else "no SASS for this card in the binary")


def worst(rs):
    errs = [r["err"] for r in rs if r["err"] is not None]
    return max(errs) if errs else float("nan")


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def host_info(args):
    cpu = ""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    flags = ""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags"):
                    flags = line
                    break
    except OSError:
        pass
    wanted = ["avx2", "avx512f", "avx512bw", "avx512vl", "avx512_bf16", "avx512_vnni", "avx512_fp16", "amx_tile", "amx_bf16"]
    have = [w for w in wanted if re.search(r"\b%s\b" % w, flags)]
    rev = args.commit or subprocess.run(["git", "-C", ROOT, "rev-parse", "--short=10", "HEAD"], capture_output=True,
                                        text=True).stdout.strip() or "unknown"
    return {"cpu": cpu, "isa": have, "kernel": platform.release(), "logical_cpus": os.cpu_count(),
            "load": os.getloadavg(), "commit": rev, "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%MZ")}


def fmt_rate(r):
    return "%.2f M" % (r / 1e6) if r == r else "n/a"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", default=os.path.join(ROOT, "build", "engine-build"),
                    help="engine build directory that has shim/ (default: build/engine-build of this checkout)")
    ap.add_argument("--a", default="exact", help="setting A (default exact)")
    ap.add_argument("--b", default="interim", help="setting B (default interim; turbo once the kernels land)")
    ap.add_argument("--pairs", type=int, default=5)
    ap.add_argument("--workloads", nargs="*", default=ALL)
    ap.add_argument("--cpu", type=int, default=None, help="pin to this CPU (taskset); default: not pinned")
    ap.add_argument("--nice", action="store_true", help="run under nice -n 19")
    ap.add_argument("--threads", type=int, default=1, help="VGPU_THREADS (default 1: one core, so wall = CPU)")
    ap.add_argument("--gpu", default="nvidia/h100", help="VGPU_GPU (default nvidia/h100: the Hopper tensor rule)")
    ap.add_argument("--arch", default=NVCC_ARCH, help="nvcc -arch of the binary (default sm_90; sm_86 for --gpu nvidia/rtx3060)")
    ap.add_argument("--size", default="full", choices=["quick", "full"])
    ap.add_argument("--scale", type=float, default=1.0, help="BENCH_TURBO_SCALE: multiplies full-size iteration counts")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--no-counters", action="store_true", help="skip the instruction-counting run")
    ap.add_argument("--bin", help="bench_turbo binary (default: the cached one for this source)")
    ap.add_argument("--programs", help="JSON list of {name, argv, cwd}: time these programs in place of the bench_turbo workloads")
    ap.add_argument("--cache", help="binary cache directory (default ~/.cache/vgpu-bench)")
    ap.add_argument("--out", help="write the markdown table here")
    ap.add_argument("--json", help="write every run here")
    ap.add_argument("--title", default="")
    ap.add_argument("--commit", default="", help="commit to print (default: git rev-parse of this checkout)")
    args = ap.parse_args()

    if not os.path.isdir(os.path.join(args.build, "shim")):
        die("no shim/ in --build %s (build the engine's vgpucudart and vgpucuda targets)" % args.build)
    names = ALL
    if args.programs:
        with open(args.programs) as f:
            PROGRAMS.update({p["name"]: p for p in json.load(f)})
        names = list(PROGRAMS)
        if args.workloads is ALL:
            args.workloads = names
    for w in args.workloads:
        if w not in names:
            die("unknown workload %s (have: %s)" % (w, " ".join(names)))
    binpath = None if args.programs else binary(args)
    A, B = parse_mode(args.a), parse_mode(args.b)
    info = host_info(args)
    rows, runs, mixes, paths = [], {}, {}, {}

    for w in args.workloads:
        inst = {}
        if not args.no_counters:
            for side, mode in (("a", A), ("b", B)):
                if side == "b" and B == A:
                    inst["b"] = inst["a"]
                    continue
                r = run_once(args, binpath, w, mode, counters=True)
                inst[side] = instructions(r["stderr"]) if r["ok"] else 0
                if side == "a" and r["ok"]:
                    mixes[w] = mix(r["stderr"])
                    paths[w] = path(r["stderr"])
        res = {"a": [], "b": []}
        bad = ""
        for i in range(args.pairs):
            for side, mode in (("a", A), ("b", B)):
                r = run_once(args, binpath, w, mode)
                if not r["ok"]:
                    bad = "%s side %s: rc=%s, no PASS: %s" % (w, side, r["rc"], (r["stderr"] + r["stdout"]).strip().splitlines()[-3:])
                    res["failed"] = side
                    break
                res[side].append(r)
            if bad:
                break
        runs[w] = res
        print("%-10s %s" % (w, bad or "%d pairs done" % args.pairs), file=sys.stderr, flush=True)
        if bad:
            rows.append((w, None, bad))
            continue
        pair_ratio_wall = [b["wall"] / a["wall"] for a, b in zip(res["a"], res["b"])]
        pair_ratio_cpu = [b["cpu"] / a["cpu"] for a, b in zip(res["a"], res["b"])]
        stat = {
            "wall_a": med([r["wall"] for r in res["a"]]), "wall_b": med([r["wall"] for r in res["b"]]),
            "cpu_a": med([r["cpu"] for r in res["a"]]), "cpu_b": med([r["cpu"] for r in res["b"]]),
            "spread_a": (max(r["cpu"] for r in res["a"]) - min(r["cpu"] for r in res["a"])) / med([r["cpu"] for r in res["a"]]),
            "spread_b": (max(r["cpu"] for r in res["b"]) - min(r["cpu"] for r in res["b"])) / med([r["cpu"] for r in res["b"]]),
            "ratio_wall": med(pair_ratio_wall), "ratio_cpu": med(pair_ratio_cpu),
            "ratio_min": min(pair_ratio_cpu), "ratio_max": max(pair_ratio_cpu),
            "inst_a": inst.get("a", 0), "inst_b": inst.get("b", 0),
            "err_b": worst(res["b"]), "err_a": worst(res["a"]),
        }
        stat["rate_a"] = stat["inst_a"] / stat["cpu_a"] if stat["inst_a"] else float("nan")
        stat["rate_b"] = stat["inst_b"] / stat["cpu_b"] if stat["inst_b"] else float("nan")
        rows.append((w, stat, ""))

    lines = []
    lines.append("<!-- generated by turbo/tools/cpu-bench.sh -->")
    lines.append("%s%s vs %s, %d pairs alternating A B A B, pinned to CPU %s, VGPU_THREADS=%d, VGPU_GPU=%s, size %s%s" % (
        (args.title + ": ") if args.title else "", args.a, args.b, args.pairs, args.cpu, args.threads, args.gpu,
        "as listed" if args.programs else args.size,
        (", scale %g" % args.scale) if args.scale != 1.0 else ""))
    lines.append("")
    lines.append("Machine: %s, %d logical CPUs, kernel %s, load at start %.2f; ISA: %s; commit %s; %s." % (
        info["cpu"], info["logical_cpus"], info["kernel"], info["load"][0], " ".join(info["isa"]), info["commit"], info["date"]))
    lines.append("A = `%s` (%s), B = `%s` (%s)." % (args.a, ",".join("%s=%s" % kv for kv in A.items()) or "no switches",
                                                 args.b, ",".join("%s=%s" % kv for kv in B.items()) or "no switches"))
    lines.append("")
    lines.append("| workload | A wall s | B wall s | A CPU s | B CPU s | B/A CPU (median; min..max) | spread A / B | "
                 "A warp-instr/s | B warp-instr/s | instr A | instr B | worst err/bound B |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for w, st, why in rows:
        if st is None:
            lines.append("| %s | FAILED: %s |" % (w, why.replace("|", "/")))
            continue
        lines.append("| %s | %.2f | %.2f | %.2f | %.2f | %.3f (%.3f..%.3f) | %.1f%% / %.1f%% | %s | %s | %s | %s | %.3f |" % (
            w, st["wall_a"], st["wall_b"], st["cpu_a"], st["cpu_b"], st["ratio_cpu"], st["ratio_min"], st["ratio_max"],
            100 * st["spread_a"], 100 * st["spread_b"], fmt_rate(st["rate_a"]), fmt_rate(st["rate_b"]),
            "{:,}".format(st["inst_a"]), "{:,}".format(st["inst_b"]), st["err_b"]))
    good = [st for _, st, _ in rows if st]
    if good:
        lines.append("")
        lines.append("Largest |B/A - 1| over the workloads: %.1f%%; largest spread (max-min over median CPU time of one side): %.1f%%." % (
            100 * max(abs(st["ratio_cpu"] - 1) for st in good), 100 * max(max(st["spread_a"], st["spread_b"]) for st in good)))
        if args.a == args.b:
            lines.append("This is an A/A control (the same setting on both sides): the largest |B/A - 1| is the noise floor.")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"host": info, "a": args.a, "b": args.b, "args": vars(args), "mix": mixes, "path": paths,
                       "inst": {w: [st["inst_a"], st["inst_b"]] for w, st, _ in rows if st},
                       "failed": {w: res["failed"] for w, res in runs.items() if "failed" in res},
                       "runs": {w: {s: [{k: v for k, v in r.items() if k not in ("stdout", "stderr")} for r in res[s]]
                                    for s in ("a", "b")} for w, res in runs.items()}}, f, indent=1)
    sys.exit(1 if any(st is None for _, st, _ in rows) else 0)


if __name__ == "__main__":
    main()
