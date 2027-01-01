#!/usr/bin/env python3
"""The turbo error as a number in CI: runs `turbo_error --force-level all`, holds it to the documented bounds, writes the worst-error table.

  scripts/turbo-error-report.py <turbo_error binary> [docs/turbo-cpu-results.md]     (run with python3 -I; stdlib only)

turbo_error itself exits 1 when a kernel leaves the bound compiled into its case. This adds what the binary cannot know:
  * the bound of every case it ran must be the one in the "Error bounds" table of docs/turbo-cpu-results.md, so a bound loosened in the code
    without the document saying so fails here (only the ulp bound is compared: it is the column turbo_error prints);
  * a run that checked nothing (a CPU without AVX2, an empty registry) fails instead of passing with no rows;
  * one row per case, the worst over the levels this CPU has, goes to the job summary ($GITHUB_STEP_SUMMARY) with the raw table under it.
Exit: 0 all within the documented bounds, 1 otherwise.
"""
import os
import re
import subprocess
import sys

ROW = re.compile(r"^(\S+\.\S+)\s+(avx2|avx512|bf16)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\d+)\s+(pass|FAIL|SKIP|ERROR|EMPTY)\b(.*)$")
DOC = re.compile(r"^\|\s*`([a-z0-9_]+\.[a-z0-9_]+)`\s*\|[^|]*\|\s*([0-9.]+)\s*\|")


def documented(path):
    """case -> ulp bound, from the rows of the "Error bounds" table (first cell a case name in backticks, third cell the bound)."""
    doc = {}
    with open(path) as f:
        for m in filter(None, map(DOC.match, f)):
            doc.setdefault(m.group(1), float(m.group(2)))   # the bounds table comes first; a later table that names a case does not redefine it
    return doc


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    doc_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "turbo-cpu-results.md")
    run = subprocess.run([sys.argv[1], "--force-level", "all"], capture_output=True, text=True)
    raw = run.stdout + run.stderr
    print(raw, end="")
    rows = [m.groups() for m in map(ROW.match, raw.splitlines()) if m]
    doc = documented(doc_path)

    problems = []
    if run.returncode:
        problems.append("turbo_error exited %d: a bound compiled into a case is exceeded (rows marked FAIL, ERROR or EMPTY)" % run.returncode)
    if not any(r[8] == "pass" for r in rows):
        problems.append("no case passed: nothing was checked on this machine")
    cases = {}
    for name, level, samples, ulp, bound, abs_err, rel, cls, status, note in rows:
        c = cases.setdefault(name, {"bound": float(bound), "ulp": 0.0, "abs": 0.0, "at": "-", "cls": 0, "levels": []})
        c["levels"].append(level if status == "pass" else "%s %s" % (level, status))
        if status == "SKIP":
            continue
        c["cls"] += int(cls)
        c["abs"] = max(c["abs"], float(abs_err))
        if float(ulp) > c["ulp"]:
            c["ulp"], c["at"] = float(ulp), level
    for name, c in sorted(cases.items()):
        if name not in doc:
            problems.append("%s has no row in the Error bounds table of %s" % (name, os.path.basename(doc_path)))
        elif doc[name] != c["bound"]:
            problems.append("%s: the code's bound is %g ulp, the documented bound is %g ulp" % (name, c["bound"], doc[name]))
    not_run = sorted(set(doc) - set(cases))

    levels = sorted({r[1] for r in rows}, key=["avx2", "avx512", "bf16"].index)
    md = ["### Turbo error against the documented bounds", ""]
    md.append("`turbo_error --force-level all`: %d case runs at %d level(s) (%s) on `%s`. Bounds: `docs/turbo-cpu-results.md`, \"Error bounds\"." % (
        len(rows), len(levels), ", ".join(levels) or "none", cpu_name()))
    md.append("Errors are against the exact engine's kernel (the tensor cases: against the f64 sum). Worst ulp: over the samples the ulp bound holds "
              "(for `sfu.lg2`, `sin`, `cos`, `tanh` an absolute error of at most 2^-21 = 4.8e-7 passes whatever its ulp). "
              "Worst absolute is over every sample and grows with the size of the results: it is the number to read for `sin` and `cos`, whose results are at most 1.")
    md += ["", "| case | bound (ulp) | worst ulp (level) | worst absolute | class errors | levels |", "| --- | ---: | ---: | ---: | ---: | --- |"]
    for name, c in sorted(cases.items()):
        md.append("| `%s` | %g | %.4g (%s) | %.3g | %d | %s |" % (name, c["bound"], c["ulp"], c["at"], c["abs"], c["cls"], ", ".join(c["levels"])))
    md.append("")
    if not_run:
        md.append("Documented but not built here (the compiler cannot build their kernels): %s." % ", ".join("`%s`" % n for n in not_run))
    md.append("**%s**" % ("FAILED: " + "; ".join(problems) if problems else "All within the documented bounds."))
    md += ["", "<details><summary>turbo_error output</summary>", "", "```", raw.rstrip(), "```", "", "</details>", ""]
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write("\n".join(md) + "\n")
    for p in problems:
        print("turbo-error-report: " + p, file=sys.stderr)
    sys.exit(1 if problems else 0)


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            return next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        return "unknown CPU"


if __name__ == "__main__":
    main()
