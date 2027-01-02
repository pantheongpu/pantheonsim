#!/usr/bin/env python3
"""The per-test CI profile (tests/ci/test-profile.tsv): what each ctest test is, what it costs and which sanitizer jobs run it on a pull request.

Standard library only. Sub-commands:

  ci_profile.py seed --logs LOGDIR [--out FILE]
      Rebuilds the classification columns from the CMake files, the test sources and the ctest logs of CI jobs in LOGDIR
      (files named <label>-<job>.log, the job being unit, asan, tsan, ml or amdco; asan shards share a label). The columns a person edited
      (asan_pr, tsan_pr, lock, mem_mib, note) are kept for tests already in FILE.
  ci_profile.py durations --logs LOGDIR [--out FILE]
      Refreshes only the wall-time columns (median over the logs) and the jobs/skipped columns.
  ci_profile.py rebalance              recomputes the ASan shard columns (greedy, longest test first onto the lightest shard) from the durations
  ci_profile.py predict                prints each shard's predicted minutes (sums of measured seconds at ctest -j1)
  ci_profile.py verify                 structure checks, no ctest needed (tests/lint/check_ci_profile.py)
  ci_profile.py check-ctest BUILD [--subset]
                                    every ctest test of BUILD has a row (and, without --subset, every row is a test)
  ci_profile.py peaks FILE...          folds ci/peak_rss_sampler.py output into peak_mib
  ci_profile.py ctest-resources GIB    the --resource-spec-file JSON for tests with mem_mib (VGPU_CTEST_MEMORY=ON)
  ci_profile.py names                  prints the tests in the profile, one per line

Every column that is a guess says so in docs/ci/ci-test-audit.md; the wall times are measured (ctest's own timing in CI logs).
"""
import argparse
import collections
import json
import pathlib
import re
import statistics
import sys
import zlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
TSV = ROOT / "tests/ci/test-profile.tsv"
# (patch 0210) The rows of the turbo layer's tests: read with TSV's as one profile, written back to their own file.
TURBO_TSV = ROOT / "tests/ci/test-profile-turbo.tsv"
# A row whose note starts so is of a test that not every machine or compiler registers: check-ctest does not ask for the test.
OPTIONAL = "registered only"
# The first columns are the ones CMakeLists.txt reads (labels, lock, memory); the order is part of the contract (see "The CI profile" there).
COLUMNS = ["test", "asan_pr", "tsan_pr", "asan_full", "tsan_full", "asan_pr_shard", "asan_full_shard", "pure", "threads", "lock", "mem_mib",
           "kind", "normal_s", "asan_s", "tsan_s", "ml_s", "amdco_s", "jobs", "skipped_in", "peak_mib", "evidence", "note"]
EDITED = ["asan_pr", "tsan_pr", "asan_full", "tsan_full", "lock", "mem_mib", "peak_mib", "note"]
ASAN_SHARDS = 3
# CI job name (as the log's job is named in the workflow) -> column
JOB_COLUMN = {"unit": "normal_s", "asan": "asan_s", "tsan": "tsan_s", "ml": "ml_s", "amdco": "amdco_s"}
JOB_LABEL = {"unit": "build+unit", "asan": "asan", "tsan": "tsan", "ml": "ml", "amdco": "amd-code-objects"}
LINE = re.compile(r"\d+/\d+ Test\s+#\d+: (\S+) \.+\s*(\*{0,3}[A-Za-z ]+?)\s+([\d.]+) sec")


def read_logs(logdir):
    """{job: [{test: (status, seconds)}]} from files named <anything>-<job>[N].log (asan shards are merged per run label)."""
    runs = collections.defaultdict(lambda: collections.defaultdict(dict))   # job -> run label -> test -> (status, s)
    for f in sorted(pathlib.Path(logdir).glob("*.log")):
        m = re.match(r"(.+?)-(unit|asan|tsan|ml|amdco)\d*\.log$", f.name)
        if not m:
            continue
        label, job = m.groups()
        for line in f.read_text(errors="replace").splitlines():
            t = LINE.search(line)
            if t:
                runs[job][label][t.group(1)] = (t.group(2).strip(), float(t.group(3)))
    return runs


def parse_cmake():
    """Test name templates -> list of text the test's command is made of, from add_test, vgpu_unit_test and add_executable calls."""
    text = (ROOT / "CMakeLists.txt").read_text()
    text = re.sub(r"(?m)^\s*#.*$", "", text)
    calls = []
    for m in re.finditer(r"\b(add_test|vgpu_unit_test|add_executable|target_sources)\s*\(", text):
        depth, i = 1, m.end()
        while depth and i < len(text):
            depth += {"(": 1, ")": -1}.get(text[i], 0)
            i += 1
        calls.append((m.group(1), text[m.end():i - 1]))
    exe_src = {}
    tests = []   # (regex of the name, command text)
    for kind, body in calls:
        words = body.split()
        if not words:
            continue
        if kind == "vgpu_unit_test":
            exe_src.setdefault(words[0], []).extend(words[1:2] or ["tests/unit/%s.cpp" % words[0]])
            tests.append((re.escape(words[0]), words[0]))
        elif kind in ("add_executable", "target_sources"):
            srcs = [w for w in words[1:] if re.search(r"\.(cpp|cc|c|cu)$", w)]
            exe_src.setdefault(words[0], []).extend(srcs)
        elif kind == "add_test" and words[0] == "NAME" and len(words) > 1:
            name = words[1]
            rx = "^" + re.sub(r"\\\$\\\{[^}]*\\\}|\\\$\\\{.*?\\\}", ".+", re.escape(name).replace(r"\$", "$")) + "$"
            rx = "^" + re.sub(r"\$\{[^}]*\}", ".+", name.replace(".", r"\.")) + "$"
            cmd = body.split("COMMAND", 1)[1] if "COMMAND" in body else ""
            tests.append((rx, cmd))
    return exe_src, tests


_INDEX = {}


def find_file(rel, script_dir=None):
    """A file named in a command or script: by its path from the root, or, when it starts with a shell variable, by its base name
    (the unique one, or the one under the script's own directory)."""
    rel = rel.replace("${CMAKE_SOURCE_DIR}/", "")
    if not re.search(r"[$]", rel) and (ROOT / rel).is_file():
        return ROOT / rel
    if script_dir is not None and not re.search(r"[$]", rel) and (script_dir / rel).is_file():
        return script_dir / rel
    if not _INDEX:
        for p in ROOT.rglob("*"):
            if p.is_file() and p.suffix in (".cu", ".cpp", ".cc", ".c", ".py", ".sh", ".hip") and ".git" not in p.parts and "build" not in p.parts[:1]:
                _INDEX.setdefault(p.name, []).append(p)
    c = _INDEX.get(rel.rsplit("/", 1)[-1], [])
    if len(c) == 1:
        return c[0]
    if c and script_dir is not None:
        near = [x for x in c if script_dir in x.parents or x.parent == script_dir]
        if near:
            return near[0]
    return None


THREAD_RX = re.compile(r"std::j?thread\b(?!::)|pthread_create|std::async\b|\bfork\s*\(\s*\)|#\s*pragma\s+omp|\bomp_|threading\.Thread|"
                       r"multiprocessing|concurrent\.futures|ThreadPool|\bmpirun\b|\btorchrun\b|\bsrun\b|ProcessPoolExecutor|std::barrier")
SRC_REF = re.compile(r"[\w./${}-]+\.(?:cu|cpp|cc|c|py|sh|hip)\b")


def executables_of(name, command, exe_src):
    """The test executables a test runs: those its command names (or, for a name with a ${variable}, the few that fit), else its own name
    or its name without the variant suffix."""
    found = []
    for w in re.findall(r"[\w./${}-]+", command):
        if w in exe_src:
            found.append(w)
        elif "${" in w and not w.startswith("${CMAKE") and "/" not in w:
            rx = "^" + re.sub(r"\$\{[^}]*\}", ".+", w) + "$"
            fits = [k for k in exe_src if re.match(rx, k)]
            if 0 < len(fits) <= 4:
                found += fits
    if not found:
        base = re.sub(r"(_shard_\d+of\d+|_shards_partition|_gfx\d+|_simd_\w+|_tier0|_jit\w*|_notier|_pages0|_fastpath0|_switched_on|_plain)$", "", name)
        found = [n for n in (name, base) if n in exe_src][:1]
    return found


def evidence_for(name, command, exe_src, depth=2):  # -> (first thread primitive, files read, their text)
    """Files the test runs (its executables' sources, its script and what the script names) and the first thread primitive found."""
    todo, seen, hit, blob = [], set(), "", [command]
    for e in executables_of(name, command, exe_src):
        todo += [(s, 0, None) for s in exe_src[e]]
    for w in re.findall(r"[\w./${}-]+", command):
        if re.search(r"\.(sh|py)$", w):
            todo.append((w, 0, None))
    scripts = 0
    while todo:
        rel, d, sd = todo.pop()
        p = find_file(rel, sd)
        if not p or p in seen:
            continue
        seen.add(p)
        scripts += 1
        t = p.read_text(errors="replace")
        blob.append(t)
        t_nocomment = re.sub(r"(?m)^\s*(//|#(?!\s*pragma)).*$", "", t)
        m = THREAD_RX.search(t_nocomment)
        if not m and p.suffix == ".sh" and re.search(r"(?m)&\s*$", t_nocomment) and re.search(r"\bwait\b", t_nocomment):
            m = re.search(r"(?m)&\s*$", t_nocomment)
        if m and not hit:
            hit = "%s: %s" % (p.relative_to(ROOT), m.group(0).strip()[:30])
        if d < depth:
            for r in SRC_REF.findall(t_nocomment):
                todo.append((r, d + 1, p.parent))
    return hit, scripts, "\n".join(blob)


DIGEST = re.compile(r"(same_bits|binades|rdna2_trans|^test_(hevc|h264|mpeg2|decode)|^test_nvenc_|matrix_fast|packed_math|mfma_math|codeobject_same_bits)")
DUP_ARCH = re.compile(r"^(test_amd_gcn_(?:memruns|atomics|narrowruns|threads))_(gfx\d+)$")


def best_command(name, templates):
    """The command of the add_test whose NAME matches, preferring an exact name, then the template with the most literal characters (a name
    made wholly of ${variables} matches everything and says nothing)."""
    best, score = "", 0
    for rx, c in templates:
        if re.match(rx, name):
            lit = len(rx.replace(".+", "")) - 2
            if lit >= 4 and lit > score:
                best, score = c, lit
    return best


def classify(name):
    if name.startswith("lint_") or name.endswith("_shards_partition") or "selftest" in name:
        return "lint"
    if DIGEST.search(name):
        return "digest"
    if name.startswith(("e2e_", "amd_", "pantheon_workloads", "ollama", "app_smoke")):
        return "e2e"
    if name.startswith("test_"):
        return "unit"
    return "tool"


def median(xs):
    return round(statistics.median(xs), 2) if xs else ""


def collect(logdir):
    runs = read_logs(logdir)
    stats = {}   # test -> {col: seconds}, jobs run, jobs skipped
    for job, per_label in runs.items():
        col = JOB_COLUMN[job]
        times = collections.defaultdict(list)
        status = collections.defaultdict(set)
        for label, d in per_label.items():
            for t, (st, s) in d.items():
                status[t].add("skip" if "Skipped" in st else "run")
                if "Skipped" not in st:
                    times[t].append(s)
        for t in status:
            e = stats.setdefault(t, {"jobs": set(), "skipped": set()})
            if t in times:
                e[col] = median(times[t])
                e["jobs"].add(JOB_LABEL[job])
            else:
                e["skipped"].add(JOB_LABEL[job])
    return stats


def read_tsv(path=TSV):
    rows = {}
    if pathlib.Path(path).exists():
        lines = pathlib.Path(path).read_text().splitlines()
        head = lines[0].split("\t")
        for l in lines[1:]:
            f = l.split("\t")
            f += [""] * (len(head) - len(f))
            rows[f[0]] = dict(zip(head, f))
    if pathlib.Path(path) == TSV:
        rows.update(read_tsv(TURBO_TSV))
    return rows


def write_tsv(rows, path=TSV):
    if pathlib.Path(path) == TSV and TURBO_TSV.exists():
        turbo = read_tsv(TURBO_TSV)
        write_tsv({t: r for t, r in rows.items() if t in turbo}, TURBO_TSV)
        rows = {t: r for t, r in rows.items() if t not in turbo}
    out = ["\t".join(COLUMNS)]
    for name in sorted(rows):
        r = rows[name]
        # CMake reads this file as a list: no ; [ ] in a field.
        out.append("\t".join(re.sub(r"[;\[\]\t]", ",", str(r.get(c, ""))) for c in COLUMNS))
    pathlib.Path(path).write_text("\n".join(out) + "\n")


# What the full TSan job has always left out: the golden-digest tests of the AMD executor and the video codecs (one thread each, nothing in their sources
# starts another; the old `single_thread` list of ci.yml).
TSAN_LEFT_OUT = re.compile(r"^(test_amd_gcn_same_bits|test_amd_gcn_gather_same_bits(_shard_\d+of\d+)?|test_amd_gcn_tier_same_bits(_shard_\d+of\d+)?|"
                           r"test_amd_gcn_memory_same_bits(_shard_\d+of\d+)?|test_amd_gcn_packed_same_bits|test_amd_matrix_fast(_shard_\d+of\d+)?|"
                           r"test_decode_same_bits|test_hevc_decode|test_h264_decode|test_mpeg2_decode|test_nvenc_.*|pantheon_workloads)$")
# The lint tests that read built libraries or the compiler's object files (read from their scripts); the other lint tests read the source tree only,
# and are what the lint-only CI job runs after configuring.
LINT_NEEDS_BUILD = {"lint_odr_globals", "lint_ptx_word_moves_aligned", "lint_shim_dynsyms", "lint_shim_symbols", "lint_static_tls",
                    "lint_hot_unit_layout", "lint_header_exports"}
# Tests registered by the CI machinery itself; they have no CI log lines until a run has them.
EXTRA = {"lint_ci_profile": "lint", "lint_changed_paths": "lint", "lint_ci_shards": "lint", "lint_peak_sampler": "lint", "pantheon_workloads": "e2e"}


def seed(args):
    stats = collect(args.logs)
    for n in EXTRA:
        stats.setdefault(n, {"jobs": set(), "skipped": set()})
    exe_src, templates = parse_cmake()
    old = read_tsv(args.out)
    rows = {}
    for name, st in sorted(stats.items()):
        r = {"test": name}
        kind = EXTRA.get(name) or classify(name)
        cmd = best_command(name, templates)
        if not cmd:   # sharded and variant names: look for the base name
            base = re.sub(r"(_shard_\d+of\d+|_shards_partition|_gfx\d+|_simd_\w+|_tier0|_jit\w*|_notier|_pages0|_fastpath0|_switched_on|_plain)$", "", name)
            cmd = best_command(base, templates)
        hit, files, blob = evidence_for(name, cmd, exe_src)
        if kind == "lint" and (name in LINT_NEEDS_BUILD or name.endswith("_shards_partition")):   # the partition tests run the built test binary
            kind = "lint_build"   # reads the build directory: not for the lint-only job
        r["kind"] = kind
        r["pure"] = "yes" if kind in ("lint", "lint_build", "digest") else "no"
        if r["pure"] == "yes":
            r["threads"] = "no"
        elif hit:
            r["threads"] = "yes"
        elif files:
            r["threads"] = "no"
        else:
            r["threads"] = "unknown"
        if r["pure"] == "yes":
            r["evidence"] = "pure computation or lint: not looked for"
        else:
            r["evidence"] = hit or ("%d file(s) read, none starts a thread" % files if files else "no source found for this test's command")
        for col in ("normal_s", "asan_s", "tsan_s", "ml_s", "amdco_s"):
            r[col] = st.get(col, "")
        r["jobs"] = ",".join(sorted(st["jobs"]))
        r["skipped_in"] = ",".join(sorted(st["skipped"]))
        dup = DUP_ARCH.match(name) and (st.get("asan_s") or 0) > 2
        r["note"] = "per-architecture duplicate of %s" % DUP_ARCH.match(name).group(1) if dup else ""
        sanitized = r["pure"] == "no" and not dup
        r["asan_pr"] = "yes" if sanitized else "no"
        r["tsan_pr"] = "yes" if sanitized and r["threads"] in ("yes", "unknown") else "no"
        r["asan_full"] = "no" if name == "pantheon_workloads" else "yes"
        r["tsan_full"] = "no" if TSAN_LEFT_OUT.match(name) else "yes"
        r["lock"] = r["mem_mib"] = r["peak_mib"] = ""
        for c in EDITED:
            if name in old and old[name].get(c, "") != "":
                r[c] = old[name][c]
        rows[name] = r
    assign_shards(rows)
    write_tsv(rows, args.out)
    print("wrote %d rows to %s" % (len(rows), args.out))


def durations(args):
    stats = collect(args.logs)
    rows = read_tsv(args.out)
    for name, st in stats.items():
        if name in rows:
            for col in ("normal_s", "asan_s", "tsan_s", "ml_s", "amdco_s"):
                if col in st:
                    rows[name][col] = st[col]
            rows[name]["jobs"] = ",".join(sorted(st["jobs"]))
            rows[name]["skipped_in"] = ",".join(sorted(st["skipped"]))
    assign_shards(rows)
    write_tsv(rows, args.out)
    print("refreshed %d of %d rows; shards rebalanced" % (sum(1 for n in stats if n in rows), len(rows)))


def weight(r):
    """Seconds a test takes under ASan, ctest -j1 (the median of the logs); a test that never ran there counts one second."""
    try:
        return max(float(r["asan_s"]), 1.0)
    except ValueError:
        return 1.0


def balance(rows, names, n):
    """Longest-processing-time-first: each test, heaviest first, onto the lightest shard (ties: the lowest shard, then the name)."""
    order = sorted(names, key=lambda t: (-weight(rows[t]), t))
    load = [0.0] * n
    shard = {}
    for t in order:
        k = min(range(n), key=lambda i: (load[i], i))
        shard[t] = k + 1
        load[k] += weight(rows[t])
    return shard, load


def turbo_shard(name):
    """The ASan shard of a turbo test: by its name alone, so a new test moves no other row (two branches that each add one merge)."""
    return zlib.crc32(name.encode()) % ASAN_SHARDS + 1


def assign_shards(rows):
    turbo = read_tsv(TURBO_TSV)
    for col, sel in (("asan_pr_shard", "asan_pr"), ("asan_full_shard", "asan_full")):
        names = [t for t, r in rows.items() if r[sel] == "yes" and t not in turbo]
        shard, _ = balance(rows, names, ASAN_SHARDS)
        shard.update({t: turbo_shard(t) for t, r in rows.items() if r[sel] == "yes" and t in turbo})
        for t, r in rows.items():
            r[col] = str(shard[t]) if t in shard else ""


def loads(rows, sel, col):
    out = [0.0] * ASAN_SHARDS
    cnt = [0] * ASAN_SHARDS
    for t, r in rows.items():
        if r[sel] == "yes" and r[col]:
            out[int(r[col]) - 1] += weight(r)
            cnt[int(r[col]) - 1] += 1
    return out, cnt


def predict(args):
    rows = read_tsv()
    for sel, col in (("asan_pr", "asan_pr_shard"), ("asan_full", "asan_full_shard")):
        l, c = loads(rows, sel, col)
        for i in range(ASAN_SHARDS):
            print("%-9s shard %d: %4d tests, %6.1f min of measured ASan seconds (ctest -j1)" % (sel, i + 1, c[i], l[i] / 60))
    for sel, tcol in (("tsan_pr", "tsan_s"), ("tsan_full", "tsan_s")):
        tot = sum(float(r[tcol] or 0) for r in rows.values() if r[sel] == "yes")
        print("%-9s one job: %4d tests, %6.1f min of measured TSan seconds (ctest -j1)" % (sel, sum(1 for r in rows.values() if r[sel] == "yes"), tot / 60))


def verify(args):
    """Structure of the profile, with no ctest and no build: the checks tests/lint/check_ci_profile.py runs."""
    rows = read_tsv()
    errs = []
    if not rows:
        errs.append("tests/ci/test-profile.tsv is missing or empty")
    head = pathlib.Path(TSV).read_text().splitlines()[0].split("\t")
    if head != COLUMNS:
        errs.append("the header is not the expected columns (CMakeLists.txt reads them by position): %s" % head)
    for t, r in rows.items():
        for c in ("asan_pr", "tsan_pr", "asan_full", "tsan_full", "pure"):
            if r[c] not in ("yes", "no"):
                errs.append("%s: %s must be yes or no, not '%s'" % (t, c, r[c]))
        if r["threads"] not in ("yes", "no", "unknown"):
            errs.append("%s: threads must be yes, no or unknown" % t)
        if r["pure"] == "yes" and (r["asan_pr"] == "yes" or r["tsan_pr"] == "yes"):
            errs.append("%s is pure computation (digest or lint) and must not run under a sanitizer on a pull request" % t)
        if r["tsan_pr"] == "yes" and r["asan_pr"] != "yes" and r["threads"] == "no":
            errs.append("%s: tsan_pr yes but it starts no thread" % t)
        if r["tsan_pr"] == "yes" and r["threads"] == "no":
            errs.append("%s: tsan_pr yes but threads is no (TSan on a pull request is for tests that start threads)" % t)
        if r["asan_pr"] == "yes" and r["pure"] == "yes":
            errs.append("%s: asan_pr yes on a pure test" % t)
        for sel, col in (("asan_pr", "asan_pr_shard"), ("asan_full", "asan_full_shard")):
            want = r[sel] == "yes"
            ok = r[col].isdigit() and 1 <= int(r[col]) <= ASAN_SHARDS
            if want and not ok:
                errs.append("%s: %s is yes but %s is '%s' (ci_profile.py rebalance)" % (t, sel, col, r[col]))
            if not want and r[col]:
                errs.append("%s: %s has a shard but %s is no" % (t, col, sel))
        for c in ("normal_s", "asan_s", "tsan_s", "ml_s", "amdco_s", "mem_mib", "peak_mib"):
            if r[c]:
                try:
                    float(r[c])
                except ValueError:
                    errs.append("%s: %s is not a number: %s" % (t, c, r[c]))
    for sel, col in (("asan_pr", "asan_pr_shard"), ("asan_full", "asan_full_shard")):
        l, c = loads(rows, sel, col)
        if max(l) > 1.25 * (sum(l) / len(l)) + 60:
            errs.append("the %s shards are unbalanced (%s s): run tests/ci/ci_profile.py rebalance" % (sel, [round(x) for x in l]))
    # The shard assignment is what the greedy balance gives for these durations, so a refresh cannot leave it stale.
    again = {t: dict(r) for t, r in rows.items()}
    assign_shards(again)
    if any(again[t]["asan_pr_shard"] != rows[t]["asan_pr_shard"] or again[t]["asan_full_shard"] != rows[t]["asan_full_shard"] for t in rows):
        errs.append("the shard columns are not what the balance of the durations gives: run tests/ci/ci_profile.py rebalance")
    for e in errs[:40]:
        print("check_ci_profile: " + e)
    if errs:
        print("check_ci_profile: FAIL (%d problems)" % len(errs))
        sys.exit(1)
    print("check_ci_profile: ok (%d tests; predicted ASan shards PR %s, full %s min)" % (
        len(rows), [round(x / 60) for x in loads(rows, "asan_pr", "asan_pr_shard")[0]], [round(x / 60) for x in loads(rows, "asan_full", "asan_full_shard")[0]]))


def rebalance(args):
    rows = read_tsv()
    assign_shards(rows)
    write_tsv(rows)
    print("rebalanced")


def ctest_names(build_dir):
    import subprocess
    out = subprocess.run(["ctest", "--test-dir", build_dir, "-N"], capture_output=True, text=True).stdout
    return {m.group(1) for m in re.finditer(r"^\s*Test\s+#\d+: (\S+)", out, re.M)}


def check_ctest(args):
    """Every ctest test has a row; unless --subset (a sanitizer build registers a few tests fewer), every row is a ctest test."""
    have = set(read_tsv())
    want = ctest_names(args.build)
    if not want:
        sys.exit("check_ci_profile: ctest listed no tests in %s" % args.build)
    bad = False
    for n in sorted(want - have):
        print("check_ci_profile: no row in tests/ci/test-profile.tsv for the ctest test %s (add one: tests/ci/ci_profile.py seed, or copy a similar row)" % n)
        bad = True
    if not args.subset:
        rows = read_tsv()
        for n in sorted(n for n in have - want if not rows[n]["note"].startswith(OPTIONAL)):
            print("check_ci_profile: the profile lists %s, which ctest does not know (removed or renamed: delete the row)" % n)
            bad = True
    print("check_ci_profile: %d ctest tests, %d rows%s" % (len(want), len(have), "" if not bad else " -- FAIL"))
    sys.exit(1 if bad else 0)


def peaks(args):
    """Fold the sampler's output (ci/peak_rss_sampler.py: test, peak MiB) into the peak_mib column, keeping the larger value."""
    rows = read_tsv()
    n = 0
    for f in args.files:
        for l in pathlib.Path(f).read_text().splitlines()[1:]:
            t, mib = (l.split("\t") + [""])[:2]
            if t in rows and mib:
                old = float(rows[t]["peak_mib"] or 0)
                if float(mib) > old:
                    rows[t]["peak_mib"] = str(round(float(mib)))
                    n += 1
    write_tsv(rows)
    print("updated peak_mib of %d tests" % n)


def ctest_resources(args):
    """The JSON file for `ctest --resource-spec-file`: GIB gibibytes of memory as slots a test with mem_mib asks for (VGPU_CTEST_MEMORY=ON)."""
    print(json.dumps({"version": {"major": 1, "minor": 0}, "local": [{"mem": [{"id": "0", "slots": int(args.gib)}]}]}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("seed", "durations"):
        p = sub.add_parser(c)
        p.add_argument("--logs", required=True)
        p.add_argument("--out", default=str(TSV))
    for c in ("names", "predict", "verify", "rebalance"):
        sub.add_parser(c)
    p = sub.add_parser("check-ctest")
    p.add_argument("build")
    p.add_argument("--subset", action="store_true")
    p = sub.add_parser("peaks")
    p.add_argument("files", nargs="+")
    p = sub.add_parser("ctest-resources")
    p.add_argument("gib")
    a = ap.parse_args()
    if a.cmd == "names":
        print("\n".join(sorted(read_tsv())))
        return
    {"seed": seed, "durations": durations, "predict": predict, "verify": verify, "rebalance": rebalance, "check-ctest": check_ctest,
     "peaks": peaks, "ctest-resources": ctest_resources}[a.cmd](a)


if __name__ == "__main__":
    main()
