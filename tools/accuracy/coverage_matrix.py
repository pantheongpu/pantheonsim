#!/usr/bin/env python3
"""The accuracy-coverage matrix: for every instruction the simulator implements (PTX opcodes, SASS mnemonics by type, AMD GCN/RDNA
instructions) and every architecture, whether its result is verified against a card, spec-checked, only modelled, or untested.

  coverage_matrix.py write      rewrites docs/accuracy/accuracy-coverage.md, docs/accuracy/accuracy-coverage/*.tsv and tests/ci/card-replay.tsv
  coverage_matrix.py check      fails if any of them differs from what `write` would produce, or if tools/accuracy/evidence.tsv names a
                                file or a test that does not exist, a test that does not read its file, or a recorded dump nobody listed
  coverage_matrix.py replay pr|nightly
                                prints the ctest -R regular expression of the replay tests (tests/ci/card-replay.tsv)

Standard library only, no build, no card: run it with python3 -I. How each class is decided is written into the generated document.
"""
import collections
import fnmatch
import importlib.util
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "tools/accuracy/evidence.tsv"
OUT_MD = ROOT / "docs/accuracy/accuracy-coverage.md"
OUT_DIR = ROOT / "docs/accuracy/accuracy-coverage"
OUT_REPLAY = ROOT / "tests/ci/card-replay.tsv"

NV_ARCHS = ["sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120"]
AMD_ARCHS = ["gfx90a", "gfx942", "gfx950", "gfx1030", "gfx1100", "gfx1201", "gfx1250"]
RDNA_FAMILY = {"gfx1030": "rdna2", "gfx1100": "rdna3", "gfx1201": "rdna4", "gfx1250": "cdna5"}
CDNA = ["gfx90a", "gfx942", "gfx950"]
# The oldest architecture a PTX opcode exists on (PTX ISA); hand-entered, only for the opcodes where it is above sm_75.
PTX_MIN_SM = {"wgmma": 90, "tcgen05": 100, "setmaxnreg": 90, "mapa": 90, "getctarank": 90, "clusterlaunchcontrol": 100, "stmatrix": 90,
              "elect": 90, "cp": 80, "griddepcontrol": 90, "fns": 75, "movmatrix": 75, "createpolicy": 80, "applypriority": 80}
TYPE_TOKEN = re.compile(r"^(F16|F32|F64|BF16|TF32|E4M3|E5M2|E2M1|E2M3|E3M2|S\d+|U\d+|F16x2|BF16x2|F32x2|B\d+|FP8\w*)$")

CLASS_NAMES = [("V", "verified against a card (own run)"), ("v", "partly verified against a card (known gaps, or only some forms of the instruction)"),
               ("T", "verified against vectors recorded by others on a card"), ("t", "partly verified against others' card vectors"),
               ("S", "spec-checked (no card)"), ("s", "partly spec-checked"), ("M", "modelled only"), ("U", "untested"), ("-", "not on this architecture")]
RANK = {"V": 0, "T": 1, "v": 2, "t": 3, "S": 4, "s": 5, "M": 6, "U": 7}


def load_profile_module():
    spec = importlib.util.spec_from_file_location("ci_profile", ROOT / "tests/ci/ci_profile.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read_text(p):
    try:
        return p.read_text(errors="replace")
    except OSError:
        return ""


# ---------------------------------------------------------------------------------------------------------------- the evidence
def read_evidence():
    ev = []
    for line in EVIDENCE.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split("\t")
        if f[0] == "id":
            continue
        f += [""] * (10 - len(f))
        keys = ["id", "kind", "status", "archs", "covers", "forms", "files", "tests", "pr", "note"]
        e = dict(zip(keys, f))
        for k in ("archs", "covers", "forms", "files", "tests"):
            e[k] = [x for x in e[k].split(";") if x]
        ev.append(e)
    return ev


def expand(globs):
    out = []
    for g in globs:
        g = g.lstrip("~")
        if "**" in g:
            base = g.split("**")[0].rstrip("/")
            out += [p for p in (ROOT / base).rglob("*") if p.is_file()]
        else:
            out += [p for p in ROOT.glob(g) if p.is_file()]
    return sorted(set(out))


def validate(ev, names, blobs):
    errs = []
    covered = set()
    for e in ev:
        files = expand(e["files"])
        if e["kind"] == "exempt":
            covered.update(files)
            continue
        for g in e["files"]:
            if not expand([g]):
                errs.append("%s: %s matches no file" % (e["id"], g))
        covered.update(files)
        for t in e["tests"]:
            if t not in names:
                errs.append("%s: ctest test %s is not in tests/ci/test-profile.tsv" % (e["id"], t))
        if e["kind"] in ("card", "third", "spec") and not e["tests"]:
            errs.append("%s: no test replays it" % e["id"])
        for g in e["files"]:
            if g.startswith("~"):
                continue
            fs = expand([g])
            tokens = set()
            for p in fs:
                tokens.add(p.name)
                tokens.add(p.name.split(".")[0] + ".")
                tokens.add(str(p.parent.relative_to(ROOT)) + "/")
                tokens.add("data/" + p.parent.name)
            ok = any(tok in blobs.get(t, "") for t in e["tests"] if t in names for tok in tokens)
            if fs and not ok:
                errs.append("%s: none of %s's tests (%s) reads %s (name, stem or directory not found in the test's sources)" %
                            (e["id"], g, ",".join(e["tests"]), g))
    # every recorded dump in scope is listed
    scope = ["nvidia/tests/data/lowprec/**", "nvidia/tests/data/mufu/**", "nvidia/tests/data/tcpapers/**", "nvidia/tests/data/card/**",
             "nvidia/tests/data/cublas_*", "nvidia/tests/data/cublas_splitk_sm120/**", "nvidia/tests/data/simd_lane_forms.*",
             "nvidia/tests/data/float_half_forms.*", "nvidia/tests/data/texture_grad.*", "nvidia/tests/data/bmma_gemm.*",
             "nvidia/tests/data/atomic_subnormal.*", "nvidia/tests/data/dnn_conv_tf32.*", "nvidia/tests/data/conv_forms.*",
             "nvidia/tests/data/numerics_*", "amd/tests/data/*.card.*", "amd/tests/data/*trans-binade*", "amd/tests/data/mfma_models/**"]
    for p in expand(scope):
        if p not in covered:
            errs.append("recorded dump with no entry in tools/accuracy/evidence.tsv (list it, or exempt it with a reason): %s" % p.relative_to(ROOT))
    return errs


# ---------------------------------------------------------------------------------------------------------------- the rows
def sass_rows():
    ops = set(re.findall(r"VGPU_SASS_OP\((\w+)\)", read_text(ROOT / "include/vgpu/sass/ops.inc"))) - {"name"}
    seen = collections.defaultdict(set)   # key -> {sm}
    base_of = {}
    for sm in NV_ARCHS:
        n = sm.split("_")[1]
        for suffix in ("", "a"):
            p = ROOT / ("nvidia/tests/data/sass/sm_%s%s.txt" % (n, suffix))
            for line in read_text(p).splitlines():
                parts = line.split("\t", 2)
                if len(parts) < 3:
                    continue
                text = re.sub(r"^@!?U?P[0-9T]+\s+", "", parts[2].strip())
                mn = text.split(None, 1)[0] if text else ""
                toks = mn.split(".")
                base = toks[0]
                if base not in ops:
                    continue
                types = [t for t in toks[1:] if TYPE_TOKEN.match(t)]
                key = ".".join([base] + types)
                seen[key].add(sm)
                base_of[key] = base
    keys = set(seen)
    for base in ops:
        if not any(base_of[k] == base for k in keys):
            keys.add(base)
            base_of[base] = base
            seen[base] = set()      # never in a card-toolchain corpus
    return sorted(keys), base_of, seen


def ptx_rows():
    ops = sorted(set(re.findall(r'op0 == "([a-z0-9_]+)"', read_text(ROOT / "src/ptx/parser.cpp"))))
    return ops


def amd_rows():
    names = set()
    fam = collections.defaultdict(set)
    for p in (ROOT / "amd/src").glob("rdna_ops_*.inc"):
        if "aliases" in p.name:
            continue
        f = p.name[len("rdna_ops_"):-4]
        for m in re.finditer(r'^\{Enc::\w+, \d+, \d+, \w+, "([a-z][a-z0-9_]*)"', read_text(p), re.M):
            n = norm_amd(m.group(1))
            names.add(n)
            fam[f].add(n)
    cdna_table = set()
    for m in re.finditer(r'\{"([a-z][a-z0-9_]*)"\s*,\s*\d+\s*,\s*\d+\s*\}', read_text(ROOT / "amd/src/gcn_decode.cpp")):
        cdna_table.add(norm_amd(m.group(1)))
    names |= cdna_table
    corp = collections.defaultdict(set)
    for p in (ROOT / "amd/tests/data").glob("isa_corpus*.txt"):
        m = re.search(r"(gfx\d+\w*)\.txt$", p.name)
        arch = m.group(1) if m else None
        for line in read_text(p).splitlines():
            if line.startswith("#") or "\t" not in line:
                continue
            t = line.split("\t", 1)[1].strip().split(None, 1)
            if t:
                n = norm_amd(t[0])
                if arch:
                    corp[arch].add(n)
    return sorted(names), fam, cdna_table, corp


def norm_amd(n):
    return re.sub(r"_(e32|e64|dpp|sdwa|e32_dpp)$", "", n)


def mention_index():
    """Identifiers in the test sources (not the recorded data): uppercase words, lowercase words, and the first component of dotted PTX."""
    upper, lower, dotted = set(), set(), set()
    exts = {".cpp", ".cu", ".sh", ".py", ".inc", ".hpp", ".h", ".ptx", ".s", ".c", ".cc", ".hip", ".cl", ".tsv"}
    roots = [ROOT / "tests", ROOT / "nvidia/tests", ROOT / "amd/tests"]
    for r in roots:
        for p in r.rglob("*"):
            if not p.is_file() or p.suffix not in exts:
                continue
            rel = p.relative_to(ROOT).parts
            if "data" in rel and p.suffix in (".inc", ".tsv"):
                continue
            if p.name.startswith("isa_corpus") or "/lint/" in str(p) and p.name.endswith(".tsv"):
                continue
            t = read_text(p)
            for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", t):
                (upper if w.isupper() or w[0].isupper() and w.upper() == w else lower).add(w)
            for m in re.finditer(r"(?<![\w.])([a-z][a-z0-9_]*)\.[a-z0-9]", t):
                dotted.add(m.group(1))
    return upper, lower, dotted


# ---------------------------------------------------------------------------------------------------------------- classification
def best(classes):
    return sorted(classes, key=lambda c: RANK[c])[0] if classes else None


def cell_for(evs_for_row, arch, partial_only):
    cs = []
    for e in evs_for_row:
        if arch not in e["archs"]:
            continue
        letter = {"card": "V", "third": "T", "spec": "S"}[e["kind"]]
        if e["status"] == "partial" or partial_only:
            letter = letter.lower()
        cs.append(letter)
    return best(cs)


def covers_for(e, isa, key, base):
    for c in e["covers"]:
        if ":" not in c:
            continue
        kind, rx = c.split(":", 1)
        if kind == isa and (re.search(rx, key) or re.search(rx, base)):
            return True
    return False


def amd_src_names(path):
    t = read_text(ROOT / path)
    return {norm_amd(w) for w in re.findall(r"\b([vsd][a-z0-9]*_[a-z0-9_]+|ds_[a-z0-9_]+|buffer_[a-z0-9_]+|global_[a-z0-9_]+|flat_[a-z0-9_]+)\b", t)}


def build(ev):
    upper, lower, dotted = mention_index()
    tables = {}
    summary = collections.OrderedDict()

    def tally(isa, archs, rows):
        s = collections.OrderedDict((a, collections.Counter()) for a in archs)
        for r in rows:
            for a, c in zip(archs, r["cells"]):
                s[a][c] += 1
        summary[isa] = s

    # PTX
    ptx = []
    forms = collections.OrderedDict()
    for e in ev:
        for f in e["forms"]:
            forms.setdefault(f, []).append(e)
    for op in ptx_rows():
        evs = [e for e in ev if e["kind"] != "exempt" and covers_for(e, "ptx", op, op)]
        form_evs = [e for e in ev if e["kind"] != "exempt" and any(f.split(".")[0] == op for f in e["forms"])]
        mentioned = op in dotted
        cells = []
        for a in NV_ARCHS:
            if int(a.split("_")[1]) < PTX_MIN_SM.get(op, 0):
                cells.append("-")
                continue
            c = cell_for(evs, a, False) or cell_for([x for x in form_evs if x not in evs], a, True)
            cells.append(c or ("M" if mentioned else "U"))
        ptx.append({"key": op, "cells": cells, "ev": sorted({e["id"] for e in evs + form_evs}), "mentioned": mentioned})
    for f, es in forms.items():
        if not f.split(".")[0] in ptx_rows():
            continue
        cells = [(cell_for(es, a, False) or ("M" if f.split(".")[0] in dotted else "U")) if int(a.split("_")[1]) >= PTX_MIN_SM.get(f.split(".")[0], 0) else "-" for a in NV_ARCHS]
        ptx.append({"key": f, "cells": cells, "ev": sorted({e["id"] for e in es}), "mentioned": f.split(".")[0] in dotted})
    # SASS
    keys, base_of, seen = sass_rows()
    sass = []
    for k in keys:
        base = base_of[k]
        evs = [e for e in ev if e["kind"] != "exempt" and covers_for(e, "sass", k, base)]
        mentioned = base in upper
        cells = []
        for a in NV_ARCHS:
            if seen[k] and a not in seen[k]:
                cells.append("-")
            else:
                cells.append(cell_for(evs, a, False) or ("M" if mentioned else "U"))
        sass.append({"key": k, "cells": cells, "ev": sorted({e["id"] for e in evs}), "mentioned": mentioned,
                     "inferred_arch": not seen[k]})
    # AMD
    names, fam, cdna_table, corp = amd_rows()
    src_cache = {}
    amd = []
    for n in names:
        evs = []
        for e in ev:
            if e["kind"] == "exempt":
                continue
            hit = False
            for c in e["covers"]:
                kind, _, rx = c.partition(":")
                if kind == "amd" and re.search(rx, n):
                    hit = True
                if kind == "amd-src":
                    src_cache.setdefault(rx, amd_src_names(rx))
                    hit = hit or n in src_cache[rx]
            if hit:
                evs.append(e)
        mentioned = n in lower or (n + "_e32") in lower or (n + "_e64") in lower
        cells = []
        for a in AMD_ARCHS:
            if a in RDNA_FAMILY:
                present = n in fam.get(RDNA_FAMILY[a], set()) or n in corp.get(a, set())
            else:
                have_corpus = any(n in corp.get(x, set()) for x in CDNA)
                present = n in corp.get(a, set()) or (n in cdna_table and not have_corpus)
            cells.append(("-" if not present else (cell_for(evs, a, False) or ("M" if mentioned else "U"))))
        if all(c == "-" for c in cells):
            continue
        amd.append({"key": n, "cells": cells, "ev": sorted({e["id"] for e in evs}), "mentioned": mentioned})
    tables = {"ptx": (NV_ARCHS, ptx), "sass": (NV_ARCHS, sass), "amd": (AMD_ARCHS, amd)}
    for isa, (archs, rows) in tables.items():
        tally(isa, archs, rows)
    return tables, summary


# ---------------------------------------------------------------------------------------------------------------- output
def tsv(archs, rows):
    out = ["key\t" + "\t".join(archs) + "\tevidence\ttest source mentions it"]
    for r in rows:
        out.append("%s\t%s\t%s\t%s" % (r["key"], "\t".join(r["cells"]), ",".join(r["ev"]), "yes" if r["mentioned"] else "no"))
    return "\n".join(out) + "\n"


def replay_table(ev, profile):
    byname = {}
    for e in ev:
        if e["kind"] not in ("card", "third", "spec"):
            continue
        for t in e["tests"]:
            d = byname.setdefault(t, {"ids": [], "pr": False})
            d["ids"].append(e["id"])
            d["pr"] = d["pr"] or e["pr"] == "y"
    lines = ["# Tests that replay a recorded card dump, a third-party card vector set or a spec check. Generated by tools/accuracy/coverage_matrix.py; do not edit.",
             "# test\ttier (pr: also in the pull-request subset; nightly: every night, with the variant legs)\tevidence ids"]
    for t in sorted(byname):
        lines.append("%s\t%s\t%s" % (t, "pr" if byname[t]["pr"] else "nightly", ",".join(sorted(set(byname[t]["ids"])))))
    return "\n".join(lines) + "\n", byname


def md(ev, tables, summary, replay):
    L = []
    w = L.append
    w("# Accuracy coverage: which results are verified against a card")
    w("")
    w("Generated by `tools/accuracy/coverage_matrix.py` (`python3 -I tools/accuracy/coverage_matrix.py write`); `lint_accuracy_coverage` fails if this file or the tables beside it are stale. The full per-instruction tables are `docs/accuracy/accuracy-coverage/ptx.tsv`, `sass.tsv` and `amd.tsv`. The ranked list of what to close next is [accuracy-worklist.md](accuracy-worklist.md).")
    w("")
    w("## The classes and how each is decided")
    w("")
    w("| Cell | Meaning | Decided by |")
    w("|---|---|---|")
    w("| `V` | verified against a card, run by us | an entry of kind `card` in `tools/accuracy/evidence.tsv` names this architecture and covers the row; its data files exist, and a ctest test named there reads them (the generator checks the test's sources name the file, its stem or its directory) |")
    w("| `T` | verified against vectors recorded by others on a card | the same, kind `third` (Khattak and Mikaitis' published vectors, the AMD matrix-core paper's directed vectors) |")
    w("| `v`, `t` | partly | the entry is marked `partial` (known XFAILs, directed vectors only), or it covers only some forms of the instruction, which then have their own rows |")
    w("| `S`, `s` | spec-checked, not card-verified | kind `spec`: a test holds the simulator to the format's definition with a reference written without the simulator's code; says nothing about a card |")
    w("| `M` | modelled only | implemented, no evidence entry covers it, and some test source mentions the instruction |")
    w("| `U` | untested | implemented, no evidence entry, and no test source mentions it |")
    w("| `-` | not on this architecture | SASS: the mnemonic is not in that architecture's disassembly corpus (`nvidia/tests/data/sass/sm_*.txt`); AMD: not in the architecture's instruction tables or corpus; PTX: below the opcode's first architecture (`PTX_MIN_SM`, hand-entered) |")
    w("")
    w("What is proven and what is inferred, so nobody reads more into a letter than it holds:")
    w("")
    w("- **Which instructions exist** is read from the source: PTX opcodes from the parser's `op0 == \"...\"` tests, SASS from `include/vgpu/sass/ops.inc`, AMD from the generated `rdna_ops_*.inc` tables and the CDNA decode table. Proven.")
    w("- **Which architectures an instruction exists on** is inferred: SASS from the corpora of what ptxas and nvcc emitted for each `sm_*`; AMD RDNA from the per-family tables, AMD CDNA from the `isa_corpus_*` files (the decode table has no architecture, so an instruction in it and in no CDNA corpus is shown on all three CDNA architectures); PTX is architecture-independent in the simulator and only the hand-entered minimums are applied.")
    w("- **A cell is verified only for the architecture the card was**: an RTX 3060 dump says nothing about sm_80 or sm_89. The architecture of each dump comes from the entry (hand-entered from the dump's header or file name), not from parsing the dump.")
    w("- **What an entry covers** (`covers`, `forms`) is declared by hand at the family level, from the dump's generator and its notes: `simd_lane_forms` is listed as covering IADD3, IMAD, LOP3 and the others its 60 forms use. A dump may exercise only some modifiers of an instruction it covers; the table does not know. Verified therefore means \"a recorded card result for a form of this instruction exists and is replayed\", not \"every modifier is checked\".")
    w("- **`M` against `U`** is a textual search of the test sources (`tests/`, `nvidia/tests/`, `amd/tests/`, recorded data excluded) for the mnemonic. A mention is not an execution: an instruction named in a comment counts. PTX dotted forms are found by the first component before a dot, which also matches C++ member accesses. Inferred.")
    w("- **Recorded dumps cannot be forgotten**: every file in the card-dump directories must be listed in the evidence file, either as evidence or as an exempt file with a reason, or the lint fails; every listed test must exist in `tests/ci/test-profile.tsv` and read its file.")
    w("")
    w("## Summary")
    w("")
    for isa, s in summary.items():
        archs = list(s)
        total = sum(sum(c.values()) for c in s.values()) // len(archs)
        w("### %s (%d rows)" % ({"ptx": "PTX opcodes and declared forms", "sass": "SASS mnemonics by type", "amd": "AMD instructions"}[isa], len(tables[isa][1])))
        w("")
        w("| class | " + " | ".join(archs) + " |")
        w("|---|" + "---|" * len(archs))
        for letter, name in CLASS_NAMES:
            if not any(s[a][letter] for a in archs):
                continue
            w("| `%s` %s | " % (letter, name.split(" (")[0]) + " | ".join(str(s[a][letter]) for a in archs) + " |")
        w("")
    w("## Rows with card or spec evidence")
    w("")
    for isa in ("ptx", "sass", "amd"):
        archs, rows = tables[isa]
        hit = [r for r in rows if any(c in "VTvtSs" for c in r["cells"])]
        w("### %s" % isa.upper())
        w("")
        w("| instruction | " + " | ".join(archs) + " | evidence |")
        w("|---|" + "---|" * len(archs) + "---|")
        for r in hit:
            w("| `%s` | " % r["key"] + " | ".join(r["cells"]) + " | " + ", ".join(r["ev"]) + " |")
        w("")
    w("## The evidence")
    w("")
    w("| id | kind | status | architectures | tests | pull-request subset | what |")
    w("|---|---|---|---|---|---|---|")
    for e in ev:
        if e["kind"] == "exempt":
            continue
        w("| %s | %s | %s | %s | %s | %s | %s |" % (e["id"], e["kind"], e["status"], ", ".join(e["archs"]), ", ".join(e["tests"]), e["pr"] or "n", e["note"]))
    w("")
    w("### Recorded files that are not replayed as dumps")
    w("")
    for e in ev:
        if e["kind"] == "exempt":
            w("- `%s`: %s." % ("`, `".join(e["files"]), e["note"]))
    w("")
    w("## The replay set")
    w("")
    w("`tests/ci/card-replay.tsv` lists the %d ctest tests that replay a recorded dump or a spec check; `ci.yml`'s `card-replay` job runs the `pr` tier on every pull request that is heavy and the whole set every night (and on a push to main and a manual run), the nightly again with `VGPU_TIER=0` and `VGPU_SIMD=base`. The tests are ordinary ctest tests that the build-and-test job also runs; the job exists to give a regression in a verified result its own named signal and the variant legs." % len(replay))
    w("")
    return "\n".join(L) + "\n"


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    cp = load_profile_module()
    names = set(cp.read_tsv())
    ev = read_evidence()
    if mode == "replay":
        text, by = replay_table(ev, None)
        want = sys.argv[2]
        ts = sorted(t for t, d in by.items() if want == "nightly" or d["pr"])
        print("^(" + "|".join(ts) + ")$")
        return 0
    exe_src, templates = cp.parse_cmake()
    blobs = {}
    for n in names:
        if any(n in e["tests"] for e in ev):
            blobs[n] = cp.evidence_for(n, cp.best_command(n, templates), exe_src)[2]
    errs = validate(ev, names, blobs)
    tables, summary = build(ev)
    rtext, replay = replay_table(ev, None)
    outputs = {OUT_MD: md(ev, tables, summary, replay), OUT_REPLAY: rtext}
    for isa, (archs, rows) in tables.items():
        outputs[OUT_DIR / ("%s.tsv" % isa)] = tsv(archs, rows)
    if mode == "write":
        OUT_DIR.mkdir(exist_ok=True)
        for p, t in outputs.items():
            p.write_text(t)
        for e in errs:
            print("WARNING:", e)
        return 0
    bad = list(errs)
    for p, t in outputs.items():
        if not p.exists() or p.read_text() != t:
            bad.append("%s is stale: run python3 -I tools/accuracy/coverage_matrix.py write" % p.relative_to(ROOT))
    for b in bad:
        print("FAIL:", b)
    if not bad:
        print("ok: accuracy-coverage is current (%d rows PTX, %d SASS, %d AMD; %d replay tests)" %
              (len(tables["ptx"][1]), len(tables["sass"][1]), len(tables["amd"][1]), len(replay)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
