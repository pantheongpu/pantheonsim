#!/usr/bin/env python3
"""A negated command in a workflow's `run:` block must be the last command of the step.

Bash does not exit on a failing command whose status is inverted with `!`, even
under `set -e` (which GitHub's default shell uses). So

    run: |
      ! grep -q 'SKIPPED' test.log     # never fails the step
      echo done

passes whatever test.log holds; only when the `!` command is the last one of the
step does its status become the step's status. The same holds for `cmd && ! grep`.
The form that works is

      if grep -q 'SKIPPED' test.log; then echo "::error::skipped"; exit 1; fi

This reads every `run:` block in the files it is given (default: the workflows, the
actions, and the markdown under docs/ and the README, whose examples people copy)
and fails on a line that starts with `!`, or ends an `&&` list with `!`, when it is
not the last command of the block. A line that continues an `if`, `||`, `&&`, `|` or
`\\` line is a condition, not a statement, and is not checked. Heredoc bodies are skipped.

Standard library only. usage: check_negated_commands.py [file ...]
       check_negated_commands.py --self-test
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUN = re.compile(r"^(\s*)(-\s+)?run:\s*[|>][+-]?\s*(?:#.*)?$")
HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z_0-9]*)\1")
CONTINUES = re.compile(r"(\\|&&|\|\||\||\bthen|\bdo|\belse|;)\s*$")
COND_START = re.compile(r"^(if|elif|while|until)\b")


def run_blocks(lines):
    """Yield (first line number, [(line number, text)]) for each `run:` block scalar."""
    i = 0
    while i < len(lines):
        m = RUN.match(lines[i])
        if not m:
            i += 1
            continue
        col = len(m.group(1)) + (len(m.group(2)) if m.group(2) else 0)
        block = []
        j = i + 1
        while j < len(lines):
            ln = lines[j]
            if ln.strip() and len(ln) - len(ln.lstrip(" ")) <= col:
                break
            block.append((j + 1, ln.strip()))
            j += 1
        yield i + 1, block
        i = j


def statements(block):
    """The logical lines of a block: (line number, text, continues-the-line-before), heredoc bodies and comments left out."""
    out, heredoc, prev_open, pending = [], None, False, None
    for no, text in block:
        if heredoc:
            if text == heredoc:
                heredoc = None
            continue
        if not text or text.startswith("#"):
            continue
        joined = text
        if pending is not None:
            joined = pending[1] + " " + text
            no_start, cont = pending[0], True
        else:
            no_start, cont = no, prev_open
        if text.endswith("\\"):
            pending = (no_start, joined[:-1].rstrip())
            continue
        pending = None
        out.append((no_start, joined, cont))
        prev_open = bool(CONTINUES.search(joined))
        h = HEREDOC.search(joined)
        if h:
            heredoc = h.group(2)
    return out


def problems(path, text):
    found = []
    lines = text.splitlines()
    for start, block in run_blocks(lines):
        st = statements(block)
        for k, (no, s, cont) in enumerate(st):
            if k == len(st) - 1 or cont:
                continue
            negated = s.startswith("! ")
            # `a && ! b || fail` is a working guard (the `||` catches it), and the last command of a
            # function body gives the function its status, which its caller tests
            tail = (re.search(r"&&\s*!\s+[^|;]*$", s) and not COND_START.match(s)
                    and not (k + 1 < len(st) and st[k + 1][1].startswith("}")))
            if negated or tail:
                found.append("%s:%d: `%s` cannot fail this step; use `if ...; then exit 1; fi`" % (path, no, s[:70]))
    return found


SELF_TEST = [
    # (name, text, expected number of problems)
    ("standalone, not last", "      - run: |\n          ! grep -q X log\n          echo ok\n", 1),
    ("standalone, last", "      - run: |\n          echo ok\n          ! grep -q X log\n", 0),
    ("and-list, not last", "      - run: |\n          [ -f a ] && ! grep -q X log\n          echo ok\n", 1),
    ("if form", "      - run: |\n          if grep -q X log; then exit 1; fi\n          echo ok\n", 0),
    ("in an if condition", "      - run: |\n          if a ||\n             ! grep -q X log; then exit 1; fi\n          echo ok\n", 0),
    ("backslash continuation", "      - run: |\n          cmd \\\n            ! grep\n          echo ok\n", 0),
    ("heredoc body", "      - run: |\n          cat <<'EOF'\n          ! not a command\n          EOF\n          echo ok\n", 0),
    ("comment", "      - run: |\n          # ! grep -q X log\n          echo ok\n", 0),
    ("two in one step", "      - run: |\n          ! grep -q A log\n          ! grep -q B log\n          echo ok\n", 2),
    ("and-list guarded by ||", "      - run: |\n          [ -f a ] && ! grep -q X log || fail\n          echo ok\n", 0),
    ("last command of a function", "      - run: |\n          f() {\n            [ -f a ] && ! grep -q X log\n          }\n          echo ok\n", 0),
    ("single-line run", "      - run: ! grep -q X log\n", 0),
    ("next key ends the block", "      - run: |\n          echo ok\n        shell: bash\n      - run: |\n          ! grep X log\n", 0),
]


def self_test():
    bad = 0
    for name, text, want in SELF_TEST:
        got = len(problems("t.yml", text))
        print("%-5s %s" % ("ok" if got == want else "FAIL", name) + ("" if got == want else " (found %d, wanted %d)" % (got, want)))
        bad += got != want
    return 1 if bad else 0


def default_files():
    files = sorted((ROOT / ".github").rglob("*.yml")) + sorted((ROOT / "docs").rglob("*.md"))
    files += [ROOT / "README.md"]
    return [f for f in files if f.is_file()]


def main(argv):
    if argv[1:] == ["--self-test"]:
        return self_test()
    files = [pathlib.Path(a) for a in argv[1:]] or default_files()
    found = []
    for f in files:
        found += problems(f.relative_to(ROOT) if f.is_absolute() and ROOT in f.parents else f, f.read_text(errors="replace"))
    for line in found:
        print(line)
    if found:
        print("%d negated command(s) that cannot fail their step" % len(found))
        return 1
    print("ok: no negated command is silently ignored (%d files)" % len(files))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
