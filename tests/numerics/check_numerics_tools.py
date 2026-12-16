#!/usr/bin/env python3
"""The numerics tools of #664 and #730, held to what is known:

  1. tools/numerics/block_fma.py and xscope_inputs.py: their own selftests.
  2. The block-FMA family against the cards' recorded results: the 10 f16 vectors of an RTX 3060 (tests/unit/tc86_card_vectors.inc) leave exactly
     the rule include/vgpu/profile.hpp calls Ampere (chunk 8, terms cut at 2^(top-25): 1 extra bit, toward zero), the 12 of an H100 (tc90) exactly
     Hopper's (chunk 16, cut at 2^(top-26): 2 extra bits), both as the published FTTN rows say.
  3. tools/fttn/card-run-amd.sh --analyze: on synthetic AMD cards (a rule of the family, the simulator's own rule, a unit outside the family) the
     report finds the rule, says whether it agrees with the simulator's, and calls an alien unit outside the family.
  4. The AMD probe names the builtins its architectures need, and card-run-amd.sh is valid shell.

Run it with python3 -I <this file> <repository root>.
"""
import json
import os
import re
import subprocess
import sys
import tempfile

root = sys.argv[1]
sys.path.insert(0, os.path.join(root, "tools", "numerics"))
import block_fma as bf  # noqa: E402

fail = 0


def check(ok, what):
    global fail
    print(("ok    " if ok else "FAIL  ") + what)
    fail += 0 if ok else 1


def py(*args):
    return subprocess.run([sys.executable, "-I", *args], capture_output=True, text=True)


for tool in ("block_fma.py", "xscope_inputs.py"):
    r = py(os.path.join(root, "tools", "numerics", tool), "selftest")
    check(r.returncode == 0, tool + " selftest" + ("" if r.returncode == 0 else "\n" + r.stdout[-1500:] + r.stderr[-500:]))

# 2. the cards' recorded vectors against the rules the simulator names
hpp = open(os.path.join(root, "include", "vgpu", "profile.hpp")).read()


def sim_rule(name):
    m = re.search(r'k%sSumRule\{"[^"]*", (\d+), (\d+), (\d+)\}' % name, hpp)
    return (int(m.group(1)), int(m.group(3)) - 24) if m else None


for inc, name in (("tc86_card_vectors.inc", "Ampere"), ("tc90_card_vectors.inc", "Hopper")):
    vecs, res = bf.read_inc(os.path.join(root, "tests", "unit", inc))
    live = bf.survivors(vecs, res)
    want = sim_rule(name)
    got = {(m["chunk"], m["extra"], m["rnd"]) for m in live}
    check(want is not None and len(vecs) >= 8 and got == {(want[0], want[1], "rz")},
          "%s: %d recorded card results leave %s; the simulator's %s rule is chunk %s, %s extra bit(s), toward zero" % (inc, len(vecs), sorted(got), name, want[0] if want else "?", want[1] if want else "?"))

# 2b. the corners of the subnormal range as each card printed them (tools/fttn/tc_corners.cu), held to the rule the card's profile names
corner_want = {"ampere": {"S1": 0x0000, "S2": 0x41, "R1": 0x006b1f35, "R2": 0, "R3": 0x00411fcd, "R4": 0},
               "hopper": {"S1": 0x0001, "S2": 0x42, "R1": 0x006b1f35, "R2": 0, "R3": 0x00411fcc, "R4": 0},
               "volta": {"S1": 0x0000, "R4": 0}}
cdir = os.path.join(root, "nvidia", "tests", "data", "card")
seen = 0
for card_name in sorted(os.listdir(cdir)):
    cf = os.path.join(cdir, card_name, "corners.txt")
    pf = os.path.join(root, "nvidia", "profiles", card_name + ".yaml")
    if not (os.path.exists(cf) and os.path.exists(pf)):
        continue
    ts = re.search(r"^\s*tensor_sum:\s*(\w+)", open(pf).read(), re.M)
    rule_name = ts.group(1) if ts else None
    got = {m.group(1): int(m.group(2), 16) for m in re.finditer(r"^(S[12]|R[1-4]) \S+ -> \S+\s+0x([0-9a-f]+)", open(cf).read(), re.M)}
    want = corner_want.get(rule_name)
    seen += 1
    check(want is not None and len(got) >= 2 and all(want[k] == v for k, v in got.items()),
          "%s: the card's %d recorded corner(s) %s are the %s rule's (profile tensor_sum: %s)" % (card_name, len(got), ",".join(sorted(got)), rule_name, rule_name))
check(seen >= 5, "%d cards have a corners.txt next to a profile" % seen)

# 3. the AMD card-run analysis on synthetic cards
vecs_all = None
with tempfile.TemporaryDirectory() as tmp:
    chosen, classes = bf.select(bf.FAMILY, bf.pool(1500, 1))
    check(len(classes) == len(bf.FAMILY), "the generated inputs tell all %d rules of the family apart (%d inputs)" % (len(bf.FAMILY), len(chosen)))

    def card(name, fn, gpu):
        d = os.path.join(tmp, name)
        os.makedirs(d)
        open(os.path.join(d, "gpu.txt"), "w").write(gpu + "\n")
        bf.write_vectors(os.path.join(d, "vectors.txt"), chosen)
        open(os.path.join(d, "results.txt"), "w").write("".join("%08x\n" % fn(a, b, c) for a, b, c in chosen))
        r = subprocess.run(["bash", os.path.join(root, "tools", "fttn", "card-run-amd.sh"), "--analyze", d], capture_output=True, text=True)
        return r, (json.load(open(os.path.join(d, "matrix-sum.json"))) if os.path.exists(os.path.join(d, "matrix-sum.json")) else None)

    rule = dict(chunk=4, extra=3, rnd="rz", sub=False)
    r, j = card("cdna", lambda a, b, c: bf.run(rule, a, b, c), "gfx gfx90a")
    check(r.returncode == 0 and j and [tuple(s) for s in j["survivors"]] == [bf.key(rule)] and j["verdict"] == "differs",
          "a card summing in blocks of 4 with 3 extra bits, no subnormals: found, and the simulator's rule differs")
    today = dict(chunk=16, extra=16, rnd="rn", sub=True)
    r, j = card("today", lambda a, b, c: bf.run(today, a, b, c), "gfx gfx942")
    check(r.returncode == 0 and j and j["verdict"] == "agrees" and j["mismatches_of_today"] == 0, "a card that sums as the simulator does: agrees")
    r, j = card("alien", lambda a, b, c: c ^ 1, "gfx gfx1100")
    check(r.returncode == 0 and j and j["verdict"] == "outside_family" and j["survivors"] == [], "a unit outside the family: called so")
    r = subprocess.run(["bash", os.path.join(root, "tools", "fttn", "card-run-amd.sh"), "--analyze", os.path.join(tmp, "nowhere")], capture_output=True, text=True)
    check(r.returncode != 0, "a directory without a run is refused")

# 4. the probe and the script
src = open(os.path.join(root, "tools", "fttn", "amd_matrix_probe.cpp")).read()
for token in ("__builtin_amdgcn_mfma_f32_16x16x16f16", "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(", "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12", "__gfx908__", "__gfx950__", "__GFX11__", "__GFX12__"):
    check(token in src, "the probe has " + token)
r = subprocess.run(["bash", "-n", os.path.join(root, "tools", "fttn", "card-run-amd.sh")], capture_output=True, text=True)
check(r.returncode == 0, "card-run-amd.sh is valid shell")

sys.exit(1 if fail else 0)
