#!/usr/bin/env python3
"""Section 27: turbo with CUDA_DEVICE_MAX_CONNECTIONS = 1 (old: set explicitly, as turbo set it before and kept it), unset (new: turbo sets it
for the driver and takes it out again), empty (none: the driver's own count). Per program, interleaved, median wall; output text compared among forms;
--verify: one VGPU_HOST_GPU_VERIFY=all run per form, the host_gpu_turbo line compared."""
import argparse, json, os, re, shutil, statistics, sys
HERE = os.path.expanduser("~/ent-maxconn/engine/tools/bench/hostgpu")
sys.path.insert(0, HERE); sys.path.insert(0, HERE + "/../real")
import real, run as hostrun
ap = argparse.ArgumentParser()
ap.add_argument("--build", required=True); ap.add_argument("--corp", required=True)
ap.add_argument("--runs", type=int, default=3); ap.add_argument("--timeout", type=int, default=120)
ap.add_argument("--verify", action="store_true"); ap.add_argument("--json", required=True)
ap.add_argument("--corpora", default="polybench,rodinia,hecbench"); ap.add_argument("--only", default="")
a = ap.parse_args()
progs = real.manifest(os.path.abspath(a.corp), a.corpora.split(","))
if a.only: progs = [p for p in progs if p[0] + "/" + p[1] in a.only.split(",") or p[1] in a.only.split(",")]
base = {k: v for k, v in os.environ.items() if not k.startswith("VGPU_") and k != "CUDA_DEVICE_MAX_CONNECTIONS"}
env0 = dict(base, VGPU_GPU="nvidia/a10g", LD_LIBRARY_PATH=os.path.join(os.path.abspath(a.build), "shim"), VGPU_THREADS="4", VGPU_QUIET="1")
forms = {"old": {"CUDA_DEVICE_MAX_CONNECTIONS": "1"}, "new": {}, "none": {"CUDA_DEVICE_MAX_CONNECTIONS": ""}}
res = {}
for prog in progs:
    name = prog[0] + "/" + prog[1]; _c, _n, cwd, argv, copy_cwd = prog
    walls = {f: [] for f in forms}; texts = {f: [] for f in forms}; rcs = {f: [] for f in forms}
    for rep in range(a.runs):
        for f, e in forms.items():
            r = hostrun.run_program(argv, cwd, copy_cwd, dict(e, VGPU_HOST_GPU="turbo"), env0, a.timeout)
            walls[f].append(round(r["wall"], 4)); rcs[f].append(r["rc"]); texts[f].append(hostrun.program_text(r["stdout"], r["stderr"]))
    row = {"wall": walls, "rc": rcs, "median": {f: round(statistics.median(walls[f]), 4) for f in forms}}
    row["same_old_new"] = all(t == texts["old"][0] for t in texts["new"]); row["same_old_none"] = all(t == texts["old"][0] for t in texts["none"])
    row["self_consistent"] = all(len(set(texts[f])) == 1 for f in forms)   # does a form agree with itself across repetitions (atomics may not)
    if a.verify:
        v = {}
        for f, e in forms.items():
            r = hostrun.run_program(argv, cwd, copy_cwd, dict(e, VGPU_HOST_GPU="turbo", VGPU_HOST_GPU_VERIFY="all"), env0, a.timeout)
            ln = [l for l in r["stderr"].splitlines() if l.startswith("host_gpu_turbo:")]
            m = re.search(r"words_compared=(\d+) words_different=(\d+) words_outside=(\d+)", ln[-1]) if ln else None
            v[f] = {"rc": r["rc"], "wall": round(r["wall"], 3), "compared": m and int(m.group(1)), "different": m and int(m.group(2)), "outside": m and int(m.group(3)), "text": hostrun.program_text(r["stdout"], r["stderr"])}
        row["verify"] = {f: {k: x for k, x in d.items() if k != "text"} for f, d in v.items()}
        row["verify_same_text"] = v["old"]["text"] == v["new"]["text"] == v["none"]["text"]
    res[name] = row
    print("%-30s old %.3f new %.3f none %.3f  same=%s/%s%s" % (name, row["median"]["old"], row["median"]["new"], row["median"]["none"], row["same_old_new"], row["same_old_none"],
          ("  verify=" + str({f: (d['different'], d['outside'], d['rc']) for f, d in row['verify'].items()})) if a.verify else ""), flush=True)
json.dump({"runs": a.runs, "programs": res}, open(a.json, "w"), indent=1)
