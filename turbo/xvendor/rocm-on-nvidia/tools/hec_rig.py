#!/usr/bin/env python3
"""ON THE RIG.  For every HeCBench program in the list: run the hipcc-built binary (unmodified) through the shim, compare its DeviceToHost dumps
byte for byte with the RX 6800 run, classify it, and (when the CUDA original builds with nvcc) compare summed kernel GPU time.
usage: hec_rig.py list.txt [--cuda]   -> hec_results.tsv"""
import os, re, subprocess, sys, shutil, time
HOME = os.path.expanduser("~/xvb")
env_base = dict(os.environ, AMD2PTX_HOME=HOME, LD_LIBRARY_PATH=HOME + "/shim/build")
LIST = sys.argv[1]; DO_CUDA = "--cuda" in sys.argv
os.makedirs(HOME + "/hec_out", exist_ok=True)
for lib, src, extra in (("/tmp/libdump.so", HOME + "/tools/dumpmemcpy.cpp", "-D__HIP_PLATFORM_AMD__ -I" + HOME + "/shim/hip_include"),
                        ("/tmp/libktime.so", HOME + "/tools/ktime_cuda.cpp", "-I/usr/local/cuda-13.0/include")):
    if not os.path.exists(lib): subprocess.run(f"g++ -shared -fPIC -O1 {extra} {src} -o {lib} -ldl", shell=True, check=True)
def run(cmd, env, cwd, timeout=90):
    try:
        p = subprocess.run(cmd, shell=True, env=env, cwd=cwd, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
        return p.returncode, p.stdout.decode(errors="replace"), p.stderr.decode(errors="replace")
    except subprocess.TimeoutExpired as e: return 124, (e.stdout or b"").decode(errors="replace"), "TIMEOUT"
def ktime(txt):
    m = re.search(r"KTIME_MS=([0-9.]+) LAUNCHES=(\d+)", txt); return (float(m.group(1)), int(m.group(2))) if m else (None, 0)
def filt(t): return "\n".join(l for l in t.splitlines() if not re.search(r"time|ms\b|sec|GB/s|GFLOP|throughput|\(us\)|bandwidth|usec|elapsed|speed", l, re.I))
rows = []
for line in open(LIST):
    if "|" not in line: continue
    name, args = line.rstrip("\n").split("|", 1)
    binp = f"{HOME}/data/hec/bins/{name}"; nat = f"{HOME}/data/hec/natd/{name}"
    if not os.path.exists(binp): continue
    out = f"{HOME}/hec_out/{name}"; shutil.rmtree(out, ignore_errors=True); os.makedirs(out + "/dump")
    e = dict(env_base, DUMP_DIR=out + "/dump", LD_PRELOAD="/tmp/libdump.so", HIP_SHIM_KTIME="1")
    wd = f"{HOME}/hec_src/{name}"; os.makedirs(wd, exist_ok=True)
    rc, so, se = run(f"{binp} {args}", e, wd)
    open(out + "/stdout", "w").write(so); open(out + "/stderr", "w").write(se)
    nd = sorted(os.listdir(nat)) if os.path.isdir(nat) else []
    ident = sum(1 for f in nd if os.path.exists(f"{out}/dump/{f}") and open(f"{nat}/{f}", "rb").read() == open(f"{out}/dump/{f}", "rb").read())
    # NaN-vs-NaN only differences are reported as such, never as identical
    nanonly = 0
    if ident < len(nd):
        import numpy as np
        for f in nd:
            pa, pb = f"{nat}/{f}", f"{out}/dump/{f}"
            if os.path.exists(pb) and open(pa, "rb").read() != open(pb, "rb").read() and os.path.getsize(pa) == os.path.getsize(pb) and os.path.getsize(pa) % 4 == 0:
                a = np.fromfile(pa, np.uint32); b = np.fromfile(pb, np.uint32); fa = a.view(np.float32); fb = b.view(np.float32)
                if not ((a != b) & ~(np.isnan(fa) & np.isnan(fb))).any(): nanonly += 1
    natout = open(f"{HOME}/data/hec/natd/{name}.out", errors="replace").read() if os.path.exists(f"{nat}.out") else ""
    lifterr = re.findall(r"kernel (\S+) could not be lifted: \S+: (.*)", se); apierr = sorted(set(re.findall(r"\[hip-shim\] (\S+) is not supported", se)))
    sout_same = filt(natout) == filt(so)
    if lifterr: status, detail = "FAIL-LIFT", "; ".join(f"{k}: {m[:90]}" for k, m in lifterr[:2])
    elif apierr and rc != 0: status, detail = "FAIL-API", ",".join(apierr)
    elif rc != 0: status, detail = f"FAIL-RUN rc={rc}", se.strip().splitlines()[-1][:100] if se.strip() else ""
    elif nd and ident == len(nd): status, detail = "MATCH", f"{ident}/{len(nd)} dumps byte-identical" + (f" stdout {'same' if sout_same else 'differs'}" if natout else "")
    elif nd and ident + nanonly == len(nd): status, detail = "MATCH-NaNbits", f"{ident} identical + {nanonly} differ only in NaN sign/payload"
    elif nd: status, detail = "MISMATCH", f"{ident}/{len(nd)} dumps identical"
    elif natout and sout_same: status, detail = "MATCH-stdout", "no D2H dump; filtered stdout identical"
    else: status, detail = "MISMATCH-stdout" if natout else "NODATA", "no D2H dump; stdout differs or empty"
    lm, ln = ktime(se); cm = None
    if DO_CUDA and status.startswith("MATCH") and os.path.isdir(f"{HOME}/hec_cuda/{name}"):
        cd = f"{HOME}/hec_cuda/{name}"; srcs = " ".join(f for f in os.listdir(cd) if f.endswith(".cu"))
        if not os.path.exists(cd + "/main_cuda"):
            r, _, be = run(f"/usr/local/cuda-13.0/bin/nvcc -arch=sm_86 -O2 -w -cudart shared -I. {srcs} -o main_cuda", dict(os.environ), cd, 240)
        if os.path.exists(cd + "/main_cuda"):
            ec = dict(os.environ, LD_PRELOAD="/tmp/libktime.so", CUDA_MODULE_LOADING="EAGER", LD_LIBRARY_PATH="/usr/local/cuda-13.0/lib64")
            r, _, ce = run(f"./main_cuda {args}", ec, cd); cm, cn = ktime(ce)
    ratio = f"{lm / cm:.2f}" if lm and cm else ""
    rows.append((name, status, detail, f"{lm:.3f}" if lm else "", f"{cm:.3f}" if cm else "", ratio))
    print("\t".join(rows[-1]), flush=True)
open(HOME + "/hec_results.tsv", "w").write("\n".join("\t".join(r) for r in rows) + "\n")
