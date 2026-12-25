#!/usr/bin/env python3
"""Replay of the B200 split-K scans of 2026-12-19 against the slice model of `split_probe survey` (no GPU, standard library only).

    python3 -I tools/cublas_splitk/scan_check.py <repo>            prints, per scan file, how many of its (a, b) rows disagree with the slice model
    python3 -I tools/cublas_splitk/scan_check.py <repo> --check    the CI test: holds those counts to the pinned numbers

Inputs: nvidia/tests/data/card/b200/probes/splitk-scan/<in>_<out>_<m>x<n>x<k>_t<ta><tb>_a<a>.txt.xz (lines "a b count", from `split_probe shape`, alpha 1, beta 0)
and survey.txt in the same directory (the survey line of the shape: the slice length L and the verdict).
count(a, b) is what is left of the k - 2 ones after the two cancelling products at a and b met: the model says k minus the end of the later product's chunk when a and b
sit in one slice, and k minus the end of the later one's slice otherwise (slices summed in order); chunk 16 (fp16, bf16) and 8 (tf32) on this card.
What the scans show (B200, driver 595.112.13, cuBLAS 13.2, values of a per shape: 0, 1000, 8191 and k - 1; the tf32 256x256x4096 shape has 0, 1000 and 4095, its fourth scan used an a beyond K and was dropped):
 * the three 'ok' shapes and the fp16 and bf16 'odd' shapes follow the model for a = 0, 1000, 8191 in every one of their 16,383 rows each; the 'odd' verdict of the survey comes
   from a = k - 1 alone: with the last product as a, the b of the middle slices give count k (nothing lost) where the model says 0 (bf16 64x64x16384 slices 5 to 7, fp16 64x128x16384
   slices 4 and 5, fp16 1024x1024x16384 b in 8192..16367 and the last chunk gives 8192 where the model says 0);
 * the tf32 256x256x4096 shape follows no slice model at chunk 8 for any a (its counts for a = 0 are those of a chain of chunks of 8 that starts with a chunk of 4).
Second session (splitk-scan2, CUDA 13.0 cuBLAS, a at every slice start and end, the neighbours, 1000 and k - 1; same L and slice counts as the first): the fp16 and bf16 'ok' shapes
follow the model in every row (0 of 180,220 and 344,056 rows); the 'odd' ones disagree ONLY in rows where a lies after b in K (0 rows with a before b): the +big product later than the -big one.
The disagreements start where both products are in the last slices (b >= 9280 for bf16 64x64, 9472 for fp16 64x128; count k or more where the model says 0), a rule that depends on the sign order,
which is what an fp32 sum of slice partials with the big value of one sign would give; a straight emulation (chain of slice partials, RN or RZ) does not reproduce them (0 of 35 sampled rows).
No rule is derived from this: a layout that reproduces these rows would have to name where the last slice's partial sum meets the others, and the data of four values of a do not."""
import glob, lzma, os, re, sys

PIN = {   # file -> (rows, rows that disagree with the slice model)
    "bf16_f32_2048x64x16384_t01_a0": (16383, 0), "bf16_f32_2048x64x16384_t01_a1000": (16383, 0), "bf16_f32_2048x64x16384_t01_a16383": (16383, 0), "bf16_f32_2048x64x16384_t01_a8191": (16383, 0),
    "bf16_f32_64x64x16384_t01_a0": (16383, 0), "bf16_f32_64x64x16384_t01_a1000": (16383, 0), "bf16_f32_64x64x16384_t01_a16383": (16383, 5568), "bf16_f32_64x64x16384_t01_a8191": (16383, 0),
    "f16_f32_1024x1024x16384_t01_a0": (16383, 0), "f16_f32_1024x1024x16384_t01_a1000": (16383, 0), "f16_f32_1024x1024x16384_t01_a16383": (16383, 8191), "f16_f32_1024x1024x16384_t01_a8191": (16383, 0),
    "f16_f32_128x512x16384_t01_a0": (16383, 0), "f16_f32_128x512x16384_t01_a1000": (16383, 0), "f16_f32_128x512x16384_t01_a16383": (16383, 0), "f16_f32_128x512x16384_t01_a8191": (16383, 0),
    "f16_f32_64x128x16384_t01_a0": (16383, 0), "f16_f32_64x128x16384_t01_a1000": (16383, 0), "f16_f32_64x128x16384_t01_a16383": (16383, 4736), "f16_f32_64x128x16384_t01_a8191": (16383, 0),
    "tf32_f32_128x64x8192_t00_a0": (8191, 0), "tf32_f32_128x64x8192_t00_a1000": (8191, 0), "tf32_f32_128x64x8192_t00_a8191": (8191, 0),
    "tf32_f32_256x256x4096_t01_a0": (4095, 4015), "tf32_f32_256x256x4096_t01_a1000": (4095, 4031), "tf32_f32_256x256x4096_t01_a4095": (4095, 219),
}


def survey(d):
    out = {}
    for line in open(os.path.join(d, "survey.txt")):
        w = line.split()
        out[tuple(w[:7])] = (int(w[10]), w[-1])
    return out


PIN2 = {
    "bf16_f32_2048x64x16384_t01": (180220, 0, 0, 0),
    "bf16_f32_64x64x16384_t01": (753646, 55680, 0, 55680),
    "f16_f32_1024x1024x16384_t01": (98301, 16398, 16, 16382),
    "f16_f32_128x512x16384_t01": (344056, 0, 0, 0),
    "f16_f32_64x128x16384_t01": (589810, 35520, 0, 35520),
    "tf32_f32_128x64x8192_t00": (1318848, 0, 0, 0),
    "tf32_f32_256x256x4096_t01": (4198266, 4101554, 2051382, 2050172),
}   # splitk-scan2: file -> (rows, rows that disagree with the slice model, with a before b, with a after b)


def scan2(root):
    """splitk-scan2: the 2026-12-19 second session (CUDA 13.0 cuBLAS, the layout of the first), a at every slice start and end and the neighbours (+-1), a = k - 1 and 1000,
    stored as runs 'a b-first b-last count' (b == a skipped)."""
    d = os.path.join(root, "nvidia/tests/data/card/b200/probes/splitk-scan2")
    sv = survey(d)
    got = {}
    for f in sorted(glob.glob(os.path.join(d, "*_runs.txt.xz"))):
        name = os.path.basename(f)[:-len("_runs.txt.xz")]
        i, o, m, n, k, ta, tb = re.match(r"(\w+?)_(\w+?)_(\d+)x(\d+)x(\d+)_t(\d)(\d)$", name).groups()
        k = int(k)
        L, verdict = sv[(i, o, m, n, str(k), ta, tb)]
        chunk = 8 if i == "tf32" else 16
        rows = miss = lo_a = hi_a = 0
        for line in lzma.open(f, "rt"):
            a, b0, b1, r = map(int, line.split())
            for b in range(b0, b1 + 1):
                hi, lo = max(a, b), min(a, b)
                want = k - ((hi % L) // chunk + 1) * chunk if hi // L == lo // L else k - min((hi // L + 1) * L, k)
                rows += 1
                if r != want:
                    miss += 1
                    if a < b: lo_a += 1
                    else: hi_a += 1
        got[name] = (rows, miss, lo_a, hi_a)
        print(f"{name:34s} L {L:5d} survey {verdict:3s}: {miss:6d} of {rows} rows disagree with the slice model ({lo_a} with a before b, {hi_a} with a after b)")
    return got


def main():
    root = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "."
    d = os.path.join(root, "nvidia/tests/data/card/b200/probes/splitk-scan")
    files = sorted(glob.glob(os.path.join(d, "*.txt.xz")))
    if not files:
        print("no scans under", d); return 1
    sv = survey(d)
    got, bad = {}, []
    for f in files:
        name = os.path.basename(f)[:-7]
        i, o, m, n, k, ta, tb, a = re.match(r"(\w+?)_(\w+?)_(\d+)x(\d+)x(\d+)_t(\d)(\d)_a(\d+)", name).groups()
        k, a = int(k), int(a)
        L, verdict = sv[(i, o, m, n, str(k), ta, tb)]
        chunk = 8 if i == "tf32" else 16
        rows = miss = 0
        for line in lzma.open(f, "rt"):
            _, b, r = line.split(); b = int(b); r = int(r)
            hi, lo = max(a, b), min(a, b)
            want = k - ((hi % L) // chunk + 1) * chunk if hi // L == lo // L else k - min((hi // L + 1) * L, k)
            rows += 1; miss += r != want
        got[name] = (rows, miss)
        print(f"{name:42s} L {L:5d} survey {verdict:3s}: {miss:5d} of {rows} rows disagree with the slice model")
    got2 = scan2(root)
    if "--check" in sys.argv:
        if got2 != PIN2:
            print("FAIL: splitk-scan2", {k: (got2.get(k), PIN2.get(k)) for k in sorted(set(got2) | set(PIN2)) if got2.get(k) != PIN2.get(k)}); return 1
        if got != PIN:
            bad = [f"{k}: {got.get(k)} (pinned {PIN.get(k)})" for k in sorted(set(got) | set(PIN)) if got.get(k) != PIN.get(k)]
            print("FAIL:", bad); return 1
        print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
