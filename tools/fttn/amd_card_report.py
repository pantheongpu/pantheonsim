#!/usr/bin/env python3
"""What an AMD card's run of tools/fttn/amd_matrix_probe.cpp says about its matrix core's sum: the rules of tools/numerics/block_fma.py's family that
reproduce its results, set beside the rule the simulator has today.

  amd_card_report.py <out-dir>      reads gpu.txt, vectors.txt and results.txt; writes matrix-sum.json and matrix-sum.md

The simulator today sums an instruction's 16 products and the accumulator in double, in order, and rounds once (docs/matrix-numerics.md): in the
family that is a block of 16 with every bit kept (extra 16), rounded to nearest even. A card whose results that rule reproduces needs no
change; one it does not, and the family does, gives the rule to fit; one neither does (a tree of f32 roundings, as one published CDNA2 model
has) is outside the family and goes to the card-vectors route of tools/fttn/gen_card_vectors.py.

Our own script. Run it with python3 -I.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "numerics"))
import block_fma as bf  # noqa: E402

TODAY = dict(chunk=16, extra=16, rnd="rn")


def main():
    d = sys.argv[1]
    gpu = open(os.path.join(d, "gpu.txt")).read().strip().splitlines()
    vecs = bf.read_vectors(os.path.join(d, "vectors.txt"))
    res = bf.read_results(os.path.join(d, "results.txt"))
    if len(res) != len(vecs):
        sys.exit("%d results for %d inputs" % (len(res), len(vecs)))
    live = bf.survivors(vecs, res)
    out = bf.summarize(live, len(vecs))
    out["gpu"] = gpu
    today = [m for m in live if all(m[k] == v for k, v in TODAY.items())]
    out["simulator_today"] = TODAY
    out["verdict"] = ("agrees" if today else "differs" if live else "outside_family")
    out["mismatches_of_today"] = sum(bf.run(dict(TODAY, sub=True), a, b, c) != r for (a, b, c), r in zip(vecs, res))
    json.dump(out, open(os.path.join(d, "matrix-sum.json"), "w"), indent=1)
    with open(os.path.join(d, "matrix-sum.md"), "w") as f:
        f.write("# Matrix-core sum on %s\n\n" % (gpu[0] if gpu else "?"))
        f.write("%d inputs (tools/numerics/block_fma.py gen). The simulator's rule today (double sum, rounded once: block 16, every bit kept, "
                "round to nearest) gives a different word than the card on %d of them.\n\n" % (len(vecs), out["mismatches_of_today"]))
        if not live:
            f.write("No rule of the family (block width x extra bits x rounding x subnormals) reproduces the card: the unit is outside it "
                    "(a tree of f32 roundings? a different alignment?). Take tools/fttn/gen_card_vectors.py's route with this run's results.\n")
        else:
            f.write("Rules that reproduce every result: " + ", ".join("block %d, %d extra bits, %s, subnormals %s" % (m["chunk"], m["extra"], m["rnd"], "kept" if m["sub"] else "flushed") for m in live) + "\n\n")
            f.write("Verdict: the simulator's rule %s.\n" % ("agrees" if today else "differs"))
    print(open(os.path.join(d, "matrix-sum.md")).read())


if __name__ == "__main__":
    main()
