# Adversarial inputs for matrix engines and math instructions

Tools that need no card to write and one run on a card to use (#664, #730). They are ours; the papers are cited for the idea.

## Block FMA: `tools/numerics/block_fma.py`

After Mikaitis, "Modeling block fused multiply-add units of matrix engines" (2023), and FTTN's four features. A matrix engine's dot
product of 16 f16 pairs and an f32 accumulator is modelled by a family of 140 rules: the block width (1, 2, 4, 8, 16 products added before one
rounding), the extra bits kept when the block's terms are aligned to the largest exponent (0, 1, 2, 3, 4, 8, 16), the rounding of the block's
exact sum (toward zero or to nearest even), and subnormals (kept or flushed). A product's place in the alignment is the sum of its
factors' exponents, whatever its significand, as on the cards measured.

* `block_fma.py gen` picks, from a pool of structured and random inputs (carries against a large accumulator, one big product against small
  ones, cancellations, a sum just past a tie, subnormals of both formats), the 19 or so that tell every pair of the 140 rules apart, each
  pair three times over.
* `block_fma.py infer VECTORS RESULTS` keeps the rules that reproduce a unit's results. No survivor is a result: the unit is outside the family
  (a tree of f32 roundings is, as one published CDNA2 model has it).
* `block_fma.py infer-inc tests/unit/tc86_card_vectors.inc` does the same on the f16 vectors recorded on a card.

**Checked against the cards.** The 10 f16 results of an RTX 3060 leave one rule, block 8, 1 extra bit, toward zero, which is the simulator's
Ampere rule (`kAmpereSumRule`: chunks of 8, cut at 2^(top-25)) and FTTN's row for that card (8, extra bit 1, truncate). The 12 of an H100
leave block 16, 2 extra bits, toward zero: Hopper's rule (chunks of 16, cut at 2^(top-26)). The first version of the family took a product's
place from the leading bit of the product itself; the 3060's vectors rejected it (8 of 10), which is what led to the frame rule above. The
test `numerics_tools` holds both results, so a change to either rule that the generator would not notice fails there.

## Math instructions: `tools/numerics/xscope_inputs.py`

After Xscope (Guo and Gopalakrishnan et al., HPDC 2022): the inputs where two implementations part ways are at the edges of a function's
range. `gen <fn>` writes about 2,500 inputs for `rcp rsq sqrt exp2 log2 sin cos` (every binade's edge values, the subnormal edges, signed
zeros, infinities, NaNs, the overflow of exp2, the 1.0 of log2, sin and cos's quarter turns), `ref` computes a reference with Python's
libm, and `compare` classes the differences between two devices' results: `class` (a NaN, infinity, zero or subnormal against something
else: what a program notices), `ulp` (the distance), `zero_sign`. The simulator's own f32 transcendentals are the host's on the targets
without a card (#729); this is the harness to put a card's and the simulator's results through when there is one.

## An AMD card, in one command (#730)

```
tools/fttn/card-run-amd.sh <out-dir>
```

builds `tools/fttn/amd_matrix_probe.cpp` for the card's architecture (v_mfma_f32_16x16x16f16 on gfx908, gfx90a, gfx942, gfx950; WMMA on gfx11
and gfx12), runs the generated inputs one instruction each, and `tools/fttn/amd_card_report.py` writes `matrix-sum.json` and `matrix-sum.md`: the
rules that reproduce the card, and whether the simulator's rule (a sum in double, rounded once: block 16, every bit kept, to nearest) agrees.
`card-run-amd.sh --analyze <dir>` is the analysis alone. Nothing here changes a profile: the AMD profiles have no `numerics:` rule key for
the matrix core yet, so a run's `matrix-sum.json` is the evidence a later change adds that key and its provenance from.

The probe runs on the simulator too (`amd_matrix_probe`, on a ROCm install with hipcc): on the simulated MI300X, MI250X, MI350X, RX 7900 XTX
and RX 9070 XT it must come out `agrees`, which checks the probe's lane layout against the simulator and the simulator against the
family. It does not check the layout against a card: that is the first card run's job. That run was made on 2026-12-17 on an MI300X and an MI350X: both gave words the CDNA3 model reproduces on every input, which a wrong lane layout would not
(docs/matrix-numerics.md, "What an MI300X and an MI350X gave").

Cards still wanted, all of them for this one command: MI210 or MI250X (gfx90a), RX 7900 XTX (gfx1100),
RX 9070 XT (gfx1201), MI100 (gfx908; it has no profile yet).
