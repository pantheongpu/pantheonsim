# Matrix-core sum on gfx gfx942

16 inputs (tools/numerics/block_fma.py gen). The simulator's rule today (double sum, rounded once: block 16, every bit kept, round to nearest) gives a different word than the card on 8 of them.

No rule of the family (block width x extra bits x rounding x subnormals) reproduces the card: the unit is outside it (a tree of f32 roundings? a different alignment?). Take tools/fttn/gen_card_vectors.py's route with this run's results.
