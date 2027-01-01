# Round 38 part M: the big rows without a card, and patch 0233 (Qwen4's FP8 matmuls for sm_120)

Branch `r38-cpubig`, on 53f9e0177. Rig: 32 vCPUs (16 cores) of a Xeon Platinum 8488C, 247 GiB of memory, no GPU. Simulated card: RTX PRO 6000
Server Edition unless said. "CPU offload" is `--mode turbo` with no card visible; "simple" is `--mode simple`. Scripts: `scripts/r38-cpubig/`, data:
`docs/cpubig-r38-data/`. Figures are medians, with the lowest and highest run in brackets.

## 1. Ergo 1.1T, all 64 layers

Amazon-FMR/Ergo revision 6c3135eb, embedding and head included, in 8 groups measured one at a time (memory holds one group). 3 runs per group and
mode, each the mean of 3 timed decode passes; all 48 runs passed the program's check. Tree 53f9e0177.

| mode | context | seconds a token | tokens a second |
|---|---|---|---|
| CPU offload | 512 | 0.525 | 1.905 [1.808, 1.915] |
| CPU offload | 32,768 | 0.611 | 1.638 [1.605, 1.653] |
| simple | 512 | 46.6 | 0.0215 [0.0214, 0.0216] |
| simple | 32,768 | 120.0 | 0.0083 [0.0080, 0.0084] |

These are 1 / (the sum of the groups' times): an estimate for the whole model from measured parts, decode only, not an end-to-end run. The ranges add up
the groups' lowest and highest runs.

## 2. Qwen4-35B-A3B-FP8 before patch 0233

89 prompt tokens, 3 uncounted warm tokens, then 16 new tokens (15 timed steps). Tree 53f9e0177.

| mode, simulated card | vCPUs | runs | decode tok/s | prefill tok/s |
|---|---|---|---|---|
| CPU offload, RTX PRO 6000 | 32 | 5 | 0.207 [0.206, 0.207] | 1.14 [1.14, 1.15] |
| CPU offload, RTX PRO 6000 | 16 | 3 | 0.110 [0.109, 0.110] | 0.61 |
| simple, RTX PRO 6000 | 32 | 5 | 0.108 [0.106, 0.110] | 0.878 [0.878, 0.879] |
| CPU offload, H100 | 32 | 3 | 1.98 [1.94, 1.99] | 12.9 [12.5, 13.0] |

Why ten times slower on the RTX PRO 6000's profile: a trace (3 warm, 4 new tokens) counted every launch of the two FP8 expert matmuls (592 batched, 352 grouped)
as "another build", so all ran in the simulator. On the H100's profile all 967 (615, 352) ran as host code. Patches 0046 and 0047 list only the 24 builds Triton makes for sm_90.

## 3. Patch 0233

Triton's autotuner makes the same 12 + 12 configurations for sm_120, but with another instruction, so adding fingerprints alone would give wrong bits:

- sm_90: a block of 128 products is eight `mma.sync.m16n8k16` on f16, in turbo a chain of fused f32 steps (`kChain`).
- sm_120: four `mma.sync.m16n8k32.f32.e4m3.e4m3.f32`, each over 32 contiguous k. In turbo (`VGPU_TC_EXACT=0`) the interpreter gives each one the exact sum of its
  32 products and the accumulator, rounded once toward zero.

The host code has that second sum, AVX-512 and scalar, done in double, where it is exact (the reasoning is in `ptx_host_kernels_fp8.inc`). It is used only
for the 24 listed sm_120 builds, and only while the interpreter's rule is this one: with a card's own FP8 sum in force the launch stays in the
simulator. The switches and the check of each shape's first launch against the simulator are 0046's and 0047's; there is no new switch, and the
change is on by default as those are. It touches the CPU path's FP8 files and tests only (no change to `interpreter.cpp`).

This is the simulator's turbo sum, not a claim about the card's own FP8 rounding.

Proof per build, commit 3e1496e16:

- `test_turbo_fp8_grouped_sm120` and `test_turbo_fp8_batched_sm120` against the interpreter, byte for byte, in CI on one build of each kernel (simple, turbo,
  turbo scalar). On the rig all 24 builds, AVX-512 and scalar: 48 of 48 runs pass (`builds.sh`, `builds.tsv`).
  No build failed, so none is left out.
- The sum itself: on the batched test's 15 cancelling cases the interpreter's bytes are the rule above, and five other rules (to nearest, 16 at a time, all 128 at
  once, the four in reverse, sm_90's chain) are each rejected by all 15, on all 12 batched builds.
- Rounding to nearest put into the host code on purpose: both tests fail, AVX-512 and scalar.
- The model with every launch checked (`_CHECK=all`): 1,904 launches (1,552 batched, 352 grouped) the same, 0 different.

## 4. Qwen4 before and after

`ab.sh`: 5 rounds, the order turned round each time, 32 vCPUs, 15 timed steps. Before: 53f9e0177. After, and the H100's profile: 3e1496e16.

| CPU offload | runs | decode tok/s | prefill tok/s | whole run |
|---|---|---|---|---|
| RTX PRO 6000, before | 5 | 0.207 [0.207, 0.208] | 1.14 [1.14, 1.14] | 556 s |
| RTX PRO 6000, after | 5 | 1.93 [1.93, 1.94] | 12.7 [12.6, 12.7] | 154 s |
| H100 | 5 | 1.99 [1.96, 2.01] | 12.9 [12.5, 13.0] | 136 s |

Decode 9.3 times, prefill 11.1 times. One earlier single run after the patch gave 1.89 and 12.3 (`first` in the data).

The output does not change: before and after print the same 16 tokens and the same top three logits at every step, in every run.

Against other modes the text differs, before and after alike:

| run | text |
|---|---|
| CPU offload, RTX PRO 6000 (before and after) | Elise Marchand, who had lost her husband to the sea three winters before |
| CPU offload, H100 | Eriksson, who had lost her husband to the same sea she now guarded |
| simple, RTX PRO 6000 | Erikssen. She had lost her husband to the same stretch of coast three |

Tie-aware check against simple mode (`tieverify.py`): with its default tolerance (4 ulps) the verdict is BAD. The first token already differs, where simple mode's own
top two are 0.75 apart (6 ulps). With 24 ulps (3 logits), the spread `turbo/docs/keepfix-r34.md` section 4 measured between two native forms of this model, it is a tie.
Turbo has "E" at 18.25 where simple mode has 20.875, 2.6 logits lower. So this check does not show that the text is right; it shows a difference no larger
than that spread. None of the three texts is the real card's greedy one ("Elise Halvorsen").

## 5. Proofs

Commit 3e1496e16 against 53f9e0177, clean Release builds, rig as above, no card (`proofs.sh`; output in `cpubig-r38-data/proofs.md`). Commits after 3e1496e16 change
`docs/` and `scripts/r38-cpubig/` only.

| proof | result |
|---|---|
| turbo-lint, check.sh | ok; the layer reproduces public |
| unit tests | 224 of 224 pass |
| stand-in suites | 29 ok, 0 failed |
| 140 files, nothing set (sm_90 programs, H100 profile) | 0 differ |
| 140 files, `VGPU_HOST_GPU_DEFAULTS=0` | 0 differ |
| 140 files, sm_120 programs, RTX PRO 6000 profile | 1 differs: `heat2d.simple.d2h` |

`heat2d` computes with `malloc` memory it never filled (`turbo/docs/spmv-r37.md`). Run again by hand, the tree without the patch alone gave 8 different results in 12 runs; with
each large `malloc` a fresh zeroed mapping, all 48 runs (both trees, simple and turbo) give one result. So the difference is the program's own.

The 140 files contain no Triton FP8 matmul: they show that nothing else moved. The FP8 path's own proof is section 3.

Not done: no run on a real card, no run on a CPU without AVX-512 (the scalar path is covered by the unit tests only), and no other model that uses these kernels.
