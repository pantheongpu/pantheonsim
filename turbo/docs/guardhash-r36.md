# Round 36 part M: why KRENT=all with its guard gives another output hash

AWS g5.2xlarge, A10G 24 GB (sm_86), driver 620.70.10, 8 vCPUs, torch 2.14.1+cu130, simulated `nvidia/a10g`, turbo code of main 5b92e55dc, route directory off
(every run is a first run). Data: `guardhash-r36-data/`; scripts: `scripts/r36-guardhash/`.

Part S (turbo/docs/keepwalk-r36.md section 3) saw moeload (7 GiB of expert weights joined, then 40 steps of 24 matmuls) finish with `KRENT=all` and the guard on, but
with a hash that was neither native's nor the defaults'.

**Finding: rounding, not a bug. No code was changed.** KRENT moves one weight conversion to the card; the cuBLAS product that reads it then runs on the card too
and gives the card's rounding instead of the simulator's. Every later step inherits that last-bits difference.

## 1. It reproduces, and the guarded hash is not even stable

moeload.py `--gib 7 --reserve`, 3 runs each:

| variant | hash, runs 1 / 2 / 3 | launches on the card |
|---|---|---|
| native | 4f837b63 / 4f837b63 / 4f837b63 | - |
| defaults | 72c1cf86 / 72c1cf86 / 72c1cf86 | 0 |
| DEFAULTS=0 | 72c1cf86 / 72c1cf86 / 72c1cf86 | 0 |
| KRENT=all, guard on | a89e8129 / 4d216564 / 36e50119 | 4 |
| KRENT=all, guard off | stopped at 120 s, 3 of 3 | - |
| ALL=1 (1 run) | a78729b9 | 5,786 |

Native's and the defaults' hashes are the ones part S got on the 3080 Ti. The defaults differ from native as well: the hash is of raw float bits, and the
simulator's cuBLAS path on the host CPU does not add in the card's order.

## 2. Which operations differ

`moetrace.py` runs the same program but keeps every intermediate tensor (one launch fewer, 5,785). Three guarded runs with the launch log gave the same sequence:

1. the int8-to-float conversion of a weight slice is bought by its rent (6 launches kept before in the run looked at): 7.6 GiB pushed, once;
2. the cuBLAS product right after it finds its operands on the card and runs there;
3. the add and the clamp of that layer go to the card by price; everything after stays in the simulator.

`replay.py` computed each of a trace's 960 products and 960 means again from the trace's own inputs, on the card and in the simulator, and compared bits:

| trace | products with the card's bits | with the simulator's bits | with neither | means: both |
|---|---|---|---|---|
| defaults | 1 (step 0 layer 1) | 959 | **0** | 960 |
| guard on, run 1 | 2 (step 0 layer 1, step 1 layer 2) | 958 | **0** | 960 |
| guard on, runs 2, 3 | 2 (step 0 layer 1, step 1 layer 3) | 958 | **0** | 960 |
| ALL=1 | 959 | 1 | **0** | 960 |

The one extra product is the first operation that differs from the defaults' run. Conversion, mean, add and clamp have the same bits on both sides. **Why the
hash changes from run to run:** the rent is made of measured seconds, so the purchase falls on layer 2 in one run and layer 3 in another (seen in the
traces; for the untraced runs of section 1 inferred).

## 3. How large it is

| trace | elements of x that differ from native's | max abs (x is in [-1, 1]) | product error, max / median | mean error, max | x updates not exact |
|---|---|---|---|---|---|
| native | 0 | 0 | 0.84 / 0.53 | 0.20 | 0 |
| defaults | 4,831,799 of 5,242,880 | 1.01e-6 | 6.06 / 3.44 | 0.26 | 0 |
| guard on, 4 traces | 4,860,569-5,042,091 | 1.13e-6 to 1.19e-6 | 5.75-6.35 / 3.42-3.46 | 0.24-0.32 | 0 |
| ALL=1 | 5,034,934 | 1.58e-6 | 3.48 / 0.53 | 0.26 | 0 |

x is compared after each of the 40 steps. The errors are against float64 on the operation's own inputs, in units of 2^-24 times the sum of |terms|; any
order of adding 2,048 terms stays below about 2,048. The relative difference of x reaches 2.8, on elements next to zero.

Stale or lost memory was looked for and not found: all 7 GiB of weights read back after the steps equal what the host sent (0 bytes differ, every trace),
and no operation has a result that is neither side's.

Verify modes (the simulator's result is kept, the card's compared with it), 10 steps unless noted:

| run | compared | result |
|---|---|---|
| `VERIFY=1`, KRENT=all and defaults (one run each) | 1,465 of 1,465 kernel launches, 3.3 billion words | 0 words differ |
| `VERIFY=1 VERIFY_NARROW=check`, KRENT=all, 2 steps | 313 launches, and all other memory after each | 0 words differ, `missed=0` |
| `LIBS_VERIFY=1`, KRENT=all and ALL=1 | 240 of 240 cuBLAS calls, 18.3 million elements | 17.6 million differ; mean relative 2.6e-6, worst 1.6e-3 (floored at 0.1% of the result's largest value), worst absolute 0.016; `wrong=0` |

So **no kernel launch differs beyond tolerance, or at all; the first and only differing operation is the cuBLAS product.** The control: under `LIBS_VERIFY=1`,
which keeps the simulator's products, KRENT=all (3 launches on the card) and ALL=1 (1,465 on the card) give the same output hash, dbc306b5, as the
defaults' `VERIFY=1` run.

## 4. mini-B

mini-B, 128 prompt and 32 new tokens, 3 runs each, against native (`minib-*` in the data):

| variant | token ids equal native's | tie-aware verify, worst difference before any divergence | final logits, max abs (largest logit 2.1) | launches on the card | wall s |
|---|---|---|---|---|---|
| native | 3 of 3 (bits equal too) | 0 | 0 | - | 5.6-6.1 |
| defaults | 3 of 3 | ok, 2 ulps | 0.0024-0.0029 | 30,088-31,294 | 9.5-10.4 |
| KRENT=all, guard on | 3 of 3 | ok, 1-2 ulps | 0.0024-0.0029 | 32,000-32,134 | 11.1-11.6 |
| KRENT=all, guard off | 3 of 3 | ok, 3 ulps | 0.0024 | 58,931-59,814 | 25.6-26.7 |
| DEFAULTS=0 | 3 of 3 | ok, 2 ulps | 0.0024-0.0029 | 14-39 | 11.3-11.4 |

One ulp is one fp16 step at native's top logit. The raw logit bits change from run to run in every simulated variant, DEFAULTS=0 included, so an unstable hash is not
KRENT's alone. KRENT=all was slower than the defaults here too; the recommendation of turbo/docs/keepwalk-r36.md (do not set it) stands.

## 5. Not tested

Qwen4 (no 48 GB card); the 3080 Ti again (its guarded hash 1090f427 was the same in part S's 3 runs; that it has this cause is inferred); KRENT=1; other
programs. `VGPU_HOST_GPU_VERIFY` sends every launch it can to the card, so it checks the kernels, not KRENT's own sequence of moves; sections 2 and 3 check that.
No turbo code changed, so the unit tests, stand-in suites and the 140-file proof were not run.
