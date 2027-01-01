# Round 36 part R: resnet18's gap to native under LIBS2_PLAN (patch 0153, VGPU_HOST_GPU_CONVHOT)

Round 35 left resnet18 (torch.compile, fp16, batch 8, 224x224) at 2.0 ms a call against native 1.22 **on the A10G** (turbo/docs/triton-r35.md). This part
measured where the rest goes and removes part of it. Every number below is measured unless it says "estimate". Two machines:

| | card | driver | host |
|---|---|---|---|
| 3080 Ti | RTX 3080 Ti (sm_86), shared machine | 595.99.02 | Ryzen 5900X |
| A10G | A10G (sm_86), g5.2xlarge of its own | 620.70.10 | 8 vCPU |

## 1. Where the time goes

Natively the loop is limited by the card; under turbo by the host (issue time = steady time in every turbo row). A call is 20 convolutions and 36 card
launches. Stage timers (`prof-hot.patch`, one 4,000-call loop each), microseconds per convolution:

| | 3080 Ti off | 3080 Ti on | A10G off | A10G on |
|---|---|---|---|---|
| shim: rebuild the operation list (prepare_plan) | 3.4 | - | 4.8 | - |
| shim: sync_handle | 0.6 | - | 0.9 | - |
| the rest of the convolution | 19.4 | - | 25.4 | - |
| whole convolution | 23.5 | 14.6 | 31.0 | 20.0 |
| of it the real cudnnBackendExecute | 9.7-10.4 | 9.7-10.4 | 13.4 | 13.7 |

## 2. What changed

With `VGPU_HOST_GPU_CONVHOT=1` the host work around a convolution is done once per plan:
- the cuDNN shim keeps, with a finalized plan of one convolution, its operation and the runtime's call (all but the addresses);
- the runtime takes the shape's key from that call instead of hashing the shape again;
- LIBS2_PLAN's plan keeps the finalized variant packs of its last 16 address sets instead of making one per call.

The same library call runs with the same plan on the same addresses. `host_gpu_libs2plan:` gains `packs_kept=` and `packs_made=` (A10G, 4,000 calls:
79,967 kept, 42 made).

## 3. Before and after

Steady ms/call, medians [min, max], 5 kept rounds, alternating order. `off`/`off2` and `on`/`on2` are A/A pairs.

A10G:

| loop | native | off | off2 | on | on2 |
|---|---|---|---|---|---|
| resnet18, 50 calls | 1.137 [1.136, 1.139] | 1.768 [1.664, 1.859] | 1.761 [1.649, 1.790] | 1.523 [1.477, 1.566] | 1.578 [1.537, 1.738] |
| resnet18, 2,000 calls | 1.119 [1.118, 1.121] | 1.673 [1.656, 1.695] | 1.672 [1.623, 1.702] | 1.462 [1.439, 1.480] | 1.477 [1.448, 1.496] |
| resnet50, 50 calls | 2.816 [2.814, 2.820] | 4.092 [4.046, 4.194] | 4.181 [3.863, 4.213] | 3.511 [3.501, 3.625] | 3.492 [3.396, 3.523] |
| resnet50, 2,000 calls | 2.785 [2.784, 2.790] | 3.891 [3.851, 3.969] | 3.843 [3.763, 3.865] | 3.384 [3.323, 3.411] | 3.319 [3.263, 3.382] |

In the 2,000-call loops the gap to native shrinks by 35-38% (resnet18) and 43-52% (resnet50), over the off/on pairings. The ranges of off and on do not
overlap, except resnet18 at 50 calls, where on2's slowest run (1.738) lies inside off's range.
`DEFAULTS=0`, resnet18, 50 calls, 3 kept: 1,922 ms [1,226, 2,022].

3080 Ti, resnet18:

| loop | kept runs per variant | native | off | off2 | on | on2 |
|---|---|---|---|---|---|---|
| 50 calls | 5 | 1.077 [1.077, 1.077] | 1.336 [1.335, 1.343] | 1.328 [1.324, 1.343] | 1.341 [1.340, 1.363] | 1.352 [1.350, 1.356] |
| 2,000 calls, stopped early | 1-2 | 0.942 [0.941, 0.943] | 1.246 (1 run) | 1.256 [1.256, 1.256] | 1.133 [1.129, 1.138] | 1.118 [1.114, 1.121] |

**On the 3080 Ti the 50-call loop gains nothing** (on is 0.4-1.8% slower). The cause was not found; on the A10G the gain is there from about call 11
(per-call traces). The 2,000-call rows there are 1-2 runs and only indicate the direction. LIBS2_PLAN=0 on the 3080 Ti: 2.270 [2.223, 2.414];
DEFAULTS=0: 1,187 [920, 1,210] (3 kept).

## 4. Verify

| row | error against native |
|---|---|
| resnet18, off and on, both cards | 0, the same bytes |
| resnet50, off and on (A10G) | relative 5.9e-4, 49% of the values differ; off and on give the same bytes, so this is not the patch |
| DEFAULTS=0, resnet18 (A10G) | relative 4.9e-4 |

No trap and no refused image on the A10G. On the 3080 Ti one image was refused per run (the FIRSTFWD cut, measured before patch 0155).

### Training (backward convolutions take the kept call too)

Eager resnet18, fp32, batch 8, 30 steps, deterministic cuDNN (`train.sh`, 2 rounds after a warm one), A10G. First-step gradients, relative error per
tensor: off against on 2.4e-7 at worst, the same as off against off (turbo's training run does not repeat bit for bit, with or without the patch). Against
native 9.2e-2 at worst, the same off and on; that is TF32 rounding: with TF32 off, turbo is within 1.0e-5 of native (median 1.7e-6), while native with TF32
is 1.2e-1 from native without.

**A training step takes 268-270 ms under turbo, off and on, against 9.6-9.7 native.** This is not from the patch and was not profiled; every launch ran on
the card, and the run pulled 4.6 GB back from the card (`host_gpu_copyov`), which is where to look first.

## 5. Patch 0155's counters on driver 620.70.10 (A10G)

`cut_refused=0 cut_fallback=0` for resnet18 (1 cut) and in all 6 turbo runs of mini-B (51 cuts each), so this driver accepts the new cut form and the
fallback was not needed. mini-B, defaults, 3 runs (first one with an empty route directory): prefill 2.529, 1.992, 1.986 s, decode 9.5 tok/s each; with
CONVHOT=1 prefill 1.995, 1.981, 1.986 s, decode 9.5 tok/s; native 0.592-0.596 s and 26.4-27.1 tok/s. The first defaults run was the first turbo run on
the rig, so the prefill difference is not a result of the patch (mini-B has no convolution). tieverify: 3 ok, 3 tie, no BAD, at most 3 ulps.

## 6. Proofs

On the A10G rig, the merged round 36 tree (main 5b92e55dc's content) against this branch:
- 140 files, no card: 0 different with the switches unset, with `DEFAULTS=0`, and with `CONVHOT=1`.
- Unit tests: 168 of 168 passed, `test_turbo_convhot_r36` among them (4 cases).
- Stand-in suites: 16 of 17 passed. `amd-stub` failed with "rtorn read a torn record". It is flaky without this patch too: five more runs per tree gave
  2 failures on the base tree and 1 on this branch. It needs a fix of its own.
- `apply.sh`, `check.sh` and `turbo-lint.sh` pass.

## 7. Recommendation and what is left

**On by default**: add `VGPU_HOST_GPU_CONVHOT` to 0090's list. It is faster in all four A10G rows with the same bytes; the known cost is the 3080 Ti's
50-call loop above. It is off in this branch.

Left on the A10G: about 0.35 ms a call for resnet18. The convolutions' own part beside cuDNN's execute is about 6.3 us x 20 = 0.13 ms (estimate from
the stage timers); the other part is in the launches and the shims' other entry points and was not split further.

Not tested: other cards and drivers, sm_100 and newer, eager inference, gpt with the switch on, more than one thread executing the same plan. There is no native host profile on the A10G (that profile script failed with a cuDNN loading error; the timed
native rows run through ab26.py and are not affected).

Scripts: `scripts/r36-resnet/` (rows.sh, meas.sh, prof.sh, rigperf.sh, rigproofs.sh); data: `docs/resnet-r36-data/`.
