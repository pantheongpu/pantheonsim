# Round 36 part Q6: mini-B's third runs

Card: RTX PRO 6000 (g7e.4xlarge, 16 vCPU, driver 620.70.10), simulated `nvidia/rtx-pro-6000-server`, tree `33e889e14`, PyTorch 2.14.1+cu130.
Program: `scripts/r34-keepfix/mini_ergo_margin.py`, mini-B's shape (hidden 1024, 12 layers, fp16, 128 prompt tokens, 32 new). Scripts:
`scripts/r36-w6-minib3/`, data: `docs/minib3-r36-data/`.

## 1. Answer

- **A tie, not a wrong value.** The third runs that differ all differ at decode step 12, where native's two best logits (tokens 1142 and 753) are one
  fp16 step apart. In those runs the two come out exactly level and argmax takes the lower id. Native gives the same other ids when the same prompt is
  run in a batch of 3.
- What varies from run to run is which side computes the first few products of each shape while the card's cuBLAS warms up. With every product on the
  card, third runs give one output.
- No code was changed for mini-B; patch 0180 (section 6) is for vit_b_16's and convnext_tiny's training. It is the same tie as in `turbo/docs/keepfix-r34.md`, section 3.
- On the tree this was measured on, settled mini-B keeps its kernels in the simulator because the card's trial is ended while the kernels' images load. That costs 0.2 s
  of 5.7 s per settled run and saves 13 to 14 s in each of runs 2 and 3. With image trimming, now a default, it settles on the card and beats native
  (4.36 against 4.89 s; section 5).

## 2. The rate

20 rounds, two identical variants, three runs each from an empty route directory; `tieverify.py` against native (`rate.jsonl`, `tieverify-rate-run*.md`):

| run | ok | tie | BAD | different outputs |
|---|---|---|---|---|
| 1 (cold) | 40 | 0 | 0 | 40 |
| 2 (policy cpu) | 40 | 0 | 0 | 1 |
| 3 (trial of the default policy) | 34 | 6 | 0 | 28 |

"Different outputs" counts hashes of the logits; the ids of an `ok` run are native's.

Later runs do it too: 6 sequences of 12 runs (`long.jsonl`) gave 69 ok and 3 ties, at runs 3, 5 and 10. Third runs of both series: 7 of 46.
There is no "after" rate, as nothing was fixed.

## 3. A good and a bad third run

- **Route record, plan, sides:** the same. Plan `trial`, policy `default`, reference `cpu`; 0 kernel launches on the card, 62,662 in the simulator; about
  11,705 cuBLAS products on the card and 830 on the host. Only that split moves, by a few calls, and no split value separates good runs from bad.
- **First difference** (`first-difference.md`). 50 more third runs were recorded, only the pass that makes step 12's logits (recording every pass changed the
  timing: 52 runs, none differed). 6 of 50 differed. Good run 1 against bad run 10: every operator is equal up to number 215, a `bmm` of shape
  (16, 1, 140), with the same inputs; 1 of its 2,240 values is one fp16 step off (0.070862 against 0.070923). In the other five the key/value cache
  made by earlier steps already differs.
- **Step 12's logits** (`step12.md`): native and the good run 1.98145 / 1.98047; five bad runs 1.98145 / 1.98145, one 1.98047 / 1.98047.
- **Is any operator wrong?** Each recorded operator was run again on the real card, natively, on the inputs the simulated run gave it (`replay.tsv`: native,
  run 2 and good third runs, about 28,000 operators; `replay-bad12.tsv`: the six bad runs' step). All are bit-identical but five kinds: `rsqrt` (at most 2
  float32 steps), `softmax` (6 fp16 steps), `sigmoid` (2), `mm` and `bmm`. The products are as close to the exact result as native's or closer. No
  index, copy, concatenation or nonzero differs. So no launch and no copy gave a wrong value.
- **Native's own spread** (`forms.tsv`), step 12, in fp16 steps:

| form | gap | ids |
|---|---|---|
| plain, twice | 1 | the same |
| batch 2 / 4 / 8 | 2 / 2 / 1 | the same |
| **batch 3** | **0** | **differ from step 12, as in the bad runs** |
| experts in reverse order, batch 1 / 2 / 3 / 4 | 2 / 2 / 3 / 3 | the same |
| float32, float64 | 1.17 | the same |

## 4. The cause

A new product shape goes to the host while the library's kernel for it is loaded on another thread (`warm_calls`), so how many go there depends on timing;
host and card round differently. Tested with `cause.sh`, every run a third run from the same restored route directory (`third.tsv`):

| 25 third runs each, alternating | products card / host | different outputs | ok | tie |
|---|---|---|---|---|
| today's rule | about 11,704 / 831 | 13 | 14 | 11 |
| every product on the card (`VGPU_HOST_GPU_LIBS_FORCE=1`) | 12,551 / 0 | **1** | 25 | 0 |

(All 25 start from one and the same record, so their 11 ties say nothing about the rate over fresh directories; that is section 2's.)

With the default policy fixed and a kept directory, 20 of 20 runs give one output either way (`cause.tsv`): once the split is on record it stops moving.
Measured: the table, and one output without the split. Inferred: that the few flips of settled runs (runs 5 and 10 above) are the same thing.

`VGPU_HOST_GPU_LIBS_FORCE=1` makes the output repeat. It is not proposed as a default: it would only hide a tie.

**mini-h2048** (part M5: one A/A run of five differed on an A10G). On this card, 64 new tokens, 5 runs each (`h2048-verify.md`): native always the same; all
simulator, default policy and all card each diverge at step 41, a tie of 1 bfloat16 step, every time (15 ties, 0 BAD). M5 found that runs with launches in
the simulator differ from token 31, 41 or 51 on; its odd A/A run was one of these. Not run on an A10G here, so for M5's own run this is inferred.

## 5. Why settled mini-B stays in the simulator

4 warm and 5 kept runs, whole program, seconds, median [min, max] (`fixed.tsv`; driver cache at its default size):

| side | warm runs 1 to 4 | whole run | prefill | decode | launches card / simulator |
|---|---|---|---|---|---|
| native | 19.6 19.5 18.3 4.8 | 4.840 [4.821, 4.848] | 1.748 | 0.667 | |
| all in the simulator, products too | 6.7 6.3 6.4 6.3 | 6.304 [6.284, 6.328] | 1.205 | 2.669 | 0 / 62,662 |
| default: products on the card | 20.3 5.7 5.8 5.8 | 5.805 [5.770, 5.833] | 0.863 | 2.295 | 0 / 62,662 |
| all on the card | 21.2 20.1 19.2 5.5 | 5.509 [5.479, 5.798] | 1.748 | 1.137 | 62,662 / 0 |
| the router's choice | 21.1 6.3 6.2 11.8 | 5.696 [5.677, 5.759] | 0.845 | 2.222 | 0 / 62,662 |
| the same again (A/A) | 21.3 6.3 6.2 11.8 | 5.681 [5.644, 5.736] | 0.840 | 2.213 | 0 / 62,662 |
| all on the card, trimmed images | 19.6 4.4 4.3 4.3 | 4.334 [4.305, 4.424] | 0.570 | 1.189 | 62,662 / 0 |
| the router's choice, trimmed images | 20.8 6.2 6.2 5.2 | 4.332 [4.313, 4.354] | 0.558 | 1.181 | 62,662 / 0 |

With a 4 GiB driver cache the kept rows are the same within 0.07 s.

- The router tries the card in run 4. The trial ends after 41 launches, with 5.9 s spent loading whole images for sm_120, so the card never gets a price and
  the router keeps the default policy: kernels in the simulator, products on the card.
- By time that is right today. Settled, all-card is 0.2 s (3%) faster than the choice, but its runs 2 and 3 take 20.1 and 19.2 s against the router's 6.3 and 6.2 (run 1 is about
  21 s either way; native needs three runs of 18 to 20 s too, until the driver's cache holds the images).
- With images trimmed (`VGPU_HOST_GPU_FIRSTFWD_MERC=1`, patch 0163) loading is cheap, and the router does pick the card: 4.33 s, faster than native's 4.84 s.
  Nothing else is needed for mini-B.

**On the current r36-pr2** (`688e77525`, where part S6 made the trimming a default; `tip.tsv`): 6 series of 6 runs, run 1 21.0 to 21.3 s, runs 2 and 3 4.6 to 6.4, from run
5 on 4.36 s [4.33, 4.69] with every launch on the card in 6 of 6 series; native 4.89. All 36 outputs are `ok`, no tie. The split and the tie are still there in the
runs before the choice; 6 third runs are too few to say how often they flip now.

## 6. TORCHHELP: vit_b_16's training

Not part of mini-B's question; main asked for it. When a library call has run on the card (cuDNN's first convolution), `VGPU_HOST_GPU_TORCHK` (patch 0080)
sends the program's launches to the card and drops the router. The router's own card policy also turns on BIGCARD, MEMTRACK and MEMTRACK_USER (0135); this
admission did not. On sm_120 the layer norm's backward kernel has an `ENDCOLLECTIVE`, which only BIGCARD admits, so each of its launches brought the
card's memory back: 654 GB in 9 steps of vit_b_16.

`VGPU_HOST_GPU_TORCHHELP=1` (patch 0180, off by default when written, **on by default** since turbo/docs/round36.md, "Defaults proved together") turns the three on at the admission, each only where the user did not set it and only with
CARDHELP on. Kernels refused before the admission are judged again. (In these programs the admission comes before the first launch, so there were none;
the stand-in test covers it.)

Training, batch 16, fp32, SGD; 2 warm and 5 kept runs (mini-B 5 and 5), order rotated; median of the runs' median step, ms [min, max] (`help.jsonl`):

| program | native | off | off, A/A | TORCHHELP=1 | A/A | CARDSTAY=1 | both |
|---|---|---|---|---|---|---|---|
| vit_b_16 | 41.10 [40.66, 41.15] | 8954 [8795, 9185] | 8937 [8852, 9088] | **152.4** [151.7, 155.1] | 151.9 [151.0, 157.9] | 8846 [8800, 9056] | **48.7** [47.8, 48.9] |
| convnext_tiny | 33.02 [32.97, 33.07] | 6423 [6387, 6516] | 6429 [6414, 6432] | **44.3** [44.2, 44.4] | 44.5 [44.2, 44.7] | 6417 [6410, 6437] | 44.3 [44.2, 44.4] |
| resnet18 | 5.76 [5.76, 5.77] | 6.86 [6.83, 6.97] | 6.87 [6.85, 6.88] | 6.85 [6.81, 6.87] | 6.81 [6.78, 6.86] | 6.90 [6.88, 6.97] | 6.83 [6.79, 6.85] |
| mini-B, decode ms a token | 21.6 [21.4, 22.1] | 70.9 [69.7, 71.1] | 71.5 [71.3, 72.6] | 71.7 [70.8, 72.0] | 71.8 [71.3, 72.0] | not run | not run |

| program | whole run, s: native / off / on / both | launches card / simulator: off | on |
|---|---|---|---|
| vit_b_16 (off: 9 steps, others 25) | 6.23 / 84.97 / 9.36 / 6.48 | 5,047 / 225 (225 refused) | 14,648 / 0 |
| convnext_tiny | 4.97 / 165.85 / 5.71 / 5.68 | 9,173 / 575 (575 refused) | 9,748 / 0 |
| resnet18 | 3.59 / 4.01 / 4.02 / 4.00 | 2,123 / 0 | 2,123 / 0 |

vit_b_16's remaining 152 against 49 ms is what CARDSTAY's direct copies remove; alone CARDSTAY does nothing here.

Outputs against native (`help-gradients.md`): the switch changes nothing beyond what runs differ by anyway.

| program | first-step gradients, worst tensor | loss, largest difference | between native runs |
|---|---|---|---|
| vit_b_16 | 1.35e-6 in every variant, off and on the same bits | 1.2e-7 | 0; 2.4e-7 |
| convnext_tiny | 1.58e-6 in every variant | at most 2.4e-7 | 2.3e-7; 4.8e-7 |
| resnet18 | 1.6e-5 to 2.2e-5 | 3.6e-3 to 9.2e-3 | 2.2e-5; 7.4e-3 |

mini-B: 49 ok, 1 tie, 0 BAD (native's 10 runs among them).

**With HELPKEEP** (patch 0177, not in r36-pr2 yet; it takes the helpers back when the router leaves its card policy). The admission drops the router, so
nothing would turn MEMTRACK on again; TORCHHELP therefore sets the three itself. Checked on a scratch merge of this branch
and `r36-w5-torchdec` (not pushed), `HELPKEEP=1 TORCHHELP=1`: vit_b_16 151.3 ms [150.1, 154.9], 14,648 / 0 launches, MEMTRACK still on at exit, the same
gradients; the alt, cardstay, settle and torchk stand-in suites pass (`hk.jsonl`). 0177 does not apply on today's r36-pr2 as it is: the context of its `#include` hunk in
`host_gpu.cpp` changed with 0176. That one line was adjusted for the test.

On the current r36-pr2 merged in (`tiphelp.jsonl`), TORCHHELP=1 against native: vit_b_16 153.7 [150.8, 154.2] / 40.7 ms, convnext_tiny 44.4 [44.3, 44.5] / 33.1 ms.

## 7. LIBS_WARM and the first runs

Main asked whether `VGPU_HOST_GPU_LIBS_WARM` (on by default; it is what makes the split of section 4 vary) should go off. Runs 1 to 5 from an empty route
directory, 3 series (resnet50, part D4's training loop: 1), whole-run seconds, medians (`warm.tsv`, all ranges with `warmtab.py`; driver cache not emptied):

| program | variant | run 1 | 2 | 3 | 4 | 5 | sum of 5 |
|---|---|---|---|---|---|---|---|
| mini-B (native 4.88) | defaults | 21.49 | 6.29 | 6.33 | 11.81 | 5.72 | 51.4 |
| | A/A | 21.08 | 6.33 | 6.31 | 11.77 | 5.71 | 51.3 |
| | `LIBS_WARM=0` | 20.85 | 6.26 | 6.94 | 13.68 | 6.31 | 53.8 |
| | `LIBS_FORCE=1` | 21.33 | 6.28 | 13.22 | 20.78 | 6.60 | 68.0 |
| mini-h2048 (native 5.07) | defaults | 20.06 | 5.08 | 6.11 | 10.77 | 5.06 | 46.8 |
| | A/A | 19.99 | 5.25 | 5.71 | 10.31 | 5.09 | 46.6 |
| | `LIBS_WARM=0` | 19.95 | 5.16 | 5.80 | 10.74 | 5.16 | 54.8 [47.2, 63.5] |
| | `LIBS_FORCE=1` | 18.78 | 20.96 | 5.15 | 5.15 | 5.17 | 55.2 |
| resnet50 (native 3.85) | defaults | 19.32 | 5.26 | 4.80 | 4.75 | 4.75 | 38.9 |
| | A/A | 19.40 | 5.25 | 4.78 | 4.74 | 4.74 | 38.9 |
| | `LIBS_WARM=0` | 19.31 | 5.54 | 5.01 | 5.03 | 5.01 | 39.9 |
| | `LIBS_FORCE=1` | 19.36 | 5.54 | 5.06 | 5.14 | 5.04 | 40.1 |

Leave it on. Without it the launching thread loads the cuBLAS kernels itself (0.41 s in the runs read), the router ends its trial of the default policy
early and settles mini-B with the products in the simulator too, in 3 of 3 series: 6.31 against 5.71 s. resnet50's 0.26 s a run is outside its steps (24.9 ms
either way) and was not traced. Third runs of mini-B with `LIBS_WARM=0`: 20 of 20 have native's ids (`warm3.tsv`), but hardly any product runs on the
card in them. mini-h2048 still differs from native in 12 of 15 runs, all ties.

## 8. LIBS2_MORE on this card

Main asked for one confirmation of part J5's `VGPU_HOST_GPU_LIBS2_MORE` (patch 0174, off by default, measured on an A10G) on sm_120, with its own scripts
(`more.sh`). 2 warm and 3 kept runs (`more-rows.tsv`); the error is the last step's results against native's:

| case, ms a step | native | unset | unset, A/A | LIBS2_MORE=1 | A/A | off/on | error off | error on |
|---|---|---|---|---|---|---|---|---|
| LSTM_eval | 1.34 [1.32, 1.34] | 3579 [3573, 3588] | 3593 [3585, 3696] | 1.47 [1.46, 1.47] | 1.47 [1.46, 1.47] | 2,440 | 2.0e-07 | 1.0e-07 |
| LSTM_train | 3.91 [3.91, 3.94] | 8618 [8455, 8970] | 8857 [8840, 8897] | 4.05 [4.04, 4.05] | 4.04 [4.04, 4.06] | 2,130 | fewer steps | 1.8e-09 |
| GRU_train | 3.85 [3.84, 3.87] | 6599 [6406, 6918] | 6669 [6363, 6685] | 3.88 [3.87, 3.89] | 3.88 [3.85, 3.90] | 1,700 | fewer steps | 3.7e-09 |
| ctc_train | 4.61 [4.58, 4.61] | 579 [556, 580] | 562 [556, 571] | 4.74 [4.73, 4.76] | 4.75 [4.73, 4.76] | 122 | 6.2e-09 | 3.2e-09 |
| eigh | 2.10 [2.10, 2.10] | 2.19 [2.19, 2.20] | 2.19 [2.19, 2.19] | 2.19 [2.19, 2.19] | 2.19 [2.19, 2.19] | 1 | same | same |
| svd_gesvda | 1.62 [1.62, 1.62] | 13.06 [12.97, 13.07] | 13.03 [13.03, 13.06] | 1.72 [1.71, 1.72] | 1.72 [1.71, 1.72] | 7.61 | same | same |
| spgemm | 0.29 [0.29, 0.30] | 59.72 [59.64, 59.94] | 58.72 [58.04, 59.23] | 5.20 [5.18, 5.27] | 5.19 [5.12, 5.31] | 11.5 | 3.8e-09 | same |

("fewer steps": J5's script takes fewer steps of a slow case, so those results are not of the same step.)

`libcheck36.py`'s 140 cases (`libcheck-sm120.tsv`): switch on 106 are native's bytes (the same 106 as on the A10G); unset 9; a second native run 134. The
other 34 have at most the unset path's error, but for `la.c64.lusolve` (2.3e-6 against 2.2e-6). Only the four singular-matrix cases raise, natively too.

## 9. Proofs

Tree `new` (this branch on r36-pr2 `9c0460230`), base that r36-pr2 without 0180 (`proofs.md`):

- `apply.sh` clean, `check.sh` 615 files, `turbo-lint` ok; unit tests 183 of 183, `test_turbo_torchhelp_r36` among them;
- stand-in suites 19 ok, 0 failed: unset, `TORCHHELP=1`, `LIBS2_MORE=1`. The torchk suite's new steps 5c and 5d check the switch, the user's own settings, and
  a kernel refused before the admission that reaches the card after it;
- 140-file proof, no card: 0 different, unset, `DEFAULTS=0`, `TORCHHELP=1`.

Again after merging r36-pr2 `688e77525` (`proofs-merged.md`): unit tests 189 of 189, stand-in suites 19 ok, 140 files 0 different from `new` with nothing set. After
the last merge (`f06c7c085`, CONVPLAN, off by default): it builds, the six library suites and 0180's unit test pass; the rest was not run again.

## 10. Not tested

- TORCHHELP on any other card or driver, with more than one GPU, with AMP, or on inference programs; CARDSTAY's part of the vit_b_16 gain on other programs.
- TORCHHELP switched off against on in the current r36-pr2 (there only on against native; the off rows are from `9c0460230`).
- The rate of ties in third runs on the current r36-pr2 beyond the 6 in `tip.tsv`; M5's mini-h2048 case on an A10G.
- A re-judged kernel on the real card: none of the programs here launches one before its first library call.
- LIBS2_MORE: the 140-file proof and programs that do not use its libraries, on this card (part J5 did both on the A10G).
