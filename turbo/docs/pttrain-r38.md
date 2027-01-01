# PyTorch transformer training on a card of another architecture (round 38 part H, patch 0225)

Rig: NVIDIA A10G (sm_86, driver 620.70.10), 8 vCPU, PyTorch 2.14.1+cu130. Base: 53f9e0177. Code: 265da4636.

## 1. What did not finish

`scripts/r37-fwspeed/torch37.py torch gpt` (4 layers, 512 wide, 8 x 256 tokens, AdamW) did not end in 900 s in round 37 (turbo/docs/fwspeed-r37.md, section 7), as an A10G on an A10G.

* **As the card itself it ends on the base already**: 20.3 ms a step in 3 of 3 runs. Which change of round 37 did that was not found. It is not `VGPU_HOST_GPU_TORCHFIRST` alone: without
  it the program ends too, in 120 s (1 run). With `VGPU_HOST_GPU_DEFAULTS=0` it still does not end in 150 s (7 runs).
* **As a T4 it did not end**: 240 s on the base; 900 s on 265da4636 with the new switch off (1 run each). **As an H100** it ended with steps 3.5 times as long as the card's.

## 2. The cause

PyTorch compiles some kernels for a range of architectures only. In every other image the kernel is a stub that prints "is for sm75-sm79, but was built for sm86" or asserts. PyTorch picks
the kernel by the architecture the *simulated* card reports; turbo gives the card the module's image for the *card's* architecture, where that kernel is the stub. Turbo refuses the stub, rightly
(patch 0065), so every such launch was simulated and its memory moved both ways.

| simulated | kernel | in the A10G's image |
|---|---|---|
| T4 (sm_75) | `fmha_cutlass{F,B}_*_sm75`, memory-efficient attention forward and backward | stub, 512 bytes; the `_sm80` one beside it is real |
| H100 (sm_90) | `vectorized_elementwise_kernel<8, ..., false>` | stub; `<4, ..., false>` beside it is real |

## 3. The change

`VGPU_HOST_GPU_SIBLING`, on by default; `0` or `VGPU_HOST_GPU_DEFAULTS=0` is the old behaviour. The launch goes to the card as the sibling PyTorch itself would have picked for that card, with the
same arguments, grid and block. The simulator, when it runs the launch, still runs the program's own kernel. Turbo mode only.

* Attention: 18 kernels are in a table (`vgpu/host_gpu_r38_sibling.hpp`) with the shared memory PyTorch asks for as a T4 and the amount the `_sm80` kernel needs, both measured. A launch that asks for
  another amount (another PyTorch version, say) is left alone.
* Elementwise: the elements a thread takes do not depend on the width (`CUDALoops.cuh`), so the grid is the same. The form with 128 bytes a thread has another grid and is left alone.
* The sibling is only used where the program's kernel is refused as a stub in the card's image, and where parameter sizes, launch bound and static shared memory agree. If the card has the program's own kernel
  as a real one, the pairing is dropped from the next launch on.
* The backward kernel lays out a workspace the host allocated for the other kernel. Its size was compared natively and as a T4 over 192 shapes: equal wherever a sibling is used. The 18 shapes that differ
  (float16, heads of 65 to 128) are ones where a T4 takes `128x64_k128`, which is not in the table.

Tests: `test_turbo_sibling_r38` (names, table, architectures, default) and the stand-in suite `sibling` (`run_host_gpu_r38_sibling_stub.sh`, 12 runs).

## 4. Rows

Step times in ms, 2 warm and 5 kept runs, order turned, median [min, max]. "Off" is `VGPU_HOST_GPU_SIBLING=0`, stopped after 150 s. All rows: `docs/pttrain-r38-data/rows.md`.

| training | A10G natively | as a T4 | T4, off | as an H100 | H100, off |
|---|---|---|---|---|---|
| gpt, float32 (torch37.py) | 19.80 [19.75, 19.81] | 20.33 [20.31, 20.57] | not in 150 s (1 run), nor 900 s (1 run) | 20.40 [20.37, 20.43] | 70.02 [69.83, 70.13] (3 kept) |
| gpt, float16 autocast, dropout | 13.23 [13.22, 13.24] | 14.24 [14.16, 14.77] | not in 150 s (1 run) | 14.29 [14.26, 14.62] | not in 150 s (3 runs) |
| encoder with a padding mask | 25.88 [25.83, 25.89] | 27.09 [27.04, 27.82] | not in 150 s (1 run) | 27.16 [27.12, 27.30] | 100.9 (1 kept) |
| 2 layers, heads of 256, 1024 tokens | 38.08 [38.05, 38.14] | 38.47 [38.39, 38.57] | not in 150 s (1 run) | does not end, section 6 | |
| gpt, 6 layers (first36.py) | 59.60 [59.53, 59.73] | 60.56 [60.37, 61.05] | not in 150 s (1 run) | 60.54 [60.36, 60.62] | 174.5 (1 kept) |
| encoder, forward only (first36.py) | 3.812 [3.810, 3.814] | 4.476 [4.446, 4.498] | 467.3 [466.1, 468.3] | 4.469 [4.417, 4.474] | 4.444 [4.417, 4.460] |

* A/A: gpt as a T4 20.31 [20.28, 20.51], as an H100 20.40 [20.36, 20.45]. `VGPU_HOST_GPU_DEFAULTS=0` ended in none of the runs (T4 1, H100 5, own profile 7).
* The first step costs more than natively: 2.0 s against 1.7 s from the program's start, and up to 6.5 s in some kept runs.
* Programs with no such kernel, or as the card itself, do not move: gpt as an A10G 20.32 and 20.31 off; cnn, mlp, items, hello equal within their spread; gpt as an A100, RTX 4090 and RTX PRO 6000
  equal on and off (1 kept run each).
* `tiny` as an H100 has two modes, 3.7 s and 3.9 s of wall time, by what the router recorded in its folder. "On" sat in the slower one in both series, but the same setting in a second folder sat in
  the faster (3.945 and 3.673 s, 12 kept runs each), and "off" split the same way (3.664 and 3.886 s). No effect of the switch is shown either way.

## 5. Results against the card

`attn.py` on 265da4636: outputs and gradients of attention over types, head sizes, lengths, masks and dropout, and 23 elementwise operations over 8 types, against a native run
(`docs/pttrain-r38-data/bits.md`). All elementwise results have the native bits. Attention differs from the native run by at most 5.6e-7 (float32) and 6.9e-4 (float16) relative where the card ran the sibling
throughout, about what two native runs differ by (4.4e-7 and 6.9e-4). Where part of the work was simulated (heads of 65 to 128 as a T4, small launches) it is at most 3.0e-6 and 7.7e-4. The gradients of q and k with one query and one key
are zero but for rounding and are counted apart. The gpt's loss after 351 steps is the native one to 8 digits as a T4, and to 7 or 8 as an H100.

## 6. What is left

* **An H100 with heads over 64 on an A10G**: PyTorch then picks 128-row blocks that need more shared memory a block than an A10G has, so these launches are simulated; "heads of 256" did not end in
  200 s (1 run, an earlier build of this patch). The 64-row kernels take another workspace, so a change of name does not do it.
* **A T4 with heads of 65 to 128**: `32x128_rf` (forward) and, in float16, `128x64_k128` (backward) have no `_sm80` form with the same block. Simulated.
* Heads whose size is no multiple of 8 (`notaligned`) have no `_sm80` form either.
* A newer simulated card on an older one (an A100 on a T4) needs the pairing the other way round. Not written: there was no card to try it on.
* The table is of PyTorch 2.14.1. Only an sm_86 card was measured; the rule also covers sm_80 to sm_121.

## 7. Proofs, on 265da4636, built from empty

219 of 219 unit tests; 30 of 30 stand-in suites; 140 files of base against 265da4636 with the switches unset and with `VGPU_HOST_GPU_DEFAULTS=0`: 0 different in both. Commits after it hold documents, data and
scripts only. Nothing of this part is off by default.
