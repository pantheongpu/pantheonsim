# Round 26 part F: models larger than one card (turbo 0063)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Patch `turbo/patches/0063-card-big.patch`. Code is in its own files:

- `turbo/files/include/vgpu/host_gpu_r26_big.hpp` holds the pure logic (placement map, LRU victims, moves, verify helpers).
- `turbo/files/src/runtime/host_gpu_r26_big_members.inc` holds the Impl members.
- `turbo/files/nvidia/src/cublas_card_verify.inc` holds the verify switch.
- The unit test is `turbo/files/tests/unit/test_turbo_card_spread.cpp`, 8 tests, wired into `.github/workflows/turbo.yml`.

Rig: g5.12xlarge, 4 x A10G 24 GB, 48 vCPU, us-east-1. Every run used `VGPU_THREADS=16`, pinned to vCPUs 0-15. Builds:

- `base` is cb96636c, the r25 fold.
- `big2` is 9ba668d4, with 0063 applied.

## Design

Before 0063, `card_gemm` refused every product with "the live memory does not fit the card" as soon as the simulated device window was larger than the card. 0063 keeps the single simulated device but backs it with several cards. It is used only for the cuBLAS shim's 16-bit products.

- **Placement.** Every allocation that holds a product's matrix (operand A) is backed whole on one card. The own card is filled first, then the others in order. The same virtual addresses are mapped on each card through VMM.
- **Staging.** B, and C when beta != 0, are staged through that card's scratch buffer, keeping the address offset mod 256. C is read back from scratch. No peer access is used.
- **Eviction.** When every card is full, the least recently used mappings are given back (`cuMemUnmap` and `cuMemRelease`) and their chunks lapse. The next use pushes them again. On one card this works as an LRU weight cache over host memory.
- **Moves.** An allocation can be pushed onto a full card by a shared 2 MiB granule, or can lie on two cards. Either way, it moves whole to a card that has room.
- **Card switching.** `select_card()` swaps each card's context, module, pipe and scratch into Impl. Card 0 is always restored afterwards.
- **What is refused.** While the window is spread, launches and the 0034 card ops (sdpa, fp4, sums) are refused, so they run in the simulator as before.

Switches:

- `VGPU_HOST_GPU_SPREAD` (0 = off) turns the spread on or off.
- `VGPU_HOST_GPU_SPREAD_ALWAYS=1` spreads even when the window fits.
- `VGPU_HOST_GPU_SPREAD_CARDS=0,1,...` chooses the cards.
- `VGPU_HOST_GPU_SPREAD_MIB` sets a budget per card, for tests.

The spread is off when more than one runtime exists, or when `VGPU_HOST_GPU_DEVICES` is set.

**Verify switch.** With `VGPU_HOST_GPU_GEMM_VERIFY=1`, the host path runs again after each card product and the two results are compared. The host's result stays in C. At exit it prints `host_gpu_gemm_verify: checked= different= nonfinite= max_abs= worst_rel= rel_rms=`.

## Results (5 alternating rounds, medians with ranges)

Variants:

- `host`: card hidden.
- `host_again`: card hidden; this is the A/A control.
- `one_before`: base build, card visible.
- `one`: big2 with `SPREAD_CARDS=0`.
- `four`: big2 with all 4 cards.

The workload is the mini-Ergo MoE proxy on the nvidia/l40s profile, with prompt 32 and new 16. Raw rows are in `card-big-r26-data/mini/*.jsonl`.

### mini h8192 x 6 layers (30.4 GiB weights, 32.7 GiB live: larger than one card)

| variant | decode tok/s | prefill tok/s | card products | given back |
|---|---|---|---|---|
| host | 2.297 (2.275-2.353) | 6.79 (6.71-6.83) | - | - |
| host_again (A/A) | 2.352 (2.344-2.364) | 6.81 (6.73-6.83) | - | - |
| one_before (base) | 2.280 (2.278-2.288) | 6.71 (6.69-6.72) | 0 (3471 refused) | - |
| one (LRU on card 0) | **4.112** (4.057-4.138) | 5.25 (5.19-5.29) | 2794 | 288 (9.8 GiB) |
| four | **5.362** (5.354-5.409) | 5.21 (5.20-5.23) | 3327 (card0 2421, card1 906) | 76, moved 52 |

### mini h16384 (42 GiB pushed: larger than one card)

| variant | decode tok/s | prefill tok/s | card products | given back |
|---|---|---|---|---|
| host | 1.639 (1.586-1.648) | 5.76 (5.68-5.80) | - | - |
| host_again (A/A) | 1.641 (1.613-1.651) | 5.71 (5.67-5.78) | - | - |
| one_before (base) | 1.617 (1.606-1.621) | 5.70 (5.62-5.72) | 0 (1360 refused) | - |
| one | **2.348** (2.325-2.379) | 4.52 (4.47-4.61) | 1013 | 274 (20.2 GiB) |
| four | **4.796** (4.760-4.828) | 4.65 (4.63-4.72) | 1327 (card0 681, card1 646) | 17, moved 12 |

On the cards, decode is 1.4-1.8x faster than on the host with one card and 2.3-2.9x faster with four. Prefill is 17-22% slower, because the first forward pushes the whole model (31-42 GiB) over PCIe.

### mini h8192 (fits one card: no spread, control)

| variant | decode tok/s | prefill tok/s |
|---|---|---|
| host | 4.275 (4.171-4.292) | 11.72 |
| host_again (A/A) | 4.259 (4.241-4.294) | 11.77 |
| one_before (base) | 10.738 (10.640-10.812) | 10.58 |
| one | 10.761 (10.661-10.973) | 10.62 |
| four | 10.821 (10.752-10.961) | 10.63 |

The spread does not engage here. Base and big2 are the same, within the noise.

### Real Ergo layers (ergo_real, 4 layers, decode per token, shards 6-9)

Group time per token in ms, median (range):

| variant | ctx 512 | ctx 32768 |
|---|---|---|
| host | 84.1 (81.6-90.5) | 90.2 (89.7-90.4) |
| host_again | 82.1 (81.5-83.0) | 90.0 (89.1-90.4) |
| one_before | 92.4 (82.7-97.8) | 90.7 (90.4-99.6) |
| one | 82.9 (82.9-88.3) | 90.5 (90.2-92.4) |
| four | 83.0 (81.9-84.4) | 90.6 (89.7-93.7) |

`out_hash` is the same in every run: da7791d4f1550c08 at ctx 512 and 61d6f56ff87579e5 at ctx 32768. No change is expected or seen. The 4-layer window fits one card. The cost rule sends all 64 bf16 products to the host (`host_gpu_gemm: card=0 cost=64`) because a decode product is a GEMV. The time is in sdpa and fp4 experts, which run through the 0034 ops path.

### Qwen4-35B-A3B-FP8 (56 GiB)

This model was not measured. Every variant, including host-only, fails before the first token: `cuModuleLoadData: Unsupported .version 9.5; current version is '9.3'`. The Triton on the rig emits PTX 9.5, which the simulator's PTX parser does not accept yet. This is not caused by 0063; host-only fails the same way. See `card-big-r26-data/qwen/gen.jsonl`.

## Measured error against the simulator

Two checks were run on the same mini h8192 x 6 prompt:

- The token ids and the logits (`--dump`) of each card variant were compared with the host run.
- The verify switch was turned on.

Source files: `card-big-r26-data/err1`, `err16`.

| run | ids same | logits worst_rel | argmax same | products checked | elements different | max_abs | worst_rel | rel_rms | nonfinite |
|---|---|---|---|---|---|---|---|---|---|
| new 1, one | yes | 0 | yes | 1001 | 10400 / 21.7 M | 0.0625 | 0.0078 | 5.90e-5 | 0 |
| new 1, four | yes | 0 | yes | 1039 | 10499 / 21.8 M | 0.0625 | 0.0078 | 5.90e-5 | 0 |
| new 16, one | yes (16/16) | 0 | yes | 2791 | 13895 / 29.1 M | 0.0625 | 0.0078 | 5.79e-5 | 0 |
| new 16, four | yes (16/16) | 0 | yes | 3358 | 15158 / 31.7 M | 0.0625 | 0.0078 | 5.85e-5 | 0 |

In the verify runs the host's result stays in C, so the logits in these runs are the host's by construction. The products themselves differ by at most one bf16/fp16 ulp (worst_rel 2^-7). About 0.05% of the elements differ. There is no NaN or Inf, and no product failed.

The timing runs keep the card's result. Their token sha differs from the host's:

- h8192x6: host f254a353e46a83fc, one 46de72cca492a2b7, four 53b2ac0a88e946af or 60318fccea25009e.
- h16384: host 05ae44587e8cfa27, one 102b6886e9e10eb3, four 4c932a3302595028.

The cost rule makes some choices that depend on timing, so the set of products that run on the card can change from run to run. The four-card sha on h8192x6 changes for that reason. The h8192 control shows the same effect with base's own card path: `one` and `four` each produced the two shas a2bba74e9f3412f0 and 1de36fa99c864ba5. This is turbo's documented behaviour; it is not exact mode.

The `spread_check` run (`card-big-r26-data/spread-check.txt`) ran card_gemm_check under six settings:

- one card as before;
- spread on one card, roomy;
- spread on one card with a 40 MiB budget (with give-backs);
- spread on all cards with a 40 MiB budget (products on 2 cards);
- spread on all cards, roomy;
- spread off.

All six give `RESULT bad=0`. The verify line in each is checked=12, different=120 of 221560, max_abs=0.0039, worst_rel=0.0077, rel_rms=1.42e-5, nonfinite=0.

## Proof: simple mode and card-less turbo keep their bits

The proof ran 16 programs and 19 bench_turbo kernels, in simple mode and in turbo with no card. The device-to-host bytes, counters and stdout were hashed for `base` (cb96636c) and the 0063 build.

- `RESULT base against big2: files=140 different=0 rc_nonzero_big2=0` (`card-big-r26-data/prove2/result.txt`)
- The earlier wip build 17668755 also gave files=140, different=0 (`prove/`).

The spread only starts inside `card_gemm` once a card is open. Without a card, no 0063 code runs except the summary line, which prints only when the spread was used or `VGPU_HOST_GPU_SPREAD_ALWAYS` is set.

## Not done or not tested

- **Prefetch of the next layer's routed experts.** Not implemented. The LRU streams experts on demand when a product needs them.
- **Ops while spread.** sdpa, fp4 and sums (0034) and PTX launches are refused while the window is spread, and run in the simulator. For real Ergo, that means only its bf16 products could use the cards.
- **P2P.** Not used. B and C are staged through host memory.
- **Qwen4-35B-A3B-FP8.** Blocked by PTX .version 9.5 (see above).
- **Large real-Ergo windows.** Real Ergo was measured with 4 layers only, which fits one card. A window larger than a card was not built for it.
- **Single-card LRU.** Tested only through `SPREAD_CARDS=0` and `SPREAD_MIB`. On a rig with one card, it engages on its own when the window is larger than the card.
- **End-to-end stub test.** The CI stub driver cannot compute products, so CI covers the pure logic only (`test_turbo_card_spread`). The card paths are covered by `scripts/r26/spread_check.sh` on a rig.
- **Run-to-run sha.** Not stable with cards (see above); this is the same as base's turbo card path.

## Scripts

`scripts/r26/` holds the following scripts. `queue.sh` runs all of them in order.

- `spread_check.sh`
- `mini_big.sh`
- `mini_err.sh`
- `ergo_big.sh`
- `qwen_big.sh`
- `prove63.sh`
