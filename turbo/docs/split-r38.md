# A model larger than the card: `VGPU_HOST_GPU_SPLIT`

Round 38 part B, patch 0218. **Off by default.** Measured on a Tesla T4 (16 GB, driver 620.70.10, PCIe 3 x8), 62 GiB of host memory, 16 vCPUs. Simulated profile `nvidia/t4` with
`VGPU_VRAM_MB=98304` where nothing else is said; every row names its profile.

With the switch on, qwen3.5:35b-a3b (23 GB) makes 19 to 20 tokens a second on the 16 GB T4: about 150 times today's 0.12 to 0.16, and a little under half of what Ollama makes there natively. For the dense PyTorch
model h8192x6 it is not the best choice for decode (section 3).

## 1. What happened before

Turbo gives the card physical memory at the simulator's own addresses. When the live memory did not fit, the window could not be backed, and every launch stayed in the simulator
for the rest of the process: qwen3.5:35b-a3b (23 GB) made about 0.12 tokens a second on a machine where Ollama itself makes about 44 on the same T4. Ollama puts some layers on the card and computes the others on the CPU.

## 2. The design

Turbo cannot copy Ollama's way: it sees kernel launches, not layers, and a layer computed in the simulator costs a hundred times one computed by CPU code. So the split is one of **memory**, not of work.

- **What does not fit is host memory at the same address.** `cuMemCreate` with `CU_MEM_LOCATION_TYPE_HOST` gives pinned host memory that `cuMemMap` puts at any reserved address, next to card memory. The card
  reads it over PCIe. No kernel, argument, address or image changes, nothing is evicted, there are no page faults, and a launch moves only the bytes it touches. All launches and all card library calls stay on the card.
- **The existing rules need no change.** The card's memory limit grows by the host's part, so each "does it fit" question is answered with yes. `overflow_host_backed()` in `vgpu/host_gpu_r38_split.hpp` says whether this is so (for patch 0217).
- **Where a piece lies.** A program that leaves the card half free is backed exactly as without the switch. Otherwise big allocations (256 MiB and more) are cut into 8 MiB units; they stop 1.5 GiB before the card's end, so that the
  buffers allocated later (a KV cache, scratch) find room. The rest is host memory, up to half of the machine's, never the last 4 GiB available.
- **What the launches use moves in.** Each pointer argument into the window counts for the bytes from there to the next known address, 16 bytes for each thread of the launch and at most all of them; a cuBLAS operand counts whole; launches repeated by a card graph count as more of
  the ones seen. After 4,096 launches, and each time the count has grown by half, units change places if the PCIe bytes saved since the last looks are more than the bytes the exchange sends. A move keeps the address.

- **The router steps aside.** The router tries policies over a program's runs and keeps a record. Its CPU policy is a run several times slower for such a program: on an A10G the mini model h8192x6 with the record kept went from 5.26 tokens a second to a run with
  no launch on the card, then to 2.11. From the first launch that finds the program larger than what the card can hold, or host memory in use, the program runs under the card policy whatever its record says, and the run is not recorded. The router is back when the split gives
  up. It keeps deciding for programs that fit, and a policy the user fixed (`VGPU_HOST_GPU_ROUTE`) stays.
- **A program that fits must not notice the switch.** The first form of the rule above started the card's driver for any program over 256 MiB to learn the card's size. In a run the router had planned without the card that wait counted as a one-time cost of its CPU trial,
  which then looked faster than it was: h8192 on an A10G fell from 39 to 4 tokens a second and stayed there. Now every run with the switch on that starts
  the driver writes the size beside the router's record, and the driver is started early only for a program that does not fit it. While no run has written it, a program of 4 GiB or more starts the driver once. (Asking NVML in the process made it call the simulated libcuda.)
- **The launch lane stays shut** while host memory is in use (`VGPU_HOST_GPU_LAUNCHLANE`, patch 0204): its launches hold no lock, and the split counts and moves under one. For a program that fits the lane is open as without the switch.
- **The user is told**, once a run, how much lies on the card and how much in host memory (patch 0227's notice; quiet with `VGPU_QUIET`): when the amount has stopped growing, or at the exit.

What was tried and dropped:

| idea | result |
|---|---|
| pageable or managed host memory (HMM, `cuMemAllocManaged`) instead of pinned | replay of 80 real launches: pinned 60.5 ms, pageable 61 to 64, managed read-mostly 39 with 7 GB of card memory for its pages: not worth other addresses and page faults |
| ranking by launches, not by bytes read | the 417 MB output matrix stayed in host memory: 8.3 tokens a second against 20 |
| moving whenever a unit is 1.25 times as hot | 3 to 5 GB changed places at each look, mostly experts that had just been used: the mini model 1.36 against 1.39 without moves |
| moving only when twice the bytes are saved | the 35b model's first answer 11.9 tokens a second against 18.7 |

A probe of one bf16 product (`scripts/r38-split/gemmhost.cpp`; median of 5) says what is left there: with more than one column cuBLAS reads a hosted matrix about 1.4 times.
Copying the matrix to the card first would make those products up to 1.45 times as fast, single vectors 1.0 to 1.3 times. Not built.

| matrix | columns | on the card | host, read in place | host, copied first |
|---|---|---|---|---|
| 8192 x 2048 | 1 | 0.13 ms | 5.60 | 5.50 |
| 8192 x 2048 | 32 | 0.85 | 8.61 | 6.19 |
| 2048 x 8192 | 1 | 0.14 | 7.22 | 5.50 |
| 8192 x 8192 | 1 | 0.52 | 22.4 | 21.9 |
| 8192 x 8192 | 32 | 2.69 | 34.4 | 23.7 |

- **When it cannot.** The live memory is larger than the card and the host's part together, or a piece finds no room: the split is given up for the rest of the process. `overflow_host_backed()` turns false, what only the card holds comes back to the
  simulator, the host memory is given back, and the program runs as it does without the switch (or by the rule of patch 0217).

## 3. Speed

Seven rounds, the order turned by one each round, the first two not counted: medians of 5 runs [min, max], tokens a second. Whole tables: `docs/split-r38-data/`; scripts: `scripts/r38-split/`.
`split` and `split again` are the same settings (the A/A control). Build 75320a235 for the rows with the switch and native, with the router's record kept over all seven rounds; e65a8b39b for the others.

**qwen3.5:35b-a3b (23 GB), Ollama 0.40.21, 100 new tokens a request**, profile `nvidia/t4`, 98,304 MiB:

| row | decode, 66-token prompt a | prompt b | 512-token prompt | prefill, a | b | 512 |
|---|---|---|---|---|---|---|
| native (Ollama's own split) | 40.9 [39.1, 42.7] | 44.6 [41.5, 46.2] | 43.5 [41.5, 45.4] | 59 | 83 | 368 |
| **split** | 18.8 [18.8, 18.8] | 19.9 [19.8, 19.9] | 19.8 [19.6, 19.8] | 43 | 75 | 204 |
| split again | 18.8 [18.7, 18.8] | 19.9 [19.9, 19.9] | 19.8 [19.7, 19.8] | 43 | 75 | 203 |
| split, `VGPU_HOST_GPU_SPLIT_MOVE=0` | 9.4 [9.3, 9.4] | 9.6 [9.6, 9.6] | 9.6 [9.6, 9.6] | 41 | 64 | 175 |
| switch unset | 0.16 [0.16, 0.16] | | | 0.60 | | |
| `VGPU_HOST_GPU_DEFAULTS=0` | 0.16 [0.16, 0.16] | | | 0.60 | | |
| no card | 0.16 [0.16, 0.16] | | | 0.60 | | |

The last three rows made only 4 new tokens a run (a run takes 3 minutes), and Ollama's clock starts after the first of them, so 0.16 flatters them: one run of 16 new tokens gave 0.12 and 0.13. **The split is about 150 times as fast as today,
and a little under half of native.** The card uses 14.4 GiB, host memory holds 7.1 GiB. PCIe is the limit (6.2 GB/s read, all the time): native computes the hosted layers on the CPU instead of sending them.

**h8192x6 (a dense PyTorch model that does not fit the T4), 32 tokens in, 32 out**, 98,304 MiB, build 75320a235. This series was stopped after four rounds, so it is shorter than the rule asks: medians of rounds 1 to 3 (3 runs, 1 warm).
There is no native row: the model does not fit the card.

| row | profile | decode | prefill |
|---|---|---|---|
| split | `nvidia/t4` | 1.75 [1.74, 1.75] | 8.2 [7.9, 8.2] |
| split again | `nvidia/t4` | 1.75 [1.74, 1.75] | 8.2 [8.2, 8.2] |
| split, no moves (rounds 1 and 2) | `nvidia/t4` | 1.53, 1.53 | 8.3, 8.3 |
| no card | `nvidia/rtx-pro-6000-server` | 1.23 [1.23, 1.24] | 6.2 [6.1, 6.3] |
| switch unset | `nvidia/rtx-pro-6000-server` | round by round 2.24, 2.34, 1.49, 1.50 | 4.4, 5.2, 6.8, 6.9 |

The rows with the switch unset are not steady because the router was still trying policies: about 3,000 products on the card in rounds 0 and 1, none in 2 and 3. Part W measured nine runs on the T4's own profile: patch 0217 alone 2.39 decode and 5.78 prefill, the switch 1.56 and 8.21.
So **for this model the switch gives the faster prefill and the slower decode**. The two comparisons use different profiles and builds, and should not be mixed.

**Kernel history.** All tables of this section except the h8192 trials below were measured with one `VGPU_HOST_GPU_HISTORY` folder shared by the rows, against the later rule of one folder a variant. The rows with the switch ran every launch on the card, where the history decides nothing;
the rows with the switch unset may have been helped or hurt by it.

One run each, qwen3.5 on the T4, profile `nvidia/t4` (`questions.tsv`):

| question | decode, tokens a second (three requests) |
|---|---|
| 35b, split, ggml's kernels record their stores (as today) | 19.0, 19.8, 19.8 |
| 35b, split, `VGPU_HOST_GPU_PTX_RECORD=0` (what part S found) | 15.9, 20.2, 20.1: under 2% once warm, because PCIe is the limit |
| 35b, split, another process holds 8 GB of the card | 7.9, 10.0, 9.9 |
| 4b (fits), split, another process holds 13 GB | 2.6, 3.0, 3.0 |
| 4b, switch unset, another process holds 13 GB | did not finish in 900 s |
| 4b with the card free: switch unset / split | 50.5, 54.0, 52.1 / 51.4, 54.7, 53.1 |

A program that fits is backed with the same mappings with and without the switch (the stand-in suite compares the driver's calls).
It is routed the same too. h8192 (fits the T4), the router's CPU trial, each time from the same saved record and with its own history folder, build 87041cd05 (`trial.sh`, `fits.tsv`): **the trial ended at launch 2,896 in all seven runs**, three without the switch and four with it;
decode in those runs 6.58 to 6.63 and 6.22 to 6.59 tokens a second. On build 75320a235 one trial had ended at 4,096 without the switch and 35,833 with it. The launch at which a trial ends changes between sets (57 to 4,096 without the switch), so only runs of one set are compared.

On the T4 the router kept the card even before the fix. The lasting loss was seen on an A10G, where part A measured the fix (remade on its paired branch, profile `nvidia/a10g`, record kept, medians of 5): base 39.0 tokens a second, switch unset 38.6, switch on 38.8, against 4.1 before the fix.

## 4. Are the results right?

`scripts/r38-split/repeat.sh`, build e65a8b39b: the mini model h8192 (4 layers, bf16, fits the T4), 32 greedy steps, the top three logits of each step. Three runs each of native, whole on the card, split by force (a card said to have 6 GiB, 5.2 GiB hosted), and
the same without moves, all with `VGPU_HOST_GPU_ROUTE=card`: **the twelve runs print the same values at all 32 steps**, 0 units in the last place from the real card.

With the router free the same model came out up to 5 units off native, whole or split, and one whole run chose another token at step 24, where native's two best are one unit apart. In that run the router was trying the CPU: 16,383 of 38,261 launches
ran in the simulator. The tie-aware check (`scripts/r34-keepfix/tieverify.py`: 8 units, ties up to 4) passes all of these.

**h8192x6 (does not fit; no native reference exists on a T4).** Does it matter where a piece lies? `scripts/r38-split/place.sh`, `place2.sh`, `place3.sh`, `VGPU_HOST_GPU_ROUTE=card`, 32 steps, one run each, build 87041cd05 (the last three with patch 0227's header added). Every launch ran on the card in all five.

| run | in host memory | moved each way | products computed on the host | the 32 steps |
|---|---|---|---|---|
| the card's own size | 18,976 MiB | 6,236 MiB | 0 | A |
| the same, no moves | 18,976 | 0 | 0 | A |
| the card's own size, with the log on | 18,976 | 6,938 | 124 | B |
| a card said to have 13 GiB | 20,418 | 7,662 | 124 | B |
| the same, with the log on | 20,418 | 7,660 | 123 | B |

A and B are two sets of values, each the same to the last bit in its runs: up to 10 units apart, with another token at step 13, where the best two are one unit apart. **Neither the place of a piece nor its moves changed a value; the runs differ by the 123 or 124 of 6,681 cuBLAS products that the host computed.**
The host computes a few products while the card's library is prepared, as it does without the switch; why some runs had none was not looked into. A card said to have 9 GiB is no test: the program then needs more than the card and the host's part together, the split was given up, and the run was stopped at its time limit.

Against patch 0217 alone part W found the split up to 12 units away before the tokens part at step 13 (earlier form of the patch, one run each). In our runs every launch of the split ran on the card, while with the switch unset the kernels ran in the simulator, so different values are expected;
which is nearer to a real card is not known for this model. The products the host computes can add as much again (table above). On e65a8b39b, with the router still free, two split runs also differed by up to 10 units from step 13.

qwen3.5:35b-a3b: in each round `split`, `split again` and the row without moves gave the same three texts. Round 0, the first run of the program, gave other texts than rounds 1 to 6, in all three rows alike: a first run lets the simulator compute a few of the
cuBLAS products (3 of 117) while the card's are prepared, as it does without the switch. Of the three texts one equals native's; native computes the hosted layers on the CPU, so equal texts are not expected.

qwen3.5:4b, whole and split by force (2.5 GB card, with and without moves): the same texts in 5 of 5 runs.

## 5. Proofs

All on commit 87041cd05 against base 53f9e0177, in one run with nothing beside it on the rig; later commits change only this document, its data and `scripts/r38-split/`.

| proof | result |
|---|---|
| unit tests | 219 of 219 (`test_turbo_split_r38`: 13 cases) |
| stand-in suites, nothing set | 30 ok, 0 failed |
| stand-in suites, `VGPU_HOST_GPU_SPLIT=1` | 30 ok, 0 failed |
| 140 files, exact mode, no card: nothing set / `VGPU_HOST_GPU_DEFAULTS=0` / `VGPU_HOST_GPU_SPLIT=1` | 0 / 0 / 0 different |

The suite `run_host_gpu_r38_split_stub.sh` also runs with the launch lane and the driver's launch path on (step 9): 2,995 launches, 2,415 by the lane with and without the switch when the program fits, none by the lane while host memory is in use, and all 2,995 pass the split's count.
The notice: the suite checked it on 6dcfa81c with patch 0227's header copied in. On the final build with that header and `VGPU_HOST_GPU_NOTICE=1` (0227's default) qwen3.5:35b-a3b in Ollama printed it once on the T4 (`note.sh`):
"this program's GPU memory does not fit the host GPU (14.6 GiB): 13.9 GiB of it is on the card and 6.9 GiB in host memory, which the card reads over PCIe, ...". Without 0227 in the tree nothing is printed.

Not proven: the 35b and h8192x6 speed rows were not measured again as series on the final build; several threads launching with the switch on and the lane open; any card but the T4 (part A's and part W's rows are theirs).

## 6. Why it is off, and what is left

- **First known limit: a simulated card newer than the host's.** Measured only for a simulated card whose code the host card can run; with a newer simulated generation it can collapse to 0.035 tokens a second. Part A, one run on an A10G (sm_86) with the earlier form of this patch (paired branch 805fc0337),
  h8192x6 as `nvidia/rtx-pro-6000-server` (sm_120): 1,129 s, prefill 0.76, decode 0.035, against 4.70 with patch 0217 alone. PyTorch runs its sm_120 code there and the host card cannot take two of its kernels (a reduce and a select): 21,120 launches, and 243 more refused for safety, went to the simulator while
  the switch held all others on the card, so memory changed sides 21,363 times. The final build has the same rule, so the same is expected of it. Do not set the switch for such a pair.
  - *Why the split did not give up:* it gives up for two reasons only, both about room: the live memory exceeds the card and the host's part together, or a piece finds no place. It never looks at launches the card refuses. The router, which would have seen the cost, is set aside while the split is in use.
  - **First task of the next round.** Count the launches refused for good (code the card cannot run, or a safety rule) that made memory change sides, and the time those changes took; give up when the time passes a share of the run, after a floor of some launches. A bare count of side changes is not enough: a
    first run has some while kernels are prepared, and a rare refusal costs little. The time is what hurts. The give-up in mid-run exists. It must also be written beside the router's record, because a run in which the router was set aside records nothing: without a mark every later run would start by losing the same time.
    Tests: a stand-in program with one kernel refused in a loop, and part A's row.
- Its speed was measured here on one card, one driver, PCIe 3 x8. 
- **It needs host memory**, and pinned memory cannot be swapped out. With h8192x6 the split pinned 18.5 GiB and the rig's use peaked at about 55 of 62 GiB (part W: 36 with patch 0217 alone). The rule takes up to half of the machine's memory and never the last 4 GiB available. A machine with less would be pushed into swap by a default.
- **The gain depends on the program and the card.** Large for ggml, whose CPU path in the simulator is slow. For the dense h8192x6, decode with the switch against patch 0217 alone, as measured by others: 1.56 against 2.39 on the T4 (part W; prefill 8.21 against 5.78), but 11.7 against 4.8 on an RTX PRO 6000 with most of its memory held
  (the integrator's first run, one run).
- Next: copy a hosted matrix to the card before a product with several columns (section 2). Computing hosted layers on the CPU, as Ollama does, would need the launches of a layer replaced by CPU code; it is what separates 20 from 45 tokens a second.

