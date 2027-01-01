# Ollama's prefill: printing kernels waited for, and the front end's first use of a kernel (round 36 part K5)

Two switches, both off unless set to `1`, read through `r28_env`:

- **`VGPU_HOST_GPU_PRINTQ`**: a launch or a card graph whose kernel can print is queued on the card, not waited for. Overlay files only
  (`host_gpu_r29_thin_members.inc`, `host_gpu_r36_prefill.hpp`).
- **`VGPU_HOST_GPU_FRONT`** (patch 0175): the first use of a kernel costs less in the PTX parser and the register estimate; the results are the same.

Everything was measured on one A10G (g5.2xlarge, 8 vCPUs, driver 620.70.10), Release without LTO, Ollama 0.40.21 (llama3.1:8b, qwen3.5:4b) and 0.21
(granite3.1-moe:1b), `ROUTE_DIR=off`, `VGPU_MEMO=0`. Data: `docs/prefill-r36-data/`. Scripts: `scripts/r36-w5-prefill/`.

## 1. What part P's "49%" is

Its prefill row is 10 prompts of 195 tokens after a load and three warm-up requests: all tokens over all prefill time. llama3.1:8b, ms per request:

| | 1st | 2nd | 3rd | 4th to 10th |
|---|---:|---:|---:|---:|
| native | 57 | 51 | 51 | 49 |
| defaults | 437 | 97 | 110 | 54 |

So the row is mostly its first request; a prompt shape met three times is at 90%. Prompts of changing length stay on the slow side.

## 2. Where the time goes (step 2)

Counts by bpftrace on the driver's entry points (`calls-*.md`; the probes slow the runs, so only the counts are used), times by perf (`phases-*.md`).

llama3.1:8b, second prompt at a length:

| | 183 tokens, native | 183, defaults | 1767 tokens, defaults |
|---|---:|---:|---:|
| cuLaunchKernel | 835 | 835 | 3,179 |
| waits (stream / context synchronize) | 8 | 607 | 2,291 |
| copies from the card | 1, 0.5 MiB | 1,217, 47 MiB | 4,591, 178 MiB |
| cuMemsetD8 | 0 | 607 | 2,288 |
| prefill ms, no probes | 51 | 95 | 624 (native 435) |

- **Cost 1, every request that is not a graph replay: each launch of a kernel that can print is waited for, and its write map copied back, scanned and
  cleared.** ggml's kernels reach `vprintf` on a path for GPUs they were not built for, and `queue_launch` queued no kernel that can print. That is 607
  of 835 launches a batch in llama3.1:8b, 1,130 in qwen3.5:4b (458 once its graphs replay), 387 to 403 in granite.
- **Cost 2, the first request at a new length: the simulator's front end on kernels not met before.** 183 tokens, llama3.1:8b: 389 ms the first time, 95 ms the second. Of
  406 ms with perf attached, 219 were in this part (`module`). For one kernel of a big module the parser reads all the module's declarations again,
  and those are mostly the bytes of printf strings.

Checked and not a cost: the prompt's upload (0.2 to 1.1 MiB in a few calls at 66 to 195 tokens); logits or KV cache pulled back during llama's prefill (the
47 MiB are write maps); launches in the simulator (21 of 70,145 in a llama run); the router's trials (policy `default`, 0 units explored); a residency walk
(not visible in the profile). A prefill batch is launched kernel by kernel on both sides the first two times. A third request of the same shape was
one graph replay when each request asked for one new token (part P's prefills, the perf runs: 54 ms), and still 835 launches' time when 8 tokens were decoded between prompts (section 4's
series: 95 ms); there the default configuration pays cost 1 on every prompt. qwen3.5:4b copies about 50 MiB of model state each way per prompt, natively too.

Found and left alone: before a 1767-token prompt llama-server saves the previous prompt's state, which took 658 ms and 167 ms (native 140 and 140) and is outside
Ollama's prefill time; 444 of the 658 ms were the kernel compacting memory for huge pages (one perf run). granite's first request also pushes 1.36 GiB of weights.

## 3. The change

**PRINTQ.** The driver prints a kernel's lines at the next synchronisation; the launch no longer adds one of its own, and the write map is read once
there for all launches queued before it. `VGPU_HOST_GPU_THIN=1` (round 29) already did this together with its copies on the card; PRINTQ is that half alone.
A verify run still waits.

**FRONT.** (a) A kernel's parse gets the module's declarations without their lists of plain numbers (the module's own load has parsed them; a list that names a symbol
stays). (b) Registers are looked up by hash and a bank goes into the function's ordered tables side by side. (c) The register estimate solves its
liveness equations over basic blocks. On 2,595 kernels of `libggml-cuda.so` (`frontbench.cpp`): parse 8.3 -> 3.3 ms a kernel, estimate 0.86 -> 0.16 ms, and the digests of what
was parsed (tables, instruction kinds and registers, resources) are the same for every kernel.

## 4. Results

2 rounds not kept, 5 kept, medians [min, max]; `on` = both switches, `off2`/`on2` the A/A pairs, `pq` = PRINTQ alone, `thin` = the whole of THIN=1.

Part P's harness (`ab-warm.md`):

| model | | native | off | off2 | on | on2 | pq | thin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| llama3.1:8b | prefill tok/s | 3890 | 1903 (49%) | 1907 | **2511 (65%)** | 2507 | 2209 | 2208 |
| | first of the 10, ms | 57 | 435 | 439 | 282 | 283 | 389 | 394 |
| | decode tok/s | 92.4 | 84.2 (91%) | 84.1 | 86.2 (93%) | 86.1 | 86.6 | 86.8 |
| qwen3.5:4b | prefill tok/s | 2468 | 1720 (70%) | 1721 | **1937 (78%)** | 1938 | 1957 | 1951 |
| | decode tok/s | 98.1 | 85.5 (87%) | 85.5 | 89.8 (92%) | 89.8 | 90.1 | 90.2 |
| granite3.1-moe:1b | prefill tok/s | 14500 | 4614 (32%) | 4544 | **7390 (51%)** | 7511 | 6132 | 6421 |
| | decode tok/s | 414.8 | 342.4 (83%) | 344.0 | 344.7 (83%) | 344.8 | 344.2 | 345.8 |

Texts equal native's in every run of this table. granite is 4614 here and 7137 in turbo/docs/table-r36.md because that table ran it with a route directory; the next table is that row's own harness.

granite as turbo/docs/table-r36.md runs it (`scripts/r30-fold/ab.sh`, a route directory kept over the rounds; merged tree ac9df9891; `granite-routed-table.md`):

| | native | off | off2 | on |
|---|---:|---:|---:|---:|
| prefill tok/s | 14557 | 7225 (50%) | 7220 | **9856 (68%)** |
| decode tok/s | 414.6 | 348.4 | 348.3 | 349.7 |
| whole run s | 4.85 | 6.06 | 6.05 | 5.37 |

Texts equal native's, 5 of 5 each.

By prompt length, prefill ms (`ab-series.md` has every request, the ranges and qwen's and granite's A/A pairs):

| tokens | which | llama native / off / on | qwen native / off / on | granite native / off / on |
|---|---|---:|---:|---:|
| 63-82 | first after the load | 177 / 643 / 420 | 279 / 1040 / 810 | 15 / 1547 / 1432 |
| 63-71 | third | 24 / 64 / 27 | 63 / 197 / 133 | 12 / 36 / 18 |
| 183-207 | first at the length | 51 / 389 / 253 | 83 / 642 / 383 | 17 / 201 / 156 |
| | second | 51 / 95 / 56 | 81 / 218 / 148 | 17 / 43 / 25 |
| 459-524 | first | 121 / 547 / 369 | 124 / 597 / 376 | 57 / 246 / 143 |
| | third | 121 / 169 / 127 | 122 / 168 / 137 | 37 / 88 / 47 |
| 1767-2021 | first | 436 / 626 / 461 | 361 / 629 / 435 | 114 / 241 / 163 |
| | third | 435 / 625 / 461 | 361 / 629 / 435 | 113 / 238 / 160 |
| all 12 | sum | 2045 / 4287 / 2957 | 2102 / 5305 / 3657 | 586 / 3333 / 2603 |

- Decode in this series (8 tokens a request): llama 12.86 -> 10.72 ms a token, qwen 13.42 -> 10.53, granite 3.98 -> 4.02 (A/A: 3.83 / 3.98, no change).
- FRONT takes nothing off a warm request. In part P's harness `on` is slightly under `pq` where nothing new is parsed: qwen prefill 1.0%, llama and qwen decode 0.3 to 0.5%,
  more than the A/A pairs differ; in the series qwen's decode goes the other way (10.53 against 10.76 ms). The cause was not looked for.
- Texts: llama and qwen equal native's, 60 of 60 in every variant. **granite's differ from native's in 4 of the 12 prompts in every simulated variant, the defaults
  included** (40 of 60 equal; the switches change no text). That was there before this branch: the same prompts with the unchanged tree, with FUSION=0,
  LIBS=0 or ALL=1 differ as well. The cause was not looked for.

No regression (`rows-table.md`): mini-B whole run 6.88 / 6.82 / 6.84 s (off / off2 / on), decode 15.8 / 15.9 / 15.7 tok/s, the same logits; resnet50 7.0 / 7.1 / 6.7 ms a call, the same output hash.

### PRINTQ or CARDSTAY for Ollama

An Ollama run is under the router's `default` policy with these settings (`host_gpu_route: policy=default ... card_units=0`), and part C4's CARDSTAY (patch 0166) acts only under the
card policy: it would not reach these runs. THIN whole gives no more than PRINTQ alone, within 1% on llama and qwen; granite 6132 against 6421 with overlapping ranges.

0166 and this branch both change `include/vgpu/host_gpu_r29_thin.hpp` (an include each) and `host_gpu_r29_thin_members.inc`: 0166 the members, `r29thin_init` and the end of
`r29thin_summary`; this branch `r29thin_print_queued` and the start of `r29thin_summary`, no line in common. This branch does not touch `host_gpu_r27_route_members.inc`.
0166 (after 0157) was applied on top of these files and applies; its order against 0175 does not matter (different files). The two were not built or run together.
With both on, whichever is on queues the launch and THIN's own summary line replaces `host_gpu_printq:`.

## 5. Proofs

On the rig, tree 4ef220cce (this branch with origin/r36-pr2 a76183185), `proofs.md`:

- unit tests: 177 of 177, with the switches unset and with both on (`test_turbo_prefill_r36` is new);
- stand-in suites: 18 of 18, unset and with both on;
- the 140-file proof against 367320517: 0 files differ with nothing set, with `VGPU_HOST_GPU_DEFAULTS=0` and with both switches on;
- `print_order.cu` (505 launches, all on the card, all queued with PRINTQ): the printed lines and their order are the card's own, with the switches off, on and with THIN=1;
- llama3.1:8b on that tree, 2 rounds kept: prefill 1918 -> 2492 tok/s (native 3892), decode 85.3 -> 86.9, texts equal native's.

Section 4's tables are from the tree before two merges of origin/r36-pr2 (80aabbb51), granite's routed row from ac9df9891. Later merges of origin/r36-pr2 were checked by
apply.sh, check.sh and turbo-lint only, not built.

## 6. What is left

- The first request at a new length: 253 ms against 51 native (llama, 183 tokens). In the perf run with both switches (`phases-llama3.1-8b-on.md`) 194 of its 294 ms were
  still first uses: the instruction parse, the register tables and the driver's own module loads. Parsing kernels before they are asked for was tried in round 33 and did not pay.
- qwen3.5:4b launches its graphs' nodes one by one where native launches 4 graphs (3,353 launches against 2,177 at 183 tokens, second prompt).
- granite's texts in section 4: 4 of 12 prompts differ from native's in every simulated run, before and after this change.
