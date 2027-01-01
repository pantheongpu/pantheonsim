# Round 32 part D: Ollama prefill, the write map (patch 0120, VGPU_HOST_GPU_WMAPSCAN)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r32-prefill2`, off origin/main 181180b5. This is item (1) of turbo/docs/prefill-r31.md's fix list: `Runtime::Impl::read_wmap` per launch. Item (2), the
parse-ahead on the LOADALL workers, was not built (see "Not done"). Scripts: `scripts/r32-prefill2/` (`sync.sh`, `step0.sh`, `ab.sh`, `table.py`,
`post.sh`). Data: `docs/prefill2-r32-data/`.

Rig: g7e.4xlarge eu-central-1 (i-0xxxxxxxxxxxxxxxx). RTX PRO 6000 Blackwell Server (sm_120), 16 vCPU, 124 GiB, driver 620.70.10, CUDA 13.0.
Ollama 0.40.21 with `OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`, simulated `nvidia/rtx-pro-6000-server`. Builds: `base` = 181180b5, `fix` =
328cd897 (base + 0120), both from `scripts/r29-ergo2/build.sh`.

## What read_wmap cost and why

A recorded PTX module's kernels set one byte of the card's write map per 64 KiB they store to. After each launch that is not queued, and at each settle
for queued ones, `read_wmap` copies the map over every tracked allocation and marks the chunks it names as the card's. With an 8B model resident the
copy is about 80 KiB, and almost all of it covers the weights, which are never written. The old loop then called `wmap_written_chunks` for every
allocation of a span that had any set byte, so it visited every cell of every allocation (eight at a time) on every read. llama3.1:8b makes 3,870
reads in this run (3,614 launches plus 256 settles) and qwen3.5:4b makes 5,247. In turbo/docs/prefill-r31.md's profile this loop was 100 of the 277 ms
of launch time in the 1767-token prefill.

## The change (off unless `VGPU_HOST_GPU_WMAPSCAN=1`, read through r28_env)

- `r32wm::marks_by_cell` (`files/include/vgpu/host_gpu_r32_wmapscan.hpp`) scans the copied bytes 32 at a time. For each set cell it finds the
  allocations that cover the cell by binary search in the sorted ranges that read_wmap already builds. The result is sorted and duplicates are removed,
  so the marks are the chunks that `wmap_written_chunks` gives over every range, in the same order (allocation by allocation, ascending), each counted
  once. The `written_bytes`, `written_chunks` and history counts are therefore unchanged.
- The map comes back into pinned memory (`cuMemHostAlloc` of kWmapCells bytes, made once). If that allocation fails, it uses `wmap_buf` as before.
- The rest is as before: a failed copy changes nothing, a chunk past the Residency's count ends that allocation's marks, and a span with a set
  byte is cleared on the card.
- `VGPU_HOST_GPU_WMAPSCAN_STATS=1` prints `host_gpu_wmapscan: on reads read_s set_spans marks` with the switch off too. It is how the read_wmap
  columns below were measured on both arms.
- Unit test `test_turbo_wmapscan_r32` (wired in turbo.yml) covers the switch and a hand-made layout: an unaligned range whose chunks straddle two
  cells, a range before the window, and set cells between ranges. It also checks 3,000 random layouts against `wmap_written_chunks`.

## A/B (scripts/r32-prefill2/ab.sh)

Each run starts a fresh server with `VGPU_HOST_GPU_ROUTE_DIR=off` (no LOAD record), loads the model, then sends requests 66a, 66b, 483a and 1899a
with 32 new tokens each, greedy. 7 alternating rounds were run (order rotated and reversed each round); rounds 0-1 are warm-up and the table keeps
5. Every row uses the `fix` build. `off` and `off2` are the 0090 defaults (the A/A pair). `on` adds `WMAPSCAN=1`. `d0` is
`VGPU_HOST_GPU_DEFAULTS=0`, the control. Prefill is in tok/s (Ollama's prompt_eval). Each cell is the median [min, max] of the 5 kept runs.

### llama3.1:8b

| variant | 66a (first request) | 66b | 483a | 1899a (1767 tok) | whole run s | read_wmap calls | read_wmap s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native | 489.6 [464.1, 520.3] | 5884 [5853, 5890] | 12657 [12620, 12715] | 14004 [13962, 14057] | 5.32 | - | - |
| off | 95.9 [94.7, 97.3] | 405.7 [401.4, 417.2] | 1426 [1386, 1476] | 5149 [5096, 5166] | 7.49 | 3870 | 0.297 [0.295, 0.305] |
| off2 (A/A) | 96.8 [95.7, 99.5] | 409.5 [404.8, 415.2] | 1408 [1342, 1433] | 5115 [5041, 5143] | 7.52 | 3870 | 0.302 [0.298, 0.307] |
| **on** | 100.7 [99.6, 101.0] | **490.6** [469.4, 497.3] | 1461 [1423, 1559] | **6650** [6628, 6666] | 7.36 | 3870 | **0.125** [0.125, 0.127] |
| d0 (control) | 43.3 [43.2, 43.4] | 410.0 [401.9, 416.1] | 1419 [1404, 1458] | 5109 [5070, 5146] | 9.36 | 4059 | 0.310 [0.309, 0.318] |

### qwen3.5:4b

| variant | 66a (first request) | 66b | 483a | 1899a | whole run s | read_wmap calls | read_wmap s |
|---|---:|---:|---:|---:|---:|---:|---:|
| native | 341.9 [341.3, 343.6] | 2110 [2104, 2124] | 9109 [9053, 9123] | 12983 [12973, 13011] | 5.75 | - | - |
| off | 63.6 [63.3, 66.9] | 435.6 [428.8, 442.2] | 983.6 [958.9, 1008.3] | 3878 [3806, 3916] | 7.74 | 5247 | 0.332 [0.329, 0.333] |
| off2 (A/A) | 65.7 [61.6, 66.3] | 427.6 [419.9, 432.7] | 995.1 [971.3, 999.3] | 3838 [3815, 3900] | 7.75 | 5247 | 0.342 [0.334, 0.344] |
| **on** | 64.7 [62.2, 68.6] | **530.8** [500.5, 534.8] | 1034 [1029, 1057] | **4647** [4564, 4663] | 7.73 | 5244 | **0.168** [0.167, 0.170] |
| d0 (control) | 26.3 [26.1, 28.0] | 401.8 [399.1, 424.1] | 961.2 [930.4, 977.3] | 3722 [3610, 3737] | 10.4 | 5262 | 0.339 [0.338, 0.346] |

Verify error: every row (native, off, off2, on, d0; both models; all 7 rounds) produced one text per request, and it is native's text on all four
requests. The A/A pair differs by at most 1.7% on any prefill median (qwen 66b, 435.6 against 427.6).

Reading the table:
- read_wmap's own time falls by 58% on llama (0.297 to 0.125 s over the run) and by 49% on qwen (0.332 to 0.168 s). That is about 32 µs a read
  instead of 77 µs.
- 1899a prefill is +29% on llama (5149 to 6650 tok/s) and +20% on qwen (3878 to 4647). 66b (63 tokens, warm) is +21% and +22%. 483a gains 2.5-5%.
  The first request (66a) moves within noise: its time is the simulator's front end (item 2), not the map.
- The gap to native at 1899a goes from 2.7x to 2.1x (llama) and from 3.3x to 2.8x (qwen).
- What is left in read_wmap (~32 µs a read) is mostly the copy of ~80 KiB, the clear, and the ~180 marks a read on average (689,624 marks over
  3,870 reads on llama). This was not split further: perf did not attach to the runner on this rig (no .perf file, the same symptom as
  turbo/docs/prefill-r31.md's qwen runs).

## Proofs

- Step 0 on base: unit lists 123/123 (turbo) and 11/11 (host_gpu); stand-in suites PASS (`CHECKS base: PASS`).
- fix with `VGPU_HOST_GPU_WMAPSCAN=1` exported (`proofs/checks_on.out`): host_gpu list 11/11, and all ten stand-in suites PASS (multi, stub, graph, alt,
  vmm, warm_exit, r28_libs2, r28_settle, r28_torchk, fusion). The turbo list was 123/124 on that run. The one failure was the new
  test_turbo_wmapscan_r32: its random layout generator could build a layout that lies wholly before the window, and the unsigned size of its map
  then wrapped round (bad_alloc). The test was fixed (97c0c6f3) and rebuilt on the rig, and it passes 3/3. The stand-in logs do not keep the summary
  lines, so how many of their launches went through read_wmap was not counted.
- 140-file proof (`scripts/r28-libs2/prove.sh`, base against fix, no card seen): switch unset gives files=140 different=0; `WMAPSCAN=1` gives files=140
  different=0; rc_nonzero=0 on both sides.
- `turbo/tools/check.sh`: the layer reproduces public (615 files). apply.sh gives the same tree as the hand-edited one.

## Recommendation

Make `VGPU_HOST_GPU_WMAPSCAN` a 0090 default. It changes no mark (unit-tested against the old function) and no text on either model, and no row
gets slower. Folding it in needs one line in 0090's list and a case in test_turbo_defaults_r28; that was not done here because new switches stay off
in this round.

## Not done

- Item (2), the parse-ahead or the skipped `analyze_registers` for card-run kernels (545 of 710 ms of the first request in turbo/docs/prefill-r31.md).
  It is the larger change: the parse would have to be made thread-safe, and kernels that are never used cost memory. Credits were short, so the
  round stopped after item (1).
- Warm-prefill rows (thin_oll), gemma4:e4b and gpt-oss:20b, the A10G, and a split of the remaining read_wmap time (perf did not attach).
- Runs with a route directory (LOAD's record present). Every row here is a first run with `ROUTE_DIR=off`.
