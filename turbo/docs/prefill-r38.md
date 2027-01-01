# Prefill under Ollama: graphs with library calls, and registered buffers (round 38 part C)

Patch 0219, two switches, **on** when not set (read through `r28_env`; `VGPU_HOST_GPU_DEFAULTS=0` or the switch set to `0` turns them off):

- **`VGPU_HOST_GPU_GRAPHSEG`**: a CUDA graph with nodes a card graph cannot hold (ggml's cuBLAS calls) is cut at those nodes, and each run of kernel and copy
  nodes between them is a card graph of its own.
- **`VGPU_HOST_GPU_HOSTREG`**: `cudaHostRegister` makes the buffer's pages, as pinning does on a card, and a copy from card memory into a registered buffer is
  the card's own.

Turbo with a host GPU and one simulated device only; exact mode and the CPU paths do not reach this code.

**Result, on one card (L40S), against the real card as it is** (medians of 5 kept runs, prompts of 195 tokens, nothing set):

| model | before | with 0219 |
|---|---:|---:|
| qwen3.5:35b-a3b | 1,125 tok/s, 48 % | **1,781 tok/s, 76 %** |
| qwen3.5:4b | 2,396 tok/s, 65 % | **3,256 tok/s, 88 %** |
| llama3.1:8b | 3,892 tok/s, 52 % | 3,860 tok/s, 51 % (no change) |
| granite3.1-moe:1b | 10,480 tok/s, 45 % | 10,570 tok/s, 45 % (no change) |

Read these with section 5: part of the gain is a cost the real card's run pays and ours now does not (the driver makes a registered buffer's pages one small page at
a time). Against native with that cost removed the first two rows are 62 % and 67 %.

## 1. Where a settled prompt's time went

Base `53f9e0177`, L40S (sm_89), 8 vCPUs, driver 620.70.10; Ollama 0.40.21 (granite: 0.21), `ROUTE_DIR=off`, `VGPU_MEMO=0`. The page's row is ten prompts of 195
tokens; from the third on every prompt costs the same, so this is not first use. No kernel is refused and no kernel of a settled prompt runs in the simulator
(the simulator's launches are at model load).

| model | native, ms | Turbo before, ms | where the difference is |
|---|---:|---:|---|
| qwen3.5:35b-a3b | 83 | 173 | its 8 graphs a ubatch run node by node; saving the recurrent state |
| qwen3.5:4b | 52 | 73 | saving the recurrent state; the card's own time (recording) |
| llama3.1:8b | 25 | 36 | the card's own time (recording) |

1. **Graphs node by node (35b).** ggml calls `cublasSgemm` 39 times a pass, and a captured library call is a host closure node in our graph. One such node
   refused the whole card graph (patch 0062), so about 1,575 nodes a pass were launched one at a time, and the device-to-device copies among them went through the
   simulator's memory, each with a wait for the card.
2. **The state save (35b, 4b).** After a prompt llama-server saves 50 to 63 MiB of recurrent state: it allocates a buffer, writes a small header before each tensor,
   registers the buffer with `cudaHostRegister` and copies the tensors into it. That took 34 ms (4b) and 43 ms (35b), and nearly all of it was page faults: into pages
   that exist the same copies take 8 ms (`d2h.txt`). Native pays for these pages too, in `cudaHostRegister` (25 ms) and then copies in 5 ms; ours only noted the range
   and paid at the copy.
3. **The recording (all three).** The card runs the program's PTX rewritten to note which memory it writes. That is part S's subject (patch 0229); section 4 has the split.

## 2. What changed

- `files/include/vgpu/host_gpu_r38_prefill.hpp`: what is decided (where a replay is cut, the segments' names, when one is learned, which card graphs may move, which
  registrations have their pages made).
- `files/nvidia/src/runtime_r38_graphseg.inc`: the replay in segments. It keeps `run_graph`'s order; the nodes between segments run exactly as before. A graph with child
  or conditional nodes, or nodes that allocate, goes node by node as before.
- `files/src/runtime/host_gpu_r38_prefill{_members,}.inc`: the runtime's side.
- `patches/0219-prefill38.patch`, functions touched: `cudaGraphLaunch_body`, `cudaGraphExecDestroy_traced`, `cudaHostRegister_body`, `cudaHostUnregister_body`
  (`runtime_api.cpp`); `PlanTable` (its limit is a member: 1,024 card graphs with GRAPHSEG, 32 without); `r26_replay`, `replay_on_card`, `learn_end`
  (`host_gpu_r26_graph.inc`); `r28pf2_adopt`; `r28pf_read` and `read_direct`; the defaults list.

Two rules worth knowing:

- **A segment's card graph never moves to another exec while its own exec lives.** A model's layers are the same kernels, so with patch 0084's rule alone the
  segments would take each other's card graph at every replay and patch it each time. When the program destroys an exec (llama-server does for a prompt of
  another length), its segments' card graphs are free to go to the next one.
- **Huge pages need `MADV_COLLAPSE` here.** The headers leave one page in every 1.1 MiB already there, and one such page keeps a fault from making a huge page: the plain
  advice took 20 ms for 56 MiB, collapse 4.4 to 5.6 ms (`pages.txt`). Without that call (Linux before 6.1) the pages are made one by one, which is still correct.

## 3. Results

Prefill tok/s of the page's row (ten prompts of new text, 195 tokens), median [min, max] of 5 kept runs after 2, the order rotated; the last column is one settled prompt
(the tenth). `base` is `53f9e0177`, `off` the new build with both switches 0 (`base` and `off`, and `new` and `new2`, are the A/A pairs). `warm.md` has every column.

| model | variant | tok/s | of native | tenth prompt, ms |
|---|---|---:|---:|---:|
| qwen3.5:35b-a3b | native | 2,337 [2,330, 2,341] | 100 % | 82.8 |
| | native, pages made first (`npages`) | 2,887 [2,878, 2,893] | 124 % | 67.1 |
| | base | 1,125 [1,119, 1,129] | 48 % | 172.3 |
| | off | 1,132 [1,113, 1,133] | 48 % | 172.4 |
| | GRAPHSEG alone | 1,451 [1,431, 1,452] | 62 % | 123.4 |
| | HOSTREG alone | 1,324 [1,315, 1,329] | 57 % | 145.7 |
| | **new (nothing set)** | **1,781 [1,763, 1,796]** | **76 %** | **96.9** |
| | new2 (the same) | 1,782 [1,778, 1,802] | 76 % | 96.9 |
| qwen3.5:4b | native | 3,701 [3,694, 3,712] | 100 % | 52.1 |
| | `npages` | 4,847 [4,830, 4,865] | 131 % | 39.7 |
| | base / off | 2,396 [2,391, 2,457] / 2,394 [2,382, 2,465] | 65 % | 72.7 / 72.8 |
| | GRAPHSEG alone | 2,452 [2,390, 2,463] | 66 % | 72.5 |
| | HOSTREG alone | 3,258 [3,246, 3,286] | 88 % | 51.2 |
| | **new** / new2 | **3,256 [3,238, 3,267]** / 3,277 [3,224, 3,286] | **88 %** | **51.2** / 51.1 |
| llama3.1:8b | native | 7,551 [7,528, 7,559] | 100 % | 24.9 |
| | base / off | 3,892 [3,823, 3,944] / 3,899 [3,852, 3,938] | 52 % | 36 / 36 |
| | **new** / new2 | 3,860 [3,818, 3,946] / 3,893 [3,834, 3,931] | 51 % | 35.5 / 35.5 |
| granite3.1-moe:1b | native | 23,500 [23,370, 23,620] | 100 % | 11.2 |
| | base / off | 10,480 [10,410, 10,560] / 10,570 [10,510, 10,610] | 45 % | 18.1 / 18.1 |
| | **new** / new2 | 10,570 [10,340, 11,190] / 10,600 [9,137, 10,650] | 45 % | 18.1 / 18.0 |

- Decode does not move (35b 127.8 before, 128.2 with; 4b 141.6 and 142.1; llama 123.6 and 124.2; granite 440.7 and 442.1), nor do load times beyond their spread.
- **Other lengths** (`series.md`: 12 requests of 63 to 1,767 tokens, 32 new tokens each, sum of the prefill times): 35b 3,914 ms before, 3,448 with (native 1,830); 4b 2,659 and
  2,325 (native 1,262). The first requests of a length are still far from native.
- **PyTorch** (`mini.tsv`, mini-B, whole run, own history folders): base 4.08 s [4.07, 4.11], off 4.05 [4.00, 4.09], new 4.04 [4.01, 4.10]; native (`mini-native.tsv`, run on its own afterwards) 3.48.
- **`VGPU_HOST_GPU_DEFAULTS=0`** (one run, `d0.md`): 4b 987 tok/s, granite 758; both texts equal native's.

**One history folder.** The rows above were taken with one kernel history folder (`~/.cache/pantheonsim/host-gpu-history`) for all variants and both builds, where one build's verdict can
change another's plan. So the deciding rows were taken again, 7 rounds, a fresh `VGPU_HOST_GPU_HISTORY` per variant and model and the launches counted (`warm-ownhist.md`,
`launches.txt`). They agree: 35b base 1,098 [1,076, 1,099], new 1,780 [1,767, 1,789]; 4b 2,386 and 3,277; llama 3,846 and 3,905; granite 10,580 and 10,620. After the first
round base and new put the same launches on the card (35b 142,077 to 142,087 and 142,077 to 142,081; no run lost the card; granite's old Ollama prints no count). The series and
`d0` still have the shared folder.

A first timed set was stopped by hand after about three rounds of 35b to make room for section 5's checks; it is kept apart (`warm-stopped.jsonl`) and not used.

## 4. The split with the recording (part S)

`allbase` and `allnew` are `VGPU_HOST_GPU_ALL=1 VGPU_HOST_GPU_PTX_RECORD=0` without and with patch 0219's switches (same set as section 3).

| model | base | 0219 alone | ALL+norec alone | both | `npages` |
|---|---:|---:|---:|---:|---:|
| qwen3.5:35b-a3b | 1,125 | 1,781 | 1,918 [1,907, 1,941] | 2,663 [2,643, 2,683] | 2,887 |
| qwen3.5:4b | 2,396 | 3,256 | 3,288 [3,179, 3,330] | 4,532 [4,508, 4,630] | 4,847 |
| llama3.1:8b | 3,892 | 3,860 | 4,771 [4,732, 4,850] | 4,838 [4,701, 4,862] | 7,503 |
| granite3.1-moe:1b | 10,480 | 10,570 | 14,340 [14,160, 15,520] | 14,340 [14,120, 14,890] | 23,470 |

The two do not overlap much: a settled 35b prompt goes 172 -> 97 ms with 0219, 172 -> 100 without recording on the ALL=1 route, and 70 with both. **"Both" is level with native, not faster:** it is over 100 %
of the native column only because of the pages (section 5); against `npages` it is 92 % (35b) and 94 % (4b).

`VGPU_HOST_GPU_PTX_RECORD=0` is only usable with `VGPU_HOST_GPU_ALL=1`: on the default route one 35b run had not finished after more than 7 minutes and was stopped.

## 5. Is all of native's work there?

The "both" rows beat the real card's own run (35b 114 %, 4b 122 %), which needs a reason. `scripts/r38-prefill/same.sh` and `count.cpp` (a preload that counts what llama-server asks of
CUDA, over the real libraries and over ours alike) give it.

**The cost native pays.** The state save's `cudaHostRegister` on 63 to 66 MiB takes 24 to 26 ms on the real card's driver, page by page. With HOSTREG's own page-making run first (6.3 to 7.3 ms),
the driver's registration takes 2 ms, and a settled native 35b prompt (with the counter loaded) goes from 79 to 63 ms; ours took 65 (`same-cost.txt`). The timed row `npages` is that native.

**The work** (qwen3.5:35b-a3b, 6 prompts, 24 greedy tokens each, `same-work.txt`):

- The program's kernels (181,956), copies (3,198) and graph launches (928) equal native's at each of the 11 state saves. cuBLAS products: 429 on both. (The table's first runs show 624 for ours; the
  extra 195 are our runtime calling a captured product again at its turn in a graph, which the counter then learned to tell apart: 351 of them in `same-cost.txt`, beside equal counts.)
- By the card's own count, two prompts more are 70,700 launches more (215,250 against 144,550), and the program asks for 70,700 kernels more. With ALL=1 none ran in the simulator.
- **0219 against its base: the same output to the bit**, on both routes: 144 of 144 tokens, every top-5 log-probability, and all 11 saved states (63 to 67 MiB each) byte for byte (`same-base.txt`).

**Against native the output is not the same to the bit, and was not before this patch either:**

| route (base and 0219 alike) | saved states equal to native's | largest log-probability difference | tokens |
|---|---:|---:|---|
| ALL=1, no recording | 9 of 11 | 0.58 | 1 of 6 prompts leaves native's text, at a tie (native's top two 0.064 apart) |
| default | 5 of 11 | 1.16 | 1 of 6 leaves it, at 195b step 7: top two 0.207 apart, largest difference before it 0.139, **not a tie by that rule** |

With ALL=1 only the first prompt after a load differs, whichever prompt that is (`noise.txt`, `allrev`); every later one equals native's to the bit. Which kernel does that is **not found**. For scale, native against
itself with another `num_batch` (128, 64), the same sums in another order, differs by up to 1.79, and leaves its own text at the same two places, 195b step 7 and 195a step 2. In the series, 35b's texts are
native's for 7 of the 12 requests and 4b's for 12 of 12, and in every request 0219's text is the base's.

mini-B on Turbo gives another hash of its logits in every run, on the base too and with ALL=1, while the real card gives the same one in all of 7 (round 28's tables show the same for route runs). Not this patch's, and open.

**The segments on the card** (`segcard.txt`): a test program with cuBLAS calls in its graph, 28 of 28 result hashes equal native's with the switch off, on, and on with `VGPU_HOST_GPU_GRAPH_VERIFY=1` (204 checks of
memory after a segment, none with a byte different). The same check on 35b itself ran the machine (61 GiB) out of memory, so it was not made there.

## 6. Proofs

All on commit `84f6ae9ef`, whose built sources were compared with the tree on the rig (0 files differ); every later commit of this branch changes scripts, documents and data only (`proofs.txt`).

| proof | result |
|---|---|
| layer applies, `turbo/tools/check.sh` | no patch refused; "turbo layer reproduces public resolved" |
| unit tests, nothing set / `DEFAULTS=0` | 219 of 219 / 219 of 219 |
| stand-in suites, as pinned / with both switches set to 1 | 29 of 29 / 29 of 29 |
| 140 files, exact mode, against `53f9e0177`: nothing set / `DEFAULTS=0` / both switches 1 | 0 / 0 / 0 different |

New tests: `test_turbo_prefill_r38` (10 cases, in the CI list `tests/ci/test-profile-turbo.tsv`) and step 11 of `run_host_gpu_graph_stub.sh`. The two copy-node steps of that suite are pinned to
`GRAPHSEG=0`, because they check what happens without it.

**What a second card has to show** before "one card" can be dropped: 0219 against its base byte-equal on both routes; `segcard.sh` 28 of 28 and no byte different; the counts above; the gain on 35b and 4b with
`npages` beside native; no loss on llama3.1:8b and granite; and the registration time there, which depends on the host's CPU and its huge-page setting (here EPYC 7R13, Linux 7.0, `madvise`).

## 7. What is left

- **The first prompts.** The first prompt of a kind still costs far more than native's (llama3.1:8b about 170 against 29 ms): the simulator's parse and the driver's
  compile of kernels nobody used before (`turbo/docs/newlen-r36.md`). For llama3.1:8b that is now most of what the ten-prompt row is short of.
- **cuBLAS inside the card graph.** The library calls are still separate queued calls between the segments. Capturing the card's own cuBLAS into one graph would remove
  about 47 launches a pass on 35b.
- **The first prompt after a load differs from native** (section 5), and mini-B's runs differ from each other: both older than this patch, neither explained.
- **Not tried:** another card generation (this is sm_89 only), a machine with few CPUs, `cuMemHostRegister` (the driver API's registration is unchanged), several simulated devices (off there).
