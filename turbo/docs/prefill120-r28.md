# Prefill on the RTX PRO 6000: what "18 tok/s" was, and patch 0083 (round 28 part AA)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Patch 0083 adds two switches. Both are off by default:
- `VGPU_HOST_GPU_PREFILL120=1`. A program's device-to-host `cudaMemcpy` becomes one `cuMemcpyDtoH` from the card straight into
  the program's buffer when the memory it reads is held by the card. "Held by the card" means at least one chunk is the card's alone
  and no chunk is the simulator's alone. Nothing is pulled into the simulator's memory and no chunk changes state.
  `VGPU_HOST_GPU_PREFILL120_MIN=<bytes>` sets the smallest copy it takes (default 64 KiB, one chunk).
- `VGPU_HOST_GPU_PARSE_ONCE=1`. `ptx_card_rewrite` reuses the parse that `ptx_card_scan` already made of the same module text,
  instead of parsing the text a second time.

0083 also makes two changes that are not behind a switch:
- **Line-bounded searches in the PTX parser.** `t.find(x, b) < e` searched on to the end of the module text whenever the line had
  no match. The searches now stop at the end of the line. The result is the same (section 4).
- **Part R's record directory.** With `VGPU_HOST_GPU_LOAD=1`, part R's code now creates its record directory when it is missing.

Recommended defaults (section 6):
- `VGPU_HOST_GPU_PARSE_ONCE`: on.
- `VGPU_HOST_GPU_PREFILL120`: stay off. It is correct and pulls a third of the bytes, but the time it saves is at the edge of the
  A/A spread.
- `VGPU_HOST_GPU_LOAD` (part R): on, now that it works. It is the biggest single gain here.

Rig: g7e.2xlarge with an NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120), 8 vCPUs, us-east-2, CUDA 13.0 toolkit. Simulated
profile `nvidia/rtx-pro-6000-server` (the card's own generation). Ollama 0.40.21, qwen3.5:4b,
`OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`. The driver's compile cache was warm. Numbers from other rigs cannot be compared with
these.

## 1. What the 18 tok/s was

ROUND28.md reported prefill on this card as 18-22 tok/s against 330-400 native (18x), while the A10G showed 1.7x. That number is
the **first** request of a server: 66 tokens in about 3.5 s. It is not the prefill rate. Measured with
`ALL=1 LAUNCHQ=1 PASSTHRU=1` (fold build 5c6416bd), 2 runs, prefill seconds
(`docs/prefill120-r28-data/decide1/`):

| request | native | turbo (fold) |
|---|---:|---:|
| first, 66 tokens | 0.19-0.26 | 3.48-3.52 |
| second, 63 tokens | 0.032 | 0.105 |
| first 483 tokens | 0.051 | 0.41 |
| second 483 tokens | 0.049 | 0.154-0.158 |
| 1899 tokens | 0.140 | 0.31-0.32 |

A warm request is 2.2x to 3.3x native, not 18x. In tokens per second that is 600 tok/s at 63 tokens, 3,100 at 483 and 6,000 at
1,899.

Almost all of the 3.5 s is the first use of ggml-cuda's 22 modules. The perf profile of the first request
(`prof-first.json`, previous agent) splits it as follows:
- `ptxcard::parse`, run twice per module: 42 %
- `scan_ptx_for_card`: 15 %
- zstd decompression, twice: 15 %
- the rest: the driver's module loads and the program

The `host_gpu_start` line gives `verdict_s` of about 3.0 s for the 63 verdicts.

Where a warm 63-token request spends its time on the runner thread, about 104 ms:
- device-to-host copies (`copy_out`): 62 ms
- launches: 33 ms
- the program: 8 ms

The copies are llama-server reading state after the prompt. The perf samples of the copies, taken in the request's time window
(`prof-warm`), are:
- `MemoryManager::read_chunks`: 232 samples. These copy the simulator's memory into the program's buffer.
- `MemoryManager::write`: 106 samples. This is the pull of the card's bytes into the simulator's memory.
- `cuMemcpyDtoH`: 67 samples.
- `pull_chunks` / `settle`: 18 samples.

Most of the innermost frames are `memmove` and page faults.

Other findings from the same runs:
- Graphs replay only for an identical token count (`replays=8 mismatched=24`). This is why a new token count (the first 483-token
  request) costs 0.41 s against 0.15 s the second time.
- Copy nodes are accepted on sm_120 (`copy_nodes=96`).
- Before the directory fix, part R's `LOAD=1` did nothing: `record=0 written=0`, because `ROUTE_DIR=off` / a missing directory
  gave it nowhere to write.

## 2. What the patch does

1. **PREFILL120** (`files/include/vgpu/host_gpu_r28_prefill.hpp`, `files/src/runtime/host_gpu_r28_prefill{_members,}.inc`, one
   line in `cudaMemcpy_body`). For a device-to-host copy at or above the minimum size, within one allocation, whose chunks the card
   may answer:
   - The queued launches settle first (as the gate's pull does). The decision is then made again under the lock, and
     `cuMemcpyDtoH` writes into the program's buffer.
   - If the driver call fails, the old path runs and meets the same error.
   - The runtime does not take this path in verify mode, with sampling copies, with MEMTRACK's lazy mode, or when the runtime is
     dead or not resident for that memory manager.
   - It prints a summary line, `host_gpu_prefill120:`.
2. **Line-bounded searches** in `ptxcard::parse`, via `char_before` and `text_before`. The value is the same as
   `t.find(x, b) < e`.
3. **PARSE_ONCE** (`ptxcard::parse_shared`). The first parse of a text is kept together with the whole text:
   - It is handed to the next call made with an equal text (compared by size, then byte by byte), and then forgotten. Each module
     text was parsed exactly twice: once by the scan at load, once by the rewrite at first placement.
   - At most 64 texts or 512 MiB are kept; the oldest are dropped first.
   - `parse` is a pure function of the text, so a kept parse is the parse.
4. **Part R's LOAD record directory** is created when missing (`files/include/vgpu/host_gpu_r28_load.hpp`).

## 3. Before and after

Run by `scripts/r28-prefill120/ab83.sh`, with the table from `table83.py`:
- One server per run. The request sequence is 66a, 66b, 512a, 512b, 2048a, 2048b, 66c, each with 32 new tokens.
- 5 rounds, with the order turned each round. One native run.
- Every turbo row uses `ALL=1 LAUNCHQ=1 PASSTHRU=1 ROUTE_DIR=off`.
- `old` is the fold build (5c6416bd). `base` and `base2` are this branch with the switches off; `base2` is the A/A control.

Prefill seconds are medians, with the range of 5 runs in brackets. Data is in `docs/prefill120-r28-data/aa/ab/`.

| variant | first 66 tok | 63 tok | first 483 | 483 | first 1899 | 1899 | 63 tok (last) | decode tok/s | texts = native | MiB pulled back |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| native (1 run) | 0.257 | 0.030 | 0.052 | 0.049 | 0.140 | 0.140 | 0.029 | 226 | - | - |
| old (fold) | 3.529 (3.489-3.541) | 0.095 | 0.421 | 0.146 | 0.314 | 0.307 | 0.093 | 163 | yes | 1683.5 |
| base | 2.317 (2.306-2.385) | 0.095 | 0.414 | 0.146 | 0.315 | 0.313 | 0.096 | 163 | yes | 1683.5 |
| base2 (A/A) | 2.383 (2.337-2.393) | 0.096 | 0.415 | 0.145 | 0.311 | 0.304 | 0.091 | 164 | yes | 1683.5 |
| + PREFILL120 | 2.289 (2.278-2.300) | 0.092 | 0.407 | 0.140 | 0.305 | 0.304 | 0.093 | 170 | yes | 555.0 |
| + PARSE_ONCE | 2.110 (2.093-2.129) | 0.094 | 0.408 | 0.143 | 0.310 | 0.305 | 0.093 | 163 | yes | 1683.5 |
| + both | 2.125 (2.080-2.149) | 0.093 | 0.402 | 0.141 | 0.303 | 0.298 | 0.089 | 173 | yes | 555.0 |

The full ranges for every cell are in `docs/prefill120-r28-data/ab/table.md`. The decode column is the median over requests 2 to 7
(its range is wide, 149-185, because the decode rate differs between requests).

What the table shows:
- **Line-bounded searches (old to base):** the first request drops from 3.53 s to 2.32 s, and `verdict_s` from about 3.0 s to
  2.23 s. The warm rows are unchanged.
- **PARSE_ONCE:** the first request drops from 2.32 s to 2.11 s, about 0.2 s. That outside the A/A spread (2.31-2.39).
- **PREFILL120:**
  - 1,042 copies (1,127 MiB) are answered by the card, with 0 failed. The bytes pulled back fall from 1,683 MiB to 555 MiB.
  - Warm prefill is 2 % to 4 % faster and decode 4 % to 6 % faster. Those differences are about the size of the A/A difference
    (base against base2: up to 5 % on the last row).
  - The copies still cost time because the bytes are still copied once into the program's pageable buffer: `cuMemcpyDtoH` now
    does that copy where `read_chunks` did. Removing the pull only removes the second copy (the `write` share in section 1).
- **Texts:** every text, 32 tokens per request, equals native's in all 35 turbo runs.

### Part R's LOAD=1 for the first request (with the directory fix)

Same build. Each variant has its own route directory, which starts missing (`ab83.sh`, last part). The first `load` run writes the
record; 3 measured runs of each variant follow. 1 new token per request.

| variant | load_s | first 66 tok | 63 tok | 483 (2nd) | 1899 (2nd) |
|---|---:|---:|---:|---:|---:|
| lqpt (no LOAD) | 4.07 (3.83-4.15) | 2.301 (2.291-2.378) | 0.106 | 0.156 | 0.319 |
| load: record run | 4.20 | 2.314 | 0.106 | 0.153 | 0.314 |
| load, record present | 3.05 (2.81-3.10) | 1.076 (1.049-1.081) | 0.107 | 0.160 | 0.317 |

- The record run writes the record (`written=24`).
- In the runs after it, all 22 modules are prepared ahead by workers (`scans_ahead=22 rewrites_ahead=22 own_s=0`), `verdict_s`
  drops from 2.2 s to 0.025 s, and the first request falls to 1.08 s.
- The "texts = native" column of `table.md` says "no" for these rows only because they generate 1 token, against native's 32. The
  first token is the same.

## 4. Bits

- **Line-bounded searches.** `scripts/r28-prefill120/parse_bench.cpp` runs `ptx_card_scan` and `ptx_card_rewrite` over the 21
  module texts that qwen3.5:4b gives the card (`VGPU_HOST_GPU_PTX_DUMP`, 75 MB) and fingerprints:
  - the whole scan result (globals, the cost of each kernel, stores, functions);
  - the rewritten text with its counts.

  The old header, the new header, and the new header with PARSE_ONCE on all give byte-identical output
  (`docs/prefill120-r28-data/parse_bench_fingerprints.txt`). Time over the 21 texts, rig otherwise idle: scan + rewrite 2.17 s
  (old), 0.76 s (bounded), 0.44 s (bounded + parse once).
- **PREFILL120** reads the bytes the old path would have pulled and then copied, from the same card memory, after the same settle.
  The texts above are the same as native's. Stand-in suite step 83 checks it (section 7).
- **140-file proof:** see section 7.

## 5. What remains

- **First request, 1.08 s with LOAD against 0.26 native.** This request was profiled: one run, with LOAD, PARSE_ONCE and the
  record present; 1.097 s; `perf record --call-graph dwarf` at 999 Hz on the runner. Data: `docs/prefill120-r28-data/prof-load/`,
  with the split from `phases.py` and `scripts/r28-prefill120/modsplit.py`.
  - The runner thread's 1,105 on-CPU ms in the evaluation: module first use 892, launches 64, copies 61, stack 65, program 23.
  - Within the 891 module samples, by the first owned or driver frame:

    | where | samples (about ms) |
    |---|---:|
    | zstd decompression (libzstd, `decompress_zstd`) | 342 |
    | the simulator's own PTX front end (`Device::load_module`, `ptx::lex`, `Parser::*`) | about 250 |
    | the real driver's `cuModuleLoadData` (JIT from the warm cache) | 172 |
    | rest (memcmp, page faults, `function_for`, `r27_lower_ptx_version`) | about 125 |

  - LOAD's workers prepare the card's text ahead. The simulator's own load of each module still runs on the launching thread at
    first use: it decompresses the fatbin's PTX and parses it into the simulator's IR.
  - Next steps:
    - Hand the simulator's load the text the LOAD worker already decompressed, or decompress once per fatbin. This would save
      most of the 342 ms. Estimate, not measured.
    - Run the simulator's PTX front end for the recorded modules on the worker too. This would save about 250 ms, also an
      estimate.
- **The first request at a new token count** (483 tokens: 0.41 s against 0.15 s warm). The card graphs replay only for an identical
  token count (`replays=8 mismatched=24`), so each new count is captured and built again. Next step: replay a graph across token
  counts, which means patching kernel parameters / node sizes into an instantiated graph, or keying on a bucketed size.
- **Warm prefill, 2-3x native.** The device-to-host state reads cost the most. With PREFILL120 they are one driver copy into
  pageable memory. To go further, either use a pinned staging buffer the program's memory is mapped into, or avoid the copy when
  the program only reads a part. Not tried.
- **Cold path (`COLD=1`).** `host_gpu_r28_cold.hpp` has the same unbounded `t.find(';', l.b) < l.e` pattern (lines 137 and 179 of
  the resolved tree). It is not on the measured path and was not changed.
- **Decode, 163 tok/s against 226 native.** Not part of this patch.

## 6. Recommended defaults

- **`VGPU_HOST_GPU_PARSE_ONCE`: on.** It gives the same result, costs at most 64 kept texts (512 MiB at most; about 75 MB for this
  model, released as each module is rewritten), and saves 0.2 s on the first request. Without LOAD, nothing else here gains as much
  for the price.
- **`VGPU_HOST_GPU_PREFILL120`: off for now.** It is correct (stand-in step 83, same texts, the 140-file proof) and pulls two-thirds
  fewer bytes. It saves 2 % to 6 %, about the size of the A/A difference. Turn it on together with something that removes the
  remaining copy, such as a pinned staging buffer.
- **Part R's `VGPU_HOST_GPU_LOAD`: on.** With the directory fix it works. With a record present, the first request falls from
  2.30 s to 1.08 s and load_s from 4.1 s to 3.0 s.
- The line-bounded searches have no switch: they give the same result, shown on all 21 module texts.

## 7. Tests and proofs

All of these ran on the rig, tree `~/r28/pf4` = 588f34b7. The later commits change only the test script line below, the doc and
the data.
- **Unit tests** (every host_gpu / turbo / card_gate / hostmap / enterprise target, part M's `step0.sh`):
  - 109 of 116 passed.
  - The 7 that did not pass are the same 7 as on part M's base step 0: 3 "Not Run" and 4 `e2e_*_stub` entries that fail under
    ctest without the stand-in's environment. The suites themselves pass when run directly, below.
  - `test_turbo_prefill120_r28` passes 8 of 8 cases: the switch, the minimum size, when the runtime may take the path, which chunk
    states let the card answer, the allocation bounds, and parse once (handed over once, at most 64 kept, scan and rewrite from a
    kept parse).
  - `test_turbo_load_r28` (the directory) and `test_turbo_ptx_card` pass.
- **Stand-in suites:** `run_host_gpu_stub.sh` PASS, including step 83. `run_host_gpu_multi_stub.sh` PASS.
  `run_host_gpu_graph_stub.sh` PASS.
  - Step 83 failed on its first run. One check expected a card that answers no read to end the program with a nonzero code, but
    the program ends with 0 both with and without the switch.
  - The check now asks for the same exit code and the same output. The rerun of the suite with it passed
    (`proofs/step0/run_host_gpu_stub.sh.rerun.log`).
- **140-file proof** (`scripts/r28-prefill120/prove83.sh`: simple mode and turbo with no card, D2H hash and counters, against part
  M's base fc40461f):
  - pf4 with the switches off: `files=140 different=0 empty_hash_files=0 rc_nonzero=0`.
  - pf4 with `PREFILL120=1 PARSE_ONCE=1`: also 0 different.
  - Log: `proofs/PROVE`.
- `turbo/tools/check.sh`: passes (615 files).
- **Verify error per timed row:** no per-launch verify run was made. qwen3.5:4b is too slow under `VERIFY=1`, as in part U. The
  rows run the same kernels as base: PREFILL120 changes where copied bytes come from, the other changes touch only the text work. The
  evidence is the text comparison (32 tokens of every request, every run, equal to native) and the parse fingerprints.

## 8. Not tested, not done

- The line-bounded searches were proven on qwen3.5:4b's 21 module texts only. They give the same result by construction, and the
  ptx_card unit tests pass.
- PREFILL120 was tried with LAUNCHQ+PASSTHRU+ALL only, on this card only. It was not tried with the router's default table, COLD,
  MEMTRACK, or on another GPU.
- PARSE_ONCE was not tried together with LOAD in an A/B. With a record present, LOAD's workers make both calls (`own_s=0`), so the
  launching thread gains nothing more from it.
- No other models were tried.
- Graph replay across token counts: not done. Main has given it to part AE (r28-prefill2).
- The cold path's same unbounded search (`host_gpu_r28_cold.hpp`) was not changed.
