# Round 30 part B: Ollama on the big card (patch 0101, `VGPU_HOST_GPU_LOADALL`, `VGPU_HOST_GPU_LIBSPAN`)

Branch `r30-ollbig`, off `origin/r29-fold` 0be1d805. Patch `turbo/patches/0101-ollbig.patch`. New overlay files:
- `turbo/files/include/vgpu/host_gpu_r30_ollbig.hpp`
- `turbo/files/tests/unit/test_turbo_loadall_r30.cpp`
- `turbo/files/nvidia/tests/e2e/host_gpu_r30_libspan.cu`

Two switches, each off unless set to `1`. Both are read through `r28_env`, and neither is in 0090's list. Scripts are in `scripts/r30-ollbig/`
and data in `docs/ollbig-r30-data/`.

Rig: AWS g7e.4xlarge, eu-north-1. NVIDIA RTX PRO 6000 Blackwell Server (sm_120, 96 GB), 16 vCPUs (Xeon 8559C), 124 GiB, driver 620.70.10,
CUDA 13.0. Ollama 0.40.21 (`cuda_v13`) with `OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`. The simulated card is `nvidia/rtx-pro-6000-server`.
Models: qwen3.5:4b, llama3.1:8b, gemma4:e4b and gpt-oss:20b, as in turbo/docs/models-r28.md.

Every number below was measured on this rig in this round. Values are medians of 3 alternating rounds, with [min, max] in the data tables
(the order is rotated and reversed each round). Runs are one process at a time on vCPUs 0-15. Every simulator row sets `VGPU_QUIET=0
VGPU_MEMO=0`. Unless a row says otherwise it also sets `VGPU_HOST_GPU_ROUTE_DIR=off`: no LOAD record and no router table, as on a first run.

## 1. Rows

- `native`: the real card.
- `dflt` / `base`: the 0090 defaults with nothing else set.
- `base2`: the same binary and the same settings again (the A/A control).
- `dall`: dflt plus `VGPU_HOST_GPU_ALL=1`.
- `dlat`: the defaults with a route directory of the model's own, filled first by one untimed run. This is a user's second and later runs,
  with LOAD's record and the router's table present.
- `old`: `VGPU_HOST_GPU_DEFAULTS=0` (the control).
- `fixoff`: this branch with both switches unset.
- `fixon`: this branch with `LOADALL=1 LIBSPAN=1`.
- `fixon_all`: the same plus `ALL=1`.
- `old_fix`: this branch with both switches set, under `DEFAULTS=0`.
- `cpu`: turbo with no card (once per model, 8 new tokens).

Each "first" run starts a fresh server and sends four requests: 66a (66 prompt tokens), 66b, 483a and 1899a, with 32 new tokens each
(`scripts/r28-prefill2/pf28.py`). Each "warm" run makes 10 warm prefills and then one warm decode of 256 tokens (`scripts/r29-thin/thin_oll.py`).

## 2. The decides measurement (before building)

`scripts/r30-ollbig/decide.sh`, data in `decide/table.md`. Columns:
- the first request's wall time in s;
- its prefill and decode in tok/s;
- the 483-token prefill in tok/s;
- warm prefill in tok/s;
- warm decode in ms/token.

| model | native | dflt | dall | dlat | old | cpu |
|---|---|---|---|---|---|---|
| qwen3.5:4b | 0.363 / 329 / 200 / 8638 / 5389 / 4.72 | 2.314 / 33 / 98 / 911 / 2216 / 11.2 | 2.195 / 35 / 105 / 1100 / 2629 / 5.58 | 0.888 / 105 / 124 / 1089 / 2516 / 6.00 | 3.179 / 24 / 88 / 901 / 952 / 6.78 | 69.0 / 2.4 / 0.19 |
| llama3.1:8b | 0.273 / 515 / 221 / 12299 / 9723 / 4.33 | 1.521 / 52 / 119 / 1297 / 3065 / 6.29 | 1.445 / 54 / 132 / 1572 / 4190 / 4.74 | 0.586 / 170 / 160 / 1497 / 3688 / 5.04 | 1.913 / 41 / 104 / 1352 / 3051 / 6.81 | 108.4 / 1.5 / 0.12 |
| gemma4:e4b | 0.443 / 202 / 269 / 12978 / 9421 / 3.16 | 2.394 / 31 / 105 / 1165 / 2773 / 6.03 | 2.192 / 33 / 166 / 1451 / 6100 / 4.79 | 1.121 / 73 / 146 / 1351 / 4747 / 5.48 | 2.871 / 26 / 92 / 1075 / 706 / 7.04 | 45.3 / 3.2 / 0.32 |
| gpt-oss:20b | 0.658 / 120 / 244 / 13765 / 9107 / 3.94 | 1.406 / 56 / 117 / 352 / 2642 / 16.8 | 1.264 / 61 / 140 / 304 / 5688 / 4.40 | 0.606 / 152 / 171 / 298 / 5271 / 4.73 | 2.322 / 31 / 103 / 18 / 112 / 5.84 | 287 / 0.28 / 0.13 |

Texts: every card row gives one text per model in all rounds. It is native's text on qwen, llama and gemma. On gpt-oss the first request's text
differs from native's in every simulator row (warm text = native). The cpu rows differ.

What it says:

1. **Steady decode is no longer 2-4x off when the card runs everything.** dall is 1.09-1.51x native per token. dflt is 1.3-4.3x because:
   - the router's per-run CPU trial lands in the decode (qwen: `cpu_units=204`, 1.28 s spent; gpt-oss 16.8 ms/token);
   - pass-through and THIN engage only with `ALL` or the router's card policy (dflt: `passthru enters=0`).

   That is router and defaults ground (part G and the fold). It is reported here and not changed. Profile of qwen3.5:4b's warm decode
   (section 3): native 4.8 ms/token, of which driver 3.44 and program 2.08. dall 5.7 ms/token, of which driver 3.66, program 2.16 and stack
   0.84 (gate reads and writes 0.47, graph key match and replay 0.21). The "5.8-7.4 ms of stack in a 10 ms token" of turbo/docs/models-r28.md s.5
   is not there any more on r29-fold card-first.
2. **The first request is 5-8x native whenever LOAD has no record of the program**: the first run, `ROUTE_DIR=off`, and any change of the
   runner's command line, which is the record's key (the dlat directory already holds 3 records per model, from different context sizes). With
   a record it is 0.59-1.12 s.
3. **Long prompts are the largest gap**:
   - qwen, llama and gemma: the 483-token prefill is 8-10x native;
   - gpt-oss:20b: 45x. 1766 tokens take 4.7 s, and 6.4 GB come back from the card.

## 3. Where the time goes

`scripts/r30-ollbig/prof.sh` (perf at 999 Hz; `scripts/r28-prefill2/phases.py` and `layers.py`). Data is in `prof/`.

The first request (66a) of qwen3.5:4b, in ms by phase of the busiest thread. Columns: wall, on-CPU, copy_out, module, graph_make, graph_run,
launch, driver, stack, program.

| row | part | wall | module | launch | driver | stack | program |
|---|---|---:|---:|---:|---:|---:|---:|
| native | prefill | 204 | 0 | 6 | 192 | 0 | 8 |
| dall, no record | prefill | 1908 | 1720 | 44 | 4 | 57 | 30 |
| dlat, record | prefill | 634 | 422 | 68 | 0 | 59 | 10 |

`module` is 0074's card text work (images decompressed, `ptx_card_scan`, `scan_ptx_for_card`, `ptx_card_rewrite`) plus the simulator's own
front end: `Device::load_module`, `lazy_function`'s parse and `analyze_registers`. Without a record, all of it runs on the launching thread, one
module at a time, while 15 cores idle.

The 483-token prefill of qwen3.5:4b (request 483a after 66a; `dall` + LOADALL) is 421 ms wall:
- module 203 ms: the kernels a long batch uses for the first time (mmq and friends), parsed by the simulator's front end (`lex`, `intern`,
  `analyze_registers`);
- launch 102 ms;
- copy_out 91 ms.

A second prompt of that length pays none of it (warm prefill, 2629 tok/s against native's 5389). On qwen there is no cuBLAS call at all.

gpt-oss:20b's 1766-token prompt is different (`VGPU_HOST_GPU_LOG=1`, a temporary print of the refused operands). Its 288 cuBLAS products
(bf16, 512 x 512 x 2880, 2880 x 512 x 4096 and 4096 x 512 x 2880) all stayed on the host with "an operand is not inside one device
allocation":

```
DBG region addr=2002fd600000 span=2949120 ... prev=2002fd600000+2097152 next=2002fd800000 g ta=1 tb=0 m=4096 n=512 k=2880 ... types=14/14/0
```

ggml's CUDA memory pool reserves address space and maps its buffer in 2 MiB pieces (`cuMemCreate` + `cuMemMap`). Each piece is an allocation of
the simulator's. The activation operand (2.8-4 MiB) lies across two pieces. lib_call looks each operand up as one allocation, so it refused, and
then:
- the host computed the product in the simulator's arithmetic;
- the card's results came back for it (6.4 GB in all);
- the next launches pushed them again (THIN writes 1.27 GB).

gemma4:e4b has 4 such calls at 1899 tokens. qwen3.5:4b and llama3.1:8b have none.

## 4. What was built

### 4.1 `VGPU_HOST_GPU_LOADALL` (the first request without a record)

The change is in `host_gpu_r28_load.hpp` Process (`all_offer`, `all_params`), `host_gpu_r28_load_rt.inc` and `_members.inc`.

With the switch on, LOAD on, and no record, every fatbin the program registers is offered to 0074's workers. Each is offered with the arguments
the runtime knows at its start, from `loadall_params`:
- the image architecture;
- `PTX_CARD` and the scan's three switches;
- the write map's window and size.

A fatbin registered before the runtime starts waits and is offered at the start. The launching thread takes a prepared result only under
0074's exact-match rules: the same text byte for byte and every argument the same. So what the card is given is unchanged, and a wrong guess
costs worker time only.

The workers number `VGPU_HOST_GPU_LOAD_THREADS` if set, else half the cores, at most 8. With a record, 0074 runs as before.

Summary line: `host_gpu_loadall: on=1 record=0 offered=153 waiting=0 threads=8`. 0074's own line on qwen shows the effect:
- `ahead=153 prepared=153`;
- `scans=23 scans_ahead=23 ptxscans=23 ptxscans_ahead=23 rewrites=23 rewrites_ahead=23`.

Every module the run used was ready. The cost is worker CPU on the 153 fatbins of libggml-cuda (`worker_s=14.3` on qwen, spread over 8
threads, while the model loads).

LOADALL rides on LOAD. Under `DEFAULTS=0` (LOAD off) it does nothing (`old_fix` = `old_base`).

### 4.2 `VGPU_HOST_GPU_LIBSPAN` (long prompts: cuBLAS operands across allocations)

The change is in `Runtime::lib_call` (`host_gpu_r26_libs.inc`), with the cut in `r30ollbig::libspan_split`.

With the switch on, an operand that lies across allocations is handed to lib_call as pieces, each inside one allocation:
- a contiguous operand is cut at the allocations' ends;
- a matrix with gaps between columns is cut into runs of whole columns that share an allocation;
- a column across an end becomes pieces of its own.

The pieces cover exactly the operand's bytes. They are pushed, kept, settled, pulled and written back as the one region was. The library is
called on the program's own addresses as before. The card maps every allocation at the simulator's address, so the operand is as contiguous on
the card as in the simulator. An operand with a byte outside every allocation is left whole, and lib_call refuses it as before.

Before the cut, the wrapper brings the allocation table up to date (`synced_layout`). It does so under the conditions lib_call does it in, so a
program whose first card work is this call finds its allocations: stand-in step 8 is such a program. This was added after the A/B. In Ollama the
launches before the first product have already synced the table, and one gpt-oss run on the final build gives the same result: 0.696 s for
the first request, 483 and 1766 tokens at 4471 and 7568 tok/s, `calls=384 pieces=1536`, 241 MiB back.

Summary line: `host_gpu_libspan: on=1 calls=384 regions=1152 pieces=1536` (gpt-oss, 3 requests).

## 5. A/B

`scripts/r30-ollbig/decide.sh` with the rows of section 1, data in `ab2/`. A first, smaller A/B of LOADALL alone is in `ab1/`. The
branch rows ran on a build of fdcac714. The final runtime differs only by the table sync of section 4.2.

**Seconds and tok/s, first runs (fresh server, no record), medians of 3:**

| model | row | first req wall s | first req prefill tok/s | first req decode tok/s | 483 prefill tok/s | 1899 prefill tok/s |
|---|---|---:|---:|---:|---:|---:|
| qwen3.5:4b | native | 0.357 | 335.9 | 202.3 | 8676 | 12630 |
| | base / base2 (A/A) | 2.275 / 2.257 | 33.9 / 34.1 | 99.0 / 99.7 | 925 / 938 | 1362 / 1345 |
| | fixoff | 2.268 | 33.9 | 99.9 | 952 | 1513 |
| | fixon | **1.368** | 60.6 | 113.0 | 973 | 1378 |
| | base_all / fixon_all | 2.144 / **1.186** | 35.9 / 72.2 | 106.6 / 119.6 | 1127 / 1136 | 6565 / 6476 |
| | old_base / old_fix | 2.969 / 2.816 | 25.4 / 26.8 | 87.3 / 91.0 | 935 / 919 | 3482 / 3536 |
| llama3.1:8b | native | 0.271 | 521.3 | 222.4 | 12401 | 13342 |
| | base / base2 | 1.485 / 1.495 | 53.4 / 53.0 | 120.3 / 119.7 | 1340 / 1352 | 4799 / 4842 |
| | fixoff | 1.496 | 52.8 | 121.9 | 1366 | 5062 |
| | fixon | **0.916** | 94.8 | 140.4 | 1407 | 5038 |
| | base_all / fixon_all | 1.412 / **0.843** | 55.5 / 102.0 | 134.4 / 157.9 | 1608 / 1545 | 9848 / 9840 |
| | old_base / old_fix | 1.867 / 1.879 | 41.7 / 41.2 | 105.1 / 106.9 | 1344 / 1399 | 4780 / 5063 |
| gemma4:e4b | native | 0.435 | 207.5 | 268.2 | 13107 | 17888 |
| | base / base2 | 2.368 / 2.383 | 31.5 / 31.4 | 105.2 / 104.9 | 1173 / 1173 | 2985 / 2977 |
| | fixoff | 2.370 | 31.4 | 108.3 | 1184 | 1140 [1117, 3060] |
| | fixon | **1.646** | 48.1 | 108.7 | 1365 | **4596** |
| | base_all / fixon_all | 2.167 / **1.472** | 32.9 / 50.8 | 167.3 / 168.0 | 1463 / **1827** | 5126 / **11178** |
| | old_base / old_fix | 2.853 / 2.868 | 26.0 / 25.7 | 92.5 / 95.0 | 1081 / 1190 | 2316 / 2854 |
| gpt-oss:20b | native | 0.657 | 120.6 | 243.3 | 13768 | 17508 |
| | base / base2 | 1.412 / 1.408 | 55.5 / 55.7 | 116.5 / 116.6 | 349 [19, 351] / 351 | 385 [66, 416] / 66 |
| | fixoff | 1.390 | 56.2 | 120.6 | 348 | 371 [62, 419] |
| | fixon | **0.804** | 109.3 | 140.4 | **3047** | **4496** |
| | base_all / fixon_all | 1.255 / **0.706** | 61.6 / 124.6 | 139.0 / 161.8 | 305 / **4763** | 379 / **7586** |
| | old_base / old_fix | 2.312 / 2.310 | 31.5 / 31.5 | 103.5 / 105.3 | 18 / 21 | 203 / 324 |

**Warm runs, gpt-oss:20b** (`ab2w/`: 10 warm prefills, then 256 decoded tokens; medians of 3):

| row | warm prefill tok/s | warm decode ms/token |
|---|---:|---:|
| native | 9091.6 [9049.5, 9148.3] | 3.935 [3.930, 3.937] |
| base | 2588.3 [2586.3, 2640.8] | 16.914 [16.907, 17.119] |
| fixon | 2977.0 [2957.6, 3002.5] | 6.419 [6.399, 6.633] |
| base_all | 5658.9 [5636.2, 5679.4] | 4.391 [4.382, 4.395] |
| fixon_all | 5660.8 [5574.0, 5670.3] | 4.394 [4.389, 4.396] |

The warm prompts are short, so neither switch changes warm work with ALL (fixon_all = base_all). Under the defaults, gpt-oss's steady decode
goes from 16.9 to 6.4 ms/token with the switches on. Before, the host-computed products of the warm prefills ran under the router's trial. This
was not profiled further.

Reading:
- **First request**, LOADALL: 2.27 -> 1.37 s on qwen, 1.49 -> 0.92 on llama, 2.37 -> 1.65 on gemma and 1.41 -> 0.80 on gpt-oss under the
  defaults; with ALL 1.19 / 0.84 / 1.47 / 0.71. That is 1.6-1.8x, against native's 0.27-0.66 s. What is left is the simulator's own front
  end (section 3) and the copies.
- **Long prompts**, LIBSPAN: gpt-oss 483 tokens 305 -> 4763 tok/s (15.6x) and 1766 tokens 379 -> 7586 (20x) with ALL. Under the defaults
  349 -> 3047 and 385 -> 4496. gemma 1899 5126 -> 11178 with ALL. qwen and llama do not change (no such call).
- **A/A**: base and base2 agree within 1% wherever the router keeps one route. Under dflt the router's CPU trial makes some long-prompt cells
  bimodal: gpt-oss 1899 is 66 or 385-416 by run in base, base2 and fixoff alike, and gemma fixoff 1899 is 1117-1140 in two rounds and 3060
  in one. That is the router (part G's ground), not either switch: fixoff, with both switches unset, has the same spread.
- **DEFAULTS=0**: LOADALL does nothing (LOAD is off). LIBSPAN still takes gpt-oss's products, 203 -> 324 tok/s at 1899 tokens. The old
  defaults' other costs dominate there.

## 6. Correctness

- **LOADALL** changes no text given to the card, by construction: results are taken only for byte-identical input with the same
  arguments (0074's Store). qwen, llama and gemma texts = native in every fixon and fixon_all round.
- **LIBSPAN** moves the products from the host's arithmetic to the card's cuBLAS. `VGPU_HOST_GPU_LIBS_VERIFY=1` on gpt-oss (ALL, LIBSPAN, 66a
  and 483a) compared each card result with the simulator's:
  - 238 calls, 96 of them cut (384 pieces);
  - worst relative error 0.0098, mean relative error of the differing elements 3.4e-6, worst absolute 0.0146, `wrong=0`.

  That is bf16 inputs with f32 sums in another order. gpt-oss's texts were already not native's in every simulator row before this patch. With
  LIBSPAN they are the card's arithmetic for these products: different words after a few tokens on 483a and 1899a (the texts are in
  `ab2/texts.txt`).
- `VGPU_HOST_GPU_VERIFY` (every launch checked) is not run on these models: too slow at this size.

## 7. Proofs

All proofs ran on the rig, on 81d6231d (the final runtime). Logs are in `proofs/`.
- **140 files**: `scripts/r28-libs2/prove.sh ~/r29 <out> base fix` gives `files=140 different=0 empty_hash_files=0 rc_nonzero_base=0
  rc_nonzero_fix=0 only_in_fix=0`. That is 16 whole programs and the 19 bench_turbo kernels, simple and turbo with no card, D2H hashes and
  counters, base 0be1d805 against this branch.
- **Unit tests**: the turbo list passes 110 of 110, including the new `test_turbo_loadall_r30`. It has 7 tests: the LOADALL switch and workers,
  the arguments against a real record, the process without and with a record (two tests), the LIBSPAN switch, gpt-oss's operand across two pool pieces,
  and a matrix with gaps plus a byte outside. The host_gpu list passes 11 of 11.
- **Stand-in suites**: all 10 pass (`scripts/r29-ergo2/checks.sh fix us`: `CHECKS fix: PASS`). New in them:
  - `run_host_gpu_stub.sh` step 101: LOADALL off, on and on without waiting; the same output and driver calls, every scan and rewrite taken
    ahead.
  - `run_host_gpu_r28_libs2_stub.sh` step 8: a cuBLAS product with B across two VMM mappings. Unset, it is refused for the operand. With
    `LIBSPAN=1`, it runs in the stand-in cuBLAS (`cublas=1/0/0`, `calls=1 regions=3 pieces=4`). The output is the mode-off output; with the
    stand-in's mark its result reaches the program, and with `LIBS_VERIFY=1` it gives `calls=1 calls_differing=0`.
- **turbo/tools/check.sh**: `turbo layer reproduces public resolved (615 files checked)`.
- `.github/workflows/turbo.yml` gains `test_turbo_loadall_r30` in its target list and `-R` regex. Step 8 runs inside the existing libs2 suite
  step.

## 8. Recommended defaults

- `VGPU_HOST_GPU_LOADALL`: **on** in 0090's list. It is 1.6-1.8x on every Ollama model's first request without a record. It costs 14 s of
  worker CPU spread over 8 threads during model load, and memory for prepared texts of modules the run never uses. With a record it changes
  nothing.
- `VGPU_HOST_GPU_LIBSPAN`: **on** in 0090's list. It is 9-20x on gpt-oss's long prompts and 2.2x on gemma's 1899-token prompt, and nothing
  else changes. It changes which arithmetic computes those products (the card's cuBLAS, verified above), as every other cuBLAS call on the
  card already does.

## 9. Not tested, and what is left

- The router's CPU trial in decode and on long prompts under dflt is part G's.
- What remains of the first request, about 0.5-0.8 s over native, is the simulator's own PTX front end on first use of each kernel
  (`load_module`, `lazy_function`, `analyze_registers`) plus copies. A parse-ahead on the same workers is the next step. It is not built here.
- The same front-end cost is what is left of qwen, llama and gemma's long-prompt gap on the first long prompt of a process.
- Other Ollama versions, other cards, multi-GPU (out of scope), and models other than these four.
- LIBSPAN on cuBLASLt calls: the cut is in `Runtime::lib_call`, so it applies to cuBLASLt calls too. That path was not exercised: these models
  made no cuBLASLt call, and the stand-in step uses cublasGemmEx only.
- Memory cost of LOADALL was not measured separately.
