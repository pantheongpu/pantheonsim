# CUDA graphs and queued launches on the card (round 26 part E, patch 0062)

Turbo mode with a host GPU. Before this patch, every launch the card ran was waited for (one `cuCtxSynchronize`, then the round 17 write map read
back), unless several simulated devices were in use. A CUDA graph replay (llama.cpp's decode is one graph per token) ran node by node through the
runtime, so each node paid that wait. smollm2:135m made about 606 card launches and 600 waits per token, at about 68 us each.

The patch does two things:

1. **Queued launches.** With one simulated device, a launch the card runs is queued and not waited for (`r26g::queue_launch`). A kernel given mapped
   host memory is still waited for, because the program reads that memory with no gate in between. A recorded PTX kernel's write map is read once,
   at the next wait (`r26_defer_map`, `r26_read_due_map`). The marks are set only by the kernels, so one read after several launches gives the union
   of what they wrote. The card is waited for before any of these:
   - the gate's access to memory with a map due (`before_access`);
   - a simulator launch (`reset_for_simulator`);
   - a pull (`pull_for_copy`);
   - a card operation, a sample's fork, or the process's end (`settle`, as before).

   If a queued kernel asserts or traps, the error reaches the program at that wait, as `DeviceAssert` or `Trap`. `VGPU_HOST_GPU_BATCH=0` restores the
   old rule.
2. **Card graphs.** In `cudaGraphLaunch`, a graph whose nodes are all plain kernel nodes is offered to the host-GPU runtime (`r26g_rt::offer`, under
   the API lock). A plain kernel node is enabled, has no launch attributes, no programmatic edge, and is not cooperative or a cluster launch. Device
   graphs, auto-free graphs, capturing streams and runs with a profiler listening are not offered. The flow:
   - The first replay runs node by node, as before, and the card notes each launch it queued (`r26_note`).
   - If every node was such a launch, the notes are captured on a card stream into a graph (`cuStreamBeginCapture`, `cuLaunchKernel` per note,
     `cuGraphInstantiateWithFlags`).
   - A later replay with the same nodes (kernel, grid, block, dynamic shared memory, argument bytes) is one `cuGraphLaunch` on the default stream.
     Before it run: the push of what the simulator wrote since, the modules' constant banks, and nothing waited for.
   - Any other replay runs node by node and is noted again. Up to 32 card graphs are kept, least recently replayed dropped first.
   - A graph with a kernel that can print is waited for as a whole. ggml's kernels reach `vprintf` on a path for GPUs they were not built for.
   - If the driver refuses the graph launch, the card's memory is brought back, the mode goes off, and the simulator runs the replay.

   `VGPU_HOST_GPU_GRAPH=0` turns card graphs off. `VGPU_HOST_GPU_GRAPH_WHY=1` says why a graph stays node by node.

Verify switches (the round 26 rule: every card path has one):

- `VGPU_HOST_GPU_GRAPH_VERIFY=<n>`: every nth replay of a card graph is checked. The card's copy is brought back first, so the simulator holds the
  input. The card graph runs on it and its bytes are copied back. The replay then runs node by node in the simulator, whose result is the program's.
  One line per check, `host_gpu_graph_verify:`, gives:
  - bytes compared and bytes that differ;
  - words outside the default tolerance (`host_gpu_tol.hpp`) and the largest difference and relative difference, read as binary32;
  - the same read as binary16.
- `VGPU_HOST_GPU_GRAPH_VERIFY_SIDE=card`: the checked replay runs node by node on the card instead (the card graph against the card's own launches).
- `VGPU_HOST_GPU_VERIFY=1` (the per-launch verify) turns both new paths off: a verify run neither queues nor makes card graphs.
- `host_gpu_graph:` summary line (turbo): queued launches, settles, deferred maps, card graphs made, replays, nodes replayed, mismatches, and the
  verify totals.

The `host_gpu_graph:` line and the round 22 summary lines are printed at exit. Ollama's runner is killed, so for Ollama the counts below come from
`scripts/r26g/card_count.c`, which is described in section 1.

## 1. Ollama decode (the target)

Rig: g6e.4xlarge, NVIDIA L40S (sm_89, 48 GB), us-east-2. Simulated device `nvidia/a10g` (as in r25), Ollama from `~/env/ollama-bin`,
`VGPU_MEMO=0`, `GGML_CUDA_DISABLE_FUSION=1` for smollm2:135m, vCPUs 8-15 pinned. `scripts/r26g/oll_rounds.sh`, 5 alternating rounds, one fresh
server per run, a 4-token warm-up, then a raw decode of 128 tokens at temperature 0 (`scripts/r26g/oll_probe.py`). Cells are decode tok/s,
the median of 5 rounds with the lowest and highest in brackets. The variants are:

- `native`: the same Ollama on the card with no PantheonSim (the ceiling).
- `base`: the branch point `cb96636c`, with the card; `base_aa` is a second run of it, the A/A control.
- `fin`: patch 0062, at commit `5c04f87a`'s code.
- `fin_nograph`: `fin` with `VGPU_HOST_GPU_GRAPH=0`, queued launches only.
- `fin_noggmlgraph`: `fin` with `GGML_CUDA_DISABLE_GRAPHS=1`. ggml then launches node by node, so this is queued launches without any program
  graph.

| model | native | base | base_aa | fin | fin_nograph | fin_noggmlgraph | fin/base | base_aa/base | fin/native | text = native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| granite3.1-moe:1b | 549.2 (548.1 to 549.5) | 18.1 (17.9 to 18.2) | 17.9 (17.8 to 18.3) | 313.5 (296.2 to 315.5) | 41.0 (40.7 to 41.2) | 41.6 (40.6 to 41.9) | 17.34x | 0.99x | 0.57x | native:yes base:one text base_aa:one text fin:one text fin_nograph:one text fin_noggmlgraph:one text |
| smollm2:latest | 296.1 (295.8 to 296.6) | 21.7 (21.5 to 21.8) | 21.9 (21.7 to 21.9) | 243.3 (241.4 to 244.3) | 50.4 (50.1 to 50.8) | 50.8 (50.1 to 51.2) | 11.20x | 1.01x | 0.82x | native:yes base:yes base_aa:yes fin:yes fin_nograph:yes fin_noggmlgraph:yes |
| smollm2:135m | 663.1 (658.4 to 664.7) | 23.3 (22.7 to 23.4) | 23.2 (23.0 to 23.3) | 375.4 (360.4 to 384.7) | 46.6 (46.1 to 46.8) | 47.7 (47.4 to 48.6) | 16.13x | 1.00x | 0.57x | native:yes base:yes base_aa:yes fin:yes fin_nograph:yes fin_noggmlgraph:yes |

Every run of every variant gives one text per model. For smollm2:135m and smollm2:latest it is the native text. For granite, every simulated
variant (base and fin alike) gives one text that departs from the native one at the 4th token. Both `base` and `fin` give exactly the native text
when the simulated device is `nvidia/l40s`, the card's own profile (`ollama/granite-l40s-profile.jsonl`: fin 317.9 tok/s, base 18.0). So the
difference comes from the a10g profile (ggml picks kernels for sm_86), not from the card path.

### Launches per token

`scripts/r26g/card_count.c` is given to the mode as its driver (`VGPU_HOST_GPU_LIBCUDA`) and counts the calls the mode makes to the real driver.
The counts below cover the whole decode request (its prefill of 8 to 9 tokens, the learning replay and 128 decode tokens), divided by 128. One run
each (`ollama/counts.jsonl`).

| model | variant | tok/s | cuLaunchKernel | cuGraphLaunch | cuCtxSynchronize | cuMemcpyDtoH | cuMemcpyHtoD |
|---|---|---:|---:|---:|---:|---:|---:|
| granite3.1-moe:1b | base | 18.2 | 658.4 | 0.00 | 658.4 | 1319.7 | 3.24 |
| granite3.1-moe:1b | fin | 315.1 | 7.5 | 0.99 | 4.0 | 10.9 | 3.24 |
| granite3.1-moe:1b | fin_nograph | 40.1 | 658.4 | 0.00 | 51.6 | 106.2 | 3.24 |
| granite3.1-moe:1b | fin_noggmlgraph | 41.4 | 658.4 | 0.00 | 51.6 | 106.2 | 3.24 |
| smollm2:latest | base | 21.6 | 463.9 | 0.00 | 463.9 | 930.8 | 3.69 |
| smollm2:latest | fin | 240.9 | 4.5 | 0.99 | 1.4 | 5.8 | 3.69 |
| smollm2:latest | fin_nograph | 49.7 | 463.9 | 0.00 | 49.0 | 101.0 | 3.69 |
| smollm2:latest | fin_noggmlgraph | 50.0 | 463.9 | 0.00 | 49.0 | 101.0 | 3.69 |
| smollm2:135m | base | 23.1 | 606.0 | 0.00 | 606.0 | 1216.0 | 3.78 |
| smollm2:135m | fin | 376.0 | 4.7 | 0.99 | 1.5 | 7.0 | 3.78 |
| smollm2:135m | fin_nograph | 46.6 | 606.0 | 0.00 | 61.0 | 126.0 | 3.78 |
| smollm2:135m | fin_noggmlgraph | 48.0 | 606.0 | 0.00 | 61.0 | 126.0 | 3.78 |

Before the patch, every card launch was waited for and read back twice (the write map and its spans): 606 launches, 606 waits and 1,216 DtoH a
token on smollm2:135m. With card graphs, a token is one graph launch, about 1.5 waits and 7 DtoH. Queued launches alone (GRAPH=0) keep the 606
launches but cut the waits to 61 a token. The kernels that can print (ggml's `flash_attn_ext_vec`, 30 a token) are still waited for one by one, so
queued launches alone give only 2.0x to 2.3x. The graph is what gives 11x to 17x.

What is left against native (fin/native 0.57x on granite and 135m, 0.82x on smollm2:latest) was not split. Part A's nsys split (RTX PRO 6000)
puts most of the old per-launch time in host-GPU bookkeeping: `read_wmap`, `Residency::card_prepare` and tree walks. A card-graph replay pays
these once a replay, not once a node: one walk over the allocations for the push, one `card_prepare` each, and one map read at the next wait.

### Measured error (VGPU_HOST_GPU_GRAPH_VERIFY)

`VGPU_HOST_GPU_GRAPH_VERIFY=4` or `8`, one run per model, the whole simulated memory compared after a replay (`host_gpu_graph_verify:` lines):

- **Against the simulator:**
  - smollm2:latest: 0 bytes differ out of 2.36 GB, every check.
  - smollm2:135m: about 150,000 bytes of 472 MB differ in each check.
  - granite: about 250,000 bytes of 1.65 GB differ in each check.

  In granite the differences sit at a 2 MiB stride, about 600 bytes each: the KV cache rows the token writes (binary16). The tolerance reading
  is per 4-byte word as binary32, so for binary16 data its "largest relative difference" is meaningless (granite: 1e78). The binary16 reading
  over all memory mixes binary32 data and gives a relative 2. Neither number is a model-level error. The model-level check is the text: same as
  `base`, and the native text wherever the profile matches.
- **Against the card node by node (`VGPU_HOST_GPU_GRAPH_VERIFY_SIDE=card`):**
  - granite and smollm2:latest: 0 bytes differ, every check. The card graph gives the bits of the card's own launches.
  - smollm2:135m: differences, because in the checked replay the policy kept about 10 kernels of each layer in the simulator (the card was not
    "ahead" after the reset; `stays in the simulator: policy` lines). So that comparison is card graph against card plus simulator, not
    card against card.

## 2. The card table rows

`scripts/r18/table_runs.sh` with `scripts/r26g/vars-r26.sh` (the r25 set: `host` and `host_again` = turbo on the host alone with `fin`, the A/A
control; `card_before` = `base` with the card; `card_after` = `fin` with the card; `simple` = simple mode with `fin`). These are the rows of r25's
re-run plus moe-cublas, swa-4096, bench_fp4-gemv and fp4x-4, 5 alternating rounds, vCPUs 0-15 (`table/`):

| workload | metric | card_after | card_before | host | host_again | simple | card_after/host | card_before/host | card_after/card_before | host_again/host |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bench_fp4-gemv | kernel_s | 0.061 (0.06 to 0.062) | 0.061 (0.06 to 0.061) | 0.056 (0.056 to 0.057) | 0.057 (0.056 to 0.057) | 3.583 (3.579 to 3.595) | 0.92x | 0.92x | 1.00x | 0.98x |
| fp4x-4 | kernel_s | 0.08078 (0.08037 to 0.08124) | 0.08045 (0.08009 to 0.08124) | 0.08091 (0.08079 to 0.0811) | 0.08083 (0.08015 to 0.08134) | 3.594 (3.589 to 3.602) | 1.00x | 1.01x | 1.00x | 1.00x |
| mini-A | decode_tps | 22.25 (22.09 to 22.62) | 21.92 (21.75 to 22.34) | 23.12 (23 to 23.86) | 23.08 (22.82 to 23.75) | 12.37 (12.25 to 12.61) | 0.96x | 0.95x | 1.02x | 1.00x |
| mini-A | prefill_tps | 64.46 (64.22 to 64.62) | 64.15 (63.54 to 64.26) | 60.82 (60.55 to 61.06) | 60.75 (60.46 to 60.95) | 32.06 (32.01 to 32.1) | 1.06x | 1.05x | 1.00x | 1.00x |
| mini-B | decode_tps | 9.728 (9.562 to 9.838) | 9.648 (9.468 to 9.733) | 10.36 (10.31 to 10.44) | 10.28 (10.08 to 10.48) | 3.972 (3.917 to 4.014) | 0.94x | 0.93x | 1.01x | 0.99x |
| mini-B | prefill_tps | 70.45 (70.3 to 70.61) | 70.12 (69.99 to 70.35) | 57.4 (56.81 to 57.43) | 57.37 (57.2 to 57.8) | 21.96 (21.78 to 22.05) | 1.23x | 1.22x | 1.00x | 1.00x |
| mini-h1024-decode | decode_tps | 32.76 (32.39 to 33.17) | 32.65 (32.42 to 33.2) | 33.76 (33.53 to 34.22) | 34.33 (33.69 to 34.83) | 17.35 (17.09 to 17.4) | 0.97x | 0.97x | 1.00x | 1.02x |
| mini-h1024-decode | prefill_tps | 37.84 (37.46 to 38.13) | 37.54 (37.52 to 37.73) | 37.69 (37.58 to 37.76) | 37.81 (37.54 to 37.89) | 18.72 (18.68 to 18.83) | 1.00x | 1.00x | 1.01x | 1.00x |
| mini-h1024-p256 | decode_tps | 19.09 (19.05 to 19.23) | 18.92 (18.8 to 19.06) | 19.86 (19.68 to 20.02) | 19.91 (19.68 to 20.01) | 11.78 (11.62 to 11.93) | 0.96x | 0.95x | 1.01x | 1.00x |
| mini-h1024-p256 | prefill_tps | 204.1 (202.5 to 205.1) | 203.8 (202 to 204.4) | 197.2 (196.7 to 197.9) | 197.5 (195.8 to 197.6) | 90.91 (90.76 to 91.15) | 1.03x | 1.03x | 1.00x | 1.00x |
| mini-h4096-p256 | decode_tps | 10.44 (10.25 to 10.59) | 10.46 (10.35 to 10.57) | 8.44 (8.417 to 8.541) | 8.46 (8.409 to 8.561) | 2.189 (2.16 to 2.195) | 1.24x | 1.24x | 1.00x | 1.00x |
| mini-h4096-p256 | prefill_tps | 100.2 (99.07 to 100.5) | 99.9 (99.59 to 100.2) | 77.01 (76.84 to 77.27) | 76.77 (76.65 to 76.98) | 13.23 (12.63 to 13.35) | 1.30x | 1.30x | 1.00x | 1.00x |
| mini-h8192-p256 | decode_tps | 6.227 (6.192 to 6.249) | 6.239 (6.139 to 6.283) | 4.161 (4.117 to 4.171) | 4.169 (4.132 to 4.191) |  | 1.50x | 1.50x | 1.00x | 1.00x |
| mini-h8192-p256 | prefill_tps | 47.76 (47.67 to 47.85) | 47.72 (47.65 to 47.75) | 36.85 (36.84 to 36.88) | 36.87 (36.75 to 36.89) |  | 1.30x | 1.29x | 1.00x | 1.00x |
| moe-cublas-grouped | kernel_loop_s | 0.1096 (0.1091 to 0.1105) | 0.11 (0.1096 to 0.1109) | 0.1091 (0.1086 to 0.1095) | 0.1096 (0.109 to 0.11) | 2.12 (2.105 to 2.143) | 1.00x | 0.99x | 1.00x | 1.00x |
| moe-cublas | kernel_loop_s | 0.1126 (0.1122 to 0.1132) | 0.1128 (0.1122 to 0.1139) | 0.1118 (0.1115 to 0.1123) | 0.112 (0.1116 to 0.114) | 2.137 (2.114 to 2.151) | 0.99x | 0.99x | 1.00x | 1.00x |
| swa-4096 | total_s | 0.0214 (0.0212 to 0.0215) | 0.0214 (0.0214 to 0.0216) | 0.087 (0.0861 to 0.0875) | 0.0868 (0.0864 to 0.0883) | 4.736 (4.717 to 4.805) | 4.07x | 4.07x | 1.00x | 1.00x |

card_after/card_before is 1.00x to 1.02x on every row. These programs use no CUDA graph. Queued launches are not visible in them, because their
card launches are few and each is followed by a read or a simulator launch.

Outputs: mini-Ergo's output hash is the same for `card_after` and `card_before` on every mini row, except in some runs of mini-h1024-p256 and
mini-h4096-p256. There `card_after` gave a second hash in 2 of 5 runs and 1 of 5 runs. A second run of 8 pairs (`nondeterminism/`) gave:

- mini-h1024-p256: card_before 8 of 8 `01a35393`; card_after 5 `01a35393` and 3 `7e81045c`; card_after with `VGPU_HOST_GPU_BATCH=0` 7 and 1.
- mini-h4096-p256: card_before 8 of 8 `29464f82`; card_after 8 of 8; card_after with BATCH=0 7 `29464f82` and 1 `1e089047`.

The second hash also appears with the batch off, where the card path is the one before the patch. In r25, `base` itself gave both h1024 hashes
(`card-rows-r25.md` section 5). This is the card's run-to-run nondeterminism, not something the queue adds. 8 pairs do not prove that.

## 3. Proofs

Simple mode and turbo without a card keep their bits. `scripts/r18/prove36.sh` (`scripts/r6prove/prove.sh`: 16 whole programs and the 19
`bench_turbo` kernels, each in simple and turbo, through the shims, no card) on `base` (`final`) and `fin`, every D2H hash and counter file
compared:

    RESULT final against fin: files=140 different=0 empty_hash_files=0 rc_nonzero_final=0 rc_nonzero_fin=0

The CPU host paths are not touched by the patch. Exact mode is unchanged: `queue_launch` needs turbo, and `graphs_wanted` needs turbo.
`run_host_gpu_graph.sh` checks that exact mode's output is the mode-off output and that it makes no card graph.

## 4. Tests

- `tests/unit/test_turbo_card_graph_r26.cpp` (8 tests; wired into `turbo.yml`'s target list and ctest list): node keys, learning, queue
  decisions, switches, the plan table, the binary16 reading. 8/8 on the rig.
- `e2e_host_gpu_graph_stub` (stand-in driver, any machine; `host_gpu_graph.cu`): card graphs made from the second replay on (14 graph launches,
  2 graphs); `GRAPH=0` and `BATCH=0` make none; a refused graph launch gives the mode-off output; exact mode makes none. PASS on the rig.
- `e2e_host_gpu_graph` (a card): int lines are the mode-off lines; at least 10 card-graph replays; the float sum within 1e-5; graph verify
  against the simulator within tolerance; against the card 0 bytes different; `GRAPH=0 BATCH=0` makes none; exact mode byte for byte.
  PASS on the L40S (`VGPU_HOST_GPU_TEST_PROFILE=nvidia/l40s`).
- `e2e_host_gpu_multi_stub` now expects one device's launches to be queued (and each waited for with `BATCH=0`). PASS. `e2e_host_gpu_stub`,
  `e2e_host_gpu_alt_stub` and `e2e_host_gpu_vmm_stub`: PASS.

## 5. Not tested, or not done

- Qwen4-35B-A3B-FP8 generate(): not run (the model is not on the rig and was not downloaded).
- PyTorch CUDA graphs were not measured. No workload of the table uses them, and the runtime hook is the same `cudaGraphLaunch`.
- Graph nodes other than kernels (copies, fills, host nodes) keep the whole graph node by node. ggml's decode graphs have none.
- `e2e_host_gpu` (the big card test) and `scripts/r18/checks.sh` were not run on this build.
- What is left against native was not split (no nsys run).
- Only on sm_89 (L40S); the RTX PRO 6000 of part A was not used.
