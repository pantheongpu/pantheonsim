# Round 29 part C: the per-launch layers of the card path (patch 0093, `VGPU_HOST_GPU_THIN`)

DRAFT (2026-12-12): section 1 (the map, from reading the resolved tree) and section 2 (the measurement plan) are written before any rig run. No
number in this draft is new: every figure quoted is from the round 28 doc named beside it. Sections 3 on are filled in from the rig.

Branch `r29-thin`, off `origin/r28-fold-ergo` ac5e121e. Resolved tree = `turbo/tools/apply.sh engine <dest>`; file:line below are in that tree.

## 0. What the brief's numbers are today

- "5.8-7.4 ms of each 10 ms token on qwen3.5:4b" is turbo/docs/models-r28.md section 5 (r28-models), measured on the RTX PRO 6000 **before** part N's
  graph-edge fix: ggml's sm_120 graphs carried programmatic edges, `not_plain` refused them, and every `cudaGraphLaunch` ran node by node
  (`clone_graph`, `run_graph`, about 812 plain launches a token, 7-9 us each). After the fix (`learned=4 replays=116`) the same row decoded 86.6
  against 43.2 tok/s (first-request decode, 32 tokens). In part AE's later A/B on the same card (ALL + LAUNCHQ + PASSTHRU, route off,
  turbo/docs/prefill2-r28.md) decode is 148-161 tok/s against native 221: a gap of about 1.8 ms on a 4.5 ms token, not 5.8 ms on 10.
- With the graphs replaying, an Ollama decode token is 3-4 `cudaGraphLaunch`, a few plain launches, the input copies, the logits read and a stream
  synchronize (turbo/docs/lean-r28.md section 1 on the A10G: 4.0 replays and 6.4 launch-path entries a qwen3.5:4b token). So on the graph rows the
  per-launch layers (section 1, L1-L6) are paid ~6 times a token, and the graph replay (L7) and the copies and waits (L8) ~4 and ~3 times. The
  per-launch layers are paid on every node where graphs do not replay: `VGPU_HOST_GPU_GRAPH=0`, prefill on cards where llama-server launches
  plainly (the L4, turbo/docs/prefill2-r28.md), PyTorch (mini-B: 1,875 launches a token), and each new token count's first replay.
- "The 18x first-request prefill gap": 18x was the first request of a server (66 tokens in ~3.5 s against 0.19-0.26 s native,
  turbo/docs/prefill120-r28.md section 1). With 0083's bounded parse, PARSE_ONCE and PARSE1 it is 2.5 s on a first run (no LOAD record) and 0.99 s with
  LOAD's record (turbo/docs/prefill2-r28.md, RTX PRO 6000, native 0.354): 7x and 2.8x. What is left in the 0.99 s (part AA's profile with LOAD, before
  PARSE1): the simulator's own PTX front end at each module's first use (~250 ms), the driver's `cuModuleLoadData` (~172 ms), the zstd PARSE1 took
  (342 ms), the rest ~125 ms.

These are re-measured under the 0090 defaults in section 3 before anything is built.

## 1. The layers of the per-launch card path (resolved tree, 0090 defaults)

### 1a. A plain launch (`cudaLaunchKernel`) that pass-through sends

| layer | where | what it does on every launch | read by whom, for a launch the card takes |
|---|---|---|---|
| L1 shim entry | `nvidia/src/runtime_api.cpp:1946` `launch_kernel_impl` | `legacy_capture_gate`; `read_launch_env()` (:1953, one pass over the whole environment); `async_would_wait` / `async_runtime_stream` / `async_order` (stream lanes); `guard()` (API recursive mutex, trace wrapper, try); `find_kernel` (map by stub), `registered_ptx`, `module_on_current`, `current`, `resolved_function`; `ki.attrs.find` + `max_dynamic_shared`; the NULL-argument loop; `capture_active`; `announce_module_profiled`; `faults::should_fail` | the env: only the simulator's run (trace, race, steps, strict) and the async test; the lookups give `fn` (needed: its parameter sizes); the limit and NULL checks are the API's refusals (needed, but a pure function of (stub, shared bytes, device attrs)) |
| L2 marshalling | same, after the checks | `kargs`: one `std::vector<uint8_t>` per argument, `resize` + `memcpy` (0081's `ArgsLease` keeps the capacity under LEAN, off by default); `LaunchConfig` built; `s.kernel_calls.find(fn)` and `s.limits[dev]` (two maps); `nonportable_on_current`; `async_launch_eligible` (`driver_dlsym` per launch without LEAN) | the card needs only `void*` pointers to the values: the program's own `args` array is that (cuLaunchKernel copies the values at the call) |
| L3 device launch | `src/runtime/runtime.cpp:1296` `Device::launch` | `LaunchConfig` copied; `kernel_table()` (mutex + `shared_ptr` copy, for child grids); `fault_->check_lost/maybe_hang`; `hostgpu_capture()` test; `Runtime::for_device` (`r26_thread_enter`, `call_once`, mutex, `std::map` lookup); `keeps_at_once` (takes `mu`) then `check_launch` (`validate_launch` against the profile, every launch of the same shape); `r28fusion::cpu_take` (0076) | the profile check is the simulated card's refusal: a pure function of (fn, grid, block, shared, cluster, profile); kernel table: only a device-side launch |
| L4 runtime entry | `src/runtime/host_gpu.cpp:3149` `Runtime::try_launch` | `r26_keep_in_sim`; `lock_guard<GateLock>(mu)` (second take; generation bumps); `R28LaunchqEntry`; `R28ErgocardLaunch` (census); `r27_launch` (router: hash lookup, `launch_key`, `begin` with a clock read; null under ALL); `r28fold_fusion_guarded` | the router needs each unit's launches; the rest is per-launch bookkeeping |
| L5 pass-through | `src/runtime/host_gpu_r28_passthru_members.inc:131` `r28passthru_try` | `r28passthru_wanted()` (10 fields); `r28passthru_fns.find`; `home_fn_same` (key and name compared); `Shapes::has`, `same_sizes`; every 8 bytes of every argument through `host_map_possible` / `is_host_mapped`; `card_blocker`; `card_layout_generation`, `steady_now`; `cuCtxSetCurrent` (a driver call); `sync_ptx_table`; `home_params` refilled; `watchdog.arm(fn.name)` (mutex, `std::string` assignment, clock read); **`cuLaunchKernel`**; `inflight_kernel` string compare/assign; `r26_note` (a counter; a full copy of the arguments while a node-by-node replay is learned); four counters, `r27_sent` | the watchdog's name: read only when the watchdog fires; `inflight_kernel`: read only by error messages |
| L6 ordinary card path | `host_gpu.cpp:3202` `Impl::launch` (when pass-through does not take it) | history, verdict, fit, layout (`synced_layout`), backing, pushes, residency marks (`card_prepare`, `card_launched`, `update_slot` over every tracked allocation), write map | memory tracking: what the next host access and the next simulator launch need |

### 1b. A graph replay (`cudaGraphLaunch`), what an Ollama decode token is made of

| layer | where | per replay |
|---|---|---|
| L7a entry | `runtime_api.cpp:10094` `cudaGraphLaunch_body` | `dead_context`, `Learning` object, `legacy_capture_gate`, `async_order` |
| L7b plain + views | `runtime_r26_graph.inc:185` `offer` | `g_graph_mu`; `g_graph_execs.find`; `stream_capture`; two set lookups; `plain()` walks every node (`not_plain`: copy-node rule, edge rule per edge); `views()` → `r28_order` (0077's linear order, rebuilt every replay unless LEAN: a hash map of the nodes and a vector of dependencies per node) then one `NodeView` per node |
| L7c key match | `src/runtime/host_gpu_r26_graph.inc:235` `replay_on_card` | `GateLock`; `r27_graph_begin`; `r26_plans.find`; `keys_match` (`include/vgpu/host_gpu_r26_graph.hpp:79`): every node's function, shape and every argument's bytes against the plan, every replay; on a miss 0084's `r28pf2_patch` |
| L7d replay passes | `host_gpu_r26_graph.inc:68` `r26_replay` | `cuCtxSetCurrent`; `synced_layout`; fit tests; `ensure_range` per range or `ensure_mapped`; `r28passthru_copies_fit` (an `entry_of` pair per copy node); a pass over every tracked allocation (`host_chunks`, `chunk_runs`, push, `card_prepare`); constant banks; the watchdog's text built with `std::to_string` and two concatenations, twice (`arm`, `inflight_kernel`); **`cuGraphLaunch`**; a second pass over every allocation (`card_launched`, `update_slot`); `card_void_lookups`; three clock reads |

### 1c. Around the graphs, per token

The input copies (`cudaMemcpyAsync` H2D: gate write, push), the logits read (`cudaMemcpyAsync` D2H → `cudaMemcpy_body` :3424 → the gate:
`settle`, `pull_for_copy`, `cuMemcpyDtoH` into the simulator's memory, `MemoryManager::read_chunks` into the program's buffer; 0083's
PREFILL120, off by default, makes it one `cuMemcpyDtoH` into the program's buffer), and `cudaStreamSynchronize` (:7071 → `cudaDeviceSynchronize_impl`
→ settle: `cuCtxSynchronize`). Part N's profile put `MemoryManager::read_chunks` at 17 % of the stack's decode samples before the graph fix.

### 1d. Candidates (to be priced by section 3; nothing is built before it)

Each removes a whole layer for a launch already known to be card-resident; each falls back to today's path on any doubt.

- **T1, replay ticket (L7b + L7c).** An executable graph's record changes only through the shim's own entry points
  (`cudaGraphExecUpdate`, `cudaGraphExec*SetParams`, `cudaGraphNodeSetEnabled`, `cudaGraphInstantiate*`, `cudaGraphExecDestroy`: 15 exports at
  `runtime_api.cpp:9679-13224`; the driver shim's `cuGraphExec*` / `cuGraphInstantiate*` / `cuGraphExecUpdate` in `nvidia/src/driver_graph.cpp` forward to these runtime exports by name (`FORWARD`), except `exec_set_kernel` (:869), which needs its own bump). A counter bumped by each of them, and per exec the counter's value when its replay last matched its plan: equal
  counter and the same plan (not patched, not rebuilt since) means the views and the key match would give the same answer, so `plain()`, `views()`
  and `keys_match` are skipped. Part Y judged a change count unsafe late in round 28 (turbo/docs/lean-r28.md section 6); here it is the whole patch, and
  the bpftrace counts (section 2) say first whether ggml edits its execs every token (then T1 never hits and is dropped).
- **T2, a kept launch plan (L1-L4 for a plain launch).** Per (stub, device, module generation): `fn`, the device, the shared-memory limit, the
  parameter sizes, the `kernel_calls` flags, the profile check's verdict per shape, the fusion question's answer, and the `Runtime*`. A launch that
  hits the plan, is not capturing, not profiled, not traced (the env is still read: see below) and whose runtime is in pass-through's state goes from
  `launch_kernel_impl` straight to `r28passthru_try` with the program's own `args` array (no `kargs` copy), skipping `Device::launch`'s kernel table,
  fault hooks (when none is set), `for_device`, the profile check and the second lock. Under the router (not ALL) `r27_launch` stays.
- **T3, bookkeeping nobody reads (L5, L7d).** The watchdog's name and `inflight_kernel` as a pointer to the kernel's name (no string copy a launch; a
  replay's text made once per plan); counters left as they are.
- **T4, the first request on the big card.** The simulator's own PTX load of a module LOAD has recorded, done on LOAD's worker ahead of first use
  (it parses the same text). This touches part E's ground (start-up, module load): main decides who takes it.

`read_launch_env` per launch: kept unless the profile shows it matters; keeping its result needs a stamp for a changed environment, which part Y
found none for (a program's `setenv` is not seen).

## 2. The measurement that decides (scripts/r29-thin/)

Rig: g7e.2xlarge (RTX PRO 6000, sm_120, profile `nvidia/rtx-pro-6000-server`) or g6e.2xlarge (L40S, sm_89, `nvidia/l40s`), 8 vCPUs, runs pinned to
0-7, CUDA 13.0, Ollama 0.40.21 with `OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`, models qwen3.5:4b, llama3.1:8b, gemma4:e4b. Tree `base` =
ac5e121e. `setup.sh` (tools, Ollama, models), `sync.sh` (a commit to the rig by `git archive`), `build.sh` (Release, LTO off).

`decide.sh <out>`, per model and variant (native; `dflt` = nothing set, the router trained by 3 runs; `dall` = dflt + ALL=1; `dnog` = dall +
`VGPU_HOST_GPU_GRAPH=0`; `old` = `VGPU_HOST_GPU_DEFAULTS=0`, the control):

1. **timed**: `thin_oll.py` (part Y's `lean_oll.py` plus the tool choice): 20 warm prefills, one warm decode of 384 tokens: ms/token and the text.
2. **perf**: the same under `perf record --call-graph dwarf` at 1999 Hz on the runner; `layers.py` splits every stack sample to the layer of
   section 1 that owns it (innermost match), and every driver sample to the layer and API entry that called the driver; per token.
3. **counts**: the same under bpftrace (`thin_bt.py`): calls and inclusive time per token of every runtime export the program calls and every driver
   call the stack makes (how many replays, plain launches, copies, synchronizes, `cudaGraphExecUpdate` a token; the stack's time in each = inclusive
   minus the driver's).
4. **inner**: one probe pair per layer function (`thin_bt.py --internal`), 128 tokens: calls per token per layer (a ranking; the probes cost 1-3 us).
5. **first**: `scripts/r28-prefill2/pf28.py` (66a, 66b, 483a, 483a, 1899a), perf over the first request, for native, a first run (empty route
   directory) and a later run (LOAD's record present); `phases.py` and `layers.py`.

uftrace (`uft.py`): optional, for an exact call tree of one row. Ollama starts its runner itself, so the runner is started again by hand with the
command line and environment `thin_oll.py` kept, under `uftrace record --force -P <layer functions>`; read with `uftrace report -r <decode window>`.

The bar for building (to be confirmed with main): a candidate is built only if the layers it removes are at least 5 % of decode wall time on two of
the three models under the defaults (`dflt`), or 10 % on `dnog`, by the perf split, cross-checked by the counts. Part Y's lesson: about half of a
profile's upper bound came through as gain.

## 3. Results

RTX PRO 6000 Server (g7e.4xlarge, eu-central-1), Ollama 0.40.21, base = ac5e121e's code (branch commit 5efd9d98), CPUS 0-15. perf at 1999 Hz with
dwarf stacks over the decode window (384 tokens) is one run per row, not a timed A/B; the timed rows are in 3c.

### 3a. The layer that matters: the wait after every card graph that can print

qwen3.5:4b, dflt (0090 defaults, `VGPU_HOST_GPU_ROUTE_DIR=off`), decode, perf (scripts/r29-thin/layers.py), ms per token:

| | native | dflt |
|---|---|---|
| wall | 4.82 | 6.45 |
| driver (all, mostly waits for the card) | 3.34 (3.17 in the program's `cudaStreamSynchronize`) | 3.93 (3.77 inside `cudaGraphLaunch`) |
| program's own code | 2.01 | 2.06 |
| the stack's own code | - | 1.18 (L8 copies and waits 0.61, L7 graph 0.40, L6 0.07, L1 0.05) |

Every one of the 2,740 samples in `cuCtxSynchronize` (and the 229 in `settle` itself) has the same stack: `settle < r26_replay < replay_on_card < offer <
cudaGraphLaunch`. objdump of the shim: `r26_replay` has one call of `settle`, at the line `if (p.prints) settle();`. ggml's kernels reach `vprintf`
(NO_DEVICE_CODE paths for GPUs they were not built for), so every card graph of the decode is a graph that prints, and the stack waits for each
replay to end before it returns. On a card the program's next host work (the next graph's build, the token's small input copies, sampling) runs while
the card computes; here it runs after. The same rule keeps a plain launch of a printing kernel unqueued (`r26g::queue_launch` refuses `prints`;
`Impl::launch` then calls `cuCtxSynchronize`), which pass-through and the first request's node-by-node launches meet.

CUDA prints a kernel's lines at the next synchronisation point, not when the launch returns, so waiting at once is stricter than CUDA. The wait
itself (3.77 ms a token) is mostly the card's own work, which the program waits for anyway; what queuing can win is the overlap of the host's work
between graphs with the card's: at most the host time between graphs (the stack's 1.18 + the program's ~2 ms a token), at least down to native's
4.82 ms floor. Estimate, not measured: 1 to 1.6 ms of the 6.45 (15 to 25%). That is far over the agreed bar (5% of decode on 2 of 3 models under
dflt, or 10% on dnog) as a layer, so 0093 is built (section 4) and the timed A/B decides.

With the replay queued, the token's small host-to-device copies (qwen: ~3 a token, 64 KiB pushes and 64 KiB pulls in the bpftrace counts) would wait
at the gate's pull instead (settle, cuMemcpyDtoH, the simulator's write, the push before the next graph): 0093's second half queues them on the card.

### 3a2. The three models (one timed decode of 384 tokens each, not medians; perf rows one run each)

| model | native | dflt | dall | dnog | old (DEFAULTS=0) | cuCtxSynchronize samples under `r26_replay`'s print settle (dflt perf) |
|---|---|---|---|---|---|---|
| qwen3.5:4b ms/token | 4.72 | 6.37 | 6.00 | 8.35 | 6.57 | 2,740 of 2,741 |
| llama3.1:8b ms/token | 4.32 | 16.36 (perf run: ~5.4) | 5.04 | 7.62 | 16.65 | 3,249 of 3,257 |
| gemma4:e4b ms/token | 3.19 | 6.03 | 5.40 | 10.50 | 6.79 | 2,114 of 2,144 |

In the dflt perf rows the wait inside `cudaGraphLaunch` is 3.77 (qwen), 4.36 (llama) and 3.63 (gemma) ms a token: 58%, 81% and 58% of wall. gemma
also has plain launches outside its graphs: its stack's own time is 2.93 ms a token (ordinary card path 0.94, shim entry and kernel lookup 0.55,
gate 0.51, write map 0.25), which 0093 does not touch. llama3.1:8b's dflt timed run (61 tok/s) and old (60 tok/s) against its perf run (~185 tok/s)
and dall (198 tok/s) are one run each: the A/B's medians show whether the default router's policy varies run to run there (with `ROUTE_DIR=off`).
Data: `docs/thin-r29-data/decide/` (timed and perf records, layers.py and split.py outputs, the qwen bpftrace counts and inner tables).

### 3b. A trap found on the way: a trained route directory sent qwen3.5:4b's third run to the interpreter

The first decides run trained the router as the 0090 defaults do (`VGPU_HOST_GPU_ROUTE_DIR=<dir>`, three short runs before the timed one). Runs 1 and
2 decoded at 67 and 167 tok/s on the card; run 3 sat at 1,590% CPU in `Interpreter::run_warp_until_yield` (perf: the PTX interpreter, `micro_dp4a`,
`exec_ld`) for over 7 minutes of a 64-token decode before it was stopped. The route file after run 3 had a third record (`1dcc3dc09b4c2f47 18 -1 -1 0
...`) beside run 2's (`4d756aa52ddb5315 ... gate=card`). Not part C's code (0067 router / 0078); evidence kept on the rig in `~/r29/data/route-hang/`
(route dir, serve log, the native perf). The decides rows use `ROUTE_DIR=off` for dflt and old (decide.sh `DFLT_ROUTE`, `TRAIN`).


## 4. Patch 0093: `VGPU_HOST_GPU_THIN=1` (off unless set)

What it does (code: `turbo/files/include/vgpu/host_gpu_r29_thin.hpp`, `turbo/files/src/runtime/host_gpu_r29_thin{,_members}.inc`, hooks in
`turbo/patches/0093-thin.patch`):

1. A card graph whose kernels can print is not waited for after its replay (`r26_replay`), and a plain launch of a kernel that can print may be
   queued (`Impl::launch`'s `queue_launch` question no longer says no for `prints`). The driver prints the card's lines at the next synchronisation:
   a settle (the program's synchronize, an access of the simulator's to card-held memory, the process's end), which is where CUDA prints them. The
   program's own lines are still flushed before such a launch. Counted as `print_queued`.
2. A host-to-device `cudaMemcpy`/`cudaMemcpyAsync` into a range whose chunks the card holds (Card or Both, none kept or shared by round 15/25's
   write watch) is one `cuMemcpyHtoDAsync` on the card's default stream: no settle, no gate pull, no simulator write, no push before the next graph.
   A device-to-device copy within one device whose two ranges the card holds (not overlapping) is one `cuMemcpyDtoD` on that stream. The written
   chunks become Card; `inflight` is set, so the next access that needs the card's bytes waits for the copy as for a queued launch. A write map
   still to be read is no obstacle (it only turns chunks into Card). Refused (old path) in verify runs, on a dead card, with lazy pulls (MEMTRACK),
   for a sample's copy, and for any chunk the simulator alone holds. A refused or failed queued copy changes nothing (the old path follows).
3. Summary line `host_gpu_thin: on=1 writes= write_mib= copies= copy_mib= both_to_card= left_state= left_off= failed= print_queued= left_pulled= pulled_back=`.

Built on the rig (tree `dfef452c`, same code as the branch's patch). One perf run of qwen3.5:4b with the switch, same conditions as section 3a's
dflt row (`docs/thin-r29-data/thinperf/`), ms per token:

| | dflt (3a) | dflt + THIN |
|---|---|---|
| wall | 6.45 | 5.90 |
| driver inside `cudaGraphLaunch` | 3.77 | 0.08 |
| driver inside `cudaMemcpy` (the program's reads: settle at the gate, then the pull) | 0.13 | 3.43 |
| the stack's own code | 1.18 | 1.00 |
| settles / write maps read (whole run, 1,676 replays) | 2,176 / 2,176 | 678 / 620 |

The wait has moved from every graph to the program's own reads of the card's results (the logits, once a token), which is where native waits
too (its `cudaStreamSynchronize`, 3.17 ms a token). `host_gpu_thin: writes=223 copies=300 left_state=2984 print_queued=6108`: most of the token's
small writes land in chunks the simulator holds (written by the host every token, pushed with the next graph), and go the old way, which costs
no wait there.

### 4a. First timed A/B (tree dfef452c: 0093 without the pulled-back rule of 4b)

RTX PRO 6000, one build for every simulator row, `ROUTE_DIR=off`, decode 384 tokens after 20 prefill requests, 4 rounds with the order rotated, the
first not kept: medians of 3 with [min, max]. Every kept run of every variant printed the same text as dflt's (greedy) on all three models.
`docs/thin-r29-data/ab1/`.

| model | native | dflt | A/A (dflt again) | dflt + THIN | old (DEFAULTS=0) | dall | dall + THIN |
|---|---|---|---|---|---|---|---|
| qwen3.5:4b decode ms/token | 4.72 [4.69, 4.72] | 6.22 [6.19, 6.26] | 6.28 [6.18, 6.30] | **5.72** [5.72, 5.74] (-8.0%) | 6.59 [6.59, 6.60] | 6.07 [6.04, 6.08] | **5.56** [5.56, 5.56] (-8.4% vs dall) |
| qwen3.5:4b prefill tok/s | 5569 | 1733 | 1712 | 1502 | 1270 | 2336 | 2809 |
| llama3.1:8b decode ms/token | 4.33 [4.32, 4.34] | 16.40 [16.31, 18.03] | 18.00 [16.30, 18.05] | **5.59** [5.47, 5.63] (-65.9%) | 16.74 [16.74, 16.74] | 5.04 [5.02, 5.07] | **4.77** [4.76, 4.77] (-5.4% vs dall) |
| llama3.1:8b prefill tok/s | 9948 | 3554 | 3541 | 5317 | 3222 | 4830 | 5322 |
| gemma4:e4b decode ms/token | 3.20 [3.19, 3.21] | 6.07 [6.00, 6.07] | 6.10 [6.00, 6.11] | 6.42 [6.41, 6.46] (+5.9%) | 6.73 [6.68, 6.76] | 5.37 [5.31, 5.39] | **4.83** [4.83, 4.88] (-10.1% vs dall) |
| gemma4:e4b prefill tok/s | 9644 | 2438 | 2461 | 6172 | 1668 | 5252 | 6259 |

Reading it:
- The A/A control is within 1% on qwen and gemma; on llama the dflt runs themselves swing between 16.3 and 18.1 ms.
- llama3.1:8b under dflt: every dflt, A/A and old run spent 4.9 s in a 301-unit CPU trial of the default router (`host_gpu_route: cpu_units=301
  spent_s=4.91`), which reaches into the timed decode; with THIN the router's trial was 9 units (0.27 s). The -66% there is the router choosing
  differently once the card is not waited for after every graph, not the layer alone; dall (no router) gives the layer alone: -5.4%.
- qwen3.5:4b prefill under dflt: the router's prefill trial is either 16 or 250 CPU units (1723 or 1278 tok/s in dflt runs); every THIN run had the
  250-unit trial (1502 tok/s, 17% faster than the dflt run with the same trial).
- gemma4:e4b under dflt was 5.9% slower with THIN: 164 of its launches a run stay in the simulator (too small), and some read the token's inputs, which
  THIN had written on the card: each such launch pulled them back (settles 1,411 against 1,256). Section 4b's rule addresses this.

### 4b. The pulled-back rule, and the second timed A/B (tree 6829a8cd, the branch's code)

A chunk 0093 wrote on the card that a pull then brings back for the simulator (a launch the simulator runs, a read of the program's) is written
the old way from then on (`left_pulled`; the chunks are remembered by address: `r29thin_wrote`, `r29thin_back`; hook in `pull_chunks`).

Same set-up as 4a (`docs/thin-r29-data/ab2/`). Decode ms/token, median of 3 kept rounds [min, max]; prefill tok/s median; text = dflt's on
every kept run of every row (3/3 everywhere).

| model | native | dflt | A/A | dflt + THIN | old (DEFAULTS=0) | dall | dall + THIN |
|---|---|---|---|---|---|---|---|
| qwen3.5:4b decode | 4.72 [4.71, 4.72] | 6.28 [6.25, 6.30] | 6.30 [6.25, 6.31] | **5.74** [5.72, 5.77] (-8.6%) | 6.62 [6.59, 6.62] | 6.00 [6.00, 6.01] | **5.57** [5.56, 5.58] (-7.2% vs dall) |
| qwen3.5:4b prefill | 5556 | 1712 | 1699 | **2042** (+19%) | 1253 | 2345 | 2451 |
| llama3.1:8b decode | 4.32 [4.32, 4.33] | 16.40 [16.38, 16.43] | 18.02 [16.33, 18.15] | **5.63** [5.60, 5.70] (-65.7%) | 16.81 [16.79, 18.50] | 5.05 [5.04, 5.07] | **4.76** [4.76, 4.79] (-5.7% vs dall) |
| llama3.1:8b prefill | 9973 | 3424 | 3452 | **5209** (+52%) | 3134 | 4789 | 5302 |
| gemma4:e4b decode | 3.19 [3.19, 3.21] | 6.12 [6.07, 6.17] | 6.10 [6.09, 6.12] | 6.56 [6.47, 9.59] (+7.2%) | 6.80 [6.79, 6.86] | 5.39 [5.33, 5.41] | **4.89** [4.87, 4.90] (-9.3% vs dall) |
| gemma4:e4b prefill | 9653 | 2326 | 1380 | **6221** (+167%) | 1616 | 5183 | 6218 |

- Card-first (dall, no router): THIN is 5.7 to 9.3% faster in decode on all three models, and faster in prefill.
- Under the 0090 defaults the router's CPU trial differs with the switch. llama: dflt/A/A/old spend 301 units (4.9 s) in the trial, THIN 9;
  gemma: dflt 18 units, THIN 178 (340 launches in the simulator against 182), and gemma's decode is 7.2% slower; the pulled-back rule did not
  change that (gemma: 591 writes left the old way, 212 chunks pulled back). The router (0067) decides the trial from what it measures at the gate;
  THIN moves the card's waits from the graph launch to the program's reads, which is what the router sees.
- gemma's A/A prefill median (1380 against 2326) is the router's trial too: prefill numbers under dflt are bimodal on every model.

### 4c. The first request on the big card (T4)

`scripts/r28-prefill2/pf28.py`, qwen3.5:4b, requests 66a, 66b, 483a, 483a, 1899a with 8 new tokens each, an empty route directory (a first run),
perf over request 0, one run each (not medians). Wall seconds per request (`docs/thin-r29-data/first/`):

| | load s | 66a | 66b | 483a | 483a again | 1899a |
|---|---|---|---|---|---|---|
| native | 2.247 | 0.244 | 0.080 | 0.101 | 0.057 | 0.193 |
| 0090 defaults (base) | 4.127 | 2.176 | 0.231 | 0.564 | 0.105 | 1.214 |
| 0090 + THIN | 4.135 | 2.091 | 0.170 | 0.514 | 0.082 | 0.821 |

The first request is 8.9x native here, and its prefill (1,990 ms base, 1,910 ms THIN) is 86-90% module work (`phases.py`: module 1,704 and 1,721 ms):
the PTX modules loaded and compiled for the card the first time a kernel of theirs runs. THIN takes the launch part (107 to 46 ms) and the copies
(81 to 42 ms), not the module part, which is part E's subject (start-up and module load); 0093 changes no module-load code. The later requests gain
more (1899a: 1.214 to 0.821 s).

The "later run" row (route directory holding a LOAD record and route records from one earlier run) could not be measured: the run went to the
PTX interpreter at 1,500% CPU and was stopped after 7 minutes, the same trap as section 3b, with the same third record in the route file
(`1dcc3dc09b4c2f47 12 -1 -1 0 0 0 0 0 0 0 0`; `docs/thin-r29-data/first/route-hang2/`).

## 5. Proofs, the recommended default, what was not tested

Proofs (tree 6829a8cd = the branch's code but for the stub step's final check; `docs/thin-r29-data/proofs/`):
- `scripts/r28-fold/checks.sh thin2`: unit, turbo list 103 of 103 passed (with `test_turbo_thin_r29`); host_gpu list 11 of 11; the ten stand-in
  suites pass. `run_host_gpu_stub.sh` failed once on step 93's own last check (it counted `cuMemcpyDtoH` in the stand-in's call log, which does not
  log that call); the check now compares the summary's "MiB came back" (commit d2cc3298), and the suite re-run with it passes.
- `scripts/r28-libs2/prove.sh` base against thin2: 140 files, 0 different, no empty hash file, no non-zero exit (simple and turbo modes, no card).
- `turbo/tools/check.sh`: the layer reproduces public resolved (615 files).

Recommended default: **on** in 0090, with one caveat for part A. The layer is real on every model: card-first, THIN is 5.7 to 9.3% faster in decode
and faster in prefill on qwen3.5:4b, llama3.1:8b and gemma4:e4b, same text every run. Under the 0090 defaults it is faster on qwen (-8.6% decode,
+19% prefill) and llama (-65.7% decode, +52% prefill: the router's long CPU trial goes away) and gemma's prefill (+167%), but gemma's decode is
7.2% slower, because the router's CPU trial changes from 18 to 178 units. If the router cannot be made to keep gemma's trial short, keep THIN
off by default and on with `VGPU_HOST_GPU_ALL=1`.

Not tested:
- Kernels that actually print (ggml's never print on a card they were built for); the stand-in driver has no `printf`, so the deferred lines
  are tested by no suite. CUDA prints them at the next synchronisation, which is where the switch leaves them.
- The `VGPU_HOST_GPU_VERIFY=1` figure: the switch is off in a verify run (both halves refuse when `verify`), so a verify run is the old path
  and its error figure is unchanged by construction; no verify run was timed (too slow for these models, turbo/docs/models-r28.md).
- DEFAULTS=0 with THIN (the old-defaults control has no THIN row), ROUTE_DIR other than `off` (the trap of section 3b), the L40S, AMD,
  multi-device runs (the switch acts only with one simulated device), MEMTRACK on (refused there), and models other than the three.
- The first request's "later run" row (section 4c: the route trap).
