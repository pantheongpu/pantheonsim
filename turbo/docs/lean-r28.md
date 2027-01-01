# What the stack still spends per card launch (round 28 part Y, patch 0081, `VGPU_HOST_GPU_LEAN`)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Switch: `VGPU_HOST_GPU_LEAN=1`. Off by default. It acts only with `VGPU_HOST_GPU_PASSTHRU=1` (0077) set, and was measured with
`VGPU_HOST_GPU_LAUNCHQ=1` (0071) and `VGPU_HOST_GPU_ALL=1` as well.

Result in one paragraph: the patch gives decode x1.035 (qwen3.5:4b), x1.047 (granite3.1-moe:1b) and x1.056 (smollm2:135m) on the Ollama
rows, nothing measurable on mini-B (x1.019, inside the control's spread) and x1.038 on mini-A with overlapping ranges. Same text and same
ids as without the switch in every run. That is under the 10 % the brief set as the bar for building: the decides profile's sum for the
graph rows was 6.9 to 11.4 % of decode as an upper bound, and what could be removed with the same bits was about half of it. The patch is
small (no hunk in `host_gpu.cpp`) and is offered as it is; the larger remainder is named in section 6.

Everything here was measured on one rig: g5.4xlarge, NVIDIA A10G 24 GB (sm_86), 16 vCPUs (runs pinned to 0-7), us-east-1, CUDA 13.0
toolkit, Ollama 0.40.21 (qwen3.5:4b, granite3.1-moe:1b) and Ollama 0.21.0 (smollm2:135m). Numbers from other rigs are not comparable.
Trees: `lean` = b24a0c87 (r28-passthru 0dea017f + r28-base ad88f02f, no 0081) for the decides profile; `fin` = e8a95519 (the same + 0081)
for the A/B; `fin2` = 4224672e (0081 with one include moved and one more unit case; no other code change) for the final proofs and the
verify runs; `foldy` = origin/r28-fold 492b1ced + 0081 for the fusion check.

## 1. The measurement that decided

Method: `scripts/r28-lean/decide.sh`. One warm decode per cell under `perf record --call-graph dwarf` at 1999 Hz (384 tokens; mini-B 32),
each sample given to the stack, the driver or the program as part U's `split.py` does, and the stack's samples to a category
(`lean_split.py`); launches per token from the difference of the exit counters between two decode lengths (`counts.py`). A profile, one
run per cell, not a timed A/B. `pt` = ALL + LAUNCHQ + PASSTHRU; `ptnog` = `pt` with `VGPU_HOST_GPU_GRAPH=0` (every graph node a plain
launch). Data `docs/lean-r28-data/decide/` (`verdict.md` has every category).

| row | native ms/token | pt ms/token | this stack's CPU, ms/token | stack's share of pt | per token |
|---|---:|---:|---:|---:|---|
| qwen3.5:4b decode | 10.34 | 12.21 | 1.44 | 11.8 % | 4.0 graph replays, 6.4 launch-path entries (822 kernels in the graphs) |
| granite3.1-moe:1b decode | 2.41 | 3.24 | 0.56 | 17.1 % | 3.0 replays, 4.9 entries (631 kernels) |
| smollm2:135m decode | 1.83 | 2.31 | 0.32 | 13.8 % | counters not captured |
| mini-B decode | 38.2 | 59.6 | 19.3 | 32.4 % | 1,875 launches |
| qwen3.5:4b ptnog | - | 17.87 | 6.11 | 34.2 % | 822 launches |
| granite3.1-moe:1b ptnog | - | 8.49 | 4.18 | 49.3 % | 631 launches |
| smollm2:135m ptnog | - | 6.37 | 3.69 | 58.0 % | - |

So on this A10G the Ollama graphs do replay, and a decode token is 3 to 4 `cudaGraphLaunch` calls, not 800 launches: the per-launch
candidates (appendix A) matter only on mini-Ergo and on rows whose graphs do not replay.

Where the stack's time was, as share of the row's decode wall time:

| what | qwen3.5:4b | granite | smollm2:135m | mini-B |
|---|---:|---:|---:|---:|
| graph: order and views rebuilt every replay (`r28_order`, `views`) | 3.0 % | 5.0 % | 5.0 % | - |
| graph: key match over every argument byte (`keys_match`) | 3.1 % | 4.1 % | 3.7 % | - |
| graph: replay passes (`r26_replay`, `ensure_range`) | 0.8 % | 2.3 % | 0.5 % | 0.2 % |
| shim launch entry (lookups, argument copies, limits) | 0.2 % | 0.5 % | 0.6 % | 7.1 % |
| other shim code | 0.4 % | 0.3 % | 0.0 % | 5.1 % |
| device launch (`kernel_table`, `check_launch`, `for_device`) | 0.0 % | 0.1 % | 0.2 % | 2.6 % |
| pass-through's own checks (`r28passthru_try`) | 0.0 % | 0.0 % | 0.0 % | 2.3 % |
| ordinary launch path (launches the state did not take) | 0.1 % | 0.2 % | 0.0 % | 2.3 % |
| environment reads (`read_launch_env`, `getenv`) | 0.1 % | 0.2 % | 0.1 % | 2.2 % |
| async test (`dlsym` per launch, stream table) | 0.0 % | 0.0 % | 0.0 % | 1.9 % |
| `try_launch` lock and counters | 0.0 % | 0.1 % | 0.0 % | 0.9 % |
| watchdog | 0.0 % | 0.0 % | 0.0 % | 0.3 % |
| held products (3.6 %), pulls and pushes (2.0 %) on mini-B: parts O's and P's ground | | | | |

Inside `cudaLaunchKernel` on mini-B the stack took 5.4 us a launch and the driver 4.2 us. Of mini-B's 2.2 % of environment reads, 1.66 %
was the driver shim's `VGPU_TRACE` `getenv` in `trace_level()`, reached through PyTorch's `cuDevicePrimaryCtxGetState` calls.

Thrown out by the profile (expected in the plan, not there): `cuCtxSetCurrent` per launch (109 ns a call), the watchdog's arm (0.3 %), the
counters, `r26_note`. `sass::unsupported` through `registered_ptx` was one-time work.

Against the bar (10 % of decode on two rows): the three graph items sum to 6.9 % (qwen), 11.4 % (granite) and 9.2 % (smollm2:135m), as
upper bounds: only granite reaches 10 %, and the key match and the passes cannot be removed whole with the same bits (section 6). This
was reported to main with the estimate that the real gain would be smaller (granite 7 to 9 %, mini-B 3 to 4 %); the patch was built
because the items were few and small. The measured gain is smaller again (section 3).

## 2. What the patch does

Everything is behind `r28lean::lean_env_on()` (both `VGPU_HOST_GPU_LEAN` and `VGPU_HOST_GPU_PASSTHRU` set, read once a process). With the
switch off no line of the old paths changes. The decisions are in `include/vgpu/host_gpu_r28_lean.hpp` (no driver, unit tested).

1. The order of a graph's nodes is kept between replays (`nvidia/src/runtime_r26_graph.inc`, `r28_order`). 0077 computes the order in
   linear time, but again for every replay, with a hash map of the nodes and a vector of dependencies per node. Under LEAN the order is kept
   per graph with a signature: every node's address, its dependency count and its dependencies' addresses, in the graph's own sequence.
   The signature is rebuilt and compared at every replay, so any edit of the nodes or edges misses and the order is computed again. The
   order depends on nothing else. At most 32 graphs are kept; the table is cleared when full. Only the order is kept: the node views (function, shape, argument bytes) are
   read from the graph at every replay as before.
2. The key match compares 4- and 8-byte arguments inline (`NodeKey::matches`, `bytes_equal`) instead of one `memcmp` call an argument.
   Every byte of every argument is still compared at every replay, and a copy node's addresses too: what makes a replay the card graph or
   not is decided exactly as before.
3. A launch's argument vectors are a per-thread buffer that keeps its capacity (`ArgsLease` in `launch_kernel_impl`), instead of n + 1
   heap allocations and frees a launch. A nested launch on the same thread gets vectors of its own.
4. The async test's `driver_dlsym("vgpu_driver_has_managed_v1")` answer is kept while the loader's counts of loaded and unloaded objects
   stand (`dl_iterate_phdr`'s `dlpi_adds` / `dlpi_subs`), instead of a `dlsym` per launch on a stream the program made.
5. The driver shim's `trace_level()` reads `VGPU_TRACE` once a process. Caveat: a program that sets `VGPU_TRACE` after its first driver
   call is not traced with LEAN on. This is the one item that is not provably the same in every program; it changes no launch and no data.

An exit line when not quiet: `host_gpu_lean: on=1 order_hits=.. order_misses=.. arg_leases=.. arg_own=.. sym_kept=.. sym_lookups=..`.

Not in the patch, though the brief and main's fold note name them: there is no path that skips `Impl::launch`, no kept `check_launch`
verdict, and no "unchanged graph skips the key match". No hunk in `src/runtime/host_gpu.cpp`.

Files: `turbo/patches/0081-lean.patch` (hunks in `include/vgpu/host_gpu_r26_graph.hpp`, `nvidia/src/runtime_r26_graph.inc`,
`nvidia/src/runtime_api.cpp`, `nvidia/src/driver_api.cpp`, `nvidia/tests/e2e/run_host_gpu_graph_stub.sh` step 7),
`turbo/files/include/vgpu/host_gpu_r28_lean.hpp`, `turbo/files/tests/unit/test_turbo_lean_r28.cpp` (in `turbo.yml`'s target and `-R` lists).
The patch applies on r28-passthru and, unchanged, on origin/r28-fold 492b1ced (after 0072 to 0080).

## 3. The A/B

`scripts/r28-lean/ab.sh`, tree `fin` (e8a95519): one process a run, vCPUs 0-7, 5 alternating rounds after one not kept, the order rotated
and reversed round by round, `VGPU_HOST_GPU_ROUTE_DIR=off`, `OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`, every variant from one build.
`pt` = ALL + LAUNCHQ + PASSTHRU; `pt again` is the same variant a second time (the A/A control); `lean` = `pt` + LEAN. Ollama: 20 warm
prefills and one warm decode of 256 tokens; smollm2:135m with `GGML_CUDA_DISABLE_FUSION=1`. Median (range), tok/s. Data
`docs/lean-r28-data/ab/` (`table.md` is `table.py`'s output).

| row | native decode | pt decode | pt again | lean decode | lean / pt | A/A |
|---|---:|---:|---:|---:|---:|---:|
| qwen3.5:4b | 98.0 (97.9-98.2) | 84.4 (84.2-84.8) | 84.8 (84.0-84.8) | 87.3 (86.9-87.6) | x1.035 | x1.005 |
| granite3.1-moe:1b | 421 (421-424) | 311 (309-313) | 312 (309-313) | 326 (326-327) | x1.047 | x1.002 |
| smollm2:135m | 547 (546-547) | 440 (439-442) | 440 (435-440) | 465 (462-466) | x1.056 | x0.999 |
| mini-B (`--prompt 128 --new 32`) | 27.4 (27.3-27.7) | 17.3 (17.2-18.0) | 17.4 (17.0-18.2) | 17.6 (17.5-18.1) | x1.019 | x1.009 |
| mini-A (`--new 16`) | 39.2 (38.4-41.5) | 25.4 (25.2-26.2) | 25.1 (24.9-25.4) | 26.4 (25.7-27.1) | x1.038 | x0.988 |

In ms per token (from the medians): qwen3.5:4b 11.85 -> 11.45 (native 10.20), granite 3.21 -> 3.07 (native 2.37), smollm2:135m
2.27 -> 2.15 (native 1.83). The three Ollama gains are outside the ranges of both `pt` runs; mini-B's is not (ranges overlap: no
measured gain); mini-A's ranges overlap by a little.

| row | pt prefill | lean prefill | lean / pt | A/A | pt wall s | lean wall s |
|---|---:|---:|---:|---:|---:|---:|
| qwen3.5:4b | 1430 (1426-1445) | 1459 (1453-1464) | x1.021 | x1.010 | 32.6 | 32.5 |
| granite3.1-moe:1b | 4973 (4935-5019) | 5022 (5009-5058) | x1.010 | x1.004 | 18.9 | 18.9 |
| smollm2:135m | 6162 (6154-6168) | 6172 (6164-6179) | x1.001 | x1.000 | 9.63 | 9.64 |
| mini-B | 84.2 (84.1-84.8) | 84.2 (83.3-84.8) | x0.999 | x0.998 | 8.10 | 8.08 |
| mini-A | 43.6 (43.4-43.8) | 43.5 (43.1-43.7) | x0.996 | x0.999 | 4.63 | 4.62 |

Prefill and whole-run wall time: no change (qwen3.5:4b's prefill x1.021 against a control of x1.010).

With `VGPU_HOST_GPU_GRAPH=0` (every graph node a plain launch; a stand-in on this card for a row whose graphs do not replay):

| row | pt decode | lean decode | lean / pt |
|---|---:|---:|---:|
| qwen3.5:4b | 57.6 (57.1-58.1) | 58.3 (56.9-58.4) | x1.011, ranges overlap |
| granite3.1-moe:1b | 122 (120-122) | 126 (124-127) | x1.033 |
| smollm2:135m | 161 (159-163) | 170 (168-172) | x1.059 |

(No A/A control was run for the GRAPH=0 pair.)

Output: every variant of every row printed one text (Ollama, temperature 0, seed 1) or one sha of ids (mini-Ergo) in all its runs, and
`lean` printed `pt`'s. Counters of one lean run: qwen3.5:4b `order_hits=1160 order_misses=24 arg_leases=22800 arg_own=0 sym_kept=13706
sym_lookups=1`; granite `order_hits=774 order_misses=9 arg_leases=22031 sym_kept=11003 sym_lookups=1`.

Where the gain came from (granite, one profile with LEAN on, `docs/lean-r28-data/after/`): order and views 0.163 -> 0.020 ms/token; key
match 0.132 -> 0.106 ms/token (the inline compare removed little: the time is in walking several hundred argument vectors, not in the
calls); replay passes unchanged (0.076). The stack's CPU 0.556 -> 0.396 ms/token; the A/B's 3.21 -> 3.07 ms agrees with it.

## 4. Proofs, and the fold's fusion guard

On the final tree `fin2` (4224672e), `docs/lean-r28-data/proofs/step0-fin2/checks.out`:

* Simple and exact mode keep their bits: the 140-file proof against the round's base build, `files=140 different=0 empty_hash_files=0
  rc_nonzero_base=0 rc_nonzero_fin2=0`.
* Unit tests: 83 of 83 pass, `test_turbo_lean_r28` among them (10 tests: the switch needs pass-through; a kept order is given only for the
  same signature and is the computed one; the memo is bounded; the inline compare equals `memcmp`; the argument buffer with a nested launch;
  the kept `dlsym` answer only while the loader's counts stand; the exit line; and the card graph with a guarded node whose operand moved:
  order kept, key match fails).
* Stand-in driver: `run_host_gpu_stub.sh`, `run_host_gpu_multi_stub.sh`, `run_host_gpu_graph_stub.sh` (step 7 runs it with LEAN on),
  `run_host_gpu_alt_stub.sh`, `run_host_gpu_vmm_stub.sh`, `run_host_gpu_warm_exit_stub.sh`: all pass (status 0).
* `turbo/tools/check.sh`: "turbo layer reproduces public resolved (615 files checked)".
* The same set passed on `fin` (e8a95519), the A/B's tree (`proofs/checks-e8a95519.out`).

On the fold's tree with 0081 (`foldy`, origin/r28-fold 492b1ced + 0081): `test_turbo_lean_r28` 10 of 10 (`proofs/foldy-unit2.log`; the
chain's first call used a wrong path, `proofs/foldy-checks.out`, and was run again by hand) and `run_host_gpu_graph_stub.sh` passes. The
fusion check the fold asked for (`scripts/r28-lean/fusion.sh`, data `fusion/`): smollm2:135m on Ollama 0.21 with ggml-cuda's fusion on,
`VGPU_HOST_GPU_FUSION=1` (0076's guard), ALL + LAUNCHQ + PASSTHRU, 3 runs without LEAN and 3 with it, alternating:

| variant | decode tok/s, 3 runs | texts |
|---|---|---|
| native | 632 (one run) | its own text |
| fusion guard, LEAN off | 511.2 / 511.7 / 513.4 | one text in 3 runs |
| fusion guard, LEAN on | 534.7 / 535.1 / 535.2 | one text in 3 runs, the same as LEAN off |

No error in any run. LEAN on is x1.045 on this row (a 3-run check, not a timed A/B). The text with the fusion guard is not native's (as
without LEAN; that is 0076's to answer, not this patch's).

## 5. Verify: the card's error with LEAN off and on

`scripts/r28-lean/after.sh` on `fin2`, data `docs/lean-r28-data/after/`. Every launch also run by the simulator and compared
(`VGPU_HOST_GPU_VERIFY=1`), once without LEAN and once with it. In a verify run pass-through's state is not entered (`in_state=0`), but the
lean items are read from the environment and are in force. Ollama with part U's `verify_oll.sh` (load, a decode, a warm prefill, a warm
decode; smollm2:135m with `GGML_CUDA_DISABLE_FUSION=1`); mini-Ergo short (`--prompt 16 --new 2`) with `ab26.py`.

| row | LEAN | launches compared | words compared | words different | outside tolerance | largest difference (abs / rel) | output |
|---|---|---:|---:|---:|---:|---|---|
| granite3.1-moe:1b | off | 9,229 | 3,658,891,353,685 | 0 | 0 | 0 / 0 | one text |
| granite3.1-moe:1b | on | 9,229 | 3,658,891,353,685 | 0 | 0 | 0 / 0 | the same text as off |
| smollm2:135m | off | 10,449 | 1,241,888,781,299 | 5,492,658 | 2,991,145 | 0.0581 / 1035 (`mul_mat_vec_f`) | one text |
| smollm2:135m | on | 10,449 | 1,241,888,781,299 | 5,492,658 | 2,991,145 | 0.0581 / 1035 (`mul_mat_vec_f`) | the same text as off |
| mini-B | off | 5,985 | 1,013,801,705,060 | 10,201 | 0 | 3.8e-6 / 2.7e-7 | sha c4289fdf63318d73 |
| mini-B | on | 5,985 | 1,013,801,705,060 | 10,201 | 0 | 3.8e-6 / 2.7e-7 | sha c4289fdf63318d73 |
| mini-A | off | 3,891 | 126,457,169,414 | 3,549 | 0 | 3.8e-6 / 2.5e-7 | sha 8916cf70a5551353 |
| mini-A | on | 3,891 | 126,457,169,414 | 3,549 | 0 | 3.8e-6 / 2.5e-7 | sha 8916cf70a5551353 |

Every count in the summaries is the same with LEAN off and on, word for word (granite: the runner's own line too, `launches_card=7988
launches_sim=12484 bits_different=0` both times; mini-B `bits_different=20752` and mini-A `7176` both times). With LEAN on the exit line
shows the items in force: mini-B `arg_leases=5985 sym_kept=5984 sym_lookups=1`, mini-A `arg_leases=3891 sym_kept=3890` (no graphs in
mini-Ergo: `order_hits=0`). smollm2:135m's error is the card's arithmetic, not LEAN's: it is the same with the switch off. Its worst kernel
is llama.cpp's F16 `mul_mat_vec_f`, and the large relative number comes from words near zero. All runs exit with status 0.

qwen3.5:4b is too slow in the simulator for a per-launch verify. It got the card-graph check instead, with LEAN on: the card graph against
the card's own node-by-node launches (`VGPU_HOST_GPU_GRAPH_VERIFY=3`, side card; `gverify-qwen.lines`). 72 checks, 270,493,508,592 bytes
compared, 0 different (`verify_bytes_different=0 verify_words_different=0 verify_max_rel=0`), 232 replays, `mismatched=0`, with
`order_hits=232 order_misses=16`: the kept order and the inline key match chose replays whose writes are the card's own, byte for byte.

Counters, LEAN on, 64 decoded tokens (`counts-*.out`): qwen3.5:4b 488 replays, `order_hits=488 order_misses=16` (16 graphs learned),
`mismatched=0`, `sym_kept=8180 sym_lookups=1`; granite3.1-moe:1b 369 replays, `order_hits=369 order_misses=6` (6 learned), `mismatched=0`,
`sym_kept=4279 sym_lookups=2`; `arg_own=0` everywhere (no nested launch took vectors of its own). The texts are the A/B's.

## 6. Recommended default, and what is left

Recommended: off by default, as built; safe to turn on together with pass-through if main wants the 3.5 to 5.6 % on Ollama decode. It
should not be on without the `VGPU_TRACE` caveat of section 2 being accepted (or item 5 dropped: it only showed on mini-B, where the
whole patch measured nothing). Main decides.

What is left of the stack on a graph row after the patch (granite, LEAN on: 12.8 % of decode wall, 0.40 ms/token): the key match 3.4 %,
the replay passes 2.5 %, pulls and pushes 1.5 %, the shim's copies and synchronize 1.4 %, residency passes 1.1 %, order and views 0.6 %.
The key match is the largest single item. Removing it needs a change count on the executable graph that every writer of a node's
parameters bumps (`cudaGraphExecKernelNodeSetParams`, `cudaGraphExecUpdate`, the fusion guard's copy node whose source is the launch's,
any in-place edit of the recorded arguments); I judged that unsafe to do late in a round with ten parts in these files, and the fold's
0076 case is exactly the kind of writer such a count would have to know. On mini-B the launch entry is spread thin: no single item over
about 2 %; the per-thread argument buffer and the kept `dlsym` answer did not show in the A/B.

The gap to native: in the decides profile (before the patch) the stack's CPU on the launching thread was 1.44 ms of qwen3.5:4b's
1.87 ms gap per token and 0.56 ms of granite's 0.83 ms. After the patch the A/B's gap is 1.25 ms (qwen3.5:4b) and 0.70 ms (granite). So
on qwen3.5:4b most of what remains is still this stack (the key match, the shim's copies and synchronize, pulls and pushes: `verdict.md`);
on granite about half. Not profiled again with LEAN on for qwen3.5:4b.

## 7. Not done, not tested

- One card only: A10G (sm_86). No Blackwell (sm_120), no L4, no RTX PRO 6000, where part N saw qwen3.5:4b's graphs not replay.
- Candidates not built: the replay's allocation passes (K: the steady test rarely holds between replays because each token pulls), a kept
  environment scan (F: no sound stamp), kept `check_launch` verdicts, kept shim lookups, the pass-through checks (D, E, H, I of the plan):
  each under about 2.5 % on mini-B and nothing on the graph rows.
- The not-learned graph path (`clone_graph` / `run_graph`) was left alone, as main said.
- No A/A control for the GRAPH=0 pair; smollm2:135m's per-token counters were not captured in the decides run.
- The router's own policy (no `VGPU_HOST_GPU_ALL=1`) was not timed with LEAN.
- No per-launch verify of qwen3.5:4b (too slow in the simulator); it has the text comparison and the card-graph check.
- `VGPU_TRACE` set by a program after its first driver call: not traced with LEAN on (by design, section 2); not tested beyond reading.
- Nothing was built or run on the laptop; all of it on the rig.

## Appendix A. A plain launch, end to end, with the three switches on (from reading the code)

`cudaLaunchKernel` of a kernel pass-through already knows (the common case in a decode once the state is entered). Every step runs on the
program's launching thread. "E" marks engine code the turbo layer reaches only through a patch hunk; "T" is turbo's own file.

Shim, `nvidia/src/runtime_api.cpp`, `launch_kernel_impl` (E):

1. `legacy_capture_gate(stream)` for the default stream.
2. `read_launch_env()`: one pass over the whole environment, every launch (src/exec/launch_env.cpp). Its cost grows with the number of
   environment entries; an Ollama runner has many.
3. `async_would_wait(stream)`, `async_runtime_stream`, `async_order(stream)`: the stream-lane tests (a relaxed load when lanes were never used).
4. `guard(api, body)`: the API lock (a recursive mutex), the trace wrapper, a try block.
5. `find_kernel(s, func)`: a map lookup by the stub's address; `registered_ptx`, `module_on_current`, `current(s)`, `resolved_function`.
6. `ki.attrs.find(t_current_device)` and `max_dynamic_shared`: the dynamic shared memory limit.
7. The parameter checks: one loop over the arguments.
8. `capture_active(stream)`; `announce_module_profiled`; `faults::should_fail`.
9. Argument marshalling: `std::vector<std::vector<uint8_t>> kargs(n)`, then a `resize` and a `memcpy` per argument: n + 1 heap allocations
   and as many frees per launch.
10. A `LaunchConfig` built; `s.kernel_calls.find(fn)` (a map), `s.limits[t_current_device]` (a map).
11. `nonportable_on_current(ki)`.
12. `async_launch_eligible(...)`: for a stream the program made, `driver_dlsym("vgpu_driver_has_managed_v1")` is looked up again on every
    launch ("Looked up each time"), then `async_launch_stream_ok` takes `g_stream_mu`, then `async_libraries_loaded()` (cached once a
    library shim is found; Ollama and PyTorch both load cuBLAS, so their launches stay on the calling thread).
13. `dev.symbols(mid)`, then `Device::launch`.

`Device::launch`, `src/runtime/runtime.cpp` (E, with turbo's hunks):

14. The `LaunchConfig` copied (the second of three copies; `check_launch` makes the third).
15. `kernel_table()`: a mutex and a `shared_ptr` copy (two atomic operations), only so that a child launch could find the kernels.
16. `fault_->check_lost`, `fault_->maybe_hang`; the capture switch test.
17. `hostgpu::Runtime::for_device(...)`: `r26_thread_enter()`, a `call_once`, a mutex and a `std::map<int, Runtime*>` lookup.
18. `hg->keeps_at_once(fn, cfg, args)`: takes the runtime's lock `mu` (a first time) to ask `r27_may_card()` and `fast_would_keep`.
19. `check_launch(fn, cfg)`: `validate_launch` against the simulated profile, again for every launch of the same kernel and shape.
20. `hg->try_launch(...)`; afterwards `telemetry_->note_kernel` when a telemetry path is set (the Ollama scripts set one).

`Runtime::try_launch`, `src/runtime/host_gpu.cpp` (T, about ten parts have hunks here):

21. `r26_keep_in_sim()`: a thread-local read.
22. `std::lock_guard<GateLock> g(im.mu)`: the second take of `mu`; the outermost take and release each bump the gate's generation (two
    atomic adds on top of the big-reader lock's own cost).
23. `R28LaunchqEntry`: a test of the profile switch.
24. `r27_launch(...)`: null router under `VGPU_HOST_GPU_ALL=1`; with the router on, a hash-map lookup by `&fn`, `launch_key`,
    `r27->begin(key, now)` (a clock read) per launch.
25. `r28passthru_try` (`host_gpu_r28_passthru_members.inc`), the fast path itself:
    a. `r28passthru_wanted()` (reads `g_runtimes`, `logging()`);
    b. `r28passthru_fns.find(&fn)`; `home_fn_same` (key and name compared);
    c. the shape set `e.shapes.has(...)`, `same_sizes`;
    d. every 8 bytes of every argument asked `host_map_possible` / `is_host_mapped`;
    e. `mem.card_blocker(vmm)`;
    f. `card_layout_generation()` and `steady_now(nullptr)`;
    g. `InternalScope`; `api.cuCtxSetCurrent(ctx)`: a driver call on every launch;
    h. `sync_ptx_table` when the module has a table;
    i. `home_params` refilled;
    j. `watchdog.arm(fn.name)`: a mutex, a `std::string` assignment of the kernel's name (mangled names of ggml's and PyTorch's kernels
       are long: likely a heap allocation or a long copy) and a clock read, every launch;
    k. `api.cuLaunchKernel(...)`: the driver (part O measured it at 3.4 to 3.7 us on an L4, 2.4 us for smollm2:135m's kernels);
    l. `inflight_kernel` compared and assigned (a second string);
    m. `r26_note(...)`: a counter and a thread-local read (when a node-by-node replay is being learned: a full copy of the arguments,
       the name and a `module_cards` lookup per launch);
    n. four counters, `r27_sent()`.

## Appendix B. A graph replay (`cudaGraphLaunch`), which is what an Ollama decode token is when the graph was learned

Shim, `runtime_api.cpp` and `nvidia/src/runtime_r26_graph.inc`:

1. `dead_context`, `legacy_capture_gate`, `async_order`.
2. `r26g_rt::offer`: `g_graph_mu`; `g_graph_execs.find`; `plain(g)` walks every node; `views(g)`: `r28_order` builds an
   `unordered_map` of the nodes and a `vector<vector<uint32_t>>` of the dependencies (one heap allocation per node with a dependency),
   runs `topo_order`, then fills one `NodeView` per node. All of it again on every replay, though the graph has not changed.
3. `guard("cudaGraphLaunch")`, then `replay_on_card`: `mu`; `r27_graph_begin`; `r26_plans.find(exec)`; `keys_match`: every node's function,
   shape and every argument's bytes compared with the plan's (a `memcmp` per argument of several hundred nodes), every replay.
4. `r26_replay` (`host_gpu_r26_graph.inc`): `cuCtxSetCurrent`; `synced_layout`; the fit tests; `ensure_range` for every range of the
   layout (sparse window) or `ensure_mapped`; `r28passthru_copies_fit` (an `entry_of` pair per copy node); a pass over every tracked
   allocation (`host_chunks`, `chunk_runs`, `card_prepare`); the modules' constant-bank copies; the watchdog's text built with
   `std::to_string` and two string concatenations, twice (the arm and `inflight_kernel`); `cuGraphLaunch`; a second pass over every
   allocation (`card_launched`, `update_slot`); `card_void_lookups`; three clock reads. Part U's doc lists the two passes as not changed.

Around the graph, per token, the program also synchronizes its stream, copies the logits out and the next token in. Those go through the
gate (`before_access`, `pull_for_copy`, `settle`, the push of what the host wrote). They are counted in the profile of section 1; they are part
P's and part O's ground, and are only touched here if the profile puts launch-path work in them.

When the graph is not learned (qwen3.5:4b with the card's own sm_120 profile on the RTX PRO 6000: part AA's subject, left alone here), every
`cudaGraphLaunch` instead runs `clone_graph` (a deep copy of every node, argument bytes included), `run_graph` with the runtime's own
quadratic `topological_order` (0077's linear order is used for the card graph's views only, not for the node-by-node run), and then one
full plain launch (appendix A) per node through `run_graph_node` -> `launch_kernel_impl`, each with a fresh `ptrs` vector.
