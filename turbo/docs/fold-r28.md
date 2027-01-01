# Round 28: the fold of the finished parts (patches 0069 to 0085, and 0090)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r28-fold`, off `r28-base` ad88f02f (main a54c6b48's content + patches 0065, 0066, 0067 + the warm-exit fix). It holds seventeen finished
round 28 parts in one tree that applies, builds and passes on a rig, and the fold's own patch 0090, which turns the recommended switches on when
they are not set (section 8; `VGPU_HOST_GPU_DEFAULTS=0` gives back the old defaults, every switch off). No pull request was opened from here;
main opens it. Sections 4 to 7 were measured before 0090 with every switch off by default; section 11 measures the defaults.

Rig for everything below: AWS g5.2xlarge, NVIDIA A10G (sm_86, 24 GB), 8 vCPUs, us-east-1 (part U's rig, its `~/r28` layout). CUDA 13.0, Ollama
0.21.0 and 0.40.21 (`~/r28/o40`), `OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1` in every Ollama run. Simulated card `nvidia/a10g`. Numbers are
measured on this rig; nothing is compared with a number from another rig or round. Scripts: `scripts/r28-fold/`. Data: `docs/fold-r28-data/`.

## 1. The stack

`turbo/tools/apply.sh` applies patches in name order. Every part cut its patch as a diff on top of 0067 (or of its named parent), so they did not
apply one after another. In the fold each patch is the diff over the patches before it:

| patch | part | branch folded | switch | cut on top of | in the fold it is a diff over |
|---|---|---|---|---|---|
| 0069-bigcard | M | r28-bigcard 734265b2 (hunks as part N regenerated them, r28-foldn 63a86703) | `VGPU_HOST_GPU_BIGCARD` | 0067 | 0067 (unchanged; it is the first, so every later patch was written again, context only) |
| 0070-griddepcontrol | N | r28-models 688fa74b | none (`VGPU_HOST_GPU_GRAPH_PDL=0` turns its graph-edge rule off) | 0067 | 0069 |
| 0071-launchq | O | r28-launchq 0742208e | `VGPU_HOST_GPU_LAUNCHQ` | 0067 | 0070 |
| 0072-memtrack | P | r28-memtrack 3a3ac1a2 | `VGPU_HOST_GPU_MEMTRACK` | 0067 | 0071 |
| 0073-libs2 | Q | r28-libs2 10424076 | `VGPU_HOST_GPU_LIBS2` | 0067 | 0072 |
| 0074-load | R | r28-load 91cf9454 | `VGPU_HOST_GPU_LOAD` | 0067 | 0073 |
| 0075-cold | S | r28-cold 1d800b44 | `VGPU_HOST_GPU_COLD` | 0067 | 0074 |
| 0076-fusion | T | r28-fusion 73cad4bc | `VGPU_HOST_GPU_FUSION` | 0067 | 0075 |
| 0077-passthru | U | r28-passthru 96d04ce6 | `VGPU_HOST_GPU_PASSTHRU` | 0071 | 0076 |
| 0078-route2 | V (with AB's crash fix) | r28-trialcost 795d4b47 (r28-route2 acf8fb17 plus part AB's fix) | `VGPU_HOST_GPU_ROUTE2` | 0067 (its branch also edits three overlay files in place) | 0077 |
| 0079-settle | W | r28-settle b4dcd702 | `VGPU_HOST_GPU_SETTLE2` | 0073 | 0077 |
| 0080-torchk | X | r28-torchk 635b299b | `VGPU_HOST_GPU_TORCHK` (with LIBS2 and SETTLE2) | 0079 | 0079 |
| 0081-lean | Y | r28-lean 7838ca03 (doc finished on ac15cd96, no turbo change) | `VGPU_HOST_GPU_LEAN` (with PASSTHRU and LAUNCHQ) | 0077 | 0080 |
| 0082-multi2 | Z | r28-multi2 3629165a | `VGPU_HOST_GPU_MULTI2`, `VGPU_HOST_GPU_MULTI2_PEER=trust` | the fold tree 959f0e9d (0070 to 0080) | 0081 |
| 0083-prefill120 | AA | r28-prefill120 f5f93f8e | `VGPU_HOST_GPU_PREFILL120`, `VGPU_HOST_GPU_PARSE_ONCE`; the parser's bounded search and LOAD's record directory have no switch | the fold tree 5c6416bd (0070 to 0080) | 0081 |
| 0084-prefill2 | AE | r28-prefill2 4bc73eb2 | `VGPU_HOST_GPU_GRAPHSHAPE`, `VGPU_HOST_GPU_PARSE1` | r28-prefill120 f5f93f8e (the fold tree 5c6416bd + 0083) | 0083 |
| 0085-qwen4-call | AC | r28-qwen4call 04eef847 | `VGPU_HOST_GPU_CALLABS` | r28-foldn 63a86703 (the fold tree 5c6416bd + 0070 + 0069; its later 0070 and scratch 0081 not taken) | 0084 |
| 0090-defaults | the fold | written here (section 8) | `VGPU_HOST_GPU_DEFAULTS` (`=0`: the old defaults) | the stack of 0069 to 0084 | 0085 (last; 0086 is kept for ergocard, 0087 to 0089 free) |

Also merged: `r28-base` 252a6e53 (the test-only fix of the `test_turbo_ptx_card` flake under load, section 4). Part N is two things: patch 0070,
and a graph-edge fix that is no patch but edits of overlay files (`turbo/files`), which patch 0077 patches too (section 2).
0081, 0069, 0083, 0078, 0082, 0084, 0085 and 0090 were added after timing (b), one at a time in that order, each built and proved on the rig before the
next (section 9). 0078 (part V, route2) was first held back on main's word (part AB's crash, section 9) and came back with AB's fix. 0090 is the
fold's own patch: the recommended defaults of section 8 written into the code, numbered to stay last.

How it was made (`scripts/r28-fold/restack.sh`, text and git only):

1. The part branches were merged into `r28-fold` with git (their docs, scripts, data, `turbo/files`, tests; history kept).
2. In a scratch git repository: `base` = `engine/` + the fold's `turbo/files` + patches up to 0067. One branch per part = its parent tree
   (`base`, or the part it was cut on) + its own patch exactly as its branch has it. Every patch applied to its parent tree as it was.
   Because part N changed overlay files that 0077 was cut against, the part branches other than 0070 start from the overlay files as they were
   before part N's merge (`OVERLAY_OLD=<rev>`, here 492b1ced; 0070, cut on today's overlay files, is `OVERLAY_NEW_PARTS`) and the stack starts from today's files: the 3-way merge then carries 0077 over
   part N's edits.
3. The part branches were merged 3-way onto the stack in number order, the conflicts resolved (next section), and each patch written again as
   `git diff` of the stack after its merge against the stack before it.
4. `turbo/tools/apply.sh` on the result gives a tree that is file for file the scratch stack's tip. `turbo/tools/check.sh`: 615 files.

The resolutions are kept by git rerere in `scripts/r28-fold/rr-cache`; `restack.sh prepare` copies them in, so a later restack with more parts in
`scripts/r28-fold/parts.txt` replays them and stops only at new conflicts. The fold's own changes are small patches in `scripts/r28-fold/fixes/`
(section 3), applied by the same tool, so a restack keeps them.

## 2. Conflicts and how each was resolved

No part's code was changed in a merge (the fold's own changes are section 3). Almost every conflict was "two parts add lines at the same place"; both sides' lines were kept, the earlier patch
number first (`scripts/r28-fold/keepboth.py`).

| merge | file | place | resolution |
|---|---|---|---|
| 0072 onto 0071 | `src/runtime/host_gpu.cpp` | the include list after 0067's; the members includes in `Runtime::Impl` | both kept: launchq, then memtrack |
| 0073 | `src/runtime/host_gpu.cpp` | the members includes | both kept: launchq, memtrack, libs2 |
| 0074 | none | | merged clean |
| 0075 | `src/runtime/host_gpu.cpp` | the include list; the members includes; the summary lines in `print_summary`; the init lines in `Runtime::for_device` | both kept, in number order (`r28memtrack_summary` then `r28cold_summary`; `r28memtrack_init` then `r28cold_init`; 0074's `r28load_*` lines sit before them, where git put them without a conflict) |
| 0077 | `src/runtime/host_gpu.cpp` | the members includes; the summary lines | both kept: ..., cold, passthru |
| 0077 | `src/runtime/host_gpu.cpp` | `Impl::launch`, the `ptx_recording` line: 0077 adds `&& !im.r28passthru_live()` to it, 0072 adds the call `im.r28memtrack_card_side();` right after it | the one real two-sided change: 0077's condition on the line, then 0072's call on the next line. The call does not read `ptx_recording`, so the order between the two does not matter |
| 0077 | `nvidia/tests/e2e/run_host_gpu_stub.sh` | the end of the file: step 75 (0075) and step 77 (0077) | both kept: step 75, then step 77 (step 74 of 0074 sits before them) |
| 0076 | `src/runtime/host_gpu.cpp` | the members includes | both kept: ..., cold, fusion |
| 0076 | `nvidia/tests/e2e/host_gpu_stub_driver.c` | `cuLaunchKernel`: 0075's and 0076's added lines | both kept: `++g_pending_launches;`, then 0076's `STUB_LOG_ARG0` line |
| 0077 | `nvidia/tests/e2e/host_gpu_stub_driver.c` | 0076 and 0077 each add a `cuMemcpyDtoDAsync_v2` to the stand-in driver (a duplicate symbol if both are kept) | one function for both: 0077's (a copy on a capturing stream is a node in its place among the launches, made again at each `cuGraphLaunch`), plus 0076's counter and its `graph_copies <n>` log line; 0076's own array of copies is gone. A copy node is made with or without `STUB_CARD_BUMP` (0076's step runs without it). Both parts' stand-in suites pass on it |
| 0077 over part N's files | `nvidia/src/runtime_r26_graph.inc` | the include lines | both kept: part N's, then 0077's two |
| 0077 over part N's files | `nvidia/tests/e2e/host_gpu_graph.cu` | the header comment; the `argv[2]` flags; the graph's body | both kept: `pdl` and `copy`; the body is part N's `bump_in(...)` launches with 0077's copy block in its place before the last two |
| 0077 over part N's files | `nvidia/tests/e2e/run_host_gpu_graph_stub.sh` | both parts add a "step 6" | part N's stays step 6 (programmatic edges, sm_90 stand-in), 0077's copy-node step is step 7 in the fold; one PASS line (part N's) |
| 0079 | `src/runtime/host_gpu.cpp` | the members includes | both kept: ..., passthru, settle |
| 0081 | `nvidia/src/runtime_r26_graph.inc` | the include lines | both kept: the fold's `host_gpu_r28_fold.hpp`, then 0081's two |
| 0081 | `nvidia/tests/e2e/run_host_gpu_graph_stub.sh` | 0081 adds its step 7 before the PASS line, where the fold has 0077's copy step 7 and part N's PASS line | 0081's step is step 8 in the fold; part N's PASS line kept |
| 0069 | `src/runtime/host_gpu.cpp`, `run_host_gpu_stub.sh` (in every later merge, since 0069 is first) | its include, members include and summary line beside each later part's; its step 69 beside 75/77/78 | both kept, 0069 first. The result was checked against part N's regenerated 0069 (r28-foldn 63a86703, cut after the fold's patches): the stack tip with 0069 differs from the one without it by exactly 0069's four `host_gpu.cpp` lines in N's places, step 69, and 0069's new overlay files |
| 0078 | `src/runtime/host_gpu.cpp` | its include beside 0069's to 0075's; its `r26_thread_enter()` after `start_ready = true` in `await_start`, where 0071 already adds the same call | include kept after the others; the second call dropped (0071's stays, with its comment) |
| 0078 | `run_host_gpu_stub.sh` | steps 78 and 78b beside 0069's to 0077's steps, then 0083's step 83 beside them | kept in number order: ..., 77, 78, 78b, 83 |
| 0078 under 0080 | `src/runtime/host_gpu_r26_libs_members.inc` (overlay file) | 0078's fixed library route replaces the measured rule's line, which 0080 extends with `!r28torchk_no_rule(mem)` | `r28_norule = libs.force \|\| libs.verify \|\| r28torchk_no_rule(mem)`: a call TORCHK sends to the card is neither fixed nor noted by ROUTE2 and goes to the card as with 0080 alone (no test drives both together) |
| 0082 | `src/runtime/host_gpu.cpp` | its include beside 0078's | kept after it |
| 0084 | `nvidia/tests/e2e/run_host_gpu_graph_stub.sh` | its step 8 (header line and body) where the fold has 0081's step 8 | both kept; 0084's is step 9 in the fold |
| 0085 | none | merged clean (cherry-pick); from its branch only part AC's files were taken: r28-foldn's later 0070 (stmatrix, commit 193c0364) and its scratch 0081 bigcard were left out, so the fold's 0070 stays r28-models 688fa74b | |
| 0090 | (written on the stack) | its line in `run_host_gpu_multi_stub.sh` and `run_host_gpu_graph_stub.sh` sits after the header, which 0082 and 0084 extend | placed after `set -uo pipefail` again |
| 0070, 0080 | none | | merged clean (0070 changes the context of 0074 and 0075 by a few lines: their patches were written again) |

The seven parts added later were each merged into `r28-fold` with git first (their branches' docs, scripts, data, overlay files, tests): `.github/workflows/turbo.yml`
conflicted every time in the unit lists (`resolve_union.py`; `test_turbo_lean_r28`, `test_turbo_bigcard_r28`, `test_turbo_prefill120_r28`, `test_turbo_route2_r28`, `test_turbo_multi2_r28`, `test_turbo_prefill2_r28`, `test_turbo_callabs_r28` and the fold's `test_turbo_defaults_r28` are each once in the target list and once in
the `-R` regex) and, for r28-bigcard, in the stand-in step list (the union tool appended a second `run_host_gpu_stub.sh'` line after the closing quote; removed by hand);
`turbo/README.md` and `turbo/docs/upstream-sync.md` got rows for 0069, 0081, 0083, 0078, 0082, 0084, 0085 and 0090 (0083's and 0084's README rows are their parts'; 0082's and 0085's branches had
none, the fold wrote them).
The README's next number is 0091. For r28-trialcost the union put 0081's and 0083's
comment lines in the workflow out of order; they were put back by hand.

0083 was cut on the fold's whole tree (5c6416bd), not on 0067: `restack.sh` now takes a parent `@<rev>` in `parts.txt`, builds that rev's
resolved tree on top of `base` and the part's patch over it, and puts it onto the stack by cherry-pick (a 3-way apply of that one diff). It went on
clean: 0083's four files and hunks are unchanged; only line offsets moved (0069's and 0081's lines).

Files outside the patches:

- `.github/workflows/turbo.yml`: resolved with `turbo-cpu-shared/tools/resolve_union.py` (the unit-test target list and the `ctest -R` alternatives
  are the union). The list of stand-in suites in the fp4-direct job is a quoted shell string whose last line closes the quote, which the union tool
  does not know: that block was resolved by `scripts/r28-fold/stubsteps.py` (the union, the quote moved to the last line: multi, warm_exit, stub, r28_libs2,
  r28_settle, r28_torchk, fusion, graph). Checked: the file parses as YAML; every part's unit test (`test_turbo_launchq_r28`,
  `test_turbo_memtrack_r28`, `test_turbo_r28_libs2`, `test_turbo_load_r28`, `test_turbo_cold_r28`, `test_turbo_fusion_r28`,
  `test_turbo_fusion_host_r28`, `test_turbo_passthru_r28`, `test_turbo_r28_settle`, `test_turbo_r28_torchk`) is once in the target list and once
  in the `-R` regex; each stand-in suite is one step; `vgpucufft` (0073) is in the shim target list. Part N's merge conflicted in the same step
  list and was resolved by hand the same way (its graph suite is the last step).
- `turbo/README.md`: every part's row kept, in number order. Parts P, R, S and T had written no row: rows for 0072, 0074, 0075 and 0076 were added from
  their docs. The "next number" line now says 0091 and names the number kept for an unfinished part (0086, ergocard).
- `turbo/docs/upstream-sync.md`: both rows (0071, 0077) kept; a note on the round 28 stack and the restack tool added.
- `turbo/files/src/runtime/host_gpu_r28_cold_members.inc`: `r28cold_module` calls `r28load_rewrite(...)` where part S's branch calls
  `ptx_card_rewrite(...)` (part R's request, `turbo/docs/load-r28.md`: "One line outside the patch"). The line came in with r28-load's merge; the rest of
  part S's files are r28-cold 1d800b44's (r28-load carried an older copy of them).
- `turbo/files/src/runtime/host_gpu_r26_all_members.inc` (0071 edits this layer file in place) and
  `turbo/files/src/runtime/host_gpu_r26_libs_members.inc` (the warm-exit fix of r28-base, which r28-settle had merged): no conflict.

Renames: none. No two parts' names clashed (the tree compiles; every part kept to its `r28<part>_` prefix).

## 3. The fold's own changes

Each is a place where two parts meet, or a change main asked for. They live in `scripts/r28-fold/fixes/` (applied by `restack.sh`) or in the
fold's own two files, `turbo/files/src/runtime/host_gpu_r28_fold_members.inc` and `turbo/files/include/vgpu/host_gpu_r28_fold.hpp`.

1. **0073, `nvidia/tests/e2e/dnn_conv_tf32.cu`** (`fixes/0073-one-cfg-destroy.patch`, asked by main): the "one heuristics result asked for" check
   made `one_cfg` and never freed it (the public ASan job reported the leak). `cudnnBackendDestroyDescriptor(one_cfg);` added after the printf
   line inside the `if (n > 1)` block. Test code only.
2. **0076 with 0077, the copy the guard makes** (`fixes/0077-fusion-guard-before-passthru.stack.patch`, one line in `Runtime::try_launch`, and
   `r28fold_fusion_guarded` in the members file). 0077's `r28passthru_try` sends a known kernel from `try_launch`, before `Impl::launch`, where
   0076 makes its copy (`r28fusion_begin`, `r28fusion_copy`). With `VGPU_HOST_GPU_FUSION=1` and `VGPU_HOST_GPU_PASSTHRU=1` together and ggml's
   fusion on, smollm2:135m gave three different broken texts in three runs, as with no guard at all (`docs/fold-r28-data/smokef-before-fix`).
   Now a launch the guard would copy (the same question 0076 asks: `r28fusion::consider`, overlap) does not take the short way.
3. **0076 with 0077, the plan left behind** (the same function). With (2) alone the smollm2:135m runner aborted in every run: `cudaGraphLaunch`,
   "the card graph of 396 kernels ... failed on the card (error 700)". 0076 keeps the plan of the launch `Impl::launch` had last
   (`r28fusion_plan`) and `r26_note` reads it (`r28fusion_note`) when it notes a launch for a card graph. Pass-through notes its launches with
   `r26_note` without passing `Impl::launch`, so each launch it sent after a guarded one was noted with that launch's plan: the argument at the
   plan's index named the scratch buffer. Now the plan is cleared for every launch that may take the short way. Any later caller of `r26_note`
   outside `Impl::launch` has the same trap; part T should know.
4. **0076 with 0077, the stand-in driver**: one `cuMemcpyDtoDAsync_v2` for both (section 2).
5. **Part N with 0077, the edges into a copy node** (`fixes/0077-copy-node-edges.stack.patch`, asked by main). 0077's `r28_card_copy()` asked
   for a copy node with no edge data; on an sm_90+ profile ggml's graphs carry programmatic edges and a copy node with one into it sent the graph
   node by node. It now asks part N's `edge_refusal()` for each edge into the node, as `not_plain()` does for kernel nodes
   (`VGPU_HOST_GPU_GRAPH_PDL=0`: the old rule). Unit case `the_fold_a_copy_node_with_a_programmatic_edge_into_it_is_the_cards` in
   `test_turbo_passthru_r28` (the rule; added to part U's test file). Not covered here: no stand-in step drives a programmatic edge into a copy
   node end to end, and the rig's A10G is sm_86. The real-card check of this pair is part N's lq3 row on the RTX PRO 6000.
6. `host_gpu_r28_cold_members.inc` calls `r28load_rewrite` (part R's request, section 2).

Reported, not changed: `test_turbo_ptx_card` failed under parallel load on r28-base itself (ctest -j4; 8 copies at once: 53 of 200 runs on the
r28-base build, 48 of 200 on the fold; serial runs pass). Main fixed the test in r28-base 252a6e53, merged here.

## 4. Checks and proofs on the tree of 0070 to 0080 (r28-fold 7afc0f69, built on the rig)

`scripts/r28-fold/checks.sh` (the `turbo` workflow's unit target lists and `-R` regexes read from the tree's own `turbo.yml`, then every
stand-in suite, no card) and `scripts/r28-libs2/prove.sh` (140 program files, simple mode and turbo with no card, every switch off, the fold's
build against `rb` = r28-base 252a6e53's build). Run twice on the final tree, the second time in the rig chain after the fusion smoke
(`docs/fold-r28-data/final/checks.out`, `prove.out`; `checks3.out`, `prove3.out`):

- unit, turbo list: 93 of 93 passed; unit, host_gpu list: 11 of 11 passed.
- stand-in suites, each rc=0 with no FAIL line: `run_host_gpu_multi_stub.sh`, `run_host_gpu_stub.sh`, `run_host_gpu_graph_stub.sh`,
  `run_host_gpu_alt_stub.sh`, `run_host_gpu_vmm_stub.sh`, `run_host_gpu_warm_exit_stub.sh`, `run_host_gpu_r28_libs2_stub.sh`,
  `run_host_gpu_r28_settle_stub.sh`, `run_host_gpu_r28_torchk_stub.sh`, `run_host_gpu_fusion_stub.sh`.
- 140-file proof: `files=140 different=0 empty_hash_files=0 rc_nonzero_rb=0 rc_nonzero_fold=0 only_in_fold=0`.
- `turbo/tools/check.sh`: 615 files.

The trees with 0081, 0069 and 0083 added are section 9.

## 5. Smoke runs on the final tree (does every switch run, alone and together, with the right output)

Three runs a variant, not timed for comparison (`scripts/r28-fold/smoke.sh`, tables by `smoke_table.py`; data `docs/fold-r28-data/smoke1`,
`final/smoke2`, `final/smokef`, `final/smokef2-table.md`). No variant crashed or hung.

- mini-B, mini-h2048, granite, smollm2:135m, qwen3.5:4b (Ollama 0.40.21), with each switch alone, LAUNCHQ+PASSTHRU, +MEMTRACK, five, every:
  the same token ids and the same text as the switch-off run in every run. mini-Ergo logits: 0 difference under card-first (`ALL=1`) with
  each switch; the router variants give the card's bits (worst logit difference / largest logit 1.4e-3 on mini-B, 1.0e-2 on mini-h2048, ids
  unchanged), and a different sha in each of the three runs (the router's choices change run to run; part V's ROUTE2 is the fix for that).
- Router rows on Ollama: one run in three is the router's whole-run host trial (granite 83 s against 22 s, qwen3.5:4b 175-207 s against 39 s);
  granite's text differs between router runs (2 or 3 texts in 3 runs). Part V measured and fixed exactly this (0078).
- Torch rows (ResNet-50, cholesky, the UNet step; median call of 5 after a first call; `ROUTE_DIR=off`): worst difference / largest value
  against native 2.2e-5 to 7.4e-4 with LIBS2, SETTLE2, TORCHK, every; process wall 6.4 -> 2.7 s (ResNet-50), 7.8 -> 3.1 s (UNet), cholesky
  2.2 -> 2.1 s.
- Fusion (`final/smokef2-table.md`, ggml's fusion on, `VGPU_HOST_GPU_FUSION=1`): one text in three runs in every guarded variant, on the CPU
  side, the card, `ALL=1` and with LAUNCHQ+PASSTHRU (the fold fixes of section 3). The text differs from the fusion-off text on granite (the
  fused kernels round differently; the same is true of the real card). Without the guard (`noguard`) smollm2:135m gave three different texts
  in three runs: the race part T found is real and the guard is what holds it.

## 6. Timing (a): LOAD and COLD together

`scripts/r28-fold/ab_loadcold.sh` with part S's `cold_oll.py`: a fresh Ollama 0.21.0 server a run, 3 requests (the first one cold), vCPUs 0-7,
5 alternating rounds a variant: `n` neither, `n2` neither again (A/A), `l` LOAD, `c` COLD, `lc` both. Four sets: cold (empty driver compile
cache, no route directory: a first run on a new machine) or warm (one driver cache and one route directory a variant, filled by 3 runs not
kept), each under `VGPU_HOST_GPU_ALL=1` and with the router deciding. Medians [min, max]. Every one of the 200 runs gave the `n` texts.
Full tables: `docs/fold-r28-data/loadcold/table.md`.

Whole run (3 requests), seconds:

| set | model | n | n2 (A/A) | l | c | lc |
|---|---|---|---|---|---|---|
| cold, ALL=1 | granite3.1-moe:1b | 59.26 [59.03, 59.39] | 59.01 | 59.08 | 8.71 [8.70, 8.76] | 8.72 [8.68, 8.75] |
| cold, ALL=1 | smollm2:latest | 65.80 [65.48, 65.97] | 65.66 | 65.54 | 9.09 [9.07, 9.14] | 9.09 [8.86, 9.17] |
| cold, router | granite3.1-moe:1b | 59.99 [59.64, 60.35] | 60.19 | 60.20 | 9.79 [9.76, 9.80] | 9.77 [9.75, 9.81] |
| cold, router | smollm2:latest | 66.09 [65.31, 66.58] | 66.40 | 66.39 | 9.71 [9.41, 9.76] | 9.68 [9.45, 9.72] |
| warm, ALL=1 | granite3.1-moe:1b | 5.27 [5.25, 5.30] | 5.28 | 5.27 | 5.18 [5.18, 5.21] | 5.18 [5.16, 5.20] |
| warm, ALL=1 | smollm2:latest | 5.42 [5.40, 5.43] | 5.42 | 5.45 | 5.34 [5.04, 5.35] | 5.33 [5.08, 5.37] |
| warm, router | granite3.1-moe:1b | 5.27 [5.25, 5.29] | 5.28 | 3.08 [3.06, 3.33] | 5.19 [5.18, 5.20] | 2.96 [2.96, 2.97] |
| warm, router | smollm2:latest | 5.43 [5.42, 5.47] | 5.41 | 3.33 [3.29, 3.43] | 5.33 [5.10, 5.37] | 3.22 [3.21, 3.23] |

First token (load in it), seconds: cold 45.0 -> 5.6 (granite, ALL=1), 40.6 -> 5.8 (smollm2); cold router 44.5 -> 6.3 and 40.1 -> 6.4; warm
router with LOAD 3.94 -> 2.30 (granite) and 3.92 -> 2.51 (smollm2), with both 2.20 and 2.43.

What it shows:

- COLD takes the driver's compile out of the first request: 6.8x (granite) and 7.2x (smollm2) less whole-run time on a cold cache, both
  admissions. The price on a cold cache: the second and third requests' prefill is 263 against 1195 tok/s (granite, ALL=1) and 232 against
  1038 (smollm2), because launches stay in the simulator until their kernel's background compile is done; decode is the same. On a warm cache
  COLD changes nothing that matters (whole run 1.7% less; granite's warm decode 239 against 246 tok/s under ALL=1, 237.5 against 241 under the
  router, ranges overlapping; smollm2 the same).
- LOAD pays only where its record exists: the warm router set, 1.71x (granite) and 1.63x (smollm2) less whole-run time. Cold, there is no
  record yet (a first run), so nothing changes. Warm under `ALL=1` nothing changes either (5.27 against 5.27 s): no record is ever written
  there, the bug part AA found (LOAD writes its record into `VGPU_HOST_GPU_ROUTE_DIR`, which only the router creates; with `ALL=1` or
  `ROUTE_DIR=off` the directory never exists). Fixed on origin/r28-prefill120 (not folded, section 10).
- Together they add up: warm router 5.27 -> 2.96 s (granite), 5.43 -> 3.22 s (smollm2); cold the same as COLD alone. No row is slower with
  both than with either alone. The A/A control (n2 against n) is within 0.5% on every row.

## 7. Timing (b): every round 28 switch on against all off

`scripts/r28-fold/ab_all.sh` on the tree of 0070 to 0080 (r28-fold 7afc0f69's content, the rig's `~/r28/fold`): one process at a time, vCPUs
0-7, the driver's compile cache warm, 3 rounds not kept (the router's training runs, LOAD's record), then 5 alternating rounds, the order rotated
and reversed round by round, every variant its own `VGPU_HOST_GPU_ROUTE_DIR`. Ran 01:07 to 02:05Z on 2026-12-12.

- `native`: the program on the A10G with no simulator (the ceiling). `off` / `off2` (A/A): turbo with the card, the router deciding, no round 28
  switch. `on`: the same with LAUNCHQ, PASSTHRU, MEMTRACK, LOAD, COLD, LIBS2, SETTLE2, TORCHK = 1. `all_off` / `all_on`: the same two with
  card-first admission (`VGPU_HOST_GPU_ALL=1`). `on_fz` / `all_on_fz` (Ollama 0.21 rows): `on` / `all_on` with ggml's fusion on and
  `VGPU_HOST_GPU_FUSION=1`; every other variant of those rows, native too, runs with `GGML_CUDA_DISABLE_FUSION=1`. qwen3.5:4b runs on Ollama
  0.40.21 as it ships (fusion not switched).
- Ollama rows: a fresh server a run; the first request streamed (first token, the model's load in it), 20 warm prefills, one warm decode of 256
  tokens (temperature 0, seed 1, top_k 1: the text), one more streamed request (warm first token). mini-B: `scripts/r26/ab26.py`
  (`--hidden 1024 --layers 12 ... --prompt 128 --new 32`). Torch: `scripts/r28-libs2/decide.py`, the median call of 5 after a first call, its own
  variants with `ROUTE_DIR=off` (`libs` = LIBS2 + SETTLE2 + TORCHK).

Medians [min, max] of 5. Data and the full tables: `docs/fold-r28-data/aball/` (`table.md`).

### Ollama and mini-Ergo, whole run (seconds) and decode (tok/s)

| row | native | off | off2 (A/A) | on | all_off | all_on | on_fz | all_on_fz |
|---|---|---|---|---|---|---|---|---|
| granite3.1-moe:1b, whole run | 5.06 | 15.25 [14.91, 15.54] | 15.31 | 7.25 [7.01, 7.30] | 11.09 | 9.42 [9.39, 9.46] | 6.87 [6.64, 7.68] | 9.01 |
| granite, decode | 331.4 | 157.2 [155.2, 159.7] | 158.0 | 254.6 [251.2, 255.1] | 157.6 | 259.1 | 323.5 [320.0, 324.2] | 330.8 |
| granite, prefill | 13762 | 936 | 932 | 6151 | 3421 | 6890 | 6972 [2959, 7137] | 7119 |
| smollm2:135m, whole run | 4.15 | 11.37 [11.34, 11.39] | 11.35 | 4.86 [4.85, 4.88] | 7.73 | 6.74 [6.70, 6.76] | 4.77 | 6.63 |
| smollm2:135m, decode | 541.3 | 311.7 [310.0, 314.9] | 312.8 | 428.8 [426.5, 430.6] | 311.4 | 427.2 | 488.9 [488.1, 490.6] | 488.9 |
| smollm2:135m, prefill | 30505 | 4003 | 4001 | 12198 | 4020 | 12247 | 12243 | 12447 |
| qwen3.5:4b (0.40.21), whole run | 12.16 | 25.66 [25.58, 25.71] | 25.66 | 15.98 [15.95, 16.27] | 23.70 | 20.81 [20.76, 20.83] | - | - |
| qwen3.5:4b, decode | 98.2 | 76.0 [75.7, 76.1] | 75.9 | 80.0 [79.8, 80.1] | 77.0 | 83.2 [82.9, 83.5] | - | - |
| qwen3.5:4b, prefill | 2454 | 708 | 710 | 1293 | 886 | 1452 | - | - |
| mini-B, whole run | 5.97 | 9.69 [9.60, 9.72] | 9.70 | 7.93 [7.56, 7.96] | 8.83 | 7.88 [7.48, 7.94] | - | - |
| mini-B, decode | 27.2 | 8.80 [8.69, 8.99] | 8.75 | 15.51 [15.17, 15.59] | 10.40 | 15.77 [15.48, 15.88] | - | - |
| mini-B, prefill | 214.9 | 79.9 | 80.2 | 79.4 | 80.5 | 79.2 | - | - |

Speed-ups, whole run (time off / time on): granite 2.10x (router) and 1.18x (card-first); smollm2:135m 2.34x and 1.15x; qwen3.5:4b 1.61x and
1.14x; mini-B 1.22x and 1.12x. The A/A control is within 0.5% on every whole-run and decode cell. Native is still 1.17x (smollm2:135m) to 1.43x
(granite) faster than `on` over the whole run, 1.30x / 1.26x / 1.23x / 1.75x in decode.

First token (load in it), seconds: granite `on` 2.50 against `all_on` 4.01; smollm2:135m 1.49 against 2.46 (`off` 4.04 and 2.85). Under
`ALL=1` LOAD's record is never written (part AA's finding: no route directory), so `all_on`'s first request pays what LOAD saves under the
router; patch 0083's fix (folded in section 9, not in this timing's tree) makes the directory.

Outputs: every variant of every Ollama row gave the `off` text in all 5 runs, except the fusion variants: ggml's fused kernels round differently,
so `on_fz` and `all_on_fz` give another text (on granite it leaves the fusion-off text at character 272 of 1039; on smollm2:135m the fused and
unfused texts are the same). `all_on_fz` gave one text in 5 runs on both rows; `on_fz` on granite gave two (section 8, FUSION). mini-B's sha is
over the logits (the card's bits): `off` and `off2` gave 5 different shas in 5 runs (the router's run-to-run choices, part V's subject), `on`
and `all_off` one each, `all_on` three.

### Torch (ms a call, the median call of 5)

| case | off | off2 (A/A) | libs (LIBS2+SETTLE2+TORCHK) | on (the eight) | native |
|---|---|---|---|---|---|
| ResNet-50 | 652.6 [649.1, 656.6] | 653.2 | 20.2 [19.6, 20.4] | 19.6 [19.0, 19.6] | 11.1 |
| UNet step | 850.0 [845.6, 852.4] | 852.9 | 32.5 [32.1, 32.6] | 28.4 [28.2, 29.1] | 16.6 |
| ResNet-50, process s | 6.32 | 6.35 | 2.74 | 2.73 | 2.52 |
| UNet step, process s | 7.68 | 7.69 | 3.12 | 3.09 | 2.62 |

32x (ResNet-50) and 26x (UNet) per call with the three library switches, 33x and 30x with all eight; 1.8x and 1.7x from native. One output
hash per variant (the UNet's `off` gave two in 5 runs: 0061's per-call timing choices, part V's item 2); `libs` and `on` differ from `off` in
bits (the card's library), against native by the worst relative differences of the smoke (section 5: 2.2e-5 to 7.4e-4).

## 8. Recommended default per switch, from the data

What each recommendation rests on: the fold's own timings on the A10G (sections 6 and 7: the switches together, LOAD and COLD apart), the
fusion repeat (below), and each part's own A/B (its doc) where the fold did not time the switch alone. Patch 0090 writes the rows marked **on**
into the code (an unset switch reads as `1`; a set value, `0` included, is kept; `VGPU_HOST_GPU_DEFAULTS=0` gives every round 28 switch its old
default back). What a user gets with nothing set is section 11.

| switch | recommendation | why (measured; estimates labelled) |
|---|---|---|
| `VGPU_HOST_GPU_LAUNCHQ` (0071) | **on** | In every `on` and `all_on` row of timing (b), all faster and with the `off` text (the eight together; not timed alone here). Part O's A/B: faster or equal on every row it measured, no result changed (one card, one driver, no multi-card card run) |
| `VGPU_HOST_GPU_PASSTHRU` (0077) | **on** (with LAUNCHQ) | The same bundle; part U: with `ALL=1` faster or equal on every row it measured, the same output; it does nothing without card-first admission (the router's card policy or `ALL=1`); never measured without 0071. The fusion guard and plan fixes of section 3 are what make it safe with FUSION |
| `VGPU_HOST_GPU_LOAD` (0074) | **on** | Timing (a): whole run 1.71x (granite) and 1.63x (smollm2) less with a warm record under the router, never slower. Under `ALL=1` it did nothing because its record was never written; 0083's fix (folded) makes the directory. The fold did not time `all_on` again with 0083 |
| `VGPU_HOST_GPU_COLD` (0075) | **on** | Timing (a): cold first token 45.0 -> 5.6 s and whole run 6.8x / 7.2x less; warm whole run 1.7% less. Cost on a cold cache: the 2nd and 3rd requests' prefill (263 against 1195 tok/s) while the background compiles finish; decode unchanged |
| `VGPU_HOST_GPU_FUSION` (0076) | **on**, with ggml's fusion left on (drop `GGML_CUDA_DISABLE_FUSION=1` from the recipes) | Timing (b): decode 255 -> 323 tok/s on granite (native 331) and 429 -> 489 on smollm2:135m; whole run 7.25 -> 6.87 s and 4.86 -> 4.77 s. The fusion repeat: one text in 10 of 10 runs for both the router and ALL=1. The one odd text in timing (b) is a contested token, not a guard miss (below). The text differs from the fusion-off text (the fused kernels round differently, as the real card's do) |
| `VGPU_HOST_GPU_GRAPH_PDL` (0070, on unless `=0`) | **on** (as it is) | Not exercised on the A10G (sm_86 has no programmatic edges). Part N's RTX PRO 6000 rows; the fold's copy-node edge fix (section 3, item 5) is unit tested only |
| `VGPU_HOST_GPU_LIBS2` + `SETTLE2` + `TORCHK` (0073, 0079, 0080) | **on, the three together** | Torch rows: ResNet-50 652.6 -> 20.2 ms a call (32x), the UNet step 850.0 -> 32.5 ms (26x), process 6.32 -> 2.74 s and 7.68 -> 3.12 s; the worst relative difference against native 2.2e-5 to 7.4e-4 (smoke). Part W found SETTLE2 is what keeps cholesky from being slower with LIBS2; TORCHK needs both. The Ollama and mini-B rows carry them in `on` with no change to their text |
| `VGPU_HOST_GPU_MEMTRACK` (0072) | off (with ROUTE2, as part P asked) | In timing (b)'s bundle with no harm on any row; with ROUTE2 on top of the defaults in section 11 (mixed, see ROUTE2). Not timed alone by the fold |
| `VGPU_HOST_GPU_LEAN` (0081) | **on with PASSTHRU** (small gain) | Part Y's A/B: decode 3.5% (qwen3.5:4b), 4.7% (granite), 5.6% (smollm2:135m), mini-B no measured gain; same text and sha. The fold did not time it (it went in after timing (b)). Part Y's caveat: `VGPU_TRACE` (its section 2) |
| `VGPU_HOST_GPU_MULTI2`, `VGPU_HOST_GPU_MULTI2_PEER` (0082) | off | Part Z's recommendation (its section 4); measured on two L4s only, not by the fold |
| `VGPU_HOST_GPU_BIGCARD` (0069) | off | Part M: on the RTX PRO 6000 the router put 0 launches on the card with it; `ALL=1 BIGCARD=1` decodes mini-B 25% faster but is slower over the whole run (5.49 against 4.74 s). Part N: real Ergo with ALL + BIGCARD + MEMTRACK + LAUNCHQ + PASSTHRU ran 13.4 s a group against 0.0965 s CPU-only and 0.0092 s native (864 card and 576 simulator launches, 1152 side changes, 25 GiB moved) |
| `VGPU_HOST_GPU_ALL` | never a default | Timing (b): `all_on` is slower over the whole run than the router's `on` on every Ollama row (granite 9.42 against 7.25 s, smollm2:135m 6.74 against 4.86, qwen3.5:4b 20.81 against 15.98), equal on mini-B (7.88 against 7.93). Part N's Ergo row above |
| `VGPU_HOST_GPU_CALLABS` (0085) | **on** (main's decision from part AC's report) | Part AC on the RTX PRO 6000: faster on every Qwen4 row with the same token ids (460 kernels refused before, 0 with it; steady decode 0.28 to 6.1 tok/s); it acts only on the card's own image and admitted callees (`TURBO_OFF=assert` still refuses); it is what lets ROUTE2 learn the card on Qwen4; 140 files 0 different off and on. Not timed by the fold (no Qwen4 on the A10G) |
| `VGPU_HOST_GPU_PARSE1`, `VGPU_HOST_GPU_GRAPHSHAPE` (0084) | **on** both (part AE's recommendation) | Part AE on the RTX PRO 6000: PARSE1 cuts the first request with LOAD=1 from 1.35 to 0.985 s; GRAPHSHAPE adds 2-3% to decode (16 of 16 decode graphs patched, no refusals). Not timed alone by the fold (section 11 times them in the defaults) |
| `VGPU_HOST_GPU_PREFILL120`, `VGPU_HOST_GPU_PARSE_ONCE` (0083) | PREFILL120 off, PARSE_ONCE **on** (part AA's recommendation) | Not timed by the fold. 0083's bounded line search in the PTX parser has no switch (byte-identical output on 21 modules, part AA) |
| `VGPU_HOST_GPU_ROUTE2` (0078) | off (with MEMTRACK) | Section 11: on top of the defaults it is 1.6 to 3.0% faster on three rows and 6.3% slower on smollm2:135m (3 rounds), so it does not earn the default yet. Part V: one policy per run removes the router's run-to-run text changes; part AB: the crash fixed (20 of 20 granite runs, one text, L4); part AC: it learns the card on Qwen4 with CALLABS |

Main's working list, checked: LAUNCHQ, PASSTHRU, LOAD, COLD, FUSION, GRAPH_PDL on: confirmed by the data above (GRAPH_PDL from part N only).
LIBS2 + SETTLE2 + TORCHK together: confirmed. MEMTRACK only with ROUTE2, and ROUTE2 off for now (section 11). LEAN small gain:
confirmed from part Y's numbers (not re-timed here). BIGCARD off: confirmed from parts M and N. ALL never a default: confirmed.

### FUSION: the one different text

Timing (b): `on_fz` on granite (the router, the eight switches, FUSION, ggml's fusion on) gave the fusion text in 4 runs and another text in one
(round 1). That run's decode leaves the others at character 116 of 1039, token 32: `"That's a good idea," replied the navigator. "` then
`We'll need to cross the treacherous waters...` instead of `But be careful not to get lost...`. Both continue coherently.

The repeat (`scripts/r28-fold/fz_repeat.sh`, `docs/fold-r28-data/fzrep/`, 02:05 to 02:12Z, the same tree): 10 alternating runs each of
`on_fz`, `all_on_fz` and `on` (the router with fusion off). `on_fz` and `on` started from copies of timing (b)'s trained route directories.
The router's summary line was asked for (`VGPU_QUIET` unset), but Ollama's runner never reaches the exit hook that prints it, so the route
record was snapshotted after every run instead (`route-snap.txt`). Results:

- One text per variant in 10 of 10 runs. `on_fz` and `all_on_fz` give the fusion text (the same as timing (b)'s other 9 fusion runs); `on` gives
  the fusion-off text. Over both timings: 1 different text in 15 router+fusion runs, 0 in 15 card-first+fusion runs, 0 in 15 router runs
  without fusion.
- The router: the record changed the same way after every run (the gate on the card, its count up by one; the steady policy `default`); no
  run chose another policy. Timing (b) did not snapshot round 1, so a different choice in that run can be neither shown nor ruled out.
- A guard miss looks different: without the guard smollm2:135m gave a different broken text in every run (section 5). This was one coherent
  continuation, once.
- A near tie: at token 32 the chosen `But` has a raw log-probability of -1.72 (p = 0.18), and Ollama lists another token above it; `But` wins
  only after Ollama's sampler adjustment (its default repeat penalty). The same is true at 30 of the 256 decoded tokens. A choice that close
  is flipped by a low-bit difference in the logits; which difference it was in that run was not caught.

So the different text is a contested token, not a wrong answer, and FUSION's recommendation stands: on.

## 9. The parts added after timing (b), one at a time: 0081, 0069, 0083, 0078, 0082, 0084, 0085, 0090

Each part was restacked on top of the ones before it (section 1), then the whole tree at that commit was built on the rig incrementally
(`scripts/r28-fold/add.sh`: the archive of the commit, `sync.sh`, the rebuild) and checked as in section 4: the workflow's unit lists, the ten
stand-in suites, and the 140-file proof against `r28-base` (`scripts/r28-libs2/prove.sh`, simple mode and card-less turbo, file by file). A failed
step stops the list. Outputs: `docs/fold-r28-data/add-<NNNN>/` (`checks.out`, `prove.out`, `sync-fold.files`) and `docs/fold-r28-data/ADD`.
The commits named are the fold-side commits as built; each was pushed as a merge onto `r28-fold` after its proof passed.

| part | commit built | unit (turbo list / host_gpu list) | stand-in suites | 140-file proof | finished (UTC) |
|---|---|---|---|---|---|
| 0081 lean | 017fdc48 | 95/95, 11/11 | 10 of 10 rc=0 | 140 files, 0 different | 02:49:59 |
| 0069 bigcard | 6e455799 | 95/95, 11/11 | 10 of 10 rc=0 | 140 files, 0 different | 03:17:58 |
| 0083 prefill120 | a6634566 | 96/96, 11/11 | 10 of 10 rc=0 | 140 files, 0 different | 03:41:44 |
| 0078 route2 (with AB's fix; steps 78 and 78b) | 7a3b216e | 97/97, 11/11 | 10 of 10 rc=0 | 140 files, 0 different | 04:12:42 |
| 0082 multi2 | 5a4f6b72 | 98/98, 11/11 | 10 of 10 rc=0 | 140 files, 0 different | 04:43:41 |
| 0084 prefill2 | 8fb7853f | 100/100, 11/11 (with `test_turbo_defaults_r28`, whose overlay files were already in that commit) | 10 of 10 rc=0 | 140 files, 0 different | 05:08:18 |
| 0085 qwen4-call | 053dbf86 | 101/101, 11/11 | 10 of 10 rc=0 | 140 files, 0 different | 05:39:18 |
| 0090 defaults (nothing set: the new defaults in the proof) | 34425321 | 101/101, 11/11 | 10 of 10 rc=0 (each suite with `VGPU_HOST_GPU_DEFAULTS=0`, step 90 with the new defaults) | 140 files, 0 different | 06:19:12 |

The first queued 0090 (4e8ade85, written before 0085 came) was stopped before its build when 0085 was folded (`ADD` says SUPERSEDED); the 0090 in
the table is the one written on top of 0085. `turbo/tools/check.sh` passed on every stack (615 files), and `apply.sh` gave the stack's tree each time.

Stand-in step 59b (0085, `k_assert2`), its output kept (`docs/fold-r28-data/step59b/`, the stub suite run again on the 0085 tree with its work
directory kept, rc=0): `ca_off` (no CALLABS) refuses the kernel (`class=never insn=CALL.ABS.NOINC R2`, 0 card launches); `ca_on` runs it on the card
(1 launch, `host_gpu_callabs: on=1 admitted_calls=1 kernels=1`) and prints the mode-off line (`mode=assert2ok sync=0 copy=0 later_call=0`); `ca_fire`
asserts on the card (error 710) and the program sees 710 as in the simulator; `ca_aoff` (CALLABS with `VGPU_HOST_GPU_TURBO_OFF=assert`) keeps the launch in the simulator (0 card launches), same output.

## 9b. 0086 ergocard, added after the fold (branch r28-fold-ergo)

Part AD's patch (`turbo/docs/ergocard-r28.md`, branch r28-ergocard b400c8fe's 0086, cut on r28-foldn 63a86703) was restacked on r28-fold 66fdb87f by part
AD on its own rig (g7e.4xlarge, RTX PRO 6000), since the fold's rig was gone:
- `parts.txt` gets `0086 ergocard origin/r28-ergocard @63a86703`;
- `restack.sh prepare / merge / emit` with `OVERLAY_OLD=492b1ced OVERLAY_NEW_PARTS=0070`, as in section 1. 0069 to 0085 come out byte for byte as
  before.

s0086 conflicted in three files (rerere keeps the resolutions):
- `run_host_gpu_stub.sh`: the header line and step 86. Both sides are kept, and step 86 is after step 83.
- `host_gpu.cpp`: the include, members and summary lines next to 0083/0084's. Both sides are kept.
- `host_gpu_r26_libs_members.inc`: 0086's condition on the measured rule (`r28ergocard_rule_keeps`) is now the last term of the rule inside 0078's
  `r28_host`. Under ERGOCARD with ALL the rule is not asked; ROUTE2's fixed pick and TORCHK's no-rule are kept as they were.

0090 was applied to the new tip by hand. Its only conflict was the stub-suite context: step 90 now follows step 86. It was emitted again, and the
change is in context lines only. **ERGOCARD is not in 0090's list**: it matters only with ALL, which stays off. Part AD's router run found that
route2 does not pick the card for Ergo on its own: it prices whole runs, and Ergo's run is mostly weight loading (`turbo/docs/ergocard-r28.md` section 4).

The overlay files `host_gpu_r28_ergocard.hpp`, `host_gpu_r28_ergocard_members.inc`, `test_turbo_r28_ergocard.cpp` and `host_gpu_r28_ergocard.cu` were
added, along with the unit test in both workflow lists and rows in `turbo/README.md` and `turbo/docs/upstream-sync.md`. `apply.sh` gives the scratch
stack's tip file for file.

Checks on the rig, on a clean build of r28-fold-ergo affaffc9 (`scripts/r28-fold/add0086.sh`; `docs/fold-r28-data/add-0086/`):

| commit built | unit (turbo list / host_gpu list) | stand-in suites | 140-file proof | check.sh |
|---|---|---|---|---|
| affaffc9 (nothing set: 0090's defaults in force) | 102/102, 11/11 | 10 of 10 rc=0 (step 86 ran, not skipped) | against r28-foldn 63a86703's build: files=140 different=0 | 615 files |

The proof's reference is r28-foldn, not r28-base: no r28-base build was on this rig, and the fold had already proved its stack against r28-base
with 0 different.

## 10. Not folded, and what was not tested

| part | patch | state |
|---|---|---|
| ergocard (part AD) | 0086 | Still being built when this fold ended; its number is kept (README) |
| 0070's later version (r28-foldn, commit 193c0364: the stmatrix refusal for cards older than sm_90) | - | Left out on main's word; the fold's 0070 is r28-models 688fa74b |
| graph120 (part AA's item 1: qwen3.5:4b's graphs never reaching the card-graph learner on sm_120) | - | No patch seen by the fold; part AA's item 2 came as 0083 (folded) |

Not tested by the fold:

- LAUNCHQ, PASSTHRU, MEMTRACK, LIBS2, SETTLE2, TORCHK each alone (only together, timing (b); each part's own A/B is in its doc). LEAN, BIGCARD,
  MULTI2 and PREFILL120 were not timed by the fold; PARSE_ONCE, PARSE1, GRAPHSHAPE and CALLABS only inside the defaults (section 11). Their
  proofs are section 9.
- CALLABS's own effect (Qwen4 on sm_120) and MULTI2 (two cards): not runnable on the A10G; the stand-in steps only.
- `all_on` (`ALL=1`) with 0083's record-directory fix was not timed again (`ALL` is never a default).
- Any card but the A10G (sm_86): no programmatic edges, no sm_90+ forms (GRAPH_PDL and BIGCARD rest on parts N and M); no multi-card run.
- The FUSION near tie: which low-bit difference flipped token 32 in timing (b)'s round 1 was not caught.
- mini-Ergo ids under the router in timing (b): the record keeps the logits' sha only (the smoke compared ids: unchanged).

## 11. What a user gets with no switch set (the 0090 build)

`scripts/r28-fold/ab_dflt.sh` on the tree of 0090 (r28-fold 34425321 as built), A10G, 06:19 to 06:39Z: 2 warm rounds not kept, then 3 kept,
alternating and rotated; every variant has its own route directory. Variants: `native` (the real card, as it ships: ggml-cuda's fusion on);
`old` = `VGPU_HOST_GPU_DEFAULTS=0` (every round 28 switch off, as before the fold; on the Ollama 0.21 rows with `GGML_CUDA_DISABLE_FUSION=1`,
the recipe before 0076); `dflt` = nothing set; `dflt_r2` = nothing set plus `VGPU_HOST_GPU_ROUTE2=1 VGPU_HOST_GPU_MEMTRACK=1`. Data and
table: `docs/fold-r28-data/dflt/` (`scripts/r28-fold/dflt_table.py`). Medians of 3 rounds; Ollama 0.40.21 (qwen3.5:4b) reports no first-token time.

#### granite (Ollama; median of 3 rounds)

| variant | whole run s | first token s | prefill tok/s | decode tok/s | texts (distinct) | same text as old |
|---|---|---|---|---|---|---|
| old | 14.98 | 3.75 | 909 | 158.9 | 1 | 3/3 |
| dflt | 6.34 | 2.02 | 6764 | 328.1 | 1 | 0/3 |
| dflt_r2 | 6.24 | 2.03 | 6913 | 334.6 | 1 | 0/3 |
| native | 4.88 | 1.52 | 14537 | 414.2 | 1 | 0/3 |

#### smollm2-135m (Ollama; median of 3 rounds)

| variant | whole run s | first token s | prefill tok/s | decode tok/s | texts (distinct) | same text as old |
|---|---|---|---|---|---|---|
| old | 7.43 | 2.32 | 3989 | 313.1 | 1 | 3/3 |
| dflt | 4.44 | 1.24 | 12293 | 489.3 | 1 | 3/3 |
| dflt_r2 | 4.72 | 1.36 | 12155 | 488.2 | 1 | 3/3 |
| native | 4.12 | 1.27 | 31501 | 624.9 | 3 | 0/3 |

#### qwen35-4b (Ollama; median of 3 rounds)

| variant | whole run s | first token s | prefill tok/s | decode tok/s | texts (distinct) | same text as old |
|---|---|---|---|---|---|---|
| old | 24.43 | - | 666 | 74.7 | 1 | 3/3 |
| dflt | 14.77 | - | 1368 | 81.7 | 1 | 3/3 |
| dflt_r2 | 14.32 | - | 1514 | 84.8 | 1 | 3/3 |
| native | 12.24 | - | 2450 | 98.2 | 1 | 3/3 |

#### mini-B (mini-Ergo, torch; median)

| variant | whole run s | prefill s | decode tok/s | logits sha |
|---|---|---|---|---|
| old | 9.80 | 1.616 | 8.6 | 3a58b7e5a934389b 645ecbf28ef9a9fe ee0e1706854daaf7 |
| dflt | 8.76 | 1.541 | 11.6 | 3334c10ba08f59cc 9fdf2485bf2644e0 a33f2249b0de0c9f |
| dflt_r2 | 8.54 | 2.197 | 15.1 | 45074d7b0fa41fcd bcbca00b635c34e3 cb47f25f8db2fcf9 |
| native | 5.96 | 0.612 | 27.2 | dba1639d808a13e2 |

#### ResNet-50 (decide.py, median call of 5 after a first call; median over rounds)

| variant | process s | first call ms | median call ms | out hash | rc |
|---|---|---|---|---|---|
| old | 6.40 | 928.5 | 662.5 | e3c049a3bf2675c3 | 0 |
| dflt | 2.74 | 495.8 | 19.6 | b7b1aab546039a99 | 0 |
| native | 2.54 | 297.0 | 11.2 | 3366868d478643a3 | 0 |

What changes for the user (medians, measured):

- granite3.1-moe:1b: whole run 14.98 -> 6.34 s (2.4x less; native 4.88), decode 159 -> 328 tok/s (native 414 on this run), first token 3.75 -> 2.02 s.
  The text is the real card's own text with ggml's fusion on (the same as `native` and as timing (b)'s fusion runs), not the old fusion-off text.
- smollm2:135m: 7.43 -> 4.44 s (native 4.12), decode 313 -> 489 tok/s; the same text as `old` in every run. (`native` gave 3 texts in 3 runs:
  the real card is not deterministic here; all three leave the simulator's text within the first 10 characters.)
- qwen3.5:4b (Ollama 0.40.21): 24.43 -> 14.77 s (native 12.24), prefill 666 -> 1368 tok/s, decode 74.7 -> 81.7; the same text as `old` and native.
- mini-B: 9.80 -> 8.76 s (native 5.96), decode 8.6 -> 11.6 tok/s. Its logits' sha differs run to run in every simulated variant (the router's
  choices change between runs, section 5); not a defaults effect.
- ResNet-50: a call 662.5 -> 19.6 ms (native 11.2), the process 6.40 -> 2.74 s (native 2.54); the output hash is the one timing (b)'s `on` gave.

ROUTE2 + MEMTRACK on top of the defaults: whole run granite 6.34 -> 6.24 s (-1.6%), smollm2:135m 4.44 -> 4.72 (+6.3%, slower), qwen3.5:4b 14.77 ->
14.32 (-3.0%), mini-B 8.76 -> 8.54 (-2.5%); texts the same as `dflt`. Three rounds, mixed signs, and slower on one row: this does not show that
part V's router should replace 0067's by default here, so ROUTE2 (and MEMTRACK with it) stays off in 0090. Part AC's finding that ROUTE2 learns
the card on Qwen4 with CALLABS is a reason to look again on that model (not runnable on the A10G).

The stand-in suites with the new defaults in force (`VGPU_HOST_GPU_DEFAULTS=1` over each suite's own pin; a diagnostic, not a gate:
`docs/fold-r28-data/dflt-suites/`): alt, vmm and warm_exit pass; multi (2 checks), stub (12), graph (9), r28_libs2 (2), r28_settle (4),
r28_torchk (6) and fusion (4) fail, every one at a step that runs a program "with the switch unset" as its baseline and expects that switch off:
a LAUNCHQ, PASSTHRU, LOAD, COLD, GRAPHSHAPE, LIBS2, SETTLE2, TORCHK, CALLABS or FUSION line, mark, split, copy node or extra graph launch where
the step expects none, and two outputs that differ because the stand-in card library and the stand-in fused kernels compute a marker result to show
the card ran the call (`out_is_in_plus_one=1`, fusion's `result 'first'`). One is a designed difference: with COLD on, a retargeted module's
failed JIT is tried again as the whole module (part S's fallback), which the round 27 JIT step counts as a retry. No failure is a wrong result
of a real computation; the gate for that is the 140-file proof, which ran with the defaults (section 9, 0090: 0 different). This is why each
suite pins `VGPU_HOST_GPU_DEFAULTS=0` and step 90 tests the defaults.

