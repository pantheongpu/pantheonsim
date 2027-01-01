# Real Ergo on the card: why 576 launches stayed in the simulator (round 28 part AD, patch 0086)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r28-ergocard` off `r28-foldn` 63a86703, patch `turbo/patches/0086-ergocard.patch` on top of foldn's last patch (0081). New files are under
`turbo/files/`. Switch `VGPU_HOST_GPU_ERGOCARD` (default **off**). It does something only while the card-first admission is on: `VGPU_HOST_GPU_ALL=1`,
or the router's card policy, which sets the same flag.

Rig: g7e.4xlarge, NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GB), 16 vCPU, 128 GiB, us-east-2 (part N's rig, 18.219.41.56). The program is
`scripts/r16/ergo_real.cu` on real Ergo layers 4-12 (9 layers, 81.4 GiB of weights on the device), built for sm_120a and simulated as
`nvidia/rtx-pro-6000-server`. "s/group" is ergo_real's `group_s`: one decode token through the 9 layers, at context 512 and context 32768.
All numbers below were measured on this rig and are compared only with each other.

## 1. What kept the 576 launches (task 1)

Part N's row (ALL+BIGCARD+MEMTRACK+LAUNCHQ+PASSTHRU+LIBS2+SETTLE2, called "ALL-set" below) gave these counts:
- 864 launches on the card, 576 in the simulator, and no refusal reason counted (0 never, 0 too small, 0 unsupported, 0 failed);
- 1,152 side changes, 25 GiB moved;
- 13.4 s/group, against 0.0965 s/group for turbo with no card.

A run with `VGPU_HOST_GPU_LOG=1` on 2 layers (`ergocard-r28-data/diag/d-b2-log.log`) prints a line for every launch except `mxfp4_gemv`, the MXFP4
expert kernel (64 launches per layer: 576 = 9 x 64).

What keeps them is **round 18's order switch** (patch 0036, `VGPU_HOST_GPU_FP4_ORDER`). Its default is host first (`kFp4OrderHostDefault = true`,
turbo/docs/card-rule.md section 4, measured on an L4 with bench_fp4). In `try_launch`, a launch of a kernel with the E2M1 unpack and six arguments returns to
the simulator before the card path is asked:
- the router has nothing to say about it;
- it is not a refusal, so `host_gpu:` and `host_gpu_refusals:` do not count it;
- it is counted only in `host_gpu_split kept_order=576` and `host_gpu_rates kept_fp4=576`.

Each kept launch reads activations the card wrote and writes a result the card reads next:
- memtrack flips all of the card's memory to the simulator (`flip_s` 14.4 s);
- the next card launch pushes it back.

| reason, per kernel (Ergo 9 layers, ALL-set) | launches |
|---|---:|
| `_Z10mxfp4_gemvPKhS0_PKtPfii`: order switch (fp4) | 576 |
| every other kernel (`k_rms`, `k_relu2`, `k_qk`, `k_combine`) | 0 kept |

Two more paths sent work back to the host and cost memory moves (2-layer runs, `diag/d-b2-fp4card.log`, `diag/d-b2-force.log`):
- **Card attention (0034's `ops_run`) brings everything back first.** Under ALL, `ops_run` calls `reset_for_simulator()` before every cuDNN attention.
  Memtrack then flips the whole live set. The next cuBLAS product finds `card_resident_count == 0`, so it does not step aside to the held path (0060).
  It goes to the card's cuBLAS (0061 `lib_call`), which pushes its 128 MiB `wo` operator again: 72 ms per call.
  With `VGPU_HOST_GPU_LIBS_FORCE=1` all 8 calls went to the card and `wo_gate_s` stayed 0.085 s per layer.
- **Two cost rules keep work on the host:**
  - 0036's measured rule for card operations: attention 2 of 8 "cost";
  - 0061's measured rule for cuBLAS: 5 of 6 "host by rule".

The census line added by the patch (section 2) now names each reason. It is printed in every turbo run, with the switch on or off.

## 2. What the patch changes

`VGPU_HOST_GPU_ERGOCARD=1` is engaged only while `all_on` is true and the mode is alive. When engaged:

| path | before | with the switch (engaged) |
|---|---|---|
| order switches (0036 FP4_ORDER, PTXK_ORDER) | host first keeps the MXFP4 kernel in the simulator | not asked: the kernel's own sm_120a image goes to the card |
| card operations (0034 `ops_run`: attention, Lt sums, MXFP4 kind) | `settle(); reset_for_simulator();`, then push every operand chunk that is not kept | `settle()` only; a chunk the card holds (alone or shared) is read where it is; a chunk only the simulator holds is pushed unless kept |
| their cost rule (0036 rates / 0034 `op_pays`) | asked | not asked (counted as `ops_rule_skipped`) |
| cuBLAS / cuBLASLt measured rule (0061 `lib_call`) | asked | not asked (counted as `libs_rule_skipped`) |

Off, or with ALL off, every path is the same as before the patch.

New summary line in turbo mode, printed whether the switch is on or not:

    host_gpu_ergocard: on=<switch> engaged=<now> sim=<simulated launches> route=.. fast_keep=.. order_fp4=.. order_ptxk=.. history=.. policy=..
      size=.. rent=.. refused=.. failed=.. other=.. fp4_to_card=.. ptxk_to_card=.. ops_held=.. ops_rule_skipped=.. ops_kept_mib=..
      libs_rule_skipped=.. kernels: <name>:<reason>=<n> ... (top 8)

How the census works:
- it takes a snapshot of the keep counters before each launch is decided;
- when the launch ends in the simulator, it names the first counter that moved;
- "other" means no counter moved, so no keep went uncounted.

Files:
- `turbo/files/include/vgpu/host_gpu_r28_ergocard.hpp`: the rules and the census, pure functions;
- `turbo/files/src/runtime/host_gpu_r28_ergocard_members.inc`: the runtime side;
- the patch adds:
  - in `host_gpu.cpp`: two includes, the census guard, two changed `if`s and the summary call;
  - in `host_gpu_cardops.inc`: the held path and the rule;
  - in `host_gpu_r26_libs_members.inc`: the rule;
  - step 86 in `run_host_gpu_stub.sh`.

Why the held attention is correct:
- `settle()` ends the queued launches and reads their write maps, so the residency is current;
- a chunk marked Card or Both holds the true bytes on the card;
- a chunk marked Host is pushed unless its keep mark says the card's copy is still equal;
- the unit test checks this against one plain memory over 2,000 random states and spans;
- the attention's result is written by the shim into simulated memory through the gate, as before.

## 3. A/B on real Ergo, 9 layers (task 3)

Five alternating rounds of native, cpu, default, all, allec and allec_again, with the order changed from round to round
(`scripts/r28-ergocard/ab.sh`, `table.py`; data in `ergocard-r28-data/ab/`). Each timed variant has its own `VGPU_HOST_GPU_ROUTE_DIR=off`.
"ALL-set" means `VGPU_HOST_GPU_ALL=1 BIGCARD=1 MEMTRACK=1 MEMTRACK_USER=1 LAUNCHQ=1 PASSTHRU=1 LIBS2=1 SETTLE2=1` (all `VGPU_HOST_GPU_*`), the part N
row. "cpu" is turbo with `VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent` (no card). "allec" is ALL-set plus
`VGPU_HOST_GPU_ERGOCARD=1`, and "allec_again" is the same command again, as the A/A control. Tree: `~/r28/ec` = foldn 63a86703 + 0086 (with the
fix in b400c8fe).

Values are median (min to max) over 5 runs. MiB moved counts the bytes moved at side changes. The to-card column includes the first push of the
81.4 GiB of weights.

| variant | s/group ctx 512 | s/group ctx 32768 | whole run s | side changes | MiB moved | to card MiB | back MiB | card / sim launches | checks | out hash 512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| native | 0.0092 (0.0092 to 0.0092) | 0.0104 (0.0104 to 0.0104) | 251 (177 to 280) | - | - | - | - | - | PASS 5/5 | 8e402a90eebabfc0 |
| cpu (turbo, no card) | 0.0984 (0.0974 to 0.1097) | 0.1083 (0.1072 to 0.1094) | 264 (226 to 352) | - | - | - | - | - | PASS 5/5 | dd663a3f9c76de30 |
| default (turbo, router off) | 0.0968 (0.0959 to 0.0985) | 0.1235 (0.1206 to 0.1246) | 370 (296 to 494) | 0 | 0 | 1,076 | 0 | 0 / 1440 | PASS 5/5 | dd663a3f9c76de30 |
| ALL-set | 13.35 (13.28 to 13.52) | 13.75 (13.41 to 13.76) | 434 (403 to 477) | 1,152 | 25,040 | 102,600 | 15,980 | 864 / 576 | PASS 5/5 | c95936407aaaf3b3 |
| **ALL-set + ERGOCARD** | **0.0246 (0.0245 to 0.0250)** | **0.0383 (0.0382 to 0.0386)** | 383 (313 to 408) | **0** | **0** | 84,520 | 160.7 | **1440 / 0** | PASS 5/5 | 67993af4666eaa4e |
| ALL-set + ERGOCARD again (A/A) | 0.0246 (0.0244 to 0.0249) | 0.0381 (0.0380 to 0.0384) | 384 (238 to 399) | 0 | 0 | 84,520 | 160.7 | 1440 / 0 | PASS 5/5 | 67993af4666eaa4e |

- **Against the goal.** With the switch on, the card is 4.0x faster than turbo with no card at ctx 512 (0.0984 / 0.0246) and 2.8x faster at
  ctx 32768 (0.1083 / 0.0383). It is 543x faster than the ALL-set row. It is still 2.7x native at ctx 512 and 3.7x native at ctx 32768.
- **A/A.** The two ERGOCARD rows have the same median at ctx 512 and are 0.5 % apart at ctx 32768, inside each other's range.
- **Whole run.** The whole-run time is mostly weight loading (load_s 165 to 405 s across all rows). It varies with the page cache and is not part of
  s/group.
- **Census with the switch on:**

      host_gpu_ergocard: on=1 engaged=1 sim=0 ... other=0 fp4_to_card=25 ptxk_to_card=0 ops_held=37 ops_rule_skipped=5 ops_kept_mib=2136.5 libs_rule_skipped=0

  The census sees fp4_to_card=25 before pass-through (0071) takes over; after that, the later MXFP4 launches go straight to the card.
- **Census without the switch:**
  - ALL-set: `sim=576 order_fp4=576 ... kernels: _Z10mxfp4_gemvPKhS0_PKtPfii:order_fp4=576`.
  - default: `sim=1440 fast_keep=860 order_fp4=576 policy=4`. The kernels are mxfp4_gemv:order_fp4=576, k_rms:fast_keep=467, k_relu2:fast_keep=323
    and so on.

Verify error per timed row (ergo_real's own check against an independent host reference, the same in all 5 runs of a row):

| variant | worst stage err / bound (512, 32768) | chain_rel_rms_diff_judged 512 | 32768 | chain routing same 512 | 32768 | gemv_mxfp4 err / bound 512 |
|---|---|---:|---:|---:|---:|---:|
| native | 0.5, 0.5 | 9.355e-3 | 5.728e-3 | 9/9 | 7/9 | - |
| cpu | 0.5, 0.5 | 1.513e-2 | 9.003e-3 | 9/9 | 7/9 | - |
| default | 0.5, 0.5 | 1.513e-2 | 9.003e-3 | 9/9 | 7/9 | - |
| ALL-set | 0.5, 0.5 | 8.954e-3 | 1.128e-2 | 9/9 | 7/9 | - |
| ALL-set + ERGOCARD | 0.5, 0.5 | 1.090e-2 | 1.137e-2 | 8/9 | 9/9 | 2.85e-4 |
| A/A | 0.5, 0.5 | 1.090e-2 | 1.137e-2 | 8/9 | 9/9 | 2.85e-4 |

How to read the routing columns:
- the per-layer routing is 9/9 in every row ("routing_same=9/9");
- "chain routing" follows the chained output through the layers;
- with the switch on, it first differs at layer 12, where the 8th-to-9th expert margin is 0.0025;
- native and cpu differ at ctx 32768 the same way (7/9);
- every run is a PASS.

The pre-fix round 0 (before b400c8fe) is in `ergocard-r28-data/ab-v1/`. With the switch on it gave 0.0245 / 0.0387, with attention still 34 card /
2 cost.

Where the remaining time goes with the switch on (2-layer run, layers 4 and 7, `diag/e-ec2.log`):
- 0.0054 s/group at ctx 512 and 0.0119 at ctx 32768;
- 320 / 0 launches, 18,782 MiB to the card at load, 35.7 MiB back;
- the global-attention layer takes 9.2 ms at ctx 32768 against 2.7 ms for a local layer. The card's cuDNN attention kernel itself takes about 7 ms
  of that, and `ops_rule_skipped` shows that the host path is no longer used;
- each layer's `router_shared` stage takes about 1.6 ms, because the program reads the 256 router logits back to the host. That read is part of the
  program, not of turbo.

### 3a. Two-layer evidence for the diagnosis (layers 4 and 5, ALL-set)

| run | s/group 512 | s/group 32768 | launches card / sim | out hash 512 | file |
|---|---:|---:|---:|---|---|
| as is | 3.28 | 0.95 | 64 sim kept by fp4 order | - | `diag/d-b2-log.log` |
| `VGPU_HOST_GPU_FP4_ORDER=card` | 0.2502 | 0.2043 | (wo through `lib_call`, 72 ms each) | 657cc90c3a10aa75 | `diag/d-b2-fp4card.log` |
| `+ LIBS_FORCE=1` | - | - | cuBLAS 8/8 card | - | `diag/d-b2-force.log` |
| 0086, switch on (pre-fix build) | 0.0058 | 0.0057 | 320 / 0, 0 side changes, 35.7 MiB back, cuBLAS library never loaded | - | `diag/e-ec.log` |

## 4. The router (task 4)

Tree `~/r28/ecr`: ec (foldn + 0086) with origin/r28-route2's 0078 merged by hand (the merge recipe is in section 6;
`scripts/r28-ergocard/build-ecr.sh`, `route2-libs.diff`). `test_turbo_route2_r28` gives 24/24 PASS on it.

Setup:
- `VGPU_HOST_GPU_ROUTE2=1`, no ALL, a fresh route directory per series (`scripts/r28-ergocard/route.sh`);
- 5 runs with the switch off ("before"), then 5 runs on a second fresh directory with `VGPU_HOST_GPU_ERGOCARD=1` ("after"), plus 2 more runs of
  "after" to see the choice;
- data in `ergocard-r28-data/route/`.

wall s is route2's `wall_s` (process start to exit), and busy s is its `busy_s`.

| series | run | route2 plan | policy | s/group 512 | s/group 32768 | wall s | busy s | card / sim launches | MiB to card / back | checks |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| before | 0 | cold | default | 0.1058 | 0.1188 | 376.7 | 23.5 | 0 / 1440 | 1,076 / 0 | PASS |
| before | 1 | trial | card, **ended** at unit 78 after 104.7 s | 0.1078 | 0.1237 | 475.5 | 113.9 | 6 / 1434 | 84,433 / 500,207 | PASS |
| before | 2 | trial (second card trial) | card, **ended** at unit 76 after 103.2 s | 0.1087 | 0.1218 | 489.0 | 94.1 | 5 / 1435 | 84,433 / 416,839 | PASS |
| before | 3 | choice | default | 0.1032 | 0.1203 | 371.6 | 7.9 | 0 / 1440 | 1,112 / 0 | PASS |
| before | 4 | trial | cpu | 0.0986 | 0.1113 | 363.6 | 5.7 | 0 / 1440 | 4 / 0 | PASS |
| after | 0 | cold | default | 0.0969 | 0.1217 | 374.0 | 5.6 | 0 / 1440 | 1,076 / 0 | PASS |
| after | 1 | trial | card, ran to the end | **0.0262** | **0.0399** | 373.2 | 8.4 | 1376 / 64 | 84,520 / 169.5 | PASS |
| after | 2 | trial | cpu | 0.0975 | 0.1076 | 390.6 | 5.7 | 0 / 1440 | 4 / 0 | PASS |
| after | 3 | trial (card again) | card, ran to the end | **0.0268** | **0.0398** | 383.1 | 11.2 | 1376 / 64 | 84,520 / 169.5 | PASS |
| after | 4 | trial (cpu again) | cpu | 0.0996 | 0.1101 | 388.7 | 6.0 | 0 / 1440 | 4 / 0 | PASS |
| after | 5 | choice | **default** | 0.1064 | 0.1222 | 363.5 | 12.8 | 0 / 1440 | - | PASS |
| after | 6 | choice | **default** | 0.0974 | 0.1207 | 392.6 | 6.4 | 0 / 1440 | - | PASS |

**Before the fix, the router keeps Ergo on the host.** Both card trials ended early:
- route2's `end_by_s` reads 104.7 s and 103.2 s, the time the trial was behind its reference when it ended;
- each moved 417 to 500 GiB back to the simulator (memtrack flips around the 576 MXFP4 launches the order switch keeps);
- each whole run took about 100 s more than a default run.
After the second ended trial, route2 chose default.

**After the fix, the card trial runs to the end and its decode is 3.7x faster (0.0262 against 0.0969 s/group), but the router still picks
default.** route2 prices a policy by the whole run (`choose`, `host_gpu_r28_route2.hpp`; `wall_s` once every candidate has run to its exit):
- the smaller of the first two runs: default 363.5 s, card 373.2 s, cpu 388.7 s;
- a policy replaces the choice only when it is cheaper by the 3 % margin.

Ergo's run is about 370 s of weight loading and checking. What the policy decides, two token groups, is under 0.2 s, so the card's saving (about
0.07 s at ctx 512 plus 0.08 s at ctx 32768) is far below the run-to-run noise of the load (363 to 393 s for the same policy).

route2's second rule, for "a program whose run is mostly its own start", would also need the card's units to be cheaper than default's by the
margin. The card's `busy_s` (8.4 and 11.2 s) is higher than default's (5.6 s), because busy time includes the first push of 84,520 MiB, mostly
weights, to the card.

So for this benchmark program the router's answer (default) is right by its own measure, the whole run. A model server that decodes many tokens
per load would make the card win (section 3: 0.0246 against 0.0968 s per group). The record cannot see that from Ergo's two groups.

In the 64 simulator launches of a card trial, the census reads `route=1 fast_keep=34 order_fp4=25 policy=4`. The census does not say
which unit they fall in. It counts `fp4_to_card=551` for the rest. The earlier units are likely still under the trial's start; this was not checked.

## 5. Proofs

All proofs below ran on the rig.

| proof | result | file |
|---|---|---|
| unit test `test_turbo_r28_ergocard` (6 tests; one checks 2,000 random states of the two memories) | 6/6 PASS | - |
| stub suite `run_host_gpu_stub.sh`, all steps including the new step 86 | PASS, STUB_RC=0 | `diag/stub1.log` |
| 140-file proof, base foldn 63a86703 against fin ec (foldn + 0086), switch off | files=140 different=0 | `proof/proof-off.txt` |
| 140-file proof, same, with `VGPU_HOST_GPU_ERGOCARD=1 VGPU_HOST_GPU_ALL=1` | files=140 different=0 | `proof/proof-on.txt` |
| `check.sh` | turbo layer reproduces public resolved (615 files checked) | - |
| route2 unit test on the ecr tree (task 4) | 24/24 PASS | - |

Step 86 runs a stand-in program with scale, bump and the MXFP4 GEMV copied from ergo_real, built for sm_120a, on the stub card. It checks three
runs:
- ALL=1: "8 launches ran on the card, 4 in the simulator", and the census names `mxfp4_gemv:order_fp4=4`;
- ALL=1 with ERGOCARD=1: 12 / 0, `fp4_to_card=4`;
- ERGOCARD=1 without ALL: `engaged=0`.
The outputs of all three must be equal.

The rows above first ran on the build from before the precedence fix (b400c8fe). They were all run again on a clean build of the committed patch
(`~/r28/ecv`: foldn 63a86703 + the 0086 of b400c8fe, every changed file checked against the branch by md5; `scripts/r28-ergocard/verify.sh`;
`ergocard-r28-data/verify/`): unit 6/6 PASS, stub suite rc=0, 140-file proof `files=140 different=0` with the switch off and with
`VGPU_HOST_GPU_ERGOCARD=1 VGPU_HOST_GPU_ALL=1`.

## Recommended default

Keep `VGPU_HOST_GPU_ERGOCARD` **off** by default for now, and turn it on together with `VGPU_HOST_GPU_ALL=1` (or under a router card policy).

- It does nothing unless the card-first admission is on, so turning it on costs nothing elsewhere: same bits on the 140 files with it on.
- With ALL it is the difference between 13.35 and 0.0246 s/group on real Ergo.
- It stays off by default because:
  - it is measured on one program and one card;
  - with it on, the card gives the card's bits for the MXFP4 kernel and the attention, within ergo_real's bounds;
  - the path that keeps operands where they are (the held attention) has its card-side test only in ergo_real and the unit model.
- Once a second MXFP4 or attention workload confirms it, make it implied by ALL.

## 6. Not tested, and limits

- `VGPU_HOST_GPU_VERIFY` was not run. The verify error reported is ergo_real's own check against its independent host reference (section 3).
- Only Ergo (ergo_real, layers 4-12) on the RTX PRO 6000 was measured. No other program, card, or the PTX-kernel order switch
  (`ptxk_to_card` stayed 0) was tried.
- The `libs_rule_skipped` path counted 0 on Ergo: every cuBLAS product was held (0060), so 0061's rule was never asked. It is covered only by the
  unit logic and the patch's code review, not by a measured run.
- The router tree (`ecr`) is a scratch merge and was not pushed. The merge took:
  - route2's files;
  - 0078's host_gpu hunks applied by hand;
  - route2's libs hunk merged by hand into this branch's `host_gpu_r26_libs_members.inc` (`scripts/r28-ergocard/route2-libs.diff`), because
    route2's version of that file breaks 0080-torchk;
  - 0078's stub-suite hunk dropped.
- The router was not tried with the ALL-set's other switches (BIGCARD, MEMTRACK, LAUNCHQ, PASSTHRU, LIBS2, SETTLE2) nor with ROUTE2's own
  `ROUTE_DIR` shared between series.
- The ctx 32768 gap to native (0.0383 against 0.0104) is the card's own attention kernel on the global layer (about 7 ms of 9.2 ms in the 2-layer
  run). This patch does not change it.
- Whole-run times are mostly weight loading from the page cache and vary 177 to 494 s. Use s/group for comparisons.
