# Round 36 plan (started 2026-12-22)

User 2026-12-22: "what's next for gpu offloading?" ... "work on all of them in parallel".
AWS IS OFF-LIMITS (credits exhausted): no instances, no rigs. Hardware: the 3080 Ti host (RTX 3080 Ti sm_86 12 GB, Ryzen 5900X 24 threads, 31 GB) and
server2 (RX 6800 gfx1030 16 GB = HIP device 0; RX 6700 XT = device 1, DO NOT USE; iGPU device 2 never). One RunPod RTX 5090 (sm_120) for part Q's
last step only, rented and destroyed by main, cap $1.30 (balance $1.34).
Base for every part: origin/main b5ac3f111 (round 35 merged) or newer: fetch first. Patches apply after 0151.

## Shared-host rules (server1 user@server1, server2 user@server2)
- These are shared boxes: GitHub Actions runners (Runner.Worker) run CI there, server2 runs production Postgres (TerraScoutX).
- Builds: `flock /tmp/r36-build.lock nice -n 19 ninja -j6` on server1 (one build at a time); server2 builds: nice -n 19, -j3, one at a time
  (flock /tmp/r36-build.lock), never more (Postgres RAM: ~7 GB free).
- Timed runs: hold `flock /tmp/r36-time.lock` on that host AND the build lock, and only when `pgrep -c Runner.Worker` is 0 and 1-min load < 3;
  re-check between rounds; never kill or pause CI or other users' processes. Waiting is fine; report if blocked > 2 h.
- Everything under ~/r36/<part>/ (server1 user B, server2 user A); shared setup in ~/r36/common on server1 (part P owns it: CUDA 13.0 toolkit
  user-local via runfile --toolkit --toolkitpath, Ollama 0.21 + 0.40 with granite3.1-moe:1b, smollm2:135m, qwen3.5:4b, llama3.1:8b, torch cu130 venv;
  see turbo/docs/srv1-r30.md and scripts/r30-srv1/). Other parts reuse ~/r36/common read-only and build their own tree in ~/r36/<part>.
- Kill only your own processes by pid; never `pkill -f ollama`. Stop by the end; delete ~/r36/<part> when done except what main asks to keep.
- No root, nothing system-wide. Disk: server1 725 GB free, server2 2.4 TB.
- server2 GPU safety: check `journalctl -k --since -1h | grep -i amdgpu` and no D-state processes first; HIP_VISIBLE_DEVICES=0 (RX 6800 only);
  every card run under `timeout`; stop at the first hang or ERR and report (a hang wedges KFD and needs the user's reboot).

## Parts
| Part | Branch | Patch | Host | Work |
|---|---|---|---|---|
| P | r36-table | 0157 (only if a fix is needed) | server1 | Owns ~/r36/common setup. (1) Time the merged round 35 defaults together on the 3080 Ti: native / defaults / DEFAULTS=0 / CPU-only on granite, smollm2, qwen3.5:4b, llama3.1:8b (Ollama), mini-B, mini-h2048, resnet50; 2 warm + 5 kept, A/A row. Find any default that loses (toggle each round 35 default off one at a time where a row loses). (2) The RTX qwen3.5:4b warm decode -6.1% vs DEFAULTS=0 (turbo/docs/retime-r35.md): does it show on the 3080 Ti; if yes find the switch and fix. Write turbo/docs/table-r36.md + data (also web-table rows in the docs/retime-r35-data/web.tsv format, card RTX 3080 Ti). |
| Q | r36-coldstart | 0152 | server1, then RunPod 5090 | (3) COLDSTART (turbo/docs/coldroute-r35.md): runs 1-3 -47% but runs 4-7 +15% because the default trial pays helper finalization; make the router not price trials that waited on background compiles/helpers so COLDSTART can be a default (on sm_86 and generally); 7-run sequences from empty history, mini-B, mini-h2048, granite, llama. (8) SECONDRUN auto-on with ALL on sm_100+ (turbo/docs/secondrun-r35.md): implement; the final check runs on one RunPod RTX 5090 main rents when you ask (have the built tree ready on server1 first; ~1 h budget; first check userfaultfd works on the box: `VGPU` turbo needs it, round 35 part I's Vast box blocked it). |
| R | r36-resnet | 0153 | server1 | (5) resnet18's remaining gap (LIBS2_PLAN: 2.0 ms/call vs native 1.22, turbo/docs/triton-r35.md); profile where the 0.75 ms goes and cut it; same bits. |
| S | r36-keepwalk | 0154 (+0155) | server1 | (6) The keep walk (turbo/docs/qwen4b-r35.md: ~21 s left of Qwen4's cold run, the kernel's 4 KiB page walk) -> a write map per kept range (or equivalent); and the heap MADV_DONTNEED 16% of decode samples. (7) A KRENT guard so KRENT=all cannot stall weight loading (turbo/docs/qwen4b-r35.md). No 48 GB card: build and measure with what fits 12 GB (llama3.1:8b Q4, qwen3.5:4b, a torch/transformers model with ~6-8 GB of weights for the load-stall repro); Qwen4 numbers are deferred, say so. |
| T | r36-rdna2 | 0156 | server2 | (4) AMD offload on RDNA2 (RX 6800): all AMD offload work so far was MI300X/MI350X (turbo/docs/amdcard-r32.md, amdroute docs from round 34). Build, run the AMD program set (SGEMM, rocBLAS sgemm, vadd, the round 34 R set) native / card-less / AMD offload (defaults when AMD offload on); correctness first; decide whether AMD offload can be on by default for consumer RDNA2. GPU safety rules above. |

Each part: report the "decides" measurement before building; same proofs as round 35 (apply, check.sh, unit tests, stand-in suites, 140-file
proof with switches unset and DEFAULTS=0) run on its host.

## Second half (after #36 merged, 2026-12-23)

PR #36 was merged with parts T (AMD offload on RDNA2) and S (torch images refused by driver 595, KRENT guard, KEEPHUGE). The parts
still running go into one follow-up PR from branch `r36-pr2`:

| part | work | card |
|---|---|---|
| P | combined round 35/36 defaults table | RTX 3080 Ti |
| Q | COLDSTART, AFTERRUN, SECONDRUN on Blackwell | RTX PRO 6000 |
| R | resnet18 gap (patch 0153, `VGPU_HOST_GPU_CONVHOT`) | A10G, RTX 3080 Ti |
| U | Qwen4-35B-A3B on the merged code; KEEPHUGE and the KRENT guard on Qwen4; qwen3.5:4b decode re-time | RTX PRO 6000 |
| V | issue #3: persistent helper for the driver start (patch 0158, off by default) | A10G |
| W | issue #4: wrapper JIT default, 512-bit kernel on Intel, AMD PyTorch profile | CPU |

### CONVHOT on by default (fold decision, 2026-12-23)

`VGPU_HOST_GPU_CONVHOT` (patch 0153, part R) is in the default-on list from this commit. Evidence: A10G (turbo/docs/resnet-r36.md) resnet18 1.673 -> 1.462
and resnet50 3.891 -> 3.384 ms/call; RTX PRO 6000, sm_120 (part N) resnet18 0.895 -> 0.802 and resnet50 1.975 -> 1.742 ms/call (2,000-call loops,
medians of 5, A/A pairs, ranges not overlapping); output bytes the same on and off on both cards. On the RTX 3080 Ti's 50-call loop it is 0.4-1.8%
slower (cause not found). Threads (part N, sm_120, rows counted only when the card's conv library loaded; 3 off + 3 on runs per cell): resnet18 and resnet50 with 1 and 4 threads give the same bytes on and off, 0 of 3,000 calls differ from the single-thread reference; with 4 threads on different inputs the packs are mostly rebuilt, so no gain is expected there. The default was reverted once the same day while those rows were re-checked. Not tested: eager inference; the list change
itself was not timed on a card (the measurements set the switch through the environment). `VGPU_HOST_GPU_CONVHOT=0` or `VGPU_HOST_GPU_DEFAULTS=0`
turns it off.

## GRAPHWHOLE on by default (fold decision, 2026-12-23)

Part L's `VGPU_HOST_GPU_GRAPHWHOLE` (patch 0161) is now in the default list. Evidence: the A10G rows in `turbo/docs/router-r36.md` and part A4's
rows on two more cards in `turbo/docs/routerconf-r36.md`: on an RTX PRO 6000 and a T4 the CPU trial opens under the old defaults in 20 of 20
Ollama servers and is cut before it measures anything; with the switch it opens in 0 of 20. qwen3.5:4b decode on the RTX PRO 6000 5.983 ->
5.867 ms a token, ten prefills on the T4 2.217 -> 2.141 s, ranges not overlapping, texts equal native's; granite and mini-B unchanged;
proofs with the switch on: 173 of 173 unit tests, 17 of 17 stand-in suites, 140 files 0 different.

`VGPU_HOST_GPU_ROUTE_EXITCOST` stays off: no gain on either new card, an extra CPU trial once per new program (mini-B on the RTX PRO 6000
0.9 to 1.4 s over nine runs, bilateral on the T4 0.66 s), and its only measured gain is silu on the A10G (0.058 s a run). Part A4's proposed
rule (use the teardown price only to choose between sides already measured) is not built.

## EVENTTIME on by default (fold decision, 2026-12-23)

Part U's `VGPU_HOST_GPU_EVENTTIME` (patch 0157) is now in the default list. Evidence in `turbo/docs/qwen4-r36.md`: trained Qwen4 short run on an
RTX PRO 6000, 5 kept runs, 106.8 s -> 81.3 s (native 73.5 s), repeated on a later tree and on the long run, same text as native; the
autotuner makes 76k launches instead of ~270k because event times now cover the card work they follow. It neither causes nor cures the
slow first run (that is the helper left on after a card trial, patch 0177). Known cost: a program that puts an event around every kernel
runs 2 to 42 % longer (its times were wrong before). Proofs with it set: 174 of 174 unit tests, 18 of 18 stand-in suites, 140 files 0
different. Not measured together with GRAPHWHOLE. `VGPU_HOST_GPU_KEEPHUGE` stays off: its first-run gain (9 to 17 %, and 329 s against
759 s in one new-user run) is from single or 3-run rows and part S measured no gain on trained runs.

## PRINTQ and FRONT on by default (fold decision, 2026-12-23)

Part K5's `VGPU_HOST_GPU_PRINTQ` and `VGPU_HOST_GPU_FRONT` (patch 0175) are now in the default list. Evidence in `turbo/docs/prefill-r36.md`
(A10G, medians of 5, A/A beside each): llama3.1:8b prefill 1,903 -> 2,511 tok/s (native 3,890) and decode 84.2 -> 86.2; qwen3.5:4b prefill
1,720 -> 1,937 and decode 85.5 -> 89.8; granite prefill 4,614 -> 7,390. Every text equals native's; mini-B and resnet50 unchanged. Proofs
with both set: 177 of 177 unit tests, 18 of 18 stand-in suites, 140 files 0 different. Not built together with patch 0166 before this fold.

## TRAIN on by default (fold decision, 2026-12-23)

Part D4's `VGPU_HOST_GPU_TRAIN` (patch 0167) is now in the default list. Evidence in `turbo/docs/train-r36.md` (A10G, 5 kept runs, A/A beside
each): resnet18 training 269.9 -> 11.98 ms a step at batch 8 (native 10.08), 1,351 -> 33.80 at batch 32 (31.84), 7,101 -> 126.3 at batch
128 (121.0); GPT training unchanged. The worst gradient difference from native is the same with the switch off and on (2.1e-5 for
resnet18). Inference rows and mini-B unchanged with the same bytes. Proofs with it set: 177 of 177 unit tests, 18 of 18 stand-in suites,
140 files 0 different.

## Fold decision: CARDSTAY (part C4, patch 0166) stays off

Folded off by default. Qwen4's settled decode goes from 159.1 to 112.0 ms a token (native 86.0) with native's text, and loading from 65.3 to
60.4 s (native 60.0), on the RTX PRO 6000. What is missing before it can be a default: the stand-in suites were run with the switch unset only
(two of them, cardstay and torchk, state "unset means off" and need new expectations), and there is no row on a second card. Part P6's A10G rig
is asked for both.

Open from C4, not fixed: vit_b_16 training on the sm_120 card takes about 9 s a step with the defaults (native 40.8 ms), because TORCHK's
admission does not bring BIGCARD and the layer-norm backward kernel is refused; with BIGCARD, MEMTRACK, MEMTRACK_USER and CARDSTAY it is 46.5 ms.

## CARDSTAY and CARDREGS on by default

**`VGPU_HOST_GPU_CARDSTAY`** (part C4, patch 0166) is now in the default list. This replaces the decision above: part P6 ran it on a second card, an A10G
(`turbo/docs/granitetext-r36.md`, section 8; medians, 5 kept runs):

| | native | off | off (A/A) | on |
|---|---:|---:|---:|---:|
| granite3.1-moe:1b, decode ms a token | 2.57 | 3.23 | 3.24 | 3.20 |
| llama3.1:8b, decode ms a token | 11.79 | 12.49 | 12.49 | 12.39 |
| qwen3.5:4b, decode ms a token | 11.70 | 12.91 | 12.92 | 12.84 |
| mini-B, decode tokens/s | 26.95 | 15.93 | 15.88 | 16.30 |
| resnet50, ms a batch | 11.11 | 13.58 | 13.62 | 13.01 |

Only the llama3.1:8b and mini-B differences are outside the runs' spread; nothing is slower and no text changed. The gain it was made for is C4's, on the RTX PRO 6000:
Qwen4's settled decode 159.1 -> 112.0 ms a token (native 86.0). The cardstay, torchk and stub suites now expect the default. `=0` or `DEFAULTS=0` turns it off.

**`VGPU_HOST_GPU_CARDREGS`** (part P6, patch 0179) is on with it: a program that asks how many blocks of a PTX kernel fit a multiprocessor gets the card's answer, not an
estimate (2 for 3 on one of ggml's attention kernels). It costs about a second once per new driver cache and nothing measurable afterwards. It does not make granite's
text native's by itself: 7 of 12 prompts, 8 without it, all near-ties; 12 of 12 needs `VGPU_HOST_GPU_LIBS_WARM=0` too, which stays off the list (part Q6: slower on
PyTorch programs, and no general fix).

## Fold decision: TORCHFIRST (part L5, patch 0176) stays off for now

Folded off by default. A PyTorch program with no convolution starts its first run on the card: 6-layer GPT training 220.65 -> 5.87 s (native
5.56), encoder inference 14.08 -> 2.32 s, MLP training 12.08 -> 4.14 s, mini-B 10.79 -> 7.71 s on the A10G; later runs equal the defaults; the
stand-in suites pass with the switch unset and on. What is missing before it is a default: one first run with a simulated older card on an
sm_120 card (the case its fall-back rule is for; it fired only on a simulated T4), asked of part S6's rig.

## Fold decision: LIBS2_MORE (part J5, patch 0174) stays off for now

Folded off by default. It puts recurrent networks, CTC loss, grid sampling and many cuBLAS / cuSOLVER / cuSPARSE routines on the card's own
libraries: LSTM training 14,034 -> 11.3 ms a step (native 8.34) on the A10G, 29 of 31 programs faster, stand-in suites pass with the switch
unset and on. What is missing before it is a default: one confirmation on a second card generation (sm_120), asked of part Q6's rig.

## Fold decision: LATETHREADS (part H4, patch 0171) on by default

Part R6 measured the case H4 had not (a run that starts on the CPU and moves to the card midway) on the A10G: outputs equal native's in every
run, mini-B first runs, 3DCONV, granite and llama3.1:8b unchanged within the A/A, and 3 to 9 ms more on a short program that moves midway
(sc_gpu 0.706 -> 0.714 s). H4's gain is for runs planned on the CPU (pathfinder 1.088 -> 0.917 s). On by default; VGPU_HOST_GPU_LATETHREADS=0
or DEFAULTS=0 turns it off. Not tested: more than one card, programs that fork.

## Fold decision: JITEXIT (part F4, patch 0169) stays off

Folded off by default. With VGPU_TURBO_JITEXIT=1 a JIT compile still running at exit finishes in the background and the next run installs it;
warm runs of the three programs that never got their code go from 0.90-0.92 to 1.11-1.17 (time without the JIT over time with it), and the
programs more than 3% slower with the JIT drop from 30 to 7 of 114. It is off because a compiler then outlives the user's program (up to about
20 s of one core at low priority here), which is the user's decision, as with AFTERRUN. If it becomes the default, the engine's test_jit_wait and
test_jit_share must run with VGPU_TURBO_JITEXIT=0.

## Fold decision: CUTVER (part S6, patch 0182) on by default

The sm_100+ image cut (FIRSTFWD_MERC) and ROUTE_ENDCOST are on when the driver library's version is at most 620.85.02, the newest tested;
off on a newer driver, an unreadable version, and sm_90 and older. Seven-run series from an empty cache on the RTX PRO 6000, driver
620.70.10: mini-B 64.1 -> 52.6 s, mini-h2048 45.2 -> 40.9 s, resnet50 25.5 -> 21.0 s; 22,667 of 22,667 cuts load on both drivers. Part S6
proved a tree with the name in this list (unit 186/186, stand-in 19/19). VGPU_HOST_GPU_CUTVER=0, FIRSTFWD_MERC=0 or DEFAULTS=0 turn it off.
Not tested: a real driver above the bound (none exists), other sm_100+ cards.
TORCHFIRST stays off: with CUTVER on its loss on the sm_120 profile is gone (mini-B runs 1-4 37.7 -> 34.9 s), but an older card simulated on
an sm_120 card still loses 12-14 s over runs 1-4.

## Fold decision: CONVPLAN (part N6, patch 0178) stays off for now

(See "Defaults proved together" below for the sm_120 rows and why it is still off.) Folded off by default. Turbo hands the program the card's real cuDNN engine list and runs the configuration the program finalized: with
benchmark off, every convolution tested has native's bytes (432 of 432 to 504 of 504 by setting; 357-369 before), and convnext_tiny training
goes from 149.3 to 88.8 ms a step (native 75.6) on the A10G; no row slower. Off because it was measured on one card (sm_86), one cuDNN and one
PyTorch, and the stand-in suites do not run the new path (they have no cuDNN graph interface), so only card runs cover it. An sm_120
confirmation is the condition, as it was for LIBS2_MORE.

## Fold decisions after part Q6

- mini-B's differing third runs (6 of 40 on the RTX PRO 6000) are an argmax tie, not a wrong value: native's two best logits at step 12 are one
  fp16 step apart and native itself gives the other ids in a batch of 3. No fix. The run-to-run variation comes from the cuBLAS warm-up split.
- LIBS_WARM stays on: with 0 mini-B settles 0.6 s slower and texts are not fixed in general (mini-h2048 still ties in 12 of 15).
- TORCHHELP (patch 0180) is folded off: vit_b_16 training on the sm_120 card 8,954 -> 152 ms a step (48.7 with CARDSTAY; native 41.1),
  convnext_tiny 6,423 -> 44.3 (native 33.0). It, LIBS2_MORE (confirmed on sm_120 by Q6) and CONVPLAN are candidates for defaults; a proof run
  of a tree with all three in the default list is asked of Q6's rig before any of them is turned on.

## Fold decision: HELPKEEP and LAUNCHREP (part M5, patch 0177) stay off for now

Folded off by default by main; M5's rig reached its shutdown before a formal handback, and the branch (27639ac99) carried the doc, data and
proofs. The patch's include hunk in host_gpu.cpp was re-seated after 0176's line (context only). Settled mini-B on the A10G: 60.58 -> 54.47 ms a
token with both on (native 35.08); mini-h2048 33.55 -> 27.44 (native 18.53). Part C4 measured HELPKEEP on Qwen4 first runs with the router's trial
forced: 857 -> 421 s. Its proofs (unit 176/176, stand-in 18/18 unset and both on, 140-file proof 0 different) are from the tree at 4dcd61eb5,
before patches 0166-0182 joined; the current stack has only the layer checks. HELPKEEP is added to the defaults that Q6's rig proves together.

## Fold decision: PARSENEXT, CARDNEXT, PARSEKEEP and GRAPHFIRST (part R6, patch 0181) stay off for now

They cut the first request at a new prompt length under Ollama on the A10G (llama3.1:8b at 183 tokens 251 -> 71 ms, native 51; qwen3.5:4b
398 -> 193, native 84) and pass every proof unset and with all four on (unit 193/193, stand-in 19/19, 140-file proof 0 different). They stay off
until one check on a second card generation and one on a machine with 2 vCPUs (parse workers), as the part recommends: about 200 MiB more memory
in the runner, and qwen's second prompt right after a load is up to about 20 ms slower.

## Defaults proved together (part Q6, 2026-12-24)

Four switches that were folded off were candidates for the default list. RTX PRO 6000 (driver 620.70.10, 16 vCPUs), profile
`nvidia/rtx-pro-6000-server`, PyTorch 2.14.1+cu130, no `VGPU_HOST_GPU_*` switch set in the environment unless a table says so. Every tree here has
CARDSTAY and CARDREGS (part P6) in the list, except the CONVPLAN rows, which are from the tree before them (`82dd0c65b`).

| switch | in the list | why |
|---|---|---|
| LIBS2_MORE (0174) | **yes** | LSTM_train 8,618 -> 4.05 ms a step (native 3.93); nothing else moved |
| TORCHHELP (0180) | **yes** | with CARDSTAY, vit_b_16 training 8,894 -> 47 ms a step (native 40.7), convnext_tiny 6,423 -> 44.4 (33.0) |
| CONVPLAN (0178) | no | clean and faster on this card (below), but part B7 found a hard stop at 4,096 graphs (about 370 shapes) after which steps slow down and host memory grows; waits for B7's fix |
| HELPKEEP (0177) | no | mini-B settles 4% faster, but mini-h2048 settles in the simulator more often (below) |

`VGPU_HOST_GPU_LIBS2_MORE=0`, `VGPU_HOST_GPU_TORCHHELP=0` or `VGPU_HOST_GPU_DEFAULTS=0` turn them off. Scripts: `scripts/r36-w6-defaults/`, data:
`docs/round36-data/defaults/`.

### The final tree (`f0313651b`: r36-pr2 `0e89aa974` and the two names)

Proofs: with nothing set, 192 of 192 unit tests, 19 of 19 stand-in suites, and the 140 files of base and this tree without a card: 0 different, with nothing
set and with `VGPU_HOST_GPU_DEFAULTS=0`. With the two names set to 1: 19 of 19 stand-in suites. With CARDSTAY=1 set by hand the `torchk` suite fails (its step
"direct copies without VGPU_HOST_GPU_CARDSTAY" expects it unset); it fails the same with CARDSTAY=1 alone, so it is a limit of that step and not of these defaults.

No-regression pass, nothing set, native beside it (`noreg.md`; training and inference: batch 16, TF32 off, median [min, max] of 3 kept rounds after 2 warm
ones; new and new2 are the same tree, the A/A):

| row | native | base | new | new2 | outputs |
|---|---|---|---|---|---|
| vit_b_16 training, ms a step | 40.68 [40.67, 40.68] | 8,894 | **47.09** [47.04, 47.16] | 46.95 [46.88, 47.10] | 25 losses within 1.5e-7 of native's first run (native's own: 2.4e-7) |
| convnext_tiny training | 33.02 [33.01, 33.13] | 6,423 | **44.41** [44.20, 44.62] | 44.40 [44.28, 44.47] | within 4.8e-7 (native's own: 4.8e-7) |
| LSTM_train | 3.89 [3.88, 3.92] | 8,618 | **4.06** [4.05, 4.07] | 4.05 [4.05, 4.09] | not compared here (`turbo/docs/minib3-r36.md`) |
| resnet50 inference | 5.90 [5.90, 5.90] | 7.99 [7.98, 8.00] | 7.91 [7.85, 7.91] | 7.95 [7.93, 8.00] | not compared |
| mini-B runs 1 / 2 / 3 / 4, s | 4.9 / 4.9 / 4.9 / 4.9 | 21.3 / 6.3 / 6.3 / 4.8 | 21.3 / 6.4 / 6.4 / 4.9 | - | native's ids in 8 of 8 runs |
| mini-h2048 runs 1 / 2 / 3 / 4, s | 5.1 / 5.1 / 5.1 / 5.1 | 19.7 / 5.2 / 5.8 / 5.3 | 20.1 / 5.2 / 5.8 / 5.3 | - | native's ids or the known tie, 49 runs |

| qwen3.5:4b, Ollama 0.40.21 | prefill 66 tokens, ms | 195 | 483 | 1,899 | decode, tokens/s | texts equal native's |
|---|---|---|---|---|---|---|
| native | 30.5 | 37.1 | 48.0 | 136.0 | 213.2 | - |
| base | 88.4 [68.5, 419.4] | 96.9 [59.9, 226.4] | 114.1 [78.9, 201.8] | 246.1 [243.2, 250.5] | 179.2 [176.8, 181.7] | 12 of 12 prompts, decode: 3 of 3 runs |
| new | 89.2 [71.4, 411.0] | 98.8 [60.0, 214.0] | 115.9 [79.3, 191.0] | 246.6 [246.6, 247.1] | 177.0 (1 kept run) | 12 of 12, 2 of 2 runs |

mini-B: 2 series; mini-h2048 of new: 6 series of the HELPKEEP tree with HELPKEEP=0 (the same settings); Ollama of new: 1 warm and 1 kept run.

"base" is r36-pr2 `7ab73b8bc` with nothing added. The base rows, and mini-h2048 on the final settings (variant `nohk`, HELPKEEP=0), come from the passes of the
HELPKEEP tree on the same rig, an hour earlier. The 6.4 to 8.9 s a step of base are from the CONVPLAN rows and `turbo/docs/minib3-r36.md`; base was not
run again on those three programs with CARDSTAY and CARDREGS in the list.

### HELPKEEP

Series of 8 or 9 runs, each from an empty route directory; "settled" is where the last two runs' launches were (`settle.tsv`, `settle-with-convplan.tsv`).

| mini-h2048 | series | settled on the card | settled in the simulator | settled run, card / simulator, s | runs 2 to 8 together, s |
|---|---|---|---|---|---|
| base | 9 | 6 | 3 | 4.54 / 5.06 | 34.8 |
| new names, HELPKEEP=0 | 6 | 4 (and 1 undecided) | 1 | 4.54 / 5.02 | 35.2 |
| new names, HELPKEEP on | 9 | 3 | **6** | 4.28 / 5.02 | 35.8 |

- On the card HELPKEEP is faster: mini-h2048 4.54 -> 4.28 s, mini-B 4.29 -> 4.15 s a run (native 5.08 and 4.86).
- HELPKEEP changes what the router makes of the first run. Run 2 goes to the default policy in 7 of 9 series with it, in 0 of 9 on base (the CPU's policy in 8) and
  in 1 of 6 with HELPKEEP=0. All six series that then settled in the simulator started that way: run 3 the card's trial, run 4 the CPU's, run 5 a second card trial
  with about 24,000 of 74,000 launches in the simulator.
- Six of nine against three of nine is a small sample: a probable loss, not a proven one. Why the first run is judged differently was not traced (HELPKEEP takes the
  helpers away again after a first run's card window, so the simulator's launches after it cost less: inferred). In the series looked at (series 2 of the first
  pass) the router kept the default policy with a recorded steady part of 2.0 s although the card's was 1.2 s. That judgement is what to look at before HELPKEEP is tried again.
- Token ids are native's or the known tie at step 41 in every run, with and without it.

### CONVPLAN on sm_120 (part N6's checks, switch set by hand)

Calls with native's bytes, of the calls where two native processes agree; benchmark off (`convplan-bytes.md`):

| TF32, deterministic | unset | =1 |
|---|---|---|
| 0, 0 | 357 | **426** of 426 |
| 0, 1 | 372 | **504** of 504 |
| 1, 0 | 393 | **492** of 492 |
| 1, 1 | 393 | **504** of 504 |

ms a step, batch 16, TF32 off, median [min, max] of 3 kept rounds after 2 warm ones (`convplan-rows.md`):

| row | native | unset | =1 | TORCHHELP=1 | TORCHHELP=1 and CONVPLAN=1 |
|---|---|---|---|---|---|
| resnet18 training | 5.71 [5.71, 5.72] | 6.76 [6.74, 6.81] | 6.50 [6.43, 6.52] | 6.76 [6.76, 6.81] | 6.49 [6.48, 6.49] |
| resnet50 training | 19.32 [19.30, 19.32] | 25.00 [24.87, 25.07] | **19.97** [19.95, 19.97] | 25.03 [24.95, 25.11] | 19.97 [19.97, 19.98] |
| convnext_tiny training | 33.03 [32.99, 33.09] | 6,423 [6,404, 6,424] | 6,382 [6,374, 6,398] | 44.15 [44.15, 44.51] | **39.74** [39.67, 39.74] |
| vit_b_16 training | 40.73 [40.69, 41.16] | 8,894 [8,725, 8,990] | 8,808 [8,802, 8,865] | 151.8 [151.5, 152.6] | 152.4 [151.5, 153.0] |
| resnet50 inference | 5.87 [5.85, 5.87] | 7.96 [7.93, 8.01] | **5.92** [5.80, 5.96] | 7.94 [7.91, 8.03] | 5.96 [5.80, 5.96] |

It differs from native nowhere native repeats itself, and loses in no row (vit_b_16 has one convolution). A tree with all four names in the list gave
convnext_tiny 39.8, vit_b_16 47.1 and resnet50 inference 5.8 ms (`noreg-with-convplan.md`). None of these programs reaches B7's limit.

### Not tested

Another card than this one with the two new defaults together; more than one card; programs that fork; benchmark mode. The stand-in suites start from
DEFAULTS=0, so the run with nothing set does not see the new names; the second run, with the names set to 1, does.

## Fold decision: patch 0193 (part C7) has no switch

A module loaded after another was unloaded could run the old module's kernel on the card with no message (the card's tables keyed a module by
its address, and were not told about unloads): 47 of 48 rounds wrong on the A10G before, 0 of 48 after, native 0. It is a correctness bug in the
card path since the first host-GPU code, so the fix is always on. Folded ahead of the rest of part C7; turbo/docs/modkey-r36.md.

## Fold decision: patch 0190 (part B7), CONVPLAN's plans and the LIBS2 table are bounded; CONVPLAN stays off for one more proof

Folded at 5334a9e1d. The 4,096-graph stop that kept CONVPLAN out of the default list is gone (2,802 of 2,802 deterministic results are native's
bytes over 2,400 shapes, 773 before). CONVPLAN is clean on sm_120 (part Q6) and on the A10G (parts N6, B7). It joins the default list once part
B7 has proved a tree with it in the list (unit, stand-in, 140 files, and its rows) on the stack that now holds 0193.

## Fold decision: patch 0191 (CUTGUARD), off

Part Z7's guard tries each trimmed kernel image in a helper process before the user's
process loads it (turbo/docs/cutguard-r36.md). It is folded with `VGPU_HOST_GPU_CUTGUARD` off.
Z7 recommends it on wherever the trim is on; it stays off here because a tree with the
name in the default list has not been proved, and because only driver 620.70.10 and a
single card were tested. Cost when on: 0.2 to 0.6 s once per program and driver.

## Fold decision: patch 0187 (QUEUES), default unchanged

Part X7's `VGPU_HOST_GPU_QUEUES` is folded with the default left at 1 queue
(turbo/docs/queues-r36.md). `auto` (2 queues when cuDNN is loaded) gains 2.5% in one row,
convnext_tiny training, and only with CONVPLAN on; it costs every PyTorch process about
17 ms once. X7 recommends `auto` only together with CONVPLAN as a default, so the
question is open until CONVPLAN's default is folded, and a tree with both needs its
own proof first.

## Fold decision: patch 0183 (TORCHFIRST by the card's architecture), still off

Part T7's rule (turbo/docs/torchfirst2-r36.md) removes the 12-14 s loss that 0176 had when an
older card is simulated on the RTX PRO 6000. `VGPU_HOST_GPU_TORCHFIRST` stays off: T7
recommends it on for that card, but 0176's A10G rows have not been repeated with 0183,
and no other card was tested. The second patch (ENDCOLLECTIVE and CALL.ABS admitted in
the card's own build) is not folded: it has no stand-in or 140-file proofs, and its
first draft gave wrong torch.nonzero results. Open hazard from that work: cub kernels
pick tile sizes by architecture, and nothing but an accident keeps them off the card
when another architecture is simulated; an A10G simulating another card is untested.

## Fold decision: CONVPLAN is a default; patch 0194 (UNBACK) off

`VGPU_HOST_GPU_CONVPLAN` joins the default list (part B7, turbo/docs/plancache-r36.md section
10). On the A10G, convnext_tiny training is 88.8 ms a step against 149.2 with it off
(native 75.6), and no other measured row moves. Part Q6 found it clean when set by hand
on sm_120. Known cost: in PyTorch's benchmark mode a new shape takes 205 ms a step
against 41, because the program now really times the card's methods (native 188).
Proofs with it in the list: unit 201/201 and stand-in 20/20 on the tree at 11d26ef0a,
0 of 140 files different on the tree at 1d4ab8cdb; the tree with 0183 has only the
layer checks, so CI is its first build.

`VGPU_HOST_GPU_UNBACK` (patch 0194, turbo/docs/unback-r36.md) is folded off. It returns card
memory behind freed allocations (580 MiB against a full card after 1,500 benchmark-mode
shapes). It stays off until it has rows on a second card, an Ollama server that changes
models, and a test of a kernel that reads outside every live allocation.

`VGPU_HOST_GPU_QUEUES` stays at 1: `auto` with CONVPLAN as a default has no proof of
its own yet.

## Fold decision: patch 0192 (FRAMEWORKS) off; patch 0195 has no switch

Part C7 (turbo/docs/frameworks-r36.md, turbo/docs/nsnames-r36.md). `VGPU_HOST_GPU_FRAMEWORKS` is
folded off: CuPy 14.3.0 built from source, JAX 0.12.2 and TensorFlow 2.22.1 run C7's
correctness set on the A10G with it, but only short cases on one card were run and JAX
and TensorFlow are slower than native for reasons nobody has looked into. Patch 0195 is a
correctness fix with no switch: a CUDA 12 cuDNN opened libcublasLt.so.12 by name and got
the simulator's copy, so CUDA 12 PyTorch with the defaults hung (0 of 8 runs finished;
12 of 12 with 0195). Proofs for both, on the tree at 11d26ef0a: unit 203/203, stand-in
20/20, 0 of 140 files different. They were not re-run on the tree with 0183, 0194 and
CONVPLAN as a default; CI is that tree's first build. The in-memory overwrite of a
static CUDA runtime (CuPy wheels) was not built.

## Fold decision: patch 0185 (CARDMEM), off

Part V7's `VGPU_HOST_GPU_CARDMEM` (turbo/docs/gcnfno-r36.md) keeps device-to-device copies,
small fills and small reads on the card and drops the runtime's waits around cuSPARSE
and flat cuBLAS calls. On the A10G: gcn_train 7.25 -> 4.07 ms a step (native 3.78),
gpt_train 14.0 -> 11.1 (native 10.4), convnext_tiny_train 89.5 -> 81.3 (native 75.9).
It is folded off; V7 recommends it as a default after one confirmation on an sm_120
card. Proofs: unit 202/202, stand-in 21/21 unset and on, 0 of 140 files different
(unset, DEFAULTS=0, on) on the tree at 9931cec46; on the head's code, unit 206/206 and
stand-in 21/21 with the switch on. One stand-in failure (`stub`, a streak-rule check in
exact mode) appeared twice on V7's first tree and not in 9 later runs; unexplained.

## Fold decision: patch 0184 (LAUNCHPATH), off

Part U7's `VGPU_HOST_GPU_LAUNCHPATH` (turbo/docs/launchpath-r36.md) sends each repeated
default-stream launch from a cached site. On the RTX PRO 6000, settled Qwen4 goes from
127.8 to 101.5 ms a token (native 93.0), mini-B from 33.9 to 23.3 (native 19.5).
It is folded off: it has no rows on an A10G, the 140-file proof and the full unit set
were not repeated on the head's code, and with V7's CARDMEM also on the router once
failed to settle on the card within six mini-h2048 runs (cause not found). Neither
switch becomes a default before that is explained. With the switch unset, up to about
1% may remain against the base (ranges overlap; not explained). Proofs on the tree at
554fc43ee: unit 203/203, stand-in 20/20, 0 of 140 files different, unset and on.
