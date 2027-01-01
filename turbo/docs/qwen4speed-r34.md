# Round 34 part N: why Qwen4 is so slow under the defaults (patch 0135, VGPU_HOST_GPU_KRENT and VGPU_HOST_GPU_CARDHELP)

Branch `r34-qwen4speed` off origin/r34-pr, with r34-pr f9782d27 (SAFEWARM on) merged in before the final rows. Patch
`turbo/patches/0135-krent.patch` (one line in `r27_apply`) and layer files:
- `include/vgpu/host_gpu_ptxcard.hpp`: VGPU_HOST_GPU_PTXLLVM, the card's PTX parser reads LLVM's NVPTX text (section 3.1);
- `include/vgpu/host_gpu_r34_krent.hpp`, `src/runtime/host_gpu_r34_multipol.inc` (`Impl::r34kr_keeps`, the `host_gpu_krent:` line),
  `src/runtime/host_gpu_r29_multi3_members.inc`: VGPU_HOST_GPU_KRENT, a kept kernel with no static count buys its push with its own rent (3.2);
- `src/runtime/host_gpu_r28_memtrack_members.inc` (`Impl::r34kr_card_helpers`): VGPU_HOST_GPU_CARDHELP, route3's card policy brings ALL's helpers (3.3);
- 0090's list (`host_gpu_r28_defaults.hpp`): PTXLLVM and CARDHELP "1", KRENT not in it; tests `tests/unit/test_turbo_krent_r34.cpp`,
  `test_turbo_defaults_r28.cpp`. Scripts: `scripts/r34-qwen4speed/` (`q4n.sh` Qwen4 variants, `table.py`, `run.sh` the rows).

Question (ROUND34.md part N): part A saw 755 s for Qwen4's first (warm-up) token under the defaults. Where does the time go, against DEFAULTS=0 and
ALL on the card? Fix the biggest cause.

## 1. Rig and method

- AWS g7e.4xlarge eu-west-2, RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GiB), driver 620.70.10, 16 vCPUs, 124 GiB, CUDA 13.0, torch
  2.14.1+cu130, transformers 5.27.0.dev0. Qwen/Qwen4-35B-A3B-FP8 on the instance-store NVMe. Simulated profile `nvidia/rtx-pro-6000-server`.
- One run (`q4n.sh` -> `scripts/r28-models/q28.py` -> `scripts/r16/qwen_run.py`): load, a 1-token warm generate (the "first token": every kernel's
  first launch, Triton's compiles), then a timed generate of QNEW tokens from part A's 89-token lighthouse prompt, greedy, `--use-kernels off`.
  Every process alone on the card, pinned to vCPUs 0-15. Each simulated variant keeps its own route directory across rounds (round 1 cold, later
  rounds trained, as a user's cache directory is).

## 2. Where the time goes (the decides measurement, build `base` = r34-pr before f9782d27)

One run each, QNEW=2 (single runs: the decides screen, not the rows of section 4).

| row | warm s | prefill s | decode s (1 token) | launches card / sim | simulator s | MiB back | router |
|---|---:|---:|---:|---|---:|---:|---|
| native | 25.5 / 21.4 | 0.13 | 6.4 / 2.7 | - | - | - | - |
| defaults, run 1 (cold route dir) | 581.7 | 137.8 | 55.0 | 114 / 22389 | 717 | 173,707 | cold, default |
| defaults, run 2 (trained route dir) | 1109.8 | 135.6 | 33.1 | 117441 / 17707 | 236 | 5,219,287 | trial card |
| defaults + LOG (run 3) | 535.0 | 136.6 | 37.2 | 0 / 22503 | 708 | - | steady default |
| DEFAULTS=0 run 1 | 538.2 | 150.4 | 37.5 | - | - | - | - |
| DEFAULTS=0 run 2 | timeout 1800 s | | | | | | - |
| ALL, run 1 / 2 | 44.7 / 40.2 | 0.23 | 14.2 / 10.7 | 246k-257k / 0 | 0 | - | - |

The census (VGPU_HOST_GPU_LOG=1, the `host_gpu_kept` lines, defaults run 3), where the 708 simulator seconds go:

| kernel | launches | simulator s | why it stayed |
|---|---:|---:|---|
| w8a8_block_dynamic_fp8_matmul_grouped_kernel (Triton, the MoE experts) | 352 | 648.4 | cost test: "57352 MiB to push, 0 instructions" |
| w8a8_block_dynamic_fp8_matmul_batched_kernel (Triton) | | 28 | cost test |
| everything else | | ~31 | |
| kept by the cost test, all kernels | | 690.7 | |

perf on the live process: 76% of samples in the simulator's mma (mma_narrow_sum / exec_mma), card at 0%.

Two causes:
1. The Triton matmuls carry "0 instructions": the card's PTX parser refused their module (3.1), so neither the size policy nor the cost test had
   a count. The cost test then charged them all the tracked memory (57 GB of weights) as their push, and the simulator ran them.
2. In a trained route directory, route3's trial put the whole program on the card (run 2). Its card policy sets `all_on` but not ALL's helpers
   (BIGCARD, MEMTRACK lazy/exact, MEMTRACK_USER: they follow the environment variable only). Without MEMTRACK every simulator launch between card
   launches pulled whole buffers back: 5.2 TB in that run. CARDHELP (3.3) is the fix.

## 3. The changes

### 3.1 VGPU_HOST_GPU_PTXLLVM: the card's PTX parser reads Triton's text (the biggest cause)

`ptxcard::parse` (`vgpu/host_gpu_ptxcard.hpp`, round 17) was written for the PTX nvcc writes, and it refused every module that LLVM's NVPTX back end
writes, which covers Triton's kernels and clang's. Three forms caused the refusal:
- `.loc 1 147 0 // grouped.py:147:0` before nearly every statement. It has no `;`, so the next line was read into the same statement: "a comment
  inside a statement";
- stores written `st.global.v4.b32 [ %rd211 + 0 ], {...}`, with blanks around the sign: "an address the rewrite cannot read";
- after the functions, DWARF blocks `.section .debug_abbrev { .b8 1 // ... }`: "a module-level line that is not a directive".

A refused module still ran on the card (KRENT or ALL sent it), but without a write map and without a static instruction count.
- No count: the 0020/0029 cost test charged each launch the whole tracked memory as its push, so it stayed in the simulator (section 2).
- No write map: once on the card, every tracked chunk became the card's, and the simulator's next launch pulled them all back. In the KRENT-only
  screen, 64% of the process's samples were in `pull_chunks` / `cuMemcpyDtoH`, and the warm token was not done after 6 minutes.

With PTXLLVM on:
- a `.loc` or `.file` line is passed over up to its end of line;
- the store offset is read without its blanks;
- a `{` block right after a `.section` directive is skipped whole.

Everything else is refused as before (a stray `{` at module level, a comment inside a real statement), and with PTXLLVM off the parser is exactly
the old one. On the rig, every cached Triton module of a Qwen4 run (330 PTX files: the grouped and batched FP8 matmuls at every shape) now scans
and is rewritten with a recorded store for every store. The unit test reads the real `fp8_grouped.ptx.inc` / `fp8_batched.ptx.inc`.

The flag is read once per process through r28_env (patch 0090 already includes the defaults header in this file). Workers that parse ahead read
the same flag.

### 3.2 VGPU_HOST_GPU_KRENT: a kept kernel buys its push with its own rent (built first, now off by default)

Built before 3.1 was found. When the cost test keeps a launch whose kernel has no static count, the launch is priced again with part E's 0131
`r34mp::policy` (push once, the measured `SimTimeTable` time, a per-kernel `Rent`). The push it prices is the push less the chunks already kept on
the card (the cost test counts unsettled kept chunks as host-only). On Qwen4 it did send the expert matmul to the card: after 7 launches
(17 s of measured time), it bought the 57 GB push once and then sent each launch "by price", with 256 MiB moved each time. Without 3.1, that only
moved the cost into pull-backs. With 3.1 no Qwen4 kernel reaches KRENT (0 `KRENT` lines), so it is not in 0090's list. `=1` (unpriced kernels) or
`=all` (every kept launch) turns it on.

### 3.3 VGPU_HOST_GPU_CARDHELP: route3's card policy brings ALL's helpers

`r27_apply(kCard)` (patch 0135, one line after 0119's `all_on = card`) calls `r34kr_card_helpers` once per process. It turns on BIGCARD,
MEMTRACK (lazy + exact) and MEMTRACK_USER where the environment does not set them. It prints a `host_gpu_cardhelp:` line. Part V's 0142 owns the
graph-unit window path; this does not touch it.

## 4. Rows (`scripts/r34-qwen4speed/run.sh final`, data in `docs/qwen4speed-r34-data/`)

Trees: `base2` = origin/r34-pr f9782d27 (SAFEWARM on; none of this part's switches exist). `fin` = this branch at a093892 plus e081c08 (a test
file only), which is r34-pr f9782d27 + part N. The A/B is part N's change alone. The later r34-pr merge (parts L, S, T, U, V; 4c7ca4aa) came
after the rows: the proofs (section 5) ran on that merged head.

### 4.1 Qwen4-35B-A3B-FP8 (whole run = load + 1 warm token + 89-token prefill + 4 new tokens)

Each simulated variant has its own route directory, kept across rounds: round 1 is cold, round 2 steady, rounds 3 on trained (route3's trial,
then its choice). The fast set (native, dflt, dflt2, ch0, kr) ran 7 rounds. The slow set (base, d0, ll0) ran 3 rounds: one base or DEFAULTS=0
run takes 13-22 minutes.

| variant | runs | whole s, median [range] | warm s, median [range] | prefill s, median | decode s (3 tokens), median | text (runs) |
|---|---:|---|---|---:|---:|---|
| native | 7 | 75.7 [74.1, 83.6] | 6.2 [6.2, 14.5] | 0.13 | 2.83 | Halvors 7 |
| base (r34-pr) | 3 | **827.3** [800.8, 1304.6] | **549.2** [527.7, 1044.9] | 136.2 | 50.6 | Marchand 2, Halvors 1 |
| d0 (fin, DEFAULTS=0) | 2 of 3 | 917.0 [813.2, 1020.8] | 637.3 [527.7, 746.8] | 143.3 | 49.5 | Marchand 2 (round 2: timeout at 2400 s) |
| **dflt (fin)** | 7 | **109.2** [108.1, 187.8] | **25.3** [24.6, 38.2] | 0.27 | 10.9 | Halvors 5, Marchand 2 |
| dflt2 (fin, A/A) | 7 | 113.2 [107.9, 192.9] | 30.3 [24.0, 37.6] | 0.27 | 11.0 | Halvors 5, Marchand 2 |
| ch0 (fin, CARDHELP=0) | 7 | 165.9 [165.6, 296.5] | 31.7 [31.3, 193.2] | 10.5 | 37.1 | Marchand 7 |
| kr (fin, KRENT=1) | 7 | 108.7 [108.0, 179.4] | 24.8 [24.1, 34.9] | 0.27 | 10.8 | Halvors 5, Marchand 2 |
| ll0 (fin, PTXLLVM=0) | 3 | 109.0 [107.8, 894.0] | 24.8 [24.0, 613.3] | 0.27 | 10.8 | Halvors 2, "Elsbeth." 1 |

The A/A pair (dflt vs dflt2): whole run +3.7% at the median over all 7 rounds, and 108.8 vs 108.4 s over rounds 3-7.

By round (whole s): dflt 187.8, 169.8 (cold, steady), then 122.8, 108.1, 109.2, 108.8, 108.6. base 827.3, 1304.6 (route3's trial of the card
without ALL's helpers: 4.8 TB pulled back), 800.8. Under the defaults, Qwen4's whole run goes from 827 s to 109 s (7.6x). The warm token goes from
549 s to 37 s cold and 25 s trained (native 6-15 s).

What each switch does:
- **PTXLLVM is the cold run.** Round 1: ll0 takes 894 s, with the matmuls in the simulator (710 simulator s), against dflt's 188 s (60 simulator s,
  593 card launches). Once route3 has put the program on the card (rounds 2-3), PTXLLVM no longer matters: ll0 is 109 s.
- **CARDHELP is the trained run.** ch0's route3 trial (round 3) ran on the card without MEMTRACK: 644 GB to the card, 291 GB back, warm 193 s.
  route3 then went back to its default policy at 166 s a run. With CARDHELP, the trial is ALL's run (112 GB to the card once, 0.6 GB back,
  ~260k card launches, 0 in the simulator) and route3 chooses the card: 108-109 s.
- **KRENT** changes nothing measurable (108.7 vs 109.2 s): with PTXLLVM no Qwen4 kernel is left without a static count.

### 4.2 Text: the tie-aware verify (part H's `scripts/r34-keepfix/tieverify.py`)

Every simulated run diverges from native (if at all) at decode step 2: "Hal" against "March". Native's own top-2 gap there is 0.5 bf16 ulp (16.0
vs 15.9375). That is a tie (part H, turbo/docs/keepfix-r34.md section 4). Every run on the card policy (rounds 3-7 of dflt, dflt2, kr, and ll0 rounds
2-3) is `ok` with **0.0 ulps** at every step: the same logits as native, since every kernel runs on the card.

- `--tol 8` (part H's mini-B tolerance): BAD 12, ok 22, tie 10. The 12 BAD are runs in the simulator: base 2 of 3, d0 3 of 3, dflt/dflt2/kr/ch0
  round 1 (the cold run) and ch0 round 3, and kr round 3. Each is 9.5-17 ulps at a step before the divergence: native's own spread on Qwen4 is about 3
  logits (part H: "a tie-aware verify of Qwen4 needs a tolerance of native's own spread, not a few ulps"). base fails the same way (11, 12 ulps).
- `--tol 24` (3 logits at 2^-3): **BAD 1** (d0 round 2, the timeout, no log), ok 25, tie 18.

fin is not worse than base on text: base 2 of 3 runs are BAD at 8 ulps, and fin's trained runs are bit-equal to native.

### 4.3 The other rows (fin against base2, the 0090 defaults, A/A dflt/dflt2)

Mini rows (`scripts/r30-fold/ab.sh`, 2 warm + 5 kept rounds, vCPUs 0-7; `r29` is base2, `old` is fin DEFAULTS=0):

| row | A/A whole / decode | base2 whole s | dflt whole s | vs base2 | dflt2 | decode tok/s base2 / dflt | verify (worst abs vs native) |
|---|---|---|---|---:|---|---|---|
| granite (Ollama) | 0.3% / 0.5% | 3.67 [3.65, 3.72] | 3.66 [3.64, 3.70] | -0.3% | 3.65 | 546.3 / 551.8 | texts 5/5 = native |
| mini-B | 8.8% / 0.0% | 6.24 [5.92, 15.64] | 6.48 [5.95, 12.88] | +3.8% | 5.91 | 14.4 / 14.7 | 1.402e-3 both |
| mini-h2048 | 0.7% / 4.6% | 3.82 [3.79, 3.98] | 3.81 [3.78, 5.06] | -0.3% | 3.79 | 30.1 / 30.4 | 8.128e-3 both |

mini-B's +3.8% is inside its own A/A pair (8.8%; dflt2 is 5.3% faster than base2). CARDHELP fired on the mini rows (`host_gpu_cardhelp:` in their
logs) with times unchanged.

Ollama (`scripts/r30-ollbig/decide.sh`, 2 warm + 5 kept, ROUTE_DIR=off; `base` = base2, `d0` = fin DEFAULTS=0):

| model, case | base2 | dflt | vs base2 | dflt2 | vs base2 |
|---|---|---|---:|---|---:|
| llama3.1:8b first, whole s | 6.798 [6.782, 7.113] | 6.828 [6.821, 7.139] | +0.4% | 6.832 | +0.5% |
| qwen3.5:4b first, whole s | 6.751 [6.743, 6.980] | 7.008 [6.715, 7.285] | +3.8% | 6.796 | +0.7% |
| llama3.1:8b warm, run s | 17.8 [17.7, 18.3] | 18.3 [17.7, 18.3] | +2.6% | 18.0 | +1.4% |
| llama3.1:8b warm, decode ms/tok | 5.784 | 5.761 | -0.4% | 5.748 | -0.6% |
| qwen3.5:4b warm, run s | 17.2 [17.0, 17.9] | 17.0 [16.7, 17.2] | -1.4% | 17.0 | -1.0% |

Every Ollama text = native (7/7 runs). Three Ollama medians are more than 1% over base2:
- qwen first +3.8%: the A/A pair dflt2 reads +0.7%, and the ranges overlap.
- llama warm run s +2.6%: identical ranges, [17.7, 18.3]; the medians sit on either side of two levels.
- llama warm, dflt2 +1.4%: same two levels.

Neither switch acts on these runs:
- no `host_gpu_cardhelp:` line in any Ollama log, and the runs had VGPU_QUIET=0, under which the line prints;
- ggml's PTX is nvcc's, with no `.loc`, `[ %r + 0 ]` or `.section` blocks, so PTXLLVM parses it exactly as before.

The differences are run-to-run spread. They are not an effect of 0135.

## 5. Proofs (merged head 6cc77028 against r34-pr 8069d59e)

`scripts/r30-fold/proofs.sh fin3 base3` on the rig (fin3 = 6cc77028, base3 = origin/r34-pr 8069d59e):
- apply.sh rc 0; check.sh "turbo layer reproduces public resolved (615 files checked)";
- unit tests (scripts/ci/turbo-unit-tests.py, found by name): **159/159 passed**, including test_turbo_krent_r34 (6 cases: the switches, the rent,
  the parser on Qwen4's real Triton PTX), test_turbo_defaults_r28 and test_turbo_ptx_card;
- stand-in suites: **17 ok, 0 failed**;
- the 140-file proof base3 against fin3: **files=140 different=0**, switches unset, and again with VGPU_HOST_GPU_DEFAULTS=0 (different=0, no
  non-zero rc).

## 6. Recommendation, and what was not tested

- **Defaults:** PTXLLVM and CARDHELP on, in 0090's list. KRENT off (no row needs it). Qwen4's whole run under the defaults goes from 827 s to
  109 s (warm 549 -> 25 s trained, 37 s cold). Text: every fin run is `ok` or `tie` under part H's verify at Qwen4's own spread, and trained runs
  are bit-equal to native. No mini or Ollama row is worse than its own A/A spread (section 4.3).
- Not tested:
  - other Triton/LLVM-PTX programs (torch.compile/Inductor models, clang CUDA). PTXLLVM accepts their modules now; only Qwen4's grouped/batched
    FP8 matmuls were run on the card under it;
  - DEFAULTS=0 beyond 2 of 3 Qwen4 runs (one timed out at 2400 s, as one did in the decides screen);
  - the rows on r34-pr's later parts (L, S, T, U, V: GRAPHBOUND, PULLPIPE, PUSHFILL, LAUNCHCOST). The rows are on r34-pr f9782d27; only the proofs
    ran on the merged head;
  - Qwen4 with more than 4 new tokens, or other prompts;
  - KRENT `all`;
  - part H's stale-data bug (H's part).
- Left for later (the census of a fin screen run, ROUTE_DIR=off, LOG): with PTXLLVM, 45 simulator s remain on a cold Qwen4 run before route3 trains. The top items are a
  fill (10 s, 288 launches), the batched matmul under the size floor (9 s, 72 launches: its count is now known and its loop makes the size policy
  undercount it), and two cat kernels (14 s).
