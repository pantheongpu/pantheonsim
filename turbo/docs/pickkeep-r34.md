# Round 34: patch 0144 (the card's fill under PARSEAHEAD's pick) and the parse_keep() exit fix

Branch `r34-pickkeep` off r34-pr 4fb5fa763. Rig: g7e.4xlarge eu-central-1, RTX PRO 6000 Blackwell Server Edition (sm_120), 16 vCPU Xeon 8559C,
driver 620.70.10, simulated card `nvidia/rtx-pro-6000-server`, CUDA 13.0, Ollama 0.40.21 (`OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`),
2026-12-19. Builds: `pr` = r34-pr 4fb5fa763; `pk` = this branch (v1 882f3d193 and final c7b2b5c17); `pf` = 4fb5fa763 plus the parse_keep fix
alone. Same Release build for all (scripts/r29-ergo2/build.sh). Data: `docs/pickkeep-r34-data/`.

**Answer.** The 0144 fill makes LOAD's workers a third cheaper (16.0 -> 10.7 s of worker CPU on gpt-oss:20b, 15.2 -> 9.4 on llama3.1:8b,
15.6 -> 8.9 on qwen3.5:4b). With `fill_sim` the simulator's walk also takes all 23 of its gpt-oss images from the fill, instead of 3. The output
is the same: identical texts on every arm, the 140-file proof shows 0 differences, and the unit and stand-in suites pass. The first request gains
+0.6% (gpt-oss) and +4.1% (llama, qwen) at 66a, and every whole run is 0.6-1.3% shorter. **What it does not do is win back the switch's 483a
loss.** A build x switch cross (section 3) shows that loss is still there with 0144 (-2.7% pr, -4.7% pk against the same build with
PARSEAHEAD=0, both noisy). The card's fill was not the cause; the cause is still open. Recommended default: 0144 on with the switch, as built.

0144 also exposed an exit-order race that r34-pr has too: a LOAD worker parsing into `ptxcard::parse_keep()` after that static was
destroyed (section 1b). It is fixed in patch 0083, in its own commit so it can be taken without 0144. It was seen once on r34-pr in 242 servers.

## 1. The changes

### 1a. Patch 0144 (`turbo/patches/0144-pickkeep.patch`)

Ollama's `libggml-cuda.so` (cuda_v13) has 153 fatbins, each with 12 PTX images and no cubins. Under `VGPU_HOST_GPU_PARSEAHEAD`'s pick (patch
0122), the simulator's walk decompresses only the image `pick_ptx` picks, and it keeps nothing for the card's fill. So each fill
(`card_fill_from_fatbin`, run by LOAD's workers ahead) decompressed all 12 images for a list the card takes one image of.

With 0144, under the pick (`pick_on() && turbo_selected()`) and when PARSE1 has no list for it, the fill does this (`fill_ptx_picked`,
`nvidia/src/fatbin_sass.cpp`):

1. It reads the first 16 KiB of each PTX image (`extract_ptx_picked_by`, `nvidia/src/fatbin.cpp`, which is extract_ptx_picked's walk with the
   choice passed in).
2. It runs `pick_card_image` on the whole list with no bytes: the cubins plus each image's head, as `add_ptx` makes them.
3. It decompresses only the image that wins, or none when a cubin wins.

When nothing runs on the card (`pick_card_image` < 0: the retarget and wide fallbacks, and the refusal's text) or the walk declines (LZ4, a
`.target` line past the first bytes), it reads every image as before. `pick_card_image` depends only on kind, architecture and suffix, so the card
gets the same image. `fill_sim`: under PARSE1, the one image is also kept for the simulator's walk when it is the walk's own pick on a card of
`host_sm`. Before 0144 the fill kept the whole runnable list, and `pick_ptx` of that list and of the one image give the same image; a unit test
checks this agreement.

Counters on `host_gpu_parseahead:` are `fill_one`, `fill_cubin`, `fill_all` and `fill_sim`. On gpt-oss:20b they read 153/0/0/153. The
host_gpu_parse1 line goes from `taken=3 taken_mib=116.2` to `taken=23 taken_mib=64.6`, and the simulator's extract time from 0.037 s to 0.0001 s.

Unit tests (`tests/unit/test_turbo_pick_r33.cpp`):
- `card_fill_reads_only_the_image_the_card_takes`: 60 random fatbins x 14 card architectures, with a cubin in every third. The same card image
  (kind, architecture, suffix, bytes) with at most one PTX image read, or the whole list when nothing runs. It also covers the cubin-wins case
  and the LZ4 case.
- `sim_walk_takes_the_same_image_from_the_one_the_fill_keeps`: 40 x 9.

### 1b. The parse_keep() exit fix (patch 0083, where it is defined)

`ptxcard::parse_keep()` was `static ParseKeep k;` and is now `static ParseKeep* const k = new ParseKeep;`: it is never destroyed, like
`r28load::Process` and r33pa's `Pool`.

The race: the atexit handler that drains the LOAD workers (`host_gpu.cpp`) is registered when the runtime starts, which is before a worker first
makes ParseKeep. Exit runs these in reverse order, so ParseKeep's destructor runs first, and a worker still in `parse_shared` erases from the
freed deque.

0144's first build lost the card in 15 of 33 Ollama servers: `llama-server --list-devices` segfaulted during discovery and the model ran on the
CPU at ~80 tok/s. All 5 core files show this stack (`docs/pickkeep-r34-data/exit-race.md`). The faster fill lets workers reach the parse before a
short process exits.

On r34-pr it happened once in 242 servers (qwen3.5:4b, pr arm, round 4 of the final run; no core, since ulimit was 0 there). It never happened in a
30-server loop, with defaults, `_PICK=0` or `PARSEAHEAD=0`. With the fix, 0 failures in 208 servers plus 60 loop servers.

Other function-local statics on the LOAD fill/rewrite/parse path:
- Already never destroyed: `r28load::Process`, r33pa `Pool`, memtrack `Registry`, `lib_warm_impls`.
- Trivially destructible: the parse1, lean, r33pa and firstfwd counters, the `Zstd` function pointers, the once_flags, the thread_local slots.
- Namespace-scope statics are built when the library loads, before the handler is registered, so they are destroyed after the drain.

No other hazard was found on that path. Code the workers never reach (the cupti and cublas statics, for example) was not audited.

## 2. Rows (first run: requests 66a, 66b, 483a, 1899a, 32 new tokens; scripts/r30-ollbig/decide.sh; 13 rounds, 2 warm + 11 kept)

Arms: `pr`/`pr2` (r34-pr, its defaults: the A/A pair of the base), `pk`/`pk2` (0144, its defaults: A/A), `d0` (pk, `VGPU_HOST_GPU_DEFAULTS=0`,
the control). All arms run with `ROUTE_DIR=off` and `PARSEAHEAD_STATS=1`. Each cell is the median [min, max] of prefill tok/s, whole run in s,
and LOAD's worker s. "pooled" is the median of pk+pk2 over pr+pr2; the paired values are per-round ratios, median [min, max]. Full tables:
`final-rtx.md`.

| model | arm | 66a | 66b | 483a | 1899a | whole s | worker s |
|---|---|---:|---:|---:|---:|---:|---:|
| gpt-oss:20b | pr | 75.8 [74.7, 76.6] | 1005 | 3803 [3691, 3984] | 6263 | 11.2 [11.1, 11.7] | 16.0 |
| | pr2 | 75.9 | 1003 | 3941 [3761, 3978] | 6266 | 11.2 | 15.9 |
| | pk | 76.4 [75.9, 77.2] | 1006 | 3799 [3698, 3935] | 6242 | 11.1 [11.0, 11.9] | 10.7 |
| | pk2 | 76.3 | 1003 | 3943 [3755, 3985] | 6261 | 11.2 | 10.7 |
| | pooled / paired pk/pr, pk2/pr2; A/A pr2/pr | +0.6% / +1.2, +0.6; +0.4 | -0.0% | -0.8% / -0.4, -0.1; +1.9 | -0.2% | -0.7% / -0.9, -1.2; +0.4 | -33% |
| llama3.1:8b | pr | 157.4 [155.0, 175.3] | 490.7 | 1465 [1437, 1507] | 6714 | 6.869 | 15.2 |
| | pr2 | 157.2 | 490.6 | 1493 | 6704 | 6.854 | 15.3 |
| | pk | 163.1 [159.9, 169.1] | 482.6 | 1451 [1432, 1510] | 6702 | 6.808 | 9.40 |
| | pk2 | 164.5 | 492.1 | 1458 | 6701 | 6.821 | 9.41 |
| | pooled / paired; A/A | +4.1% / +3.0, +1.6; +0.1 | -0.6% | -1.2% / -0.6, -1.5; +0.9 | -0.1% | -0.6% / -0.9, -0.8; -0.3 | -38% |
| qwen3.5:4b | pr (10 kept: r4 lost the card) | 101.2 [99.9, 102.3] | 537.4 | 1048 | 4681 | 7.014 | 15.6 |
| | pr2 | 100.7 | 538.3 | 1044 | 4669 | 7.020 | 15.8 |
| | pk | 104.8 [103.2, 105.8] | 533.3 | 1043 | 4654 | 6.924 | 8.84 |
| | pk2 | 105.1 | 526.4 | 1044 | 4639 | 6.924 | 8.99 |
| | pooled / paired pk2/pr2; A/A | +4.1% / +3.8; -0.9 | -1.0% / -2.2 | -0.3% | -0.7% | -1.3% / -1.4 | -43% |

`d0`: gpt-oss 26.6 / 86.6 / 18.6 / 211 tok/s, 47.7 s; llama 43.7 / 413 / 1406 / 5211, 9.36 s; qwen 26.5 / 405 / 973 / 3755, 10.4 s. These match
part L's DEFAULTS=0 rows. Texts: one per arm and the same as pr's on every pr/pk arm. d0's gpt-oss texts differ from pr's, as they did in part L
(DEFAULTS=0 is not the turbo defaults).

The first 0144 build (v1, without `fill_sim`; `v1-rtx.md`) had the same worker cut but a small 66a loss (gpt-oss -1.2% pooled, paired -1.1/-1.6,
A/A +0.1; qwen -1.3%). The simulator's walk then took no list from the fill and decompressed its 23 picked images itself, about 37 ms. That loss is
what `fill_sim` removed: 66a went from -1.2% to +0.6% on gpt-oss, and from -1.3% to +4.1% on qwen.

## 3. Build x switch cross: is gpt-oss:20b's 483a loss the fill? No.

Arms: pr and pk (0144 v1) with PARSEAHEAD unset (on), and with `VGPU_HOST_GPU_PARSEAHEAD=0` (pr0, pk0). gpt-oss:20b and llama3.1:8b, 11 kept.
Tables: `cross-rtx.md`.

| | 66a switch effect (pr/pr0, pk/pk0) | 483a switch effect | whole-run switch effect | 483a build effect, switch on (pk/pr) | 483a build effect, switch off (pk0/pr0) |
|---|---|---|---|---|---|
| gpt-oss:20b | +15.5%, +13.9% | -2.7% [-10.2, +2.6], -4.7% [-9.6, -0.4] | -5.6%, -5.7% | -0.3% [-5.1, +5.3] | +2.1% [-2.1, +6.7] |
| llama3.1:8b | +61.1%, +59.0% | -1.5%, -0.1% | -6.8%, -7.9% | +1.0% | -0.9% |

The switch's 483a loss on gpt-oss is as large with 0144 as without it, so it does not come from the fill's decompression; part L's guess
(turbo/docs/pickdef-r34.md section 3a) was wrong. The fill's 12-image decompression ran on LOAD's workers, mostly before 483a. That leaves what the
pick changes on the request's own thread as the next suspect, for example the order and size of the lazy loads. It was not traced here. In every
run 483a is 3.7-4.0 thousand tok/s, about 5 ms, and the switch still makes the whole run 5.6-7.9% shorter.

## 4. Proofs and tests (pk = 882f3d193 for the v1 run and c7b2b5c17 for the final run; resolved trees identical apart from comments for the parse_keep part)

- 140-file proof (scripts/r28-libs2/prove.sh pr against pk, GPU/ARCH unset):
  - v1: 0 different with the switches unset, and 0 with DEFAULTS=0.
  - final: 0 different with the switches unset, and 0 with DEFAULTS=0.
- Unit, `scripts/r28-fold/checks.sh pk u`:
  - v1: 153 selected, 153 passed. This needed the turbo-unit-tests.py fix below, which r34-pr now also has as 3c249094a.
  - final: 153 selected, 153 passed.
  - test_turbo_pick_r33 alone: 4/4.
- Stand-in suites (scripts/ci/standin-suites.sh, 3 at a time): v1 17 ok, 0 failed; final 17 ok, 0 failed.
- `scripts/ci/turbo-lint.sh` and `turbo/tools/check.sh` pass on the branch.
- `scripts/ci/turbo-unit-tests.py` (commit 7c567e8bf): on a fresh build tree ctest leaves out a test's `command` while its executable is not built.
  Such a test is now built by its own target name (or that name less trailing `_parts`), and not reported as running an ENVIRONMENT path
  (`test_turbo_ptx_hybrid_jit` ran `/nonexistent`).

## 5. Not tested

- The A10G: that rig was terminated before this work.
- Warm requests, mini rows, granite, and a saved route directory. 0144 only changes the first run's fill, and with a route directory LOAD's
  record already holds the prepared text.
- Where gpt-oss's 483a switch loss comes from (section 3).
- A core of the one r34-pr crash.
