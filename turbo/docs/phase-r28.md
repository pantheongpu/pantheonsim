# Switching sides by phase: measured, not built (round 28 part L)

Part L asked whether the router (patch 0067) should switch policies in the middle of a run, moving the memory along with the switch. The idea:
choose a policy for the prefill and another for the decode, and price each switch with its move included.

**Result: the "decides" measurement says stop, and nothing is built.** No row gains anything close to 10 % in whole-run time. The best composed
split is 2.0 % faster on one row (h2048-n128, an information row) and slower than the best single policy on every row of the rule. A bound that
also leaves out the move and sets up each part of the run on its own cheapest policy is at most 5.3 %. Patch 0068 was not written.

Rig: g6.4xlarge, NVIDIA L4 (sm_89, driver 620.70.10), AMD EPYC 7R13 (AVX2, no AVX-512), us-west-2, CUDA 13.0 toolkit, torch 2.14.1 cu130. The tree was
r28-base (5fe1a74e, which builds; 5c4ea8bf changes only a test) built with `scripts/r27/build.sh`. Data is in `docs/phase-r28-data/`.

## Step 0: the stack on the card

- **Build:** b1d7623f did not compile. 0065's load counters (`R27Stats r27`) and 0067's router (`std::unique_ptr<Router> r27`) were both
  members named `r27` of `Runtime::Impl`. The fix renames 0065's counters to `jit_stats` (988a5be7, cherry-picked into r28-base as 5fe1a74e).
- **Unit tests:** turbo.yml's two ctest sets pass 11/11 and 79/80. The failure is `test_turbo_fp4_gemm`, which dies with SIGILL on this CPU. fc40461f
  fails it the same way (AVX-512 code called with no check). r28-base 5c4ea8bf gates that case.
- **Stand-in driver:** `run_host_gpu_stub.sh` (step 67, the router, included) and `run_host_gpu_multi_stub.sh` both pass.
- **140-file proof** (fc40461f against the stack, simple and turbo, no card seen): files=140, different=0, rc nonzero 0 and 0
  (`step0/prove/RESULT`, hashes of both sides in `step0/prove/*.sha256`).
- **Timing:** 5 alternating rounds, pinned to vCPUs 0-15, median (range). The table below matches 0067's L4 table: the warm router equals the best
  fixed setting on both rows.

| row | metric | default (ROUTE=0) | ALL=1 | router, warm table | A/A (warm again) |
|---|---|---:|---:|---:|---:|
| mini-B | wall_s | 5.518 (5.484-5.536) | 4.843 (4.806-4.864) | 4.873 (4.848-4.906) | 4.853 (4.835-4.925) |
| mini-B | decode tok/s | 9.81 | 11.41 | 11.35 | 11.24 |
| mini-B | prefill tok/s | 85.7 | 130.2 | 129.5 | 129.3 |
| h2048 (prompt 32, new 16) | wall_s | 4.732 (4.717-4.748) | 5.140 (5.132-5.154) | 4.721 (4.710-4.724) | 4.730 (4.725-4.748) |
| h2048 | decode tok/s | 25.17 | 18.46 | 25.13 | 25.16 |
| h2048 | prefill tok/s | 45.2 | 34.6 | 45.3 | 45.1 |

The warm variant's route table (`~/r27/rt0`) was trained by three runs of each row before the timed rounds.

## The decides measurement

### Method

`scripts/r28/decide.sh` runs each row under each fixed policy of the router, with `VGPU_HOST_GPU_ROUTE_DIR=off` (no route table):

- `VGPU_HOST_GPU_ROUTE=default`, `card` and `cpu`;
- `default` a second time, as the A/A control.

Each row ran 5 alternating rounds after a warm-up round, pinned to vCPUs 0-15. `mini_ergo.py` reports prefill_s and decode_s; `wall_s` is the
whole process.

**The move** (`scripts/r28/movecost.py`, `movecost.sh`):

1. Each row runs natively on the L4 (no simulator).
2. The caching allocator's segments are taken: the ranges a program under the simulator allocates, one `cudaMalloc` each, 137 to 309 ranges.
3. Buffers of the same sizes are copied one range at a time against pageable host memory, both ways, 5 times; the median is used.

It moves the whole live set, not only the recently touched part, so it is the most a move could cost. It does not include re-arming the write watch
or the simulator's page bookkeeping.

**The composed split.** For each prefill policy P and decode policy D (D different from P):

    wall(P) - decode_s(P) + decode_s(D) + move(P -> D)

That is the run as P runs it to the end of its prefill, one move, then D's decode. The move uses the direction D needs: to the CPU it is a pull, to the
card a push, and to or from default (which holds memory on both sides) the larger of the two. This figure is composed from measured parts; it is not a
run.

**The bound.** Each of the three parts of a run on its own cheapest policy, with no move:

- setup = wall - prefill - decode (the process start, torch's import, the weights' init, the exit);
- prefill;
- decode.

No router can reach it; it is an upper limit on what any switching by phase could gain.

### Per policy (median and range of 5 rounds; full table in `decide/DECIDE.md`)

| row | policy | wall_s | prefill_s | decode_s | setup (wall - prefill - decode) |
|---|---|---:|---:|---:|---:|
| P2048 (h2048, prompt 256, new 2) | default | 4.964 (4.956-4.991) | 1.399 | 0.126 | 3.437 |
| | card | 5.141 (5.079-5.149) | 1.296 | 0.255 | 3.571 |
| | cpu | 4.898 (4.884-4.904) | 1.552 | 0.122 | 3.219 |
| | default (A/A) | 4.951 (4.936-4.975) | 1.396 | 0.125 | |
| P4096 (h4096, prompt 256, new 2) | default | 10.860 (10.821-10.893) | 2.197 | 0.167 | 8.498 |
| | card | 11.405 (11.342-11.426) | 2.277 | 0.286 | 8.831 |
| | cpu | 11.422 (11.413-11.431) | 2.985 | 0.212 | 8.225 |
| | default (A/A) | 10.871 (10.821-10.880) | 2.201 | 0.166 | |
| h2048 (prompt 32, new 16) | default | 4.727 (4.721-4.748) | 0.710 | 0.637 | 3.383 |
| | card | 5.151 (5.113-5.173) | 0.925 | 0.874 | 3.350 |
| | cpu | 4.542 (4.525-4.550) | 0.632 | 0.680 | 3.223 |
| | default (A/A) | 4.723 (4.713-4.785) | 0.709 | 0.630 | |
| mini-B (prompt 128, new 8) | default | 5.516 (5.493-5.534) | 1.496 | 0.824 | 3.199 |
| | card | 4.848 (4.834-4.885) | 0.989 | 0.715 | 3.155 |
| | cpu | 5.711 (5.697-5.785) | 1.913 | 0.791 | 3.009 |
| | default (A/A) | 5.515 (5.497-5.565) | 1.497 | 0.827 | |
| P2048-n32 (information) | default / card / cpu | 6.163 / 8.369 / 6.174 | 1.400 / 1.305 / 1.558 | 1.313 / 3.465 / 1.398 | |
| h2048-n128 (information) | default / card / cpu | 8.907 / 11.050 / 9.106 | 0.710 / 0.928 / 0.632 | 4.798 / 6.758 / 5.258 | |
| mini-B-n64 (information) | default / card / cpu | 10.903 / 9.635 / 11.022 | 1.495 / 0.994 / 1.910 | 6.204 / 5.499 / 6.100 | |

The move of the whole live set, measured, median of 5:

| row | ranges | bytes | pull (card to host) | push (host to card) |
|---|---:|---:|---:|---:|
| P2048 | 309 | 754 MiB | 0.082 s (9.7 GB/s) | 0.080 s (9.8 GB/s) |
| P4096 | 137 | 2842 MiB | 0.241 s (12.3 GB/s) | 0.235 s (12.7 GB/s) |
| h2048 | 306 | 748 MiB | 0.081 s | 0.080 s |
| mini-B | 291 | 654 MiB | 0.072 s | 0.071 s |

### The decision

| row | best single policy (wall_s) | best split: prefill / decode | move s | split wall_s (composed) | gain | bound (no move, each part best) | bound gain |
|---|---|---|---:|---:|---:|---:|---:|
| P2048 | cpu 4.898 | cpu / default | 0.082 | 4.984 | -1.7 % | 4.642 | 5.2 % |
| P4096 | default 10.860 | default / cpu | 0.241 | 11.146 | -2.6 % | 10.589 | 2.5 % |
| h2048 | cpu 4.542 | cpu / default | 0.081 | 4.580 | -0.8 % | 4.499 | 0.9 % |
| mini-B | card 4.848 | card / cpu | 0.072 | 4.996 | -3.0 % | 4.711 | 2.8 % |
| P2048-n32 | default 6.163 | cpu / default | 0.081 | 6.170 | -0.1 % | 5.836 | 5.3 % |
| h2048-n128 | default 8.907 | cpu / default | 0.081 | 8.727 | 2.0 % | 8.646 | 2.9 % |
| mini-B-n64 | card 9.635 | default / card | 0.071 | 10.269 | -6.6 % | 9.505 | 1.3 % |

The rule needs at least 10 % on at least two rows. No row reaches it, even the bound with no move. So the work stops here.

## Why there is nothing to win on these rows

- **The setup dominates the whole run.** It takes 3.0 to 8.8 s, which is 55 % to 80 % of the wall time. Prefill and decode together are 1.3 to
  2.6 s on the rows of the rule, so even a perfect split of them is a small share.
- **The setup is cheapest under cpu on every row**, by 0.1 to 0.6 s, because no weight is pushed to the card while it is initialised. That is
  where the bound's 5 % on P2048 comes from, not from the prefill/decode split.
- **No row has a decode policy much better than its prefill policy.** "Card for the prefill, host for the decode" is the case that would
  pay, and it is not there:
  - Where the card's prefill is fastest (P2048 1.30 s, mini-B 0.99 s), the decode that goes with it is either also the card's (mini-B) or saves
    only 0.13 s (P2048: card decode 0.255 s against cpu 0.122 s) for a 0.08 s move.
  - That P2048 saving is less than the card's own setup costs over cpu's (0.35 s).
- **0067's motivating gap is real and does not translate into whole-run time.** P2048's decode under the card policy is half the speed of the
  host's (7.8 against 16.5 tok/s), and the same holds on the longer decodes (h2048-n128: card 18.9 tok/s against default 26.7).
  - But in each case the card is not the best prefill policy, except on P2048, by 0.1 s.
  - The router of 0067 already keeps these rows off the card.
- **The move is cheap.** The whole live set moves at 9.7 to 12.7 GB/s, 0.07 to 0.24 s. The move is not what blocks the split: the gap between
  the phases is.

Not measured here:

- whether longer prefills (thousands of tokens) or bigger models than mini-Ergo, on a card faster than the L4, open a gap. Part M's RTX PRO 6000
  table is where that would show;
- Ollama: its prefill and decode run in one server process, and its model load is the setup.

## Part M's flip storm, and how a design would handle it

Part M saw ALL=1 on a matched sm_120 profile flip the whole side on each refused launch: 3,690 flips, 1.27 TB moved, about 340 MB a flip. A
phase switch must not repeat that. Had this part been built:

- **A switch would come from the router only.** It would be a change of the phase's policy, decided on per-phase prices measured over windows
  of many units, as 0067's windows are. A single refused launch is a `cpu_only` unit: it runs on the CPU side, it is priced, and it never moves the
  side.
- **The bulk move would be done once per switch**, and only of ranges both live and touched by the side that will run in the last window. The
  residency tables 0050/0064 keep (`res`, `card_only_len`, the write watch's kept chunks) hold that. The rest would move lazily as today.
- **A switch would be taken only if its move's measured price fits the expected gain.** The move rate measured here is 9.7 to 12.7 GB/s on the L4,
  so 340 MB costs about 0.03 s. That is an estimate from this doc's rates, not a measurement of part M's case.
- **The switch count would be bounded per run** (hysteresis: a phase change must hold for a window before it is acted on).

Part M's storm comes from ALL=1's own per-launch fallback (0060 and 0061), not from the router. That path is not changed here.

## The default policy's output varies run to run: 0061's timing-dependent routing of cuBLAS products

Under `VGPU_HOST_GPU_ROUTE=default`, mini_ergo's `sha` changes from run to run on the same machine. In the decides runs, 5 rounds gave 2 to 5
different values; part P saw the same on an A10G. Under the card and cpu policies each row gives one sha. The `sha` hashes the token ids and the
final logits.

**The token ids never differ; only the logits' low bits do.** In every run of this section (50 runs: 2 rows, 5 variants, 5 each) and in the
decides runs, the ids are the same. Between two default runs of h2048 with different shas (`--dump`), 2,708 of 4,096 final logits differ, by at
most 0.0156 at a largest |logit| of 3.39. That is a few bf16 ulps.

**Cause.** Under the default policy every launch stays in the simulator here ("0 launches ran on the card"). The cuBLAS products, however, go
through patch 0061's `lib_call` (`src/runtime/host_gpu_r26_libs_members.inc`), and each call picks one of three paths, each with its own bits:

- the card's cuBLAS;
- the host (0061's host product);
- "the old way" (return 3 to patch 0029's own GEMM).

Two of those picks depend on wall-clock timing, not on the program:

1. **The warm race.** A product of a shape not seen yet starts a background thread that loads the library's kernel (`lib_warm_start`). Every call
   of that shape while the thread runs takes the old way (`host_gpu: cuBLAS call ... of a new shape: the old way while the library loads its
   kernel`). How many calls fall in that window depends on how long the load takes against the program's pace: `warm_calls` is 70 to 82 on h2048
   and 189 to 197 on mini-B, and the calls taking the old way change from run to run. The per-call path sequences of 4 h2048 runs differ at these
   lines (`shavar/lib-routes-4runs.tgz`).
2. **The measured rule.** `lib_choose` sends a call to the card or to the host from rates measured with the clock during the run (`RateBook`). In 5
   runs the card/host-by-rule counts move, for example 1,968/200 to 1,995/173 on h2048 and 3,349/250 to 3,369/230 on mini-B.

Each timing-dependent pick switched off in turn (`scripts/r28/shavar.sh`, 5 runs each, `shavar/SUMMARY`). Distinct shas in 5 runs:

| variant | h2048 | mini-B |
|---|---:|---:|
| plain default | 1 (but 2 to 3 in the decides runs) | 5 |
| `VGPU_HOST_GPU_LIBS_WARM=0` (no warm race; the measured rule still on) | 1 | 3 |
| `VGPU_HOST_GPU_LIBS_FORCE=1` (every call to the card, no rule and no warm) | 1 | 1 |
| `FORCE=1` and `WARM=0` | 1 | 1 |
| `VGPU_HOST_GPU_LIBS=0` (0029's own GEMM only) | 1 | 1 |

So it is **timing-dependent routing**, not an ordering race or uninitialised state:

- with both timing choices removed (FORCE, or the libraries off), every run gives one sha;
- the card and cpu policies give one sha each;
- the warm race alone accounts for h2048's variation;
- on mini-B the measured rule adds more on top.

On h2048 the measured rule's moving counts did not change the bits. That fits the products it moves there giving the same bits on both sides, but
that is not proven product by product.

**0067's router does not fix it.** The router picks the whole policy. Inside kDefault, 0061's per-call choices still run on the clock. With the
route table warm in step 0, h2048 gave 1 sha in 5 (warm) and 2 in 5 (warm_again); mini-B, which settles on the card, gave 1.

**What would make it stable (described, not built).** Decide each product's path per program, not per call from noise:

- **The warm race:** fix the number of old-way calls per new shape (for example the first call only), then wait for the load. Or carry the
  shapes seen into the route table, so a warm run loads them before their first call.
- **The measured rule:** decide once per shape class after a fixed number of probes and keep the decision for the rest of the run. Store it with
  the program's record in the route table, so the next run uses the same paths from its first call (as 0067 already does for whole policies).
- **The cost:** the first (cold) run would still differ from the warm ones; warm runs would repeat each other's bits.

This is not a few-line change: it touches 0061's warm path and its RateBook, and the warm path's speed must be re-measured. So no fix is
included here.

## The router's price on P2048

On P2048 the best single policy is cpu (4.898 s), while 0067's router chose the card from its per-unit price (226 against 290 us/unit on J's rig).
The router is mispricing because the setup is outside its units:

- **Its units are what this table measures.** On the units it sees (prefill plus decode), the card is cheaper here: 1.551 s against 1.674 s.
- **The setup is not in its units.** Driver start, module loads and the weights' first pushes come before the first unit or between units. The
  card's setup costs 0.352 s more than cpu's (3.571 against 3.219 s), which more than cancels that.

Part O's "no prestart for programs that never use the driver" changes this setup cost under cpu, so the comparison should be re-measured after it.

## Not tested

- No code changed: 0068 was not written, so there is no verify error to report for it.
- Ollama and the card table rows were not run for this part; the rule's rows were the mini-Ergo ones listed.
- The move was measured natively (torch's copies of buffers the sizes of the live ranges), not through the runtime's own pull and push paths.

## Files

- `scripts/r28/step0.sh`: step 0 (unit tests, stand-in driver, proof, timing).
- `scripts/r28/decide.sh`, `decide.py`: the per-policy rows and the decision table.
- `scripts/r28/movecost.py`, `movecost.sh`: the move.
- `scripts/r28/shavar.sh`: the default policy's run-to-run output, with each timing-dependent choice of 0061 switched off.
- `docs/phase-r28-data/step0/`, `docs/phase-r28-data/decide/` (`DECIDE.md`, `move.jsonl`, per-row JSON lines, logs), `docs/phase-r28-data/shavar/`.
