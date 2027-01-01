# Round 35 part F (patch 0150): SECONDRUN's Ollama first token, and whether SECONDRUN can be a default

Branch `r35-secondrun` off origin/r34-pr f46778bad. Scripts: `scripts/r35-secondrun/` (`setup.sh`, `series.sh` one series of runs from an empty
history, `startup.py` the Ollama runner's start at ms resolution, `decide.sh`, `ttft.sh`, `finrows.sh`, `run1.sh`, `verify.sh`, `trace.sh`,
`spawn.sh`, `bw.sh`, `proofs.sh`, `table.py`, `mknosr.py`). Data: `docs/secondrun-r35-data/` (`a10g/`, `bw/`; series lines, tables, verify,
proofs; no logs).

Rigs:
- f: g5.2xlarge us-east-1 (i-0xxxxxxxxxxxxxxxx), A10G (sm_86), driver 620.70.10, 8 vCPUs, CUDA 13.0, torch 2.14.1+cu130, Ollama 0.21.0
  (granite3.1-moe:1b) and 0.40.21 (llama3.1:8b, `OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1`), simulated `nvidia/a10g`, vCPUs 0-7.
- f2: g7e.4xlarge us-east-2 (i-0xxxxxxxxxxxxxxxx), RTX PRO 6000 Blackwell Server Edition (sm_120), driver 620.70.10, 16 vCPUs, simulated
  `nvidia/rtx-pro-6000-server`, vCPUs 0-15.

Builds (scripts/r29-ergo2/build.sh, Release, LTO off):
- `base` = origin/r34-pr f46778bad (0132 in it).
- `nosr` = base with 0132's three runtime hooks taken out (`mknosr.py`: the note after a card module load, the cuBLAS shape note, the exit step;
  diagnostic only).
- `fin` = 0150 v1 (7cd99094a: the card gate).
- `fin2` = 0ab1a49cd (the gate, posix_spawn, `SECONDRUN=all`): the code of this branch's head.

## Answer

- **The "+0.25 s Ollama first token" is not SECONDRUN's.** Ollama 0.21 and 0.40 both check the runner every 250 ms, so ttft and load_duration
  move in 0.25 s steps. Measured at 2 ms resolution (`startup.py`, the runner's own `/health`), the runner's ready time on the A10G has two levels
  in run 1 (an empty history), about 1.2 s and 1.45-1.5 s. Every build lands on the high level in 2-4 of 10 runs: base, nosr (0132's hooks out),
  SECONDRUN=1, and fin with and without it.
  - The step is inside llama.cpp's context set-up (`constructing llama_context` to `compute buffer size`): 0.646 s or 0.882 s in the traces (`trace.sh`).
  - It shows in run 1 only. Runs 2 and 3 agree within 0.01 s in every build and setting.
  - Under Ollama, SECONDRUN cannot gain anything either way. The runner is killed before its atexit handlers, so the exit step (the queue and the
    helper) never runs.
- **A real SECONDRUN cost was found on cards below sm_100, and removed.** Part K's cuBLAS shape replay did not look at the card. On the A10G,
  SECONDRUN=1 noted 185-221 shapes in every mini-B run and started a helper after 11 of 15 runs, for nothing: there is nothing to finalize on
  sm_86. Each start cost the exiting program about 0.9 s of wall (mini-B 9.96 -> 10.99 s in run 1): the double fork, as the same work started with posix_spawn costs 0.0003 s (section 3).
  - Patch 0150 gates SECONDRUN to sm_100+. With it, SECONDRUN=1 on the A10G is the same as off: mini-B 9.94 / 9.89 / 10.04 s against fin 10.26 /
    9.85 / 9.88. `VGPU_HOST_GPU_SECONDRUN=all` skips the gate.
  - The helper is now started with posix_spawn instead of a double fork, so the exiting program no longer copies its page tables twice. On the
    RTX, `spawn_s` is 0.0002 s and run 1's cost on mini-h2048 ALL went from +1.5% to +0.8%.
- **Default: still off (not in 0090), by a narrow margin.** On Blackwell, run 1 still costs +0.8% on both rows measured: mini-h2048 ALL+BIGCARD
  20.59 -> 20.76 s, and mini-B under the defaults 21.72 -> 21.88 s, whose ranges overlap. That is noting and hashing the images (0.099 s) and
  writing the queue (0.047 s). In exchange, runs 2 and 3 of mini-h2048 ALL are 71% faster (20.37 -> 5.89 s), and mini-B's runs 2-3 are a few
  percent faster, inside the noise.
  - The round's rule (run 2-3 gains without a run-1 loss) is not met. With 0150 it is harmless to turn on anywhere: a strict no-op off Blackwell
    and under Ollama.
  - Recommended use: set it (or `all`) wherever a Blackwell machine reruns ALL/BIGCARD programs. Making it implied by `VGPU_HOST_GPU_ALL=1` on
    sm_100+ is a decision for the fold, not made here.

## 1. Decides (A10G, one series of 3 runs per variant, `decide.sh`; `a10g/table-dec.md`)

| row | variant | ttft s run 1 / 2 / 3 | runner ready s run 1 / 2 / 3 |
|---|---|---|---|
| granite (0.21) | base | 4.71 / 1.92 / 2.46 | 1.268 / 1.192 / 1.281 |
| granite | sr (SECONDRUN=1) | 4.69 / 1.93 / 2.45 | 1.192 / 1.227 / 1.198 |
| granite | nosr | 5.07 / 1.93 / 2.46 | 1.508 / 1.176 / 1.277 |
| granite | d0 (DEFAULTS=0) | 44.5 / 3.65 / 17.0 | 1.513 / 1.479 / 1.491 |
| llama3.1:8b (0.40) | base / sr / nosr | 9.44 / 5.25 / 4.31; 9.18 / 5.09 / 4.31; 9.03 / 5.08 / 4.32 | (not captured in this pass) |
| llama3.1:8b | d0 | 107 / 9.3 / 156 | |

- Texts are the same as native (granite 9cd49023, llama 600d12c2) everywhere, except DEFAULTS=0's granite run 3 and llama run 1.
- mini-B (wall s, runs 1/2/3; noisy, same ids): base 15.0 / 11.1 / 9.9, sr 11.5 / 10.9 / 10.2, nosr 10.8 / 9.9 / -, d0 11.2 / 10.5 / 9.8.
  sr noted 213 cuBLAS shapes (mercury=0) and started a helper.

## 2. The runner's start under Ollama (A10G)

`ttft.sh`: 6 series per variant, each runs 1-2 from an empty history, order rotated. `run1.sh`: 10 more run-1-only series per variant, adding
fin and fin+SECONDRUN=1. Medians [min, max] (`a10g/table-tt.md`, `a10g/table-r1.md`).

| row | variant | ttft run 1 | ttft run 2 | runner ready run 1 | runner ready run 2 |
|---|---|---|---|---|---|
| granite | base | 4.761 [4.709, 4.914] | 1.925 [1.920, 1.934] | 1.246 [1.231, 1.281] | 1.268 [1.215, 1.302] |
| granite | nosr | 4.927 [4.796, 5.074] | 1.935 [1.926, 1.941] | 1.254 [1.210, 1.508] | 1.226 [1.192, 1.274] |
| granite | sr | 4.974 [4.694, 5.072] | 1.924 [1.921, 1.931] | 1.461 [1.201, 1.519] | 1.232 [1.177, 1.297] |
| llama | base | 8.969 [8.941, 9.437] | 5.050 [5.041, 5.307] | 6.227 [6.212, 6.578] | 4.217 [4.191, 4.349] |
| llama | nosr | 9.075 [8.940, 9.452] | 5.066 [5.051, 5.310] | 6.337 [6.053, 6.623] | 4.237 [4.219, 4.381] |
| llama | sr | 9.207 [8.966, 9.442] | 5.049 [5.045, 5.062] | 6.354 [6.150, 6.654] | 4.237 [4.194, 4.255] |

Run 1 only, granite, 10 series each (`run1.sh`; sorted runner-ready seconds in `a10g/table-r1.md`'s source lines):

| variant | ttft run 1 | runner ready run 1 | series on the high level (> 1.4 s) |
|---|---|---|---|
| base | 4.745 [4.591, 5.069] | 1.258 [1.214, 1.500] | 3 of 10 |
| nosr | 4.774 [4.585, 5.006] | 1.251 [1.202, 1.455] | 2 of 10 |
| base SECONDRUN=1 | 4.934 [4.691, 5.080] | 1.256 [1.196, 1.503] | 4 of 10 |
| fin | 4.722 [4.588, 4.979] | 1.259 [1.201, 1.496] | 2 of 10 |
| fin SECONDRUN=1 | 4.755 [4.700, 5.059] | 1.264 [1.219, 1.510] | 3 of 9 |

- The ttft.sh medians (sr 1.461) were 3 of 6 on the high level. With 10 more each, the levels are spread over every build, the one without the hooks
  included.
- Run-1 ttft with SECONDRUN=1 on base sits 0.15-0.2 s above unset in all three sets (tt, fr, r1); fin+SECONDRUN=1, which does no SECONDRUN work on
  this card, sits 0.03-0.09 s above fin. Both gaps are inside the run-1 ranges. [Not settled: the base SECONDRUN=1 gap is consistent in direction;
  0150 removes whatever it is on the A10G.]
- Where the step is (`trace.sh`: `VGPU_HOST_GPU_LOG=1`, every serve-log line timestamped as it appeared, 4 series each of base and base
  SECONDRUN=1, `a10g/trace-context.txt`). The extra ~0.24 s is between `llama_context: Flash Attention was auto` and `llama_context: CUDA0 compute
  buffer size` (0.646 s low, 0.882 s high). That is llama.cpp's graph reserve. It launches no kernel, so turbo prints no line inside it. The high
  level came once in each variant (base-2, sr-1). [Inferred: CPU contention between the reserve and turbo's background work on 8 vCPUs; not split further.]

## 3. The A10G rows with 0150 (`finrows.sh`: 5 series of runs 1-3 from an empty history per variant, order rotated; `a10g/table-fr.md`)

| row | variant | run 1 | run 2 | run 3 |
|---|---|---|---|---|
| mini-B wall s | base | 9.964 [9.935, 11.346] | 9.990 [9.903, 11.196] | 9.890 [9.503, 9.967] |
| mini-B | base SECONDRUN=1 | 10.992 [10.809, 11.761] | 10.831 [9.875, 11.561] | 10.745 [10.028, 11.730] |
| mini-B | fin | 10.255 [9.923, 11.266] | 9.850 [9.507, 10.161] | 9.882 [9.515, 11.122] |
| mini-B | fin SECONDRUN=1 | 9.941 [9.572, 9.991] | 9.887 [9.544, 11.003] | 10.040 [9.849, 10.103] |
| mini-B | fin DEFAULTS=0 | 10.751 [10.626, 11.337] | 10.583 [10.440, 10.606] | 10.606 [10.564, 10.638] |
| granite ttft s | base | 4.735 [4.721, 4.941] | 1.923 [1.921, 1.924] | 2.447 [2.441, 2.452] |
| granite | base SECONDRUN=1 | 4.909 [4.797, 4.950] | 1.920 [1.918, 1.922] | 2.445 [2.438, 2.499] |
| granite | fin | 4.780 [4.724, 5.075] | 1.922 [1.922, 1.933] | 2.449 [2.444, 2.458] |
| granite | fin SECONDRUN=1 | 4.869 [4.749, 4.899] | 1.918 [1.917, 1.925] | 2.440 [2.438, 2.478] |
| granite | fin DEFAULTS=0 | 44.582 [44.500, 44.784] | 3.641 [3.634, 3.647] | 16.962 [16.957, 16.968] |

- mini-B base SECONDRUN=1 per run (`a10g/series.txt`, `fr-miniB-basesr-*`): the shapes met vary between runs (185-221), so a helper started after
  11 of 15 runs. Runs that started one took 10.8-11.8 s, and those that did not took 9.9-10.1 s (base 9.9-10.2). A start cost the exiting program
  about 0.9 s: round 34's double fork (measured against posix_spawn below).
- fin SECONDRUN=1 notes nothing and starts nothing on this card (no `host_gpu_secondrun:` line): it equals fin.
- **Fork against spawn, the same work** (`spawn.sh`, 5 series of runs 1-3 per variant, rotated; `a10g/table-sp.md`): `fin2 SECONDRUN=all` passes the
  gate and so does on the A10G what base SECONDRUN=1 does (the shapes, a helper after most runs), with posix_spawn instead of the double fork.
  mini-B wall s, runs 1 / 2 / 3: base 9.993 / 9.879 / 9.880; base SECONDRUN=1 (fork) 10.805 [10.795, 11.027] / 10.760 / 10.877; fin2 10.025 /
  9.882 / 9.881; **fin2 SECONDRUN=all (spawn) 10.009 [9.982, 10.052] / 9.926 / 9.957**; fin2 SECONDRUN=1 (gated) 9.963 / 9.928 / 9.983. Per run,
  the fork's runs that started a helper took 10.76-11.02 s and the spawn's 9.93-10.28 s (`spawn_s` 0.00028-0.00032 s). The 0.8-0.9 s was the
  fork.
- Granite decode and prefill tok/s are the same in every non-d0 variant (346-350 and 7,070-7,200 tok/s in runs 2-3; `a10g/table-fr.md`).
- A/A: fin against base, unset, is within the run-to-run spread on every row.

### Tie-aware verify (A10G, `verify.sh`, `scripts/r34-keepfix/tieverify.py`; `a10g/verify.txt`)

One series of 3 runs each of base / fin / fin SECONDRUN=1 / fin DEFAULTS=0 with `mini_ergo_margin.py`: mini-B 12 ok (fp16, `--mant 10`),
mini-h2048 12 ok (bf16, `--mant 7`): no divergence, every step within 2 ulps of native.

## 4. Blackwell (f2; `bw.sh`; `bw/table.md`, per-run lines `bw/series.txt`, summary lines `bw/secondrun-lines.txt`)

Runs 1-3 from an empty history, each next run after the helper finished. Wall s, medians [min, max].

| row | variant | series | run 1 | run 2 | run 3 |
|---|---|---:|---|---|---|
| mini-h2048 ALL+BIGCARD | base | 5 | 20.549 [20.536, 20.852] | 20.410 [20.374, 20.455] | 20.409 [20.309, 20.533] |
| | base SECONDRUN=1 (round 34: double fork) | 5 | 20.858 [20.812, 21.221] (+1.5%) | 5.851 [5.791, 5.922] | 5.829 [5.816, 6.233] |
| | fin2 | 5 | 20.590 [20.529, 20.928] | 20.368 [20.340, 20.460] | 20.398 [20.315, 20.510] |
| | **fin2 SECONDRUN=1** | 5 | **20.760 [20.645, 20.783] (+0.8%)** | **5.887 [5.813, 6.272] (-71%)** | **5.863 [5.832, 5.922] (-71%)** |
| | fin2 DEFAULTS=0 | 1 | 20.589 | 18.242 | 8.409 |
| mini-B (defaults) | base | 3 | 22.141 [21.607, 22.621] | 7.729 [7.194, 7.983] | 10.269 [7.660, 10.363] |
| | fin2 | 3 | 21.717 [21.581, 21.849] | 7.683 [7.292, 10.205] | 8.084 [7.965, 8.110] |
| | fin2 SECONDRUN=1 | 3 | 21.880 [21.677, 22.270] (+0.8%) | 7.310 [7.288, 8.090] | 7.410 [7.165, 7.734] |
| | fin2 DEFAULTS=0 | 1 | 21.744 | 6.588 | 6.598 |
| granite (Ollama 0.21) ttft | fin2 | 3 | 9.765 [9.723, 9.800] | 1.392 [1.141, 1.403] | - |
| | fin2 SECONDRUN=1 | 3 | 9.791 [9.716, 10.000] | 1.395 [1.145, 1.400] | - |

- fin2 SECONDRUN=1, mini-h2048 run 1: `note_s` 0.099 s, `write_s` 0.047 s (15 images, 160.5 MiB queued; 115 shapes), and `spawn_s` 0.0002 s,
  the same in all 5 series. The helper after run 1 took 32.4 s (690 MiB of card memory, as in round 34). After that, run 2 and run 3 start no
  helper (`helper=none`).
- mini-B fin2 SECONDRUN=1: 1-4 Mercury images (finalized in the run, at most 2 noted) and 188-197 shapes each run with 5-12 new. A helper starts
  after every run (2-6 s, idle priority). mod_load in runs 2-3 is 0.17-0.69 s against fin2's 0.27-3.2 s; the wall gain is inside the noise.
- Ids are the same as native (`bw/native-ids.txt`) in every run. The final-logit verify against native, worst per variant (`bw/verify.txt`), is
  7.576e-3 on mini-h2048 for every variant (round 34's value) and 1.402e-3 on mini-B (1.343e-3 with DEFAULTS=0).
- Granite on the RTX: the run-1 runner-ready medians are 0.843 against 0.994 s (3 series each), the same two-level spread as on the A10G. ttft
  medians differ by 0.03 s.
- Not this part's, seen in passing: on mini-B under the defaults, runs 2-3 are slower than DEFAULTS=0 on the RTX (7.7-8.1 against 6.6 s; round 34
  part K saw the same, 7.64 against 6.52).

## 5. The change (patch 0150 + 0132's overlay header)

- `turbo/patches/0150-secondrun-card.patch` (host_gpu.cpp): `r34sr_ready` asks `r35sr::card_finalizes(host_known, host_sm)` first, when the switch
  is on and not `all`.
  - Below sm_100 the state is cached as off. Nothing is noted, no shape is kept, no exit step runs, and 0137's AHEAD follows, since it asks
    `r34sr_ready`.
  - An unread card (`host_known` false) returns false without caching, so it is asked again later.
- `turbo/files/include/vgpu/host_gpu_r35_secondrun.hpp`: the rule (`kFirstFinalizingSm` = 100), `any_card` (`VGPU_HOST_GPU_SECONDRUN=all`).
- `turbo/files/include/vgpu/host_gpu_r34_secondrun.hpp` (0132's own file):
  - `finish` starts the helper with `posix_spawn`: `POSIX_SPAWN_SETSID`, an empty signal mask, /dev/null on 0-2, the lock on fd 3, and every other
    descriptor closed (`posix_spawn_file_actions_addclosefrom_np`, glibc 2.34+). Round 34's double fork stays as the fallback.
  - The helper is the exiting program's child and is reparented when it exits. It lowers its own priorities (`lower_priority`: nice 19,
    SCHED_IDLE, idle I/O), which its load and replay processes inherit.
  - New `spawn_s=` on the summary line.
- Unit test `turbo/files/tests/unit/test_turbo_secondrun_r35.cpp` (4 cases: older cards, sm_100+, an unknown card waits, `all` and only `all`).
  It is found by `scripts/ci/turbo-unit-tests.py`, with no list to edit. test_turbo_secondrun_r34 (finish and the helper start, with /bin/true as
  the CLI) now runs through the spawn path.
- README row for 0150.

## 6. Proofs

- fin (0150 v1, `a10g/proofs-fin.txt`):
  - apply.sh rc 0 with no "does not apply"; check.sh 615 files.
  - Unit tests 160/160 (scripts/ci/turbo-unit-tests.py build + test, test_turbo_secondrun_r35 included).
  - Stand-in suites 17 ok, 0 failed.
  - 140-file proof base against fin: 0 different unset, 0 with DEFAULTS=0, 0 with SECONDRUN=1 on both sides.
- fin2 (the head's code, `a10g/proofs-fin2.txt`):
  - apply.sh rc 0, no "does not apply"; check.sh 615 files.
  - Unit tests 160/160: test_turbo_secondrun_r34 passed through the spawn path, test_turbo_secondrun_r35 passed.
  - Stand-in suites 17 ok, 0 failed.
  - 140-file proof base against fin2: 0 different unset, 0 with DEFAULTS=0, 0 with SECONDRUN=1 on both sides.
- Laptop: apply.sh, check.sh ("615 files checked"), scripts/ci/turbo-lint.sh ("turbo-lint: ok") on the head.

## 7. Not tested

- Other Blackwell cards (B200 sm_100, RTX 5090 sm_120 consumer). The gate's sm_100 threshold rests on CUDA 13 putting Mercury sections in sm_100+
  cubins. The finalize budget itself was measured on sm_120 only.
- A run started while a helper works, with posix_spawn (round 34's srnow). A card near full memory with the helper's context.
- The run-1 step in llama.cpp's graph reserve was located but not explained (section 2).
- Reducing run 1's remaining 0.15 s on Blackwell: the copy and hash of the noted images and the queue write.
- Ollama 0.40 on the RTX; qwen3.5 rows.
