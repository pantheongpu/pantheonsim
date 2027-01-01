# Turbo offload policy: small kernels stay on the CPU (round 12)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Round 11 (`turbo/docs/ergo-proxy-a10g.md`) found that turbo with a real A10G decodes the mini-Ergo proxies 3 to 5 times slower than simple mode, while prefill
gains up to 2.9x. This round finds why, adds a size/cost policy as numbered patch `turbo/patches/0020-offload-policy.patch` (nothing in `engine/` is
edited), and measures it on the same rig type. **The proxies are not Ergo** (`turbo/docs/ergo-proxy.md`). Raw data: `docs/ergo-proxy-offload-data/`.
Scripts: `scripts/ergo-proxy/` (`r12_mini.py`, `r12_ollama.py`, `r12_table.py`, `r12_logits_diff.py`, `r12_mixed.cu`).

## 1. The rule before this round

Where it lives: `turbo/files/src/runtime/host_gpu.cpp` (the launch hook, around the "Turbo mode with VGPU_HOST_GPU_FIT=1" comment), and
`turbo/files/include/vgpu/host_gpu.hpp` (the cost functions). `vgpu-enterprise --mode turbo` sets `VGPU_HOST_GPU=turbo` and `VGPU_HOST_GPU_HISTORY=1` when it
finds a card (`src/mode.cpp`); the gate is patch `0002`.

1. A launch is refused for the card when its kernel is not admitted by turbo's classes, has no image the card can run, has an unsupported shape, or the
   program history holds the process back.
2. Every other launch, with the default `VGPU_HOST_GPU_FIT=1`, **goes to the card**: no size rule, no sample, no driver-start cost, no bans.
3. Exception (patch `0008`, section 29): after at least 2 changes of side (card to simulator or back) that moved at least 64 MiB in all and 8 MiB per
   change, the launches that follow are judged by the older size rules (`should_offload_with_start`: simulator estimate against card path, margin 2, floor
   40 us; a kernel without an estimate runs in the simulator and may be sampled by a forked copy). mini-Ergo A trips it after 3 changes (373 MiB).
   `VGPU_HOST_GPU_FIT=0` uses the size rules from the first launch.

## 2. Where the time went (measured, mini-Ergo A, turbo, A10G)

Round 11 guessed "each tiny kernel pays a PCIe copy and a launch". The counters say otherwise:

| | |
| --- | --- |
| Decode, simple / turbo (round 11 build) | 0.98 s / 5.3 s for 8 tokens |
| Launches | 2,792 on the card, 8,457 kept in the simulator (8,273 "too small" by the size rules after the trip) |
| Card path wall time (`host_gpu_turbo: card_s`) | 0.49 s in all |
| Simulator time of the kept launches (`sim_s`) | 0.37 s |
| **Deciding the 8,457 kept launches** (`VGPU_HOST_GPU_LOG=1`, `host_gpu_overhead: decide_s`) | **3.63 s**, 0.43 ms per launch |
| `perf record` (`ergo-proxy-offload-data/perf-base-miniA.txt`) | `sync_tracking` 11.8 %, `MemoryManager::card_slot` 6.7 %, red-black tree walks 4.4 %, `Residency::host_chunks` 1.3 % |

So the loss is the **per-launch bookkeeping of the card's memory** (`sync_tracking` walks every tracked range before any rule is asked), paid by every launch
including those kept in the simulator, and not the copies or the card. Control: `VGPU_HOST_GPU_FIT=0` puts 0 launches on the card and decode is still slow
(1.59, 0.75 and 0.86 tokens/s for A, B and the large config, against simple's 8.2, 2.7 and 1.9;
`ergo-proxy-offload-data/fit0-*.jsonl`).

## 3. The policy (patch 0020)

Turbo mode only, in `Runtime::launch`, before anything about the card is looked at (so a small launch costs a comparison):

* **Test 1, size.** A launch stays in the simulator unless `grid x block >= VGPU_HOST_GPU_MIN_THREADS` (wide) **or** `threads x static instruction count
  (x8 for a kernel with a loop) >= VGPU_HOST_GPU_MIN_WORK` (narrow but long). `0` takes a route away; both `0` is no policy (the engine's own default: its
  existing tests and e2e scripts are unchanged).
* **Test 2, cost** (`policy_pays`, `VGPU_HOST_GPU_POLICY_COST=0` turns it off): a launch that passed test 1 still stays when the card path costs more than
  half the simulator's time for it: `should_offload` with the simulator time taken as the code's lower bound (`static_sim_seconds`, loops not multiplied), the
  bytes the launch would push and the same bytes pulled back, and the driver start while it is not up. The round-11 counters show every MiB pushed came back
  (A: 248.7 in, 248.7 out), which is why the pull is priced.
* While the policy is on, its two tests stand in for the side-change rule (which hands launches to the size rules and their samples; a sample of the first
  blocks cost 0.15 s in one run).
* Summary line: `host_gpu_policy: min_threads= min_work= cost= kept= kept_cost=`; `VGPU_HOST_GPU_LOG=1` says why each launch stayed.
* **Defaults.** The `vgpu-enterprise` wrapper sets `VGPU_HOST_GPU_MIN_THREADS=16384` and `VGPU_HOST_GPU_MIN_WORK=67108864` (2^26) in turbo with a card, unless
  the user set them (`src/mode.cpp`, test `turbo_policy_keeps_user_settings`). A user who sets `VGPU_HOST_GPU` themselves gets no policy.
* Tests: `tests/unit/test_turbo_offload_policy.cpp` (6 tests, run on the rig: 6/6; `test_host_gpu_logic` 149/149 on the same build); wrapper tests
  `tests/run_tests.sh` (all pass on the rig).

### Step 3, residency

Buffers already stay on the card between consecutive offloaded launches (`resident`, default; `VGPU_HOST_GPU_WRITE_THROUGH=1` turns it off): in the round-11
log consecutive card launches push `0.00 MiB`. What is paid is the round trip at a change of side: the first card launch after the simulator has written
memory pushes all of it (A 248.7 MiB, B 1.3 GiB, large 5.6 GiB), and the simulator's next access pulls it all back. I added no residency mechanism; the cost
test prices that round trip instead, and that is what keeps these programs off the card. Cheaper tracking (an incremental `sync_tracking`) would help the
launches that do go to the card and is **not done**.

## 4. Threshold sweep (A10G, medians, prefill/decode tokens/s; launches on the card / in the simulator)

Final code, cost test on, MIN_WORK 2^26 unless stated, 2 alternating rounds (1 for the large config); `ergo-proxy-offload-data/sweep3-*.jsonl`:

| variant | A prefill | A decode | A card/sim | B prefill | B decode | B card/sim | large prefill | large decode | large card/sim |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| simple | 24.70 | 8.09 | | 15.72 | 2.70 | | 2.04 | 1.86 | |
| turbo (round 11) | 20.44 | 1.50 | 2792 / 8457 | 26.11 | 0.72 | 8076 / 9362 | 6.29 | 0.62 | 2003 / 4471 |
| MIN_THREADS 4096 | 24.34 | 8.38 | 0 / 11249 | 27.50 | 2.78 | 0 / 17438 | 8.97 | 1.87 | 0 / 6474 |
| **16384** | 25.20 | 8.98 | 0 / 11249 | 29.12 | 2.92 | 0 / 17438 | 9.24 | 1.89 | 0 / 6474 |
| 65536 | 25.29 | 8.98 | 0 / 11249 | 30.27 | 2.97 | 0 / 17438 | 9.35 | 1.88 | 0 / 6474 |
| MIN_WORK 2^24 (threads 16384) | 25.08 | 8.97 | 0 / 11249 | 28.54 | 2.91 | 0 / 17438 | 9.22 | 1.81 | 0 / 6474 |
| MIN_WORK 2^28 | 25.27 | 8.98 | 0 / 11249 | 29.16 | 2.90 | 0 / 17438 | 9.26 | 1.88 | 0 / 6474 |
| **cost test off** (16384, 2^26) | 12.20 | 5.46 | 56 / 11193 | 3.03 | 0.68 | 487 / 16951 | 0.88 | 0.59 | 90 / 6384 |

Reading: every setting from 4096 to 65536 threads, and MIN_WORK from 2^24 to 2^28, gives the same decode within the run-to-run spread, with 0 launches on the
card for these proxies; the cost test is essential (without it, 56 to 487 launches push 6 to 123 GiB over PCIe, prefill is 1.7 to 8.6 times slower than the round-11 turbo and decode
is no better than it in B and the large config). **Best default: 16384 threads and 2^26 work**: the middle of the flat region; a lower threshold leaves more mid-size launches to pay
the decision cost (4096: A decode spread 7.7 to 9.0), a higher one gives up narrow launches that may still pay. This is a choice inside a plateau, not an
optimum the data singles out.

Earlier builds of the same sweep, kept in the raw data because they explain the design: `sweep1-*` (threads floor only, no cost test: 2 to 6 launches still
reached the card, pushed 0.25 to 5.6 GiB, and A decode fell to 7.0 with one more launch than the best setting), `sweep2-*` (cost test with the loop factor in the
simulator's bound and the side-change rule still active: the first `CatArrayBatchedCopy` launches passed the test, and a 0.15 s forked sample followed).

## 5. Final alternating runs (A10G, 5 alternating rounds, medians with range)

Variants: `simple`; `turbo_r11` (the round-11 build, no policy); `policy` (this branch, wrapper defaults, nothing set by hand). Mode order rotated each round.

| | simple | turbo (round 11) | turbo with the policy |
| --- | --- | --- | --- |
| mini-Ergo A prefill tokens/s | 24.64 (24.44 to 24.73) | 20.39 (20.32 to 20.47) | 25.22 (25.21 to 25.34) |
| mini-Ergo A decode tokens/s | 8.18 (8.08 to 8.19) | 1.50 (1.50 to 1.51) | **9.01 (8.90 to 9.10)** |
| mini-Ergo B prefill | 15.74 (15.70 to 15.77) | 26.12 (26.07 to 26.14) | 29.09 (28.97 to 29.19) |
| mini-Ergo B decode | 2.72 (2.69 to 2.76) | 0.72 (0.72 to 0.72) | **2.91 (2.90 to 2.95)** |
| large config prefill | 2.05 (1.71 to 2.20) | 6.29 (6.28 to 6.31) | 9.26 (9.24 to 9.29) |
| large config decode | 1.85 (1.84 to 1.86) | 0.62 (0.62 to 0.63) | **1.89 (1.88 to 1.90)** |
| smollm2:135m prefill (Ollama) | 25.1 (25.0 to 25.4) | 38.4 (36.0 to 39.1) | 38.1 (37.7 to 39.4) |
| smollm2:135m decode (2 tokens) | 1.16 (1.13 to 1.20) | 1.14 (1.14 to 1.20) | 1.16 (1.14 to 1.17) |
| granite3.1-moe:1b prefill (Ollama) | 6.58 (6.43 to 6.66) | 6.72 (6.49 to 6.78) | 6.69 (6.28 to 6.93) |
| granite3.1-moe:1b decode (16 tokens) | 0.281 (0.270 to 0.281) | 0.281 (0.270 to 0.283) | 0.276 (0.253 to 0.288) |
| mixed control, heavy launches (s) | 1.157 (1.150 to 1.177) | 0.119 (0.117 to 0.124) | 0.118 (0.118 to 0.121) |
| mixed control, 3,000 tiny launches (s) | 0.060 (0.059 to 0.061) | 0.055 (0.055 to 0.055) | 0.021 (0.021 to 0.021) |

* Goal met on every proxy: **decode is never slower than simple** (A 1.10x, B 1.07x, large 1.02x, Ollama equal within the spread), and prefill keeps its gain
  over simple and over the round-11 turbo (A 1.02x and 1.24x, B 1.85x and 1.11x, large 4.5x and 1.47x; the mini-Ergo "prefill" is the first pass and includes
  start-up).
* The mixed control (`scripts/ergo-proxy/r12_mixed.cu`: 3 launches of 1 M threads with a 20,000-iteration loop, then 3,000 one-block launches) is where the
  card pays: with the policy the heavy launches still run on the card (0.118 s against the simulator's 1.157 s) and the tiny ones stay in the simulator (0.021 s
  against 0.055 s when each went to the card). Checksums equal in all three.
* **In none of the proxies did the card pay.** With the policy 0 launches reach it in mini-Ergo A, B and the large config. The prefill gain over simple that
  remains is turbo's CPU arithmetic (`turbo/docs/turbo-cpu.md`), which the card-less runs also have; round 11's "prefill gains from the card" was not the card.
  Ollama: the runner's counters are lost when it is killed (as in round 11), so whether any Ollama kernel reached the card is still **not shown**.
* granite text: simple 5 of 5 and round-11 turbo 5 of 5 gave "Once upon a time, in the vast and mystical realm of Eldoria"; with the policy 3 of 5 did, the
  others gave two different openings. Granite's expert logits are near ties, and the policy changes which arithmetic runs (below); one sample per run does
  not give a cause.

## 6. Same bits?

* **Policy off is the same bits as turbo before this round**: the policy build with `VGPU_HOST_GPU_MIN_THREADS=0 VGPU_HOST_GPU_MIN_WORK=0` gives the same
  logits hash as the round-11 build (A `f338eba7...`, B `a8646ff1...`).
* **Policy on is not bit-identical to turbo with the card**, and cannot be: it moves launches from the card's arithmetic to turbo's CPU arithmetic. It is
  bit-identical to turbo with no card use (A: `5ada5b18...` with the policy and with `VGPU_HOST_GPU_FIT=0`, where nothing reaches the card; the same hash
  came from every setting of the sweeps, whether 0 or up to 6 launches reached the card, B `0e22a55a...` and the large config `c399d9d0...` likewise). Against simple, the final fp16 logits differ by one fp16 step, as the round-11 turbo's do
  (`ergo-proxy-offload-data/logits-diff.txt`: A max abs 1.7e-3 against 2.0e-3, B 2.9e-3 against 2.9e-3, logits up to 1.8 and 2.5; top-1 token the same).
* `scripts/r6prove/prove.sh` (16 whole programs and 19 kernel workloads, simple and turbo, no card, D2H hashes and counters): see section 7.

## 7. r6prove, card-less turbo, round-11 build against this branch

The same-bits proof of `scripts/r6prove/prove.sh` was run for the round-11 engine build and for this branch (the policy's code is in the second), on the rig,
pinned to one vCPU: 16 whole programs (`scripts/bench-programs/programs.txt`) and the 19 `bench_turbo` kernel workloads, each in simple and in turbo, 70 runs
per build, all exit code 0. Per run it keeps the hash of every device-to-host copy (`.d2h`) and the counter lines (`.counters`). **All 140 files are
byte-identical between the two builds** (`ergo-proxy-offload-data/prove-hashes-base.sha256` is the list of hashes; the pol side has the same list). This run
has no card in the loop (`VGPU_ENTERPRISE_MODE=turbo` set directly, not `VGPU_HOST_GPU`), so it proves that the patch changes nothing outside the host-GPU
path (CPU turbo and simple are the same); the effect of the policy on the card path is the section 6 comparison. Logs: `prove-base.log`, `prove-pol.log`.

## 8. Limits

* One rig (g5.4xlarge, A10G, driver 620.70.06, nvcc 13.2, one run of each setting at a time, no pinning), 5 alternating rounds per cell (large config in the
  sweep: 1); ranges, not confidence intervals.
* The cost test's constants (12 GB/s push, 10 GB/s pull, 7 us launch, 100 M warp-instructions per second for the simulator's bound, margin 2) are the
  engine's, measured earlier on other machines; a card on a slower link, or a much slower CPU, moves the break-even. The simulator's bound is one pass over the
  static instructions, so it errs towards sending a long-loop kernel; the thread floor (and the work route, whose loop factor of 8 is a guess) decide narrow
  long kernels, and I did not test a narrow long kernel with a large push.
* The proxies never reach the card with the policy on. Whether a real model's big matrix multiplications (the real Ergo, MXFP4, 256 experts) pay, I did not
  measure; round 11's extrapolation is unchanged by this.
* `sync_tracking` still costs 0.4 ms for a launch that passes the size test (it runs before the cost test, which needs the bytes). A program of many
  mid-size launches that the cost test then keeps would still pay it.
* Engine e2e tests (`e2e_host_gpu`) were not rerun: the engine's default is no policy and its code path is the old one when the policy is off (the unit tests
  of the engine's host-GPU logic pass, 149/149).
* The policy is turbo-only and wrapper-defaulted; `VGPU_HOST_GPU=turbo` set by hand, as the engine's own scripts do, still sends every launch as before.
