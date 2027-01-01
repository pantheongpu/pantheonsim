# route3: route2's four missing rules (round 29 part A, patch 0091)

Branch `r29-router3` off `r28-fold-ergo` ac5e121e. The patch is `turbo/patches/0091-router3.patch`, on top of 0086, and 0090 stays last. New and changed
files are under `turbo/files/`. There are two switches, both **off** by default:
- `VGPU_HOST_GPU_ROUTE3=1` turns on route3. It implies `VGPU_HOST_GPU_ROUTE2=1` and writes its own table (magic `vgpu-route3`, files `*.route3`). It
  never reads or writes a route2 table.
- `VGPU_HOST_GPU_ROUTE_GATEBOUND=1` is the 0067 gate bound. It is a sub-switch of 0067's router (route2 and route3 not needed): a learned gate (cpu
  or card) ends when it has cost `gate_bound_ratio` (1.5) times the cheapest other recorded gate, past a floor (0.25 s; 2 s for the card).

Rig: g7e.4xlarge, NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB), 16 vCPU, us-east-2 (203.0.113.1). Every number below was measured there, and
the numbers are compared only with each other. Raw data is in `docs/router3-r29-data/`, and the scripts are in `scripts/r29-router3/`.

## 1. What route3 changes

route2 (0078) runs one policy per run: cold, steady, trial or choice. route3 keeps that and adds the four rules round 28 found missing.
The rules are described in the header `vgpu/host_gpu_r29_router3.hpp`.

1. **A refused kernel prices a card trial instead of ruling the card out.**
   - The memory moves of each refused launch are in the trial's busy time, and the trial's bound compares that with the reference.
   - The side changes and the MiB they moved are kept with the price.
2. **The default's second run is bounded loosely.** It ends only at a checkpoint where it is behind by the hard share AND further behind than at the
   checkpoint before.
3. **The cold run explores a card window and records what it saw.** It records its profile, its incumbent, the windows' scores, and whether the
   program is card-eligible: at least `elig_share` (0.5) of its busy time simulated. Refusals no longer rule that out (Qwen4 refuses kernels
   without BIGCARD).
   - A card-eligible program prices the card first, held to the cold run's profile.
   - A policy the cold run measured `skip_ratio` (2) times dearer is not tried.
   - A second run of the card or the cpu happens only within `retry_ratio` (1.10). This covers both an ended trial (its `end_ratio`, kept in the
     table) and a lost whole run.
   - The default's second run happens within `skip_ratio` (rule 2).
4. **Steady judging.** Busy time leaves out the card's first push of each allocation. When the steady part is under `load_share` (10%) of the whole
   run in every priced run, the program is judged by that steady part: the ratio, and the trial bound against a load-bound reference's busy time.
   Every other program is judged by its whole run (main's limit: rule 4 only where the steady part is under 10%).

Found while measuring (section 4):
- **The cpu prediction is taken from the whole cold run.** An exploring cold run is not a whole default run. route2 kept only the first checkpoints'
  prediction (1.5 s against 17 s), so cpu was tried at Qwen4's run 4.
- **A default trial that ended early no longer overwrites the prediction.**
- **Each policy keeps its own count of library calls sent around the starting driver** (`Price::start_calls`, `start_calls_for`).
  - route2 records one count, the cold (default) run's. On granite3.1-moe:1b that count is 0, so the choice card's first request waited ~0.25 s for
    the driver in every run (+4-6% against the card setting).
  - Under route3, a policy's first run times its own start, and later runs of that policy reuse the count. So every run of one policy still sends
    the same calls the same way.
- **Tried and dropped: `LibFix::no_wait`.** This let every call go around a starting driver. It made granite's card trial end at unit 1024 every
  time (0.23-0.26 s behind at that checkpoint, while 0.75x the default's busy time over the run), so route3 chose the default (+31.6%, second A/B).
  The code is kept but nothing calls it.
- **A card trial that is ahead from the start is not ended for a dear middle** (`Meter::behind`, route3 only). The checkpoint gap counts from each
  run's first checkpoint. Granite's default pays its start before that checkpoint, and the card pays its prefills after it. In r3w the card trial
  ended at unit 1024 every time, at 0.76x the default's busy time from the start, although the card is 20% faster over the run.
  - The trial now ends at a checkpoint only while its busy time from the start is above the reference's at the same unit (`pace_vs_ref() > 1`).
  - Unit test `a_card_trial_ahead_from_the_start_is_not_ended_for_a_dear_middle` fails without the guard (checked on the rig).

## 2. Decides measurement: where the slow kept run comes from (main's question, part F's input)

Base ac5e121e under 0067's router, with the oll28 32-token recipe. Whole run s for runs 1-4 (`router3-r29-data/decides/oll.jsonl`):

| model | run 1 | run 2 | run 3 | run 4 |
|---|---:|---:|---:|---:|
| qwen3.5:4b | 11.9 | 4.4 | **225.6** | 4.4 |
| granite3.1-moe:1b | 15.2 | 2.0 | 2.0 | 2.0 |
| smollm2:135m | 3.9 | 1.3 | 1.3 | 1.3 |

0067's learned gate schedule is: run 1 default, run 2 card gate, run 3 cpu gate.
- Each gate is unbounded (2000 units + 2 s).
- qwen3.5's run 3 is the cpu gate: gate_s was default 0.0036, card 0.0006, cpu 0.0156. The cpu runs the whole program in the interpreter.
- The "slow kept run 0" in part F's A/B is this run 3. Rounds start after two warm-up runs, so round 0 is run 3, and the same is true under
  DEFAULTS=0, because 0067 is on there too.
- In this round's A/B the same run is `dflt`'s slowest kept run: granite 647 s, smollm2 301 s, qwen3.5 36 s (section 4).

So 0067's own trial should be bounded. `VGPU_HOST_GPU_ROUTE_GATEBOUND=1` (row `r3g`) ends the cpu gate, and also a learned card gate (mini-B's run 2,
57-69 s on the card against 6.6 s runs).
- With it, `dflt`'s worst kept run drops to 4.59 / 3.13 / 9.61 s.
- The kept medians are within 0.5% of `dflt`.

route3 has no such run: its trials are bounded by the meter from the first unit, and a cpu trial is not started when the cold run predicts it at
`trial_ratio` (3) times the run.

**Part C's record `1dcc3dc09b4c2f47 18 -1 -1 0 ...`** (copied read-only from C's rig `~/r29/data/route-hang/`):
- This is **not** the cpu gate. The fields are runs 18, gate -1, and no gate measured (`n` 0 for every gate).
- The 18 runs never reached a gate. They are most likely Ollama's short device-discovery processes, each counted as a run of the same signature
  (inferred from the count, not traced).
- The hang comes from the other records, whose cpu gate has n=1 at 47x / 14x the card's gate. Two runners per `ollama serve` each advance the
  schedule, so a later serve lands on the cpu gate.
- GATEBOUND covers this case: a learned cpu gate ends at 1.5x the cheapest other gate, past 0.25 s.
- route3 covers it too: its cpu trial is bounded by the meter from the first unit, and it is not started when the cold run predicts the cpu at
  `trial_ratio` times the run. This was not replayed on C's records.

## 3. Qwen4 and Ergo (done criteria 1 and 2)

**Qwen4** (qwen4-35b-a3b-fp8, 89-token prompt, 8 new tokens, `big.sh`) needs part AC's switches on top of 0090 for the card to win:
`VGPU_HOST_GPU_BIGCARD=1 VGPU_HOST_GPU_MEMTRACK=1 VGPU_HOST_GPU_MEMTRACK_USER=1`.
- Without them, the card refuses gatherTopK / DeviceScan (ENDCOLLECTIVE) and tma_scatter_add (SYNCS) and thrashes: 183 side changes, 5.2 TB moved,
  more than 2400 s.
- ac5e121e also lacks part N's stmatrix admission. The Qwen4 builds (r3s..r3w) had d731eeff's 0070, its jit header and its unit test laid over this
  branch (part B's heads-up). This is not committed here.

| row (whole run s) | run 1 | run 2 | run 3 | run 4 | run 5 | ids |
|---|---:|---:|---:|---:|---:|---|
| fixed card | 114.4 | | | | | 098d3dad |
| fixed card + ERGOCARD | 113.5 | | | | | 098d3dad |
| old (DEFAULTS=0) | 883.4 | | | | | 098d3dad |
| route2 (r28-fold, cold run, no stmatrix) | 972 | | | | | card ruled out by the refusal |
| route3 r3u | cold 596.7 | trial card 115.7 | trial default, ended at unit 362: 123.3 | **choice card** 116.4 | choice card 111.9 | |
| route3 r3w | cold 649.2 | trial card 154.1 | trial default, ended at unit 512: 128.9 | **choice card** 118.1 | choice card 116.0 | all 098d3dad |

The card is chosen at run 4 in both series (criterion: run 3 or 4; route2 chose it at run 7).
- Run 3 is the default's trial. It ended at unit 362 (r3u) or 512 (r3w), so it cost 123-129 s instead of ~880 s.
- r3w's cold run (649 s) overlapped the r3x build on the rig.
- r3x differs from r3w only by the guard in `Meter::behind`. Qwen4 was not rerun on r3x: its default trial is 7x behind, so the guard does not
  apply.

**Ergo** (scripts/r16/ergo_real on real layers 4-12, 81.4 GiB; whole run s, s/group at context 512 / 32768):

| row | whole run s | s/group 512 | s/group 32768 |
|---|---:|---:|---:|
| native | 366 | 0.0090 | 0.0102 |
| fixed default | 288 | 0.106 | 0.125 |
| fixed card + ERGOCARD | 426-432 | 0.0255 | 0.0271 |
| fixed card, no ERGOCARD | timeout 2400 | - | - (no layer finished) |
| old (DEFAULTS=0) | 422 | 0.0956 | 0.1231 |

| route3 run (r3u) | plan | whole run s |
|---|---|---:|
| 1 | cold (default) | 414 (net busy 12.3) |
| 2 | trial card (ERGOCARD implied, engaged by the router) | 373 (steady 2.96 s) |
| 3 | trial cpu, ended at unit 512 | 411 |
| 4 | **choice card + ERGOCARD** | 369 |
| 5 | choice card + ERGOCARD | 379 |

| route3 run (r3w) | plan | whole run s | s/group 512 / 32768 |
|---|---|---:|---|
| 1 | cold (default) | 434.8 | 0.1008 / 0.1213 |
| 2 | trial card | 395.0 | 0.0257 / 0.0271 |
| 3 | trial cpu, ended at unit 721 | 420.0 | 0.1035 / 0.9768 |
| 4 | **choice card** | 411.5 | 0.0259 / 0.0271 |
| 5 | choice card | 446.9 | 0.0263 / 0.0272 |

In both series the card is chosen at run 4, with ERGOCARD implied. Run 3's cpu trial is the one wasted run: its whole run is load, and the cpu's
cold-run prediction was not past `trial_ratio`.

Ergo's whole run is its weight load (~370 s), and the load's noise (~30 s) is larger than the card's saving. Rule 4 judges it by the steady part:
card 2.96 s against default 12.3 s.

**Can ERGOCARD be implied by the card policy? Yes.**
- route3 sets it whenever the router's policy is the card (`host_gpu_route3: ergocard=1`).
- On Qwen4, card and card + ERGOCARD give the same ids (098d3dad) and the same time within noise (114.4 / 113.5 s).
- On Ergo the card is useless without it (timeout).

## 4. Done criterion 3: Ollama models and mini-B

`ab3.sh`: every variant runs 7 times on its own route directory. Rounds 0-4 are runs 3-7 ("kept"), and runs 1 and 2 are shown separately.
- Ollama rows: fold_oll.py's recipe (20 prefills + 256-token decode), whole run s.
- mini-B: mini-Ergo in torch, whole run s.
- Variants:
  - `card` / `default`: fixed settings under the 0090 defaults.
  - `dflt`: the 0090 defaults with 0067's router.
  - `r3`: route3. `r3b`: a second route3 row, the A/A control.
  - `r3g`: `dflt` + GATEBOUND.
- Cells are median (min-max), mean, n.

**r3x** (the branch head's code; `router3-r29-data/ab3-r3x`; this A/B ran card, r3 and r3b only):

| row | best fixed | r3 kept | r3b kept (A/A) | r3 against best | r3b against best |
|---|---|---|---|---:|---:|
| granite | card 3.86 (3.86-4.11) mean 3.92 n=5 | 4.37 (4.10-4.81) mean 4.36 n=5 | 4.13 (4.11-4.83) mean 4.32 n=5 | +13.1% | +6.9% |
| smollm2:135m | card 2.73 (2.72-2.77) mean 2.74 n=5 | 2.84 (2.83-3.21) mean 2.92 n=5 | 2.86 (2.83-3.19) mean 2.92 n=5 | +3.9% | +4.7% |
| qwen3.5:4b | card 9.12 (9.08-9.16) mean 9.12 n=5 | 9.13 (9.11-10.16) mean 9.33 n=5 | 9.11 (9.07-10.10) mean 9.31 n=5 | +0.1% | -0.1% |
| mini-B | default 6.60 (6.52-6.66) mean 6.60 n=5 | 6.87 (6.71-8.77) mean 7.31 n=5 | 6.97 (6.73-9.30) mean 7.45 n=5 | +4.1% | +5.7% |

- The plans are now right on every row:
  - granite and smollm2 choose the card (the card has 4-5 priced runs in the table);
  - qwen3.5 chooses the card;
  - mini-B runs cold, steady default, trial card (ended), trial cpu, then the default, with no second card or cpu run.
- **Criterion 3 is still not met on granite, smollm2 or mini-B.**
  - What remains is a per-run cost of a route3 run against the fixed setting on the same policy.
  - On granite, every r3 choice-card run has ttft 1.48-1.73 s against 1.20-1.21 s for the fixed card, and the decode rate is the same (513 against
    518 tok/s).
  - On mini-B, route3's steady/choice default runs take 6.7-7.0 s against 6.5-6.6 s for the fixed default.
  - It is not the start count: the card's own count is 0, the same as timing it. It is not the history either: both rows print
    `host_gpu_history: record=none`.
  - Not found this round. The likely candidate (not verified) is the units before the program's route key is known (`late_key=1` on Qwen4): they
    run under the default before the record's plan applies. Ollama's runner is killed, so it never prints the summary that would show them.
- Main's added rule: in r3x, on granite, smollm2 and qwen3.5 (r3 and r3b), the default's 2 priced runs are runs 1-2, and runs 3-7 are all the card.
  - Run 3 is the card's trial. It runs whole because it wins, so it is the chosen policy's run and not a losing whole-run trial.
  - No run after the first two was a whole-run trial of a losing policy.
  - The kept maxima are 4.81 / 3.21 / 10.16 s (granite run 4, smollm2 run 3, qwen3.5 run 4).
- Run 1: in r3x and r3w, r3 ran first in round -2 on a cold page cache (granite 14.97, qwen3.5 28.26). r3b's run 1 (6.30 / 4.04 / 12.76 / 7.10) is
  within the 0090 defaults' run 1 of the r3v A/B (6.21 / 4.02 / 13.01 / 6.65) except on mini-B (+7%, the cold run's exploring windows).

**r3w** (per-policy start count and retry_ratio, without the guard; `ab3-r3w`):
- granite r3 5.03 against card 4.09 (+23.1%; A/A +18.0%). The card trial ended (end_ratio 0.76), which led to the guard.
- smollm2 +4.7%;
- qwen3.5 +0.1%;
- mini-B 7.00 against 6.54 (+7.0%; no second card or cpu run any more).

**r3v, all rows** (`ab3-r3v`; includes `dflt` and `r3g`):

| row | dflt kept | r3g kept (dflt + GATEBOUND) | dflt slowest kept | r3g slowest kept |
|---|---|---|---:|---:|
| granite | 3.88 (3.81-647.07) mean 132.54 n=5 | 3.87 (3.85-4.59) mean 4.06 n=5 | 647.07 | 4.59 |
| smollm2:135m | 2.71 (2.69-301.29) mean 62.42 n=5 | 2.71 (2.70-3.13) mean 2.79 n=5 | 301.29 | 3.13 |
| qwen3.5:4b | 9.35 (9.24-36.05) mean 14.67 n=5 | 9.32 (9.29-9.61) mean 9.38 n=5 | 36.05 | 9.61 |
| mini-B | 6.50 (6.48-7.46) mean 6.69 n=5; run 2 55.79 | 6.52 (6.44-6.57) mean 6.51 n=5; run 2 9.22 | 7.46 | 6.57 |

Earlier builds (same table layout, `router3-r29-data/ab3-r3u`, `ab3-r3v`):
- **r3u** had a single route2 start count. granite r3 was 3.92 against card 3.69 (+6.1%), smollm2 +4.0%, qwen3.5 +0.4%.
  - On mini-B, r3 was 8.85 against default 6.59 (+34%): the card was tried again after an ended trial (150x).
  - That led to end_ratio and to the start-count investigation.
- **r3v** added no_wait and skip_ratio for an ended card trial:
  - granite r3 5.07 against card 3.85 (+31.6%; A/A r3b +31.2%), because no_wait ends the card trial;
  - smollm2 +4.0%;
  - qwen3.5 -0.1%;
  - mini-B 7.33 against 6.51 (+12.6%: card tried twice, cpu tried twice).
  - Run 1, r3 against dflt: 6.34/6.21, 4.09/4.02, 12.71/13.01, 7.02/6.65.

## 5. Verify error

- Ergo: every row printed `CHECK ... stages_worst_err_over_bound=0.5 ... ok` at both contexts (the bound is the check's own; 0.5 is its worst stage,
  relu2/combine, the same in every row including fixed default).
- Qwen4: ids_sha compared with fixed card (098d3dad). Every row of the series is listed with its ids in `router3-r29-data/big*/qwen4.jsonl`. A
  route3 run whose kernels went to another side has other ids where the cold run explored: 6e34cda0 in run 1.
- Ollama: the `texts` column counts distinct first texts per variant. 1 means every run produced the same text; `dflt` granite had 2 (one run's
  text differed: the cpu gate's interpreter arithmetic).
- mini-B: logits sha per run. It differs run to run in every variant, including fixed default, because the torch program is not bit-stable.

## 5b. Proofs

- **Branch tree** (r3c, 3654376e, built on the rig): `checks.sh` passes.
  - Turbo unit list: 103/103, including `test_turbo_router3_r29`, 18 tests.
  - host_gpu unit list: 11/11.
  - All 10 stand-in suites pass, including step 91 in `run_host_gpu_stub.sh`.
- **The measured tree** (r3x = the branch + d731eeff's 0070 laid over it) fails 2 cases of `test_host_gpu_logic`: `ptx_classes_follow_the_switches`
  and `stmatrix_reaches_a_card_that_has_it_and_not_an_older_one`. Those cases expect the stmatrix refusal that the laid-over 0070 removes. They are
  not on the branch and come from the hand overlay.
- **140-file proof** (`prove.sh`, no card, simple and turbo): `RESULT base against r3x: files=140 different=0 empty_hash_files=0 rc_nonzero=0/0`.
- **`turbo/tools/check.sh`**: `turbo layer reproduces public resolved (615 files checked)`.

## 6. Recommendation

- `VGPU_HOST_GPU_ROUTE3`: **keep off.**
  - It meets criteria 1 and 2: Qwen4 and Ergo choose the card at run 4, and ERGOCARD is implied.
  - It does not meet criterion 3: granite +7-13%, smollm2 +4-5% and mini-B +4-6% against the best fixed setting. Only qwen3.5 meets it.
  - The plans are right on every row. The remaining loss is a per-run cost of a route3 run against the fixed setting on the same policy (section 4),
    and it is next round's to find.
- `VGPU_HOST_GPU_ROUTE_GATEBOUND`: **recommend on** with the 0090 defaults.
  - It removes 0067's whole-run gate (the slow kept run: 647 / 301 / 36 s) and mini-B's 56 s card gate.
  - Kept medians stay within 0.5% of `dflt`, with no new slow run in 35 runs.
  - It is independent of route3.

## 7. Not tested

- Rebasing onto part B's `r29-stmatrix`. The Qwen4 builds laid d731eeff's 0070 over the branch by hand.
- Ollama per-run plans: a runner is killed by SIGTERM and never prints the summary line, so the "plans" column is empty for Ollama. The route3 tables
  in `router3-r29-data/*/route/` show the end state.
- Other cards (L4, A10G), and Ollama 0.40 models.
- `VGPU_HOST_GPU_ROUTE3` together with `VGPU_HOST_GPU_ROUTE2_RETRY` or a user policy.
