# Round 30 part G: route3 without the per-run cost (patch 0106)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Round 29 (`turbo/docs/router3-r29.md`, patch 0091) showed that route3 (`VGPU_HOST_GPU_ROUTE3=1`) picks the right
policy, but each kept run cost +4% to +13% against the best fixed setting. This part finds that cost, removes
it behind one switch, `VGPU_HOST_GPU_ROUTE3_ASFIXED` (default off, read through `r28_env`, acts only with
route3), and measures it on an A10G (g5.2xlarge, us-east-1, CPUs 0-7, profile `nvidia/a10g`).

Every number below is measured on that rig; nothing is estimated. Data: `docs/router-r30-data/`
(`decides/`, `ab1/`, `ab2/`, `ab3/`, `coldrep/`, `proofs/`; `runs.txt` in each A/B folder lists every run with
its plan and the `host_gpu_route2_live` line).

## Where the cost was

The suspect in round 29 was "units run on the default before the late route key is known". It is part of it,
but not the main part. A `VGPU_HOST_GPU_ROUTE_LOG` line (`host_gpu_route2_live`, printed at each route2 save
and at a late key) splits a run's time; the decides run (`decides/`) showed three costs:

1. **route2's library fix (`LibFix`) applies the record even when the chosen policy is fixed.** A route3
   "choice" run replays the record's start-call count, new-shape counts and fixed cells. On the A10G that is
   `lib_direct` 70-83 synchronous library loads per mini-B run and 12 on smollm2 (ttft 1.52 s against
   1.23 s under the fixed card). Round 29's RTX PRO mini-B choice-default runs had `lib_direct=3` (lib time
   0.40 against 0.22 s) or a 0.18 s start wait. A fixed setting does none of this.
2. **The late key.** Ollama 0.40 (qwen3.5:4b) opens its model file after the runtime started, so route3's
   key is only found at the signature (unit 63 on the A10G); the units before run on the default. Granite and
   smollm2 under Ollama 0.21 are keyed at the start and were not affected.
3. **The plan sequence, the largest on the A10G.** After the cold run, route3 gives the default a second
   whole run whenever its first was within `skip_ratio` (2.0) of the best priced policy. On the A10G the
   default is +29% on mini-B and +12% on granite, so those programs paid a second default run before the
   choice; with a record in 2 of the 3 policies priced, the first choice also kept a 3% margin in favour of
   the default (mini-h2048: default 5.75 s, card 5.66 s, 1.5% < margin, so it stayed on the default).

## The change (`VGPU_HOST_GPU_ROUTE3_ASFIXED=1`)

Four parts; each can be turned off on its own with `<switch>_<PART>=0`:

| part | what it does |
|---|---|
| `_LIB` | `LibFix::set_free`: a route3 run's library calls go as under a fixed setting. The record's counts and cells are still kept and stored, only not applied (no recorded divert, no new-shape old way, no fixed cells). |
| `_PROBE` | the late key is looked for before units 1, 2, 4, ..., 32 as well as at the signature (`r28route2_late`). |
| `AGAIN_RATIO` | the default's second run comes only when its first was within `retry_ratio` (1.10) of the best priced policy; `VGPU_HOST_GPU_ROUTE3_AGAIN_RATIO` overrides it. |
| `_FIRST` | the first choice is the cheapest priced policy, no margin kept for the default; later choices keep the 3% margin as before. |

Files: `turbo/files/include/vgpu/host_gpu_r30_router.hpp`, `turbo/files/src/runtime/host_gpu_r30_router_members.inc`,
`turbo/files/include/vgpu/host_gpu_r28_route2.hpp` (`Config2` fields, `LibFix` free mode, first choice),
`turbo/files/include/vgpu/host_gpu_r29_router3.hpp` (again ratio, first steady choice),
`turbo/files/src/runtime/host_gpu_r28_route2_members.inc` (late-key member, live line, summary),
`turbo/files/tests/unit/test_turbo_router_r30.cpp`, `turbo/patches/0106-router.patch` (stand-in step 106 in
`run_host_gpu_stub.sh`), `.github/workflows/turbo.yml`, `turbo/README.md`.

## A/B (A10G, 10 runs per series, fresh route dir per series)

Variants (all `VGPU_HOST_GPU_ROUTE_LOG=1`, all under the 0090 defaults except `old`):
`card` = `VGPU_HOST_GPU_ROUTE=card` (fixed), `default` = `VGPU_HOST_GPU_ROUTE=default` (fixed),
`dflt` = nothing set (the shipped router, route2/0067), `old` = `VGPU_HOST_GPU_DEFAULTS=0` (control),
`r3` = route3 as in round 29, `r3f` = route3 + ASFIXED, `r3fb` = the same as `r3f` again (A/A).
Runs 1-2 are the warm-up (run 1 cold route dir); "kept" = runs 3-10, median (min-max).
Rows: granite3.1-moe:1b and smollm2:135m (Ollama 0.21), qwen3.5:4b (Ollama 0.40, `OLLAMA_VULKAN=0
GGML_VK_VISIBLE_DEVICES=-1`), mini-Ergo B, mini-h2048, mini-h1024d (h1024, prompt 16, 64 new tokens: a row
where the card is not the best).

### Kept runs, wall seconds (ab2; smollm2 also ab3)

| row | best fixed | r3f | r3fb (A/A) | r3 (r29) | dflt | old (DEFAULTS=0) |
|---|---|---|---|---|---|---|
| granite | card 6.166 (6.151-6.214) | 6.198 (6.187-6.238) **+0.5%** | 6.197 +0.5% | 6.224 +0.9% | 6.264 +1.6% | 14.701 +138% |
| smollm2:135m ab2 | card 4.377 | 4.530 (4.378-4.653) **+3.5%** | 4.404 +0.6% | +1.4% | +0.3% | +68.5% |
| smollm2:135m ab3 | card 4.388 (4.358-4.639) | 4.524 (4.392-4.650) **+3.1%** | 4.396 +0.2% | +0.8% | +5.5% | +68.0% |
| qwen3.5:4b | card 13.619 (13.539-13.860) | 13.608 (13.589-13.860) **-0.1%** | 13.641 +0.2% | 14.124 +3.7% | 14.623 +7.4% | 23.928 +75.7% |
| mini-B | card 7.335 (6.983-7.475) | 7.400 (7.352-8.023) **+0.9%** | 7.393 +0.8% | 7.434 +1.4% | 7.944 +8.3% | 9.646 +31.5% |
| mini-h2048 | card 6.072 (5.679-6.141) | 6.098 (6.033-6.223) **+0.4%** | 6.093 +0.4% | 6.242 +2.8% | 6.045 -0.4% | 6.723 +10.7% |
| mini-h1024d | default 5.520 (5.436-5.568) | 5.264 (5.068-5.625) **-4.6%** | 5.258 -4.8% | 5.268 -4.6% | 5.316 -3.7% | 6.022 +9.1% |

First series (ab1, before `_FIRST`): r3f +0.6 / +0.4 / -0.0 / +1.1 / +3.4% (granite, smollm2, qwen, mini-B,
mini-h2048); mini-h2048 missed because of the default margin, which `_FIRST` fixed (+0.4% in ab2).

Time to first token / prefill (kept medians against the best fixed): granite ttft r3f +0.0%, r3fb +0.0%
(r3 +1.0%, dflt +0.1%); smollm2 ttft r3f +10.2% / +9.5% (ab2/ab3), r3fb +0.5% / -0.1%; mini-B prefill r3f
+1.4%, r3fb +1.5%; mini-h2048 prefill r3f +0.8%. Decode (tok/s, kept median): qwen3.5 r3f 87.09, card 87.1,
dflt 84.1; granite r3f 349.9, card 350.7, dflt 343.7; mini-B r3f 14.39, card 14.57, dflt 12.31.

**smollm2 is the one row where r3f's median is over 3%,** in two of three series (ab1 +0.4%, ab2 +3.5%, ab3
+3.1%), while its A/A twin r3fb is within 1.0% in all three. The row is bimodal: ttft is either ~1.23 or
~1.48 s (+0.25 s on a 4.4 s run), and the fixed card hits the slow mode too. Kept runs in the slow mode
(ttft > 1.4 s): card 3/8, 1/8, 3/8; r3f 3/8, 4/8, 4/8; r3fb 3/8, 3/8, 2/8 (ab1, ab2, ab3). With 8 runs split
near half and half the median lands on either mode. Means against the card's mean: r3f +0.6%, +2.3%, +1.2%;
r3fb +0.5%, +1.4%, -0.3%. Every r3f choice run has the card's library profile (warm 237-238, direct 0, same
plan as r3fb). I found no route cost in these runs, but I cannot exclude a small one below this noise.

### mini-h1024d: route3 does not lock onto a worse policy

The row was chosen as one where the default beats the card (5.52 against 5.92 s). route3 + ASFIXED priced all
three (cold cpu-gated run, steady cpu, trial default twice) and chose **cpu**, 5.26 s, which is better than both
fixed settings measured; the shipped router (`dflt`) also ends there (5.32 s). It did not stay on the card
or on a worse default. AGAIN_RATIO gave the default its second trial here because its first was within 10%.
In the mini-B row (default +33%) the default got no second run.

### What a user pays: total wall over runs 1-10

| row | best fixed x10 | r3f | r3fb | r3 | dflt (shipped) | r3f vs dflt |
|---|---|---|---|---|---|---|
| granite | card 61.66 | 66.18 (+7.3%) | 66.40 (+7.7%) | 67.23 (+9.0%) | 67.05 (+8.7%) | -1.3% |
| smollm2 ab2 | card 43.77 | 47.60 (+8.8%) | 47.28 (+8.0%) | 47.78 (+9.2%) | 46.58 (+6.4%) | +2.2% |
| smollm2 ab3 | card 43.88 | 47.50 (+8.2%) | 47.03 (+7.2%) | 47.76 (+8.8%) | 47.47 (+8.2%) | +0.1% |
| qwen3.5:4b | card 136.19 | 143.78 (+5.6%) | 143.97 (+5.7%) | 148.60 (+9.1%) | 152.18 (+11.7%) | -5.5% |
| mini-B | card 73.35 | 77.50 (+5.7%) | 77.47 (+5.6%) | 81.95 (+11.7%) | 80.84 (+10.2%) | -4.1% |
| mini-h2048 | card 60.72 | 61.21 (+0.8%) | 61.29 (+1.0%) | 62.02 (+2.2%) | 60.42 (-0.5%) | +1.3% |
| mini-h1024d | default 55.20 | 53.62 (-2.9%) | 54.06 (-2.1%) | 54.58 (-1.1%) | 54.38 (-1.5%) | -1.4% |

The fixed card's own 10-run total is -0.7% to +5.3% over its kept median x10 (its first run is cold too), so
part of every column is the cold first run, not the router. The trials (runs 1-2 at the cold and steady
policy, one or two trials) are what route3 pays over the fixed card; they are 2-4 runs out of 10, so over
10 runs r3f sits between the best fixed and the shipped router on the Ollama rows and below the shipped
router on the rows where the card wins by a lot.

### The CPU trial in decode (part B finding)

route3 prices cpu with one whole-run trial only when the cold run marked cpu eligible; on the decode rows it
was not eligible: granite, smollm2 and qwen3.5 r3f runs are cold default, steady default, trial card, then
card (`runs.txt`), so the qwen3.5 CPU trial in decode (part B: cpu_units 204, 1.28 s) does not happen under
route3; the kept r3f decode rate equals the card's (87.09 against 87.1 tok/s). The shipped router `dflt`
keeps a cpu gate in its learned schedule (decode 84.1 tok/s on qwen3.5, 343.7 on granite).

### Granite: the slow run and the second text (A10G, request (d))

In ab1 and ab2 granite gave one text in all 60 runs of the six DEFAULTS=1 variants (card, default, dflt, r3,
r3f, r3fb) and one other text in all 10 `old` runs (DEFAULTS=0, fusion off); smollm2 and qwen3.5 gave one
text across all seven variants. So the "second text one round in five" did not occur in these series. The
mini rows' sha covers the logits as floats and differs run to run in every variant, the fixed card and
DEFAULTS=0 included, as in round 29 (the torch program is not bit-stable); token ids are not recorded apart. The one slow `dflt` run is run 3 (ab2: 7.37 s, ttft 3.15 s;
ab1: 7.42 s), which is the shipped router's learned schedule run 3, the cpu gate (whole-run CPU trial,
GATEBOUND-bounded); it gave the same text as every other run. r3f's slow runs are run 1 (cold, 9.25 s) and
run 2 (steady default, 7.29 s, the default's speed), also the same text.

### The cold run never pricing the card (part D finding)

Reproduced with 8 fresh route dirs on mini-B (`coldrep/`): the shipped router's cold run never priced the
card in 8 of 8 (score_card 0, card_units 0-36 within 8-12 exploration windows, the 3% budget, 0-1 aborts);
run 2 then learned the card gate (card_units ~56k, 7.9 s against 7.33 fixed). What decides it is the
exploration budget: 3% of the run's time is too little for a card window to reach a priced score before
the gate. route2/route3 do not depend on it: their plan gives every unpriced eligible policy a whole-run
trial (mini-B r3f: cold default, then card trial, then choice card). I did not change route2's cold run.

### Part F (gate falls to the record's steady default)

With a route3 record the router is fixed from the first unit (`take` fixes it), so there is no gate switch
in route3's planned runs; route3's only run on an unpriced default is the steady run 2 (the cold run's
incumbent), which ASFIXED does not change. LIBQ is part F's switch and is not in this tree, so the mini-B
LIBQ=1 row was not run.

## Proofs (rig, fix tree 62f222fc)

- 140 files, base (r29-fold 0be1d805) against fix with every new switch off: `files=140 different=0
  empty_hash_files=0 rc_nonzero_base=0 rc_nonzero_fix=0 only_in_fix=0` (`proofs/prove.out`).
- Unit tests: turbo list 110/110 (incl. `test_turbo_router_r30`), host_gpu list 11/11.
- Stand-in suites: all 10 pass on the fix tree, incl. step 106 in `run_host_gpu_stub.sh` (`proofs/checks-fix.out`).
  The base tree's `run_host_gpu_stub.sh` failed 3 driver-start timing cases once while a build ran on the same
  CPUs and passed on its rerun alone (`proofs/checks-base-stub.out`).
- `turbo/tools/check.sh`: "turbo layer reproduces public resolved (615 files checked)"; `apply.sh` builds the
  resolved tree with 0106 (rc 0).

## Recommendation

Turn `VGPU_HOST_GPU_ROUTE3_ASFIXED` on whenever route3 is on (all four parts). With it route3 is within 3% of
the best fixed setting on every row measured on the A10G but smollm2, where its median is over by 3.1-3.5%
in two of three series against a bimodal row its A/A twin meets every time (means +0.6 to +2.3%). Whether
route3 + ASFIXED becomes the default router is for the fold: on the A10G it beats the shipped router's
10-run total on granite, qwen3.5, mini-B and mini-h1024d, and loses by 0.1-2.2% on smollm2 and 1.3% on
mini-h2048.

## Not tested

RTX PRO 6000 and L4 (round 29's rows), Qwen4 / Ergo, gpt-oss, part F's LIBQ, more than 10 runs per series,
route dirs carried across model updates, several programs sharing one route dir at once.
