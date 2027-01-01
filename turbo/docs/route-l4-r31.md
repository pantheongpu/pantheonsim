# Route3 router check on the L4 (round 31 part E)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Build r31e = main 3b4cfaed (includes 5350d2f2, the 500-unit cold-score rule). Rig: AWS g6.2xlarge (L4), us-west-2. Scripts:
`scripts/r31-route-l4/rt.sh` and `rtcheck2.py`. Reduced scope at wrap-up: 3 mini-B series, 2 each of granite and mini-h2048, each from an
empty route directory, 10 runs; fixed `fcard` (ROUTE=card) and `fdef` (ROUTE=default) as the best-policy reference, `old` = DEFAULTS=0.
"Late" = median of runs 4-9. LOCKED = late median more than 5% over the best fixed policy or series.

| row | best fixed (late s) | router series (late s, vs best) | DEFAULTS=0 | locked |
|---|---|---|---|---|
| granite | card 5.17 (default 6.12) | 5.15 / 5.15 (+0.0%) | 7.46 | none |
| mini-B | card 5.74 (default 8.09) | 5.77 / 5.76 / 5.74 (+0.1 to +0.5%) | 7.61 | none |
| mini-h2048 | card 4.52 (default 4.82) | 4.52 / 4.54 (+0.0 / +0.6%) | 4.96 | none |

Every series reached the card policy by run 3 to 4, including mini-B rt3 whose cold run started on cpu. No BORDER case, so the
COLD_MIN_UNITS 250/1000 sweep, qwen3.5:4b and ResNet-50 rows were skipped. No code change (no patch 0116).

Proofs on the L4, r31e against r30g (1b0a0ecf): check.sh 615 files; stand-in suites 16 ok, 0 failed; 140-file proof different=0 with
nothing set and with DEFAULTS=0 (`docs/route-l4-r31-data/proofs.out`). Full table: `docs/route-l4-r31-data/rtcheck.txt`.
