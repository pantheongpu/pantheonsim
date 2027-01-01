# Card rows, round 25 (patch 0058)

Turbo mode with a host GPU, RTX PRO 6000 (sm_120, g7e.4xlarge, eu-central-1), on the round 23 rows of `turbo/docs/card-rows.md`. Patch 0058 is a turbo-overlay
patch on 0050 and 0053; `engine/` is untouched.

## Summary

- **(a) Cause of PushRent's loss on smollm2's warm prefill, found; the cost behind it fixed.** It was the write watch, not the card or the policy.
  Each of the warm request's 207 hand-overs between the card and the simulator marked every kept chunk again (294 MiB), one write-protect call per
  run of contiguous host memory, and the next card launch scanned them all again: 67,896 `UFFDIO_WRITEPROTECT` and 68,431 `PAGEMAP_SCAN` calls in one
  warm request without PushRent, 78,247 and 78,607 with it (`strace` of the runner, `base`). With PushRent's hold the simulator's heap chunks of
  different allocations are more interleaved and the runs are shorter (64 KiB single-chunk ranges: 59.6k against 50.1k), hence 10,000 more calls.
  Why the order differs after the hold was not traced. On top, each chunk the card wrote came back into pages that were still marked: about 111,000
  write faults per warm request (`perf stat`), with or without PushRent.
- **Patch 0058**, two pieces, each kept because it measured a gain:
  1. A kept chunk found unwritten when a card launch shares it stays `Keep::kShared`. At the simulator's next launch it comes back as kept with no
     new write-protect call. Its marks are still there unless something wrote a page, and the next scan reports any such write
     (`keep_mark(..., trust_shared)`, `keep_unshare`; `VGPU_HOST_GPU_SHARE_KEEP=0` turns it off). Write-protect calls per warm request: 78,247 down to 2,759
     (1,372 without PushRent).
  2. The marks of chunks that a pull, or a card product's result, is about to overwrite are taken off first, one call per run (`WriteWatch::release`;
     `VGPU_HOST_GPU_PULL_RELEASE=0` turns it off). The copy then takes no fault per page.
- **Result** (5 alternating rounds, A/A control 1.00x): smollm2 warm prefill **673 tok/s against 470** (1.43x over `card_before`, 3.82x over the
  host alone). Fresh prefill 176 against 159 (1.10x). moe grouped stays at 0.99x of the host. No row in the re-run table is slower than `card_before`
  by more than the noise (0.99x to 1.01x).
- **PushRent still costs the warm prefill about 5 %** (dev runs: about 700 against 730 to 780 tok/s without it). The scans are unchanged (77,000
  against 68,000), and 2,759 write-protect calls remain against 1,372. Batching the scans and marks across ranges took them to 1,775 scans but
  measured no gain, and it cost the warm decode 3 %, so it was taken out (section 3).
- **(b) The small-model decode rows were not lifted**: mini-A 0.95x, mini-B 0.94x, h1024 0.97x, h1024-p256 0.97x, all the same as `card_before`.
  What makes up the gap was measured (section 4); nothing tried closed it.
- **(c)**, the 14 `e2e_host_gpu` FAIL lines on sm_120, was not worked on.

## 1. Table

Rig: RTX PRO 6000 (sm_120), g7e.4xlarge, eu-central-1, vCPUs 0-15 pinned. Run with `scripts/r18/table_runs.sh` and
`scripts/r25/vars-r25.sh`: `host` and `host_again` are turbo on the host alone with `fin` (the A/A control), `card_before` is the branch point
`1ce482ed` (`base`) with the card, `card_after` is `fin` (the branch head) with the card, and `simple` is simple mode with `fin`. Each cell is the
median of 5 alternating rounds, with the lowest and highest in brackets. More than 1.00x is faster than the denominator.

The full table was run first with a third piece in 0058: 0053's torch.cat also with a card
(`card-rows-r25-data/table-with-cat/TABLE.md`, every row of `turbo/docs/card-rows.md`). That run showed mini-h8192-p256 decode at 7.79 tok/s against
8.46 (0.92x) and h4096-p256 decode at 0.96x. Switching each piece off in turn (`card-rows-r25-data/dev/p8.jsonl`, 3 rounds) pinned the loss on
torch.cat: 8.46 with `VGPU_HOST_GPU_TURBO_CAT=0`, 7.82 to 7.91 with either of the other two pieces off. torch.cat was dropped. The rows that piece
could touch, and the task's rows, were then run again on the final `fin` (`card-rows-r25-data/table/`):

| workload | metric | card_after | card_before | host | host_again | simple | card_after/host | card_before/host | card_after/card_before | host_again/host |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mini-A | decode_tps | 28.5 (28.23 to 28.91) | 28.72 (28.18 to 28.92) | 29.87 (29.55 to 30.38) | 30.12 (29.67 to 30.42) | 15.67 (15.44 to 15.76) | 0.95x | 0.96x | 0.99x | 1.01x |
| mini-A | prefill_tps | 75.05 (74.73 to 75.11) | 74.97 (74.21 to 75.18) | 70.08 (69.74 to 70.46) | 70.43 (70.29 to 70.56) | 38.41 (38.23 to 38.47) | 1.07x | 1.07x | 1.00x | 1.00x |
| mini-B | decode_tps | 9.936 (9.814 to 10.05) | 9.978 (9.938 to 10.09) | 10.57 (10.47 to 10.62) | 10.55 (10.43 to 10.62) | 4.285 (4.236 to 4.353) | 0.94x | 0.94x | 1.00x | 1.00x |
| mini-B | prefill_tps | 82.75 (82.48 to 82.88) | 82.84 (82.4 to 82.97) | 70.32 (70.19 to 70.77) | 70.4 (70.31 to 70.85) | 28.28 (27.8 to 28.74) | 1.18x | 1.18x | 1.00x | 1.00x |
| mini-h1024-decode | decode_tps | 47.06 (46.74 to 47.5) | 47.03 (46.76 to 47.23) | 48.27 (47.95 to 48.58) | 48.15 (47.83 to 48.52) | 22.02 (22 to 22.26) | 0.97x | 0.97x | 1.00x | 1.00x |
| mini-h1024-decode | prefill_tps | 43.33 (42.83 to 43.4) | 43.18 (43.03 to 43.28) | 43.14 (42.97 to 43.22) | 43.11 (42.87 to 43.24) | 21.61 (21.58 to 21.66) | 1.00x | 1.00x | 1.00x | 1.00x |
| mini-h1024-p256 | decode_tps | 23.07 (22.78 to 23.16) | 22.98 (22.89 to 23.24) | 23.81 (23.69 to 23.84) | 23.88 (23.69 to 24.25) | 14.17 (14.11 to 14.29) | 0.97x | 0.96x | 1.00x | 1.00x |
| mini-h1024-p256 | prefill_tps | 241.8 (241.3 to 243.6) | 242.6 (241.7 to 243) | 227.7 (227.4 to 228) | 228.4 (227.8 to 228.4) | 110.6 (109.8 to 111) | 1.06x | 1.07x | 1.00x | 1.00x |
| mini-h4096-p256 | decode_tps | 12.77 (12.61 to 12.81) | 12.74 (12.57 to 12.78) | 7.745 (7.675 to 7.862) | 7.73 (7.62 to 7.833) | 2.609 (2.578 to 2.653) | 1.65x | 1.64x | 1.00x | 1.00x |
| mini-h4096-p256 | prefill_tps | 112.9 (112.4 to 113.4) | 112.5 (112.5 to 113.1) | 86.56 (85.74 to 87.32) | 86.16 (85.49 to 87.09) | 14.59 (14.48 to 14.93) | 1.30x | 1.30x | 1.00x | 1.00x |
| mini-h8192-p256 | decode_tps | 8.451 (8.393 to 8.464) | 8.52 (8.379 to 8.558) | 3.03 (3.014 to 3.065) | 3.051 (3.027 to 3.078) |  | 2.79x | 2.81x | 0.99x | 1.01x |
| mini-h8192-p256 | prefill_tps | 62.22 (62.14 to 62.53) | 62.14 (62.07 to 62.42) | 40.5 (40.46 to 40.68) | 40.64 (40.47 to 40.71) |  | 1.54x | 1.53x | 1.00x | 1.00x |
| moe-cublas-grouped | kernel_loop_s | 0.0444 (0.044 to 0.0469) | 0.0444 (0.0442 to 0.0464) | 0.0438 (0.0436 to 0.045) | 0.0437 (0.0435 to 0.0447) | 1.625 (1.615 to 1.645) | 0.99x | 0.99x | 1.00x | 1.00x |
| ollama-smollm2 | prefill2_tps | 673.4 (654.3 to 700.5) | 469.9 (454.1 to 475.6) | 176.3 (176.1 to 176.6) | 176.5 (176 to 178.6) | 50.76 (50 to 52.08) | 3.82x | 2.66x | 1.43x | 1.00x |
| ollama-smollm2 | decode2_tps | 44.22 (43.66 to 44.25) | 43.68 (43.29 to 43.81) | 2.39 (2.382 to 2.404) | 2.394 (2.384 to 2.407) | 1.837 (1.828 to 1.846) | 18.50x | 18.28x | 1.01x | 1.00x |
| ollama-smollm2 | prefill_tps | 175.8 (171.1 to 177.4) | 159.3 (156.2 to 165) | 155.9 (154.9 to 157) | 155.9 (155.1 to 157.3) | 41.05 (40.82 to 42.12) | 1.13x | 1.02x | 1.10x | 1.00x |
| ollama-smollm2 | decode_tps | 23.85 (23.56 to 24.05) | 23.75 (23.47 to 23.9) | 2.37 (2.364 to 2.378) | 2.373 (2.336 to 2.378) | 1.814 (1.799 to 1.832) | 10.06x | 10.02x | 1.00x | 1.00x |
| ollama-smollm2 | load_s | 1.86 (1.85 to 1.88) | 1.92 (1.92 to 1.93) | 1.57 (1.56 to 1.57) | 1.57 (1.56 to 1.57) | 2.77 (2.75 to 2.78) | 0.84x | 0.82x | 1.03x | 1.00x |

The other rows of the first run (`table-with-cat/TABLE.md`: bench_fp4, fp4x, moe-cublas, swa, granite, mini-h2048/h4096/h8192 decode,
mini-larger) were not re-run without torch.cat. In that run they were within 0.98x to 1.04x of `card_before`. Neither remaining piece changes
what runs on the card, only the write watch's calls.

## 2. What patch 0058 changes

Files: `include/vgpu/host_gpu_resident.hpp` (`Keep::kShared`, `keep_mark`'s `trust_shared`, `WriteWatch::release`), `src/runtime/host_gpu.cpp`
(two includes, `unshare_keeps` before the pull in `reset_for_simulator`, `kShared` in `settle_keeps_for_launch`, `release_chunks` in `pull_chunks`
and `card_gemm`, two switches, one summary line). New files: `include/vgpu/host_gpu_r25.hpp`, `src/runtime/host_gpu_r25_members.inc`,
`tests/unit/test_turbo_card_rows_r25.cpp`, wired into `turbo.yml`. There is no engine hunk.

Why it is safe:
- A `kShared` chunk is trusted only if its host pointer is the same as when it was marked.
- `unshare_keeps` lapses every `kShared` chunk that is not `Where::Both` at the simulator's launch: the card wrote it (the pull rewrites it), or the
  simulator wrote it through the gate. Those chunks are marked again as before.
- Any other write to a trusted page shows up in the next scan, as for a chunk marked that moment. The cost is a lost keep, never a stale chunk on the
  card (tests `a_shared_chunk_written_since_still_lapses`, `without_the_trust_or_with_another_pointer_the_chunk_is_marked`).
- `release` only takes marks off pages the caller overwrites at once. Those pages read as written afterwards, which is what the write would have left
  (test `release_takes_the_marks_off_without_faults`: 0 faults writing 32 released pages, 16 writing 16 marked ones).

The summary line `host_gpu_share:` (with `VGPU_QUIET=0`) gives the trusted and unshared counts and the watch's releases, arms and scans.

## 3. Dev measurements (smollm2, warm request)

| build / switch | write-protect calls | scans | warm prefill tok/s |
|---|---:|---:|---|
| `base`, PushRent on | 78,247 | 78,607 | 414 to 468 |
| `base`, `VGPU_HOST_GPU_PUSH_RENT=0` | 67,896 | 68,431 | 439 to 507 |
| share keep only | 2,759 | 77,485 | 514 to 540 |
| share keep only, PushRent off | 1,372 | 68,431 | 559 to 575 |
| share keep + release (final) | | | 693 to 746 (5 runs, `dev/pr6.jsonl`); without release 542 to 562 (`dev/pr4.jsonl`) |
| final, PushRent off | | | 726 to 780 (`dev/pr6.jsonl`) |

The counts come from `strace -f` of the runner during one warm request. The tok/s are from 2 to 5 runs each with `scripts/r15/r15_ollama.py`. The
`pr4` to `pr6` builds still had torch.cat with a card, which has no Ollama kernels in the warm path that we know of (not measured separately).

Tried and taken out:
- **Batched settle and mark.** One scan, or one write-protect call, per run of host memory contiguous across all ranges (5 runs per hand-over
  instead of hundreds). Scans went from 77,485 to 1,775, but warm prefill did not change measurably. With the settle batch on, warm decode was
  41.3 tok/s against 42.8 without it (5 runs, `dev/pr6.jsonl`).
- **One-call fast keep.** `keeps_at_once` and `try_launch` merged into one locked call: mini-A decode 28.74 against 28.76 tok/s.
- **torch.cat with a card.** See section 1.

## 4. The small-model decode rows (b)

mini-Ergo A, `--new 64`, decode loop only (`perf stat` behind `R10_PERF_CTL`), host alone against card:
- User instructions are +1.5 to +2 % (12.10e9 against 12.31e9 to 12.35e9). This is the per-launch work of the host-GPU path for launches the
  policy keeps in the simulator (`try_launch`, `kernel_eligible`, `GateLock`, `note_simulated`, about 1.7 % of samples), plus one-time module work
  for kernels first seen in decode (`module_card`, `card_image_at_sim_addresses`).
- dTLB load misses are +17 to +20 % (3.9M against 4.5M to 4.7M). The heap is `MADV_HUGEPAGE`, and marking 64 KiB runs splits its huge pages. With
  THP off for the whole process (`prctl(PR_SET_THP_DISABLE)`), the gap was 1.5 to 3 % instead of about 4 % (3 runs each, noisy).
- Page faults are 6,170 against 3,430, with or without the watch. Most come from `pick_cubin`'s copies per launch. They are too few to matter.
- With `VGPU_HOST_GPU_GEMM=0` the gap was about 1 %. The card's prefill products leave the state that costs decode.

Nothing here was fixed.

## 5. Proofs

Simple mode and turbo without a card keep their bits. `scripts/r18/prove36.sh` runs `scripts/r6prove/prove.sh` (16 whole programs and the 19
`bench_turbo` kernels, each in simple mode and in turbo, through the shims directly, so no card is used) on `base` (`final` in the script) and on
the final `fin`, then compares every D2H hash and counter file of one against the other:

    RESULT final against fin: files=140 different=0 empty_hash_files=0 rc_nonzero_final=0 rc_nonzero_fin=0

(`card-rows-r25-data/prove.txt`. The D2H hash files of both builds are in `card-rows-r25-data/prove/`. The counters were compared on the rig and
not kept.)

Unit tests on the rig (`fin`): `test_turbo_card_rows_r25` 8/8, `test_turbo_card_resident` 7/7, `test_turbo_card_rows` 9/9. With the card, the
mini-Ergo outputs (`sha` in the jsonl) of `card_before` and `card_after` are the same on every mini row of the table, except mini-h1024-p256. There
the card gives one of two outputs from run to run, `01a35393…` or `7e81045c…`, and `base` gives both too (`table-with-cat`, round 0 of
`card_before`). That is the card's run-to-run nondeterminism, not a change from 0058 (turbo with a card does not keep the simulator's bits).

## 6. Not tested, or not done

- (b) is not closed; (c), the 14 `e2e_host_gpu` FAIL lines on sm_120, was not worked on.
- `scripts/r18/checks.sh` (cardops, `card_gemm_check`, the e2e host-GPU tests) was not run on the final `fin`. Only the three unit tests above were.
- The rows not re-run without torch.cat (section 1).
- The remaining PushRent cost (about 5 %, dev runs) is explained only as more, shorter watch runs. Why the hold changes the heap's order was not
  traced.
- The RTX PRO 6000 only. The crash loop was not run.
