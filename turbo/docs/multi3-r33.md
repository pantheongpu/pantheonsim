# Round 33 part I: MULTI3 peer grant checked before it is made (patch 0127, switch VGPU_HOST_GPU_MULTI3_CHECK)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r33-multi3` off origin/main 1683816d. Data: `docs/multi3-r33-data/` (`g5/`: build checks and the 140-file proof on a g5.2xlarge;
`g5x4/`: probe, A/B and Ergo on a g5.12xlarge). Every number below is measured unless marked otherwise.

**Rig.** The plan was a p4d.24xlarge (8x A100 on NVSwitch). There was no p4d capacity in any us-east-1 zone, and no other region has P quota.
Main took a g5.12xlarge instead: 4x A10G on PCIe (PHB), no NVLink, driver 13050. So **a real NVLink pair is still unmeasured**. What this rig
can show is the no-peer-path side of MULTI3, and 0127 on real hardware with the peer path forced on.

## 1. The change (0127)

turbo/docs/multi3-r32.md section 2 found a host where `cuDeviceCanAccessPeer` said 1 both ways and the grant (`cuMemSetAccess` to the peer) returned 0. After
that, every copy between granted windows returned wrong bytes with no error, and a revoke and regrant wedged a card. 0111 (a) trusted the driver's answer.

With `VGPU_HOST_GPU_MULTI3=1` and the grant on, `r29m3_pair_p2p` now checks a pair the first time it would be a peer pair (driver answer, or
`VGPU_HOST_GPU_MULTI3_P2P=1`), and only then grants the program's windows:

- On each card, one 2 MiB scratch block is built the same way the windows are built: `cuMemAddressReserve` + `cuMemCreate` + `cuMemMap`, then
  `cuMemSetAccess` for the card itself and its peer.
- A known pattern is copied each way with `cuMemcpyPeerAsync`. Each copy has a bounded wait (`cuStreamQuery`,
  `VGPU_HOST_GPU_MULTI3_CHECK_MS`, default 2000 ms). Then the destination is read back and compared word by word.
- **ok**: the pair is a peer pair, and 0111 goes on as before.
- **mismatch / timeout / driver error**: the pair becomes a "no peer path" pair. Its windows are never granted, so nothing needs revoking (the
  revoke was what wedged the A6000). Its copies go as 0082's driver-staged copies, or as 0111 (c)'s simulator copy for an untouched destination.
  One line on stderr (unless quiet), and the new summary line `host_gpu_multi3_check: checks= ok= bad= mismatch= timeout= driver_error=
  no_symbols= check_s=`.
- **timeout**: the scratch blocks and the stream are left alone and never reused.
- **driver without `cuMemcpyPeerAsync` / `cuStreamQuery` / `cuStreamDestroy`**: the check is not made, the driver's answer stands, and it is
  counted as `no_symbols`.
- `VGPU_HOST_GPU_MULTI3_CHECK=0` restores 0111 as it was. The check switch is read through `r28_env` and is not in 0090's list, so it is on unless
  set to 0. `VGPU_HOST_GPU_DEFAULTS=0` does not turn it off.
- `VGPU_HOST_GPU_MULTI3_CHECK_FAULT=1` spoils the read-back, for tests and forced-failure rows.

Files:
- new `turbo/files/include/vgpu/host_gpu_r33_multi3chk.hpp` (switches, pattern, verdicts);
- new `src/runtime/host_gpu_r33_multi3chk.inc` (the check, the summary);
- new `tests/unit/test_turbo_multi3chk_r33.cpp` (wired in turbo.yml);
- overlay edits: one include each in `host_gpu_r29_multi3.hpp` / `.inc`, and the check call in `r29m3_pair_p2p`;
- `turbo/patches/0127-multi3chk.patch` (stand-in driver: `cuMemcpyPeerAsync`, `cuStreamQuery`, `cuStreamDestroy_v2`, scratch reservations
  remembered by card, `STUB_PEER_BAD` / `STUB_PEER_HANG`; step 18 of `run_host_gpu_multi_stub.sh`; step 17's grant-refusal row now runs
  with the check off, because with the check on a refused grant ends as a refused check).

Step 18 covers six rows:
- a good pair: one check, ok, granted;
- a bad copy, a hang (50 ms wait), a forced fault and a refused grant: each is refused with the right verdict, no window grant, the m3n copy
  pattern, and the same output as mode off;
- CHECK=0: grants as 0111 did.

## 2. Decides (peer_probe, `g5x4/out/decide/`)

On the g5.12xlarge, `cuDeviceCanAccessPeer` returns 0 both ways for pairs 0,1 and 0,2.

**Mode A** (0082 as built: own-card grant, `cuMemCopyPeer` staged by the driver) is correct at every size, the same in both directions and on 0,2:

| size | GB/s | time per copy |
|---|---|---|
| 4 KiB | 0.28 | 15 us |
| 32 KiB | 1.3-1.6 | 21-25 us |
| 256 KiB | 5.0 | |
| 2 MiB | 8.2 | |
| 16 MiB | 11.4 | |
| 128-256 MiB | 12.0-12.1 | |

**Mode B** (0111 (a), the grant to the peer): refused, `cuMemSetAccess` returns 101 `INVALID_DEVICE`. Modes B, C and K therefore cannot run here.

So (a) cannot pay on this rig. The decision about the grant on NVLink stays open.

## 3. A/B (`g5x4/out/ab-ar`, `ab-p2p`)

Setup:
- Profile nvidia/a10g, one build (the branch). Cards are chosen by `VGPU_HOST_GPU_DEVICES`.
- all_reduce on cards 0,1 (CPUs 0-7) and p2p_thrasher on cards 2,3 (CPUs 8-15) ran side by side.
- 10 s each, 2 warm rounds then 5 kept, order rotated. Median GB/s (range). Every kept run passed its `--verify`.
- A first attempt overlapped with a stale process on cards 0,1. It was discarded and rerun clean.

Variants:

| variant | settings |
|---|---|
| d0 | DEFAULTS=0 |
| dflt, dfltb | defaults (dfltb is the A/A repeat) |
| m2t | MULTI2 + trust |
| m2tnc | m2t + POLICY_COST=0 MIN_THREADS=0 MIN_WORK=0 |
| m3 | MULTI3 |
| m3t | MULTI3 + trust |
| m3tnc | m3t + the no-cost settings of m2tnc |
| m3tng | m3t, GRANT=0 |
| m3tnp | m3t, P2P=0 |
| m3tp1 | m3t, P2P=1 forced on this pair, which has no peer path: 0127's check runs |
| m3tp1k0 | m3tp1 with CHECK=0 |

| variant | all_reduce GB/s | vs dflt | p2p_thrasher GB/s | vs dflt |
|---|---|---|---|---|
| native | 6.52 (6.52-6.52) | 2.03x | skipped: no P2P on the cards | - |
| d0 | 3.19 (3.17-3.20) | 0.99x | 10.18 (10.14-10.24) | 1.01x |
| dflt | 3.21 (3.20-3.22) | 1.00x | 10.05 (10.00-10.20) | 1.00x |
| dfltb (A/A) | 3.20 (3.17-3.28) | 1.00x | 10.00 (9.99-10.08) | 0.99x |
| m2t | 3.23 (3.20-3.25) | 1.01x | 10.05 (10.02-10.09) | 1.00x |
| m2tnc | 11.46 (11.45-11.47) | 3.57x | 12.07 (12.06-12.09) | 1.20x |
| m3 | 3.21 (3.16-3.22) | 1.00x | 10.07 (10.04-10.14) | 1.00x |
| m3t | 3.20 (3.19-3.22) | 1.00x | 10.03 (10.01-10.06) | 1.00x |
| m3tnc | 11.47 (11.46-11.47) | 3.57x | 10.13 (10.01-10.24) | 1.01x |
| m3tng | 3.20 (3.18-3.23) | 1.00x | 10.07 (9.99-10.13) | 1.00x |
| m3tnp | 3.21 (3.19-3.22) | 1.00x | 10.05 (9.96-10.10) | 1.00x |
| m3tp1 (check refuses) | 3.21 (3.20-3.22) | 1.00x | 10.05 (10.03-10.23) | 1.00x |
| m3tp1k0 (no check) | 3.22 (3.14-3.22) | 1.00x | 10.05 (10.00-10.11) | 1.00x |

What the table shows:

- **0127's check on real hardware** (m3tp1): `host_gpu_multi3_check: checks=1 ok=0 bad=1 driver_error=1 check_s=0.00044`. The driver refuses the
  scratch grant, so the pair is refused before any window is touched: `pairs_p2p=0 pairs_no_p2p=1 grants=0`. Without the check (m3tp1k0) the
  same pair is counted as a peer pair (`pairs_p2p=1`), and its window grants fail later.
  - Throughput is the same within the A/A spread (3.21 vs 3.22, 10.05 vs 10.05). The check costs 0.44 ms once per pair.
  - The case it exists for (grant accepted, bytes wrong) was not reproduced on real hardware: it needs the A6000-type host. That case is
    covered by the stand-in (STUB_PEER_BAD) and the forced fault.
- **(b) peer pricing does not move the default policy**: `admitted_by_price=1` on all_reduce, and `kept_cost` 290-295 of ~295 launches
  (m3t = dflt).
  - all_reduce reaches 3.57x only when every launch is sent (m2tnc and m3tnc, 1690 of 1690 copies card to card). That is 1.76x native here,
    because the native copy has no peer path and is staged.
  - The cost test still prices a launch that 0082's copies could carry. That is the open lead for multi-card speed, but it has no rule yet.
- **(c) loses on this rig**: for p2p_thrasher with every launch sent, 0082 (m2tnc) gets 1.20x. With MULTI3 (m3tnc), (c) sends the first copy
  into an untouched destination to the simulator (`no_p2p_sim=1`). After that the destination is the simulator's, and every later copy stays
  there: 0 of 410 card copies, 1.01x.
  - Round 28's L4 measurement (staged 12.06 vs memmove 15.2 GB/s), which (c) was based on, does not hold on these A10Gs (staged 12.07 GB/s
    against the simulator's 10.05).
  - Result: (c) should be dropped, or made to depend on a measured rate. MULTI3 is off by default, so nothing changes for users.

## 4. Ergo split (`g5x4/out/ergo`)

Real Ergo layers 4-5 (Amazon-FMR/Ergo 6c3135eb, 2 shards, sha256 equal to the Hub's), one layer per simulated A10G, on cards 2,3. The hidden state
crosses once (`cudaMemcpyPeer`, 32 KiB). 2 warm rounds then 5 kept. Seconds per decode group, median (range):

| variant | ctx 512 | ctx 32768 | check (stage worst err/bound, chain rel RMS) |
|---|---|---|---|
| native | 0.0052 (0.0052-0.0052) | 0.0052 (0.0052-0.0052) | ok, <= 0.72, <= 4.1e-3 |
| d0 (DEFAULTS=0) | 1.051 (1.039-1.114) | 1.146 (1.139-1.148) | ok, 0.50, <= 3.6e-3 |
| dflt | 1.090 (1.050-1.109) | 1.145 (1.138-1.160) | ok, 0.50, <= 3.6e-3 |
| dflt + MULTI3 + trust | 1.080 (1.040-1.092) | 1.141 (1.136-1.154) | ok, 0.50, <= 3.6e-3 |
| ALL + ERGOCARD | 0.0057 (0.0057-0.0057) | 0.0057 (0.0057-0.0057) | ok, <= 0.69, <= 2.4e-3 |
| ALL + ERGOCARD + MULTI3 | 0.0057 (0.0057-0.0058) | 0.0057 (0.0057-0.0057) | ok, <= 0.69, <= 2.4e-3 |

- Under the defaults no launch is sent, so the copy's source is never on a card (`why_src_host=8`). MULTI3 changes nothing.
- Under ALL, 7 of the 8 peer copies go card to card and 1 goes to the simulator through (c). The crossing takes 30-37 us either way, against
  5.7 ms a group. MULTI3 does not change the Ergo split.
- Output hashes are the same across runs within each variant.
- The A10G holds only 2 layers per pair of cards. The 6- or 9-layer split remains for an 80 GB or 40 GB NVLink rig.

## 5. Proofs (g5.2xlarge, `g5/`)

- Unit tests: the turbo list 126/126 (with `test_turbo_multi3chk_r33`) and the host_gpu list 11/11.
- Stub suites: all 10 PASS, including multi_stub step 18.
- 140-file proof, base 1683816d against the branch: `files=140 different=0`, no non-zero rc.
- `turbo/tools/check.sh`: the layer reproduces public (615 files).
- After these runs, the wording of the failed-check message changed (a log string only), and the branch was rebuilt. The rebuilt multi stub suite
  then failed 2 of 4 runs with "peer copy wrong card" (`g5/logs/checks-m3-2-before-lock.out`). The stand-in's reservation table had a race
  between device start threads: entries were written without a lock. This round's added table made the race more likely. Base passed 4 of 4.
  0127 now takes a lock in the stand-in's `cuMemAddressReserve`. With it the suite passed 6 of 6 (`g5/logs/multi-stub-repeats.txt`), and all 10 stub suites then passed (`g5/logs/checks-m3-stubs-final.out`). This is a
  test-only change; no runtime code is affected.

## 6. Recommendation and what was not tested

- **VGPU_HOST_GPU_MULTI3_CHECK**: on by default whenever MULTI3 is on (already so). It costs 0.44 ms per pair once, and it turns the A6000 failure
  into a refused pair before any grant. **MULTI3 itself stays off by default**:
  - (a) is unmeasured on NVLink;
  - (b) does not move the default policy;
  - (c) loses 1.20x on p2p_thrasher on a no-peer PCIe box.
- Not tested:
  - any NVLink or NVSwitch pair: no p4d/p5 capacity. That means probe modes B/C/K/H/M, the grant's speed, and a successful check (`ok=1`) on
    real cards. Only the stand-in shows it.
  - A host that accepts the grant and then corrupts the copies (the case the check is for): reproduced only by the stand-in and
    CHECK_FAULT, not on real cards.
  - The timeout path on real cards.
  - Ergo layers beyond 2.
