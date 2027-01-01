# Round 29 part G: several host cards on a fast link (patch 0111, switch VGPU_HOST_GPU_MULTI3)

Status: DESIGN DONE, code written (not built yet: no compiles on the laptop), rig scripts ready; waiting for the NVLink rig. Every number below that is
not marked "measured" is from round 28 (turbo/docs/multi2-r28.md, two L4s) or an estimate. Recommended default: off until measured (section 6).

## 1. Where round 28 left multi-card turbo

Patch 0082 (`VGPU_HOST_GPU_MULTI2`, turbo/docs/multi2-r28.md) makes a copy between two simulated devices card to card (`cuMemcpyPeer`) when the source is on
its card, and `VGPU_HOST_GPU_MULTI2_PEER=trust` stops a peer link from keeping both devices' launches in the simulator. Measured on 4x L4 (no P2P):

- with the default launch policy nothing changes: the policy's cost test kept every launch in the simulator (`kept_cost=521 of 521`), so every
  source stayed the simulator's and every copy fell back;
- with every launch sent (`POLICY_COST=0 MIN_THREADS=0 MIN_WORK=0`) and trust, `all_reduce` moved 2.24x the bytes (4.92 -> 11.05 GB/s);
- a copy-only program (`p2p_thrasher`) lost: the driver staged the card copy through the host at 12.06 GB/s against 15.2 GB/s for the simulator's
  own memmove (0.80x).

Three things in the code explain this and are what 0111 changes:

1. **The cost test assumes every byte comes back.** `policy_pays` (vgpu/host_gpu.hpp) is asked with every tracked byte under keeping
   (`policy_bytes = max(push_bytes, total)`) and charges it pushed and pulled. With 0082 a device whose memory only goes to the other device's card
   never pulls: the bytes stay on the cards.
2. **The windows are granted to their own card only.** `Impl::back_gaps` maps each window range with `cuMemCreate`/`cuMemMap` and calls
   `cuMemSetAccess` for the card's own device. VMM memory is not covered by `cuCtxEnablePeerAccess`; a peer copy between two such windows can take
   the cards' peer path only if the peer device is granted access too. Without it the driver either stages the copy through the host (what the L4s
   did, where there was no peer path anyway) or refuses it: on an NVLink pair this is the first thing to measure (section 3, mode A against B).
3. **No rule for "no peer path".** 0082 always copies card to card when the source is on its card.

## 2. Design (VGPU_HOST_GPU_MULTI3=1; off by default, not in 0090)

MULTI3 turns on 0082's copy path (`r28multi2_switches`: `on` when MULTI2 or MULTI3 is set). Trust stays its own opt-in. Three pieces, each with an
off switch for A/B:

- **(a) peer grant** (`VGPU_HOST_GPU_MULTI3_GRANT=0` turns it off). The first time 0082's copy hook joins two devices whose cards have a peer path
  both ways (`cuDeviceCanAccessPeer`, looked up once per pair; `VGPU_HOST_GPU_MULTI3_P2P=0/1` overrides it), each window is granted to the other card:
  every range `back_gaps` has backed (recorded by a one-line hook, only with the switch on) gets `cuMemSetAccess` with both cards' locations, and
  every range backed later is granted at once. Done under 0082's process mutex and both gate locks. A refused grant is counted and changes nothing
  else (the copy then goes as 0082's).
  - Side effect under trust: a kernel that dereferences a peer pointer stored in memory now reads the peer card's copy instead of faulting. That
    copy is current when the peer's chunks are on its card, stale otherwise. Trust was documented as "programs that only copy"; it stays so.
- **(b) peer pricing** (`VGPU_HOST_GPU_MULTI3_PRICE=0`). A device that has been an end of a copy between two carded devices (asked of the hook,
  whatever its outcome) has its launches' cost test asked with what the launch pushes now, paid once, and no pull back
  (`r29multi3_policy_pays`). A device that never was is asked exactly as before. The hook in `try_launch` is the member `r29m3_policy_keeps`,
  which also counts the launches the old test would have kept and the new one sent (`admitted_by_price`).
- **(c) no peer path** (only when the pair has none). A copy that 0082's plan would make card to card is the simulator's when the destination
  allocation holds nothing on its card: the simulator's copy pulls a source chunk only the card holds once (the source is then valid on both sides)
  and moves the bytes at host memory speed. A destination its card already uses keeps 0082's card copy (on the L4s that was the 2.24x of all_reduce).

Summary line at exit (switch on): `host_gpu_multi3: on=1 p2p=driver|0|1 grant= price= pairs_p2p= pairs_no_p2p= grants= grant_mib= grant_failed=
grant_s= no_p2p_sim= endpoints= admitted_by_price=`.

Files (turbo overlay only; no engine/ edit in git):
- new: `turbo/files/include/vgpu/host_gpu_r29_multi3.hpp` (pure rules), `src/runtime/host_gpu_r29_multi3.inc` (pair table, grants, marks,
  summary), `src/runtime/host_gpu_r29_multi3_members.inc` (Impl members), `tests/unit/test_turbo_multi3_r29.cpp` (wired in turbo.yml);
- `turbo/patches/0111-multi3.patch` (first written as 0096 over 0086 in round 29; restacked as 0111 after 0109 on r30-extras, because 0100 and
  0104 add to the same lines of `host_gpu.cpp`): `host_gpu.cpp` two includes, the members include (after 0100's),
  one line in `back_gaps`, the cost test through `r29m3_policy_keeps`; the stand-in driver (`cuDeviceCanAccessPeer` with `STUB_P2P`, a grant to
  another card logged "peer grant a to b", `STUB_PEER_GRANT_FAIL`); step 17 of `run_host_gpu_multi_stub.sh`;
- overlay edits: three hook calls in `host_gpu_r28_multi2.inc`, MULTI3 in `host_gpu_r28_multi2.hpp`'s switch reader.

Tests: unit (switches, pair rule, plan with and without a peer path, peer pricing numbers, grant masks); stand-in step 17 (grants with a peer
path, none without, the simulator's copy for an untouched destination without, override, grant failure, GRANT=0, MULTI2 alone grants nothing,
trust with MULTI3, the policy-on path) with every output equal to the mode-off output.

Not built (follow-up if the rig shows a peer-pointer program): the correct replacement for trust on a peer path (push the peer's simulator-only
chunks and settle its queue before a launch with a peer link, mark its chunks the card's after); it needs a lock order across two devices' launch
paths that 0082's design does not have.

## 3. The "decides" measurement (first thing on the rig; `scripts/r29-multi3/decide.sh`)

- `peer_probe` (no simulator): `cuMemcpyPeer` between two windows built as turbo builds them, 4 KiB to 256 MiB and 32 KiB (Ergo's hidden state),
  both directions: **A** own-card grant only (0082 as built), **B** with the peer grant (0111 (a)), **C** native `cuMemAlloc` + peer access,
  **H** through pinned host memory, **M** host memcpy; **K** a kernel on one card reading the other's window through the grant; the grant's,
  a revoke's and a regrant's own time; whether one `cuMemSetAccess` may span two mappings.
- 0082 as built (build `base` = r28-fold-ergo ac5e121e) on `all_reduce` and `p2p_thrasher`, profile `nvidia/h100`, 3 kept rounds after a warm-up:
  native, `d0` (DEFAULTS=0 control), `dflt`, `m2t` (MULTI2 + trust, default policy), `m2tnc` (MULTI2 + trust, every launch sent).

What decides: (a) pays if A is far below B/C (the copy did not take NVLink); (b) pays if `m2tnc` is well above `m2t` (the cost test is what keeps
the cards idle) and `m2t` shows `kept_cost` launches; (c) is only testable as a forced row on an NVLink rig (`m3tnp`) and by the stand-in. If A
equals B and `m2t` equals `m2tnc`, the part stops there and the write-up says so.

## 4. After the decision (`scripts/r29-multi3/ab.sh`, `ergo.sh`)

- A/B, 3 kept rounds: `d0`, `dflt`, `dfltb` (A/A), `m2t`, `m2tnc`, `dfltm` (m3 build, switch off: must equal `dflt`), `m3`, `m3t`, `m3tng`
  (no grant), `m3tnp` (forced no peer path), `native`. Metric: the workload's Throughput line; check: its own `--verify` pass on every run.
- Real Ergo layers 4-12 (81.4 GiB, too big for one 80 GB card) split over two simulated H100s on two cards (`scripts/r29-multi3/ergo_multi.cu`:
  ergo_real with `devices=2`, layers 4-7 on device 0 and 8-12 on device 1, the hidden state crossing once by `cudaMemcpyPeer`; on sm_90 the MXFP4
  kernel decodes E2M1 in software). Variants native, cpu (no card), d0, dflt, ec (ALL + ERGOCARD), ecm3 (ec + MULTI3); 2 rounds, rep=3 a run,
  ctx 512 and 32768, `check=1` on every run (stage check and the independent double-precision chain: the verify error per row).
- Proofs (no card needed; on a cheap rig if main gives one, else on the NVLink rig): unit lists (`checks.sh u`), the 10 stand-in suites
  (`checks.sh s`, step 17 in multi), the 140-file proof base vs m3 (`scripts/r28-libs2/prove.sh`), `turbo/tools/check.sh`.

## 5. Rig request

- **Instance: p5.48xlarge** (8x H100 80 GB SXM, NVSwitch, 2 TiB RAM, 192 vCPU, 8x 3.84 TB instance NVMe). Two cards are used. Why H100 80 GB:
  the 9 real Ergo layers (81.4 GiB) do not fit one card but fit two, which is the "Ergo split over two cards" task, and NVLink 4 is what MULTI2
  has never been measured on. Alternative if p5 has no capacity: **p4d.24xlarge** (8x A100 40 GB, NVSwitch): the probe and the A/B are the same; Ergo
  then runs 6 layers over 2 cards (or 9 over 3: `DEVS=3`).
- **Hours: 4 h hard cap** (estimate): setup and both builds 35 min (Ergo download and Pantheon build in parallel with the builds), decides 25 min,
  report and go/no-go 5 min, A/B 45 min, Ergo 80 min (load is 3 to 6 min a run), proofs 30 min if they must run there, slack 20 min.
  A cheap CPU rig (c7i.4xlarge or any g5) for the builds' unit/stub/140-file proofs would take 30 min off the NVLink rig.
- Same key and SG naming as the round (ent-perf29-key / ent-perf29-sg, Owner=ent-perf29); DLAMI with CUDA 13.x (setup installs 13.0 next to
  it if missing). Setup on the rig: `scripts/r29-multi3/setup.sh nvme`, `sys`, then the laptop unpacks the two trees, then `trees`, `ergo`,
  `pantheon`, `probe`.

## 6. Results

Not measured yet.
