# Round 32 part M2: two-card MULTI3 (0111) on real peers. Stopped after the probe

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r32-multi3-run` off origin/main 181180b5. Plan: turbo/docs/multi3-r29.md section 3 (`scripts/r29-multi3/decide.sh`, `ab.sh`) on a rented 2-GPU
RunPod pod. Outcome: only the no-simulator `peer_probe` ran, on one host. It found a host whose driver reports a working peer path that is not
there. No MULTI2/MULTI3 timing row was measured. Data: `docs/multi3-r32-data/`.

## 1. What was rented

| pod | cards | link | $/h | time | result |
|---|---|---|---|---|---|
| 5x4n4l8n9hqh8d | 2x RTX A6000 (sm_86), secure, 16 CPUs (cgroup), 100 GB | PIX (one PCIe switch), no NVLink | 1.38 | ~8 min | probe ran (section 2); card 0 then needed a reset; destroyed |
| zy3b9asvugwags | 2x A100-SXM4-80GB, secure | NV4 | 4.38 | ~3 min | destroyed during apt on main's order (user rule 2026-12-16: no RunPod/Vast rentals of types AWS or Lambda offer) |

(A 7 s create/destroy of the same A100 type is in the ledger too.) Driver 595.112.07 (CUDA 13.2) on the A6000 host, image
nvidia/cuda:13.0.0-devel-ubuntu24.04, probe built with CUDA 13.0 for sm_86. Spend for M2: about $0.41 of the $7 cap.

## 2. A6000 pair: the driver says peer, the copies are wrong (measured)

`peer_probe a=0 b=1 max_mib=256` (log: `multi3-r32-data/probe.log`):

- `cuDeviceCanAccessPeer` 0->1 = 1 and 1->0 = 1, `perf_rank=0 access_supported=1 native_atomics=0`; `nvidia-smi topo -p2p r` and `-p2p w` say OK.
- **A** (0082 as built: each VMM window granted to its own card only, `cuMemcpyPeer`): correct every size, both directions. 0.33 GB/s at 4 KiB,
  2.2 GB/s at 32 KiB (14.7 us a copy), 7.8 GB/s at 256 KiB, 10.8-11.05 GB/s at 128-256 MiB. That is a staged/PCIe copy rate, and it is right.
- **Grant** (0111 (a): each window granted to both cards by `cuMemSetAccess`): rc 0, 0.017 s for 1 GiB in 8 ranges; one call spanning two
  mappings also rc 0.
- **B** (the same copies after the grant): **every copy wrong (`ok=0`), every size, both directions**, and each copy took 49 ms (4 KiB to 2 MiB)
  or 98 ms (16-256 MiB): 0.00-2.73 GB/s. The timings are flat at multiples of ~49 ms, which looks like a timeout rather than a transfer.
- **K** (a kernel on one card reading the other card's granted window): wrong (`ok=0`), ~1.0-1.13 s a launch.
- Revoke 2.88 s, regrant 8.56 s (512 MiB). After that `cuCtxEnablePeerAccess` returned 0 and 719, and the next `cuMemsetD32` failed with 719
  `CUDA_ERROR_LAUNCH_FAILED`. The probe died before **C** (native `cuMemAlloc` + `cuCtxEnablePeerAccess`), **H** and **M**. So it is not known
  whether the plain driver peer path is also broken on this host, or only the VMM-grant path.
- After the probe, `nvidia-smi -q` showed card 0 (bus 56:00.0) as "GPU requires reset" in most fields (`multi3-r32-data/smi-q-after.txt`).
  Card 1 looked normal. The card was out of use for the rest of the rental. That made the host unusable, so it was destroyed (MARKET32 rule).

Reading (inference, not measured further): this host advertises P2P on a PCIe switch, but the peer DMA does not arrive. This is what an
IOMMU/ACS setup that blocks peer-to-peer TLPs does, with a driver that does not know. On such a host, a driver peer query is not proof
of a working peer path.

## 3. What it means for 0111 (MULTI3)

- 0111 (a) decides "pair has a peer path" from `cuDeviceCanAccessPeer` alone (or `VGPU_HOST_GPU_MULTI3_P2P=0/1`). On a host like this one,
  MULTI3=1 would grant the windows, and 0082's card copies would then go over a path that **returns wrong bytes**. A program that only
  copies would get wrong results with no error. A kernel that dereferences a peer pointer under trust could wedge the card. A refused
  grant is handled. This case has no refusal: the grant succeeds.
- Without the grant (0082 as built, mode A), the same host copied correctly at ~11 GB/s.
- Recommendation: **keep MULTI3 off by default** (as it is). Before it is ever made a default, or recommended for rented hosts, the first grant on a
  pair should be **verified**: copy a known pattern (e.g. 4 KiB) card to card through the granted windows, with a bounded wait, and read it
  back. On a mismatch or timeout, revoke, mark the pair `no_p2p`, and count it in the summary line (`grant_bad=`). Not written this round
  (no rig to test it on). It is a follow-up for whoever next has a real NVLink pair, together with the unmeasured section-3 rows of
  turbo/docs/multi3-r29.md.
- Bench/fleet note: this host type (RunPod secure 2x A6000, machine 0h0rp8cctyc6) should not be used for any peer-copy work.

## 4. Not done

Everything in turbo/docs/multi3-r29.md sections 3-4 beyond the probe: probe modes C/H/M, `all_reduce` / `p2p_thrasher` rows (native, d0, dflt, dfltb A/A,
m2t, m2tnc, m3, m3t, m3tng, m3tnp), the Ergo split, the proofs. No build of the tree was made. Under the user's rule, the next attempt should
use an NVLink pair on AWS (p4d/p5) or Lambda, not RunPod.
