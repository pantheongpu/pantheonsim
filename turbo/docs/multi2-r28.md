# Round 28 part Z: more than one host card (patch 0082, switch VGPU_HOST_GPU_MULTI2)

Status: built and measured on a g6.12xlarge (4x NVIDIA L4 24 GB, sm_89, no peer-to-peer between the cards), two of its cards used. Every number in
this file is measured unless it says "estimate". Recommended default: **off** (both switches); see section 4.

## 1. What existed before this patch

- **One simulated device per host card** (patch 0008 era, `turbo/files/docs/perf-design/12-host-gpu-turbo.md` section 19; pure rule in
  `include/vgpu/host_gpu_cards.hpp`). Turbo mode makes one `Runtime::Impl` per simulated device slot: its own driver context, window
  (`kDeviceVaBase + slot * 1 TiB`), residency table, module cache, gate lock, watchdog and statistics. Slot S runs on host card S
  (`pick_card`; `CUDA_VISIBLE_DEVICES` and `VGPU_HOST_GPU_DEVICES` choose the cards). A device without a card stays in the simulator. Launches
  of several devices are queued so the cards run at the same time (measured on 4x T4: 34x the simulator, `data/multicard/`).
  Tests: `test_host_gpu_cards`, `run_host_gpu_multi_stub.sh` steps 1-12 (stand-in driver with `STUB_DEVICES` cards).
- **One simulated device spread over several cards, for cuBLAS products only** (patch 0063, `turbo/docs/card-big-r26.md`, `VGPU_HOST_GPU_SPREAD`).
  Allocations holding a product's matrix are backed whole on one card each; launches and card ops are refused while the window is spread; off
  when more than one runtime exists.
- **What stayed in the simulator** (section 19.7 "What is left"):
  1. copies between devices (`cudaMemcpyPeer`, cross-device `cudaMemcpy` / `cuMemcpyDtoD`) go through the simulator's memory: the source card's
     chunks are pulled, the destination's chunks become the simulator's, the next launch on the destination card pushes them again;
  2. peer access (`cudaDeviceEnablePeerAccess`) keeps every launch of both devices in the simulator (`MemoryManager::card_blocker`), because a
     kernel could reach the peer's memory through a pointer stored in memory and a fault on a card kills every context of the process
     (`tools/multicard/va_probe.cu` step 9);
  3. NCCL-style collectives were never run.
- The repo's 2-GPU workloads are Pantheon's `all_reduce` and `p2p_thrasher` (`engine/tests/workloads/run_pantheon_workloads.sh`,
  `scripts/compare_workloads.py`). Both call `cudaDeviceEnablePeerAccess` and then `cudaMemcpyPeerAsync` between buffers whose kernels touch
  only their own device. So today both run every kernel in the simulator (item 2) and every copy through host memory (item 1).

## 2. Design

### (i) simulated device N on host card N: the missing parts

The per-device context, window and residency exist. 0082 adds:

**(a) Card-to-card copies** (`VGPU_HOST_GPU_MULTI2=1`). A hook `r28multi2_copy(src_mm, dst_mm, dst, src, n)` is called by the shim before the
simulator's copy in `cudaMemcpyPeer` (and so `cudaMemcpyPeerAsync`), the device-to-device case of `cudaMemcpy` (and `cudaMemcpyDefault`), and
`cuMemcpyDtoD` (and so `cuMemcpyPeer`) when the two pointers are in two devices' windows. It:
- finds both devices' runtimes from a registry by window slot (filled in `Runtime::for_device`);
- takes a process mutex, then both gate locks in slot order (no deadlock between copies in opposite directions; the launch path never takes the
  mutex);
- settles both cards (queued launches end, their write maps are read, lazily pulled chunks count as the card's: 0062/0072);
- requires `[src, src+n)` inside one tracked allocation of the source and `[dst, dst+n)` inside one of the destination;
- plan (pure, `r28multi2_plan`): a source chunk the simulator holds alone keeps the copy in the simulator; a source valid on both sides with a
  destination allocation that holds nothing on its card also stays (the simulator copy pulls nothing); otherwise the card copies. A destination
  chunk covered only in part whose card copy is stale is pushed first;
- backs the destination range on its card as a launch would (`ensure_mapped` / `ensure_range`);
- copies with the real driver's `cuMemcpyPeer(dst, ctxD, src, ctxS, n)` (the driver uses P2P when the cards have it and stages through the host when
  not; measured working without P2P on 4x T4, va_probe 5c), then synchronizes the destination context: on the L4s the copy returned before it was
  done (490 copies of 64 MiB in 0.15 s, measured in the first smoke run), and a later launch on the source card, in another context, is not ordered
  after it;
- marks the destination chunks `Card` (kept copies lapse, the allocation leaves the lookup memories when it had no card-valid chunk: the same steps as
  0079's `to_card` / `publish`).
- On a driver error: whole destination chunks go back to the simulator, partly covered card-only chunks are pulled first, and the simulator's copy runs.
- Off: one load of a cached switch and `return false`. Not with `VGPU_MEMO` (the launch cache must hear of every copy), a verify run, write-through,
  exact mode, a dead card, or a device without a card.

**(b) Peer links that the program only copies over** (`VGPU_HOST_GPU_MULTI2_PEER=trust`, needs (a)'s switch, off by default). `kernel_eligible`
no longer refuses a launch only because `card_blocker` answered "peer access links ..." (that answer is checked last, so every other blocker passed).
A launch whose arguments hold another device's pointer is still refused (existing check). Risk, and why it is a separate opt-in: a kernel that reads a
peer pointer stored in memory faults on the card and the process ends (a wrong answer the simulator would not give). It fits programs like
`all_reduce`, `p2p_thrasher` and NCCL-style staging that enable peer access and only copy.

A correct version without the trust (designed, not built): when the host cards report `cuDeviceCanAccessPeer=1`, grant the peer card access to each
backed range of the window with `cuMemSetAccess` (the window is VMM-mapped, so `cuCtxEnablePeerAccess` alone does not cover it), and before a launch on
D with a link to P push P's simulator-only chunks and settle P's queue, after it mark P's chunks Card; both gate locks taken under the same process
mutex. Needs real P2P on the rig to test (the L4s on g6.12xlarge: unknown until measured).

### (ii) one simulated device split over two cards

Not built in 0082. 0063 already backs one device on several cards for cuBLAS products. Extending it to launches needs either P2P with
`cuMemSetAccess` granting card 0 access to card 1's physical pages inside the same reserved window (kernel reads cross PCIe), or routing each launch to the
card that holds its operands with activations moved between them. va_probe step 2 measured that the same address cannot be reserved twice, but did not
test mapping another card's `cuMemCreate` memory into one reservation; that probe is the first step if this is taken up.

## 3. Tests (CI-wired)

- `tests/unit/test_turbo_multi2_r28.cpp` (turbo.yml target list and `-R` regex): switches, the copy plan (source host-only, both, card; edge pushes),
  the trust rule (only the peer-link answer, only under trust), window slots, lock order.
- `nvidia/tests/e2e/run_host_gpu_multi_stub.sh` step 16 (stand-in driver now has `cuMemcpyPeer`, which checks each address is in its own card's window
  and moves the bytes between the cards' memory): programs `copy2`, `p2p`, `p2pptr` of `host_gpu_multi.cu`; output equal to the mode-off output in
  every run; 2 card copies + 1 edge push + 1 simulator copy in `copy2`; switch off: no card copy; `STUB_PEER_FAIL`: fallback, same output;
  `p2p` without trust: no launch on a card; with trust: launches on both cards, 6 card copies; trust without MULTI2: nothing; `p2pptr`: a launch
  with the peer's pointer stays in the simulator under trust.

## 4. Phase 2: results on two L4s

Rig: g6.12xlarge, 4x L4 24 GB (sm_89, driver 620.70.10), CUDA 13.0 toolkit, cards 0 and 1 (`CUDA_VISIBLE_DEVICES=0,1`), profile `nvidia/l4`,
`VGPU_DEVICE_COUNT=2`. `nvidia-smi topo -m`: NODE between all cards; natively `p2p_thrasher` says "Bidirectional P2P routing not supported" and
skips, `all_reduce` takes its host-staged fallback (6.40 GB/s, one 5 s native run). The simulated L4 reports peer access, so under the simulator
both programs take their peer-copy paths.

### Proofs

| check | result |
|---|---|
| 140 program files, simple mode and turbo without a card, base 959f0e9d vs branch 515d540c (`scripts/r28-libs2/prove.sh`) | files=140 different=0, rc!=0: 0 / 0 |
| unit tests, turbo.yml list and `-R` regex (515d540c build) | 94/94 passed, `test_turbo_multi2_r28` among them |
| stand-in suites (003b9d2c build): multi (with step 16), stub, alt, vmm, warm_exit, graph, fusion, r28_libs2, r28_settle, r28_torchk | 10/10 PASS |
| `turbo/tools/check.sh` | 615 files, reproduces public resolved |

003b9d2c differs from 515d540c only in `host_gpu_r28_multi2.inc` (the synchronize after a card copy), which runs only with `VGPU_HOST_GPU_MULTI2=1`;
the 140-file proof was not repeated on it. Step 16's runs (kept work dir): `copy2` asked=3 card=2 edge_pushes=1 why_src_host=1 and both outputs
equal the switch-off output; `p2p` with trust: 4 + 3 launches on the two cards, 6 card copies; `p2pptr`: no launch on card 1.

### One card against two (`scripts/r28-multi2/ab.sh`, data in `docs/multi2-r28-data/`)

5 alternating rounds after a warm-up, one process at a time, vCPUs 0-15, `VGPU_HOST_GPU_ROUTE_DIR=off`, `VGPU_MEMO=0`, each workload `0 10 10 --verify`
(10 s, 10% of memory). Metric: the workload's Throughput line (bytes it moved over its fixed 10 s, higher is better). Variants: **two** = a card per
device, both switches off (the code before 0082); **twob** = the same (A/A); **m2** = `VGPU_HOST_GPU_MULTI2=1`; **one** = MULTI2 + trust with
`VGPU_HOST_GPU_DEVICES=0` (device 1 has no card); **m2t** = MULTI2 + trust, a card each. Verify column: the workload's own verification pass
(`Verification: PASS`); every timed run passed and exited 0.

Default launch policy (the cost model and the size floor as shipped):

| case | variant | GB/s median | range | vs two | card launches dev0/dev1 | card copies |
|---|---|---|---|---|---|---|
| all_reduce | two | 4.92 | 4.90-4.94 | 1.00x | 0 / - | - |
| all_reduce | twob | 4.92 | 4.90-4.97 | 1.00x | 0 / - | - |
| all_reduce | m2 | 4.92 | 4.88-4.99 | 1.00x | 0 / - | 0 of 518 |
| all_reduce | one | 4.91 | 4.88-4.96 | 1.00x | 0 / - | 0 of 518 |
| all_reduce | m2t | 4.92 | 4.88-4.94 | 1.00x | 0 / 0 | 0 of 518 |
| p2p_thrasher | two | 15.17 | 14.95-15.38 | 1.00x | 0 / - | - |
| p2p_thrasher | twob | 15.12 | 14.89-15.33 | 1.00x | 0 / - | - |
| p2p_thrasher | m2 | 14.96 | 14.87-15.29 | 0.99x | 0 / - | 0 of 570 |
| p2p_thrasher | one | 15.32 | 15.28-15.40 | 1.01x | 0 / - | 0 of 590 |
| p2p_thrasher | m2t | 15.21 | 14.82-15.42 | 1.00x | 0 / 0 | 0 of 590 |

At this size the cost model keeps every launch in the simulator even when trust lets the peer link through (`kept_cost`), so every source is the
simulator's and every copy falls back (`why_src_host`): nothing changes. One m2t run of `all_reduce` at 50% of memory (`0 10 50`) gave the same: kept_cost=521 of 521
launches, 4.95 GB/s, 0 of 520 card copies. The cost model prices a launch as if its operands had to move to the card, while with 0082 the copies would
keep them there; teaching it that is the follow-up that would make trust pay off without the policy switches.

Every launch the card can take sent there (`VGPU_HOST_GPU_POLICY_COST=0 VGPU_HOST_GPU_MIN_THREADS=0 VGPU_HOST_GPU_MIN_WORK=0` on every variant):

| case | variant | GB/s median | range | vs two | card launches dev0/dev1 | card copies |
|---|---|---|---|---|---|---|
| all_reduce | two | 4.94 | 4.87-4.96 | 1.00x | 0 / - | - |
| all_reduce | twob | 4.89 | 4.78-4.95 | 0.99x | 0 / - | - |
| all_reduce | m2 | 4.91 | 4.90-4.93 | 0.99x | 0 / - | 0 of 518 |
| all_reduce | one | 1.28 | 1.27-1.28 | 0.26x | 155 / - | 0 of 154 |
| all_reduce | **m2t** | **11.05** | 11.05-11.05 | **2.24x** | 1627 / 814 | 1626 of 1626 |
| p2p_thrasher | two | 15.16 | 14.96-15.29 | 1.00x | 0 / - | - |
| p2p_thrasher | twob | 15.25 | 14.91-15.36 | 1.01x | 0 / - | - |
| p2p_thrasher | m2 | 14.94 | 14.90-15.34 | 0.99x | 0 / - | 0 of 590 |
| p2p_thrasher | one | 15.61 | 15.33-15.78 | 1.03x | 2 / - | 0 of 610 |
| p2p_thrasher | m2t | 12.06 | 12.05-12.06 | **0.80x** | 2 / 0 | 470 of 470 |

What this says:
- Without trust, a peer-linked program keeps every launch in the simulator, so 0082's copy path never finds a source on a card (m2 = two).
- With trust and launches on both cards, `all_reduce` (copy, reduce kernel, copy back, per step) moves 2.24x the bytes in the same time: its data
  stays on the cards and the copies go card to card (1626 of 1626).
- `p2p_thrasher` only copies (2 launches at the start). Card to card without P2P, the driver stages each copy through the host at 12.06 GB/s; the
  simulator's own copy (a host memmove) does 15.2 GB/s, so the card path is 0.80x. On cards with P2P the driver copy would be faster: not measured.
- One card for two devices (one) is the worst case for `all_reduce` (0.26x): every copy between the card device and the simulator device pulls or
  pushes. A program spread over N devices should get N cards or none.

### Not tested
- Cards with peer-to-peer (no P2P pair was available: the L4s on g6.12xlarge have none); (b)-full (cuMemSetAccess) and (ii) need it.
- Real Ergo split over two simulated devices: the Ergo harness (`scripts/r25/ergo.sh`, `ergo_real`) drives one device, and its weights do not fit
  in 2x24 GB; not attempted. NCCL collectives: not run.
- The driver-API copy hook (`cuMemcpyDtoD` / `cuMemcpyPeer` in libcuda's copy of the core) was built but only the runtime-API path was exercised.
- `VGPU_HOST_GPU_VERIFY` runs with 0082's copies (the hook refuses under verify, by design), and A/B at larger memory sizes.

### Recommended default
Both switches off (as shipped). `VGPU_HOST_GPU_MULTI2=1` alone changes nothing measurable; it is safe to turn on (copies fall back whenever the source
is not on its card). `VGPU_HOST_GPU_MULTI2_PEER=trust` gives 2.24x on a compute-and-copy 2-device program when its launches reach the cards, but it
can end the process on a kernel that dereferences a peer pointer stored in memory, and it costs 0.80x on a copy-only program between cards with no P2P:
opt-in per program. A follow-up could prefer the simulator's copy when the cards report no P2P and the destination's next user is unknown.
