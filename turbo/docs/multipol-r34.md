# Round 34 part E: the multi-card cost rule (patch 0131, switch VGPU_HOST_GPU_MULTIPOLICY)

> **Raw logs removed (2026-12-18, round 34 cleanup).** The `*.log`, `*.out` and `*.err` files this page cites were deleted from the repository; the tables' data (`.tsv`, `.jsonl`, `.csv`, `.json`, `.md`, proof `.diff`/`.counters` files) stays. The logs remain in git history at commit `d4c8350a6` (`git show d4c8350a6:<path>`, or `git checkout d4c8350a6 -- <dir>`).

Branch `r34-multipolicy` off origin/main 95d6eb761. Data: `docs/multipol-r34-data/`. Rig: g5.12xlarge (4x A10G on PCIe, no NVLink, no peer
path between any pair), us-east-1, CUDA 13.0. Every number below is measured unless marked otherwise. Medians are of 5 kept runs after 2 warm ones.

## 1. Why the defaults kept all_reduce in the simulator

Round 33 measured all_reduce at 11.46 GB/s with every launch on the cards (`m2tnc`: MULTI2, peer trust, the cost test off) against 3.21 GB/s
under the defaults (native 6.52). The decide run (`decide-*`, `decidelog-*`, base build, one round) showed two separate walls:

| row | all_reduce GB/s | launches card/sim | p2p_thrasher GB/s | card copies |
|---|---|---|---|---|
| d0 (DEFAULTS=0) | 2.79 | 0/231 | 9.24 | - |
| dflt | 3.18 | 0/289 | 9.21 | - |
| m2t (MULTI2 + PEER=trust) | 3.18 | 0/291, kept_cost=291 | 9.26 | 0/370 |
| m2tnc (+ cost test off) | 11.46 | 1689/0 | 12.05 | 470/470 |

(one round each: indicative only)

1. **Safety.** The program calls `cudaDeviceEnablePeerAccess`, so `card_blocker` refuses every launch on a device with a peer link
   (`refused_safety`). Only `VGPU_HOST_GPU_MULTI2_PEER=trust` lets them through, and trust is not a check.
2. **Cost.** Past the trust switch, `policy_pays` keeps every launch: it prices each launch as pushing and pulling its whole 64-128 MiB working
   set at the static 12 GB/s, against `static_sim_seconds` (a one-pass lower bound of 32-40 instructions per thread). The log shows the
   simulator in fact spends 26.5 ms per add_collective and 13.9 ms per init_collective, and the rig's measured move rate is 4.0 GB/s.

## 2. The change (0131)

`VGPU_HOST_GPU_MULTIPOLICY` (read through `r28_env`; **in the 0090 defaults from this round**, `=0` or `VGPU_HOST_GPU_DEFAULTS=0` turns it off):

- **It turns on 0082's copy path** (card-to-card `cuMemcpyPeer` between two devices' cards), as MULTI3 does.
- **A SASS address check replaces trust** behind a peer link (`_PEER=0` turns it off; the peer link then refuses as before). Only the peer-link
  blocker is lifted; every other blocker stands. Per kernel (cached per module image and name), `r34mp::peer_address_check` runs a forward dataflow
  over the kernel's code section: a register is "loaded" when any instruction writes it from a value read from memory (global/generic loads,
  atomics' returns, shared and local loads, texture/surface reads, constant banks other than the parameter bank 0, `LDC`/`ULDC` with a register
  index into another bank). Unpredicated writes replace, predicated ones add, merges union. Any global/generic memory operand whose address
  registers may be loaded refuses the kernel. It refuses on doubt:
  - a call out of the section (`CALL.ABS`, e.g. `vprintf`), an unknown instruction, or no SASS (PTX-only image) refuses;
  - a control flow it cannot follow (`BRX`, `JMP`, `RET`, a call, a label outside the section) falls back to the flow-insensitive fixpoint, which
    marks a register loaded if any write anywhere loads it: a superset of the flow-sensitive answer.
  So a kernel admitted this way computes every global address from parameters, special registers and arithmetic on them: it cannot follow a
  pointer that the program stored in memory, which is the way a kernel reaches a peer's memory without the runtime seeing it as an argument
  (the arguments are already checked by `card_blocker`, the `peerptr` steps of the stub suite).
- **Endpoint pricing** (`_PRICE=0` off): when the old test keeps a launch on a device that is a copy endpoint, the launch is priced again: the
  push once (no pull: the next copy is card to card), at the measured move rate (`host_gpu_rates move_gbps`, 4.0-4.4 GB/s here) instead of the
  static 12, against `max(static estimate, the kernel's measured simulator time from sim_times)`.
- **Rent** (`_RENT=0` off): if that still keeps it, the simulator time spent on kept launches of an endpoint is summed, and the launch is bought
  once that sum passes the push plus the driver's start.
- **0111 (c) gated by a measured rate** (`_GATE_C=0` off): (c) sends a copy into an untouched destination to the simulator when the pair has no
  peer path. Round 33 measured it at a loss on this rig (p2p_thrasher 1.01x with (c), 1.20x without). Per pair, once, the host's first copy into
  an untouched 64 MiB buffer is timed against the driver's staged `cuMemcpyPeer`; (c) is used only if the host is faster.
- Summary line `host_gpu_multipolicy: on= peer= price= rent= gate_c= kernels= safe= refused= peer_admitted= peer_gated= by_price= by_rent=
  rent_kept= c_pairs= c_allowed= host_gbps= card_gbps=`; with `VGPU_HOST_GPU_LOG` one `host_gpu_multipolicy_kernel:` line per kernel with the
  verdict and the pc of the refusing instruction.

Files: `turbo/patches/0131-multipolicy.patch` (kernel_eligible, try_launch, the stub test), `turbo/files/include/vgpu/host_gpu_r34_multipol.hpp`
(rules), `turbo/files/src/runtime/host_gpu_r34_multipol.inc` (runtime), hooks in the r28 multi2 and r29 multi3 files, the default list
`host_gpu_r28_defaults.hpp`, unit test `test_turbo_multipol_r34`, step 19 of `run_host_gpu_multi_stub.sh`.

### The address check on real code

- First smoke on the rig with a flow-insensitive check: add_collective and verify_collective were refused (pc 0x110 / 0xc0) and all_reduce fell to
  1.05 GB/s. The compiler reuses R0/R5: loaded once, then reassigned from the index before they form an address. The flow-sensitive check admits
  them; the unit test `add_collective_from_pantheon_passes` carries the real sm_86 SASS, and a variant of it that loads the loop index is refused.
- p2p_thrasher: `verify_p2p_kernel` is refused (a call out of the section at pc 0x370: `CALL.ABS.NOINC` to `vprintf`, its failure message).
  That is a refusal on doubt: kept. `init_p2p_kernel` is admitted.
- Stub step 19 (stand-in driver): `bump` admitted on both devices; `bump_via`, which takes its address from a pointer it reads from device memory,
  refused (`why=an address computed from a value read from memory`, `peer_gated` counted, the launch stays in the simulator); with the switch off,
  with `_PEER=0` and with a peer's pointer as argument, nothing reaches a card. Every output equals the mode-off output.

## 3. Results (4x A10G)

Two builds of the branch were measured. `mp` (commit 782848c0 + the flow-sensitive check, MULTIPOLICY off by default) for the switch's own
variants: `ab-*`, `ergo/`, `mini/`. `mp2` (the branch head, MULTIPOLICY in the defaults) for the default change: `ab2-*`, `ergo2/`, `mini2/`,
`p2pchk/`, `gate-*`; it is commit be401d821's tree plus the unit-test fix of the next commit (rebuilt and rerun), and the head differs from it by one
comment line. `dfltmain` is origin/main's build (`base`) with its defaults. Two simulated A10Gs per program (`--gpu nvidia/a10g`); all_reduce
on cards 0,1 and CPUs 0-7, p2p_thrasher on cards 2,3 and CPUs 8-15, side by side; 10 s runs, 10% memory; Ergo on cards 2,3, CPUs 16-23. Runs of
one table alternate variant order every round.

### 3.1 The default change (build mp2: dflt = MULTIPOLICY on)

all_reduce (`ab2-ar/ab.txt`; GB/s, median (range) of 5 kept; verify = the program's own `--verify`):

| variant | GB/s | vs dfltmain | verify | card launches | card copies |
|---|---|---|---|---|---|
| native | 6.52 (6.52-6.52) | 2.09x | 5/5 | - | - |
| dfltmain (origin/main) | 3.12 (2.97-3.19) | 1.00x | 5/5 | 0 | - |
| d0 (DEFAULTS=0, control) | 3.08 (3.01-3.12) | 0.99x | 5/5 | 0 | - |
| mp0 (defaults, MULTIPOLICY=0) | 3.08 (3.05-3.10) | 0.99x | 5/5 | 0 | - |
| mp0b (A/A of mp0) | 3.10 (2.86-3.11) | 0.99x | 5/5 | 0 | - |
| **dflt** | **11.24 (11.23-11.38)** | **3.60x** | 5/5 | 1637 | 1636/1642 |
| dfltb (A/A of dflt) | 11.25 (11.23-11.37) | 3.61x | 5/5 | 1639 | 1638/1644 |
| m2tnc (trust, no cost test: the ceiling) | 11.46 (11.45-11.48) | 3.67x | 5/5 | 1689 | 1688/1688 |

Under dflt every kernel is admitted by the address check (5 safe, 0 refused), ~2450 launches are bought by the endpoint price, 3 by the rent, and
6-7 launches stay in the simulator (the first of each kernel, before the history has its time). That is 98% of the ceiling and 1.72x native.

p2p_thrasher (`ab2-p2p/ab.txt`):

| variant | GB/s | vs dflt | verify | card copies |
|---|---|---|---|---|
| dfltmain | 9.32 (9.21-9.40) | 1.05x | 5/5 | - |
| d0 | 8.85 (8.66-8.88) | 1.00x | 5/5 | - |
| mp0 | 8.86 (8.77-8.90) | 1.00x | 5/5 | - |
| mp0b | 8.87 (8.83-8.93) | 1.00x | 5/5 | - |
| dflt | 8.87 (8.77-9.00) | 1.00x | 5/5 | 0/350 |
| dfltb | 8.84 (8.82-8.98) | 1.00x | 5/5 | 0/350 |
| m2tnc | 12.07 (12.04-12.08) | 1.36x | 5/5 | 470/470 |

p2p_thrasher does not change with the switch: dflt, dfltb, mp0, mp0b and d0 are within 0.03 GB/s of each other. Its one init launch per device
is kept by the price before the rent can buy, so its copies stay in the simulator (0/350 card copies), and m2tnc's 1.36x is not reached (section 6).

**origin/main's build is 5% faster on p2p_thrasher here, also with the switch off.** This is a property of the build, not of the switch. Three
same-session checks, p2p_thrasher only, 2 warm + 5 kept (`p2pchk*`):

| check | cards | branch build, d0 | branch build, dflt | origin/main, dflt | origin/main vs branch dflt |
|---|---|---|---|---|---|
| p2pchk: mp2 (the head) | 2,3 | 9.18 (9.03-9.20) | 9.11 (9.04-9.18) | 9.60 (9.52-9.72) | 1.05x |
| p2pchk3: mp2 (the head) | 0,1 | 9.10 (8.57-9.24) | 9.11 (8.68-9.23) | 9.56 (9.07-9.72) | 1.05x |
| p2pchk2: mp (first build, switch off by default) | 2,3 | 9.57 (9.56-9.93) | 9.66 (9.57-10.13) | 9.08 (9.04-9.72) | 0.94x |

(p2pchk also ran mp0 on mp2: 9.21 (9.12-9.21).) The mp build is 6% *faster* than origin/main and the mp2 build 5% slower. mp and mp2 differ only
in code that does not run under DEFAULTS=0 (the address check's flow-sensitive pass, the (c) probe, the default list, unit tests), and d0 shows the
same gap as dflt. p2p_thrasher makes 2 launches and ~350 copies through the simulator, so its rate is the simulator's host copy loop; a +/-5%
swing between builds with the same copy code looks like code or data layout, not this patch's logic. That is a reading, not a proof: a build of
the head with 0131 removed was not timed.

Ergo split (real Ergo layers 4 and 5 over two simulated A10Gs, `ergo2/ergo.jsonl`; whole-program seconds, 5 kept after 2 warm; the chain check of
the program's own output against its bound, at 512 and 32768 tokens):

| variant | whole s | vs dflt | chain checks ok | MULTIPOLICY line |
|---|---|---|---|---|
| d0 | 16.04 (15.87-16.15) | 1.02x | 5/5 | - |
| mp0 | 16.00 (15.81-16.34) | 1.02x | 5/5 | - |
| dflt | 15.76 (15.70-15.84) | 1.00x | 5/5 | kernels=0, rent_kept 90-98, nothing bought |

Ergo makes no peer link and its launches the price keeps stay kept (the rent never reaches the push): no change beyond the spread. (dflt's 32768-token
output hash took 2 values over 5 runs; the first Ergo table shows the same under dflt with MULTIPOLICY off: turbo is not bit-exact, and the chain
check passes every run.)

Single card (`mini2/`; mini_ergo.py on card 0 alone, `VGPU_HOST_GPU_DEVICES=0`, CPUs 0-7, whole-run seconds, 5 kept after 2 warm; these
programs print no verify, rc 0 every run):

| variant | mini-B s | vs dflt | mini-h2048 s | vs dflt |
|---|---|---|---|---|
| base (origin/main) | 10.01 (9.80-11.44) | +3.1% | 6.95 (6.68-7.02) | -0.1% |
| d0 | 11.43 (11.24-11.56) | +17.7% | 7.32 (6.93-7.51) | +5.2% |
| mp0 | 9.84 (9.67-10.05) | +1.3% | 6.95 (6.70-7.07) | -0.1% |
| dflt | 9.71 (9.64-13.29) | 0 | 6.96 (6.94-6.99) | 0 |
| dflt2 (A/A) | 9.85 (9.68-10.13) | +1.4% | 6.96 (6.92-7.01) | -0.0% |

With one card the switch is on and does nothing: `host_gpu_multipolicy: kernels=0 ... rent_kept=0`, `host_gpu_multi2: asked=0`. Every difference
is inside the A/A pair's.

### 3.2 The switch's parts (build mp, `ab-*`, MULTIPOLICY=1 set by hand; the defaults then were without it)

| variant | all_reduce GB/s | p2p_thrasher GB/s |
|---|---|---|
| native | 6.52 (6.52-6.52) | - |
| d0 | 3.19 (3.13-3.23) | 9.80 (9.64-9.87) |
| dflt | 3.20 (3.16-3.24) | 9.74 (9.63-9.81) |
| dfltb (A/A) | 3.20 (3.17-3.29) | 9.66 (9.59-9.73) |
| mp | 11.23 (11.21-11.25) | 9.66 (9.29-9.75) |
| mpb (A/A) | 11.31 (11.23-11.37) | 9.70 (9.64-9.74) |
| mpnr (no rent) | 3.17 (3.08-3.24) | 9.69 (9.64-9.73) |
| mpnpr (no price) | 3.18 (3.12-3.22) | 9.64 (9.55-9.72) |
| mpnp (no address check) | 3.18 (3.11-3.19) | 9.72 (9.62-9.78) |
| mpm3 (+ MULTI3) | 11.26 (11.25-11.28) | 9.74 (9.63-9.81) |
| m2tnc | 11.46 (11.45-11.47) | 12.06 (12.05-12.08) |

Every run verify PASS (110/110). All three parts are needed for all_reduce: without the address check the peer link refuses every launch; without
the price or without the rent the cost test keeps them (`kept_cost` 284-291). Without the rent the price alone keeps every launch too (`kept_cost=284`); with it, 3 launches are bought by
the rent and then ~2450 by the price. My reading of those counts (not measured on its own): the price charges the whole working set as a push while
it is in the simulator, which does not pay; once the rent has bought a launch, its buffers are on the card, the next pushes are small, and they pay.

### 3.3 The (c) gate (`gate-*`, build mp2, MULTI3=1 on top of the defaults, 1 warm + 3 kept)

| variant | all_reduce GB/s | p2p_thrasher GB/s | (c) used |
|---|---|---|---|
| mp0 | 3.11 (3.09-3.12) | 8.87 (8.79-9.02) | - |
| mpm3 (MULTIPOLICY + MULTI3) | 11.24 (11.12-11.26) | 8.88 (8.85-8.90) | `c_allowed=0`, `no_p2p_sim=0` |

The probe per pair: host copy into an untouched 64 MiB buffer 1.72-1.79 GB/s, the driver's staged copy 11.91-11.96 GB/s, on both pairs, every
run: "copies stay 0082's", so (c) is never used on this rig, the outcome round 33 measured as the right one. The first version of the probe
(the host's second 16 MiB copy, cache-warm; build mp, `ab-*` mpm3) measured the host at 17.2-19.3 GB/s against the card's 11.3-11.4 and allowed
(c) on all_reduce's pair; that run was no slower (11.26 against mp's 11.23) because all_reduce's destinations are already on the cards, but it
was the wrong answer for the case (c) is for, so the probe was changed. The untouched-buffer rate includes the first-touch page faults, which a
simulator destination that was never written also pays; it may understate a host with pre-faulted memory, and then (c) is refused where it
might pay: a refusal on the safe side (0082's copy is right either way).

## 4. Proofs

- **140-file proof** (`scripts/r28-libs2/prove.sh`, no card: `VGPU_ENTERPRISE_NVIDIA_DEV=/nonexistent`): base against mp `files=140 different=0`
  (`prove.out`), and base against mp2 (the head, MULTIPOLICY a default) `files=140 different=0 rc_nonzero=0` (`prove2.out`).
- **Unit tests** (`scripts/r29-multi3/checks.sh mp2`): turbo list 133/133, host_gpu list 11/11 (`checks-mp2-unit.out`), with
  `test_turbo_multipol_r34` (11 cases) and `test_turbo_defaults_r28` (new case `round34_multipolicy_default`). The first checks run of mp2
  (`checks-mp2.out`) failed one case of `test_turbo_multipol_r34` that still expected the switch off by default; fixed, rebuilt, rerun.
- **Stub suites** (stand-in driver, `checks-mp2.out`): multi_stub (step 19 shows the refusals: `bump_via` refused with `peer_gated` counted),
  stub (step 90: the defaults, now with MULTIPOLICY), graph, alt, vmm, warm_exit, r28_libs2, r28_settle, r28_torchk, fusion: all rc=0 fails=0.
- **check.sh** (laptop, text only): the turbo layer reproduces public resolved, 615 files.

## 5. Recommendation

MULTIPOLICY is in the defaults on this branch: all_reduce 3.12 -> 11.24 GB/s (3.60x, 98% of the trust-and-no-cost-test ceiling, 1.72x native),
every verify passing, no change beyond the A/A spread on p2p_thrasher (within one build), the Ergo split and the single-card rows, the 140-file
proof unchanged. `VGPU_HOST_GPU_MULTIPOLICY=0` restores the old rule. Open before a release: the p2p_thrasher build gap above, and an NVLink pair.

## 6. Not tested

- NVLink / a real peer path: no p4d was up this round, so the (c) gate's other side (a pair with a peer path) and endpoint pricing over NVLink
  are unmeasured; 0127's check still guards the grant.
- AMD multi-card (the switch is in the NVIDIA runtime only).
- Programs whose kernels reach peer memory through pointers held in memory are refused by design; none of the measured programs does that, so the
  speed of such programs is unchanged, not improved.
- p2p_thrasher: its one init launch per device is kept by cost before the rent can buy (rent buys on the second kept launch), so its copies stay in
  the simulator and m2tnc's 1.36x is not reached. A copy-aware price (the copies a launch makes card to card) is the open lead.
- The 5% p2p_thrasher gap between origin/main's build and the head's, with the switch off: not explained by a timed build of the head without 0131.
- mini-B and mini-h2048 print no verify; only rc and time were compared.
- The (c) probe on a host where an untouched host buffer is fast (pre-faulted or huge pages): no such host here.
