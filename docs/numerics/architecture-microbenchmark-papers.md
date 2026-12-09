# Architecture facts from five microbenchmark papers (read 2026-12-08)

Which facts of these papers bear on a functional simulator, what our profiles say of them, and what changed. Words as in
[architecture-papers.md](architecture-papers.md): **measured** (a card of ours printed it), **published** (a paper or vendor document says it),
**inferred**, **unknown**. Every value here is **published** by the paper named; none was run by us. The pins are in
[`tests/lint/check_paper_arch_facts.py`](../../tests/lint/check_paper_arch_facts.py) (CI: `lint_paper_arch_facts`).

Papers: **BW** Jarmusch, Graddon, Chandrasekaran, arXiv 2507.10789 (RTX 5080 GB203 against H100 PCIe); **HOP** Luo et al., arXiv 2501.12084 (A100 PCIe,
RTX 4090, **H800** PCIe: the H100 PCIe die, 114 SMs, not a card named H100); **MOD** Jarmusch and Chandrasekaran, arXiv 2605.04178 (B200, MI300A);
**UPM** Wahlgren et al., arXiv 2508.12743 (MI300A); **GB** Graddon, Jarmusch, Chandrasekaran, arXiv 2610.20354 (GB200, GH200, GB10).

## Agree (pinned, no change)

| Fact | Paper | Profile |
|---|---|---|
| H100 PCIe: 114 SMs, L2 50 MB in two partitions, 5120-bit bus, 1755 / 1593 MHz | HOP table 2, BW table II | `h100-pcie`: same |
| Hopper: 256 KB register file, 228 KB shared memory per SM (unified with 256 KB L1), about 227 KB dynamic opt-in, 48 KB static | BW tables I, II, section V | 65536 registers, 233472, 232448, 49152 |
| Hopper's largest cluster is 16 blocks | HOP section 7.1 | `max_nonportable_cluster`: 16 for cc 9 and up |
| GB203 (sm_120): 256 KB register file, 128 KB L1+shared per SM, about 99 KB dynamic opt-in, 48 KB static | BW tables I, II, section V | `rtx5090`, `rtx-pro-6000`, `gb10`: 65536, 102400 per SM, 101376 opt-in, 49152 |
| Tensor Memory is 256 KB per SM | MOD table II | `TensorMemory`: 128 lanes x 512 columns x 4 B |
| GH200 CUDA-visible memory 97,871 MiB | GB table I | `gh200-480gb` `framebuffer_mb` 97871 |
| MI300A: 6 XCDs x 38 CUs, 4 MB L2 per XCD, 256 MiB Infinity Cache, 128 GiB HBM3, 64 KB LDS, wave of 64 | UPM figure 1, section 2; MOD table II | the MI300X profile has the same die (4 MB L2 per XCD, 64 KB LDS, wave 64); no MI300A profile exists |

## Changed

| File | Value | Was | Now | Source |
|---|---|---|---|---|
| `nvidia/profiles/gb200.yaml` | `telemetry.framebuffer_mb` | 190464 (186 x 1024, derived) | 189471 | GB table I: "CUDA-visible GPU memory 189,471 MiB/GPU" on a GB200, driver 580.178.04, CUDA 13.2.78 |
| `nvidia/profiles/gb200.yaml` | `vram_bytes` | 199715979264 | 198674743296 (189471 MiB, an upper bound as for the B200) | same |

The reading "CUDA-visible = nvidia-smi total" rests on the GH200 column of the same table (97,871 MiB), which is the framebuffer our GH200 profile carries
from 302 benchmark runs. `totalGlobalMem` is smaller by the driver's reserve, so `vram_bytes` stays an upper bound. Not measured by us.

## Conflicts (the profile keeps its value)

| Fact | Paper | Profile and why it stays |
|---|---|---|
| B200 SM count | MOD table II: 176 ("datasheet"). Its own figure draws no count; the GB100 die has 160 SMs | 148: NVIDIA's shipping B200 (a card's own `multiProcessorCount`). The paper's 176 is not a number any NVIDIA document gives |
| B200 L2 | MOD table II: 64 MB | 126 MiB (NVIDIA's Blackwell Tuning Guide: 126 MB for the two-die part). 64 MB is GB203's (below) |
| GB203 L2 | BW table II: 65 MB (one partition); the card has 64 MB | no GB203 profile |
| MI300A CU count | MOD table II and text: 304 CUs (and "38 per XCD x 8 XCDs"); UPM: six XCDs of 38 | 228 (6 x 38) is right for MI300A; 304 is the MI300X (our `mi300x` profile has 304). MOD's own figure 2 draws six XCDs |
| MI300A "L2 = 256 MB" | MOD says "256 MB L2 (Infinity Cache)" | the 256 MiB is the Infinity Cache; `l2_cache_bytes` is HIP's per-XCD 4 MB (`mi300x`) |

## Needs a card or a decision (not changed)

* **RTX 5080 (GB203)** and **MI300A** have no profile. BW and UPM give no value a profile needs beyond what is above (BW gives no SM count; 84 and 64 MB
  come from NVIDIA's public sheets, the PCI id from the kernel-module name table). A profile adds the counts in `docs/status.md`, the per-profile
  docs and the website, so it is left to a separate change that can run the full test set. An MI300A profile would be `gfx942` with 228 CUs, 128 GiB,
  4 MB L2, 64 KB LDS, `unverified`, XNACK on or off to be chosen: UPM section 2 shows both modes.
* **Unified-memory attributes on Grace parts** (`pageableMemoryAccess`, `pageableMemoryAccessUsesHostPageTables`, `hostNativeAtomicSupported`,
  `directManagedMemAccessFromHost`): `nvidia/src/device_attributes.cpp` returns 0 for pageable access on every profile. A real GH200 and GB200 report 1
  (GB: coherent NVLink-C2C, system-allocated memory reachable from a kernel). GB does not print the attributes, only bandwidths, so nothing here is
  evidence; it needs a Grace card's `deviceQuery`, and the simulator to serve a kernel's access to a `malloc` pointer first.
* `cudaDeviceProp.l2CacheSize` of a GB203 and a B200 read from a card (the 126 MiB is documented, not read).
* GB10's CUDA-visible memory (GB calls it "Shared LPDDR5X") is not quantified by the paper.

## Out of scope: timing (the simulator has no timing model)

Cache and shared-memory latencies (L1 30-40 cycles, L2 358 on GB203, 264-502 on Hopper's two partitions), instruction latency and throughput tables
(FP32/INT32/FP64, mma and wgmma, FP4/FP6/FP8), TMA copy latency (420 cycles) and throughput, `tcgen05.mma` latency (11-14 cycles), TMEM bandwidth (16 / 8 TB/s),
distributed shared memory latency (181-213 cycles) and throughput (3.28 TB/s), HBM, L2, Infinity Cache and NVLink-C2C bandwidths (4.6 TB/s on GB200),
page-fault, migration and prefetch costs, bank-conflict latency, power and energy, the model errors (1.31 % on B200, 0.09 % on MI300A). None is implemented.
The sector (32 B) and line (128 B) sizes are not stated by these papers.
