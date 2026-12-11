# NVLink traffic counters: what is left of #787 and the choices it needs

Status on main: steps 1 and 2 of the plan in pantheonsim #787 are done. The per-run topology is the `VGPU_TOPOLOGY` file
(docs/telemetry.md, "Topology file"), so the question of profile or per-run option is settled by the code. What remains is
step 3 (counting traffic), step 4 (NCCL answers per topology) and step 5 (calibration on a card machine).

## Step 3: per-link TX/RX bytes

Today NVML fields 138-141 (NVLink throughput, per-link raw and data) are NOT_SUPPORTED and nothing counts a copy per link.
Counting is software-only and needs no NVLink machine, but it touches three places that must change together, so it is a
change to land with a card-free test and a CI run, not a drive-by:

1. Where to count. Peer copies (`cudaMemcpyPeer*`, `cuMemcpyPeer*`, `cudaMemcpy3DPeer*`) go through one path each and are
   cheap to count. Peer kernel accesses resolve in `MemoryManager::resolve` (src/core/memory.cpp, the peer-window branch):
   counting there puts an atomic add on the access path of every peer load, store and atomic, and must not change a result
   or a trace (same-bits and trace digests are tests). Count per kernel launch, not per access: a launch that touched a peer
   window adds the bytes the resolver saw, summed per thread block and flushed once.
2. Where to keep them. `DeviceSample` is a POD in a cross-process seqlock segment (include/vgpu/telemetry.hpp, kVersion 7).
   A per-pair table needs a version bump (8) and a fixed array of `kMaxDevices` x `kMaxDevices` TX and RX counters, which is
   2 x 256 x 8 bytes; readers of version 7 are rejected today, so nvidia-smi and DCGM of an older build keep working only if
   the bump is made with the usual version check.
3. How NVML reads them. The fields are in KiB (138/139, deprecated) and in raw and data units per link (140/141 and the
   `NVML_FI_DEV_NVLINK_THROUGHPUT_*` family). A copy over a pair that `VGPU_TOPOLOGY` joins with N links is spread over those
   N links; a pair that is not NVLink adds nothing (it goes over PCIe, which is a different counter).

Choices that are the owner's, not derivable from the code:

- Spread rule. Real hardware balances a copy across links by address hash, not evenly. An even spread is exact in total and
  wrong per link; there is no rule to copy. Recommendation: even spread, labelled `modelled` in the provenance, and the
  per-link figures are not asserted equal to a card.
- Data versus raw. The raw field includes protocol overhead (header flits). Without a p4d/p5 measurement the overhead is
  unknown; recommendation: report raw equal to data until calibrated, and say so.
- Peer kernel accesses: count them, or leave the kernel side at zero and say so. Counting changes the access path; leaving
  it is a documented gap that makes a copy-heavy workload right and a kernel-peer workload read zero.

## Steps 4 and 5

NCCL algorithm and NVLS answers per topology and the nvidia-smi calibration need either a design decision (what NCCL
reports when the topology file names an NVSwitch) or a card (one p4d.24xlarge for A100, one p5.48xlarge for H100, which needs
the whole 192-vCPU P quota in us-east-1). Neither is started.
