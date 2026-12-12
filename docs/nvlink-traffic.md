# NVLink traffic counters (#787): what is done and what is left

Status on main: steps 1, 2 and 3 of the plan in pantheonsim #787 are done. The per-run topology is the `VGPU_TOPOLOGY` file
(docs/telemetry.md, "Topology file"), so the question of profile or per-run option is settled by the code. What remains is
step 4 (NCCL answers per topology) and step 5 (calibration on a card machine).

## Step 3: per-link TX/RX bytes (done)

NVML fields 138-141 (`NVLINK_THROUGHPUT_DATA_TX/RX`, `RAW_TX/RX`) now answer, in KiB, from counts the publisher keeps.
The three places that change together:

1. Where it counts. Every peer copy goes through a call that knows both devices: `cudaMemcpyPeer*` (and so
   `cudaMemcpy3DPeer*`, row by row), a device-to-device `cudaMemcpy` / `cudaMemcpyAsync` between two devices, and
   `cuMemcpyDtoD*` / `cuMemcpyPeer*` of the driver API. It counts when peer access is enabled between the two devices
   (a copy without it goes through the host and is PCIe traffic). The access path (`MemoryManager::resolve`) is untouched.
2. Where it is kept. `DeviceSample::peer_tx_bytes[kMaxDevices]` and `peer_rx_bytes[kMaxDevices]`, the bytes this device sent
   to and received from each other device; `telemetry::kVersion` is 8, and a reader takes no segment of another version.
   Readers merge several publishers by summing.
3. How NVML reads it. `include/vgpu/nvlink_traffic.hpp`: a pair's copies are NVLink traffic when the `VGPU_TOPOLOGY` file
   joins the pair with `NV<n>` (else both profiles' link count) and the pair has a peer path (`p2p=0` takes it away); a
   pair of N links carries B bytes as B / N on each link, the first (B mod N) links one byte more. `scopeId` is the link,
   `UINT_MAX` the total; a link the card does not have is `INVALID_ARGUMENT`; a card without NVLinks is NOT_SUPPORTED.

The owner's choices of the first version of this note, taken as recommended and labelled in the data:

- Spread rule: even, so the sum over links is exact and one link's figure is `modelled`, not a card's (a real card spreads
  by address hash).
- Data versus raw: RAW equals DATA until a card run measures the overhead.
- Peer kernel accesses: not counted. A copy-heavy workload reads right; a workload whose kernels read a peer's memory
  reads zero for that traffic. Counting needs a per-launch tally from the resolver that must not change a result or a trace
  (same-bits and trace digests are tests); it is a separate change.

Tested by `test_nvlink_traffic` (the spread, a two- and a four-GPU table, the PCIe, blocked and unlisted pairs, the
publisher, the segment version) and by `nvml_topology` (a 12 MiB peer copy over an NV12 pair read back through NVML).

Not counted: kernel loads, stores and atomics through a peer pointer; the driver's 2D and 3D peer copies
(`cuMemcpy3DPeer` goes through `cuMemcpy3D`).

## Steps 4 and 5

NCCL algorithm and NVLS answers per topology and the nvidia-smi calibration need either a design decision (what NCCL
reports when the topology file names an NVSwitch) or a card (one p4d.24xlarge for A100, one p5.48xlarge for H100, which needs
the whole 192-vCPU P quota in us-east-1). Neither is started.
