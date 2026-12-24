# NVLink traffic counters (#787): what is done and what is left

Status on main: steps 1 to 4 of the plan in pantheonsim #787 are done. The per-run topology is the `VGPU_TOPOLOGY` file
(docs/telemetry.md, "Topology file"), so the question of profile or per-run option is settled by the code. Step 5
(calibration) is done for directly wired GPUs, on an 8 x V100 machine; an NVSwitch machine is what remains.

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

- Spread rule: even. Confirmed on NVLink 2 (step 5).
- Data versus raw: RAW equals DATA until a card run measures the overhead. NVLink 2 has no raw counters.
- Peer kernel accesses: COUNTED (the owner's decision of 2026-12-14, below).

Tested by `test_nvlink_traffic` (the spread, a two- and a four-GPU table, the PCIe, blocked and unlisted pairs, the
publisher, the segment version) and by `nvml_topology` (a 12 MiB peer copy over an NV12 pair read back through NVML).

Not counted: the driver's 2D and 3D peer copies (`cuMemcpy3DPeer` goes through `cuMemcpy3D`) and bulk-copy instructions of a kernel
wider than 16 bytes (cp.async.bulk, TMA).

### Kernel accesses through a peer pointer (counted)

A kernel's loads, stores and atomics through a pointer into another device's memory are NVLink traffic in the same counters,
spread over the links by the same rule (B bytes over N links, B / N each, the first B mod N links one byte more; the sum is exact).
A load moves its bytes from the owner to the kernel's device (owner TX, kernel device RX), a store the other way, and an atomic sends
its operand and gets the old value back: 4 bytes out and 4 back for a 32-bit add or exchange, 4 and 0 for RED (the kernel drops the
result), 8 and 4 for a compare-and-swap, stored or not (measured, step 5).

How, and what it costs. The resolver's own path is untouched: `MemoryManager::resolve_scalar` and `resolve_bulk` call
`note_peer_access` only after they missed the thread's memory of this device's own allocations, which is the only way a peer's
address gets there. `note_peer_access` returns at once for an address in the device's own window, so a program without peer
access adds one compare to a path that was already the slow one; with peer access, a relaxed atomic add per access in a per-window
tally. `runtime::Device::launch` hands the tally to telemetry in a destructor when the launch ends (one relaxed load when no kernel
touched a peer). No result, trace or digest depends on it; the launch cache already refuses a launch on a peer-linked device.
Measured cost: see the PR (bench A/B on one machine). Tested by `test_nvlink_traffic` (a kernel that loads, stores and adds
atomically through peer pointers on four and on two devices, with topology files) and by `nvml_topology` (a PTX kernel through the
driver API, read back through NVML).

## Step 4: what NCCL says under a topology (decided, tested)

The question was what NCCL reports when the topology file names an NVSwitch. The answer is that its capability answers do
not follow the file, and that is the truthful one. `VGPU_TOPOLOGY` says what the machine has (NVML, `nvidia-smi topo -m`,
peer access); NCCL's answers (`ncclCommQueryProperties`, the algorithms a forced `algSelection` can name) say what this
library's transport can give a program. That transport is a directory of files between ranks (nvidia/docs/libraries.md,
"NCCL: a file-backed transport"). It has no peer mappings, so there is no device API, no multimem, no host RMA, and one
LSA team, whatever fabric the file describes; a program that checks `ncclCommQueryProperties` first, as the API intends,
takes its fallback. NVLS and NVLSTree are likewise unavailable: both need multicast memory objects. Reporting `multimemSupport`
for an NVSwitch file would promise a pointer `ncclDevCommCreate` cannot give.

`e2e_nccl_comm_ops_nvswitch_4` runs the whole `nccl_comm_ops` program on four H100s that the file joins pairwise by NV18
behind `fabric nvswitch`, and additionally asserts (`NCCL_EXPECT_FILE_TRANSPORT=1`) that the properties still say no multimem,
no device API, no host RMA and one LSA team. The forced-NVLS refusals in the same program run under it too.

What is not modelled, because there is nothing here to measure it against: which algorithm and how many channels a real NCCL
would pick for a collective on a given topology (ring or tree, NVLS), the NCCL_DEBUG topology and graph printout, and the
collectives' bandwidth. The transport computes every collective one way, so none of these can change a result; they could
only change a log line or a timing, and the simulator is functional-only.

## Step 5: calibration

### Directly wired GPUs (done, 2026-12-23)

One AWS p3dn.24xlarge: eight V100 SXM2 32 GB, driver 550.163.01, NVML fields 138-141 read before and after known traffic.

| What ran | What the counters added |
|---|---|
| peer copy of 1 KiB to 4 GiB over a one-link pair | exactly the bytes, TX on the source, RX on the destination |
| the same over a two-link pair | exactly half on each link |
| the same between GPUs with no link (`cudaDeviceCanAccessPeer` 0) | nothing |
| kernel load, store of consecutive words | exactly the bytes, load owner to kernel, store the other way |
| atomicAdd whose result is unused (add, max, float add) | 4 bytes out, 0 back |
| atomicAdd, atomicExch with the result; the 64-bit add | 4 and 4; 8 and 8 |
| atomicCAS | 8 out, 4 back |
| the same words again, 4 and 64 times (volatile) | every pass counted: a peer's words are not cached |
| fields 140 and 141 (raw) | NOT_SUPPORTED; `nvidia-smi nvlink -gt r` prints N/A |

A warp's sparse accesses move whole pieces, not single words. Per 4-byte access, by the distance between the lanes' words:

| Distance (bytes) | 4 | 8 | 16 | 32 | 64 | 128 and 256 |
|---|---|---|---|---|---|---|
| load | 4 | 8 | 16 | 32 | 48 | 32 |
| store, add | 4 | 8 | 16 | 32 | 48 | 16 |
| compare-and-swap, out / back | 8 / 4 | 16 / 8 | 32 / 16 | 64 / 32 | 32 / 16 | 32 / 16 |

The simulator counts each access's own bytes, so it agrees with the first column and is low for the others. Not modelled: it needs the
warp's addresses together where the count is made one lane at a time.

Each pair has its own links on that board (GPU 0: link 0 to GPU 1, 1 and 5 to GPU 3, 2 and 4 to GPU 4, 3 to GPU 2). The simulator also
gives each pair its own, numbered in the order of the peers.

### An NVSwitch machine (left)

Needs one p4d.24xlarge (A100) or p5.48xlarge (H100): the raw-over-data overhead, the spread over 12 or 18 links behind a switch,
what `ncclCommQueryProperties` reports for `multimemSupport` and `nLsaTeams` there, and whether forcing `nvls` succeeds. None of it is
known here, so none of it is guessed. (p4d.24xlarge had no capacity in us-east-1 on 2026-12-23.)
