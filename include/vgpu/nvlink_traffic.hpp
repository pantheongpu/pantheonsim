// NVLink traffic of a machine, per device and per link (pantheonsim #787, step 3): what NVML fields 138-141
// (NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX / DATA_RX / RAW_TX / RAW_RX) answer.
//
// What is counted. The publisher counts the bytes of every peer copy (a copy between two devices with peer access
// enabled between them: cudaMemcpyPeer*, cudaMemcpy and cudaMemcpyAsync of device memory of two devices, cuMemcpyPeer*
// and cuMemcpyDtoD* between two devices) in DeviceSample::peer_tx_bytes / peer_rx_bytes, by pair of devices. Those are
// real counts of the bytes copied. A pair's copies are NVLink traffic when the pair is joined by NVLink: by a
// `link a b NV<n>` line of the VGPU_TOPOLOGY file, else by both devices' profile naming the same NVLink count (the
// default of vgpu::telemetry::nvlink_pair_links), and peer access is not taken away from the pair (`p2p=0`).
//
// How they are put on links. A pair of N links carries a copy of B bytes as B / N bytes on each of its links, the
// first (B mod N) links one byte more. An 8 x V100 SXM2 machine
// (NVLink 2) does the same: copies and kernel accesses of 1 KiB to 1 GiB over a two-link pair put exactly half on each link
// (docs/design/nvlink-traffic.md). Two H100s behind an NVSwitch spread a copy over their 18 links evenly to within 0.1 %.
// Which links are a pair's. Where the VGPU_TOPOLOGY file joins GPUs directly and a device's pairs fit on its links together, each
// pair has links of its own (first_link), as on that machine; which number a pair gets is the board's wiring, so here they are
// given in the order of the peers. Behind an NVSwitch, or without a file, every pair uses the device's links from link 0 on.
//
// RAW is DATA from NVLink 3 on. A real card's raw counters include protocol overhead: on an H100 6 % over DATA for a copy and 13 to
// 26 % for kernel accesses, with traffic in the other direction too (docs/design/nvlink-traffic.md). The ratio depends on what
// moved the bytes, which is not kept apart here, so the raw figures are the data figures. NVLink 2 has no raw
// counters: a V100 answers NOT_SUPPORTED (has_raw).
//
// Kernel accesses. A kernel's load, store or atomic through a pointer into another device's memory (peer access enabled, or
// a cuMemSetAccess grant) is counted when the kernel's launch ends (runtime::Device::flush_peer_access, from the resolver's
// count in MemoryManager::take_peer_access): a load moves its bytes from the owner to the kernel's device, a store the other
// way, and an atomic sends its operand (a compare-and-swap both of them) and gets its old value back unless the kernel drops it
// (RED). Then they are spread as the copies are. Each access counts its own bytes, which is what the card counts for a warp that
// touches consecutive words; a card moves whole 16- or 32-byte pieces for a sparse one, which is not modelled.
// Counted: scalar accesses and 16-byte vector accesses. Not counted: a bulk-copy instruction wider than 16 bytes (cp.async.bulk,
// TMA), which reaches memory through the host-side path.
//
// Not counted: 2D and 3D peer copies of the driver API (cuMemcpy3DPeer goes through cuMemcpy3D); copies through the host (peer
// access not enabled), which are PCIe traffic. A pair that is not NVLink adds nothing here.
#pragma once

#include <cstdint>

#include "vgpu/telemetry.hpp"
#include "vgpu/topology.hpp"

namespace vgpu::nvlink_traffic {

// The scopeId NVML takes for the total over all links.
inline constexpr uint32_t kAllLinks = 0xFFFFFFFFu;

// The NVLinks that carry traffic between devices a and b of `s`: 0 when the pair has none or no peer path. `table` is
// the VGPU_TOPOLOGY file's table (topology::active()), nullptr for none.
inline uint32_t pair_links(const telemetry::Shared& s, uint32_t a, uint32_t b, const topology::Table* table) {
  if (a == b || a >= s.device_count || b >= s.device_count || a >= telemetry::kMaxDevices || b >= telemetry::kMaxDevices) return 0;
  const telemetry::DeviceSample& da = s.devices[a];
  const telemetry::DeviceSample& db = s.devices[b];
  const topology::Link* link = nullptr;
  if (table) {
    const auto it = table->links.find({a < b ? a : b, a < b ? b : a});
    if (it != table->links.end()) link = &it->second;
  }
  if (!da.peer_access || !db.peer_access || (link && link->no_p2p)) return 0;
  if (link) return link->kind == topology::Kind::Nv ? link->nvlinks : 0;
  return telemetry::nvlink_pair_links(da, db);
}

// Whether a card with this NVLink generation has the raw counters.
inline bool has_raw(const telemetry::DeviceSample& d) { return d.nvlink_version >= 3; }

// The first of the links of `dev` that go to `peer`: after those of the lower-numbered peers where the file wires GPUs directly
// and the device's pairs fit on its links, else 0.
inline uint32_t first_link(const telemetry::Shared& s, uint32_t dev, uint32_t peer, const topology::Table* table) {
  if (!table || table->nvswitch) return 0;
  uint32_t before = 0, all = 0;
  for (uint32_t p = 0; p < s.device_count && p < telemetry::kMaxDevices; ++p) {
    const uint32_t n = pair_links(s, dev, p, table);
    if (p < peer) before += n;
    all += n;
  }
  return all <= s.devices[dev].nvlink_count ? before : 0;
}

// Bytes device `dev` sent (tx) or received (!tx) over its link `link`, or over all of them (kAllLinks), in bytes.
inline uint64_t link_bytes(const telemetry::Shared& s, uint32_t dev, uint32_t link, bool tx, const topology::Table* table) {
  if (dev >= s.device_count || dev >= telemetry::kMaxDevices) return 0;
  uint64_t sum = 0;
  for (uint32_t p = 0; p < s.device_count && p < telemetry::kMaxDevices; ++p) {
    const uint32_t n = pair_links(s, dev, p, table);
    if (n == 0) continue;
    const uint64_t total = tx ? s.devices[dev].peer_tx_bytes[p] : s.devices[dev].peer_rx_bytes[p];
    if (link == kAllLinks) {
      sum += total;
      continue;
    }
    const uint32_t first = first_link(s, dev, p, table);
    if (link >= first && link - first < n) sum += total / n + (link - first < total % n ? 1 : 0);
  }
  return sum;
}

}  // namespace vgpu::nvlink_traffic
