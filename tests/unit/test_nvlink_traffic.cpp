// NVLink traffic counters (include/vgpu/nvlink_traffic.hpp, pantheonsim #787 step 3): the per-pair byte counts the
// publisher keeps, how a pair's copies are put on its links (evenly, the first B mod N links one byte more), which
// pairs carry NVLink traffic (the VGPU_TOPOLOGY file's, else the profile's), and the segment's version.
//
// The topology is passed as a parsed table, the form the NVML shim reads from VGPU_TOPOLOGY (topology::active()),
// so a test can use several layouts in one process.
#include "vgpu/nvlink_traffic.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

#include "vgpu/registry.hpp"
#include "vgpu/runtime/runtime.hpp"
#include "vtest.hpp"

using namespace vgpu;

namespace {
topology::Table table(const std::string& text) {
  topology::Table t;
  VCHECK_EQ(topology::parse(text, &t), std::string());
  return t;
}
// A copy of `bytes` from device a to device b, as the publisher counts it.
void copy(telemetry::Shared& s, uint32_t a, uint32_t b, uint64_t bytes) {
  s.devices[a].peer_tx_bytes[b] += bytes;
  s.devices[b].peer_rx_bytes[a] += bytes;
}
uint64_t tx(const telemetry::Shared& s, uint32_t dev, uint32_t link, const topology::Table* t) {
  return nvlink_traffic::link_bytes(s, dev, link, true, t);
}
uint64_t rx(const telemetry::Shared& s, uint32_t dev, uint32_t link, const topology::Table* t) {
  return nvlink_traffic::link_bytes(s, dev, link, false, t);
}
constexpr uint32_t kAll = nvlink_traffic::kAllLinks;
}  // namespace

// Without a file, two H100s are joined by the profile's 18 links (an HGX board). 1000 bytes over 18 links: 55 each
// and the 10 left over one byte more on the first ten, so the links add up to exactly 1000.
VTEST(a_profile_pair_spreads_a_copy_evenly_and_the_links_add_up) {
  telemetry::Shared s = telemetry::idle_snapshot(load_gpu("nvidia/h100"), 4);
  VCHECK_EQ(nvlink_traffic::pair_links(s, 0, 1, nullptr), 18u);
  copy(s, 0, 1, 1000);
  uint64_t sum = 0;
  for (uint32_t k = 0; k < 18; ++k) {
    VCHECK_EQ(tx(s, 0, k, nullptr), k < 10 ? 56ull : 55ull);
    VCHECK_EQ(rx(s, 1, k, nullptr), k < 10 ? 56ull : 55ull);
    sum += tx(s, 0, k, nullptr);
  }
  VCHECK_EQ(sum, 1000ull);
  VCHECK_EQ(tx(s, 0, kAll, nullptr), 1000ull);
  VCHECK_EQ(rx(s, 1, kAll, nullptr), 1000ull);
  // The direction matters, and a device that took no part sees nothing.
  VCHECK_EQ(rx(s, 0, kAll, nullptr), 0ull);
  VCHECK_EQ(tx(s, 1, kAll, nullptr), 0ull);
  VCHECK_EQ(tx(s, 2, kAll, nullptr), 0ull);
  VCHECK_EQ(rx(s, 3, kAll, nullptr), 0ull);
  // A link the card does not have carries nothing.
  VCHECK_EQ(tx(s, 0, 18, nullptr), 0ull);
}

// Two GPUs joined by `link 0 1 NV4`: the file says four links, whatever the profile's data sheet says.
VTEST(a_two_gpu_file_names_the_links_of_the_pair) {
  telemetry::Shared s = telemetry::idle_snapshot(load_gpu("nvidia/h100"), 2);
  const topology::Table t = table("link 0 1 NV4\n");
  VCHECK_EQ(nvlink_traffic::pair_links(s, 0, 1, &t), 4u);
  VCHECK_EQ(nvlink_traffic::pair_links(s, 1, 0, &t), 4u);
  copy(s, 0, 1, 10);   // 3, 3, 2, 2
  copy(s, 1, 0, 7);    // 2, 2, 2, 1
  const uint64_t want10[4] = {3, 3, 2, 2}, want7[4] = {2, 2, 2, 1};
  for (uint32_t k = 0; k < 4; ++k) {
    VCHECK_EQ(tx(s, 0, k, &t), want10[k]);
    VCHECK_EQ(rx(s, 1, k, &t), want10[k]);
    VCHECK_EQ(tx(s, 1, k, &t), want7[k]);
    VCHECK_EQ(rx(s, 0, k, &t), want7[k]);
  }
  VCHECK_EQ(tx(s, 0, 4, &t), 0ull);
  VCHECK_EQ(tx(s, 0, kAll, &t), 10ull);
  VCHECK_EQ(rx(s, 0, kAll, &t), 7ull);
  VCHECK_EQ(tx(s, 1, kAll, &t), 7ull);
  VCHECK_EQ(rx(s, 1, kAll, &t), 10ull);
}

// Four GPUs: an NV4 pair, a PCIe pair (not NVLink), an NV2 pair with its peer path taken away, an NV6 pair, and
// pairs the file does not list (the profile's 18 links).
VTEST(a_four_gpu_file_counts_only_the_pairs_that_carry_nvlink) {
  telemetry::Shared s = telemetry::idle_snapshot(load_gpu("nvidia/h100"), 4);
  const topology::Table t = table(
      "link 0 1 NV4\n"
      "link 0 2 PHB\n"
      "link 0 3 NV2 p2p=0\n"
      "link 2 3 NV6\n");
  VCHECK_EQ(nvlink_traffic::pair_links(s, 0, 1, &t), 4u);
  VCHECK_EQ(nvlink_traffic::pair_links(s, 0, 2, &t), 0u);   // PCIe
  VCHECK_EQ(nvlink_traffic::pair_links(s, 0, 3, &t), 0u);   // no peer path
  VCHECK_EQ(nvlink_traffic::pair_links(s, 2, 3, &t), 6u);
  VCHECK_EQ(nvlink_traffic::pair_links(s, 1, 2, &t), 18u);  // not listed: the profile's
  VCHECK_EQ(nvlink_traffic::pair_links(s, 1, 1, &t), 0u);   // not a pair
  VCHECK_EQ(nvlink_traffic::pair_links(s, 0, 9, &t), 0u);   // no such device
  copy(s, 0, 1, 100);   // 25 on each of 4 links
  copy(s, 0, 2, 50);    // PCIe: nothing
  copy(s, 0, 3, 60);    // blocked: nothing
  copy(s, 1, 2, 200);   // 18 links: 11 each and two with one more
  copy(s, 2, 3, 30);    // 5 on each of 6 links
  VCHECK_EQ(tx(s, 0, kAll, &t), 100ull);
  for (uint32_t k = 0; k < 4; ++k) VCHECK_EQ(tx(s, 0, k, &t), 25ull);
  VCHECK_EQ(tx(s, 1, kAll, &t), 200ull);
  VCHECK_EQ(rx(s, 1, kAll, &t), 100ull);
  VCHECK_EQ(tx(s, 1, 0, &t), 12ull);
  VCHECK_EQ(tx(s, 1, 1, &t), 12ull);
  VCHECK_EQ(tx(s, 1, 2, &t), 11ull);
  VCHECK_EQ(tx(s, 1, 17, &t), 11ull);
  VCHECK_EQ(tx(s, 2, kAll, &t), 30ull);
  VCHECK_EQ(rx(s, 2, kAll, &t), 200ull);
  for (uint32_t k = 0; k < 6; ++k) VCHECK_EQ(tx(s, 2, k, &t), 5ull);
  VCHECK_EQ(tx(s, 2, 6, &t), 0ull);
  VCHECK_EQ(rx(s, 3, kAll, &t), 30ull);   // only the NV6 pair's copy; the blocked pair's 60 bytes are not here
  // Each device's links add up to its total.
  for (uint32_t dev = 0; dev < 4; ++dev) {
    uint64_t sum_tx = 0, sum_rx = 0;
    for (uint32_t k = 0; k < 18; ++k) {
      sum_tx += tx(s, dev, k, &t);
      sum_rx += rx(s, dev, k, &t);
    }
    VCHECK_EQ(sum_tx, tx(s, dev, kAll, &t));
    VCHECK_EQ(sum_rx, rx(s, dev, kAll, &t));
  }
}

// A card whose profile has no NVLinks (the PCIe H100) carries none, with or without a file that names a pair.
VTEST(a_profile_without_nvlinks_has_no_nvlink_traffic) {
  telemetry::Shared s = telemetry::idle_snapshot(load_gpu("nvidia/h100-pcie"), 2);
  copy(s, 0, 1, 4096);
  VCHECK_EQ(nvlink_traffic::pair_links(s, 0, 1, nullptr), 0u);
  VCHECK_EQ(tx(s, 0, kAll, nullptr), 0ull);
  VCHECK_EQ(rx(s, 1, 0, nullptr), 0ull);
  const topology::Table pcie = table("link 0 1 PIX\n");
  VCHECK_EQ(tx(s, 0, kAll, &pcie), 0ull);
}

// The publisher counts each peer copy once for each side, by the other device's machine ordinal, and the counts
// reach a reader of the segment.
VTEST(the_publisher_counts_a_peer_copy_for_both_devices) {
  const std::string dir = "/tmp/vgpu-telemetry-test-nvlink-" + std::to_string(getpid()) + ".d";
  setenv("VGPU_TELEMETRY_PATH", dir.c_str(), 1);
  {
    runtime::Runtime rt(load_gpu("nvidia/h100"), 3);
    rt.device(0).note_peer_copy(2, 4096);
    rt.device(0).note_peer_copy(2, 4096);
    rt.device(1).note_peer_copy(0, 100);
    rt.device(0).note_peer_copy(0, 5);    // a device is not its own peer: ignored
    rt.device(0).note_peer_copy(1, 0);    // nothing copied: ignored
    rt.device(0).note_peer_copy(7, 9);    // no such device: ignored
    telemetry::Shared snap{};
    VCHECK(telemetry::read_snapshot(&snap, dir));
    VCHECK_EQ(snap.devices[0].peer_tx_bytes[2], 8192ull);
    VCHECK_EQ(snap.devices[2].peer_rx_bytes[0], 8192ull);
    VCHECK_EQ(snap.devices[1].peer_tx_bytes[0], 100ull);
    VCHECK_EQ(snap.devices[0].peer_rx_bytes[1], 100ull);
    VCHECK_EQ(snap.devices[0].peer_tx_bytes[0], 0ull);
    VCHECK_EQ(snap.devices[0].peer_tx_bytes[1], 0ull);
    VCHECK_EQ(snap.devices[2].peer_tx_bytes[0], 0ull);
    // And on to the links: 8192 over 18 links of the profile.
    VCHECK_EQ(nvlink_traffic::link_bytes(snap, 0, kAll, true, nullptr), 8192ull);
    VCHECK_EQ(nvlink_traffic::link_bytes(snap, 2, kAll, false, nullptr), 8192ull);
  }
  ::rmdir(dir.c_str());
  unsetenv("VGPU_TELEMETRY_PATH");
}

// The counters changed the segment's layout, so its version is 8, and a reader takes no segment of another version
// (an older build's, left in the directory, is not read as this layout).
VTEST(the_segment_version_is_eight_and_another_version_is_refused) {
  VCHECK_EQ(telemetry::kVersion, 8u);
  const std::string dir = "/tmp/vgpu-telemetry-test-nvlink-ver-" + std::to_string(getpid()) + ".d";
  VCHECK_EQ(::mkdir(dir.c_str(), 0700), 0);
  const std::string file = dir + "/pub-1-0";
  auto write_segment = [&](uint32_t version) {
    telemetry::Shared* s = new telemetry::Shared();
    std::memset(s, 0, sizeof *s);
    s->magic = telemetry::kMagic;
    s->version = version;
    s->device_count = 1;
    s->writer_pid = 0;   // no process to check for
    std::ofstream f(file, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(s), sizeof *s);
    delete s;
  };
  telemetry::Shared snap{};
  write_segment(7);
  VCHECK(!telemetry::read_snapshot(&snap, dir));
  write_segment(telemetry::kVersion);
  VCHECK(telemetry::read_snapshot(&snap, dir));
  VCHECK_EQ(snap.device_count, 1u);
  ::unlink(file.c_str());
  ::rmdir(dir.c_str());
}

VTEST_MAIN
