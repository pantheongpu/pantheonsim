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
#include <vector>

#include "vgpu/exec/launch.hpp"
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

// ---- kernel accesses through a peer pointer (pantheonsim #787, the owner's decision of 2026-12-14: count them) ----
//
// A kernel on device 0 loads from device 1's memory, stores to device 2's (or device 1's), and adds atomically to device 3's
// (an atomic sends its operand and gets the old value back), and loads and stores its own memory too. 32 threads of 4 bytes: 128 bytes each.
// What the kernel moves is counted as the peer copies are: a load moves bytes from the owner to the kernel's device, a store the
// other way, and the links spread them by the same rule.
namespace {
const char* kPeerPtx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry peer_k(.param .u64 src, .param .u64 dst, .param .u64 ctr, .param .u64 own)
{
  .reg .b32 %r<8>;
  .reg .b64 %rd<12>;
  ld.param.u64 %rd1, [src];
  ld.param.u64 %rd2, [dst];
  ld.param.u64 %rd3, [ctr];
  ld.param.u64 %rd4, [own];
  mov.u32 %r1, %tid.x;
  mul.wide.u32 %rd5, %r1, 4;
  add.u64 %rd6, %rd1, %rd5;
  add.u64 %rd7, %rd2, %rd5;
  add.u64 %rd8, %rd4, %rd5;
  ld.global.u32 %r2, [%rd6];
  st.global.u32 [%rd7], %r2;
  atom.global.add.u32 %r3, [%rd3], 1;
  ld.global.u32 %r4, [%rd8];
  st.global.u32 [%rd8], %r4;
  ret;
}
)";

std::vector<uint8_t> u64_arg(uint64_t v) {
  std::vector<uint8_t> b(8);
  std::memcpy(b.data(), &v, 8);
  return b;
}

struct PeerRun {
  std::string dir;
  explicit PeerRun(const char* tag) : dir(std::string("/tmp/vgpu-telemetry-test-nvlink-") + tag + "-" + std::to_string(getpid()) + ".d") {
    setenv("VGPU_TELEMETRY_PATH", dir.c_str(), 1);
  }
  ~PeerRun() {
    ::rmdir(dir.c_str());
    unsetenv("VGPU_TELEMETRY_PATH");
  }
  PeerRun(const PeerRun&) = delete;
  PeerRun& operator=(const PeerRun&) = delete;
};

// One launch of peer_k on device 0 of `rt`: src on device `s`, dst on `d`, the counter on `c`, `own` on device 0. Peer access from
// device 0 to each of those that is not 0 is enabled first (enabling twice is counted, not an error).
void launch_peer_kernel(runtime::Runtime& rt, int s, int d, int c, bool enable_peers) {
  const int n = rt.device_count();
  if (enable_peers)
    for (int k = 1; k < n; ++k) rt.device(0).memory().set_peer(rt.device(k).memory(), true);
  auto buffer = [&](int dev) {
    const uint64_t p = rt.device(dev).memory().alloc(4096);
    for (uint32_t i = 0; i < 64; ++i) rt.device(dev).memory().store_scalar(p + i * 4, 4, i);
    return p;
  };
  const uint64_t src = buffer(s), dst = buffer(d), ctr = buffer(c), own = buffer(0);
  runtime::Device& dev = rt.device(0);
  const uint64_t mod = dev.load_module(kPeerPtx);
  const ptx::EntryFn* fn = dev.get_function(mod, "peer_k");
  VCHECK(fn != nullptr);
  exec::LaunchConfig cfg;
  cfg.block = {32, 1, 1};
  dev.launch(*fn, cfg, {u64_arg(src), u64_arg(dst), u64_arg(ctr), u64_arg(own)}, dev.symbols(mod));
  VCHECK_EQ(rt.device(c).memory().load_scalar(ctr, 4), 32ull);   // 0 + 32 adds of 1, and the counter's initial word is 0
  dev.unload_module(mod);
}
}  // namespace

VTEST(a_kernel_through_a_peer_pointer_counts_its_loads_and_stores_in_the_peer_matrix) {
  PeerRun run("kernel4");
  runtime::Runtime rt(load_gpu("nvidia/h100"), 4);
  // Peer access is not enabled: a kernel that reaches no peer counts nothing (own-memory accesses are not peer traffic).
  {
    runtime::Device& dev = rt.device(0);
    const uint64_t mod = dev.load_module(kPeerPtx);
    const uint64_t own = dev.memory().alloc(4096), o2 = dev.memory().alloc(4096);
    for (uint32_t i = 0; i < 64; ++i) dev.memory().store_scalar(own + i * 4, 4, i);
    exec::LaunchConfig cfg;
    cfg.block = {32, 1, 1};
    dev.launch(*dev.get_function(mod, "peer_k"), cfg, {u64_arg(own), u64_arg(o2), u64_arg(o2 + 256), u64_arg(own + 512)},
               dev.symbols(mod));
    telemetry::Shared snap{};
    VCHECK(telemetry::read_snapshot(&snap, run.dir));
    for (uint32_t a = 0; a < 4; ++a)
      for (uint32_t b = 0; b < 4; ++b) {
        VCHECK_EQ(snap.devices[a].peer_tx_bytes[b], 0ull);
        VCHECK_EQ(snap.devices[a].peer_rx_bytes[b], 0ull);
      }
  }
  launch_peer_kernel(rt, /*src*/ 1, /*dst*/ 2, /*ctr*/ 3, true);
  telemetry::Shared snap{};
  VCHECK(telemetry::read_snapshot(&snap, run.dir));
  // The load of 128 bytes from device 1: device 1 sent, device 0 received.
  VCHECK_EQ(snap.devices[1].peer_tx_bytes[0], 128ull);
  VCHECK_EQ(snap.devices[0].peer_rx_bytes[1], 128ull);
  // The store of 128 bytes to device 2: device 0 sent, device 2 received.
  VCHECK_EQ(snap.devices[0].peer_tx_bytes[2], 128ull);
  VCHECK_EQ(snap.devices[2].peer_rx_bytes[0], 128ull);
  VCHECK_EQ(snap.devices[2].peer_tx_bytes[0], 0ull);
  VCHECK_EQ(snap.devices[0].peer_rx_bytes[2], 0ull);
  // 32 atomics of 4 bytes on device 3: each its operand (device 0 to 3) and the old value (3 to 0).
  VCHECK_EQ(snap.devices[3].peer_tx_bytes[0], 128ull);
  VCHECK_EQ(snap.devices[0].peer_rx_bytes[3], 128ull);
  VCHECK_EQ(snap.devices[0].peer_tx_bytes[3], 128ull);
  VCHECK_EQ(snap.devices[3].peer_rx_bytes[0], 128ull);
  // Nothing between devices that did not touch each other, and nothing for the kernel's own memory.
  VCHECK_EQ(snap.devices[1].peer_tx_bytes[2], 0ull);
  VCHECK_EQ(snap.devices[2].peer_tx_bytes[1], 0ull);
  VCHECK_EQ(snap.devices[0].peer_tx_bytes[0], 0ull);
  VCHECK_EQ(snap.devices[0].peer_rx_bytes[0], 0ull);
  uint64_t total_tx = 0, total_rx = 0;
  for (uint32_t a = 0; a < 4; ++a)
    for (uint32_t b = 0; b < 4; ++b) {
      total_tx += snap.devices[a].peer_tx_bytes[b];
      total_rx += snap.devices[a].peer_rx_bytes[b];
    }
  VCHECK_EQ(total_tx, 512ull);
  VCHECK_EQ(total_rx, 512ull);   // every byte sent is a byte received

  // Over a four-GPU topology file the bytes are spread as the copies are: B over N links, the first B mod N one byte more.
  const topology::Table t = table(
      "link 0 1 NV4\n"
      "link 0 2 NV2\n"
      "link 0 3 NV6\n");
  VCHECK_EQ(tx(snap, 0, kAll, &t), 256ull);   // 128 to device 2 and 128 to device 3
  VCHECK_EQ(rx(snap, 0, kAll, &t), 256ull);   // 128 from device 1 and 128 from device 3
  // Wired directly, each pair has its own links: 0-3 go to device 1, 4-5 to device 2, 6-11 to device 3.
  const uint64_t want_rx[13] = {32, 32, 32, 32, 0, 0, 22, 22, 21, 21, 21, 21, 0};
  const uint64_t want_tx[13] = {0, 0, 0, 0, 64, 64, 22, 22, 21, 21, 21, 21, 0};
  for (uint32_t k = 0; k < 13; ++k) {
    VCHECK_EQ(rx(snap, 0, k, &t), want_rx[k]);
    VCHECK_EQ(tx(snap, 0, k, &t), want_tx[k]);
  }
  // Behind a switch every pair uses the device's links from link 0 on.
  const topology::Table sw = table("fabric nvswitch\nlink 0 1 NV4\nlink 0 2 NV2\nlink 0 3 NV6\n");
  VCHECK_EQ(rx(snap, 0, kAll, &sw), 256ull);
  VCHECK_EQ(rx(snap, 0, 0, &sw), 32ull + 22ull);   // 128 / 4 from device 1; 128 over 6 links is 22 22 21 21 21 21
  VCHECK_EQ(rx(snap, 0, 3, &sw), 32ull + 21ull);
  VCHECK_EQ(rx(snap, 0, 5, &sw), 21ull);           // only the NV6 pair has a link 5
  VCHECK_EQ(tx(snap, 0, 0, &sw), 64ull + 22ull);   // 128 / 2 to device 2; 22 of the 128 to device 3
  VCHECK_EQ(tx(snap, 0, 2, &sw), 21ull);
  for (uint32_t dev = 0; dev < 4; ++dev) {
    uint64_t sum_tx = 0, sum_rx = 0;
    for (uint32_t k = 0; k < 18; ++k) {
      sum_tx += tx(snap, dev, k, &t);
      sum_rx += rx(snap, dev, k, &t);
    }
    VCHECK_EQ(sum_tx, tx(snap, dev, kAll, &t));
    VCHECK_EQ(sum_rx, rx(snap, dev, kAll, &t));
  }
  // A second launch adds to the first.
  launch_peer_kernel(rt, 1, 2, 3, false);
  VCHECK(telemetry::read_snapshot(&snap, run.dir));
  VCHECK_EQ(snap.devices[1].peer_tx_bytes[0], 256ull);
  VCHECK_EQ(snap.devices[0].peer_tx_bytes[3], 256ull);
}

VTEST(a_kernel_through_a_peer_pointer_over_a_two_gpu_file) {
  PeerRun run("kernel2");
  runtime::Runtime rt(load_gpu("nvidia/a100"), 2);
  launch_peer_kernel(rt, 1, 1, 1, true);
  telemetry::Shared snap{};
  VCHECK(telemetry::read_snapshot(&snap, run.dir));
  // 128 loaded, 128 stored and 128 + 128 for the atomics, all against device 1's memory.
  VCHECK_EQ(snap.devices[0].peer_rx_bytes[1], 256ull);
  VCHECK_EQ(snap.devices[1].peer_tx_bytes[0], 256ull);
  VCHECK_EQ(snap.devices[0].peer_tx_bytes[1], 256ull);
  VCHECK_EQ(snap.devices[1].peer_rx_bytes[0], 256ull);
  const topology::Table t = table("link 0 1 NV4\n");
  for (uint32_t k = 0; k < 4; ++k) {
    VCHECK_EQ(tx(snap, 0, k, &t), 64ull);
    VCHECK_EQ(rx(snap, 0, k, &t), 64ull);
    VCHECK_EQ(tx(snap, 1, k, &t), 64ull);
    VCHECK_EQ(rx(snap, 1, k, &t), 64ull);
  }
  VCHECK_EQ(tx(snap, 0, 4, &t), 0ull);
  // The same bytes over a PCIe pair are not NVLink traffic.
  const topology::Table pcie = table("link 0 1 PIX\n");
  VCHECK_EQ(tx(snap, 0, kAll, &pcie), 0ull);
  VCHECK_EQ(rx(snap, 0, kAll, &pcie), 0ull);
}

// An 8 x V100 SXM2 machine (AWS p3dn.24xlarge) wires its GPUs directly, one or two links to each of four others, and its counters
// were read around known traffic: a two-link pair carries half on each link, a one-link pair all of it, and a pair without a link
// nothing. Each pair has links of its own. The link numbers are given in the order of the peers here (the board's differ).
VTEST(a_v100_board_gives_each_pair_its_own_links) {
  telemetry::Shared s = telemetry::idle_snapshot(load_gpu("nvidia/v100"), 8);
  const topology::Table t = table(
      "link 0 1 NV1\nlink 0 2 NV1\nlink 0 3 NV2\nlink 0 4 NV2\nlink 0 5 PHB p2p=0\nlink 0 6 PHB p2p=0\nlink 0 7 PHB p2p=0\n"
      "link 1 2 NV2\nlink 1 3 NV1\nlink 1 4 PHB p2p=0\nlink 1 5 NV2\nlink 1 6 PHB p2p=0\nlink 1 7 PHB p2p=0\n"
      "link 2 3 NV2\nlink 2 4 PHB p2p=0\nlink 2 5 PHB p2p=0\nlink 2 6 NV1\nlink 2 7 PHB p2p=0\n"
      "link 3 4 PHB p2p=0\nlink 3 5 PHB p2p=0\nlink 3 6 PHB p2p=0\nlink 3 7 NV1\n"
      "link 4 5 NV1\nlink 4 6 NV1\nlink 4 7 NV2\nlink 5 6 NV2\nlink 5 7 NV1\nlink 6 7 NV2\n");
  // Every GPU of the board uses exactly its six links, and no two pairs share one.
  for (uint32_t d = 0; d < 8; ++d) {
    uint32_t used = 0;
    for (uint32_t p = 0; p < 8; ++p)
      for (uint32_t k = 0; k < nvlink_traffic::pair_links(s, d, p, &t); ++k) {
        const uint32_t bit = 1u << (nvlink_traffic::first_link(s, d, p, &t) + k);
        VCHECK_EQ(used & bit, 0u);
        used |= bit;
      }
    VCHECK_EQ(used, 0x3fu);
  }
  const uint64_t gib = uint64_t{1} << 30;
  copy(s, 0, 1, gib);   // measured: 1 GiB on the pair's one link
  copy(s, 0, 3, gib);   // measured: 512 MiB on each of two
  copy(s, 0, 5, gib);   // measured: nothing on any link
  const uint64_t want[6] = {gib, 0, gib / 2, gib / 2, 0, 0};
  for (uint32_t k = 0; k < 6; ++k) VCHECK_EQ(tx(s, 0, k, &t), want[k]);
  VCHECK_EQ(tx(s, 0, kAll, &t), 2 * gib);
  VCHECK_EQ(rx(s, 1, 0, &t), gib);
  VCHECK_EQ(rx(s, 3, 0, &t), gib / 2);
  VCHECK_EQ(rx(s, 3, 1, &t), gib / 2);
  VCHECK_EQ(rx(s, 5, kAll, &t), 0ull);
  // NVLink 2 has no raw counters (NVML answers NOT_SUPPORTED); the later ones do.
  VCHECK(!nvlink_traffic::has_raw(s.devices[0]));
  VCHECK(nvlink_traffic::has_raw(telemetry::idle_snapshot(load_gpu("nvidia/a100"), 1).devices[0]));
}

// Atomics through a peer pointer, as the V100s' link counters showed them (bytes per 4-byte atomic, out and back): RED 4 and 0,
// an add that returns the old value 4 and 4, a compare-and-swap 8 and 4, whether or not it stores.
VTEST(a_peer_atomic_sends_its_operands_and_gets_back_only_what_the_kernel_takes) {
  struct Case { const char* tag; const char* ins; uint64_t out, back; };
  const Case cases[] = {
      {"red", "red.global.add.u32 [%rd3], 1;", 4, 0},
      {"atom", "atom.global.add.u32 %r3, [%rd3], 1;", 4, 4},
      {"exch", "atom.global.exch.b32 %r3, [%rd3], 7;", 4, 4},
      {"add64", "atom.global.add.u64 %rd9, [%rd3], %rd3;", 8, 8},
      {"cas", "atom.global.cas.b32 %r3, [%rd3], 0, 1;", 8, 4},
      {"casmiss", "atom.global.cas.b32 %r3, [%rd3], 99, 1;", 8, 4},
  };
  for (const Case& c : cases) {
    std::string ptx = kPeerPtx;
    const std::string was = "atom.global.add.u32 %r3, [%rd3], 1;";
    ptx.replace(ptx.find(was), was.size(), c.ins);
    PeerRun run(c.tag);
    runtime::Runtime rt(load_gpu("nvidia/h100"), 2);
    runtime::Device& dev = rt.device(0);
    dev.memory().set_peer(rt.device(1).memory(), true);
    const uint64_t own = dev.memory().alloc(4096), peer = rt.device(1).memory().alloc(4096);
    for (uint32_t i = 0; i < 256; ++i) {
      dev.memory().store_scalar(own + i * 4, 4, 0);
      rt.device(1).memory().store_scalar(peer + i * 4, 4, 0);
    }
    const uint64_t mod = dev.load_module(ptx);
    exec::LaunchConfig cfg;
    cfg.block = {32, 1, 1};
    dev.launch(*dev.get_function(mod, "peer_k"), cfg, {u64_arg(own), u64_arg(own + 512), u64_arg(peer), u64_arg(own + 1024)},
               dev.symbols(mod));
    telemetry::Shared snap{};
    VCHECK(telemetry::read_snapshot(&snap, run.dir));
    VCHECK_EQ(snap.devices[0].peer_tx_bytes[1], 32 * c.out);
    VCHECK_EQ(snap.devices[0].peer_rx_bytes[1], 32 * c.back);
    VCHECK_EQ(snap.devices[1].peer_rx_bytes[0], 32 * c.out);
    VCHECK_EQ(snap.devices[1].peer_tx_bytes[0], 32 * c.back);
    dev.unload_module(mod);
  }
}

VTEST_MAIN
