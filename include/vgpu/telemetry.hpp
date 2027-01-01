// Live device telemetry, shared with other processes.
//
// Monitoring tools (nvidia-smi, rocm-smi, `vgpu smi`) run in a *different*
// process from the workload, so telemetry lives in a small file-backed shared
// segment that the running VirtualGPU maps read-write and observers map
// read-only.
//
// WHAT IS REAL AND WHAT IS MODELLED -- this matters, because VirtualGPU does
// not do performance modelling:
//   * memory used ......... REAL. Taken straight from the MemoryManager.
//   * memory total ........ REAL. The framebuffer measured on the real card,
//                            as nvidia-smi and NVML report it -- larger than
//                            the totalGlobalMem CUDA reports by the driver's
//                            reserve (see TelemetryClass).
//   * utilization .......... REAL. The fraction of wall-clock time the device
//                            spent inside kernel launches, plus the share of
//                            that time doing memory traffic.
//   * kernels/bytes ........ REAL counters.
//   * power, temperature,
//     voltage, clocks, fan .. SYNTHETIC. A deterministic first-order model
//                            driven by the real utilization above. They move
//                            the way a real card's would (rise under load, lag
//                            behind it, decay when idle) so that tooling and
//                            dashboards behave, but they are NOT predictions
//                            of any physical device's power or thermals.
// `vgpu smi` labels the synthetic columns; see docs/telemetry.md.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>

#include "vgpu/profile.hpp"

namespace vgpu::telemetry {

inline constexpr uint32_t kMagic = 0x56475054;  // "VGPT"
inline constexpr uint32_t kVersion = 9;  // 2: reliability and link; 3: clock-event reasons;
                                         // 4: the link's maximum apart from its current state;
                                         // 5: NVLink generation and link count;
                                         // 6: the framebuffer the driver keeps for itself;
                                         // 7: whether two of these devices have a peer path;
                                         // 8: the bytes of peer copies between each pair (NVLink traffic, #787);
                                         // 9: the MIG instance a process runs on
inline constexpr int kMaxDevices = 16;
inline constexpr int kMaxProcs = 8;

struct ProcSample {
  uint32_t pid;
  uint64_t used_bytes;
  uint32_t mig_gi, mig_ci;  // the MIG instance it runs on, each plus 1; 0 without MIG
  char name[64];
};

// POD, mapped across processes: no pointers, fixed-size fields only.
struct DeviceSample {
  char name[96];
  char uuid[48];
  char bus_id[24];        // "00000000:01:00.0"
  char architecture[24];
  char vendor[16];        // "nvidia" | "amd"
  uint32_t pci_device_id; // PCI device id (vendor id in the high half)
  uint32_t pci_subsystem_id;
  int32_t cc_major, cc_minor;
  uint32_t multiprocessors;
  uint32_t mig_gi, mig_ci;     // of the publishing process, as in ProcSample

  uint64_t vram_total_bytes;   // REAL
  uint64_t vram_used_bytes;    // REAL
  uint32_t utilization_gpu;    // REAL, percent
  uint32_t utilization_mem;    // REAL, percent
  uint64_t kernels_launched;   // REAL
  uint64_t bytes_moved;        // REAL

  uint32_t temperature_c;      // synthetic
  uint32_t temperature_max_c;  // synthetic (slowdown threshold)
  uint32_t power_mw;           // synthetic
  uint32_t power_limit_mw;     // synthetic (from the profile's class)
  uint32_t voltage_mv;         // synthetic
  uint32_t sm_clock_mhz;       // synthetic
  uint32_t mem_clock_mhz;      // synthetic
  uint32_t sm_clock_max_mhz;   // synthetic
  uint32_t mem_clock_max_mhz;  // synthetic
  uint32_t fan_percent;        // synthetic
  uint32_t perf_state;         // synthetic, 0 = P0 (max) .. 8 = P8 (idle)

  // Reliability and link, from the profile (see vgpu::TelemetryClass).
  uint32_t ecc_enabled;             // profile: 1 when the card ships with ECC on
  uint32_t memory_retirement;       // profile: 0 none, 1 page retirement, 2 row remapping
  uint32_t has_memory_temperature;  // profile: the driver reports a memory sensor
  uint32_t temperature_mem_c;       // synthetic; meaningful only with the flag above
  uint32_t pcie_gen;                // the link as trained now: the profile's, unless degraded
  uint32_t pcie_width;              // (`vgpu fault link`, applied by ras::apply_link)
  uint32_t pcie_gen_max;            // profile: the link real cards most often run at
  uint32_t pcie_width_max;
  uint32_t nvlink_version;          // profile: NVLink generation (3 = A100, 4 = H100), 0 none
  uint32_t nvlink_count;            // profile: links on the card's data sheet, 0 none
  uint32_t peer_access;             // profile: 1 when two of these can reach each other's memory (CudaClass)
  // Clock-event reasons injected with `vgpu fault throttle`, NVML's bits. Set
  // when a reading is taken (ras::apply_throttle), never by a publisher.
  uint64_t clock_event_reasons;
  // The part of vram_total_bytes the driver sets aside for itself (profile): NVML counts it in the
  // total, and not in what is free or used. ECC and page tables, as on a card.
  uint64_t vram_reserved_bytes;

  // Peer traffic (a copy between two devices with peer access enabled between them, and the loads, stores and atomics a
  // kernel makes through a peer pointer), by the other device's ordinal on the machine: the bytes this device sent to it
  // and received from it. REAL counts of the bytes moved; whether a
  // pair's copies went over NVLink, and over which links, is decided where they are read (vgpu/nvlink_traffic.hpp).
  uint64_t peer_tx_bytes[kMaxDevices];
  uint64_t peer_rx_bytes[kMaxDevices];

  uint32_t proc_count;
  ProcSample procs[kMaxProcs];
};

// Links joining two devices of one profile that names its NVLinks (an HGX board's NVSwitch reaches every GPU
// of the board by all of its links): the profile's count, else 0. Two different profiles, or a profile
// without NVLinks, have none. The profile's data-sheet count, not a measured topology.
inline uint32_t nvlink_pair_links(const DeviceSample& a, const DeviceSample& b) {
  if (a.nvlink_count == 0 || a.nvlink_count != b.nvlink_count || a.nvlink_version != b.nvlink_version) return 0;
  if (a.pci_device_id != b.pci_device_id || std::strcmp(a.name, b.name) != 0) return 0;
  return a.nvlink_count;
}

struct Shared {
  uint32_t magic;
  uint32_t version;
  uint32_t device_count;
  uint32_t writer_pid;
  uint64_t update_seq;   // bumped around every update; readers retry on odd
  int64_t update_ns;
  char driver_version[32];
  char cuda_version[16];
  DeviceSample devices[kMaxDevices];
};

// Directory holding one segment per publishing process. Honors
// VGPU_TELEMETRY_PATH, else $XDG_RUNTIME_DIR/vgpu-telemetry.d, else
// /tmp/vgpu-telemetry-<uid>.d
//
// One file per process matters: a session (`vgpu shell`) and the workloads run
// inside it are separate processes sharing the same virtual machine, and a
// workload exiting must not erase the machine.
std::string default_path();

// Maps the segment read-write and publishes device identity. Called by the
// runtime when it creates devices. Safe to call when telemetry is disabled
// (VGPU_TELEMETRY=0), in which case it becomes a no-op.
class Publisher {
 public:
  Publisher();
  ~Publisher();
  Publisher(const Publisher&) = delete;
  Publisher& operator=(const Publisher&) = delete;

  bool active() const { return shared_ != nullptr; }
  void set_device_count(uint32_t n);
  // Identity fields, written once at device creation.
  DeviceSample* device(uint32_t ordinal);
  void set_driver_version(const std::string& driver, const std::string& cuda);

  // Called by the runtime as work happens.
  void note_memory(uint32_t ordinal, uint64_t used_bytes);
  void note_kernel(uint32_t ordinal, double seconds_busy);
  // (round 36 part U7, patch 0184) A launch counted now and written to the segment later: with the next note_* or refresh of this device, or once `batch` launches wait.
  void note_kernel_later(uint32_t ordinal, uint32_t batch) {
    if (!shared_ || ordinal >= kMaxDevices) return;
    if (later_[ordinal].fetch_add(1, std::memory_order_relaxed) + 1 >= batch) flush_kernels(ordinal);
  }
  void flush_kernels(uint32_t ordinal);
  void note_kernels_later(uint32_t ordinal, uint32_t n, uint32_t batch) {   // (patch 0204: `n` at once)
    if (!shared_ || ordinal >= kMaxDevices) return;
    if (later_[ordinal].fetch_add(n, std::memory_order_relaxed) + n >= batch) flush_kernels(ordinal);
  }
  // `now_ns`, when the caller has just read the steady clock (the one now_ns() in telemetry.cpp reads, in
  // nanoseconds since its epoch), saves reading it again here.
  void note_transfer(uint32_t ordinal, uint64_t bytes, double seconds_busy, int64_t now_ns = -1);
  // A peer copy of `bytes` from device `src` to device `dst` (machine ordinals): counted once for each side.
  void note_peer_copy(uint32_t src, uint32_t dst, uint64_t bytes);
  // Recomputes the derived (synthetic) columns from real activity. Cheap;
  // called on every update and by observers' liveness checks. `now_ns` as above.
  void refresh(uint32_t ordinal, int64_t now_ns = -1);

 private:
  // Per-device integration state. Owned by the Publisher rather than kept in a
  // file-scope global, so two Runtimes in one process (the driver-API and
  // runtime-API shims can both initialize) do not inherit each other's
  // half-integrated power/thermal state.
  struct Accum {
    int64_t window_start_ns = 0;
    double busy_seconds = 0;      // time inside kernels this window
    double mem_busy_seconds = 0;  // time attributable to memory traffic
    double power_w = 0;           // lagged state
    double temp_c = 0;            // lagged state
    bool primed = false;
  };

  // refresh() with writers_ held (the note_* calls update and refresh under one lock).
  void refresh_locked(uint32_t ordinal, int64_t now_ns);
  void begin_update();
  // Stamps the segment with `now_ns` (or the clock, if -1) and returns the stamp.
  int64_t end_update(int64_t now_ns = -1);
  // One writer at a time: kernels and copies on different streams finish on
  // different threads, and each updates the segment's counters and the seqlock
  // around them. Not recursive: the writers refresh as they go, through refresh_locked.
  std::mutex writers_;
  Shared* shared_ = nullptr;
  int fd_ = -1;
  size_t size_ = 0;
  std::string path_;
  Accum accum_[kMaxDevices];
  std::atomic<uint32_t> later_[kMaxDevices] = {};   // note_kernel_later's launches not yet in the segment (patch 0184)
};

// Merges every live publisher in `dir` into one view of the machine, the way
// several processes share one physical GPU: device identity comes from the
// publisher that owns the most devices, memory and counters are summed, and
// each contributing process appears in the per-device process list. Returns
// false when no live VirtualGPU process has published anything.
bool read_snapshot(Shared* out, const std::string& dir = default_path());

// Fills in a device's identity and static limits from its profile. Used both
// by a live publisher and by the monitoring tools when nothing is running:
// a real nvidia-smi answers on an idle machine, so this one does too.
void describe_device(const DeviceProfile& p, int ordinal, DeviceSample* out);

// A snapshot of an idle rack built straight from a profile, for when no
// process is publishing. Everything dynamic reads as idle, which is what an
// idle device reports.
Shared idle_snapshot(const DeviceProfile& p, int device_count);

}  // namespace vgpu::telemetry
