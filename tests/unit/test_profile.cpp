// Unit tests for device profiles and the built-in registry.
#include <algorithm>
#include <iterator>
#include <string>
#include <utility>
#include "vgpu/profile.hpp"

#include "vgpu/error.hpp"
#include "vgpu/exec/cluster.hpp"
#include "vgpu/registry.hpp"
#include "vtest.hpp"

using vgpu::DeviceProfile;
using vgpu::Err;
using vgpu::Error;

VTEST(registry_lists_all_gpus) {
  // By membership rather than position: adding a profile used to shift every
  // index after it and fail this test for the wrong reason.
  auto ids = vgpu::available_gpus();
  const std::vector<std::string> expected = {
      "nvidia/a10",   "nvidia/a100", "nvidia/h100",   "nvidia/h200",
      "nvidia/b200",  "nvidia/b300",  "nvidia/rtx5090", "nvidia/rtx3060", "nvidia/rtx3080ti", "nvidia/a100-sxm4-40gb",
      "nvidia/gh200-480gb", "nvidia/h100-pcie", "nvidia/t4", "nvidia/a10g",
      "nvidia/l4", "nvidia/l40s",
      "nvidia/rtx2080ti", "nvidia/rtx3090", "nvidia/a40", "nvidia/a30", "nvidia/rtx4090", "nvidia/l40",
      "nvidia/rtx-pro-6000", "nvidia/gb10", "nvidia/gb200",
      "nvidia/vr200", "nvidia/thor",
      "nvidia/rtx-pro-6000-server", "nvidia/rtx-pro-6000-max-q", "nvidia/rtx-pro-4500", "nvidia/v100", "nvidia/rtx6000-ada", "nvidia/rtx-a6000", "nvidia/rtx-a5000", "nvidia/a100-80gb-pcie", "nvidia/h100-nvl", "nvidia/h200-nvl", "nvidia/rtx4080", "nvidia/rtx3070",
      "amd/mi250x", "amd/mi300x", "amd/mi325x", "amd/mi350x", "amd/mi455x", "amd/rx7900xtx", "amd/rx9070xt",
      "amd/rx6900xt", "amd/rx6800", "amd/rx6700xt"};
  VCHECK_EQ(ids.size(), expected.size());
  for (const auto& want : expected)
    VCHECK(std::find(ids.begin(), ids.end(), want) != ids.end());
}

VTEST(all_builtin_profiles_parse) {
  for (const auto& id : vgpu::available_gpus()) {
    DeviceProfile p = vgpu::load_gpu(id);
    VCHECK_EQ(p.id, id);
    VCHECK(p.vendor == "nvidia" || p.vendor == "amd");
    VCHECK(p.warp_size == 32u || p.warp_size == 64u);
    VCHECK(p.vram_bytes > 0);
    VCHECK_EQ(p.limits.max_threads_per_block, 1024u);
    VCHECK(p.telemetry.power_limit_w > 0);   // monitoring tools need a scale
    VCHECK(p.telemetry.pci_vendor_id != 0);
    // These were read from physical devices; the rest are still placeholders
    // from public documentation, and the flag has to say which is which.
    VCHECK_EQ(p.verified, p.id == "nvidia/rtx3060" || p.id == "nvidia/rtx3080ti" || p.id == "nvidia/a10" ||
                          p.id == "nvidia/a100-sxm4-40gb" || p.id == "nvidia/a100" ||
                          p.id == "nvidia/h100" || p.id == "nvidia/gh200-480gb" ||
                          p.id == "nvidia/h100-pcie" || p.id == "nvidia/t4" ||
                          p.id == "nvidia/a10g" || p.id == "nvidia/l4" ||
                          p.id == "nvidia/l40s" || p.id == "nvidia/rtx-pro-6000-server" || p.id == "nvidia/rtx-pro-4500" || p.id == "nvidia/b200" ||
                          p.id == "amd/mi325x" || p.id == "amd/rx6800" || p.id == "amd/rx6700xt");
    // AMD parts have no compute capability, and the profile that carried a
    // plausible "9.4" was inventing one. Each vendor is asked for the thing it
    // actually has.
    if (p.vendor == "amd") {
      VCHECK(!p.gcn_arch.empty());
      VCHECK_EQ(p.cc_major, 0);
    } else {
      VCHECK(p.cc_major > 0);
    }
  }
}

// Every AMD profile carries the limits HIP reports and works occupancy out
// from: a profile without them made hipDeviceProp's regsPerBlock 0, and
// occupancy 0 work-groups for any kernel with LDS (the MI325X's did).
VTEST(every_amd_profile_has_hips_limits) {
  int amd = 0;
  for (const auto& id : vgpu::available_gpus()) {
    const DeviceProfile p = vgpu::load_gpu(id);
    if (p.vendor != "amd") continue;
    ++amd;
    const auto& l = p.limits;
    VCHECK(l.registers_per_block > 0 && l.registers_per_sm > 0 && l.max_blocks_per_sm > 0);
    VCHECK(l.shared_mem_per_sm >= l.shared_mem_per_block && l.shared_mem_per_block > 0);
    VCHECK(l.multiprocessors > 0 && l.max_threads_per_sm > 0);
    for (int d = 0; d < 3; ++d) VCHECK(l.max_grid_dim[d] > 0);
  }
  VCHECK(amd >= 6);
}

// The driver keeps 1 KiB of every block's shared memory from compute
// capability 8.0, and that is exactly what separates each measured card's
// per-SM shared memory from its per-block opt-in; before 8.0 the two agree.
// cudaDevAttrReservedSharedMemoryPerBlock and occupancy arithmetic rely on it.
VTEST(every_nvidia_profile_reserves_what_separates_sm_from_block_shared_memory) {
  int nvidia = 0;
  for (const auto& id : vgpu::available_gpus()) {
    const DeviceProfile p = vgpu::load_gpu(id);
    if (p.vendor != "nvidia") continue;
    ++nvidia;
    VCHECK_EQ(p.reserved_smem_per_block(), p.cc_major >= 8 ? 1024u : 0u);
    VCHECK_EQ(p.limits.shared_mem_per_sm - p.limits.shared_mem_per_block_optin, p.reserved_smem_per_block());
  }
  VCHECK(nvidia >= 10);
  for (const auto& id : vgpu::available_gpus()) {
    const DeviceProfile p = vgpu::load_gpu(id);
    if (p.vendor == "amd") VCHECK_EQ(p.reserved_smem_per_block(), 0u);
  }
}

VTEST(h100_profile_values) {
  DeviceProfile p = vgpu::load_gpu("nvidia/h100");
  VCHECK_EQ(p.architecture, "hopper");
  VCHECK_EQ(p.cc_major, 9);
  VCHECK_EQ(p.cc_minor, 0);
  VCHECK_EQ(p.vram_bytes, 85028896768ull);  // measured on hardware
  VCHECK_EQ(p.limits.multiprocessors, 132u);
  VCHECK(p.features.at("bf16"));
}

// numerics.tensor_int_sat_blocks: `once` only where a card measured it (an H100 SXM5 and an RTX PRO 6000 Server: the s8 .satfinite hash 78eaef8c79913f66,
// nvidia/tests/e2e/run_mma_forms.sh replays it); every other profile keeps the RTX 3060's clamp after every 128 bits of K, and a bad value is refused.
VTEST(int_sat_blocks_is_named_only_by_the_cards_that_measured_it) {
  for (const auto& id : vgpu::available_gpus()) {
    const bool want = id == "nvidia/h100" || id == "nvidia/rtx-pro-6000-server" || id == "nvidia/b200";
    if (vgpu::load_gpu(id).numerics.tensor_int_sat_once != want) throw vtest::Failure(id + ": numerics.tensor_int_sat_blocks is not what the card evidence allows");
  }
}

VTEST(only_the_b200_profile_refuses_every_outer_vector_matmul) {
  // numerics.cublaslt_outer_vector_refused: all 576 sweep cells refused on a B200 (nvidia/tests/data/card/b200/probes/lt_rowwise_sweep.txt.gz); no other profile names it.
  for (const auto& id : vgpu::available_gpus()) VCHECK_EQ(vgpu::load_gpu(id).numerics.cublaslt_outer_vector_refused, id == "nvidia/b200");
  VCHECK(vgpu::load_gpu("nvidia/b200").provenance_of("numerics.cublaslt_outer_vector_refused") == vgpu::Provenance::Measured);
  VCHECK(!vgpu::load_gpu("nvidia/b200").numerics.cublaslt_hopper_scale_n_any);   // the block-scaled n = 3 point was not run on the B200
}

VTEST(only_the_h100_profile_names_the_cublaslt_hopper_rules) {
  // numerics.cublaslt_outer_vector_align and numerics.cublaslt_hopper_scale_n_any: measured on the H100 SXM5 card only
  // (nvidia/tests/data/card/h100/probes/lt_rowwise_sweep.txt, session-lt_blockscaled_paths.txt.gz); every other profile keeps the old behaviour.
  for (const auto& id : vgpu::available_gpus()) {
    VCHECK_EQ(vgpu::load_gpu(id).numerics.cublaslt_outer_vector_align, id == "nvidia/h100");
    VCHECK_EQ(vgpu::load_gpu(id).numerics.cublaslt_hopper_scale_n_any, id == "nvidia/h100");
    VCHECK_EQ(vgpu::load_gpu(id).numerics.cublaslt_fp8_out_align, id == "nvidia/h100");   // lt_fp8d_sweep.txt, 2026-12-19
  }
}

VTEST(only_the_h100_profile_lifts_cudnns_rope_alone_refusal) {
  // numerics.cudnn_rope_alone: cuDNN plans a rotary embedding alone on the H100 card (nvidia/tests/data/card/h100/logs/native/cudnn-dnn_frontend_ops.txt.gz) and
  // refuses it on an RTX 3060. Only the profile whose card was run names it; every other profile keeps the refusal.
  for (const auto& id : vgpu::available_gpus())
    VCHECK_EQ(vgpu::load_gpu(id).numerics.cudnn_rope_alone, id == "nvidia/h100");
}

VTEST(gpu_id_is_case_insensitive) {
  DeviceProfile p = vgpu::load_gpu("NVIDIA/H200");
  VCHECK_EQ(p.id, "nvidia/h200");
}

VTEST(unknown_gpu_lists_available) {
  auto err = VCAPTURE(Error, vgpu::load_gpu("nvidia/h300"));
  VCHECK(err.code() == Err::UnknownGpu);
  VCHECK_CONTAINS(err.what(), "nvidia/h300");
  VCHECK_CONTAINS(err.what(), "nvidia/h100");  // the error suggests what IS available
}

VTEST(profile_missing_key_is_an_error) {
  auto err = VCAPTURE(Error, DeviceProfile::from_yaml("id: x/y\nvendor: x\n", "test-origin"));
  VCHECK(err.code() == Err::ProfileParse);
  VCHECK_CONTAINS(err.what(), "test-origin");
  VCHECK_CONTAINS(err.what(), "missing required key");
}

VTEST(a_driver_that_reports_no_thermal_threshold_still_loads) {
  // Telemetry is presentation-only and a device that does not report a value is
  // a fact about the device, not a broken profile. A real GH200's driver
  // reports no thermal threshold, so nvidia/tools/characterize-telemetry.sh comments
  // the key out -- and requiring it made every profile characterized from one
  // fail to load at all, which surfaced as the device having no memory.
  const char* yaml = R"(
id: nvidia/testcard
vendor: nvidia
model: "Test Card"
architecture: hopper
compute_capability: "9.0"
warp_size: 32
vram_bytes: 101468602368
verified: true
limits:
  max_threads_per_block: 1024
  max_block_dim: [1024, 1024, 64]
  max_grid_dim: [2147483647, 65535, 65535]
  shared_mem_per_block_bytes: 49152
  shared_mem_per_block_optin_bytes: 232448
  registers_per_block: 65536
  multiprocessors: 132
  registers_per_sm: 65536
  max_threads_per_sm: 2048
  max_blocks_per_sm: 32
telemetry:
  power_limit_w: 900
  sm_clock_max_mhz: 1980
)";
  DeviceProfile p = DeviceProfile::from_yaml(yaml, "test");
  VCHECK_EQ(p.telemetry.power_limit_w, 900u);
  VCHECK_EQ(p.telemetry.sm_clock_max_mhz, 1980u);
  // Absent means unknown, which is zero, which callers render as unavailable.
  VCHECK_EQ(p.telemetry.temperature_max_c, 0u);
  VCHECK_EQ(p.telemetry.mem_clock_max_mhz, 0u);
  VCHECK_EQ(p.limits.multiprocessors, 132u);
}

VTEST(the_gh200_profile_loads_and_says_what_hardware_said) {
  // Characterized from a physical GH200 on Lambda; verified: true means the
  // values came off the device rather than a datasheet.
  DeviceProfile p = vgpu::load_gpu("nvidia/gh200-480gb");
  VCHECK(p.verified);
  VCHECK_EQ(p.cc_major, 9);
  VCHECK_EQ(p.cc_minor, 0);
  VCHECK_EQ(p.limits.multiprocessors, 132u);
  VCHECK_EQ(p.warp_size, 32u);
}

namespace {
// A minimal valid profile whose telemetry block the tests below vary.
std::string profile_with_telemetry(const std::string& telemetry, const char* vram = "85028896768") {
  return std::string(R"(
id: nvidia/testcard
vendor: nvidia
model: "Test Card"
architecture: hopper
compute_capability: "9.0"
warp_size: 32
vram_bytes: )") + vram + R"(
verified: true
limits:
  max_threads_per_block: 1024
  max_block_dim: [1024, 1024, 64]
  max_grid_dim: [2147483647, 65535, 65535]
  shared_mem_per_block_bytes: 49152
  shared_mem_per_block_optin_bytes: 232448
  registers_per_block: 65536
  multiprocessors: 132
  registers_per_sm: 65536
  max_threads_per_sm: 2048
  max_blocks_per_sm: 32
telemetry:
  power_limit_w: 700
)" + telemetry;
}
constexpr uint64_t kMiB = 1024ull * 1024ull;
}  // namespace

VTEST(framebuffer_mb_becomes_the_driver_reserve) {
  // An H100: nvidia-smi says 81559 MiB, CUDA says 85028896768 bytes. The
  // profile keeps the CUDA number and carries the difference.
  DeviceProfile p = DeviceProfile::from_yaml(profile_with_telemetry("  framebuffer_mb: 81559\n"), "t");
  VCHECK_EQ(p.vram_bytes, 85028896768ull);
  VCHECK_EQ(p.vram_bytes + p.telemetry.framebuffer_reserve_bytes, 81559 * kMiB);
}

VTEST(framebuffer_mb_is_optional) {
  DeviceProfile p = DeviceProfile::from_yaml(profile_with_telemetry(""), "t");
  VCHECK_EQ(p.telemetry.framebuffer_reserve_bytes, 0ull);
}

VTEST(a_framebuffer_smaller_than_cuda_memory_is_an_impossible_card) {
  // The B200 profile did exactly this: 192 GB read as 192 GiB made its CUDA
  // memory 13 GB larger than the real card's whole framebuffer.
  auto err = VCAPTURE(Error, DeviceProfile::from_yaml(
      profile_with_telemetry("  framebuffer_mb: 183359\n", "206158430208"), "test-origin"));
  VCHECK(err.code() == Err::ProfileParse);
  VCHECK_CONTAINS(err.what(), "framebuffer_mb");
  VCHECK_CONTAINS(err.what(), "smaller than vram_bytes");
}

VTEST(every_builtin_reserve_is_plausible) {
  // A real driver keeps a few hundred MiB at most. A reserve in the gigabytes
  // is the signature of a unit error in either number -- the next B200.
  for (const auto& id : vgpu::available_gpus()) {
    DeviceProfile p = vgpu::load_gpu(id);
    VCHECK(p.telemetry.framebuffer_reserve_bytes < 2048 * kMiB);
  }
}

VTEST(measured_framebuffers_match_real_nvidia_smi) {
  // From nvidia-smi on real cards (pantheongpu_website/database). If one of
  // these moves, the profile has stopped describing the hardware.
  const std::pair<const char*, uint64_t> real[] = {
      {"nvidia/h100", 81559},  {"nvidia/h100-pcie", 81559}, {"nvidia/a100", 81920},
      {"nvidia/a100-sxm4-40gb", 40960}, {"nvidia/a10", 23028}, {"nvidia/a10g", 23028},
      {"nvidia/l4", 23034},    {"nvidia/l40s", 46068},     {"nvidia/t4", 15360},
      {"nvidia/rtx3060", 12288}, {"nvidia/gh200-480gb", 97871}, {"nvidia/b200", 183359}};
  for (const auto& [id, mib] : real) {
    DeviceProfile p = vgpu::load_gpu(id);
    VCHECK_EQ(p.vram_bytes + p.telemetry.framebuffer_reserve_bytes, mib * kMiB);
  }
}

VTEST(builtin_gpc_layouts_add_up_and_name_their_source) {
  int with_layout = 0;
  for (const auto& id : vgpu::available_gpus()) {
    DeviceProfile p = vgpu::load_gpu(id);
    if (!p.layout.known()) continue;
    ++with_layout;
    uint32_t sum = 0, biggest = 0, smallest = ~0u;
    for (uint32_t sms : p.layout.gpc_sms()) {
      sum += sms;
      biggest = std::max(biggest, sms);
      smallest = std::min(smallest, sms);
    }
    VCHECK_EQ(p.layout.gpc_sms().size(), p.layout.gpcs);
    VCHECK_EQ(sum, p.limits.multiprocessors);
    VCHECK(biggest - smallest <= p.layout.sms_per_tpc);   // an even spread: GPCs differ by at most a TPC
    VCHECK(p.vendor == "nvidia");
  }
  VCHECK(with_layout >= 20);
  // The numbers NVIDIA publishes: GH100's SXM5 (8 GPCs, 66 TPCs), the RTX 5090 (11 GPCs, 85 TPCs), an A100 (7, 54).
  VCHECK_EQ(vgpu::load_gpu("nvidia/h100").layout.gpcs, 8u);
  VCHECK_EQ(vgpu::load_gpu("nvidia/h100").layout.tpcs, 66u);
  VCHECK_EQ(vgpu::load_gpu("nvidia/rtx5090").layout.tpcs, 85u);
  VCHECK_EQ(vgpu::load_gpu("nvidia/a100").layout.gpcs, 7u);
  // Blackwell data centre: 160 SMs in 8 GPCs in the full implementation (NVIDIA's Blackwell Ultra blog), 148 enabled = 74 TPCs.
  for (const char* id : {"nvidia/b200", "nvidia/gb200", "nvidia/b300"}) {
    const DeviceProfile b = vgpu::load_gpu(id);
    VCHECK_EQ(b.layout.gpcs, 8u);
    VCHECK_EQ(b.layout.tpcs, 74u);
    VCHECK(b.layout.counts_derived);
  }
  // GB203 (RTX 5080's die, 84 SMs in 7 GPCs) cut to 82 SMs.
  VCHECK_EQ(vgpu::load_gpu("nvidia/rtx-pro-4500").layout.gpcs, 7u);
  // The H100 PCIe is published with two GPC counts, 7 or 8, and keeps both.
  VCHECK_EQ(vgpu::load_gpu("nvidia/h100-pcie").layout.gpcs, 7u);
  VCHECK_EQ(vgpu::load_gpu("nvidia/h100-pcie").layout.gpcs_alt, 8u);
  VCHECK_EQ(vgpu::load_gpu("nvidia/h100-pcie").layout.alternative().gpcs, 8u);
  // A part whose GPC count NVIDIA does not give has none here: Rubin (224 SMs, GPCs not stated), GB10, Thor.
  for (const char* id : {"nvidia/vr200", "nvidia/gb10", "nvidia/thor"}) VCHECK(!vgpu::load_gpu(id).layout.known());
  VCHECK(vgpu::load_gpu("nvidia/gh200-480gb").layout.counts_derived);
  VCHECK(!vgpu::load_gpu("nvidia/h100").layout.counts_derived);
}

VTEST(layout_keys_say_what_they_rest_on_and_are_never_measured) {
  // No card of ours has run a cluster occupancy query, so the layout of a profile is documented (NVIDIA's own figure for the part)
  // or inferred (the die's, or another part's with the same SM count); a derived count is never documented.
  int checked = 0;
  for (const auto& id : vgpu::available_gpus()) {
    const DeviceProfile p = vgpu::load_gpu(id);
    if (!p.layout.known()) continue;
    std::vector<std::string> keys{"layout.gpcs", "layout.tpcs", "layout.sms_per_tpc"};
    if (p.layout.gpcs_alt) keys.push_back("layout.gpcs_alt");
    for (const auto& k : keys) {
      const auto c = p.provenance_of(k);
      VCHECK(c.has_value());
      if (!c) continue;
      VCHECK(*c == vgpu::Provenance::Documented || *c == vgpu::Provenance::Inferred);
      VCHECK((*c == vgpu::Provenance::Inferred) == p.layout.counts_derived);
      VCHECK(!p.evidence_of(k).empty());
    }
    ++checked;
  }
  VCHECK(checked >= 30);
  VCHECK(vgpu::load_gpu("nvidia/b200").provenance_of("layout.gpcs") == vgpu::Provenance::Inferred);
  VCHECK(vgpu::load_gpu("nvidia/h100").provenance_of("layout.gpcs") == vgpu::Provenance::Documented);
}

VTEST(a_second_gpc_count_needs_a_first_and_must_differ) {
  const std::string head = profile_with_telemetry("");
  auto bad = [&](const std::string& layout) {
    return VCAPTURE(Error, DeviceProfile::from_yaml(head + layout, "test-origin"));
  };
  VCHECK(bad("layout:\n  gpcs_alt: 8\n  tpcs: 66\n  sms_per_tpc: 2\n").code() == Err::ProfileParse);
  VCHECK(bad("layout:\n  gpcs: 8\n  gpcs_alt: 8\n  tpcs: 66\n  sms_per_tpc: 2\n").code() == Err::ProfileParse);
  VCHECK(bad("layout:\n  gpcs: 7\n  gpcs_alt: 99\n  tpcs: 66\n  sms_per_tpc: 2\n").code() == Err::ProfileParse);
  VCHECK(DeviceProfile::from_yaml(head + "layout:\n  gpcs: 7\n  gpcs_alt: 8\n  tpcs: 66\n  sms_per_tpc: 2\n", "t").layout.gpcs_alt == 8u);
}

VTEST(a_layout_that_does_not_add_up_is_refused) {
  // 66 TPCs of two SMs are the 132 multiprocessors; 67 are not.
  DeviceProfile ok = DeviceProfile::from_yaml(
      profile_with_telemetry("") + "layout:\n  gpcs: 8\n  tpcs: 66\n  sms_per_tpc: 2\n", "t");
  VCHECK(ok.layout.known());
  auto err = VCAPTURE(Error, DeviceProfile::from_yaml(
      profile_with_telemetry("") + "layout:\n  gpcs: 8\n  tpcs: 67\n  sms_per_tpc: 2\n", "test-origin"));
  VCHECK(err.code() == Err::ProfileParse);
  VCHECK_CONTAINS(err.what(), "multiprocessors");
}

VTEST(cluster_occupancy_follows_the_documented_rules) {
  using vgpu::exec::ClusterAnswer;
  using S = ClusterAnswer::Status;
  const DeviceProfile h = vgpu::load_gpu("nvidia/h100");   // GPCs of 18, 18, 16, 16, 16, 16, 16, 16 SMs (derived spread)
  const std::array<uint32_t, 3> none{0, 0, 0};
  auto active = [&](uint32_t size, uint32_t per_sm, bool nonportable = false) {
    return vgpu::exec::cluster_occupancy(h, true, true, {size, 1, 1}, none, nonportable, per_sm);
  };
  VCHECK_EQ(active(1, 1).value, 132);
  VCHECK_EQ(active(2, 1).value, 9 * 2 + 8 * 6);   // 66: every GPC splits into pairs
  VCHECK_EQ(active(4, 1).value, 4 * 2 + 4 * 6);   // 32
  VCHECK_EQ(active(8, 1).value, 2 * 2 + 2 * 6);   // 16
  VCHECK(active(16, 1, true).status == S::Ok);
  VCHECK_EQ(active(16, 1, true).value, 8);        // one cluster in each GPC
  VCHECK(active(16, 1).status == S::InvalidClusterSize);   // not without the opt-in
  VCHECK(active(17, 1, true).status == S::InvalidClusterSize);
  VCHECK_EQ(active(8, 0).value, 0);               // no block fits an SM: nothing is active
  VCHECK(active(4, 2).uses_layout);
  VCHECK(!active(1, 2).uses_layout);
  // Without a cluster dimension anywhere the call is an error on a part with clusters ...
  VCHECK(vgpu::exec::cluster_occupancy(h, true, false, none, none, false, 1).status == S::InvalidValue);
  // ... the kernel's own size is used, and must agree with the configuration's.
  VCHECK_EQ(vgpu::exec::cluster_occupancy(h, true, false, none, {2, 1, 1}, false, 1).value, 66);
  VCHECK(vgpu::exec::cluster_occupancy(h, true, true, {4, 1, 1}, {2, 1, 1}, false, 1).status == S::InvalidClusterSize);
  // The largest size: 8 by default and 16 for a kernel that allows it, a required size when the kernel has one.
  VCHECK_EQ(vgpu::exec::cluster_occupancy(h, false, false, none, none, false, 1).value, 8);
  VCHECK_EQ(vgpu::exec::cluster_occupancy(h, false, false, none, none, true, 1).value, 16);
  VCHECK_EQ(vgpu::exec::cluster_occupancy(h, false, false, none, {4, 2, 1}, false, 1).value, 8);
  // The H100 PCIe is published with 7 or 8 GPCs (57 TPCs): GPCs of 18 and 16 SMs, or of 16 and 14. A question is answered where both agree.
  const DeviceProfile pcie = vgpu::load_gpu("nvidia/h100-pcie");
  VCHECK_EQ(vgpu::exec::cluster_occupancy(pcie, true, true, {1, 1, 1}, none, false, 2).value, 228);
  VCHECK_EQ(vgpu::exec::cluster_occupancy(pcie, true, true, {2, 1, 1}, none, false, 2).value, 114);   // pairs: 57 TPCs either way
  VCHECK(vgpu::exec::cluster_occupancy(pcie, true, true, {2, 1, 1}, none, false, 2).uses_layout);
  VCHECK(vgpu::exec::cluster_occupancy(pcie, true, true, {4, 1, 1}, none, false, 1).status == S::NotSupported);   // 28 against 25
  VCHECK_EQ(vgpu::exec::cluster_occupancy(pcie, false, false, none, none, false, 2).value, 8);
  VCHECK_EQ(vgpu::exec::cluster_occupancy(pcie, false, false, none, none, true, 2).value, 16);   // 36 or 32 blocks in a GPC: 16 both
  VCHECK_EQ(vgpu::exec::cluster_occupancy(pcie, false, false, none, none, true, 1).value, 16);   // 18 or 16 blocks: 16 both
  // B200: 8 GPCs of 20, 20 and six of 18 SMs (74 TPCs, derived spread); inferred, so each answer says it is derived.
  const DeviceProfile b = vgpu::load_gpu("nvidia/b200");
  auto bact = [&](uint32_t size, uint32_t per_sm, bool nonportable = false) {
    return vgpu::exec::cluster_occupancy(b, true, true, {size, 1, 1}, none, nonportable, per_sm);
  };
  VCHECK_EQ(bact(1, 1).value, 148);
  VCHECK_EQ(bact(2, 1).value, 74);
  VCHECK_EQ(bact(4, 1).value, 5 + 5 + 4 * 6);
  VCHECK_EQ(bact(8, 1).value, 2 * 8);
  VCHECK_EQ(bact(16, 1, true).value, 8);
  VCHECK(bact(8, 1).uses_layout);
  VCHECK_EQ(vgpu::exec::cluster_occupancy(b, false, false, none, none, true, 1).value, 16);
  // Rubin's GPC count is not published: refused by name.
  const DeviceProfile r = vgpu::load_gpu("nvidia/vr200");
  VCHECK(vgpu::exec::cluster_occupancy(r, true, true, {2, 1, 1}, none, false, 1).status == S::NotSupported);
  // A part without clusters answers as the RTX 3060 does (measured): 0 unless a dimension is named.
  const DeviceProfile a = vgpu::load_gpu("nvidia/rtx3060");
  VCHECK(vgpu::exec::cluster_occupancy(a, true, false, none, none, false, 8).status == S::Ok);
  VCHECK_EQ(vgpu::exec::cluster_occupancy(a, true, false, none, none, false, 8).value, 0);
  VCHECK(vgpu::exec::cluster_occupancy(a, true, true, {1, 1, 1}, none, false, 8).status == S::InvalidClusterSize);
  VCHECK(vgpu::exec::cluster_occupancy(a, false, true, {2, 1, 1}, none, false, 8).status == S::InvalidClusterSize);
}

VTEST_MAIN

// ---- numerics, provenance, evidence (nvidia/docs/profiles.md, "Numerics and provenance") -------------------------------------

namespace {
using vgpu::Provenance;
using vgpu::TensorSum;

const char* const kAmpereNumerics =
    "numerics:\n  tensor_sum: ampere\n  tensor_sum_chunk: 8\n  tensor_sum_chunk_tf32: 4\n  tensor_sum_grid: 25\n";
const char* const kAllFour = "[numerics.tensor_sum, numerics.tensor_sum_chunk, numerics.tensor_sum_chunk_tf32, numerics.tensor_sum_grid]";

// The test card with these sections after its telemetry.
DeviceProfile with_sections(const std::string& sections) {
  return DeviceProfile::from_yaml(profile_with_telemetry("") + sections, "test-origin");
}
// The loader refuses it, and says `needle`.
void refused(const std::string& sections, const char* needle) {
  auto err = VCAPTURE(Error, with_sections(sections));
  VCHECK(err.code() == Err::ProfileParse);
  VCHECK_CONTAINS(err.what(), "test-origin");
  VCHECK_CONTAINS(err.what(), needle);
}
}  // namespace

VTEST(numerics_and_their_provenance_parse) {
  const DeviceProfile p = with_sections(std::string(kAmpereNumerics) +
                                        "provenance:\n"
                                        "  measured: [numerics.tensor_sum, numerics.tensor_sum_chunk, numerics.tensor_sum_grid, limits.multiprocessors]\n"
                                        "  inferred: [numerics.tensor_sum_chunk_tf32]\n"
                                        "  documented: [vram_bytes]\n"
                                        "  unknown: [telemetry.power_limit_w]\n"
                                        "evidence:\n"
                                        "  numerics: \"card: Test Card; driver: 1.2; toolkit: CUDA 13.0; date: 2026-11-15\"\n"
                                        "  numerics.tensor_sum_chunk_tf32: \"the model's number\"\n"
                                        "  limits.multiprocessors: \"read from the card\"\n"
                                        "  vram_bytes: \"data sheet\"\n");
  VCHECK(p.numerics.present);
  VCHECK(p.numerics.tensor_sum == TensorSum::Ampere);
  VCHECK_EQ(p.numerics.tensor_sum_chunk, 8u);
  VCHECK_EQ(p.numerics.tensor_sum_chunk_tf32, 4u);
  VCHECK_EQ(p.numerics.tensor_sum_grid, 25);
  VCHECK(p.numerics.tensor_sum_published == TensorSum::Sequential);
  VCHECK_EQ(p.provenance.size(), size_t{7});
  VCHECK(p.provenance_of("numerics.tensor_sum") == Provenance::Measured);
  VCHECK(p.provenance_of("numerics.tensor_sum_chunk_tf32") == Provenance::Inferred);
  VCHECK(p.provenance_of("limits.multiprocessors") == Provenance::Measured);
  VCHECK(p.provenance_of("vram_bytes") == Provenance::Documented);
  VCHECK(p.provenance_of("telemetry.power_limit_w") == Provenance::Unknown);
  // A key's own evidence, else its section's; none for a key nothing was said of.
  VCHECK_EQ(p.evidence_of("numerics.tensor_sum"), "card: Test Card; driver: 1.2; toolkit: CUDA 13.0; date: 2026-11-15");
  VCHECK_EQ(p.evidence_of("numerics.tensor_sum_chunk_tf32"), "the model's number");
  VCHECK_EQ(p.evidence_of("vram_bytes"), "data sheet");
  VCHECK_EQ(p.evidence_of("telemetry.power_limit_w"), "");
  // An untagged key outside numerics has no per-key class: the verified flag is not turned into one.
  VCHECK(p.verified);
  VCHECK(!p.provenance_of("limits.registers_per_block").has_value());
  VCHECK(!p.provenance_of("warp_size").has_value());

  // The Hopper numbers, and a device with only a published model.
  const DeviceProfile h = with_sections("numerics:\n  tensor_sum: hopper\n  tensor_sum_chunk: 16\n  tensor_sum_chunk_tf32: 8\n  tensor_sum_grid: 26\n"
                                        "provenance:\n  inferred: " + std::string(kAllFour) + "\nevidence:\n  numerics: \"same capability\"\n");
  VCHECK(h.numerics.tensor_sum == TensorSum::Hopper && h.numerics.tensor_sum_chunk == 16u && h.numerics.tensor_sum_chunk_tf32 == 8u &&
         h.numerics.tensor_sum_grid == 26);
  const DeviceProfile b = with_sections("numerics:\n  tensor_sum: sequential\n  tensor_sum_published: hopper\n"
                                        "provenance:\n  unknown: [numerics.tensor_sum]\n  inferred: [numerics.tensor_sum_published]\n"
                                        "evidence:\n  numerics.tensor_sum_published: \"two papers\"\n");
  VCHECK(b.numerics.present && b.numerics.tensor_sum == TensorSum::Sequential && b.numerics.tensor_sum_published == TensorSum::Hopper);
  VCHECK_EQ(b.numerics.tensor_sum_chunk, 0u);
  VCHECK(b.provenance_of("numerics.tensor_sum") == Provenance::Unknown);   // (unknown needs no evidence)

  // No numerics section: the sequential sum, nothing published, nothing tagged.
  const DeviceProfile none = with_sections("");
  VCHECK(!none.numerics.present && none.numerics.tensor_sum == TensorSum::Sequential && none.numerics.tensor_sum_published == TensorSum::Sequential);
  VCHECK(none.provenance.empty() && none.evidence.empty());
}

VTEST(a_provenance_class_that_is_not_one_of_the_four_is_refused) {
  const std::string ev = "evidence:\n  numerics: \"a card\"\n";
  refused(std::string(kAmpereNumerics) + "provenance:\n  verified: " + kAllFour + "\n" + ev, "unknown class 'verified'");
  refused(std::string(kAmpereNumerics) + "provenance:\n  Measured: " + kAllFour + "\n" + ev, "unknown class 'Measured'");
  refused(std::string(kAmpereNumerics) + "provenance:\n  measured: " + kAllFour + "\n  guessed: [vram_bytes]\n" + ev, "unknown class 'guessed'");
  // ... and each of the four is accepted.
  for (const char* cls : {"measured", "documented", "inferred", "unknown"})
    VCHECK(with_sections(std::string(kAmpereNumerics) + "provenance:\n  " + cls + ": " + kAllFour + "\n" + ev).provenance.size() == 4u);
}

VTEST(a_key_carries_one_provenance_class) {
  const std::string ev = "evidence:\n  numerics: \"a card\"\n  vram_bytes: \"a sheet\"\n";
  // In two classes.
  refused(std::string(kAmpereNumerics) + "provenance:\n  measured: " + kAllFour + "\n  inferred: [numerics.tensor_sum_grid]\n" + ev, "'numerics.tensor_sum_grid' is tagged twice");
  refused(std::string(kAmpereNumerics) + "provenance:\n  measured: " + kAllFour + "\n  documented: [vram_bytes]\n  unknown: [vram_bytes]\n" + ev,
          "'vram_bytes' is tagged twice");
  // Twice in one class.
  refused(std::string(kAmpereNumerics) + "provenance:\n  measured: [numerics.tensor_sum, numerics.tensor_sum, numerics.tensor_sum_chunk, numerics.tensor_sum_chunk_tf32, numerics.tensor_sum_grid]\n" + ev,
          "'numerics.tensor_sum' is tagged twice");
  // A class written twice, a numerics key written twice: the YAML subset has no duplicate keys.
  refused(std::string(kAmpereNumerics) + "provenance:\n  measured: " + kAllFour + "\n  measured: [vram_bytes]\n" + ev, "duplicate key: measured");
  refused(std::string(kAmpereNumerics) + "  tensor_sum: hopper\nprovenance:\n  measured: " + kAllFour + "\n" + ev, "duplicate key: tensor_sum");
}

VTEST(every_numerics_key_must_have_a_provenance_class) {
  const std::string ev = "evidence:\n  numerics: \"a card\"\n";
  // No provenance at all; one key of four missing; the published model untagged.
  refused(kAmpereNumerics, "numerics.tensor_sum has no provenance class");
  refused(std::string(kAmpereNumerics) + "provenance:\n  measured: [numerics.tensor_sum, numerics.tensor_sum_chunk, numerics.tensor_sum_chunk_tf32]\n" + ev,
          "numerics.tensor_sum_grid has no provenance class");
  refused("numerics:\n  tensor_sum: sequential\n  tensor_sum_published: hopper\nprovenance:\n  unknown: [numerics.tensor_sum]\n",
          "numerics.tensor_sum_published has no provenance class");
  refused("numerics:\n  tensor_sum: sequential\n", "numerics.tensor_sum has no provenance class");
}

VTEST(a_provenance_claim_names_a_real_key_and_its_evidence) {
  const std::string tagged = std::string(kAmpereNumerics) + "provenance:\n  measured: " + kAllFour + "\n";
  const std::string ev = "evidence:\n  numerics: \"a card\"\n";
  // A key the profile does not have (a typing mistake would otherwise tag nothing).
  refused(tagged + "  documented: [limits.multiprocesors]\n" + ev, "'limits.multiprocesors', a key this profile does not have");
  refused(tagged + "  documented: [limits]\n" + ev, "'limits', a key this profile does not have");
  // measured, documented and inferred are claims and say what they rest on; unknown need not.
  refused(tagged, "'numerics.tensor_sum' is measured and has no evidence");
  refused(tagged + "  documented: [vram_bytes]\n" + ev, "'vram_bytes' is documented and has no evidence");
  VCHECK(with_sections(tagged + "  unknown: [vram_bytes]\n" + ev).provenance_of("vram_bytes") == Provenance::Unknown);
  // Evidence for something nothing tags.
  refused(tagged + ev + "  limits.multiprocessors: \"read\"\n", "'limits.multiprocessors' is neither a key that provenance tags");
  refused(tagged + ev + "  telemetry: \"read\"\n", "'telemetry' is neither a key that provenance tags");
}

VTEST(numerics_the_engines_do_not_implement_are_refused) {
  const std::string tail = std::string("provenance:\n  measured: ") + kAllFour + "\nevidence:\n  numerics: \"a card\"\n";
  // (volta was refused here until 2026-12-08, when the Tesla V100's chunks of 4 became a rule: tc86's general form already ran them.)
  refused("numerics:\n  tensor_sum: volta\n  tensor_sum_chunk: 8\n  tensor_sum_chunk_tf32: 4\n  tensor_sum_grid: 25\n" + tail, "the engines have no such sum");
  refused("numerics:\n  tensor_sum: volta\n  tensor_sum_chunk: 4\n  tensor_sum_chunk_tf32: 4\n  tensor_sum_grid: 25\n" + tail, "the engines have no such sum");
  refused("numerics:\n  tensor_sum: turing\n  tensor_sum_chunk: 4\n  tensor_sum_chunk_tf32: 4\n  tensor_sum_grid: 24\n" + tail, "must be sequential, ampere, hopper or volta");
  VCHECK(with_sections("numerics:\n  tensor_sum: volta\n  tensor_sum_chunk: 4\n  tensor_sum_chunk_tf32: 4\n  tensor_sum_grid: 24\n" + tail).numerics.tensor_sum == TensorSum::Volta);
  // Numbers that are not the named model's: each of the three.
  refused("numerics:\n  tensor_sum: ampere\n  tensor_sum_chunk: 16\n  tensor_sum_chunk_tf32: 4\n  tensor_sum_grid: 25\n" + tail, "the engines have no such sum");
  refused("numerics:\n  tensor_sum: ampere\n  tensor_sum_chunk: 8\n  tensor_sum_chunk_tf32: 8\n  tensor_sum_grid: 25\n" + tail, "the engines have no such sum");
  refused("numerics:\n  tensor_sum: hopper\n  tensor_sum_chunk: 16\n  tensor_sum_chunk_tf32: 8\n  tensor_sum_grid: 25\n" + tail, "the engines have no such sum");
  refused("numerics:\n  tensor_sum: ampere\n  tensor_sum_chunk: 8\n  tensor_sum_grid: 25\n" + tail, "missing required key: tensor_sum_chunk_tf32");
  // The sequential sum has no numbers; a published model is only for a device without one of its own, and is a model.
  refused("numerics:\n  tensor_sum: sequential\n  tensor_sum_chunk: 1\nprovenance:\n  unknown: [numerics.tensor_sum, numerics.tensor_sum_chunk]\n",
          "numerics.tensor_sum_chunk has no meaning with tensor_sum: sequential");
  refused(std::string(kAmpereNumerics) + "  tensor_sum_published: hopper\n" + tail, "needs tensor_sum: sequential");
  refused("numerics:\n  tensor_sum: sequential\n  tensor_sum_published: sequential\nprovenance:\n  unknown: [numerics.tensor_sum, numerics.tensor_sum_published]\n",
          "tensor_sum_published must be ampere or hopper");
  refused("numerics:\n  tensor_sum: sequential\n  tensor_sum_published: volta\nprovenance:\n  unknown: [numerics.tensor_sum, numerics.tensor_sum_published]\n",
          "tensor_sum_published must be ampere or hopper");
  // A key the schema does not have, and a section that is not a map.
  refused(std::string(kAmpereNumerics) + "  tensor_sum_rounding: nearest\n" + tail, "numerics: unknown key 'tensor_sum_rounding'");
  refused("numerics: ampere\n", "'numerics' must be a map");
}

VTEST(the_tensor_sum_is_an_nvidia_property_and_a_placeholder_is_unknown) {
  // An AMD profile cannot carry the NVIDIA numerics (nothing on the AMD side would read them).
  const std::string amd = R"(
id: amd/testcard
vendor: amd
model: "Test Card"
architecture: cdna3
gcn_arch: "gfx942"
warp_size: 64
vram_bytes: 1073741824
verified: false
limits:
  max_threads_per_block: 1024
  max_block_dim: [1024, 1024, 1024]
  max_grid_dim: [2147483647, 65536, 65536]
  shared_mem_per_block_bytes: 65536
  shared_mem_per_block_optin_bytes: 65536
  multiprocessors: 304
)";
  VCHECK(DeviceProfile::from_yaml(amd, "amd-origin").provenance.empty());
  auto err = VCAPTURE(Error, DeviceProfile::from_yaml(amd + "numerics:\n  tensor_sum: sequential\nprovenance:\n  unknown: [numerics.tensor_sum]\n", "amd-origin"));
  VCHECK(err.code() == Err::ProfileParse);
  VCHECK_CONTAINS(err.what(), "an amd profile cannot carry it");
  // ... and may tag its own keys.
  const DeviceProfile a = DeviceProfile::from_yaml(amd + "provenance:\n  measured: [gcn_arch, limits.multiprocessors]\nevidence:\n  gcn_arch: \"rocminfo\"\n  limits: \"HIP\"\n", "amd-origin");
  VCHECK(a.provenance_of("gcn_arch") == Provenance::Measured && a.evidence_of("limits.multiprocessors") == "HIP");

  // A key in `placeholders` is unknown without being tagged, and cannot be tagged anything else.
  const DeviceProfile ph = with_sections("placeholders: [limits.max_blocks_per_sm]\n");
  VCHECK(ph.provenance_of("limits.max_blocks_per_sm") == Provenance::Unknown);
  VCHECK(with_sections("placeholders: [limits.max_blocks_per_sm]\nprovenance:\n  unknown: [limits.max_blocks_per_sm]\n")
             .provenance_of("limits.max_blocks_per_sm") == Provenance::Unknown);
  refused("placeholders: [limits.max_blocks_per_sm]\nprovenance:\n  measured: [limits.max_blocks_per_sm]\nevidence:\n  limits: \"x\"\n",
          "is in placeholders, so it can only be unknown, not measured");
  const DeviceProfile intel = vgpu::load_gpu("intel/arc-b580");
  VCHECK(!intel.placeholders.empty() && !intel.numerics.present);
  for (const auto& key : intel.placeholders) VCHECK(intel.provenance_of(key) == Provenance::Unknown);
}

// Every profile in the binary: it loads (so every numerics key it has is tagged, and every claim has evidence: the loader refuses
// the profile otherwise), every NVIDIA profile says which sum its tensor core makes, and the class of that statement is the one
// the evidence held on 2026-11-15 supports. A card run that moves a profile from inferred or unknown to measured changes its
// file and its row here together.
VTEST(every_builtin_profile_tags_its_numerics) {
  struct Row {
    const char* id;
    Provenance tensor_sum;
  };
  const Provenance M = Provenance::Measured, I = Provenance::Inferred, U = Provenance::Unknown;
  // measured: the card of the profile's own model was run (docs/matrix-numerics.md, "Card runs behind the table").
  // inferred: another model of the same compute capability was. unknown: no card of the compute capability was.
  // RE-RECORDED 2026-11-17: nvidia/rtx-pro-6000-server went unknown -> measured (an RTX PRO 6000 Blackwell Server Edition was run: driver 595.112.07,
  // nvcc 13.0.88 and 13.2.51, the Hopper rule bit for bit), and nvidia/rtx5090, rtx-pro-4500, rtx-pro-6000 and rtx-pro-6000-max-q went unknown -> inferred
  // from it (the counts 7/22/9 -> 8/26/4). b300, vr200, thor and gb10 stay unknown.
  // RE-RECORDED 2026-11-16: nvidia/b200 and nvidia/gb200 went unknown -> inferred (and the counts 20/11 -> 22/9). Reason: they now sum by the Hopper
  // rule, which the 20,000 vectors Khattak and Mikaitis recorded on a B200 reproduce (docs/numerics/tcpapers.md): data of others, not a card run by us.
  const Row rows[] = {
      {"nvidia/rtx3060", M}, {"nvidia/a10g", M}, {"nvidia/t4", M}, {"nvidia/l4", M}, {"nvidia/l40s", M}, {"nvidia/a100-sxm4-40gb", M}, {"nvidia/h100-pcie", M},
      {"nvidia/v100", M},                                                                                                         // 7.0 (a Tesla V100-SXM2-32GB, 2026-12-08)
      {"nvidia/rtx2080ti", M},                                                                                                    // 7.5
      {"nvidia/a100", I}, {"nvidia/a100-80gb-pcie", I}, {"nvidia/a30", I},                                                        // 8.0
      {"nvidia/a10", I}, {"nvidia/a40", I}, {"nvidia/rtx-a5000", I}, {"nvidia/rtx-a6000", M}, {"nvidia/rtx3070", M}, {"nvidia/rtx3080ti", M}, {"nvidia/rtx3090", M},   // 8.6
      {"nvidia/l40", I}, {"nvidia/rtx4080", M}, {"nvidia/rtx4090", M}, {"nvidia/rtx6000-ada", I},                                 // 8.9
      {"nvidia/h100", M}, {"nvidia/h100-nvl", I}, {"nvidia/h200", I}, {"nvidia/h200-nvl", I}, {"nvidia/gh200-480gb", I},          // 9.0
      {"nvidia/b200", M}, {"nvidia/gb200", I}, {"nvidia/b300", U}, {"nvidia/vr200", U}, {"nvidia/thor", U},                       // 10.x, 11.0
      {"nvidia/rtx5090", M}, {"nvidia/rtx-pro-4500", I}, {"nvidia/rtx-pro-6000", I}, {"nvidia/rtx-pro-6000-server", M}, {"nvidia/rtx-pro-6000-max-q", I}, {"nvidia/gb10", U}};   // 12.x
  int nvidia = 0, measured = 0, inferred = 0, unknown = 0;
  auto ids = vgpu::available_gpus();
  for (const auto& id : vgpu::available_engine_gpus()) ids.push_back(id);
  for (const auto& id : ids) {
    const DeviceProfile p = vgpu::load_gpu(id);
    // Tagged numerics, on every vendor's profile.
    for (const auto& [key, cls] : p.provenance) {
      if (cls != Provenance::Unknown && p.evidence_of(key).empty()) throw vtest::Failure(id + ": " + key + " has a class and no evidence");
    }
    if (p.vendor != "nvidia") {
      VCHECK(!p.numerics.present);   // no AMD or Intel arithmetic is in a profile (and none is measured)
      for (const auto& [key, cls] : p.provenance) VCHECK(key.rfind("numerics.", 0) != 0);
      continue;
    }
    ++nvidia;
    if (!p.numerics.present) throw vtest::Failure(id + " has no numerics section");
    const auto sum = p.provenance_of("numerics.tensor_sum");
    if (!sum) throw vtest::Failure(id + ": numerics.tensor_sum is untagged");
    const bool chunked = vgpu::tensor_sum_rule(p.numerics.tensor_sum) != nullptr;
    for (const char* key : {"numerics.tensor_sum_chunk", "numerics.tensor_sum_chunk_tf32", "numerics.tensor_sum_grid"})
      if (p.provenance_of(key).has_value() != chunked) throw vtest::Failure(id + ": " + key + " tagged or not against its model");
    if ((p.numerics.tensor_sum_published != TensorSum::Sequential) != p.provenance_of("numerics.tensor_sum_published").has_value())
      throw vtest::Failure(id + ": numerics.tensor_sum_published tagged or not against its value");
    const Row* row = nullptr;
    for (const Row& r : rows)
      if (id == r.id) row = &r;
    if (!row) throw vtest::Failure(id + " has no row in this test: say what its tensor sum rests on");
    if (*sum != row->tensor_sum) throw vtest::Failure(id + ": numerics.tensor_sum is " + vgpu::provenance_name(*sum) + ", this test says " + vgpu::provenance_name(row->tensor_sum));
    // A model in force by default is measured or inferred, never unknown; the sequential stand-in is unknown, never a claim.
    VCHECK(chunked == (*sum != Provenance::Unknown));
    // A published model is somebody else's: inferred, whatever the profile's own class.
    if (p.numerics.tensor_sum_published != TensorSum::Sequential) VCHECK(p.provenance_of("numerics.tensor_sum_published") == Provenance::Inferred);
    // Measured means this model's card: the evidence names it.
    if (*sum == Provenance::Measured) {
      VCHECK_CONTAINS(p.evidence_of("numerics.tensor_sum"), "card: " + p.model + " (this model)");
      VCHECK_CONTAINS(p.evidence_of("numerics.tensor_sum"), "date: ");
      VCHECK_CONTAINS(p.evidence_of("numerics.tensor_sum"), "driver: ");
      VCHECK_CONTAINS(p.evidence_of("numerics.tensor_sum"), "toolkit: ");
      // (verified: true means the card's limits were read too. The Tesla V100 and the seven cards run 2026-12-17 (the B200's limits were read too, so it is verified) (nvidia/tests/data/card/<gpu>/fttn)
      // were run for their tensor-core sum only: their other values are public, unmeasured ones.)
      static const char* const sum_only[] = {"nvidia/v100", "nvidia/rtx-a6000", "nvidia/rtx2080ti", "nvidia/rtx3070", "nvidia/rtx3090",
                                             "nvidia/rtx4080", "nvidia/rtx4090", "nvidia/rtx5090"};
      bool sum_only_card = false;
      for (const char* s : sum_only) sum_only_card = sum_only_card || id == s;
      VCHECK(p.verified || sum_only_card);
    }
    measured += *sum == Provenance::Measured, inferred += *sum == Provenance::Inferred, unknown += *sum == Provenance::Unknown;
  }
  VCHECK_EQ(nvidia, 39);
  VCHECK_EQ(static_cast<int>(std::size(rows)), 39);
  VCHECK_EQ(measured, 19);   // 11 + seven cards run 2026-12-17 (nvidia/tests/data/card/<gpu>/fttn/fit.txt): rtx-a6000, rtx3070, rtx3090, rtx4080, rtx4090, rtx5090, rtx2080ti; + the B200
  VCHECK_EQ(inferred, 16);
  VCHECK_EQ(unknown, 4);
  // A Turing card has no tf32 form, so the T4's tf32 chunk is the model's number and not its own measurement.
  VCHECK(vgpu::load_gpu("nvidia/t4").provenance_of("numerics.tensor_sum_chunk_tf32") == Provenance::Inferred);
  VCHECK(vgpu::load_gpu("nvidia/t4").provenance_of("numerics.tensor_sum_chunk") == Provenance::Measured);
  // The two Radeon cards that were read: what HIP reported on the card is measured, what no tool reports is not.
  for (const char* id : {"amd/rx6800", "amd/rx6700xt"}) {
    const DeviceProfile p = vgpu::load_gpu(id);
    VCHECK(p.provenance_of("limits.multiprocessors") == Provenance::Measured);
    VCHECK(p.provenance_of("limits.max_blocks_per_sm") == Provenance::Inferred);
    VCHECK_CONTAINS(p.evidence_of("limits.multiprocessors"), "amd/registers/measurements/");
    VCHECK(!p.provenance_of("features.tensor_cores").has_value());
  }
  // The RX 6900 XT is the RX 6800's ISA and die and no card of ours: its limits are the measured ones, tagged inferred (issue #725).
  {
    const DeviceProfile p = vgpu::load_gpu("amd/rx6900xt");
    const DeviceProfile q = vgpu::load_gpu("amd/rx6800");
    VCHECK(p.provenance_of("limits.registers_per_sm") == Provenance::Inferred);
    VCHECK_CONTAINS(p.evidence_of("limits.registers_per_sm"), "amd/registers/measurements/rx6800");
    VCHECK(!p.provenance_of("limits.multiprocessors").has_value());   // (its own: 40 workgroup processors, not the RX 6800's 30)
    VCHECK_EQ(p.limits.registers_per_sm, q.limits.registers_per_sm);
    VCHECK_EQ(p.limits.registers_per_block, q.limits.registers_per_block);
    VCHECK_EQ(p.limits.shared_mem_per_sm, q.limits.shared_mem_per_sm);
    VCHECK_EQ(p.limits.max_registers_per_thread, q.limits.max_registers_per_thread);
    VCHECK(p.limits.max_grid_dim[1] == q.limits.max_grid_dim[1] && p.limits.max_grid_dim[2] == q.limits.max_grid_dim[2]);
  }
  // No other AMD profile claims anything per key.
  for (const char* id : {"amd/mi250x", "amd/mi300x", "amd/mi325x", "amd/mi350x", "amd/mi455x", "amd/rx7900xtx", "amd/rx9070xt"})
    VCHECK(vgpu::load_gpu(id).provenance.empty());
}

// The FP8 sum (numerics.tensor_sum_fp8, include/vgpu/exec/tc_fp8.hpp): optional, named, written out with its numbers, and only the sums the engines implement.
VTEST(the_fp8_sum_is_named_with_its_numbers_and_only_the_implemented_ones_are_accepted) {
  const std::string fp8_keys = "numerics.tensor_sum_fp8, numerics.tensor_sum_fp8_chunk, numerics.tensor_sum_fp8_grid, numerics.tensor_sum_fp8_out_bits";
  const auto tail = [&](bool numbers) {
    return std::string("provenance:\n  inferred: [numerics.tensor_sum, numerics.tensor_sum_chunk, numerics.tensor_sum_chunk_tf32, numerics.tensor_sum_grid, ") +
           (numbers ? fp8_keys : "numerics.tensor_sum_fp8") + "]\nevidence:\n  numerics: \"data recorded by others\"\n";
  };
  const std::string ada = "  tensor_sum_fp8: ada\n  tensor_sum_fp8_chunk: 16\n  tensor_sum_fp8_grid: 14\n  tensor_sum_fp8_out_bits: 13\n";
  const DeviceProfile p = with_sections(std::string(kAmpereNumerics) + ada + tail(true));
  VCHECK(p.numerics.tensor_sum_fp8 == vgpu::Fp8Sum::Ada);
  VCHECK_EQ(p.numerics.tensor_sum_fp8_chunk, 16u);
  VCHECK_EQ(p.numerics.tensor_sum_fp8_grid, 14);
  VCHECK_EQ(p.numerics.tensor_sum_fp8_out_bits, 13);
  VCHECK(p.provenance_of("numerics.tensor_sum_fp8_grid") == Provenance::Inferred);
  // absent: the sequential sum, numbers zero
  const DeviceProfile q = with_sections(std::string(kAmpereNumerics) + "provenance:\n  measured: " + kAllFour + "\nevidence:\n  numerics: \"a card\"\n");
  VCHECK(q.numerics.tensor_sum_fp8 == vgpu::Fp8Sum::Sequential && q.numerics.tensor_sum_fp8_chunk == 0 && q.numerics.tensor_sum_fp8_grid == 0);
  // via_f16 has no numbers of its own, and rides on the f16 rule
  const DeviceProfile v = with_sections(std::string(kAmpereNumerics) + "  tensor_sum_fp8: via_f16\n" + tail(false));
  VCHECK(v.numerics.tensor_sum_fp8 == vgpu::Fp8Sum::ViaF16);
  refused(std::string(kAmpereNumerics) + "  tensor_sum_fp8: via_f16\n  tensor_sum_fp8_grid: 14\n" + tail(true), "have no meaning with tensor_sum_fp8: via_f16");
  refused("numerics:\n  tensor_sum: sequential\n  tensor_sum_fp8: via_f16\nprovenance:\n  unknown: [numerics.tensor_sum, numerics.tensor_sum_fp8]\n", "needs a tensor_sum that is not sequential");
  // numbers that are not the named sum's, a missing number, an unknown name, numbers without a name, an untagged key
  refused(std::string(kAmpereNumerics) + "  tensor_sum_fp8: ada\n  tensor_sum_fp8_chunk: 16\n  tensor_sum_fp8_grid: 15\n  tensor_sum_fp8_out_bits: 13\n" + tail(true), "the engines have no such sum");
  refused(std::string(kAmpereNumerics) + "  tensor_sum_fp8: ada\n  tensor_sum_fp8_chunk: 8\n  tensor_sum_fp8_grid: 14\n  tensor_sum_fp8_out_bits: 13\n" + tail(true), "the engines have no such sum");
  refused(std::string(kAmpereNumerics) + "  tensor_sum_fp8: ada\n  tensor_sum_fp8_chunk: 16\n  tensor_sum_fp8_grid: 14\n" + tail(true), "missing required key: tensor_sum_fp8_out_bits");
  refused(std::string(kAmpereNumerics) + "  tensor_sum_fp8: hopper\n" + tail(false), "must be sequential, ada, via_f16 or sm120");
  // sm120: one chunk of 32, grid 26, 23 result bits (an RTX PRO 6000's plain FP8 mma.sync)
  const std::string sm120 = "  tensor_sum_fp8: sm120\n  tensor_sum_fp8_chunk: 32\n  tensor_sum_fp8_grid: 26\n  tensor_sum_fp8_out_bits: 23\n";
  const DeviceProfile s = with_sections(std::string(kAmpereNumerics) + sm120 + tail(true));
  VCHECK(s.numerics.tensor_sum_fp8 == vgpu::Fp8Sum::Sm120);
  VCHECK_EQ(s.numerics.tensor_sum_fp8_chunk, 32u);
  VCHECK_EQ(s.numerics.tensor_sum_fp8_grid, 26);
  VCHECK_EQ(s.numerics.tensor_sum_fp8_out_bits, 23);
  refused(std::string(kAmpereNumerics) + "  tensor_sum_fp8: sm120\n  tensor_sum_fp8_chunk: 32\n  tensor_sum_fp8_grid: 14\n  tensor_sum_fp8_out_bits: 23\n" + tail(true), "the engines have no such sum");
  refused(std::string(kAmpereNumerics) + "  tensor_sum_fp8: sm120\n  tensor_sum_fp8_chunk: 16\n  tensor_sum_fp8_grid: 26\n  tensor_sum_fp8_out_bits: 23\n" + tail(true), "the engines have no such sum");
  refused(std::string(kAmpereNumerics) + "  tensor_sum_fp8_chunk: 16\n" + tail(true), "need numerics.tensor_sum_fp8");
  refused(std::string(kAmpereNumerics) + ada + tail(false), "numerics.tensor_sum_fp8_chunk has no provenance class");
}

// The FP8 sum of wgmma (numerics.tensor_sum_wgmma_fp8): optional, named, written out with its numbers, and only the sum the engines implement.
VTEST(the_wgmma_fp8_sum_is_named_with_its_numbers_and_only_the_implemented_one_is_accepted) {
  const std::string keys = "numerics.tensor_sum_wgmma_fp8, numerics.tensor_sum_wgmma_fp8_chunk, numerics.tensor_sum_wgmma_fp8_grid, numerics.tensor_sum_wgmma_fp8_out_bits";
  const auto tail = [&](bool numbers) {
    return std::string("provenance:\n  inferred: [numerics.tensor_sum, numerics.tensor_sum_chunk, numerics.tensor_sum_chunk_tf32, numerics.tensor_sum_grid, ") +
           (numbers ? keys : "numerics.tensor_sum_wgmma_fp8") + "]\nevidence:\n  numerics: \"data recorded by others\"\n";
  };
  const std::string hopper = "  tensor_sum_wgmma_fp8: hopper\n  tensor_sum_wgmma_fp8_chunk: 32\n  tensor_sum_wgmma_fp8_grid: 14\n  tensor_sum_wgmma_fp8_out_bits: 13\n";
  const DeviceProfile p = with_sections(std::string(kAmpereNumerics) + hopper + tail(true));
  VCHECK(p.numerics.tensor_sum_wgmma_fp8 == vgpu::WgmmaFp8Sum::Hopper);
  VCHECK_EQ(p.numerics.tensor_sum_wgmma_fp8_chunk, 32u);
  VCHECK_EQ(p.numerics.tensor_sum_wgmma_fp8_grid, 14);
  VCHECK_EQ(p.numerics.tensor_sum_wgmma_fp8_out_bits, 13);
  VCHECK(p.provenance_of("numerics.tensor_sum_wgmma_fp8_grid") == Provenance::Inferred);
  const DeviceProfile q = with_sections(std::string(kAmpereNumerics) + "  tensor_sum_wgmma_fp8: sequential\n" + tail(false));
  VCHECK(q.numerics.tensor_sum_wgmma_fp8 == vgpu::WgmmaFp8Sum::Sequential && q.numerics.tensor_sum_wgmma_fp8_chunk == 0);
  refused(std::string(kAmpereNumerics) + "  tensor_sum_wgmma_fp8: sequential\n  tensor_sum_wgmma_fp8_grid: 14\n" + tail(true), "have no meaning with tensor_sum_wgmma_fp8: sequential");
  refused(std::string(kAmpereNumerics) + "  tensor_sum_wgmma_fp8: hopper\n  tensor_sum_wgmma_fp8_chunk: 16\n  tensor_sum_wgmma_fp8_grid: 14\n  tensor_sum_wgmma_fp8_out_bits: 13\n" + tail(true),
          "the engines have no such sum");
  refused(std::string(kAmpereNumerics) + "  tensor_sum_wgmma_fp8: ada\n" + tail(false), "must be sequential or hopper");
  refused(std::string(kAmpereNumerics) + "  tensor_sum_wgmma_fp8_chunk: 32\n" + tail(true), "need numerics.tensor_sum_wgmma_fp8");
  refused(std::string(kAmpereNumerics) + hopper + tail(false), "numerics.tensor_sum_wgmma_fp8_chunk has no provenance class");
}
