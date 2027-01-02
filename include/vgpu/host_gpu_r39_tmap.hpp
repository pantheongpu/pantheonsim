// Round 39 part f (patch 0246, docs/frameworks-r39.md): VGPU_HOST_GPU_TMAP=1 (off when not set; read through r28_env), turbo mode: kernels that copy through a
// tensor map (cp.async.bulk.tensor: XLA's Triton products for sm_120) on an sm_120 card that simulates an sm_120 one.
//
// The 128 bytes cuTensorMapEncodeTiled writes were the simulator's own layout (vgpu/exec/tensormap.hpp), so a kernel that reads one could not run on the card.
// With the switch on the shim writes the bytes NVIDIA's driver writes. The simulator's layout already had the fields tensormap.replace reaches where the card has
// them; what differs [measured: driver 620.70, RTX PRO 6000, scripts/r39-frameworks/tmapsame.cpp: every map the shim makes against cuTensorMapEncodeTiled's, docs/frameworks-r39.md]:
//   0x08  bits 17-18 the L2 promotion; bit 21 (the allocation class) set when the leading dimensions that lie without a gap (one or more) hold 128 KiB or more
//   0x34  bits 3i..3i+2 hold the element stride LESS ONE (the simulator's layout holds it as it is, 8 as 0), dimension 0's too
//   0x40  the element's bytes (0 for the packed types) times the product of box[i] / element stride[i] (rounded down)
//   0x48  16 without a swizzle, else 8 times its span (256, 512, 1024)
//   every other byte from 0x3c on is zero: no magic value
// The simulator reads both forms, so a launch that stays with it runs as before. An im2col map keeps the simulator's layout: the scan refuses the instructions
// that read one. (An interleaved layout and the 8-byte flip make no map at all: the shim answers NOT_SUPPORTED, as before.)
//
// A kernel's bulk stores to global memory are not `st` instructions: the card's write map does not see them. A module that has one is not recorded (every
// tracked chunk is the card's after its launch, as for a module the rewrite cannot read).
// No driver and no runtime in this header (tests/unit/test_turbo_tmap_r39.cpp).
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r39tm {

inline bool on_value(const char* v) { return v && v[0] == '1' && !v[1]; }
inline bool on() {
  static const bool v = on_value(r28_env("VGPU_HOST_GPU_TMAP"));
  return v;
}

// Whether 128 bytes without the simulator's magic value are a map in the card's form: what no map has set is zero, and 0x48 is one of its four values.
// (0x40 is not checked: tensormap.replace on the card changes a box and leaves it.)
inline bool card_form(const uint8_t* b) {
  uint32_t w[32];
  std::memcpy(w, b, sizeof w);
  if (w[15] || w[17]) return false;
  for (int i = 19; i < 32; ++i)
    if (w[i]) return false;
  return w[18] == 16 || w[18] == 256 || w[18] == 512 || w[18] == 1024;
}

// Bit 21 as the driver sets it for CU_TENSOR_MAP_ALLOC_CLASS_AUTO. stride[i] is dimension i's (stride[0] the element's bytes, 0 for a packed
// type, which never has the bit).
inline bool large_class(uint32_t rank, const uint64_t* dim, const uint64_t* stride) {
  uint64_t bytes = stride[0] * dim[0];
  for (uint32_t n = 1; n < rank && stride[n] == bytes && bytes < (uint64_t{1} << 40); ++n) bytes *= dim[n];
  return bytes >= 128 * 1024;
}

// The text's own architecture is sm_120 or a variant of it (`.target sm_120a, ...`).
inline bool target_120(std::string_view text) {
  const size_t at = text.substr(0, 4096).find(".target");
  if (at == std::string_view::npos) return false;
  const size_t s = text.find("sm_", at);
  return s != std::string_view::npos && s - at < 16 && text.substr(s, 6) == "sm_120";
}
// The forms the switch adds (scan_ptx_for_card's `card_forms`): what the card holds for the launch alone (a warp's elected lane) and the bulk copies of a block,
// through a map or not, a cluster's among them (its shared memory is the card's own, and the launch gives the card its shape: cluster_fits). Not an im2col map,
// nor a reduction, nor a map the kernel changes.
inline bool admits(const std::string& op) {
  if (op.find("im2col") != std::string::npos) return false;
  return op == "elect.sync" || op.rfind("cp.async.bulk", 0) == 0 || op.rfind("prefetch.tensormap", 0) == 0 || op.rfind("mapa.", 0) == 0 || op.rfind("getctarank.", 0) == 0 || op.rfind("barrier.cluster", 0) == 0;
}
// A statement the scan refuses for naming a cluster though its instruction is an ordinary one: a read of a cluster's register, a barrier of another block.
inline bool admits_cluster(const std::string& op) { return op.rfind("mov.", 0) == 0 || op.rfind("cvt.", 0) == 0 || op.rfind("mbarrier.", 0) == 0; }
inline bool has_forms(std::string_view text) { return text.find("cp.async.bulk") != std::string_view::npos || text.find("elect.sync") != std::string_view::npos || text.find("cluster") != std::string_view::npos; }

// ---- a cluster launch ----
// What every sm_120 device runs without a function attribute: at most 8 blocks a cluster, each side a divisor of the grid's.
constexpr int kAttrCluster = 4;   // CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
template <class Dims>
bool cluster_fits(const Dims& cluster, const Dims& grid) {
  uint64_t n = 1;
  for (int i = 0; i < 3; ++i) {
    if (!cluster[i] || !grid[i] || grid[i] % cluster[i]) return false;
    n *= cluster[i];
  }
  return n <= 8;
}

// A bulk copy INTO global memory (`cp.async.bulk.tensor.2d.global.shared...`, `cp.async.bulk.global.shared...`: the first space is the destination).
inline bool bulk_stores(std::string_view text) {
  for (size_t at = text.find("cp.async.bulk"); at != std::string_view::npos; at = text.find("cp.async.bulk", at + 1)) {
    size_t e = at;
    while (e < text.size() && ((text[e] >= 'a' && text[e] <= 'z') || (text[e] >= '0' && text[e] <= '9') || text[e] == '_' || text[e] == '.' || text[e] == ':')) ++e;
    const std::string_view op = text.substr(at, e - at);
    const size_t g = op.find(".global"), s = op.find(".shared");
    if (g != std::string_view::npos && (s == std::string_view::npos || g < s)) return true;
  }
  return false;
}

}  // namespace vgpu::hostgpu::r39tm
