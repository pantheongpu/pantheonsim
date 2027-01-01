// Round 36 part C4 (patch 0166, docs/qwen4dec-r36.md): VGPU_HOST_GPU_CARDSTAY, a program whose launches all run on the card keeps its data there
// between them (on by default; VGPU_HOST_GPU_CARDSTAY=0 or VGPU_HOST_GPU_DEFAULTS=0: off).
//
// Qwen4-35B-A3B on the RTX PRO 6000 under the router's card policy: every launch ran on the card, and each token still read 661 pieces back and pushed
// 284 (native: 6.5 and none), because
//  - the cuBLAS shim computed about 125 products a token on the host: those under VGPU_HOST_GPU_LIBS_MIN_WORK, dropped before the runtime is asked, so
//    the rule that gives them to the card while the card holds the memory (VGPU_HOST_GPU_TORCHK_SMALL, patch 0080) never saw one;
//  - the router's card policy did not bring VGPU_HOST_GPU_THIN (patch 0093), which VGPU_HOST_GPU_ALL=1 does: device-to-device copies went through the
//    simulator's memory. And THIN bars a chunk that was once read back for the rest of the process.
// The switch: "1" (or "all") for every part, or a list of parts by name:
//   gemm    the shim offers products under the minimum work too; the runtime takes them only while the card holds the memory (0080's rule as it is);
//   copy    the card policy turns THIN on (unless VGPU_HOST_GPU_THIN is set) and off again when the router leaves it, and a barred chunk is tried again
//           after some refused writes (PulledBack). The admission a library call on the card starts (VGPU_HOST_GPU_TORCHK, patch 0080) is a card policy too.
// (cudaGetDevice without the API lock, 46,000 calls a token, was built and measured too: no difference outside the noise, so it is not here.)
// Read through r28_env. No driver in this header (tests/unit/test_turbo_cardstay_r36.cpp).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r36cs {

inline bool part_with(const char* part, const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_CARDSTAY", get);
  if (!v || !*v) return false;
  if (!std::strcmp(v, "1") || !std::strcmp(v, "all")) return true;
  const size_t n = std::strlen(part);
  for (const char* p = v; *p;) {
    const char* e = std::strchr(p, ',');
    const size_t len = e ? static_cast<size_t>(e - p) : std::strlen(p);
    if (len == n && !std::strncmp(p, part, n)) return true;
    if (!e) break;
    p = e + 1;
  }
  return false;
}
inline bool part(const char* name) {
  return part_with(name, [](const char* n) -> const char* { return std::getenv(n); });
}
inline bool gemm_on() {
  static const bool on = part("gemm");
  return on;
}
inline bool copy_on() {
  static const bool on = part("copy");
  return on;
}

// The chunks (by address) VGPU_HOST_GPU_THIN wrote on the card and a pull then brought back: a write to one goes the old way, so that a simulator that
// reads it every time finds its own bytes. `again` false (the rule of patch 0093): for good. True: after `next` refused writes the chunk may be written
// on the card again; when that is pulled back too, twice as many are refused next time (kMost at the most). A chunk the simulator reads after every
// write costs one pull more in every kMost writes; one it read once, while the program loaded, is the card's again after kFirst.
class PulledBack {
 public:
  static constexpr uint32_t kFirst = 4, kMost = 1024;
  bool empty() const { return back_.empty(); }
  bool barred(uint64_t chunk) const {
    const auto it = back_.find(chunk);
    return it != back_.end() && it->second.left != 0;
  }
  // A chunk this path wrote was pulled. True when it is barred by this (it was not before).
  bool pulled(uint64_t chunk) {
    const auto [it, fresh] = back_.try_emplace(chunk, Back{kFirst, kFirst, false});
    Back& b = it->second;
    if (fresh) return true;
    if (b.left != 0 || !b.rewritten) return false;   // (barred already, or pulled by an old-way write since it was let go: not this path's doing)
    b.next = b.next >= kMost / 2 ? kMost : b.next * 2;
    b.left = b.next;
    b.rewritten = false;
    return true;
  }
  // A write to the chunk was refused because of the bar. True when that was the last one refused.
  bool refused(uint64_t chunk, bool again) {
    if (!again) return false;
    const auto it = back_.find(chunk);
    return it != back_.end() && it->second.left != 0 && --it->second.left == 0;
  }
  // This path wrote the chunk on the card.
  void wrote(uint64_t chunk) {
    if (back_.empty()) return;
    const auto it = back_.find(chunk);
    if (it != back_.end()) it->second.rewritten = true;
  }

 private:
  struct Back {
    uint32_t left, next;
    bool rewritten;
  };
  std::unordered_map<uint64_t, Back> back_;
};

}  // namespace vgpu::hostgpu::r36cs
