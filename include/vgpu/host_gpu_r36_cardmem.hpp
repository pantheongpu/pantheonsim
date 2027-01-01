// Round 36 part V7 (patch 0185, docs/gcnfno-r36.md): VGPU_HOST_GPU_CARDMEM, the program's small touches of memory the card holds do not bring it back
// (on when not set since round 37, docs/cardmem-120-r37.md; "0" or VGPU_HOST_GPU_DEFAULTS=0 turns it off).
//
// VGPU_HOST_GPU_THIN (patch 0093, brought by the card policy since patch 0166) makes a program's copies inside card memory on the card. A step of a graph
// network or of a spectral layer still went through the simulator's memory, for four reasons, and waited for its library calls. Each is a part of the switch ("1" or "all", or a list by name):
//   keep    a copy was refused when a chunk of either range had once been kept across a launch of the simulator's (Keep::kKept, kShared). The source is
//           only read: nothing of the bookkeeping can change. The destination's chunks lapse, as those a library call writes on the card do;
//   bar     a chunk such a copy wrote and somebody then read back was barred from the path. The bar is for a simulator that reads the chunk in its
//           launches; a program's own read of a result, or a copy that went the old way, set it too, and each copy so refused read back more chunks;
//   fill    cudaMemset and cuMemsetD8/16/32 of one repeated byte had no path on the card: the chunk came back whole, was filled by the host and pushed
//           before the next launch (thrust's and cub's temporaries: 4 and 8 bytes);
//   read    a read of at most a chunk takes its own bytes and leaves the chunk the card's (patch 0072's exact reads, which the router's card policy
//           brings and the admission by a library call, patch 0080, does not).
//   queue   a cuBLAS product of patch 0174 (gemm, gemmStridedBatched, gemv, dot into the card's memory) and cuSPARSE's SpMV, SpMM and coo2csr are
//           queued behind the launches under VGPU_HOST_GPU_LIBQ, as patch 0073's cuDNN and cuFFT calls are. They write no host memory; every other call
//           of patch 0174 may (info, sizes, norms) and is waited for as before.
//   lazy    (round 37 part B, docs/cardmem-120-r37.md) copies and fills on the card go on beside MEMTRACK's lazy pulls (patch 0072). They were refused from the
//           first such pull to the end of the run, because a chunk left on the card says Host while the simulator runs. Nothing goes wrong there: a Host chunk
//           is refused chunk by chunk (r29thin::card_holds), and a lazy chunk that says Card again has no host page and is answered with the card's bytes at
//           its first touch, read behind the work queued before it: what the card wrote since included, a launch's as a copy's.
// All but queue only while the card policy has THIN on. Read through r28_env. No driver in this header (tests/unit/test_turbo_cardmem_r36.cpp).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r28_libs2.hpp"
#include "vgpu/host_gpu_r30_libq.hpp"

namespace vgpu::hostgpu::r36cm {

inline bool part_with(const char* part, const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_CARDMEM", get);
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
struct Parts {
  bool keep, bar, fill, read, queue, lazy;
  bool any() const { return keep || bar || fill || read || queue || lazy; }
};
inline const Parts& parts() {
  static const Parts p{part("keep"), part("bar"), part("fill"), part("read"), part("queue"), part("lazy")};
  return p;
}

// A fill's pattern as the one byte it repeats, or -1 (a fill of 16- or 32-bit values that differ within: the old way).
inline int one_byte(const uint8_t* pattern, uint64_t width) {
  if (!width) return -1;
  for (uint64_t i = 1; i < width; ++i)
    if (pattern[i] != pattern[0]) return -1;
  return pattern[0];
}

// The family VGPU_HOST_GPU_LIBQ's rule is asked about for a call of patch 0073's path: a call named above is answered as a cuFFT transform is.
inline bool queue_name(const std::string& n) {
  if (n == "cusparseXcoo2csr") return true;
  if (n.size() < 8 || n.compare(0, 6, "cublas") || !std::strchr("SDCZ", n[6])) return false;
  const std::string r = n.substr(7);
  return r == "gemm_v2" || r == "gemmStridedBatched" || r == "gemv_v2" || r == "dot_v2" || r == "dotu_v2" || r == "dotc_v2";
}
inline int32_t queue_family(const Lib2Call& c, bool on) {
  if (!on) return c.family;
  if (c.op == kL2SpMV || c.op == kL2SpMM) return kL2Fft;
  return c.op == kL2Flat && c.flat.size_name.empty() && queue_name(c.flat.name) ? static_cast<int32_t>(kL2Fft) : c.family;
}
// Whether a shim's wait before such a call leaves the queued launches alone (as cuDNN's sync_handle, patch 0105).
inline bool shim_queues() {
  static const bool on = [] {
    const auto get = [](const char* n) -> const char* { return std::getenv(n); };
    const char* v = get("VGPU_HOST_GPU");
    const R30LibqSwitches q = r30libq_switches(get);
    return v && !std::strcmp(v, "turbo") && q.on && q.lib2 && parts().queue;
  }();
  return on;
}

// The shims' call (cudaMemset, cuMemsetD8/16/32), answered by the host-GPU runtime (src/runtime/host_gpu_r29_thin.inc): true when the fill is queued on
// the card; false: nothing was done, and the caller fills the old way.
bool fill_direct(const void* mem, uint64_t dst, const uint8_t* pattern, uint64_t width, uint64_t len);

}  // namespace vgpu::hostgpu::r36cm
