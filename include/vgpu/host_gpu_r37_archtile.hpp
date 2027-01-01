// Round 37 part D (patch 0199, docs/torchfirst-a10g-r37.md): kernels whose launch is shaped by the architecture of the image they come from.
//
// cub's host side (and thrust's, which is built on it) picks a policy by the architecture cudaFuncGetAttributes reports: tile size, threads in a block, the
// single-tile limit, the size of the temporary storage. That is the SIMULATED card's image. A kernel of another build of the module has its own architecture's
// policy compiled in. With an sm_75 card simulated on an A10G, cub's onesweep kernel was launched with sm_75's shape and read outside its arrays (error 700); on an
// sm_120 card a select sweep wrote a wrong count (docs/torchfirst2-r36.md section 7). Its tile-sized kernels stayed off that card only because they hold ENDCOLLECTIVE.
// Between images of two architectures (never of one: a simulated RTX 4090 on an A10G runs the module's sm_86 image on both sides) a kernel is refused when
//  - its two builds are not shaped alike: another __launch_bounds__ or another amount of static shared memory (built_apart). That is what a policy compiled in by
//    architecture leaves in the image, whoever wrote the kernel;
//  - or it is cub's or thrust's (tuned) and cub's policy is not known to be the same for both (same_policy), or ggml's FlashAttention across Ampere (tuned_ggml): a tile size can differ and leave neither.
// No switch: the launch means something else there. Not seen: a program's own kernel that reads __CUDA_ARCH__ for a size neither of the two shows.
// No runtime in this header (tests/unit/test_turbo_archtile_r37.cpp).
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "vgpu/host_gpu_source.hpp"

namespace vgpu::hostgpu::r37at {

// The kernel belongs to cub or thrust: one of the namespaces of its mangled name (_ZN<length><name>..., read up to its template arguments) is `cub` or `thrust`,
// a wrapping namespace (CUB_WRAPPED_NAMESPACE, PyTorch's at_cuda_detail) before it or not. A program's own kernel with a thrust type among its arguments does not
// count, nor do PyTorch's own kernels in at::cuda::cub, whose sizes are fixed in its source.
inline bool tuned(std::string_view mangled) {
  if (mangled.substr(0, 3) != "_ZN") return false;
  size_t i = 3;
  std::string_view before[2];
  while (i < mangled.size() && mangled[i] >= '0' && mangled[i] <= '9') {
    size_t n = 0;
    while (i < mangled.size() && mangled[i] >= '0' && mangled[i] <= '9' && n < mangled.size()) n = n * 10 + static_cast<size_t>(mangled[i++] - '0');
    if (n == 0 || n > mangled.size() - i) return false;
    const std::string_view part = mangled.substr(i, n);
    if (part == "thrust" || (part == "cub" && !(before[0] == "at" && before[1] == "cuda"))) return true;
    before[0] = before[1];
    before[1] = part;
    i += n;
  }
  return false;
}

// The architecture of the PTX a simulated card of `sm` runs when the module has no cubin for it: the newest that is not newer. 0: none.
inline int ptx_arch(const std::vector<CardCandidate>& images, int sm) {
  int best = 0;
  for (const CardCandidate& c : images)
    if (c.kind == CardCandidate::Ptx && c.arch <= sm && c.arch > best) best = c.arch;
  return best;
}

// A kernel's own static shared memory, by what its cubin says: sm_90 and newer builds put the 1,024 bytes the driver keeps for itself in front of it (not every
// one does: a kernel that needs none may show either 0 or 1,024), and how the last bytes are padded goes by architecture (72 against 80 in FlashAttention).
inline uint64_t own_shared(int arch, uint64_t bytes) { return ((arch >= 90 && bytes >= 1024 ? bytes - 1024 : bytes) + 15) / 16 * 16; }

// Two builds of a kernel, by what their images say of it: the threads of __launch_bounds__ (0: none) and the static shared memory. Of the 23,000 kernels of
// PyTorch 2.14.1's libtorch_cuda.so, sm_75 to sm_120, only cub's and thrust's differ (docs/torchfirst-a10g-r37.md).
struct Build {
  int arch = 0;
  uint32_t max_threads = 0;
  uint64_t shared = 0;
};
inline bool built_apart(const Build& sim, const Build& card) {
  return sim.arch != card.arch && (sim.max_threads != card.max_threads || own_shared(sim.arch, sim.shared) != own_shared(card.arch, card.shared));
}

// The threads of the .maxntid of one entry of a PTX module (0: it has none); -1: the text has no such entry.
inline int64_t ptx_bound(std::string_view text, std::string_view entry) {
  for (size_t at = text.find(entry); at != text.npos; at = text.find(entry, at + entry.size())) {
    size_t b = at, e = at + entry.size();
    if (e < text.size() && text[e] != '(' && text[e] != ' ' && text[e] != '\n' && text[e] != '\r' && text[e] != '\t') continue;
    while (b > 0 && (text[b - 1] == ' ' || text[b - 1] == '\t')) --b;
    if (b == at || b < 6 || text.substr(b - 6, 6) != ".entry") continue;
    const std::string_view head = text.substr(e, text.find('{', e) - e);
    size_t d = head.find(".maxntid");
    if (d == head.npos) return 0;
    int64_t n = 1, v = -1;
    for (d += 8; d < head.size() && head[d] != '.'; ++d) {
      const char c = head[d];
      if (c >= '0' && c <= '9') v = (v < 0 ? 0 : v) * 10 + (c - '0');
      else if (v >= 0) n *= v ? v : 1, v = -1;
      if (c == '\n' && n > 1) break;
    }
    return v >= 0 ? n * (v ? v : 1) : n;
  }
  return -1;
}

// ggml (Ollama, llama.cpp): the host sizes its FlashAttention kernel (batches, tiles, shared memory) by the DEVICE's architecture and the kernel by
// __CUDA_ARCH__, with one table before Ampere and another from it on (fattn-mma-f16.cuh). Some rows keep the launch bound and differ only in the sizes of the
// tiles, which are in dynamic shared memory: no image shows it.
inline bool tuned_ggml(std::string_view mangled, int sim_arch, int card_arch) {
  return (sim_arch < 80) != (card_arch < 80) && mangled.substr(0, 24) == "_Z18flash_attn_ext_f16IL";
}

// cub kernels whose policy is the same for two architectures, by the tiers of cub's own hubs (cub/device/dispatch/tuning/tuning_{select_if,reduce}.cuh;
// docs/torchfirst-a10g-r37.md section 2). The host side takes the tier of the architecture the runtime reports and the kernel the tier it was compiled for, of
// one policy_hub: two architectures with one policy give one launch, whichever of the two builds runs.
//  - select sweep: the hub's untuned DefaultPolicy below sm_80 and again from sm_86 to sm_89; tuned for sm_80, sm_90 and sm_100 on. One hub for copy_if, flagged
//    select, unique (not by key) and both partitions: all of them are meant;
//  - reduce and its single tile: one policy from sm_60 to sm_99, whatever the types;
//  - merge sort's block sort and merge (tuning_merge_sort.cuh): one policy from sm_60 on, the hub's last (256 threads, 17 items of 4 bytes), whatever the types;
//  - compact init: takes no policy; it writes as many tile states as it is told. Merge sort's partition takes none either: the tile size is an argument.
// Not here, because the tiers differ: unique by key (tuned for sm_80, sm_90 and sm_100), radix sort, scan, transform (another algorithm from sm_90 on).
// The names are those of CUB 3.0 to 3.3 (CUDA 13.0 to 13.2): cub::detail::{select,reduce,scan,merge_sort}, the hub first among the arguments. CUB 2.x (CUDA 12) has them in
// cub:: itself: nothing matches and they stay refused. Later ones pass a policy selector where the hub was (reduce from 3.3, select and merge sort from 3.4): those
// stay refused too. Compact init and merge sort's partition name no policy and still match there, with the same arguments in 3.4.2 and 3.5.0 (3.6.1 not read).
// If launch attributes are ever forwarded to the card, read merge sort again: CUB 3.0 launches its kernels with dependent_launch for every architecture, and an
// sm_86 build has no wait inside. It is safe because the card's launches are plain cuLaunchKernel without attributes, so one starts when the one before has ended.
// Do NOT extend this to the names with a policy selector by the table above: from CUB 3.5 on reduce's selector has branches at sm_86 and sm_90 (its deterministic
// tuning), and the deterministic reduce has a hub of its own (rfa::policy_hub) with tiers at sm_86 and sm_90 from 3.2 on.
// The hub must be the one beside the kernel, written as a substitution of the kernel's own namespace: a program may pass a policy_hub of its own. The bound and
// the static shared memory are compared all the same (built_apart).
inline bool same_policy(std::string_view mangled, int sim_arch, int card_arch) {
  if (sim_arch < 60 || card_arch < 60 || mangled.substr(0, 3) != "_ZN") return false;
  std::string_view part[3];   // the last three components of the name: detail, reduce, DeviceReduceKernel
  size_t i = 3, n = 0;
  while (i < mangled.size() && mangled[i] >= '0' && mangled[i] <= '9') {
    size_t len = 0;
    while (i < mangled.size() && mangled[i] >= '0' && mangled[i] <= '9' && len < mangled.size()) len = len * 10 + static_cast<size_t>(mangled[i++] - '0');
    if (len == 0 || len > mangled.size() - i) return false;
    part[0] = part[1], part[1] = part[2], part[2] = mangled.substr(i, len);
    i += len;
    ++n;
  }
  if (n < 4 || n > 10 || part[0] != "detail" || mangled.substr(i, 1) != "I") return false;
  if (part[1] == "scan") return part[2] == "DeviceCompactInitKernel";
  if (part[1] == "merge_sort" && part[2] == "DeviceMergeSortPartitionKernel") return true;
  // (the kernel's innermost namespace, the n - 1st prefix of the name, is S<n - 3>_; S_ is the first and S0_ the second)
  const std::string hub = "INS" + std::to_string(n - 3) + "_10policy_hubI";
  if (mangled.substr(i, hub.size()) != hub) return false;
  if (part[1] == "reduce" && (part[2] == "DeviceReduceSingleTileKernel" || part[2] == "DeviceReduceKernel")) return sim_arch < 100 && card_arch < 100;
  if (part[1] == "merge_sort") return part[2] == "DeviceMergeSortBlockSortKernel" || part[2] == "DeviceMergeSortMergeKernel";
  const auto untuned = [](int sm) { return sm < 80 || (sm >= 86 && sm < 90); };
  return part[1] == "select" && part[2] == "DeviceSelectSweepKernel" && untuned(sim_arch) && untuned(card_arch);
}

// `sim_arch`, `card_arch`: what the two images were compiled for; 0: not known, which is not the same as equal.
inline bool refused(std::string_view kernel, int sim_arch, int card_arch) {
  return sim_arch != card_arch && ((tuned(kernel) && !same_policy(kernel, sim_arch, card_arch)) || tuned_ggml(kernel, sim_arch, card_arch));
}

}  // namespace vgpu::hostgpu::r37at
