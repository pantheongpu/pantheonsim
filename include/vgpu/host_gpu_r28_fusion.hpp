// Round 28 part T (patch 0076, docs/fusion-r28.md): ggml-cuda's fused kernels launched with their output on their input.
//
// llama.cpp's CUDA backend fuses runs of graph nodes into one kernel (ggml-cuda.cu, "start of fusion operations"). The graph's memory was
// planned for the nodes run one by one, where the last node's output may reuse the buffer of the first node's input (it is free by then).
// The build Ollama v0.21.0 ships has no check for that, so two of its fused kernels are launched with an output that overlaps an input
// every block reads:
//   mul_mat_vec_f<T, type_acc, ncols_dst, block_size, has_fusion>   (mmvf.cu: the gate / up products of a feed-forward block with their GLU;
//                  every block reads all of `y` and stores dst[row]; smollm2:135m: dst == y)
//   topk_moe_cuda<n_experts, with_norm, delayed_softmax>            (topk-moe.cu: softmax, top-k, normalise of a mixture-of-experts router;
//                  every warp loads its row of `logits` and stores its `weights`; granite3.1-moe:1b: weights == logits + 0x800)
// CUDA leaves the order of blocks open, so the result depends on timing: on a card (measured on an NVIDIA L4: smollm2:135m writes a different,
// broken text every run), in the simulator at more than one thread, and between the simulator and a card.
//
// What this does (turbo mode only, VGPU_HOST_GPU_FUSION=1; simple and exact mode never come here): such a launch is run on a private copy
// of the overlapped input, taken before the launch. Every block then reads the input as it was: the order "every load before any store",
// which is one of the orders a card may give, the one the fused kernel was written for, and the same on every run, thread count and side.
// The copy is `bytes` of the input (a few KiB), made in simulated memory for a launch the CPU side runs (Device::launch) and on the card
// for a launch the card runs (host_gpu_r28_fusion_members.inc), where a card graph gets it as a copy node before the kernel.
//
// This header is the part with no driver and no memory in it: which kernels, their argument layout, the two byte ranges and the overlap
// test (unit tested: tests/unit/test_turbo_fusion_r28.cpp). A launch whose arguments do not have the layout read here (another build of
// the kernel) is left alone; so is one whose ranges do not overlap, which is every launch of a llama.cpp that checks before fusing.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>
#include "vgpu/host_gpu_r28_defaults.hpp"   // (round 28 fold, patch 0090: the switches on when not set)

namespace vgpu::r28fusion {

enum class Kind : uint8_t { None, Mmvf, TopkMoe };

struct Plan {
  Kind kind = Kind::None;
  bool overlap = false;      // an output range overlaps the input range: the launch needs the copy
  uint32_t arg = 0;          // the argument that holds the input's pointer (8 bytes)
  uint64_t in = 0, in_bytes = 0;     // the bytes of the input the launch's blocks read
  uint64_t out = 0, out_bytes = 0;   // the output range that overlaps (the first one, when two do), else the first output
};

// VGPU_HOST_GPU_FUSION: unset or 0 = off (the launch runs as the program gave it), 1 = the copy, "report" = off, with one line on stderr for
// every launch found to overlap (the census of docs/fusion-r28.md).
enum class Mode : uint8_t { Off, Guard, Report };
inline Mode mode_of(const char* v) {
  if (!v || !*v || (v[0] == '0' && !v[1])) return Mode::Off;
  if (std::strcmp(v, "report") == 0) return Mode::Report;
  return Mode::Guard;
}
inline Mode mode() {
  static const Mode m = mode_of(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_FUSION"));
  return m;
}

// The largest input copied (a launch that would need more is left alone and counted): the kernels' inputs are one activation vector per
// channel, or one row of router logits per token.
inline constexpr uint64_t kMaxCopy = 16ull << 20;

namespace detail {
inline bool overlaps(uint64_t a, uint64_t an, uint64_t b, uint64_t bn) { return an && bn && a < b + bn && b < a + an; }
inline uint64_t rd64(const std::vector<uint8_t>& a, size_t off = 0) {
  uint64_t v = 0;
  std::memcpy(&v, a.data() + off, 8);
  return v;
}
inline int64_t rd32s(const std::vector<uint8_t>& a) {
  int32_t v = 0;
  std::memcpy(&v, a.data(), 4);
  return v;
}
// "Li<digits>E" at s[*at]: the value, *at moved past it. False: something else.
inline bool parse_li(std::string_view s, size_t* at, uint64_t* out) {
  size_t i = *at;
  if (s.substr(i, 2) != "Li") return false;
  i += 2;
  uint64_t v = 0;
  size_t digits = 0;
  while (i < s.size() && s[i] >= '0' && s[i] <= '9' && digits < 9) v = v * 10 + static_cast<uint64_t>(s[i++] - '0'), ++digits;
  if (!digits || i >= s.size() || s[i] != 'E') return false;
  *at = i + 1;
  *out = v;
  return true;
}
inline bool parse_lb(std::string_view s, size_t* at, bool* out) {
  if (s.substr(*at, 2) != "Lb" || *at + 3 >= s.size() || (s[*at + 2] != '0' && s[*at + 2] != '1') || s[*at + 3] != 'E') return false;
  *out = s[*at + 2] == '1';
  *at += 4;
  return true;
}
}  // namespace detail

// mul_mat_vec_f's template arguments from its mangled name: _Z13mul_mat_vec_fI<T><type_acc>Li<ncols_dst>ELi<block_size>ELb<has_fusion>EEv...
// (T and type_acc are 6__half, f or 14__nv_bfloat16; they are skipped: the ranges below do not depend on them).
inline bool parse_mmvf(std::string_view name, uint64_t* ncols_dst, uint64_t* block_size, bool* has_fusion) {
  constexpr std::string_view p = "_Z13mul_mat_vec_fI";
  if (name.substr(0, p.size()) != p) return false;
  size_t at = name.find("Li", p.size());
  if (at == std::string_view::npos || at > p.size() + 40) return false;
  return detail::parse_li(name, &at, ncols_dst) && detail::parse_li(name, &at, block_size) && detail::parse_lb(name, &at, has_fusion) && name.substr(at, 2) == "Ev";
}

// topk_moe_cuda's: _Z13topk_moe_cudaILi<n_experts>ELb<with_norm>ELb<delayed_softmax>EEvPKfPfPiiif
inline bool parse_topk(std::string_view name, uint64_t* n_experts) {
  constexpr std::string_view p = "_Z13topk_moe_cudaI";
  if (name.substr(0, p.size()) != p) return false;
  size_t at = p.size();
  bool a = false, b = false;
  return detail::parse_li(name, &at, n_experts) && detail::parse_lb(name, &at, &a) && detail::parse_lb(name, &at, &b) && name.substr(at) == "EvPKfPfPiiif";
}

// The launch's plan. `grid`: the launch's three grid dimensions. Kind::None: not one of the kernels, or not the layout read here.
inline Plan consider(std::string_view name, const uint32_t* grid, const std::vector<std::vector<uint8_t>>& args) {
  Plan p;
  if (name.size() < 18 || name[0] != '_' || name[1] != 'Z' || name[2] != '1' || name[3] != '3') return p;
  if (uint64_t ncols_dst = 0, block = 0; [&] { bool f = false; return parse_mmvf(name, &ncols_dst, &block, &f); }()) {
    // (x, y, ids, fusion{x_bias, gate, gate_bias, glu_op}, dst, ncols2, nchannels_y, stride_row, stride_col_y2, stride_col_dst, channel_ratio (uint3),
    //  stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio (uint3), stride_sample_x, stride_sample_y, stride_sample_dst)
    static constexpr uint8_t sizes[18] = {8, 8, 8, 32, 8, 4, 4, 4, 4, 4, 12, 4, 4, 4, 12, 4, 4, 4};
    if (args.size() != 18 || !ncols_dst || ncols_dst > 8) return p;
    for (size_t i = 0; i < 18; ++i)
      if (args[i].size() != sizes[i]) return p;
    const uint64_t y = detail::rd64(args[1]), ids = detail::rd64(args[2]), dst = detail::rd64(args[4]);
    const int64_t ncols2 = detail::rd32s(args[5]), nchannels_y = detail::rd32s(args[6]), stride_col_y2 = detail::rd32s(args[8]), stride_col_dst = detail::rd32s(args[9]);
    const int64_t stride_channel_y = detail::rd32s(args[12]), stride_channel_dst = detail::rd32s(args[13]);
    const int64_t stride_sample_y = detail::rd32s(args[16]), stride_sample_dst = detail::rd32s(args[17]);
    if (!y || !dst || ncols2 <= 0 || nchannels_y < 0 || stride_col_y2 < 0 || stride_col_dst < 0 || stride_channel_y < 0 || stride_channel_dst < 0 || stride_sample_y < 0 ||
        stride_sample_dst < 0 || !grid[0] || !grid[1] || !grid[2])
      return p;
    // Block (row, channel_dst, sample_dst) reads the floats y[sample*stride_sample_y + channel_y*stride_channel_y + 2*(j*stride_col_y2 + col2)] and the
    // one after it, col2 < ncols2, j < ncols_dst (channel_y: channel_dst, or channel_dst % nchannels_y with ids), and stores
    // dst[sample*stride_sample_dst + channel_dst*stride_channel_dst + j*stride_col_dst + row].
    const int64_t gx = grid[0], gy = grid[1], gz = grid[2], nd = static_cast<int64_t>(ncols_dst);
    const int64_t max_channel_y = ids ? (nchannels_y > 0 ? std::min<int64_t>(gy, nchannels_y) - 1 : -1) : gy - 1;
    if (max_channel_y < 0) return p;
    const int64_t in_floats = (gz - 1) * stride_sample_y + max_channel_y * stride_channel_y + 2 * ((nd - 1) * stride_col_y2 + ncols2);
    const int64_t out_floats = (gz - 1) * stride_sample_dst + (gy - 1) * stride_channel_dst + (nd - 1) * stride_col_dst + gx;
    p.kind = Kind::Mmvf;
    p.arg = 1;
    p.in = y, p.in_bytes = 4 * static_cast<uint64_t>(in_floats);
    p.out = dst, p.out_bytes = 4 * static_cast<uint64_t>(out_floats);
    p.overlap = detail::overlaps(p.in, p.in_bytes, p.out, p.out_bytes);
    return p;
  }
  if (uint64_t n_experts = 0; parse_topk(name, &n_experts)) {
    // (logits, weights, ids, n_rows, n_expert_used, clamp_val): the warp of `row` loads logits[n_experts*row .. +n_experts) and stores
    // weights[n_expert_used*row + k] and ids[n_experts*row + k], k < n_expert_used.
    static constexpr uint8_t sizes[6] = {8, 8, 8, 4, 4, 4};
    if (args.size() != 6 || !n_experts) return p;
    for (size_t i = 0; i < 6; ++i)
      if (args[i].size() != sizes[i]) return p;
    const uint64_t logits = detail::rd64(args[0]), weights = detail::rd64(args[1]), idsp = detail::rd64(args[2]);
    const int64_t n_rows = detail::rd32s(args[3]), used = detail::rd32s(args[4]);
    if (!logits || !weights || !idsp || n_rows <= 0 || used <= 0 || static_cast<uint64_t>(used) > n_experts) return p;
    p.kind = Kind::TopkMoe;
    p.arg = 0;
    p.in = logits, p.in_bytes = 4 * n_experts * static_cast<uint64_t>(n_rows);
    const uint64_t w_bytes = 4 * static_cast<uint64_t>(used) * static_cast<uint64_t>(n_rows);
    const uint64_t i_bytes = 4 * (n_experts * static_cast<uint64_t>(n_rows - 1) + static_cast<uint64_t>(used));
    const bool w = detail::overlaps(p.in, p.in_bytes, weights, w_bytes), i = detail::overlaps(p.in, p.in_bytes, idsp, i_bytes);
    p.out = w || !i ? weights : idsp, p.out_bytes = w || !i ? w_bytes : i_bytes;
    p.overlap = w || i;
    return p;
  }
  return p;
}

// Whether the copy is made for this plan (the overlap, and a size the scratch buffer takes).
inline bool wants_copy(const Plan& p) { return p.overlap && p.in_bytes && p.in_bytes <= kMaxCopy; }

// The launch's arguments with the input's pointer replaced by `copy`.
inline std::vector<std::vector<uint8_t>> with_copy(const std::vector<std::vector<uint8_t>>& args, const Plan& p, uint64_t copy) {
  std::vector<std::vector<uint8_t>> out = args;
  std::memcpy(out[p.arg].data(), &copy, 8);
  return out;
}

inline const char* kind_name(Kind k) { return k == Kind::Mmvf ? "mul_mat_vec_f" : k == Kind::TopkMoe ? "topk_moe_cuda" : "none"; }

}  // namespace vgpu::r28fusion
