// Round 34 part U (patch 0141, docs/copyoverlap-r34.md): the copies between the simulator's memory and the card, the NVIDIA side of AMD_DELTA
// (docs/amddelta-r33.md). Two switches, read through r28_env; both are 0090 defaults (on unless "0" / "off" or VGPU_HOST_GPU_DEFAULTS=0):
//
//   VGPU_HOST_GPU_PULLPIPE  A pull (the card's chunks back into the simulator's memory, Impl::pull_chunks) of at least kMinPipe bytes goes in kBlock
//                           blocks through the push pipe's two pinned buffers (round 23, host_gpu_rows_members.inc): cuMemcpyDtoHAsync of block i+1 on
//                           the legacy stream while block i is written into the simulator's memory. Before, each 32 MiB was a synchronous
//                           cuMemcpyDtoH into a pageable vector (the driver stages it through its own pinned buffer) and then a write: 42.6 ms per
//                           256 MiB on the A10G against 21.4 ms pipelined (measured, scripts/r34-copyoverlap/rates.cu).
//   VGPU_HOST_GPU_PUSHFILL  A push (Impl::push_range) of at least kMinPipe bytes asks the memory manager where the range's bytes are (view_run): a
//                           64 KiB chunk the program never wrote, or wrote with one byte value throughout, holds no bytes in the simulator, and is set
//                           on the card with cuMemsetD8 instead of being read out and copied. The output buffer of a kernel (vadd's c, sgemm's C)
//                           went to the card as 256 / 64 MiB of zeros.
//
// Same bits: a pull writes the same bytes to the same addresses, in the same order of blocks; a fill leaves the card's bytes equal to what the copy
// would have left (the byte the simulator reads there). Only how the bytes move changes. Any failure of the driver is the old path's (the caller's
// error); a range the memory manager will not describe (view_run false) goes the old way. No driver in this header (tests/unit/test_turbo_copyov_r34.cpp).
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r34co {

inline constexpr uint64_t kMinPipe = 2ull << 20;   // (the push pipe's kPipeMin: below it a copy is one call either way)
inline constexpr uint64_t kBlock = 16ull << 20;    // (the push pipe's kPipeBlock: its two pinned buffers are this size)
inline constexpr uint64_t kMinFill = 64ull << 10;  // a uniform run shorter than one chunk is copied with its neighbours (a memset call for less is not worth it)

// On when set to anything but "0" / "off" / empty (the 0090 rule for a switch's value).
inline bool on_value(const char* v) { return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0; }
inline bool pullpipe_on(const char* (*get)(const char*)) { return on_value(r28_env_with("VGPU_HOST_GPU_PULLPIPE", get)); }
inline bool pushfill_on(const char* (*get)(const char*)) { return on_value(r28_env_with("VGPU_HOST_GPU_PUSHFILL", get)); }

// One piece of a range as MemoryManager::view_run gives it: `real` when the simulator holds bytes there (ViewPiece::host not null), else every byte is `fill`.
struct Piece {
  bool real = true;
  uint64_t len = 0;
  uint8_t fill = 0;
};

// One step of a push: copy [off, off + len) of the range, or set it to `byte` on the card.
struct Step {
  bool fill = false;
  uint64_t off = 0, len = 0;
  uint8_t byte = 0;
  bool operator==(const Step& o) const { return fill == o.fill && off == o.off && len == o.len && byte == o.byte; }
};

// The steps of a push of the pieces, in address order, covering every byte once: neighbouring uniform pieces of one byte value make one fill, a uniform
// run shorter than `min_fill` is copied, neighbouring copies join. Empty when the pieces do not add up to `total` (the caller then copies as before).
inline std::vector<Step> plan(const std::vector<Piece>& pieces, uint64_t total, uint64_t min_fill = kMinFill) {
  std::vector<Step> runs;   // first: uniform runs of one byte and real runs, joined
  uint64_t at = 0;
  for (const Piece& p : pieces) {
    if (!p.len) continue;
    const bool fill = !p.real;
    if (!runs.empty() && runs.back().fill == fill && (!fill || runs.back().byte == p.fill)) runs.back().len += p.len;
    else runs.push_back(Step{fill, at, p.len, fill ? p.fill : uint8_t{0}});
    at += p.len;
  }
  if (at != total) return {};
  std::vector<Step> out;   // then: short fills become copies, and copies join
  for (Step s : runs) {
    if (s.fill && s.len < min_fill) s = Step{false, s.off, s.len, 0};
    if (!out.empty() && !out.back().fill && !s.fill) out.back().len += s.len;
    else out.push_back(s);
  }
  return out;
}

// The bytes a plan sets instead of copying.
inline uint64_t fill_bytes(const std::vector<Step>& steps) {
  uint64_t n = 0;
  for (const Step& s : steps) n += s.fill ? s.len : 0;
  return n;
}

// The blocks of a pipelined pull of n bytes: [i * block, min(n, (i + 1) * block)).
inline uint64_t block_count(uint64_t n, uint64_t block = kBlock) { return block ? (n + block - 1) / block : 0; }

// What the two paths did (the summary line host_gpu_copyov).
struct Stats {
  uint64_t pulls = 0, pull_bytes = 0, piped_bytes = 0, piped_blocks = 0;   // every pull_chunks copy; those that went through the pipe
  double pull_s = 0, pull_wait_s = 0;                                      // the whole pulls' time; the pipe's waits for a block's DMA
  uint64_t fill_ranges = 0, fill_bytes = 0, fill_steps = 0, view_refused = 0;
  double fill_s = 0;
};

}  // namespace vgpu::hostgpu::r34co
