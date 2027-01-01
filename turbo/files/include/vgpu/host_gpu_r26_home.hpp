// Round 26 part home (turbo patch 0064, docs/card-home-r26.md): the launch path's own cost per launch on the card, with patch 0062's queued launches.
// No driver, no card in this header: what is decided, unit tested (tests/unit/test_turbo_card_home_r26.cpp).
//
// (1) The push walks the allocations noted since the last push (update_slot notes an allocation that has chunks only the simulator holds), not every
//     tracked allocation; when entries come or go (sync_tracking, a free) the epoch moves and the next push walks them all.
// (2) The card's function of a kernel is looked up once (cuModuleGetFunction per launch before).
// (3) The program's synchronize waits for the queued launches, so that a queued kernel's assert or trap is reported there, as on a card.
#pragma once

#include <cstddef>
#include <cstdint>

namespace vgpu::hostgpu {

// The push's list: the noted allocations when they are vouched for (the epoch they were noted in is the current one), else every tracked allocation.
inline bool home_walk_all(bool fast, uint64_t noted_epoch, uint64_t epoch) { return !fast || noted_epoch != epoch; }

// The noted list holds an allocation once per change of its chunks; past twice the tracked count plus a margin it is no cheaper than walking them all,
// and it is dropped (the next push walks all).
inline bool home_list_full(size_t listed, size_t tracked) { return listed > 2 * tracked + 64; }

// The function cache's check: an entry is the kernel's when its module key and its name are the launch's (an EntryFn freed with its module and another
// made at the same address is looked up again).
inline bool home_fn_same(const void* cached_key, const void* key, size_t cached_len, const char* cached_name, size_t len, const char* name) {
  if (cached_key != key || cached_len != len) return false;
  for (size_t i = 0; i < len; ++i)
    if (cached_name[i] != name[i]) return false;
  return true;
}

// A program's synchronize settles when a launch is queued or a write map is unread.
inline bool home_sync_settles(bool inflight, bool map_due) { return inflight || map_due; }

}  // namespace vgpu::hostgpu
