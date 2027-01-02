// Round 33 part F (patch 0125, docs/allids-r33.md): VGPU_HOST_GPU_WARMLOCK, the card library's warm made under the runtime's lock. A bug fix: on
// unless set to "0" or "off", VGPU_HOST_GPU_DEFAULTS=0 included (the old defaults had the bug too). Read through r28_env.
//
// What it fixes: patch 0061 warms a new cuBLAS shape on a thread of its own (lib_warm_one: the handle, a scratch fill, one product on scratch memory),
// while the launching thread goes on with the card (its library calls, patch 0029's products, launches, copies), and nothing kept the two apart.
// On the RTX PRO 6000 with the simulated nvidia/a10g, mini-Ergo B's final logits then differed from native's by 4.5e-2 of the largest logit, with
// other token ids, under ALL and under the defaults' trained router; with the warm's plain product skipped, or enqueued while the runtime's lock
// (mu) was held, they were back at the usual 1e-3 with native's ids. The warm now takes mu for its library calls and the scratch's fill (the
// launching thread waits at its next card call for at most that long) and releases it before it waits for the card.
// Pure switch reading and the lock's shape; no driver (tests/unit/test_turbo_warmlock_r33.cpp).
#pragma once

#include <cstring>
#include <mutex>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r33wl {

// On unless "0" or "off" (unset: on).
inline bool on_value(const char* v) { return !(v && (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0)); }
inline bool on(const char* (*get)(const char*)) { return on_value(r28_env_with("VGPU_HOST_GPU_WARMLOCK", get)); }
inline bool on() { return on_value(r28_env("VGPU_HOST_GPU_WARMLOCK")); }

// One warm product as lib_warm_one makes it: `enqueue` (the library calls) with `mu` held when the switch is on, then `wait` (the card's
// synchronize, the scratch's free) with it released. Returns enqueue's answer (0: the product was queued). Mutex: anything with lock/unlock.
template <class Mutex, class Enqueue, class Wait>
int warm_product(bool on, Mutex& mu, Enqueue&& enqueue, Wait&& wait) {
  std::unique_lock<Mutex> g(mu, std::defer_lock);
  if (on) g.lock();
  const int r = enqueue();
  if (g.owns_lock()) g.unlock();
  wait(r);
  return r;
}

}  // namespace vgpu::hostgpu::r33wl
