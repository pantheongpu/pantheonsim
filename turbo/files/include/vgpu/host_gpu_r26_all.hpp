// Round 26 part C (docs/card-all-r26.md, patch 0060): with a card in turbo mode, every kernel the card can run goes to the card. No driver here: unit
// tested (tests/unit/test_turbo_card_all_r26.cpp).
//
// Turbo with a card admits a launch by what the card can run: the kernel's classes (VGPU_HOST_GPU_TURBO_OFF, device printf / malloc / launches as the
// mode supports them), its image for the card's architecture, and the card's limits (registers, shared memory, threads, grid, cooperative residency,
// memory: fits_card). Until this round a launch that passed all of that could still be kept in the simulator by rules about speed: the size policy of
// rounds 12 and 18 (VGPU_HOST_GPU_MIN_THREADS / VGPU_HOST_GPU_MIN_WORK, its early form before the verdict and its fast keep), its cost test (the bytes to
// move against the simulator's lower-bound time) and round 23's rent-or-buy rules for a module's card image and a recorded PTX kernel's first push. With
// VGPU_HOST_GPU_ALL on (the default under `vgpu-enterprise --mode turbo` with a card) none of them is asked. The policy stays "active" for what it turns
// on besides (the kept chunks and write watch, the card's products and operations, the program's PTX kernels on the card, VMM mappings): only its
// admission tests go. VGPU_HOST_GPU_ALL=0 gives back the rules of round 25.
//
// What still keeps a launch in the simulator with the switch on: what the card cannot run (above), a kernel that failed on the card in an earlier run
// (the history), the history's hold for a program known to be shorter in the simulator than the driver's start (a cost per process, not per launch),
// a dead driver, and the order switches of round 18 (VGPU_HOST_GPU_FP4_ORDER, VGPU_HOST_GPU_PTXK_ORDER), which choose a host path over the card by a
// measured rule.
#pragma once

#include <atomic>
#include <cstdint>

namespace vgpu::hostgpu {

// The switch's default: off until the card's launch is cheap (round 26 part B). Measured on the L4 (docs/card-all-r26.md section 1): with today's
// launch (a synchronisation and the runtime's checks per launch, about 55 us a launch on mini-Ergo against the simulator's 25 us), every kernel
// on the card halves mini-Ergo h1024's decode, while the Ollama models gain. VGPU_HOST_GPU_ALL=1 turns it on.
inline constexpr bool kAllDefault = false;

// VGPU_HOST_GPU_ALL: on unless its text is exactly "0", off if it is "0"; unset: `dflt`.
inline bool r26_all_switch(const char* v, bool dflt) { return v && *v ? !(v[0] == '0' && !v[1]) : dflt; }

// Whether the speed rules (the size policy, its cost test, the rent-or-buy rules, the fast keep) decide where a launch runs.
inline bool r26_size_rules(bool policy_active, bool all_on) { return policy_active && !all_on; }

// Launches a CPU host path ran instead of the interpreter (patches 0031 to 0057's host kernels in src/exec/interpreter.cpp, 0033's copies, 0041's routing
// and 0053's torch.cat in src/runtime/runtime.cpp). Counted in every turbo run, card or not; only the summary of a run with a card prints it.
inline std::atomic<uint64_t>& r26_host_path_launches() {
  static std::atomic<uint64_t> n{0};
  return n;
}
inline void r26_note_host_path() { r26_host_path_launches().fetch_add(1, std::memory_order_relaxed); }

// The split of a run's launches: on the card, on a CPU host path, in the interpreter. `simulated` is the host-GPU runtime's count of launches it did not
// run (the host paths' among them); `host_path` the counter above.
struct LaunchSplit {
  uint64_t card = 0, host_path = 0, interpreter = 0;
};
inline LaunchSplit r26_split(uint64_t card, uint64_t simulated, uint64_t host_path) {
  LaunchSplit s;
  s.card = card;
  s.host_path = host_path < simulated ? host_path : simulated;
  s.interpreter = simulated - s.host_path;
  return s;
}

// Whether a word of a launch's arguments that falls in another simulated device's address window can be a pointer the card would fault on: only when
// another simulated device has a host-GPU runtime (`runtimes` > 1). A pointer into a device that never launched needs peer access to be dereferenced,
// and peer access keeps the launch off the card already (MemoryManager::card_blocker). VGPU_HOST_GPU_ALL does not change this; it is a fix of the
// admission (docs/card-all-r26.md section 1).
inline bool r26_other_windows_live(int runtimes) { return runtimes > 1; }

// The launches kept in the simulator by a speed rule (what the summary's "too small" counts since round 26; before, only the size rules' of
// VGPU_HOST_GPU_FIT=0 were counted there, and the policy's keeps were in host_gpu_policy and host_gpu_rent alone: mini-Ergo's 19,511 keeps read as
// "0 too small").
struct SpeedKeeps {
  uint64_t size_rule = 0, policy = 0, policy_cost = 0, image_rent = 0, push_rent = 0, push_rent_early = 0;
  uint64_t total() const { return size_rule + policy + policy_cost + image_rent + push_rent + push_rent_early; }
};

}  // namespace vgpu::hostgpu
