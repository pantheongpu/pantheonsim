// Round 28 part U (patch 0077, docs/passthru-r28.md): pass-through. A program whose launches have all gone to the card (0060's card-first admission:
// VGPU_HOST_GPU_ALL=1 or the router's card policy) is run card-first with the per-launch bookkeeping taken out: a known kernel with a known shape is
// launched and queued with no verdict lookup, no walk over the allocations, no write map and no history; a graph replay's order is computed in
// linear time. The memory stays the card's and comes back chunk by chunk when the host
// reads it (the gate), and whole when a launch is not the card's (the state is left).
// No driver, no card in this header: what is decided, unit tested (tests/unit/test_turbo_passthru_r28.cpp).
// VGPU_HOST_GPU_PASSTHRU=1 turns it on (off by default); VGPU_HOST_GPU_PASSTHRU_N=<launches> is the run of card launches that enters the state (64).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <queue>
#include <vector>
#include "vgpu/host_gpu_r28_defaults.hpp"   // (round 28 fold, patch 0090: the switches on when not set)

namespace vgpu::hostgpu::r28pt {

// The switch: on only for a value that is not empty and not "0".
inline bool passthru_switch(const char* env) { return env && *env && !(env[0] == '0' && !env[1]); }

// The run of launches, every one taken by the card, that enters the state. A value that does not parse, or 0, is the default.
inline uint32_t passthru_need(const char* env, uint32_t fallback = 64) {
  if (!env || !*env) return fallback;
  char* end = nullptr;
  const unsigned long v = std::strtoul(env, &end, 10);
  return end != env && !*end && v > 0 && v <= 1000000 ? static_cast<uint32_t>(v) : fallback;
}

// The process's switch, read once (the graph shim and the runtime both ask).
inline bool passthru_env_on() {
  static const bool on = passthru_switch(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_PASSTHRU"));
  return on;
}

// What the mode needs of the runtime to be in the state at all: the switch, the card-first admission (0060), and a card path that keeps memory on the
// card, queues its launches and checks nothing against the simulator.
struct Wanted {
  bool sw = false, all_on = false, turbo = false, fit = false, resident = false, batch = false, verify = false, dead = false, logging = false, one_device = true;
};
inline bool passthru_wanted(const Wanted& w) {
  return w.sw && w.all_on && w.turbo && w.fit && w.resident && w.batch && !w.verify && !w.dead && !w.logging && w.one_device;
}

// The state: entered after `need` launches in a row that the card took, left by the first one it did not take (or when the admission is not
// card-first any more). `note` is told of every launch the ordinary path decided; `fast` of every launch the state itself sent.
struct State {
  bool on = false;
  uint32_t need = 64;
  uint64_t streak = 0, enters = 0, leaves = 0, fast = 0, fallback = 0, learned = 0;
  enum class Step : uint8_t { None, Enter, Leave };
  Step note(bool wanted, bool sent) {
    if (!wanted || !sent) {
      streak = 0;
      if (!on) return Step::None;
      on = false;
      ++leaves;
      return Step::Leave;
    }
    ++streak;
    if (on) {
      ++fallback;   // (in the state, and the ordinary path had to take it: a new kernel or shape, something to push, a layout change)
      return Step::None;
    }
    if (streak < need) return Step::None;
    on = true;
    ++enters;
    return Step::Enter;
  }
  void sent_fast() {
    ++fast;
    ++streak;
  }
};

// The shapes of a kernel that the ordinary path has checked against the card's limits (fits_card) and launched: grid, block, dynamic shared memory.
// A kernel launched with more shapes than this goes through the ordinary path for the others.
struct Shapes {
  static constexpr size_t kMax = 8;
  std::array<std::array<uint32_t, 7>, kMax> v{};
  uint32_t n = 0, next = 0;
  static std::array<uint32_t, 7> key(const uint32_t* grid, const uint32_t* block, uint32_t shared) { return {grid[0], grid[1], grid[2], block[0], block[1], block[2], shared}; }
  bool has(const uint32_t* grid, const uint32_t* block, uint32_t shared) const {
    const auto k = key(grid, block, shared);
    for (uint32_t i = 0; i < n; ++i)
      if (v[i] == k) return true;
    return false;
  }
  void add(const uint32_t* grid, const uint32_t* block, uint32_t shared) {
    if (has(grid, block, shared)) return;
    if (n < kMax) {
      v[n++] = key(grid, block, shared);
      return;
    }
    v[next] = key(grid, block, shared);   // (full: the oldest goes)
    next = (next + 1) % kMax;
  }
};

// A launch the state may send itself: a plain one (the others keep the ordinary path, which knows what each needs).
struct Plain {
  bool queued = true, prints = false, host_args = false, cooperative = false, cluster = false;
  uint32_t shared = 0;
};
inline bool passthru_plain(const Plain& p) { return p.queued && !p.prints && !p.host_args && !p.cooperative && !p.cluster && p.shared <= 48 * 1024; }

// The argument bytes are laid out as when the kernel was learned (count and sizes).
inline bool same_sizes(const std::vector<uint32_t>& learned, const std::vector<std::vector<uint8_t>>& args) {
  if (learned.size() != args.size()) return false;
  for (size_t i = 0; i < args.size(); ++i)
    if (learned[i] != args[i].size()) return false;
  return true;
}

// A graph's nodes in the order the runtime's topological_order gives (nvidia/src/runtime_api.cpp): every node after its dependencies, and of the
// nodes ready to run the one added first. deps[i]: the indices node i waits for. Empty: a cycle (and, as there, a node that lists a dependency
// twice never becomes ready: it is counted twice and released once).
// Linear in nodes + edges (times the heap's logarithm); the runtime's own is quadratic with two ordered maps, 0.95 ms of every replayed token of
// granite3.1-moe:1b (docs/passthru-r28.md).
inline std::vector<uint32_t> topo_order(const std::vector<std::vector<uint32_t>>& deps) {
  const uint32_t n = static_cast<uint32_t>(deps.size());
  std::vector<uint32_t> remaining(n), out, start(n + 1, 0), users;
  const auto first_mention = [&](uint32_t i, size_t j) {
    for (size_t k = 0; k < j; ++k)
      if (deps[i][k] == deps[i][j]) return false;
    return true;
  };
  for (uint32_t i = 0; i < n; ++i) {
    remaining[i] = static_cast<uint32_t>(deps[i].size());
    for (size_t j = 0; j < deps[i].size(); ++j) {
      if (deps[i][j] >= n) return {};
      if (first_mention(i, j)) ++start[deps[i][j] + 1];
    }
  }
  for (uint32_t i = 0; i < n; ++i) start[i + 1] += start[i];
  users.resize(start[n]);
  std::vector<uint32_t> at(start.begin(), start.end() - 1);
  for (uint32_t i = 0; i < n; ++i)
    for (size_t j = 0; j < deps[i].size(); ++j)
      if (first_mention(i, j)) users[at[deps[i][j]]++] = i;
  std::priority_queue<uint32_t, std::vector<uint32_t>, std::greater<uint32_t>> ready;
  for (uint32_t i = 0; i < n; ++i)
    if (deps[i].empty()) ready.push(i);
  out.reserve(n);
  while (!ready.empty()) {
    const uint32_t i = ready.top();
    ready.pop();
    out.push_back(i);
    for (uint32_t u = start[i]; u < start[i + 1]; ++u)
      if (--remaining[users[u]] == 0) ready.push(users[u]);
  }
  if (out.size() != n) return {};
  return out;
}

}  // namespace vgpu::hostgpu::r28pt
