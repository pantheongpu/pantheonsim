// Round 36 part M5 (patch 0177, docs/torchdec-r36.md): PyTorch's eager decode, two switches, both off unless exactly "1" (read through r28_env).
//
// VGPU_HOST_GPU_HELPKEEP: the card policy's helpers MEMTRACK and MEMTRACK_USER (VGPU_HOST_GPU_CARDHELP, patch 0135) follow the router's policy: on while
// its window, plan or choice is the card policy, back to what the environment said when it leaves it. Without the switch r34kr_card_helpers turns them
// on once a process, at the first card unit, which went wrong in two ways:
//  * lost: with a record for the program that says "card" (its key known at the start: r28route2_init) the router applies the card policy inside
//    r27_init. r28memtrack_init runs after it, reads the two variables, finds them unset and turns both off; the once is spent, so they stay off. A
//    program whose key is found late (r28route2_late), or whose first card units are a trial window's, gets the policy after the init and keeps them.
//    Measured on the A10G, mini-B: 222 pulls of 64 KiB a token, and the launch after each off pass-through; 23 pulls with the helpers kept.
//  * left on: after a card window of a first run the router goes back to the default policy and the helpers stay. Every launch of the simulator then
//    walks every chunk the card holds to leave it there (r28memtrack_reset) and the next card launch takes them all back (part U, Qwen4 on the RTX
//    PRO 6000: 63,169 such walks, 185 s).
// BIGCARD stays as 0135 has it (on from the first card unit): it decides how a module is classed when it is first read, and those classes are kept.
//
// VGPU_HOST_GPU_LAUNCHREP: a launch the shim has made before from the same host stub, with everything that decided its preparation unchanged, goes
// from the API lock straight to the router and pass-through. Kept per host stub under the API lock: the kernel's entry, its module and symbols, the
// device, and a buffer for the arguments. Skipped: the kernel and module lookups, the launch attributes, the capture and fault tests that the note's
// conditions already answer, the launch configuration's limits, the launch checks for a shape already launched on the card. Not skipped: the API
// lock, the context, the environment, the router's unit, pass-through's own checks. A launch pass-through does not take goes the ordinary way with
// the router's answer already given (Answer below), so no unit is counted twice.
//
// No driver and no card in this header: tests/unit/test_turbo_torchdec_r36.cpp.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"   // r28_env_with

namespace vgpu::hostgpu::r36td {

using Get = const char* (*)(const char*);
inline const char* process_env(const char* n) { return std::getenv(n); }
inline bool switch_with(const char* name, Get get) {
  const char* v = r28_env_with(name, get);
  return v && v[0] == '1' && !v[1];
}
inline bool helpkeep_on(Get get = &process_env) { return switch_with("VGPU_HOST_GPU_HELPKEEP", get); }
inline bool launchrep_with(Get get) { return switch_with("VGPU_HOST_GPU_LAUNCHREP", get); }
inline bool launchrep_on() {
  static const bool v = launchrep_with(&process_env);
  return v;
}

// ---- HELPKEEP ----
// MEMTRACK's three switches, and who decides them. `env`: what the environment gave (r28memtrack_init). A variable the user set is the user's.
struct Track {
  bool lazy = false, exact = false, user = false;
  bool operator==(const Track& o) const { return lazy == o.lazy && exact == o.exact && user == o.user; }
};
// (round 37 part K, patch 0205, docs/helpkeep-r37.md) Used without the switch too, in a run whose card policy was in force before r28memtrack_init.
class Helpers {
 public:
  // r28memtrack_init: the environment as read. The card policy may be in force already.
  Track init(Track env, bool user_set_track, bool user_set_user) {
    env_ = env;
    set_track_ = user_set_track;
    set_user_ = user_set_user;
    return now();
  }
  // The router's policy (true: the card's) for the unit that begins.
  Track policy(bool card) {
    if (card != card_) ++(card ? enters_ : leaves_);
    card_ = card;
    return now();
  }
  Track now() const {
    Track t = env_;
    if (!card_) return t;
    if (!set_track_) t.lazy = t.exact = true;
    if (!set_user_) t.user = true;
    return t;
  }
  bool card() const { return card_; }
  uint64_t enters() const { return enters_; }
  uint64_t leaves() const { return leaves_; }

 private:
  Track env_;
  bool set_track_ = false, set_user_ = false, card_ = false;
  uint64_t enters_ = 0, leaves_ = 0;
};

// ---- LAUNCHREP ----
// The router's answer for a launch the short path asked about and could not send: the ordinary path takes it instead of asking again.
class Answer {
 public:
  void put(bool cpu_side) { v_ = cpu_side ? 1 : 0; }
  // -1: none (ask the router); else 1: the CPU side, 0: the card may have it. One launch only.
  int take() {
    const int v = v_;
    v_ = -1;
    return v;
  }

 private:
  int v_ = -1;
};

// What must be the same for a kept preparation to hold.
struct Site {
  const void* stub = nullptr;     // the host stub (the key)
  const void* module = nullptr;   // the registered module the stub's kernel is in now
  int device = -1;
  uint64_t gen = 0, epoch = 0;    // the module maps' generation, the device's unload epoch
  bool operator==(const Site& o) const { return stub == o.stub && module == o.module && device == o.device && gen == o.gen && epoch == o.epoch; }
};
// What a launch must be to be kept or sent the short way: plain in every respect that the skipped steps would look at.
struct Plain {
  bool default_stream = false, in_api = false, behind = false, cooperative = false, cluster = false, profiling = false, capturing = false, faults = false, env = false;
  uint64_t dynamic_shared = 0;
};
inline bool plain(const Plain& p) {
  return p.default_stream && !p.in_api && !p.behind && !p.cooperative && !p.cluster && !p.profiling && !p.capturing && !p.faults && !p.env && p.dynamic_shared == 0;
}

// One prepared launch site. Fn, Syms: the kernel and its module's symbols (opaque here).
template <class Info, class Fn, class Syms>
struct Note {
  Site site;
  Info* info = nullptr;   // (an unordered_map's value: it stays where it is, and nothing of the runtime's erases one)
  const Fn* fn = nullptr;
  const Syms* syms = nullptr;
  std::vector<std::vector<uint8_t>> args;   // one buffer a parameter, its size the parameter's
  // The launch's arguments into the kept buffers; false (nothing usable) with a missing pointer, which the ordinary path reports.
  bool fill(void* const* from) {
    if (!args.empty() && !from) return false;
    for (size_t i = 0; i < args.size(); ++i) {
      if (!from[i]) return false;
      std::memcpy(args[i].data(), from[i], args[i].size());
    }
    return true;
  }
};
// Direct-mapped by the stub; a newer site replaces an older one in its place.
template <class N>
class Notes {
 public:
  static constexpr size_t kSize = 1024;
  static size_t at(const void* stub) { return static_cast<size_t>((reinterpret_cast<uintptr_t>(stub) * 0x9E3779B97F4A7C15ull) >> 54); }
  N* find(const void* stub) {
    if (v_.empty()) return nullptr;
    N& n = v_[at(stub)];
    return n.site.stub == stub && stub ? &n : nullptr;
  }
  N& slot(const void* stub) {
    if (v_.empty()) v_.resize(kSize);
    return v_[at(stub)];
  }

 private:
  std::vector<N> v_;
};

struct Counts {
  std::atomic<uint64_t> sent{0}, left{0}, kept{0};
};
inline Counts g_counts;

}  // namespace vgpu::hostgpu::r36td
