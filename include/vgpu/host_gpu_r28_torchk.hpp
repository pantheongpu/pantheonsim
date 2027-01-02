// Host-GPU turbo mode, round 28 part X (patch 0080, docs/torchk-r28.md): a program that hands library calls to the card runs its own kernels there too.
//
// After patch 0073 a PyTorch model's cuDNN calls run on the card's cuDNN, and its own kernels (GroupNorm's moments, the elementwise adds, ReLU, SiLU,
// pooling, attention: no library call) stay in the simulator. None of them is refused: the card can run every one (docs/torchk-r28.md, the count).
// The speed rules keep them (the size policy, its cost test, which prices every tracked byte for each launch, the rent rules), and the one switch that
// sends them all, VGPU_HOST_GPU_ALL, makes every library call step aside to the host while the card holds memory (patch 0067,
// r27::held_product_first: 0061's call pulled the whole live memory first), so cuDNN ran on the CPU again.
//
// With VGPU_HOST_GPU_TORCHK=1 and patch 0079's operand settle on (VGPU_HOST_GPU_SETTLE2=1):
//   * the library calls do not step aside under the card-first admission: a call that arrives while the card holds memory uses its operands where
//     they are and leaves its results on the card (0079), so nothing moves between a launch and a library call;
//   * once a library call of patch 0073's families has run on the card, the program's launches are admitted card-first from then on (patch 0060's
//     admission, as VGPU_HOST_GPU_ALL=1 from that launch): the data is on the card already, and a launch kept in the simulator would pull it.
//     Not when the user set VGPU_HOST_GPU_ALL (either way) or a fixed VGPU_HOST_GPU_ROUTE, nor in a verify run;
//   * while the card-first admission is on and the card alone holds memory, a library call the card can take goes there whatever its size and
//     without the measured rule: a call under min_work (which the rule never times and the host computed) and a call the rule would probe on the host
//     or give to it would pull their operands through the gate, and the next launch would push the result back.
// With the switch off, or without 0079's switch, nothing here is asked. No driver in this file: unit tested (tests/unit/test_turbo_r28_torchk.cpp).
#pragma once

#include <cstdint>

#include "vgpu/host_gpu_r26_libs.hpp"

namespace vgpu::hostgpu {

struct R28TorchkSwitches {
  bool on = false;       // VGPU_HOST_GPU_TORCHK (default 0)
  bool engage = true;    // VGPU_HOST_GPU_TORCHK_ENGAGE: the card-first admission starts by itself at the first library call on the card (0: only
                         // under VGPU_HOST_GPU_ALL=1 or the router's card policy)
  bool small = true;     // VGPU_HOST_GPU_TORCHK_SMALL: calls under min_work go to the card while it holds memory (0: the host, as before)
  bool no_rule = true;   // VGPU_HOST_GPU_TORCHK_NO_RULE: the measured rule is not asked while the card holds memory (0: asked, as before)
  bool user_all = false; // VGPU_HOST_GPU_ALL is set (to anything): the user chose the admission
  bool user_route = false;   // VGPU_HOST_GPU_ROUTE names a policy or turns the router off ("0", "default", "card", "cpu")
};
inline R28TorchkSwitches r28torchk_switches(const char* (*get)(const char*)) {
  R28TorchkSwitches s;
  s.on = lib_env_flag(get("VGPU_HOST_GPU_TORCHK"), false);
  s.engage = lib_env_flag(get("VGPU_HOST_GPU_TORCHK_ENGAGE"), true);
  s.small = lib_env_flag(get("VGPU_HOST_GPU_TORCHK_SMALL"), true);
  s.no_rule = lib_env_flag(get("VGPU_HOST_GPU_TORCHK_NO_RULE"), true);
  const char* all = get("VGPU_HOST_GPU_ALL");
  s.user_all = all && *all;
  const char* route = get("VGPU_HOST_GPU_ROUTE");
  s.user_route = route && *route && !(route[0] == '1' && !route[1]);
  return s;
}

// Whether a library call stays on the card's library under the card-first admission while the card holds memory (asked where patch 0067 made it
// step aside). `settle2`: patch 0079's switch; without it the call would pull the whole live memory first, which is what 0067 avoided.
inline bool r28torchk_libs_stay(const R28TorchkSwitches& s, bool settle2, bool verify) { return s.on && settle2 && !verify; }

// Whether the card-first admission starts now: a library call of 0073's families has just returned `code` (1: the card computed it).
inline bool r28torchk_engages(const R28TorchkSwitches& s, bool settle2, bool verify, bool policy_active, bool dead, bool engaged, int code) {
  return s.on && s.engage && settle2 && !verify && policy_active && !dead && !engaged && !s.user_all && !s.user_route && code == 1;
}

// The card-first admission is on and the card alone holds memory: a library call that went to the host now would bring its operands back.
inline bool r28torchk_held(const R28TorchkSwitches& s, bool settle2, bool verify, bool all_on, bool dead, int64_t card_resident) {
  return s.on && settle2 && !verify && all_on && !dead && card_resident > 0;
}
// Whether a call under the rule's min_work goes to the card all the same.
inline bool r28torchk_small_to_card(const R28TorchkSwitches& s, bool settle2, bool verify, bool all_on, bool dead, int64_t card_resident) {
  return s.small && r28torchk_held(s, settle2, verify, all_on, dead, card_resident);
}
// Whether the measured rule (lib_choose: card or host by the times of both) is left unasked and the card takes the call.
inline bool r28torchk_skips_rule(const R28TorchkSwitches& s, bool settle2, bool verify, bool all_on, bool dead, int64_t card_resident) {
  return s.no_rule && r28torchk_held(s, settle2, verify, all_on, dead, card_resident);
}

struct R28TorchkStats {
  uint64_t libs_stayed = 0;     // library calls that did not step aside
  uint64_t small_to_card = 0;   // calls under min_work given to the card
  uint64_t rule_skipped = 0;    // calls given to the card without the measured rule
  uint64_t engaged_at = 0;      // the launches the runtime had seen when the admission started (card + simulator)
  uint64_t launches_after = 0;  // launches on the card after it
};

}  // namespace vgpu::hostgpu
