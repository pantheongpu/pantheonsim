// Round 39 part f (docs/frameworks-r39.md): VGPU_HOST_GPU_LIBSTORES=1 (off when not set): VGPU_HOST_GPU_CARDSTORES (patch 0229) for a program whose library calls
// brought it to the card.
//
// CARDSTORES loads a program's kernels without the recording of their stores where the route record says that its last run stayed on the card. A program's first cuDNN
// call on the card drops the router (r28torchk_lib), so such a program never gets a route record, and its kernels recorded in every run: a TensorFlow
// convolution net took 2.63 ms a step for native's 1.47. With the switch the program leaves a note of its own beside the route record once it is in the pass-through
// state under the library's card policy, and the next run goes by it. A launch that leaves the state says so in the note for good: that program records as before.
// Correct whatever happens later, as with CARDSTORES: a launch of a kernel that records nothing marks every chunk as the card's.
//
// No driver, no file in this header: the note's text and the rules (tests/unit/test_turbo_libstores_r39.cpp).
#pragma once

#include <cstdint>
#include <string>

namespace vgpu::hostgpu::r39ls {

// Off unless the text is exactly "1".
inline bool switch_on(const char* v) { return v && v[0] == '1' && !v[1]; }

// The note's key: a changed script or changed arguments are another program. (`side`: r38rk::side_key, equal to `exact` when the program is not one it knows.)
constexpr uint64_t key(uint64_t side, uint64_t exact) { return (side ^ (exact >> 29)) * 0x9e3779b97f4a7c15ull ^ exact; }

enum class Note { None, Stayed, Left };   // no note (or not one of ours), the last run stayed on the card, a run left it

inline constexpr const char* kStayed = "pantheonsim-libstores 1\nstayed\n";
inline constexpr const char* kLeft = "pantheonsim-libstores 1\nleft\n";
inline const char* text(Note n) { return n == Note::Stayed ? kStayed : n == Note::Left ? kLeft : ""; }
inline Note parse(const std::string& s) { return s == kStayed ? Note::Stayed : s == kLeft ? Note::Left : Note::None; }

// A run that loaded its kernels without the recording and still sends launches to the simulator has a note that is wrong: after this many the note says so. (Few are
// harmless, each one brings its chunks back; a program that goes back and forth never enters the pass-through state, so it would never be seen to leave it.)
inline constexpr uint32_t kWrongAfter = 32;
inline bool went_wrong(bool sw, uint64_t plain_modules, bool sent, uint32_t* kept) { return sw && plain_modules && !sent && ++*kept == kWrongAfter; }

// What the note says after this run's state changed: the state entered (or the library's policy begun inside it), left, or all-card backed off.
inline Note next(Note was, bool engaged, bool all_card, bool in_state, bool left) {
  if (was == Note::Left) return Note::Left;
  if (left) return was == Note::Stayed || engaged ? Note::Left : was;   // (a program without library calls is the route record's)
  return engaged && all_card && in_state ? Note::Stayed : was;
}

// Whether this run's kernels are loaded without the recording, where the route record does not say so.
inline bool unrecorded(bool sw, bool stores_sw, Note n, bool verify, bool dead, bool backed_off) {
  return sw && stores_sw && n == Note::Stayed && !verify && !dead && !backed_off;
}

}  // namespace vgpu::hostgpu::r39ls
