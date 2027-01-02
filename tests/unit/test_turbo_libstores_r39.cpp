// Round 39 part f: VGPU_HOST_GPU_LIBSTORES's note and rules (vgpu/host_gpu_r39_libstores.hpp).
#include "vgpu/host_gpu_r39_libstores.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu::r39ls;

VTEST(libstores_off_unless_one) {
  for (const char* v : {static_cast<const char*>(nullptr), "", "0", "11", "on"}) VCHECK(!switch_on(v));
  VCHECK(switch_on("1"));
}

VTEST(libstores_note_round_trip) {
  for (Note n : {Note::None, Note::Stayed, Note::Left}) VCHECK(parse(text(n)) == n);
  VCHECK(parse("pantheonsim-libstores 1\nstay") == Note::None);   // (torn)
  VCHECK(parse("pantheonsim-libstores 2\nstayed\n") == Note::None);   // (another version)
}

VTEST(libstores_note_follows_the_run) {
  VCHECK(next(Note::None, true, true, true, false) == Note::Stayed);
  VCHECK(next(Note::None, false, true, true, false) == Note::None);   // (no library call: the route record's program)
  VCHECK(next(Note::None, true, false, true, false) == Note::None);   // (all-card backed off)
  VCHECK(next(Note::None, true, true, false, false) == Note::None);   // (not in the state yet)
  VCHECK(next(Note::None, false, false, false, true) == Note::None);
  VCHECK(next(Note::None, true, true, true, true) == Note::Left);
  VCHECK(next(Note::Stayed, false, false, false, true) == Note::Left);   // (left before its first library call)
  VCHECK(next(Note::Left, true, true, true, false) == Note::Left);   // (for good)
}

VTEST(libstores_unrecorded_only_by_a_good_note) {
  VCHECK(unrecorded(true, true, Note::Stayed, false, false, false));
  VCHECK(!unrecorded(false, true, Note::Stayed, false, false, false));
  VCHECK(!unrecorded(true, false, Note::Stayed, false, false, false));   // (CARDSTORES=0)
  VCHECK(!unrecorded(true, true, Note::None, false, false, false));
  VCHECK(!unrecorded(true, true, Note::Left, false, false, false));
  VCHECK(!unrecorded(true, true, Note::Stayed, true, false, false));
  VCHECK(!unrecorded(true, true, Note::Stayed, false, true, false));
  VCHECK(!unrecorded(true, true, Note::Stayed, false, false, true));
}

VTEST(libstores_key_has_both_parts) {
  VCHECK(key(1, 2) != key(1, 3));
  VCHECK(key(1, 2) != key(2, 2));
  VCHECK(key(5, 5) != key(6, 6));
}

VTEST(libstores_wrong_note_is_seen_once) {
  uint32_t kept = 0;
  int said = 0;
  for (int i = 0; i < 100; ++i) said += went_wrong(true, 1, i % 2 == 0, &kept);
  VCHECK_EQ(said, 1);
  kept = 0;
  for (int i = 0; i < 100; ++i) VCHECK(!went_wrong(false, 1, false, &kept) && !went_wrong(true, 0, false, &kept) && !went_wrong(true, 1, true, &kept));
}

VTEST_MAIN
