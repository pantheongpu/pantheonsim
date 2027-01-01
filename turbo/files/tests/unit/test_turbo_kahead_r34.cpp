// Round 34 part Q (patch 0137, docs/kcache-r34.md): VGPU_HOST_GPU_SECONDRUN_AHEAD (vgpu/host_gpu_r34_kahead.hpp). The switch (off unless set), the
// cap, and the exit's decision for one remembered module: which modules get their card image queued for 0132's helper, and which are marked so a
// later exit skips them. No driver, no card.
#include <cstring>

#include "vgpu/host_gpu_r34_kahead.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
const char* g_sw = nullptr;
const char* g_defaults = nullptr;
const char* fake(const char* n) {
  if (!std::strcmp(n, "VGPU_HOST_GPU_SECONDRUN_AHEAD")) return g_sw;
  if (!std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS")) return g_defaults;
  return nullptr;
}
void set(const char* sw, const char* defaults = nullptr) { g_sw = sw, g_defaults = defaults; }
r34ka::Facts queueable() {   // a Mercury image the card never loaded, not done, not listed, under the cap
  r34ka::Facts f;
  f.mercury = true;
  return f;
}
}  // namespace

VTEST(switch_is_off_unless_set) {
  set(nullptr);
  VCHECK(!r34ka::on(fake));
  set(nullptr, "1");   // (not one of 0090's defaults)
  VCHECK(!r34ka::on(fake));
  set("1");
  VCHECK(r34ka::on(fake));
  set("1", "0");   // (a set value wins over DEFAULTS=0)
  VCHECK(r34ka::on(fake));
  set("0");
  VCHECK(!r34ka::on(fake));
  set("off");
  VCHECK(!r34ka::on(fake));
  set("");
  VCHECK(!r34ka::on(fake));
}

VTEST(cap_defaults_to_1024_mib) {
  VCHECK(r34ka::cap_bytes(nullptr) == (1024ull << 20) && r34ka::cap_bytes("") == (1024ull << 20) && r34ka::cap_bytes("x") == (1024ull << 20));
  VCHECK(r34ka::cap_bytes("0") == (1024ull << 20) && r34ka::cap_bytes("-5") == (1024ull << 20) && r34ka::cap_bytes("12k") == (1024ull << 20));
  VCHECK(r34ka::cap_bytes("256") == (256ull << 20) && r34ka::cap_bytes("1.5") == (1ull << 20));
}

VTEST(only_a_new_mercury_image_is_queued) {
  VCHECK(r34ka::decide(queueable()) == r34ka::Act::Queue);
  r34ka::Facts f = queueable();
  f.mercury = false;
  VCHECK(r34ka::decide(f) == r34ka::Act::Plain);   // (nothing for the driver to finalize: it loads as it is)
  f = queueable(), f.done = true;
  VCHECK(r34ka::decide(f) == r34ka::Act::Done);
  f = queueable(), f.dup = true;
  VCHECK(r34ka::decide(f) == r34ka::Act::Dup);
  f = queueable(), f.over_cap = true;
  VCHECK(r34ka::decide(f) == r34ka::Act::OverCap);
  f = queueable(), f.ptx = true;
  VCHECK(r34ka::decide(f) == r34ka::Act::Ptx);   // (the driver's JIT cache keeps the card's PTX compiles)
  f = queueable(), f.refused = true;
  VCHECK(r34ka::decide(f) == r34ka::Act::Refused);
  f = queueable(), f.no_card = true;
  VCHECK(r34ka::decide(f) == r34ka::Act::NoCard);
}

VTEST(the_cheap_facts_come_first) {
  r34ka::Facts f = queueable();
  f.loaded = true, f.marked = true, f.no_card = true;
  VCHECK(r34ka::decide(f) == r34ka::Act::Loaded);   // (0132's note has it)
  f.loaded = false;
  VCHECK(r34ka::decide(f) == r34ka::Act::Marked);   // (a marked module costs no image)
  f.marked = false;
  VCHECK(r34ka::decide(f) == r34ka::Act::NoCard);
}

VTEST(marks_skip_only_what_is_settled) {
  using A = r34ka::Act;
  VCHECK(r34ka::marks(A::Queue) && r34ka::marks(A::Done) && r34ka::marks(A::Dup) && r34ka::marks(A::Plain) && r34ka::marks(A::Ptx));
  VCHECK(!r34ka::marks(A::Loaded) && !r34ka::marks(A::Marked) && !r34ka::marks(A::NoCard) && !r34ka::marks(A::OverCap) && !r34ka::marks(A::Refused));
}

VTEST(stats_count_each_decision_once) {
  r34ka::Stats st;
  for (r34ka::Act a : {r34ka::Act::Queue, r34ka::Act::Queue, r34ka::Act::Loaded, r34ka::Act::Marked, r34ka::Act::Plain, r34ka::Act::OverCap}) st.count(a);
  VCHECK(st.modules == 6 && st.queued == 2 && st.loaded == 1 && st.marked == 1 && st.plain == 1 && st.over_cap == 1 && st.done == 0);
}

VTEST_MAIN
