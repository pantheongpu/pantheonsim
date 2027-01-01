// Round 37 part C (patch 0198, docs/settle-r37.md): VGPU_HOST_GPU_ROUTE_FIRSTUSE on route3's records. No driver, no card. The prices are those of a
// mini-h2048 series on the RTX PRO 6000 that never went to the card (docs/settle-r37-data/).
#include <cmath>
#include <cstring>
#include <string>

#include "vgpu/host_gpu_r28_route2.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;
using namespace vgpu::hostgpu::r28route2;

namespace {

constexpr uint64_t kKey = 0x7654321;

Config2 config(bool first_use) {
  Config2 c;
  c.route3 = true;
  c.first_cheapest = true;
  c.again_ratio = 1.10;
  c.first_use = first_use;
  return c;
}

Price whole(double wall, double busy, double once, uint32_t n = 1) {
  Price q;
  q.n = q.wall_n = n;
  q.wall_s = wall, q.busy_s = busy, q.units = 73601, q.once_s = once;
  return q;
}

// Every policy priced, the card's one run dear through its first loads.
Record2 failing() {
  Record2 r;
  r.runs = 5;
  r.steady = kDefault;
  r.p[kDefault] = whole(4.437, 3.199, 0.043);
  r.p[kCard] = whole(5.139, 2.726, 1.194);
  r.p[kCpu] = whole(4.753, 3.614, 0, 2);
  return r;
}

// One whole run under the record's plan: `once` seconds of loads at the first unit, then `each` a unit.
void run(Table2& t, const Config2& c, double once, double each, double start, int units = 400) {
  r27::Router router{r27::Config{}};
  Session s(c, &router, false);
  if (t.count(kKey)) s.take(t[kKey]);
  double now = 0, one = 0;
  for (int u = 0; u < units; ++u) {
    s.unit(now, -1, 0, one, start + now, 0);
    if (u == 0) one = once, now += once;
    now += each;
  }
  s.store(t[kKey], start + now);
}

const char* none(const char*) { return nullptr; }
const char* one(const char* n) { return std::strcmp(n, "VGPU_HOST_GPU_ROUTE_FIRSTUSE") ? nullptr : "1"; }
const char* zero(const char* n) { return std::strcmp(n, "VGPU_HOST_GPU_ROUTE_FIRSTUSE") ? nullptr : "0"; }
const char* no_defaults(const char* n) { return std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS") ? nullptr : "0"; }

}  // namespace

VTEST(the_switch) {
  VCHECK(r37fu::on(one));
  VCHECK(!r37fu::on(zero));
  VCHECK(!r37fu::on(no_defaults));
  VCHECK(r37fu::on(none) == r28_default_on("VGPU_HOST_GPU_ROUTE_FIRSTUSE"));
}

VTEST(a_card_run_that_lost_by_its_first_loads_runs_again) {
  const Record2 r = failing();
  const Plan off = plan(&r, config(false)), on = plan(&r, config(true));
  VCHECK(off.kind == Plan::Choice && off.policy == kDefault);   // (the program never went to the card again)
  VCHECK(on.kind == Plan::Trial && on.policy == kCard && on.ref == kDefault);
}

VTEST(only_when_the_loads_explain_the_loss_and_only_once) {
  Record2 r = failing();
  r.p[kCard].once_s = 0.5;   // (4.64 s without them: it lost all the same)
  VCHECK(plan(&r, config(true)).kind == Plan::Choice);
  r = failing();
  r.p[kCard].once_s = 0;     // (a record of a build before the patch)
  VCHECK(plan(&r, config(true)).kind == Plan::Choice);
  r = failing();
  r.p[kCard].n = r.p[kCard].wall_n = 2;
  VCHECK(plan(&r, config(true)).kind == Plan::Choice);
}

VTEST(the_second_run_settles_the_program_on_the_card) {
  for (const bool on : {false, true}) {
    const Config2 c = config(on);
    Table2 t;
    t[kKey] = failing();
    t[kKey].p[kCard] = Price{};
    t[kKey].p[kCpu].aborted = 1;
    run(t, c, 1.194, 0.0068, 1.2);   // the card's first run, 5.11 s
    VCHECK(t[kKey].p[kCard].n == 1);
    VCHECK(std::fabs(t[kKey].p[kCard].once_s - (on ? 1.194 : 0)) < 1e-9);
    run(t, c, 0.37, on ? 0.0068 : 0.008, 1.2);   // on: the card again, 4.29 s; off: the default
    VCHECK(t[kKey].p[kCard].n == (on ? 2u : 1u));
    VCHECK(t[kKey].p[kCard].once_s == 0 || !on);
    Plan pl = plan(&t[kKey], c);
    if (on) {   // (the default is now 1.03 behind the card, within again_ratio: its own second run comes first, held to the card)
      VCHECK(pl.kind == Plan::Trial && pl.policy == kDefault && pl.ref == kCard);
      run(t, c, 0.043, 0.008, 1.2);
      pl = plan(&t[kKey], c);
    }
    VCHECK(pl.kind == Plan::Choice && pl.policy == (on ? kCard : kDefault));
  }
}

VTEST(the_table_keeps_the_seconds_and_is_as_before_without_the_switch) {
  Table2 t, back;
  t[kKey] = failing();
  const std::string s = format_table2(t, true);
  VCHECK(s.find("\nL ") != std::string::npos);
  VCHECK(parse_table2(s, &back, true));
  VCHECK(std::fabs(back[kKey].p[kCard].once_s - 1.194) < 1e-9);
  VCHECK(format_table2(t).find("\nL ") == std::string::npos);
  std::string bad = s;
  bad.replace(bad.find("\nL ") + 1, 1, "Z");
  VCHECK(!parse_table2(bad, &back, true));
  Table2 u;
  run(u, config(false), 1, 0.01, 1);
  run(u, config(false), 1, 0.01, 1);
  VCHECK(format_table2(u, true).find("\nL ") == std::string::npos);
}

VTEST_MAIN
