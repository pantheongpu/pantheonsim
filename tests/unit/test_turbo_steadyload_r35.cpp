// Round 35 part C (docs/triton-r35.md): VGPU_HOST_GPU_STEADYLOAD (vgpu/host_gpu_r35_steadyload.hpp), route3's rule 4 only over a common load.
// The switch's values, the common-load test, and route3's choose_steady / ratio on the record the clang-built program of part C made on the A10G
// (default 1.342 s whole, 0.0005 s steady; card 0.405 s whole, 0.0032 s steady): rule 4 chose the default with the guard off, and leaves the choice
// to the whole runs (the card) with it on; real Ergo's shape (a ~370 s load on each policy, the card's steady part cheaper) still goes by rule 4.
#include <map>
#include <string>

#include "vgpu/host_gpu_r28_route2.hpp"
#include "vgpu/host_gpu_r35_steadyload.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;
using namespace vgpu::hostgpu::r28route2;

namespace {
Price priced(double wall, double steady) {
  Price q;
  q.n = 1;
  q.wall_n = 1;
  q.wall_s = wall;
  q.steady_n = 1;
  q.steady_s = steady;
  q.busy_s = wall;
  return q;
}
Config2 on() {
  Config2 c;
  c.route3 = true;
  return c;
}
}  // namespace

VTEST(steadyload_switch) {
  VCHECK(r35sl::parse_ratio(nullptr) == 0);
  VCHECK(r35sl::parse_ratio("") == 0);
  VCHECK(r35sl::parse_ratio("0") == 0);
  VCHECK(r35sl::parse_ratio("1") == 1.5);
  VCHECK(r35sl::parse_ratio("2.5") == 2.5);
  VCHECK(r35sl::parse_ratio("0.5") == 0);
  VCHECK(r35sl::parse_ratio("x") == 0);
  r35sl::set_ratio(1.5);
  VCHECK(r35sl::ratio() == 1.5);
  r35sl::set_ratio(0);
  VCHECK(r35sl::ratio() == 0);
}

VTEST(steadyload_common_load) {
  const Price dflt = priced(1.342, 0.0005), card = priced(0.405, 0.0032);
  VCHECK(!r35sl::common_load(dflt, card, 1.5));
  VCHECK(r35sl::common_load(dflt, card, 0));   // off: always common
  const Price e0 = priced(371.0, 9.0), e1 = priced(380.0, 7.5);
  VCHECK(r35sl::common_load(e0, e1, 1.5));
  const Price p[3] = {dflt, card, e0};
  const int two[2] = {0, 1}, one[1] = {0};
  VCHECK(!r35sl::common_load_all(p, two, 2, 1.5));
  VCHECK(r35sl::common_load_all(p, one, 1, 1.5));
}

VTEST(steadyload_clang_record) {
  Record2 r;
  r.p[kDefault] = priced(1.342, 0.0005);
  r.p[kCard] = priced(0.405, 0.0032);
  const Config2 c = on();
  const int cand[2] = {kDefault, kCard};
  r35sl::set_ratio(0);   // the guard off: rule 4 decides, on the 16 launches after the only checkpoint
  VCHECK(r3::choose_steady(r, c, cand, 2, nullptr) == kDefault);
  VCHECK(r3::ratio(r.p[kCard], r.p[kDefault], c) > 6);
  VCHECK(choose(r, c) == kDefault);
  r35sl::set_ratio(1.5);   // on: not one load, the whole runs decide
  VCHECK(r3::choose_steady(r, c, cand, 2, nullptr) == -1);
  VCHECK(r3::ratio(r.p[kCard], r.p[kDefault], c) < 0.31);
  VCHECK(choose(r, c) == kCard);
}

VTEST(steadyload_ergo_shape_keeps_rule4) {
  Record2 r;
  r.p[kDefault] = priced(371.0, 9.0);   // a ~370 s load on each policy; the card's steady part cheaper, its whole run dearer (its first push)
  r.p[kCard] = priced(380.0, 7.5);
  const Config2 c = on();
  const int cand[2] = {kDefault, kCard};
  r35sl::set_ratio(1.5);
  VCHECK(r3::choose_steady(r, c, cand, 2, nullptr) == kCard);
  r35sl::set_ratio(0);
  VCHECK(r3::choose_steady(r, c, cand, 2, nullptr) == kCard);
}

VTEST_MAIN
