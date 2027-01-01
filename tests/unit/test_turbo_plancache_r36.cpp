// Round 36 part B7 (docs/plancache-r36.md, patch 0190): the bound on turbo's kept library shapes (vgpu/host_gpu_r36_plancache.hpp) without a card: the setting, the bound's
// arithmetic, the order of use with evictions as the runtime makes them, the box of dropped names, and that a freed shape's key gives its graph back.
#include <map>
#include <string>
#include <thread>

#include "vgpu/host_gpu_r36_convplan.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

VTEST(plancache_keep_setting) {
  VCHECK(r36pc::keep_of(nullptr) == r36pc::kKeep && r36pc::keep_of("") == r36pc::kKeep);
  VCHECK(r36pc::keep_of("200") == 200);
  VCHECK(r36pc::keep_of("1") == r36pc::kKeepLeast);
  VCHECK(r36pc::keep_of("999999999999") == r36pc::kKeepMost);
  for (const char* bad : {"0", "-5", "12x", "x"}) VCHECK(r36pc::keep_of(bad) == r36pc::kKeep);
}

VTEST(plancache_excess) {
  VCHECK(r36pc::excess(0, 16) == 0 && r36pc::excess(16, 16) == 0);
  VCHECK(r36pc::excess(17, 16) == 3);   // (one too many, and an eighth of the cap)
  VCHECK(r36pc::excess(1025, 1024) == 129);
  VCHECK(r36pc::excess(9, 1) == 8);     // (all but one)
}

namespace {
struct Shape {
  int id = 0, made = 0;
  bool warm = false;
  r36pc::Use<Shape> use;
};
// The runtime's rule on plain objects: a used shape is made when it is not there, and the oldest go.
struct Table {
  std::map<int, Shape> all;
  r36pc::Order<Shape> order;
  size_t cap, most = 0;
  int evicted = 0;
  explicit Table(size_t c) : cap(c) {}
  Shape& use(int id) {
    Shape& s = all[id];
    s.id = id;
    if (!s.warm) s.warm = true, ++s.made;
    order.touch(&s);
    for (size_t n = r36pc::excess(order.size(), cap); n && order.oldest() != &s; --n) {
      Shape* const o = order.oldest();
      o->warm = false;
      order.remove(o);
      ++evicted;
    }
    most = std::max(most, order.size());
    return s;
  }
};
}  // namespace

VTEST(plancache_bounded_and_made_again) {
  Table t(64);
  for (int i = 0; i < 5000; ++i) t.use(i);
  VCHECK(t.most <= 64 && t.order.size() >= 56 && t.evicted == 5000 - static_cast<int>(t.order.size()));
  VCHECK(t.use(4999).made == 1);   // (still there)
  VCHECK(t.use(0).made == 2);      // (freed, and made again)
  VCHECK(t.use(0).made == 2);
}

VTEST(plancache_last_used_stay) {
  Table t(16);
  for (int i = 0; i < 1000; ++i) t.use(i), t.use(-1), t.use(-2);   // (two shapes in every step among ever new ones)
  VCHECK(t.all[-1].made == 1 && t.all[-2].made == 1 && t.order.size() <= 16);
  Table fits(16);
  for (int r = 0; r < 50; ++r)
    for (int i = 0; i < 16; ++i) fits.use(i);
  VCHECK(fits.evicted == 0 && fits.all[7].made == 1);
}

VTEST(plancache_order_remove) {
  r36pc::Order<Shape> o;
  Shape a, b;
  o.touch(&a), o.touch(&b), o.touch(&a);
  VCHECK(o.oldest() == &b);
  o.remove(&b), o.remove(&b);
  VCHECK(o.size() == 1 && o.oldest() == &a && !b.use.in);
  o.remove(&a);
  VCHECK(o.oldest() == nullptr);
}

VTEST(plancache_drops) {
  r36pc::Drops d;
  VCHECK(!d.ready(0, 1) && !d.ready(-1, 0) && !d.ready(r36pc::Drops::kDevices, 0));
  d.put(-1, 3), d.put(r36pc::Drops::kDevices, 3);
  d.put(2, 7), d.put(2, 7), d.put(0, 1);
  VCHECK(d.ready(2, 2) && !d.ready(2, 3) && d.ready(0, 1) && !d.ready(1, 1));
  const std::vector<int64_t> v = d.take(2);
  VCHECK(v.size() == 2 && v[0] == 7 && v[1] == 7);   // (a name held twice is let go of twice)
  VCHECK(!d.ready(2, 1) && d.take(2).empty() && d.take(0).size() == 1);
  std::thread a([&] { for (int i = 0; i < 1000; ++i) d.put(1, i); }), b([&] { for (int i = 0; i < 1000; ++i) d.put(1, i); });
  a.join(), b.join();
  VCHECK(d.take(1).size() == 2000);
}

VTEST(plancache_graph_from_key) {
  const auto attr = [](int name, int type, std::vector<uint8_t> bytes) {
    r36cp::NodeAttr a;
    a.name = name, a.type = type, a.count = static_cast<int64_t>(bytes.size() / 8), a.bytes = std::move(bytes);
    return a;
  };
  r36cp::Node leaf, mid, top;
  leaf.type = 17, leaf.attrs = {attr(902, 3, std::vector<uint8_t>(32, 9)), attr(906, 3, {1, 0, 0, 0, 0, 0, 0, 0})};
  mid.type = 10;
  mid.attrs = {attr(700, 4, {0, 0, 128, 63}), attr(704, 15, {})};
  mid.attrs[1].kids = {leaf, leaf}, mid.attrs[1].count = 2;
  top.type = 15;
  top.attrs = {attr(801, 15, {}), attr(800, 0, {})};
  top.attrs[0].kids = {mid};
  std::string key, again;
  r36cp::append(key, top);
  const size_t end = key.size();
  key += "mode";
  r36cp::Node back;
  size_t at = 0;
  VCHECK(r36cp::parse(key, at, &back) && at == end);
  r36cp::append(again, back);
  VCHECK(again == key.substr(0, end));
  for (size_t cut = 0; cut < end; ++cut) {   // (a key cut short is refused, not read past)
    at = 0;
    r36cp::Node n;
    VCHECK(!r36cp::parse(key.substr(0, cut), at, &n));
  }
}

VTEST(plancache_same_configuration) {
  r36cp::Engine a;
  a.id = 1, a.index = 28, a.num_notes = {0}, a.beh_notes = {1}, a.knobs = {{3, 4}};
  r36cp::Engine b = a;
  b.id = 900;
  VCHECK(a.same(b));   // (the name does not count)
  b.knobs[0].second = 5;
  VCHECK(!a.same(b));
  b = a, b.index = 29;
  VCHECK(!a.same(b));
  b = a, b.num_notes.clear();
  VCHECK(!a.same(b));
}

VTEST_MAIN
