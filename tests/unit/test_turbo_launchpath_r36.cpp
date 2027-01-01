// Round 36 wave 7 part U7 (patch 0184, docs/launchpath-r36.md): VGPU_HOST_GPU_LAUNCHPATH (vgpu/host_gpu_r36_launchpath.hpp), the router's begin_known and
// the telemetry's launches written later. No card.
#include <map>
#include <string>

#include "vgpu/host_gpu_r27_route.hpp"
#include "vgpu/host_gpu_r36_launchpath.hpp"
#include "vtest.hpp"

namespace lp = vgpu::hostgpu::r36lp;
namespace r27 = vgpu::hostgpu::r27;

static std::map<std::string, std::string> g_env;
static const char* get(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}

VTEST(the_switch_follows_the_default_list) {
  g_env.clear();
  VCHECK(lp::on_with(get) == vgpu::hostgpu::r28_default_on("VGPU_HOST_GPU_LAUNCHPATH"));
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "0";
  VCHECK(!lp::on_with(get));
  g_env["VGPU_HOST_GPU_LAUNCHPATH"] = "1";
  VCHECK(lp::on_with(get));
  for (const char* v : {"0", "", "yes", "11"}) {
    g_env["VGPU_HOST_GPU_LAUNCHPATH"] = v;
    VCHECK(!lp::on_with(get));
  }
}

VTEST(a_site_is_a_stub_with_a_shape) {
  lp::Sites sites;
  int a = 0, b = 0;
  const lp::Shape s1{4, 1, 1, 256, 1, 1, 0}, s2{5, 1, 1, 256, 1, 1, 0}, s3{4, 1, 1, 256, 1, 1, 64};
  VCHECK(!sites.find(&a, s1));
  lp::Site& n = sites.slot(&a, s1);
  n.stub = &a;
  n.shape = s1;
  n.nargs = 3;
  VCHECK(sites.find(&a, s1) == &n);
  VCHECK(!sites.find(&a, s2));
  VCHECK(!sites.find(&b, s1));
  VCHECK(!sites.find(&a, s3));   // (another size of dynamic shared memory)
  VCHECK(&sites.slot(&a, s1) == &n);   // (learned again: in its place)
  // Many sites: every one is found or gone, never another's.
  static char stubs[6000];
  for (size_t i = 0; i < sizeof stubs; ++i) {
    lp::Site& k = sites.slot(&stubs[i], s1);
    k = lp::Site{};
    k.stub = &stubs[i];
    k.shape = s1;
    k.nargs = static_cast<uint32_t>(i);
  }
  size_t found = 0;
  for (size_t i = 0; i < sizeof stubs; ++i)
    if (const lp::Site* k = sites.find(&stubs[i], s1)) {
      ++found;
      VCHECK(k->nargs == i);
    }
  VCHECK(found > 1000 && sites.replaced > 0);
}

VTEST(an_argument_may_point_to_host_memory) {
  struct Range {
    uint64_t lo = 0, hi = 0, dev_lo = 0, dev_hi = 0;
    bool in_device_window = false;
  } r;
  uint64_t a[5] = {0, 0x3000, 1, ~0ull, 0x5000};
  VCHECK(!lp::may_point_to_host(a, sizeof a, r));   // (nothing mapped)
  r.lo = ~0ull;
  VCHECK(!lp::may_point_to_host(a, sizeof a, r));   // (as it is before the first mapping)
  r = {0x1000, 0x9000, 0x3000, 0x6000, false};
  VCHECK(!lp::may_point_to_host(a, sizeof a, r));   // (device addresses, and numbers outside)
  r.in_device_window = true;
  VCHECK(lp::may_point_to_host(a, sizeof a, r));
  r.in_device_window = false;
  a[4] = 0x6000;
  VCHECK(lp::may_point_to_host(a, sizeof a, r));
  VCHECK(!lp::may_point_to_host(a, sizeof a - 1, r));   // (whole words only)
  a[4] = 0x9000;
  VCHECK(!lp::may_point_to_host(a, sizeof a, r));
  a[2] = 0x1000;
  VCHECK(lp::may_point_to_host(a, sizeof a, r));
}

VTEST(the_environment_array_is_compared_entry_by_entry) {
  char x[] = "A=1", y[] = "B=2", z[] = "B=3";
  char* env[4] = {x, y, nullptr, nullptr};
  lp::EnvArray e;
  VCHECK(!e.same(env));
  e.note(env);
  VCHECK(e.same(env));
  env[1] = z;   // (an entry replaced)
  VCHECK(!e.same(env));
  e.note(env);
  env[2] = y;   // (one added in place)
  VCHECK(!e.same(env));
  e.note(env);
  VCHECK(e.same(env));
  env[1] = nullptr;   // (removed: shorter)
  VCHECK(!e.same(env));
  char* other[4] = {x, z, y, nullptr};
  env[1] = z;
  VCHECK(e.same(env) && !e.same(other));   // (another array with the same entries: read again)
  VCHECK(!e.same(nullptr));
}

VTEST(the_last_name_is_a_string_or_a_kept_one) {
  lp::LastName n;
  n = std::string("one");
  VCHECK(n.str() == "one" && !(n != std::string("one")) && n != std::string("two"));
  const std::string* k = lp::kept("kernel");
  VCHECK(k == lp::kept(std::string("ker") + "nel"));
  n.keep(k);
  VCHECK(n.str() == "kernel" && "a " + n == "a kernel");
  n = std::string("three");
  VCHECK(n.str() == "three");
}

// A fixed run asked by begin and one asked by begin_known: the same counts, times and answers.
VTEST(begin_known_is_begin_for_a_fixed_run) {
  r27::Config c;
  c.route2 = c.route3 = true;
  r27::Router a(c), b(c);
  a.fix(r27::kCard);
  b.fix(r27::kCard);
  VCHECK(!b.steady_on(r27::kCard));   // (not started)
  double t = 0;
  uint64_t known = 0;
  for (int i = 0; i < 5000; ++i) {
    const uint64_t key = 1 + static_cast<uint64_t>(i * 7 % 13) + (i > 3000 ? 100 : 0);
    t += 1e-5 * (1 + i % 3);
    VCHECK(a.begin(key, t) == r27::kCard);
    if (b.steady_on(r27::kCard)) {
      b.begin_known(*b.stat(key), t);
      ++known;
    } else {
      VCHECK(b.begin(key, t) == r27::kCard);
    }
    a.queued();
    b.queued();
    if (i % 50 == 49) {
      a.wait(1e-6);
      b.wait(1e-6);
    }
  }
  VCHECK(known > 4000);
  VCHECK(a.units() == b.units() && a.windows() == b.windows() && a.switches() == b.switches());
  VCHECK(a.table().size() == b.table().size());
  for (const auto& [key, k] : a.table()) {
    const r27::KeyStat* o = b.find(key);
    VCHECK(o && o->n == k.n && o->recent == k.recent && o->window == k.window && o->launches[r27::kCard] == k.launches[r27::kCard] && o->ref == k.ref && o->covered == k.covered);
    for (int p = 0; p < r27::kPolicies; ++p) VCHECK(o->sum[p] == k.sum[p] && o->cnt[p] == k.cnt[p]);
  }
  b.fix(r27::kDefault);
  VCHECK(!b.steady_on(r27::kCard));
}

VTEST_MAIN
