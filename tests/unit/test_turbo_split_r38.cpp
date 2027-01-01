// Round 38 part B (docs/split-r38.md, patch 0218): VGPU_HOST_GPU_SPLIT (vgpu/host_gpu_r38_split.hpp) without a card: the switch, which units of a range go to host memory, what the
// launches' addresses say is hot, which units change places, and the pieces' accounting.
#include <map>
#include <string>

#include "vgpu/host_gpu_r36_unback.hpp"
#include "vgpu/host_gpu_r38_split.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
constexpr uint64_t M = 1ull << 20, G = 2 * M, U = r38sp::kUnit, B = 1ull << 40;
uint64_t host_bytes(const std::vector<r38sp::Part>& v) {
  uint64_t n = 0;
  for (const auto& p : v) n += p.host ? p.hi - p.lo : 0;
  return n;
}
bool covers(const std::vector<r38sp::Part>& v, uint64_t lo, uint64_t hi) {
  for (const auto& p : v) {
    if (p.lo != lo || p.hi <= p.lo || p.hi - p.lo > U) return false;
    lo = p.hi;
  }
  return lo == hi;
}
}  // namespace

VTEST(split_switch) {
  g_env.clear();
  VCHECK(!r38sp::switch_with(env).on);   // off unless asked for
  for (const char* v : {"0", "", "10", "yes"}) {
    g_env["VGPU_HOST_GPU_SPLIT"] = v;
    VCHECK(!r38sp::switch_with(env).on);
  }
  g_env["VGPU_HOST_GPU_SPLIT"] = "1";
  VCHECK(r38sp::switch_with(env).on && r38sp::switch_with(env).move);
  VCHECK(r38sp::host_budget(r38sp::switch_with(env), 64ull << 30) == 32ull << 30);
  g_env["VGPU_HOST_GPU_SPLIT_HOST_MIB"] = "100";
  g_env["VGPU_HOST_GPU_SPLIT_CARD_MIB"] = "50";
  g_env["VGPU_HOST_GPU_SPLIT_MOVE"] = "0";
  const r38sp::Switch s = r38sp::switch_with(env);
  g_env["VGPU_HOST_GPU_SPLIT_AFTER"] = "7";
  VCHECK(s.after == r38sp::kFirstLook && r38sp::switch_with(env).after == 7);
  VCHECK(r38sp::host_budget(s, 64ull << 30) == 100 * M && s.card_max == 50 * M && !s.move);
  g_env["VGPU_HOST_GPU_SPLIT_HOST_MIB"] = "-1";
  VCHECK(r38sp::switch_with(env).host_max == 0);
}

VTEST(split_host_backed) {
  setenv("VGPU_HOST_GPU_SPLIT", "1", 1);   // (before the process's switch is read)
  VCHECK(r38sp::overflow_host_backed());
  r38sp::cannot() = true;
  VCHECK(!r38sp::overflow_host_backed());
  r38sp::cannot() = false;
}

VTEST(split_reserve) {
  VCHECK(r38sp::reserve(16384 * M) == 1536 * M && r38sp::reserve(600 * M) == 75 * M);
  VCHECK(r38sp::settled(16384 * M) == 512 * M && r38sp::settled(1600 * M) == 100 * M);
}

VTEST(split_looks) {
  int n = 0;   // (how many looks in ten million launches)
  for (uint64_t at = r38sp::kFirstLook; at < 10000000; at = r38sp::next_look(at)) ++n;
  VCHECK(n == 20 && r38sp::next_look(1) == 2);
}

VTEST(split_place) {
  std::vector<r38sp::Part> v;
  const uint64_t T = 16384 * M;   // the card
  const auto as_before = [&](uint64_t lo, uint64_t hi) {   // cut as r36ub::cuts does, all on the card
    const r36ub::Spans c = r36ub::cuts(lo, hi, G);
    if (c.size() != v.size() || host_bytes(v)) return false;
    for (size_t i = 0; i < c.size(); ++i)
      if (v[i].lo != c[i].first || v[i].hi != c[i].second) return false;
    return true;
  };
  // What leaves the card half free, and what is small: as without the switch.
  VCHECK(r38sp::place(B, B + 6000 * M, G, T, T, 256 * M, 0, &v) && as_before(B, B + 6000 * M));
  VCHECK(r38sp::place(B, B + 20 * M, G, T, 1000 * M, 256 * M, 0, &v) && as_before(B, B + 20 * M));
  VCHECK(r38sp::place(B, B + G, G, T, 1000 * M, 256 * M, 0, &v) && as_before(B, B + G));
  // A big range on a crowded card: units, 1536 MiB left free, the rest in the host.
  VCHECK(r38sp::place(B, B + 1024 * M, G, T, 2048 * M, 256 * M, 1024 * M, &v));
  VCHECK(covers(v, B, B + 1024 * M) && host_bytes(v) == 512 * M && !v.front().host && v.back().host && v.back().hi - v.back().lo == G);
  // ... which a small one may use.
  VCHECK(r38sp::place(B, B + 128 * M, G, T, 512 * M, 256 * M, 1024 * M, &v) && host_bytes(v) == 0);
  VCHECK(r38sp::place(B, B + 128 * M, G, T, 256 * M, 256 * M, 1024 * M, &v) && host_bytes(v) == 128 * M);
  // Not aligned to a unit: cut at the units' own boundaries.
  VCHECK(r38sp::place(B + 6 * M, B + 300 * M, G, T, 1900 * M, 256 * M, 0, &v));
  VCHECK(covers(v, B + 6 * M, B + 300 * M) && v.front().hi == B + U);
  // No room anywhere: nothing.
  VCHECK(!r38sp::place(B, B + 128 * M, G, T, 300 * M, 256 * M, 64 * M, &v));
}

VTEST(split_heat) {
  // Three units: a small tensor read whole ten times, and behind it a large one read whole once.
  const uint64_t all = 2 * U / r38sp::kPerThread;   // (threads that read two units)
  const std::vector<r38sp::Part> parts = {{B, B + U, false}, {B + U, B + 2 * U, false}, {B + 2 * U, B + 3 * U, true}};
  const auto near = [](double v, double want) { return v > want * 0.999 && v < want * 1.001; };
  const double u1 = static_cast<double>(U);
  r38sp::Heat h;
  for (int i = 0; i < 10; ++i) h.use(B, all);   // (more threads than it has bytes for: read whole, no more)
  h.use(B + U, all);
  h.use(B + 5 * U, all);   // (outside the allocation: counts for nothing)
  auto u = h.of(parts, {{B, 3 * U}});
  VCHECK(u.size() == 3 && near(u[0], 10 * u1) && near(u[1], u1) && near(u[2], u1));
  // An experts' tensor: many launches, each with threads for a sixteenth of it, are worth less than one that reads it all.
  r38sp::Heat e;
  for (int i = 0; i < 8; ++i) e.use(B + U, all / 16);
  u = e.of(parts, {{B, 3 * U}});
  VCHECK(u[0] == 0 && near(u[1], u1 / 2) && near(u[2], u1 / 2));
  e.use(B + 2 * U, 0);   // (now a tensor starts there, never read)
  u = e.of(parts, {{B, 3 * U}});
  VCHECK(near(u[1], u1) && u[2] == 0);
  e.halve();
  u = e.of(parts, {{B, 3 * U}});
  VCHECK(near(u[1], u1 / 2) && e.size() == 2);
}

VTEST(split_outgrown) {   // (live, the card, the host's part: what makes the process give up, for good)
  VCHECK(!r38sp::outgrown(20 * U, 16 * U, 4 * U) && r38sp::outgrown(20 * U + 1, 16 * U, 4 * U));
}

VTEST(split_seen) {
  r38sp::Seen s;
  VCHECK(s.weight() == 1 && s.all() == 0);
  for (int i = 0; i < 10; ++i) s.launch(0);
  VCHECK(s.weight() == 1 && s.all() == 10);
  for (int i = 0; i < 10; ++i) s.launch(980);   // (a running count: 980 more, once)
  VCHECK(s.weight() == 50 && s.all() == 1000);
  s.replays(980);
  s.halve();
  VCHECK(s.weight() == 50 && s.all() == 1000);
  for (int i = 0; i < 40; ++i) s.launch(980);
  VCHECK(s.weight() == 1 + 490.0 / 50);
  r38sp::Heat h;
  h.use(B, 1 << 30);
  VCHECK(h.of({{B, B + U, true}}, {{B, U}}, 3)[0] == 3.0 * static_cast<double>(U));
}

VTEST(split_plan) {
  std::vector<r38sp::Part> parts;
  for (uint64_t i = 0; i < 6; ++i) parts.push_back({B + i * U, B + (i + 1) * U, i >= 3});
  const auto plan = [&](std::vector<double> times, uint64_t room) {   // times: how often each is read whole
    for (size_t i = 0; i < times.size(); ++i) times[i] *= static_cast<double>(parts[i].hi - parts[i].lo);
    return r38sp::plan(parts, times, room);
  };
  // Hot on the card, cold in the host: nothing moves. So does a difference too small to pay.
  auto m = plan({50, 50, 50, 10, 10, 10}, 0);
  VCHECK(m.in.empty() && m.away.empty());
  m = plan({100, 100, 100, 120, 120, 120}, 0);
  VCHECK(m.in.empty() && m.away.empty());
  // An exchange of two units sends two units and must save as much: 1 against 2.9 does not, 1 against 3 does.
  m = plan({9, 1, 9, 0, 2.9, 0}, 0);
  VCHECK(m.in.empty() && m.away.empty());
  m = plan({9, 1, 9, 0, 3, 0}, 0);
  VCHECK((m.in == std::vector<size_t>{4}) && (m.away == std::vector<size_t>{1}));
  // The hottest of the host's takes the coldest of the card's place; the next (20) does not beat what is left (30).
  m = plan({50, 10, 30, 20, 90, 0}, 0);
  VCHECK((m.in == std::vector<size_t>{4}) && (m.away == std::vector<size_t>{1}));
  // Room on the card: nothing has to leave, and what no launch used stays. One unit is sent, and must save one.
  m = plan({50, 10, 30, 20, 90, 0}, 2 * U);
  VCHECK((m.in == std::vector<size_t>{4, 3}) && m.away.empty());
  m = plan({5, 1, 3, 1, 0.9, 0}, 2 * U);
  VCHECK((m.in == std::vector<size_t>{3}) && m.away.empty());
  // The hottest one is small and does not pay for the big one it would push out; the next one does.
  parts[3].hi = parts[3].lo + G;
  m = plan({90, 1, 90, 4, 3, 0}, 0);
  VCHECK((m.in == std::vector<size_t>{4}) && (m.away == std::vector<size_t>{1}));
  parts[3].hi = parts[3].lo + U;
  // Nothing goes away for a part that cannot come.
  parts[1].hi = parts[1].lo + G;
  m = plan({50, 0, 50, 20, 0, 0}, 0);
  VCHECK(m.in.empty() && m.away.empty());
}

VTEST(split_pieces) {
  r36ub::Pieces p;
  p.add(B, B + U, 1);
  p.add(B + U, B + 2 * U, 2, true);
  VCHECK(p.bytes(false) == U && p.bytes(true) == U && p.all().size() == 2);
  p.add(B + U, B + 2 * U, 3, false);   // (moved to the card)
  VCHECK(p.bytes(false) == 2 * U && p.bytes(true) == 0 && p.at(B + U)->handle == 3);
}

// The router: aside from the launch that finds the program larger than the card (or host memory in use) until the split gives up; never for a program that fits, nor for a policy the
// user fixed.
VTEST(split_router) {
  using r38sp::Route;
  const auto r = r38sp::route;
  VCHECK(r(true, false, false, 16 * G, 15 * G, 0) == Route::Aside);
  VCHECK(r(true, false, false, 15 * G, 15 * G, 0) == Route::Same);
  VCHECK(r(true, false, false, 4 * G, 15 * G, U) == Route::Aside);      // (another program holds the card)
  VCHECK(r(true, false, true, 16 * G, 15 * G, U) == Route::Same);
  VCHECK(r(false, false, false, 16 * G, 15 * G, 0) == Route::Same);     // (off, or given up)
  VCHECK(r(true, false, false, 16 * G, 0, 0) == Route::Same);           // (the card's size is not known)
  VCHECK(r(true, true, false, 4 * G, 15 * G, 0) == Route::Same);        // (aside: it stays so while the split is on)
  VCHECK(r(false, true, false, 16 * G, 15 * G, 0) == Route::Back);
  VCHECK(r38sp::room(16384 * M, 256 * M) == 15872 * M);                 // (a T4: 512 MiB stay free)
  VCHECK(r38sp::room(600 * M, 256 * M) == 344 * M && r38sp::room(100 * M, 256 * M) == 0);
}

// A run planned without the card: the driver is started for a program that does not fit, and for no other once the card's size was written down.
VTEST(split_start) {
  const uint64_t gib = 1ull << 30, card = 15 * gib, keep = 256 * M;
  VCHECK(!r38sp::must_start(false, 14 * gib, card, keep) && r38sp::must_start(false, 16 * gib, card, keep));
  VCHECK(!r38sp::must_start(false, r38sp::room(card, keep), card, keep) && r38sp::must_start(false, r38sp::room(card, keep) + 1, card, keep));
  VCHECK(!r38sp::must_start(true, 16 * gib, card, keep));                                                      // (up already)
  VCHECK(r38sp::must_start(false, r38sp::kAskCard, 0, keep) && !r38sp::must_start(false, r38sp::kAskCard - 1, 0, keep));   // (no run has written the size)
  const std::string p = "/tmp/vgpu-split-size." + std::to_string(::getpid());
  VCHECK(r38sp::read_size(p) == 0 && r38sp::read_size("") == 0 && !r38sp::write_size("", card));
  VCHECK(r38sp::write_size(p, card) && r38sp::read_size(p) == card && !r38sp::write_size(p, card));   // (the same again is not written)
  VCHECK(r38sp::write_size(p, 2 * card) && r38sp::read_size(p) == 2 * card);
  std::remove(p.c_str());
  VCHECK(!r38sp::write_size("/no/such/dir/size", card));
}

// What the user is told: once, when the amount in host memory has stopped growing, or at the exit; never for a program that fits.
VTEST(split_told) {
  r38sp::Told t;
  VCHECK(!t.now(0, false) && !t.now(0, true));
  VCHECK(!t.now(U, false) && !t.now(2 * U, false) && t.now(2 * U, false));
  VCHECK(!t.now(2 * U, false) && !t.now(3 * U, true));
  r38sp::Told e;
  VCHECK(!e.now(U, false) && e.now(3 * U, true) && !e.now(3 * U, true));
  const uint64_t gib = 1ull << 30;
  VCHECK(r38sp::hosted_text(15 * gib, 14 * gib, 7 * gib) ==
         "this program's GPU memory does not fit the host GPU (15.0 GiB): 14.0 GiB of it is on the card and 7.0 GiB in host memory, which the card reads over PCIe, so it runs slower than on a card "
         "that holds all of it");
}

VTEST_MAIN
