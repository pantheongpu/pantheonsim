// Round 36 part M5 (patch 0177, docs/torchdec-r36.md): VGPU_HOST_GPU_HELPKEEP and VGPU_HOST_GPU_LAUNCHREP (vgpu/host_gpu_r36_torchdec.hpp). No card.
#include <map>
#include <string>

#include "vgpu/host_gpu_r28_memtrack.hpp"
#include "vgpu/host_gpu_r36_torchdec.hpp"
#include "vtest.hpp"

namespace td = vgpu::hostgpu::r36td;
namespace mt = vgpu::hostgpu::r28mt;

static std::map<std::string, std::string> g_env;
static const char* get(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}

VTEST(the_switches_follow_the_default_list) {
  const std::pair<const char*, bool (*)(td::Get)> all[] = {{"VGPU_HOST_GPU_HELPKEEP", td::helpkeep_on}, {"VGPU_HOST_GPU_LAUNCHREP", td::launchrep_with}};
  for (const auto& [name, on] : all) {
    g_env.clear();
    VCHECK(on(get) == vgpu::hostgpu::r28_default_on(name));
    g_env["VGPU_HOST_GPU_DEFAULTS"] = "0";
    VCHECK(!on(get));
    g_env[name] = "1";
    VCHECK(on(get));
    g_env[name] = "0";
    VCHECK(!on(get));
    g_env[name] = "yes";
    VCHECK(!on(get));
  }
}

static const td::Track kOff{false, false, false}, kOn{true, true, true};
static td::Track env() {
  const mt::Switches s = mt::parse_switch(get("VGPU_HOST_GPU_MEMTRACK"));
  const char* u = get("VGPU_HOST_GPU_MEMTRACK_USER");
  return {s.lazy, s.exact, u && std::string(u) == "1"};
}
static td::Track init(td::Helpers& h) { return h.init(env(), get("VGPU_HOST_GPU_MEMTRACK") != nullptr, get("VGPU_HOST_GPU_MEMTRACK_USER") != nullptr); }

// The key known at the start and a record that says card: the policy comes before r28memtrack_init, which used to undo it.
VTEST(a_card_policy_before_the_init_keeps_its_helpers) {
  g_env.clear();
  td::Helpers h;
  h.policy(true);
  VCHECK(init(h) == kOn);
  VCHECK(h.policy(true) == kOn && h.enters() == 1 && h.leaves() == 0);
}

// (round 37 part K, patch 0205) The same run without HELPKEEP when its card trial ends early: what CARDHELP turned on goes back to the environment's; the user's stay.
VTEST(a_card_policy_from_the_start_that_ends_takes_its_helpers_off) {
  g_env.clear();
  td::Helpers h;
  h.policy(true);
  VCHECK(init(h) == kOn);
  VCHECK(h.policy(false) == kOff && h.leaves() == 1);
  VCHECK(h.policy(false) == kOff && h.leaves() == 1);
  g_env["VGPU_HOST_GPU_MEMTRACK"] = "exact";
  g_env["VGPU_HOST_GPU_MEMTRACK_USER"] = "1";
  td::Helpers u;
  u.policy(true);
  VCHECK((init(u) == td::Track{false, true, true}) && (u.policy(false) == td::Track{false, true, true}));
}

// The key found late, or a trial's window: the policy comes after.
VTEST(a_card_policy_after_the_init_turns_them_on) {
  g_env.clear();
  td::Helpers h;
  h.policy(false);
  VCHECK(init(h) == kOff);
  VCHECK(h.policy(false) == kOff && h.enters() == 0);
  VCHECK(h.policy(true) == kOn);
}

// A first run's card window of some units, then the default policy again (part U's Qwen4): the helpers go with the window, and come back with the next.
VTEST(a_card_window_takes_its_helpers_with_it) {
  g_env.clear();
  td::Helpers h;
  h.policy(false);
  init(h);
  for (int w = 0; w < 3; ++w) {
    for (int i = 0; i < 100; ++i) VCHECK(h.policy(true) == kOn);
    for (int i = 0; i < 100; ++i) VCHECK(h.policy(false) == kOff);
  }
  VCHECK(h.enters() == 3 && h.leaves() == 3);
}
VTEST(a_card_plan_that_ends_takes_them_too) {   // (a card trial behind its bound; all-card backed off)
  g_env.clear();
  td::Helpers h;
  h.policy(true);
  VCHECK(init(h) == kOn);
  VCHECK(h.policy(false) == kOff);
}

VTEST(what_the_user_set_is_kept_under_every_policy) {
  for (bool first : {false, true}) {
    g_env.clear();
    g_env["VGPU_HOST_GPU_MEMTRACK"] = "0";
    td::Helpers a;
    if (first) a.policy(true);
    init(a);
    VCHECK((a.policy(true) == td::Track{false, false, true}));
    VCHECK(a.policy(false) == kOff);
    g_env["VGPU_HOST_GPU_MEMTRACK"] = "exact";
    g_env["VGPU_HOST_GPU_MEMTRACK_USER"] = "0";
    td::Helpers b;
    if (first) b.policy(true);
    init(b);
    VCHECK((b.policy(true) == td::Track{false, true, false}) && (b.policy(false) == td::Track{false, true, false}));
    g_env["VGPU_HOST_GPU_MEMTRACK"] = "1";   // (asked for: on under the default policy too)
    g_env["VGPU_HOST_GPU_MEMTRACK_USER"] = "1";
    td::Helpers c;
    if (first) c.policy(true);
    init(c);
    VCHECK(c.policy(true) == kOn && c.policy(false) == kOn);
  }
}

VTEST(the_routers_answer_is_given_once) {
  td::Answer a;
  VCHECK(a.take() == -1);
  a.put(true);
  VCHECK(a.take() == 1 && a.take() == -1);
  a.put(false);
  VCHECK(a.take() == 0 && a.take() == -1);
}

VTEST(only_a_plain_launch_goes_the_short_way) {
  td::Plain ok;
  ok.default_stream = true;
  VCHECK(td::plain(ok));
  VCHECK(!td::plain(td::Plain{}));   // (another stream: it may have work queued)
  bool td::Plain::*const flags[] = {&td::Plain::in_api, &td::Plain::behind, &td::Plain::cooperative, &td::Plain::cluster,
                                    &td::Plain::profiling, &td::Plain::capturing, &td::Plain::faults, &td::Plain::env};
  for (auto f : flags) {
    td::Plain p = ok;
    p.*f = true;
    VCHECK(!td::plain(p));
  }
  ok.dynamic_shared = 16;
  VCHECK(!td::plain(ok));
}

VTEST(a_note_holds_for_its_site_only) {
  struct Info {};
  using N = td::Note<Info, int, int>;
  td::Notes<N> notes;
  int stub = 0, other = 0, mod = 0, mod2 = 0;
  VCHECK(notes.find(&stub) == nullptr);
  const td::Site s{&stub, &mod, 0, 1, 1};
  notes.slot(&stub).site = s;
  VCHECK(notes.find(&stub) && notes.find(&stub)->site == s);
  VCHECK(notes.find(&other) == nullptr || &other == &stub);
  VCHECK(notes.find(nullptr) == nullptr);
  VCHECK(!(s == td::Site{&stub, &mod2, 0, 1, 1}));   // the stub's kernel moved to another module
  VCHECK(!(s == td::Site{&stub, &mod, 1, 1, 1}));    // another device
  VCHECK(!(s == td::Site{&stub, &mod, 0, 2, 1}));    // the module maps changed
  VCHECK(!(s == td::Site{&stub, &mod, 0, 1, 2}));    // a module was unloaded
}

VTEST(the_arguments_are_copied_whole_or_not_used) {
  td::Note<int, int, int> n;
  VCHECK(n.fill(nullptr));   // a kernel without parameters needs no array
  n.args = {std::vector<uint8_t>(8), std::vector<uint8_t>(4)};
  const uint64_t a = 0x1122334455667788ull;
  const uint32_t b = 7;
  void* good[] = {const_cast<uint64_t*>(&a), const_cast<uint32_t*>(&b)};
  VCHECK(n.fill(good));
  VCHECK(std::memcmp(n.args[0].data(), &a, 8) == 0 && std::memcmp(n.args[1].data(), &b, 4) == 0);
  void* missing[] = {const_cast<uint64_t*>(&a), nullptr};
  VCHECK(!n.fill(missing) && !n.fill(nullptr));
}

VTEST_MAIN
