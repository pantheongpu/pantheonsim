// Round 34 part X (docs/ci-review.md section 7): the 0090 defaults (vgpu/host_gpu_r28_defaults.hpp) checked entry by entry from the tables
// themselves, so a switch added to kR28DefaultOn or kR29DefaultWith is covered here without an edit. test_turbo_defaults_r28.cpp keeps the cases
// each round wrote by name; this test is the rule every entry must follow:
//   - kR28DefaultOn: "1" when not set; nothing with VGPU_HOST_GPU_DEFAULTS=0 or "off"; a set value ("0", "1", other) is the value, DEFAULTS=0 or not.
//   - kR29DefaultWith {name, with}: nothing when not set; "1" while `with` is on (set, not empty, not "0"); nothing while `with` is "0" or empty;
//     nothing with DEFAULTS=0 or "off" even while `with` is on; a set value is the value.
//   - the tables: no name twice, no name in both, every name a VGPU_ switch, and no `with` that is itself on by default (r28_env_with reads `with`
//     from the environment as it is, so such a pair would stay off while its `with` is on only by default).
// No driver, no device: r28_env_with over a fake environment.
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <utility>

#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vtest.hpp"

using vgpu::hostgpu::kR28DefaultOn;
using vgpu::hostgpu::kR29DefaultWith;
using vgpu::hostgpu::r28_default_on;
using vgpu::hostgpu::r28_defaults_off;
using vgpu::hostgpu::r28_env_with;
using vgpu::hostgpu::r29_with_on;

namespace {
std::map<std::string, std::string> g_env;
const char* fake_get(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
std::string shown(const char* v) { return v ? std::string("\"") + v + "\"" : std::string("(not set)"); }
// Fails naming the switch and the environment, not only the line.
void expect(const char* name, const char* want) {
  const char* got = r28_env_with(name, fake_get);
  const bool same = want && got ? std::strcmp(want, got) == 0 : want == got;
  if (same) return;
  std::string env;
  for (const auto& [k, v] : g_env) env += " " + k + "=\"" + v + "\"";
  throw ::vtest::Failure(std::string(name) + " reads " + shown(got) + ", want " + shown(want) + " with env {" + env + " }");
}
bool in_default_on(const std::string& n) {
  for (const char* d : kR28DefaultOn)
    if (n == d) return true;
  return false;
}
}  // namespace

VTEST(the_tables_are_well_formed) {
  std::set<std::string> on;
  for (const char* n : kR28DefaultOn) {
    VCHECK(n && std::strncmp(n, "VGPU_", 5) == 0);
    if (!on.insert(n).second) throw ::vtest::Failure(std::string("kR28DefaultOn lists ") + n + " twice");
    VCHECK(r28_default_on(n));
  }
  std::set<std::pair<std::string, std::string>> pairs;
  for (const auto& d : kR29DefaultWith) {
    VCHECK(d.name && d.with && std::strncmp(d.name, "VGPU_", 5) == 0 && std::strncmp(d.with, "VGPU_", 5) == 0);
    VCHECK(std::strcmp(d.name, d.with) != 0);
    if (!pairs.insert({d.name, d.with}).second) throw ::vtest::Failure(std::string("kR29DefaultWith lists {") + d.name + ", " + d.with + "} twice");
    if (on.count(d.name)) throw ::vtest::Failure(std::string(d.name) + " is in kR28DefaultOn and kR29DefaultWith");
    if (in_default_on(d.with))
      throw ::vtest::Failure(std::string(d.name) + " is on with " + d.with + ", which is on by default: r28_env_with reads it as set or not, so the pair is off by default");
    VCHECK(!r28_default_on(d.name));
  }
}

VTEST(every_default_on_switch) {
  for (const char* n : kR28DefaultOn) {
    g_env.clear();
    expect(n, "1");
    for (const char* keep : {"1", "", "on", "OFF", "no"}) {   // (only "0" and "off" turn the defaults off)
      g_env["VGPU_HOST_GPU_DEFAULTS"] = keep;
      expect(n, "1");
    }
    for (const char* off : {"0", "off"}) {
      g_env.clear();
      g_env["VGPU_HOST_GPU_DEFAULTS"] = off;
      expect(n, nullptr);
      for (const char* v : {"1", "0", "2"}) {   // the user's value wins over DEFAULTS=0
        g_env[n] = v;
        expect(n, v);
      }
    }
    g_env.clear();
    for (const char* v : {"0", "", "off", "7"}) {   // and over the default
      g_env[n] = v;
      expect(n, v);
    }
  }
}

VTEST(every_switch_on_alongside_another) {
  for (const auto& d : kR29DefaultWith) {
    g_env.clear();
    expect(d.name, nullptr);
    for (const char* on : {"1", "on", "00"}) {
      g_env[d.with] = on;
      expect(d.name, "1");
    }
    for (const char* off : {"0", ""}) {
      g_env[d.with] = off;
      expect(d.name, nullptr);
    }
    g_env[d.with] = "1";
    for (const char* off : {"0", "off"}) {
      g_env["VGPU_HOST_GPU_DEFAULTS"] = off;
      expect(d.name, nullptr);
      g_env[d.name] = "1";   // a set value still wins
      expect(d.name, "1");
      g_env.erase(d.name);
    }
    g_env.erase("VGPU_HOST_GPU_DEFAULTS");
    g_env[d.name] = "0";
    expect(d.name, "0");
  }
}

VTEST(a_name_in_neither_table_is_never_a_default) {
  g_env.clear();
  for (const char* n : {"VGPU_HOST_GPU", "VGPU_HOST_GPU_ALL", "VGPU_HOST_GPU_AMD", "VGPU_HOST_GPU_VERIFY", "VGPU_HOST_GPU_DEFAULTS", "VGPU_HOST_GPU_NO_SUCH_SWITCH"}) {
    VCHECK(!r28_default_on(n));
    expect(n, nullptr);
  }
}

VTEST(the_value_rules) {
  VCHECK(r28_defaults_off("0") && r28_defaults_off("off"));
  for (const char* v : {"", "1", "00", "OFF", "of", "0 "}) VCHECK(!r28_defaults_off(v));
  VCHECK(!r28_defaults_off(nullptr));
  for (const char* v : {"1", "00", "on", "off", " "}) VCHECK(r29_with_on(v));
  VCHECK(!r29_with_on(nullptr) && !r29_with_on("") && !r29_with_on("0"));
}

// The process's own environment (r28_env, getenv): one switch of each table, set and unset around the reads.
VTEST(r28_env_reads_the_process_environment) {
  const char* on = kR28DefaultOn[0];
  const auto& with = kR29DefaultWith[0];
  for (const char* n : {on, with.name, with.with, "VGPU_HOST_GPU_DEFAULTS"}) unsetenv(n);
  VCHECK(vgpu::hostgpu::r28_env(on) && std::strcmp(vgpu::hostgpu::r28_env(on), "1") == 0);
  VCHECK(vgpu::hostgpu::r28_env(with.name) == nullptr);
  setenv(with.with, "1", 1);
  VCHECK(vgpu::hostgpu::r28_env(with.name) && std::strcmp(vgpu::hostgpu::r28_env(with.name), "1") == 0);
  setenv("VGPU_HOST_GPU_DEFAULTS", "0", 1);
  VCHECK(vgpu::hostgpu::r28_env(on) == nullptr && vgpu::hostgpu::r28_env(with.name) == nullptr);
  for (const char* n : {on, with.name, with.with, "VGPU_HOST_GPU_DEFAULTS"}) unsetenv(n);
}

VTEST_MAIN
