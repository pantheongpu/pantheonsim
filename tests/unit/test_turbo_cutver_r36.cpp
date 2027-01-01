// Round 36 part S6 (patch 0182, docs/cutver-r36.md): vgpu/host_gpu_r36_cutver.hpp. Which drivers the sm_100+ cut and ROUTE_ENDCOST are on with when
// neither is set, that a set value wins, that older architectures and VGPU_HOST_GPU_DEFAULTS=0 are as before, and how the version is read.
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>

#include "vgpu/host_gpu_r30_firstfwd.hpp"
#include "vgpu/host_gpu_r36_cutver.hpp"
#include "vtest.hpp"

namespace cv = vgpu::hostgpu::r36cv;

namespace {
std::map<std::string, std::string> g_env;
const char* fake(const char* n) {
  const auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
using Env = std::map<std::string, std::string>;
cv::Rule ask(int sm, const char* driver, const Env& e) {
  g_env = e;
  return cv::decide(sm, cv::parse(driver), fake);
}
bool is(const cv::Rule& r, bool cut, bool endcost, const std::string& why) { return r.cut == cut && r.endcost == endcost && r.why == why; }
const Env kOn = {{"VGPU_HOST_GPU_CUTVER", "1"}};
Env with(Env e, const char* k, const char* v) {
  e[k] = v;
  return e;
}
}  // namespace

VTEST(on_up_to_the_newest_tested_driver_and_off_above_it) {
  for (const char* v : {"580.196.11", "595.112.13", "610.57.04", "615.78.08", "620.70.10", "620.85.01", "620.85", "620.85.02"})
    for (int sm : {100, 103, 120}) VCHECK(is(ask(sm, v, kOn), true, true, "driver_tested"));
  for (const char* v : {"620.85.03", "620.86", "620.100.01", "621.10.01", "625.10.05", "1000.10.01"})
    for (int sm : {100, 120}) VCHECK(is(ask(sm, v, kOn), false, false, "driver_too_new"));
  VCHECK(cv::kNewestTested.text() == "620.85.02");
}

VTEST(a_driver_that_is_not_known_is_off) {
  for (const char* v : {"", "1", "1.1", "13.5", "620", "620.", "620.85.", "620.85.02.1", "620.85.02a", "x620.85.02", "stub", "620..02", "9999999.1.1"}) {
    VCHECK(!cv::parse(v).known());
    VCHECK(is(ask(120, v, kOn), false, false, "driver_unknown"));
  }
  VCHECK(!cv::parse(nullptr).known());
  VCHECK(cv::parse("620.85.02").text() == "620.85.02" && cv::parse("550.54").text() == "550.54" && cv::Version{}.text() == "-");
}

VTEST(sm_90_and_older_are_untouched) {
  for (int sm : {0, 52, 75, 86, 89, 90, 99}) {
    VCHECK(is(ask(sm, "620.70.10", kOn), false, false, "older_card"));
    VCHECK(is(ask(sm, "700.10.01", kOn), false, false, "older_card"));
  }
}

VTEST(a_set_value_wins_each_way) {
  const Env force = with(kOn, "VGPU_HOST_GPU_FIRSTFWD_MERC", "1"), never = with(kOn, "VGPU_HOST_GPU_FIRSTFWD_MERC", "0");
  for (const char* v : {"620.70.10", "700.10.01", "stub"}) {
    VCHECK(is(ask(120, v, force), true, true, "set"));
    VCHECK(is(ask(120, v, never), false, false, "set"));
    VCHECK(ask(120, v, with(force, "VGPU_HOST_GPU_ROUTE_ENDCOST", "0")).cut && !ask(120, v, with(force, "VGPU_HOST_GPU_ROUTE_ENDCOST", "0")).endcost);
    VCHECK(ask(120, v, with(never, "VGPU_HOST_GPU_ROUTE_ENDCOST", "1")).endcost);
    VCHECK(ask(120, v, with(kOn, "VGPU_HOST_GPU_ROUTE_ENDCOST", "1")).endcost);
  }
  VCHECK(is(ask(120, "620.70.10", with(kOn, "VGPU_HOST_GPU_ROUTE_ENDCOST", "0")), true, false, "driver_tested"));
}

// Without the switch, and under DEFAULTS=0 whether or not 0090's list has it: both off unless set, and each switch alone, as in patches 0163 and B4.
VTEST(without_the_switch_all_is_as_before) {
  for (const Env& e : {Env{{"VGPU_HOST_GPU_CUTVER", "0"}}, Env{{"VGPU_HOST_GPU_DEFAULTS", "0"}}, Env{{"VGPU_HOST_GPU_DEFAULTS", "off"}}})
    for (int sm : {86, 90, 120}) {
      VCHECK(is(ask(sm, "620.70.10", e), false, false, "switch_off") && !ask(sm, "620.70.10", e).on);
      VCHECK(is(ask(sm, "700.10.01", with(e, "VGPU_HOST_GPU_FIRSTFWD_MERC", "1")), true, false, "set"));
      VCHECK(is(ask(sm, "700.10.01", with(e, "VGPU_HOST_GPU_ROUTE_ENDCOST", "1")), false, true, "switch_off"));
    }
  // Nothing set at all: what 0090's list says of the name.
  const bool listed = vgpu::hostgpu::r28_default_on("VGPU_HOST_GPU_CUTVER");
  VCHECK(ask(120, "620.70.10", {}).cut == listed && ask(120, "620.70.10", {}).endcost == listed && ask(120, "620.70.10", {}).on == listed);
  VCHECK(!ask(120, "620.85.03", {}).cut && !ask(90, "620.70.10", {}).cut);
}

// The file a link leads to, not the link's own name.
VTEST(the_version_is_the_library_files) {
  namespace fs = std::filesystem;
  char t[] = "/tmp/vtest-cutver-XXXXXX";
  VCHECK(mkdtemp(t));
  const fs::path d = t;
  for (const char* n : {"libcuda.so.620.85.02", "libcuda.so.1.1", "libcudastub.so"}) std::ofstream(d / n) << "x";
  fs::create_symlink("libcuda.so.620.85.02", d / "libcuda.so.1");
  fs::create_symlink("libcuda.so.1", d / "libcuda.so");
  fs::create_symlink("libcuda.so.1.1", d / "wsl.so.1");
  fs::create_symlink("libcudastub.so", d / "libcuda.so.620.70.10");
  VCHECK(cv::of_library((d / "libcuda.so.1").c_str()).text() == "620.85.02");
  VCHECK(cv::of_library((d / "libcuda.so").c_str()).text() == "620.85.02");
  for (const char* n : {"wsl.so.1", "libcudastub.so", "libcuda.so.620.70.10", "missing.so.1"}) VCHECK(!cv::of_library((d / n).c_str()).known());
  fs::remove_all(d);
}

// What the loader asks: this process's own environment (the ctest variants set the switch, the driver and DEFAULTS=0).
VTEST(the_loader_asks_the_rule) {
  namespace ff = vgpu::hostgpu::r30ff;
  for (int sm : {0, 86, 90}) VCHECK(ff::merc_on(sm) == cv::rule(sm).cut);
  for (int sm : {100, 120}) VCHECK(ff::merc_on(sm) == cv::rule(sm).cut);
  if (const char* want = std::getenv("CUTVER_WANT")) VCHECK(ff::merc_on(120) == (want[0] == '1') && cv::rule(120).endcost == (want[0] == '1'));
  VCHECK(!ff::merc_on() || std::getenv("VGPU_HOST_GPU_FIRSTFWD_MERC"));
}

VTEST_MAIN
