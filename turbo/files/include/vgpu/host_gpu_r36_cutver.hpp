// Round 36 part S6 (patch 0182, docs/cutver-r36.md): VGPU_HOST_GPU_CUTVER=1, the sm_100+ cut of FIRSTFWD (0163, VGPU_HOST_GPU_FIRSTFWD_MERC) and
// VGPU_HOST_GPU_ROUTE_ENDCOST on by themselves, but only with a driver no newer than the newest one every kernel was loaded on.
//
// Why a bound: a driver whose finalizer dislikes a cut may crash the process instead of refusing it (615.78.08 does with wrong forms,
// docs/cutdrv-r36.md section 1), and no fallback catches a crash. The finalizer's answers changed between 615 and 620, so they can change again.
//
// What is read: the driver library's own version, from the name of the file the library's link leads to (libcuda.so.1 -> libcuda.so.620.85.02).
//  - Not cuDriverGetVersion: it answers 13.5 for every 620 driver, so a later 620 nobody has tried would pass; and it needs the library loaded, while
//    the first cut and the router's plan are decided before the driver is started (a run that stays on the CPU side never starts it).
//  - Not /sys/module/nvidia/version: the finalizer is in the library, which can be newer than the kernel module (NVIDIA's cuda-compat packages).
// A library whose name has no such version (WSL's libcuda.so.1.1, a copy under another name) is not known, and the rule says off.
//
// The rule, for what is not set: on for sm_100 and newer when the version is known and at most kNewestTested. A value that is set wins, each way:
// VGPU_HOST_GPU_FIRSTFWD_MERC and VGPU_HOST_GPU_ROUTE_ENDCOST, "1" on and "0" off. ENDCOST not set follows the cut (it was measured only
// with it). VGPU_HOST_GPU_CUTVER is read through r28_env and off unless set; without it (or with VGPU_HOST_GPU_DEFAULTS=0) both are as before.
// To raise the bound: scripts/r36-w4-cutdrv/loadertest.sh on the new driver (about 4 minutes), then kNewestTested.
// Tests only: VGPU_HOST_GPU_CUTVER_DRIVER=<version> stands for the version read.
// No driver, no device (tests/unit/test_turbo_cutver_r36.cpp).
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r36cv {

struct Version {
  int v[3] = {0, 0, 0};
  bool known() const { return v[0] > 0; }
  bool operator<=(const Version& o) const {
    for (int i = 0; i < 3; ++i)
      if (v[i] != o.v[i]) return v[i] < o.v[i];
    return true;
  }
  std::string text() const {
    if (!known()) return "-";
    char b[48];
    std::snprintf(b, sizeof b, v[2] ? "%d.%02d.%02d" : "%d.%02d", v[0], v[1], v[2]);
    return b;
  }
};
inline constexpr Version kNewestTested{{620, 85, 2}};   // (all 22,667 cuts of torch 2.14.1's sm_120 kernels, docs/cutdrv-r36.md)

// "620.85.02" or "550.54": two or three numbers and nothing else, the first of three digits or more (WSL's library is libcuda.so.1.1). Else not known.
inline Version parse(const char* s) {
  Version r;
  int n = 0;
  for (; s; ++n) {
    int digits = 0;
    if (n == 3) return {};
    for (; *s >= '0' && *s <= '9'; ++s, ++digits) {
      if (digits == 5) return {};
      r.v[n] = r.v[n] * 10 + (*s - '0');
    }
    if (!digits || (n == 0 && digits < 3)) return {};
    if (*s == '\0') return n ? r : Version{};
    if (*s++ != '.') return {};
  }
  return {};
}
// The version in the name of the file `path` leads to.
inline Version of_library(const char* path) {
  char* real = ::realpath(path, nullptr);
  if (!real) return {};
  const char* name = std::strrchr(real, '/');
  const char* at = std::strstr(name ? name : real, ".so.");
  const Version r = at ? parse(at + 4) : Version{};
  std::free(real);
  return r;
}

struct Rule {
  bool on = false;        // VGPU_HOST_GPU_CUTVER
  bool cut = false;       // what FIRSTFWD_MERC is
  bool endcost = false;   // what ROUTE_ENDCOST is
  const char* why = "switch_off";   // what decided the cut: set, switch_off, older_card, driver_unknown, driver_too_new, driver_tested
};
// `sm`: the simulated device's architecture (120: sm_120), 0 when not known. `get`: the environment.
inline Rule decide(int sm, const Version& driver, const char* (*get)(const char*)) {
  const auto one = [](const char* v) { return v[0] == '1' && v[1] == '\0'; };
  Rule r;
  const char* sw = r28_env_with("VGPU_HOST_GPU_CUTVER", get);
  r.on = sw && one(sw);
  if (const char* v = r28_env_with("VGPU_HOST_GPU_FIRSTFWD_MERC", get)) r.cut = one(v), r.why = "set";
  else if (!r.on) r.why = "switch_off";
  else if (sm < 100) r.why = "older_card";
  else if (!driver.known()) r.why = "driver_unknown";
  else if (!(driver <= kNewestTested)) r.why = "driver_too_new";
  else r.cut = true, r.why = "driver_tested";
  if (const char* v = r28_env_with("VGPU_HOST_GPU_ROUTE_ENDCOST", get)) r.endcost = v[0] && !(v[0] == '0' && !v[1]) && std::strcmp(v, "off") != 0;   // (r34gb::switch_on, as before)
  else r.endcost = r.on && sm >= 100 && r.cut;
  return r;
}

inline const char* env(const char* n) { return std::getenv(n); }
// This process's driver library (the path host_gpu.cpp opens), looked at once.
inline const Version& driver() {
  static const Version v = [] {
    if (const char* t = std::getenv("VGPU_HOST_GPU_CUTVER_DRIVER")) return parse(t);
    const char* p = std::getenv("VGPU_HOST_GPU_LIBCUDA");
    return of_library(p && *p ? p : "/usr/lib/x86_64-linux-gnu/libcuda.so.1");
  }();
  return v;
}
inline Rule rule(int sm) { return decide(sm, driver(), env); }

inline void summary(int sm) {
  const Rule r = rule(sm);
  if (!r.on) return;
  std::fprintf(stderr, "host_gpu_cutver: on=1 rule=%s cut=%d endcost=%d driver=%s newest_tested=%s sm=%d%s\n", r.why, r.cut ? 1 : 0, r.endcost ? 1 : 0,
               driver().text().c_str(), kNewestTested.text().c_str(), sm, std::getenv("VGPU_HOST_GPU_CUTVER_DRIVER") ? " driver_from=test" : "");
}

}  // namespace vgpu::hostgpu::r36cv
