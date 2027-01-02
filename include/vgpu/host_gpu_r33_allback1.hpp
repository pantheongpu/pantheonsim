// Round 33 part E (patch 0124, docs/allback1-r33.md): VGPU_HOST_GPU_ALLBACK_RECORD, the all-card back-off (0119) decided from launch 1. Off unless
// set; read through r28_env, so 0090 may turn it on by name. It acts only while VGPU_HOST_GPU_ALLBACK (0119) is on and VGPU_HOST_GPU_ALL is on.
//
// Why (docs/allback-r32.md section 3): 0119 backs off once the changes of side cost, about 480 launches into the run (mini-Ergo B, simulated a10g on an
// sm_120 card). Those first launches run under ALL, and they pay the module loads, the card images and the first pushes. That made prefill 3.75 s against
// the defaults' 1.29 s, and the whole run +47% (mini-B) and +92% (mini-h2048) against the defaults.
//
// What: when 0119 acts, a record is written to the route table's directory (VGPU_HOST_GPU_ROUTE_DIR, else the cache), one small file per program. The
// program is keyed like the route table (r27): its command line (a --port value left out), the simulated profile, the driver's and the card's lines, the
// build. The next run of the same program reads it before its first allocation. If the record says ALL lost, the run starts in the backed-off state:
//   =1 (or on):  0119's own state from launch 1 (=cpu: the CPU side; =1: the size rules).
//   =route:      ALL is set aside for this run and the defaults' router (0067 / route3) is made as if ALL were unset; it never picks the card policy.
// A run that starts from the record never writes one, so the record stays until the program, profile, driver, card or build changes (another key).
// A program that never backs off (every A10G row: no change of side) never writes a record, so nothing changes for it.
// Pure switch reading, key and record text; no driver, no device (tests/unit/test_turbo_allback1_r33.cpp).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r33allback1 {

enum Mode : uint8_t { kOff = 0, kState = 1, kRoute = 2 };

// Off unless set to something other than "", "0" or "off"; "route" hands the run to the router.
inline Mode mode_value(const char* v) {
  if (!v || !*v || std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0) return kOff;
  return std::strcmp(v, "route") == 0 ? kRoute : kState;
}
inline Mode mode(const char* (*get)(const char*)) { return mode_value(r28_env_with("VGPU_HOST_GPU_ALLBACK_RECORD", get)); }
inline Mode mode() { return mode_value(r28_env("VGPU_HOST_GPU_ALLBACK_RECORD")); }

// The record's file name in the route directory: an FNV-1a hash of the parts, each followed by a separator no text holds.
inline std::string record_name(uint64_t program, const std::string& profile, const std::string& driver, const std::string& card, const std::string& build) {
  uint64_t h = 0xcbf29ce484222325ull;
  const auto mix = [&](const std::string& s) {
    for (unsigned char c : s) h = (h ^ c) * 0x100000001b3ull;
    h = (h ^ 0xff) * 0x100000001b3ull;
  };
  mix(std::to_string(program));
  mix(profile);
  mix(driver);
  mix(card);
  mix(build);
  char name[48];
  std::snprintf(name, sizeof name, "allback-%016llx.r33", static_cast<unsigned long long>(h));
  return name;
}

inline constexpr const char* kMagic = "pantheonsim-allback 1";

struct Record {
  bool valid = false;
  uint64_t at_launch = 0, at_changes = 0, at_card = 0;
};

inline std::string format_record(const Record& r) {
  char buf[160];
  std::snprintf(buf, sizeof buf, "%s\nbacked at_launch=%llu at_changes=%llu at_card=%llu\n", kMagic, static_cast<unsigned long long>(r.at_launch),
                static_cast<unsigned long long>(r.at_changes), static_cast<unsigned long long>(r.at_card));
  return buf;
}

// A record of this version saying the run backed off; anything else (missing, torn, another version) is no record.
inline Record parse_record(const std::string& text) {
  Record r;
  const size_t nl = text.find('\n');
  if (nl == std::string::npos || text.compare(0, nl, kMagic) != 0) return r;
  unsigned long long a = 0, c = 0, k = 0;
  if (std::sscanf(text.c_str() + nl + 1, "backed at_launch=%llu at_changes=%llu at_card=%llu", &a, &c, &k) != 3) return r;
  r.valid = true, r.at_launch = a, r.at_changes = c, r.at_card = k;
  return r;
}

// Whether this run starts backed off: the switch on, 0119 on, ALL on (all_on), not verifying, and a record.
inline bool starts_backed(Mode m, bool allback_sw, bool all_on, bool verify, const Record& r) {
  return m != kOff && allback_sw && all_on && !verify && r.valid;
}
// Whether a back-off during this run writes the record (not one that started from it: it would only say the same again).
inline bool writes(Mode m, bool started_backed) { return m != kOff && !started_backed; }

}  // namespace vgpu::hostgpu::r33allback1
