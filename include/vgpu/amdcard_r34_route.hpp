// Round 34 part R (docs/amdroute-r34.md): the AMD card path's gate decides per program from the run's own record (VGPU_HOST_GPU_AMD_ROUTE).
//
// Round 34 part G's gate (VGPU_HOST_GPU_AMD_GATE, vgpu/amdcard_r33.hpp) decides per launch: a launch goes to the card only when its estimated
// simulator time is more than the card's start plus its copies. A program of three rocBLAS 2048 GEMMs (0.17 s each in the simulator) never pays the
// 0.25 s start launch by launch, so it stays in the simulator (0.65 s) though the card does the program in 0.36 s.
//
// With this switch the gate keeps, per program, a record of what each kernel shape cost on each side, and the next run of the same program decides
// by the program's total:
//   * the record: <route dir>/<16 hex digits>.amd (the route directory as VGPU_HOST_GPU_ROUTE_DIR names it, r27::table_dir's rules: else
//     $XDG_CACHE_HOME/pantheonsim/route, else ~/.cache/pantheonsim/route; "off" keeps nothing). The key is the command line (/proc/self/cmdline) and
//     the simulated processor (the card that would run it). One line per kernel shape (shape_key: the kernel's name, grid, block and its GEMM work):
//     the launches the last run made of it, the simulator's seconds per launch (measured, else the gate's estimate) and the card's (measured: from
//     after the start to the last byte back, module loads included; else the gate's estimate, the start left out).
//   * the choice (plan): `gain` = the sum over recorded shapes of launches x (simulator - card) where the card is faster. When gain is more than the
//     start (the recorded start when the card ran, else the gate's), every launch of a shape where the card is faster goes to the card from its first
//     launch: the program will pay the start anyway. A shape whose simulator and card times were both measured and the card was not faster stays in the
//     simulator. Any other launch (a shape the record does not have, a program the record says does not pay) is the gate's, as before.
//   * the record is advice, never code: versioned, a line that does not parse makes the whole file ignored, every number checked (finite, not negative),
//     at most kRouteMaxShapes shapes, written to a temporary file and renamed. A shape's measured values are kept from earlier runs until the side runs
//     it again (a shape the card now takes keeps the simulator's time that sent it there).
// On (when not set) whenever VGPU_HOST_GPU_AMD is on (0090's kR29DefaultWith); it acts only with the gate. "0" or VGPU_HOST_GPU_DEFAULTS=0: part G's
// per-launch gate. No card in this header (tests/unit/test_turbo_amdroute_r34.cpp).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <map>
#include <string>
#include <vector>

namespace vgpu::amdcard {

inline constexpr const char* kRouteMagic = "pantheonsim-amdroute 1";
inline constexpr size_t kRouteMaxShapes = 4096;

inline uint64_t route_fnv(uint64_t h, const void* p, size_t n) {
  const unsigned char* b = static_cast<const unsigned char*>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
  return h;
}
inline constexpr uint64_t kRouteFnv0 = 0xcbf29ce484222325ull;

// The record's key: the command line as /proc/self/cmdline gives it (NUL-separated) and the simulated processor.
inline uint64_t route_program_key(const std::string& cmdline, const std::string& arch) {
  uint64_t h = route_fnv(kRouteFnv0, cmdline.data(), cmdline.size());
  h = route_fnv(h, "\n", 1);
  return route_fnv(h, arch.data(), arch.size()) | 1;
}

// A launch's shape: the kernel's name, its grid and block, and its GEMM work (gemm_flops; 0 when the gate does not know it).
inline uint64_t shape_key(const std::string& kernel, const uint32_t grid[3], const uint32_t block[3], double flops) {
  uint64_t h = route_fnv(kRouteFnv0, kernel.data(), kernel.size());
  h = route_fnv(h, grid, 3 * sizeof(uint32_t));
  h = route_fnv(h, block, 3 * sizeof(uint32_t));
  const uint64_t f = flops > 0 && flops < 1.8e19 ? static_cast<uint64_t>(flops) : 0;
  return route_fnv(h, &f, sizeof f) | 1;
}

// One shape of the record. sim_s/card_s < 0: never measured (est_* is the gate's estimate then).
struct RouteShape {
  uint64_t launches = 0;
  double sim_s = -1, card_s = -1;           // measured, seconds per launch
  double est_sim_s = 0, est_card_s = 0;     // the gate's estimates (card: without the start)
  double sim() const { return sim_s >= 0 ? sim_s : est_sim_s; }
  double card() const { return card_s >= 0 ? card_s : est_card_s; }
};
struct RouteRecord {
  double start_s = -1;                      // the card's start as measured (<0: never started)
  std::map<uint64_t, RouteShape> shapes;
};

inline std::string route_path(const std::string& dir, uint64_t key) {
  if (dir.empty()) return {};
  char hex[32];
  std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(key));
  return dir + "/" + hex + ".amd";
}

inline std::string route_format(const RouteRecord& r) {
  std::string out = std::string(kRouteMagic) + "\n";
  char b[256];
  std::snprintf(b, sizeof b, "start %.9g\n", r.start_s);
  out += b;
  size_t n = 0;
  for (const auto& [k, s] : r.shapes) {
    if (++n > kRouteMaxShapes) break;
    std::snprintf(b, sizeof b, "s %016llx %llu %.9g %.9g %.9g %.9g\n", static_cast<unsigned long long>(k), static_cast<unsigned long long>(s.launches), s.sim_s,
                  s.card_s, s.est_sim_s, s.est_card_s);
    out += b;
  }
  return out;
}

// False (and *out untouched) for anything but a whole, valid record.
inline bool route_parse(const std::string& text, RouteRecord* out) {
  auto ok_time = [](double v, bool may_be_unknown) { return std::isfinite(v) && v < 1e6 && (v >= 0 || (may_be_unknown && v == -1)); };
  RouteRecord r;
  size_t at = 0, line_no = 0;
  bool have_start = false;
  while (at < text.size()) {
    const size_t e = text.find('\n', at);
    if (e == std::string::npos) return false;   // (a torn last line)
    const std::string line = text.substr(at, e - at);
    at = e + 1;
    ++line_no;
    if (line_no == 1) {
      if (line != kRouteMagic) return false;
      continue;
    }
    int used = 0;
    if (line.rfind("start ", 0) == 0) {
      double s = 0;
      if (have_start || std::sscanf(line.c_str(), "start %lf%n", &s, &used) != 1 || static_cast<size_t>(used) != line.size() || !ok_time(s, true)) return false;
      r.start_s = s, have_start = true;
      continue;
    }
    unsigned long long k = 0, n = 0;
    RouteShape s;
    if (std::sscanf(line.c_str(), "s %llx %llu %lf %lf %lf %lf%n", &k, &n, &s.sim_s, &s.card_s, &s.est_sim_s, &s.est_card_s, &used) != 6 ||
        static_cast<size_t>(used) != line.size())
      return false;
    if (!k || n > (1ull << 40) || !ok_time(s.sim_s, true) || !ok_time(s.card_s, true) || !ok_time(s.est_sim_s, false) || !ok_time(s.est_card_s, false))
      return false;
    if (r.shapes.size() >= kRouteMaxShapes || r.shapes.count(k)) return false;
    s.launches = n;
    r.shapes[k] = s;
  }
  if (!have_start) return false;
  *out = std::move(r);
  return true;
}

// What one run saw of a shape (sums; merged into the record at exit).
struct RouteSeen {
  uint64_t launches = 0, sim_n = 0, card_n = 0;
  double sim_sum = 0, card_sum = 0;
  double est_sim_s = 0, est_card_s = 0;     // the gate's last estimates
};

// The record after a run: this run's launch counts; measured times where this run measured them, else the old record's; the estimates of this run.
// Shapes this run did not meet are kept (another input of the same command line may meet them again).
inline RouteRecord route_merge(const RouteRecord& old, const std::map<uint64_t, RouteSeen>& seen, double start_s) {
  RouteRecord r = old;
  if (start_s >= 0) r.start_s = start_s;
  for (const auto& [k, v] : seen) {
    RouteShape& s = r.shapes[k];
    s.launches = v.launches;
    if (v.sim_n) s.sim_s = v.sim_sum / static_cast<double>(v.sim_n);
    if (v.card_n) s.card_s = v.card_sum / static_cast<double>(v.card_n);
    s.est_sim_s = v.est_sim_s, s.est_card_s = v.est_card_s;
  }
  while (r.shapes.size() > kRouteMaxShapes) r.shapes.erase(std::prev(r.shapes.end()));
  return r;
}

// (round 36 part O, docs/amdwatch-r36.md) The card's seconds per launch recorded for a shape the card did not finish within the time limit: more than
// any simulator time worth sending, and inside route_parse's range.
inline constexpr double kLostCardS = 1e5;

// The plan from a record: whether the program pays the start, and per shape what the record says.
enum class RouteAdvice { None, Card, Sim };
struct RoutePlan {
  bool start = false;   // the card's faster shapes together win back more than the start
  double gain = 0;      // seconds
  double start_s = 0;   // the start the gain was weighed against
  std::map<uint64_t, RouteAdvice> advice;
  RouteAdvice of(uint64_t key) const {
    auto it = advice.find(key);
    return it == advice.end() ? RouteAdvice::None : it->second;
  }
};
inline RoutePlan route_plan(const RouteRecord& r, double gate_start_s) {
  RoutePlan p;
  p.start_s = r.start_s >= 0 ? r.start_s : gate_start_s;
  for (const auto& [k, s] : r.shapes)
    if (s.sim() > s.card()) p.gain += static_cast<double>(s.launches) * (s.sim() - s.card());
  p.start = p.gain > p.start_s;
  for (const auto& [k, s] : r.shapes) {
    if (s.sim_s >= 0 && s.card_s >= 0 && s.card_s >= s.sim_s) p.advice[k] = RouteAdvice::Sim;
    else if (p.start && s.sim() > s.card()) p.advice[k] = RouteAdvice::Card;
  }
  return p;
}

}  // namespace vgpu::amdcard
