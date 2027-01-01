// Round 30 part G (patch 0106, docs/router-r30.md): route3's per-run cost against the fixed setting of the same policy, behind
// VGPU_HOST_GPU_ROUTE3_ASFIXED=1 (with VGPU_HOST_GPU_ROUTE3=1 only; off by default, read through r28_env). No driver and no simulator state here:
// unit tested on any machine (tests/unit/test_turbo_router_r30.cpp).
//
// Measured on the A10G (docs/router-r30.md section 2): a route3 run of one policy lost +4..+13% to VGPU_HOST_GPU_ROUTE=<that policy> in two places,
// both outside the policy itself:
//  1. The library calls (route2's LibFix). Route2 makes every run send the same calls the same way: the record's count of calls around the starting
//     driver (a call past it waits for the driver), the record's count of old-way calls per new shape (a call past it goes to the library, which
//     loads the shape's kernel synchronously if its warm-up has not), and cells fixed on one side. A fixed setting follows the driver's and the
//     library's state instead. With ASFIXED the record's counts and cells are kept and still stored but not applied (LibFix::set_free), as under a
//     fixed setting. (Turbo is not bit-exact; the per-call route was route2's only reason.)
//  2. The key found late. A program that opens its data files after the runtime started (Ollama's runner, its model) learned its key at the
//     signature's units (64): its first units ran under the cold default, whatever the record's plan. With ASFIXED the data files are also looked
//     at before units 1, 2, 4, ..., 32 until they are seen (a few /proc reads, only while no record is found), and the first look that sees them
//     names the program, the same look in every run.
#pragma once

#include <cstdint>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r30router {

// VGPU_HOST_GPU_ROUTE3_ASFIXED (and its parts _LIB, _PROBE, on with it unless "0"): "1" on; unset, empty or anything else off.
inline bool switch_on(const char* v) { return v && v[0] == '1' && !v[1]; }
inline bool part_on(const char* v) { return !(v && v[0] == '0' && !v[1]); }

// The data files are looked at before unit `n` (1-based: the unit about to begin) when n is 1, 2, 4, ..., 32 (64 is the signature's own look).
inline bool probe_unit(uint64_t n) { return n >= 1 && n < 64 && (n & (n - 1)) == 0; }

// (round 30 fold, docs/fold-r30.md section 4.3) The cold run's window score of a policy is trusted only when it came from at least `min_units` of that
// policy's own units in the cold run; else it is recorded as unknown (0), so route3's rule 3 (r3::predicted_out) cannot rule the policy out and the
// plan gives it one whole-run trial. A10G mini-B: the shipped router's exploration scored the card 3.693x the default from 54 card launches; rule 3
// then never tried the card, and the series kept the default policy for all 10 runs at 9.6 s against the card's 6.9 s. The cpu's score there came
// from 766 units (1.094, and its trial did lose: 8.18 s). With ASFIXED the bound is kColdMinUnits unless VGPU_HOST_GPU_ROUTE3_COLD_MIN_UNITS
// says otherwise ("0": every score trusted, as before the fold).
inline constexpr uint64_t kColdMinUnits = 500;
inline double trusted_cold_score(double score, uint64_t units, uint64_t min_units) { return min_units > 0 && units < min_units ? 0.0 : score; }
inline uint64_t cold_min_units(const char* v) {
  if (!v || !*v) return kColdMinUnits;
  uint64_t n = 0;
  for (const char* s = v; *s; ++s) {
    if (*s < '0' || *s > '9' || n > (uint64_t{1} << 40)) return kColdMinUnits;
    n = n * 10 + static_cast<uint64_t>(*s - '0');
  }
  return n;
}

}  // namespace vgpu::hostgpu::r30router
