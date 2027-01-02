// Round 39 part G (patch 0247, docs/route-r39.md): VGPU_HOST_GPU_ROUTE_RENT, a first run does not wait 2,000 launches and 2 s before it tries the card.
//
// Why. A program with no route record starts under the size rules. A kernel of few threads with a loop is under the size floor, whatever it takes: its loop's length is not
// known. The router looks at the card only after 2,000 launches and 2 more seconds. So a program of a few long launches never got there (5 launches of 4 s each: 21.6 s, and
// 1.8 s from the second run on), and one of many short launches got there late (20,000 of 0.14 ms: 2.7 s, then 0.28 s).
//
// What it does. The simulator's seconds and the moves of the memory between the sides are the rent; the driver's start and the memory's way to the card are the price. When the rent has reached the price, the card
// gets a window (r27::Router::rent_due, rent_end). It may lose at most what had been spent, so a first run costs at most about twice what the better side would have.
// Runs with a record are planned as before, and so is a PyTorch program whose first run starts on the card (VGPU_HOST_GPU_TORCHFIRST).
//
// Values: "1": 0.25 s, the driver's start as the size rules price it (Costs::start_cost_s); another number: these seconds; not set, "0" or "off": off.
// No runtime in this header (tests/unit/test_turbo_rent_r39.cpp).
#pragma once

#include <cstdlib>
#include <cstring>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r39rt {

inline constexpr double kRentS = 0.25;

// The seconds of the changes of side since the last call: memory a launch of the simulator pulled back, and what the next one on the card pushed again. (PolyBench LU, two
// kernels in turn, one under the size floor: 0.25 s in the simulator and 21 GiB moved, 5 s.)
inline double moved_s(uint64_t moved, uint64_t* seen, double bytes_per_s) {
  const uint64_t now = moved > *seen ? moved - *seen : 0;
  *seen = moved;
  return bytes_per_s > 0 ? static_cast<double>(now) / bytes_per_s : 0;
}

inline double seconds(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_ROUTE_RENT", get);
  if (!v || !*v || !std::strcmp(v, "0") || !std::strcmp(v, "off")) return 0;
  if (!std::strcmp(v, "1") || !std::strcmp(v, "on")) return kRentS;
  char* end = nullptr;
  const double d = std::strtod(v, &end);
  return end != v && !*end && d > 0 ? d : 0;
}

// VGPU_HOST_GPU_ROUTE_CARDOPEN (patch 0254): a first run that ended before the router had judged the card saved the side it was on as the program's choice, and the next run
// was that side's from start to end, however slow. With the switch it saves none and the next run tries the card, held to the first run's record as every trial is. "1" on.
inline bool cardopen(const char* (*get)(const char*)) {
  const char* v = r28_env_with("VGPU_HOST_GPU_ROUTE_CARDOPEN", get);
  return v && v[0] == '1' && !v[1];
}

}  // namespace vgpu::hostgpu::r39rt
