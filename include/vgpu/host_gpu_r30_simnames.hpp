// Round 30 part I (patch 0108, docs/moe35-r30.md): VGPU_HOST_GPU_SIM_NAMES, a kernel kept in the simulator by its name (off unless set).
//
// A diagnostic for per-kernel bisection of a turbo run whose result differs from the program's on the card alone: with VGPU_HOST_GPU_ALL=1 every
// launch goes to the card, and this list sends back the kernels named in it, so that the simulator's arithmetic of one kernel (or a set) can be
// compared with the card's in the program's own output. The value is a comma-separated list of substrings of the kernel's (mangled) name;
// a launch whose name contains any of them stays in the simulator before its verdict, counted and logged as "named". "!x" in front of the
// list inverts it: every kernel EXCEPT those named stays in the simulator. Unset or empty: nothing is kept (the run is unchanged).
// No driver in this header (tests/unit/test_turbo_simnames_r30.cpp); the runtime's side is one test in Runtime::Impl::launch (host_gpu.cpp).
#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace vgpu::hostgpu::r30sn {

struct List {
  bool invert = false;
  std::vector<std::string> subs;
  bool on() const { return invert || !subs.empty(); }
};

inline List parse(const char* v) {
  List l;
  if (!v || !*v) return l;
  std::string_view s(v);
  if (s[0] == '!') l.invert = true, s.remove_prefix(1);
  while (!s.empty()) {
    const size_t c = s.find(',');
    const std::string_view part = s.substr(0, c);
    if (!part.empty()) l.subs.emplace_back(part);
    if (c == std::string_view::npos) break;
    s.remove_prefix(c + 1);
  }
  return l;
}

// True: the launch of `name` stays in the simulator.
inline bool keeps(const List& l, std::string_view name) {
  if (!l.on()) return false;
  bool hit = false;
  for (const auto& x : l.subs)
    if (name.find(x) != std::string_view::npos) { hit = true; break; }
  return l.invert ? !hit : hit;
}

}  // namespace vgpu::hostgpu::r30sn
