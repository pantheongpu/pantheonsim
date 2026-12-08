#include "vgpu/exec/launch_env.hpp"

#include <cstdlib>
#include <cstring>

#if defined(__linux__)
extern "C" char** environ;
#endif

namespace vgpu::exec {

LaunchEnv read_launch_env() {
  LaunchEnv e;
#if defined(__linux__)
  // `name` is "NAME=value": the whole name, then '='. (The name's length is a constant, so this is a few compares and no call; it stops
  // at the entry's own end.)
  const auto is = []<size_t N>(const char* name, const char (&want)[N]) -> const char* {
    for (size_t i = 0; i + 1 < N; ++i)
      if (name[i] != want[i]) return nullptr;
    return name[N - 1] == '=' ? name + N : nullptr;
  };
  const auto take = [](const char*& field, const char* value) {
    if (value && !field) field = value;
  };
  if (!environ) return e;
  for (char** p = environ; *p; ++p) {
    const char* s = *p;
    if (s[0] != 'V' || s[1] != 'G' || s[2] != 'P' || s[3] != 'U' || s[4] != '_') continue;
    s += 5;
    switch (s[0]) {
      case 'F':
        if (s[1] == 'A' && s[2] == 'S') take(e.fastpath, is(s, "FASTPATH"));
        else {
          take(e.fail_alloc, is(s, "FAIL_ALLOC"));
          take(e.fail_launch, is(s, "FAIL_LAUNCH"));
          take(e.fail_memcpy, is(s, "FAIL_MEMCPY"));
        }
        break;
      case 'T':
        if (s[1] == 'C') take(e.tc_exact, is(s, "TC_EXACT"));
        else if (s[1] == 'I' && s[2] == 'E' && s[3] == 'R' && s[4] == '_') {
          take(e.tier_stats, is(s, "TIER_STATS"));
          take(e.tier_chain, is(s, "TIER_CHAIN"));
        } else {
          take(e.threads, is(s, "THREADS"));
          take(e.trace, is(s, "TRACE"));
        }
        break;
      case 'S':
        if (s[1] == 'A') take(e.sass_trace, is(s, "SASS_TRACE"));
        else if (s[1] == 'T') take(e.strict, is(s, "STRICT"));
        else {
          take(e.scheduler, is(s, "SCHEDULER"));
          take(e.scheduler_seed, is(s, "SCHEDULER_SEED"));
        }
        break;
      case 'R':
        take(e.race, is(s, "RACE"));
        take(e.race_continue, is(s, "RACE_CONTINUE"));
        break;
      case 'E':
        take(e.exact_threads, is(s, "EXACT_THREADS"));
        take(e.exact_log, is(s, "EXACT_LOG"));
        take(e.exact_pages, is(s, "EXACT_PAGES"));
        take(e.exact_stats, is(s, "EXACT_STATS"));
        break;
      case 'M':
        take(e.max_steps, is(s, "MAX_STEPS"));
        take(e.mufu_exact, is(s, "MUFU_EXACT"));
        break;
      case 'L': take(e.lockstep, is(s, "LOCKSTEP")); break;
      case 'P': take(e.ptx_exact, is(s, "PTX_EXACT")); break;
      default: break;
    }
  }
#else
  e.fastpath = std::getenv("VGPU_FASTPATH");
  e.tc_exact = std::getenv("VGPU_TC_EXACT");
  e.mufu_exact = std::getenv("VGPU_MUFU_EXACT");
  e.sass_trace = std::getenv("VGPU_SASS_TRACE");
  e.tier_stats = std::getenv("VGPU_TIER_STATS");
  e.tier_chain = std::getenv("VGPU_TIER_CHAIN");
  e.threads = std::getenv("VGPU_THREADS");
  e.exact_threads = std::getenv("VGPU_EXACT_THREADS");
  e.exact_log = std::getenv("VGPU_EXACT_LOG");
  e.exact_pages = std::getenv("VGPU_EXACT_PAGES");
  e.exact_stats = std::getenv("VGPU_EXACT_STATS");
  e.lockstep = std::getenv("VGPU_LOCKSTEP");
  e.ptx_exact = std::getenv("VGPU_PTX_EXACT");
  e.trace = std::getenv("VGPU_TRACE");
  e.strict = std::getenv("VGPU_STRICT");
  e.race = std::getenv("VGPU_RACE");
  e.race_continue = std::getenv("VGPU_RACE_CONTINUE");
  e.max_steps = std::getenv("VGPU_MAX_STEPS");
  e.scheduler = std::getenv("VGPU_SCHEDULER");
  e.scheduler_seed = std::getenv("VGPU_SCHEDULER_SEED");
  e.fail_alloc = std::getenv("VGPU_FAIL_ALLOC");
  e.fail_launch = std::getenv("VGPU_FAIL_LAUNCH");
  e.fail_memcpy = std::getenv("VGPU_FAIL_MEMCPY");
#endif
  return e;
}

}  // namespace vgpu::exec
