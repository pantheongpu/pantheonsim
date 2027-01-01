#include "vgpu/exec/launch_env.hpp"

#include <cstdlib>
#include <cstring>

#include "vgpu/env_r37.hpp"   // (round 37 part M, patch 0207)
#include "vgpu/host_gpu_r28_defaults.hpp"   // (round 29 fold: VGPU_HOST_GPU_DEFAULTS=0 gives public's VGPU_PTX_EXACT default back)
#include "vgpu/host_gpu_r34_launchcost.hpp"   // (round 34 part T, patch 0140: VGPU_HOST_GPU_LAUNCHCOST)
namespace vgpu::simd::turbo { bool cpu_turbo_enabled(); }   // turbo/files/include/vgpu/simd/turbo.hpp: the one gate (VGPU_ENTERPRISE_MODE=turbo)

namespace vgpu::exec {

namespace {
LaunchEnv read_launch_env_scan();
}

// Round 34 part T (patch 0140, VGPU_HOST_GPU_LAUNCHCOST=1): the pass is made again only when the environment changed (its array, its length or an
// entry's address: setenv, putenv and unsetenv change one of them); the kept answer is this thread's.
LaunchEnv read_launch_env() {
#if defined(__linux__)
  if (vgpu::hostgpu::r34lc::cut_on()) {
    // (patch 0207: kept until r37env sees another entry; it compares the array as EnvNote did, and follows no entry it has not checked)
    static thread_local uint64_t gen = 0;
    static thread_local LaunchEnv kept;
    const uint64_t now = vgpu::r37env::generation();
    if (now != gen) {
      kept = read_launch_env_scan();
      gen = now;
      vgpu::hostgpu::r34lc::g_cut_counts.env_made.fetch_add(1, std::memory_order_relaxed);
    } else {
      vgpu::hostgpu::r34lc::g_cut_counts.env_kept.fetch_add(1, std::memory_order_relaxed);
    }
    return kept;
  }
#endif
  return read_launch_env_scan();
}

namespace {
LaunchEnv read_launch_env_scan() {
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
  const vgpu::r37env::Walk walk;
  for (char** p = vgpu::r37env::entries(); *p; ++p) {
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
      case 'W':
        take(e.weak_memory, is(s, "WEAK_MEMORY"));
        take(e.weak_memory_seed, is(s, "WEAK_MEMORY_SEED"));
        break;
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
  e.weak_memory = std::getenv("VGPU_WEAK_MEMORY");
  e.weak_memory_seed = std::getenv("VGPU_WEAK_MEMORY_SEED");
  e.fail_alloc = std::getenv("VGPU_FAIL_ALLOC");
  e.fail_launch = std::getenv("VGPU_FAIL_LAUNCH");
  e.fail_memcpy = std::getenv("VGPU_FAIL_MEMCPY");
#endif
  // Turbo (round 29 part H, patch 0090; docs/enginepull-r29.md section 4): public VGPU_PTX_EXACT (block trials under a memory shadow, for the
  // in-order bits at any thread count) is off under turbo unless it is set; it cost 2.0 to 2.4% of card-less Ollama prefill, and turbo does not
  // promise simple mode's bits. With a card the trial never ran (spec_possible refuses while a card gate is in play).
  if (!e.ptx_exact && vgpu::simd::turbo::cpu_turbo_enabled() && !vgpu::hostgpu::r28_defaults_off(std::getenv("VGPU_HOST_GPU_DEFAULTS"))) e.ptx_exact = "0";
  return e;
}
}  // namespace

}  // namespace vgpu::exec
