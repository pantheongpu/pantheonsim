// Round 36 part H4 (patch 0171, docs/cardvisible-r36.md): VGPU_HOST_GPU_LATETHREADS (vgpu/host_gpu_r36_latethreads.hpp) and the text store's workers
// held until the driver is wanted (vgpu/host_gpu_r28_load.hpp Store::hold). No card.
#include <map>
#include <memory>
#include <string>

#include "vgpu/host_gpu_r28_load.hpp"
#include "vgpu/host_gpu_r36_latethreads.hpp"
#include "vtest.hpp"

namespace lt = vgpu::hostgpu::r36lt;
namespace ld = vgpu::hostgpu::r28load;
using vgpu::hostgpu::CardSource;

static std::map<std::string, std::string> g_env;
static const char* get(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}

VTEST(the_switch_reads_through_r28_env) {
  g_env.clear();
  VCHECK(lt::switch_on(get) == vgpu::hostgpu::r28_default_on("VGPU_HOST_GPU_LATETHREADS"));
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "0";
  VCHECK(!lt::switch_on(get));
  g_env["VGPU_HOST_GPU_LATETHREADS"] = "1";
  VCHECK(lt::switch_on(get));
  g_env["VGPU_HOST_GPU_LATETHREADS"] = "0";
  VCHECK(!lt::switch_on(get));
}

VTEST(the_gate_opens_once_and_only_when_on) {
  lt::Gate off;
  VCHECK(!off.waits());
  VCHECK(!off.begin());
  lt::Gate on;
  on.on = true;
  VCHECK(on.waits());
  VCHECK(on.begin());
  VCHECK(!on.waits());
  VCHECK(!on.begin());
}

static std::shared_ptr<const CardSource> source() { return std::make_shared<const CardSource>(); }

VTEST(a_held_store_makes_no_thread_until_the_driver_is_wanted) {
  lt::Gate gate;
  gate.on = true;
  ld::Store s(2);
  s.hold(&gate);
  ld::Params p;   // (scan is false: a worker's prepare returns at once)
  const auto a = source(), b = source();
  VCHECK(s.submit(a, p));
  VCHECK(s.submit(b, p));
  VCHECK(!s.submit(a, p));   // (known, held or not)
  VCHECK(s.threads() == 0);
  VCHECK(gate.held.load() == 2);
  // the launching thread needs `a` itself: it does not wait for a worker that does not exist
  s.settle(a.get());
  VCHECK(s.stats().cancelled == 1);
  VCHECK(gate.begin());
  s.release();
  VCHECK(s.threads() >= 1);
  s.idle();
  VCHECK(s.stats().not_ptx == 1);   // (b's job ran; a's was dropped)
  VCHECK(s.submit(source(), p));    // (from here on as without the switch)
  s.idle();
  VCHECK(s.stats().not_ptx == 2);
}

VTEST(a_held_store_ends_with_its_jobs_dropped) {
  lt::Gate gate;
  gate.on = true;
  ld::Store s(1);
  s.hold(&gate);
  VCHECK(s.submit(source(), ld::Params()));
  s.drain();
  VCHECK(s.threads() == 0);
  VCHECK(s.stats().cancelled == 1);
  s.release();   // (nothing queued: no thread)
  VCHECK(s.threads() == 0);
}

VTEST(without_the_switch_the_worker_starts_at_the_first_module) {
  lt::Gate gate;
  ld::Store s(1);
  s.hold(&gate);
  VCHECK(s.submit(source(), ld::Params()));
  VCHECK(s.threads() == 1);
  s.idle();
}

VTEST(waiting_for_a_held_store_starts_it) {   // (VGPU_HOST_GPU_LOAD_WAIT=1)
  lt::Gate gate;
  gate.on = true;
  ld::Store s(1);
  s.hold(&gate);
  VCHECK(s.submit(source(), ld::Params()));
  s.idle();
  VCHECK(s.stats().not_ptx == 1);
}

VTEST_MAIN
