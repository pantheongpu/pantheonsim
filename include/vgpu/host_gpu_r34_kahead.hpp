// Round 34 part Q (patch 0137, docs/kcache-r34.md): VGPU_HOST_GPU_SECONDRUN_AHEAD, the card images of modules the run kept in the simulator,
// finalized ahead by 0132's helper. Off unless set (read through r28_env; not in 0090's list); needs VGPU_HOST_GPU_SECONDRUN (its queue and helper).
//
// Why: the driver's compute cache (CUDA_CACHE_PATH, beside the history: patch 0035) and 0132's helper only know images a run LOADED. Under the
// default rules a later run's route often sends modules to the card that no run has loaded yet, and the driver finalizes those Mercury cubins in
// that run, on the program's path: mini-h2048 run 2 loads 25 such images (mod_load 14.7 s, 31.6 s against 3.8 s settled), mini-B 7-8 in run 3 or 4
// (6-7 s). [measured, RTX PRO 6000, driver 620.70.10, docs/kcache-r34.md] A cache of turbo's own cannot help: they were never compiled, the driver's
// linker refuses Mercury cubins (cuLinkAddData: 209), and a driver-cache hit already loads at the plain load's rate (about 5 ms/MiB).
//
// What it does: every module a launch reaches (try_launch, mu held) is remembered once by its key (a pointer and two shared pointers, no bytes).
// At exit (an atexit handler registered at the first such launch, so it runs before the summary's handler and its 0132 exit step) each module the
// card never loaded gets its card image made as function_for would load it (module_card: the simulator's addresses patched in), and a Mercury image
// whose hash the history does not mark done is added to 0132's list (Impl::r34sr_noted); 0132's exit step writes it to <history>/secondrun/q and
// starts its helper, which finalizes it in a process of its own. The simulator's own cubin's hash is marked (done/A<hash>) once its card image is
// queued, done or not Mercury, so a later run skips the module without making the image again. PTX modules (compiled by the driver's JIT, already
// cached by it), refused images and modules with no cubin of the simulator's are skipped. VGPU_HOST_GPU_SECONDRUN_AHEAD_MIB caps what one exit
// queues (default 1024). The program's work and the card's bits do not change: only the driver's cache is filled, after the run.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r34ka {

inline bool on_value(const char* v) { return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0; }
inline bool on(const char* (*get)(const char*)) { return on_value(r28_env_with("VGPU_HOST_GPU_SECONDRUN_AHEAD", get)); }
inline bool on() { return on_value(r28_env("VGPU_HOST_GPU_SECONDRUN_AHEAD")); }

// The most one exit queues, in bytes (VGPU_HOST_GPU_SECONDRUN_AHEAD_MIB, default 1024 MiB; 0 or unreadable: the default).
inline uint64_t cap_bytes(const char* v) {
  uint64_t mib = 1024;
  if (v && *v) {
    char* end = nullptr;
    const double d = std::strtod(v, &end);
    if (end != v && !*end && d > 0) mib = static_cast<uint64_t>(d);
  }
  return mib << 20;
}

// What the exit does with one remembered module, in the order the facts are known (the cheap ones first: a module marked or loaded costs no image).
enum class Act { Loaded, Marked, NoCard, Ptx, Refused, Plain, Done, Dup, OverCap, Queue };
struct Facts {
  bool loaded = false;    // the card loaded the module in this run (0132's note saw it)
  bool marked = false;    // done/A<hash of the simulator's cubin> exists
  bool no_card = false;   // the card never started in this run (no image can be made)
  bool ptx = false;       // the card's image would be PTX (the driver's JIT cache keeps those)
  bool refused = false;   // no image the card can load (or the driver refused it before)
  bool mercury = false;   // the card's image has Mercury sections
  bool done = false;      // done/<hash of the card's image> exists
  bool dup = false;       // already in this exit's list
  bool over_cap = false;  // it would take the exit past the cap
};
inline Act decide(const Facts& f) {
  if (f.loaded) return Act::Loaded;
  if (f.marked) return Act::Marked;
  if (f.no_card) return Act::NoCard;
  if (f.ptx) return Act::Ptx;
  if (f.refused) return Act::Refused;
  if (!f.mercury) return Act::Plain;
  if (f.done) return Act::Done;
  if (f.dup) return Act::Dup;
  if (f.over_cap) return Act::OverCap;
  return Act::Queue;
}
// Whether the simulator's cubin is marked after the decision (a later exit then skips the module before making its image). Not for a module the card
// loaded (0132 handles it), one this exit could not judge (no card, over the cap) or a refused one (another card or driver may take it).
inline bool marks(Act a) { return a == Act::Plain || a == Act::Done || a == Act::Dup || a == Act::Queue || a == Act::Ptx; }

struct Stats {
  uint64_t modules = 0, loaded = 0, marked = 0, no_card = 0, ptx = 0, refused = 0, plain = 0, done = 0, dup = 0, over_cap = 0, queued = 0;
  double queued_mib = 0, s = 0;
  void count(Act a) {
    ++modules;
    switch (a) {
      case Act::Loaded: ++loaded; break;
      case Act::Marked: ++marked; break;
      case Act::NoCard: ++no_card; break;
      case Act::Ptx: ++ptx; break;
      case Act::Refused: ++refused; break;
      case Act::Plain: ++plain; break;
      case Act::Done: ++done; break;
      case Act::Dup: ++dup; break;
      case Act::OverCap: ++over_cap; break;
      case Act::Queue: ++queued; break;
    }
  }
};
inline void print(const Stats& st) {
  const auto u = [](uint64_t v) { return static_cast<unsigned long long>(v); };
  std::fprintf(stderr,
               "host_gpu_kahead: on=1 modules=%llu loaded=%llu marked=%llu no_card=%llu ptx=%llu refused=%llu plain=%llu done=%llu dup=%llu over_cap=%llu queued=%llu "
               "queued_mib=%.1f s=%.6f\n",
               u(st.modules), u(st.loaded), u(st.marked), u(st.no_card), u(st.ptx), u(st.refused), u(st.plain), u(st.done), u(st.dup), u(st.over_cap), u(st.queued),
               st.queued_mib, st.s);
}

}  // namespace vgpu::hostgpu::r34ka
