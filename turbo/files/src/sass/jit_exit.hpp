// Round 36 wave 4 part F (patch 0169, docs/jitexit-r36.md): what happens to a JIT compile the program does not live long enough to use.
//
// Without the switch a compile still running when the program ends is killed, only the choice of regions is kept, and the next run starts the same compile
// at its lookup and kills it again: a program shorter than its compile pays for the compiler in every run and never gets the object.
//
// VGPU_TURBO_JITEXIT (unset or 0: off; 1: detach,defer,skip,late,batch; or a list of these words):
//   detach  a compile running at exit goes on after the process has ended (its own process group, nice 10, RLIMIT_CPU of the compile's time limit, no
//           descriptor of the program but the key's lock file). It leaves the finished object under <key>.fin; the next lookup of the key checks and installs it.
//   defer   a compile does not start at once: the section stays on the plain loop for `delay` ms, as long as the compile is predicted to take. A
//           program that ends before that has lost nothing; with detach its compile then starts at the exit, at SCHED_IDLE.
//   skip    an attempt that did not finish is noted in <section key>.try (how many, and how long after its section asked the longest one was cut off). After one
//           (with detach: after two, detached compiles do not survive here) the next run waits longer than that before it compiles, so a program of
//           the same length starts no compile, and a longer one still gets its object.
//   late[=N]  a section starts on the plain loop and enters the hook loop (its regions are looked for, the share rule's sample, the counting) only once it has run N warp instructions
//           (kLate without a number): a program of a few milliseconds never pays for the sample.
//   batch   a thread adds up its counts of a region by itself and brings them to the section's a batch at a time; of a section waiting on the plain loop one
//           warp in eight is counted, for eight.
//   idle    every compile runs at SCHED_IDLE, not only one started at the exit (for measuring; it may starve on a machine whose cores are all busy).
//   wait=N  at the exit, wait up to N ms for a running compile predicted to end within them (for measuring).
// Only the time and place of a compile change: the object is the same bytes, and a section runs on the tier or on the object as before.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace vgpu::sass::jit::r36je {

struct Cfg {
  bool detach = false, defer = false, skip = false, idle = false, batch = false;
  unsigned wait_ms = 0;
  uint64_t late = 0;
  bool on() const { return detach || defer || skip || idle || wait_ms; }   // (whether anything about a compile or the exit is changed)
};
inline constexpr uint64_t kLate = 400000;
inline Cfg parse(const char* v) {
  Cfg c;
  if (!v || !*v) return c;
  const std::string s(v);
  for (size_t i = 0; i <= s.size();) {
    size_t j = s.find(',', i);
    if (j == std::string::npos) j = s.size();
    const std::string w = s.substr(i, j - i);
    if (w == "1") c.detach = c.defer = c.skip = c.batch = true, c.late = kLate;
    else if (w == "detach") c.detach = true;
    else if (w == "defer") c.defer = true;
    else if (w == "skip") c.skip = true;
    else if (w == "batch") c.batch = true;
    else if (w == "late") c.late = kLate;
    else if (w.compare(0, 5, "late=") == 0) c.late = std::strtoull(w.c_str() + 5, nullptr, 10);
    else if (w == "idle") c.idle = true;
    else if (w.compare(0, 5, "wait=") == 0) c.wait_ms = static_cast<unsigned>(std::min(10000ul, std::strtoul(w.c_str() + 5, nullptr, 10)));
    i = j + 1;
  }
  return c;
}

// The attempts at a section's compile that did not finish.
struct Note {
  unsigned n = 0;       // how many in a row
  uint64_t ms = 0;      // how long after its section asked for it the longest of them was cut off
};
inline std::string note_text(const Note& t) { return "VJTRY1 " + std::to_string(t.n) + " " + std::to_string(t.ms) + "\n"; }
inline Note note_parse(const std::string& s) {
  unsigned n = 0;
  unsigned long long ms = 0;
  if (std::sscanf(s.c_str(), "VJTRY1 %u %llu", &n, &ms) != 2 || n > 1000000u || ms > 86400000ull) return {};   // (anything else is no note: a compile more, never one less)
  return {n, ms};
}
inline Note note_add(Note t, uint64_t ms) { return {t.n + 1, std::max(t.ms, ms)}; }

// The compile's predicted time from the ops of its regions (docs/jitexit-r36.md: fitted on the rig's compile log; other machines differ, and only the delay
// depends on it).
inline uint64_t predict_ms(size_t ops) { return 300 + 13 * static_cast<uint64_t>(ops); }

struct Plan {
  uint64_t delay_ms = 0;   // how long the section stays on the plain loop before its compile starts
  bool at_exit = false;    // a program that ends before that starts it as it exits
};
inline Plan plan(const Cfg& c, const Note& t, uint64_t predicted_ms) {
  Plan p;
  if (c.skip && t.n >= (c.detach ? 2u : 1u)) {
    p.delay_ms = std::max<uint64_t>(t.ms + t.ms / 4 + 1, c.defer ? predicted_ms : 0);   // (a quarter more: runs of one program differ in length)
    return p;
  }
  if (c.defer) {
    p.delay_ms = predicted_ms;
    p.at_exit = c.detach;
  }
  return p;
}

// The instructions a section runs before its sample: none without the share rule, or where the lookup is near (tests that lower it, VGPU_JIT_LOOKUP_AFTER).
inline uint64_t late_for(const Cfg& c, bool share_on, uint64_t lookup_after) { return share_on && c.late && c.late <= lookup_after / 2 ? c.late : 0; }
// The share rule's bar for a section sampled late. The same section reads some 6 % lower there than at its start (jacobiCudaGraphs 407 to 424 per thousand at the
// start, 382 to 401 late; sortingNetworks 421 to 430, 392 to 407), and the engine's bar of 400 was set on samples taken at the start. Set on those two programs.
inline unsigned late_bar(unsigned permille) { return permille - permille / 10; }

// At most this many compiles are started by an exiting process (the others' choice of regions is on record: the next run's lookup asks for them).
inline constexpr unsigned kMaxAtExit = 2;

}  // namespace vgpu::sass::jit::r36je
