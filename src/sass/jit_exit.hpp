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
// Round 37 part S (patch 0212, docs/jitexit-r37.md), for `detach`:
//   cap=N   what goes on after the process stops by itself at most N seconds later, done or not (it is told to kKill before that: usable_ms). At most `most` compiles go on at a time
//           for one cache directory (all programs together); one that is not expected to end in time is ended at the exit. The compiler runs at nice 10 as in a running program, never at
//           SCHED_IDLE (kNice), and is stopped (SIGSTOP) while the machine's CPUs are all in use; in the cache's directory. A program that is killed or crashes leaves nothing: its compile
//           ends with it.
//   busy    with `cap`: the compile is not stopped where all CPUs are in use (for tests).
//   most=N  (1 to 4; kMost without it, with cap only)
//   ask     nothing is left behind where a process that stays would be in the way or be killed (stays_out: CI, batch schedulers, MPI ranks, the first process of a container):
//           there it is defer,skip,late,batch, and objects that other runs left are still installed.
//   bounded detach,defer,skip,late,batch,cap=kCap,ask.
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
  unsigned cap_s = 0, most = 0;   // (patch 0212)
  bool ask = false, busy = false;
  bool adopt = false;             // installs what an earlier process left: with detach, and where `ask` turned detach off
  const char* stays = nullptr;    // why nothing is left behind here
  bool on() const { return detach || defer || skip || idle || wait_ms; }   // (whether anything about a compile or the exit is changed)
};
inline constexpr uint64_t kLate = 400000;
// (patch 0212) What VGPU_TURBO_JITEXIT is when it is not set: null, off. (It is read in both modes and names no host card, so it is not in kR28DefaultOn; VGPU_HOST_GPU_DEFAULTS=0 is
// heeded all the same.)
inline constexpr const char* kDefault = nullptr;
inline const char* value(const char* set, bool defaults_off) { return set ? set : defaults_off ? nullptr : kDefault; }
inline constexpr unsigned kCap = 5, kMost = 2, kMostMax = 4;   // (patch 0212: seconds; compiles at a time)
// (Patch 0212, round 39; docs/jitexit-r39.md) The compiler's priority under `cap`. Not SCHED_IDLE and not nice 19: a killed process has to run to be gone, and nobody without privileges can give it
// back a priority it has lost. Beside two busy loops a CPU a killed compiler was there for up to 15.6 s at SCHED_IDLE, 3.3 s at nice 19, 0.4 s at nice 10. But no nice value spares a program
// that uses every CPU (up to 23 % slower beside one compile, at 10 as at 19), so the compile is stopped while one runs: see bounded_script.
inline constexpr int kNice = 10;
// (Patch 0212, round 39) The end begins this long before the cap: SIGTERM; SIGKILL kGrace later. With a cap of a second or less: at half of it.
inline constexpr unsigned kKill = 1000, kGrace = 500;   // ms
inline uint64_t usable_ms(unsigned cap_s) { return cap_s > 1 ? uint64_t{cap_s} * 1000 - kKill : uint64_t{cap_s} * 500; }
inline Cfg parse(const char* v) {
  Cfg c;
  if (!v || !*v) return c;
  const std::string s(v);
  for (size_t i = 0; i <= s.size();) {
    size_t j = s.find(',', i);
    if (j == std::string::npos) j = s.size();
    const std::string w = s.substr(i, j - i);
    if (w == "1") c.detach = c.defer = c.skip = c.batch = true, c.late = kLate;
    else if (w == "bounded") c.detach = c.defer = c.skip = c.batch = c.ask = true, c.late = kLate, c.cap_s = c.cap_s ? c.cap_s : kCap;   // (patch 0212)
    else if (w.compare(0, 4, "cap=") == 0) c.cap_s = static_cast<unsigned>(std::min(600ul, std::strtoul(w.c_str() + 4, nullptr, 10)));
    else if (w.compare(0, 5, "most=") == 0) c.most = static_cast<unsigned>(std::clamp(std::strtoul(w.c_str() + 5, nullptr, 10), 1ul, static_cast<unsigned long>(kMostMax)));
    else if (w == "ask") c.ask = true;
    else if (w == "busy") c.busy = true;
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
  if (!c.most) c.most = kMost;
  c.adopt = c.detach;
  return c;
}

// (Patch 0212) Why a process here should leave nothing running after it, or null. A scheduler or an MPI launcher owns every process of its job; a CI runner ends or reports what a step
// leaves, and its cache is mostly thrown away; what the first process of a container leaves is killed with the container; a process whose parent is process 1 is a
// container's or a service's main one (the same), or its shell is gone.
inline const char* stays_out(const char* (*get)(const char*), long pid, long ppid) {
  if (pid == 1 || ppid == 1) return "the main process of a container or a service";
  const auto set = [&](const char* n) {
    const char* v = get(n);
    return v && *v && !(v[0] == '0' && !v[1]) && std::string(v) != "false";
  };
  for (const char* n : {"CI", "GITHUB_ACTIONS", "JENKINS_URL", "TF_BUILD", "TEAMCITY_VERSION"})
    if (set(n)) return "a CI job";
  for (const char* n : {"SLURM_JOB_ID", "PBS_JOBID", "LSB_JOBID", "FLUX_JOB_ID", "COBALT_JOBID", "_CONDOR_JOB_AD", "SGE_TASK_ID"})
    if (set(n)) return "a batch job";
  for (const char* n : {"OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK", "MPI_LOCALNRANKS", "MV2_COMM_WORLD_SIZE"})
    if (const char* v = get(n); v && *v) return "an MPI rank";
  return nullptr;
}
inline Cfg in_place(Cfg c, const char* why) {
  if (c.ask && c.detach && why) {
    c.detach = false;
    c.stays = why;
  }
  return c;
}

// (Patch 0212) How long the compile of a source of this size takes, from its start (docs/jitexit-r37.md); and whether what is left of it is expected to end within the cap's usable part. A machine
// that is slower than this one ends it at the cap instead.
inline uint64_t predict_source_ms(uint64_t bytes) { return 350 + bytes / 80; }
inline bool fits(const Cfg& c, uint64_t whole_ms, uint64_t done_ms) { return !c.cap_s || whole_ms <= done_ms || (whole_ms - done_ms) * 4 <= usable_ms(c.cap_s) * 5; }   // (a quarter over: the prediction is that rough)

// The shell that runs a compile under `cap`. Its first line is what `ps` shows. $1 the object under way, $2 its name when done, $3 the source, $4 what to add to the nice value for the
// compiler alone: this shell and its watcher, which only wait, keep the program's own priority, so that they are on time on a busy machine. $5 the CPUs the program may use (host_cpus: its affinity and its cgroup's quota): once the program has ended, the
// compiler and everything under it is stopped as soon as more than that want to run (/proc/loadavg, ten times a second), and goes on after three looks in a row that found one free. (A parent is
// stopped before its children are read, so none is missed. SIGHUP is ignored: where one of the group is stopped as the program ends, the kernel sends the group, an orphan now, SIGHUP and SIGCONT;
// for the latter it is stopped again at every look. /proc/loadavg counts the whole machine: where the program is confined to some of its CPUs, what runs on the others counts too,
// and the compile is stopped more often than it had to be, never less.) Descriptor 3 is a pipe from the program: "go" lets
// the compile go on for usable_ms; "no", or its end with nothing said (the program was killed), ends it. Everything here is one process group, whose leader is this shell. SIGTERM first, so
// that the compiler driver removes its temporary files: this shell removes the compile's own files, waits for the driver, and ends what is left; the watcher's SIGKILL is for a driver that does not end.
inline std::string bounded_script(unsigned cap_s) {
  const auto secs = [](uint64_t ms) {
    char b[32];
    std::snprintf(b, sizeof b, ms % 1000 ? "%llu.%03llu" : "%llu", static_cast<unsigned long long>(ms / 1000), static_cast<unsigned long long>(ms % 1000));
    return std::string(b);
  };
  return "# PantheonSim: compiling for the next run of a program; ends by itself at most " + std::to_string(cap_s) + " s after the program (VGPU_TURBO_JITEXIT=0 turns this off)\n"
         "o=$1 f=$2 c=$3 k=$4 n=$5; shift 5; t=\n"
         "command -v nice > /dev/null 2>&1 && set -- nice -n \"$k\" \"$@\"\n"
         "trap 't=1' TERM; trap '' HUP PIPE\n"
         "\"$@\" 3<&- & p=$!\n"
         "halt() { l=$p a=; while [ -n \"$l\" ]; do m=; for q in $l; do kill -STOP $q; a=\"$a $q\" y=; read y < /proc/$q/task/$q/children; m=\"$m $y\"; done; l=$m; done; }\n"
         "full() {\n"   // (in the running count of /proc/loadavg: the compile while it is not stopped, and the shell that reads it)
         "s=0; while :; do read u v w r x < /proc/loadavg; r=${r%%/*}\n"
         "if [ $s = 0 ]; then [ \"$r\" -gt $((n + 1)) ] && { s=1 i=0; halt; }\n"
         "elif [ \"$r\" -le $n ]; then i=$((i + 1)); [ $i = 3 ] && { s=0; kill -CONT $a; }\n"
         "else i=0; halt; fi\n"
         "[ $s = 0 ] && sleep 0.1 || sleep 0.25; done; }\n"
         "{ read x <&3; [ \"$x\" = go ] && { [ $n = 0 ] || full & sleep " + secs(usable_ms(cap_s)) + "; }; trap '' TERM; kill -TERM -$$; kill -CONT -$$; sleep " + secs(cap_s > 1 ? kGrace : cap_s * 250) + "; kill -KILL -$$; } > /dev/null 2>&1 &\n"
         "wait $p; r=$?\n"
         "if [ $r = 0 ] && [ -z \"$t\" ]; then mv -f \"$o\" \"$f\"; rm -f \"$c\"; else rm -f \"$o\" \"$c\"; fi\n"
         "[ -z \"$t\" ] || { wait $p; kill -KILL -$$; }\n"   // (cut off: nothing of it stays, this shell included)
         "kill -TERM -$$\n"   // (the watcher)
         "exit $r";
}

// The attempts at a section's compile that did not finish.
struct Note {
  unsigned n = 0;       // how many in a row
  uint64_t ms = 0;      // how long after its section asked for it the longest of them was cut off
  uint64_t need = 0;    // (patch 0212, with `cap`) the predicted time of the whole compile, ms (0: not known)
};
inline std::string note_text(const Note& t) { return "VJTRY1 " + std::to_string(t.n) + " " + std::to_string(t.ms) + (t.need ? " " + std::to_string(t.need) : "") + "\n"; }
inline Note note_parse(const std::string& s) {
  unsigned n = 0;
  unsigned long long ms = 0, need = 0;
  if (std::sscanf(s.c_str(), "VJTRY1 %u %llu %llu", &n, &ms, &need) < 2 || n > 1000000u || ms > 86400000ull || need > 86400000ull) return {};   // (anything else is no note: a compile more, never one less)
  return {n, ms, need};
}
inline Note note_add(Note t, uint64_t ms, uint64_t need = 0) { return {t.n + 1, std::max(t.ms, ms), need ? need : t.need}; }

// The compile's predicted time from the ops of its regions (docs/jitexit-r36.md: fitted on the rig's compile log; other machines differ, and only the delay
// depends on it).
inline uint64_t predict_ms(size_t ops) { return 300 + 13 * static_cast<uint64_t>(ops); }

struct Plan {
  uint64_t delay_ms = 0;   // how long the section stays on the plain loop before its compile starts
  bool at_exit = false;    // a program that ends before that starts it as it exits
};
inline Plan plan(const Cfg& c, const Note& t, uint64_t predicted_ms) {
  Plan p;
  // (Patch 0212) An earlier run ended with more of the compile to do than the cap allows. This run, if it is as long, starts it just early enough: what is over the cap (with a
  // fifth to spare) is done before the end, at two thirds of the speed it has alone. Where even a start at once would not do, it is not tried again (as after two attempts).
  const uint64_t cap = usable_ms(c.cap_s), room = cap * 4 / 5;
  const bool never = c.cap_s && c.detach && t.n && t.need > t.ms * 2 / 3 + cap;
  if (c.cap_s && c.detach && c.defer && t.n == 1 && t.need > room && !never) {
    const uint64_t before = (t.need - room) * 3 / 2;
    p.delay_ms = t.ms > before ? t.ms - before : 1;
    p.at_exit = true;
    return p;
  }
  if (c.skip && (never || t.n >= (c.detach ? 2u : 1u))) {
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
