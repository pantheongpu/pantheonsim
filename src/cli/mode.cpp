// `vgpu --mode simple|turbo`: the engine settings each mode stands for (docs/modes.md). Without --mode nothing here runs.
#include "mode.hpp"

#include <cstddef>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace vgpu::mode {
namespace {

// mkdir -p, mode 0700 for what it creates.
bool make_dirs(const std::string& path) {
  for (size_t i = 1; i <= path.size(); ++i) {
    if (i != path.size() && path[i] != '/') continue;
    std::string prefix = path.substr(0, i);
    if (::mkdir(prefix.c_str(), 0700) != 0 && errno != EEXIST) return false;
  }
  return true;
}

// Where the result cache lives between runs:
// $XDG_CACHE_HOME/pantheonsim-turbo/memo, else ~/.cache/pantheonsim-turbo/memo.
// The engine creates only the last path component, so the parents are made here.
// Before the product was renamed PantheonSim Turbo the cache was <cache>/pantheonsim-enterprise/memo.
// When the new directory does not exist and the old one does, the old one is moved here (one
// rename), so its results are still read and new ones are written under the new name. If the move
// fails the cache starts empty: entries are keyed on content, so that costs time, never a result.
// False when there is no place for it (no HOME, or the directory cannot be made).
bool make_cache_dir(std::string& dir) {
  const char* xdg = std::getenv("XDG_CACHE_HOME");
  const char* home = std::getenv("HOME");
  std::string base;
  // Absolute paths only (the XDG rule): a relative one would put the cache under the current directory.
  if (xdg && *xdg == '/') base = xdg;
  else if (home && *home == '/') base = std::string(home) + "/.cache";
  else return false;

  dir = base + "/pantheonsim-turbo/memo";
  const std::string old = base + "/pantheonsim-enterprise/memo";
  struct stat st;
  if (::lstat(dir.c_str(), &st) != 0 && ::lstat(old.c_str(), &st) == 0 && S_ISDIR(st.st_mode) &&
      make_dirs(base + "/pantheonsim-turbo")) {
    ::rename(old.c_str(), dir.c_str());
  }
  return make_dirs(dir);
}

// Set `name` to `value` unless the caller already set it.
void set_default(const char* name, const char* value) { ::setenv(name, value, /*overwrite=*/0); }

bool quiet() {
  const char* q = std::getenv("VGPU_QUIET");
  return q && *q && std::strcmp(q, "0") != 0;
}

// Where the NVIDIA driver shows a card to this process. Turbo only asks the engine to use the card
// when there is one: /dev/nvidiactl on Linux. WSL2 has no such file; its card is behind /dev/dxg and
// the Windows driver brings its own libcuda (an AMD or Intel card under WSL has /dev/dxg without it).
// VGPU_ENTERPRISE_NVIDIA_DEV names the one path to look for instead, and VGPU_ENTERPRISE_DEV_ROOT a
// directory the default paths are looked for under (both are for the tests).
enum class Card { None, Linux, Wsl };

Card find_card() {
  const char* dev = std::getenv("VGPU_ENTERPRISE_NVIDIA_DEV");
  if (dev && *dev) return ::access(dev, F_OK) == 0 ? Card::Linux : Card::None;
  const char* r = std::getenv("VGPU_ENTERPRISE_DEV_ROOT");
  const std::string root = r ? r : "";
  const auto there = [&](const char* path) { return ::access((root + path).c_str(), F_OK) == 0; };
  if (there("/dev/nvidiactl")) return Card::Linux;
  if (there("/dev/dxg") && there("/usr/lib/wsl/lib/libcuda.so.1")) return Card::Wsl;
  return Card::None;
}

// Switches of the open engine that change a result, or (the last two) exist to break one on purpose.
// Simple mode is bit accurate whatever the caller's environment holds, so it clears them
// (each has its reason in the comment beside it).
const char* const kChangesResults[] = {"VGPU_TC_EXACT", "VGPU_MUFU_EXACT", "VGPU_PTX_CONTRACT", "VGPU_HOST_GPU",
                                       "VGPU_MEMO_TEST_MUTANT", "VGPU_JIT_MUTANT"};

// Clears them and says which were set, in one line.
void clear_result_switches() {
  std::string cleared;
  for (const char* name : kChangesResults) {
    if (!std::getenv(name)) continue;
    ::unsetenv(name);
    cleared += (cleared.empty() ? "" : ", ") + std::string(name);
  }
  if (!cleared.empty() && !quiet()) {
    std::fprintf(stderr, "vgpu: simple mode is bit accurate: ignoring %s from the environment\n", cleared.c_str());
  }
}

}  // namespace

bool parse_mode(const std::string& name, Mode& out) {
  if (name == "simple") { out = Mode::Simple; return true; }
  if (name == "turbo")  { out = Mode::Turbo;  return true; }
  return false;
}

const char* mode_name(Mode m) { return m == Mode::Turbo ? "turbo" : "simple"; }

void apply_mode(Mode m) {
  // Always overwritten: the child must see the mode that was asked for.
  ::setenv("VGPU_ENTERPRISE_MODE", mode_name(m), 1);

  // Both modes: the engine's accelerators that keep every bit, counter and error.
  //  * VGPU_MEMO=1: a launch seen before on identical memory is not run again; its stored
  //    writes, counters and errors are applied. The engine switches it off by itself under any
  //    diagnostic that needs the real run, and whenever VGPU_HOST_GPU is set (see turbo below).
  //  * VGPU_MEMO_DIR: keep those results between runs (omitted when there is no place for them).
  //  * VGPU_JIT=1, VGPU_JIT_LINK=1, VGPU_JIT_FUSE=1: hot stretches of SASS code are compiled to
  //    C++ in the background, kept running across branches, and float runs are computed in
  //    host registers. The engine stays on its normal path when the host has no C++ compiler.
  const bool turbo = m == Mode::Turbo;
  if (!turbo) clear_result_switches();
  const Card card = turbo && !std::getenv("VGPU_HOST_GPU") ? find_card() : Card::None;
  const bool offload = card != Card::None;
  std::string dir;
  if (!offload) {   // the engine drops the cache when VGPU_HOST_GPU is set, so do not ask for it then
    set_default("VGPU_MEMO", "1");
    if (make_cache_dir(dir)) set_default("VGPU_MEMO_DIR", dir.c_str());
  }
  set_default("VGPU_JIT", "1");
  set_default("VGPU_JIT_LINK", "1");
  set_default("VGPU_JIT_FUSE", "1");
  if (!turbo) return;

  // Turbo adds what may change bits:
  //  * VGPU_TC_EXACT=0: sequential tensor-core sums, several times faster and NOT bit-identical
  //    to the card (sm_86 model off).
  //  * The CPU's own instructions (FMA, F16C, AVX-512, ...) replace the exact arithmetic where the simulator spends many
  //    instructions on it. Nothing to set: the engine turns them on by itself under VGPU_ENTERPRISE_MODE=turbo (set above).
  //  * VGPU_HOST_GPU=turbo: kernels run on the machine's real NVIDIA card with the card's own
  //    arithmetic. Only when a card is there; the engine still switches it off by itself if the
  //    driver cannot be used, or when a diagnostic that needs the simulator is on.
  set_default("VGPU_TC_EXACT", "0");
  if (offload) {
    set_default("VGPU_HOST_GPU", "turbo");
    // Under WSL2 the engine's own fit-to-the-card step does not return from starting the driver, and with it on the
    // engine switches offload off; without it the driver starts at the first launch.
    if (card == Card::Wsl) set_default("VGPU_HOST_GPU_FIT", "0");
    // A small per-program record, kept between runs, so a program that is shorter in the simulator
    // than the card's start-up cost stays there. It only chooses where a launch runs; no result changes.
    set_default("VGPU_HOST_GPU_HISTORY", "1");
    // The offload policy: a launch of fewer than 16384 threads that also has little work (under 2^26 thread
    // instructions) stays in the simulator, and a bigger one goes to the card only when the bytes it would move cost less than the simulator's time for it.
    // Decode of a model is thousands of such small launches; without this each one paid the card's bookkeeping (round 11: 3 to 5 times slower than simple).
    // It only chooses where a launch runs. The user's own VGPU_HOST_GPU_MIN_THREADS / VGPU_HOST_GPU_MIN_WORK (0 takes a route away, both 0 is no policy) win.
    set_default("VGPU_HOST_GPU_MIN_THREADS", "16384");
    set_default("VGPU_HOST_GPU_MIN_WORK", "67108864");
  }
  if (quiet()) return;
  const char* cpu = std::getenv("VGPU_TURBO_CPU");
  const bool native = !(cpu && std::strcmp(cpu, "0") == 0);   // (undocumented debug opt-out)
  const char* sums = native ? "tensor-core sums, native CPU instructions" : "tensor-core sums";
  std::string what = sums;
  if (offload) what += ", and kernels run on the host GPU";
  else if (std::getenv("VGPU_HOST_GPU")) what += ", and whatever VGPU_HOST_GPU asks for";
  else what += "; no NVIDIA card found, so nothing runs on a GPU";
  std::fprintf(stderr, "vgpu: turbo mode: results may differ from simple mode (%s)\n", what.c_str());
}

int take_mode(std::vector<std::string>& args) {
  if (args.empty()) return -1;
  std::string value;
  size_t used = 0;
  if (args[0] == "--mode") {
    if (args.size() < 2) { std::fprintf(stderr, "vgpu: --mode needs a value (simple or turbo)\n"); return 2; }
    value = args[1]; used = 2;
  } else if (args[0].rfind("--mode=", 0) == 0) {
    value = args[0].substr(7); used = 1;
  } else {
    return -1;
  }
  Mode m = Mode::Simple;
  if (!parse_mode(value, m)) { std::fprintf(stderr, "vgpu: --mode must be simple or turbo, got '%s'\n", value.c_str()); return 2; }
  apply_mode(m);
  args.erase(args.begin(), args.begin() + static_cast<std::ptrdiff_t>(used));
  return -1;
}

}  // namespace vgpu::mode
