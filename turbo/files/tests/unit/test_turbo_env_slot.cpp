// Patch 0035 (docs/ergo-bigcard.md, "The start-up crash"): include/vgpu/host_gpu_env.hpp. A variable planted at start-up gets and loses its real name without
// the environment's array or any of its strings moving, so a getenv on another thread can never read freed memory. No driver, no card.
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "vgpu/host_gpu_env.hpp"
#include "vtest.hpp"

extern char** environ;
using vgpu::hostgpu::EnvSlot;

namespace {
std::vector<char*> snapshot() {
  std::vector<char*> v;
  for (char** e = environ; *e; ++e) v.push_back(*e);
  return v;
}
}  // namespace

VTEST(plant_puts_the_variable_under_a_name_nobody_reads) {
  unsetenv("R17_SLOT_A");
  unsetenv("r17_SLOT_A");
  EnvSlot s;
  VCHECK(!s.planted() && !s.shown());
  VCHECK(!s.show());                                  // nothing planted: nothing to show
  VCHECK(s.plant("R17_SLOT_A", "1"));
  VCHECK(s.planted() && !s.shown());
  VCHECK(std::getenv("R17_SLOT_A") == nullptr);
  VCHECK(std::getenv("r17_SLOT_A") && std::string(std::getenv("r17_SLOT_A")) == "1");
  VCHECK(!s.plant("R17_SLOT_A", "2"));               // once
  // A second copy of the runtime in the process (libcuda and libcudart each have one) shares the entry: one variable, whichever copy shows it.
  EnvSlot other, stranger;
  char** const array = environ;
  VCHECK(other.plant("R17_SLOT_A", "1"));
  VCHECK(environ == array);                           // nothing was added
  VCHECK(!stranger.plant("R17_SLOT_A", "2"));        // not the same value: not ours to share
  VCHECK(other.show());
  VCHECK(s.shown() && other.shown() && std::getenv("R17_SLOT_A") != nullptr);
  s.hide();
  VCHECK(!other.shown() && std::getenv("R17_SLOT_A") == nullptr);
}

VTEST(show_and_hide_move_nothing) {
  unsetenv("R17_SLOT_B");
  unsetenv("r17_SLOT_B");
  EnvSlot s;
  VCHECK(s.plant("R17_SLOT_B", "/some/path"));
  char** const array = environ;
  const std::vector<char*> before = snapshot();
  VCHECK(s.show());
  VCHECK(s.shown());
  const char* const v = std::getenv("R17_SLOT_B");
  VCHECK(v && std::string(v) == "/some/path");
  VCHECK(std::getenv("r17_SLOT_B") == nullptr);
  VCHECK(environ == array && snapshot() == before);  // the same array, the same strings at the same addresses
  VCHECK(!s.show());                                  // already shown
  s.hide();
  VCHECK(!s.shown());
  VCHECK(std::getenv("R17_SLOT_B") == nullptr);
  VCHECK(std::getenv("r17_SLOT_B") == v);             // the value's address did not change either
  VCHECK(environ == array && snapshot() == before);
}

VTEST(a_name_the_user_or_the_program_set_is_left_alone) {
  setenv("R17_SLOT_C", "8", 1);
  EnvSlot s;
  VCHECK(!s.plant("R17_SLOT_C", "1"));               // the user's setting: nothing planted
  VCHECK(std::string(std::getenv("R17_SLOT_C")) == "8" && std::getenv("r17_SLOT_C") == nullptr);
  unsetenv("R17_SLOT_D");
  unsetenv("r17_SLOT_D");
  EnvSlot d;
  VCHECK(d.plant("R17_SLOT_D", "1"));
  setenv("R17_SLOT_D", "4", 1);                       // the program sets it while ours is hidden
  VCHECK(!d.show());                                  // ours stays hidden
  VCHECK(std::string(std::getenv("R17_SLOT_D")) == "4");
  unsetenv("R17_SLOT_D");
  VCHECK(d.show());
  setenv("R17_SLOT_D", "16", 1);                      // the program replaces it while ours is shown
  d.hide();
  VCHECK(std::string(std::getenv("R17_SLOT_D")) == "16");
  EnvSlot bad;
  VCHECK(!bad.plant("", "1") && !bad.plant("_NO_CASE", "1") && !bad.plant(nullptr, "1"));
}

VTEST(readers_on_other_threads_see_one_of_the_two_names_and_valid_memory) {
  unsetenv("R17_SLOT_E");
  unsetenv("r17_SLOT_E");
  EnvSlot s;
  VCHECK(s.plant("R17_SLOT_E", "1"));
  char** const array = environ;
  const std::vector<char*> before = snapshot();
  std::atomic<bool> stop{false};
  std::atomic<long> seen_real{0}, seen_idle{0}, wrong{0};
  std::vector<std::thread> readers;
  for (int t = 0; t < 4; ++t) {
    readers.emplace_back([&] {
      while (!stop.load(std::memory_order_relaxed)) {
        const char* a = std::getenv("R17_SLOT_E");
        const char* b = std::getenv("r17_SLOT_E");
        if (a) { ++seen_real; if (std::strcmp(a, "1") != 0) ++wrong; }
        if (b) { ++seen_idle; if (std::strcmp(b, "1") != 0) ++wrong; }
        if (std::getenv("PATH_THAT_IS_NOT_THERE_R17")) ++wrong;   // a walk of the whole array
      }
    });
  }
  for (int i = 0; i < 200000; ++i) {
    s.show();
    s.hide();
  }
  s.show();
  for (int i = 0; i < 2000 && seen_real.load() == 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  stop = true;
  for (auto& r : readers) r.join();
  VCHECK(wrong.load() == 0);
  VCHECK(seen_real.load() > 0);
  VCHECK(environ == array && snapshot() == before);
}

VTEST_MAIN
