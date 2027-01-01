// Round 36 part X7 (patch 0187, docs/queues-r36.md): VGPU_HOST_GPU_QUEUES, include/vgpu/host_gpu_r36_queues.hpp, and what it needs of the planted variable
// (vgpu/host_gpu_env.hpp): another value while hidden, and a parent process's entry replaced. No driver, no card.
#include <cstdlib>
#include <string>

#include "vgpu/host_gpu_env.hpp"
#include "vgpu/host_gpu_r36_queues.hpp"
#include "vtest.hpp"

extern char** environ;
using namespace vgpu::hostgpu;

VTEST(what_the_switch_says) {
  VCHECK(r36q::kNotSet == r36q::kAuto);   // (round 37 part F, docs/queues-r37.md)
  VCHECK(r36q::parse(nullptr) == r36q::kNotSet && r36q::parse("") == r36q::kNotSet);
  VCHECK(r36q::parse(nullptr, true) == 1 && r36q::parse("x", true) == 1 && r36q::parse("4", true) == 4);   // VGPU_HOST_GPU_DEFAULTS=0
  VCHECK(r36q::parse("1") == 1 && r36q::parse("2") == 2 && r36q::parse("8") == 8 && r36q::parse("32") == 32);
  VCHECK(r36q::parse("auto") == r36q::kAuto && r36q::parse("driver") == r36q::kDriver);
  for (const char* v : {"0", "33", "-1", "2x", " 2", "Auto", "99999999999999999999999"}) VCHECK(r36q::parse(v) == r36q::kNotSet);
}

VTEST(auto_asks_for_more_only_with_cudnn) {
  VCHECK(r36q::count(r36q::kAuto, true) == r36q::kAutoLibs && r36q::count(r36q::kAuto, false) == 1);
  VCHECK(r36q::count(4, false) == 4 && r36q::count(4, true) == 4 && r36q::count(r36q::kDriver, true) == 0);
  VCHECK(r36q::is_cudnn("/x/site-packages/nvidia/cudnn/lib/libcudnn.so.9") && r36q::is_cudnn("libcudnn.so.9"));
  VCHECK(!r36q::is_cudnn("/x/libcudnn_graph.so.9") && !r36q::is_cudnn("/libcudnn.so.9/libfoo.so") && !r36q::is_cudnn("") && !r36q::is_cudnn(nullptr));
}

VTEST(a_hidden_entry_takes_another_value_of_the_same_length) {
  unsetenv("X7_SLOT_A");
  unsetenv("x7_SLOT_A");
  EnvSlot s;
  VCHECK(!s.put("2"));   // nothing planted
  VCHECK(s.plant("X7_SLOT_A", "1", true));
  char** const array = environ;
  VCHECK(!s.put("16"));   // it would not fit
  VCHECK(s.put("2"));
  VCHECK(s.show() && std::string(std::getenv("X7_SLOT_A")) == "2");
  VCHECK(!s.put("3") && std::string(std::getenv("X7_SLOT_A")) == "2");   // not while it can be read
  s.hide();
  VCHECK(environ == array && !std::getenv("X7_SLOT_A"));
}

VTEST(a_parents_entry_is_replaced_and_a_second_copys_is_shared) {
  unsetenv("X7_SLOT_B");
  setenv("x7_SLOT_B", "2", 1);   // (inherited)
  char** const array = environ;
  EnvSlot left, s, other;
  VCHECK(!left.plant("X7_SLOT_B", "16"));   // without take_over it stays, as before
  VCHECK(std::string(std::getenv("x7_SLOT_B")) == "2");
  VCHECK(s.plant("X7_SLOT_B", "16", true) && environ == array);
  VCHECK(other.plant("X7_SLOT_B", "16", true));
  VCHECK(other.show() && s.shown() && std::string(std::getenv("X7_SLOT_B")) == "16" && !std::getenv("x7_SLOT_B"));
  setenv("X7_SLOT_C", "8", 1);
  EnvSlot user;
  VCHECK(!user.plant("X7_SLOT_C", "1", true) && std::string(std::getenv("X7_SLOT_C")) == "8");   // the user's own is never touched
}

VTEST_MAIN
