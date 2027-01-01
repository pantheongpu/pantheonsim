// Round 37 part M (patch 0207, docs/setenv-r37.md): the engine and turbo read the environment while another of the program's threads sets variables.
// Before the patch each walk below followed entries of an array that setenv had freed: the child of the first test died of SIGSEGV. No driver, no card.
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "vgpu/exec/launch_env.hpp"
#include "vtest.hpp"
#if __has_include("vgpu/env_r37.hpp")   // (so that this file also builds, and fails, on the tree before the patch)
#include "vgpu/env_r37.hpp"
#define R37 1
#endif

extern char** environ;

namespace {

double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Sets new names without a pause, takes some out again, and writes over the memory setenv freed.
void churn(const std::atomic<bool>& stop) {
  std::string value(96, 'x');
  for (unsigned i = 0; !stop.load(std::memory_order_relaxed); ++i) {
    const std::string name = "R37_T_" + std::to_string(i % 2000);
    setenv(name.c_str(), value.c_str() + i % 97, 1);
    if (i % 3 == 2) unsetenv(("R37_T_" + std::to_string((i - 1) % 2000)).c_str());
    size_t n = 0;
    while (environ[n]) ++n;
    void* junk[4];
    for (size_t k = 0; k < 4; ++k) junk[k] = std::memset(std::malloc((n + k) * 8), 0x5a, (n + k) * 8);
    for (void* j : junk) std::free(j);
  }
}

// What the child does; its exit code: 0, or which answer was wrong.
int body(double run_s) {
  std::atomic<bool> stop{false};
  std::atomic<int> wrong{0};
  std::thread setter([&] { churn(stop); });
  std::vector<std::thread> readers;
  const double end = seconds() + run_s;
  for (int t = 0; t < 3; ++t)
    readers.emplace_back([&, t] {
      const auto is = [](const char* v, const char* want) { return v && std::strcmp(v, want) == 0; };
      while (seconds() < end && !wrong) {
        if (t != 1) {
          if (!is(std::getenv("VGPU_THREADS"), "3")) wrong = 2;
          if (std::getenv("VGPU_THIS_IS_NOT_SET")) wrong = 3;   // (a walk of the whole array)
        }
        if (t != 2) {
          const vgpu::exec::LaunchEnv e = vgpu::exec::read_launch_env();
          if (!is(e.threads, "3") || !is(e.scheduler_seed, "77") || e.trace) wrong = 4;
        }
      }
    });
  for (std::thread& r : readers) r.join();
  stop = true;
  setter.join();
  return wrong;
}

int in_child(double run_s) {
  std::fflush(nullptr);
  const pid_t pid = ::fork();
  if (pid == 0) ::_exit(body(run_s));
  int st = 0;
  if (pid < 0 || ::waitpid(pid, &st, 0) != pid) return -1;
  return WIFSIGNALED(st) ? 128 + WTERMSIG(st) : WEXITSTATUS(st);
}

struct Set {
  Set() {
    setenv("VGPU_THREADS", "3", 1);
    setenv("VGPU_SCHEDULER_SEED", "77", 1);
    unsetenv("VGPU_TRACE");
  }
  ~Set() {
    unsetenv("VGPU_THREADS");
    unsetenv("VGPU_SCHEDULER_SEED");
  }
};

}  // namespace

VTEST(variables_are_read_while_another_thread_sets_others) {
  Set s;
  const char* t = std::getenv("R37_SECONDS");
  const int rc = in_child(t ? std::atof(t) : 3.0);
  if (rc) throw vtest::Failure("the child ended with " + std::to_string(rc) + " (139: it followed freed memory; 2 to 4: a wrong answer)");
}

#ifdef R37
VTEST(it_answers_what_the_program_set_last) {
  namespace e = vgpu::r37env;
  unsetenv("R37_A");
  VCHECK(e::get("R37_A") == nullptr && std::getenv("R37_A") == nullptr);
  const uint64_t g0 = e::generation();
  VCHECK(g0 != 0 && e::generation() == g0);
  setenv("R37_A", "1", 1);   // a new name
  VCHECK(e::generation() != g0 && std::string(e::get("R37_A")) == "1");
  const uint64_t g1 = e::generation();
  setenv("R37_A", "", 1);   // another value of it, an empty one
  VCHECK(e::generation() != g1 && e::get("R37_A") && !*e::get("R37_A"));
  static char mine[] = "R37_A=put";
  putenv(mine);
  VCHECK(e::get("R37_A") == mine + 6);   // the program's own string, as getenv gives it
  mine[6] = 'P';                          // and a change in it is seen
  VCHECK(std::string(std::getenv("R37_A")) == "Put");
  VCHECK(e::get("R37_") == nullptr && e::get("R37_A=") == nullptr && e::get("") == nullptr);
  unsetenv("R37_A");
  VCHECK(e::get("R37_A") == nullptr);
  size_t n = 0;
  for (char** p = e::entries(); *p; ++p, ++n) VCHECK(*p == environ[n]);
  VCHECK(!environ[n]);
}

VTEST(getenv_of_everything_linked_to_the_engine_is_this_one) {
  const auto before = vgpu::r37env::counts();
  (void)std::getenv("PATH");
  const auto after = vgpu::r37env::counts();
  VCHECK(after.kept + after.read == before.kept + before.read + 1);
}

VTEST(an_environment_replaced_emptied_or_with_odd_entries) {
  namespace e = vgpu::r37env;
  char** const saved = environ;
  char a[] = "A=1", twice[] = "A=2", odd[] = "NOTHING", empty[] = "";
  char* list[] = {odd, a, empty, twice, nullptr};
  environ = list;
  VCHECK(std::string(e::get("A")) == "1" && !e::get("NOTHING"));   // the first of a name
  char* none[] = {nullptr};
  environ = none;
  VCHECK(!e::get("A") && !e::entries()[0]);
  environ = nullptr;   // clearenv
  VCHECK(!e::get("A") && !e::entries()[0]);
  char* const bad = reinterpret_cast<char*>(uintptr_t{0x5555});   // an address with nothing at it
  char* broken[] = {bad, a, nullptr};
  environ = broken;
  VCHECK(e::get("A") == a + 2);
  environ = saved;
  VCHECK(e::get("PATH") == ::getenv("PATH"));
}
#endif

VTEST_MAIN
