// Round 36 part A7 (docs/addmm-r36.md, patch 0189): vgpu/host_gpu_r36_libsettings.hpp without a card: the program's preference through an algorithm, what the card's
// preference is given, the cuBLAS handles by workspace size, and the copy of the environment.
#include <atomic>
#include <string>
#include <thread>

#include "vgpu/host_gpu_env.hpp"
#include "vgpu/host_gpu_r36_libsettings.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu::r36ls;

extern char** environ;

namespace {
char** g_copy = nullptr;
char** end_of(char** e) {
  while (*e) ++e;
  return e;
}
std::vector<uint8_t> u64(uint64_t v) {
  std::vector<uint8_t> b(8);
  std::memcpy(b.data(), &v, 8);
  return b;
}
constexpr uint64_t kMiB = 1 << 20;
// What the library was told, call by call.
struct FakeLib {
  std::string* log;
  int* made;
  int create(void** h) const { return *h = reinterpret_cast<void*>(static_cast<intptr_t>(++*made)), 0; }
  static std::string id(void* h) { return std::to_string(reinterpret_cast<intptr_t>(h)); }
  int set_pointer(void* h, int m) const { return *log += "p" + id(h) + "=" + std::to_string(m) + " ", 0; }
  int set_math(void* h, int m) const { return *log += "m" + id(h) + "=" + std::to_string(m) + " ", 0; }
  int set_ws(void* h, void* p, size_t n) const { return *log += "w" + id(h) + "=" + (p ? "" : "null:") + std::to_string(n) + " ", 0; }
};
}  // namespace

VTEST(a_preference_comes_back_with_its_algorithm) {
  Choices c;
  const Attrs one{{kPrefMaxWorkspace, u64(kMiB)}}, two{{kPrefMaxWorkspace, u64(2 * kMiB)}, {5, {16, 0, 0, 0}}}, none;
  uint8_t a[3][kAlgoBytes] = {}, plain[kAlgoBytes] = {};
  c.mark(a[0], one), c.mark(a[1], two), c.mark(a[2], none);
  a[0][8] = 7;   // (a program that sets a configuration attribute of the algorithm: its slots end before the mark)
  Attrs got{{9, {1}}};
  VCHECK(c.read(a[0], &got) && got == one);
  VCHECK(c.read(a[1], &got) && got == two);
  VCHECK(c.read(a[2], &got) && got.empty());
  VCHECK(!c.read(plain, &got));   // (cublasLtMatmulAlgoInit's, or from before)
  uint8_t again[kAlgoBytes] = {};
  c.mark(again, one);
  VCHECK(std::memcmp(again + kMarkAt, a[0] + kMarkAt, kAlgoBytes - kMarkAt) == 0);   // (the same preference: the same number)
}

VTEST(the_card_gets_the_programs_preference) {
  std::string log;
  const auto set = [&](int attr, const void* p, size_t n) {
    uint64_t v = 0;
    std::memcpy(&v, p, std::min<size_t>(n, 8));
    return log += std::to_string(attr) + ":" + std::to_string(v) + "/" + std::to_string(n) + " ", attr == 99 ? 7 : 0;
  };
  const auto say = [&](const Choice& c) { return log.clear(), set_prefs(c, 32 * kMiB, set); };
  Choice c;
  VCHECK(say(c) == 0 && log == "1:33554432/8 ");   // (not known: turbo's own, as before)
  c.how = 1;
  VCHECK(say(c) == 0 && log.empty());              // (none set: the library's defaults)
  c.prefs = {{kPrefMaxWorkspace, u64(kMiB)}, {5, {16, 0, 0, 0}}};
  VCHECK(say(c) == 0 && log == "1:1048576/8 5:16/4 ");
  c.prefs = {{kPrefMaxWorkspace, u64(128 * kMiB)}};
  VCHECK(say(c) == 0 && log == "1:33554432/8 ");   // (never more than there is)
  c.prefs = {{99, {1}}, {5, {16, 0, 0, 0}}};
  VCHECK(say(c) == 7 && log == "99:1/1 ");
}

VTEST(a_handle_by_its_workspace) {
  std::string log;
  int made = 0;
  const FakeLib f{&log, &made};
  void* h = nullptr;
  BlasHandles b;
  void* first = nullptr;
  f.create(&first), b.adopt(first);
  const auto get = [&](int64_t want, int mode) { return log.clear(), b.get(f, want, mode, 4096, 32 * kMiB, &h) == 0; };
  VCHECK(get(32 * static_cast<int64_t>(kMiB), 0) && h == first && log == "p1=0 w1=33554432 m1=0 ");
  VCHECK(get(32 * static_cast<int64_t>(kMiB), 0) && h == first && log.empty());
  VCHECK(get(128 * static_cast<int64_t>(kMiB), 1) && log == "m1=1 ");   // (cut to turbo's: the same size)
  VCHECK(get(128 << 10, -1) && log == "w1=131072 ");
  VCHECK(get(0, 1) && log == "w1=null:0 ");
  VCHECK(get(-1, 1) && h != first && made == 2 && log == "p2=0 m2=1 ");   // (never set: another handle, left alone)
  VCHECK(get(0, 1) && h == first && log.empty());
  BlasHandles never;
  never.adopt(first);
  log.clear();
  VCHECK(never.get(f, -1, 0, 4096, 32 * kMiB, &h) == 0 && h == first && made == 2 && log == "p1=0 m1=0 ");
}

VTEST(a_copied_environment_stays) {
  char a[] = "A=1", b[] = "B=two";
  char* env[] = {a, b, nullptr};
  char** c = env_copy(env);
  a[2] = '9', env[1] = nullptr;
  VCHECK(std::string(c[0]) == "A=1" && std::string(c[1]) == "B=two" && !c[2]);
  VCHECK(!env_copy(nullptr)[0]);
  // The entries turbo flips for the driver (EnvSlot) are the program's own strings: a flip reaches the copy, whatever the program's array has become.
  vgpu::hostgpu::EnvSlot slot;
  VCHECK(slot.plant("R36_LS_SLOT", "1") && slot.entry());
  g_copy = env_copy(environ, {slot.entry(), nullptr});
  const auto has = [](const char* v) { return std::any_of(g_copy, end_of(g_copy), [&](const char* s) { return !std::strcmp(s, v); }); };
  VCHECK(has("r36_LS_SLOT=1") && !has("R36_LS_SLOT=1"));
  for (int i = 0; i < 200; ++i) setenv(("R36_LS_" + std::to_string(i)).c_str(), "x", 1);   // (glibc moves the program's array at every one)
  VCHECK(slot.show() && has("R36_LS_SLOT=1") && !has("R36_LS_7=x"));
  slot.hide();
  VCHECK(has("r36_LS_SLOT=1"));
}

VTEST(a_live_environment_is_copied_while_a_thread_sets_variables) {
  setenv("R36_LS_KEEP", "here", 1);
  vgpu::hostgpu::EnvSlot slot;
  VCHECK(slot.plant("R36_LS_LIVE", "1"));
  std::atomic<bool> stop{false};
  std::thread t([&] {
    for (int i = 0; !stop.load(); ++i) {
      setenv(("R36_LT_" + std::to_string(i % 500)).c_str(), "x", 1);
      if (i % 7 == 6) unsetenv(("R36_LT_" + std::to_string((i - 3) % 500)).c_str());
      std::vector<void*> junk;   // (what the array left is written over)
      for (int k = 0; k < 4; ++k) junk.push_back(std::memset(std::malloc(4000 + 8 * k), 0x5a, 4000));
      for (void* p : junk) std::free(p);
    }
  });
  int bad = 0;
  for (int i = 0; i < 30; ++i) {
    char** c = LiveEnv::copy(&environ, {slot.entry()});
    bool keep = false, own = false;
    for (char** e = c; *e; ++e) keep |= !std::strcmp(*e, "R36_LS_KEEP=here"), own |= *e == slot.entry(), bad += !std::strchr(*e, '=');
    bad += !keep || !own;
  }
  stop = true;
  t.join();
  VCHECK(bad == 0);
}

VTEST(a_live_environment_that_is_not_there) {
  char** none = nullptr;
  VCHECK(!LiveEnv::copy(&none)[0]);
  char** wild = reinterpret_cast<char**>(uintptr_t{0x1000});   // (no such page: no fault)
  VCHECK(!LiveEnv::copy(&wild)[0]);
}

VTEST_MAIN
