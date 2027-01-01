// Round 37 part M (patch 0207): vgpu/env_r37.hpp says what this is for.
#include "vgpu/env_r37.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>
#endif

extern "C" char** environ;

namespace vgpu::r37env {
namespace {

// The array and the entries are read while the C library may write them, on purpose, so a sanitizer must not look at these functions.
#define R37ENV_RAW __attribute__((noinline, no_sanitize("address"), no_sanitize("thread")))

struct Note {
  char** env = nullptr;      // the array as it was read: its address,
  std::vector<char*> raw;    // its entries and the null (empty: read anew at the next call)
  std::vector<char*> good;   // the entries that can be followed, and a null
  bool plain = false;        // raw == good, and there is an array
  uint64_t gen = 0;
  Counts n;
};

// The array is still the one noted. It may have been freed a moment ago: what is read is compared and not followed. (Memory freed a moment ago stays mapped but when
// the C library gives the end of its heap back to the kernel within these few nanoseconds; going through the kernel here too would cost every launch a system call.)
R37ENV_RAW bool same(const Note& t, char** env) {
  if (t.raw.empty() || env != t.env) return false;
  if (!env) return true;
  char* const* const want = t.raw.data();
  const size_t n = t.raw.size();
  for (size_t i = 0; i < n; ++i)
    if (__atomic_load_n(&env[i], __ATOMIC_RELAXED) != want[i]) return false;
  return true;
}
R37ENV_RAW char* find(char* const* e, const char* name) {
  if (!name[0]) return nullptr;
  for (; *e; ++e) {
    const char* const s = *e;
    size_t i = 0;
    while (name[i] && s[i] == name[i]) ++i;
    if (!name[i] && s[i] == '=') return const_cast<char*>(s + i + 1);
  }
  return nullptr;
}

// Both in one pass, for getenv: false when the array is another one. (Only when every entry can be followed: `raw` is `good`.)
R37ENV_RAW bool ask(const Note& t, char** env, const char* name, char** out) {
  if (!t.plain || env != t.env) return false;
  char* const* const want = t.raw.data();
  for (size_t i = 0;; ++i) {
    char* const s = want[i];
    if (__atomic_load_n(&env[i], __ATOMIC_RELAXED) != s) return false;
    if (!s) return *out = nullptr, true;
    if (s[0] != name[0]) continue;
    size_t k = 0;
    while (name[k] && s[k] == name[k]) ++k;
    if (!name[k] && s[k] == '=' && k) return *out = s + k + 1, true;
  }
}

std::atomic<uint64_t> g_gen{0};
uint64_t next_gen() { return g_gen.fetch_add(1, std::memory_order_relaxed) + 1; }

#if defined(__linux__)
std::atomic<size_t> g_most{0};        // the entries of the last whole reading of any thread
std::atomic<bool> g_refused{false};   // the kernel does not allow the call (a container's filter): plain reads, as before this patch

constexpr size_t kMostVars = 1 << 16;
constexpr int kTries = 400;

// At most to the end of the page: the bytes read, or -1.
ssize_t peek(const void* from, void* to, size_t n) {
  n = std::min(n, size_t{4096} - reinterpret_cast<uintptr_t>(from) % 4096);
  iovec l{to, n}, r{const_cast<void*>(from), n};
  const ssize_t got = ::process_vm_readv(::getpid(), &l, 1, &r, 1, 0);
  if (got < 0 && (errno == ENOSYS || errno == EPERM)) g_refused.store(true, std::memory_order_relaxed);
  return got;
}
// The array with its null.
bool read_array(char** p, std::vector<char*>* out) {
  out->clear();
  if (!p) return out->push_back(nullptr), true;
  if (reinterpret_cast<uintptr_t>(p) % sizeof *p) return false;
  char* got[512];
  while (out->size() < kMostVars) {
    const ssize_t n = peek(p + out->size(), got, sizeof got);
    if (n < static_cast<ssize_t>(sizeof got[0])) return false;
    for (size_t k = 0; k < static_cast<size_t>(n) / sizeof got[0]; ++k) {
      out->push_back(got[k]);
      if (!got[k]) return true;
    }
  }
  return false;
}
// The address holds a variable: NAME=...
bool is_entry(const char* p) {
  char got[256];
  for (size_t at = 0; at < 65536;) {
    const ssize_t n = peek(p + at, got, sizeof got);
    if (n <= 0) return false;
    for (ssize_t k = 0; k < n; ++k) {
      if (got[k] == '=') return at + static_cast<size_t>(k) > 0;
      if (!got[k]) return false;
    }
    at += static_cast<size_t>(n);
  }
  return false;
}
// The entries of `a` that can be followed; true when all can. Those of `known` were checked before (the array mostly keeps their order).
bool check(const std::vector<char*>& a, const std::vector<char*>& known, std::vector<char*>* good) {
  good->clear();
  bool all = true;
  size_t at = 0;
  for (char* p : a) {
    if (!p) break;
    const auto it = std::find(known.begin() + static_cast<ptrdiff_t>(at), known.end(), p);
    if (it != known.end()) {
      at = static_cast<size_t>(it - known.begin()) + 1;
    } else if (!is_entry(p)) {
      all = false;
      continue;
    }
    good->push_back(p);
  }
  good->push_back(nullptr);
  return all;
}

void read_anew(Note& t) {
  std::vector<char*> a, b, good, bad;
  int bad_same = 0;
  ++t.n.read;
  for (int i = 0; i < kTries && !g_refused.load(std::memory_order_relaxed); ++i) {
    if (i) {
      ++t.n.again;
      const timespec ts{0, 20000};
      if (i < 32) ::sched_yield();
      else ::nanosleep(&ts, nullptr);
    }
    char** const p = __atomic_load_n(&environ, __ATOMIC_ACQUIRE);
    const auto still = [&] { return __atomic_load_n(&environ, __ATOMIC_ACQUIRE) == p; };
    // Two readings agree, or the second has more at its end (setenv of a new name moves nothing; unsetenv moves what follows, and a reading could miss an entry).
    if (!read_array(p, &a) || !still() || !read_array(p, &b) || !still() || b.size() < a.size() || !std::equal(a.begin(), a.end() - 1, b.begin())) continue;
    // Many entries fewer than a moment ago: more likely freed memory in use again than a program that cleared its environment. Looked at a few times.
    if (a.size() + 1 < g_most.load(std::memory_order_relaxed) && i < 8) continue;
    if (!check(a, t.good, &good)) {   // (freed memory, or a program that put something in it that is no variable; that stays the same)
      bad_same = a == bad ? bad_same + 1 : 0;
      bad = a;
      if (bad_same < 40) continue;
    }
    g_most.store(a.size(), std::memory_order_relaxed);
    t.env = p;
    t.raw.swap(a);
    if (t.good != good) {
      t.good.swap(good);
      t.gen = next_gen();
    }
    t.plain = p && t.raw.size() == t.good.size();
    return;
  }
  if (g_refused.load(std::memory_order_relaxed)) {
    t.env = __atomic_load_n(&environ, __ATOMIC_ACQUIRE);
    t.raw.clear();
    for (char** e = t.env; e && *e; ++e) t.raw.push_back(*e);
    t.raw.push_back(nullptr);
    t.good = t.raw;
    t.gen = next_gen();
    t.plain = t.env != nullptr;
    return;
  }
  // Another thread changes the environment without a pause: the last entries this thread checked or, when there are none, those of the last reading that can be followed.
  ++t.n.gave_up;
  if (t.good.empty()) {
    check(a, {}, &t.good);
    t.gen = next_gen();
  }
  t.raw.clear();
  t.plain = false;
}
#endif

// The calling thread's note, freed at the thread's end. Exit lines ask for variables after the main thread's thread_locals are gone: they get a new one, which stays.
thread_local Note* t_note = nullptr;
thread_local bool t_armed = false;
struct Drop {
  bool used = false;
  ~Drop() {
    delete t_note;
    t_note = nullptr;
  }
};
thread_local Drop t_drop;

Note& note() {
  if (!t_note) {
    t_note = new Note;
    if (!t_armed) {
      t_armed = true;
      t_drop.used = true;   // (the first use registers its destructor)
    }
  }
  return *t_note;
}

Note& now() {
  Note& t = note();
#if defined(__linux__)
  if (same(t, __atomic_load_n(&environ, __ATOMIC_ACQUIRE))) {
    ++t.n.kept;
    return t;
  }
  const int e = errno;   // (getenv does not change it)
  read_anew(t);
  errno = e;
#else
  t.good.clear();
  for (char** e = environ; e && *e; ++e) t.good.push_back(*e);
  t.good.push_back(nullptr);
  t.gen = next_gen();
#endif
  return t;
}

}  // namespace

char** entries() { return now().good.data(); }
uint64_t generation() { return now().gen; }
char* get(const char* name) {
  if (!name) return nullptr;
#if defined(__linux__)
  Note& t = note();
  if (char* v; ask(t, __atomic_load_n(&environ, __ATOMIC_ACQUIRE), name, &v)) [[likely]] {
    ++t.n.kept;
    return v;
  }
#endif
  return find(now().good.data(), name);
}
Counts counts() { return note().n; }

}  // namespace vgpu::r37env

// Every getenv of what links this library (CMakeLists.txt: --wrap=getenv).
extern "C" __attribute__((visibility("hidden"))) char* __wrap_getenv(const char* name) { return vgpu::r37env::get(name); }
