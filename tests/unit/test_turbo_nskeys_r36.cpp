// Round 36 part E4 (patch 0168, docs/convlib-r36.md): the thread keys set apart for the card's driver and libraries (vgpu/host_gpu_r36_nskeys.hpp), on key tables
// that hand out the lowest free key as the C library does, and once on the real C library in a link namespace.
#include <dlfcn.h>
#include <pthread.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "vgpu/host_gpu_r36_nskeys.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
struct Table {   // one C library's keys
  std::vector<bool> used = std::vector<bool>(1024, false);
  int create(unsigned* k) {
    for (unsigned i = 0; i < used.size(); ++i)
      if (!used[i]) {
        used[i] = true;
        *k = i;
        return 0;
      }
    return 11;
  }
  void del(unsigned k) { used[k] = false; }
  std::vector<unsigned> take(unsigned n) {
    std::vector<unsigned> v(n);
    for (unsigned& k : v) create(&k);
    return v;
  }
};
NsKeys reserve(Table& t, unsigned low, bool upper) {
  return ns_keys_reserve([&](unsigned* k) { return t.create(k); }, [&](unsigned k) { t.del(k); }, low, upper);
}
void confine(Table& t, const NsKeys& r) {
  ns_keys_confine([&](unsigned* k) { return t.create(k); }, [&](unsigned k) { t.del(k); }, r);
}
int next(Table& t) {
  return ns_keys_next([&](unsigned* k) { return t.create(k); }, [&](unsigned k) { t.del(k); });
}
std::atomic<int> g_bad{0}, g_made{0}, g_ended{0};
struct Once {   // counts its ends; a second end, or one of memory that is not a Once, is bad
  uint64_t mark = 0x4f6e6365u;
  explicit Once(bool made = false) { if (made) touch(); }
  void touch() { ++g_made; }
  ~Once() {
    if (mark != 0x4f6e6365u) ++g_bad;
    mark = 0;
    ++g_ended;
  }
};
pthread_key_t shared_key() {   // one key of the program's for all threads, its values deleted as the threads end
  static const pthread_key_t k = [] {
    pthread_key_t n = 0;
    pthread_key_create(&n, [](void* p) { delete static_cast<Once*>(p); });
    return n;
  }();
  return k;
}
}  // namespace

VTEST(the_measured_libraries_fit_with_the_ptx_compiler_loaded_or_not) {
  // Driver 620 with cuDNN 9: the driver 4, libcudnn_graph 39, the PTX compiler 1, libcudnn_engines_tensor_ir 3 (docs/convlib-r36.md).
  for (int jit = 0; jit < 2; ++jit) {
    Table prog, ns;
    prog.take(5);   // (the simulator's own, at load)
    const NsKeys r = reserve(prog, 12, true);
    VCHECK(r.count() == 236);
    confine(ns, r);
    std::vector<unsigned> got = ns.take(4 + 39 + (jit ? 1 : 0));
    VCHECK(r.has(static_cast<unsigned>(next(ns))));   // (what the library's load asks; with 44 keys it said no when jit = 1)
    for (unsigned k : ns.take(3)) got.push_back(k);
    for (unsigned k : got) VCHECK(r.has(k));
    for (unsigned k : prog.take(200)) VCHECK(!r.has(k));   // the program never gets one of them
  }
}

VTEST(nvrtc_and_nvjitlink_fit_beside_cudnn) {
  // Round 37 part N (docs/libresolve-r37.md): the driver and cuDNN as above, libnvrtc 41 and libnvJitLink 41 at the most.
  Table prog, ns;
  prog.take(5);
  const NsKeys r = reserve(prog, 12, true);
  confine(ns, r);
  for (unsigned k : ns.take(4 + 39 + 1 + 3 + 41 + 41)) VCHECK(r.has(k));
  VCHECK(r.has(static_cast<unsigned>(next(ns))));
}

VTEST(the_namespace_that_used_all_its_keys_is_seen) {
  Table prog, ns;
  const NsKeys r = reserve(prog, 12, true);
  confine(ns, r);
  ns.take(r.count() - 1);
  VCHECK(r.has(static_cast<unsigned>(next(ns))) && r.below(static_cast<unsigned>(next(ns))) == r.count() - 1);
  ns.take(1);
  VCHECK(next(ns) == -1);   // (no key at all rather than one the program may hold)
}

VTEST(without_libs2_only_the_twelve_under_32_are_set_apart) {
  Table prog, ns;
  prog.take(5);
  const NsKeys r = reserve(prog, 12, false);
  VCHECK(r.m[0] == 0xfff00000u && !r.upper() && r.count() == 12 && r.top() == 32);
  VCHECK(next(prog) == 5 && !prog.used[32]);
  confine(ns, r);
  VCHECK(next(ns) == 20 && !ns.used[32]);
}

VTEST(keys_the_program_already_holds_stay_its_own) {
  Table prog, ns;
  for (unsigned k : {0u, 25u, 40u, 70u, 127u}) prog.used[k] = true;
  const NsKeys r = reserve(prog, 12, true);
  VCHECK(!r.has(25) && !r.has(40) && !r.has(70) && !r.has(127) && r.count() == 12 + 224 - 3);
  confine(ns, r);
  for (unsigned k : ns.take(r.count())) VCHECK(r.has(k));
}

VTEST(too_few_free_keys_under_32_reserve_none_there) {
  Table prog;
  prog.take(25);
  const NsKeys r = reserve(prog, 12, true);
  VCHECK(r.m[0] == 0 && r.upper() && next(prog) == 25);   // (the caller drops the upper ones from its set)
}

VTEST(two_c_libraries_keep_apart) {
  void* const lc = dlmopen(LM_ID_NEWLM, "libc.so.6", RTLD_NOW | RTLD_LOCAL);
  if (!lc) return;   // (a static or sanitizer build)
  using C = int (*)(pthread_key_t*, void (*)(void*));
  using D = int (*)(pthread_key_t);
  const C c = reinterpret_cast<C>(dlsym(lc, "pthread_key_create"));
  const D d = reinterpret_cast<D>(dlsym(lc, "pthread_key_delete"));
  if (!c || !d) return;
  const NsKeys r = ns_keys_reserve([](unsigned* k) { return pthread_key_create(k, nullptr); }, [](unsigned k) { pthread_key_delete(k); }, 12, true);
  const auto nc = [&](unsigned* k) { return c(k, nullptr); };
  const auto nd = [&](unsigned k) { d(k); };
  ns_keys_confine(nc, nd, r);
  VCHECK(r.count() > 47);
  for (unsigned i = 0; i < r.count(); ++i) {
    unsigned a = 0, b = 0;
    VCHECK(nc(&a) == 0 && r.has(a));
    VCHECK(pthread_key_create(&b, nullptr) == 0 && !r.has(b));
  }
  VCHECK(ns_keys_next(nc, nd) == -1);

  // Threads that use keys and thread_local objects of the program's and values of the namespace's keys, then end: every value is read back, and every
  // destructor runs once. (The real card's version of this is scripts/r36-w4-convlib/keystress.py.)
  using S = int (*)(pthread_key_t, const void*);
  using G = void* (*)(pthread_key_t);
  const S ns_set = reinterpret_cast<S>(dlsym(lc, "pthread_setspecific"));
  const G ns_get = reinterpret_cast<G>(dlsym(lc, "pthread_getspecific"));
  if (!ns_set || !ns_get) return;
  for (int round = 0; round < 10; ++round) {
    std::vector<std::thread> threads;
    for (int t = 0; t < 200; ++t)
      threads.emplace_back([&] {
        ns_keys_own_blocks([](unsigned k, const void* v) { pthread_setspecific(k, v); }, r);
        thread_local Once object;
        object.touch();
        pthread_key_t mine[4];
        std::unique_ptr<Once> held[4];
        for (int i = 0; i < 4; ++i) {
          if (pthread_key_create(&mine[i], nullptr)) return void(++g_bad);
          held[i] = std::make_unique<Once>();
          held[i]->touch();
          pthread_setspecific(mine[i], held[i].get());
        }
        pthread_setspecific(shared_key(), new Once(true));
        for (unsigned k = 0; k < r.top(); ++k)
          if (r.has(k) && ns_get(k)) ++g_bad;   // (nothing of another thread's or of the program's under the namespace's keys)
        for (int n = 0; n < 20; ++n) {
          for (unsigned k = 0; k < r.top(); ++k)
            if (r.has(k)) ns_set(k, reinterpret_cast<void*>(uintptr_t{0x1000} + k + static_cast<unsigned>(n)));
          for (int i = 0; i < 4; ++i)
            if (pthread_getspecific(mine[i]) != held[i].get()) ++g_bad;
          for (unsigned k = 0; k < r.top(); ++k)
            if (r.has(k) && ns_get(k) != reinterpret_cast<void*>(uintptr_t{0x1000} + k + static_cast<unsigned>(n))) ++g_bad;
        }
        for (pthread_key_t k : mine) pthread_key_delete(k);
      });
    for (std::thread& t : threads) t.join();
  }
  VCHECK(g_bad == 0);
  VCHECK(g_made == 10 * 200 * 6 && g_ended == g_made);
}

VTEST(a_number_held_on_both_sides_is_one_value) {   // what the set is for: this is the error the threads above look for, and they could see it
  void* const lc = dlmopen(LM_ID_NEWLM, "libc.so.6", RTLD_NOW | RTLD_LOCAL);
  if (!lc) return;
  const auto c = reinterpret_cast<int (*)(pthread_key_t*, void (*)(void*))>(dlsym(lc, "pthread_key_create"));
  const auto set = reinterpret_cast<int (*)(pthread_key_t, const void*)>(dlsym(lc, "pthread_setspecific"));
  pthread_key_t mine = 0, theirs = 0;
  if (!c || !set || pthread_key_create(&mine, nullptr) || mine >= 32) return;
  while (c(&theirs, nullptr) == 0 && theirs < mine) {}
  VCHECK(theirs == mine);
  int a = 0, b = 0;
  pthread_setspecific(mine, &a);
  VCHECK(pthread_getspecific(mine) == &a);
  set(theirs, &b);
  VCHECK(pthread_getspecific(mine) != &a);
  pthread_setspecific(mine, nullptr);
  pthread_key_delete(mine);
}

VTEST_MAIN
