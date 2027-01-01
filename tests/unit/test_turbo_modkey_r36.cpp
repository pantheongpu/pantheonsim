// Round 36 part C7 (patch 0193, docs/modkey-r36.md): the number turbo mode's tables know a module and a kernel by.
#include <memory>
#include <new>
#include <set>
#include <thread>
#include <vector>

#include "vtest.hpp"
#include "vgpu/host_gpu_source.hpp"
#include "vgpu/ptx/ast.hpp"
#include "vgpu/sass/exec.hpp"
#include "vgpu/turbo_modkey.hpp"

namespace {
template <class T>
bool same_storage_new_key() {
  alignas(T) static unsigned char room[sizeof(T)];
  T* a = new (room) T;
  const void* const first = a->uid.key();
  a->~T();
  T* b = new (room) T;   // (what the allocator did to a module loaded after another was unloaded)
  const bool ok = static_cast<void*>(a) == static_cast<void*>(b) && b->uid.key() != first && b->uid.key() == b->uid.key();
  b->~T();
  return ok;
}
}  // namespace

VTEST(a_new_object_at_an_old_address_has_a_new_key) {
  VCHECK(same_storage_new_key<vgpu::hostgpu::CardSource>());
  VCHECK(same_storage_new_key<vgpu::ptx::EntryFn>());
  VCHECK(same_storage_new_key<vgpu::sass::Module>());
}
VTEST(a_copy_has_a_key_of_its_own_and_an_assignment_gives_a_new_one) {
  vgpu::ModKey a, b(a);
  VCHECK(a.key() != b.key());
  const void* const was = a.key();
  a = b;
  VCHECK(a.key() != was && a.key() != b.key());
  VCHECK(a.key() != nullptr && reinterpret_cast<uint64_t>(a.key()) == a.number());
}
VTEST(keys_made_on_many_threads_are_all_different) {
  std::vector<std::vector<uint64_t>> got(8);
  std::vector<std::thread> t;
  for (auto& g : got) t.emplace_back([&g] { for (int i = 0; i < 20000; ++i) g.push_back(vgpu::ModKey().number()); });
  for (auto& x : t) x.join();
  std::set<uint64_t> all;
  for (const auto& g : got) all.insert(g.begin(), g.end());
  VCHECK(all.size() == 160000);
}
VTEST_MAIN
