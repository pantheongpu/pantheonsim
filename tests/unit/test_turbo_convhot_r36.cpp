// Round 36 part R (docs/resnet-r36.md, patch 0153): VGPU_HOST_GPU_CONVHOT (vgpu/host_gpu_r36_convhot.hpp) without the card: the switch's values, the book
// of kept variant packs, and the plan key a shim keeps with a call.
#include <map>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_libs2.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
void* tag(uintptr_t v) { return reinterpret_cast<void*>(v); }
}  // namespace

VTEST(convhot_switch) {
  g_env.clear();
  VCHECK(r36ch::switch_with(env) == r28_default_on("VGPU_HOST_GPU_CONVHOT"));
  g_env["VGPU_HOST_GPU_CONVHOT"] = "1";
  VCHECK(r36ch::switch_with(env));
  g_env["VGPU_HOST_GPU_CONVHOT"] = "0";
  VCHECK(!r36ch::switch_with(env));
  g_env.erase("VGPU_HOST_GPU_CONVHOT");
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "0";
  VCHECK(!r36ch::switch_with(env));
}

VTEST(convhot_pack_needs_every_address) {
  r36ch::PackBook b;
  VCHECK(b.find({1, 2, 3, 4}) == nullptr);
  VCHECK(b.put({1, 2, 3, 4}, tag(16)) == nullptr);
  VCHECK(b.find({1, 2, 3, 4}) == tag(16));
  VCHECK(!b.find({9, 2, 3, 4}) && !b.find({1, 9, 3, 4}) && !b.find({1, 2, 9, 4}));
  VCHECK(!b.find({1, 2, 3, 9}));   // the workspace grew: the old pack names freed memory
}

VTEST(convhot_pack_oldest_goes_and_each_is_destroyed_once) {
  r36ch::PackBook b;
  std::map<void*, int> gone;
  const int n = r36ch::PackBook::kSize + 3;
  for (int i = 0; i < n; ++i)
    if (void* old = b.put({static_cast<uint64_t>(i), 0, 0, 0}, tag(100 + i))) ++gone[old];
  VCHECK(gone.size() == 3 && gone.count(tag(100)) && gone.count(tag(102)));
  VCHECK(!b.find({2, 0, 0, 0}) && b.find({3, 0, 0, 0}) == tag(103));
  b.clear([&](void* d) { ++gone[d]; });
  VCHECK(static_cast<int>(gone.size()) == n);
  for (const auto& [d, c] : gone) VCHECK(c == 1);
  b.clear([&](void*) { VCHECK(false); });
  VCHECK(!b.find({3, 0, 0, 0}));
}

VTEST(convhot_kept_key_holds_at_other_addresses) {
  Lib2Call c;
  c.family = kL2Conv;
  c.t = {lib2_span(0x1000, kLibF16, 64), lib2_span(0x2000, kLibF16, 8), lib2_span(0x3000, kLibF16, 32)};
  const uint64_t k = lib2_plan_key(c);
  c.plan_key = k;
  c.t[0].addr = 0x9000;
  VCHECK(lib2_plan_key(c) == k);
  c.t[0].dims[0] = 65;
  VCHECK(lib2_plan_key(c) != k);
}

VTEST_MAIN
