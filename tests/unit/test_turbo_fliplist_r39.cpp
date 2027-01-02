// Round 39 part b (docs/splitgive-r39.md section 4, patch 0242): VGPU_HOST_GPU_FLIPLIST, a change of side that looks at the chunks touched since the last one, against the walk of every
// chunk it replaces (patch 0072), without a card: the list by itself over random runs, and what LazyPull says of the chunks that stop being live.
#include <sys/mman.h>

#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>

#include "vgpu/host_gpu.hpp"
#include "vgpu/host_gpu_r28_memtrack.hpp"
#include "vgpu/host_gpu_r39_fliplist.hpp"
#include "vgpu/host_gpu_resident.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
using Idx = std::vector<uint64_t>;
using Gone = std::vector<std::pair<uint64_t, uint64_t>>;
}  // namespace

VTEST(fliplist_switch) {
  g_env.clear();
  VCHECK(!r39fl::switch_with(env).on);   // not a default
  g_env["VGPU_HOST_GPU_FLIPLIST"] = "1";
  VCHECK(r39fl::switch_with(env).on && !r39fl::switch_with(env).check);
  g_env["VGPU_HOST_GPU_FLIPLIST"] = "check";
  VCHECK(r39fl::switch_with(env).on && r39fl::switch_with(env).check);
  g_env["VGPU_HOST_GPU_FLIPLIST"] = "0";
  VCHECK(!r39fl::switch_with(env).on);
}

VTEST(fliplist_armed) {
  r39fl::Flip f;
  for (uint64_t c : {9, 3, 3, 5, 1}) f.add(c);
  VCHECK((f.tidy() == Idx{1, 3, 5, 9}));
  f.armed({3, 5, 9}, {5});   // 5 could not be made lazy
  VCHECK((f.tidy() == Idx{1, 5}));
}

// One allocation of 200 chunks through 400 changes of side: `live` is what LazyPull's table would hold. The list's Residency is that of a walk over every chunk, each time.
VTEST(fliplist_is_the_walk) {
  std::mt19937 rnd(39);
  constexpr uint64_t N = 200;
  Residency r(N);
  r.card_launched();
  r39fl::Flip f;
  std::set<uint64_t> live;
  for (uint64_t c = 0; c < N; ++c) f.add(c);   // (nothing is lazy yet)
  uint64_t looked = 0;
  for (int flip = 0; flip < 400; ++flip) {
    Idx pull, shared, walk_pull, walk_shared, failed;
    for (uint64_t c = 0; c < N; ++c) {
      if (r.at(c) == Where::Card && !live.count(c)) walk_pull.push_back(c);
      if (r.at(c) == Where::Both) walk_shared.push_back(c);
    }
    r39fl::out(f, r, Where::Card, Where::Both, &pull, &shared);
    VCHECK(pull == walk_pull && shared == walk_shared);
    looked += f.tidy().size();
    r.sim_all();
    VCHECK(r.count(Where::Host) == N && r.count(Where::Card) == 0);
    for (uint64_t c : pull) rnd() % 16 ? void(live.insert(c)) : failed.push_back(c);   // (some are pulled at once)
    f.armed(pull, failed);
    for (int k = rnd() % 4; k > 0; --k)   // the simulator touches a few
      if (const uint64_t c = rnd() % N; live.erase(c)) f.add(c);
    Residency walk(N);
    for (uint64_t c : live) walk.set(c, Where::Card);
    r39fl::back(f, r);
    for (uint64_t c = 0; c < N; ++c) VCHECK(r.at(c) == walk.at(c));
    VCHECK(r.count(Where::Card) == live.size());
    // the push, and a launch that wrote some chunks: the others are shared
    for (uint64_t c : r.card_prepare())
      if (rnd() % 2) r.set(c, Where::Card);
  }
  VCHECK(looked < 400 * N / 4);
}

VTEST(fliplist_lazy_pull_says_what_is_gone) {
  WriteWatch w;
  r28mt::LazyPull lz;
  static std::vector<uint8_t> card(6 * r28mt::kChunk, 0x5C);
  const auto fetch = [](void*, uint64_t at, void* dst, uint64_t n) {
    std::memcpy(dst, card.data() + at - 0x1000000, n);
    return true;
  };
  if (!w.available() || !lz.start(w.descriptor(), nullptr, fetch)) {
    std::printf("  (no lazy pulls on this machine)\n");
    return;
  }
  lz.note_gone();
  uint8_t* const raw = static_cast<uint8_t*>(::mmap(nullptr, 7 * r28mt::kChunk, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  uint8_t* const p = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw) + r28mt::kChunk - 1) & ~(r28mt::kChunk - 1));
  std::memset(p, 0xEE, 6 * r28mt::kChunk);
  constexpr uint64_t A = 0x1000000;
  const uint8_t* at[6];
  for (int i = 0; i < 6; ++i) at[i] = p + i * r28mt::kChunk;
  Gone g;
  Idx dead;
  VCHECK(lz.arm(p, 5, A, 0, r28mt::kChunk));
  lz.not_live(at, 6, A, &dead);
  VCHECK((dead == Idx{5}));
  lz.take_gone(&g);
  VCHECK(g.empty());
  VCHECK(p[r28mt::kChunk + 7] == 0x5C);                 // a touch
  lz.take_gone(&g);
  VCHECK((g == Gone{{A, 1}}));
  VCHECK(lz.cancel(p + 2 * r28mt::kChunk, 1) == 1);     // a pull overwrites it
  r28mt::LazyPull::release_hook(p + 3 * r28mt::kChunk);   // the memory is given back
  VCHECK(lz.arm(p + 4 * r28mt::kChunk, 1, A, 0, r28mt::kChunk));   // the same memory for another chunk of the card's
  lz.take_gone(&g);
  VCHECK((g == Gone{{A, 2}, {A, 3}, {A, 4}}));
  lz.take_gone(&g);
  VCHECK(g.empty());
  lz.cancel(p, 6);
  lz.stop();
  ::munmap(raw, 7 * r28mt::kChunk);
}

VTEST_MAIN
