// Round 36 part W7 (docs/spgemm-r36.md, patch 0186): VGPU_HOST_GPU_LIBS2_MORE_SPARSE (vgpu/host_gpu_r36_spkeep.hpp) without the card: the switch, the pool of
// buffers that products and solves are kept in, and a call's defaults.
#include <map>
#include <set>
#include <string>

#include "vgpu/host_gpu_r28_libs2.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;
using namespace vgpu::hostgpu::r36sk;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
constexpr uint64_t KiB = 1024, MiB = 1024 * KiB;
size_t idle(const Pool& p) {
  size_t n = 0;
  for (const Block& b : p.b) n += !b.used;
  return n;
}
}  // namespace

VTEST(spkeep_switch) {   // unset it is what the defaults list says (round 37 part H), and off with DEFAULTS=0; it needs LIBS2_MORE and its by-name half
  g_env.clear();
  VCHECK_EQ(switch_with(env), r28_default_on("VGPU_HOST_GPU_LIBS2_MORE_SPARSE"));
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "0";
  VCHECK(!switch_with(env));
  g_env.clear();
  g_env["VGPU_HOST_GPU_LIBS2_MORE"] = "1";
  g_env["VGPU_HOST_GPU_LIBS2_MORE_SPARSE"] = "0";
  VCHECK(!switch_with(env));
  g_env["VGPU_HOST_GPU_LIBS2_MORE_SPARSE"] = "1";
  VCHECK(switch_with(env));
  g_env["VGPU_HOST_GPU_LIBS2_MORE_FLAT"] = "0";
  VCHECK(!switch_with(env));
  g_env.erase("VGPU_HOST_GPU_LIBS2_MORE_FLAT");
  g_env["VGPU_HOST_GPU_LIBS2_MORE"] = "0";
  VCHECK(!switch_with(env));
}

VTEST(spkeep_pool_takes) {   // the smallest idle block that is large enough, never one a live ticket holds, nor one far too large
  Pool p;
  std::set<uint64_t> gone;
  const auto rel = [&](uint64_t q) { gone.insert(q); };
  VCHECK(p.take(100) == 0);
  p.add(0x1000, 1 * MiB);
  p.add(0x2000, 2 * MiB);
  p.add(0x3000, 64 * MiB);
  VCHECK(p.take(1) == 0);   // all in use
  p.give(0x1000, rel);
  p.give(0x2000, rel);
  p.give(0x3000, rel);
  VCHECK(gone.empty() && idle(p) == 3);
  VCHECK(p.take(1 * MiB) == 0x1000);
  VCHECK(p.take(1 * MiB) == 0x2000);
  VCHECK(p.take(1 * MiB) == 0);   // 64 MiB for 1 MiB: no
  VCHECK(p.take(40 * MiB) == 0x3000);
  p.give(0x1000, rel);
  VCHECK(p.take(1 * MiB + 1) == 0);
}

VTEST(spkeep_pool_bounded) {   // what lies idle is bounded in number and in bytes, the largest going first; blocks in use never go
  Pool p;
  std::set<uint64_t> gone;
  const auto rel = [&](uint64_t q) { gone.insert(q); };
  for (uint64_t k = 1; k <= 12; ++k) p.add(k * 0x1000, k * MiB);
  for (uint64_t k = 1; k <= 11; ++k) p.give(k * 0x1000, rel);
  VCHECK(idle(p) == Pool::kIdleBlocks && gone.size() == 3 && gone.count(0xb000) && gone.count(0xa000) && gone.count(0x9000));
  p.add(0x99000, Pool::kIdleBytes + MiB);
  p.give(0x99000, rel);
  VCHECK(gone.count(0x99000));
  p.trim(0, 0, rel);
  VCHECK(idle(p) == 0 && p.b.size() == 1 && p.b[0].p == 0xc000 && p.b[0].used);
  VCHECK(Pool::rounded(1) == Pool::kGrain && Pool::rounded(1 * MiB) >= 1 * MiB + 256 * KiB && Pool::rounded(1 * MiB) % Pool::kGrain == 0);
}

VTEST(spkeep_call) {
  VCHECK(kL2SpKeep == 59 && kL2SpKeep > kL2SpGemm && kL2SpKeep < kL2Flat);   // (from kL2SpGemm on the measured rule is not asked)
  const Lib2Call c;
  VCHECK(c.sk.step == kNone && !c.sk.ticket && !c.sk.nnz && c.sk.m.empty());
  const Mat m;
  VCHECK(m.t[0] == -1 && m.t[1] == -1 && m.t[2] == -1 && m.fill == -1);
  VCHECK(Dense{}.cols == -1 && Dense{}.t == -1);   // a vector, not read
  for (int r = 0; r < kRoutines; ++r) VCHECK(std::string(routine_name(r)).rfind("cusparse", 0) == 0);
  VCHECK(std::string(routine_name(kRoutines)) == "?");
}

VTEST_MAIN
