// Round 28 part AE (patch 0084, docs/prefill2-r28.md): what is decided without a driver or a card. VGPU_HOST_GPU_GRAPHSHAPE: which mismatched replays
// may give a card graph their new values (vgpu/host_gpu_r28_prefill2.hpp); VGPU_HOST_GPU_PARSE1: the per-module cache of the card's PTX work
// (vgpu/host_gpu_r28_parse1.hpp). The card graph's update itself is tested with the stand-in driver (nvidia/tests/e2e/run_host_gpu_stub.sh, step 84).
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "vgpu/host_gpu_r28_parse1.hpp"
#include "vgpu/host_gpu_r28_prefill2.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;
using namespace vgpu::hostgpu::r28pf2;

namespace {
int k1, k2;   // two kernels' host stubs
std::vector<std::vector<uint8_t>> args_of(std::initializer_list<uint64_t> words) {
  std::vector<std::vector<uint8_t>> out;
  for (uint64_t w : words) {
    std::vector<uint8_t> a(8);
    std::memcpy(a.data(), &w, 8);
    out.push_back(a);
  }
  return out;
}
r26g::NodeView kernel(const void* f, unsigned gx, const std::vector<std::vector<uint8_t>>* args, size_t shared = 0) {
  r26g::NodeView v;
  v.func = f;
  v.grid[0] = gx;
  v.block[0] = 256;
  v.shared = shared;
  v.args = args;
  return v;
}
r26g::NodeView copy(uint64_t dst, uint64_t src, uint64_t bytes) {
  r26g::NodeView v;
  v.copy = true;
  v.copy_dst = dst, v.copy_src = src, v.copy_bytes = bytes;
  return v;
}
struct Note {   // (the fields of Runtime::Impl::R26Note notes_exact reads)
  void* f = nullptr;
  unsigned grid[3] = {1, 1, 1}, block[3] = {1, 1, 1};
  unsigned shared = 0;
  std::vector<std::vector<uint8_t>> params;
  uint64_t r28fusion_bytes = 0;
};
Note note_of(const r26g::NodeView& v) {
  Note n;
  for (int i = 0; i < 3; ++i) n.grid[i] = v.grid[i], n.block[i] = v.block[i];
  n.shared = static_cast<unsigned>(v.shared);
  n.params = *v.args;
  return n;
}
}  // namespace

VTEST(the_switch_is_off_unless_it_is_exactly_1) {
  VCHECK(!switch_on(nullptr));
  VCHECK(!switch_on(""));
  VCHECK(!switch_on("0"));
  VCHECK(!switch_on("on"));
  VCHECK(switch_on("1"));
}

VTEST(only_values_may_differ) {
  const auto a63 = args_of({0x1000, 63}), a64 = args_of({0x1000, 64}), a3 = args_of({0x1000, 63, 7});
  const std::vector<r26g::NodeView> learned = {kernel(&k1, 1, &a63), copy(0x2000, 0x3000, 63 * 4), kernel(&k2, 2, &a63)};
  std::vector<r26g::NodeKey> keys;
  for (const auto& v : learned) keys.push_back(r26g::NodeKey::of(v));
  size_t changed = 99;
  VCHECK(compare(keys, learned.data(), learned.size(), &changed) == Refusal::Same && changed == 0);
  // another token count: grids, an argument's value and the copy's length differ
  std::vector<r26g::NodeView> next = {kernel(&k1, 2, &a64), copy(0x2000, 0x3000, 64 * 4), kernel(&k2, 2, &a63)};
  VCHECK(compare(keys, next.data(), next.size(), &changed) == Refusal::None && changed == 2);
  next[2] = kernel(&k2, 2, &a64, 1024);
  VCHECK(compare(keys, next.data(), next.size(), &changed) == Refusal::None && changed == 3);
  // what may not differ
  std::vector<r26g::NodeView> fewer = {learned[0], learned[1]};
  VCHECK(compare(keys, fewer.data(), fewer.size(), &changed) == Refusal::Count);
  std::vector<r26g::NodeView> kind = {learned[0], kernel(&k1, 1, &a63), learned[2]};
  VCHECK(compare(keys, kind.data(), kind.size(), &changed) == Refusal::Kind);
  std::vector<r26g::NodeView> func = {kernel(&k2, 1, &a63), learned[1], learned[2]};
  VCHECK(compare(keys, func.data(), func.size(), &changed) == Refusal::Func);
  std::vector<r26g::NodeView> nargs = {kernel(&k1, 1, &a3), learned[1], learned[2]};
  VCHECK(compare(keys, nargs.data(), nargs.size(), &changed) == Refusal::Args);
  std::vector<std::vector<uint8_t>> short_arg = a63;
  short_arg[1].resize(4);
  std::vector<r26g::NodeView> size = {kernel(&k1, 1, &short_arg), learned[1], learned[2]};
  VCHECK(compare(keys, size.data(), size.size(), &changed) == Refusal::Args);
  VCHECK(std::string(refusal_name(Refusal::Func)) == "func");
}

VTEST(the_notes_must_be_the_keys_own_launches) {
  const auto a = args_of({0x1000, 63}), b = args_of({0x1000, 64});
  const std::vector<r26g::NodeView> v = {kernel(&k1, 1, &a), copy(0x2000, 0x3000, 256), kernel(&k2, 2, &b)};
  std::vector<r26g::NodeKey> keys;
  for (const auto& x : v) keys.push_back(r26g::NodeKey::of(x));
  std::vector<Note> notes = {note_of(v[0]), note_of(v[2])};
  VCHECK(notes_exact(keys, notes));
  std::vector<Note> fused = notes;
  fused[1].r28fusion_bytes = 64;   // (patch 0076's copy ahead of the kernel: its arguments name the scratch)
  VCHECK(!notes_exact(keys, fused));
  std::vector<Note> other_args = notes;
  other_args[0].params = b;
  VCHECK(!notes_exact(keys, other_args));
  std::vector<Note> other_grid = notes;
  other_grid[1].grid[0] = 3;
  VCHECK(!notes_exact(keys, other_grid));
  std::vector<Note> one = {notes[0]};
  VCHECK(!notes_exact(keys, one));
  notes.push_back(notes[0]);
  VCHECK(!notes_exact(keys, notes));
}

VTEST(shared_memory_and_host_pointers) {
  VCHECK(shared_fits(0, 0));
  VCHECK(shared_fits(48 * 1024, 0));
  VCHECK(!shared_fits(48 * 1024 + 1, 0));
  VCHECK(shared_fits(64 * 1024, 96 * 1024));
  VCHECK(!shared_fits(100 * 1024, 96 * 1024));
  const auto a = args_of({0x1000, 0x7f0000001000ull});
  VCHECK(args_host(a, [](uint64_t w) { return w >= 0x7f0000000000ull; }));
  VCHECK(!args_host(a, [](uint64_t w) { return w == 0x5; }));
  std::vector<std::vector<uint8_t>> small = {std::vector<uint8_t>(4, 0xff)};
  VCHECK(!args_host(small, [](uint64_t) { return true; }));
}

// VGPU_HOST_GPU_PARSE1: a kept list is taken once, by its own key only; a list beyond the bound is not kept; the oldest go first.
namespace {
struct Img { uint32_t arch = 0; std::string text; };
}
VTEST(parse1_keeps_a_list_for_one_take) {
  using vgpu::hostgpu::r28p1::DecodedKeep;
  using vgpu::hostgpu::r28p1::Walk;
  namespace r28p1 = vgpu::hostgpu::r28p1;
  VCHECK(!r28p1::switch_on(nullptr) && !r28p1::switch_on("0") && r28p1::switch_on("1"));
  DecodedKeep<Img> k(100);
  int fb1, fb2;
  k.put({&fb1, 89, Walk::Elf}, {{89, std::string(40, 'a')}, {86, std::string(10, 'b')}});
  std::vector<Img> out;
  VCHECK(!k.take({&fb1, 86, Walk::Elf}, &out));   // another architecture
  VCHECK(!k.take({&fb1, 89, Walk::Ptx}, &out));   // another walk
  VCHECK(!k.take({&fb2, 89, Walk::Elf}, &out));   // another fatbin
  VCHECK(k.take({&fb1, 89, Walk::Elf}, &out) && out.size() == 2 && out[0].text == std::string(40, 'a') && out[1].arch == 86);
  VCHECK(!k.take({&fb1, 89, Walk::Elf}, &out));   // once
  k.put({&fb1, 0, Walk::Ptx}, {{0, std::string(101, 'x')}});   // over the bound: not kept
  VCHECK(k.stats().lists == 0);
  k.put({&fb1, 0, Walk::Ptx}, {{0, std::string(60, 'x')}});
  k.put({&fb2, 0, Walk::Ptx}, {{0, std::string(60, 'y')}});   // 120 > 100: the first goes
  VCHECK(k.stats().lists == 1 && k.stats().pushed_out == 1 && k.stats().bytes == 60);
  VCHECK(!k.take({&fb1, 0, Walk::Ptx}, &out));
  VCHECK(k.take({&fb2, 0, Walk::Ptx}, &out) && out[0].text[0] == 'y');
  k.put({&fb1, 0, Walk::Ptx}, {{0, "one"}});
  k.put({&fb1, 0, Walk::Ptx}, {{0, "two"}});   // replaced
  VCHECK(k.stats().lists == 1 && k.take({&fb1, 0, Walk::Ptx}, &out) && out[0].text == "two");
}

VTEST_MAIN
