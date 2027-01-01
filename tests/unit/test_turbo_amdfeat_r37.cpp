// Round 37 part V (docs/amdfeat-r37.md): the rules of VGPU_HOST_GPU_AMD_ADMIT / _RESIDENT / _QUEUE without a card: which launches ADMIT lets through, the
// chunk states RESIDENT keeps, what each access copies, and how a fill is made (vgpu/amdcard_r37.hpp). The bytes themselves, on a stand-in card with launches of
// the simulator's in between, are tools/amdcard-r33/run_stub.sh.
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "vgpu/amdcard_r30.hpp"
#include "vtest.hpp"

using namespace vgpu::amdcard;
constexpr uint64_t K = kResChunk;

VTEST(switches_are_off_unless_set) {
  for (const char* n : {"VGPU_HOST_GPU_AMD_ADMIT", "VGPU_HOST_GPU_AMD_RESIDENT", "VGPU_HOST_GPU_AMD_QUEUE"}) unsetenv(n);
  VCHECK(!admit_on());
  VCHECK(!resident_on());
  VCHECK(!queue_on());
}

// An ELF with a string table, a symbol table and four sections objects can be in: .rodata (read only) and .data (written).
static std::vector<uint8_t> elf_with(const std::vector<std::tuple<std::string, int, int, int, int>>& syms) {   // name, binding, type, visibility, section
  std::vector<uint8_t> f(64, 0);
  const auto put = [&](size_t at, uint64_t v, size_t n) { std::memcpy(f.data() + at, &v, n); };
  std::memcpy(f.data(), "\x7f" "ELF\x02\x01\x01", 7);
  std::string names(1, '\0');
  std::vector<uint8_t> tab(24, 0);
  for (const auto& [name, bind, type, vis, sec] : syms) {
    uint8_t e[24] = {};
    const uint32_t at = static_cast<uint32_t>(names.size());
    std::memcpy(e, &at, 4);
    e[4] = static_cast<uint8_t>(bind << 4 | type), e[5] = static_cast<uint8_t>(vis), e[6] = static_cast<uint8_t>(sec), e[16] = 8;
    tab.insert(tab.end(), e, e + 24);
    names += name + '\0';
  }
  const uint64_t tab_at = f.size();
  f.insert(f.end(), tab.begin(), tab.end());
  const uint64_t names_at = f.size();
  f.insert(f.end(), names.begin(), names.end());
  const uint64_t sh = f.size();
  f.resize(sh + 5 * 64, 0);
  put(0x28, sh, 8), put(0x3A, 64, 2), put(0x3C, 5, 2);
  const auto sec = [&](int i, uint64_t type, uint64_t flags, uint64_t at, uint64_t size, uint64_t link) {
    put(sh + i * 64 + 4, type, 4), put(sh + i * 64 + 8, flags, 8), put(sh + i * 64 + 0x18, at, 8), put(sh + i * 64 + 0x20, size, 8), put(sh + i * 64 + 0x28, link, 4);
  };
  sec(1, 1, 2, 0, 0, 0);                             // .rodata: allocated
  sec(2, 1, 3, 0, 0, 0);                             // .data: allocated, written
  sec(3, 2, 0, tab_at, tab.size(), 4);
  sec(4, 3, 0, names_at, names.size(), 0);
  return f;
}

VTEST(constants_the_loader_does_not_export) {
  const auto f = elf_with({{".str", 0, 1, 0, 1}, {"table", 1, 1, 2, 1}, {"exported", 1, 1, 3, 1}, {"counter", 0, 1, 0, 2}, {"code", 0, 2, 0, 1}, {".str.1", 0, 1, 0, 1}});
  const auto got = private_constants(f.data(), f.size());
  VCHECK(got == (std::set<std::string>{".str", ".str.1", "table"}));   // not the exported one, not one a kernel can write, not a function
  VCHECK(private_constants(f.data(), 40).empty());
  for (size_t n = 0; n < f.size(); ++n) {   // (cut short anywhere: no read past the end)
    const std::vector<uint8_t> cut(f.begin(), f.begin() + static_cast<long>(n));
    private_constants(cut.data(), cut.size());
  }
  auto bad = f;
  std::memset(bad.data() + 0x28, 0xFF, 8);   // section headers past the end
  VCHECK(private_constants(bad.data(), bad.size()).empty());
}

VTEST(admitted_shapes) {
  LaunchShape s;
  s.hidden_kinds = {"hidden_block_count_x", "hidden_hostcall_buffer"};
  VCHECK(shape_refusal(s) == Refusal::Hostcall);
  s.admit_hostcall = true;
  VCHECK(shape_refusal(s) == Refusal::None);
  s.hidden_kinds.push_back("hidden_printf_buffer");   // (OpenCL's printf buffer: nobody would print it)
  VCHECK(shape_refusal(s) == Refusal::Hostcall);
  s.hidden_kinds = {"hidden_hostcall_buffer", "hidden_heap_v1"};   // (malloc in a kernel)
  VCHECK(shape_refusal(s) == Refusal::Heap);
  s.hidden_kinds = {"hidden_hostcall_buffer", "hidden_multigrid_sync_arg"};
  VCHECK(shape_refusal(s) == Refusal::Multigrid);
  s.hidden_kinds.clear();
  s.host_memory = true;
  VCHECK(shape_refusal(s) == Refusal::HostMemory);
}

VTEST(spans) {
  const uint64_t b = 0x200000000000ull, n = 3 * K + 100;   // four chunks, the last one short
  auto s = res_span(b, n, b, n);
  VCHECK(s.any && s.first == 0 && s.last == 3 && s.first_whole && s.last_whole);
  s = res_span(b, n, b + 1, K);                            // the end of chunk 0 and the first byte of chunk 1
  VCHECK(s.any && s.first == 0 && s.last == 1 && !s.first_whole && !s.last_whole);
  s = res_span(b, n, b + 3 * K, 100);                      // the short last chunk, all of it
  VCHECK(s.any && s.first == 3 && s.last == 3 && s.first_whole && s.last_whole);
  s = res_span(b, n, b + 3 * K, 99);
  VCHECK(s.any && !s.last_whole);
  s = res_span(b, n, b, UINT64_MAX / 2);                   // "all of it" (MemoryManager::share)
  VCHECK(s.any && s.last == 3 && s.last_whole);
  s = res_span(b, n, b + K, UINT64_MAX - b - K);
  VCHECK(s.any && s.first == 1 && s.last == 3 && s.first_whole && s.last_whole);
  s = res_span(b, n, b - 10, 11);                          // begins before the allocation
  VCHECK(s.any && s.first == 0 && s.last == 0 && !s.first_whole);
  VCHECK(!res_span(b, n, b - 10, 10).any);
  VCHECK(!res_span(b, n, b + n, 4).any);
  VCHECK(!res_span(b, n, b, 0).any);
}

VTEST(states_of_every_access) {
  // every state, read and write, whole chunk and part of one, from the host's side and the card's
  for (const At from : {At::Host, At::Both, At::Card})
    for (const bool write : {false, true})
      for (const bool whole : {false, true}) {
        const uint64_t len = whole ? K : 100;
        const auto sp = res_span(0, 3 * K, K, len);
        ResChunks h(3 * K), c(3 * K);
        h.set(1, 1, from), c.set(1, 1, from);
        VCHECK_EQ(h.before_host(sp, write).size(), size_t(from == At::Card && !(write && whole)));   // pulled
        h.host_done(sp, write);
        VCHECK(h.at(1) == (write ? At::Host : from == At::Host ? At::Host : At::Both));
        VCHECK_EQ(c.before_card(sp, write).size(), size_t(from == At::Host && !(write && whole)));   // pushed
        c.card_done(sp, write);
        VCHECK(c.at(1) == (write ? At::Card : from == At::Card ? At::Card : At::Both));
        VCHECK(h.at(0) == At::Host && h.at(2) == At::Host && c.at(0) == At::Host && c.at(2) == At::Host);   // the neighbours are not touched
      }
}

VTEST(counts_and_runs) {
  ResChunks a(10 * K + 1);
  VCHECK_EQ(a.chunks(), 11ull);
  VCHECK_EQ(a.host(), 11ull);
  VCHECK_EQ(a.card_valid(), 0ull);
  a.set_all(At::Card);
  VCHECK_EQ(a.card(), 11ull);
  VCHECK_EQ(a.card_valid(), 11ull);
  a.set(2, 3, At::Both), a.set(7, 7, At::Host);
  VCHECK_EQ(a.card(), 8ull);
  VCHECK_EQ(a.host(), 1ull);
  VCHECK((a.runs(At::Card) == ChunkRuns{{0, 2}, {4, 3}, {8, 3}}));
  VCHECK((a.runs(At::Card, 1, 5) == ChunkRuns{{1, 1}, {4, 2}}));
  // a write over chunks 1..8, the ends in part: only chunk 1 and 8 are pulled first
  VCHECK((a.before_host(res_span(0, a.size(), K + 5, 7 * K), true) == ChunkRuns{{1, 1}, {8, 1}}));
  VCHECK(a.any(At::Host, res_span(0, a.size(), 0, 8 * K)));
  VCHECK(!a.any(At::Host, res_span(0, a.size(), 0, 7 * K)));
  VCHECK(ResChunks(0).runs(At::Host).empty());
}

VTEST(fills) {
  const uint8_t same[4] = {7, 7, 7, 7}, two[2] = {1, 2}, four[4] = {1, 2, 3, 4};
  VCHECK(card_fill_of(1, same, 4, 5).width == 1 && card_fill_of(1, same, 4, 5).value == 7);   // one byte repeated: any address and length
  VCHECK(card_fill_of(2, two, 2, 6).width == 2 && card_fill_of(2, two, 2, 6).value == 0x0201);
  VCHECK(card_fill_of(8, four, 4, 8).width == 4 && card_fill_of(8, four, 4, 8).value == 0x04030201);
  VCHECK_EQ(card_fill_of(1, two, 2, 6).width, 0u);    // not aligned: the simulator fills
  VCHECK_EQ(card_fill_of(8, four, 4, 6).width, 0u);   // not a whole number of patterns
  VCHECK_EQ(card_fill_of(8, four, 4, 0).width, 0u);
}

VTEST_MAIN
