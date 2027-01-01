// Round 38 part C (patch 0219, docs/prefill-r38.md): vgpu/host_gpu_r38_prefill.hpp. The switches are off unless "1"; where a replay is cut, and which runs of
// it are card graphs; the names of the segments' card graphs; when a segment is learned; which card graphs may go to another exec; which registrations have
// their pages made, that they are, and that no byte changes.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

#include "vgpu/host_gpu_r26_graph.hpp"
#include "vgpu/host_gpu_r28_defaults.hpp"
#include "vgpu/host_gpu_r38_prefill.hpp"
#include "vtest.hpp"

namespace pf = vgpu::hostgpu::r38pf;
namespace r26g = vgpu::hostgpu::r26g;
using K = pf::Kind;

VTEST(switches_are_off_unless_1) {
  for (const char* v : {static_cast<const char*>(nullptr), "", "0", "off", "2", "10"}) VCHECK(!pf::switch_on(v));
  VCHECK(pf::switch_on("1"));
}

VTEST(a_replay_is_cut_at_the_other_nodes) {
  VCHECK(pf::cut({}).empty());
  const auto s = pf::cut({K::Kernel, K::Kernel, K::Other, K::Other, K::Kernel, K::Other, K::Copy, K::Other, K::Kernel, K::Copy});
  VCHECK_EQ(s.size(), size_t{7});
  const size_t first[] = {0, 2, 4, 5, 6, 7, 8}, last[] = {2, 4, 5, 6, 7, 8, 10};
  const bool card[] = {true, false, false, false, true, false, true};   // one kernel alone is a launch; one copy alone is a card graph
  for (size_t i = 0; i < s.size(); ++i) VCHECK(s[i].first == first[i] && s[i].last == last[i] && s[i].card == card[i]);
  VCHECK(pf::any_card(s));
  VCHECK(!pf::any_card(pf::cut({K::Other, K::Kernel, K::Other})));
}

VTEST(segment_names_are_their_own) {
  int a = 0, b = 0;
  std::set<const void*> all;
  for (const void* e : {static_cast<const void*>(&a), static_cast<const void*>(&b), static_cast<const void*>(nullptr)})
    for (size_t i = 0; i < 2000; ++i) {
      VCHECK(pf::is_segment(pf::segment_key(e, i)));
      all.insert(pf::segment_key(e, i));
    }
  VCHECK_EQ(all.size(), size_t{6000});
  VCHECK(pf::segment_key(&a, 3) == pf::segment_key(&a, 3));
  VCHECK(!pf::is_segment(&a) && !pf::is_segment(nullptr));
}

VTEST(what_makes_a_segment_learned) {
  VCHECK(pf::segment_learned(2, 0, 2, false, true));
  VCHECK(!pf::segment_learned(1, 0, 1, false, true));   // one launch either way
  VCHECK(pf::segment_learned(1, 1, 0, false, true));    // a copy alone
  VCHECK(pf::segment_learned(3, 1, 2, false, true));
  VCHECK(!pf::segment_learned(3, 1, 3, false, true));
  VCHECK(!pf::segment_learned(3, 1, 2, true, true));
  VCHECK(!pf::segment_learned(3, 1, 2, false, false));
  VCHECK(!pf::segment_learned(0, 0, 0, false, false));
}

VTEST(only_a_gone_execs_segments_move) {
  int e = 0;
  pf::Orphans o;
  const void* const k = pf::segment_key(&e, 0);
  VCHECK(o.may_move(&e));   // a whole graph's, as before
  VCHECK(!o.may_move(k));
  o.add(k);
  VCHECK(o.may_move(k) && !o.may_move(pf::segment_key(&e, 1)));
  o.live(k);
  VCHECK(!o.may_move(k));
}

VTEST(the_table_holds_more_when_told) {
  r26g::PlanTable<int> t;
  std::vector<int> dropped;
  std::vector<int> execs(100);
  t.limit = 64;
  for (size_t i = 0; i < 64; ++i) t.put(&execs[i], static_cast<int>(i), &dropped);
  VCHECK(dropped.empty() && t.size() == 64);
  t.put(&execs[64], 64, &dropped);
  VCHECK(dropped.size() == 1 && dropped[0] == 0 && t.size() == 64);
}

VTEST(which_registrations) {
  VCHECK(pf::register_wanted(true, 4 << 20, false));
  VCHECK(!pf::register_wanted(false, 4 << 20, false));
  VCHECK(!pf::register_wanted(true, 4 << 20, true));
  VCHECK(!pf::register_wanted(true, (1 << 20) - 1, false));
  VCHECK(!pf::register_wanted(true, (size_t{1} << 30) + 1, false));
  const pf::Span s = pf::inside(4097, 3 * 4096, 4096);
  VCHECK(s.first == 8192 && s.last == 16384);   // (4097 + 12288 = 16385)
  VCHECK(!pf::inside(1, 4096, 4096).any());
  VCHECK(!pf::inside(0, 0, 4096).any());
  VCHECK(pf::what_to_make(1000, 1000, true) == pf::Make::Nothing);
  VCHECK(pf::what_to_make(48, 12864, true) == pf::Make::Huge);
  VCHECK(pf::what_to_make(0, 100, false) == pf::Make::Plain);
  VCHECK(pf::what_to_make(26, 100, true) == pf::Make::Plain);   // (mostly there: not worth copying)
}

VTEST(copies_into_registered_buffers) {
  pf::Ranges r;
  VCHECK(!r.holds(100, 1));
  r.add(100, 50);
  r.add(200, 10);
  VCHECK(r.holds(100, 50) && r.holds(149, 1) && r.holds(200, 10));
  VCHECK(!r.holds(100, 51) && !r.holds(150, 1) && !r.holds(99, 2) && !r.holds(140, 70) && !r.holds(120, 0));
  r.drop(100);
  VCHECK(!r.holds(100, 50) && r.holds(205, 5));
}

#if defined(__linux__)
VTEST(pages_are_made_and_hold_what_they_held) {
  const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE)), n = 6u << 20;
  auto* p = static_cast<unsigned char*>(mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  VCHECK(p != MAP_FAILED);
  for (size_t i = 0; i < n; i += 8 * page) p[i + 5] = static_cast<unsigned char>(1 + i / page % 200);
  if (pf::make_pages(p, n)) {   // (a kernel before 5.14 has no such call: nothing is changed)
    std::vector<unsigned char> in(n / page);
    VCHECK(mincore(p, n, in.data()) == 0);
    size_t there = 0;
    for (unsigned char c : in) there += c & 1;
    VCHECK_EQ(there, n / page);
  }
  for (size_t i = 0; i < n; i += page) VCHECK(p[i + 5] == (i % (8 * page) ? 0 : static_cast<unsigned char>(1 + i / page % 200)) && p[i] == 0);
  munmap(p, n);
  auto* ro = static_cast<unsigned char*>(mmap(nullptr, n, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  VCHECK(ro != MAP_FAILED);
  VCHECK(!pf::make_pages(ro, n) && ro[0] == 0);   // memory that cannot be written is left alone
  munmap(ro, n);
}
#endif

VTEST_MAIN
