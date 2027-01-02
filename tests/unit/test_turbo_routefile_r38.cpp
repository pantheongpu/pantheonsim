// Round 38 part T (patch 0231, docs/routefile-r38.md): VGPU_HOST_GPU_ROUTEFILE, the router's table read and written by the record: the cap, what goes first, a damaged file, an older
// build's file and an older build's reading of ours. No driver, no card.
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <string>

#include "vgpu/host_gpu_r38_routefile.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;
using namespace vgpu::hostgpu::r28route2;
using r38rf::File;

namespace {

Record2 record(uint64_t i) {   // every kind of line
  Record2 r;
  r.runs = static_cast<uint32_t>(i);
  r.choice = kCard;
  Price& q = r.p[kCard];
  q.n = 2, q.wall_n = 1, q.wall_s = 1.25 + static_cast<double>(i), q.units = 100 * i, q.busy_s = 0.1, q.ck = 2, q.prof[0] = 0.01, q.prof[1] = 1.0 / 3;
  q.steady_s = 0.5, q.steady_n = 1, q.held = 1, q.once_s = 0.25;
  r.p[kCpu].lost = kLostMemory;
  r.mem_got = 5, r.mem_settings = 6, r.mem_limited = 1;
  r.start_s = 0.2, r.cold_wall_s = 3, r.cold_ck = 1, r.cold_prof[0] = 0.5;
  r.cells[7].pick = 1;
  r.shapes[0x123456789abcdefull] = 3;
  return r;
}
std::string head(bool r3 = true) { return std::string(r38rf::magic(r3)) + "\n"; }
std::string many(uint64_t from, uint64_t to) {
  std::string s = head();
  for (uint64_t i = from; i <= to; ++i) s += r38rf::lines(i, record(i), true);
  return s;
}
bool same(const Record2* a, const Record2& b) { return a && r38rf::lines(1, *a, true) == r38rf::lines(1, b, true); }

struct Dir {
  std::string d = "/tmp/vgpu-rf-" + std::to_string(::getpid()), path = d + "/x.route3";
  Dir() { ::mkdir(d.c_str(), 0700); }
  ~Dir() {
    ::unlink(path.c_str());
    ::rmdir(d.c_str());
  }
  void put(const std::string& s) const {
    FILE* f = std::fopen(path.c_str(), "wb");
    std::fwrite(s.data(), 1, s.size(), f);
    std::fclose(f);
  }
  std::string get() const {
    std::string s(1u << 26, 0);
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "";
    s.resize(std::fread(s.data(), 1, s.size(), f));
    std::fclose(f);
    return s;
  }
  ino_t inode() const {
    struct stat st {};
    ::stat(path.c_str(), &st);
    return st.st_ino;
  }
};

std::string g_value, g_defaults;
const char* env(const char* n) {
  if (!std::strcmp(n, "VGPU_HOST_GPU_ROUTEFILE")) return g_value.empty() ? nullptr : g_value.c_str();
  if (!std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS")) return g_defaults.empty() ? nullptr : g_defaults.c_str();
  return nullptr;
}

}  // namespace

VTEST(routefile_on_unless_set) {
  VCHECK(r38rf::on_with(env));
  g_defaults = "0";
  VCHECK(!r38rf::on_with(env));
  g_value = "1";
  VCHECK(r38rf::on_with(env));
  g_defaults = "", g_value = "0";
  VCHECK(!r38rf::on_with(env));
  g_value = "off";
  VCHECK(!r38rf::on_with(env));
  g_value = "";
}

VTEST(routefile_reads_an_older_file) {
  Table2 t;
  for (uint64_t i = 1; i <= 40; ++i) t[i] = record(i);
  File f = File::of(format_table2(t, true), true);
  VCHECK_EQ(f.size(), 40u);
  for (uint64_t i = 1; i <= 40; ++i) VCHECK(same(f.find(i), t[i]));
  VCHECK(f.find(41) == nullptr);
  Table2 old = t;   // <hex>.route2
  File g = File::of(format_table2(old, false), false);
  VCHECK_EQ(g.size(), 40u);
  VCHECK(g.find(9) && g.find(9)->runs == 9);
  VCHECK_EQ(File::of(format_table2(old, false), true).size(), 0u);   // (the other format's file)
}

VTEST(routefile_an_older_build_reads_it) {
  File f = File::of(many(1, 30), true);
  f.edit(5).runs = 77;
  f.edit(100) = record(3);
  Table2 t;
  VCHECK(parse_table2(f.text(), &t, true));
  VCHECK_EQ(t.size(), 31u);
  VCHECK_EQ(t[5].runs, 77u);
  VCHECK(same(&t[100], record(3)));
}

VTEST(routefile_order_is_last_use) {
  File f = File::of(many(1, 5), true);
  f.edit(2).runs = 50;
  const std::string s = f.text();
  VCHECK_EQ(s, head() + r38rf::lines(1, record(1), true) + r38rf::lines(3, record(3), true) + r38rf::lines(4, record(4), true) + r38rf::lines(5, record(5), true) +
                   [] { Record2 r = record(2); r.runs = 50; return r38rf::lines(2, r, true); }());
  File g = File::of(s, true);
  (void)g.edit(2);   // used and not changed: the text is what it was
  VCHECK_EQ(g.text(), s);
  (void)g.find(1);   // (looked at only)
  VCHECK_EQ(g.text(), s);
}

VTEST(routefile_cap_drops_the_oldest) {
  File f = File::of(many(1, r38rf::kKeep), true);
  (void)f.edit(1);                       // the oldest is used again
  f.edit(9000) = record(1);
  File g = File::of(f.text(), true);
  VCHECK_EQ(g.size(), r38rf::kKeep);
  VCHECK(g.find(1) && g.find(9000) && !g.find(2) && g.find(3));
  for (uint64_t n : {4096u, 4097u, 10000u}) {   // files as the older build left them, or dropped them
    File h = File::of(many(1, n), true);
    VCHECK_EQ(h.size(), n);
    VCHECK(same(h.find(1), record(1)));   // any record is found, wherever it is
    VCHECK(same(h.find(n), record(n)));
    (void)h.edit(1);
    File k = File::of(h.text(), true);
    VCHECK_EQ(k.size(), r38rf::kKeep);
    VCHECK(k.find(1) && k.find(n) && k.find(n - r38rf::kKeep + 2) && !k.find(n - r38rf::kKeep + 1));
  }
}

VTEST(routefile_damage_costs_the_bad_records_only) {
  const std::string s = many(1, 6);
  for (size_t cut = head().size(); cut < s.size(); cut += 11) {   // cut anywhere
    File f = File::of(s.substr(0, cut), true);
    size_t whole = 0;
    for (uint64_t i = 1; i <= 6; ++i) {
      const Record2* r = f.find(i);
      if (same(r, record(i))) ++whole;
    }
    size_t at = head().size(), want = 0;
    for (uint64_t i = 1; i <= 6 && at + r38rf::lines(i, record(i), true).size() <= cut; ++i) at += r38rf::lines(i, record(i), true).size(), ++want;
    VCHECK_EQ(whole, want);
  }
  std::string bad = s;
  bad.insert(bad.find("P 0000000000000003"), "P 0000000000000003 9 nonsense\n");
  bad.insert(bad.find("R 0000000000000005"), "\ngarbage\nP 0000000000000004 1 2\nX ffffffffffffffff 1\n");
  bad += "R 00000000000000";
  File f = File::of(bad, true);
  VCHECK(f.find(3) == nullptr);
  for (uint64_t i : {1, 2, 4, 5, 6}) VCHECK(same(f.find(i), record(i)));
  f.edit(3) = record(3);   // its program's next run puts it right
  Table2 t;
  VCHECK(parse_table2(f.text(), &t, true));
  VCHECK_EQ(t.size(), 6u);
  VCHECK_EQ(File::of("", true).size(), 0u);
  VCHECK_EQ(File::of("something else\n" + s, true).size(), 0u);
  File twice = File::of(s + r38rf::lines(2, record(60), true), true);   // the later one
  VCHECK_EQ(twice.size(), 6u);
  VCHECK(same(twice.find(2), record(60)));
}

VTEST(routefile_erase) {
  File f = File::of(many(1, 4), true);
  f.erase(2);
  f.edit(8);
  f.erase(8);   // (a first run stopped by a fault leaves nothing)
  File g = File::of(f.text(), true);
  VCHECK_EQ(g.size(), 3u);
  VCHECK(!g.find(2) && !g.find(8) && g.find(4));
}

VTEST(routefile_files) {
  Dir d;
  {
    File f(d.path, true, true);
    VCHECK(f.find(1) == nullptr);
    f.edit(1) = record(1);
    VCHECK(f.write(d.d));
  }
  VCHECK_EQ(d.get(), many(1, 1));
  const ino_t was = d.inode();
  {
    File f(d.path, true, true);
    (void)f.edit(1);
    VCHECK(f.write(d.d));
  }
  VCHECK_EQ(d.inode(), was);   // nothing changed: nothing written
  // Off: read_table2 and write_table2, whatever they do.
  d.put(many(1, 20));
  Table2 t = read_table2(d.path, true);
  t[3].runs = 9;
  {
    File f(d.path, true, false);
    VCHECK_EQ(f.size(), 20u);
    f.edit(3).runs = 9;
    VCHECK(f.write(d.d));
  }
  VCHECK_EQ(d.get(), format_table2(t, true));
  d.put(many(1, 4097));
  VCHECK_EQ(File(d.path, true, false).size(), 0u);   // the fault
  VCHECK_EQ(File(d.path, true, true).size(), 4097u);
}

VTEST_MAIN
