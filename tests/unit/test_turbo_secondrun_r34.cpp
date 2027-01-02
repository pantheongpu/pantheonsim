// Round 34 part F (patch 0132, docs/secondrun-r34.md): VGPU_HOST_GPU_SECONDRUN (vgpu/host_gpu_r34_secondrun.hpp). The switch (off unless set), the
// rule that tells a load the driver did not finalize (the RTX PRO 6000's measured loads), the Mercury section test on a made ELF, the helper's
// chunks under the driver's per-process budget, the hash, and the exit's queue + lock + detached start (with /bin/true standing in for the CLI;
// no driver, no card).
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "vgpu/host_gpu_r34_secondrun.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;

namespace {
const char* g_sw = nullptr;
const char* g_defaults = nullptr;
const char* fake(const char* n) {
  if (!std::strcmp(n, "VGPU_HOST_GPU_SECONDRUN")) return g_sw;
  if (!std::strcmp(n, "VGPU_HOST_GPU_DEFAULTS")) return g_defaults;
  return nullptr;
}
void set(const char* sw, const char* defaults = nullptr) { g_sw = sw, g_defaults = defaults; }

// A minimal ELF64 with a section-name table and the given section names (only the header and the section table are real).
std::string elf_with(const std::vector<std::string>& names) {
  std::string strtab(1, '\0');
  std::vector<uint32_t> off;
  for (const std::string& n : names) { off.push_back(static_cast<uint32_t>(strtab.size())); strtab += n + '\0'; }
  const uint32_t shstr_name = static_cast<uint32_t>(strtab.size());
  strtab += std::string(".shstrtab") + '\0';
  const size_t shnum = names.size() + 2, str_at = 64, sh_at = (64 + strtab.size() + 7) & ~size_t(7);
  std::string e(sh_at + shnum * 64, '\0');
  std::memcpy(&e[0], "\x7f" "ELF", 4);
  e[4] = 2, e[5] = 1, e[6] = 1;
  const auto put = [&](size_t at, uint64_t v, size_t w) { std::memcpy(&e[at], &v, w); };
  put(0x28, sh_at, 8), put(0x3a, 64, 2), put(0x3c, shnum, 2), put(0x3e, shnum - 1, 2);
  std::memcpy(&e[str_at], strtab.data(), strtab.size());
  for (size_t i = 0; i < names.size(); ++i) put(sh_at + (i + 1) * 64, off[i], 4);
  const size_t s = sh_at + (shnum - 1) * 64;
  put(s, shstr_name, 4), put(s + 0x18, str_at, 8), put(s + 0x20, strtab.size(), 8);
  return e;
}

std::string temp_dir() {
  char t[] = "/tmp/vgpu-secondrun-XXXXXX";
  return ::mkdtemp(t) ? t : "";
}
bool lock_free(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDWR);
  if (fd < 0) return false;
  const bool ok = ::flock(fd, LOCK_EX | LOCK_NB) == 0;
  ::close(fd);
  return ok;
}
}  // namespace

VTEST(switch_is_off_unless_set) {
  set(nullptr);
  VCHECK(!r34sr::on(fake));
  set(nullptr, "1");   // (not one of 0090's defaults)
  VCHECK(!r34sr::on(fake));
  set("1");
  VCHECK(r34sr::on(fake));
  set("1", "0");   // (a set value wins over DEFAULTS=0)
  VCHECK(r34sr::on(fake));
  set("0");
  VCHECK(!r34sr::on(fake));
  set("off");
  VCHECK(!r34sr::on(fake));
  set("");
  VCHECK(!r34sr::on(fake));
}

VTEST(cap_defaults_to_600_s) {
  VCHECK(r34sr::cap_s(nullptr) == 600 && r34sr::cap_s("") == 600 && r34sr::cap_s("x") == 600 && r34sr::cap_s("-3") == 600);
  VCHECK(r34sr::cap_s("30") == 30 && r34sr::cap_s("2.5") == 2.5);
}

VTEST(the_measured_loads_are_told_apart) {
  // (RTX PRO 6000, driver 620.70.10, docs/secondrun-r34.md: finalized / cache hit or refused)
  VCHECK(!r34sr::not_finalized(41002848, 5.3) && r34sr::not_finalized(41002848, 0.302) && r34sr::not_finalized(41002848, 0.22));
  VCHECK(!r34sr::not_finalized(27444720, 3.39) && r34sr::not_finalized(27444720, 0.184));
  VCHECK(!r34sr::not_finalized(1043928, 0.079) && r34sr::not_finalized(1043928, 0.006));
  VCHECK(!r34sr::not_finalized(76224, 0.006) && r34sr::not_finalized(76224, 0.001));
  VCHECK(!r34sr::not_finalized(84696, 0.009) && r34sr::not_finalized(84696, 0.001));
  VCHECK(!r34sr::not_finalized(1949072, 0.251) && r34sr::not_finalized(1949072, 0.010));
}

VTEST(mercury_sections_are_found) {
  const std::string m1 = elf_with({".text.k", ".nv.capmerc.text.k"}), m2 = elf_with({".nv.merc.nv.info"}), plain = elf_with({".text.k", ".nv.info.k"}),
                    alike = elf_with({".nv.capmer", ".nv.mercury"});
  VCHECK(r34sr::has_mercury(m1.data(), m1.size()));
  VCHECK(r34sr::has_mercury(m2.data(), m2.size()));
  VCHECK(!r34sr::has_mercury(plain.data(), plain.size()));
  VCHECK(!r34sr::has_mercury(alike.data(), alike.size()));
  VCHECK(!r34sr::has_mercury(m1.data(), 40));   // (cut short)
  const std::string text = "// PTX .version 9.0";
  VCHECK(!r34sr::has_mercury(text.data(), text.size()));
  std::string bad = m1;
  bad[0x3e] = 50;   // (a section-name table index past the table)
  VCHECK(!r34sr::has_mercury(bad.data(), bad.size()));
}

VTEST(chunks_stay_under_the_budget_in_order) {
  const size_t M = 1 << 20;
  const auto c = r34sr::chunks({40 * M, 40 * M, 20 * M, 200 * M, 1 * M, 95 * M, 2 * M});
  VCHECK(c.size() == 5);
  VCHECK(c[0] == std::make_pair(size_t(0), size_t(2)));   // 80
  VCHECK(c[1] == std::make_pair(size_t(2), size_t(3)));   // 20 (+200 would pass)
  VCHECK(c[2] == std::make_pair(size_t(3), size_t(4)));   // 200 alone
  VCHECK(c[3] == std::make_pair(size_t(4), size_t(6)));   // 1 + 95 = 96 (at the cap)
  VCHECK(c[4] == std::make_pair(size_t(6), size_t(7)));
  VCHECK(r34sr::chunks({}).empty());
}

VTEST(hash_names_the_bytes) {
  const std::string a(1000, 'a'), b = a.substr(0, 999) + "b", c = a + "a";
  const std::string ha = r34sr::hash_text(a.data(), a.size());
  VCHECK(ha.size() == 16 && ha == r34sr::hash_text(a.data(), a.size()));
  VCHECK(ha != r34sr::hash_text(b.data(), b.size()) && ha != r34sr::hash_text(c.data(), c.size()));
}

VTEST(note_keeps_fast_mercury_images_not_marked_done) {
  const std::string d = temp_dir();
  VCHECK(!d.empty());
  VCHECK(r34sr::mkdir1(d) && r34sr::mkdir1(d + "/done"));
  const std::string m = elf_with({".nv.capmerc.text.k"}), plain = elf_with({".text.k"}), m2 = elf_with({".nv.capmerc.text.k2"});
  r34sr::Stats st;
  std::vector<r34sr::Noted> v;
  r34sr::note(d, m.data(), m.size(), 0.0001, st, v);
  r34sr::note(d, m.data(), m.size(), 1.0, st, v);   // (finalized here: not kept)
  r34sr::note(d, plain.data(), plain.size(), 0.0001, st, v);
  r34sr::note("", m.data(), m.size(), 0.0001, st, v);   // (switch off)
  if (FILE* f = std::fopen((d + "/done/" + r34sr::hash_text(m2.data(), m2.size())).c_str(), "w")) std::fclose(f);
  r34sr::note(d, m2.data(), m2.size(), 0.0001, st, v);
  VCHECK(st.mercury == 3 && st.noted == 1 && st.finalized == 1 && st.already == 1);
  VCHECK(v.size() == 2 && v[0].bytes == m && v[0].hash == r34sr::hash_text(m.data(), m.size()));
  VCHECK(v[1].bytes.empty() && v[1].hash == v[0].hash);   // (the slow load: marked done at exit, nothing queued)
  r34sr::Stats fs;
  ::setenv("VGPU_HOST_GPU_SECONDRUN_CLI", "/bin/true", 1);
  r34sr::finish(d, d + "/cache", "/nonexistent/libcuda.so.1", 0, v, fs);
  ::unsetenv("VGPU_HOST_GPU_SECONDRUN_CLI");
  VCHECK(fs.queued == 1 && v.empty() && r34sr::exists(d + "/done/" + r34sr::hash_text(m.data(), m.size())));
  std::system(("rm -rf " + d).c_str());
}

VTEST(finish_queues_and_starts_one_helper) {
  const std::string d = temp_dir() + "/secondrun";
  ::setenv("VGPU_HOST_GPU_SECONDRUN_CLI", "/bin/true", 1);
  const std::string m = elf_with({".nv.capmerc.text.k"});
  r34sr::Stats st;
  std::vector<r34sr::Noted> v = {{r34sr::hash_text(m.data(), m.size()), m}};
  // Another helper holds the lock: the image is queued, nothing is started.
  VCHECK(r34sr::mkdir1(d.substr(0, d.size() - 10)) && r34sr::mkdir1(d));
  const int held = ::open((d + "/lock").c_str(), O_RDWR | O_CREAT, 0644);
  VCHECK(held >= 0 && ::flock(held, LOCK_EX | LOCK_NB) == 0);
  r34sr::finish(d, d + "/cache", "/nonexistent/libcuda.so.1", 0, v, st);
  VCHECK(st.queued == 1 && std::string(st.helper) == "busy" && v.empty());
  VCHECK(r34sr::queued(d).size() == 1 && r34sr::queued(d)[0] == r34sr::hash_text(m.data(), m.size()));
  ::close(held);
  // Free: the helper (here /bin/true) is started detached and holds the lock until it exits.
  r34sr::Stats st2;
  std::vector<r34sr::Noted> none;
  r34sr::finish(d, d + "/cache", "/nonexistent/libcuda.so.1", 0, none, st2);   // (an empty note list still starts it: the queue is not empty)
  VCHECK(std::string(st2.helper) == "started");
  bool freed = false;
  for (int i = 0; i < 100 && !freed; ++i) {
    freed = lock_free(d + "/lock");
    if (!freed) std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  VCHECK(freed);
  // No CLI: said, nothing started.
  ::setenv("VGPU_HOST_GPU_SECONDRUN_CLI", "", 1);
  r34sr::Stats st3;
  r34sr::finish(d, d + "/cache", "/nonexistent/libcuda.so.1", 0, none, st3);
  VCHECK(std::string(st3.helper) == "no_cli" || std::string(st3.helper) == "started");   // (a test binary may sit beside a real vgpu)
  ::unsetenv("VGPU_HOST_GPU_SECONDRUN_CLI");
  std::system(("rm -rf " + d.substr(0, d.size() - 10)).c_str());
}

VTEST(the_helper_with_an_empty_queue_does_nothing) {
  const std::string d = temp_dir();
  VCHECK(r34sr::helper_main({"__turbo-secondrun", "/nonexistent/libcuda.so.1", "0", d, "5"}) == 0);
  VCHECK(r34sr::exists(d + "/done"));
  VCHECK(r34sr::helper_main({"__turbo-secondrun-load", "/nonexistent/libcuda.so.1", "0", d + "/x.img"}) == 3);   // (no driver)
  std::system(("rm -rf " + d).c_str());
}

// ---- round 34 part K: the card cuBLAS's shapes ----
static r34sr::LibShape shape_of(int64_t m, int32_t batch = 1, int32_t nptr = 0) {
  r34sr::LibShape g;
  g.math = 0, g.ta = 1, g.tb = 0, g.m = m, g.n = 64, g.k = 2048, g.atype = 14, g.btype = 14, g.ctype = 14, g.compute = 68, g.algo = -1;
  g.lda = 2048, g.ldb = 2048, g.ldc = m, g.batch = batch, g.nptr = nptr;
  if (batch > 1) g.sa = 2048 * m, g.sb = 2048 * 64, g.sc = m * 64;
  return g;
}

VTEST(lib_shape_lines_round_trip) {
  const r34sr::LibShape g = shape_of(4096, 3);
  r34sr::LibShape back;
  VCHECK(r34sr::lib_parse(r34sr::lib_format(g), &back));
  VCHECK(r34sr::lib_format(back) == r34sr::lib_format(g));
  VCHECK(back.m == 4096 && back.batch == 3 && back.sa == 2048 * 4096 && back.compute == 68 && back.algo == -1);
  VCHECK(!r34sr::lib_parse("L1 0 1 0 4096", &back));                       // (short)
  VCHECK(!r34sr::lib_parse(r34sr::lib_format(g) + " 7", &back));            // (trailing)
  VCHECK(!r34sr::lib_parse(r34sr::lib_format(shape_of(0)), &back));         // (an empty product)
  std::string dir;
  uint64_t ws = 0;
  VCHECK(r34sr::lib_record_parse(r34sr::lib_record("/usr/local/cuda/lib64", 33554432, g), &dir, &ws, &back));
  VCHECK(dir == "/usr/local/cuda/lib64" && ws == 33554432 && r34sr::lib_format(back) == r34sr::lib_format(g));
  VCHECK(!r34sr::lib_record_parse("/x\nnot-a-number\n" + r34sr::lib_format(g) + "\n", &dir, &ws, &back));
}

VTEST(lib_scratch_lays_out_the_operands_as_the_warm) {
  // bf16, A 2048 x 4096 (ta: its columns are m), B 2048 x 64, C 4096 x 64: each at a 256-byte boundary, nothing overlapping.
  const r34sr::LibScratch s = r34sr::lib_scratch(shape_of(4096));
  VCHECK(s.a == 0 && s.b == 2048ull * 4096 * 2 && s.c == s.b + 2048ull * 64 * 2 && s.bytes == s.c + 4096ull * 64 * 2);
  VCHECK(s.b % 256 == 0 && s.c % 256 == 0);
  const r34sr::LibScratch t = r34sr::lib_scratch(shape_of(4096, 3));   // (strided: two more entries of each)
  VCHECK(t.b == 2048ull * 4096 * 2 + 2ull * 2 * 2048 * 4096 && t.bytes > s.bytes);
  const r34sr::LibScratch p = r34sr::lib_scratch(shape_of(100, 1, 5));   // (pointer-batched: one operand each, the three lists after them)
  VCHECK(p.bytes == p.ptrs + 3 * 8 * 5 && p.ptrs % 256 == 0 && p.c % 256 == 0);
}

VTEST(note_lib_keeps_new_shapes_once) {
  const std::string d = temp_dir();
  VCHECK(r34sr::mkdir1(d + "/done"));
  r34sr::Stats st;
  r34sr::LibNotes ln;
  r34sr::note_lib("", "/lib", 1, shape_of(512), st, ln);   // (switch off)
  VCHECK(st.lib_shapes == 0 && ln.recs.empty());
  for (int i = 0; i < 3; ++i) r34sr::note_lib(d, "/lib", 1, shape_of(512), st, ln);
  r34sr::note_lib(d, "/lib", 2, shape_of(512), st, ln);   // (another workspace: another record)
  const std::string rec = r34sr::lib_record("/lib", 1, shape_of(1024));
  if (FILE* f = std::fopen((d + "/done/L" + r34sr::hash_text(rec.data(), rec.size())).c_str(), "w")) std::fclose(f);
  r34sr::note_lib(d, "/lib", 1, shape_of(1024), st, ln);   // (marked done)
  VCHECK(st.lib_shapes == 3 && st.lib_already == 1 && ln.recs.size() == 2 && ln.seen.size() == 3);
  // finish writes them to lq (and, with the CLI /bin/true, starts the helper even with no image queued)
  ::setenv("VGPU_HOST_GPU_SECONDRUN_CLI", "/bin/true", 1);
  std::vector<r34sr::Noted> none;
  r34sr::finish(d, d + "/cache", "/nonexistent/libcuda.so.1", 0, none, st, &ln);
  ::unsetenv("VGPU_HOST_GPU_SECONDRUN_CLI");
  VCHECK(st.lib_queued == 2 && ln.recs.empty() && r34sr::lib_queued(d).size() == 2 && std::string(st.helper) == "started");
  const std::string first = r34sr::read_text(d + "/lq/" + r34sr::lib_queued(d)[0] + ".txt");
  std::string dir;
  uint64_t ws = 0;
  r34sr::LibShape back;
  VCHECK(r34sr::lib_record_parse(first, &dir, &ws, &back) && dir == "/lib" && back.m == 512);
  VCHECK(r34sr::helper_main({"__turbo-secondrun-lib", "/nonexistent/libcuda.so.1", "0", d + "/lq/x.txt"}) == 3);   // (no driver)
  for (int i = 0; i < 100 && !lock_free(d + "/lock"); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(20));
  std::system(("rm -rf " + d).c_str());
}

// (round 40) The helpers' program is found beside a library in a build tree, where shim/ holds links to the libraries in the directory above it, and beside one in
// an installed tree, where the files are in shim/. A directory of that name is not it.
VTEST(the_cli_is_found_beside_linked_and_real_shim_libraries) {
  const std::string t = temp_dir();
  char* rp = ::realpath(t.c_str(), nullptr);   // (the answer is a resolved path)
  const std::string d = rp ? rp : t;
  std::free(rp);
  const auto exe = [](const std::string& p) { VCHECK(r34sr::write_file(p, "x", 1) && ::chmod(p.c_str(), 0755) == 0); };
  for (const char* s : {"/b", "/b/shim", "/i", "/i/shim", "/i/bin", "/n", "/n/shim", "/n/vgpu", "/e"}) VCHECK(r34sr::mkdir1(d + s));
  exe(d + "/b/vgpu"), exe(d + "/b/libcudart.so.13.0");
  VCHECK(::symlink("../libcudart.so.13.0", (d + "/b/shim/libcudart.so.13").c_str()) == 0);
  VCHECK(r34sr::cli_beside(d + "/b/shim/libcudart.so.13") == d + "/b/vgpu");
  VCHECK(r34sr::cli_beside(d + "/b/libcudart.so.13.0") == d + "/b/vgpu");   // (loaded by the file's own path)
  VCHECK(::symlink((d + "/b/shim/libcudart.so.13").c_str(), (d + "/e/libcudart.so.13").c_str()) == 0);
  VCHECK(r34sr::cli_beside(d + "/e/libcudart.so.13") == d + "/b/vgpu");     // (a link from somewhere else)
  exe(d + "/i/bin/vgpu"), exe(d + "/i/shim/libcudart.so.13");
  VCHECK(r34sr::cli_beside(d + "/i/shim/libcudart.so.13") == d + "/i/bin/vgpu");
  exe(d + "/n/shim/libcudart.so.13");
  VCHECK(r34sr::cli_beside(d + "/n/shim/libcudart.so.13").empty());         // (n/vgpu is a directory)
  VCHECK(r34sr::cli_beside("libcudart.so.13").empty());
}

VTEST_MAIN
