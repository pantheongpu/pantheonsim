// Round 38 part T (patch 0230, docs/routekey-r38.md): VGPU_HOST_GPU_ROUTEKEY=1, a program's route record found again when its arguments changed.
//
// What was. A record is found by r27::program_key: a hash of the whole command line (less --port) and of the data files the process holds. A program with another prompt, seed or
// output path is another program: a first run every time, and one more record in the table each time.
//
// With the switch on. A record is found by its exact key first, as before. Without one, by the program's family (family_key): what is run (the executable; for an interpreter also
// the script, by path and content, or the module) and the data files. A family lists its last kVariants workloads (Variant): the exact key their record is under, the arguments as
// 16-bit hashes (enough to say which are alike, not what they were), and a sketch of what the program did. The variant with the most arguments in common, the latest among equals, lends
// its record: the run is planned by it and priced into it.
//
// The check. Two argument lists can be two workloads, so a lent record is checked while the run goes on, against the sketch of the runs that made it (Sketch, compare): the threads
// launched so far (before each launch: more than kWorkRatio times what the variant had launched by the next point ends it before that launch runs), the memory allocated, the kernels'
// names. A run that differs gives the record back as it was, and goes on by the record of the variant it does match, or else as a program with no record, under its own key: the
// family's next variant. Nothing here decides what a launch computes: every policy's results are turbo's.
//
// No driver, no simulator state: unit tested on any machine (tests/unit/test_turbo_routekey_r38.cpp).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r38rk {

inline bool value_on(const char* v) { return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0; }
template <typename Get>
bool on_with(Get get) { return value_on(r28_env_with("VGPU_HOST_GPU_ROUTEKEY", get)); }
inline bool on() { return on_with([](const char* n) -> const char* { return std::getenv(n); }); }

inline uint64_t fnv(const char* p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
  for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<unsigned char>(p[i])) * 0x100000001b3ull;
  return h;
}
inline uint64_t fnv(const std::string& s, uint64_t h = 0xcbf29ce484222325ull) { return fnv(s.data(), s.size(), h); }

// ---- the program ------------------------------------------------------------------------------------------------------------------------------------------
inline std::vector<std::string> tokens(const std::string& cmdline) {
  std::vector<std::string> v;
  for (size_t i = 0; i < cmdline.size();) {
    size_t e = cmdline.find('\0', i);
    if (e == std::string::npos) e = cmdline.size();
    v.push_back(cmdline.substr(i, e - i));
    i = e + 1;
  }
  return v;
}
inline std::string base_name(const std::string& p) {
  const size_t s = p.rfind('/');
  return s == std::string::npos ? p : p.substr(s + 1);
}
// An executable that runs a program named in its arguments.
inline bool interpreter(const std::string& exe) {
  const std::string b = base_name(exe);
  for (const char* n : {"python", "pypy", "perl", "ruby", "node", "julia", "lua", "Rscript"})
    if (b.compare(0, std::strlen(n), n) == 0) return true;
  return false;
}
struct Program {
  bool known = false;
  std::string what;     // what is run, less the script's content
  std::string script;   // its path as given, "" none
  size_t args = 1;      // the first token that is an argument
};
// `exe`: /proc/self/exe's target. An interpreter with nothing to name (a session, a script on its standard input) is not known: no family.
inline Program program(const std::string& exe, const std::vector<std::string>& t) {
  Program p;
  if (exe.empty() || t.empty()) return p;
  p.what = "exe " + exe + "\n";
  if (!interpreter(exe)) {
    p.known = true;
    return p;
  }
  p.what += "as " + t[0] + "\n";   // (an environment's python is a link to the system's: its libraries are the environment's)
  for (size_t i = 1; i < t.size(); ++i) {
    const std::string& a = t[i];
    if (a == "-m" || a == "-c") {
      if (i + 1 >= t.size()) return p;
      p.what += a + " " + t[i + 1] + "\n";
      p.args = i + 2;
      p.known = true;
      return p;
    }
    if (a == "-W" || a == "-X" || a == "--check-hash-based-pycs") {
      ++i;
      continue;
    }
    if (a == "-") return p;
    if (!a.empty() && a[0] == '-') continue;
    p.script = a;
    p.args = i + 1;
    p.known = true;
    return p;
  }
  return p;
}
inline constexpr size_t kMaxScript = 4u << 20;
// The script's content, or false (then the program has no family: which program it is cannot be said).
inline bool read_script(const std::string& path, std::string* out) {
  struct stat st{};
  if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  char buf[8192];
  size_t n;
  while (out->size() < kMaxScript && (n = std::fread(buf, 1, sizeof buf, f)) > 0) out->append(buf, n);
  std::fclose(f);
  return true;
}
inline std::string real_path(const std::string& p) {
  char* r = ::realpath(p.c_str(), nullptr);
  std::string s = r ? r : p;
  std::free(r);
  return s;
}
// The family's key, 0 none. `files`: r27::data_files.
inline uint64_t family_key(const Program& p, const std::string& script_text, std::vector<std::pair<std::string, uint64_t>> files) {
  if (!p.known) return 0;
  std::string s = p.what;
  if (!p.script.empty()) s += "script " + real_path(p.script) + " " + std::to_string(fnv(script_text)) + "\n";
  std::sort(files.begin(), files.end());
  files.erase(std::unique(files.begin(), files.end()), files.end());
  for (const auto& [path, size] : files) s += "file " + path + " " + std::to_string(size) + "\n";
  return fnv(s) | 1;
}
struct Self {   // this process
  uint64_t base = 0;   // the family without data files (the key of the side files), 0 none
  Program prog;
  std::string text;
  std::vector<std::string> argv;
  uint64_t family(const std::vector<std::pair<std::string, uint64_t>>& files) const { return family_key(prog, text, files); }
};
inline Self make_self(const std::string& exe, const std::string& cmdline) {
  Self s;
  s.argv = tokens(cmdline);
  s.prog = program(exe, s.argv);
  if (s.prog.known && !s.prog.script.empty() && !read_script(s.prog.script, &s.text)) s.prog.known = false;
  s.base = s.family({});
  return s;
}
inline std::string own_exe() {
  char link[4096];
  const ssize_t n = ::readlink("/proc/self/exe", link, sizeof link - 1);
  return n > 0 ? std::string(link, static_cast<size_t>(n)) : std::string();
}
// The key of the files beside the table that hold hints and no plan (LOAD's modules, the parsed kernels, the library's warm shapes: each is checked where it is used): the family's
// with the switch on, else `exact`, r27::program_key of the command line.
inline uint64_t side_key(const std::string& cmdline, uint64_t exact) {
  if (!on()) return exact;
  static const uint64_t k = make_self(own_exe(), cmdline).base;
  return k ? k : exact;
}

// ---- the arguments, to say which variant is alike ---------------------------------------------------------------------------------------------------------
inline constexpr size_t kMaxArgs = 48;
// Each argument from `from` on, with the option before it when it is an option's value; --port's left out (a server's runner).
inline std::vector<uint16_t> arg_marks(const std::vector<std::string>& t, size_t from) {
  std::vector<uint16_t> v;
  std::string opt;
  for (size_t i = from; i < t.size() && v.size() < kMaxArgs; ++i) {
    if (t[i] == "--port") {
      ++i;
      continue;
    }
    if (t[i].rfind("--port=", 0) == 0) continue;
    const bool o = t[i].size() > 1 && t[i][0] == '-';
    const uint64_t h = fnv(o ? t[i] : opt + "\n" + t[i]);
    v.push_back(static_cast<uint16_t>(h ^ (h >> 16) ^ (h >> 32) ^ (h >> 48)));
    opt = o ? t[i] : std::string();
  }
  std::sort(v.begin(), v.end());
  return v;
}
inline double alike(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
  if (a.empty() && b.empty()) return 1;
  std::vector<uint16_t> both;
  std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(both));
  return static_cast<double>(both.size()) / static_cast<double>(std::max(a.size(), b.size()));
}

// ---- what a run did ---------------------------------------------------------------------------------------------------------------------------------------
inline constexpr int kPoints = 24;                // after 4, 8, 16, ... units
inline uint64_t point_units(int k) { return uint64_t{4} << k; }
inline constexpr double kWorkRatio = 2.0;         // the threads launched so far
inline constexpr uint64_t kWorkFloor = 1u << 20;  // ... and more apart than this
inline constexpr double kLiveRatio = 1.6;         // the bytes allocated
inline constexpr uint64_t kLiveFloor = 64u << 20;
inline constexpr uint32_t kNewNames = 4;          // kernels the variant never ran: more than this, and than a quarter of the kernels seen

struct Sketch {
  uint64_t units = 0, work = 0;   // at the end of the longest run
  int n = 0;                      // points
  uint64_t w[kPoints] = {}, live[kPoints] = {};   // threads launched so far; bytes the program has allocated, 0 not known
  std::array<uint64_t, 8> names{};
  bool holes = false;             // units nobody told the work of: no sketch
  bool has_name(uint64_t h) const { return (names[(h >> 6) & 7] >> (h & 63) & 1) && (names[(h >> 15) & 7] >> ((h >> 9) & 63) & 1); }
  void add_name(uint64_t h) {
    names[(h >> 6) & 7] |= uint64_t{1} << (h & 63);
    names[(h >> 15) & 7] |= uint64_t{1} << ((h >> 9) & 63);
  }
  bool empty() const { return units == 0; }
};
inline uint64_t threads(const uint32_t* grid, const uint32_t* block) { return uint64_t{grid[0]} * grid[1] * grid[2] * block[0] * block[1] * block[2]; }
inline uint64_t sat_add(uint64_t a, uint64_t b) { return a + b < a ? UINT64_MAX : a + b; }

// This run's sketch, and its comparison with a variant's.
class Watch {
 public:
  // A unit is about to run: its threads and its kernel's name (0: a graph). True at a point (the caller then gives the bytes allocated to at_point).
  bool unit(uint64_t work, uint64_t name) {
    ++s_.units;
    s_.work = sat_add(s_.work, work);
    if (name && name != last_) {
      last_ = name;
      if (!s_.has_name(name)) {
        s_.add_name(name);
        ++kinds_;
        if (lent_ && !lent_->has_name(name)) ++strange_;
      }
    }
    return s_.n < kPoints && s_.units == point_units(s_.n);
  }
  void at_point(uint64_t live) {
    if (s_.n >= kPoints) return;
    s_.w[s_.n] = s_.work;
    s_.live[s_.n] = live;
    ++s_.n;
  }
  void against(const Sketch* lent) {   // (kept by the caller; null: nothing to compare)
    lent_ = lent;
    strange_ = 0;
  }
  const Sketch& sketch() const { return s_; }
  void hole() { s_.holes = true; }
  // Why this run is not the variant's workload, "" while it may be. `point`: at_point was just called.
  const char* differs(bool point) const { return lent_ ? differs(*lent_, point, strange_, kinds_) : ""; }
  // The same for a variant that was not watched: every point so far. The names are asked of the whole set at once.
  const char* differs_from(const Sketch& v) const {
    if (v.empty()) return "sketch";
    for (int k = 0; k < std::min(s_.n, v.n); ++k)
      if (const char* why = apart(s_.w[k], v.w[k], s_.live[k], v.live[k]); *why) return why;
    uint32_t strange = 0, bits = 0;
    for (size_t i = 0; i < v.names.size(); ++i) {
      strange += static_cast<uint32_t>(__builtin_popcountll(s_.names[i] & ~v.names[i]));
      bits += static_cast<uint32_t>(__builtin_popcountll(s_.names[i]));
    }
    if (strange > 2 * kNewNames && strange * 4 > bits) return "kernels";
    return over(v) ? "work" : "";
  }

 private:
  static const char* apart(uint64_t w, uint64_t vw, uint64_t l, uint64_t vl) {
    const auto far = [](uint64_t a, uint64_t b, double r, uint64_t floor) {
      const uint64_t hi = std::max(a, b), lo = std::min(a, b);
      return hi - lo > floor && static_cast<double>(hi) > r * static_cast<double>(lo);
    };
    if (far(w, vw, kWorkRatio, kWorkFloor)) return "work";
    return l && vl && far(l, vl, kLiveRatio, kLiveFloor) ? "memory" : "";
  }
  bool over(const Sketch& v) const {   // already past what the variant had launched by its next point (its end, past its last point; unknown after its end)
    int k = 0;
    while (k < v.n && point_units(k) < s_.units) ++k;
    if (k >= v.n && s_.units > v.units) return false;
    const uint64_t b = k < v.n ? v.w[k] : v.work;
    return s_.work > b && s_.work - b > kWorkFloor && static_cast<double>(s_.work) > kWorkRatio * static_cast<double>(b);
  }
  const char* differs(const Sketch& v, bool point, uint32_t strange, uint32_t kinds) const {
    if (over(v)) return "work";
    if (strange > kNewNames && strange * 4 > kinds) return "kernels";
    if (!point || s_.n > v.n) return "";
    return apart(s_.w[s_.n - 1], v.w[s_.n - 1], s_.live[s_.n - 1], v.live[s_.n - 1]);
  }
  Sketch s_;
  const Sketch* lent_ = nullptr;
  uint64_t last_ = 0;
  uint32_t kinds_ = 0, strange_ = 0;
};
// A run of the variant's workload added to its sketch: the points it did not reach, the kernels. The points it has stay: many small changes in a row would else move it anywhere.
inline void extend(Sketch* v, const Sketch& s) {
  if (s.holes) return;
  if (v->empty()) {
    *v = s;
    return;
  }
  for (size_t i = 0; i < v->names.size(); ++i) v->names[i] |= s.names[i];
  for (; v->n < s.n; ++v->n) v->w[v->n] = s.w[v->n], v->live[v->n] = s.live[v->n];
  if (s.units > v->units) v->units = s.units, v->work = s.work;
}

// ---- the families, <hex>.route3k beside the table ---------------------------------------------------------------------------------------------------------
inline constexpr const char* kMagic = "pantheonsim-routekey 1";
inline constexpr size_t kVariants = 8, kMaxVariants = 256;
struct Variant {
  uint64_t family = 0, key = 0, seq = 0;   // key: its record's in the table; seq: a count, larger is later
  std::vector<uint16_t> args;
  Sketch s;
};
using Families = std::vector<Variant>;

inline std::string format(const Families& f) {
  std::string s = std::string(kMagic) + "\n";
  char b[128];
  const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
  for (const Variant& v : f) {
    std::snprintf(b, sizeof b, "V %016llx %016llx %llu %llu %llu %d", ull(v.family), ull(v.key), ull(v.seq), ull(v.s.units), ull(v.s.work), v.s.n);
    s += b;
    for (int k = 0; k < v.s.n; ++k) std::snprintf(b, sizeof b, " %llu %llu", ull(v.s.w[k]), ull(v.s.live[k])), s += b;
    for (uint64_t n : v.s.names) std::snprintf(b, sizeof b, " %llx", ull(n)), s += b;
    std::snprintf(b, sizeof b, " %zu", v.args.size());
    s += b;
    for (uint16_t a : v.args) std::snprintf(b, sizeof b, " %x", a), s += b;
    s += "\n";
  }
  return s;
}
// False, and nothing, when anything in it is not what format writes.
inline bool parse(const std::string& text, Families* out) {
  out->clear();
  const auto bad = [&] { return out->clear(), false; };
  size_t pos = text.find('\n');
  if (pos == std::string::npos || text.compare(0, pos, kMagic) != 0) return false;
  for (++pos; pos < text.size();) {
    size_t end = text.find('\n', pos);
    if (end == std::string::npos) return bad();   // (cut short)
    const std::string line = text.substr(pos, end - pos);
    pos = end + 1;
    if (line.compare(0, 2, "V ") != 0 || out->size() >= kMaxVariants) return bad();
    const char* p = line.c_str() + 2;
    bool ok = true;
    const auto num = [&](int base) -> uint64_t {
      while (*p == ' ') ++p;
      if (!((*p >= '0' && *p <= '9') || (base == 16 && *p >= 'a' && *p <= 'f'))) return ok = false, 0;
      char* e = nullptr;
      const uint64_t v = std::strtoull(p, &e, base);
      p = e;
      return v;
    };
    Variant v;
    v.family = num(16), v.key = num(16), v.seq = num(10), v.s.units = num(10), v.s.work = num(10);
    const uint64_t n = num(10);
    if (!ok || !v.family || !v.key || n > static_cast<uint64_t>(kPoints)) return bad();
    v.s.n = static_cast<int>(n);
    for (int k = 0; k < v.s.n; ++k) {
      v.s.w[k] = num(10), v.s.live[k] = num(10);
      if (k && v.s.w[k] < v.s.w[k - 1]) return bad();
    }
    for (uint64_t& m : v.s.names) m = num(16);
    const uint64_t na = num(10);
    if (!ok || na > kMaxArgs) return bad();
    for (uint64_t k = 0; k < na; ++k) v.args.push_back(static_cast<uint16_t>(num(16)));
    if (!ok || *p) return bad();
    std::sort(v.args.begin(), v.args.end());
    out->push_back(std::move(v));
  }
  return true;
}
inline Families read(const std::string& path) {
  Families f;
  std::string text;
  if (FILE* h = std::fopen(path.c_str(), "rb")) {
    char buf[8192];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, h)) > 0 && text.size() < (1u << 23)) text.append(buf, n);
    std::fclose(h);
  }
  parse(text, &f);
  return f;
}
inline bool write(const std::string& path, const Families& f) {
  const std::string tmp = path + ".tmp." + std::to_string(static_cast<long>(::getpid())), s = format(f);
  FILE* h = std::fopen(tmp.c_str(), "wb");
  if (!h) return false;
  const bool ok = std::fwrite(s.data(), 1, s.size(), h) == s.size();
  if (std::fclose(h) != 0 || !ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
    ::unlink(tmp.c_str());
    return false;
  }
  return true;
}
// The variant that lends its record, or null: of `family`, one `usable` says has a record; the most arguments alike, the latest among equals.
template <typename Usable>
const Variant* pick(const Families& f, uint64_t family, const std::vector<uint16_t>& args, Usable usable) {
  const Variant* best = nullptr;
  double score = -1;
  for (const Variant& v : f) {
    if (!family || v.family != family || !usable(v)) continue;
    const double a = alike(v.args, args);
    if (a > score || (a == score && best && v.seq > best->seq)) best = &v, score = a;
  }
  return best;
}
// This run in the families: the variant `key` made or brought up to date, the family kept to its kVariants latest, the file to kMaxVariants. What it returns are the exact keys that
// went: their records leave the table too, so that it does not grow with every workload ever run (it is read and written whole at each checkpoint).
inline std::vector<uint64_t> note(Families* f, uint64_t family, uint64_t key, const std::vector<uint16_t>& args, const Sketch& s, bool own) {
  std::vector<uint64_t> gone;
  if (!family || s.holes || s.empty()) return gone;
  uint64_t seq = 0;
  Variant* v = nullptr;
  for (Variant& q : *f) {
    seq = std::max(seq, q.seq);
    if (q.family == family && q.key == key) v = &q;
  }
  if (!v) {
    f->push_back({});
    v = &f->back();
    v->family = family;
    v->key = key;
  }
  v->seq = seq + 1;
  v->args = args;
  if (own && s.units >= v->s.units) v->s = s;   // (the record's own command line: what it does now is what it is)
  else extend(&v->s, s);
  const auto drop_oldest = [&](uint64_t of) {
    auto o = f->end();
    for (auto i = f->begin(); i != f->end(); ++i)
      if ((!of || i->family == of) && (o == f->end() || i->seq < o->seq)) o = i;
    gone.push_back(o->key);
    f->erase(o);
  };
  if (static_cast<size_t>(std::count_if(f->begin(), f->end(), [&](const Variant& q) { return q.family == family; })) > kVariants) drop_oldest(family);
  while (f->size() > kMaxVariants) drop_oldest(0);
  return gone;
}

// ---- prices of runs of different lengths ------------------------------------------------------------------------------------------------------------------
// Runs lent one record differ in length (another number of tokens): whole runs are compared only between runs of about as many units.
inline bool same_length(uint64_t a, uint64_t b) { return a == b || static_cast<double>(std::max(a, b)) <= 1.1 * static_cast<double>(std::min(a, b)); }

}  // namespace vgpu::hostgpu::r38rk
