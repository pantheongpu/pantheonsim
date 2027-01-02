// Round 27 part J (patch 0067, docs/route-r27.md section 4): the route table, what the router learned in earlier runs, on disk.
//
// One file per (simulated profile, card, driver, build): <dir>/<hex>.route, where <dir> is VGPU_HOST_GPU_ROUTE_DIR, else
// $XDG_CACHE_HOME/pantheonsim/route, else ~/.cache/pantheonsim/route; VGPU_HOST_GPU_ROUTE_DIR=off keeps nothing. In the file, one record per program
// (the signature: the kernels and shape classes of its first units, r27::Router::on_signature): the gate's price under each policy and the incumbent
// the run settled on. The file is advice, never code: it is versioned, a line that does not parse makes the whole file ignored, every number is
// checked (policies in range, prices finite and not negative), it is written to a temporary file and renamed (a reader sees the old file or the new
// one, never half of one), and the router still checks every choice while it runs.
#pragma once

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <algorithm>

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include "vgpu/host_gpu_r27_route.hpp"

namespace vgpu::hostgpu::r27 {

inline constexpr const char* kTableMagic = "pantheonsim-route 2";
inline constexpr size_t kTableMaxRecords = 4096;

// The directory, or "" when the table is off.
inline std::string table_dir(const char* env, const char* xdg, const char* home) {
  if (env && *env) return std::strcmp(env, "off") == 0 || std::strcmp(env, "0") == 0 ? std::string() : std::string(env);
  if (xdg && *xdg) return std::string(xdg) + "/pantheonsim/route";
  if (home && *home) return std::string(home) + "/.cache/pantheonsim/route";
  return {};
}

inline uint64_t hash_text(const std::string& s) {
  uint64_t h = 0xcbf29ce484222325ull;   // FNV-1a
  for (unsigned char c : s) h = (h ^ c) * 0x100000001b3ull;
  return h;
}

// A program's identity, the key of its record: its command line (NUL-separated, as /proc/self/cmdline), a --port value left out (a server's runner gets
// a new one each time), and the data files it holds open or mapped (`files`: path and size). The files are what tell apart the runs of a server's
// runner whose command line names no model (Ollama 0.21: `ollama runner --ollama-engine --port N` for every model, the model's blob opened later).
inline uint64_t program_key(const std::string& cmdline, std::vector<std::pair<std::string, uint64_t>> files) {
  std::string norm;
  bool skip = false;
  for (size_t i = 0; i < cmdline.size();) {
    const size_t e = cmdline.find('\0', i);
    const std::string tok = cmdline.substr(i, (e == std::string::npos ? cmdline.size() : e) - i);
    i = e == std::string::npos ? cmdline.size() : e + 1;
    if (skip) {
      skip = false;
      continue;
    }
    if (tok == "--port") {
      skip = true;
      continue;
    }
    if (tok.rfind("--port=", 0) == 0) continue;
    norm += tok;
    norm += '\n';
  }
  std::sort(files.begin(), files.end());
  files.erase(std::unique(files.begin(), files.end()), files.end());
  for (const auto& [path, size] : files) norm += "file " + path + " " + std::to_string(size) + "\n";
  return hash_text(norm) | 1;
}

// A path that counts as a program's data file: not a shared library, a device, a pipe or socket, a deleted or temporary file (the simulator's own
// scratch files, named per process).
inline bool data_file_path(const std::string& p) {
  if (p.empty() || p[0] != '/' || p.find(" (deleted)") != std::string::npos) return false;
  for (const char* pre : {"/dev/", "/proc/", "/sys/", "/tmp/", "/run/", "/memfd:"})
    if (p.rfind(pre, 0) == 0) return false;
  return p.find(".so") == std::string::npos && p.find("/.cache/pantheonsim/") == std::string::npos;
}

// The data files this process holds open or mapped, of at least `min_bytes` (a model's weights; not the small files every run opens).
inline std::vector<std::pair<std::string, uint64_t>> data_files(uint64_t min_bytes = 16u << 20) {
  std::vector<std::pair<std::string, uint64_t>> out;
  const auto take = [&](const std::string& path) {
    struct stat st{};
    if (!data_file_path(path) || ::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || static_cast<uint64_t>(st.st_size) < min_bytes) return;
    out.emplace_back(path, static_cast<uint64_t>(st.st_size));
  };
  if (DIR* d = ::opendir("/proc/self/fd")) {
    while (const dirent* e = ::readdir(d)) {
      if (e->d_name[0] == '.') continue;
      char link[4096];
      const std::string fd = std::string("/proc/self/fd/") + e->d_name;
      const ssize_t n = ::readlink(fd.c_str(), link, sizeof link - 1);
      if (n > 0) take(std::string(link, static_cast<size_t>(n)));
    }
    ::closedir(d);
  }
  if (FILE* f = std::fopen("/proc/self/maps", "r")) {
    char line[8192];
    while (std::fgets(line, sizeof line, f)) {
      const char* slash = std::strchr(line, '/');
      if (!slash) continue;
      std::string path(slash);
      while (!path.empty() && (path.back() == '\n' || path.back() == ' ')) path.pop_back();
      take(path);
    }
    std::fclose(f);
  }
  return out;
}

using Table = std::unordered_map<uint64_t, Learned>;

// Parses `text` (a whole file). False, and `out` empty, when anything in it is not a record this version wrote.
inline bool parse_table(const std::string& text, Table* out) {
  out->clear();
  size_t pos = text.find('\n');
  if (pos == std::string::npos || text.compare(0, pos, kTableMagic) != 0) return false;
  ++pos;
  while (pos < text.size()) {
    size_t end = text.find('\n', pos);
    if (end == std::string::npos) end = text.size();
    const std::string line = text.substr(pos, end - pos);
    pos = end + 1;
    if (line.empty()) continue;
    unsigned long long sig = 0;
    unsigned runs = 0;
    int steady = -2, prior = -2, n = 0;
    double gs[kPolicies];
    unsigned gn[kPolicies];
    if (std::sscanf(line.c_str(), "%llx %u %d %d %lf %u %lf %u %lf %u %lf %u%n", &sig, &runs, &steady, &prior, &gs[0], &gn[0], &gs[1], &gn[1], &gs[2], &gn[2], &gs[3], &gn[3], &n) != 12 ||
        static_cast<size_t>(n) != line.size()) {
      out->clear();
      return false;
    }
    if (steady < -1 || steady >= kPolicies || prior < -1 || prior >= kPolicies) {
      out->clear();
      return false;
    }
    Learned l;
    l.runs = runs;
    l.steady = steady;
    l.prior = prior;
    for (int p = 0; p < kPolicies; ++p) {
      if (!std::isfinite(gs[p]) || gs[p] < 0 || (gn[p] == 0) != (gs[p] == 0)) {
        out->clear();
        return false;
      }
      l.gate_s[p] = gs[p];
      l.gate_n[p] = gn[p];
    }
    if (out->size() >= kTableMaxRecords) break;
    (*out)[sig] = l;
  }
  return true;
}

inline std::string format_table(const Table& t) {
  std::string s = std::string(kTableMagic) + "\n";
  char buf[256];
  for (const auto& [sig, l] : t) {
    std::snprintf(buf, sizeof buf, "%016llx %u %d %d %.9g %u %.9g %u %.9g %u %.9g %u\n", static_cast<unsigned long long>(sig), l.runs, l.steady, l.prior, l.gate_s[0], l.gate_n[0],
                  l.gate_s[1], l.gate_n[1], l.gate_s[2], l.gate_n[2], l.gate_s[3], l.gate_n[3]);
    s += buf;
  }
  return s;
}

// The file's records; empty when it is missing, unreadable or not this version's (then it is overwritten by the next write).
inline Table read_table(const std::string& path) {
  Table t;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return t;
  std::string text;
  char buf[4096];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof buf, f)) > 0 && text.size() < (1u << 22)) text.append(buf, n);
  std::fclose(f);
  if (!parse_table(text, &t)) t.clear();
  return t;
}

inline bool make_dirs(const std::string& dir) {
  for (size_t i = 1; i <= dir.size(); ++i)
    if (i == dir.size() || dir[i] == '/') {
      const std::string part = dir.substr(0, i);
      if (::mkdir(part.c_str(), 0755) != 0 && errno != EEXIST) return false;
    }
  return true;
}

// Writes the whole table: a temporary file in the same directory, then rename (atomic on one file system).
inline bool write_table(const std::string& dir, const std::string& path, const Table& t) {
  if (!make_dirs(dir)) return false;
  const std::string tmp = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) return false;
  const std::string s = format_table(t);
  const bool ok = std::fwrite(s.data(), 1, s.size(), f) == s.size();
  if (std::fclose(f) != 0 || !ok) {
    ::unlink(tmp.c_str());
    return false;
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    ::unlink(tmp.c_str());
    return false;
  }
  return true;
}

}  // namespace vgpu::hostgpu::r27
