// Round 34 part F (patch 0132, docs/secondrun-r34.md): VGPU_HOST_GPU_SECONDRUN, the driver's finalizations of a run finished in a helper after it.
// Off unless set (read through r28_env; not in 0090's list).
//
// Why: on sm_100 and later a CUDA 13 cubin carries Mercury sections, and the driver finalizes the code it loads from them, writing the result to
// its compute cache (CUDA_CACHE_PATH, beside the history: patch 0035). One process finalizes only about 112 MiB [inferred, driver 620.70.10: a
// stand-alone loader of mini-h2048's 27 images wrote 115.2 MB and then refused an image that would have made it about 118 MB; a second process
// wrote 95.4 MB and refused a 22.8 MB one]; every later image that does not fit loads at once, unfinalized and uncached. So under ALL+BIGCARD on
// the RTX PRO 6000 run 2 pays the finalizations run 1 left (12.7 s on mini-h2048, docs/wmapdef-r33.md section 3), and a fresh process gets a
// fresh budget (one process per image finalized all 27). No context, unload, cache size or driver variable changed the budget.
//
// What it does: a module load of a Mercury cubin that returns fast for its size (not_finalized) is noted (its bytes, unless the history already
// marks its hash done; one the driver finalized in the run is marked done at exit). At exit the noted images are written to
// <history>/secondrun/q/<hash>.img and, if no helper holds <history>/secondrun/lock,
// a detached helper is started: `vgpu __turbo-secondrun` (the CLI beside the shim directory), at nice 19, SCHED_IDLE and idle I/O priority, with
// a time cap. It loads the queued images into the driver in processes of their own (at most kChunkBytes each, under the budget), so the driver
// finalizes and caches them; then marks each hash done (<history>/secondrun/done/<hash>) and removes it from the queue. Only with turbo's own
// driver cache (CUDA_CACHE_PATH not set by the user). The program's own work and the card's bits do not change: the helper only fills the
// driver's cache, which the driver keys by the image's bytes.
// Round 34 part K: the card cuBLAS's own kernels. The real cuBLAS (patch 0061, in the driver's namespace) loads its kernels through its static
// runtime, which turbo does not see, and those take the same budget: after the helper, mini-h2048's run 2 still finalized 7 of them (about 8 s).
// So every product shape the card's cuBLAS is given (cublasGemmEx and its batched forms: LibGemm, the math mode, the library directory and the
// workspace size) is noted once (unless the history marks it done) and written at exit to <history>/secondrun/lq/<hash>.txt; the helper replays
// the queued shapes, LibShape by LibShape, in a process of its own (`vgpu __turbo-secondrun-lib`: the same libraries dlopened from the same
// directory, the same workspace and pointer mode, zeroed scratch operands laid out as lib_warm_one lays them), so the driver finalizes and caches
// the kernels the library picks for them. The results are thrown away; the program's own calls are not changed.
// Pure parts (switch, the fast-load rule, the ELF section test, the chunks, the hash, the shape lines) are unit-tested (tests/unit/test_turbo_secondrun_r34.cpp);
// the helper's side is in helper_main (no simulator, the real driver by dlopen).
#pragma once

#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <sched.h>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/syscall.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "vgpu/host_gpu_r28_defaults.hpp"

namespace vgpu::hostgpu::r34sr {

inline bool on_value(const char* v) { return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0; }
inline bool on(const char* (*get)(const char*)) { return on_value(r28_env_with("VGPU_HOST_GPU_SECONDRUN", get)); }
inline bool on() { return on_value(r28_env("VGPU_HOST_GPU_SECONDRUN")); }

// The helper's time cap in seconds (VGPU_HOST_GPU_SECONDRUN_CAP_S, default 600): it stops (the child it waits for killed) and leaves the rest queued.
inline double cap_s(const char* v) {
  if (!v || !*v) return 600;
  char* end = nullptr;
  const double s = std::strtod(v, &end);
  return end != v && s > 0 ? s : 600;
}

// A load the driver did not finalize: under kFixedS + kSPerMiB per MiB. [measured, RTX PRO 6000, driver 620.70.10, the 27 images of mini-h2048:
// finalizing costs 0.08-0.14 s/MiB (76 KB in 0.006 s, 41 MB in 5.3 s); a cache hit or a refused image 0.005-0.007 s/MiB (41 MB in 0.22-0.30 s), the
// smallest 0.001 s.] A cache hit is noted too (it cannot be told apart from a refusal); the helper loads it once as a hit and marks it done.
inline constexpr double kFixedS = 0.002, kSPerMiB = 0.03;
inline bool not_finalized(size_t bytes, double s) { return s < kFixedS + kSPerMiB * (static_cast<double>(bytes) / (1 << 20)); }

// Whether an ELF64 image has a Mercury section (.nv.capmerc.* or .nv.merc.*): the images the driver finalizes. A malformed image: false.
inline bool has_mercury(const void* p, size_t n) {
  const auto* b = static_cast<const uint8_t*>(p);
  if (n < 64 || std::memcmp(b, "\x7f" "ELF", 4) != 0 || b[4] != 2 || b[5] != 1) return false;
  const auto rd = [&](size_t off, size_t w) -> uint64_t { uint64_t v = 0; if (off + w <= n) std::memcpy(&v, b + off, w); return v; };
  const uint64_t shoff = rd(0x28, 8), shentsize = rd(0x3a, 2), shnum = rd(0x3c, 2), shstrndx = rd(0x3e, 2);
  if (shentsize < 64 || shnum == 0 || shstrndx >= shnum || shoff > n || shnum * shentsize > n - shoff) return false;
  const uint64_t str_off = rd(shoff + shstrndx * shentsize + 0x18, 8), str_size = rd(shoff + shstrndx * shentsize + 0x20, 8);
  if (str_off > n || str_size > n - str_off) return false;
  for (uint64_t i = 0; i < shnum; ++i) {
    const uint64_t name = rd(shoff + i * shentsize, 4);
    if (name >= str_size) continue;
    const char* s = reinterpret_cast<const char*>(b + str_off + name);
    const size_t room = str_size - name;
    if ((room > 12 && std::strncmp(s, ".nv.capmerc.", 12) == 0) || (room > 9 && std::strncmp(s, ".nv.merc.", 9) == 0)) return true;
  }
  return false;
}

// The image's name in the queue and the done marks: 64-bit FNV-1a over 8-byte words (and the tail's bytes), with the length, as 16 hex digits.
inline std::string hash_text(const void* p, size_t n) {
  const auto* b = static_cast<const uint8_t*>(p);
  uint64_t h = 1469598103934665603ull ^ n;
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, b + i, 8);
    h = (h ^ w) * 1099511628211ull;
  }
  for (; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  char t[17];
  std::snprintf(t, sizeof t, "%016llx", static_cast<unsigned long long>(h));
  return t;
}

// The helper's processes: images in the given order, a new process when the next would take one past kChunkBytes (under the budget with room for
// the finalized code being a little larger than the image); an image larger than that alone. Returns the index ranges [first, last).
inline constexpr size_t kChunkBytes = 96ull << 20;
inline std::vector<std::pair<size_t, size_t>> chunks(const std::vector<size_t>& sizes, size_t cap = kChunkBytes) {
  std::vector<std::pair<size_t, size_t>> out;
  size_t first = 0, sum = 0;
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (i > first && sum + sizes[i] > cap) {
      out.push_back({first, i});
      first = i;
      sum = 0;
    }
    sum += sizes[i];
  }
  if (first < sizes.size()) out.push_back({first, sizes.size()});
  return out;
}

inline bool exists(const std::string& p) { struct stat st; return ::stat(p.c_str(), &st) == 0; }
inline bool mkdir1(const std::string& p) { return ::mkdir(p.c_str(), 0755) == 0 || errno == EEXIST; }

// Writes a file whole (a temporary name, then renamed): true when it is there.
inline bool write_file(const std::string& path, const void* p, size_t n) {
  const std::string tmp = path + ".tmp" + std::to_string(::getpid());
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) return false;
  const bool ok = std::fwrite(p, 1, n, f) == n;
  if (std::fclose(f) != 0 || !ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
    ::unlink(tmp.c_str());
    return false;
  }
  return true;
}

// The queued images (q/<hash>.img), smallest name first.
inline std::vector<std::string> queued(const std::string& dir) {
  std::vector<std::string> v;
  if (DIR* d = ::opendir((dir + "/q").c_str())) {
    while (dirent* e = ::readdir(d)) {
      const std::string s = e->d_name;
      if (s.size() == 20 && s.compare(16, 4, ".img") == 0) v.push_back(s.substr(0, 16));
    }
    ::closedir(d);
  }
  std::sort(v.begin(), v.end());
  return v;
}

// ---- the card library's product shapes (round 34 part K) ------------------------------------------------------------------------------------------
// One product as the card's cuBLAS is called with it (vgpu/host_gpu_r26_libs.hpp's LibGemm without its addresses; nptr: pointer-batched, the
// number of entries), with the handle's math mode. kLibChunk shapes per replay process at most.
struct LibShape {
  int32_t math = 0, ta = 0, tb = 0;
  int64_t m = 0, n = 0, k = 0;
  int32_t atype = -1, btype = -1, ctype = -1, compute = 0, algo = -1;
  int64_t lda = 0, ldb = 0, ldc = 0, sa = 0, sb = 0, sc = 0;
  int32_t batch = 1, nptr = 0;
};
inline constexpr size_t kLibChunk = 64;

// The record line: "L1 math ta tb m n k atype btype ctype compute algo lda ldb ldc sa sb sc batch nptr".
inline std::string lib_format(const LibShape& g) {
  char b[512];
  std::snprintf(b, sizeof b, "L1 %d %d %d %lld %lld %lld %d %d %d %d %d %lld %lld %lld %lld %lld %lld %d %d", g.math, g.ta, g.tb, static_cast<long long>(g.m),
                static_cast<long long>(g.n), static_cast<long long>(g.k), g.atype, g.btype, g.ctype, g.compute, g.algo, static_cast<long long>(g.lda),
                static_cast<long long>(g.ldb), static_cast<long long>(g.ldc), static_cast<long long>(g.sa), static_cast<long long>(g.sb),
                static_cast<long long>(g.sc), g.batch, g.nptr);
  return b;
}
inline bool lib_parse(const std::string& line, LibShape* out) {
  LibShape g;
  long long m, n, k, lda, ldb, ldc, sa, sb, sc;
  int used = 0;
  if (std::sscanf(line.c_str(), "L1 %d %d %d %lld %lld %lld %d %d %d %d %d %lld %lld %lld %lld %lld %lld %d %d%n", &g.math, &g.ta, &g.tb, &m, &n, &k, &g.atype,
                  &g.btype, &g.ctype, &g.compute, &g.algo, &lda, &ldb, &ldc, &sa, &sb, &sc, &g.batch, &g.nptr, &used) != 19 ||
      static_cast<size_t>(used) != line.size())
    return false;
  g.m = m, g.n = n, g.k = k, g.lda = lda, g.ldb = ldb, g.ldc = ldc, g.sa = sa, g.sb = sb, g.sc = sc;
  if (g.m <= 0 || g.n <= 0 || g.k <= 0 || g.lda <= 0 || g.ldb <= 0 || g.ldc <= 0 || g.batch < 1 || g.nptr < 0 || g.sa < 0 || g.sb < 0 || g.sc < 0) return false;
  *out = g;
  return true;
}
inline size_t lib_elem(int32_t t) {   // (cudaDataType: as lib_elem_bytes)
  switch (t) {
    case 0: case 10: return 4;
    case 1: return 8;
    case 2: case 14: return 2;
    case 3: case 28: case 29: return 1;
    default: return 0;
  }
}
// The scratch of one replay and its operands' offsets: A, B, C as lib_warm_one lays them out, each at a 256-byte boundary.
struct LibScratch {
  uint64_t a = 0, b = 0, c = 0, ptrs = 0, bytes = 0;
};
inline LibScratch lib_scratch(const LibShape& g) {
  const auto up = [](uint64_t v) { return (v + 255) & ~uint64_t{255}; };
  const uint64_t nb = g.nptr || g.batch <= 1 ? 0 : static_cast<uint64_t>(g.batch - 1);
  const uint64_t ab = static_cast<uint64_t>(g.lda) * static_cast<uint64_t>(g.ta ? g.m : g.k) * lib_elem(g.atype) + nb * lib_elem(g.atype) * static_cast<uint64_t>(g.sa);
  const uint64_t bb = static_cast<uint64_t>(g.ldb) * static_cast<uint64_t>(g.tb ? g.k : g.n) * lib_elem(g.btype) + nb * lib_elem(g.btype) * static_cast<uint64_t>(g.sb);
  const uint64_t cb = static_cast<uint64_t>(g.ldc) * static_cast<uint64_t>(g.n) * lib_elem(g.ctype) + nb * lib_elem(g.ctype) * static_cast<uint64_t>(g.sc);
  LibScratch s;
  s.b = up(ab);
  s.c = s.b + up(bb);
  s.ptrs = s.c + up(cb);
  s.bytes = s.ptrs + 3 * 8 * static_cast<uint64_t>(g.nptr);
  return s;
}
// The record of a shape (the file q's content): the library directory, the workspace bytes, the line. Its name: hash_text of that text.
inline std::string lib_record(const std::string& lib_dir, uint64_t ws, const LibShape& g) {
  return lib_dir + "\n" + std::to_string(ws) + "\n" + lib_format(g) + "\n";
}
inline bool lib_record_parse(const std::string& text, std::string* lib_dir, uint64_t* ws, LibShape* g) {
  const size_t a = text.find('\n'), b = a == std::string::npos ? a : text.find('\n', a + 1);
  if (b == std::string::npos || a == 0) return false;
  *lib_dir = text.substr(0, a);
  char* end = nullptr;
  const std::string w = text.substr(a + 1, b - a - 1);
  *ws = std::strtoull(w.c_str(), &end, 10);
  if (w.empty() || *end) return false;
  std::string line = text.substr(b + 1);
  while (!line.empty() && line.back() == '\n') line.pop_back();
  return lib_parse(line, g);
}
// The queued shapes (lq/<hash>.txt), smallest name first.
inline std::vector<std::string> lib_queued(const std::string& dir) {
  std::vector<std::string> v;
  if (DIR* d = ::opendir((dir + "/lq").c_str())) {
    while (dirent* e = ::readdir(d)) {
      const std::string s = e->d_name;
      if (s.size() == 20 && s.compare(16, 4, ".txt") == 0) v.push_back(s.substr(0, 16));
    }
    ::closedir(d);
  }
  std::sort(v.begin(), v.end());
  return v;
}
inline std::string read_text(const std::string& path) {
  std::string t;
  if (FILE* f = std::fopen(path.c_str(), "rb")) {
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) t.append(buf, n);
    std::fclose(f);
  }
  return t;
}

// ---- the runtime's side (host_gpu.cpp: note at each module load, finish at exit) ---------------------------------------------------------------
struct Noted {
  std::string hash;
  std::string bytes;
};
struct Stats {
  uint64_t mercury = 0;   // Mercury cubins loaded
  uint64_t noted = 0;     // of those, loaded fast for their size and not marked done: kept for the queue
  uint64_t already = 0;   // fast, but the history marks the hash done (the driver's cache has it)
  uint64_t finalized = 0; // loaded slowly: the driver finalized it here (marked done at exit)
  uint64_t queued = 0;    // written to the queue at exit
  double note_s = 0, write_s = 0;
  double noted_mib = 0;
  uint64_t lib_shapes = 0, lib_already = 0, lib_queued = 0;   // (round 34 part K) card cuBLAS shapes met, of those marked done, written to lq
  double lib_note_s = 0;
  const char* helper = "none";   // none | started | busy (another helper holds the lock) | no_cli | fork_failed | no_dir
  double spawn_s = 0;   // (round 35 part F) the helper's start, as the exiting program pays it
};
// (round 34 part K) the shapes met in this process: their records, new ones only (`seen` holds every hash met).
struct LibNotes {
  std::vector<std::string> seen;
  std::vector<std::pair<std::string, std::string>> recs;   // hash, record
};

// At a card module load that returned 0 (`dir`: <history>/secondrun, empty when the switch is off or the cache is not turbo's own).
inline void note(const std::string& dir, const void* p, size_t n, double load_s, Stats& st, std::vector<Noted>& out) {
  if (dir.empty() || !p || n == 0) return;
  const auto t0 = std::chrono::steady_clock::now();
  if (has_mercury(p, n)) {
    ++st.mercury;
    std::string h = hash_text(p, n);
    if (exists(dir + "/done/" + h)) ++st.already;
    else if (not_finalized(n, load_s)) {
      ++st.noted;
      st.noted_mib += static_cast<double>(n) / (1 << 20);
      out.push_back({std::move(h), std::string(static_cast<const char*>(p), n)});
    } else {   // (finalized here, so in the driver's cache: marked done at exit, so that the next run does not queue it as a fast load)
      ++st.finalized;
      out.push_back({std::move(h), std::string()});
    }
  }
  st.note_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// At a card cuBLAS call (round 34 part K; `dir` empty: off). A shape met before in the process costs one lookup in a short sorted list.
inline void note_lib(const std::string& dir, const std::string& lib_dir, uint64_t ws, const LibShape& g, Stats& st, LibNotes& ln) {
  if (dir.empty()) return;
  const auto t0 = std::chrono::steady_clock::now();
  std::string rec = lib_record(lib_dir, ws, g);
  std::string h = hash_text(rec.data(), rec.size());
  const auto it = std::lower_bound(ln.seen.begin(), ln.seen.end(), h);
  if (it == ln.seen.end() || *it != h) {
    ln.seen.insert(it, h);
    ++st.lib_shapes;
    if (exists(dir + "/done/L" + h)) ++st.lib_already;
    else ln.recs.push_back({std::move(h), std::move(rec)});
  }
  st.lib_note_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// The CLI that belongs to the library file `so` (empty: none): <dir>/shim/lib*.so -> <dir>/vgpu or <dir>/bin/vgpu. In a build tree shim/ holds links to the
// libraries in <dir> itself, so the path as it was loaded is asked first, then the file it leads to, each for its own directory too.
inline std::string cli_beside(const std::string& so) {
  if (so.find('/') == std::string::npos) return {};   // (a bare name: realpath would look in the program's current directory)
  std::vector<std::string> paths = {so};
  if (char* r = ::realpath(so.c_str(), nullptr)) paths.push_back(r), std::free(r);
  for (const std::string& p : paths) {
    const size_t slash = p.find_last_of('/');
    const std::string dir = p.substr(0, slash);
    for (const std::string& c : {dir + "/../vgpu", dir + "/../bin/vgpu", dir + "/vgpu", dir + "/bin/vgpu"}) {
      struct stat st {};
      if (::stat(c.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || ::access(c.c_str(), X_OK) != 0) continue;
      char* r = ::realpath(c.c_str(), nullptr);
      const std::string out = r ? r : c;
      std::free(r);
      return out;
    }
  }
  return {};
}
// The CLI of the library this code was loaded from; VGPU_HOST_GPU_SECONDRUN_CLI wins.
inline std::string cli_path() {
  if (const char* v = std::getenv("VGPU_HOST_GPU_SECONDRUN_CLI"); v && *v) return v;
  Dl_info info{};
  if (!::dladdr(reinterpret_cast<void*>(&cli_path), &info) || !info.dli_fname) return {};
  return cli_beside(info.dli_fname);
}

// At exit: the noted images to the queue, then the helper (detached, low priority, one per history: the lock) when the queue is not empty.
inline void finish(const std::string& dir, const std::string& cache, const std::string& driver_lib, int device, std::vector<Noted>& noted, Stats& st,
                   LibNotes* libs = nullptr) {
  if (dir.empty()) return;
  const auto t0 = std::chrono::steady_clock::now();
  if (!mkdir1(dir) || !mkdir1(dir + "/q") || !mkdir1(dir + "/done") || !mkdir1(dir + "/lq")) { st.helper = "no_dir"; return; }
  if (libs) {   // (round 34 part K: the card cuBLAS's new shapes)
    for (const auto& [h, rec] : libs->recs) {
      const std::string path = dir + "/lq/" + h + ".txt";
      if (exists(path) || write_file(path, rec.data(), rec.size())) ++st.lib_queued;
    }
    libs->recs.clear();
  }
  for (const Noted& x : noted) {
    if (x.bytes.empty()) {   // (finalized in the run)
      if (FILE* f = std::fopen((dir + "/done/" + x.hash).c_str(), "w")) std::fclose(f);
      continue;
    }
    const std::string path = dir + "/q/" + x.hash + ".img";
    if (exists(path) || write_file(path, x.bytes.data(), x.bytes.size())) ++st.queued;
  }
  noted.clear();
  st.write_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (queued(dir).empty() && lib_queued(dir).empty()) return;
  const std::string cli = cli_path();
  if (cli.empty()) { st.helper = "no_cli"; return; }
  const int lock = ::open((dir + "/lock").c_str(), O_RDWR | O_CREAT, 0644);   // (inherited by the helper: the lock is its until it exits)
  if (lock < 0) { st.helper = "no_dir"; return; }
  if (::flock(lock, LOCK_EX | LOCK_NB) != 0) { ::close(lock); st.helper = "busy"; return; }
  // Everything the children use is made before fork (the process has threads: between fork and exec only system calls).
  std::vector<std::string> args = {cli, "__turbo-secondrun", driver_lib, std::to_string(device), dir, std::to_string(cap_s(std::getenv("VGPU_HOST_GPU_SECONDRUN_CAP_S")))};
  std::vector<std::string> env = {"CUDA_CACHE_PATH=" + cache};
  for (const char* k : {"HOME", "PATH", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUDA_CACHE_MAXSIZE"})
    if (const char* v = std::getenv(k)) env.push_back(std::string(k) + "=" + v);
  std::vector<char*> argv, envp;
  for (std::string& s : args) argv.push_back(s.data());
  for (std::string& s : env) envp.push_back(s.data());
  argv.push_back(nullptr);
  envp.push_back(nullptr);
  const int null_fd = ::open("/dev/null", O_RDWR);
  const auto ts0 = std::chrono::steady_clock::now();
  // (round 35 part F) posix_spawn, not fork: glibc's spawn is a vfork-style clone that shares the address space until exec, where fork copied the
  // page tables of the whole program (torch, the driver's mappings, the simulator's memory) twice, for the child and the grandchild: on the A10G
  // mini-B's exit took about 0.9 s more with a helper started (docs/secondrun-r35.md). The spawned helper is the program's child: the program is
  // exiting, so it is reparented at once and never waited for; it starts a session of its own and lowers its own priorities (lower_priority).
  bool spawned = false;
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34))
  {
    posix_spawn_file_actions_t fa;
    posix_spawnattr_t at;
    if (::posix_spawn_file_actions_init(&fa) == 0) {
      if (::posix_spawnattr_init(&at) == 0) {
        sigset_t none;
        sigemptyset(&none);
        bool ok = ::posix_spawnattr_setflags(&at, POSIX_SPAWN_SETSID | POSIX_SPAWN_SETSIGMASK) == 0 && ::posix_spawnattr_setsigmask(&at, &none) == 0;
        if (null_fd >= 0)
          for (int fd : {0, 1, 2}) ok = ok && ::posix_spawn_file_actions_adddup2(&fa, null_fd, fd) == 0;
        ok = ok && ::posix_spawn_file_actions_adddup2(&fa, lock, 3) == 0 && ::posix_spawn_file_actions_addclosefrom_np(&fa, 4) == 0;
        pid_t pid = 0;
        if (ok && ::posix_spawn(&pid, argv[0], &fa, &at, argv.data(), envp.data()) == 0) spawned = true, st.helper = "started";
        ::posix_spawnattr_destroy(&at);
      }
      ::posix_spawn_file_actions_destroy(&fa);
    }
  }
#endif
  if (!spawned) {   // (no glibc 2.34 spawn, or it failed: round 34's double fork)
    const pid_t pid = ::fork();
    if (pid == 0) {
      if (::fork() != 0) ::_exit(0);   // (the helper is the grandchild: init reaps it, the program never waits for it)
      ::setsid();
      ::setpriority(PRIO_PROCESS, 0, 19);
      sched_param sp{};
      ::sched_setscheduler(0, SCHED_IDLE, &sp);
      ::syscall(SYS_ioprio_set, 1 /* IOPRIO_WHO_PROCESS */, 0, 3 << 13 /* IOPRIO_CLASS_IDLE */);
      if (null_fd >= 0) { ::dup2(null_fd, 0); ::dup2(null_fd, 1); ::dup2(null_fd, 2); }
      ::dup2(lock, 3);
#ifdef SYS_close_range
      if (::syscall(SYS_close_range, 4u, ~0u, 0u) != 0)   // (none of the program's descriptors, the driver's included, reaches the helper)
#endif
        for (int fd = 4; fd < 65536; ++fd) ::close(fd);
      ::execve(argv[0], argv.data(), envp.data());
      ::_exit(127);
    }
    if (pid > 0) {
      int status = 0;
      ::waitpid(pid, &status, 0);
      st.helper = "started";
    } else st.helper = "fork_failed";
  }
  st.spawn_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
  if (null_fd >= 0) ::close(null_fd);
  ::close(lock);
}

inline void print(const Stats& st) {
  std::fprintf(stderr, "host_gpu_secondrun: on=1 mercury=%llu finalized=%llu noted=%llu already=%llu queued=%llu noted_mib=%.1f note_s=%.6f write_s=%.6f "
               "lib_shapes=%llu lib_already=%llu lib_queued=%llu lib_note_s=%.6f helper=%s spawn_s=%.6f\n",
               static_cast<unsigned long long>(st.mercury), static_cast<unsigned long long>(st.finalized), static_cast<unsigned long long>(st.noted), static_cast<unsigned long long>(st.already),
               static_cast<unsigned long long>(st.queued), st.noted_mib, st.note_s, st.write_s, static_cast<unsigned long long>(st.lib_shapes),
               static_cast<unsigned long long>(st.lib_already), static_cast<unsigned long long>(st.lib_queued), st.lib_note_s, st.helper, st.spawn_s);
}

// ---- the helper (vgpu __turbo-secondrun ...; the CLI dispatches here) -------------------------------------------------------------------------
//   vgpu __turbo-secondrun <driver library> <device> <secondrun dir> <cap s>      the queue, a process per chunk, done marks
//   vgpu __turbo-secondrun-load <driver library> <device> <image>...              one process: load each image (and unload it)
inline int load_main(const std::vector<std::string>& a) {
  if (a.size() < 4) return 2;
  void* lib = ::dlopen(a[1].c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!lib) return 3;
  using Init = int (*)(unsigned);
  using DevGet = int (*)(int*, int);
  using Retain = int (*)(void**, int);
  using SetCur = int (*)(void*);
  using Load = int (*)(void**, const void*);
  using Unload = int (*)(void*);
  const auto init = reinterpret_cast<Init>(::dlsym(lib, "cuInit"));
  const auto devget = reinterpret_cast<DevGet>(::dlsym(lib, "cuDeviceGet"));
  const auto retain = reinterpret_cast<Retain>(::dlsym(lib, "cuDevicePrimaryCtxRetain"));
  const auto setcur = reinterpret_cast<SetCur>(::dlsym(lib, "cuCtxSetCurrent"));
  const auto load = reinterpret_cast<Load>(::dlsym(lib, "cuModuleLoadData"));
  const auto unload = reinterpret_cast<Unload>(::dlsym(lib, "cuModuleUnload"));
  int dev = 0;
  void* ctx = nullptr;
  if (!init || !devget || !retain || !setcur || !load || !unload || init(0) || devget(&dev, std::atoi(a[2].c_str())) || retain(&ctx, dev) || setcur(ctx)) return 4;
  int bad = 0;
  for (size_t i = 3; i < a.size(); ++i) {
    FILE* f = std::fopen(a[i].c_str(), "rb");
    if (!f) { ++bad; continue; }
    std::vector<char> b;
    char buf[1 << 16];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) b.insert(b.end(), buf, buf + n);
    std::fclose(f);
    void* m = nullptr;
    if (load(&m, b.data()) == 0) unload(m);
    else ++bad;
  }
  return bad ? 5 : 0;
}

// (round 34 part K) vgpu __turbo-secondrun-lib <driver library> <device> <record>...: one process replays each queued shape once on the card's cuBLAS
// (dlopened from the record's directory, as the runtime loads it: libcublasLt then libcublas, .13 then .12), with the runtime's workspace size,
// pointer mode host, the shape's math mode, alpha 1 and beta 0 on zeroed scratch. Records of another directory than the first are skipped.
inline int lib_main(const std::vector<std::string>& a) {
  if (a.size() < 4) return 2;
  void* drv = ::dlopen(a[1].c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (!drv) return 3;
  using Init = int (*)(unsigned);
  using DevGet = int (*)(int*, int);
  using Retain = int (*)(void**, int);
  using SetCur = int (*)(void*);
  using Alloc = int (*)(uint64_t*, size_t);
  using Free = int (*)(uint64_t);
  using Memset = int (*)(uint64_t, unsigned char, size_t);
  using HtoD = int (*)(uint64_t, const void*, size_t);
  using Sync = int (*)();
  const auto init = reinterpret_cast<Init>(::dlsym(drv, "cuInit"));
  const auto devget = reinterpret_cast<DevGet>(::dlsym(drv, "cuDeviceGet"));
  const auto retain = reinterpret_cast<Retain>(::dlsym(drv, "cuDevicePrimaryCtxRetain"));
  const auto setcur = reinterpret_cast<SetCur>(::dlsym(drv, "cuCtxSetCurrent"));
  const auto alloc = reinterpret_cast<Alloc>(::dlsym(drv, "cuMemAlloc_v2"));
  const auto mfree = reinterpret_cast<Free>(::dlsym(drv, "cuMemFree_v2"));
  const auto mset = reinterpret_cast<Memset>(::dlsym(drv, "cuMemsetD8_v2"));
  const auto htod = reinterpret_cast<HtoD>(::dlsym(drv, "cuMemcpyHtoD_v2"));
  const auto sync = reinterpret_cast<Sync>(::dlsym(drv, "cuCtxSynchronize"));
  int dev = 0;
  void* ctx = nullptr;
  if (!init || !devget || !retain || !setcur || !alloc || !mfree || !mset || !htod || !sync || init(0) || devget(&dev, std::atoi(a[2].c_str())) ||
      retain(&ctx, dev) || setcur(ctx))
    return 4;
  std::string dir;
  uint64_t ws_bytes = 0;
  void* hbl = nullptr;
  using Create = int (*)(void**);
  using SetMath = int (*)(void*, int);
  using SetPtr = int (*)(void*, int);
  using SetWs = int (*)(void*, void*, size_t);
  using Gemm = int (*)(void*, int, int, int, int, int, const void*, const void*, int, int, const void*, int, int, const void*, void*, int, int, int, int);
  using GemmS = int (*)(void*, int, int, int, int, int, const void*, const void*, int, int, long long, const void*, int, int, long long, const void*, void*, int,
                        int, long long, int, int, int);
  using GemmB = int (*)(void*, int, int, int, int, int, const void*, const void* const*, int, int, const void* const*, int, int, const void*, void* const*, int,
                        int, int, int, int);
  Create create = nullptr;
  SetMath set_math = nullptr;
  SetPtr set_ptr = nullptr;
  SetWs set_ws = nullptr;
  Gemm gemm = nullptr;
  GemmS gemm_s = nullptr;
  GemmB gemm_b = nullptr;
  void* h = nullptr;
  uint64_t ws = 0;
  int bad = 0, math = -1;
  for (size_t i = 3; i < a.size(); ++i) {
    std::string rdir;
    uint64_t rws = 0;
    LibShape g;
    if (!lib_record_parse(read_text(a[i]), &rdir, &rws, &g)) { ++bad; continue; }
    if (!hbl) {   // (the first record names the libraries and the workspace)
      for (const char* ver : {"13", "12"}) {
        const std::string lt = rdir + "/libcublasLt.so." + ver, bl = rdir + "/libcublas.so." + ver;
        if (::access(lt.c_str(), R_OK) || ::access(bl.c_str(), R_OK)) continue;
        if (::dlopen(lt.c_str(), RTLD_NOW | RTLD_GLOBAL) && (hbl = ::dlopen(bl.c_str(), RTLD_NOW | RTLD_GLOBAL))) break;
      }
      if (!hbl) return 5;
      create = reinterpret_cast<Create>(::dlsym(hbl, "cublasCreate_v2"));
      set_math = reinterpret_cast<SetMath>(::dlsym(hbl, "cublasSetMathMode"));
      set_ptr = reinterpret_cast<SetPtr>(::dlsym(hbl, "cublasSetPointerMode_v2"));
      set_ws = reinterpret_cast<SetWs>(::dlsym(hbl, "cublasSetWorkspace_v2"));
      gemm = reinterpret_cast<Gemm>(::dlsym(hbl, "cublasGemmEx"));
      gemm_s = reinterpret_cast<GemmS>(::dlsym(hbl, "cublasGemmStridedBatchedEx"));
      gemm_b = reinterpret_cast<GemmB>(::dlsym(hbl, "cublasGemmBatchedEx"));
      if (!create || !set_math || !set_ptr || !set_ws || !gemm || !gemm_s || !gemm_b || create(&h) || !h) return 6;
      dir = rdir;
      ws_bytes = rws;
      if (ws_bytes && alloc(&ws, ws_bytes)) return 7;
      if (ws_bytes) set_ws(h, reinterpret_cast<void*>(ws), ws_bytes);
      set_ptr(h, 0);   // (CUBLAS_POINTER_MODE_HOST, as the runtime's handle)
    }
    if (rdir != dir || rws != ws_bytes) { ++bad; continue; }
    if (g.math != math) {
      if (set_math(h, g.math)) { ++bad; continue; }
      math = g.math;
    }
    const LibScratch sc = lib_scratch(g);
    uint64_t s = 0;
    if (sc.bytes > (1ull << 32) || alloc(&s, sc.bytes)) { ++bad; continue; }
    mset(s, 0, sc.bytes);
    uint8_t al[8] = {}, be[8] = {};
    switch (g.compute) {   // (alpha 1, beta 0 in the compute type's scalar: cublasComputeType_t 64/65 half, 70/71 double, 72/73 int32, else float)
      case 64: case 65: { const uint16_t one = 0x3c00; std::memcpy(al, &one, 2); break; }
      case 70: case 71: { const double one = 1; std::memcpy(al, &one, 8); break; }
      case 72: case 73: { const int32_t one = 1; std::memcpy(al, &one, 4); break; }
      default: { const float one = 1; std::memcpy(al, &one, 4); break; }
    }
    const uint64_t A = s + sc.a, B = s + sc.b, C = s + sc.c;
    const auto vp = [](uint64_t x) { return reinterpret_cast<void*>(x); };
    int r;
    if (g.nptr) {
      std::vector<uint64_t> all(3 * static_cast<size_t>(g.nptr));
      for (int32_t j = 0; j < g.nptr; ++j) all[j] = A, all[g.nptr + j] = B, all[2 * g.nptr + j] = C;
      const uint64_t arr = s + sc.ptrs;
      r = htod(arr, all.data(), all.size() * 8);
      if (!r)
        r = gemm_b(h, g.ta, g.tb, static_cast<int>(g.m), static_cast<int>(g.n), static_cast<int>(g.k), al, reinterpret_cast<const void* const*>(arr), g.atype,
                   static_cast<int>(g.lda), reinterpret_cast<const void* const*>(arr + 8 * g.nptr), g.btype, static_cast<int>(g.ldb), be,
                   reinterpret_cast<void* const*>(arr + 16 * g.nptr), g.ctype, static_cast<int>(g.ldc), g.nptr, g.compute, g.algo);
    } else if (g.batch > 1) {
      r = gemm_s(h, g.ta, g.tb, static_cast<int>(g.m), static_cast<int>(g.n), static_cast<int>(g.k), al, vp(A), g.atype, static_cast<int>(g.lda), g.sa, vp(B), g.btype,
                 static_cast<int>(g.ldb), g.sb, be, vp(C), g.ctype, static_cast<int>(g.ldc), g.sc, g.batch, g.compute, g.algo);
    } else {
      r = gemm(h, g.ta, g.tb, static_cast<int>(g.m), static_cast<int>(g.n), static_cast<int>(g.k), al, vp(A), g.atype, static_cast<int>(g.lda), vp(B), g.btype,
               static_cast<int>(g.ldb), be, vp(C), g.ctype, static_cast<int>(g.ldc), g.compute, g.algo);
    }
    if (r || sync()) ++bad;
    mfree(s);
  }
  return bad ? 8 : 0;
}

// (round 35 part F) the helper's priorities, set by the helper itself: nice 19, SCHED_IDLE, idle I/O. Its load and replay processes inherit them.
inline void lower_priority() {
  ::setpriority(PRIO_PROCESS, 0, 19);
  sched_param sp{};
  ::sched_setscheduler(0, SCHED_IDLE, &sp);
  ::syscall(SYS_ioprio_set, 1 /* IOPRIO_WHO_PROCESS */, 0, 3 << 13 /* IOPRIO_CLASS_IDLE */);
}

inline int queue_main(const std::vector<std::string>& a) {
  if (a.size() < 5) return 2;
  lower_priority();
  const std::string dir = a[3];
  const auto t_end = std::chrono::steady_clock::now() + std::chrono::duration<double>(cap_s(a[4].c_str()));
  char self[4096];
  const ssize_t sn = ::readlink("/proc/self/exe", self, sizeof self - 1);
  if (sn <= 0) return 3;
  self[sn] = 0;
  mkdir1(dir + "/done");
  // One child process; false when the time cap killed it (that chunk and the rest stay queued: the next run's exit starts a helper again).
  const auto child = [&](std::vector<std::string> args) {
    std::vector<char*> argv;
    for (std::string& s : args) argv.push_back(s.data());
    argv.push_back(nullptr);
    const pid_t pid = ::fork();
    if (pid < 0) return false;
    if (pid == 0) {
      ::execv(self, argv.data());
      ::_exit(127);
    }
    int st = 0;
    while (::waitpid(pid, &st, WNOHANG) == 0) {
      if (std::chrono::steady_clock::now() > t_end) {
        ::kill(pid, SIGKILL);
        ::waitpid(pid, &st, 0);
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return true;
  };
  const std::vector<std::string> names = queued(dir);
  std::vector<size_t> sizes;
  for (const std::string& h : names) {
    struct stat st;
    sizes.push_back(::stat((dir + "/q/" + h + ".img").c_str(), &st) == 0 ? static_cast<size_t>(st.st_size) : 0);
  }
  for (const auto& [first, last] : chunks(sizes)) {
    std::vector<std::string> args = {self, "__turbo-secondrun-load", a[1], a[2]};
    for (size_t i = first; i < last; ++i) args.push_back(dir + "/q/" + names[i] + ".img");
    if (!child(std::move(args))) return 6;
    for (size_t i = first; i < last; ++i) {   // (a load the driver refused is marked done too: it is not tried again)
      if (FILE* f = std::fopen((dir + "/done/" + names[i]).c_str(), "w")) std::fclose(f);
      ::unlink((dir + "/q/" + names[i] + ".img").c_str());
    }
  }
  // (round 34 part K) the card cuBLAS's shapes, kLibChunk to a process (a fresh budget each)
  const std::vector<std::string> shapes = lib_queued(dir);
  for (size_t first = 0; first < shapes.size(); first += kLibChunk) {
    const size_t last = std::min(shapes.size(), first + kLibChunk);
    std::vector<std::string> args = {self, "__turbo-secondrun-lib", a[1], a[2]};
    for (size_t i = first; i < last; ++i) args.push_back(dir + "/lq/" + shapes[i] + ".txt");
    if (!child(std::move(args))) return 6;
    for (size_t i = first; i < last; ++i) {   // (a shape that failed is marked done too)
      if (FILE* f = std::fopen((dir + "/done/L" + shapes[i]).c_str(), "w")) std::fclose(f);
      ::unlink((dir + "/lq/" + shapes[i] + ".txt").c_str());
    }
  }
  return 0;
}

inline int helper_main(const std::vector<std::string>& a) {
  if (!a.empty() && a[0] == "__turbo-secondrun-load") return load_main(a);
  if (!a.empty() && a[0] == "__turbo-secondrun-lib") return lib_main(a);
  return queue_main(a);
}

}  // namespace vgpu::hostgpu::r34sr
