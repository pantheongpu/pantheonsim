#include "vgpu/ras.hpp"
#include <unistd.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <cerrno>
#include <atomic>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <algorithm>
#include <utility>
#include "vgpu/runtime/runtime.hpp"
#include "vgpu/runtime/memo.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <cstring>
#include <cstdio>

#include "vgpu/error.hpp"
#include <cctype>

#include "vgpu/ptx/parser.hpp"
#include "vgpu/ptx/regalloc.hpp"   // (round 33 part B, patch 0122)
#include "vgpu/sass/exec.hpp"
#include "vgpu/host_gpu_rt.hpp"
#include "vgpu/host_gpu_source.hpp"   // (patch 0193)
#include "vgpu/host_gpu_r26_all.hpp"   // (turbo patch 0060)
#include "vgpu/runtime/turbo_copy.hpp"
#include "vgpu/runtime/turbo_route.hpp"
#include "vgpu/runtime/turbo_cat.hpp"
#include "vgpu/runtime/host_gpu_r28_fusion_cpu.hpp"
#include "vgpu/simd/turbo.hpp"
#include "vgpu/exec/launch_env.hpp"
#include "vgpu/host_stats.hpp"
#include "vgpu/memory_backing.hpp"
#include "vgpu/exec/lockstep.hpp"
#include "vgpu/exec/oll40_card.hpp"   // (turbo patch 0248)
#include "vgpu/host_gpu_r36_prefill.hpp"   // (round 36 part K5, patch 0175)
#include "vgpu/host_gpu_r36_newlen.hpp"   // (round 36 part R6, patch 0181)
#include "vgpu/host_gpu_r33_parseahead.hpp"   // (round 33 part B, patch 0122)
#include "vgpu/host_gpu_r34_launchcost.hpp"   // (round 34 part T, patch 0140)
#include "vgpu/host_gpu_r36_router.hpp"   // (round 36 part L, patch 0161)
#include <sys/stat.h>

#include <map>
#include <set>
#include <unordered_map>

namespace vgpu::runtime {

namespace {

// ".target sm_86" -> 86. Returns 0 for anything that is not a plain sm_NN,
// which is treated as "no opinion" rather than as an error.
int target_arch(const std::string& target) {
  const size_t at = target.find("sm_");
  if (at == std::string::npos) return 0;
  int v = 0;
  for (size_t i = at + 3; i < target.size() && target[i] >= '0' && target[i] <= '9'; ++i)
    v = v * 10 + (target[i] - '0');
  return v;
}

// ---- lazy modules -------------------------------------------------------------
//
// A module's PTX is parsed into instructions only as far as a launch needs.
// PyTorch's libtorch_cuda has fatbins whose PTX is 20-30 MB, a thousand
// kernels each; parsing one whole to launch a single kernel cost up to 1.4 GB.
// So a large module is split into its top-level pieces first -- cheaply, by
// scanning braces, parentheses, comments and strings -- and each kernel is
// parsed, with the device functions it can reach, the first time it is
// looked up. The module's declarations (globals, .shared, prototypes) are
// parsed once, so its globals exist once, whichever kernels run.
//
// The threshold is not only about the giants. Parsing costs about 0.9 k host
// instructions a byte, so a program whose module is 80 KB spends 14 ms of its
// start parsing every kernel (77 M instructions on the PTX engine, 6.4 M lazily,
// measured with the benchmark program's startup workload) to launch one or two
// of them. Below 16 KiB the whole parse is under 3 ms and a module keeps the
// stricter behaviour of the whole parse: a kernel the simulator cannot parse is
// refused when the module loads, as the driver refuses bad PTX, instead of when
// the kernel is first looked up.
constexpr size_t kLazyModuleBytes = 16u << 10;   // below this, parse whole

struct Piece {
  enum Kind { Header, Decl, Entry, Func } kind;
  size_t begin, end;   // [begin, end) in the text
  std::string name;    // for Entry and Func
};

bool ident_char(char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '$' || c == '%'; }

// Splits PTX into its top-level pieces; false where the text holds something
// this scanner does not recognise, and the module is then parsed whole.
bool split_pieces(const std::string& t, std::vector<Piece>* out) {
  const size_t n = t.size();
  size_t i = 0;
  auto skip_space = [&]() {
    for (;;) {
      while (i < n && std::isspace(static_cast<unsigned char>(t[i]))) ++i;
      if (i + 1 < n && t[i] == '/' && t[i + 1] == '/') {
        while (i < n && t[i] != '\n') ++i;
      } else if (i + 1 < n && t[i] == '/' && t[i + 1] == '*') {
        const size_t e = t.find("*/", i + 2);
        i = e == std::string::npos ? n : e + 2;
      } else {
        return;
      }
    }
  };
  // Moves i past the end of a string literal starting at i.
  auto skip_string = [&]() {
    ++i;
    while (i < n && t[i] != '"') i += t[i] == '\\' ? 2 : 1;
    ++i;
  };
  auto word_at = [&](size_t at) {
    size_t e = at;
    while (e < n && (ident_char(t[e]) || t[e] == '.')) ++e;
    return t.substr(at, e - at);
  };
  for (;;) {
    skip_space();
    if (i >= n) return true;
    const size_t begin = i;
    const std::string first = word_at(i);
    if (first.empty()) return false;
    if (first == ".version" || first == ".target" || first == ".address_size" || first == ".file") {
      while (i < n && t[i] != '\n') {
        if (t[i] == '"') skip_string(); else ++i;
      }
      out->push_back({Piece::Header, begin, i, {}});
      continue;
    }
    // Scan to the end of this item: a ';' at depth zero, or the '}' closing a
    // body opened at depth zero. Note whether it is a function, and its name.
    bool is_entry = false, is_func = false;
    std::string name;
    int braces = 0, parens = 0;
    bool body = false;
    while (i < n) {
      const char c = t[i];
      if (c == '"') { skip_string(); continue; }
      if (c == '/' && i + 1 < n && (t[i + 1] == '/' || t[i + 1] == '*')) { skip_space(); continue; }
      if (braces == 0 && parens == 0 && c == '.' && !is_entry && !is_func) {
        const std::string w = word_at(i);
        if (w == ".entry" || w == ".func") {
          (w == ".entry" ? is_entry : is_func) = true;
          i += w.size();
          skip_space();
          if (i < n && t[i] == '(') {  // a .func's return parameters
            int d = 0;
            do {
              if (t[i] == '(') ++d;
              else if (t[i] == ')') --d;
              ++i;
            } while (i < n && d > 0);
            skip_space();
          }
          size_t e = i;
          while (e < n && ident_char(t[e])) ++e;
          name = t.substr(i, e - i);
          if (name.empty()) return false;
          i = e;
          continue;
        }
        i += w.size() ? w.size() : 1;
        continue;
      }
      if (c == '(') ++parens;
      else if (c == ')') --parens;
      else if (c == '{') {
        if (braces == 0 && parens == 0 && (is_entry || is_func)) body = true;
        ++braces;
      } else if (c == '}') {
        if (--braces < 0) return false;
        if (braces == 0 && body) { ++i; break; }
      } else if (c == ';' && braces == 0 && parens == 0) {
        ++i;
        break;
      }
      ++i;
    }
    if (braces != 0) return false;
    const Piece::Kind kind = body ? (is_entry ? Piece::Entry : Piece::Func) : Piece::Decl;
    out->push_back({kind, begin, i, body ? name : std::string()});
  }
}

// VGPU_KERNEL_DIGEST=<file>: after every launch, a line with the kernel's
// name and a hash of each allocation its arguments point into (any 8-byte
// argument word that is a device address). Two runs of one program -- on
// PTX (VGPU_SASS=0) and on SASS, say -- diverge first at the kernel that
// wrote something different, which `diff` then names. Run with
// VGPU_THREADS=1: blocks racing on atomics can otherwise differ run to run.
void digest_launch(const MemoryManager& mem, const std::string& name, const std::vector<std::vector<uint8_t>>& args) {
  static const char* const path = std::getenv("VGPU_KERNEL_DIGEST");
  if (!path || !*path) return;
  static std::mutex mu;
  static uint64_t seq = 0;
  std::map<uint64_t, uint64_t> allocs;   // base -> size
  for (const std::vector<uint8_t>& a : args)
    for (size_t i = 0; i + 8 <= a.size(); i += 8) {
      uint64_t v, base, size;
      std::memcpy(&v, &a[i], 8);
      if (v && mem.find_allocation(v, &base, &size)) allocs[base] = size;
    }
  // VGPU_KERNEL_DIGEST_DUMP=<directory>: also each allocation's bytes, as
  // <launch>.<base> files, so `cmp` of two runs' files names the first byte
  // that differs once the digest has named the kernel and the allocation.
  static const char* const dump_dir = std::getenv("VGPU_KERNEL_DIGEST_DUMP");
  std::string line;
  std::vector<uint8_t> buf;
  for (const auto& [base, size] : allocs) {
    FILE* dump = nullptr;
    if (dump_dir && *dump_dir) {
      char dn[512];
      std::snprintf(dn, sizeof dn, "%s/%llu.%llx", dump_dir, static_cast<unsigned long long>(seq),
                    static_cast<unsigned long long>(base));
      dump = std::fopen(dn, "wb");
    }
    uint64_t h = 0xcbf29ce484222325ull;   // FNV-1a
    uint64_t nans = 0, infs = 0;          // aligned words that are f32 NaNs and infinities: where one first appears
    for (uint64_t at = 0; at < size;) {
      const uint64_t n = std::min<uint64_t>(size - at, uint64_t{1} << 20);
      buf.resize(n);
      mem.read(base + at, buf.data(), n);
      if (dump) std::fwrite(buf.data(), 1, n, dump);
      for (uint8_t c : buf) h = (h ^ c) * 0x100000001b3ull;
      for (uint64_t i = 0; i + 4 <= n; i += 4) {
        uint32_t v;
        std::memcpy(&v, &buf[i], 4);
        nans += (v & 0x7f800000u) == 0x7f800000u && (v & 0x7fffffu);
        infs += (v & 0x7fffffffu) == 0x7f800000u;
      }
      at += n;
    }
    if (dump) std::fclose(dump);
    char b[96];
    std::snprintf(b, sizeof b, " %llx:%016llx:nan%llu:inf%llu", static_cast<unsigned long long>(base),
                  static_cast<unsigned long long>(h), static_cast<unsigned long long>(nans), static_cast<unsigned long long>(infs));
    line += b;
  }
  std::lock_guard<std::mutex> g(mu);
  if (FILE* f = std::fopen(path, "a")) {
    std::fprintf(f, "%llu %s%s\n", static_cast<unsigned long long>(seq++), name.c_str(), line.c_str());
    std::fclose(f);
  }
}


// VGPU_HOSTGPU_CAPTURE=<dir> (host-gpu spike, M2): for the first VGPU_HOSTGPU_CAPTURE_MAX launches of each kernel (default 2),
// write what a replay on a real card needs into <dir>/<seq>.*: the launch (kernel name, grid, block, shared bytes, argument
// bytes) in .meta, the whole device memory before the launch in .pre (records of base, size, bytes) and after it in .post. The
// card replay tool (docs/perf-design/data/round13/m2_replay.cu) loads the program's own cubin, pushes .pre to the same
// virtual addresses, runs the kernel and compares the result with .post. Throwaway instrumentation, never on by default.
struct HostGpuCapture {
  const char* dir = std::getenv("VGPU_HOSTGPU_CAPTURE");
  uint64_t per_kernel = [] { const char* e = std::getenv("VGPU_HOSTGPU_CAPTURE_MAX"); return e ? std::strtoull(e, nullptr, 10) : 2ull; }();
  uint64_t max_bytes = [] { const char* e = std::getenv("VGPU_HOSTGPU_CAPTURE_MAXBYTES"); return e ? std::strtoull(e, nullptr, 10) : (768ull << 20); }();
  std::mutex mu;
  std::map<std::string, uint64_t> seen;
  uint64_t seq = 0;
};
HostGpuCapture& hostgpu_capture() { static HostGpuCapture c; return c; }

bool dump_memory(const MemoryManager& mem, const char* path, uint64_t max_bytes) {
  const auto ranges = mem.live_ranges();
  uint64_t total = 0;
  for (const auto& r : ranges) total += r.second;
  if (total > max_bytes) return false;
  FILE* f = std::fopen(path, "wb");
  if (!f) return false;
  std::vector<uint8_t> buf;
  for (const auto& [base, size] : ranges) {
    const uint64_t hdr[2] = {base, size};
    std::fwrite(hdr, 8, 2, f);
    for (uint64_t at = 0; at < size;) {
      const uint64_t n = std::min<uint64_t>(size - at, uint64_t{1} << 24);
      buf.resize(n);
      mem.read(base + at, buf.data(), n);
      std::fwrite(buf.data(), 1, n, f);
      at += n;
    }
  }
  std::fclose(f);
  return true;
}

}  // namespace

struct Device::LazyModule {
  std::string text;
  std::vector<Piece> pieces;
  std::string decls;                                    // header and declarations, in order
  std::string slim;                                     // (round 36 part K5, patch 0175, VGPU_HOST_GPU_FRONT: decls without number lists; empty: not made)
  std::vector<std::string> func_order, entry_order;     // definitions, in the module's order
  std::unordered_map<std::string, size_t> func_piece, entry_piece;   // name -> index into pieces
  std::vector<std::string> global_func_refs;            // functions global initialisers name
  std::map<std::string, std::shared_ptr<ptx::Module>> parsed;   // kernel -> the module it was parsed in
  std::recursive_mutex mu;   // recursive: parsing a kernel parses the kernels it launches
  // (round 33 part B, patch 0122, VGPU_HOST_GPU_PARSEAHEAD: kernels the workers parse ahead, by name; under ahead_mu, never under mu by a worker)
  struct Ahead {
    int state = 0;   // 0 queued, 1 a worker has it, 2 parsed (part null: the parse failed), 3 taken or left to the launching thread
    std::shared_ptr<ptx::Module> part;
    std::vector<std::string> children;   // (round 36 part R6, patch 0181: the kernels it names, looked for with the parse)
  };
  std::mutex ahead_mu;
  std::condition_variable ahead_cv;
  std::unordered_map<std::string, Ahead> ahead;
  uint64_t digest = 0;   // (round 36 part R6, patch 0181: the fatbin the module came from, for VGPU_HOST_GPU_PARSEKEEP)
};

namespace {

// The identifiers a piece of PTX names that are device functions of the
// module: what it calls, or takes the address of.
void functions_named(const std::string& text, size_t b, size_t e,
                     const std::unordered_map<std::string, size_t>& funcs, std::vector<std::string>* out) {
  size_t i = b;
  while (i < e) {
    if (!(std::isalpha(static_cast<unsigned char>(text[i])) || text[i] == '_' || text[i] == '$')) { ++i; continue; }
    const size_t s = i;
    while (i < e && ident_char(text[i])) ++i;
    if (s > b && (text[s - 1] == '.' || text[s - 1] == '%')) continue;  // a directive or register
    const std::string w = text.substr(s, i - s);
    if (funcs.count(w)) out->push_back(w);
  }
}

// (round 33 part B, patch 0122) A lazy module's kernel: the device functions it can reach (and those a global's initialiser names), and the text
// lazy_function parses for it. Templates on the module's bookkeeping (Device::LazyModule), so that the workers make the same text.
template <class Lazy, class PieceT>
std::set<size_t> lazy_want(const Lazy& lz, const PieceT& entry) {
  std::set<size_t> want;
  std::vector<std::string> todo = lz.global_func_refs;
  functions_named(lz.text, entry.begin, entry.end, lz.func_piece, &todo);
  while (!todo.empty()) {
    const std::string f = std::move(todo.back());
    todo.pop_back();
    const size_t at = lz.func_piece.at(f);
    if (!want.insert(at).second) continue;
    functions_named(lz.text, lz.pieces[at].begin, lz.pieces[at].end, lz.func_piece, &todo);
  }
  return want;
}
template <class Lazy, class PieceT>
std::string lazy_source(const Lazy& lz, const std::set<size_t>& want, const PieceT& entry) {
  std::string src = lz.slim.empty() ? lz.decls : lz.slim;
  for (size_t at : want)   // in the module's order, as the whole module has them
    src.append(lz.text, lz.pieces[at].begin, lz.pieces[at].end - lz.pieces[at].begin).push_back('\n');
  src.append(lz.text, entry.begin, entry.end - entry.begin).push_back('\n');
  return src;
}
// (round 36 part R6, patch 0181: from lazy_function) The module's kernels that `entry` or a function it reaches names.
template <class Lazy, class PieceT>
std::vector<std::string> lazy_children(const Lazy& lz, const std::set<size_t>& want, const PieceT& entry) {
  std::vector<std::string> children;
  functions_named(lz.text, entry.begin, entry.end, lz.entry_piece, &children);
  for (size_t at : want) functions_named(lz.text, lz.pieces[at].begin, lz.pieces[at].end, lz.entry_piece, &children);
  return children;
}
// A worker's job: kernel `name` of `lz` parsed and its register estimate made (what kernel_resources memoizes on the kernel: the same function of
// the same kernel), kept in lz.ahead for lazy_function.
template <class Lazy>
void parse_ahead_job(const std::shared_ptr<Lazy>& lzp, const std::string& name) {
  Lazy& lz = *lzp;
  {
    std::lock_guard<std::mutex> g(lz.ahead_mu);
    auto it = lz.ahead.find(name);
    if (it == lz.ahead.end() || it->second.state != 0) return;   // (the launching thread got there first)
    it->second.state = 1;
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::shared_ptr<ptx::Module> part;
  std::vector<std::string> children;
  try {
    const auto& entry = lz.pieces[lz.entry_piece.at(name)];
    const std::set<size_t> want = lazy_want(lz, entry);
    children = lazy_children(lz, want, entry);
    part = std::make_shared<ptx::Module>(ptx::parse(lazy_source(lz, want, entry)));
    if (part->entries.size() == 1) {
      const ptx::EntryFn& fn = part->entries.front();
      const ptx::RegisterUsage usage = ptx::analyze_registers(fn);
      fn.cached_regs_per_thread = usage.regs_per_thread;
      fn.cached_pred_regs = usage.pred_regs;
      fn.cached_peak_live = usage.peak_live;
      fn.regs_analyzed = true;
    }
  } catch (...) {
    part.reset();   // (the launching thread parses it and meets the error itself)
  }
  hostgpu::r33pa::Pool::get().note(part != nullptr, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  {
    std::lock_guard<std::mutex> g(lz.ahead_mu);
    typename Lazy::Ahead& a = lz.ahead[name];
    a.part = std::move(part);
    a.children = std::move(children);
    a.state = 2;
  }
  lz.ahead_cv.notify_all();
}

// (round 36 part R6, patch 0181, docs/newlen-r36.md) Kernel `name` of `lz` offered to the workers (rank < 0: with their other work, in order; else after it,
// the lowest rank first). Nothing when it was offered or parsed before.
template <class Lazy>
bool offer_parse(const std::shared_ptr<Lazy>& lzp, const std::string& name, int rank) {
  Lazy& lz = *lzp;
  const auto ep = lz.entry_piece.find(name);
  if (ep == lz.entry_piece.end()) return false;
  {
    std::lock_guard<std::mutex> g(lz.ahead_mu);
    if (!lz.ahead.emplace(name, typename Lazy::Ahead()).second) return false;
  }
  const uint64_t bytes = lz.pieces[ep->second].end - lz.pieces[ep->second].begin;
  hostgpu::r33pa::Pool& pool = hostgpu::r33pa::Pool::get();
  const auto job = [lzp, name] { parse_ahead_job(lzp, name); };
  if (rank < 0 ? pool.submit(bytes, job) : pool.submit_later(bytes, rank, job)) return true;
  std::lock_guard<std::mutex> g(lz.ahead_mu);
  lz.ahead.erase(name);
  return false;
}
bool parse_ahead_ok() {   // (the launching thread takes the workers' results only with 0122's switch, and a forked copy of the process has no workers)
  return hostgpu::r33pa::switch_on() && (hostgpu::r33pa::test_turbo() || hostgpu::turbo_selected()) && ::getpid() == hostgpu::r33pa::Pool::get().pid();
}
// VGPU_HOST_GPU_PARSENEXT: `name` was used for the first time, so its siblings may be next.
template <class Lazy>
void offer_siblings(const std::shared_ptr<Lazy>& lzp, const std::string& name) {
  if (!hostgpu::r36nl::next_on() || !parse_ahead_ok()) return;
  int rank = 0;
  for (const std::string& o : hostgpu::r36nl::siblings(name, lzp->entry_order))
    if (offer_parse(lzp, o, rank++)) ++hostgpu::r36nl::ahead_stats().siblings;
}
// VGPU_HOST_GPU_PARSEKEEP: the kernels the program used of this module the last time.
template <class Lazy>
void offer_kept(const std::shared_ptr<Lazy>& lzp, uint64_t digest) {
  if (!hostgpu::r36nl::keep_on() || !parse_ahead_ok()) return;
  for (const std::string& o : hostgpu::r36nl::keep().names(digest))
    if (offer_parse(lzp, o, -1)) ++hostgpu::r36nl::ahead_stats().kept;
}

}  // namespace

struct Device::PreparedModule {   // (round 36 part R6, patch 0181)
  std::shared_ptr<ptx::Module> mod;
  std::shared_ptr<LazyModule> lazy;
  memo::Hash128 code;
};

uint64_t Device::load_module(const std::string& ptx_src) {
  hostgpu::r33pa::Timer r33_t(hostgpu::r33pa::kLoad);   // (round 33 part B, patch 0122)
  r33_t.bytes = ptx_src.size();
  hostgpu::r36nl::Span r36_s("load_module");   // (round 36 part R6, patch 0181)
  const hostgpu::r33pa::Meeting r36_m(hostgpu::r36nl::next_on());
  return load_prepared(prepare_module(ptx_src));
}
uint64_t Device::load_prepared(std::shared_ptr<PreparedModule> p) { return install_module(std::move(p->mod), std::move(p->lazy), &p->code); }
void Device::note_module_digest(uint64_t module_id, uint64_t digest) {
  const LoadedModule* lm = find_module(module_id);
  if (!lm || !lm->lazy || !digest) return;
  {
    std::lock_guard<std::recursive_mutex> lock(lm->lazy->mu);
    if (lm->lazy->digest) return;
    lm->lazy->digest = digest;
  }
  offer_kept(lm->lazy, digest);
}

std::shared_ptr<Device::PreparedModule> Device::prepare_module(const std::string& ptx_src, uint64_t digest) const {   // (round 36 part R6, patch 0181: load_module's body)
  try {
    std::shared_ptr<LazyModule> lazy;
    std::vector<Piece> pieces;
    // VGPU_LAZY_MODULE_BYTES moves the threshold (0 makes every module lazy,
    // which is how the test suite exercises this path); VGPU_PARSE_WHOLE=1
    // turns it off.
    const char* lazy_env = std::getenv("VGPU_LAZY_MODULE_BYTES");
    const size_t lazy_bytes = lazy_env ? std::strtoull(lazy_env, nullptr, 10) : kLazyModuleBytes;
    if (ptx_src.size() >= lazy_bytes && std::getenv("VGPU_PARSE_WHOLE") == nullptr &&
        split_pieces(ptx_src, &pieces)) {
      lazy = std::make_shared<LazyModule>();
      lazy->pieces = std::move(pieces);
      for (size_t i = 0; i < lazy->pieces.size(); ++i) {
        const Piece& pc = lazy->pieces[i];
        if (pc.kind == Piece::Func) {
          lazy->func_piece.emplace(pc.name, i);
          lazy->func_order.push_back(pc.name);
        } else if (pc.kind == Piece::Entry) {
          lazy->entry_piece.emplace(pc.name, i);
          lazy->entry_order.push_back(pc.name);
        } else {
          lazy->decls.append(ptx_src, pc.begin, pc.end - pc.begin).push_back('\n');
          if (hostgpu::r36pf::front_on()) hostgpu::r36pf::slim_declaration(ptx_src, pc.begin, pc.end, &lazy->slim), lazy->slim.push_back('\n');   // (round 36 part K5, patch 0175)
        }
      }
    }
    auto mod = std::make_shared<ptx::Module>(ptx::parse(lazy ? lazy->decls : ptx_src));
    // A whole-program load has nothing to resolve an unsized extern variable against; the driver's ptxas refuses it.
    if (!mod->unresolved_externs.empty())
      throw Error::make(Err::PtxParse, "Unresolved extern variable '", mod->unresolved_externs.front(), "' in whole program compilation");
    if (lazy) {
      lazy->text = ptx_src;
      for (const auto& g : mod->globals)
        for (const auto& si : g.init_symbols)
          if (lazy->func_piece.count(si.name)) lazy->global_func_refs.push_back(si.name);
    }
    // PTX is forward compatible but not backward: a module built for a newer
    // architecture than the device is rejected by the real driver with
    // CUDA_ERROR_INVALID_PTX, and a simulator that loaded it anyway would let
    // a program pass here and fail on the hardware it is standing in for.
    const int want = target_arch(mod->target);
    const int have = profile_.cc_major * 10 + profile_.cc_minor;
    if (want && have && want > have)
      throw Error::make(Err::PtxParse, "module targets ", mod->target,
                        " but this device is compute capability ", profile_.cc_major, ".",
                        profile_.cc_minor,
                        "; PTX runs on newer architectures, not older ones");
    // The suffixed targets narrow that. sm_90a code uses features only
    // compute capability 9.0 has (wgmma is gone on Blackwell), and sm_100f
    // code runs within its family, 10.x, and no further.
    const size_t sm = mod->target.find("sm_");
    const char suffix = [&]() -> char {
      if (sm == std::string::npos) return 0;
      size_t i = sm + 3;
      while (i < mod->target.size() && std::isdigit(static_cast<unsigned char>(mod->target[i]))) ++i;
      return i < mod->target.size() ? mod->target[i] : 0;
    }();
    if (want && have && ((suffix == 'a' && want != have) || (suffix == 'f' && want / 10 != have / 10)))
      throw Error::make(Err::PtxParse, "module targets ", mod->target,
                        ", which is specific to compute capability ",
                        suffix == 'a' ? std::to_string(want / 10) + "." + std::to_string(want % 10)
                                      : std::to_string(want / 10) + ".x",
                        ", and this device is ", profile_.cc_major, ".", profile_.cc_minor);
    const memo::Hash128 code = memo::hash_bytes(ptx_src.data(), ptx_src.size());
    // (round 33 part B, patch 0122) VGPU_HOST_GPU_PARSEAHEAD, turbo mode: every kernel of a lazily parsed module is offered to the workers, in the
    // module's order, while the budget lasts.
    if (lazy && hostgpu::r33pa::pool_on() && (hostgpu::r33pa::test_turbo() || hostgpu::turbo_selected())) {
      hostgpu::r33pa::Pool& pool = hostgpu::r33pa::Pool::get();
      std::shared_ptr<LazyModule> lzp = lazy;
      for (const std::string& name : lazy->entry_order) {
        const Piece& pc = lazy->pieces[lazy->entry_piece.at(name)];
        {
          std::lock_guard<std::mutex> g(lazy->ahead_mu);
          if (!lazy->ahead.emplace(name, LazyModule::Ahead()).second) continue;   // (a name twice: the first piece is the one lazy_function parses)
        }
        if (!pool.submit(lazy->decls.size() + (pc.end - pc.begin), [lzp, name] { parse_ahead_job(lzp, name); })) {
          std::lock_guard<std::mutex> g(lazy->ahead_mu);
          lazy->ahead.erase(name);
          break;   // (past the budget)
        }
      }
    }
    if (hostgpu::r33pa::stats_on()) {   // (round 33 part B, patch 0122)
      if (lazy) ++hostgpu::r33pa::stats().lazy_modules, hostgpu::r33pa::stats().lazy_entries += lazy->entry_order.size();
      else ++hostgpu::r33pa::stats().whole_modules;
    }
    auto out = std::make_shared<PreparedModule>();   // (round 36 part R6, patch 0181)
    out->mod = std::move(mod), out->lazy = std::move(lazy), out->code = code;
    if (out->lazy && digest) out->lazy->digest = digest, offer_kept(out->lazy, digest);
    return out;
  } catch (const Error& e) {
    if (e.code() == Err::UnsupportedPtx)
      throw Error::make(e.code(), e.message(), "\n  GPU profile: ", profile_.id);
    throw;
  }
}

// Gives a parsed (or built) module its device memory and addresses and records it: the part of loading that does not
// depend on where the module came from. `lazy` is a lazily parsed module's bookkeeping, null for the others.
uint64_t Device::install_module(std::shared_ptr<ptx::Module> mod, std::shared_ptr<LazyModule> lazy, const memo::Hash128* code) {
  LoadedModule lm;
  lm.id = next_module_id_++;
  // Materialize module .global variables into device memory.
  for (const auto& g : mod->globals) {
    uint64_t va = mem_.alloc(g.size);
    if (!g.init.empty()) mem_.write(va, g.init.data(), g.init.size());
    lm.symbols[g.name] = va;
    lm.global_vas.push_back(va);
  }
  // Device functions get an address so a function pointer can be stored in a
  // global, loaded and called. The address encodes the index, which is what
  // an indirect call decodes to find the function again.
  for (size_t i = 0; i < mod->funcs.size(); ++i)
    lm.symbols[mod->funcs[i]->name] = kFuncVaBase + i * kFuncVaStride;
  if (lazy)  // the same addresses, from the definitions' order in the text
    for (size_t i = 0; i < lazy->func_order.size(); ++i)
      lm.symbols[lazy->func_order[i]] = kFuncVaBase + i * kFuncVaStride;
  // Kernels too, which is what a device-side launch names its child by.
  // Addresses are never reused, so a stale one cannot name another kernel.
  for (const auto& e : mod->entries) {
    const uint64_t va = next_kernel_va_;
    next_kernel_va_ += kKernelVaStride;
    lm.symbols[e.name] = va;
    lm.kernels.emplace_back(va, &e);
  }
  if (lazy)
    for (const std::string& name : lazy->entry_order) {
      const uint64_t va = next_kernel_va_;
      next_kernel_va_ += kKernelVaStride;
      lm.symbols[name] = va;
      lm.kernels.emplace_back(va, nullptr);
    }
  // Second pass: a global initialised with another symbol's address can only
  // be filled in once every global has one. A kernel's address is its
  // entry in the kernel window; PTX that only uses it to carry a mangled
  // name (which is what NVRTC's name expressions compile to) never
  // dereferences it.
  for (const auto& g : mod->globals) {
    if (g.init_symbols.empty()) continue;
    const uint64_t slot = lm.symbols[g.name];
    for (const auto& si : g.init_symbols) {
      auto it = lm.symbols.find(si.name);
      const uint64_t target = it == lm.symbols.end() ? 0 : it->second;
      const uint64_t room = g.size > si.offset ? g.size - si.offset : 0;
      const uint64_t bytes = room < sizeof(uint64_t) ? room : sizeof(uint64_t);
      if (bytes) mem_.write(slot + si.offset, &target, bytes);
    }
  }
  lm.mod = std::move(mod);
  lm.lazy = std::move(lazy);
  uint64_t id = lm.id;
  modules_.push_back(std::move(lm));
  module_index_[id] = std::prev(modules_.end());
  {
    std::lock_guard<std::mutex> g(memo_modules_mu_);
    MemoModule mm;
    if (code) mm.code = *code, mm.ok = true;
    memo_modules_[&modules_.back().symbols] = std::move(mm);
  }
  forget_kernel_table();
  return id;
}

// A module a frontend built with ptx::ModuleBuilder (no PTX text, so no .target to check against the device).
uint64_t Device::load_built_module(ptx::Module module) {
  return install_module(std::make_shared<ptx::Module>(std::move(module)), nullptr);
}

uint64_t Device::load_cubin(const uint8_t* image, size_t size) {
  std::shared_ptr<sass::Module> sm = sass::load(image, size, mem_, profile_);
  auto mod = std::make_shared<ptx::Module>();
  mod->target = "sm_" + std::to_string(sm->sm);
  // From sm_90 ptxas puts the driver's reserved shared memory (1 KiB) inside
  // each kernel's own .nv.shared section -- a kernel with none of its own has
  // 0x400 there, whether CUDA 12.0 built it or CUDA 13 (which also adds a
  // .nv.shared.reserved.0 section beside it) -- where before sm_90 the
  // section is the kernel's static shared memory alone. The profile adds
  // that reservation to every block itself (reserved_smem_per_block), so the
  // kernel's static size, for occupancy, the per-block limit and
  // cudaFuncGetAttributes, leaves it out, as the kernel's PTX does; counted
  // twice, a block asking for the most shared memory the part allows (as
  // CUTLASS's Hopper kernels do) could not be placed. Dynamic shared memory
  // still starts past the whole section.
  const uint32_t in_section = sm->sm >= 90 ? profile_.reserved_smem_per_block() : 0;
  for (const sass::CubinKernel& k : sm->cubin.kernels) {
    ptx::EntryFn e;
    e.name = k.name;
    // Each parameter's alignment, as the one that puts it where the cubin
    // says it is: a parameter buffer is split back into parameters by
    // alignment (a device-side launch's, cuParamSet's), and a size says
    // nothing of it (a struct of three ints is 12 bytes aligned to 4).
    uint32_t end = 0;
    for (const sass::CubinParam& p : k.params) {
      ptx::ParamDecl d;
      d.name = k.name + "_param_" + std::to_string(p.ordinal);
      d.size = p.size;
      d.align = p.size >= 8 ? 8 : p.size >= 4 ? 4 : 1;
      for (uint32_t a = 1; a <= 256; a <<= 1)
        if ((end + a - 1) / a * a == p.offset) {
          d.align = a;
          break;
        }
      end = p.offset + p.size;
      e.params.push_back(d);
    }
    const uint32_t section = static_cast<uint32_t>(k.shared_bytes);
    e.static_shared_size = section >= in_section ? section - in_section : section;
    e.dynamic_shared_offset = section;
    e.local_frame_size = std::max(k.frame_size, k.min_stack);
    if (k.max_threads) e.max_ntid = {k.max_threads, 1, 1};
    e.req_cluster = k.cluster;
    e.explicit_cluster = k.explicit_cluster;
    // The register count is ptxas's, not an estimate from PTX.
    e.regs_analyzed = true;
    e.cached_regs_per_thread = k.regs;
    e.sass = sm;
    mod->entries.push_back(std::move(e));
  }
  LoadedModule lm;
  lm.id = next_module_id_++;
  for (const auto& [name, va] : sm->symbol_va) lm.symbols[name] = va;
  for (const auto& e : mod->entries) {
    const uint64_t va = next_kernel_va_;
    next_kernel_va_ += kKernelVaStride;
    lm.symbols[e.name] = va;
    lm.kernels.emplace_back(va, &e);
  }
  for (size_t i = 0; i < mod->entries.size(); ++i) lm.entry_index.emplace(mod->entries[i].name, i);   // the first of a name stays
  lm.mod = std::move(mod);
  lm.sass = std::move(sm);
  const uint64_t id = lm.id;
  modules_.push_back(std::move(lm));
  module_index_[id] = std::prev(modules_.end());
  {
    std::lock_guard<std::mutex> g(memo_modules_mu_);
    MemoModule mm;
    mm.code = memo::hash_bytes(image, size), mm.ok = true;
    memo_modules_[&modules_.back().symbols] = std::move(mm);
  }
  forget_kernel_table();
  return id;
}

void Device::reset() {
  // Modules first: their globals are allocations, and unloading frees them by
  // handle. Whatever is left afterwards -- cudaMalloc, arrays, pitched
  // buffers, the blocks kernels malloc'd and the heap's budget for them --
  // goes in one sweep.
  while (!modules_.empty()) unload_module(modules_.back().id);
  textures_.clear();
  mem_.free_all();
}

void Device::unload_module(uint64_t module_id) {
  const auto found = module_index_.find(module_id);
  if (found == module_index_.end())
    throw Error::make(Err::NotFound, "module handle ", module_id, " is not loaded on device ", ordinal_);
  const auto it = found->second;
  for (uint64_t va : it->global_vas) mem_.free(va);
  if (it->sass) sass::unload(*it->sass, mem_);
  {
    std::lock_guard<std::mutex> g(memo_modules_mu_);
    memo_modules_.erase(&it->symbols);
  }
  if (memo_) memo_->forget_kernels();
  module_index_.erase(found);
  modules_.erase(it);
  unload_epoch_.fetch_add(1, std::memory_order_release);
  forget_kernel_table();
}

int Device::module_arch(uint64_t module_id) const {
  if (const LoadedModule* lm = find_module(module_id)) {
    // ".target sm_86" -- and it may carry more, as in ".target sm_86, debug".
    const std::string& t = lm->mod->target;
    const size_t at = t.find("sm_");
    if (at == std::string::npos) return 0;
    int v = 0;
    for (size_t i = at + 3; i < t.size() && t[i] >= '0' && t[i] <= '9'; ++i) v = v * 10 + (t[i] - '0');
    return v;
  }
  return 0;
}

namespace {
// The constant memory a module's kernels share: the __constant__ variables (.const globals laid out in order with
// their alignment; a cubin's .nv.constant3). A cubin's kernel has its own constants on top (.nv.constant2.<kernel>).
template <class Module>
uint64_t module_user_constants(const Module& lm) {
  uint64_t total = 0;
  if (lm.sass) {
    if (const sass::CubinSection* user = lm.sass->cubin.section(".nv.constant3")) total = user->size;
    return total;
  }
  for (const auto& g : lm.mod->globals) {
    if (!g.is_const) continue;
    const uint64_t align = std::max<uint64_t>(1, g.align);
    total = (total + align - 1) / align * align + g.size;
  }
  return total;
}
template <class Module>
uint64_t kernel_constants(const Module& lm, uint64_t user, const std::string& kernel) {
  if (!lm.sass) return user;
  const sass::CubinSection* mine = lm.sass->cubin.section(".nv.constant2." + kernel);
  return user + (mine ? mine->size : 0);
}
}  // namespace

uint64_t Device::module_const_bytes(uint64_t module_id, const std::string& kernel) const {
  for (const auto& lm : modules_)
    if (lm.id == module_id) return kernel_constants(lm, module_user_constants(lm), kernel);
  return 0;
}

bool Device::card_gemm(bool ta, bool tb, bool bf16, int m, int n, int k, uint64_t a, int64_t lda, uint64_t b, int64_t ldb, uint64_t c, int64_t ldc, float alpha, float beta) {
  if (profile_.vendor != "nvidia" || !std::getenv("VGPU_HOST_GPU")) return false;
  hostgpu::Runtime* const hg = hostgpu::Runtime::for_device(profile_, ordinal_, physical_);
  if (!hg || !hg->turbo()) return false;
  hostgpu::GemmCall g;
  g.ta = ta; g.tb = tb; g.bf16 = bf16;
  g.m = m; g.n = n; g.k = k;
  g.lda = lda; g.ldb = ldb; g.ldc = ldc;
  g.alpha = alpha; g.beta = beta;
  g.a = a; g.b = b; g.c = c;
  return hg->card_gemm(mem_, g);
}

void Device::note_host(int path, int64_t rows, double work, double seconds) {
  if (profile_.vendor != "nvidia" || !std::getenv("VGPU_HOST_GPU")) return;
  hostgpu::Runtime* const hg = hostgpu::Runtime::for_device(profile_, ordinal_, physical_);
  if (hg && hg->turbo()) hg->note_host(path, rows, work, seconds);
}

void Device::card_settle() {
  if (profile_.vendor != "nvidia" || !std::getenv("VGPU_HOST_GPU")) return;
  hostgpu::Runtime* const hg = hostgpu::Runtime::for_device(profile_, ordinal_, physical_);
  struct Flush {   // (patch 0184: nothing waits there without the switch; patch 0204: after the wait, whose lock has the launch lane's launches counted)
    telemetry::Publisher* t;
    uint32_t d;
    ~Flush() { if (t) t->flush_kernels(d); }
  } flush{telemetry_, static_cast<uint32_t>(physical_)};
  if (hg && hg->turbo()) hg->settle_queue();
}

int64_t Device::card_stamp(int64_t ticket, bool* spinning) {   // (round 37 part G, patch 0201)
  *spinning = false;
  if (profile_.vendor != "nvidia" || !std::getenv("VGPU_HOST_GPU")) return 0;
  hostgpu::Runtime* const hg = hostgpu::Runtime::for_device(profile_, ordinal_, physical_);
  return hg && hg->turbo() ? hg->card_stamp(ticket, spinning) : 0;
}
void Device::card_unstamp(int64_t ticket) {
  if (hostgpu::Runtime* const hg = ticket ? hostgpu::Runtime::for_device(profile_, ordinal_, physical_) : nullptr) hg->card_unstamp(ticket);
}
bool Device::card_elapsed(int64_t a, int64_t b, float* ms) {
  hostgpu::Runtime* const hg = a && b ? hostgpu::Runtime::for_device(profile_, ordinal_, physical_) : nullptr;
  return hg && hg->card_elapsed(a, b, ms);
}

void Device::card_module_unloaded(uint64_t module_id) {
  if (profile_.vendor != "nvidia" || !std::getenv("VGPU_HOST_GPU")) return;
  const LoadedModule* const lm = find_module(module_id);
  if (!lm || (!lm->card && !lm->sass)) return;
  hostgpu::Runtime* const hg = hostgpu::Runtime::for_device(profile_, ordinal_, physical_);
  if (hg) hg->module_unloaded(lm->card ? lm->card->uid.key() : nullptr, lm->sass ? lm->sass->uid.key() : nullptr);
}

bool Device::card_op(const hostgpu::CardOp& op) {
  if (profile_.vendor != "nvidia" || !std::getenv("VGPU_HOST_GPU")) return false;
  hostgpu::Runtime* const hg = hostgpu::Runtime::for_device(profile_, ordinal_, physical_);
  return hg && hg->turbo() && hg->card_op(mem_, op);
}

int Device::lib_call(const hostgpu::LibCall& c) {
  if (profile_.vendor != "nvidia" || !std::getenv("VGPU_HOST_GPU")) return -2;
  hostgpu::Runtime* const hg = hostgpu::Runtime::for_device(profile_, ordinal_, physical_);
  return hg && hg->turbo() ? hg->lib_call(mem_, c) : -2;   // (-2: never for this device, the shim stops asking)
}

void Device::lib_done(int code, int path, int64_t rows, double work, double seconds) {
  if (profile_.vendor != "nvidia" || !std::getenv("VGPU_HOST_GPU")) return;
  hostgpu::Runtime* const hg = hostgpu::Runtime::for_device(profile_, ordinal_, physical_);
  if (hg && hg->turbo()) hg->lib_done(mem_, code, path, rows, work, seconds);
}

int Device::lib2_call(const hostgpu::Lib2Call& c) {   // (round 28 part Q)
  if (profile_.vendor != "nvidia" || !std::getenv("VGPU_HOST_GPU")) return -2;
  hostgpu::Runtime* const hg = hostgpu::Runtime::for_device(profile_, ordinal_, physical_);
  return hg && hg->turbo() ? hg->lib2_call(mem_, c) : -2;
}

int Device::lib2_engines(hostgpu::r36cp::Query* q, int64_t plan) {   // (round 36 part N6, patch 0178)
  if (profile_.vendor != "nvidia" || !std::getenv("VGPU_HOST_GPU")) return q ? 0 : -1;
  hostgpu::Runtime* const hg = hostgpu::Runtime::for_device(profile_, ordinal_, physical_);
  return hg && hg->turbo() ? hg->lib2_engines(mem_, q, plan) : q ? 0 : -1;
}

void Device::lib2_done(int code, int family, int64_t rows, double work, double seconds) {
  if (profile_.vendor != "nvidia" || !std::getenv("VGPU_HOST_GPU")) return;
  hostgpu::Runtime* const hg = hostgpu::Runtime::for_device(profile_, ordinal_, physical_);
  if (hg && hg->turbo()) hg->lib2_done(mem_, code, family, rows, work, seconds);
}

void Device::set_card_source(uint64_t module_id, std::shared_ptr<const hostgpu::CardSource> source) {
  LoadedModule* found = find_module(module_id);
  if (!found) return;
  LoadedModule& lm = *found;
  lm.card = source;
  if (lm.mod)
    for (ptx::EntryFn& e : lm.mod->entries) e.card = source;
  if (lm.lazy) {   // (the kernels parsed so far; the others take it when they are parsed, in lazy_function)
    std::lock_guard<std::recursive_mutex> lock(lm.lazy->mu);
    for (auto& [name, part] : lm.lazy->parsed)
      for (ptx::EntryFn& e : part->entries) e.card = source;
  }
}

const ptx::EntryFn* Device::get_function(uint64_t module_id, const std::string& name) const {
  if (LoadedModule* found = find_module(module_id)) {
    LoadedModule& lm = *found;
    if (lm.lazy) return lazy_function(lm, name);
    const ptx::EntryFn* fn = nullptr;
    if (!lm.entry_index.empty()) {
      if (const auto it = lm.entry_index.find(name); it != lm.entry_index.end()) fn = &lm.mod->entries[it->second];
    } else {
      fn = lm.mod->find_entry(name);
    }
    if (!fn) {
      std::string names;
      for (const auto& e : lm.mod->entries) names += "\n  " + e.name;
      throw Error::make(Err::NotFound, "no kernel named '", name, "' in module. Kernels present:", names);
    }
    return fn;
  }
  throw Error::make(Err::NotFound, "module handle ", module_id, " is not loaded on device ", ordinal_);
}

// A lazy module's kernel, parsed the first time it is asked for: the
// module's declarations, the device functions it can reach, and the kernel.
const ptx::EntryFn* Device::lazy_function(LoadedModule& lm, const std::string& name) const {
  LazyModule& lz = *lm.lazy;
  std::lock_guard<std::recursive_mutex> lock(lz.mu);
  if (auto it = lz.parsed.find(name); it != lz.parsed.end()) return &it->second->entries.front();
  auto ep = lz.entry_piece.find(name);
  if (ep == lz.entry_piece.end()) {
    std::string names;
    for (const auto& e : lz.entry_order) names += "\n  " + e;
    throw Error::make(Err::NotFound, "no kernel named '", name, "' in module. Kernels present:", names);
  }
  hostgpu::r36nl::Span r36_s("lazy_function", &name);   // (round 36 part R6, patch 0181)
  const hostgpu::r33pa::Meeting r36_m(hostgpu::r36nl::next_on());
  hostgpu::r33pa::Timer r33_t(hostgpu::r33pa::kParse);   // (round 33 part B, patch 0122: the children parsed below are inside this one)
  // The functions reachable from the kernel, and any a global's initialiser
  // names (a table of function pointers).
  const Piece& entry = lz.pieces[ep->second];
  std::set<size_t> want;
  std::vector<std::string> children;
  std::shared_ptr<ptx::Module> part;
  // (round 33 part B, patch 0122) VGPU_HOST_GPU_PARSEAHEAD: a worker's parse of the same text, when there is one; the launching thread waits for a
  // worker that has the kernel in hand and parses it itself when it is still queued (or in a forked copy of the process, which has no workers).
  if (hostgpu::r33pa::switch_on() && ::getpid() == hostgpu::r33pa::Pool::get().pid()) {
    std::unique_lock<std::mutex> g(lz.ahead_mu);
    if (const auto a = lz.ahead.find(name); a != lz.ahead.end()) {
      if (a->second.state == 1) {
        const uint64_t w0 = hostgpu::r33pa::now_ns();
        lz.ahead_cv.wait(g, [&] { return a->second.state != 1; });
        ++hostgpu::r33pa::stats().waited;
        hostgpu::r33pa::stats().wait_ns += hostgpu::r33pa::now_ns() - w0;
      }
      if (a->second.state == 2 && a->second.part) {
        part = std::move(a->second.part);
        children = std::move(a->second.children);
        ++hostgpu::r33pa::stats().taken;
      } else {
        ++hostgpu::r33pa::stats().self;
      }
      a->second.part.reset();
      a->second.state = 3;
    }
  }
  if (!part) {
  want = lazy_want(lz, entry);
  children = lazy_children(lz, want, entry);
  const std::string src = lazy_source(lz, want, entry);
  r33_t.bytes = src.size();
  try {
    hostgpu::r36nl::Span r36_p("parse", &name);   // (round 36 part R6, patch 0181)
    part = std::make_shared<ptx::Module>(ptx::parse(src));
  } catch (const Error& e) {
    if (e.code() == Err::UnsupportedPtx)
      throw Error::make(e.code(), e.message(), "\n  GPU profile: ", profile_.id);
    throw;
  }
  }
  if (part->entries.size() != 1) throw Error::make(Err::Internal, "kernel '", name, "' parsed to ", part->entries.size(), " entries");
  // Function pointers are indexes into the whole module's functions (see
  // load_module), so the kernel's table is laid out that way too; a function
  // it cannot reach stays empty, and a call through it says so.
  ptx::EntryFn& fn = part->entries.front();
  std::unordered_map<std::string, std::shared_ptr<const ptx::EntryFn>> by_name;
  for (const auto& f : part->funcs) by_name[f->name] = f;
  fn.module_funcs.assign(lz.func_order.size(), nullptr);
  for (size_t i = 0; i < lz.func_order.size(); ++i)
    if (auto it = by_name.find(lz.func_order[i]); it != by_name.end()) fn.module_funcs[i] = it->second;
  fn.module_entry_names = lz.entry_order;
  fn.card = lm.card;
  for (auto& [va, k] : lm.kernels)
    if (!k && va == lm.symbols.at(name)) k = &fn;
  forget_kernel_table();
  lz.parsed.emplace(name, part);
  // The kernels this one launches from the device (dynamic parallelism) have
  // to be in the launch's kernel table, so they are parsed now too.
  for (const std::string& child : children)
    if (!lz.parsed.count(child)) lazy_function(lm, child);
  if (lz.digest && hostgpu::r36nl::keep_on() && hostgpu::turbo_selected()) hostgpu::r36nl::keep().used(lz.digest, name);   // (round 36 part R6, patch 0181)
  offer_siblings(lm.lazy, name);
  return &fn;
}

const exec::SymbolTable* Device::symbols(uint64_t module_id) const {
  if (const LoadedModule* lm = find_module(module_id)) return &lm->symbols;
  throw Error::make(Err::NotFound, "module handle ", module_id, " is not loaded on device ", ordinal_);
}

void Device::rebind_global(uint64_t module_id, const std::string& name, uint64_t addr) {
  if (LoadedModule* found = find_module(module_id)) {
    LoadedModule& lm = *found;
    const auto it = lm.symbols.find(name);
    if (it == lm.symbols.end() || !lm.mod)
      throw Error::make(Err::NotFound, "module ", module_id, " has no global '", name, "'");
    it->second = addr;
    if (hostgpu::r36lp::on()) unload_epoch_.fetch_add(1, std::memory_order_release);   // (patch 0184: a launch site keeps what it found of the module's table)
    if (memo_) memo_->on_poison("rebind_global");   // the module's variable now lives somewhere the history does not describe
    {
      std::lock_guard<std::mutex> g(memo_modules_mu_);
      if (const auto m = memo_modules_.find(&lm.symbols); m != memo_modules_.end()) m->second.globals_built = false;
    }
    if (lm.sass) {   // a cubin: its code and banks hold the address, patched again
      sass::rebind(*lm.sass, mem_, name, addr);
      return;
    }
    // A global initialised with this one's address now holds the new one.
    for (const auto& g : lm.mod->globals)
      for (const auto& si : g.init_symbols)
        if (si.name == name) {
          const uint64_t room = g.size > si.offset ? g.size - si.offset : 0;
          const uint64_t bytes = room < sizeof(uint64_t) ? room : sizeof(uint64_t);
          if (bytes) mem_.write(lm.symbols.at(g.name) + si.offset, &addr, bytes);
        }
    return;
  }
  throw Error::make(Err::NotFound, "module handle ", module_id, " is not loaded on device ", ordinal_);
}

std::vector<std::string> Device::managed_globals(uint64_t module_id) const {
  if (const LoadedModule* found = find_module(module_id)) {
    const LoadedModule& lm = *found;
    if (lm.sass) return lm.sass->managed;
    std::vector<std::string> out;
    if (lm.mod)
      for (const auto& g : lm.mod->globals)
        if (g.managed) out.push_back(g.name);
    return out;
  }
  throw Error::make(Err::NotFound, "module handle ", module_id, " is not loaded on device ", ordinal_);
}

bool Device::global(uint64_t module_id, const std::string& name, uint64_t* addr, uint64_t* size) const {
  if (const LoadedModule* found = find_module(module_id)) {
    const LoadedModule& lm = *found;
    const auto it = lm.symbols.find(name);
    if (it == lm.symbols.end() || !lm.mod) return false;
    if (lm.sass) {   // a cubin's variables
      const auto sz = lm.sass->symbol_size.find(name);
      if (sz == lm.sass->symbol_size.end()) return false;
      if (addr) *addr = it->second;
      if (size) *size = sz->second;
      return true;
    }
    for (const auto& g : lm.mod->globals)
      if (g.name == name) {
        if (addr) *addr = it->second;
        if (size) *size = g.size;
        return true;
      }
    return false;
  }
  throw Error::make(Err::NotFound, "module handle ", module_id, " is not loaded on device ", ordinal_);
}

std::vector<std::string> Device::kernel_names(uint64_t module_id) const {
  std::vector<std::string> names;
  if (const LoadedModule* found = find_module(module_id)) {
    const LoadedModule& lm = *found;
    if (lm.lazy) {
      std::lock_guard<std::recursive_mutex> lock(lm.lazy->mu);
      names.assign(lm.lazy->entry_order.begin(), lm.lazy->entry_order.end());
    } else if (lm.mod) {
      for (const auto& e : lm.mod->entries) names.push_back(e.name);
    }
  }
  return names;
}

bool Device::has_kernel(uint64_t module_id, const std::string& name) const {
  const LoadedModule* found = find_module(module_id);
  if (!found || !found->mod) return false;
  const LoadedModule& lm = *found;
  for (const auto& e : lm.mod->entries)
    if (e.name == name) return true;
  if (!lm.lazy) return false;
  try {  // a lazy module parses the kernel on lookup, and says when there is none
    return get_function(module_id, name) != nullptr;
  } catch (const Error&) {
    return false;
  }
}

// The "by opcode" line of the counters report: the ten most-issued opcodes,
// most-used first, and how many more there were. Opcode ids are handed out in
// the order the parser first meets a mnemonic, which depends on which kernels
// were parsed first (a lazily parsed module meets them as kernels are looked
// up), so equal counts are ordered by name: the line is the same whichever way
// a module was parsed.
std::string opcode_summary(const std::vector<uint64_t>& issues, const std::vector<std::string>& names) {
  std::vector<std::pair<uint64_t, std::string>> ops;
  for (size_t i = 1; i < issues.size() && i < names.size(); ++i)
    if (issues[i]) ops.emplace_back(issues[i], names[i]);
  if (ops.empty()) return {};
  std::sort(ops.begin(), ops.end(), [](const auto& a, const auto& b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  });
  std::string line = "    by opcode";
  const size_t show = std::min<size_t>(ops.size(), 10);
  for (size_t i = 0; i < show; ++i)
    line += " " + ops[i].second + "=" + std::to_string(ops[i].first);
  if (ops.size() > show) line += "  (+" + std::to_string(ops.size() - show) + " more)";
  return line;
}

namespace {

// VGPU_COUNTERS=1 prints the per-launch counters. These are exact counts of
// what executed, not samples: a simulator can report every instruction and
// every memory access, which is the one thing hardware counters cannot do.
// Nothing here is timing-derived, because there is no timing model to derive
// it from.
bool counters_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("VGPU_COUNTERS");
    return e && e[0] && e[0] != '0';
  }();
  return on;
}

// One record per launch, as a line of JSON, for a tool that reads counters
// rather than a person: `vgpu ncu` sets VGPU_COUNTERS_FILE, runs the program,
// and reports from the file. Every counter is written under the name it has in
// LaunchStats, so the reader decides what each means rather than this file.
void record_counters(int device, const std::string& kernel, const exec::LaunchConfig& cfg,
                     const exec::LaunchStats& st) {
  static const char* path = std::getenv("VGPU_COUNTERS_FILE");
  if (!path || !*path) return;
  static std::mutex mu;
  static std::atomic<uint64_t> seq{0};
  char buf[4096];
  const auto u = [](uint64_t v) { return static_cast<unsigned long long>(v); };
  const int n = std::snprintf(
      buf, sizeof buf,
      "{\"launch\":%llu,\"pid\":%d,\"device\":%d,\"kernel\":\"%s\","
      "\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],"
      "\"blocks\":%llu,\"warps\":%llu,\"instructions\":%llu,\"thread_instructions\":%llu,"
      "\"global_loads\":%llu,\"global_stores\":%llu,"
      "\"global_bytes_read\":%llu,\"global_bytes_written\":%llu,"
      "\"shared_loads\":%llu,\"shared_stores\":%llu,"
      "\"shared_bytes_read\":%llu,\"shared_bytes_written\":%llu,"
      "\"global_sectors_ld\":%llu,\"global_sectors_st\":%llu,"
      "\"global_requests_ld\":%llu,\"global_requests_st\":%llu,"
      "\"shared_requests_ld\":%llu,\"shared_requests_st\":%llu,"
      "\"shared_bank_conflicts_ld\":%llu,\"shared_bank_conflicts_st\":%llu,"
      "\"global_bytes_ld\":%llu,\"global_bytes_st\":%llu}\n",
      u(seq.fetch_add(1)), static_cast<int>(getpid()), device, kernel.c_str(), cfg.grid[0],
      cfg.grid[1], cfg.grid[2], cfg.block[0], cfg.block[1], cfg.block[2], u(st.blocks),
      u(st.warps), u(st.instructions), u(st.thread_instructions), u(st.global_loads),
      u(st.global_stores), u(st.global_bytes_read), u(st.global_bytes_written),
      u(st.shared_loads), u(st.shared_stores), u(st.shared_bytes_read),
      u(st.shared_bytes_written), u(st.global_sectors_ld), u(st.global_sectors_st),
      u(st.global_requests_ld), u(st.global_requests_st), u(st.shared_requests_ld),
      u(st.shared_requests_st), u(st.shared_bank_conflicts_ld), u(st.shared_bank_conflicts_st),
      u(st.global_bytes_ld), u(st.global_bytes_st));
  if (n <= 0 || static_cast<size_t>(n) >= sizeof buf) return;   // a name too long to record
  std::lock_guard<std::mutex> lock(mu);
  if (std::FILE* f = std::fopen(path, "a")) {
    std::fwrite(buf, 1, static_cast<size_t>(n), f);
    std::fclose(f);
  }
}

void report_counters(int device, const std::string& kernel, const exec::LaunchConfig& cfg,
                     const exec::LaunchStats& st) {
  record_counters(device, kernel, cfg, st);
  if (!counters_enabled()) return;
  const double lanes = st.instructions ? static_cast<double>(st.thread_instructions) /
                                             static_cast<double>(st.instructions)
                                       : 0.0;
  // Sectors per request against the fewest a request of this shape could have
  // needed. 100% means every byte fetched was asked for; 25% means three
  // quarters of the traffic was the memory system rounding up to 32 bytes.
  const double sectors_per_request =
      st.global_requests ? static_cast<double>(st.global_sectors) /
                               static_cast<double>(st.global_requests)
                         : 0.0;
  const double ideal_sectors =
      st.global_requests
          ? static_cast<double>(st.global_bytes_read + st.global_bytes_written) / 32.0
          : 0.0;
  const auto cls = [&st](exec::InstClass c) { return st.inst_by_class[static_cast<size_t>(c)]; };
  const double coalescing_pct =
      st.global_sectors ? 100.0 * ideal_sectors / static_cast<double>(st.global_sectors) : 0.0;
  std::fprintf(stderr,
               "[vgpu][counters] %s  grid=%ux%ux%u block=%ux%ux%u\n"
               "    blocks=%llu warps=%llu\n"
               "    inst_executed=%llu  thread_inst_executed=%llu  lanes_active_avg=%.2f/32\n"
               "    divergent_branches=%llu  barriers=%llu  atomics=%llu (%llu B)\n"
               "    global  ld=%llu st=%llu  read=%llu B write=%llu B\n"
               "    shared  ld=%llu st=%llu  read=%llu B write=%llu B\n"
               "    local   ld=%llu st=%llu  read=%llu B write=%llu B\n"
               "    sectors global=%llu over %llu requests (%.2f per request, %.0f%% of ideal)\n"
               "    shared  bank_conflicts=%llu over %llu requests\n"
               "    mix     fp16=%llu fp32=%llu fp64=%llu int=%llu cvt=%llu\n"
               "            ctrl=%llu mem=%llu tensor=%llu misc=%llu  (tensor issues=%llu)\n",
               kernel.c_str(), cfg.grid[0], cfg.grid[1], cfg.grid[2], cfg.block[0], cfg.block[1],
               cfg.block[2], (unsigned long long)st.blocks, (unsigned long long)st.warps,
               (unsigned long long)st.instructions, (unsigned long long)st.thread_instructions,
               lanes, (unsigned long long)st.divergent_branches, (unsigned long long)st.barriers,
               (unsigned long long)st.atomics, (unsigned long long)st.atomic_bytes,
               (unsigned long long)st.global_loads,
               (unsigned long long)st.global_stores, (unsigned long long)st.global_bytes_read,
               (unsigned long long)st.global_bytes_written, (unsigned long long)st.shared_loads,
               (unsigned long long)st.shared_stores, (unsigned long long)st.shared_bytes_read,
               (unsigned long long)st.shared_bytes_written, (unsigned long long)st.local_loads,
               (unsigned long long)st.local_stores,
               (unsigned long long)st.local_bytes_read,
               (unsigned long long)st.local_bytes_written,
               (unsigned long long)st.global_sectors, (unsigned long long)st.global_requests,
               sectors_per_request, coalescing_pct,
               (unsigned long long)st.shared_bank_conflicts,
               (unsigned long long)st.shared_requests,
               (unsigned long long)cls(exec::InstClass::Fp16),
               (unsigned long long)cls(exec::InstClass::Fp32),
               (unsigned long long)cls(exec::InstClass::Fp64),
               (unsigned long long)cls(exec::InstClass::Integer),
               (unsigned long long)cls(exec::InstClass::BitConvert),
               (unsigned long long)cls(exec::InstClass::Control),
               (unsigned long long)cls(exec::InstClass::Memory),
               (unsigned long long)cls(exec::InstClass::Tensor),
               (unsigned long long)cls(exec::InstClass::Misc),
               (unsigned long long)st.tensor_instructions);

  // Per-opcode issues, most-used first. The class histogram says a kernel is
  // memory-heavy; this says it is memory-heavy because of ld.global.nc, which
  // is the difference between a number and a lead. Truncated because a long
  // tail of ones is noise, and the total says what was left out.
  const std::string line = opcode_summary(st.inst_by_opcode, ptx::opcode_names());
  if (!line.empty()) std::fprintf(stderr, "%s\n", line.c_str());
}

}  // namespace

// Takes faults armed with `vgpu fault arm` on this device's kernel accesses. A
// corrected error is counted and the access goes on; an uncorrectable one is
// counted, logged as the driver logs it (Xid 48, then 63 for the page or row
// it takes out of service when it is in device memory), and ends the kernel;
// a bit flip corrupts the value silently -- on a store, the value written, so
// every later read finds it. Accesses on several host threads may race to take
// the last armed fault; ArmedFaults::take lets exactly one have it.
class FaultHook final : public MemoryManager::AccessFault {
 public:
  FaultHook(const DeviceProfile& p, int ordinal) : faults_(identify(p, ordinal)) {
    load_pending = faults_.pending(ras::Target::Load);
    store_pending = faults_.pending(ras::Target::Store);
    shared_pending = faults_.pending(ras::Target::Shared);
    stuck_pending = faults_.stuck_pending();
    alu_pending = faults_.pending(ras::Target::Alu);
    copy_pending = faults_.pending(ras::Target::Copy);
  }

  // A GPU that has fallen off the bus runs nothing.
  void check_lost(const std::string& kernel) {
    if (faults_.lost())
      throw Error::make(Err::DeviceLost, "kernel '", kernel,
                        "' was not run: the GPU has fallen off the bus (`vgpu fault lose`)");
  }

  // A hang armed for this launch: it stalls the launch, with the device shown
  // fully busy as a hung card is, for `seconds` -- or, with 0, until the
  // process is stopped -- and then fails it the way a timed-out launch fails.
  void maybe_hang(const std::string& kernel, telemetry::Publisher* pub, uint32_t ord) {
    uint64_t seconds = 0;
    if (!faults_.take_hang(&seconds)) return;
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
      std::this_thread::sleep_for(std::chrono::milliseconds(250));
      if (pub) pub->note_kernel(ord, 0.25);
      const double waited =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      if (seconds && waited >= static_cast<double>(seconds)) break;
    }
    if (pub) pub->note_kernel(ord, 0.0);
    ras::report_xid(uuid_, bus_id_, 8,
                    "pid=" + std::to_string(::getpid()) + ", name=" + process_name(),
                    "GPU stopped processing");
    throw Error::make(Err::ExecLimit, "kernel '", kernel, "' hung for ", seconds,
                      " s and was stopped (armed with `vgpu fault arm --hang`)");
  }

  // A kernel that faulted on its own -- a bad address, a misaligned access --
  // is logged the way the driver logs it: Xid 31 for an address the MMU has no
  // mapping for, Xid 13 for an exception the SM raises itself. Faults this
  // simulator finds that hardware would not (a data race, an uninitialized
  // register) and ones logged where they happen (ECC, hangs) are not logged.
  void report_kernel_fault(const Error& e) {
    const std::string& m = e.message();
    const std::string who = "pid=" + std::to_string(::getpid()) + ", name=" + process_name();
    const bool on_chip = m.rfind("shared memory", 0) == 0 || m.rfind("local memory", 0) == 0;
    switch (e.code()) {
      case Err::InvalidPointer:
      case Err::UseAfterFree:
      case Err::OutOfBounds: {
        if (on_chip) {
          ras::report_xid(uuid_, bus_id_, 13, who,
                          "Graphics SM Warp Exception on (GPC 0, TPC 0, SM 0): Out Of Range Address");
          return;
        }
        // The page the access fell in, printed as the driver prints it.
        uint64_t addr = 0;
        if (const size_t at = m.find(" at 0x"); at != std::string::npos)
          addr = std::strtoull(m.c_str() + at + 4, nullptr, 16);
        char where[32];
        std::snprintf(where, sizeof where, "0x%llx_%08llx",
                      static_cast<unsigned long long>(addr >> 32),
                      static_cast<unsigned long long>(addr & 0xFFFFF000u));
        // Past the end of an allocation, inside its last page, is a page with
        // no valid entry; anywhere else no page table covers the address.
        const char* type = e.code() == Err::OutOfBounds ? "FAULT_PTE" : "FAULT_PDE";
        const char* access = m.find("write") != std::string::npos ? "ACCESS_TYPE_VIRT_WRITE"
                                                                   : "ACCESS_TYPE_VIRT_READ";
        ras::report_xid(uuid_, bus_id_, 31, who,
                        std::string("Ch 00000008, intr 00000000. MMU Fault: ENGINE GRAPHICS GPC0 "
                                    "GPCCLIENT_T1_0 faulted @ ") +
                            where + ". Fault is of type " + type + " " + access);
        return;
      }
      case Err::MisalignedAccess:
        ras::report_xid(uuid_, bus_id_, 13, who,
                        "Graphics SM Warp Exception on (GPC 0, TPC 0, SM 0): Misaligned Address");
        return;
      default:
        return;
    }
  }

  uint64_t on_load(uint64_t addr, uint32_t size, uint64_t value) override {
    return take(ras::Target::Load, addr, size, value);
  }
  uint64_t on_store(uint64_t addr, uint32_t size, uint64_t value) override {
    return take(ras::Target::Store, addr, size, value);
  }
  uint64_t on_shared_load(uint64_t offset, uint32_t size, uint64_t value) override {
    return take(ras::Target::Shared, offset, size, value);
  }
  void on_read(uint64_t offset, uint8_t* bytes, uint64_t len) override {
    faults_.apply_stuck(offset, bytes, len);
  }
  void on_copy(uint64_t addr, uint8_t* bytes, uint64_t len) override {
    switch (faults_.take(ras::Target::Copy)) {
      case ras::Armed::Corrected:
        ras::inject_ecc(uuid_, ras::Severity::Corrected, ras::Location::DeviceMemory, 1, scheme_);
        return;
      case ras::Armed::Bitflip: {
        // One bit of one byte of what this copy delivers; memory keeps its value.
        const uint64_t n = flips_.fetch_add(1);
        bytes[(n * 2654435761u) % len] ^= static_cast<uint8_t>(1u << (n % 8));
        faults_.note_bitflip();
        return;
      }
      case ras::Armed::Uncorrected:
        uncorrectable_in_memory(addr, " during a copy");
      default:
        return;
    }
  }

  // A flip in the upper half of the result's bits -- an integer's high bits, a
  // float's exponent or leading mantissa -- so the error is one a result check
  // can see rather than a last-place difference inside its tolerance.
  uint64_t on_alu(uint64_t value, uint32_t bits) override {
    if (faults_.take(ras::Target::Alu) != ras::Armed::Bitflip) return value;
    const uint32_t half = std::max(bits / 2, 1u);
    const uint32_t bit = bits - 2 - static_cast<uint32_t>(flips_.fetch_add(1) % (half - 1 ? half - 1 : 1));
    faults_.note_bitflip();
    return value ^ (uint64_t{1} << bit);
  }

 private:
  uint64_t take(ras::Target at, uint64_t addr, uint32_t size, uint64_t value) {
    // Shared memory and L1 are one SRAM in the SM: its errors are the L1
    // cache's, and no page or row of device memory is taken out of service.
    const bool shared = at == ras::Target::Shared;
    const ras::Location where = shared ? ras::Location::L1Cache : ras::Location::DeviceMemory;
    switch (faults_.take(at)) {
      case ras::Armed::None:
      case ras::Armed::Hang:
        return value;
      case ras::Armed::Corrected:
        ras::inject_ecc(uuid_, ras::Severity::Corrected, where, 1, scheme_);
        return value;
      case ras::Armed::Bitflip: {
        const uint32_t bit = static_cast<uint32_t>((addr * 8 + flips_.fetch_add(1)) % (size * 8u));
        faults_.note_bitflip();
        return value ^ (uint64_t{1} << bit);
      }
      case ras::Armed::Uncorrected:
        break;
    }
    if (!shared) uncorrectable_in_memory(addr, "");
    ras::inject_ecc(uuid_, ras::Severity::Uncorrected, where, 1, scheme_);
    char at_text[32];
    std::snprintf(at_text, sizeof at_text, "0x%llx", static_cast<unsigned long long>(addr));
    ras::report_xid(uuid_, bus_id_, 48, "pid=" + std::to_string(::getpid()) + ", name=" + process_name(),
                    "An uncorrectable double bit error (DBE) has been detected on GPU in the SM "
                    "L1 cache.");
    throw Error::make(Err::EccUncorrectable, "uncorrectable ECC error in shared memory at offset ",
                      at_text, " (armed with `vgpu fault arm --on shared`)");
  }

  // An uncorrectable error in device memory, taken by a kernel's load or by a
  // copy: counted, logged as Xid 48 and then Xid 63 for the page or row it
  // takes out of service, and the operation fails.
  [[noreturn]] void uncorrectable_in_memory(uint64_t addr, const char* during) {
    ras::inject_ecc(uuid_, ras::Severity::Uncorrected, ras::Location::DeviceMemory, 1, scheme_);
    ras::report_xid(uuid_, bus_id_, 48, "pid=" + std::to_string(::getpid()) + ", name=" + process_name(),
                    "An uncorrectable double bit error (DBE) has been detected on GPU "
                    "in the framebuffer at partition 0, subpartition 0.");
    if (scheme_ == ras::Retirement::Pages)
      ras::report_xid(uuid_, bus_id_, 63, "",
                      "ECC page retirement recording event: a page is pending "
                      "retirement, reboot to activate.");
    else if (scheme_ == ras::Retirement::Rows)
      ras::report_xid(uuid_, bus_id_, 63, "",
                      "Row Remapper: New row marked for remapping, reset gpu to activate.");
    char at_text[32];
    std::snprintf(at_text, sizeof at_text, "0x%llx", static_cast<unsigned long long>(addr));
    throw Error::make(Err::EccUncorrectable, "uncorrectable ECC error in device memory at ", at_text,
                      during, " (armed with `vgpu fault arm`)");
  }

  // The device's UUID and bus id, the ones nvidia-smi reports, and the way it
  // takes failing memory out of service.
  std::string identify(const DeviceProfile& p, int ordinal) {
    telemetry::DeviceSample d{};
    telemetry::describe_device(p, ordinal, &d);
    uuid_ = d.uuid;
    bus_id_ = d.bus_id;
    scheme_ = static_cast<ras::Retirement>(d.memory_retirement);
    return uuid_;
  }
  static std::string process_name() {
    std::string name = "<unknown>";
    if (std::FILE* f = std::fopen("/proc/self/comm", "r")) {
      char buf[64] = {0};
      if (std::fgets(buf, sizeof buf, f)) {
        name = buf;
        while (!name.empty() && (name.back() == '\n' || name.back() == '\r')) name.pop_back();
      }
      std::fclose(f);
    }
    return name;
  }

  std::string uuid_, bus_id_;
  ras::Retirement scheme_ = ras::Retirement::None;
  ras::ArmedFaults faults_;
  std::atomic<uint64_t> flips_{0};
};

void Device::enable_memo(const memo::Config& cfg) {
  mem_.set_memo_sink(nullptr);
  memo_.reset();
  if (!cfg.enabled || profile_.vendor != "nvidia") return;
  memo_ = std::make_unique<memo::DeviceMemo>(mem_, cfg, profile_);
  mem_.set_memo_sink(memo_.get());
}

Device::Device(DeviceProfile profile, int ordinal, telemetry::Publisher* telemetry, int physical)
    : profile_(std::move(profile)), ordinal_(ordinal), physical_(physical < 0 ? ordinal : physical),
      mem_(profile_.vram_bytes, static_cast<uint32_t>(physical_)), telemetry_(telemetry) {
  host_stats_start();   // VGPU_HOST_STATS (vgpu/host_stats.hpp)
  backing::tune_host_heap();   // glibc's heap thresholds (vgpu/memory_backing.hpp, #551)
  if (const char* c = std::getenv("VGPU_LAUNCH_CACHE"); c && c[0] == '0' && c[1] == 0) launch_cache_ = false;
  // AMD's HIP allocates device memory by the 4 KB page (MemoryManager::
  // set_page_size says what that lets a kernel read).
  if (profile_.vendor == "amd") mem_.set_page_size(4096);
  // cudaMalloc's pointers are as aligned as a texture asks (cudaDeviceProp::textureAlignment, 512 bytes).
  if (profile_.vendor == "nvidia") mem_.set_alloc_alignment(512);
  if (telemetry_) {
    int ord = physical_;
    telemetry::Publisher* pub = telemetry_;
    mem_.set_usage_observer(
        [pub, ord](uint64_t used) { pub->note_memory(static_cast<uint32_t>(ord), used); });
  }
  install_fault_hook();
  if (const char* fh = std::getenv("VGPU_MEMO_FINAL_HASH"); fh && *fh) memo::final_hash_register(&mem_);
  // VGPU_MEMO=1: launch-level result caching (vgpu/runtime/memo.hpp). Not with a real GPU in the loop.
  if (const memo::Config mc = memo::Config::from_env(); mc.enabled && !std::getenv("VGPU_HOST_GPU") && !std::getenv("VGPU_HOSTGPU_CAPTURE")) enable_memo(mc);
  if (profile_.vendor == "nvidia" && std::getenv("VGPU_HOST_GPU")) hostgpu::Runtime::prestart(profile_, ordinal_, physical_);   // (turbo with FIT=1: the card's driver starts while the program sets up)
  // Round 36 part L (patch 0161, docs/router-r36.md), VGPU_HOST_GPU_HOSTMEMO: a run the router planned on the CPU side alone caches its launches as a
  // run without a card does, until something starts the driver (launch below).
  if (profile_.vendor == "nvidia" && std::getenv("VGPU_HOST_GPU") && !std::getenv("VGPU_HOSTGPU_CAPTURE") && hostgpu::r36rt::hostmemo_on([](const char* n) -> const char* { return std::getenv(n); })) {
    hostgpu::Runtime* const hg = hostgpu::Runtime::for_device(profile_, ordinal_, physical_);
    if (hg && hg->r36_host_only()) {
      memo::Config mc = memo::Config::from_env();
      mc.enabled = true;
      mc.dir = hostgpu::r36rt::memo_dir(std::getenv("VGPU_MEMO_DIR"), std::getenv("XDG_CACHE_HOME"), std::getenv("HOME"));
      if (const size_t cut = mc.dir.rfind('/'); cut != std::string::npos && cut > 0) ::mkdir(mc.dir.substr(0, cut).c_str(), 0777);   // (the cache makes the last part)
      enable_memo(mc);
      r36_hostmemo_ = memo_ != nullptr;
    }
  }
}

Device::~Device() {
  memo::final_hash_write(&mem_);
  mem_.set_memo_sink(nullptr);
}

void Device::install_fault_hook() {
  // Without a writable runtime directory no fault can be armed for this device;
  // everything else works exactly as before.
  try {
    fault_ = std::make_unique<FaultHook>(profile_, physical_);
    mem_.set_access_fault(fault_.get());
  } catch (const std::exception&) {
    fault_.reset();
  }
}

std::shared_ptr<const exec::KernelTable> Device::kernel_table() const {
  std::lock_guard<std::mutex> lock(kernel_table_mu_);
  if (kernel_table_) return kernel_table_;
  auto table = std::make_shared<exec::KernelTable>();
  for (const auto& lm : modules_) {
    const int arch = lm.mod ? target_arch(lm.mod->target) : 0;
    const uint64_t user = module_user_constants(lm);
    for (const auto& [va, fn] : lm.kernels)
      if (fn) (*table)[va] = exec::KernelRef{fn, &lm.symbols, arch, kernel_constants(lm, user, fn->name)};
  }
  if (!launch_cache_) return table;   // VGPU_LAUNCH_CACHE=0: built for this launch alone, as it always was
  kernel_table_ = std::move(table);
  return kernel_table_;
}

// Called after anything that changes what kernel_table() would hold. After,
// not before: a table built while the change was being made is dropped too.
void Device::forget_kernel_table() const {
  std::lock_guard<std::mutex> lock(kernel_table_mu_);
  kernel_table_.reset();
}

void Device::launch(const ptx::EntryFn& fn, const exec::LaunchConfig& in_cfg,
                    const std::vector<std::vector<uint8_t>>& args, const exec::SymbolTable* syms) {
  // Texture objects belong to the device, so the launch does not have to be
  // told about them by every caller. A caller that set them explicitly keeps
  // its own table.
  exec::LaunchConfig cfg = in_cfg;
  cfg.device_ordinal = ordinal_;
  cfg.device_count = device_count_;
  // Peer accesses of the kernel (loads and stores through a peer pointer) become NVLink traffic when the launch ends, however it ends.
  struct PeerFlush {
    Device* d;
    ~PeerFlush() { d->flush_peer_access(); }
  } peer_flush{this};
  if (!cfg.textures && !textures_.empty()) cfg.textures = &textures_;
  // Every kernel loaded on the device, for the child grids a kernel launches.
  std::shared_ptr<const exec::KernelTable> kernels;
  if (!cfg.kernels) {
    kernels = kernel_table();
    cfg.kernels = kernels.get();
  }
  if (fault_) {
    fault_->check_lost(fn.name);
    fault_->maybe_hang(fn.name, telemetry_, static_cast<uint32_t>(physical_));
  }
  try {
    HostGpuCapture& cap = hostgpu_capture();
    uint64_t cap_seq = ~0ull;
    if (cap.dir && *cap.dir) {
      std::lock_guard<std::mutex> g(cap.mu);
      if (cap.seen[fn.name]++ < cap.per_kernel) {
        cap_seq = cap.seq++;
        char p[600];
        std::snprintf(p, sizeof p, "%s/%06llu.pre", cap.dir, static_cast<unsigned long long>(cap_seq));
        if (!dump_memory(mem_, p, cap.max_bytes)) cap_seq = ~0ull;
        else {
          std::snprintf(p, sizeof p, "%s/%06llu.meta", cap.dir, static_cast<unsigned long long>(cap_seq));
          if (FILE* m = std::fopen(p, "w")) {
            std::fprintf(m, "kernel %s\ngrid %u %u %u\nblock %u %u %u\nshared %u\nnargs %zu\n", fn.name.c_str(), cfg.grid[0], cfg.grid[1],
                         cfg.grid[2], cfg.block[0], cfg.block[1], cfg.block[2], cfg.shared_bytes, args.size());
            for (const auto& a : args) {
              std::fprintf(m, "arg %zu ", a.size());
              for (uint8_t b : a) std::fprintf(m, "%02x", b);
              std::fprintf(m, "\n");
            }
            std::fclose(m);
          }
        }
      }
    }
    const auto cap_t0 = std::chrono::steady_clock::now();
    // VGPU_HOST_GPU=exact: the launch may run on the machine's real GPU (vgpu/host_gpu_rt.hpp); null when the mode is off.
    hostgpu::Runtime* const hg = hostgpu::Runtime::for_device(profile_, ordinal_, physical_);
    // Turbo mode's fit check knows the CARD's limits, not the simulated profile's: a launch the simulated profile refuses (more shared memory, threads, registers or grid than
    // it allows, a cluster it lacks) is refused as the plain simulator refuses it, with the same error, before the card is asked. (Exact mode's card is the profile.)
    // (a grid or block with a zero dimension is the mode's own to refuse, with its own log line, and the simulator then gives its error)
    if (hg && hg->turbo() && !hostgpu::launch_shape_empty(cfg.grid.data(), cfg.block.data()) && !hg->keeps_at_once(fn, cfg, args)) check_launch(fn, cfg);   // (round 23)
    // Round 28 part T (patch 0076, docs/fusion-r28.md), turbo mode with VGPU_HOST_GPU_FUSION=1: a ggml-cuda fused kernel launched with its output on its
    // input runs on a private copy of that input (vgpu/runtime/host_gpu_r28_fusion_cpu.hpp). Here for a verify run (the copy before either side runs);
    // below for a launch the card left to the CPU side (the card makes its own copy for a launch it runs). Not while launches are captured.
    const bool r28f_turbo = (hg ? hg->turbo() : simd::turbo::cpu_turbo_enabled()) && !(cap.dir && *cap.dir);
    const auto r28f_again = [&](const std::vector<std::vector<uint8_t>>& with_copy) { launch(fn, in_cfg, with_copy, syms); };
    if (r28fusion::cpu_take(fn.name, cfg.grid.data(), args, mem_, r28f_turbo, true, r28f_again)) return;
    hostgpu::r34lc::stamp(hostgpu::r34lc::kDevice);
    if (hg && !r28fusion::skip_card() && hg->try_launch(fn, cfg, args, mem_, syms)) {
      if (telemetry_) telemetry_->note_kernel(static_cast<uint32_t>(physical_), 0.0);
      return;
    }
    const exec::HostCardScope r39_card(hg && hg->card_in_use());   // (patch 0248: the simulator has the launch, or a sample of it)
    // Host-GPU mode: the first blocks of a launch nothing is known of are timed in a forked copy of the process, and what they say may send the
    // launch to the card (vgpu/host_gpu.hpp "The first blocks of a launch, timed"). Nothing of the sample exists in this process afterwards.
    if (hostgpu::Runtime::SamplePlan plan; hg && !r28fusion::skip_card() && hg->sample_plan(fn, &plan)) {
      hostgpu::Runtime::SampleRun run;
      run.driver_started_at_fork = hg->driver_start_begun();
      run.part.block_limit_s = plan.block_limit_s;   // (bounded blocks, Round sp75: the copy's LaunchPart takes these three from here)
      run.part.block_cap_s = plan.block_cap_s;
      run.part.need_s = plan.need_s;
      run.answered = sample_in_copy(fn, cfg, args, syms, plan.limit, plan.stride, plan.budget_s, plan.timeout_s, plan.probe, &run.part, &run.wall_s, &run.fork_s,
                                    run.driver_started_at_fork ? hg : nullptr);
      if (hg->sample_decide(fn, cfg, args, mem_, run)) {
        if (telemetry_) telemetry_->note_kernel(static_cast<uint32_t>(physical_), 0.0);
        digest_launch(mem_, fn.name, args);
        return;
      }
    }
    if (r28fusion::cpu_take(fn.name, cfg.grid.data(), args, mem_, r28f_turbo, false, r28f_again)) return;   // (patch 0076: the CPU side has the launch)
    // (patch 0060: an empty grid touches no memory; with VGPU_HOST_GPU_ALL the host paths below go first, through the gate, host_gpu_rt.hpp host_paths_gated)
    const bool hg_gated = hg && hg->host_paths_gated(), hg_empty = hostgpu::launch_shape_empty(cfg.grid.data(), cfg.block.data());
    if (hg && !hg_gated && !hg_empty) hg->before_simulated(mem_);
    // CPU turbo, patch 0033 (docs/ergo-ri.md): a launch of one of PyTorch's pure copy kernels is a host memory operation, with the bytes the
    // kernel would leave (vgpu/runtime/turbo_copy.hpp). The launch checks come first, so a launch the simulator refuses is refused the same.
    // Not while launches are captured. Round 18 (patch 0036, docs/card-rule.md section 2): also with a card in turbo mode, for a launch the card did not
    // take: the copy is then the simulator's side of the launch, reported to the host-GPU runtime as a simulated launch is (note_simulated: what was
    // written is the simulator's from here on). Until round 18 a visible card turned this off, and PyTorch's copy kernels ran in the simulator: 15 % of
    // mini-Ergo's decode on the RTX PRO 6000. Exact mode keeps it off.
    turbo_copy::Plan copy_plan;
    turbo_copy::Outcome copy = turbo_copy::Outcome::No;
    static const bool copy_with_card = [] {
      const char* v = std::getenv("VGPU_HOST_GPU_TURBO_COPY");
      return !(v && v[0] == '0' && !v[1]);
    }();
    if ((!hg || (hg->turbo() && copy_with_card)) && !(cap.dir && *cap.dir) && simd::turbo::cpu_turbo_enabled()) {
      copy = turbo_copy::consider(fn.name, fn.sass ? fn.sass->uid.key() : fn.uid.key(), cfg.grid.data(), cfg.block.data(), args,
                                  &copy_plan);
      if (copy == turbo_copy::Outcome::Host) {
        check_launch(fn, cfg);
        const auto copy_t0 = std::chrono::steady_clock::now();
        if (turbo_copy::run(fn.name, copy_plan, mem_)) {
          hostgpu::r26_note_host_path();   // (patch 0060)
          if (hg) hg->note_simulated(fn, cfg, std::chrono::duration<double>(std::chrono::steady_clock::now() - copy_t0).count(), &mem_, &args);
          if (telemetry_) telemetry_->note_kernel(static_cast<uint32_t>(physical_), 0.0);
          digest_launch(mem_, fn.name, args);
          return;
        }
      }
    }
    // CPU turbo, patch 0041 (docs/ergo-moe-route.md): the routing kernels of a PyTorch MoE expert loop (nonzero's cub kernels and
    // write_indices, index_add_'s scatter add) as host operations with the simulator's bytes (vgpu/runtime/turbo_route.hpp). As 0033.
    turbo_route::Result route_plan;
    turbo_route::Outcome route = turbo_route::Outcome::No;
    // (round 23, patch 0050, docs/card-rows.md: also with a card in turbo mode, as 0033's copies since round 18; VGPU_HOST_GPU_TURBO_ROUTE=0 turns that off)
    static const bool route_with_card = [] { const char* v = std::getenv("VGPU_HOST_GPU_TURBO_ROUTE"); return !(v && v[0] == '0' && !v[1]); }();
    if (copy == turbo_copy::Outcome::No && (!hg || (hg->turbo() && route_with_card)) && !(cap.dir && *cap.dir) && simd::turbo::cpu_turbo_enabled()) {
      route = turbo_route::consider(fn.name, fn.sass ? fn.sass->uid.key() : fn.uid.key(), cfg.grid.data(), cfg.block.data(),
                                    args, mem_, &route_plan);
      if (route == turbo_route::Outcome::Host) {
        check_launch(fn, cfg);
        const auto route_t0 = std::chrono::steady_clock::now();
        turbo_route::apply(fn.name, route_plan, mem_);
        hostgpu::r26_note_host_path();   // (patch 0060)
        if (hg) hg->note_simulated(fn, cfg, std::chrono::duration<double>(std::chrono::steady_clock::now() - route_t0).count(), &mem_, &args);
        if (telemetry_) telemetry_->note_kernel(static_cast<uint32_t>(physical_), 0.0);
        digest_launch(mem_, fn.name, args);
        return;
      }
    }
    // CPU turbo, patch 0053 (docs/qwen4-cat.md): torch.cat's other three kernels (CatArrayBatchedCopy, _contig, _alignedK_contig; 0033
    // has the vectorized one) as host memory operations with the simulator's bytes (vgpu/runtime/turbo_cat.hpp). As 0033.
    turbo_cat::Plan cat_plan;
    turbo_cat::Outcome cat = turbo_cat::Outcome::No;
    if (copy == turbo_copy::Outcome::No && route == turbo_route::Outcome::No && !hg && !(cap.dir && *cap.dir) && simd::turbo::cpu_turbo_enabled()) {
      cat = turbo_cat::consider(fn.name, fn.sass ? fn.sass->uid.key() : fn.uid.key(), cfg.grid.data(), cfg.block.data(), args,
                                &cat_plan);
      if (cat == turbo_cat::Outcome::Host) {
        check_launch(fn, cfg);
        if (turbo_cat::run(fn.name, cat_plan, mem_)) {
          hostgpu::r26_note_host_path();   // (patch 0060)
          if (telemetry_) telemetry_->note_kernel(static_cast<uint32_t>(physical_), 0.0);
          digest_launch(mem_, fn.name, args);
          return;
        }
      }
    }
    if (hg_gated && !hg_empty) hg->before_simulated(mem_);   // (patch 0060: the interpreter reads without the gate)
    // Launch-level result caching (vgpu/runtime/memo.hpp): a stored result is applied instead of running the kernel.
    memo::Ticket mt;
    exec::LaunchStats mstats;
    if (r36_hostmemo_ && !(hg && hg->r36_host_only())) {   // (round 36 part L: the driver was started; the card's writes are not in the cache's history)
      r36_hostmemo_ = false;
      memo_->on_poison("card-started");
    }
    if (memo_ && (!hg || r36_hostmemo_) && !(cap.dir && *cap.dir)) {
      memo::KernelRef kr;
      const exec::LaunchEnv* env = cfg.env;
      exec::LaunchEnv own_env;
      if (!env) {
        own_env = exec::read_launch_env();
        env = &own_env;
      }
      MemoModule* mm = nullptr;
      std::lock_guard<std::mutex> g(memo_modules_mu_);
      if (syms) {
        const auto f = memo_modules_.find(syms);
        if (f != memo_modules_.end()) mm = &f->second;
      }
      if (mm) {
        if (!mm->globals_built) {
          mm->globals.clear();
          for (const auto& [name, va] : *syms)
            if (va >= kDeviceVaBase && va < kDeviceVaEnd) mm->globals.push_back(va);
          mm->globals_built = true;
        }
        kr.code = mm->code;
        kr.code_ok = mm->ok;
        kr.module_globals = &mm->globals;
        kr.symbols_known = true;
      }
      kr.name = &fn.name;
      kr.sass = fn.sass != nullptr;
      kr.fn = &fn;
      kr.cfg = &cfg;
      kr.args = &args;
      kr.env = env;
      kr.device_count = device_count_;
      const bool r36_replayed = memo_->begin(kr, mt, &mstats);
      if (r36_hostmemo_) {   // (round 36 part L)
        ++hostgpu::r36rt::memo_counts().asked;
        hostgpu::r36rt::memo_counts().replayed += r36_replayed;
      }
      if (r36_replayed) {
        report_counters(ordinal_, fn.name, cfg, mstats);
        if (telemetry_) telemetry_->note_kernel(static_cast<uint32_t>(physical_), 0.0);
        digest_launch(mem_, fn.name, args);
        return;
      }
    }
    const auto sim_t0 = std::chrono::steady_clock::now();   // after the card path: a verify run does both, and the simulator's time is this alone
    if (mt.active) {
      exec::LaunchStats rstats;
      try {
        memo::ScopeGuard engine(memo::kEngine);   // the launch's own stores are not events in the device's history
        run_kernel(fn, cfg, args, syms, &rstats);
      } catch (...) {
        memo_->abort(mt, "launch-threw");
        throw;
      }
      memo_->end(mt, rstats,
                 static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - sim_t0).count()));
    } else {
      run_kernel(fn, cfg, args, syms);
    }
    if (hg) hg->note_simulated(fn, cfg, std::chrono::duration<double>(std::chrono::steady_clock::now() - sim_t0).count(), &mem_, &args);
    if (copy == turbo_copy::Outcome::Verify) turbo_copy::check(fn.name, copy_plan, mem_);
    if (route == turbo_route::Outcome::Verify) turbo_route::check(fn.name, route_plan, mem_);
    if (cat == turbo_cat::Outcome::Verify) turbo_cat::check(fn.name, cat_plan, mem_);
    if (cap_seq != ~0ull) {
      char p[600];
      const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - cap_t0).count();
      std::snprintf(p, sizeof p, "%s/%06llu.time", cap.dir, static_cast<unsigned long long>(cap_seq));
      if (FILE* t = std::fopen(p, "w")) { std::fprintf(t, "%.9f\n", secs); std::fclose(t); }
      std::snprintf(p, sizeof p, "%s/%06llu.post", cap.dir, static_cast<unsigned long long>(cap_seq));
      dump_memory(mem_, p, cap.max_bytes);
      // VGPU_HOSTGPU_CAPTURE_STOP=<n>: the capture is the point; end the program once n launches are on disk.
      static const uint64_t stop = [] { const char* e = std::getenv("VGPU_HOSTGPU_CAPTURE_STOP"); return e ? std::strtoull(e, nullptr, 10) : 0ull; }();
      if (stop && cap_seq + 1 >= stop) std::_Exit(0);
    }
    digest_launch(mem_, fn.name, args);
  } catch (const Error& e) {
    hostgpu::note_launch_error(e);   // (round 37 part I, patch 0211)
    if (fault_) {
      try {
        fault_->report_kernel_fault(e);
      } catch (const std::exception&) {
        // No runtime directory to log to: the kernel's own error still stands.
      }
    }
    throw;
  }
}

// Runs the launch's first blocks in a forked copy of the process and returns what the copy measured. The copy has this thread alone (fork), runs the
// blocks on it, writes the part's times to a pipe and ends with _exit: no handler, destructor or buffered output of the program runs in it, and what
// it wrote to memory was its own (copy-on-write). A copy that does not answer within `timeout_s` (a lock another thread held when the process was
// forked, a first block that is longer than that) is ended, and the caller has no estimate.
namespace {
std::mutex g_copies_mu;
std::vector<pid_t> g_copies;   // sampled copies that answered and had not ended when last asked

// Reaps the sampled copies that have ended; with `wait`, waits for the others too (they have answered and are on their way out). Returns how
// many were still running when it was called.
size_t reap_sample_copies(bool wait) {
  std::lock_guard<std::mutex> g(g_copies_mu);
  size_t running = 0;
  for (size_t i = 0; i < g_copies.size();) {
    pid_t r = waitpid(g_copies[i], nullptr, WNOHANG);
    if (r == 0) {
      ++running;
      if (wait) {
        while ((r = waitpid(g_copies[i], nullptr, 0)) < 0 && errno == EINTR) {}
      }
    }
    if (r != 0) g_copies.erase(g_copies.begin() + static_cast<std::ptrdiff_t>(i));
    else ++i;
  }
  return running;
}
}  // namespace

bool Device::sample_in_copy(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args,
                            const exec::SymbolTable* syms, uint64_t limit, uint64_t stride, double budget_s, double timeout_s, const exec::BlockProbe* probe,
                            exec::LaunchPart* out, double* wall_s, double* fork_s, hostgpu::Runtime* driver_up) {
  *wall_s = *fork_s = 0;
  // Copies that answered are not waited for (a process takes a millisecond to be torn down): they are reaped at the next sample, and the mode's
  // exit handler waits for the ones still there (reap_sample_copies), so the process leaves no child behind.
  reap_sample_copies(false);
  struct Message {
    uint64_t next, total;
    uint32_t threads;
    double first_block_s, run_s, timed_s;
    // progress inside the blocks (Round sp61): what LaunchPart::probe's run read
    exec::BlockReading readings[exec::LaunchPart::kReadings];
    exec::TurnMeasure measure;
    uint64_t warps_followed, warps_unfollowed;
    // bounded blocks (Round sp75): the last block counted was stopped at the limit, and the limit used
    uint32_t unfinished;
    double block_limit_used_s;
  } msg{};
  const auto t0 = std::chrono::steady_clock::now();
  const auto since = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  int fds[2];
  if (pipe2(fds, O_CLOEXEC) != 0) return false;
  std::fflush(nullptr);   // (nothing buffered is in the copy to be written twice, whatever it does)
  const pid_t pid = fork();
  if (pid < 0) {
    close(fds[0]);
    close(fds[1]);
    return false;
  }
  if (pid == 0) {
    exec::g_sample_copy.store(true, std::memory_order_relaxed);
    // The driver is up in the process this is a copy of (Round sp76): the copy takes every chunk as its own before it runs a block, and ends
    // here, with no answer, if it cannot (vgpu/host_gpu_rt.hpp sample_copy_begin). It never calls the driver.
    if (driver_up && !driver_up->sample_copy_begin()) _exit(5);
    int status = 3;
    try {
      exec::LaunchPart part;
      part.limit = limit;
      part.stride = stride;
      part.budget_s = budget_s;
      part.probe = probe;
      part.block_limit_s = out->block_limit_s;   // In fields the caller set on `out` (bounded blocks, Round sp75)
      part.block_cap_s = out->block_cap_s;
      part.need_s = out->need_s;
      exec::LaunchConfig part_cfg = cfg;
      part_cfg.part = &part;
      run_kernel(fn, part_cfg, args, syms);
      msg.next = part.next;
      msg.total = part.total;
      msg.threads = part.threads;
      msg.first_block_s = part.first_block_s;
      msg.run_s = part.run_s;
      msg.timed_s = part.timed_s;
      std::copy(std::begin(part.readings), std::end(part.readings), std::begin(msg.readings));
      msg.measure = part.measure;
      msg.warps_followed = part.warps_followed;
      msg.warps_unfollowed = part.warps_unfollowed;
      msg.unfinished = part.unfinished ? 1 : 0;
      msg.block_limit_used_s = part.block_limit_used_s;
      status = write(fds[1], &msg, sizeof msg) == static_cast<ssize_t>(sizeof msg) ? 0 : 4;
    } catch (const std::exception& e) {
      // (a launch that faults says so when the simulator runs it for the program; here only under VGPU_HOST_GPU_LOG=2)
      if (const char* v = std::getenv("VGPU_HOST_GPU_LOG"); v && v[0] == '2') {
        const std::string text = std::string("host_gpu: the sampled blocks of ") + fn.name + " threw: " + e.what() + "\n";
        if (write(2, text.data(), text.size()) < 0) status = 3;
      }
    } catch (...) {
    }
    _exit(status);
  }
  *fork_s = since();
  close(fds[1]);
  size_t got = 0;
  for (;;) {
    const double left = timeout_s - since();
    if (left <= 0) break;
    pollfd p{fds[0], POLLIN, 0};
    const int r = poll(&p, 1, std::max(1, static_cast<int>(left * 1000)));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) break;
    const ssize_t n = read(fds[0], reinterpret_cast<char*>(&msg) + got, sizeof msg - got);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;   // (the copy ended without a whole answer)
    got += static_cast<size_t>(n);
    if (got == sizeof msg) break;
  }
  close(fds[0]);
  if (got != sizeof msg) {
    kill(pid, SIGKILL);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    // (what became of it, for the log: 3 is a launch that threw in the copy, 9 a copy that was ended for not answering, 5 a copy of a process
    // with the driver up that found a chunk only the card held)
    out->next = WIFEXITED(st) ? static_cast<uint64_t>(WEXITSTATUS(st)) : WIFSIGNALED(st) ? static_cast<uint64_t>(WTERMSIG(st)) : 0;
  } else if (waitpid(pid, nullptr, WNOHANG) == 0) {
    std::lock_guard<std::mutex> g(g_copies_mu);
    g_copies.push_back(pid);
  }
  if (got == sizeof msg) {
    out->next = msg.next;
    out->total = msg.total;
    out->threads = msg.threads;
    out->first_block_s = msg.first_block_s;
    out->run_s = msg.run_s;
    out->timed_s = msg.timed_s;
    std::copy(std::begin(msg.readings), std::end(msg.readings), std::begin(out->readings));
    out->measure = msg.measure;
    out->warps_followed = msg.warps_followed;
    out->warps_unfollowed = msg.warps_unfollowed;
    out->unfinished = msg.unfinished != 0;
    out->block_limit_used_s = msg.block_limit_used_s;
  }
  *wall_s = since();
  return got == sizeof msg;
}

bool Device::launch_repeat(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, const exec::SymbolTable* syms) {
  if (!textures_.empty() || (hostgpu_capture().dir && *hostgpu_capture().dir)) return false;
  hostgpu::Runtime* const hg = hostgpu::Runtime::for_device(profile_, ordinal_, physical_);
  if (!hg || r28fusion::skip_card()) return false;
  if (fault_) {   // (as launch(): a lost or hung device answers every launch)
    fault_->check_lost(fn.name);
    fault_->maybe_hang(fn.name, telemetry_, static_cast<uint32_t>(physical_));
  }
  hostgpu::r34lc::stamp(hostgpu::r34lc::kDevice);
  try {
    if (!hg->try_repeat(fn, cfg, args, mem_, syms)) return false;
  } catch (const Error& e) {   // (as launch())
    hostgpu::note_launch_error(e);
    if (fault_) try { fault_->report_kernel_fault(e); } catch (const std::exception&) {}
    throw;
  }
  if (telemetry_) telemetry_->note_kernel(static_cast<uint32_t>(physical_), 0.0);
  return true;
}

// Round 36 part U7, patch 0184 (VGPU_HOST_GPU_LAUNCHPATH).
bool Device::learn_site(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, hostgpu::r36lp::CardSite* c) {
  if (!textures_.empty() || (hostgpu_capture().dir && *hostgpu_capture().dir)) return false;
  hostgpu::Runtime* const hg = hostgpu::Runtime::for_device(profile_, ordinal_, physical_);
  return hg && hg->learn_site(fn, cfg, args, c);
}
hostgpu::r36lp::Sent Device::launch_site(hostgpu::r36lp::Site& s, void** args) {
  if (!textures_.empty()) return hostgpu::r36lp::Sent::No;
  hostgpu::Runtime* const hg = hostgpu::Runtime::for_device(profile_, ordinal_, physical_);
  if (!hg || r28fusion::skip_card()) return hostgpu::r36lp::Sent::No;
  if (fault_) {   // (as launch())
    fault_->check_lost(*s.card.name);
    fault_->maybe_hang(*s.card.name, telemetry_, static_cast<uint32_t>(physical_));
  }
  hostgpu::r34lc::stamp(hostgpu::r34lc::kDevice);
  try {
    const hostgpu::r36lp::Sent r = hg->try_site(s, args, mem_);
    if (r == hostgpu::r36lp::Sent::Yes && telemetry_) telemetry_->note_kernel_later(static_cast<uint32_t>(physical_), hostgpu::r36lp::kTelemetryBatch);
    return r;
  } catch (const Error& e) {   // (as launch())
    hostgpu::note_launch_error(e);
    if (fault_) try { fault_->report_kernel_fault(e); } catch (const std::exception&) {}
    throw;
  }
}

void Device::check_launch(const ptx::EntryFn& fn, const exec::LaunchConfig& in_cfg) const {
  // Round 34 part T (patch 0140, VGPU_HOST_GPU_LAUNCHCOST=1): a configuration this thread has seen pass for this function on this device, with no module
  // unloaded since, passes again (validate_launch reads only these fields, the function's own and the profile's). A refusal is never kept.
  hostgpu::r34lc::CheckKey r34k;
  const bool r34 = hostgpu::r34lc::cut_on();
  if (r34) {
    r34k.dev = this;
    r34k.fn = &fn;
    r34k.epoch = unload_epoch();
    r34k.grid = in_cfg.grid;
    r34k.block = in_cfg.block;
    r34k.cluster = in_cfg.cluster == std::array<uint32_t, 3>{0, 0, 0} ? fn.req_cluster : in_cfg.cluster;
    r34k.shared = in_cfg.shared_bytes;
    r34k.warp = in_cfg.warp_size;
    r34k.nonportable = in_cfg.nonportable_cluster;
    if (hostgpu::r34lc::check_memo().passed(r34k)) {
      hostgpu::r34lc::g_cut_counts.check_kept.fetch_add(1, std::memory_order_relaxed);
      return;
    }
  }
  hostgpu::r36nl::Span r36_s("check_launch", &fn.name);   // (round 36 part R6, patch 0181)
  hostgpu::r33pa::Timer r33_t(hostgpu::r33pa::kCheck);   // (round 33 part B, patch 0122)
  // Both engines apply the kernel's __cluster_dims__ when the launch names no cluster, then validate.
  exec::LaunchConfig c = in_cfg;
  if (c.cluster == std::array<uint32_t, 3>{0, 0, 0}) c.cluster = fn.req_cluster;
  exec::validate_launch(fn, c, profile_);
  if (r34) {
    hostgpu::r34lc::check_memo().pass(r34k);
    hostgpu::r34lc::g_cut_counts.check_made.fetch_add(1, std::memory_order_relaxed);
  }
}

void Device::run_kernel(const ptx::EntryFn& fn, const exec::LaunchConfig& in_cfg,
                        const std::vector<std::vector<uint8_t>>& args, const exec::SymbolTable* syms, exec::LaunchStats* stats_out) {
  // How many of this kernel's blocks the device holds at once: what a kernel whose blocks wait on one
  // another needs to know (vgpu/exec/lockstep.hpp). The same figure cudaOccupancyMaxActiveBlocksPerMultiprocessor
  // gives, times the SMs.
  exec::LaunchConfig cfg = in_cfg;
  // The environment is read in one pass for the whole launch: the caller's (the runtime's), or one made here.
  exec::LaunchEnv own_env;
  if (!cfg.env) {
    own_env = exec::read_launch_env();
    cfg.env = &own_env;
  }
  if (!cfg.resident_blocks && exec::lockstep_mode(cfg.env->lockstep) != exec::LockstepMode::Off) {
    const uint64_t threads = uint64_t{cfg.block[0]} * cfg.block[1] * cfg.block[2];
    if (threads && threads <= profile_.limits.max_threads_per_block) {
      try {
        const exec::KernelResources res = exec::kernel_resources(fn, profile_, static_cast<uint32_t>(threads), cfg.shared_bytes, true);
        cfg.resident_blocks = uint64_t{res.occupancy.blocks_per_sm} * profile_.limits.multiprocessors;
      } catch (const Error&) {
        // The launch's own checks report what is wrong with the kernel; the blocks just run as before.
      }
    }
  }
  if (fn.sass && cfg.env->weak_memory && cfg.env->weak_memory[0] == '1')
    throw Error::make(Err::LaunchConfig, "VGPU_WEAK_MEMORY is modelled by the PTX engine only; set VGPU_SASS=0 (kernel '", fn.name, "')");
  if (fn.sass) {
    // SASS: the executor for machine code (nvidia/docs/sass.md), after the
    // launch checks both engines make. __cluster_dims__ applies whether or
    // not the launch names a cluster, as in the PTX engine.
    exec::LaunchConfig c = cfg;
    if (c.cluster == std::array<uint32_t, 3>{0, 0, 0}) c.cluster = fn.req_cluster;
    exec::validate_launch(fn, c, profile_);
    exec::LaunchStats st = sass::launch(*fn.sass, fn.name, c, args, mem_, profile_);
    if (stats_out) *stats_out = st;
    report_counters(ordinal_, fn.name, c, st);
    if (telemetry_) telemetry_->note_kernel(static_cast<uint32_t>(physical_), 0.0);   // the machine's slot, not the program's index
    return;
  }
  if (!telemetry_) {
    exec::LaunchStats st = exec::launch(fn, cfg, args, mem_, profile_, syms);
    if (stats_out) *stats_out = st;
    report_counters(ordinal_, fn.name, cfg, st);
    return;
  }
  // Utilization is the real fraction of wall time spent executing kernels. The
  // progress hook publishes it *during* the launch so a long kernel still shows
  // live telemetry rather than freezing until it returns.
  uint32_t ord = static_cast<uint32_t>(physical_);
  telemetry::Publisher* pub = telemetry_;
  const exec::LaunchStats st = exec::launch(fn, cfg, args, mem_, profile_, syms,
               [pub, ord](double dt) { pub->note_kernel(ord, dt); });
  if (stats_out) *stats_out = st;
  report_counters(ordinal_, fn.name, cfg, st);
  pub->note_kernel(ord, 0.0);
}

void Runtime::publish_identity(const DeviceProfile& p, int ordinal) {
  telemetry::DeviceSample* d = telemetry_.device(static_cast<uint32_t>(ordinal));
  if (!d) return;
  telemetry::describe_device(p, ordinal, d);
  telemetry_.refresh(static_cast<uint32_t>(ordinal));
}


Runtime::Runtime(const DeviceProfile& profile, int device_count, std::vector<int> physical, int machine,
                 const DeviceProfile* shown) {
  if (device_count < 1) throw Error::make(Err::InvalidValue, "device_count must be >= 1");
  // Every device needs an address window of its own (memory.hpp).
  static_assert(telemetry::kMaxDevices <= vgpu::kDeviceVaWindows);
  if (physical.empty())
    for (int i = 0; i < device_count; ++i) physical.push_back(i);
  if (static_cast<int>(physical.size()) != device_count)
    throw Error::make(Err::InvalidValue, "a physical device for each of the ", device_count, " devices");
  for (int p : physical) machine = std::max(machine, p + 1);
  if (machine > telemetry::kMaxDevices)
    throw Error::make(Err::InvalidValue, "device_count must be <= ", telemetry::kMaxDevices);
  // Telemetry describes the whole machine, each device in its own slot;
  // the devices shown here are what this process makes busy.
  telemetry_.set_device_count(static_cast<uint32_t>(machine));
  for (int i = 0; i < machine; ++i) publish_identity(profile, i);
  for (int i = 0; i < device_count; ++i)
    devices_.push_back(std::make_unique<Device>(shown ? *shown : profile, i, telemetry_.active() ? &telemetry_ : nullptr,
                                                physical[static_cast<size_t>(i)]));
  for (auto& d : devices_) d->set_device_count(device_count);
}

Device& Runtime::device(int ordinal) {
  if (ordinal < 0 || ordinal >= device_count())
    throw Error::make(Err::InvalidValue, "invalid device ordinal ", ordinal, " (have ", device_count(),
                      " virtual device", device_count() == 1 ? "" : "s", ")");
  return *devices_[ordinal];
}

}  // namespace vgpu::runtime

size_t vgpu::hostgpu::sample_copies_reap(bool wait) { return vgpu::runtime::reap_sample_copies(wait); }
