// Round 28 part R (patch 0074, docs/load-r28.md): the card's PTX text prepared ahead of the first forward. Text, threads and a small file only: no
// driver, no device (the runtime's part is src/runtime/host_gpu_r28_load_members.inc and host_gpu_r28_load_rt.inc; tests/unit/test_turbo_load_r28.cpp
// runs this file alone).
//
// What was measured (docs/load-r28.md): with the driver's compile cache warm, the first forward of an Ollama model on the card is 2.2 s against 0.2 s
// for a later, four times longer one. Two thirds of it is text work on the launching thread, a module at a time, while the other cores idle: the
// fatbin's PTX decompressed (CardSource::list), read twice (ptx_card_scan, scan_ptx_for_card) and rewritten (ptx_card_rewrite). All three are pure
// functions of the text and a few switches. So, only with VGPU_HOST_GPU_LOAD=1:
//   - a small record per program, driver, card and build (Record, in the route table's directory, its name a hash: digests of the fatbins whose PTX
//     the card was given, and the switches the calls had; no paths, no arguments) says which modules the program used last time;
//   - when the program registers such a fatbin, a worker thread does the same calls ahead (prepare), while the program loads its weights;
//   - the launching thread takes a prepared result only when its text is byte for byte the text it holds and every argument is the one it would
//     pass (Store), else it does the call itself, as before. What the card is given is the same text either way.
#pragma once

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "vgpu/host_gpu_r36_latethreads.hpp"   // (round 36 part H4, patch 0171)
#include "vgpu/host_gpu_ptxcard.hpp"
#include "vgpu/host_gpu_rates.hpp"
#include "vgpu/host_gpu_source.hpp"
#include "vgpu/host_gpu_r38_firstreq.hpp"   // (round 38 part Z, patch 0235)

namespace vgpu::hostgpu::r28load {

// VGPU_HOST_GPU_LOAD: off unless set to something other than "", "0" or "off".
inline bool env_on(const char* v) { return v && *v && !(v[0] == '0' && !v[1]) && std::strcmp(v, "off") != 0; }
// VGPU_HOST_GPU_LOAD_THREADS: the workers, 1 to 16; unset: half the cores, at most 4.
inline unsigned env_threads(const char* v, unsigned cores) {
  if (v && *v) {
    char* end = nullptr;
    const unsigned long n = std::strtoul(v, &end, 10);
    if (end != v && !*end) return static_cast<unsigned>(n < 1 ? 1 : n > 16 ? 16 : n);
  }
  const unsigned h = cores / 2;
  return h < 1 ? 1 : h > 4 ? 4 : h;
}

// The arguments the launching thread's calls had, the same for every module of a run (the card's architecture and the mode's switches).
struct Params {
  int sm = 0;                 // the card's architecture, as CardSource::list is asked
  bool scan = false;          // the fields below up to assert_off are known
  bool ptxcard = false;       // ptx_card_scan runs, and scan_ptx_for_card is given the variables it found
  bool printf_off = false, unref_ok = true, assert_off = true;
  bool rewrite = false;       // ptx_card_rewrite runs, with:
  bool record = false;
  uint64_t base = 0, cells = 0;
  bool operator==(const Params& o) const {
    return sm == o.sm && scan == o.scan && ptxcard == o.ptxcard && printf_off == o.printf_off && unref_ok == o.unref_ok && assert_off == o.assert_off && rewrite == o.rewrite &&
           record == o.record && base == o.base && cells == o.cells;
  }
};

// ---- the program's record ---------------------------------------------------------------------------------------------------------------------
inline constexpr int kMaxAge = 3;             // runs a module may go unused before it is dropped
inline constexpr size_t kMaxModules = 512;
struct Record {
  bool valid = false;
  Params p;
  std::map<uint64_t, int> mods;   // fatbin digest -> runs since the card was last given its PTX
};
inline std::string record_text(const Record& r) {
  char line[256];
  std::snprintf(line, sizeof line, "r28load 1\nparams sm=%d scan=%d ptxcard=%d printf_off=%d unref_ok=%d assert_off=%d rewrite=%d record=%d base=%llx cells=%llu\n", r.p.sm, r.p.scan ? 1 : 0,
                r.p.ptxcard ? 1 : 0, r.p.printf_off ? 1 : 0, r.p.unref_ok ? 1 : 0, r.p.assert_off ? 1 : 0, r.p.rewrite ? 1 : 0, r.p.record ? 1 : 0, static_cast<unsigned long long>(r.p.base),
                static_cast<unsigned long long>(r.p.cells));
  std::string t = line;
  for (const auto& [d, age] : r.mods) {
    std::snprintf(line, sizeof line, "m %016llx %d\n", static_cast<unsigned long long>(d), age);
    t += line;
  }
  std::snprintf(line, sizeof line, "end %zu\n", r.mods.size());
  return t + line;
}
// Strict: a text that is not exactly what record_text writes (a torn or foreign file) is no record.
inline bool parse_record(const std::string& t, Record* out) {
  *out = Record();
  Record r;
  size_t at = 0;
  const auto next = [&](std::string* l) {
    if (at >= t.size()) return false;
    const size_t e = t.find('\n', at);
    if (e == std::string::npos) return false;
    *l = t.substr(at, e - at);
    at = e + 1;
    return true;
  };
  std::string l;
  if (!next(&l) || l != "r28load 1") return false;
  int sm = 0, f[7] = {0, 0, 0, 0, 0, 0, 0}, used = 0;
  unsigned long long base = 0, cells = 0;
  if (!next(&l) || std::sscanf(l.c_str(), "params sm=%d scan=%d ptxcard=%d printf_off=%d unref_ok=%d assert_off=%d rewrite=%d record=%d base=%llx cells=%llu%n", &sm, &f[0], &f[1], &f[2], &f[3],
                               &f[4], &f[5], &f[6], &base, &cells, &used) != 10 || static_cast<size_t>(used) != l.size())
    return false;
  for (int v : f)
    if (v != 0 && v != 1) return false;
  if (sm < 0 || sm > 999) return false;
  r.p.sm = sm, r.p.scan = f[0], r.p.ptxcard = f[1], r.p.printf_off = f[2], r.p.unref_ok = f[3], r.p.assert_off = f[4], r.p.rewrite = f[5], r.p.record = f[6], r.p.base = base, r.p.cells = cells;
  bool ended = false;
  while (next(&l)) {
    if (ended) return false;
    unsigned long long d = 0;
    int age = 0;
    size_t n = 0;
    used = 0;
    if (std::sscanf(l.c_str(), "m %16llx %d%n", &d, &age, &used) == 2 && static_cast<size_t>(used) == l.size() && l.size() >= 20) {
      if (age < 0 || age > kMaxAge || r.mods.size() >= kMaxModules || !r.mods.emplace(d, age).second) return false;
    } else if (std::sscanf(l.c_str(), "end %zu%n", &n, &used) == 1 && static_cast<size_t>(used) == l.size()) {
      if (n != r.mods.size()) return false;
      ended = true;
    } else {
      return false;
    }
  }
  if (!ended || at != t.size()) return false;
  r.valid = true;
  *out = std::move(r);
  return true;
}
// The record a run leaves: the modules it used, and those of the record it found that it did not use, a run older (dropped after kMaxAge).
inline Record next_record(const Record& old, const std::set<uint64_t>& used, const Params& p) {
  Record r;
  r.valid = true;
  r.p = p;
  for (uint64_t d : used)
    if (r.mods.size() < kMaxModules) r.mods[d] = 0;
  if (old.valid)
    for (const auto& [d, age] : old.mods)
      if (!used.count(d) && age + 1 <= kMaxAge && r.mods.size() < kMaxModules) r.mods[d] = age + 1;
  return r;
}
// The record's key (the hex of its file name): the program (r27::program_key of its command line), and what the route table's file name holds for
// the same reason (patch 0067): the driver's version line, the card's model line and the build. A record made under another driver, on another
// card or by another build has another name and is never found.
inline uint64_t record_key(uint64_t program, const std::string& driver, const std::string& card, const std::string& build) {
  uint64_t h = 0xcbf29ce484222325ull;   // FNV-1a
  const auto mix = [&](const std::string& s) {
    for (unsigned char c : s) h = (h ^ c) * 0x100000001b3ull;
    h = (h ^ 0xff) * 0x100000001b3ull;   // (a separator no text holds)
  };
  mix(std::to_string(program));
  mix(driver);
  mix(card);
  mix(build);
  return h;
}
inline std::string read_file(const std::string& path, size_t max_bytes = 1u << 20) {
  std::string t;
  if (FILE* f = std::fopen(path.c_str(), "rb")) {
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0 && t.size() <= max_bytes) t.append(buf, n);
    std::fclose(f);
  }
  return t.size() > max_bytes ? std::string() : t;
}
// The directory of `path` and its parents are made when missing (round 28 part AA, docs/prefill120-r28.md: the route table's directory exists only once
// the router has written its table; with VGPU_HOST_GPU_ALL=1 it never does, the record was never written and the switch did nothing, silently).
inline bool make_parent_dirs(const std::string& path) {
  const size_t end = path.rfind('/');
  if (end == std::string::npos || end == 0) return true;
  for (size_t i = 1; i <= end; ++i)
    if (i == end || path[i] == '/') {
      if (::mkdir(path.substr(0, i).c_str(), 0755) != 0 && errno != EEXIST) return false;
    }
  return true;
}
// The whole file or the old one: written beside it and renamed.
inline bool write_file(const std::string& path, const std::string& text) {
  if (!make_parent_dirs(path)) return false;
  const std::string tmp = path + ".tmp" + std::to_string(static_cast<long>(::getpid()));
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) return false;
  const bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size();
  if (std::fclose(f) != 0 || !ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    return false;
  }
  return true;
}

// A registered fatbin's digest: __fatBinC_Wrapper_t { int magic = 0x466243B1; int version; const void* data; ... } and the container it points at
// (0xBA55ED50, version, header_size u16, size u64 of the body), as host_gpu.cpp note_program_image reads them. False: not such a wrapper.
inline bool fatbin_digest(const void* wrapper, uint64_t* out) {
  if (!wrapper) return false;
  uint32_t magic = 0;
  std::memcpy(&magic, wrapper, 4);
  if (magic != 0x466243B1) return false;
  const unsigned char* inner = nullptr;
  std::memcpy(&inner, static_cast<const unsigned char*>(wrapper) + 8, sizeof inner);
  if (!inner) return false;
  uint16_t hs = 0;
  uint64_t body = 0;
  std::memcpy(&magic, inner, 4);
  std::memcpy(&hs, inner + 6, 2);
  std::memcpy(&body, inner + 8, 8);
  const uint64_t total = uint64_t{hs} + body;
  if (magic != 0xBA55ED50 || hs < 16 || total > (uint64_t{1} << 30)) return false;
  *out = image_sample_digest(inner, static_cast<size_t>(total));
  return true;
}

// ---- what a worker makes for one module --------------------------------------------------------------------------------------------------------
// The calls host_gpu.cpp module_card and function_for make for a module the card is given as PTX, in their order and with their arguments.
struct Prepared {
  const std::string* text = nullptr;   // the chosen candidate's PTX (null: the card is not given PTX, or only by a rule this file does not follow)
  bool retarget = false;               // plain sm_90 PTX for an sm_80/86/87 card
  bool has_pc = false;
  PtxCardScan pc;                      // ptx_card_scan(*text)
  std::set<std::string> at_sim;        // the variables scan_ptx_for_card was given (when Params::ptxcard)
  PtxScan ps;                          // scan_ptx_for_card(*text, printf_off, retarget, unref_ok, assert_off, ptxcard ? &at_sim : nullptr)
  bool has_ct = false;
  std::string own;                     // the rewrite's input when it is not *text (the retargeted text)
  PtxCardText ct;                      // ptx_card_rewrite(own or *text, record, base, cells)
  r38fr::Cut cut;                      // (round 38 part Z, patch 0235, VGPU_HOST_GPU_CARDKEEP: of ct.text)
  const std::string& rewrite_source() const { return own.empty() ? *text : own; }
};
inline Prepared prepare(const CardSource& s, const Params& p) {
  Prepared out;
  if (!p.scan) return out;
  const std::vector<CardCandidate>& cands = s.list(p.sm);
  int pick = pick_card_image(cands, p.sm);
  if (pick < 0 && (pick = pick_retarget_image(cands, p.sm)) >= 0) out.retarget = true;
  if (pick < 0) return out;   // (round 27's wider retarget and a module with no image: the launching thread's)
  const CardCandidate& c = cands[static_cast<size_t>(pick)];
  if (c.kind != CardCandidate::Ptx) return out;
  out.text = &c.bytes;
  if (p.ptxcard) {
    out.pc = ptx_card_scan(c.bytes);
    out.has_pc = true;
    if (out.pc.ok) out.at_sim.insert(out.pc.globals.begin(), out.pc.globals.end());
  }
  out.ps = scan_ptx_for_card(c.bytes, p.printf_off, out.retarget, p.unref_ok, p.assert_off, p.ptxcard ? &out.at_sim : nullptr);
  if (!p.rewrite || !p.ptxcard || !out.pc.ok) return out;
  if (out.retarget) {
    if (!out.ps.refuse.empty()) return out;   // (module_card refuses the module: nothing is rewritten)
    out.own = retarget_ptx_text(c.bytes, p.sm);
    if (out.own.empty()) return out;
  }
  out.ct = ptx_card_rewrite(out.rewrite_source(), p.record, p.base, p.cells);
  out.has_ct = true;
  if (out.ct.ok && r38fr::cardkeep_on()) out.cut = r38fr::cut_of(out.ct.text);   // (round 38 part Z, patch 0235)
  return out;
}

// ---- the prepared results and the workers ------------------------------------------------------------------------------------------------------
// A text's place in the index: its size and a hash of its two ends. A hit is then compared byte for byte.
struct Key {
  size_t n = 0;
  uint64_t h = 0;
  bool operator<(const Key& o) const { return n != o.n ? n < o.n : h < o.h; }
};
inline Key key_of(const std::string& t) {
  constexpr size_t kEnd = 2048;
  uint64_t h = 0xcbf29ce484222325ull;
  const auto mix = [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) h = (h ^ static_cast<unsigned char>(t[i])) * 0x100000001b3ull;
  };
  if (t.size() <= 2 * kEnd) mix(0, t.size());
  else mix(0, kEnd), mix(t.size() - kEnd, t.size());
  return {t.size(), h};
}

class Store {
 public:
  struct Stats {
    uint64_t submitted = 0, prepared = 0, cancelled = 0, waited = 0, not_ptx = 0;
    double work_s = 0, wait_s = 0;
  };
  explicit Store(unsigned threads = 1) : want_(threads ? threads : 1), pid_(::getpid()) {}
  ~Store() { stop(); }
  Store(const Store&) = delete;
  Store& operator=(const Store&) = delete;
  void set_threads(unsigned n) {
    std::lock_guard<std::mutex> g(mu_);
    want_ = n ? n : 1;
  }
  // (round 36 part H4, patch 0171: VGPU_HOST_GPU_LATETHREADS) While `gate` waits, modules are queued and no worker is made; release() makes them.
  void hold(r36lt::Gate* gate) { gate_ = gate; }
  void release() {
    if (!mine()) return;
    std::lock_guard<std::mutex> g(mu_);
    make_workers();
  }

  // A module to prepare. False: it is already known, or the workers have been stopped.
  bool submit(std::shared_ptr<const CardSource> s, const Params& p) {
    if (!s || !mine()) return false;
    std::lock_guard<std::mutex> g(mu_);
    if (stopping_ || jobs_.count(s.get())) return false;
    auto j = std::make_shared<Job>();
    j->src = std::move(s);
    j->p = p;
    jobs_[j->src.get()] = j;
    queue_.push_back(j);
    ++st_.submitted;
    if (gate_ && gate_->waits()) {   // (round 36 part H4, patch 0171)
      ++gate_->held;
      return true;
    }
    if (threads_.size() < want_ && threads_.size() < queue_.size() + running_) threads_.emplace_back([this] { work(); });
    cv_.notify_one();
    return true;
  }
  // The launching thread is about to read module `s` itself: a queued job is dropped (the thread does the work, as before), a running one is waited for.
  void settle(const CardSource* s) {
    if (!s || !mine()) return;
    std::unique_lock<std::mutex> g(mu_);
    const auto it = jobs_.find(s);
    if (it == jobs_.end()) return;
    Job& j = *it->second;
    if (j.state == kQueued) {
      j.state = kCancelled;
      ++st_.cancelled;
      return;
    }
    if (j.state != kRunning) return;
    const auto t0 = std::chrono::steady_clock::now();
    done_.wait(g, [&] { return j.state != kRunning; });
    ++st_.waited;
    st_.wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  // The prepared result of the call with exactly these arguments, if there is one.
  bool scan(const std::string& text, PtxCardScan* out) {
    if (!mine()) return false;
    std::lock_guard<std::mutex> g(mu_);
    const auto [b, e] = by_text_.equal_range(key_of(text));
    for (auto it = b; it != e; ++it) {
      const Entry& en = *it->second;
      if (!en.pr.has_pc || *en.pr.text != text) continue;
      *out = en.pr.pc;
      return true;
    }
    return false;
  }
  bool ptxscan(const std::string& text, bool printf_off, bool retarget, bool unref_ok, bool assert_off, const std::set<std::string>* at_sim, PtxScan* out) {
    if (!mine()) return false;
    std::lock_guard<std::mutex> g(mu_);
    const auto [b, e] = by_text_.equal_range(key_of(text));
    for (auto it = b; it != e; ++it) {
      const Entry& en = *it->second;
      if (en.p.printf_off != printf_off || en.pr.retarget != retarget || en.p.unref_ok != unref_ok || en.p.assert_off != assert_off || en.p.ptxcard != (at_sim != nullptr)) continue;
      if (at_sim && *at_sim != en.pr.at_sim) continue;
      if (*en.pr.text != text) continue;
      *out = en.pr.ps;
      return true;
    }
    return false;
  }
  // (taken once: the text is moved out and its entry forgotten)
  bool rewrite(const std::string& text, bool record, uint64_t base, uint64_t cells, PtxCardText* out, r38fr::Cut* cut = nullptr) {
    if (!mine()) return false;
    std::lock_guard<std::mutex> g(mu_);
    const auto [b, e] = by_source_.equal_range(key_of(text));
    for (auto it = b; it != e; ++it) {
      Entry& en = *it->second;
      if (!en.pr.has_ct || en.p.record != record || en.p.base != base || en.p.cells != cells || en.pr.rewrite_source() != text) continue;
      *out = std::move(en.pr.ct);
      en.pr.has_ct = false;
      en.pr.ct = PtxCardText();
      if (cut) *cut = std::move(en.pr.cut);   // (round 38 part Z, patch 0235)
      en.pr.cut = r38fr::Cut();
      by_source_.erase(it);
      return true;
    }
    return false;
  }
  // Every job submitted so far has ended (VGPU_HOST_GPU_LOAD_WAIT=1, for tests: the registering thread waits for the text it asked for).
  void idle() {
    if (!mine()) return;
    std::unique_lock<std::mutex> g(mu_);
    make_workers();   // (round 36 part H4, patch 0171: a held queue has none)
    done_.wait(g, [&] { return running_ == 0 && queue_.empty(); });
  }
  // Queued jobs are dropped and running ones waited for; the workers stay.
  void drain() {
    if (!mine()) return;
    std::unique_lock<std::mutex> g(mu_);
    drop_queued();
    done_.wait(g, [&] { return running_ == 0; });
  }
  // ... and the workers end (the end of the process, or of a test).
  void stop() {
    if (!mine()) return;
    std::vector<std::thread> ts;
    {
      std::unique_lock<std::mutex> g(mu_);
      stopping_ = true;
      drop_queued();
      ts.swap(threads_);
    }
    cv_.notify_all();
    for (std::thread& t : ts) t.join();
  }
  Stats stats() {
    if (!mine()) return Stats();
    std::lock_guard<std::mutex> g(mu_);
    return st_;
  }
  size_t threads() {
    std::lock_guard<std::mutex> g(mu_);
    return threads_.size();
  }

 private:
  enum : int { kQueued, kRunning, kDone, kCancelled };
  struct Job {
    std::shared_ptr<const CardSource> src;
    Params p;
    int state = kQueued;
  };
  struct Entry {
    std::shared_ptr<const CardSource> hold;   // (Prepared::text points into its list)
    Params p;
    Prepared pr;
  };
  // A forked copy of the process (the sampled launches) has this object but none of its threads: there every call says "nothing prepared".
  bool mine() const { return ::getpid() == pid_; }
  void make_workers() {   // (round 36 part H4, patch 0171; mu_ is held)
    if (stopping_) return;
    while (threads_.size() < want_ && threads_.size() < queue_.size() + running_) threads_.emplace_back([this] { work(); });
    cv_.notify_all();
  }
  void drop_queued() {
    for (const std::shared_ptr<Job>& j : queue_)
      if (j->state == kQueued) j->state = kCancelled, ++st_.cancelled;
    queue_.clear();
  }
  void work() {
    std::unique_lock<std::mutex> g(mu_);
    for (;;) {
      cv_.wait(g, [&] { return stopping_ || !queue_.empty(); });
      if (queue_.empty()) return;   // (stopping)
      const std::shared_ptr<Job> j = queue_.front();
      queue_.pop_front();
      if (j->state != kQueued) {
        done_.notify_all();
        continue;
      }
      j->state = kRunning;
      ++running_;
      g.unlock();
      const auto t0 = std::chrono::steady_clock::now();
      Prepared pr;
      try {
        pr = prepare(*j->src, j->p);
      } catch (...) {
        pr = Prepared();   // (the launching thread makes the call and meets what it meets)
      }
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      g.lock();
      st_.work_s += s;
      if (pr.text) {
        entries_.push_back(Entry{j->src, j->p, std::move(pr)});
        Entry* en = &entries_.back();
        by_text_.emplace(key_of(*en->pr.text), en);
        if (en->pr.has_ct) by_source_.emplace(key_of(en->pr.rewrite_source()), en);
        ++st_.prepared;
      } else {
        ++st_.not_ptx;
      }
      j->state = kDone;
      --running_;
      done_.notify_all();
    }
  }

  std::mutex mu_;
  std::condition_variable cv_, done_;
  std::map<const CardSource*, std::shared_ptr<Job>> jobs_;
  std::deque<std::shared_ptr<Job>> queue_;
  std::list<Entry> entries_;
  std::multimap<Key, Entry*> by_text_, by_source_;
  std::vector<std::thread> threads_;
  size_t want_ = 1, running_ = 0;
  r36lt::Gate* gate_ = nullptr;   // (round 36 part H4, patch 0171; set before the first submit)
  bool stopping_ = false;
  Stats st_;
  const pid_t pid_;
};

// ---- the process's part: the record it found, the one it leaves, the store ----------------------------------------------------------------------
struct Process {
  bool on = false;
  bool wait = false;  // VGPU_HOST_GPU_LOAD_WAIT
  std::string path;   // the record's file ("": none is read or written)
  Record old;         // as it was found when the process began
  Store store;

  // `dir`: the route table's directory ("": no record); `key`: record_key.
  void start(bool on_, const std::string& dir, uint64_t key, unsigned threads) {
    on = on_;
    store.set_threads(threads);
    if (!on || dir.empty()) return;
    char name[64];
    std::snprintf(name, sizeof name, "/load-%016llx.r28", static_cast<unsigned long long>(key));
    path = dir + name;
    parse_record(read_file(path), &old);
  }
  // Whether the program's last runs gave the card this fatbin's PTX.
  bool wants(uint64_t digest) const { return on && old.valid && old.p.scan && old.mods.count(digest) != 0; }

  // (round 30 part B, patch 0101, VGPU_HOST_GPU_LOADALL, vgpu/host_gpu_r30_ollbig.hpp) No record of the program: every fatbin it registers is
  // offered, with the arguments the runtime gives at its start (all_params); one registered before that waits in all_pending.
  bool all = false;
  bool all_wants() const { return on && all && !old.valid; }
  void all_offer(std::shared_ptr<const CardSource> s) {
    if (!s) return;
    std::unique_lock<std::mutex> g(all_mu_);
    ++all_offered_;
    if (!all_known_) {
      all_pending_.push_back(std::move(s));
      return;
    }
    const Params p = all_p_;
    g.unlock();
    store.submit(std::move(s), p);
  }
  void all_params(const Params& p) {
    std::vector<std::shared_ptr<const CardSource>> todo;
    {
      std::lock_guard<std::mutex> g(all_mu_);
      if (all_known_) return;
      all_known_ = true;
      all_p_ = p;
      todo.swap(all_pending_);
    }
    for (std::shared_ptr<const CardSource>& s : todo) store.submit(std::move(s), p);
  }
  uint64_t all_offered() {
    std::lock_guard<std::mutex> g(all_mu_);
    return all_offered_;
  }
  // (round 30 fold) a fatbin with no PTX image is not offered (r30ollbig::fatbin_has_ptx): the workers would decompress and scan it for nothing.
  void all_skip() {
    std::lock_guard<std::mutex> g(all_mu_);
    ++all_skipped_;
  }
  uint64_t all_skipped() {
    std::lock_guard<std::mutex> g(all_mu_);
    return all_skipped_;
  }
  size_t all_waiting() {
    std::lock_guard<std::mutex> g(all_mu_);
    return all_pending_.size();
  }
  // The launching thread's calls of this run: what it used, and with which arguments. The record is written again whenever either changes (a
  // server's runner is killed, not ended).
  void note_used(uint64_t digest) {
    std::lock_guard<std::mutex> g(mu_);
    if (used_.insert(digest).second) write();
  }
  void note_scan(int sm, bool ptxcard, bool printf_off, bool unref_ok, bool assert_off) {
    std::lock_guard<std::mutex> g(mu_);
    Params p = now_;
    p.sm = sm, p.scan = true, p.ptxcard = ptxcard, p.printf_off = printf_off, p.unref_ok = unref_ok, p.assert_off = assert_off;
    if (!(p == now_)) now_ = p, write();
  }
  void note_rewrite(bool record, uint64_t base, uint64_t cells) {
    std::lock_guard<std::mutex> g(mu_);
    Params p = now_;
    p.rewrite = true, p.record = record, p.base = base, p.cells = cells;
    if (!(p == now_)) now_ = p, write();
  }
  Record leaving() {
    std::lock_guard<std::mutex> g(mu_);
    return next_record(old, used_, now_);
  }
  uint64_t writes() {
    std::lock_guard<std::mutex> g(mu_);
    return writes_;
  }

 private:
  void write() {
    if (path.empty() || !on) return;
    if (write_file(path, record_text(next_record(old, used_, now_)))) ++writes_;
  }
  std::mutex mu_;
  std::set<uint64_t> used_;
  Params now_;
  uint64_t writes_ = 0;
  std::mutex all_mu_;   // (round 30 part B)
  bool all_known_ = false;
  Params all_p_;
  std::vector<std::shared_ptr<const CardSource>> all_pending_;
  uint64_t all_offered_ = 0;
  uint64_t all_skipped_ = 0;   // (round 30 fold)
};

// The process's one (host_gpu_r28_load_rt.inc: made at the first call, from the environment).
Process& process();

}  // namespace vgpu::hostgpu::r28load

namespace vgpu::hostgpu {
// The shim's __cudaRegisterFatBinary (nvidia/src/runtime_api.cpp), after the runtime is there: whether this fatbin's PTX should be prepared ahead, and
// the module's image source to prepare. Off, and without a record, the first says no and nothing else happens.
bool r28load_wants(const void* fatbin_wrapper);
void r28load_ahead(std::shared_ptr<const CardSource> source);
// No worker is left reading a fatbin: at __cudaUnregisterFatBinary and at the end of the process.
void r28load_drain();
}  // namespace vgpu::hostgpu
