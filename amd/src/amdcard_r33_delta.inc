// Round 33 part G (docs/amddelta-r33.md): the AMD card path's delta copies (VGPU_HOST_GPU_AMD_DELTA=1) and size gate (VGPU_HOST_GPU_AMD_GATE=1).
// Included by amdcard_r30.inc inside namespace amdcard_r30, after Card. The rules that need no card are vgpu/amdcard_r33.hpp.
//
// Per live allocation (by base) and 4 KiB page: `sim` = memo::page_hash of the bytes both sides held at the last sync, `card` = card_sig of the same bytes
// as the card's kernel computed it. Host-side changes reach `dirty` through the memory manager's memo sink. Any doubt (a poison event, a card error after a
// launch, an allocation the simulator cannot hash) drops the record and the next card launch starts that allocation over: every page cleared or pushed.

#include "amdcard_r33_hashco.inc"   // kHashCo: the page-signature kernel's code-object bundle (tools/amdcard-r33/build-hashco.sh)

struct AllocSig {
  uint64_t size = 0;
  bool known = false;
  std::vector<uint64_t> sim, card;
  std::vector<uint8_t> dirty;
};

// What the memory manager told the sink while a launch held Delta::mu (below).
struct DeltaEvent {
  enum Kind : uint8_t { Mark, Forget, Poison } kind = Mark;
  uint64_t lo = 0, len = 0;
};

struct Delta {
  std::mutex mu;                                // the records and the dirty marks (the sink's callers are host threads; Card::mu is taken first)
  std::mutex ev_mu;                             // `events` only; nothing is locked under it
  std::vector<DeltaEvent> events;               // applied, in order, by the next DeltaLock
  std::map<uint64_t, AllocSig> sigs;            // by allocation base
  bool sim_ran = true;                          // the simulator ran a launch since the last sync: its pages are hashed before the next push
  vgpu::MemoryManager* owner = nullptr;         // the memory whose sink this is
  // the card's hash kernel
  bool hash_tried = false, hash_ok = false;
  void* hmod = nullptr;
  void* hfn = nullptr;
  uint64_t* hout = nullptr;                     // card memory for the signatures (hipMalloc, outside the window)
  uint64_t hout_n = 0;
  std::vector<uint64_t> hhost;
  // stats
  uint64_t zeroed = 0, sim_hashed = 0, card_hashed = 0, pages_pushed = 0, pages_pulled = 0, resyncs = 0;
  double sim_hash_s = 0, card_hash_s = 0;
  // the gate
  std::map<std::string, double> rate;           // by kernel name: the simulator's last measured seconds per work-item
  std::map<std::string, double> flop_rate;      // (round 34) by kernel name, for a GEMM kernel: the simulator's last measured seconds per flop
  double kept_s = 0;                            // simulator time of launches the gate kept, before the card started
  // (round 34 part R, VGPU_HOST_GPU_AMD_ROUTE) the program's record: read at the first gate decision, written at exit
  bool route_loaded = false, route_had = false;
  std::string route_file;                       // "" when there is no route directory
  vgpu::amdcard::RouteRecord route_old;
  vgpu::amdcard::RoutePlan route_plan;
  std::map<uint64_t, vgpu::amdcard::RouteSeen> route_seen;
  uint64_t route_card = 0, route_sim = 0;       // launches the record sent to the card / kept in the simulator
};

Delta& delta() {
  static Delta* d = new Delta;
  return *d;
}

// Delta::mu, with every event the sink had to leave behind applied first. (round 37 part V) The memory manager calls the sink with its own lock held (on_alloc),
// and a launch asks the memory manager for that lock with Delta::mu held: a program that allocated memory or loaded a module while a launch of its queue was being
// prepared stopped for ever (PyTorch on MI350X). So the sink never waits for Delta::mu. An event left behind belongs after the launch that held the lock: a mark
// makes a page be compared again, a forgotten allocation starts over, and both are right at any later time before the next use of the records.
void delta_apply(Delta& d, const DeltaEvent& e) {
  if (e.kind == DeltaEvent::Poison) {
    d.sigs.clear();
    ++d.resyncs;
    return;
  }
  auto it = d.sigs.upper_bound(e.lo);
  if (it != d.sigs.begin()) --it;
  if (e.kind == DeltaEvent::Mark) {
    for (; it != d.sigs.end() && it->first < e.lo + e.len; ++it) {
      AllocSig& s = it->second;
      if (s.known) vgpu::amdcard::mark_span(s.dirty, it->first, s.size, e.lo, e.lo + e.len);
    }
    return;
  }
  while (it != d.sigs.end() && it->first < e.lo + std::max<uint64_t>(e.len, 1)) {
    if (it->first + it->second.size > e.lo) it = d.sigs.erase(it);
    else ++it;
  }
}
void delta_drain(Delta& d) {   // Delta::mu is held
  std::vector<DeltaEvent> ev;
  {
    std::lock_guard<std::mutex> g(d.ev_mu);
    ev.swap(d.events);
  }
  for (const DeltaEvent& e : ev) delta_apply(d, e);
}
struct DeltaLock {
  explicit DeltaLock(Delta& d) : g(d.mu) { delta_drain(d); }
  std::lock_guard<std::mutex> g;
};
void delta_event(const DeltaEvent& e) {
  Delta& d = delta();
  {
    std::lock_guard<std::mutex> g(d.ev_mu);
    d.events.push_back(e);
  }
  if (!d.mu.try_lock()) return;   // (its holder may have drained already: the next DeltaLock applies it, and the records are read only under one)
  std::lock_guard<std::mutex> g(d.mu, std::adopt_lock);
  delta_drain(d);
}

thread_local bool t_own_write = false;          // the card path's own writes of pulled pages: not host changes
thread_local const Kernel* t_sim_kernel = nullptr;
thread_local double t_sim_t0 = 0;
thread_local uint64_t t_sim_items = 0;
thread_local double t_sim_flops = 0;            // (round 34) the launch's GEMM work (0: not a GEMM the gate knows)
thread_local bool t_sim_kept = false;
thread_local uint64_t t_route_key = 0;          // (round 34 part R) the launch's shape, while before()/after() handle it (0: none)

struct DeltaSink final : vgpu::memo::EventSink {
  void mark(uint64_t lo, uint64_t len) {
    if (!t_own_write && len) delta_event({DeltaEvent::Mark, lo, len});
  }
  void forget(uint64_t lo, uint64_t len) { delta_event({DeltaEvent::Forget, lo, len}); }
  void on_write(uint64_t dst, const void*, uint64_t len) override { mark(dst, len); }
  void on_fill(uint64_t dst, const uint8_t*, uint32_t, uint64_t len) override { mark(dst, len); }
  void on_copy(uint64_t dst, uint64_t, uint64_t len) override { mark(dst, len); }
  void on_alloc(uint64_t base, uint64_t size) override { forget(base, size); }
  void on_free(uint64_t ptr) override { forget(ptr, 1); }
  void on_poison(const char*) override { delta_event({DeltaEvent::Poison, 0, 0}); }
};

// The sink goes on the memory of the first device the card serves (the window is that device's; other devices' launches are refused as host_memory).
void delta_attach(vgpu::MemoryManager& mem) {
  Delta& d = delta();
  if (d.owner) return;
  static DeltaSink* sink = new DeltaSink;   // never destroyed: the memory manager may outlive the shim's statics
  d.owner = &mem;
  mem.set_memo_sink(sink);
}

// The card's hash kernel, loaded once. False: none for this card (pulls fall back to every page).
bool hash_ready(Card& c) {
  Delta& d = delta();
  if (d.hash_tried) return d.hash_ok;
  d.hash_tried = true;
  if (std::getenv("VGPU_HOST_GPU_AMD_NOHASH")) return false;   // (a test: the fallback without the kernel)
  struct Got {
    void *mod = nullptr, *fn = nullptr;
  };
  auto got = std::make_shared<Got>();
  if (guarded(c, "a module load", c.watch.call_limit(sizeof kHashCo), [h = &c.h, got] {
        const int r = h->hipModuleLoadData(&got->mod, kHashCo);
        return r ? r : h->hipModuleGetFunction(&got->fn, got->mod, "vgpu_amdcard_pagehash");
      })) {
    if (logging() && !c.hung) std::fprintf(stderr, "amdcard: no page-signature kernel for %s: every page comes back after a launch\n", c.arch.c_str());
    return false;
  }
  d.hmod = got->mod, d.hfn = got->fn;
  d.hash_ok = true;
  return true;
}

// Signatures of pages [first, first + count) of the allocation at `base` (`size` bytes), computed on the card, into hout[at ...]. Launched, not waited for.
// (round 36 part O: on the helper thread, inside card_sign's job)
bool card_hash_launch(const RealHip& h, void* hfn, uint64_t* hout, uint64_t base, uint64_t size, uint64_t first, uint64_t count, uint64_t at) {
  constexpr uint64_t kMaxGrid = 1ull << 20;
  for (uint64_t done = 0; done < count;) {
    const uint64_t n = std::min(count - done, kMaxGrid);
    struct {
      uint64_t base, size, first;
      uint64_t* out;
    } a{base, size, first + done, hout + at + done};
    size_t nb = sizeof a;
    void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &a, HIP_LAUNCH_PARAM_BUFFER_SIZE, &nb, HIP_LAUNCH_PARAM_END};
    if (h.hipModuleLaunchKernel(hfn, static_cast<unsigned>(n), 1, 1, 256, 1, 1, 0, nullptr, nullptr, extra)) return false;
    done += n;
  }
  return true;
}

// Room on the card for `n` signatures (on the helper thread, inside card_sign's job).
bool hout_room(const RealHip& h, uint64_t*& hout, uint64_t& hout_n, uint64_t n) {
  if (n <= hout_n) return true;
  if (hout) h.hipFree(hout), hout = nullptr, hout_n = 0;
  const uint64_t want = std::max<uint64_t>(n, 1ull << 16) * 2;
  void* p = nullptr;
  if (h.hipMalloc(&p, want * 8)) return false;
  hout = static_cast<uint64_t*>(p);
  hout_n = want;
  return true;
}

// A batch of page runs to sign on the card: (allocation base, page first, count), signed into d.hhost in order. True with every signature read back.
struct SignRun {
  uint64_t base, size, first, count;
};
bool card_sign(Card& c, const std::vector<SignRun>& runs) {
  Delta& d = delta();
  uint64_t total = 0;
  for (const SignRun& r : runs) total += r.count;
  d.hhost.resize(total);
  if (!total) return true;
  const double t0 = now_s();
  struct Got {
    std::vector<SignRun> runs;
    std::vector<uint64_t> host;
    uint64_t* hout;
    uint64_t hout_n;
  };
  auto got = std::make_shared<Got>(Got{runs, std::move(d.hhost), d.hout, d.hout_n});   // (d.hhost's buffer goes there and back: no allocation per launch)
  const int e = guarded(c, "the page signatures", c.watch.call_limit(total * vgpu::amdcard::kSigPage), [h = &c.h, got, total, hfn = d.hfn] {
    if (!hout_room(*h, got->hout, got->hout_n, total)) return 1;
    uint64_t at = 0;
    for (const SignRun& r : got->runs) {
      if (!card_hash_launch(*h, hfn, got->hout, r.base, r.size, r.first, r.count, at)) return 1;
      at += r.count;
    }
    if (const int r = h->hipDeviceSynchronize()) return r;
    return h->hipMemcpy(got->host.data(), got->hout, total * 8, kD2H);
  });
  if (e == kAbandoned) return d.hhost.clear(), false;   // (the abandoned job keeps its buffers)
  d.hhost = std::move(got->host), d.hout = got->hout, d.hout_n = got->hout_n;
  if (e) return false;
  d.card_hash_s += now_s() - t0;
  for (const SignRun& r : runs) d.card_hashed += std::min(r.size, (r.first + r.count) * vgpu::amdcard::kSigPage) - r.first * vgpu::amdcard::kSigPage;
  return true;
}

// Before a card launch: puts on the card every page of `ranges` the card does not hold as the simulator has it. False: a copy failed (the records are dropped).
bool delta_push(Card& c, vgpu::MemoryManager& mem, const std::vector<std::pair<uint64_t, uint64_t>>& ranges) {
  using namespace vgpu::amdcard;
  Delta& d = delta();
  const DeltaLock g(d);
  const bool signs = hash_ready(c);
  std::vector<SignRun> to_sign;
  // Allocations gone since the last launch: their records go (a free also tells the sink; this covers a layout the sink did not see).
  for (auto it = d.sigs.begin(); it != d.sigs.end();) {
    const auto r = std::lower_bound(ranges.begin(), ranges.end(), std::make_pair(it->first, uint64_t{0}));
    if (r == ranges.end() || r->first != it->first || r->second != it->second.size) it = d.sigs.erase(it);
    else ++it;
  }
  std::vector<uint64_t> h;
  for (const auto& [b, n] : ranges) {
    AllocSig& s = d.sigs[b];
    if (!s.known || s.size != n) s = AllocSig{}, s.size = n;
    const uint64_t P = pages_of(n);
    std::vector<uint8_t> topush(P, 0), zero(P, 0);
    bool hashed = false;
    if (!s.known || d.sim_ran) {
      uint64_t mat = 0;
      const double t0 = now_s();
      hashed = mem.memo_page_hashes(b, &h, &mat) && h.size() == P;
      d.sim_hash_s += now_s() - t0;
      d.sim_hashed += mat;
      if (!hashed) s.known = false;
    }
    if (hashed) {
      for (uint64_t p = 0; p < P; ++p) {
        if (s.known && h[p] == s.sim[p] && !s.dirty[p]) continue;
        if (h[p] == zero_sim_sig(page_len(n, p))) zero[p] = 1;
        else topush[p] = 1;
      }
      s.sim = h;
    } else if (s.known) {
      topush = s.dirty;   // (no simulator launch since: only what the host changed)
    } else {
      std::fill(topush.begin(), topush.end(), 1);   // (an allocation the simulator cannot hash: all of it, every time)
      s.sim.assign(P, 0);
    }
    // Cleared on the card: whole runs of all-zero pages (hipMemset, no copy).
    for (const auto& [f, k] : runs(zero, 0)) {
      const uint64_t lo = f * kSigPage, len = std::min(n, (f + k) * kSigPage) - lo;
      for (uint64_t z = 0; z < len;) {   // (round 36 part T: piece by piece of the window, as the copies)
        const uint64_t m = piece(c, b + lo + z, len - z);
        if (guarded(c, "a clear on the card", c.watch.call_limit(m), [h = &c.h, to = b + lo + z, m] { return h->hipMemset(reinterpret_cast<void*>(to), 0, m); })) return d.sigs.clear(), false;
        z += m;
      }
      d.zeroed += len;
    }
    // Copied: runs of changed pages, gaps of up to 16 pages joined.
    for (const auto& [f, k] : runs(topush, 16)) {
      const uint64_t lo = f * kSigPage, len = std::min(n, (f + k) * kSigPage) - lo;
      if (!push(c, mem, b + lo, b + lo, len)) return d.sigs.clear(), false;
      d.pages_pushed += k;
      if (!hashed && s.known)   // the host's pages: their simulator hash from the bytes that went (the buffer holds the last piece only; read again)
        for (uint64_t p = f; p < f + k; ++p) {
          uint8_t buf[kSigPage];
          const uint64_t l = page_len(n, p);
          mem.read(b + p * kSigPage, buf, l);
          s.sim[p] = vgpu::memo::page_hash(buf, l);
        }
      if (signs) to_sign.push_back({b, n, f, k});
    }
    if (signs) {
      if (s.card.size() != P) s.card.assign(P, 0);
      for (uint64_t p = 0; p < P; ++p)
        if (zero[p]) s.card[p] = zero_card_sig(page_len(n, p));
    }
    s.dirty.assign(P, 0);
    s.known = hashed || s.known;
  }
  if (signs && !to_sign.empty()) {
    if (!card_sign(c, to_sign)) return d.sigs.clear(), false;
    uint64_t at = 0;
    for (const SignRun& r : to_sign) {
      AllocSig& s = d.sigs[r.base];
      for (uint64_t p = r.first; p < r.first + r.count; ++p) s.card[p] = d.hhost[at++];
    }
  }
  d.sim_ran = false;
  return true;
}

// After a card launch: the pages the card changed (its signatures against the records), pulled into a whole copy first, then written. Without the hash
// kernel every page of `ranges`. False: a copy failed; nothing of the simulator's memory was written and the records are dropped.
bool delta_pull(Card& c, vgpu::MemoryManager& mem, const std::vector<std::pair<uint64_t, uint64_t>>& ranges) {
  using namespace vgpu::amdcard;
  Delta& d = delta();
  const DeltaLock g(d);
  const bool signs = d.hash_ok;
  struct Got {
    uint64_t base, size, first, count;
    std::vector<uint8_t> bytes;
  };
  std::vector<Got> got;
  if (signs) {
    std::vector<SignRun> all;
    for (const auto& [b, n] : ranges) all.push_back({b, n, 0, pages_of(n)});
    if (!card_sign(c, all)) return d.sigs.clear(), false;
    uint64_t at = 0;
    for (const auto& [b, n] : ranges) {
      AllocSig& s = d.sigs[b];
      const uint64_t P = pages_of(n);
      std::vector<uint8_t> changed(P, 0);
      const bool known = s.known && s.size == n && s.card.size() == P;
      if (s.size != n) s = AllocSig{}, s.size = n;   // (freed and made again during the launch, by another thread: taken whole)
      for (uint64_t p = 0; p < P; ++p) changed[p] = !known || d.hhost[at + p] != s.card[p];
      if (s.card.size() != P) s.card.assign(P, 0);
      std::copy(d.hhost.begin() + static_cast<long>(at), d.hhost.begin() + static_cast<long>(at + P), s.card.begin());
      at += P;
      for (const auto& [f, k] : runs(changed, 16)) got.push_back({b, n, f, k, {}});
    }
  } else {
    for (const auto& [b, n] : ranges) got.push_back({b, n, 0, pages_of(n), {}});
  }
  for (Got& x : got) {
    const uint64_t n = x.size;
    const uint64_t lo = x.first * kSigPage, len = std::min(n, (x.first + x.count) * kSigPage) - lo;
    x.bytes.resize(len);
    if (!pull(c, x.base + lo, x.bytes)) return d.sigs.clear(), false;
    d.pages_pulled += x.count;
  }
  t_own_write = true;
  for (Got& x : got) {
    AllocSig& s = d.sigs[x.base];
    if (s.size != x.size) s = AllocSig{}, s.size = x.size;
    mem.write(x.base + x.first * kSigPage, x.bytes.data(), x.bytes.size());
    if (s.sim.size() != pages_of(s.size)) s.sim.assign(pages_of(s.size), 0);
    for (uint64_t p = x.first; p < x.first + x.count; ++p) {
      const uint64_t off = (p - x.first) * kSigPage;
      s.sim[p] = vgpu::memo::page_hash(x.bytes.data() + off, page_len(s.size, p));
    }
  }
  t_own_write = false;
  if (!signs)
    for (const auto& [b, n] : ranges) d.sigs[b].known = d.sigs[b].sim.size() == pages_of(n);
  return true;
}

// ---- the gate -------------------------------------------------------------------------------------------------------------------------------------
// (round 34) A launch's GEMM work from its arguments (vgpu::amdcard::gemm_flops); 0 unless VGPU_HOST_GPU_AMD_GATE_FLOPS is on and the kernel names
// its sizes.
double launch_flops(const LaunchJob& job) {
  if (!vgpu::amdcard::gate_flops_on()) return 0;
  std::vector<vgpu::amdcard::NamedArg> named;
  for (const vgpu::amd::KernelArg& a : job.kernel->args)
    if (!a.name.empty() && a.name[0] == 'S') named.push_back({a.name, a.offset, a.size});
  return named.empty() ? 0 : vgpu::amdcard::gemm_flops(named, job.args.data(), job.args.size());
}

// ---- (round 34 part R) the gate's per-program record (vgpu/amdcard_r34_route.hpp) --------------------------------------------------------------
// The route directory, as r27::table_dir: VGPU_HOST_GPU_ROUTE_DIR ("off" or "0": none), else $XDG_CACHE_HOME/pantheonsim/route, else ~/.cache/pantheonsim/route.
std::string route_dir() {
  const char* env = std::getenv("VGPU_HOST_GPU_ROUTE_DIR");
  if (env && *env) return std::strcmp(env, "off") == 0 || std::strcmp(env, "0") == 0 ? std::string() : std::string(env);
  if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x) return std::string(x) + "/pantheonsim/route";
  if (const char* h = std::getenv("HOME"); h && *h) return std::string(h) + "/.cache/pantheonsim/route";
  return {};
}

std::string read_small_file(const std::string& path, size_t cap) {
  std::string out;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return out;
  char b[4096];
  size_t n;
  while ((n = std::fread(b, 1, sizeof b, f)) > 0 && out.size() <= cap) out.append(b, n);
  std::fclose(f);
  return out.size() > cap ? std::string() : out;
}

// Called with Delta::mu held.
void route_load(Delta& d, const std::string& arch) {
  if (d.route_loaded) return;
  d.route_loaded = true;
  const std::string dir = route_dir();
  if (dir.empty()) return;
  const std::string cmdline = read_small_file("/proc/self/cmdline", 1 << 20);
  if (cmdline.empty()) return;
  d.route_file = vgpu::amdcard::route_path(dir, vgpu::amdcard::route_program_key(cmdline, arch));
  const std::string text = read_small_file(d.route_file, 1 << 20);
  d.route_had = !text.empty() && vgpu::amdcard::route_parse(text, &d.route_old);
  static const vgpu::amdcard::GateCosts costs = vgpu::amdcard::GateCosts::from_env(arch);
  if (d.route_had) d.route_plan = vgpu::amdcard::route_plan(d.route_old, costs.start_s);
  if (logging())
    std::fprintf(stderr, "amdcard: route record %s: %s, %zu shapes, gain %.3f s against a %.3f s start%s\n", d.route_file.c_str(),
                 d.route_had ? "read" : (text.empty() ? "none" : "ignored (does not parse)"), d.route_old.shapes.size(), d.route_plan.gain,
                 d.route_plan.start_s, d.route_plan.start ? ": the program pays the start" : "");
}

// At exit: the record merged with what this run saw, written to a temporary file and renamed (a reader sees the old record or the new one).
void route_save() {
  if (!vgpu::amdcard::route_on() || !vgpu::amdcard::gate_on() || verify_on()) return;
  if (card().worker.busy() && !card().expired.load()) return;   // (round 36 part O: exit() with a launch still on the card, whose thread may hold d.mu)
  Delta& d = delta();
  const DeltaLock g(d);
  if (d.route_file.empty() || d.route_seen.empty()) return;
  const Card& c = card();
  const vgpu::amdcard::RouteRecord r = vgpu::amdcard::route_merge(d.route_old, d.route_seen, c.tried && c.ok ? c.st.start_s : -1);
  const std::string text = vgpu::amdcard::route_format(r);
  const std::string dir = d.route_file.substr(0, d.route_file.rfind('/'));
  for (size_t at = 1; at <= dir.size(); ++at)   // (mkdir -p)
    if (at == dir.size() || dir[at] == '/') ::mkdir(dir.substr(0, at).c_str(), 0700);
  const std::string tmp = d.route_file + ".tmp." + std::to_string(::getpid());
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) return;
  const bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size();
  if (std::fclose(f) != 0 || !ok || std::rename(tmp.c_str(), d.route_file.c_str()) != 0) std::remove(tmp.c_str());
}

// True: the card takes `job` (or the gate is off). False: the simulator keeps it.
bool gate_takes(Card& c, const LaunchJob& job, const std::vector<std::pair<uint64_t, uint64_t>>& ranges, vgpu::MemoryManager& mem) {
  using namespace vgpu::amdcard;
  if (!gate_on()) return true;
  static const GateCosts costs = GateCosts::from_env(job.device->profile().gcn_arch_full);
  Delta& d = delta();
  GateInput in;
  in.items = uint64_t{job.grid.x} * job.grid.y * job.grid.z * job.block.x * job.block.y * job.block.z;
  in.code_bytes = job.kernel->size;
  in.lds = job.kernel->group_segment > 0 || job.shared > 0;
  {
    const DeltaLock g(d);
    if (auto it = d.rate.find(job.kernel->name); it != d.rate.end()) in.sim_s_per_item = it->second;
    in.flops = launch_flops(job);
    if (auto it = d.flop_rate.find(job.kernel->name); in.flops > 0 && it != d.flop_rate.end()) in.sim_s_per_flop = it->second;
  }
  in.started = c.tried && c.ok;
  const bool deltas = delta_on() && !verify_on();
  uint64_t mat = 0, total = 0;
  for (const auto& [b, n] : ranges) {
    total += n;
    if (!in.started || (deltas && d.sim_ran)) mat += mem.memo_materialized(b);
  }
  if (!in.started) in.push_bytes = deltas ? mat : 2 * total;
  else if (!deltas) in.push_bytes = 2 * total;
  else if (d.sim_ran) in.hash_bytes = mat;
  GateCosts k = costs;
  k.start_s = start_for(in, costs, d.kept_s);
  bool card = gate_card(in, k);
  // (round 34 part R) the program's record overrides the per-launch choice for a shape it knows
  RouteAdvice adv = RouteAdvice::None;
  if (route_on()) {
    const uint32_t grid[3] = {job.grid.x, job.grid.y, job.grid.z}, block[3] = {job.block.x, job.block.y, job.block.z};
    const uint64_t key = shape_key(job.kernel->name, grid, block, in.flops);
    const DeltaLock g(d);
    route_load(d, job.device->profile().gcn_arch_full);
    adv = d.route_plan.of(key);
    if (adv == RouteAdvice::Card) card = true, ++d.route_card;
    else if (adv == RouteAdvice::Sim) card = false, ++d.route_sim;
    RouteSeen& seen = d.route_seen[key];
    ++seen.launches;
    seen.est_sim_s = estimated_sim_s(in, k);
    GateInput started = in;
    started.started = true;
    seen.est_card_s = estimated_card_s(started, k);
    t_route_key = key;
  }
  if (logging())
    std::fprintf(stderr, "amdcard: gate %s items=%llu flops=%.3g est_sim=%.4f est_card=%.4f%s%s\n", job.kernel->name.c_str(),
                 static_cast<unsigned long long>(in.items), in.flops, estimated_sim_s(in, k), estimated_card_s(in, k), card ? " -> card" : " -> simulator",
                 adv == RouteAdvice::Card ? " (route record)" : adv == RouteAdvice::Sim ? " (route record: the card was slower)" : "");
  return card;
}

// (round 34 part R) A card launch's measured time (from after the start to the last byte back), for the record.
void route_card_done(double dt) {
  if (!t_route_key || verify_on()) return;
  Delta& d = delta();
  const DeltaLock g(d);
  vgpu::amdcard::RouteSeen& s = d.route_seen[t_route_key];
  ++s.card_n, s.card_sum += dt;
  t_route_key = 0;
}

// (round 36 part O) The card did not finish this launch in time: its shape is recorded as far slower on the card than any simulator run, so the next
// run of the program keeps it in the simulator (route_plan). The key stays: the simulator's run of the same launch is measured next.
void route_card_lost() {
  if (!t_route_key || verify_on()) return;
  Delta& d = delta();
  const DeltaLock g(d);
  vgpu::amdcard::RouteSeen& s = d.route_seen[t_route_key];
  ++s.card_n, s.card_sum += vgpu::amdcard::kLostCardS * static_cast<double>(s.card_n);   // (the mean over this run's launches is what is recorded)
}

// (round 36 part O) How long the card may take over this launch: from the simulator's time for it (measured, or a GEMM's work, or the static guess) and
// the card's recorded time for its shape.
double launch_limit(Card& c, const LaunchJob& job) {
  using namespace vgpu::amdcard;
  if (!c.watch.on || c.watch.fixed_s > 0) return c.watch.fixed_s;
  static const GateCosts costs = GateCosts::from_env(job.device->profile().gcn_arch_full);
  Delta& d = delta();
  GateInput in;
  in.items = uint64_t{job.grid.x} * job.grid.y * job.grid.z * job.block.x * job.block.y * job.block.z;
  in.code_bytes = job.kernel->size;
  in.lds = job.kernel->group_segment > 0 || job.shared > 0;
  in.flops = launch_flops(job);
  double card_s = -1;
  const DeltaLock g(d);
  if (auto it = d.rate.find(job.kernel->name); it != d.rate.end()) in.sim_s_per_item = it->second;
  if (auto it = d.flop_rate.find(job.kernel->name); in.flops > 0 && it != d.flop_rate.end()) in.sim_s_per_flop = it->second;
  if (t_route_key) {
    if (auto it = d.route_old.shapes.find(t_route_key); it != d.route_old.shapes.end()) card_s = it->second.card_s;
    if (auto it = d.route_seen.find(t_route_key); it != d.route_seen.end() && it->second.card_n)
      card_s = std::max(card_s, it->second.card_sum / static_cast<double>(it->second.card_n));
  }
  if (card_s >= kLostCardS / 2) card_s = -1;   // (a lost launch is not a measurement)
  return c.watch.launch_limit(estimated_sim_s(in, costs), in.flops > 0 || in.sim_s_per_item >= 0, card_s);
}

// A launch the simulator runs (refused, kept, or verified): its pages are hashed before the next push, and its time teaches the gate.
void sim_runs(const LaunchJob& job) {
  delta().sim_ran = true;
  t_sim_kernel = job.kernel;
  t_sim_items = uint64_t{job.grid.x} * job.grid.y * job.grid.z * job.block.x * job.block.y * job.block.z;
  t_sim_flops = vgpu::amdcard::gate_on() ? launch_flops(job) : 0;
  t_sim_t0 = now_s();
}

void sim_done(const LaunchJob& job) {
  if (t_sim_kernel != job.kernel || !t_sim_items) return;
  const bool kept_by_gate = t_sim_kept;
  t_sim_kept = false;
  const double dt = now_s() - t_sim_t0;
  t_sim_kernel = nullptr;
  Delta& d = delta();
  const DeltaLock g(d);
  d.rate[job.kernel->name] = dt / static_cast<double>(t_sim_items);
  if (t_sim_flops > 0) d.flop_rate[job.kernel->name] = dt / t_sim_flops;
  if (t_route_key) {   // (round 34 part R: the simulator's time for this shape, for the record)
    vgpu::amdcard::RouteSeen& s = d.route_seen[t_route_key];
    ++s.sim_n, s.sim_sum += dt;
    t_route_key = 0;
  }
  if (logging())
    std::fprintf(stderr, "amdcard: the simulator ran %s in %.4f s (%.3g s per work-item, %llu work-items, %llu code bytes)\n", job.kernel->name.c_str(), dt,
                 dt / static_cast<double>(t_sim_items), static_cast<unsigned long long>(t_sim_items), static_cast<unsigned long long>(job.kernel->size));
  if (kept_by_gate && !(card().tried && card().ok)) d.kept_s += dt;
}

// The delta and gate part of the exit summary line.
void delta_summary() {
  if (!(vgpu::amdcard::delta_on() || vgpu::amdcard::gate_on())) return;
  {
    const Delta& d = delta();
    std::fprintf(stderr, " delta: on=%d hash_kernel=%d pages_pushed=%llu pages_pulled=%llu zeroed_mib=%.1f sim_hashed_mib=%.1f sim_hash_s=%.3f card_hashed_mib=%.1f card_hash_s=%.3f resyncs=%llu gate=%d kept_s=%.3f",
                 vgpu::amdcard::delta_on() ? 1 : 0, d.hash_ok ? 1 : 0, static_cast<unsigned long long>(d.pages_pushed),
                 static_cast<unsigned long long>(d.pages_pulled), d.zeroed / 1048576.0, d.sim_hashed / 1048576.0, d.sim_hash_s,
                 d.card_hashed / 1048576.0, d.card_hash_s, static_cast<unsigned long long>(d.resyncs), vgpu::amdcard::gate_on() ? 1 : 0, d.kept_s);
    if (vgpu::amdcard::route_on() && vgpu::amdcard::gate_on())
      std::fprintf(stderr, " route: record=%d shapes=%zu gain_s=%.3f start=%d to_card=%llu to_sim=%llu", d.route_had ? 1 : 0, d.route_old.shapes.size(),
                   d.route_plan.gain, d.route_plan.start ? 1 : 0, static_cast<unsigned long long>(d.route_card), static_cast<unsigned long long>(d.route_sim));
  }
}
