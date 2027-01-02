// Round 37 part V (patch 0214, docs/amdfeat-r37.md): VGPU_HOST_GPU_AMD_RESIDENT=1 and _QUEUE=1. Included by amdcard_r30.inc inside namespace amdcard_r30.
//
// From the program's first card launch on, the card holds its memory. A launch copies to the card only the chunks the host changed since the last one and
// copies nothing back; the chunk states and what each access does to them are in vgpu/amdcard_r37.hpp. The simulator's memory manager asks a CardGate before any
// access to an allocation with chunks the card holds (the same hook as the NVIDIA path's), so whatever reads the memory (the shim, a kernel in the simulator, a
// peer) finds the right bytes. The shim's copies and fills are made on the card directly (card_copy, card_fill).
//
// Three things keep two threads from losing each other's bytes:
//   Card::mu        every state change, and every call to the card
//   Resident::ops   shared by a copy or fill of the program's for as long as it runs, alone by a launch's step on the card. Taken before Card::mu, never after it.
//   sim_running     while a kernel runs in the simulator nothing is put on the card: launches of other streams go to the simulator too (they may be what the running
//                   kernel waits for, so they must not wait for it), and copies use the simulator's memory
//
// Module variables: the card's loader has its own copy of each, so an allocation that holds a module (Card::image_at) is not the card's to keep: its chunks are never
// Card, and the variables are a group with one state of their own (CardModule::vars_at).
//
// A hang or a failed launch: the simulator can run the launch only while it has all the bytes. When the card holds some alone, the program ends with an error and
// status 124 (data_lost), as on the NVIDIA path. Without RESIDENT every such launch is still recovered (docs/amdwatch-r36.md).

struct ResAlloc {
  vgpu::amdcard::ResChunks a;
  std::atomic<uint32_t>* slot = nullptr;   // the memory manager's count of chunks the card holds (freed with the allocation; before_free comes first)
  bool image = false;                      // holds a module's image and variables
};

struct Resident {
  std::shared_mutex ops;
  // all below: Card::mu
  bool active = false;
  std::atomic<bool> on{false};                 // = active, for the copies' first look
  vgpu::MemoryManager* mem = nullptr;
  std::map<uint64_t, ResAlloc> allocs;         // by base
  std::set<uint64_t> touched;                  // allocations with a chunk that is not Card (images: not Both): what a launch has to look at
  uint64_t gen = ~0ull;                        // MemoryManager::card_layout_generation the table was made from
  uint64_t blocker_gen = ~0ull;
  bool blocked = false;
  uint64_t card_only = 0;                      // chunks in Card, all allocations
  uint64_t vars_only = 0;                      // modules whose variables are in Card
  int sim_running = 0;
  double sim_spent = 0;                        // seconds the simulator has spent on launches before the card's first one (res_pays)
  // QUEUE: launches not waited for
  uint64_t queued = 0;
  std::vector<uint64_t> queued_keys;
  // (round 39 part m, docs/amdcard2-r39.md) The queue in groups, each ended by an event on the card, oldest first; `tail` has no event yet.
  struct Group {
    void* ev = nullptr;
    double limit_s = 0;
    uint64_t n = 0;
    std::string kernel;   // the last one
  };
  std::deque<Group> groups;
  Group tail;
  std::vector<void*> events;   // not in use
  // stats
  uint64_t launches = 0, pushed_chunks = 0, zeroed_chunks = 0, pulled_chunks = 0, settles = 0, settled_chunks = 0, copies_in = 0, copies_out = 0, copies_dd = 0, fills = 0,
           waits = 0, var_pushes = 0, var_pulls = 0;
};
Resident& res() {
  static Resident* r = new Resident;
  return *r;
}

thread_local int t_card_own = 0;        // this thread is moving bytes itself: the gate lets it through
struct OwnMove {
  OwnMove() { ++t_card_own; }
  ~OwnMove() { --t_card_own; }
};
thread_local bool t_sim_counted = false;   // this thread's launch is counted in sim_running
thread_local double t_sim_from = 0;        // ... since when

bool card_holds_data() { return res().card_only || res().vars_only; }

void data_lost(Card& c, const char* what) {
  std::fprintf(stderr,
               "amdcard: %s: %s, and only the card held %.1f MiB of the program's memory, so the simulator cannot go on from there: the program ends here (status 124). "
               "VGPU_HOST_GPU_AMD_RESIDENT=0 keeps every result in the simulator too. The card may still be busy or hung: check it (dmesg, amd-smi) before giving it more work.\n",
               c.kernel.c_str(), what, res().card_only * (vgpu::amdcard::kResChunk / 1048576.0));
  std::fflush(nullptr);
  _exit(124);
}

// Publishes an allocation's new count, and what the launch has to look at.
void res_update(uint64_t base, ResAlloc& r) {
  Resident& R = res();
  const uint32_t v = static_cast<uint32_t>(r.a.card_valid());
  const uint32_t old = r.slot->exchange(v, std::memory_order_relaxed);
  if (!old && v) {
    R.mem->card_resident_count().fetch_add(1, std::memory_order_relaxed);
    R.mem->card_void_lookups({base});
  }
  if (old && !v) R.mem->card_resident_count().fetch_sub(1, std::memory_order_relaxed);
  if (r.image ? r.a.host() > 0 : r.a.card() != r.a.chunks()) R.touched.insert(base);
  else R.touched.erase(base);
}
// Runs `f` (a change of r.a) with the total of Card chunks kept.
template <class F>
void res_change(uint64_t base, ResAlloc& r, F&& f) {
  res().card_only -= r.a.card();
  f();
  res().card_only += r.a.card();
  res_update(base, r);
}

// The card has finished everything it was given: `dt` seconds were spent waiting for it.
void res_waited(Card& c, double dt) {
  Resident& R = res();
  if (!R.queued) return;
  ++R.waits;
  if (!R.queued_keys.empty()) {   // (the route record's time per launch: the queued ones share the wait)
    Delta& d = delta();
    const DeltaLock g(d);
    for (const uint64_t k : R.queued_keys) d.route_seen[k].card_sum += dt / static_cast<double>(R.queued_keys.size());
  }
  R.queued = 0;
  R.queued_keys.clear();
  for (Resident::Group& g : R.groups) R.events.push_back(g.ev);
  R.groups.clear(), R.tail = {};
  c.pending_s = 0;
}
// (round 39 part m) Waits for the groups of the queue one by one, each within the limits of its own launches. A single wait for the whole queue had to allow for the
// limits of everything in it: a kernel that hung with three calls behind it was found after four limits, and the message named the last of them.
// What comes after the last event is left to the caller's own wait. 0: done; else the error, or kAbandoned (a program whose bytes only the card has ends in guarded()).
int res_settle(Card& c) {
  Resident& R = res();
  while (!R.groups.empty()) {
    const Resident::Group g = R.groups.front();
    const double all = std::exchange(c.pending_s, 0.0);
    std::string now = std::exchange(c.kernel, g.n > 1 ? g.kernel + " or one of the " + std::to_string(g.n - 1) + " launches before it" : g.kernel);
    const int e = guarded(c, "the kernel", g.limit_s, [h = &c.h, ev = g.ev] { return h->hipEventSynchronize(ev); });
    c.pending_s = std::max(all - g.limit_s, 0.0);
    if (e) return e;
    c.kernel = std::move(now);
    R.events.push_back(g.ev);
    R.groups.pop_front();
  }
  return 0;
}
bool res_drain(Card& c) {
  if (!res().queued) return true;
  const double t0 = now_s();
  if (res_settle(c)) return false;
  const int e = guarded(c, "the queued kernels", c.watch.call_limit(0), [h = &c.h] { return h->hipDeviceSynchronize(); });
  if (e == 0) res_waited(c, now_s() - t0);
  return e == 0;
}
// At exit: ROCm's teardown waits for the last command without a limit, so the queue is drained here, within it. False: it did not end (and its teardown must not run).
bool res_drain_at_exit(Card& c) {
  std::unique_lock<std::mutex> g(c.mu, std::try_to_lock);
  if (!g.owns_lock()) return false;
  Resident& R = res();
  R.card_only = 0, R.vars_only = 0;   // (nobody reads it any more: a hang here is not a loss)
  return res_drain(c);
}

// Chunks [first, first + count) of the allocation at `base`, simulator to card. Untouched chunks are cleared there, and so are chunks of one byte value.
bool res_push(Card& c, uint64_t base, const ResAlloc& r, uint64_t first, uint64_t count) {
  using vgpu::amdcard::kResChunk;
  Resident& R = res();
  const OwnMove own;
  std::vector<const uint8_t*> at(count);
  if (R.mem->card_chunk_ptrs(base, first, count, at.data()) != 1) return false;
  const auto kind = [&](uint64_t i) -> int {   // -1: data; 0-255: every byte is that
    if (!at[i]) return 0;
    if (!(reinterpret_cast<uintptr_t>(at[i]) & 1)) return -1;
    uint8_t b = 0;
    R.mem->read(base + (first + i) * kResChunk, &b, 1);
    return b;
  };
  for (uint64_t i = 0; i < count;) {
    const int k = kind(i);
    uint64_t n = 1;
    while (i + n < count && kind(i + n) == k) ++n;
    const uint64_t lo = base + (first + i) * kResChunk, len = std::min((first + i + n) * kResChunk, r.a.size()) - (first + i) * kResChunk;
    if (k < 0) {
      if (!push(c, *R.mem, lo, lo, len)) return false;
      R.pushed_chunks += n;
    } else {
      for (uint64_t z = 0; z < len;) {
        const uint64_t m = piece(c, lo + z, len - z);
        if (guarded(c, "a clear on the card", c.watch.call_limit(m), [h = &c.h, to = lo + z, m, k] { return h->hipMemset(reinterpret_cast<void*>(to), k, m); })) return false;
        z += m;
      }
      R.zeroed_chunks += n;
    }
    i += n;
  }
  return true;
}
bool res_push(Card& c, uint64_t base, const ResAlloc& r, const vgpu::amdcard::ChunkRuns& runs) {
  for (const auto& [f, n] : runs)
    if (!res_push(c, base, r, f, n)) return false;
  return true;
}

// Chunks of `runs`, card to simulator. A failure here has lost them.
void res_pull(Card& c, uint64_t base, const ResAlloc& r, const vgpu::amdcard::ChunkRuns& runs) {
  using vgpu::amdcard::kResChunk;
  Resident& R = res();
  const OwnMove own;
  for (const auto& [f, count] : runs)
    for (uint64_t at = f; at < f + count;) {
      const uint64_t n = std::min<uint64_t>(f + count - at, 512);   // (32 MiB of host buffer at a time)
      const uint64_t lo = at * kResChunk, len = std::min((at + n) * kResChunk, r.a.size()) - lo;
      std::vector<uint8_t> buf(len);
      const double t0 = now_s();
      if (!pull(c, base + lo, buf)) data_lost(c, "a copy from the card failed");
      res_waited(c, now_s() - t0);   // (a copy on the default stream comes after every launch queued there)
      R.mem->write(base + lo, buf.data(), len);
      R.pulled_chunks += n;
      at += n;
    }
}

// A module's variables, between the simulator's image of it and the card's.
void res_vars_pull(Card& c, CardModule& cm) {
  if (cm.vars_at != vgpu::amdcard::At::Card) return;
  Resident& R = res();
  const OwnMove own;
  for (const CardModule::Var& v : cm.vars) {
    std::vector<uint8_t> buf(v.size);
    if (!pull(c, v.card, buf)) data_lost(c, "a copy from the card failed");
    R.mem->write(v.sim, buf.data(), buf.size());
  }
  cm.vars_at = vgpu::amdcard::At::Both, --R.vars_only, ++R.var_pulls;
}

std::map<uint64_t, ResAlloc>::iterator res_find(uint64_t addr) {
  auto& m = res().allocs;
  auto it = m.upper_bound(addr);
  if (it == m.begin()) return m.end();
  --it;
  return addr - it->first < it->second.a.size() ? it : m.end();
}

// The simulator's side reads or writes [addr, addr + len). Card::mu is held.
void res_host_access(Card& c, uint64_t addr, uint64_t len, bool write) {
  Resident& R = res();
  if (!R.active) return;
  const auto it = res_find(addr);
  if (it == R.allocs.end()) return;
  ResAlloc& r = it->second;
  const uint64_t base = it->first;
  const auto sp = vgpu::amdcard::res_span(base, r.a.size(), addr, len);
  if (!sp.any) return;
  if (r.image) {
    if (const auto im = c.image_at.find(base); im != c.image_at.end())
      if (const auto cm = c.modules.find(im->second); cm != c.modules.end()) {
        // (a write anywhere in the image counts: its chunks may all be Host afterwards, and the gate would not be asked about the next write)
        const bool hit = write || std::any_of(cm->second.vars.begin(), cm->second.vars.end(), [&](const auto& v) { return addr < v.sim + v.size && (len >= v.sim || addr + len > v.sim); });
        if (hit) {
          res_vars_pull(c, cm->second);
          if (write) cm->second.vars_at = vgpu::amdcard::At::Host;
        }
      }
  }
  const auto need = r.a.before_host(sp, write);
  if (need.empty() && !write) return;
  res_pull(c, base, r, need);
  res_change(base, r, [&] { r.a.host_done(sp, write); });
}

struct ResGate final : vgpu::CardGate {
  void before_access(uint64_t addr, uint64_t len, bool write) override {
    if (t_card_own) return;
    Card& c = card();
    std::lock_guard<std::mutex> g(c.mu);
    res_host_access(c, addr, len, write);
  }
  void before_free(uint64_t base) override {
    Card& c = card();
    std::lock_guard<std::mutex> g(c.mu);
    Resident& R = res();
    const auto drop = [&](std::map<uint64_t, ResAlloc>::iterator it) {
      R.card_only -= it->second.a.card();
      if (it->second.slot->exchange(0, std::memory_order_relaxed)) R.mem->card_resident_count().fetch_sub(1, std::memory_order_relaxed);
      if (const auto im = c.image_at.find(it->first); im != c.image_at.end()) {
        if (const auto cm = c.modules.find(im->second); cm != c.modules.end() && cm->second.vars_at == vgpu::amdcard::At::Card)
          cm->second.vars_at = vgpu::amdcard::At::Host, --R.vars_only;
        c.image_at.erase(im);
      }
      R.touched.erase(it->first);
      return R.allocs.erase(it);
    };
    if (base == UINT64_MAX) {
      for (auto it = R.allocs.begin(); it != R.allocs.end();) it = drop(it);
    } else if (const auto it = R.allocs.find(base); it != R.allocs.end()) {
      drop(it);
    }
  }
};

// The program's route record for a launch made while the card holds its memory. The record's own choice between the two sides was made for launches that copy
// everything both ways, so here only one thing in it counts: a shape the card did not finish in an earlier run. False: keep it off the card.
bool res_route(const LaunchJob& job) {
  using namespace vgpu::amdcard;
  if (!route_on() || !gate_on()) return true;
  const uint32_t grid[3] = {job.grid.x, job.grid.y, job.grid.z}, block[3] = {job.block.x, job.block.y, job.block.z};
  Delta& d = delta();
  const DeltaLock g(d);
  const uint64_t key = shape_key(job.kernel->name, grid, block, launch_flops(job));
  route_load(d, job.device->profile().gcn_arch_full);
  ++d.route_seen[key].launches;
  t_route_key = key;
  const auto it = d.route_old.shapes.find(key);
  return it == d.route_old.shapes.end() || it->second.card_s < kLostCardS / 2;
}

// The gate (docs/amddelta-r33.md) weighs one launch against the card's start, which a program of many small launches never repays one by one. With RESIDENT the
// start is paid once and later launches copy nothing back, so it is weighed against the program: once the simulator has spent as long on launches as the start
// takes, the card starts. (At worst the program takes that much longer than it would have.)
bool res_pays(const LaunchJob& job) {
  if (!vgpu::amdcard::resident_on()) return false;
  static const double start_s = vgpu::amdcard::GateCosts::from_env(job.device->profile().gcn_arch_full).start_s;
  return res().sim_spent >= start_s && res_route(job);
}

// The table is the memory manager's list of live allocations. False: some of the program's memory is not in it, or lies outside the window.
bool res_layout(Card& c) {
  Resident& R = res();
  if (const uint64_t b = R.mem->card_blocker_generation(); b != R.blocker_gen) R.blocker_gen = b, R.blocked = R.mem->card_blocker() != nullptr;
  if (R.blocked) return false;
  const uint64_t gen = R.mem->card_layout_generation();
  if (gen == R.gen) return true;
  const auto ranges = R.mem->live_ranges();
  uint64_t top = c.base;
  for (const auto& [b, n] : ranges) {
    if (b < c.base || b + n > c.base + vgpu::kDeviceVaStride) return false;
    top = std::max(top, b + n);
    auto it = R.allocs.find(b);
    if (it != R.allocs.end() && it->second.a.size() == n) continue;
    std::atomic<uint32_t>* slot = R.mem->card_slot(b);
    if (!slot) continue;   // (freed by another thread since the list was made)
    ResAlloc r;
    r.a = vgpu::amdcard::ResChunks(n);
    r.slot = slot;
    r.image = c.image_at.count(b) != 0;
    if (it != R.allocs.end()) R.card_only -= it->second.a.card(), R.allocs.erase(it);
    R.allocs[b] = std::move(r);
    R.touched.insert(b);
  }
  for (auto it = R.allocs.begin(); it != R.allocs.end();) {   // (an entry listed while its allocation was being freed; its slot is gone)
    const auto at = std::lower_bound(ranges.begin(), ranges.end(), std::pair<uint64_t, uint64_t>{it->first, 0});
    if (at != ranges.end() && at->first == it->first) ++it;
    else R.card_only -= it->second.a.card(), R.touched.erase(it->first), it = R.allocs.erase(it);
  }
  if (!ensure_mapped(c, top)) return false;
  R.gen = gen;
  return true;
}

// The simulator is about to run a launch: every byte only the card holds comes back, and the card's copy is given up (the kernel may write anything).
void res_before_sim(Card& c) {
  Resident& R = res();
  // (counted before the card's first launch too: that one must not start while a kernel runs here. Round 38 part I: and counted without RESIDENT, where a card
  // launch lists and copies the memory the running kernel is still writing)
  if (c.hung && card_holds_data()) data_lost(c, c.why.empty() ? "the card cannot be used any more" : c.why.c_str());
  if (R.active && !R.sim_running) {
    ++R.settles;
    for (auto& [id, cm] : c.modules) {
      if (cm.vars.empty()) continue;
      res_vars_pull(c, cm);
      cm.vars_at = vgpu::amdcard::At::Host;
    }
    for (auto& [b, r] : R.allocs) {
      const auto need = r.a.runs(vgpu::amdcard::At::Card);
      for (const auto& [f, n] : need) (void)f, R.settled_chunks += n;
      res_pull(c, b, r, need);
      res_change(b, r, [&, a = &r] { a->a.set_all(vgpu::amdcard::At::Host); });
    }
  }
  ++R.sim_running;
  t_sim_counted = true;
  t_sim_from = now_s();
}
// Around the simulator's run of a launch (patch 0214, run_launch): counted by res_before_sim, given back here however the run ends.
struct SimScope {
  SimScope() = default;
  SimScope(const SimScope&) = delete;
  ~SimScope() {
    if (!t_sim_counted) return;
    t_sim_counted = false;
    std::lock_guard<std::mutex> g(card().mu);
    --res().sim_running;
    if (!res().active) res().sim_spent += now_s() - t_sim_from;
  }
};

// One launch on the card with its memory kept there. Card::mu and Resident::ops (alone) are held, the card has started. Any refusal is followed by
// res_before_sim, in refuse().
Refusal res_launch(Card& c, const LaunchJob& job, const std::vector<vgpu::MemoryManager::HostSpan>& spans) {
  using vgpu::amdcard::At;
  Resident& R = res();
  vgpu::MemoryManager& mem = job.device->memory();
  const Module& m = *job.module;
  const Kernel& k = *job.kernel;
  if (R.active && R.mem != &mem) return Refusal::HostMemory;   // (the window is one device's)
  if (R.sim_running) return Refusal::Gate;
  if (!vgpu::amdcard::isa_runs_on(isa_of(c, m), c.arch)) return Refusal::Arch;
  if (R.active && !res_route(job)) return Refusal::Gate;   // (the record says the card did not finish this one)
  const double t0 = now_s();
  if (!c.watch.on) on_card_thread(c.h.ctype_init), c.h.hipSetDevice(c.dev);
  CardModule* cm = module_on_card(c, m);
  if (!cm) return Refusal::CardLoad;
  void* f = nullptr;
  if (const auto it = cm->functions.find(k.name); it != cm->functions.end()) f = it->second;
  else {
    auto got = std::make_shared<void*>(nullptr);
    if (!guarded(c, "a kernel's lookup", c.watch.call_limit(0), [h = &c.h, got, mod = cm->mod, name = k.name] { return h->hipModuleGetFunction(got.get(), mod, name.c_str()); }))
      f = cm->functions[k.name] = *got;
  }
  if (!f) return Refusal::CardLoad;
  if (!R.active) {
    static ResGate* gate = new ResGate;   // never destroyed: the memory manager may outlive the shim's statics
    R.mem = &mem;
    mem.set_card_gate(gate);
    R.active = true;
    R.on.store(true, std::memory_order_release);
  }
  if (!res_layout(c)) return Refusal::Memory;
  if (!spans.empty() && !host_on_card(c, mem, spans)) return Refusal::HostMemory;
  for (const uint64_t b : std::vector<uint64_t>(R.touched.begin(), R.touched.end())) {
    ResAlloc& r = R.allocs.at(b);
    if (!r.a.host()) continue;
    if (!res_push(c, b, r, r.a.runs(At::Host))) return Refusal::CardError;
    res_change(b, r, [&] {
      for (const auto& [first, n] : r.a.runs(At::Host)) r.a.set(first, first + n - 1, At::Both);
    });
  }
  if (!cm->vars.empty() && cm->vars_at == At::Host) {
    const OwnMove own;
    for (const CardModule::Var& v : cm->vars)
      if (!push(c, mem, v.sim, v.card, v.size)) return Refusal::CardError;
    cm->vars_at = At::Both, ++R.var_pushes;
  }
  const bool prints = admit_hostcall(c, k);
  const bool wait = !vgpu::amdcard::queue_on() || prints || !spans.empty();
  std::vector<vgpu::amdcard::ArgSpan> as;
  for (const vgpu::amd::KernelArg& a : k.args) as.push_back({a.offset, a.size, a.hidden()});
  std::vector<uint8_t> args(job.args);
  size_t nbytes = std::min<size_t>(vgpu::amdcard::explicit_bytes(as, static_cast<uint32_t>(args.size())), args.size());
  args.resize(std::max<size_t>(nbytes, 8));
  const double limit_s = launch_limit(c, job);
  const double t1 = now_s();
  auto ran = std::make_shared<bool>(false);
  // (round 39 part m) An event ends each group of 1 + queued / 16 launches: a short queue has one a launch, a queue of 1024 about 60.
  struct Mark {
    void* ev = nullptr;
    bool on = false;
  };
  auto mark = std::make_shared<Mark>();
  mark->on = !wait && c.h.hipEventCreate && c.h.hipEventRecord && c.h.hipEventSynchronize && R.tail.n >= R.queued / 16;
  if (mark->on && !R.events.empty()) mark->ev = R.events.back(), R.events.pop_back();
  const int e = guarded(c, "the kernel", limit_s, [ran, mark, wait, prints, h = &c.h, f, grid = job.grid, block = job.block, shared = job.shared, args = std::move(args), nbytes]() mutable {
    void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, args.data(), HIP_LAUNCH_PARAM_BUFFER_SIZE, &nbytes, HIP_LAUNCH_PARAM_END};
    if (const int l = h->hipModuleLaunchKernel(f, grid.x, grid.y, grid.z, block.x, block.y, block.z, shared, nullptr, nullptr, nbytes ? extra : nullptr)) return l;
    *ran = true;
    if (mark->on && ((!mark->ev && h->hipEventCreate(&mark->ev)) || h->hipEventRecord(mark->ev, nullptr))) mark->on = false;   // (the group goes on)
    const int w = wait ? h->hipDeviceSynchronize() : 0;
    if (prints && h->ns_fflush) h->ns_fflush(nullptr);
    return w;
  });
  if (e) {
    if (e == kAbandoned) route_card_lost();   // (guarded ended the program if the card held data alone: here the simulator has every byte)
    if (!spans.empty() && (e == kAbandoned || *ran)) host_half_done(c, e == kAbandoned ? "did not finish in time" : c.h.hipGetErrorString(e));
    if (e != kAbandoned && logging()) std::fprintf(stderr, "amdcard: %s failed on the card: %s\n", k.name.c_str(), c.h.hipGetErrorString(e));
    if (e != kAbandoned && *ran && card_holds_data()) data_lost(c, "the kernel failed on the card");   // (it may have written part of its output)
    return e == kAbandoned ? Refusal::Hung : Refusal::CardError;
  }
  // What it wrote is not known: the card's bytes are the right ones from here on, everywhere.
  for (const uint64_t b : std::vector<uint64_t>(R.touched.begin(), R.touched.end())) {
    ResAlloc& r = R.allocs.at(b);
    if (!r.image) res_change(b, r, [&] { r.a.set_all(At::Card); });
  }
  if (!cm->vars.empty() && cm->vars_at != At::Card) cm->vars_at = At::Card, ++R.vars_only;
  const double t2 = now_s();
  c.st.card_s += t2 - t1;
  c.st.copy_s += t1 - t0;
  ++c.st.card, ++R.launches;
  if (wait) {
    res_waited(c, 0);
  } else {
    c.pending_s += limit_s;
    R.tail.limit_s += limit_s, ++R.tail.n, R.tail.kernel = k.name;
    if (mark->on) R.tail.ev = mark->ev, R.groups.push_back(std::exchange(R.tail, {}));
    else if (mark->ev) R.events.push_back(mark->ev);
    if (++R.queued, t_route_key) R.queued_keys.push_back(t_route_key);
  }
  route_card_done(t2 - t0);
  if (R.queued >= 1024 && !res_drain(c) && card_holds_data()) data_lost(c, "a queued kernel failed on the card");
  if (logging()) std::fprintf(stderr, "amdcard: %s on the card, %s %.3f ms\n", k.name.c_str(), wait ? "done in" : "queued in", (t2 - t1) * 1e3);
  return Refusal::None;
}

// ---- the program's copies and fills ----------------------------------------------------------------------------------------------------------------------
// The shim holds this around each copy or fill it makes (patch 0214): a launch's step on the card does not begin while one is under way. (round 38 part I: without RESIDENT too)
struct HostOp {
  std::shared_lock<std::shared_mutex> l;
  HostOp() {
    if (enabled()) l = std::shared_lock<std::shared_mutex>(res().ops);
  }
};

// The allocation all of [va, va + n) lies in, when the card may hold it.
ResAlloc* res_side(Card& c, vgpu::MemoryManager* mem, uint64_t va, uint64_t n, uint64_t* base) {
  Resident& R = res();
  if (mem != R.mem) return nullptr;
  auto it = res_find(va);
  if (it == R.allocs.end()) {
    if (!res_layout(c)) return nullptr;
    it = res_find(va);
  }
  if (it == R.allocs.end() || it->second.image || n > it->second.a.size() - (va - it->first)) return nullptr;
  if (it->first + it->second.a.size() > c.mapped_end) return nullptr;
  *base = it->first;
  return &it->second;
}
// A step of a copy that failed. The card's bytes are lost if it held any alone; if not, the simulator makes the copy.
bool res_copy_failed(Card& c) {
  if (card_holds_data()) data_lost(c, "a copy on the card failed");
  return false;
}

// One row of a copy: `to` and `from` say which sides are device memory (`tm`, `fm`: whose). True: made on the card, the states say so. False: nothing was
// done, and the simulator's memory makes it (through the gate). The caller holds a HostOp.
bool card_copy(vgpu::MemoryManager* tm, bool to, uint64_t dst, vgpu::MemoryManager* fm, bool from, uint64_t src, uint64_t n) {
  Resident& R = res();
  if (!R.on.load(std::memory_order_acquire) || !n || (!to && !from)) return false;
  Card& c = card();
  std::lock_guard<std::mutex> g(c.mu);
  if (!R.active || c.hung || R.sim_running) return false;
  uint64_t db = 0, sb = 0;
  ResAlloc *d = nullptr, *s = nullptr;
  // (both looked up first: res_side may rebuild the table, whose nodes stay where they are)
  if (to && !(d = res_side(c, tm, dst, n, &db))) return false;
  if (from && !(s = res_side(c, fm, src, n, &sb))) return false;
  if (to && from && src < dst + n && dst < src + n) return false;
  using namespace vgpu::amdcard;
  const auto ds = to ? res_span(db, d->a.size(), dst, n) : ChunkSpan37{}, ss = from ? res_span(sb, s->a.size(), src, n) : ChunkSpan37{};
  if (from && !s->a.any(At::Card, ss)) return false;   // (the simulator has the bytes: no reason to ask the card for them)
  if (from) {
    if (!res_push(c, sb, *s, s->a.before_card(ss, false))) return res_copy_failed(c);
    res_change(sb, *s, [&] { s->a.card_done(ss, false); });
  }
  if (to) {
    const auto need = d->a.before_card(ds, true);
    if (!res_push(c, db, *d, need)) return res_copy_failed(c);
    res_change(db, *d, [&] {
      for (const auto& [f, k] : need) d->a.set(f, f + k - 1, At::Both);
    });
  }
  const char* const what = to ? (from ? "a copy on the card" : "a copy to the card") : "a copy from the card";
  const int kind = to ? (from ? 3 : kH2D) : kD2H;   // (3: hipMemcpyDeviceToDevice)
  const double t0 = now_s();
  if (!to && res_settle(c)) return res_copy_failed(c);
  for (uint64_t at = 0; at < n;) {
    uint64_t m = std::min<uint64_t>(n - at, 32ull << 20);
    if (to) m = piece(c, dst + at, m);
    if (from) m = piece(c, src + at, m);
    // (the program's own memory is given to the card's HIP: after an expiry the process ends or never frees it into use by us; see data_lost)
    if (guarded(c, what, c.watch.call_limit(m), [h = &c.h, a = dst + at, b = src + at, m, kind] { return h->hipMemcpy(reinterpret_cast<void*>(a), reinterpret_cast<const void*>(b), m, kind); })) {
      // (nothing was marked: with every byte in the simulator it makes the copy, over whatever arrived)
      return res_copy_failed(c);
    }
    at += m;
  }
  if (!to) res_waited(c, now_s() - t0);
  if (to) res_change(db, *d, [&] { d->a.card_done(ds, true); });
  (to ? (from ? R.copies_dd : R.copies_in) : R.copies_out) += 1;
  if (to && !from) c.st.pushed += n;
  if (!to) c.st.pulled += n;
  return true;
}

// One row of a fill of device memory. As card_copy.
bool card_fill(vgpu::MemoryManager* mem, uint64_t at, const uint8_t* pattern, uint32_t plen, uint64_t n) {
  Resident& R = res();
  if (!R.on.load(std::memory_order_acquire) || !n) return false;
  Card& c = card();
  std::lock_guard<std::mutex> g(c.mu);
  if (!R.active || c.hung || R.sim_running) return false;
  const vgpu::amdcard::CardFill f = vgpu::amdcard::card_fill_of(at, pattern, plen, n);
  if (!f.width || (f.width == 2 && !c.h.hipMemsetD16) || (f.width == 4 && !c.h.hipMemsetD32)) return false;
  uint64_t base = 0;
  ResAlloc* r = res_side(c, mem, at, n, &base);
  if (!r) return false;
  const auto sp = vgpu::amdcard::res_span(base, r->a.size(), at, n);
  const auto need = r->a.before_card(sp, true);
  if (!res_push(c, base, *r, need)) return res_copy_failed(c);
  res_change(base, *r, [&] {
    for (const auto& [first, k] : need) r->a.set(first, first + k - 1, vgpu::amdcard::At::Both);
  });
  for (uint64_t z = 0; z < n;) {
    const uint64_t m = piece(c, at + z, n - z);
    if (guarded(c, "a fill on the card", c.watch.call_limit(m), [h = &c.h, p = reinterpret_cast<void*>(at + z), f, m] {
          return f.width == 1 ? h->hipMemset(p, static_cast<int>(f.value), m) : f.width == 2 ? h->hipMemsetD16(p, static_cast<unsigned short>(f.value), m / 2) : h->hipMemsetD32(p, static_cast<int>(f.value), m / 4);
        }))
      return res_copy_failed(c);
    z += m;
  }
  res_change(base, *r, [&] { r->a.card_done(sp, true); });
  ++R.fills;
  return true;
}

void r37_summary() {
  if (vgpu::amdcard::admit_on()) {
    const Admit& a = admit();
    std::fprintf(stderr, " admit: on=1 made_now=%zu buffers=%llu dropped=%llu same_address=%d span_launches=%llu print_launches=%llu", a.made.size(), static_cast<unsigned long long>(a.n_registered),
                 static_cast<unsigned long long>(a.n_dropped), a.same_address ? 1 : 0, static_cast<unsigned long long>(a.span_launches), static_cast<unsigned long long>(a.print_launches));
  }
  if (vgpu::amdcard::resident_on()) {
    const Resident& R = res();
    const auto u = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    std::fprintf(stderr,
                 " resident: on=1 launches=%llu pushed_chunks=%llu cleared_chunks=%llu pulled_chunks=%llu settles=%llu settled_chunks=%llu copies_in=%llu copies_out=%llu "
                 "copies_dd=%llu fills=%llu var_pushes=%llu var_pulls=%llu queue=%d waits=%llu",
                 u(R.launches), u(R.pushed_chunks), u(R.zeroed_chunks), u(R.pulled_chunks), u(R.settles), u(R.settled_chunks), u(R.copies_in), u(R.copies_out), u(R.copies_dd),
                 u(R.fills), u(R.var_pushes), u(R.var_pulls), vgpu::amdcard::queue_on() ? 1 : 0, u(R.waits));
  }
}
