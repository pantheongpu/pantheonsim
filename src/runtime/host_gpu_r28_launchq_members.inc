  // ---- round 28 part O (patch 0071, docs/launchq-r28.md): the fixed cost of a launch on the card -------------------------------------------------------
  // Members of Runtime::Impl, included in its body after host_gpu_r27_route_members.inc.
  //
  // (1) The split (VGPU_HOST_GPU_LAUNCHQ_PROF=1; off: nothing below runs and no driver call is wrapped). Every driver call the mode makes through `api`
  // is timed and counted (r28launchq_wrap_api, after Api::load), apart inside a launch's entry (Runtime::try_launch, R28LaunchqEntry) and outside it (the
  // gate's pulls, the simulator's launches, the program's own waits, the libraries' calls). Summary line `host_gpu_launchq_prof:` at exit; a server killed
  // before its exit (Ollama's runner) writes the same line to VGPU_HOST_GPU_LAUNCHQ_PROF_FILE, at a timed call when 5 ms have passed since the last write.
  struct R28LaunchqProf {
    enum Call { kLaunch, kSync, kHtoD, kDtoH, kDtoD, kHtoDAsync, kEvSync, kEvRec, kSetCur, kGetFn, kFuncAttr, kGraph, kCalls };
    Api real;                               // the driver's own entries
    bool on = false;
    std::atomic<uint64_t> n[2][kCalls] = {}, ns[2][kCalls] = {}, bytes[2][kCalls] = {};   // [0] outside a launch's entry, [1] inside
    std::atomic<uint64_t> entries[2] = {}, entry_ns[2] = {};                              // [0] kept (the simulator's or a host path's), [1] sent
    std::atomic<uint64_t> settles = {}, settle_ns = {};                                   // settle(): the wait and what follows it (the write map)
    void* graph_launch = nullptr;
    std::atomic<Impl*> owner = {};          // the runtime whose card_seconds the line carries (the first to launch)
    std::atomic<uint64_t> written_ns = {};
    const char* file = nullptr;
  };
  static R28LaunchqProf& r28launchq_prof() {
    static R28LaunchqProf p;
    return p;
  }
  static bool& r28launchq_in_entry() {
    static thread_local bool in = false;
    return in;
  }
  static uint64_t r28launchq_ns() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
  }
  struct R28LaunchqCall {
    const int c;
    const uint64_t t0, b;
    explicit R28LaunchqCall(int call, uint64_t bytes_moved = 0) : c(call), t0(r28launchq_ns()), b(bytes_moved) {}
    ~R28LaunchqCall() {
      R28LaunchqProf& p = r28launchq_prof();
      const int in = r28launchq_in_entry() ? 1 : 0;
      p.n[in][c].fetch_add(1, std::memory_order_relaxed);
      p.ns[in][c].fetch_add(r28launchq_ns() - t0, std::memory_order_relaxed);
      if (b) p.bytes[in][c].fetch_add(b, std::memory_order_relaxed);
      if (p.file) r28launchq_prof_file(false);
    }
  };
  static CUresult r28launchq_w_launch(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned sh, void* s, void** p, void** x) {
    R28LaunchqCall t(R28LaunchqProf::kLaunch);
    return r28launchq_prof().real.cuLaunchKernel(f, gx, gy, gz, bx, by, bz, sh, s, p, x);
  }
  static CUresult r28launchq_w_sync() {
    R28LaunchqCall t(R28LaunchqProf::kSync);
    return r28launchq_prof().real.cuCtxSynchronize();
  }
  static CUresult r28launchq_w_htod(CUdeviceptr d, const void* h, size_t n) {
    R28LaunchqCall t(R28LaunchqProf::kHtoD, n);
    return r28launchq_prof().real.cuMemcpyHtoD(d, h, n);
  }
  static CUresult r28launchq_w_dtoh(void* h, CUdeviceptr d, size_t n) {
    R28LaunchqCall t(R28LaunchqProf::kDtoH, n);
    return r28launchq_prof().real.cuMemcpyDtoH(h, d, n);
  }
  static CUresult r28launchq_w_dtod(CUdeviceptr d, CUdeviceptr s, size_t n) {
    R28LaunchqCall t(R28LaunchqProf::kDtoD, n);
    return r28launchq_prof().real.cuMemcpyDtoD(d, s, n);
  }
  static CUresult r28launchq_w_htod_async(CUdeviceptr d, const void* h, size_t n, CUstream s) {
    R28LaunchqCall t(R28LaunchqProf::kHtoDAsync, n);
    return r28launchq_prof().real.cuMemcpyHtoDAsync(d, h, n, s);
  }
  static CUresult r28launchq_w_evsync(CUevent e) {
    R28LaunchqCall t(R28LaunchqProf::kEvSync);
    return r28launchq_prof().real.cuEventSynchronize(e);
  }
  static CUresult r28launchq_w_evrec(CUevent e, CUstream s) {
    R28LaunchqCall t(R28LaunchqProf::kEvRec);
    return r28launchq_prof().real.cuEventRecord(e, s);
  }
  static CUresult r28launchq_w_setcur(CUcontext c) {
    R28LaunchqCall t(R28LaunchqProf::kSetCur);
    return r28launchq_prof().real.cuCtxSetCurrent(c);
  }
  static CUresult r28launchq_w_getfn(CUfunction* f, CUmodule m, const char* name) {
    R28LaunchqCall t(R28LaunchqProf::kGetFn);
    return r28launchq_prof().real.cuModuleGetFunction(f, m, name);
  }
  static CUresult r28launchq_w_funcattr(CUfunction f, int a, int v) {
    R28LaunchqCall t(R28LaunchqProf::kFuncAttr);
    return r28launchq_prof().real.cuFuncSetAttribute(f, a, v);
  }
  static int r28launchq_w_graph(void* e, void* s) {
    R28LaunchqCall t(R28LaunchqProf::kGraph);
    return reinterpret_cast<int (*)(void*, void*)>(r28launchq_prof().graph_launch)(e, s);
  }
  // After Api::load (the start thread; nobody reads `api` before await_start): the timed entries in place of the driver's.
  static void r28launchq_wrap_api(Api& a) {
    if (!r28q::switch_on(std::getenv("VGPU_HOST_GPU_LAUNCHQ_PROF"), false)) return;
    R28LaunchqProf& p = r28launchq_prof();
    if (!p.on) {
      p.real = a;
      p.file = std::getenv("VGPU_HOST_GPU_LAUNCHQ_PROF_FILE");
      if (p.file && !*p.file) p.file = nullptr;
      p.on = true;
    }
    a.cuLaunchKernel = &r28launchq_w_launch;
    a.cuCtxSynchronize = &r28launchq_w_sync;
    a.cuMemcpyHtoD = &r28launchq_w_htod;
    a.cuMemcpyDtoH = &r28launchq_w_dtoh;
    a.cuMemcpyDtoD = &r28launchq_w_dtod;
    if (a.cuMemcpyHtoDAsync) a.cuMemcpyHtoDAsync = &r28launchq_w_htod_async;
    if (a.cuEventSynchronize) a.cuEventSynchronize = &r28launchq_w_evsync;
    if (a.cuEventRecord) a.cuEventRecord = &r28launchq_w_evrec;
    a.cuCtxSetCurrent = &r28launchq_w_setcur;
    a.cuModuleGetFunction = &r28launchq_w_getfn;
    a.cuFuncSetAttribute = &r28launchq_w_funcattr;
  }
  // r26_api_ready's cuGraphLaunch (a plain address there): timed too.
  void r28launchq_wrap_graph() {
    R28LaunchqProf& p = r28launchq_prof();
    if (!p.on || !r26_ok || r26_fn[4] == reinterpret_cast<void*>(&r28launchq_w_graph)) return;
    p.graph_launch = r26_fn[4];
    r26_fn[4] = reinterpret_cast<void*>(&r28launchq_w_graph);
  }
  // Runtime::try_launch: the whole entry, by what became of the launch (stats.card_runs moved: the card ran it).
  struct R28LaunchqEntry {
    Impl* const im;
    const uint64_t t0, runs0;
    explicit R28LaunchqEntry(Impl& i) : im(r28launchq_prof().on ? &i : nullptr), t0(im ? r28launchq_ns() : 0), runs0(im ? i.stats.card_runs : 0) {
      if (im) {
        r28launchq_in_entry() = true;
        i.r28launchq_wrap_graph();
        Impl* none = nullptr;
        r28launchq_prof().owner.compare_exchange_strong(none, &i);
      }
    }
    ~R28LaunchqEntry() {
      if (!im) return;
      r28launchq_in_entry() = false;
      R28LaunchqProf& p = r28launchq_prof();
      const int sent = im->stats.card_runs != runs0 ? 1 : 0;
      p.entry_ns[sent].fetch_add(r28launchq_ns() - t0, std::memory_order_relaxed);
      p.entries[sent].fetch_add(1, std::memory_order_relaxed);
    }
  };
  static std::string r28launchq_prof_line() {
    const R28LaunchqProf& p = r28launchq_prof();
    const Impl* const own = p.owner.load();
    static const char* const names[R28LaunchqProf::kCalls] = {"launch", "sync", "htod", "dtoh", "dtod", "htod_async", "ev_sync", "ev_record", "set_current",
                                                              "get_function", "func_attr", "graph_launch"};
    char buf[256];
    std::snprintf(buf, sizeof buf, "host_gpu_launchq_prof: entries_sent=%llu entry_sent_s=%.6f entries_kept=%llu entry_kept_s=%.6f card_s=%.6f",
                  static_cast<unsigned long long>(p.entries[1].load()), p.entry_ns[1].load() * 1e-9, static_cast<unsigned long long>(p.entries[0].load()),
                  p.entry_ns[0].load() * 1e-9, own ? own->stats.card_seconds : 0.0);
    std::string line = buf;
    for (int in = 1; in >= 0; --in)
      for (int c = 0; c < R28LaunchqProf::kCalls; ++c) {
        if (!p.n[in][c].load()) continue;
        std::snprintf(buf, sizeof buf, " %s_%s=%llu/%.6fs", in ? "in" : "out", names[c], static_cast<unsigned long long>(p.n[in][c].load()), p.ns[in][c].load() * 1e-9);
        line += buf;
        if (p.bytes[in][c].load()) {
          std::snprintf(buf, sizeof buf, "/%.2fMiB", p.bytes[in][c].load() / 1048576.0);
          line += buf;
        }
      }
    return line;
  }
  static void r28launchq_prof_file(bool now) {
    R28LaunchqProf& p = r28launchq_prof();
    if (!p.file) return;
    const uint64_t t = r28launchq_ns();
    uint64_t last = p.written_ns.load(std::memory_order_relaxed);
    if (!now && (t - last < 5000000ull || !p.written_ns.compare_exchange_strong(last, t))) return;
    const std::string tmp = std::string(p.file) + ".tmp";
    if (FILE* f = std::fopen(tmp.c_str(), "w")) {
      std::fprintf(f, "%s\n", r28launchq_prof_line().c_str());
      std::fclose(f);
      std::rename(tmp.c_str(), p.file);
    }
  }
  void r28launchq_summary() const {
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    std::fprintf(stderr, "host_gpu_launchq: on=%d hist=%d listed_marks=%llu full_marks=%llu miscounts=%llu list_drops=%llu noted=%llu marked=%llu sums_skipped=%llu "
                 "products_queued=%llu product_settles=%llu hist_candidate=%d\n",
                 r28launchq_on ? 1 : 0, r28launchq_hist_on ? 1 : 0, ull(r28launchq_s.listed_marks), ull(r28launchq_s.full_marks), ull(r28launchq_s.miscounts),
                 ull(r28launchq_s.list_drops), ull(r28launchq_s.noted), ull(r28launchq_s.marked), ull(r28launchq_s.sums_skipped), ull(r28launchq_s.products_queued),
                 ull(r28launchq_s.product_settles), r28launchq_s.hist_candidate ? 1 : 0);
    if (!r28launchq_prof().on) return;
    std::fprintf(stderr, "%s\n", r28launchq_prof_line().c_str());
    r28launchq_prof_file(true);
  }

  // (2) The passes over the tracked allocations made on the allocations that changed (vgpu/host_gpu_r28_launchq.hpp). VGPU_HOST_GPU_LAUNCHQ=1; off by
  // default: nothing below changes anything then.
  const bool r28launchq_on = r28q::switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_LAUNCHQ"), false);
  const bool r28launchq_hist_on = r28launchq_on && r28q::switch_on(std::getenv("VGPU_HOST_GPU_LAUNCHQ_HIST"), true);
  std::vector<Res*> r28launchq_noted;       // allocations whose Residency changed since the last mark (update_slot); pointers into `res`, never read
                                            // once home_epoch has moved (an entry may be gone)
  bool r28launchq_based = false, r28launchq_list_ok = false, r28launchq_marking = false, r28launchq_listed = false;
  uint64_t r28launchq_entries_epoch = 0;    // home_epoch at the mark
  uint64_t r28launchq_total = 0;            // the bytes of every tracked allocation (what the card alone holds after a mark)
  struct R28LaunchqStats {
    uint64_t listed_marks = 0, full_marks = 0, miscounts = 0, list_drops = 0, noted = 0, marked = 0, sums_skipped = 0, products_queued = 0, product_settles = 0;
    bool hist_candidate = false;
  } r28launchq_s;

  // update_slot: an allocation whose Residency changed since the mark is noted.
  void r28launchq_note(Res& a) {
    if (!r28launchq_on || r28launchq_marking || !r28launchq_based || !r28launchq_list_ok || a.r.stamp() <= Residency::base()) return;
    if (r28launchq_noted.size() >= r28q::kMaxNoted) {
      r28launchq_noted.clear();
      r28launchq_list_ok = false;
      ++r28launchq_s.list_drops;
      return;
    }
    r28launchq_noted.push_back(&a);
    ++r28launchq_s.noted;
  }
  bool r28launchq_skip_sums(bool fit_send) {
    const bool skip = r28q::sums_unused(r28launchq_on, fit_send, size_rules(), verify != 0, logging());
    r28launchq_s.sums_skipped += skip;
    return skip;
  }
  // The steady state's mark (steady_mark) when every chunk of every allocation is known to be the card's: no pass.
  void r28launchq_steady() {
    if (!all_on || verify || !resident) return;
    if (!r30launch_keeps_clean())   // (round 30 part A: none kept and nothing marked since the last walk: the pass below would find none)
      for (const auto& [b, k] : keeps)
        if (k.kept) return;
    steady_keeps = keeps.size();
    steady_card_only = r28launchq_total;
    steady_epoch = Residency::epoch();
    steady_syncs = layout.syncs;
    steady_n = res.size();
  }
  // After a full pass that left every chunk of every allocation the card's (a launch or product whose stores are not recorded): the count of changes
  // starts here and the list is empty.
  void r28launchq_full_marked() {
    if (!r28launchq_on) return;
    ++r28launchq_s.full_marks;
    r28launchq_total = 0;
    for (const auto& [b, a] : res) r28launchq_total += a.size;
    r28launchq_noted.clear();
    r28launchq_list_ok = r28launchq_based = true;
    r28launchq_entries_epoch = home_epoch;
    Residency::rebase();
  }
  // The marks after a launch or product on the card whose stores are not recorded (every chunk is the card's): made on the noted allocations and the
  // ones this launch pushed to (home_touched) when the list is complete (r28q::marks_listed). False: the caller makes the full pass.
  bool r28launchq_marks(std::vector<uint64_t>& newly) {
    r28launchq_listed = false;
    if (!r28launchq_on) return false;
    r28q::MarkState m;
    m.on = true;
    m.based = r28launchq_based;
    m.list_ok = r28launchq_list_ok;
    m.noted_entries_epoch = r28launchq_entries_epoch;
    m.entries_epoch = home_epoch;
    m.several_runtimes = g_runtimes.load(std::memory_order_relaxed) > 1;
    m.verify = verify != 0;
    std::vector<Res*>& list = r28launchq_noted;
    if (m.based && m.list_ok && m.noted_entries_epoch == m.entries_epoch) {   // (else an entry of the list may be gone: not read)
      list.insert(list.end(), home_touched.begin(), home_touched.end());
      std::sort(list.begin(), list.end());
      list.erase(std::unique(list.begin(), list.end()), list.end());
      const uint64_t base = Residency::base();
      for (const Res* a : list) m.listed_changed += a->r.stamp() > base;
      m.changed_objects = Residency::changed_objects();
      if (m.changed_objects != m.listed_changed) ++r28launchq_s.miscounts;
    }
    if (!r28q::marks_listed(m)) return false;
    r28launchq_marking = true;
    for (Res* ap : list) {
      Res& a = *ap;
      const bool was = a.slot->load(std::memory_order_relaxed) > 0;
      a.r.card_launched();
      update_slot(a);
      if (!was) newly.push_back(a.base);
    }
    r28launchq_marking = false;
    r28launchq_s.marked += list.size();
    ++r28launchq_s.listed_marks;
    list.clear();
    Residency::rebase();
    r28launchq_steady();
    r28launchq_listed = true;
    return true;
  }
  // "The card holds data the simulator does not", asked when something failed (patch 0064's question, for the product's path).
  bool r28launchq_card_holds() {
    if (r26_map_due.load(std::memory_order_relaxed) || inflight) return true;
    for (const auto& [b, a] : res)
      if (a.r.count(Where::Card) > 0) return true;
    return false;
  }
  // (4) hist_commit, after the run was folded into the record.
  void r28launchq_hist(history::Record* rec, const history::Observed& o) {
    // (round 37 part C, patch 0198, docs/settle-r37.md) The router planned this run on the CPU: that the driver was never started says nothing of the program, only the
    // run's own work does. Every such program was taken for a short one: the next run, often the card's trial, was held in the simulator for its first 0.25 s and
    // priced so for good, and a program of library calls alone was held in every later run.
    double lib_host_s = lks.host_s;
    for (const auto& k : r28libs2_ks) lib_host_s += k.host_s;
    if (o.held) {
      if (r28launchq_hist_on && rec->verdict == history::Verdict::Tiny && r28q::held_is_long(o.sim_s, lib_host_s, hist_lim.tiny_s)) rec->verdict = history::Verdict::Long;
      return;   // (a held run has its own verdict)
    }
    if (r28route2_no_prestart() && !r28q::planned_cpu_short(o.sim_s, lib_host_s, hist_lim.tiny_s)) return;
    bool any_fault = false;
    for (const history::Kernel& k : o.kernels) any_fault = any_fault || k.faulted;
    if (!r28q::never_used_candidate(r28launchq_hist_on, o.held, rec->verdict == history::Verdict::Unknown, start_ready || start_failed, any_fault)) return;
    rec->verdict = history::Verdict::Candidate;
    r28launchq_s.hist_candidate = true;
  }
