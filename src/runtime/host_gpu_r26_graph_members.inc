  // ---- round 26 part E (patch 0062, docs/card-graph-r26.md; vgpu/host_gpu_r26_graph.hpp): launches not waited for, and CUDA graphs built on the card ----
  // Members of Runtime::Impl, included in its body after host_gpu_r25_members.inc.
  bool r26_batch = r26g::switch_on(std::getenv("VGPU_HOST_GPU_BATCH"));      // 0: every launch of one simulated device is waited for (the rule before)
  bool r26_graph_on = r26g::switch_on(std::getenv("VGPU_HOST_GPU_GRAPH"));   // 0: graph replays run node by node (the rule before)
  unsigned r26_verify_every = r26g::verify_every(std::getenv("VGPU_HOST_GPU_GRAPH_VERIFY"));
  // VGPU_HOST_GPU_GRAPH_VERIFY_SIDE=card: the checked replay runs node by node on the card instead of in the simulator (the card graph against the card's
  // own launches: what the graph itself changes, which should be nothing).
  bool r26_verify_card = [] {
    const char* v = std::getenv("VGPU_HOST_GPU_GRAPH_VERIFY_SIDE");
    return v && std::strcmp(v, "card") == 0;
  }();
  std::atomic<bool> r26_map_due{false};   // a queued launch of a recorded module: its write map is read at settle (with every later one's)
  bool r26_queued_trap = false;           // a queued kernel can assert or trap: a 710 or 719 at settle is the program's own failure
  struct R26Stats {
    uint64_t queued = 0, settles = 0, maps_deferred = 0, map_reads = 0, map_failed = 0;
    uint64_t learned = 0, learn_bad = 0, learn_short = 0, built = 0, build_failed = 0, replays = 0, replay_nodes = 0, mismatched = 0, unfit = 0;
    uint64_t verify_runs = 0, verify_bytes_compared = 0, verify_bytes_different = 0;
    TolReport tol;
    double build_s = 0, replay_s = 0;
    double half_max_rel = 0;   // the graph verify's largest relative difference read as binary16
    uint64_t half_nonfinite = 0;
  } r26s;

  // The driver calls a card graph needs (looked up once; without one of them graphs run node by node). Kept as plain addresses (the driver's types are this
  // file's own, and a member of their types in a nested struct of Impl stopped GCC 13), called through the typed helpers below.
  bool r26_tried = false, r26_ok = false;
  void* r26_fn[7] = {};   // cuStreamCreate, cuStreamBeginCapture_v2, cuStreamEndCapture, cuGraphInstantiateWithFlags, cuGraphLaunch, cuGraphExecDestroy, cuGraphDestroy
  void* r26_stream = nullptr;   // (CUstream) the stream the card graphs are captured on; a graph is launched on the default stream
  bool r26_api_ready() {
    if (r26_tried) return r26_ok;
    r26_tried = true;
    if (!api.lib) return false;
    static const char* const names[7] = {"cuStreamCreate", "cuStreamBeginCapture_v2", "cuStreamEndCapture", "cuGraphInstantiateWithFlags", "cuGraphLaunch",
                                         "cuGraphExecDestroy", "cuGraphDestroy"};
    r26_ok = true;
    for (int i = 0; i < 7; ++i) r26_ok = (r26_fn[i] = dlsym(api.lib, names[i])) != nullptr && r26_ok;
    if (!r26_ok && logging()) std::fprintf(stderr, "host_gpu: the driver has no graph calls: graph replays run node by node\n");
    return r26_ok;
  }
  int r26_stream_create(void** s, unsigned flags) { return reinterpret_cast<int (*)(void**, unsigned)>(r26_fn[0])(s, flags); }
  int r26_begin_capture(void* s, int mode) { return reinterpret_cast<int (*)(void*, int)>(r26_fn[1])(s, mode); }
  int r26_end_capture(void* s, void** g) { return reinterpret_cast<int (*)(void*, void**)>(r26_fn[2])(s, g); }
  int r26_instantiate(void** e, void* g) { return reinterpret_cast<int (*)(void**, void*, unsigned long long)>(r26_fn[3])(e, g, 0); }
  int r26_graph_launch(void* e) { return reinterpret_cast<int (*)(void*, void*)>(r26_fn[4])(e, nullptr); }
  int r26_exec_destroy(void* e) { return reinterpret_cast<int (*)(void*)>(r26_fn[5])(e); }
  int r26_graph_destroy(void* g) { return reinterpret_cast<int (*)(void*)>(r26_fn[6])(g); }

  // A card launch a replay's thread noted (r26_note), and a card graph made from a whole replay of them.
  struct R26Note {
    void* f = nullptr;   // (CUfunction)
    unsigned grid[3] = {1, 1, 1}, block[3] = {1, 1, 1};
    unsigned shared = 0;
    std::vector<std::vector<uint8_t>> params;
    const void* module = nullptr;   // module_key: its constant banks are copied before the graph runs
    bool recorded = false, trap = false, prints = false;
    std::string name;
    uint64_t r36_instrs = 0;   // (round 36 part L, patch 0161: the kernel's static count, for a replay priced whole)
    uint64_t r28fusion_src = 0, r28fusion_dst = 0, r28fusion_bytes = 0;   // (patch 0076: a copy on the card ahead of the kernel, host_gpu_r28_fusion_members.inc)
  };
  struct R26Plan {
    std::vector<r26g::NodeKey> keys;
    void* exec = nullptr;   // CUgraphExec
    std::vector<const void*> modules;
    bool all_recorded = true, trap = false, prints = false;   // prints: a kernel reaches vprintf; the replay is waited for, as its launches were
    std::string first;
    size_t nodes = 0;
    uint64_t replays = 0;
    std::vector<r28pf2::KernelCard> r28pf2_cards;   // (round 28 part AE, patch 0084: VGPU_HOST_GPU_GRAPHSHAPE)
    bool r28pf2_exact = false;
    const std::string* r38_label = nullptr;   // (round 38 part S, patch 0229: "the card graph of ...", kept in r38sb_labels)
    uint64_t r38_fit = 0;                     // (... the layout its copy nodes were found to fit in)
    bool r38_no_banks = false;                // (... no module of it has a constant bank to copy)
  };
  r26g::PlanTable<R26Plan> r26_plans;
  void r26_free(std::vector<R26Plan>& dropped) {
    for (R26Plan& p : dropped)
      if (p.exec && r26_ok) r26_exec_destroy(p.exec);   // (a graph still running is freed when it ends, as documented)
    dropped.clear();
  }

  // The replay this thread is running node by node (learn_begin .. learn_end): what the card ran, in order. A graph verify (VGPU_HOST_GPU_GRAPH_VERIFY) keeps
  // every launch of the replay in the simulator (`force_sim`) and holds the card's bytes to compare with at the end.
  struct R26Learn {
    bool on = false, bad = false, force_sim = false, verify = false;
    const void* exec = nullptr;
    Runtime::Impl* im = nullptr;
    std::vector<R26Note> notes;
    std::vector<std::pair<uint64_t, uint64_t>> v_ranges;
    std::vector<std::vector<uint8_t>> v_card;
  };
  static R26Learn& r26_learn();   // (this thread's)
  bool r26_keep_in_sim() const { return r26_learn().force_sim; }

  // Impl::launch, after the card took a launch (`queued`: not waited for). A launch waited for only because its kernel can print (`prints`; ggml's kernels
  // reach vprintf on a path for GPUs they were not built for) can be a node of a card graph, whose replay is then waited for as a whole.
  void r26_note(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, CUfunction f, const std::vector<std::vector<uint8_t>>& args, bool queued, bool trap,
                bool prints, bool host_args) {
    if (queued) {
      ++r26s.queued;
      if (trap) r26_queued_trap = true;
    }
    r36nl_note(fn, cfg, static_cast<void*>(f), args, queued, trap, prints, host_args);   // (round 36 part R6, patch 0181)
    R26Learn& l = r26_learn();
    if (!l.on || l.bad) return;
    if ((!queued && !(prints && !host_args && r26_batch)) || cfg.cooperative || (l.im && l.im != this)) {
      l.bad = true;
      static int told = 0;
      if (const char* w = std::getenv("VGPU_HOST_GPU_GRAPH_WHY"); w && r26g::switch_on(w) && told++ < 8)
        std::fprintf(stderr, "host_gpu_graph: node %zu (%s) is not a queued card launch: queued=%d cooperative=%d\n", l.notes.size(), fn.name.c_str(), queued ? 1 : 0,
                     cfg.cooperative ? 1 : 0);
      return;
    }
    l.im = this;
    R26Note n;
    n.f = static_cast<void*>(f);
    for (int i = 0; i < 3; ++i) {
      n.grid[i] = cfg.grid[i];
      n.block[i] = cfg.block[i];
    }
    n.shared = cfg.shared_bytes;
    n.params = args;
    r28fusion_note(n);   // (patch 0076)
    n.module = module_key(fn);
    if (const auto mit = module_cards.find(n.module); mit != module_cards.end()) n.recorded = mit->second.recorded;
    n.trap = trap;
    n.prints = prints;
    n.name = fn.name;
    if (r36rt_whole) n.r36_instrs = fn.sass ? sim_shape(fn).instrs : fn.body.size();   // (round 36 part L)
    l.notes.push_back(std::move(n));
  }

  // Impl::launch, a queued launch of a recorded module: nothing is marked now; the gate, a pull and the simulator's launches settle first, and settle reads the map.
  bool r26_defer_map() {
    r26_map_due.store(true, std::memory_order_release);
    ++r26s.maps_deferred;
    return true;
  }
  void r26_read_due_map() {
    r26_map_due.store(false, std::memory_order_release);
    ++r26s.map_reads;
    uint64_t written = 0;
    InternalScope internal;
    const bool ok = read_wmap(&written);
    if (!ok) ++r26s.map_failed;
    for (auto& [b, a] : res) {
      if (!ok)   // (the map could not be read: every chunk both sides held is the card's, as a launch without a map leaves it)
        for (uint64_t c = 0; c < a.r.chunks(); ++c)
          if (a.r.at(c) == Where::Both) a.r.set(c, Where::Card);
      update_slot(a);
    }
  }
  // settle(), after the synchronisation, `r` its result. True: done (settle has nothing more to do); false: settle's own error path.
  bool r26_settled(CUresult r) {
    ++r26s.settles;
    const bool trap = r26_queued_trap;
    r26_queued_trap = false;
    if (!r) {
      if (r26_map_due.load(std::memory_order_acquire)) r26_read_due_map();
      return true;
    }
    r26_map_due.store(false, std::memory_order_release);
    if (trap && (r == kCudaErrorAssert || r == kCudaErrorLaunchFailure)) {   // (as an unqueued launch's assert or trap, Impl::launch)
      dead = true;
      if (resident) discard_card_data();
      if (!quiet()) std::fprintf(stderr, "host_gpu: a kernel queued on the card %s (error %d, last launched %s); the launch fails as it does in the simulator\n",
                                 r == kCudaErrorAssert ? "asserted" : "trapped", r, inflight_kernel.c_str());
      if (r == kCudaErrorAssert) throw Error(Err::DeviceAssert, "device-side assertion failed in a kernel queued on the card (VGPU_HOST_GPU=turbo; the card printed the assertion text above)");
      throw Error(Err::Trap, "a kernel queued on the card trapped (VGPU_HOST_GPU=turbo)");
    }
    return false;
  }
  // The gate's access with a map to read: the card is waited for first (exclusive section; the access then goes on as usual).
  void r26_settle_for_access() {
    std::lock_guard<GateLock> g(mu);
    InternalScope internal;
    settle();
  }

  bool r26_build(const void* exec, std::vector<r26g::NodeKey>&& keys, std::vector<R26Note>& notes);
  bool r26_replay(R26Plan& p);
  void r26_verify_end();
  void r26_summary();
