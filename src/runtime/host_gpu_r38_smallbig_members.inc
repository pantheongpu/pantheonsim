  // ---- round 38 part S (patch 0229, docs/smallbig-r38.md; vgpu/host_gpu_r38_smallbig.hpp) -----------------------------------------------------------
  // Members of Runtime::Impl, included in its body. mu held by every caller but the summary.
  const bool r38sb_stores = r38sb::switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_CARDSTORES"));
  const bool r38sb_edges = r38sb::switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_CARDEDGES"));
  struct R38SbStats {
    uint64_t plain_modules = 0, recorded_modules = 0, edges = 0, same = 0, quick = 0, pinned = 0, pin_refused = 0, pinned_reads = 0, held_units = 0;
  } r38sb_st;

  // ---- round 39 part f (docs/frameworks-r39.md; vgpu/host_gpu_r39_libstores.hpp), VGPU_HOST_GPU_LIBSTORES: the note beside the route record ----
  const bool r39ls_on = r39ls::switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_LIBSTORES"));
  bool r39ls_asked = false;
  uint32_t r39ls_kept = 0;   // launches the simulator ran in a run with unrecorded kernels
  r39ls::Note r39ls_note = r39ls::Note::None;
  std::string r39ls_path;
  r39ls::Note r39ls_read() {
    if (!r39ls_on || r39ls_asked) return r39ls_note;
    r39ls_asked = true;
    const std::string dir = r27::table_dir(std::getenv("VGPU_HOST_GPU_ROUTE_DIR"), std::getenv("XDG_CACHE_HOME"), std::getenv("HOME"));
    if (dir.empty()) return r39ls_note;
    std::string cmdline, s;
    const auto slurp = [](const char* path, std::string& to) {
      if (FILE* f = std::fopen(path, "rb")) {
        char buf[4096];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0 && to.size() < (1u << 16)) to.append(buf, n);
        std::fclose(f);
      }
    };
    slurp("/proc/self/cmdline", cmdline);
    const uint64_t exact = r27::program_key(cmdline, {});   // (the command line; the other key has the text of a script)
    char name[80];   // (the card's and the simulated card's sm in it: a program that stays on one card may leave another)
    std::snprintf(name, sizeof name, "/stores-%016llx-%d-%d.r39", static_cast<unsigned long long>(r39ls::key(r38rk::side_key(cmdline, exact), exact)), host_sm, want_sm);
    r39ls_path = dir + name;
    slurp(r39ls_path.c_str(), s);
    return r39ls_note = r39ls::parse(s);
  }
  // Called where the pass-through state is entered or left, and at the library call that begins the card policy.
  void r39ls_state(bool left) {
    if (!r39ls_on || verify) return;
    const r39ls::Note was = r39ls_read(), now = r39ls::next(was, r28torchk_engaged, all_on, r28passthru_state.on, left);
    if (now == was || r39ls_path.empty() || !r27::make_dirs(r39ls_path.substr(0, r39ls_path.rfind('/')))) return;
    const std::string tmp = r39ls_path + ".tmp." + std::to_string(static_cast<long>(::getpid())), s = r39ls::text(now);
    FILE* const f = std::fopen(tmp.c_str(), "wb");
    if (!f) return;
    const bool ok = std::fwrite(s.data(), 1, s.size(), f) == s.size();
    if (std::fclose(f) != 0 || !ok || std::rename(tmp.c_str(), r39ls_path.c_str()) != 0) ::unlink(tmp.c_str());
    else r39ls_wrote = now;
  }
  r39ls::Note r39ls_wrote = r39ls::Note::None;   // (r39ls_note stays what this run began with: half a run's kernels do not change their kind)

  // Whether a module loaded now records its stores (function_for, r28cold_module): asked at each module's first use, when the router has its record.
  bool r38sb_plain = false;   // the last answer was a no for VGPU_HOST_GPU_CARDSTORES
  bool r38sb_record() {
    r38sb_plain = false;
    if (!(ptx_record && resident)) return false;
    if (r38sb_stores) {
      r38sb::Plan p;
      p.sw = true;
      p.router = r27 && r28route2 && r28route2->has_record();
      if (p.router) {
        const auto& rec = r28route2->record();
        p.fixed_card = r27->is_fixed() && r27->policy() == r27::kCard && r28route2->the_plan().policy == r28route2::kCard && all_on;
        p.card_runs = rec.p[r28route2::kCard].n;
        p.card_sides = rec.p[r28route2::kCard].sides;
        p.default_runs = rec.p[r28route2::kDefault].n;
        p.default_sides = rec.p[r28route2::kDefault].sides;
      }
      p.verify = verify != 0;
      p.dead = dead;
      p.backed_off = r32allback_done;
      if (r38sb::stores_unrecorded(p) || r39ls::unrecorded(r39ls_on, r38sb_stores, r39ls_read(), p.verify, p.dead, p.backed_off)) return ++r38sb_st.plain_modules, r38sb_plain = true, false;
    }
    return ++r38sb_st.recorded_modules, ensure_wmap();
  }

  // (patch 0237) The first-use cost of kernels loaded without the recording, for the router: into ks.mod_load_s, which it takes as one-time cost, and out of the
  // price of the card's first run (r35cr_tick). `plain`: r38sb_plain as the module's text was asked for.
  const bool r38sb_once = r38sb::switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_CARDSTORES_ONCE"));
  r38sb::FirstLoads r38sb_loads;
  bool r38sb_first_run() const { return r28route2 && r28route2->has_record() && r38sb::first_loads(r28route2->record().p[r28route2::kCard].n, std::getenv("CUDA_CACHE_DISABLE")); }
  PtxCardText r38sb_rewrite(const std::string& own, bool record, bool plain, r38fr::Cut* cut = nullptr) {   // (cut: patch 0235, handed on)
    if (!plain || !r38sb_once) return r28load_rewrite(own, record, window_base, kWmapCells, cut);
    const auto t0 = std::chrono::steady_clock::now();
    PtxCardText ct = r28load_rewrite(own, record, window_base, kWmapCells, cut);
    ks.mod_load_s += r38sb_loads.text(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), r38sb_first_run());
    return ct;
  }
  // `booked`: `s` is in ks.mod_load_s already (function_for's own loads).
  void r38sb_loaded(double s, bool plain, bool booked) {
    if (!plain || !r38sb_once) return;
    r38sb_loads.load(s, r38sb_first_run());
    if (!booked) ks.mod_load_s += s;
  }

  // r26_replay in the pass-through state: every chunk is the card's but those changed since the last mark, and those are listed (patches 0064 and 0071, which
  // keep the lists for launches). With VGPU_HOST_GPU_GRAPHSAME a replay goes by the lists too, instead of over every chunk of every allocation.
  const bool r38sb_same = r38sb::switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_GRAPHSAME"));
  uint64_t r38sb_gen = 0;                    // the layout the last replay in the state backed, 0 none
  std::set<std::string> r38sb_labels;        // (never freed: the watchdog's thread reads them)
  std::vector<Res*> r38sb_all;
  bool r38sb_quick(MemoryManager& mem) {
    return r38sb_same && r38sb_gen && r28passthru_state.on && r28passthru_wanted() && r28launchq_on && home_fast && mem.card_layout_generation() == r38sb_gen;
  }
  std::vector<Res*>& r38sb_push_list(bool quick) {
    if (quick) return home_push_list();
    r38sb_all.clear();
    for (auto& [b, a] : res) r38sb_all.push_back(&a);
    return r38sb_all;
  }
  template <class Plan>
  void r38sb_replayed(Plan& p, MemoryManager& mem, bool quick, bool mapped) {
    if (!r38sb_same) return;
    if (!quick) p.r38_no_banks = std::none_of(p.modules.begin(), p.modules.end(), [&](const void* k) { const auto it = module_cards.find(k); return it != module_cards.end() && !it->second.copies.empty(); });
    p.r38_fit = mem.card_layout_generation();
    if (mapped || !r28passthru_state.on || !r28passthru_wanted()) {
      r38sb_gen = 0;
      return;
    }
    r38sb_gen = p.r38_fit;
    if (r28launchq_listed && quick) return;
    if (quick && steady_now(nullptr)) return;
    steady_mark();   // (as after a launch's full pass)
    r28launchq_full_marked();
  }

  // A kernel captured into a card graph, behind the one before it with the program's programmatic edge (`edge`) or a plain one.
  bool r38sb_tried = false;
  void* r38sb_launch_ex = nullptr;   // cuLaunchKernelEx
  bool r38sb_can_edge() {
    if (!r38sb_edges || !host_known || host_sm < r38sb::kProgrammaticSm) return false;
    if (!r38sb_tried) {
      r38sb_tried = true;
      if (api.lib) r38sb_launch_ex = dlsym(api.lib, "cuLaunchKernelEx");
    }
    return r38sb_launch_ex != nullptr;
  }
  CUresult r38sb_capture(void* f, const unsigned* grid, const unsigned* block, unsigned shared, void** params, bool edge) {
    if (!edge || !r38sb_can_edge())
      return api.cuLaunchKernel(static_cast<CUfunction>(f), grid[0], grid[1], grid[2], block[0], block[1], block[2], shared, r26_stream, params, nullptr);
    r38sb::LaunchAttribute a;
    a.id = r38sb::kAttrProgrammatic;
    a.value.flag = 1;
    r38sb::LaunchConfig c;
    for (int i = 0; i < 3; ++i) c.grid[i] = grid[i], c.block[i] = block[i];
    c.shared = shared;
    c.stream = r26_stream;
    c.attrs = &a;
    c.count = 1;
    ++r38sb_st.edges;
    return static_cast<CUresult>(reinterpret_cast<int (*)(const r38sb::LaunchConfig*, void*, void**, void**)>(r38sb_launch_ex)(&c, f, params, nullptr));
  }

  // r28pf_read's copy (the launches before it have ended): into a block of the program's the driver knows, when it is one.
  CUresult r38sb_dtoh(void* dst, CUdeviceptr addr, uint64_t len) {
    if (r38sb::pinread_on() && len >= r38sb::kPinReadMin && !r36h_remote() && api.cuMemHostRegister && api.cuMemHostUnregister && g_runtimes.load(std::memory_order_relaxed) == 1) {
      const uint64_t to = reinterpret_cast<uint64_t>(dst);
      r38sb::HostBlocks::Block b;
      if (pinned.empty() && r38sb::host_blocks().wants(to, len, &b)) {
        const bool ok = api.cuMemHostRegister(reinterpret_cast<void*>(b.base), b.size, 0) == 0;
        r38sb::host_blocks().registered(b.base, ok);
        ++(ok ? r38sb_st.pinned : r38sb_st.pin_refused);
      }
      r38sb_st.pinned_reads += r38sb_st.pinned && r38sb::host_blocks().touches(to, len);
    }
    return api.cuMemcpyDtoH(dst, addr, len);
  }
  void r38sb_unpin(void* p) {   // (cudaFreeHost: mu not held)
    std::lock_guard<GateLock> g(mu);
    if (!start_ready || start_failed || !api.cuMemHostUnregister) return;
    InternalScope internal;
    r26_thread_enter();
    api.cuCtxSetCurrent(ctx);
    api.cuMemHostUnregister(p);
  }
  // pin_host_maps, which registers every mapped host buffer of the program itself: none of them may be registered already.
  void r38sb_unpin_all() {
    if (!r38sb_st.pinned) return;
    for (const auto& kv : r38sb::host_blocks().release_all()) api.cuMemHostUnregister(reinterpret_cast<void*>(kv.first));
  }

  void r38sb_stores_summary() const {
    if (r39ls_on) {
      const auto word = [](r39ls::Note n) { return n == r39ls::Note::Stayed ? "stayed" : n == r39ls::Note::Left ? "left" : "none"; };
      std::fprintf(stderr, "host_gpu_libstores: on=1 note=%s wrote=%s\n", word(r39ls_note), word(r39ls_wrote));
    }
    if (!r38sb_stores && !r38sb_edges && !r38sb_same && !r38sb::pinread_on()) return;
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    std::fprintf(stderr, "host_gpu_smallbig: stores=%d edges=%d plain_modules=%llu recorded_modules=%llu programmatic_edges=%llu graphs_same=%llu quick=%llu pinned=%llu pin_refused=%llu pinned_reads=%llu held_units=%llu first_loads_s=%.3f unpriced_s=%.3f\n", r38sb_stores ? 1 : 0, r38sb_edges ? 1 : 0,
                 ull(r38sb_st.plain_modules), ull(r38sb_st.recorded_modules), ull(r38sb_st.edges), ull(r38sb_st.same), ull(r38sb_st.quick), ull(r38sb_st.pinned), ull(r38sb_st.pin_refused), ull(r38sb_st.pinned_reads), ull(r38sb_st.held_units), r38sb_loads.once_s, r38sb_loads.price_s);
  }
