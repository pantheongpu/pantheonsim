  // ---- round 28 part U (patch 0077, docs/passthru-r28.md; vgpu/host_gpu_r28_passthru.hpp): pass-through ------------------------------------------------
  // Members of Runtime::Impl, included in its body after host_gpu_r28_launchq_members.inc. mu held by every caller.
  //
  // The state is built on 0060: it exists only while the admission is card-first (`all_on`: VGPU_HOST_GPU_ALL=1, or the router's card policy for the
  // unit, which is how the router chooses it: its card units are timed with the state's launches in them). It is entered when r28passthru_state.need
  // launches in a row were taken by the card, and left by the first launch the card did not take. In the state:
  //  - no write map: a recorded PTX module's launch leaves every chunk the card's, as a launch without a map does, so 0060's steady path holds between
  //    launches and no wait reads and scans the map (read_wmap: 10 % to 24 % of a warm Ollama prefill's CPU on the A10G);
  //  - a launch of a kernel the ordinary path has already sent with this shape, while nothing changed (steady_now, the same layout, no module table to
  //    rewrite), is the driver's launch call and little else (r28passthru_try): no history, no verdict lookup, no layout or fit question, no sums.
  // What the host reads comes back chunk by chunk through the gate, as before; when the state is left the simulator's next launch pulls what the card
  // alone holds (reset_for_simulator), and the card's write map, which the kernels kept setting, is cleared.
  r28pt::State r28passthru_state = [] {
    r28pt::State s;
    s.need = r28pt::passthru_need(std::getenv("VGPU_HOST_GPU_PASSTHRU_N"));
    return s;
  }();
  const bool r28passthru_sw = r28pt::passthru_env_on();
  uint64_t r28passthru_gen = ~0ull;   // the memory manager's layout at the last launch the ordinary path sent in the state
  struct R28PtFn {
    const void* key = nullptr;
    std::string name;
    CUfunction f = nullptr;
    ModuleCard* mc = nullptr;   // (module_cards is a std::map: its values stay where they are)
    bool trap = false;
    std::vector<uint32_t> sizes;
    r28pt::Shapes shapes;
  };
  std::unordered_map<const ptx::EntryFn*, R28PtFn> r28passthru_fns;
  struct R28PtLast {
    const ptx::EntryFn* fn = nullptr;
    CUfunction f = nullptr;
    bool queued = false, prints = false, trap = false, host_args = false;
  } r28passthru_last;

  bool r28passthru_wanted() const {
    r28pt::Wanted w;
    w.sw = r28passthru_sw;
    w.all_on = all_on;
    w.turbo = mode == Mode::Turbo;
    w.fit = fit;
    w.resident = resident;
    w.batch = r26_batch;
    w.verify = verify != 0;
    w.dead = dead;
    w.logging = logging();
    w.one_device = g_runtimes.load(std::memory_order_relaxed) <= 1;
    return r28pt::passthru_wanted(w);
  }
  // In the state (the write map is not used: until r28passthru_left has cleared it, its marks are not to be read, whatever the admission is now).
  bool r28passthru_live() const { return r28passthru_state.on; }

  // Impl::launch, where the card took a launch: what the state needs to send the kernel itself next time.
  void r28passthru_note(const ptx::EntryFn& fn, CUfunction f, bool queued, bool prints, bool trap, bool host_args) {
    if (!r28passthru_sw) return;
    r28passthru_last = {&fn, f, queued, prints, trap, host_args};
  }

  void r28passthru_enter() {
    InternalScope internal;
    settle();   // (queued launches end and a deferred write map is read: what the card wrote is known before every chunk is called the card's)
    std::vector<uint64_t> newly;
    for (auto& [b, a] : res) {
      const bool was = a.slot->load(std::memory_order_relaxed) > 0;
      // (as a launch without a map leaves them. An allocation with chunks the simulator alone holds is left as it is: steady_mark then marks
      // nothing, and the next launch is the ordinary path's, which pushes them.)
      if (!a.r.count(Where::Host)) a.r.card_launched();
      update_slot(a);
      if (!was && a.slot->load(std::memory_order_relaxed) > 0) newly.push_back(a.base);
    }
    if (gate_mem) gate_mem->card_void_lookups(newly);
    card_ahead = false;
    steady_mark();
  }
  void r28passthru_left() {
    // The kernels of recorded modules kept setting the card's write map and nothing read it. Its marks are stale (a chunk it names may have been
    // read back and written by the host since), so it is cleared, not read: every chunk the card wrote is the card's already, and the launches
    // recorded from here on start from an empty map.
    if (!wmap || dead || !start_ready) return;
    InternalScope internal;
    settle();
    api.cuCtxSetCurrent(ctx);
    if (api.cuMemsetD8(wmap, 0, kWmapCells)) wmap_failed = true;   // (no map any more: launches are not recorded, as when it could not be made)
  }

  // try_launch, after the ordinary path decided a launch (`sent`: the card took it).
  void r28passthru_after(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem, bool sent) {
    if (!r28passthru_sw) return;
    const R28PtLast last = r28passthru_last;
    r28passthru_last = {};
    if (r37fw_spinning && sent && !r28passthru_state.on) return;   // (patch 0201: entering waits for the card, which XLA's delay kernel holds; a later launch enters)
    const bool wanted = r28passthru_wanted();
    const r28pt::State::Step step = r28passthru_state.note(wanted, sent);
    if (step == r28pt::State::Step::Leave) {
      r28passthru_left();
      r39ls_state(true);   // (round 39 part f)
      if (!quiet() && r28passthru_state.leaves <= 3) std::fprintf(stderr, "host_gpu: pass-through left: %s was not the card's\n", fn.name.c_str());
      return;
    }
    if (r39ls::went_wrong(r39ls_on, r38sb_st.plain_modules, sent, &r39ls_kept)) r39ls_state(true);   // (round 39 part f)
    if (!wanted || !sent) return;
    r28pt::Plain p;
    p.queued = last.fn == &fn && last.queued;
    p.prints = last.prints;
    p.host_args = last.host_args;
    p.cooperative = cfg.cooperative;
    p.cluster = cfg.cluster != std::array<uint32_t, 3>{0, 0, 0} || fn.req_cluster != std::array<uint32_t, 3>{0, 0, 0};
    p.shared = cfg.shared_bytes;
    if (last.f && r28pt::passthru_plain(p)) {
      const void* const key = module_key(fn);
      R28PtFn& e = r28passthru_fns[&fn];
      if (e.f != last.f || !home_fn_same(e.key, key, e.name.size(), e.name.data(), fn.name.size(), fn.name.data())) {
        e = R28PtFn{};
        e.key = key;
        e.name = fn.name;
        e.f = last.f;
        if (const auto mit = module_cards.find(key); mit != module_cards.end()) e.mc = &mit->second;
        ++r28passthru_state.learned;
      }
      e.trap = last.trap;
      e.sizes.clear();
      for (const auto& a : args) e.sizes.push_back(static_cast<uint32_t>(a.size()));
      e.shapes.add(cfg.grid.data(), cfg.block.data(), cfg.shared_bytes);
    }
    if (step == r28pt::State::Step::Enter) {
      r28passthru_enter();
      r39ls_state(false);   // (round 39 part f)
      if (!quiet() && r28passthru_state.enters <= 3)   // (said the first times only: a program may enter and leave often)
        std::fprintf(stderr, "host_gpu: pass-through entered after %u launches the card took (VGPU_HOST_GPU_PASSTHRU, docs/passthru-r28.md)\n", r28passthru_state.need);
    }
    if (r28passthru_state.on) r28passthru_gen = mem.card_layout_generation();   // (this launch backed and pushed the layout as it is now)
  }

  // try_launch, before the ordinary path: true when the state sent the launch itself (queued on the card; nothing else is left to do).
  bool r28passthru_try(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem, const exec::SymbolTable* syms) {
    if (!r28passthru_state.on) return false;
    if (!r28passthru_wanted()) {   // (the router left its card policy, the mode ended, a log was asked for)
      r28passthru_state.note(false, false);
      r28passthru_left();
      if (r32allback_done) r39ls_state(true);   // (round 39 part f: all-card backed off)
      return false;
    }
    if (!start_ready || start_failed) return false;
    const auto it = r28passthru_fns.find(&fn);
    if (it == r28passthru_fns.end()) return false;
    R28PtFn& e = it->second;
    if (!home_fn_same(e.key, module_key(fn), e.name.size(), e.name.data(), fn.name.size(), fn.name.data())) return false;
    if (cfg.cooperative || cfg.cluster != std::array<uint32_t, 3>{0, 0, 0} || (cfg.warp_size && cfg.warp_size != 32) || (!wider && (cfg.textures || cfg.conditionals))) return false;
    if (!e.shapes.has(cfg.grid.data(), cfg.block.data(), cfg.shared_bytes) || !r28pt::same_sizes(e.sizes, args)) return false;
    // (kernel_eligible's per-launch questions: a pointer into mapped host memory, device memory outside the table)
    for (const auto& a : args)
      for (size_t i = 0; i + 8 <= a.size(); i += 8) {
        uint64_t v;
        std::memcpy(&v, &a[i], 8);
        if (v && mem.host_map_possible(v) && mem.is_host_mapped(v)) return false;
      }
    if (mem.card_blocker(vmm)) return false;
    // Nothing to back, push or mark: the layout is the one the last ordinary launch left, and no Residency changed since its mark (0060).
    if (mem.card_layout_generation() != r28passthru_gen || !steady_now(nullptr)) return false;
    if (e.mc && !e.mc->copies.empty()) return false;   // (constant banks are copied on the card before each launch: the ordinary path)
    launch_syms = syms;
    InternalScope internal;
    api.cuCtxSetCurrent(ctx);
    if (e.mc && e.mc->tab && !sync_ptx_table(*e.mc)) return false;
    fast_last = nullptr;
    early_kept_now = false;
    std::vector<void*>& params = home_params;
    params.clear();
    for (const auto& a : args) params.push_back(const_cast<uint8_t*>(a.data()));
    watchdog.arm(fn.name);
    r34lc::stamp(r34lc::kPtChecks);   // (round 34 part T, patch 0140: VGPU_HOST_GPU_LAUNCHCOST_PROF)
    if (r36h_remote()) g_r36h->next_launch(&args, false);   // (round 36 part V, patch 0158: every chunk is the card's here)
    const CUresult r = api.cuLaunchKernel(e.f, cfg.grid[0], cfg.grid[1], cfg.grid[2], cfg.block[0], cfg.block[1], cfg.block[2], cfg.shared_bytes, nullptr, params.data(), nullptr);
    r34lc::stamp(r34lc::kDriver);
    if (r) {   // (the launch call itself was refused; every chunk is the card's, so the simulator cannot take the launch over: Impl::launch's error)
      if (!inflight) watchdog.disarm();
      dead = true;
      ++stats.failed;
      throw Error(Err::Internal, "host_gpu: " + fn.name + " failed on the card (error " + std::to_string(r) + "), which holds data from earlier launches that the simulator does not, so the simulator "
                  "cannot take the launch over and the process ends (VGPU_HOST_GPU_PASSTHRU=0 keeps the per-launch path, docs/passthru-r28.md)");
    }
    inflight = true;
    if (inflight_kernel != fn.name) inflight_kernel = fn.name;
    r26_note(fn, cfg, e.f, args, true, e.trap, false, false);   // (queued launches counted, a graph replay's launches noted)
    ++stats.card_runs;
    ++stats.offloaded;
    ++steady_hits;
    r28passthru_state.sent_fast();
    r27_sent();
    return true;
  }

  // ---- copy nodes in card graphs (vgpu/host_gpu_r28_passthru_graph.hpp) ----
  uint64_t r28passthru_graph_copies = 0, r28passthru_copy_graphs = 0, r28passthru_copy_unfit = 0;
  bool r28passthru_copy_tried = false, r28passthru_copy_build = false;
  void* r28passthru_copy_fn = nullptr;   // cuMemcpyDtoDAsync_v2
  bool r28passthru_copy_api() {
    if (!r28passthru_copy_tried) {
      r28passthru_copy_tried = true;
      if (api.lib) r28passthru_copy_fn = dlsym(api.lib, "cuMemcpyDtoDAsync_v2");
    }
    return r28passthru_copy_fn != nullptr;
  }
  // learn_end: the copy nodes of the replay that ended; with any and no driver call to capture them, the graph is not one the card can hold.
  size_t r28passthru_copy_nodes(const r26g::NodeView* nodes, size_t n, bool* plain) {
    const size_t c = r28pt::copy_count(nodes, n);
    if (c && (!r28pt::graph_copy_on() || !r28passthru_copy_api())) *plain = false;
    return c;
  }
  // r26_build, on the capturing stream: the copy nodes that stand before the next kernel.
  CUresult r28passthru_capture_copies(const std::vector<r26g::NodeKey>& keys, size_t* at) {
    if (*at == 0) r28passthru_copy_build = false;   // (a new capture)
    bool any = false;
    const int r = r28pt::capture_copies(keys, at, [&](const r26g::NodeKey& k) -> int {
      if (!r28passthru_copy_api() || !entry_of(k.copy_dst, k.copy_bytes) || !entry_of(k.copy_src, k.copy_bytes)) return 1;   // (CUDA_ERROR_INVALID_VALUE: no graph)
      any = true;
      ++r28passthru_graph_copies;
      return reinterpret_cast<int (*)(CUdeviceptr, CUdeviceptr, size_t, void*)>(r28passthru_copy_fn)(k.copy_dst, k.copy_src, k.copy_bytes, r26_stream);
    });
    if (any && !r28passthru_copy_build) {   // (a card graph with a copy node, counted once)
      r28passthru_copy_build = true;
      ++r28passthru_copy_graphs;
    }
    return static_cast<CUresult>(r);
  }
  // r26_replay: every copy node's two ranges are inside live allocations (the layout's ranges are backed on the card).
  bool r28passthru_copies_fit(const std::vector<r26g::NodeKey>& keys) {
    for (const r26g::NodeKey& k : keys)
      if (k.copy && (!entry_of(k.copy_dst, k.copy_bytes) || !entry_of(k.copy_src, k.copy_bytes))) {
        ++r28passthru_copy_unfit;
        return false;
      }
    return true;
  }
  // r26_replay, when the kernels' stores are read from the write map later: what a copy node wrote is the card's now.
  void r28passthru_copies_mark(const std::vector<r26g::NodeKey>& keys, std::vector<uint64_t>& newly) {
    for (const r26g::NodeKey& k : keys) {
      if (!k.copy) continue;
      Res* const a = entry_of(k.copy_dst, k.copy_bytes);
      if (!a) continue;
      uint64_t first = 0, last = 0;
      r28pt::copy_chunks(a->base, k.copy_dst, k.copy_bytes, kChunkSize, &first, &last);
      const bool was = a->slot->load(std::memory_order_relaxed) > 0;
      a->r.card_launched_writing(first, last);
      update_slot(*a);
      if (!was) newly.push_back(a->base);
    }
  }

  void r28passthru_summary() const {
    if (!r28passthru_sw) return;
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    const r28pt::State& s = r28passthru_state;
    std::fprintf(stderr, "host_gpu_passthru: on=1 need=%u in_state=%d enters=%llu leaves=%llu fast=%llu ordinary_in_state=%llu kernels=%llu\n", s.need, s.on ? 1 : 0, ull(s.enters),
                 ull(s.leaves), ull(s.fast), ull(s.fallback), ull(s.learned));
    std::fprintf(stderr, "host_gpu_passthru_graph: copy=%d copy_graphs=%llu copy_nodes=%llu copy_unfit=%llu\n", r28pt::graph_copy_on() ? 1 : 0, ull(r28passthru_copy_graphs),
                 ull(r28passthru_graph_copies), ull(r28passthru_copy_unfit));
  }
