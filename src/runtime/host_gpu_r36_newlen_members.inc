  // ---- round 36 part R6 (patch 0181, docs/newlen-r36.md): a graph's first replay as one card graph (VGPU_HOST_GPU_GRAPHFIRST) ----------------------
  //
  // Patch 0062 makes a card graph of what a replay's launches did on the card, so the first replay of every new graph runs node by node; llama-server
  // makes new graphs for a prompt length, and launches each of them right after it made it. With the switch each kernel's last launch on the card is
  // remembered (r36nl_note), and a graph all of whose kernels are known is captured before its first replay from the graph's own nodes: the same
  // kernels, shapes and arguments the node-by-node replay would launch, in its order. A node this cannot say that of leaves the graph as before.
  // mu is held by every caller.
  bool r36nl_first_on = false;
  struct R36nlKnown {
    void* f = nullptr;            // (CUfunction)
    const void* key = nullptr;    // module_key
    std::string name;
    std::vector<uint32_t> sizes;  // the arguments' sizes
    std::vector<std::array<uint32_t, 3>> blocks;   // block shapes it was launched with (the register check asks nothing else of a shape)
    uint32_t shared = 0;          // the most dynamic shared memory
    bool trap = false, prints = false;
    uint64_t instrs = 0;
  };
  std::unordered_map<const ptx::EntryFn*, R36nlKnown> r36nl_known;
  struct R36nlStats {
    uint64_t asked = 0, made = 0, nodes = 0, failed = 0;
    uint64_t card_asked = 0, card_used = 0;   // VGPU_HOST_GPU_CARDNEXT: kernels compiled ahead, and of those the ones launched
    uint64_t refused[static_cast<size_t>(r36nl::Refusal::kCount)] = {};
  } r36nl_st;
  void r36nl_init() { r36nl_first_on = mode == Mode::Turbo && r36nl::switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_GRAPHFIRST")); }

  // r26_note's caller: a launch the card took on its own arguments.
  void r36nl_note(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, void* f, const std::vector<std::vector<uint8_t>>& args, bool queued, bool trap, bool prints, bool host_args) {
    if (!r36nl_first_on || !queued || host_args || cfg.cooperative || cfg.cluster != std::array<uint32_t, 3>{0, 0, 0} || fn.req_cluster != std::array<uint32_t, 3>{0, 0, 0}) return;
    R36nlKnown& k = r36nl_known[&fn];
    const void* const key = module_key(fn);
    if (k.f != f || k.key != key || k.name != fn.name) {
      k = R36nlKnown{};
      k.f = f;
      k.key = key;
      k.name = fn.name;
      for (const auto& a : args) k.sizes.push_back(static_cast<uint32_t>(a.size()));
      k.instrs = r36rt_whole ? (fn.sass ? sim_shape(fn).instrs : fn.body.size()) : 0;
    }
    k.trap = k.trap || trap;
    k.prints = k.prints || prints;
    k.shared = std::max(k.shared, cfg.shared_bytes);
    const std::array<uint32_t, 3> b{cfg.block[0], cfg.block[1], cfg.block[2]};
    if (k.blocks.size() < 16 && std::find(k.blocks.begin(), k.blocks.end(), b) == k.blocks.end()) k.blocks.push_back(b);
  }

  // replay_on_card, an exec with no card graph and none to adopt: its card graph, or null (the replay runs node by node and is learned, as before).
  R26Plan* r36nl_first(const void* exec, const r26g::NodeView* v, size_t n) {
    if (!r36nl_first_on || n < r26g::kMinNodes || !gate_mem) return nullptr;
    ++r36nl_st.asked;
    const auto refuse = [&](r36nl::Refusal r, const std::string* name) -> R26Plan* {
      ++r36nl_st.refused[static_cast<size_t>(r)];
      if (const char* w = std::getenv("VGPU_HOST_GPU_GRAPH_WHY"); w && r26g::switch_on(w) && r36nl_st.asked <= 64)
        std::fprintf(stderr, "host_gpu_graphfirst: a new graph of %zu nodes runs node by node: %s (%s)\n", n, r36nl::refusal_name(r), name ? name->c_str() : "-");
      return nullptr;
    };
    bool plain = true;
    r28passthru_copy_nodes(v, n, &plain);
    if (!plain) return refuse(r36nl::Refusal::Copy, nullptr);
    MemoryManager& mem = *gate_mem;
    InternalScope internal;
    api.cuCtxSetCurrent(ctx);
    std::vector<r26g::NodeKey> keys;
    std::vector<R26Note> notes;
    keys.reserve(n);
    notes.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      keys.push_back(r26g::NodeKey::of(v[i]));
      if (v[i].copy) continue;
      const auto* fn = static_cast<const ptx::EntryFn*>(v[i].entry);
      if (!fn) return refuse(r36nl::Refusal::Unknown, nullptr);
      const auto it = r36nl_known.find(fn);
      if (it == r36nl_known.end() || it->second.key != module_key(*fn) || it->second.name != fn->name) return refuse(r36nl::Refusal::Unknown, &fn->name);
      const R36nlKnown& k = it->second;
      const r36nl::Refusal r = r36nl::node_fits(k.sizes, k.blocks, k.shared, v[i]);
      if (r != r36nl::Refusal::None) return refuse(r, &fn->name);
      if (r28pf2::args_host(*v[i].args, [&](uint64_t w) { return mem.host_map_possible(w) && mem.is_host_mapped(w); })) return refuse(r36nl::Refusal::HostArg, &fn->name);
      if (r28fusion::mode() == r28fusion::Mode::Guard && r28fusion::consider(fn->name, v[i].grid, *v[i].args).overlap) return refuse(r36nl::Refusal::Fused, &fn->name);
      if (fits_card(limits, attrs_of(static_cast<CUfunction>(k.f)), v[i].grid, v[i].block, v[i].shared, 0) != FitRefusal::None) return refuse(r36nl::Refusal::Fit, &fn->name);
      R26Note note;
      note.f = k.f;
      for (int d = 0; d < 3; ++d) note.grid[d] = v[i].grid[d], note.block[d] = v[i].block[d];
      note.shared = static_cast<unsigned>(v[i].shared);
      note.params = *v[i].args;
      note.module = k.key;
      if (const auto mit = module_cards.find(k.key); mit != module_cards.end()) note.recorded = mit->second.recorded;
      note.trap = k.trap;
      note.prints = k.prints;
      note.name = fn->name;
      note.r36_instrs = k.instrs;
      notes.push_back(std::move(note));
    }
    r36rt_learn(v, n, notes);   // (as learn_end)
    if (!r26_build(exec, std::move(keys), notes)) {
      ++r36nl_st.failed;
      return nullptr;
    }
    ++r36nl_st.made;
    r36nl_st.nodes += n;
    return r26_plans.find(exec);
  }
  void r36nl_summary() const {
    const auto ull = [](uint64_t x) { return static_cast<unsigned long long>(x); };
    if (r36nl_st.card_asked) std::fprintf(stderr, "host_gpu_cardnext: on=1 asked=%llu used=%llu\n", ull(r36nl_st.card_asked), ull(r36nl_st.card_used));
    if (!r36nl_first_on) return;
    std::string why;
    for (size_t i = 1; i < static_cast<size_t>(r36nl::Refusal::kCount); ++i)
      if (r36nl_st.refused[i]) why += std::string(why.empty() ? "" : ",") + r36nl::refusal_name(static_cast<r36nl::Refusal>(i)) + ":" + std::to_string(r36nl_st.refused[i]);
    std::fprintf(stderr, "host_gpu_graphfirst: on=1 asked=%llu made=%llu nodes=%llu failed=%llu refused=%s kernels=%zu\n", ull(r36nl_st.asked), ull(r36nl_st.made), ull(r36nl_st.nodes),
                 ull(r36nl_st.failed), why.empty() ? "none" : why.c_str(), r36nl_known.size());
  }
