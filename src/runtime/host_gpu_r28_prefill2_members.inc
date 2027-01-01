  // ---- round 28 part AE (patch 0084, docs/prefill2-r28.md): a card graph that follows its graph's new shapes (vgpu/host_gpu_r28_prefill2.hpp) ----
  //
  // VGPU_HOST_GPU_GRAPHSHAPE=1 (off unless set). r26_build keeps, per card graph, the card's function of each kernel node (r28pf2_learn); replay_on_card
  // asks r28pf2_patch before it drops a card graph whose replay does not match: when only the values differ, the kernels are captured again with the
  // replay's values (the same functions, in the same order, with the copy nodes of the replay's keys) and the card's exec takes them
  // (cuGraphExecUpdate; when the driver refuses, a new exec from the same capture). mu is held by every caller.
  bool r28pf2_on = false;
  struct R28Pf2Stats {
    uint64_t asked = 0, patched = 0, updated = 0, reinstantiated = 0, failed = 0, nodes_changed = 0;
    uint64_t adopt_asked = 0, adopted = 0, adopted_same = 0;   // (a new exec given another exec's card graph)
    uint64_t refused[static_cast<size_t>(r28pf2::Refusal::kCount)] = {};
    double s = 0;
  } r28pf2_st;
  bool r28pf2_tried = false;
  void* r28pf2_update_fn = nullptr;   // cuGraphExecUpdate_v2
  void r28pf2_init() { r28pf2_on = mode == Mode::Turbo && r28pf2::switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_GRAPHSHAPE")); }

  // r26_build, a card graph made: the card's function and shared bytes of each kernel node, and whether the notes were the keys' own launches.
  template <class Plan, class Note>
  void r28pf2_learn(Plan& p, const std::vector<Note>& notes) {
    p.r28pf2_cards.clear();
    if (!r28pf2_on) return;
    p.r28pf2_exact = r28pf2::notes_exact(p.keys, notes);
    if (!p.r28pf2_exact) return;
    p.r28pf2_cards.reserve(notes.size());
    for (const Note& n : notes) p.r28pf2_cards.push_back(r28pf2::KernelCard{n.f, n.shared, true});
  }

  // replay_on_card, a replay that does not match the card graph `p`: true when the card graph now holds the replay's values (its keys are the
  // replay's); false: nothing changed, the caller drops the card graph as before.
  template <class Plan>
  bool r28pf2_patch(Plan& p, const r26g::NodeView* v, size_t n) {
    if (!r28pf2_on) return false;
    ++r28pf2_st.asked;
    const auto refuse = [&](r28pf2::Refusal r) {
      ++r28pf2_st.refused[static_cast<size_t>(r)];
      if (const char* w = std::getenv("VGPU_HOST_GPU_GRAPH_WHY"); w && r26g::switch_on(w) && r28pf2_st.asked <= 64)
        std::fprintf(stderr, "host_gpu_graphshape: a card graph of %zu nodes (first kernel %s, %llu replays) refused a replay of %zu nodes: %s\n", p.keys.size(), p.first.c_str(),
                     static_cast<unsigned long long>(p.replays), n, r28pf2::refusal_name(r));
      return false;
    };
    if (!p.r28pf2_exact || !p.exec) return refuse(r28pf2::Refusal::NotLearned);
    size_t changed = 0;
    if (const r28pf2::Refusal r = r28pf2::compare(p.keys, v, n, &changed); r != r28pf2::Refusal::None) return refuse(r);
    if (!gate_mem || !r26_api_ready() || dead || !start_ready) return refuse(r28pf2::Refusal::NotLearned);
    MemoryManager& mem = *gate_mem;
    size_t k = 0;
    for (size_t i = 0; i < n; ++i) {
      if (v[i].copy) continue;
      if (k >= p.r28pf2_cards.size()) return refuse(r28pf2::Refusal::NotLearned);
      const r28pf2::KernelCard& kc = p.r28pf2_cards[k++];
      if (!r28pf2::shared_fits(static_cast<unsigned>(v[i].shared), kc.shared)) return refuse(r28pf2::Refusal::Shared);
      if (v[i].args && r28pf2::args_host(*v[i].args, [&](uint64_t w) { return mem.host_map_possible(w) && mem.is_host_mapped(w); })) return refuse(r28pf2::Refusal::HostArg);
    }
    if (k != p.r28pf2_cards.size()) return refuse(r28pf2::Refusal::NotLearned);
    if (!r28pf2_tried) {
      r28pf2_tried = true;
      if (api.lib) r28pf2_update_fn = dlsym(api.lib, "cuGraphExecUpdate_v2");
    }
    const auto t0 = std::chrono::steady_clock::now();
    InternalScope internal;
    api.cuCtxSetCurrent(ctx);
    if (!r26_stream && r26_stream_create(&r26_stream, 1 /* CU_STREAM_NON_BLOCKING */)) {
      r26_stream = nullptr;
      ++r28pf2_st.failed;
      return false;
    }
    std::vector<r26g::NodeKey> keys;
    keys.reserve(n);
    for (size_t i = 0; i < n; ++i) keys.push_back(r26g::NodeKey::of(v[i]));
    void* graph = nullptr;
    CUresult r = r26_begin_capture(r26_stream, 1 /* CU_STREAM_CAPTURE_MODE_THREAD_LOCAL */);
    const bool captured = !r;
    size_t at = 0;
    k = 0;
    std::vector<void*> params;
    for (size_t i = 0; i < n && !r; ++i) {
      if (keys[i].copy) continue;
      r = r28passthru_capture_copies(keys, &at);   // (the copy nodes before this kernel, from the replay's keys)
      if (r) break;
      const r28pf2::KernelCard& kc = p.r28pf2_cards[k++];
      params.clear();
      for (auto& a : keys[i].args) params.push_back(a.data());
      r = r38sb_capture(kc.f, keys[i].grid, keys[i].block, static_cast<unsigned>(keys[i].shared), params.data(), keys[i].edge);   // (round 38 part S, patch 0229)
    }
    if (captured && !r) r = r28passthru_capture_copies(keys, &at);   // (copy nodes after the last kernel)
    if (captured) {
      const CUresult e = r26_end_capture(r26_stream, &graph);
      if (!r) r = e;
    }
    bool ok = false;
    if (!r && graph) {
      struct UpdateInfo { int result; void* error_node; void* error_from; } info{};
      if (r28pf2_update_fn && reinterpret_cast<int (*)(void*, void*, UpdateInfo*)>(r28pf2_update_fn)(p.exec, graph, &info) == 0) {
        ok = true;
        ++r28pf2_st.updated;
      } else {   // (the driver would not update the exec in place: a new one from the same capture, the old one freed)
        void* fresh = nullptr;
        if (!r26_instantiate(&fresh, graph) && fresh) {
          r26_exec_destroy(p.exec);
          p.exec = fresh;
          ok = true;
          ++r28pf2_st.reinstantiated;
        }
      }
    }
    if (graph) r26_graph_destroy(graph);
    r28pf2_st.s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!ok) {
      ++r28pf2_st.failed;
      if (logging() || !quiet()) std::fprintf(stderr, "host_gpu: a card graph of %zu nodes could not take its replay's new shapes (error %d): the replay runs node by node\n", n, r);
      return false;
    }
    for (size_t i = 0, j = 0; i < n; ++i) {
      if (keys[i].copy) continue;
      unsigned& had = p.r28pf2_cards[j++].shared;
      had = std::max<unsigned>(had, static_cast<unsigned>(keys[i].shared));
    }
    if (const char* w = std::getenv("VGPU_HOST_GPU_GRAPH_WHY"); w && r26g::switch_on(w) && r28pf2_st.patched < 64) {
      // (which graphs these are: a decode graph has many replays before, a prefill graph few; the first changed node's grid, before and after)
      size_t first = n;
      for (size_t i = 0; i < n && first == n; ++i)
        if (!p.keys[i].matches(v[i])) first = i;
      std::fprintf(stderr, "host_gpu_graphshape: patched a card graph of %zu nodes (first kernel %s) after %llu replays: %zu nodes changed, the first at %zu%s grid %u,%u,%u -> %u,%u,%u\n", n,
                   p.first.c_str(), static_cast<unsigned long long>(p.replays), changed, first, first < n && keys[first].copy ? " (a copy node)" : "",
                   first < n ? p.keys[first].grid[0] : 0, first < n ? p.keys[first].grid[1] : 0, first < n ? p.keys[first].grid[2] : 0, first < n ? keys[first].grid[0] : 0,
                   first < n ? keys[first].grid[1] : 0, first < n ? keys[first].grid[2] : 0);
    }
    p.keys = std::move(keys);
    ++r28pf2_st.patched;
    r28pf2_st.nodes_changed += changed;
    return true;
  }

  // replay_on_card, an exec with no card graph: llama-server makes a NEW exec when a prompt of another length comes (it captures the ggml graph again
  // and instantiates it), so the card graph learned for the last prompt's exec is never asked again. With the switch, the card graph of another exec
  // whose nodes are this replay's in kind, kernel and argument sizes is moved to this exec (the most recently replayed one when several are) and given
  // the replay's values (r28pf2_patch; none when they are the same). Null: no such card graph (the replay runs node by node and is learned, as before).
  template <class Plan, class Table>
  Plan* r28pf2_adopt(Table& plans, const void* exec, const r26g::NodeView* v, size_t n) {
    if (!r28pf2_on || n < r26g::kMinNodes) return nullptr;
    ++r28pf2_st.adopt_asked;
    auto best = plans.by_exec.end();
    size_t why[static_cast<size_t>(r28pf2::Refusal::kCount)] = {};
    for (auto it = plans.by_exec.begin(); it != plans.by_exec.end(); ++it) {
      if (it->first == exec || !it->second.plan.r28pf2_exact || !r38pf_orphans.may_move(it->first)) continue;   // (patch 0219: not a live exec's segment)
      size_t changed = 0;
      const r28pf2::Refusal r = r28pf2::compare(it->second.plan.keys, v, n, &changed);
      ++why[static_cast<size_t>(r)];
      if ((r == r28pf2::Refusal::None || r == r28pf2::Refusal::Same) && (best == plans.by_exec.end() || it->second.used > best->second.used)) best = it;
    }
    if (best == plans.by_exec.end()) {
      if (const char* w = std::getenv("VGPU_HOST_GPU_GRAPH_WHY"); w && r26g::switch_on(w) && r28pf2_st.adopt_asked <= 64) {
        std::string s;
        for (size_t i = 0; i < static_cast<size_t>(r28pf2::Refusal::kCount); ++i)
          if (why[i]) s += std::string(s.empty() ? "" : ",") + r28pf2::refusal_name(static_cast<r28pf2::Refusal>(i)) + ":" + std::to_string(why[i]);
        std::fprintf(stderr, "host_gpu_graphshape: a new exec's replay of %zu nodes took no other card graph (%zu held: %s)\n", n, plans.by_exec.size(), s.empty() ? "none" : s.c_str());
      }
      return nullptr;
    }
    Plan* p = &best->second.plan;
    size_t changed = 0;
    const bool same = r28pf2::compare(p->keys, v, n, &changed) == r28pf2::Refusal::Same;
    if (!same && !r28pf2_patch(*p, v, n)) return nullptr;   // (the card graph stays its old exec's)
    Plan moved = std::move(best->second.plan);
    r38pf_orphans.live(best->first);   // (patch 0219)
    plans.by_exec.erase(best);
    std::vector<Plan> dropped;
    plans.put(exec, std::move(moved), &dropped);
    r26_free(dropped);
    ++r28pf2_st.adopted;
    r28pf2_st.adopted_same += same;
    return plans.find(exec);
  }

  void r28pf2_summary() const {
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    if (r28p1::parse1_on()) {   // (VGPU_HOST_GPU_PARSE1: the images the card's fill took from the simulator's walk)
      const r28p1::Counts& c = r28p1::counts();
      std::fprintf(stderr, "host_gpu_parse1: on=1 kept=%llu taken=%llu taken_mib=%.1f missed=%llu\n", ull(c.kept.load()), ull(c.taken.load()), static_cast<double>(c.taken_bytes.load()) / (1 << 20),
                   ull(c.missed.load()));
    }
    if (!r28pf2_on) return;
    const R28Pf2Stats& s = r28pf2_st;
    std::string why;
    for (size_t i = 1; i < static_cast<size_t>(r28pf2::Refusal::kCount); ++i)
      if (s.refused[i]) why += std::string(why.empty() ? "" : ",") + r28pf2::refusal_name(static_cast<r28pf2::Refusal>(i)) + ":" + std::to_string(s.refused[i]);
    std::fprintf(stderr, "host_gpu_graphshape: on=1 asked=%llu patched=%llu updated=%llu reinstantiated=%llu failed=%llu nodes_changed=%llu patch_s=%.6f refused=%s adopt_asked=%llu adopted=%llu adopted_same=%llu\n",
                 ull(s.asked), ull(s.patched), ull(s.updated), ull(s.reinstantiated), ull(s.failed), ull(s.nodes_changed), s.s, why.empty() ? "none" : why.c_str(), ull(s.adopt_asked),
                 ull(s.adopted), ull(s.adopted_same));
  }
