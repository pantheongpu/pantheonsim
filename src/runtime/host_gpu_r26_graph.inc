// Round 26 part E (patch 0062, docs/card-graph-r26.md; vgpu/host_gpu_r26_graph.hpp): CUDA graphs built on the card. Included at the end of host_gpu.cpp,
// inside namespace vgpu::hostgpu (the members are in host_gpu_r26_graph_members.inc).

Runtime::Impl::R26Learn& Runtime::Impl::r26_learn() {
  static thread_local R26Learn l;
  return l;
}

// Captures a replay's notes into a card graph (mu held). False: no graph (the replays stay node by node).
bool Runtime::Impl::r26_build(const void* exec, std::vector<r26g::NodeKey>&& keys, std::vector<R26Note>& notes) {
  if (!r26_api_ready() || dead || !start_ready) return false;
  r36nl::Span r36_s("card_graph_build");   // (round 36 part R6, patch 0181)
  const auto t0 = std::chrono::steady_clock::now();
  InternalScope internal;
  api.cuCtxSetCurrent(ctx);
  if (!r26_stream && r26_stream_create(&r26_stream, 1 /* CU_STREAM_NON_BLOCKING */)) {
    r26_stream = nullptr;
    ++r26s.build_failed;
    return false;
  }
  R26Plan p;
  p.keys = std::move(keys);
  p.nodes = notes.size();
  p.first = notes.empty() ? std::string() : notes.front().name;
  void* graph = nullptr;
  CUresult r = r26_begin_capture(r26_stream, 1 /* CU_STREAM_CAPTURE_MODE_THREAD_LOCAL */);
  bool captured = !r;
  size_t r28_at = 0;   // (round 28 part U: the copy nodes, each captured in its place between the kernels)
  size_t r38_key = 0;
  for (R26Note& n : notes) {
    if (!r) r = r28passthru_capture_copies(p.keys, &r28_at);
    if (r) break;
    std::vector<void*> params;
    params.reserve(n.params.size());
    for (auto& a : n.params) params.push_back(a.data());
    r = r28fusion_capture(n, r26_stream);   // (patch 0076)
    while (r38_key < p.keys.size() && p.keys[r38_key].copy) ++r38_key;   // (round 38 part S, patch 0229: the note's key; with a fusion copy captured between, no edge from the kernel before)
    const bool r38_edge = r38_key < p.keys.size() && p.keys[r38_key++].edge && !n.r28fusion_bytes;
    if (!r) r = r38sb_capture(n.f, n.grid, n.block, n.shared, params.data(), r38_edge);
    if (std::find(p.modules.begin(), p.modules.end(), n.module) == p.modules.end()) p.modules.push_back(n.module);
    p.all_recorded = p.all_recorded && n.recorded;
    p.trap = p.trap || n.trap;
    p.prints = p.prints || n.prints;
  }
  if (captured && !r) r = r28passthru_capture_copies(p.keys, &r28_at);
  if (captured) {
    const CUresult e = r26_end_capture(r26_stream, &graph);
    if (!r) r = e;
  }
  if (!r && graph) r = r26_instantiate(&p.exec, graph);
  if (graph) r26_graph_destroy(graph);
  r26s.build_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (r || !p.exec) {
    ++r26s.build_failed;
    if (logging() || !quiet()) std::fprintf(stderr, "host_gpu: a card graph of %zu kernels could not be made (error %d): its replays run node by node\n", notes.size(), r);
    return false;
  }
  ++r26s.built;
  r28pf2_learn(p, notes);   // (round 28 part AE: VGPU_HOST_GPU_GRAPHSHAPE)
  if (logging())
    std::fprintf(stderr, "host_gpu: card graph made: %zu kernels (first %s), %zu modules, recorded=%d, %.3f ms\n", p.nodes, p.first.c_str(), p.modules.size(), p.all_recorded ? 1 : 0,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3);
  std::vector<R26Plan> dropped;
  r26_plans.put(exec, std::move(p), &dropped);
  r26_free(dropped);
  return true;
}

// One replay of a card graph (mu held): the push of what the simulator wrote since, the modules' constant banks, one cuGraphLaunch on the default stream, not
// waited for; then every tracked chunk is the card's (or, when every kernel records its stores, what the map names at the next settle). False: nothing was
// launched (the runtime replays node by node).
bool Runtime::Impl::r26_replay(R26Plan& p) {
  Impl& im = *this;
  if (!gate_mem || dead || !start_ready || start_failed || !resident || verify || mode != Mode::Turbo || !p.exec) return false;
  MemoryManager& mem = *gate_mem;
  const auto t0 = std::chrono::steady_clock::now();
  InternalScope internal;
  api.cuCtxSetCurrent(ctx);
  const bool r38_quick = r38sb_quick(mem);   // (round 38 part S, patch 0229: the layout is the one the last replay backed, and the passes below are made on what changed)
  const LayoutCache& lay = r38_quick ? layout : synced_layout(mem, vmm);
  const uint64_t base = mem.va_base();
  const bool sparse_window = vmm && (mem.reserved_ranges() != 0 || r36ub::process_on());
  const auto unfit = [&] {
    ++r26s.unfit;
    return false;
  };
  if (!r38_quick && !sparse_window && lay.hi > base && limits.memory_total && lay.hi - base > limits.memory_total) return unfit();
  if (!r38_quick && sparse_window && limits.memory_total && lay.total > limits.memory_total) return unfit();
  bool backed = true;
  if (r38_quick) {
  } else if (sparse_window) {
    for (const auto& [rb, rs] : lay.ranges)
      if (rb < base || !ensure_range(rb, rb + rs)) { backed = false; break; }
  } else {
    backed = !(lay.hi && (lay.hi < base || !ensure_mapped(lay.hi)));
  }
  if (!backed || (!(r38_quick && p.r38_fit == mem.card_layout_generation()) && !r28passthru_copies_fit(p.keys))) return unfit();   // (round 28 part U: a copy node's two ranges are live allocations)
  if (keeping() && !keeps.empty()) settle_keeps_for_launch();
  const uint64_t pushed_before = stats.pushed_bytes;
  bool card_only_data = false;
  const auto failed = [&](const char* what) {
    dead = true;
    ++stats.failed;
    if (card_only_data) throw Error(Err::Internal, std::string("host_gpu: ") + what + " failed while the card holds data the simulator does not");
    reset_for_simulator();
    return false;
  };
  if (r38_quick) card_only_data = true;   // (in the pass-through state every chunk is the card's)
  home_touched.clear();
  std::vector<Res*>& r38_push = r38sb_push_list(r38_quick);
  for (Res* ap : r38_push) {
    Res& a = *ap;
    if (r38_quick && a.r.count(Where::Host) == 0) continue;
    if (r38_quick) home_touched.push_back(ap);
    card_only_data = card_only_data || a.r.count(Where::Card) > 0;
    for (const auto& [first, count] : chunk_runs(a.r.host_chunks()))
      for (uint64_t c = first; c < first + count;) {
        const uint64_t n_chunks = std::min<uint64_t>(first + count - c, (32ull << 20) / kChunkSize);
        const uint64_t off = c * kChunkSize, bytes = std::min<uint64_t>(n_chunks * kChunkSize, a.size - off);
        if (!push_range(mem, a.base + off, bytes)) {
          push_finish();
          return failed("copying to the card");
        }
        stats.pushed_bytes += bytes;
        c += n_chunks;
      }
    a.r.card_prepare();
  }
  if (!push_finish()) return failed("copying to the card");
  if (!(r38_quick && p.r38_no_banks)) for (const void* key : p.modules)
    if (const auto mc = module_cards.find(key); mc != module_cards.end())
      for (const BankCopy& bc : mc->second.copies)
        if (api.cuMemcpyDtoD(bc.card, bc.sim_va, bc.size)) return failed("copying a constant bank on the card");
  if (p.prints) std::fflush(stdout);   // (as a launch of a kernel that prints: the program's lines first)
  if (!p.r38_label) p.r38_label = &*r38sb_labels.insert("the card graph of " + std::to_string(p.nodes) + " kernels from " + p.first).first;
  if (r38_quick) watchdog.arm_kept(p.r38_label, t0);
  else watchdog.arm(*p.r38_label);
  if (const CUresult r = r26_graph_launch(p.exec)) {
    // Nothing of the graph ran: what the card alone holds comes back (the copies still work after a refused launch), the mode is off and the simulator runs
    // the replay. Only if that pull fails does the program get the error.
    watchdog.disarm();
    if (!quiet()) std::fprintf(stderr, "host_gpu: launching a card graph failed (error %d); mode off, the simulator runs its kernels\n", r);
    ++stats.failed;
    reset_for_simulator();
    dead = true;
    return false;
  }
  inflight = true;
  inflight_kernel.keep(p.r38_label);
  if (p.trap) r26_queued_trap = true;
  const bool r28_map = p.all_recorded && !r28passthru_live();   // (round 28 part U: no write map in the pass-through state)
  if (r28_map && p.nodes) r26_defer_map();   // (patch 0219: a segment of copies alone writes nothing the map would name)
  std::vector<uint64_t> newly;
  if (r38_quick && (steady_now(nullptr) || r28launchq_marks(newly))) {   // (round 38 part S, patch 0229: nothing changed since the last mark, or the changes are all known)
    ++r38sb_st.quick;
  } else for (auto& [b, a] : res) {
    const bool was = a.slot->load(std::memory_order_relaxed) > 0;
    if (!r28_map) a.r.card_launched();
    update_slot(a);
    if (!was) newly.push_back(a.base);
  }
  if (r28_map) r28passthru_copies_mark(p.keys, newly);   // (round 28 part U: a copy node's stores are not in the write map)
  if (!newly.empty() || !r38_quick) mem.card_void_lookups(newly);
  r38sb_replayed(p, mem, r38_quick, r28_map);
  card_ahead = true;
  side.on_card(stats.pushed_bytes - pushed_before);
  stats.card_runs += p.nodes;
  stats.offloaded += p.nodes;
  ++p.replays;
  ++r26s.replays;
  r26s.replay_nodes += p.nodes;
  stats.card_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  r26s.replay_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  r38sp_note_replay();   // (round 38 part B, patch 0218)
  if (p.prints && !r29thin_print_queued()) settle();   // (what the card printed comes out now, before the program's next line; round 29 part C, VGPU_HOST_GPU_THIN=1: at the next synchronisation, as CUDA prints it)
  (void)im;
  return true;
}

// The end of a verified replay (mu held): the simulator has run every node on its own memory; what it holds is compared with the card's bytes, which were
// copied back after the card graph ran on the same input. The simulator's result is the program's.
void Runtime::Impl::r26_verify_end() {
  R26Learn& l = r26_learn();
  if (!gate_mem) return;
  InternalScope internal;
  if (r26_verify_card) reset_for_simulator();   // (the card ran the replay node by node: its result comes back to be read)
  TolReport rep;
  uint64_t compared = 0, different = 0;
  r26g::HalfDiff half;
  std::vector<uint8_t> sim;
  for (size_t i = 0; i < l.v_ranges.size() && i < l.v_card.size(); ++i) {
    const auto [rb, rs] = l.v_ranges[i];
    sim.resize(rs);
    gate_mem->read(rb, sim.data(), rs);
    compared += rs;
    for (uint64_t at = 0; at < rs; at += kChunkSize) {
      const uint64_t n = std::min<uint64_t>(kChunkSize, rs - at);
      if (std::memcmp(l.v_card[i].data() + at, sim.data() + at, n) == 0) {
        rep.words += tol_word_count(rb + at, n);
        continue;
      }
      const uint64_t d = r26g::differing_bytes(l.v_card[i].data() + at, sim.data() + at, n);
      different += d;
      half.add(l.v_card[i].data() + at, sim.data() + at, n);
      const TolReport before = rep;
      compare_words(l.v_card[i].data() + at, sim.data() + at, rb + at, n, tol, rep);
      static int told = 0;
      if (const char* w = std::getenv("VGPU_HOST_GPU_GRAPH_WHY"); w && r26g::switch_on(w) && told < 64) {
        ++told;
        std::fprintf(stderr, "host_gpu_graph_verify: chunk 0x%llx: %llu bytes differ, %llu words outside tolerance, largest relative %.6g\n", static_cast<unsigned long long>(rb + at),
                     static_cast<unsigned long long>(d), static_cast<unsigned long long>(rep.outside - before.outside), rep.max_rel);
      }
    }
  }
  ++r26s.verify_runs;
  r26s.verify_bytes_compared += compared;
  r26s.verify_bytes_different += different;
  r26s.tol.add(rep);
  std::fprintf(stderr, "host_gpu_graph_verify: check %llu (against the %s): %llu bytes compared, %llu different; %llu words compared, %llu different, %llu outside tolerance; largest difference %.9g, relative %.9g; as binary16: %llu halves differ, %llu not finite, largest difference %.6g, relative %.6g (values of 1e-3 and up)\n",
               static_cast<unsigned long long>(r26s.verify_runs), r26_verify_card ? "card node by node" : "simulator", static_cast<unsigned long long>(compared), static_cast<unsigned long long>(different),
               static_cast<unsigned long long>(rep.words), static_cast<unsigned long long>(rep.different), static_cast<unsigned long long>(rep.outside), rep.max_abs, rep.max_rel,
               static_cast<unsigned long long>(half.halves), static_cast<unsigned long long>(half.nonfinite), half.max_abs, half.max_rel);
  r26s.half_max_rel = std::max(r26s.half_max_rel, half.max_rel);
  r26s.half_nonfinite += half.nonfinite;
  l.v_ranges.clear();
  l.v_card.clear();
}

void Runtime::Impl::r26_summary() {
  const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
  std::fprintf(stderr,
               "host_gpu_graph: batch=%d graph=%d queued=%llu settles=%llu maps_deferred=%llu map_reads=%llu map_failed=%llu learned=%llu learn_bad=%llu learn_short=%llu built=%llu build_failed=%llu "
               "replays=%llu replay_nodes=%llu mismatched=%llu unfit=%llu build_s=%.6f replay_s=%.6f verify_runs=%llu verify_bytes=%llu verify_bytes_different=%llu verify_words_different=%llu "
               "verify_max_rel=%.9g verify_half_max_rel=%.6g verify_half_nonfinite=%llu\n",
               r26_batch ? 1 : 0, r26_graph_on ? 1 : 0, ull(r26s.queued), ull(r26s.settles), ull(r26s.maps_deferred), ull(r26s.map_reads), ull(r26s.map_failed), ull(r26s.learned),
               ull(r26s.learn_bad), ull(r26s.learn_short), ull(r26s.built), ull(r26s.build_failed), ull(r26s.replays), ull(r26s.replay_nodes), ull(r26s.mismatched), ull(r26s.unfit),
               r26s.build_s, r26s.replay_s, ull(r26s.verify_runs), ull(r26s.verify_bytes_compared), ull(r26s.verify_bytes_different), ull(r26s.tol.different), r26s.tol.max_rel, r26s.half_max_rel, ull(r26s.half_nonfinite));
}

namespace r26g {
namespace {
// The one device's runtime, when graphs may go to its card.
Runtime::Impl* graph_impl() {
  if (g_runtimes.load(std::memory_order_relaxed) != 1 || g_all_impls.size() != 1) return nullptr;
  Runtime::Impl* im = g_all_impls.front();
  if (!im || im->mode != Mode::Turbo || !im->r26_graph_on || im->verify || im->dead || im->start_failed || !im->resident || !im->fit) return nullptr;
  return im;
}
}  // namespace

bool graphs_wanted() { return graph_impl() != nullptr; }

bool replay_on_card(const void* exec, const NodeView* nodes, size_t n) {
  Runtime::Impl* im = graph_impl();
  if (!im || !im->start_ready) return false;
  std::lock_guard<GateLock> g(im->mu);
  if (im->gate_mem) (void)im->r38sp_route(*im->gate_mem);   // (round 38 part B, patch 0218)
  if (!im->r27_graph_begin(exec, nodes, n)) return false;   // (round 27 part J: the replay is a unit of the router's; the CPU side runs it node by node)
  im->r38pf_orphans.live(exec);   // (round 38 part C, patch 0219)
  Runtime::Impl::R26Plan* p = im->r26_plans.find(exec);
  if (!p) p = im->r28pf2_adopt<Runtime::Impl::R26Plan>(im->r26_plans, exec, nodes, n);   // (round 28 part AE: another exec's card graph, VGPU_HOST_GPU_GRAPHSHAPE)
  if (im->r28cold_q) im->r28cold_q->launched();   // (round 36 part R6, patch 0181)
  if (!p) p = im->r36nl_first(exec, nodes, n);   // (round 36 part R6, patch 0181: VGPU_HOST_GPU_GRAPHFIRST)
  if (!p) return false;
  if (!keys_match(p->keys, nodes, n) && !im->r28pf2_patch(*p, nodes, n)) {   // (round 28 part AE: VGPU_HOST_GPU_GRAPHSHAPE gives the card graph the new values)
    ++im->r26s.mismatched;
    std::vector<Runtime::Impl::R26Plan> dropped;
    im->r26_plans.drop(exec, &dropped);
    im->r26_free(dropped);
    return false;
  }
  // VGPU_HOST_GPU_GRAPH_VERIFY=N: every Nth replay also runs in the simulator. The card's copy is first brought back (the simulator then holds the input), the
  // card graph runs on it and its bytes are copied back; every chunk is then the simulator's, and the replay runs node by node in the simulator (force_sim).
  if (im->r26_verify_every && (p->replays + 1) % im->r26_verify_every == 0) {
    Runtime::Impl::R26Learn& l = Runtime::Impl::r26_learn();
    InternalScope internal;
    im->settle();
    im->reset_for_simulator();
    if (!im->r26_replay(*p)) return false;
    im->settle();
    MemoryManager& mem = *im->gate_mem;
    l.v_ranges = im->synced_layout(mem, im->vmm).ranges;
    l.v_card.resize(l.v_ranges.size());
    for (size_t i = 0; i < l.v_ranges.size(); ++i) {
      const auto [rb, rs] = l.v_ranges[i];
      l.v_card[i].resize(rs);
      for (uint64_t at = 0; at < rs; at += (32ull << 20))
        if (im->api.cuMemcpyDtoH(l.v_card[i].data() + at, rb + at, std::min<uint64_t>(rs - at, 32ull << 20))) {
          im->dead = true;
          throw Error(Err::Internal, "host_gpu: reading the card's memory back for a graph verify failed");
        }
    }
    im->keeps.clear();   // (the card's copy is the card graph's result now, not what the pages were marked with)
    for (auto& [b, a] : im->res) {
      a.r = Residency(a.r.chunks());   // every chunk the simulator's (it holds the input; the card's result is in v_card)
      im->update_slot(a);
    }
    l.verify = true;
    l.force_sim = !im->r26_verify_card;
    return false;
  }
  const bool ran = im->r26_replay(*p);
  if (ran) im->r27_graph_card();   // (round 27 part J)
  return ran;
}

SameGraph replay_same(const void* exec) {   // (round 38 part S, patch 0229)
  Runtime::Impl* im = graph_impl();
  if (!im || !im->start_ready || im->r26_verify_every) return SameGraph::Ask;
  std::lock_guard<GateLock> g(im->mu);
  if (im->r27 && im->r27->cpu_due()) return SameGraph::Ask;   // (patch 0161 prices the nodes)
  Runtime::Impl::R26Plan* p = im->r26_plans.find(exec);
  if (!p) return SameGraph::Ask;
  if (!im->r27_graph_begin(exec, static_cast<const NodeView*>(nullptr), 0)) return SameGraph::NodeByNode;
  if (im->r28cold_q) im->r28cold_q->launched();
  if (!im->r26_replay(*p)) return SameGraph::NodeByNode;
  im->r27_graph_card();
  ++im->r38sb_st.same;
  return SameGraph::Ran;
}

void learn_begin(const void* exec) {
  Runtime::Impl::R26Learn& l = Runtime::Impl::r26_learn();
  const bool verify = l.verify;
  l.on = graph_impl() != nullptr;
  l.bad = false;
  l.exec = exec;
  l.im = nullptr;
  l.notes.clear();
  l.verify = verify;
}

void learn_end(const void* exec, const NodeView* nodes, size_t n, bool plain) {
  Runtime::Impl::R26Learn& l = Runtime::Impl::r26_learn();
  const bool was_on = l.on;
  l.on = false;
  l.force_sim = false;
  Runtime::Impl* im = graph_impl();
  if (im) {
    std::lock_guard<GateLock> g(im->mu);
    im->r27_graph_end();   // (round 27 part J: the node-by-node replay's unit ends with the next unit)
  }
  if (l.verify) {
    l.verify = false;
    if (im) {
      std::lock_guard<GateLock> g(im->mu);
      im->r26_verify_end();
    }
    l.notes.clear();
    return;
  }
  if (!was_on || !im || l.exec != exec) {
    l.notes.clear();
    return;
  }
  std::lock_guard<GateLock> g(im->mu);
  const size_t r28_copies = im->r28passthru_copy_nodes(nodes, n, &plain);   // (round 28 part U: copy nodes are no launches; without the driver's call: not plain)
  if (!(r38pf::is_segment(exec) ? r38pf::segment_learned(n, r28_copies, l.notes.size(), l.bad, plain) : learned_all(n - r28_copies, l.notes.size(), l.bad, plain))) {   // (patch 0219: a segment)
    if (l.bad) ++im->r26s.learn_bad;
    else ++im->r26s.learn_short;
    if (const char* why = std::getenv("VGPU_HOST_GPU_GRAPH_WHY"); why && switch_on(why) && im->r26s.learn_bad + im->r26s.learn_short <= 8)
      std::fprintf(stderr, "host_gpu_graph: a replay of %zu nodes gave no card graph: %zu launches noted on the card%s%s\n", n, l.notes.size(),
                   l.bad ? ", a launch not queued, cooperative or of another device" : "", plain ? "" : ", the graph is not plain");
    l.notes.clear();
    return;
  }
  ++im->r26s.learned;
  im->r36rt_learn(nodes, n, l.notes);   // (round 36 part L, patch 0161)
  std::vector<NodeKey> keys;
  keys.reserve(n);
  for (size_t i = 0; i < n; ++i) keys.push_back(NodeKey::of(nodes[i]));
  im->r26_build(exec, std::move(keys), l.notes);
  l.notes.clear();
}
}  // namespace r26g
