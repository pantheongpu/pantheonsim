  // ---- round 36 part L (patch 0161, vgpu/host_gpu_r36_router.hpp, docs/router-r36.md) ------------------------------------------------------------------
  // Included from host_gpu_r27_route_members.inc (inside Runtime::Impl). mu held by the callers.
  static const char* r36rt_getenv(const char* n) { return std::getenv(n); }
  bool r36rt_exitcost = r36rt::exitcost_on(r36rt_getenv);
  bool r36rt_whole = r36rt::graphwhole_on(r36rt_getenv);
  uint64_t r36rt_asked = 0, r36rt_refused = 0, r36rt_unbounded = 0;
  double r36rt_refused_s = 0;
  const void* r36rt_passed_exec = nullptr;
  uint32_t r36rt_passed_window = 0;

  // What the driver's start took on its thread; 0 when it was not started, is still starting or failed.
  double r36rt_start_s() {
    if (!start_sh) return 0;
    std::lock_guard<std::mutex> g(start_sh->mu);
    return start_sh->done && start_sh->ok ? start_sh->took_s : 0;
  }
  // VGPU_HOST_GPU_ROUTE_EXITCOST: the driver's teardown, which the exit hook's clock does not see.
  double r36rt_exit_s() {
    if (!r36rt_exitcost) return 0;
    const char* v = std::getenv("VGPU_HOST_GPU_ROUTE_EXIT_S");
    return r36rt::exit_s(true, r36rt_start_s(), r34gb::num_or(v, -1));
  }

  // VGPU_HOST_GPU_GRAPHWHOLE: a graph node's kernel as its first replay on the card showed it, by the host stub the node names.
  struct R36Node {
    std::string name;
    bool loop = true;
    uint64_t instrs = 0;
  };
  std::unordered_map<const void*, R36Node> r36rt_nodes;
  // learn_end: `notes` are the replay's launches in the nodes' order (copy nodes are no launches).
  template <typename Views, typename Notes>
  void r36rt_learn(const Views* nodes, size_t n, const Notes& notes) {
    if (!r36rt_whole) return;
    size_t j = 0;
    for (size_t i = 0; i < n; ++i) {
      if (nodes[i].copy) continue;
      if (j >= notes.size()) return;
      const auto& note = notes[j++];
      if (r36rt_nodes.count(nodes[i].func)) continue;
      R36Node k;
      k.name = note.name;
      k.instrs = note.r36_instrs;
      const auto v = eligible.find(std::make_pair(note.module, note.name));
      k.loop = v == eligible.end() || v->second.loop;
      r36rt_nodes.emplace(nodes[i].func, std::move(k));
    }
  }
  // Before a graph replay's unit begins: rules the CPU policy out when its window is open or next and this replay, priced whole, is past the bound.
  template <typename Views>
  void r36rt_before_graph(const void* exec, const Views* nodes, size_t n) {
    if (!r36rt_whole || !r34gb_c.on || !r28route2 || !nodes || !n || !r27->cpu_due()) return;
    if (r36rt_passed_exec == exec && r36rt_passed_window == r27->windows()) return;   // (asked in this window already: it fits)
    r36rt::Whole w;
    double pull_s = 0;
    const r27::KeyStat* k = r27->find(r27::graph_key(exec));
    const double ref = k && k->has(r27->incumbent()) ? k->mean(r27->incumbent()) : r27->incumbent_unit_s();
    const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    std::string at;
    for (size_t i = 0; i < n && !w.past(r34gb_c, ref); ++i) {
      if (nodes[i].copy) continue;
      const auto it = r36rt_nodes.find(nodes[i].func);
      if (it == r36rt_nodes.end()) return;   // (not seen on the card yet: patches 0142 and 0148 watch the replay as before)
      const uint64_t blocks = uint64_t{nodes[i].grid[0]} * nodes[i].grid[1] * nodes[i].grid[2];
      const uint64_t tpb = uint64_t{nodes[i].block[0]} * nodes[i].block[1] * nodes[i].block[2];
      if (const auto s = sim_times.peek(it->second.name, blocks)) w.add({*s, true});
      else if (it->second.loop) w.add({0, false});
      else w.add({static_sim_seconds(blocks, static_cast<uint32_t>(tpb), it->second.instrs, costs) / threads, true});
      if (w.past(r34gb_c, ref)) at = it->second.name;
    }
    ++r36rt_asked;
    if (!w.past(r34gb_c, ref) && r27->move_estimate) {
      // The copy back last, and after the queue: what queued launches wrote is not in the Residency before (measured: 11 MiB estimated, 98 MiB pulled).
      settle();
      w.s += pull_s = r27->move_estimate(r27::kCpu);
      at = "the copy back";
    }
    if (!w.past(r34gb_c, ref)) {
      r36rt_passed_exec = exec;
      r36rt_passed_window = r27->windows();
      return;
    }
    ++r36rt_refused;
    r36rt_unbounded += !w.bounded;
    r36rt_refused_s += w.s;
    if (r27_log)
      std::fprintf(stderr, "host_gpu_graphwhole_refused: nodes=%zu pull_s=%.6f priced_s=%.6f bounded=%d limit_s=%.6f at=%s\n", n, pull_s, w.s, w.bounded ? 1 : 0,
                   r34gb::limit_s(r34gb_c, ref), at.substr(0, 60).c_str());
    r27->rule_out(r27::kCpu);
  }
  void r36rt_summary() {
    if (r36rt_exitcost) std::fprintf(stderr, "host_gpu_exitcost: on=1 start_s=%.6f added_s=%.6f\n", r36rt_start_s(), r36rt_exit_s());
    if (const uint64_t asked = r36rt::memo_counts().asked.load(); asked)
      std::fprintf(stderr, "host_gpu_hostmemo: on=1 launches=%llu replayed=%llu\n", static_cast<unsigned long long>(asked), static_cast<unsigned long long>(r36rt::memo_counts().replayed.load()));
    if (r36rt_whole)
      std::fprintf(stderr, "host_gpu_graphwhole: on=1 asked=%llu refused=%llu unbounded=%llu priced_s=%.6f\n", static_cast<unsigned long long>(r36rt_asked),
                   static_cast<unsigned long long>(r36rt_refused), static_cast<unsigned long long>(r36rt_unbounded), r36rt_refused_s);
  }
  // VGPU_HOST_GPU_HOSTMEMO: this run is planned on the CPU side alone and nothing has started the driver.
  bool r36rt_host_only() const { return r28route2 && r28route2::skips_prestart(r28route2->the_plan()) && !start_sh && !start_failed; }
