  // ---- round 36 part N6 (docs/convplan-r36.md, patch 0178): VGPU_HOST_GPU_CONVPLAN, the card's own engine configurations for the program's convolutions --------------
  //
  // Included from host_gpu_r28_libs2_members.inc (inside Runtime::Impl), after round 35's kept plans, whose functions it uses. Rules in vgpu/host_gpu_r36_convplan.hpp.
  // r36cp_query answers a heuristics query of the program (mu held, context current, the library loaded); r36cp_plan builds the plan of a configuration when the program
  // finalizes one; r36cp_run runs it in the place of the older call.
  //
  // What is kept (round 36 part B7, patch 0190, docs/plancache-r36.md). A graph is one shape's descriptors in the card's cuDNN with the configurations its heuristics gave; a
  // configuration has a name (its id) and counts how often the program holds it. The last r36pc::kept() graphs used are warm. The others have no object in cuDNN: a graph of which
  // the program holds nothing is forgotten, one it holds something of keeps its key and what those configurations are, and r36cp_warm makes them again.
  struct R36CpGraph;
  struct R36CpCfg {
    R36CpGraph* g = nullptr;
    r36cp::Engine what;        // (id: its name)
    int64_t asked = 0;         // the length of the list it came from, and its place there
    size_t place = 0;
    int held = 0;              // descriptors of the program that name it (R36Card)
    void* cfg = nullptr;
    void* plan = nullptr;
    int64_t ws = 0;
    int state = 0;   // 0 no plan now, 1 a plan, -1 cuDNN refused it or an execute failed
    int refused = 0;
    bool ran = false;
    r36ch::PackBook packs;
  };
  struct R36CpGraph {
    const std::string* key = nullptr;   // (its place in r36cp_graphs)
    r36pc::Use<R36CpGraph> use;         // in: warm
    std::vector<void*> own;   // tensors, convolution, operation, graph (destroyed with the graph)
    void* graph = nullptr;
    void* heur = nullptr;     // the heuristics: large, and of no use once the program has made its plan (r36cp_heur makes them again)
    int mode = 0;
    uint64_t align = 1;
    int64_t count = -1;       // the answer to "how many"
    std::map<int64_t, std::vector<int64_t>> lists;   // configurations by the number asked for
    std::vector<int64_t> ids;                        // every configuration of it that r36cp_cfgs has
    int64_t held = 0;                                // the sum of theirs
    bool idle = false;                               // warm, in r36cp_idle: the program let go of all of it
  };
  std::map<std::string, R36CpGraph> r36cp_graphs;
  std::unordered_map<int64_t, R36CpCfg> r36cp_cfgs;
  r36pc::Order<R36CpGraph> r36cp_use, r36cp_idle;
  struct R36CpKs {
    unsigned long long queries = 0, graphs = 0, refused = 0, simulators = 0, engines = 0, plans = 0, plans_refused = 0, executed = 0, failed = 0, unaligned = 0, packs_made = 0;
    double query_s = 0, plan_s = 0;
    unsigned long long dropped = 0, evicted = 0, rebuilt = 0, rebuild_failed = 0, live_plans = 0, most_plans = 0;   // (patch 0190)
    double rebuild_s = 0;
  } r36cp_ks;

  // A configuration's objects go; its record stays. The caller has waited for the card.
  void r36cp_cool(R36CpCfg& c) {
    R35LpFns& f = r35lp_fn;
    c.packs.clear([&](void* d) { f.destroy(d); });
    if (c.plan) f.destroy(c.plan), --r36cp_ks.live_plans;
    if (c.cfg) f.destroy(c.cfg);
    c.plan = c.cfg = nullptr;
    c.ran = false;
    if (c.state == 1) c.state = 0;
  }
  void r36cp_heur_free(R36CpGraph& g) {
    if (g.heur) r35lp_fn.destroy(g.heur);
    g.heur = nullptr;
  }
  // A graph goes: its objects always, itself when the program holds none of its configurations.
  void r36cp_evict(R36CpGraph& g) {
    R35LpFns& f = r35lp_fn;
    std::vector<int64_t> stay;
    for (const int64_t id : g.ids) {
      const auto it = r36cp_cfgs.find(id);
      r36cp_cool(it->second);
      if (it->second.held > 0) stay.push_back(id);
      else r36cp_cfgs.erase(it);
    }
    g.ids.swap(stay);
    g.ids.shrink_to_fit();
    r36cp_heur_free(g);
    for (auto it = g.own.rbegin(); it != g.own.rend(); ++it) f.destroy(*it);
    std::vector<void*>().swap(g.own);
    g.graph = nullptr;
    g.lists.clear();
    (g.idle ? r36cp_idle : r36cp_use).remove(&g);
    g.idle = false;
    ++r36cp_ks.evicted;
    if (g.ids.empty()) r36cp_graphs.erase(r36cp_graphs.find(*g.key));
  }
  // `g` is the graph in use; the oldest ones go when there are too many.
  void r36cp_touch(R36CpGraph& g, size_t cap = r36pc::kept()) {
    if (g.idle) r36cp_idle.remove(&g), g.idle = false;
    r36cp_use.touch(&g);
    size_t n = r36pc::excess(r36cp_use.size(), cap);
    if (!n) return;
    api.cuCtxSynchronize();   // (a call queued under VGPU_HOST_GPU_LIBQ may still run; an error stays with the context for the next settle)
    for (; n && r36cp_use.oldest() != &g; --n) r36cp_evict(*r36cp_use.oldest());
  }
  // The program let go of these.
  void r36cp_drop(const std::vector<int64_t>& ids) {
    bool waited = false;
    for (const int64_t id : ids) {
      const auto it = r36cp_cfgs.find(id);
      if (it == r36cp_cfgs.end()) continue;
      ++r36cp_ks.dropped;
      R36CpCfg& c = it->second;
      R36CpGraph& g = *c.g;
      --g.held;
      if (--c.held > 0) continue;
      if (c.plan && !waited) api.cuCtxSynchronize(), waited = true;
      if (g.use.in) {   // (its graph is warm: its place in the list stays, for the same query again)
        r36cp_cool(c);
        if (g.held == 0) {   // (nothing of it is the program's any more, nor will be unless it asks again)
          r36cp_use.remove(&g);
          r36cp_idle.touch(&g);
          g.idle = true;
          if (r36cp_idle.size() > r36pc::kIdle) r36cp_evict(*r36cp_idle.oldest());
        }
        continue;
      }
      g.ids.erase(std::find(g.ids.begin(), g.ids.end(), id));
      r36cp_cfgs.erase(it);
      if (g.ids.empty()) r36cp_graphs.erase(r36cp_graphs.find(*g.key));
    }
  }

  void* r36cp_build(const r36cp::Node& n, std::vector<void*>& own, uint64_t& align) {
    void* const d = r35lp_make(n.type, own);
    if (!d) return nullptr;
    for (const r36cp::NodeAttr& a : n.attrs) {
      int r;
      if (!a.kids.empty()) {
        std::vector<void*> kids;
        for (const r36cp::Node& k : a.kids) {
          kids.push_back(r36cp_build(k, own, align));
          if (!kids.back()) return nullptr;
        }
        r = r35lp_fn.set(d, a.name, a.type, static_cast<int64_t>(kids.size()), kids.data());
      } else if (a.type == r35lp::kTypeHandle) {
        r = r35lp_fn.set(d, a.name, a.type, 1, &r28libs2_cudnn);
      } else {
        if (a.name == r35lp::kAttrTensorAlign && a.bytes.size() == 8) {
          int64_t v = 0;
          std::memcpy(&v, a.bytes.data(), 8);
          if (v > 0) align = std::max(align, static_cast<uint64_t>(v));
        }
        r = r35lp_fn.set(d, a.name, a.type, a.count, a.bytes.data());
      }
      if (r) return nullptr;
    }
    return r35lp_fn.finalize(d) ? nullptr : d;
  }

  // What the program may see of a configuration of the card's.
  bool r36cp_read(void* cfg, r36cp::Engine* e) {
    using namespace r36cp;
    R35LpFns& f = r35lp_fn;
    std::vector<void*> own;
    void* eng = r35lp_make(kEngineDesc, own);
    int64_t n = 0;
    bool ok = eng && !f.get(cfg, kAttrCfgEngine, r35lp::kTypeDescriptor, 1, &n, &eng) && !f.get(eng, kAttrEngineIndex, r35lp::kTypeInt64, 1, &n, &e->index);
    const auto notes = [&](int attr, int type, std::vector<int32_t>* out) {
      int32_t v[16];
      int64_t got = 0;
      if (f.get(eng, attr, type, 16, &got, v) || got < 0 || got > 16) return false;
      out->assign(v, v + got);
      return true;
    };
    ok = ok && notes(kAttrEngineNumNote, kTypeNumNote, &e->num_notes) && notes(kAttrEngineBehNote, kTypeBehNote, &e->beh_notes);
    void* knobs[32] = {};
    int64_t got = 0;
    for (int k = 0; k < 32 && ok; ++k) ok = (knobs[k] = r35lp_make(kKnobChoice, own)) != nullptr;
    ok = ok && !f.get(cfg, kAttrCfgKnobs, r35lp::kTypeDescriptor, 32, &got, knobs) && got >= 0 && got <= 32;
    for (int64_t k = 0; k < got && ok; ++k) {
      int32_t type = 0;
      int64_t value = 0;
      ok = !f.get(knobs[k], kAttrKnobType, kTypeKnob, 1, &n, &type) && !f.get(knobs[k], kAttrKnobValue, r35lp::kTypeInt64, 1, &n, &value);
      e->knobs.emplace_back(type, value);
    }
    for (void* d : own) f.destroy(d);
    return ok;
  }

  // The graph's objects in cuDNN, from the program's declaration of it.
  void r36cp_make(R36CpGraph& g, const r36cp::Node& declared, int mode) {
    g.graph = r36cp_build(declared, g.own, g.align);
    g.mode = mode;
  }
  bool r36cp_heur(R36CpGraph& g) {
    if (g.heur) return true;
    R35LpFns& f = r35lp_fn;
    if (!g.graph || f.create(r35lp::kEngineHeur, &g.heur) || !g.heur) return false;
    if (!f.set(g.heur, r35lp::kAttrHeurGraph, r35lp::kTypeDescriptor, 1, &g.graph) && !f.set(g.heur, r35lp::kAttrHeurMode, r35lp::kTypeHeurMode, 1, &g.mode) && !f.finalize(g.heur)) return true;
    r36cp_heur_free(g);
    return false;
  }
  // The heuristics' first `asked` configurations into `own` (the descriptors), as many as there are (the return; 0 also when cuDNN refuses).
  size_t r36cp_results(R36CpGraph& g, int64_t asked, std::vector<void*>& own) {
    for (int64_t k = 0; k < asked; ++k)
      if (!r35lp_make(r35lp::kEngineCfg, own)) return 0;
    std::vector<void*> cfgs = own;
    int64_t got = 0;
    if (r35lp_fn.get(g.heur, r35lp::kAttrHeurResults, r35lp::kTypeDescriptor, asked, &got, cfgs.data()) || got < 0) return 0;
    return static_cast<size_t>(std::min(got, asked));
  }

  int r36cp_query(r36cp::Query& q) {
    using namespace r36cp;
    static std::atomic<int64_t> next_id{1};
    R35LpFns& f = r35lp_fn;
    ++r36cp_ks.queries;
    std::string key;
    append(key, q.graph);
    key.append(reinterpret_cast<const char*>(&q.mode), sizeof q.mode);
    auto it = r36cp_graphs.find(key);
    if (it == r36cp_graphs.end()) {
      it = r36cp_graphs.emplace(std::move(key), R36CpGraph{}).first;
      it->second.key = &it->first;
      ++r36cp_ks.graphs;
    }
    R36CpGraph& g = it->second;
    if (!g.use.in) r36cp_make(g, q.graph, q.mode);
    r36cp_touch(g);
    if (!g.graph) {
      ++r36cp_ks.refused;
      return kSimulators;
    }
    if (q.asked <= 0) {
      if (g.count < 0 && (!r36cp_heur(g) || f.get(g.heur, r35lp::kAttrHeurResults, r35lp::kTypeDescriptor, 0, &g.count, nullptr) || g.count < 0)) {
        g.count = -1;
        return kSimulators;
      }
      q.given = g.count;
      return g.count > 0 ? kGiven : kSimulators;
    }
    const int64_t asked = std::min<int64_t>(q.asked, 256);
    auto l = g.lists.find(asked);
    if (l == g.lists.end()) {
      std::vector<void*> own;
      const size_t got = r36cp_heur(g) ? r36cp_results(g, asked, own) : 0;
      std::vector<Engine> list;
      for (size_t k = 0; k < got; ++k) {
        Engine e;
        if (!r36cp_read(own[k], &e)) {
          list.clear();
          break;
        }
        list.push_back(std::move(e));
      }
      std::vector<int64_t> ids;
      for (size_t k = 0; k < own.size(); ++k) {
        if (k >= list.size()) {
          f.destroy(own[k]);
          continue;
        }
        R36CpCfg c;
        c.g = &g;
        c.what = std::move(list[k]);
        c.asked = asked;
        c.place = k;
        c.cfg = own[k];
        ids.push_back(c.what.id = next_id.fetch_add(1));
        g.ids.push_back(ids.back());
        r36cp_cfgs.emplace(ids.back(), std::move(c));
      }
      r36cp_ks.engines += ids.size();
      l = g.lists.emplace(asked, std::move(ids)).first;
    }
    if (l->second.empty()) {
      ++r36cp_ks.refused;
      return kSimulators;
    }
    for (const int64_t id : l->second) {
      R36CpCfg& c = r36cp_cfgs.find(id)->second;
      ++c.held, ++g.held;
      q.engines.push_back(c.what);
    }
    q.given = static_cast<int64_t>(q.engines.size());
    return kGiven;
  }

  // The configuration's descriptor, made again when it was freed: the graph from its key, then the same heuristics' list, in which it must be again.
  bool r36cp_warm(R36CpCfg& c) {
    R36CpGraph& g = *c.g;
    if (!g.use.in) {
      r36cp::Node n;
      size_t at = 0;
      int mode = 0;
      if (!r36cp::parse(*g.key, at, &n) || g.key->size() - at != sizeof mode) return false;
      std::memcpy(&mode, g.key->data() + at, sizeof mode);
      r36cp_make(g, n, mode);
    }
    r36cp_touch(g);
    if (c.cfg) return true;
    if (!r36cp_heur(g)) return false;
    std::vector<void*> own;
    const size_t got = r36cp_results(g, c.asked, own);
    const auto is = [&](size_t k) {
      r36cp::Engine e;
      return r36cp_read(own[k], &e) && e.same(c.what);
    };
    size_t hit = c.place < got && is(c.place) ? c.place : got;
    for (size_t k = 0; hit == got && k < got; ++k)
      if (k != c.place && is(k)) hit = k;
    for (size_t k = 0; k < own.size(); ++k)
      if (k == hit && hit < got) c.cfg = own[k];
      else r35lp_fn.destroy(own[k]);
    return c.cfg != nullptr;
  }
  int r36cp_finalize(R36CpCfg& c) {
    R35LpFns& f = r35lp_fn;
    void* plan = nullptr;
    int64_t n = 0;
    int r = f.create(r35lp::kPlanDesc, &plan);
    if (!r) r = f.set(plan, r35lp::kAttrPlanHandle, r35lp::kTypeHandle, 1, &r28libs2_cudnn);
    if (!r) r = f.set(plan, r35lp::kAttrPlanEngineCfg, r35lp::kTypeDescriptor, 1, &c.cfg);
    if (!r) r = f.finalize(plan);
    if (!r) r = f.get(plan, r35lp::kAttrPlanWorkspace, r35lp::kTypeInt64, 1, &n, &c.ws);
    if (r) {
      if (plan) f.destroy(plan);
      return r;
    }
    c.plan = plan;
    c.state = 1;
    r36cp_heur_free(*c.g);
    r36cp_ks.most_plans = std::max(r36cp_ks.most_plans, ++r36cp_ks.live_plans);
    return 0;
  }

  // The plan of a configuration, its graph the last used one. 0: there; over 0: cuDNN's status (the program is told, as natively); -1: not a configuration of this runtime.
  // `run`: for a call, not for the program's finalize: a plan that is not there was there before.
  int r36cp_plan(int64_t id, bool run = false) {
    const auto it = r36cp_cfgs.find(id);
    if (it == r36cp_cfgs.end()) return -1;
    R36CpCfg& c = it->second;
    if (c.state == 1) {
      r36cp_touch(*c.g);
      return 0;
    }
    if (c.state < 0) return c.refused ? c.refused : -1;
    const auto t0 = std::chrono::steady_clock::now();
    const bool again = run || !c.cfg;
    int r = r36cp_warm(c) ? r36cp_finalize(c) : -1;
    if (r && again) {   // (the program has had this one: once more with everything else freed)
      r36cp_touch(*c.g, 1);
      r = r36cp_warm(c) ? r36cp_finalize(c) : -1;
    }
    if (again) {
      ++(r ? r36cp_ks.rebuild_failed : r36cp_ks.rebuilt);
      r36cp_ks.rebuild_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (r && !quiet()) std::fprintf(stderr, "host_gpu: a convolution plan could not be made again (status %d): this shape goes through cuDNN's older call from here on\n", r);
    }
    if (r) {
      c.state = -1;
      c.refused = r > 0 ? r : 0;
      ++r36cp_ks.plans_refused;
      return r;
    }
    ++r36cp_ks.plans;
    return 0;
  }

  // The call on the configuration its plan was made from. False: the older call runs (nothing was done, or cuDNN refused the execute).
  bool r36cp_run(const Lib2Call& c, bool* fresh) {
    if (!r35lp_have() || !r28libs2_cudnn || c.t.size() != 3 || r36cp_plan(c.card_cfg, true) != 0) return false;
    R36CpCfg& p = r36cp_cfgs.find(c.card_cfg)->second;
    const uint64_t x = c.t[0].addr, w = c.t[1].addr, y = c.t[2].addr;
    if ((x | w | y) % p.g->align) {   // (the program declared more than it gave: natively undefined)
      ++r36cp_ks.unaligned;
      return false;
    }
    const CUdeviceptr ws = p.ws > 0 ? r28libs2_workspace(static_cast<size_t>(p.ws)) : 0;
    if (p.ws > 0 && !ws) return false;
    const unsigned long long made = r35lp_ks.packs_made;
    if (r35lp_exec(p.plan, x, w, y, ws, r36ch::process_on() ? &p.packs : nullptr)) {
      ++r36cp_ks.failed;
      p.state = -1;
      return false;
    }
    r36cp_ks.packs_made += r35lp_ks.packs_made - made;
    *fresh = !p.ran;
    p.ran = true;
    ++r36cp_ks.executed;
    return true;
  }

  int r36cp_json(r36cp::Query& q) {
    if (r36cp_plan(q.json_of) != 0) return r36cp::kSimulators;
    void* const plan = r36cp_cfgs.find(q.json_of)->second.plan;
    int64_t n = 0, m = 0;
    if (r35lp_fn.get(plan, r36cp::kAttrPlanJson, r36cp::kTypeChar, 0, &n, nullptr) || n <= 0 || n > (int64_t{1} << 24)) return r36cp::kSimulators;
    q.json.resize(static_cast<size_t>(n));
    return r35lp_fn.get(plan, r36cp::kAttrPlanJson, r36cp::kTypeChar, n, &m, q.json.data()) ? r36cp::kSimulators : r36cp::kGiven;
  }

  // Runtime::lib2_engines: whether the card would take this convolution now, then the query. mu is held.
  int r36cp_enter(MemoryManager& mem, r36cp::Query& q) {
    InternalScope internal;
    const auto simulators = [&] {
      ++r36cp_ks.simulators;
      return static_cast<int>(r36cp::kSimulators);
    };
    if (g_r36h || dead || verify || !resident || mode != Mode::Turbo || !keeping() || start_failed || mem.card_blocker(vmm)) return simulators();
    if (!r28libs2_ok[kL2Conv]) {
      if (!r28libs2_sw.force && !r28libs2_sw.verify && !r28torchk_no_rule(mem) &&
          lib_choose(r28libs2_rates, static_cast<RatePath>(kL2Conv), 1, q.work, 0, q.in_bytes, r28libs2_sw.ceiling[kL2Conv]) != RatePick::Card)
        return simulators();
    }
    if (!await_start()) return simulators();
    api.cuCtxSetCurrent(ctx);
    r26_thread_enter();
    if (!r28libs2_load(kL2Conv) || g_r36h || !r35lp_have()) return simulators();
    const auto t0 = std::chrono::steady_clock::now();
    const int r = r36cp_query(q);
    r36cp_ks.query_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (r != r36cp::kGiven) ++r36cp_ks.simulators;
    return r;
  }
  int r36cp_enter_plan(int64_t id, r36cp::Query* json) {
    InternalScope internal;
    if (json && !json->dropped.empty()) {   // (patch 0190)
      if (g_r36h || dead || start_failed || !r28libs2_ok[kL2Conv] || !r35lp_have()) return 0;
      api.cuCtxSetCurrent(ctx);
      r26_thread_enter();
      r36cp_drop(json->dropped);
      return 0;
    }
    if (g_r36h || dead || start_failed || !r28libs2_ok[kL2Conv] || !r35lp_have()) return json ? 0 : -1;
    api.cuCtxSetCurrent(ctx);
    r26_thread_enter();
    const auto t0 = std::chrono::steady_clock::now();
    const int r = json ? r36cp_json(*json) : r36cp_plan(id);
    r36cp_ks.plan_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return r;
  }
  void r36cp_summary() const {
    if (!r36cp::process_on()) return;
    const R36CpKs& k = r36cp_ks;
    std::fprintf(stderr, "host_gpu_convplan: on=1 queries=%llu graphs=%llu engines=%llu plans=%llu plans_refused=%llu executed=%llu failed=%llu unaligned=%llu refused=%llu simulators=%llu packs_made=%llu query_s=%.6f plan_s=%.6f"
                 " keep=%zu held_graphs=%zu warm_graphs=%zu held_engines=%zu live_plans=%llu most_plans=%llu dropped=%llu evicted=%llu rebuilt=%llu rebuild_failed=%llu rebuild_s=%.6f\n",
                 k.queries, k.graphs, k.engines, k.plans, k.plans_refused, k.executed, k.failed, k.unaligned, k.refused, k.simulators, k.packs_made, k.query_s, k.plan_s, r36pc::kept(),
                 r36cp_graphs.size(), r36cp_use.size(), r36cp_cfgs.size(), k.live_plans, k.most_plans, k.dropped, k.evicted, k.rebuilt, k.rebuild_failed, k.rebuild_s);
  }
