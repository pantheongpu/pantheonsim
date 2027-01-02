#include "host_gpu_r28_route2_members.inc"   // (round 28 part V, patch 0078, docs/route2-r28.md: VGPU_HOST_GPU_ROUTE2)
  // ---- round 27 part J (patch 0067, docs/route-r27.md): the router (vgpu/host_gpu_r27_route.hpp) --------------------------------------------------------
  //
  // One Router per runtime, made in for_device when turbo has a card and its policy is on, and neither VGPU_HOST_GPU_ALL nor VGPU_HOST_GPU_VERIFY is set
  // (each rule's own switch then decides, as before) nor VGPU_HOST_GPU_ROUTE=0. Every unit (a launch, or a graph replay) asks it which policy it runs under;
  // the policy is applied through the switches the rules already read: `all_on` (kCard: 0060's card-first admission) and `r27_cpu_now` (kCpu: the launch,
  // the cuBLAS products, the card operations and a graph replay all refuse the card). kDefault is today's code with all_on off. mu held by the callers.
  std::unique_ptr<r27::Router> r27;
  bool r27_cpu_now = false;       // the unit running now is on the CPU side whatever its verdict would be
  bool r27_in_graph = false;      // a graph replay runs node by node: its launches are the graph's unit
  r27::Policy r27_graph_route = r27::kDefault;
  bool r27_kao = false;           // keeps_at_once said "keep" for the launch now asked (the launch checks were left to the simulator)
  bool r27_log = false;           // VGPU_HOST_GPU_ROUTE_LOG
  uint64_t r27_cpu_units = 0, r27_card_units = 0, r27_default_units = 0, r27_graph_units = 0, r27_held_libs = 0;
  // Round 34 part V (patch 0142, vgpu/host_gpu_r34_graphbound.hpp, docs/cards-r34.md): VGPU_HOST_GPU_GRAPHBOUND, a CPU challenger's graph replay cut
  // once it runs past ratio x the graph's incumbent price; the rest of its nodes follow the incumbent, the CPU policy is ruled out for the run.
  r34gb::Config r34gb_c;
  bool r34gb_armed = false, r34gb_handed = false;
  double r34gb_t0 = 0, r34gb_ref = 0, r34gb_cut_s = 0;
  uint64_t r34gb_arms = 0, r34gb_cuts = 0;
  // Round 35 part D (patch 0148, vgpu/host_gpu_r35_graphpred.hpp, docs/t4prefill-r35.md): VGPU_HOST_GPU_GRAPHPRED, the bound above asked before each node with
  // the node's CPU price, so a node that would run past the bound is not started on the CPU side. A price is known when the simulator has run the
  // kernel at that grid in this run (sim_times), or when the kernel has no loop (its static count bounds its work); a kernel with a loop and no measure
  // has no bound before it runs (on the T4 a stream-k mul_mat_q node priced 3 ms by its static count ran 1.63 s) and counts as past the bound.
  bool r35gp_on = false;
  uint64_t r35gp_cuts = 0, r35gp_unbounded = 0;
  r35gp::Price r35gp_node_price(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args) {
    const uint64_t blocks = uint64_t{cfg.grid[0]} * cfg.grid[1] * cfg.grid[2];
    if (const auto s = sim_times.peek(fn.name, blocks)) return {*s, true};
    const auto v = eligible.find(std::make_pair(module_key(fn), fn.name));
    if (v == eligible.end() || v->second.loop) return {0, false};
    uint64_t arg_bytes = 0;
    for (const auto& a : args) arg_bytes += a.size();
    uint64_t& name = r27_names[fn.uid.key()];
    if (!name) name = r27::hash_text(fn.name) | 1;
    const uint64_t key = r27::launch_key(reinterpret_cast<const void*>(static_cast<uintptr_t>(name)), blocks, uint64_t{cfg.block[0]} * cfg.block[1] * cfg.block[2], arg_bytes);
    return {r28route2_cpu_pred(fn, cfg, key), true};
  }
#include "host_gpu_r36_router_members.inc"   // (round 36 part L, patch 0161, docs/router-r36.md)
  std::chrono::steady_clock::time_point r27_t0 = std::chrono::steady_clock::now();
  double r27_now() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - r27_t0).count(); }

  // The route table (vgpu/host_gpu_r27_route_table.hpp): its directory ("" off), the simulated profile, the build.
  std::string r27_dir, r27_profile;
  std::unordered_map<const void*, uint64_t> r27_names;   // a kernel's key part: its name's hash (the same in every run, unlike its address)
  bool r27_table_on = false, r27_table_read = false;
  uint64_t r27_sig = 0, r27_saves = 0;
  std::string r27_cmdline;
  std::vector<std::pair<std::string, uint64_t>> r27_files;   // (the data files at the start; round 38 part T, patch 0230)
  bool r27_late_key = false, r27_init_files = false;
  std::string r27_table_path() const {
    std::string driver;
    if (FILE* f = std::fopen("/proc/driver/nvidia/version", "rb")) {   // (the kernel module's version line)
      char buf[256] = {};
      if (std::fgets(buf, sizeof buf, f)) driver = buf;
      std::fclose(f);
    }
    std::string card;   // (the first card's model line; the driver's own file, no driver call: the table is read before the driver starts)
    if (DIR* d = ::opendir("/proc/driver/nvidia/gpus")) {
      while (const dirent* e = ::readdir(d)) {
        if (e->d_name[0] == '.') continue;
        if (FILE* f = std::fopen((std::string("/proc/driver/nvidia/gpus/") + e->d_name + "/information").c_str(), "rb")) {
          char buf[256] = {};
          if (std::fgets(buf, sizeof buf, f)) card = buf;
          std::fclose(f);
        }
        break;
      }
      ::closedir(d);
    }
    const std::string id = r27_profile + "|" + driver + "|" + card + "|0067 " __DATE__ " " __TIME__;
    char hex[32];
    std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(r27::hash_text(id)));
    return r27_dir + "/" + hex + ".route";
  }
  void r27_save() {
    if (r28route2) return;   // (round 28 part V: its own table, r28route2_save)
    if (!r27_table_on || !r27_table_read) return;
    const std::string path = r27_table_path();
    r27::Table t = r27::read_table(path);   // (another run may have written since: its records kept)
    t[r27_sig] = r27->record();
    if (r27::write_table(r27_dir, path, t)) ++r27_saves;
  }

  void r27_init(const std::string& profile_id = {}) {
    const int setting = r27::route_setting(std::getenv("VGPU_HOST_GPU_ROUTE"));
    const char* all = std::getenv("VGPU_HOST_GPU_ALL");
    if (mode != Mode::Turbo || !policy.active() || verify || setting == -2 || (all && *all && !r33allback1_route)) return;   // (round 33 part E: =route, the record says all-card lost)
    r27::Config c;
    const auto num = [](const char* name, double* v) {
      if (const char* s = std::getenv(name); s && *s) {
        char* end = nullptr;
        const double d = std::strtod(s, &end);
        if (end != s && d >= 0) *v = d;
      }
    };
    double gate = static_cast<double>(c.gate_units), win = c.window_units, ratio = c.abort_ratio, mix = c.mix ? 1 : 0;
    num("VGPU_HOST_GPU_ROUTE_GATE", &gate);
    num("VGPU_HOST_GPU_ROUTE_GATE_S", &c.gate_s);
    num("VGPU_HOST_GPU_ROUTE_GATE_MAX_S", &c.gate_max_s);
    num("VGPU_HOST_GPU_ROUTE_WINDOW", &win);
    num("VGPU_HOST_GPU_ROUTE_ABORT", &ratio);
    num("VGPU_HOST_GPU_ROUTE_MIX", &mix);
    num("VGPU_HOST_GPU_ROUTE_BUDGET", &c.budget);
    num("VGPU_HOST_GPU_ROUTE_LOAD_BUDGET", &c.load_budget);   // (round 37 part I, patch 0203; 0: as before it)
    num("VGPU_HOST_GPU_ROUTE_MIX_MARGIN", &c.mix_margin);
    c.gate_units = static_cast<uint64_t>(gate);
    c.window_units = static_cast<uint32_t>(win);
    c.abort_ratio = ratio;
    c.mix = mix != 0;
    num("VGPU_HOST_GPU_ROUTE_PRIOR_UNIT_S", &c.prior_unit_s);
    const bool route3 = r28route2::route3_switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_ROUTE3"));   // (round 29 part A, docs/router3-r29.md: implies ROUTE2; round 30 fold: on by default, 0090)
    const bool route2 = route3 || r28route2::switch_on(std::getenv("VGPU_HOST_GPU_ROUTE2"));   // (round 28 part V, docs/route2-r28.md)
    c.route2 = route2;
    c.route3 = route3;
    c.gate_bound = r28route2::route3_switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_ROUTE_GATEBOUND"));   // (round 29 part A: 0067's own gate trial bounded)
    num("VGPU_HOST_GPU_ROUTE_GATEBOUND_RATIO", &c.gate_bound_ratio);
    num("VGPU_HOST_GPU_ROUTE_GATEBOUND_FLOOR_S", &c.gate_bound_floor_s);
    num("VGPU_HOST_GPU_ROUTE_GATEBOUND_CARD_FLOOR_S", &c.gate_bound_card_floor_s);
    num("VGPU_HOST_GPU_ROUTE2_TRIAL_RATIO", &c.trial_ratio);
    c.rent_s = r39rt::seconds([](const char* n) -> const char* { return std::getenv(n); });   // (round 39 part G, patch 0247: VGPU_HOST_GPU_ROUTE_RENT)
    c.card_open = r39rt::cardopen([](const char* n) -> const char* { return std::getenv(n); });   // (patch 0254: VGPU_HOST_GPU_ROUTE_CARDOPEN)
    c.card_open_s = r39rt::kRentS;
    r27 = std::make_unique<r27::Router>(c, r27::kDefault, setting >= 0 ? setting : -1);
    r27_profile = profile_id;
    r27_dir = r27::table_dir(std::getenv("VGPU_HOST_GPU_ROUTE_DIR"), std::getenv("XDG_CACHE_HOME"), std::getenv("HOME"));
    r27_table_on = !r27_dir.empty();
    // The program's record (r27::program_key: its command line and the data files it holds), read before its first allocation (a choice of the card must
    // come before the memory is placed) and again at the signature's units when the data files changed in between (a server's runner, its model opened
    // after the runtime started): without a record either time, the prior at the signature's units.
    if (r27_table_on) {
      if (FILE* f = std::fopen("/proc/self/cmdline", "rb")) {
        char buf[4096];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0 && r27_cmdline.size() < (1u << 16)) r27_cmdline.append(buf, n);
        std::fclose(f);
      }
      const auto files = r27::data_files();
      r27_init_files = !files.empty();
      r27_files = files;
      r27_sig = r27::program_key(r27_cmdline, files);
      r27_table_read = true;
      const r27::Table t = r27::read_table(r27_table_path());
      if (const auto it = t.find(r27_sig); !route2 && it != t.end()) r27->learn(true, it->second, -1);
    }
    r27->on_signature = [this](uint64_t, double unit_s) {
      if (r27_table_on && !r27->has_learned() && !r27_init_files) {   // (no data file at the start: the model opened since, if any)
        const auto files = r27::data_files();
        const uint64_t late = r27::program_key(r27_cmdline, files);
        if (!files.empty() && late != r27_sig) {
          r27_sig = late;
          r27_late_key = true;
          const r27::Table t = r27::read_table(r27_table_path());
          if (const auto it = t.find(r27_sig); it != t.end()) {
            r27->learn(true, it->second, unit_s);
            return;
          }
        }
      }
      r27->learn(false, r27::Learned{}, unit_s);
    };
    double pull_gbs = 6.0;   // prior: the card-to-host rate of pageable pulls (GB/s), a static rate, not measured here
    num("VGPU_HOST_GPU_ROUTE_PULL_GBS", &pull_gbs);
    // Leaving the card: what only the card holds comes back for the simulator. Going to the card: what it would come to hold, every tracked allocation
    // (its way back is the same size). mu held: called from begin, inside try_launch or the graph's lock.
    r27->move_estimate = [this, pull_gbs](int to) {
      if (pull_gbs <= 0) return 0.0;
      uint64_t bytes = 0;
      for (auto& [b, a] : res) bytes += to == r27::kCard ? a.size - card_only_len(a) : card_only_len(a);
      return static_cast<double>(bytes) / (pull_gbs * 1e9);
    };
    r34gb_c = r34gb::config([](const char* n) -> const char* { return std::getenv(n); });   // (round 34 part V, patch 0142)
    r35gp_on = r35gp::on([](const char* n) -> const char* { return std::getenv(n); });   // (round 35 part D, patch 0148)
    const char* lg = std::getenv("VGPU_HOST_GPU_ROUTE_LOG");
    r27_log = lg && *lg && !(lg[0] == '0' && !lg[1]);
    r28route2_init(setting);   // (round 28 part V: its record and plan replace 0067's learn and on_signature)
    r27_apply(r27->policy());
  }

  // The policy of the unit now running, through the rules' own switches.
  // `p` is the unit's route; the products and card operations between units follow the window's base policy (r27::Router::base).
  void r27_apply(r27::Policy p) {
    p = r38br_route(p);   // (round 38 part A, patch 0217)
    r36td_policy();   // (round 36 part M5, patch 0177, VGPU_HOST_GPU_HELPKEEP)
    // (round 38 part S, patch 0229) The plan was the card's when this run's kernels were loaded without the recording (VGPU_HOST_GPU_CARDSTORES), and has ended: the
    // default's launches need to know what a kernel wrote, or every chunk of every buffer changes side with each of them. The run stays on the card.
    if (r38sb::stays_on_card(p == r27::kDefault, r38sb_st.plain_modules, r32allback_done)) p = r27::kCard, ++r38sb_st.held_units;
    const bool card = p == r27::kCard && !r32allback_done;   // (round 32 part C: all-card has backed off for good)
    if (card != all_on) steady_epoch = ~0ull;   // (0060's steady path starts again from a mark made under this policy)
    all_on = card;
    if (card) r34kr_card_helpers();   // (round 34 part N, patch 0135: the card policy brings ALL's helpers, VGPU_HOST_GPU_CARDHELP)
    r36cs_card(card);   // (round 36 part C4, patch 0166: and THIN, VGPU_HOST_GPU_CARDSTAY)
    r27_cpu_now = p == r27::kCpu;
    r27_cpu_work = r27->base() == r27::kCpu && !r38br_big();
    ++(p == r27::kCpu ? r27_cpu_units : p == r27::kCard ? r27_card_units : r27_default_units);
  }
  bool r27_cpu_work = false;      // the products and card operations stay on the host
  bool r27_cpu() const { return (r27 && r27_cpu_work) || r32allback_host; }   // (round 32 part C: VGPU_HOST_GPU_ALLBACK=cpu after it acted)
  // The window's policy may send a launch to the card that today's rules would keep (keeps_at_once then answers no, and the launch is checked).
  bool r27_may_card() const { return r27 && (r27->policy() == r27::kCard || r27->policy() == r27::kMix); }

  // (round 36 part Y7, patch 0188, docs/firstmove-r36.md) Before the open unit is queued or ends: a load since the last call was that unit's (r27::Router::one_time).
  // Not the first pushes: a program that makes its data anew at every step pays those at every step.
  double r36fm_loads_s = 0;
  void r36fm_note() {
    const double s = ks.start_wait_s + ks.gemm_load_s + ks.mod_load_s + lks.load_s;
    if (s > r36fm_loads_s) r27->one_time(s - r36fm_loads_s);   // (round 37 part I, patch 0203: and how long it took)
    r36fm_loads_s = s;
  }

  // try_launch, mu held: true when the launch runs on the CPU side (the caller returns false at once).
  bool r27_launch(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args) {
    if (!r27 || dead) return false;
    r27::Policy p;
    if (r27_in_graph) {
      p = r27_graph_route;
      if (r34gb_armed && p == r27::kCpu) {   // (round 34 part V, patch 0142: a CPU challenger's replay past its bound goes back to the incumbent)
        const double now = r27_now();
        // (round 35 part D, patch 0148: VGPU_HOST_GPU_GRAPHPRED, the node's own CPU price is asked before it runs, not only after)
        const r35gp::Price pr = r35gp_on ? r35gp_node_price(fn, cfg, args) : r35gp::Price{};
        if (r27_log)
          std::fprintf(stderr, "host_gpu_graphpred_node: %s g%llu b%u at_s=%.6f price_s=%.6f bounded=%d limit_s=%.6f\n", fn.name.substr(0, 60).c_str(),
                       static_cast<unsigned long long>(uint64_t{cfg.grid[0]} * cfg.grid[1] * cfg.grid[2]), cfg.block[0] * cfg.block[1] * cfg.block[2],
                       now - r34gb_t0, pr.s, pr.bounded ? 1 : 0, r34gb::limit_s(r34gb_c, r34gb_ref));
        const bool spent = r34gb::over(r34gb_c, r34gb_t0, now, r34gb_ref);
        const bool by_price = !spent && r35gp::cut_before(r35gp_on, r34gb_c, r34gb_t0, now, pr, r34gb_ref);
        if (by_price) {
          ++r35gp_cuts;
          r35gp_unbounded += !pr.bounded;
        }
        if (by_price || spent) {
          r27->rule_out(r27::kCpu);
          r27_graph_route = p = r27->incumbent() == r27::kMix ? r27::kDefault : r27->incumbent();
          r34gb_armed = false;
          r34gb_handed = true;
          ++r34gb_cuts;
          r34gb_cut_s += now - r34gb_t0;
        }
      }
    } else {
      uint64_t arg_bytes = 0;
      for (const auto& a : args) arg_bytes += a.size();
      uint64_t& name = r27_names[fn.uid.key()];
      if (!name) name = r27::hash_text(fn.name) | 1;
      const uint64_t key = r27::launch_key(reinterpret_cast<const void*>(static_cast<uintptr_t>(name)), uint64_t{cfg.grid[0]} * cfg.grid[1] * cfg.grid[2], uint64_t{cfg.block[0]} * cfg.block[1] * cfg.block[2], arg_bytes);
      const double r28_now = r27_now(), r28_pred = r28route2 ? r28route2_cpu_pred(fn, cfg, key) : 0;
      r36fm_note();
      r36tf_before();   // (round 36 part L5, patch 0176)
      p = r27->begin(key, r28_now, false, true, r28_pred);
      if (r28route2) {   // (round 28 part V: the meter, the trial's bound; a plan's or an ended trial's policy)
        r38rk_unit(r38rk::threads(cfg.grid.data(), cfg.block.data()), name);   // (round 38 part T, patch 0230)
        r28route2_unit(r28_now, r28_pred, key);   // (the key: round 38 part U)
        if (r38rk_take_left() || r27->is_fixed()) p = r27->policy();   // (patch 0230: also at the unit that gave a lent record back)
      }
      if (r27->take_dirty()) r27_save();
      if (r27_log) r27_live();
      if (r27_log)
        if (r27::KeyStat* k = r27->find(key); k && k->name.empty())
          k->name = fn.name.substr(0, 60) + " g" + std::to_string(r27::log2u(uint64_t{cfg.grid[0]} * cfg.grid[1] * cfg.grid[2])) + " b" +
                    std::to_string(cfg.block[0] * cfg.block[1] * cfg.block[2]);
      // A launch whose checks were left to the simulator (keeps_at_once) stays on the CPU side unless the rules that made that promise decide it.
      if (r27_kao && p != r27::kDefault) p = r27::kCpu;
    }
    r27_kao = false;
    p = r38br_route(p);   // (round 38 part A, patch 0217)
    r27_apply(p);
    r38nt_route();   // (round 38 part J, patch 0227)
    if (r34gb_handed) r27_cpu_work = false;   // (round 34 part V, patch 0142: the cut replay's products follow its nodes, not the CPU window)
    if (p != r27::kCpu) return false;
    ++stats.simulated;
    if (logging()) last.kept = "route: the CPU side is cheaper (docs/route-r27.md)";
    return true;
  }
  // After a launch the card ran: queued (patch 0062), it waits for its share of the next wait.
  void r27_sent() {
    if (!r27) return;
    r36fm_note();
    if (inflight) r27->queued();
  }
  // settle()'s wait for the card's queue.
  void r27_wait(double s) {
    if (r27) r27->wait(s);
    r28route2_waited(s);
  }
  // A graph replay begins (replay_on_card): its unit. False: the CPU side runs it node by node.
  template <typename Views>
  bool r27_graph_begin(const void* exec, const Views* nodes, size_t n) {
    if (r32allback_host) return false;   // (round 32 part C: the CPU side runs it node by node)
    if (!r27 || dead) return true;
    r34gb_armed = r34gb_handed = false;
    r36rt_before_graph(exec, nodes, n);   // (round 36 part L, patch 0161: VGPU_HOST_GPU_GRAPHWHOLE)
    const double r28_now = r27_now();
    r36fm_note();
    r27::Policy p = r27->begin(r27::graph_key(exec), r28_now, false, false);
    if (r28route2) {
      r38rk_unit(uint64_t{n} << 16, 0);   // (round 38 part T, patch 0230: a graph's size, by its nodes)
      r28route2_unit(r28_now, 0);
      if (r38rk_take_left() || r27->is_fixed()) p = r27->policy();
    }
    if (r27->take_dirty()) r27_save();
    if (r27_log) r27_live();
    if (p == r27::kMix) p = r27::kDefault;
    ++r27_graph_units;
    if (r27_log)
      if (r27::KeyStat* k = r27->find(r27::graph_key(exec)); k && k->name.empty()) k->name = "(graph replay)";
    p = r38br_route(p);   // (round 38 part A, patch 0217)
    r27_graph_route = p;
    r27_apply(p);
    r38nt_route();
    r27_in_graph = true;   // (until learn_end, if it runs node by node; a card replay clears it below)
    // (round 34 part V, patch 0142) A CPU challenger's window runs this replay node by node: watched against the graph's incumbent price.
    if (r34gb_c.on && r28route2 && p == r27::kCpu && r27->exploring() && r27->incumbent() != r27::kCpu) {
      const r27::KeyStat* k = r27->find(r27::graph_key(exec));
      r34gb_ref = k && k->has(r27->incumbent()) ? k->mean(r27->incumbent()) : r27->incumbent_unit_s();
      r34gb_t0 = r28_now;
      r34gb_armed = true;
      ++r34gb_arms;
    }
    return p != r27::kCpu;
  }
  void r27_graph_card() {   // the card ran the replay as one graph launch
    r27_in_graph = false;
    r34gb_armed = r34gb_handed = false;
    r27_sent();
  }
  void r27_graph_end() {
    r27_in_graph = false;
    r34gb_armed = r34gb_handed = false;   // (round 34 part V, patch 0142)
  }

  // The cuBLAS products while the card holds the memory under the card-first policy (VGPU_HOST_GPU_ALL or the router's kCard): 0061's library call pulled the
  // whole live memory back before each call (lib_call's reset_for_simulator), 0.13 tok/s on mini-Ergo h1024 decode on the L4 against 15.98 without the
  // libraries. They go to 0060's held product (gemm_card_held) instead, and the cuBLASLt calls to the host, which pulls only what they read.
  bool r27_libs_step_aside(MemoryManager& mem) {
    if (!r27::held_product_first(all_on, dead, mem.card_resident_count().load(std::memory_order_relaxed))) return false;
    if (r28torchk_stay()) return false;   // (round 28 part X, patch 0080: the call stays on the card's library, settled by its operands)
    ++r27_held_libs;
    return true;
  }

  // VGPU_HOST_GPU_ROUTE_LOG: each window as it ends (a server such as Ollama's runner is killed, and never prints the summary).
  uint64_t r39_moved = 0;   // (round 39 part G, patch 0247: of SideChanges::moved, already counted as the rent of a first run)
  size_t r27_said = 0;
  void r27_live() {
    const auto& w = r27->windows_log();
    for (; r27_said < w.size(); ++r27_said)
      std::fprintf(stderr, "host_gpu_route_live: %s end=%c t=%.4f..%.4f units=%u recorded=%u excess_ms=%.3f now=%s spent_s=%.6f\n", r27::policy_name(w[r27_said].policy),
                   w[r27_said].end, w[r27_said].t0, w[r27_said].t1, w[r27_said].units, w[r27_said].recorded, w[r27_said].excess * 1e3, r27::policy_name(r27->policy()), r27->spent());
  }
  void r27_summary() {
    if (!r27) return;
    r38nt_route();   // (a program of few long launches)
    r27->finish(r27_now());
    r27_save();   // (the incumbent at the end: the next run's start)
    const r27::Router& r = *r27;
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    std::fprintf(stderr,
                 "host_gpu_route: on=1 policy=%s units=%llu windows=%u switches=%llu aborts=%llu explored_units=%llu score_default=%.3f score_card=%.3f score_cpu=%.3f score_mix=%.3f "
                 "default_units=%llu card_units=%llu cpu_units=%llu graph_units=%llu held_libs=%llu keys=%zu spent_s=%.6f postponed=%llu\n",
                 r27::policy_name(r.incumbent()), ull(r.units()), r.windows(), ull(r.switches()), ull(r.aborts()), ull(r.explored_units()), r.score(0), r.score(1),
                 r.score(2), r.score(3), ull(r27_default_units), ull(r27_card_units), ull(r27_cpu_units), ull(r27_graph_units), ull(r27_held_libs), r.table().size(), r.spent(), ull(r.postponed()));
    std::fprintf(stderr, "host_gpu_route_table: on=%d learned=%d runs=%u gate=%s gate_us=%.2f sig_unit_ms=%.3f saves=%llu key=%016llx late_key=%d\n", r27_table_on ? 1 : 0,
                 r.has_learned() ? 1 : 0, r.record().runs, r27::policy_name(static_cast<r27::Policy>(r.gate_policy())), r.gate_seconds() * 1e6,
                 r.signature_unit_s() * 1e3, ull(r27_saves), ull(r27_sig), r27_late_key ? 1 : 0);
    if (r34gb_c.on || r34gb_arms)   // (round 34 part V, patch 0142)
      std::fprintf(stderr, "host_gpu_graphbound: on=%d ratio=%.2f floor_s=%.3f armed=%llu cut=%llu cut_after_s=%.6f\n", r34gb_c.on ? 1 : 0, r34gb_c.ratio, r34gb_c.floor_s,
                   ull(r34gb_arms), ull(r34gb_cuts), r34gb_cut_s);
    if (r35gp_on || r35gp_cuts) std::fprintf(stderr, "host_gpu_graphpred: on=%d cuts=%llu unbounded=%llu\n", r35gp_on ? 1 : 0, ull(r35gp_cuts), ull(r35gp_unbounded));   // (round 35 part D, patch 0148)
    if (r.config().rent_s > 0) {   // (round 39 part G)
      const auto& w = r.rent_said();
      std::fprintf(stderr, "host_gpu_route_rent: on=1 rent_s=%.3f acted=%d won=%d end=%c at_unit=%llu at_s=%.3f paid_s=%.3f excess_s=%.6f\n", r.config().rent_s, w.acted ? 1 : 0, w.won ? 1 : 0, w.end,
                   static_cast<unsigned long long>(w.unit), w.t, w.paid_s, w.excess_s);
    }
    if (r.config().gate_bound) std::fprintf(stderr, "host_gpu_route_gatebound: on=1 cut=%d gate=%s\n", r.gate_cut() ? 1 : 0, r27::policy_name(r.gate_policy()));   // (round 29 part A)
    r28route2_summary();
    if (!r27_log) return;
    std::fprintf(stderr, "host_gpu_route_loads: unsampled=%llu loads_s=%.6f load_windows=%llu\n", ull(r.unsampled()), r36fm_loads_s, ull(r.load_windows()));   // (round 36 part Y7)
    for (const r27::WindowRec& w : r.windows_log())
      std::fprintf(stderr, "host_gpu_route_window: %s end=%c t=%.4f..%.4f units=%u recorded=%u excess_ms=%.3f loads_ms=%.3f\n", r27::policy_name(w.policy), w.end, w.t0, w.t1, w.units,
                   w.recorded, w.excess * 1e3, w.loads * 1e3);
    std::vector<const r27::KeyStat*> ks;
    for (const auto& [key, k] : r.table()) ks.push_back(&k);
    std::sort(ks.begin(), ks.end(), [](const r27::KeyStat* a, const r27::KeyStat* b) { return a->n > b->n; });
    std::fprintf(stderr, "host_gpu_route_key: units route launches(default/card/cpu) us_per_unit(default/card/cpu/mix) name\n");
    for (size_t i = 0; i < ks.size() && i < 80; ++i) {
      const r27::KeyStat& k = *ks[i];
      std::fprintf(stderr, "host_gpu_route_key: %llu %s %llu/%llu/%llu %.1f/%.1f/%.1f/%.1f %s\n", ull(k.n), r27::policy_name(r.incumbent() == r27::kMix ? static_cast<int>(k.mix_route) : static_cast<int>(r.incumbent())),
                   ull(k.launches[0]), ull(k.launches[1]), ull(k.launches[2]), k.mean(0) * 1e6, k.mean(1) * 1e6, k.mean(2) * 1e6, k.mean(3) * 1e6, k.name.c_str());
    }
  }
