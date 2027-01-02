  // ---- round 28 part V (patch 0078, docs/route2-r28.md): the router's shortfalls (vgpu/host_gpu_r28_route2.hpp), VGPU_HOST_GPU_ROUTE2=1 ---------------
  //
  // Included from host_gpu_r27_route_members.inc (inside Runtime::Impl). On only with 0067's router (r27 made) and the switch; with it off no member
  // below does anything and 0067 runs as before. The logic is r28route2::Session's (unit tested); here are the clocks, the table's file and the
  // hooks. mu held by the callers, as for the r27 members.
#include "host_gpu_r29_router3_members.inc"   // (round 29 part A, patch 0091, docs/router3-r29.md: VGPU_HOST_GPU_ROUTE3)
#include "host_gpu_r30_router_members.inc"    // (round 30 part G, patch 0106, docs/router-r30.md: VGPU_HOST_GPU_ROUTE3_ASFIXED)
#include "host_gpu_r35_coldroute_members.inc"  // (round 35 part A, patch 0145, docs/coldroute-r35.md: VGPU_HOST_GPU_COLDROUTE)
  std::unique_ptr<r28route2::Session> r28route2;
#include "host_gpu_r38_routekey_members.inc"     // (round 38 part T, patch 0230, docs/routekey-r38.md: VGPU_HOST_GPU_ROUTEKEY)
#include "host_gpu_r36_torchfirst_members.inc"   // (round 36 part L5, patch 0176, docs/torchfirst-r36.md)
#include "host_gpu_r38_histroute_members.inc"    // (round 38 part U, patch 0236, docs/trial-r38.md: VGPU_HOST_GPU_HISTROUTE)
  r28route2::Config2 r28route2_cfg;
  const bool r38rf_on = r38rf::on();   // (round 38 part T, patch 0231, docs/routefile-r38.md: the table read and written by the record)
  double r28route2_wait_s = 0;       // seconds waited for the card's queue (settle), in total
  double r28route2_wall0 = -1;       // the process's wall time at r27_t0, seconds; < 0 unknown
  uint64_t r28route2_saves = 0, r28route2_lib_fixed_calls = 0, r28route2_lib_direct = 0;
  struct R28Route2Pred {
    double s = 0;
    uint32_t left = 0;
  };
  std::unordered_map<uint64_t, R28Route2Pred> r28route2_preds;

  static double r28route2_clock(clockid_t id) {
    timespec ts{};
    return ::clock_gettime(id, &ts) == 0 ? static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9 : -1;
  }
  // The process's wall time so far (from its start as the kernel recorded it), or < 0.
  double r28route2_wall() const { return r28route2_wall0 < 0 ? -1 : r28route2_wall0 + r27_now(); }
  // The card's one-time loads so far: the wait for the driver's start, the module loads, the libraries' load.
  double r28route2_onetime() const { return ks.start_wait_s + ks.gemm_load_s + ks.mod_load_s + lks.load_s + r38wb_once_s + r29r3_first_push_s; }   // (route3: and the first pushes)
  std::string r28route2_path() const { return r27_table_path() + (r29r3_on ? "3" : "2"); }   // (<hex>.route2, beside 0067's <hex>.route; route3: <hex>.route3)

  // (round 37 part I, patch 0211) A record with policies set aside for memory: whether that is over. Said, unless quiet.
  bool r37stop_over(const r28route2::Record2& r) {
    if (!r28route2::memory_marks(r)) return false;
    uint64_t room = 0;
    const bool over = backing::shortage_over({r.mem_got, r.mem_settings, r.mem_limited != 0}, &room);
    if (over && !quiet())
      std::fprintf(stderr, "host_gpu: route: an earlier run of this program ran out of host memory with %.1f GiB; there is room for %.1f GiB now, or the limits changed: the CPU side may be tried again\n",
                   r.mem_got / 1073741824.0, room / 1073741824.0);
    return over;
  }

  // From r27_init, once the router is made and the program's key read: the switch, the tuning, the record and the run's plan. `setting`:
  // r27::route_setting's answer.
  void r28route2_init(int setting) {
    if (!r27 || !(r28route2::switch_on(std::getenv("VGPU_HOST_GPU_ROUTE2")) || r29r3_env_on())) return;
    r29r3_init();
    const auto num = [](const char* name, double* v) {
      if (const char* s = std::getenv(name); s && *s) {
        char* end = nullptr;
        const double d = std::strtod(s, &end);
        if (end != s && d >= 0) *v = d;
      }
    };
    double fix_calls = r28route2_cfg.lib_fix_calls, warm_calls = r28route2_cfg.lib_warm_calls;
    num("VGPU_HOST_GPU_ROUTE2_TRIAL_SHARE", &r28route2_cfg.trial_share);
    num("VGPU_HOST_GPU_ROUTE2_TRIAL_RATIO", &r28route2_cfg.trial_ratio);
    num("VGPU_HOST_GPU_ROUTE2_TRIAL_HARD", &r28route2_cfg.trial_hard);
    num("VGPU_HOST_GPU_ROUTE2_TRIAL_ONETIME", &r28route2_cfg.trial_onetime);
    num("VGPU_HOST_GPU_ROUTE2_TRIAL_FLOOR_S", &r28route2_cfg.trial_floor_s);
    num("VGPU_HOST_GPU_ROUTE2_TRIAL_PACE", &r28route2_cfg.trial_pace);
    num("VGPU_HOST_GPU_ROUTE2_MARGIN", &r28route2_cfg.margin);
    num("VGPU_HOST_GPU_ROUTE2_IDLE_S", &r28route2_cfg.idle_min_s);
    num("VGPU_HOST_GPU_ROUTE2_LIB_CALLS", &fix_calls);
    num("VGPU_HOST_GPU_ROUTE2_WARM_CALLS", &warm_calls);
    r28route2_cfg.lib_fix_calls = static_cast<uint32_t>(std::max(1.0, fix_calls));
    r28route2_cfg.lib_warm_calls = std::getenv("VGPU_HOST_GPU_ROUTE2_WARM_CALLS") ? static_cast<int>(std::max(0.0, warm_calls)) : -1;
    if (r29r3_on) {
      r28route2_cfg.route3 = true;
      r28route2_cfg.back_to_card = r39rt::cardopen([](const char* n) -> const char* { return std::getenv(n); });   // (round 39 part G, patch 0254)
      num("VGPU_HOST_GPU_ROUTE3_SKIP_RATIO", &r28route2_cfg.skip_ratio);
      num("VGPU_HOST_GPU_ROUTE3_RETRY_RATIO", &r28route2_cfg.retry_ratio);
      num("VGPU_HOST_GPU_ROUTE3_LOAD_SHARE", &r28route2_cfg.load_share);
      num("VGPU_HOST_GPU_ROUTE3_LOAD_PEAK", &r28route2_cfg.load_peak);
      num("VGPU_HOST_GPU_ROUTE3_ELIG_SHARE", &r28route2_cfg.elig_share);
      num("VGPU_HOST_GPU_ROUTE3_AGAIN_MIN_FRAC", &r28route2_cfg.again_min_frac);
      num("VGPU_HOST_GPU_ROUTE3_CARDBACK", &r28route2_cfg.cardback_ratio);   // (round 37 part K, patch 0205)
      num("VGPU_HOST_GPU_ROUTE3_CARDBACK_FLOOR_S", &r28route2_cfg.cardback_floor_s);
      r28route2_cfg.trial_tail = r38tr::on([](const char* n) -> const char* { return std::getenv(n); });   // (round 38 part U, patch 0232)
      r30rt_init();   // (round 30 part G, patch 0106: VGPU_HOST_GPU_ROUTE3_ASFIXED; after the ratios: it reads retry_ratio)
      r28route2_cfg.end_cost = r36cv::rule(want_sm).endcost;   // (round 36 part B4, VGPU_HOST_GPU_ROUTE_ENDCOST; patch 0182: with the cut under CUTVER)
      r28route2_cfg.first_use = r37fu::on(r36rt_getenv);   // (round 37 part C, patch 0198)
      r28route2_cfg.server = r38sb::switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_ROUTE_SERVER"));   // (round 38 part S, patch 0229)
      if (r35cr_on()) r28route2_cfg.card_loose_ratio = r35cr::kCardLooseRatio;   // (round 35 part A, patch 0145)
      num("VGPU_HOST_GPU_COLDROUTE_CARD_RATIO", &r28route2_cfg.card_loose_ratio);
      r28route2_cfg.lengths = r38rk::on();   // (round 38 part T, patch 0230)
    }
    r28route2 = std::make_unique<r28route2::Session>(r28route2_cfg, r27.get(), setting >= 0);
    r28route2->watch_stops(&backing::refusals(), &kernel_faults());   // (round 37 part I, patch 0211)
    // The process's start: /proc/self/stat's start time (clock ticks since boot) against the boot clock now.
    if (FILE* f = std::fopen("/proc/self/stat", "rb")) {
      char buf[2048] = {};
      const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
      std::fclose(f);
      const double ticks = r28route2::process_start_ticks(std::string(buf, n)), boot = r28route2_clock(CLOCK_BOOTTIME);
      const long hz = ::sysconf(_SC_CLK_TCK);
      if (ticks >= 0 && boot >= 0 && hz > 0) r28route2_wall0 = std::max(0.0, boot - ticks / static_cast<double>(hz) - r27_now());
    }
    r38rk_init();   // (round 38 part T, patch 0230)
    if (r27_table_on && r27_table_read) {
      r38rf::File t(r28route2_path(), r29r3_on, r38rf_on);   // (round 38 part T, patch 0231)
      if (const r28route2::Record2* it = t.find(r27_sig)) {
        r28route2->set_defer(r36ar_defer());   // (round 36 part Q, patch 0152)
        r28route2->take(*it, std::getenv("VGPU_HOST_GPU_ROUTE2_RETRY") && std::string(std::getenv("VGPU_HOST_GPU_ROUTE2_RETRY")) == "1", r37stop_over(*it));
        r38rk_look(t, r27_files, true);
      } else {
        r38rk_look(t, r27_files, false);   // (round 38 part T, patch 0230: another run of the program with other arguments)
      }
    }
    r36tf_init();   // (round 36 part L5, patch 0176: VGPU_HOST_GPU_TORCHFIRST)
    // A program whose data files (a server's model) are opened after the runtime started: its key, and its record, at the signature's units.
    r27->on_signature = [this](uint64_t, double) { r28route2_late("late_key"); };
  }
  // The program's key from the data files it holds now, and its record (from on_signature at the signature's units; with ASFIXED also at units 1, 2,
  // 4, ..., 32, r30rt_unit). True when the files were seen (the key is then this run's).
  bool r28route2_late(const char* why) {
    if (!r27_table_on || r28route2->has_record() || r27_init_files || r30rt_keyed) return false;
    const auto files = r27::data_files();
    if (files.empty()) return false;
    if (r30rt_probe) r30rt_keyed = true;   // (round 30 part G: the first probe that sees them names the program, in every run alike)
    const uint64_t late = r27::program_key(r27_cmdline, files);
    if (late == r27_sig) return true;
    r27_sig = late;
    r27_late_key = true;
    r38rf::File t(r28route2_path(), r29r3_on, r38rf_on);   // (round 38 part T, patch 0231)
    if (const r28route2::Record2* it = t.find(r27_sig)) {
      r28route2->set_defer(r36ar_defer());   // (round 36 part Q, patch 0152)
      r28route2->take(*it, std::getenv("VGPU_HOST_GPU_ROUTE2_RETRY") && std::string(std::getenv("VGPU_HOST_GPU_ROUTE2_RETRY")) == "1", r37stop_over(*it));
      r38rk_look(t, files, true);
    } else {
      r38rk_look(t, files, false);   // (round 38 part T, patch 0230)
    }
    r30rt_live(why);
    return true;
  }

  // Runtime::prestart (patch 0078's hunk): true when this run's plan (a choice, a trial or a steady run) is the host alone.
  bool r28route2_no_prestart() const { return r28route2 && r28route2::skips_prestart(r28route2->the_plan()); }

  // What a unit of `fn` would cost on the CPU side, seconds; 0 when not known. The simulator's own measurement of the kernel when it has run it
  // (host paths included), else, for a kernel no host path knows, its instructions at the simulator's static rate over the host's threads (one pass
  // over the code: a loop costs more). Asked only while the answer is used (Session::wants_prediction), and worked out once in 64 units of a key.
  double r28route2_cpu_pred(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, uint64_t key) {
    if (!r28route2->wants_prediction()) return 0;
    R28Route2Pred& p = r28route2_preds[key];
    if (p.left) {
      --p.left;
      return p.s;
    }
    p.left = 63;
    const uint64_t blocks = uint64_t{cfg.grid[0]} * cfg.grid[1] * cfg.grid[2];
    if (const auto s = sim_times.peek(fn.name, blocks)) return p.s = *s;
    p.s = 0;
    uint64_t instrs = 0;
    if (!fn.sass) {
      const auto mk = std::make_pair(module_key(fn), fn.name);
      auto it = ptxk_known.find(mk);
      if (it == ptxk_known.end()) it = ptxk_known.emplace(mk, exec::ptx_host_kernel_known(fn)).first;
      if (it->second) return 0;
      instrs = fn.body.size();
    } else {
      if (fp4_kernel_is_candidate(fn)) return 0;
      const SimShape sh = sim_shape(fn);
      instrs = sh.known ? sh.instrs : 0;
    }
    const double s = static_sim_seconds(blocks, cfg.block[0] * cfg.block[1] * cfg.block[2], instrs, costs) / std::max(1u, std::thread::hardware_concurrency());
    return p.s = s >= 1e-4 ? s : 0;
  }

  // A unit began at `t` (after r27->begin): the meter, the trial's bound, a save at each checkpoint (a server is killed, it never exits).
  std::unordered_map<uint64_t, unsigned> r38tr_uses;   // (round 38 part U, patch 0232) a trial's launches of each kernel, up to r38tr::kFreshUses
  void r28route2_unit(double t, double pred, uint64_t key = 0) {
    if (key && r28route2_cfg.trial_tail && r28route2->the_plan().kind == r28route2::Plan::Trial && !r28route2->ended())
      if (unsigned& n = r38tr_uses[key]; n < r38tr::kFreshUses) ++n, r28route2->meter_mut().note_fresh();
    r30rt_unit();
    r35cr_tick();   // (round 35 part A, patch 0145: the driver finalizations so far, to the meter)
    const double cpu = r28route2->wants_cpu(t) ? r28route2_clock(CLOCK_PROCESS_CPUTIME_ID) : -1;
    const bool ended = r28route2->unit(t, cpu, r28route2_wait_s, r28route2_onetime(), r28route2_wall(), pred);
    r29r3_after_unit();
    if (ended) r28route2_ended();
    if (ended || r28route2->take_checkpoint()) r28route2_save(-1);
  }
  void r28route2_ended() {
    if (!logging()) return;
    const r28route2::Plan& pl = r28route2->the_plan();
    const int back = r29r3_on ? r28route2::r3::back_policy(pl, r28route2->record(), r28route2_cfg) : pl.ref;
    std::fprintf(stderr, "host_gpu: route2: the %s trial ends at unit %llu, %.3f s behind %s: the rest of the run is %s's\n", r27::policy_name(pl.policy),
                 static_cast<unsigned long long>(r28route2->ended_at()), r28route2->ended_by(), pl.ref == r28route2::kColdRef ? "the cold run" : r27::policy_name(pl.ref), r27::policy_name(back));
  }
  // From the launch path (host_gpu.cpp), a kernel refused for its code: the card policy is ruled out for the program (Session::refused).
  void r28route2_refused(const std::string& name) {
    if (!r28route2 || !r27 || r28route2->saw_refusal()) return;   // (round 36, patch 0168: r28torchk_lib drops the router at the card's first library call; the session points to it)
    const bool left = r28route2->refused();
    if (logging()) {
      if (r29r3_on) std::fprintf(stderr, "host_gpu: route3: %s is refused by turbo: the card policy is priced with its side changes\n", name.c_str());
      else std::fprintf(stderr, "host_gpu: route2: %s is refused by turbo: the card policy is ruled out for this program%s\n", name.c_str(), left ? ", and this run leaves it" : "");
    }
    r28route2_save(-1);
  }
  void r28route2_waited(double s) {
    if (r28route2 && s > 0) r28route2_wait_s += s;
  }

  // The record on disk, merged with this run. `exit_wall`: the whole wall time when the program is exiting, else < 0.
  void r28route2_save(double exit_wall) {
    if (!r28route2 || !r27 || !r27_table_on || !r27_table_read || r38br_ever) return;   // (round 38 part A, patch 0217: a program larger than the card ran under no policy)
    if (r38rk_moved) return r38rk_note();   // (round 38 part T, patch 0230: a run on another variant's record from its middle on)
    const std::string path = r28route2_path();
    r38rf::File t(path, r29r3_on, r38rf_on);   // (round 38 part T, patch 0231) (another run may have written since: its records are kept)
    r29r3_before_save();
    r35cr_before_save(exit_wall);   // (round 35 part A, patch 0145: a run that waited on held work is not its policy's sample)
    if (r28route2_cfg.end_cost) r28route2->set_start_s(r36rt_start_s());   // (round 36 part B4)
    r28route2->see_stops();
    if (r28route2->stopped_by_memory()) {
      const backing::Shortage m = backing::last_shortage();
      r28route2->set_shortage(m.got, m.settings, m.limited);
    }
    if (r38sp::sw().on) r39sg_found.before(r27_sig, t.find(r27_sig));   // (round 39 part b, patch 0242: put back if the split takes over)
    r28route2::Record2& own = t.edit(r27_sig);
    r28route2->store(own, exit_wall);
    if (own.runs == 0) t.erase(r27_sig);   // (round 37 part I, patch 0211: the program's first run, and a kernel of it faulted)
    if (t.write(r27_dir)) ++r28route2_saves;
    r38rk_note();   // (round 38 part T, patch 0230)
    r30rt_live("save");
  }
  // (round 30 part G, docs/router-r30.md) VGPU_HOST_GPU_ROUTE_LOG: at each save (a server's runner is killed and never prints the summary), where the
  // run's time outside the plan's policy goes: the driver's start (waits, calls around it), the library's new shapes (old way, or straight to the
  // library: a synchronous kernel load), the first pushes, the key found late.
  void r30rt_live(const char* why) {
    if (!r27_log || !r28route2) return;
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    const r28route2::Session& s = *r28route2;
    std::fprintf(stderr, "host_gpu_route2_live: why=%s t=%.4f units=%llu plan=%s policy=%s record=%d late_key=%d key=%016llx start_wait_s=%.4f start_host=%llu start_old=%llu "
                 "start_planned=%d warm_calls=%llu lib_direct=%llu lib_fixed=%llu lib_card=%llu lib_host=%llu lib_kernel_s=%.4f lib_load_s=%.4f mod_load_s=%.4f first_push_s=%.4f pushed_mib=%.1f sides=%llu\n",
                 why, r27_now(), ull(s.meter().units()), r28route2::plan_name(s.the_plan().kind), r27::policy_name(s.policy()), s.has_record() ? 1 : 0, r27_late_key ? 1 : 0, ull(r27_sig),
                 ks.start_wait_s, ull(lks.start_host), ull(lks.start_old), s.lib.start_planned() ? 1 : 0, ull(lks.warm_calls), ull(r28route2_lib_direct), ull(r28route2_lib_fixed_calls),
                 ull(lks.card[0] + lks.card[1]), ull(lks.cost[0] + lks.cost[1]), lks.kernel_s, lks.load_s, ks.mod_load_s, r29r3_first_push_s, stats.pushed_bytes / 1048576.0, ull(side.changes));
  }

  // ---- the library products (host_gpu_r26_libs_members.inc lib_call) ----
  static uint32_t r28route2_cell(const LibCall& c) { return r28route2::lib_cell_id(c.path, RateBook::rows_class(c.rows), RateBook::bucket(c.work)); }
  // The fixed route of the call's cell: 0 host, 1 card, -1 not fixed (the measured rule decides, and r28route2_lib_note is told).
  // Before a library call is routed (host_gpu_r26_libs.inc, whatever the policy: the CPU side's calls never reach lib_call): the trial's bound by
  // the wall time, for a program of library calls and no launches (measured: a cpu trial of lib-gemm_bf16_256 ran 15.3 s against 0.75 s).
  void r28route2_lib_check() {
    r38nt_route();   // (round 38 part J, patch 0227)
    if (!r28route2 || !r27 || !r28route2->check(r28route2_wall())) return;
    r27_apply(r27->policy());
    r28route2_ended();
    r28route2_save(-1);
  }
  // The calls that go around the driver while it starts (lib_call). Without a record: those that find it still starting (`up` false), counted for
  // the record. With one: the record's count, whatever the driver's state (a call past the count waits for the driver).
  bool r28route2_lib_planned() const { return r28route2 && r28route2->lib.start_planned(); }
  bool r28route2_lib_divert(bool up) { return r28route2 ? r28route2->lib.divert(up) : !up; }
  int r28route2_lib_pick(const LibCall& c) {
    if (!r28route2) return -1;
    const int p = r28route2->lib.pick(r28route2_cell(c));
    if (p >= 0) ++r28route2_lib_fixed_calls;
    return p;
  }
  void r28route2_lib_note(const LibCall& c, bool rule_host) {
    if (!r28route2 || c.path < 0 || c.path >= kRatePaths) return;
    const RateCell& rc = lib_rates.cell(static_cast<RatePath>(c.path), c.rows, c.work);
    r28route2->lib.note(r28route2_cell(c), rc.card.n, rc.host.n, rc.card.estimate(), rc.host.estimate(), lib_rates.margin, r28route2_cfg.lib_fix_calls, rule_host);
  }
  // A call of a shape the library has not run yet. True: the old way (as before the switch: every call while the warm-up thread runs). False: this
  // call goes to the library now, the shape's first `lib_warm_calls` calls having gone the old way.
  bool r28route2_lib_old_way(uint64_t shape, bool seen) {
    if (!r28route2) return !seen;
    if (r28route2->lib.old_way(shape, seen, r28route2_cfg.lib_warm_calls)) return true;
    if (!seen) ++r28route2_lib_direct;
    return false;
  }

  // From r27_summary (the exit hook): the whole run's price, the last save, the lines.
  void r28route2_summary() {
    if (!r28route2) return;
    const double hook_wall = r28route2_wall(), wall = hook_wall < 0 ? hook_wall : hook_wall + r36rt_exit_s();   // (round 36 part L: with the driver's teardown to come)
    r28route2_save(wall);
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    const r28route2::Session& s = *r28route2;
    const r28route2::Meter& m = s.meter();
    const r28route2::Plan& pl = s.the_plan();
    std::fprintf(stderr,
                 "host_gpu_route2: on=%d plan=%s policy=%s ref=%s record=%d runs=%u pure=%d ended=%d end_unit=%llu end_by_s=%.3f wall_s=%.3f busy_s=%.6f idle_s=%.3f onetime_s=%.3f "
                 "units=%llu checkpoints=%u pred_cpu_s=%.3f pred_skips=%llu lib_cells=%zu lib_loaded=%zu lib_fixed_calls=%llu lib_direct=%llu saves=%llu refused=%d\n",
                 r29r3_on ? 3 : 1, s.user() ? "user" : r28route2::plan_name(pl.kind), r27::policy_name(s.policy()), pl.ref >= 0 ? r27::policy_name(pl.ref) : pl.ref == r28route2::kColdRef ? "cold" : "-", s.has_record() ? 1 : 0, s.record().runs,
                 s.pure() ? 1 : 0, s.ended() ? 1 : 0, ull(s.ended_at()), s.ended_by(), wall, m.busy(), m.idle(), m.onetime(), ull(m.units()), m.checkpoints(), s.predicted_cpu(),
                 ull(r27->predicted_skips()), s.lib.size(), s.lib.loaded(), ull(r28route2_lib_fixed_calls), ull(r28route2_lib_direct), ull(r28route2_saves), s.saw_refusal() ? 1 : 0);
    if (s.has_record() && !s.user()) {
      const r28route2::Record2& r = s.record();
      std::fprintf(stderr, "host_gpu_route2_record: steady=%d choice=%d pred_cpu_s=%.3f pred_base_s=%.3f", r.steady, r.choice, r.pred_cpu_s, r.pred_base_s);
      for (int p = 0; p < r28route2::kPure; ++p)
        std::fprintf(stderr, " %s:n=%u,wall=%.3f(%u),busy=%.3f,units=%llu,ended=%u,out=%u", r27::policy_name(p), r.p[p].n, r.p[p].wall_s, r.p[p].wall_n, r.p[p].busy_s, ull(r.p[p].units), r.p[p].aborted, static_cast<unsigned>(r.p[p].lost));
      std::fprintf(stderr, "\n");
    }
    if (s.stopped() && !s.user()) {   // (round 37 part I, patch 0211)
      std::fprintf(stderr, "host_gpu_route2_stopped: by=%s set_aside=%d\n", s.stopped_by_memory() ? "memory" : "fault", s.set_aside() ? 1 : 0);
      if (s.set_aside() && !quiet())
        std::fprintf(stderr, "host_gpu: route: the host had no more memory for this program's device memory (%.1f GiB): its next runs keep that on the card, until more is free or VGPU_MEMORY_* change\n",
                     backing::last_shortage().got / 1073741824.0);
    }
    r29r3_summary();
    r30rt_summary();
    r35cr_summary();
    r36rt_summary();   // (round 36 part L, patch 0161)
    if (r28route2_cfg.first_use) {   // (round 37 part C, patch 0198)
      const r28route2::Record2& r = s.record();
      std::fprintf(stderr, "host_gpu_route_firstuse: on=1 once_s=%.3f/%.3f/%.3f this_run_s=%.3f\n", r.p[0].once_s, r.p[1].once_s, r.p[2].once_s, std::max(0.0, m.onetime() - m.held()));
    }
    r38hr_summary();
    r36tf_summary();   // (round 36 part L5, patch 0176)
    r38rk_summary();   // (round 38 part T, patch 0230)
  }
