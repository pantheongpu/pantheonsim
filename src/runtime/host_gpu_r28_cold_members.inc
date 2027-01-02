  // ---- round 28 part S (patch 0075, docs/cold-r28.md): the card's PTX compiled a kernel at a time, off the launching thread -------------------------
  //
  // (vgpu/host_gpu_r28_cold.hpp has the rules and the worker.) Only with VGPU_HOST_GPU_COLD=1, in turbo mode, for a module the card is given as PTX
  // (ModuleCard::is_ptx with its own text): cubins load as before (the driver compiles nothing), and so does everything with the switch off.
  //   launch()        asks r28cold_ready after the driver has started: Wait keeps the launch in the simulator (its kernel's card module is being
  //                   compiled, or the hold is on and another one is); Failed too, with the kernel's verdict changed to an image refusal.
  //   function_for()  asks r28cold_function first: a kernel of a module handled here gets its function from its own card module.
  // A module's text is made once (the round 17 rewrite and round 27's .version, as function_for makes them), then cut to one kernel per card module
  // (VGPU_HOST_GPU_COLD_SPLIT=0: the whole module, compiled once in the background). Each card module has its own table of the rewrite
  // (kPtxCardTable); the ModuleCard's `tab` and `tab_vals` are those of the kernel now launching (r28cold_function switches them).
  // mu is held by every caller; the workers touch only the driver and their Job.
  bool r28cold_on = false;        // VGPU_HOST_GPU_COLD
  bool r28cold_split = true;      // VGPU_HOST_GPU_COLD_SPLIT
  bool r28cold_hold = false;      // VGPU_HOST_GPU_COLD_HOLD (default: on when launches never wait, VGPU_HOST_GPU_COLD_WAIT=0)
  r28cold::WaitMode r28cold_wait = r28cold::WaitMode::Always;   // VGPU_HOST_GPU_COLD_WAIT (0, 1 or auto; default 1)
  r28cold::CompileRate r28cold_rate;
  bool r28cold_log = false;       // VGPU_HOST_GPU_COLD_LOG: a host_gpu_cold_live line as each compile ends (a server's runner is killed before any summary)
  unsigned r28cold_threads = 1;   // VGPU_HOST_GPU_COLD_THREADS (the driver compiles one module at a time: more workers gain nothing, docs/cold-r28.md)
  struct R28ColdSub {
    std::shared_ptr<r28cold::Job> job;
    int state = 0;                    // 0: compiling, 1: on the card, 2: the driver refused it
    CUmodule mod = nullptr;
    CUfunction fn = nullptr;          // (a kernel's own module: its function)
    CUdeviceptr tab = 0;
    std::vector<uint64_t> tab_vals;   // (while the sub is not the module's active one)
    bool guess = false;               // (round 36 part R6, patch 0181: compiled ahead, not launched yet)
    bool kept = false;                // (round 38 part Z, patch 0235: ... because the program's record names it)
    size_t bytes = 0;                 // of the kernel's definition (the whole text for a whole module): CompileRate's measure
  };
  struct R28ColdMod {
    int kind = 0;                     // 0: not looked at, 1: handled here, 2: function_for's
    bool split = false, rewritten = false, table = false, record = false, counted = false, plain = false;
    std::string text;                 // what the card would be given for the whole module
    std::vector<r28cold::PtxFn> fns;
    size_t relocated = 0, sites = 0;
    std::map<std::string, R28ColdSub> subs;   // by kernel; "": the whole module
    R28ColdSub* active = nullptr;
    bool r38_kept = false;            // (round 38 part Z, patch 0235: the record's kernels were asked for)
    std::map<std::string, CUfunction> whole_fns;
    std::weak_ptr<const std::string> r39_own;   // (round 39 part a, patch 0257: the module's own text, while the trial's is being made from it)
  };
  std::map<const void*, R28ColdMod> r28cold_mods;
  std::unique_ptr<r28cold::Compiler> r28cold_q;
  struct R28ColdStats {
    uint64_t modules = 0, split_modules = 0, unsafe_modules = 0, kernels = 0, compiles = 0, ready = 0, failed = 0, whole_fallback = 0, kept = 0, held = 0, waited = 0;
    double compile_s = 0, wait_s = 0, first_ready_s = -1, last_ready_s = -1, text_s = 0;
  } r28cold_st;
  std::chrono::steady_clock::time_point r28cold_t0{};

  void r28cold_init() {
    r28cold_on = mode == Mode::Turbo && r28cold::env_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_COLD"), false);
    r28cold_split = r28cold::env_on(std::getenv("VGPU_HOST_GPU_COLD_SPLIT"), true);
    r28cold_wait = r28cold::wait_mode(std::getenv("VGPU_HOST_GPU_COLD_WAIT"));
    r28cold_hold = r28cold::env_on(std::getenv("VGPU_HOST_GPU_COLD_HOLD"), r28cold_wait == r28cold::WaitMode::Never);
    r28cold_log = r28cold::env_on(std::getenv("VGPU_HOST_GPU_COLD_LOG"), false);
    r28cold_threads = r28cold::env_count(std::getenv("VGPU_HOST_GPU_COLD_THREADS"), 1, 1, 16);
  }

  // The module of `fn` if it is compiled here (its text made on the first call), else null.
  R28ColdMod* r28cold_module(const ptx::EntryFn& fn, const void* key) {
    R28ColdMod& cm = r28cold_mods[key];
    if (cm.kind) return cm.kind == 1 ? &cm : nullptr;
    cm.kind = 2;
    r36nl::Span r36_s("card_text", &fn.name);   // (round 36 part R6, patch 0181)
    if (modules.count(key)) return nullptr;   // (loaded before the switch could act)
    ModuleCard& mc = module_card(fn);
    if (mc.load_failed || !mc.refuse.empty() || !mc.is_ptx || !mc.use_own || mc.patched) return nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    std::string text;
    r38fr::Cut cut;   // (round 38 part Z, patch 0235: the text's cut, when a worker made both)
    if (ptxcard_on && mc.pc.ok) {   // (round 17: the variables at the simulator's addresses, the stores recorded; function_for's rewrite)
      const bool record = r39tm_record(mc.own);   // (round 38 part S, patch 0229)
      cm.plain = r38sb_plain;
      PtxCardText ct = r38sb_rewrite(mc.own, record, cm.plain, &cut);   // (round 38 part S, patch 0237; the cut: patch 0235)
      if (ct.ok) {
        cm.rewritten = true;
        cm.table = ct.table;
        cm.record = record;
        cm.relocated = ct.relocated;
        cm.sites = ct.recorded;
        text = std::move(ct.text);
        if (const char* dir = std::getenv("VGPU_HOST_GPU_PTX_DUMP"); dir && *dir) dump_ptx(dir, text, "card");
      } else if (!mc.pc.globals.empty()) {
        return nullptr;   // (function_for refuses the module: its variables cannot be read at the simulator's addresses)
      }
    }
    if (!cm.rewritten) text = mc.own;
    bool lowered = false;   // (round 27: a .version newer than the driver takes)
    const int drv = r27_driver_version();
    text = r27_lower_ptx_version(text, r27_driver_ptx_isa(drv), &lowered);
    if (lowered) {
      ++jit_stats.lowered;
      if (logging()) std::fprintf(stderr, "host_gpu: the card's PTX .version lowered to the driver's (%d.%d)\n", r27_driver_ptx_isa(drv) / 10, r27_driver_ptx_isa(drv) % 10);
    }
    // (one card module per kernel only when no two kernels can talk through a variable the driver would copy: r28cold::split_safe)
    std::string unsafe;
    const bool cut_ahead = cut.made && cm.rewritten && !lowered;   // (round 38 part Z, patch 0235)
    if (cut_ahead) cm.fns = std::move(cut.fns), ++r38fr_st.cuts;
    r28cold::ModuleFacts facts = cut.facts;   // (one pass over the text for the functions and for what its variables allow)
    cm.split = r28cold_split && (cut_ahead ? cut.ok : r28cold::list_functions(text, &cm.fns, &facts)) && r28cold::split_safe_facts(facts, cm.rewritten, &unsafe) && r28cold::entries(cm.fns) != 0;
    if (r28cold_split && !unsafe.empty()) {
      ++r28cold_st.unsafe_modules;
      if (logging()) std::fprintf(stderr, "host_gpu: the card's %s is compiled whole: %s\n", mc.what.c_str(), unsafe.c_str());
    }
    cm.text = std::move(text);
    cm.kind = 1;
    ++r28cold_st.modules;
    r28cold_st.split_modules += cm.split;
    r28cold_st.text_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!r28cold_q) {
      r28cold_t0 = std::chrono::steady_clock::now();
      r28cold_q = std::make_unique<r28cold::Compiler>(
          r28cold_threads,
          [this](const std::string& t, void** m) {
            CUmodule mod = nullptr;
            const CUresult r = api.cuModuleLoadData(&mod, t.c_str());
            *m = mod;
            return static_cast<int>(r);
          },
          [this] {
            t_internal = true;
            r26_thread_enter();   // (round 26: the driver's namespace's C library on this thread)
            api.cuCtxSetCurrent(ctx);
          },
          r28cold::env_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_CARDKEEP_QUIET"), false));   // (round 39 part d, patch 0244)
    }
    return &cm;
  }
  R28ColdSub* r28cold_sub(R28ColdMod& cm, const std::string& kernel) {
    if (const auto it = cm.subs.find(kernel); it != cm.subs.end()) return &it->second;
    if (!cm.split)
      if (const auto it = cm.subs.find(std::string()); it != cm.subs.end()) return &it->second;
    return nullptr;
  }

  // A compile that ended: the card module's table found, the counts of function_for kept. False: the module (or, when it was one kernel's, that
  // attempt) failed; `again` says the kernel has another try coming (the whole module).
  bool r28cold_finish(const ptx::EntryFn& fn, const void* key, R28ColdMod& cm, R28ColdSub& sub, bool whole, bool* again) {
    r36nl::Span r36_s("card_finish", &fn.name);   // (round 36 part R6, patch 0181)
    ModuleCard& mc = module_card(fn);
    const r28cold::Job& j = *sub.job;
    r28cold_st.compile_s += j.compile_s;
    jit_stats.jit_s += j.compile_s;
    if (j.state.load(std::memory_order_acquire) == r28cold::Job::kDone) r28cold_rate.note(sub.bytes, j.compile_s);
    CUresult load_r = j.state.load(std::memory_order_acquire) == r28cold::Job::kDone ? CUresult{0} : j.rc ? static_cast<CUresult>(j.rc) : CUresult{999};
    const CUmodule mod = static_cast<CUmodule>(j.module);
    if (!load_r && cm.rewritten && cm.table) {
      size_t tab_bytes = 0;
      if (api.cuModuleGetGlobal(&sub.tab, &tab_bytes, mod, kPtxCardTable) || tab_bytes != 8 * (1 + mc.pc.globals.size())) {
        sub.tab = 0;
        load_r = CUresult{998};
      }
    }
    if (!load_r && !whole && api.cuModuleGetFunction(&sub.fn, mod, fn.name.c_str())) load_r = CUresult{997};
    if (load_r) {
      ++r28cold_st.failed;
      if (logging() || !quiet())
        std::fprintf(stderr, "host_gpu: cuModuleLoadData failed (%d) for the card's %s%s%s\n", load_r, mc.what.c_str(), whole ? "" : ", kernel ", whole ? "" : fn.name.c_str());
      if (!whole) {   // one kernel's text did not load: the whole module is tried, as without the split
        cm.split = false;
        ++r28cold_st.whole_fallback;
        for (auto it = cm.subs.begin(); it != cm.subs.end();) it = it->second.guess ? cm.subs.erase(it) : std::next(it);   // (round 36 part R6, patch 0181: no guess is taken from here on)
        *again = true;
        return false;
      }
      sub.state = 2;
      mc.load_failed = true;
      for (auto& [ekey, verdict] : eligible)
        if (ekey.first == key && verdict.ok) {   // (as function_for: the module's kernels stay in the simulator, counted as image refusals)
          verdict.ok = false;
          verdict.kind = Refused::Image;
          verdict.why_text = "the driver did not load the card's image";
          verdict.why = verdict.why_text.c_str();
        }
      return false;
    }
    sub.mod = mod;
    sub.state = 1;
    if (uint64_t digest = 0; !whole && r38fr::cardkeep_on() && fn.card && fn.card->fatbin && r28load::fatbin_digest(fn.card->fatbin, &digest))   // (round 38 part Z, patch 0235)
      r36nl::card_keep().used(digest, fn.name);
    if (r39ta_on && !whole) r39ta_note(fn.name, mc.own, cm);   // (round 39 part a, patch 0257)
    ++r28cold_st.ready;
    const double now_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - r28cold_t0).count();
    if (r28cold_st.first_ready_s < 0) r28cold_st.first_ready_s = now_s;
    r28cold_st.last_ready_s = now_s;
    if (cm.rewritten) {
      mc.recorded = cm.record && wmap != 0;
      sub.tab_vals.assign(sub.tab ? 1 + mc.pc.globals.size() : 0, ~0ull);
      if (!cm.counted) {
        ++pcs.modules;
        pcs.relocated += cm.relocated;
        pcs.sites += cm.sites;
      }
    }
    cm.counted = true;
    if (r28cold_log)
      std::fprintf(stderr, "host_gpu_cold_live: t=%.3f compile_s=%.3f ready_s=%.3f bytes=%zu whole=%d compiles=%llu ready=%llu kept_launches=%llu held_launches=%llu waited_launches=%llu wait_s=%.3f kernel=%s\n",
                   now_s, j.compile_s, j.ready_s, sub.bytes, whole ? 1 : 0, static_cast<unsigned long long>(r28cold_st.compiles), static_cast<unsigned long long>(r28cold_st.ready),
                   static_cast<unsigned long long>(r28cold_st.kept), static_cast<unsigned long long>(r28cold_st.held), static_cast<unsigned long long>(r28cold_st.waited), r28cold_st.wait_s,
                   fn.name.c_str());
    if (logging())
      std::fprintf(stderr, "host_gpu: the card's %s compiled in the background in %.3f s (ready %.3f s after it was asked for): %s%s\n", mc.what.c_str(), j.compile_s, j.ready_s,
                   whole ? "the whole module" : "kernel ", whole ? "" : fn.name.c_str());
    if (mc.retargeted && !mc.counted_retarget) {
      mc.counted_retarget = true;
      ++stats.retargeted;
      if (logging()) std::fprintf(stderr, "host_gpu: the driver compiled the card's %s\n", mc.what.c_str());
    }
    return true;
  }

  // (round 36 part R6, patch 0181, docs/newlen-r36.md, VGPU_HOST_GPU_CARDNEXT) A kernel of `cm` was launched for the first time: the kernels that differ from
  // it in one integer template argument are compiled by the driver behind every compile that is waited for. A guess the driver refuses costs its own launch
  // what a refusal costs without the switch (r28cold_finish, at that launch).
  std::shared_ptr<r28cold::Job> r36nl_compile_later(const R28ColdMod& cm, const std::string& o, int rank) {
    const R28ColdMod* const m = &cm;   // (its text and functions do not change once the module is split, and the map's nodes stay)
    return r28cold_q->submit_later([m, o] { return r28cold::one_kernel(m->text, m->fns, o); }, rank, [this, o](void* mod) {
      CUdeviceptr tab = 0;
      size_t bytes = 0;
      CUfunction f = nullptr;
      int regs = 0;
      api.cuModuleGetGlobal(&tab, &bytes, static_cast<CUmodule>(mod), kPtxCardTable);
      if (!api.cuModuleGetFunction(&f, static_cast<CUmodule>(mod), o.c_str()) && api.cuFuncGetAttribute) api.cuFuncGetAttribute(&regs, kFuncAttrNumRegs, f);
    });
  }
  size_t r36nl_card_left = size_t{8} << 20;   // (bytes of kernel text, as VGPU_HOST_GPU_PARSENEXT_MIB's default)
  void r36nl_card_siblings(const std::string& name, R28ColdMod& cm) {
    static const bool on = r36nl::switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_CARDNEXT"));
    if (!on || !cm.split) return;
    std::vector<std::string> all;
    std::map<std::string, size_t> at;
    for (const r28cold::PtxFn& f : cm.fns)
      if (f.entry) all.push_back(f.name), at.emplace(f.name, f.end - f.begin);
    int rank = 0;
    for (const std::string& o : r36nl::siblings(name, all)) {
      ++rank;
      const size_t bytes = at.at(o);
      if (bytes > r36nl_card_left || cm.subs.count(o)) continue;
      r36nl_card_left -= bytes;
      R28ColdSub& s = cm.subs[o];
      s.guess = true;
      s.bytes = bytes;
      s.job = r36nl_compile_later(cm, o, rank);
      ++r36nl_st.card_asked;
    }
  }

  // (round 38 part Z, patch 0235, docs/firstreq-r38.md, VGPU_HOST_GPU_CARDKEEP) The module's first kernel was just asked for: the ones the program used the last time
  // on the card (its own record: a kernel only the simulator ran would cost the driver a compile nobody waits for) are compiled behind it, in the record's order, and behind any other a launch asks for meanwhile.
  struct R38frStats {
    uint64_t cuts = 0, asked = 0, used = 0;
  } r38fr_st;
  const bool r38fr_settled = r28cold::env_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_CARDKEEP_SETTLED"), false);   // (round 39 part d, patch 0255)
  size_t r38fr_left = size_t{16} << 20;   // (bytes of kernel text a process compiles for its record)
  void r38fr_kept(const ptx::EntryFn& fn, R28ColdMod& cm) {
    if (cm.r38_kept) return;
    cm.r38_kept = true;
    if (!r38fr::kept_ahead(r38fr_settled, r38sb_first_run())) return;   // (round 39 part d, patch 0255)
    uint64_t digest = 0;
    if (!r38fr::cardkeep_on() || !cm.split || !fn.card || !fn.card->fatbin || !r28load::fatbin_digest(fn.card->fatbin, &digest)) return;
    for (const auto& [name, bytes] : r38fr::kept_kernels(r36nl::card_keep().names_before(digest), cm.fns, [&](const std::string& o) { return cm.subs.count(o) != 0; }, &r38fr_left)) {
      R28ColdSub& s = cm.subs[name];
      s.guess = s.kept = true;
      s.bytes = bytes;
      s.job = r36nl_compile_later(cm, name, -1);
      ++r38fr_st.asked;
    }
  }

  // launch(), once the driver has started and the launch is the card's by every rule: may it go now? `must_wait`: a launch that needs the card's
  // answer itself (a verify run, a sampled launch) waits for its kernel's compile as every launch did before.
  // `sim_s`: the simulator's time for the launch, a lower bound; `card_holds`: the card holds memory the simulator does not.
  r28cold::Answer r28cold_ready(const ptx::EntryFn& fn, bool must_wait, double sim_s, bool card_holds) {
    const void* key = module_key(fn);
    if (r28cold_q) r28cold_q->launched();   // (round 36 part R6, patch 0181)
    api.cuCtxSetCurrent(ctx);   // (the launch makes the card's context current only after this hook; the write map is allocated in here)
    R28ColdMod* cm = r28cold_module(fn, key);
    int state = r28cold::Job::kDone;
    for (int tries = 0; cm && tries < 2; ++tries) {
      R28ColdSub* sub = r28cold_sub(*cm, fn.name);
      const bool whole = !cm->split;
      if (!sub) {
        std::string text = whole ? cm->text : r28cold::one_kernel(cm->text, cm->fns, fn.name);
        if (text.empty()) {   // (not an .entry the split found: the whole module)
          cm->split = false;
          continue;
        }
        sub = &cm->subs[whole ? std::string() : fn.name];
        sub->bytes = text.size();
        if (!whole)
          for (const r28cold::PtxFn& f : cm->fns)
            if (f.entry && f.name == fn.name) sub->bytes = f.end - f.begin;
        sub->job = r28cold_q->submit(std::move(text), r28cold_rate.estimate(sub->bytes));
        ++r28cold_st.compiles;
        ++jit_stats.loads;
        if (!whole) r38fr_kept(fn, *cm);   // (round 38 part Z, patch 0235: VGPU_HOST_GPU_CARDKEEP)
        if (!whole) r36nl_card_siblings(fn.name, *cm);   // (round 36 part R6, patch 0181: VGPU_HOST_GPU_CARDNEXT)
      } else if (sub->state == 0 && sub->guess) {
        sub->guess = false;
        r28cold_q->ask(sub->job, r28cold_rate.estimate(sub->bytes));
        ++r28cold_st.compiles;
        ++jit_stats.loads;
        ++(sub->kept ? r38fr_st.used : r36nl_st.card_used);   // (kept: round 38 part Z, patch 0235)
        r36nl_card_siblings(fn.name, *cm);
      }
      if (sub->state == 0) {
        state = sub->job->state.load(std::memory_order_acquire);
        bool wait = must_wait;
        if (state < r28cold::Job::kDone && !wait) {
          const bool running = state == r28cold::Job::kRunning;
          const double left = r28cold::remaining_s(r28cold_rate.estimate(sub->bytes), running,
                                                   running ? static_cast<double>(r28cold::now_ns() - sub->job->started_ns.load(std::memory_order_relaxed)) * 1e-9 : 0.0,
                                                   running ? 0.0 : std::max(r28cold_q->queued_s() - sub->job->weight_s, 0.0), r28cold_threads);
          wait = r28cold::wait_pays(r28cold_wait, sim_s, card_holds, left);
        }
        if (state < r28cold::Job::kDone && wait) {
          const auto w0 = std::chrono::steady_clock::now();
          r36nl::Span r36_w("driver_wait", &fn.name);   // (round 36 part R6, patch 0181)
          r33pa::Meeting r36_m(r36nl::next_on());
          r28cold_q->wait(sub->job);
          r36_m.end();
          r36_w.end();
          const double waited_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
          r28cold_st.wait_s += waited_s;
          r38sb_loaded(waited_s, cm->plain, false);   // (round 38 part S, patch 0237)
          ++r28cold_st.waited;
          state = sub->job->state.load(std::memory_order_acquire);
        }
        if (state >= r28cold::Job::kDone) {
          bool again = false;
          if (!r28cold_finish(fn, key, *cm, *sub, whole, &again)) {
            state = r28cold::Job::kFailed;
            if (again) {
              cm->subs.erase(fn.name);
              continue;
            }
          } else {
            state = r28cold::Job::kDone;
          }
        }
      } else {
        state = sub->state == 1 ? r28cold::Job::kDone : r28cold::Job::kFailed;
      }
      break;
    }
    const r28cold::Answer a = r28cold::answer(cm != nullptr, state, r28cold_hold, r28cold_q ? r28cold_q->pending() : 0, must_wait);
    if (a == r28cold::Answer::Wait) ++(cm && state != r28cold::Job::kDone ? r28cold_st.kept : r28cold_st.held);
    return a;
  }

  // function_for: true when the kernel's module is handled here (`*out` its function on the card, null when it has none).
  bool r28cold_function(const ptx::EntryFn& fn, const void* key, CUfunction* out) {
    const auto it = r28cold_mods.find(key);
    if (it == r28cold_mods.end() || it->second.kind != 1) return false;
    R28ColdMod& cm = it->second;
    *out = nullptr;
    R28ColdSub* sub = r28cold_sub(cm, fn.name);
    if (!sub || sub->state != 1) return true;
    if (cm.active != sub) {   // the module's table is this kernel's card module's now
      ModuleCard& mc = module_card(fn);
      if (cm.active) cm.active->tab_vals = std::move(mc.tab_vals);
      mc.tab = sub->tab;
      mc.tab_vals = std::move(sub->tab_vals);
      cm.active = sub;
    }
    if (sub->fn) {
      *out = sub->fn;
      return true;
    }
    CUfunction& f = cm.whole_fns[fn.name];
    if (!f && api.cuModuleGetFunction(&f, sub->mod, fn.name.c_str())) f = nullptr;
    *out = f;
    return true;
  }

  // The end of the process: no compile is left running under the driver's teardown (queued ones are dropped).
  void r28cold_settle() {
    if (r28cold_q) r28cold_q->finish(30.0);
  }
  void r28cold_summary() const {
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    if (r38fr_st.cuts || r38fr_st.asked)   // (round 38 part Z, patch 0235)
      std::fprintf(stderr, "host_gpu_cardkeep: on=1 cuts=%llu asked=%llu used=%llu\n", ull(r38fr_st.cuts), ull(r38fr_st.asked), ull(r38fr_st.used));
    std::fprintf(stderr,
                 "host_gpu_cold: on=%d split=%d wait=%s hold=%d threads=%u modules=%llu split_modules=%llu whole_for_variables=%llu compiles=%llu ready=%llu failed=%llu whole_fallback=%llu kept_launches=%llu "
                 "held_launches=%llu waited_launches=%llu compile_s=%.6f wait_s=%.6f text_s=%.6f first_ready_s=%.3f last_ready_s=%.3f\n",
                 r28cold_on ? 1 : 0, r28cold_split ? 1 : 0, r28cold_wait == r28cold::WaitMode::Never ? "0" : r28cold_wait == r28cold::WaitMode::Always ? "1" : "auto", r28cold_hold ? 1 : 0, r28cold_threads, ull(r28cold_st.modules), ull(r28cold_st.split_modules), ull(r28cold_st.unsafe_modules), ull(r28cold_st.compiles),
                 ull(r28cold_st.ready), ull(r28cold_st.failed), ull(r28cold_st.whole_fallback), ull(r28cold_st.kept), ull(r28cold_st.held), ull(r28cold_st.waited),
                 r28cold_st.compile_s, r28cold_st.wait_s, r28cold_st.text_s, r28cold_st.first_ready_s, r28cold_st.last_ready_s);
  }
