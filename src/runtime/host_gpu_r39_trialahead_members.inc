  // ---- round 39 part a (patch 0257, docs/load1-r39.md; vgpu/host_gpu_r39_trialahead.hpp has the rules) ----------------------------------------------
  // Members of Runtime::Impl. mu held by r39ta_note's caller (r28cold_finish); the thread of r39ta::Ahead touches only what it was given and the driver.
  const bool r39ta_on = r39ta::on([](const char* n) -> const char* { return std::getenv(n); });
  std::unique_ptr<r39ta::Ahead> r39ta_q;
  const char* r39ta_why = nullptr;   // why it never started (null: not asked, or it did)

  bool r39ta_ready() {
    if (r39ta_q) return true;
    if (r39ta_why) return false;
    const std::string h = history_dir(), cache = h + "/cuda-cache", cli = r34sr::cli_path();
    const char* cp = std::getenv("CUDA_CACHE_PATH");
    if (h.empty() || !g_cache_slot.planted() || !cp || cache != cp || std::getenv("CUDA_CACHE_DISABLE")) return r39ta_why = "not_turbos_cache", false;
    if (cli.empty() || lib_path.empty()) return r39ta_why = cli.empty() ? "no_cli" : "no_driver", false;
    if (r36h_remote()) return r39ta_why = "remote", false;
    r39ta::Ahead::Setup s;
    const int drv = r27_driver_version();
    s.dir = h + "/trialahead";
    s.tag = "-" + std::to_string(drv) + "-" + std::to_string(host_sm);
    const double need = r39ta::min_free_mib(std::getenv("VGPU_HOST_GPU_TRIALAHEAD_MIN_FREE_MIB"));
    s.room = [this, need] {
      t_internal = true;
      r26_thread_enter();   // (as r28cold's worker: the driver's namespace's C library on this thread)
      size_t freeb = 0, total = 0;
      return api.cuCtxSetCurrent(ctx) == 0 && api.cuMemGetInfo(&freeb, &total) == 0 && r34cs::mem_ok(freeb, need);
    };
    s.text = [base = window_base, isa = r27_driver_ptx_isa(drv)](const std::string& own) {   // (r28cold_module's text when r38sb_record says no)
      const PtxCardText ct = ptx_card_rewrite(own, false, base, kWmapCells);
      bool lowered = false;
      return ct.ok ? r27_lower_ptx_version(ct.text, isa, &lowered) : std::string();
    };
    const std::string cap = std::to_string(r39ta::cap_s(std::getenv("VGPU_HOST_GPU_TRIALAHEAD_CAP_S")));
    s.start = [cli, lib = lib_path, dev = std::to_string(card_dev), cap, env = r34cs::helper_env(cache)](const std::vector<std::string>& files) {
      std::vector<std::string> a = {cli, "__turbo-trialahead", lib, dev, std::to_string(::getpid()), cap};
      a.insert(a.end(), files.begin(), files.end());
      return r39ta::spawn(std::move(a), env);
    };
    r39ta_q = std::make_unique<r39ta::Ahead>(std::move(s));
    return true;
  }
  void r39ta_note(const std::string& kernel, const std::string& own, R28ColdMod& cm) {
    r39ta::Ask a;
    a.sw = true;
    a.stores = r38sb_stores;
    a.router = r27 && r28route2;
    a.verify = verify != 0;
    a.dead = dead;
    a.recorded = cm.rewritten && cm.record && !cm.plain;
    a.split = cm.split;
    if (a.router && r28route2->has_record()) {
      const auto& rec = r28route2->record();
      a.record = true;
      a.card_runs = rec.p[r28route2::kCard].n;
      a.default_runs = rec.p[r28route2::kDefault].n;
      a.default_sides = rec.p[r28route2::kDefault].sides;
    }
    if (!r39ta::wanted(a) || !r39ta_ready()) return;
    r39ta::Ahead::Own o = cm.r39_own.lock();
    if (!o) cm.r39_own = o = std::make_shared<const std::string>(own);   // (the worker lets it go when the kernels stop coming)
    r39ta_q->note(std::move(o), kernel);
  }
  void r39ta_stop() {
    if (r39ta_q) r39ta_q->stop();
  }
  void r39ta_summary() const {
    if (r39ta_q) r39ta::print(r39ta_q->stats());
    else if (r39ta_on) std::fprintf(stderr, "host_gpu_trialahead: on=1 noted=0 why=%s\n", r39ta_why ? r39ta_why : "not_wanted");
  }
