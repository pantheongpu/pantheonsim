  // ---- round 36 part C7 (patch 0193, docs/modkey-r36.md): what the card's side keeps of a module the program has unloaded ----------------------------
  //
  // (Inside Runtime::Impl.) A module's key is never used again (vgpu/turbo_modkey.hpp), so what the tables hold under the key of an unloaded module can never be
  // asked for: it is dropped here, and the card's copy of the module unloaded, or a program that compiles kernels as it runs would grow without end.
  // Kept until modkey_batch of them have come (one search of the tables for all) and until a moment when no launch is queued on the card: this never waits.
  // A module with a kernel still being compiled in the background (VGPU_HOST_GPU_COLD) waits for a later pass.
  static constexpr size_t modkey_batch = 64;
  std::vector<const void*> modkey_gone;
  uint64_t modkey_dropped = 0;
  // `card_key`, `sass_key`: ModKey of the module's CardSource and of its analysis (either may be null). mu held.
  void modkey_unloaded(const void* card_key, const void* sass_key) {
    for (const void* k : {card_key, sass_key})
      if (k) modkey_gone.push_back(k);
    if (modkey_gone.size() < modkey_batch || inflight || r26_map_due.load(std::memory_order_acquire) || verify || r26_learn().on) return;
    std::set<const void*> gone(modkey_gone.begin(), modkey_gone.end());
    modkey_gone.clear();
    std::vector<CUmodule> mods;   // the card's copies
    for (auto it = gone.begin(); it != gone.end();) {
      const auto cold = r28cold_mods.find(*it);
      if (cold == r28cold_mods.end()) {
        ++it;
        continue;
      }
      const auto& subs = cold->second.subs;
      if (std::any_of(subs.begin(), subs.end(), [](const auto& e) { return e.second.job && e.second.job->state.load(std::memory_order_acquire) < r28cold::Job::kDone; })) {
        modkey_gone.push_back(*it);
        it = gone.erase(it);
        continue;
      }
      for (const auto& [name, sub] : subs)
        if (sub.job && sub.job->state.load(std::memory_order_acquire) == r28cold::Job::kDone && sub.job->module) mods.push_back(static_cast<CUmodule>(sub.job->module));
      r28cold_mods.erase(cold);
      ++it;
    }
    const auto drop = [&](auto& table) {   // keyed by (module, kernel)
      for (auto it = table.begin(); it != table.end();) it = gone.count(it->first.first) ? table.erase(it) : std::next(it);
    };
    drop(eligible);
    drop(sim_shapes);
    drop(fp4_kernels);
    drop(r36cr_known);
    r27_names.clear();       // (a cache of name hashes by kernel)
    fast_last = nullptr;     // (points into fast_keeps)
    fast_last_fn = nullptr;
    r28passthru_last = {};
    const auto drop_fns = [&](auto& table) {   // by kernel address, the module's key in the entry
      for (auto it = table.begin(); it != table.end();) it = gone.count(it->second.key) ? table.erase(it) : std::next(it);
    };
    drop_fns(home_fns);
    drop_fns(fast_keeps);
    drop_fns(r28passthru_fns);   // (before module_cards: it holds pointers to them)
    r38sb_dropped([&](const void* k) { return gone.count(k) != 0; });   // (patch 0225: after the tables that know its kernels by address)
    std::vector<R26Plan> plans;   // a card graph with a kernel of such a module: the program can replay it no more
    for (auto it = r26_plans.by_exec.begin(); it != r26_plans.by_exec.end();) {
      const std::vector<const void*>& m = it->second.plan.modules;
      if (std::none_of(m.begin(), m.end(), [&](const void* k) { return gone.count(k) != 0; })) {
        ++it;
        continue;
      }
      plans.push_back(std::move(it->second.plan));
      it = r26_plans.by_exec.erase(it);
    }
    for (const void* k : gone) {
      image_rent.mods.erase(k);
      if (const auto mc = module_cards.find(k); mc != module_cards.end()) {
        r27_kref.erase(&mc->second);
        module_cards.erase(mc);
      }
      const auto m = modules.find(k);
      if (m == modules.end()) continue;
      if (m->second) mods.push_back(m->second);
      modules.erase(m);
      if (r34ka_keys.erase(k))   // (loaded on the card: its exit step has nothing to do for it)
        r34ka_recs.erase(std::remove_if(r34ka_recs.begin(), r34ka_recs.end(), [&](const R34kaRec& r) { return r.key == k; }), r34ka_recs.end());
    }
    modkey_dropped += gone.size();
    if (dead || (mods.empty() && plans.empty())) return;
    InternalScope internal;
    api.cuCtxSetCurrent(ctx);
    r26_free(plans);
    if (!api.cuModuleUnload || mods.empty()) return;   // (the helper process has no such call: its copies stay)
    func_attrs.clear();      // (by card function: the driver may give a later module's kernel the same handle)
    for (CUmodule m : mods) api.cuModuleUnload(m);
  }
