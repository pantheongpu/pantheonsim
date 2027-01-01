  // ---- round 36 part L5 (patch 0176, vgpu/host_gpu_r36_torchfirst.hpp, docs/torchfirst-r36.md): VGPU_HOST_GPU_TORCHFIRST ------------------------------
  // Included from host_gpu_r28_route2_members.inc (inside Runtime::Impl). mu held by the callers.
  // Part T7 (patch 0183, vgpu/host_gpu_r36_torchfirst2.hpp, docs/torchfirst2-r36.md): whether the card has the simulated architecture decides at the first
  // launch, when its driver is up. If not, the run is watched as the cold run it is and moves to the card only when that pays.
  const bool r36tf_on = r36tf::on([](const char* n) -> const char* { return std::getenv(n); });
  bool r36tf_acted = false, r36tf_back = false;
  enum class R36Tf : uint8_t { Off, Ask, Watch, Card };   // Ask: before the first launch; Watch: another architecture; Card: this rule put the run there
  R36Tf r36tf_state = R36Tf::Off;
  bool r36tf_moved = false, r36tf_out = false, r36tf_judged = false;
  struct R36TfKernel {
    std::unique_ptr<ptx::EntryFn> fn;   // (its first launch, for the judgement: a copy, as the program may unload the module)
    exec::LaunchConfig cfg;
    std::vector<std::vector<uint8_t>> args;
    double sim_s = 0;
    uint64_t n = 0;
    bool judged = false, ok = false;
  };
  std::unordered_map<uint64_t, R36TfKernel> r36tf_seen;   // by the kernel's name and module
  R36TfKernel* r36tf_last = nullptr;
  double r36tf_sim0 = 0, r36tf_moved_s = 0, r36tf_pred0 = 0, r36tf_judge_s = 0;
  uint64_t r36tf_units = 0, r36tf_at = 0, r36tf_changes0 = 0, r36tf_side0 = 0, r36tf_runs0 = 0;
  r36tf2::Tally r36tf_tally;

  // From r28route2_init, after the record was looked for.
  void r36tf_init() {
    // (round 37 part G, patch 0201: JAX, TensorFlow and CuPy too, under VGPU_HOST_GPU_FRAMEWORKS)
    if (!r36tf_on && !r37fw::parts().first) return;
    if (!r28route2 || r28route2->user() || r28route2->has_record()) return;
    if (!(r36tf_on && r36tf::torch_loaded()) && !(r37fw::parts().first && r37fw::framework_loaded())) return;
    r36tf_state = R36Tf::Ask;
  }
  bool r36tf_live() const { return r27 && r28route2 && !r28route2->has_record() && !dead; }   // (TORCHK drops the router; a record found late plans the run)
  void r36tf_done() {
    r36tf_drop();
    r36tf_state = R36Tf::Off;
    r36tf_seen.clear();
    r36tf_last = nullptr;
  }
  // The card's architecture once its driver is up, 0 unknown. await_start's wait, without what it does: a watched run is the cold run it was until it is judged.
  int r36tf_card_sm() {
    if (start_ready) return host_sm;
    if (!start_sh || start_failed) return 0;
    std::unique_lock<std::mutex> lk(start_sh->mu);
    const bool up = start_sh->cv.wait_until(lk, start_began + std::chrono::seconds(10), [&] { return start_sh->done; });
    return up && start_sh->ok ? host_sm : 0;
  }
  // Before the first launch is routed (keeps_at_once, try_launch). The driver was started with the program (prestart), so the wait is what a launch on the card
  // would wait; not started (a history that says it is not needed): nothing is waited for, the run is watched.
  void r36tf_ask() {
    if (r36tf_state != R36Tf::Ask) return;
    if (!r36tf_live()) return r36tf_done();
    if (r36tf_card_sm() == want_sm) {
      if (!r38br::card_first(r38br_ever)) return r36tf_done();   // (round 38 part A, patch 0217: a program that did not fit the card)
      r36tf_acted = r28route2->first(r27::kCard);
      if (!r36tf_acted) return r36tf_done();
      r27_apply(r27->policy());
      r36tf_state = R36Tf::Card;
      if (logging()) std::fprintf(stderr, "host_gpu_torchfirst: a PyTorch program with no record: the card first from the first launch\n");
      return;
    }
    r36tf_state = R36Tf::Watch;
    r36tf_sim0 = stats.sim_seconds;
  }
  // try_launch, before the launch is routed: a launch of a watched run.
  void r36tf_unit(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem) {
    if (r36tf_state == R36Tf::Off || r36tf_state == R36Tf::Card) return;
    r36tf_ask();
    if (r36tf_state != R36Tf::Watch) return;
    if (!r36tf_live() || r27->is_fixed() || r27->past_gate()) return r36tf_done();   // (the router explores by itself from its gate on)
    const double sim = stats.sim_seconds - r36tf_sim0;   // (what the launch before this one took in the simulator)
    r36tf_sim0 = stats.sim_seconds;
    if (r36tf_last) {
      r36tf_last->sim_s += sim;
      if (r36tf_last->judged && r36tf_last->ok) r36tf_tally.ok_s += sim;
    }
    uint64_t& name = r27_names[fn.uid.key()];   // (patch 0193: a kernel by its number, not by its address)
    if (!name) name = r27::hash_text(fn.name) | 1;
    R36TfKernel& k = r36tf_seen[r27::mix64(name ^ reinterpret_cast<uintptr_t>(module_key(fn)))];
    ++k.n;
    ++r36tf_units;
    r36tf_last = &k;
    if (!k.fn) {
      k.fn = std::make_unique<ptx::EntryFn>(fn);
      k.cfg = cfg;
      k.args = args;
      if (r36tf_judged) r36tf_judge(k, mem);
    } else if (k.judged && !k.ok) {
      ++r36tf_tally.refused;
    }
    if (!r36tf_judged) {
      double all = 0;
      for (const auto& [key, q] : r36tf_seen) all += q.sim_s;
      if (!r36tf2::judge_now(all, r36tf_units)) return;
      if (!start_sh) begin_start();
      if (!await_start()) return r36tf_done();
      r36tf_judged = true;
      for (auto& [key, q] : r36tf_seen) r36tf_judge(q, mem);
    }
    const auto& m = r28route2->meter();
    const r36tf2::Answer a = r36tf2::decide(r36tf_tally, r29r3_live(), std::max(0.0, m.busy() - m.onetime()));
    if (a == r36tf2::Answer::Go) r36tf_made.clear();   // (the launches to come need them)
    else r36tf_drop();
    if (a == r36tf2::Answer::Wait) return;
    r36tf_at = r36tf_units;
    if (logging())
      std::fprintf(stderr, "host_gpu_torchfirst: launch %llu: %s (admitted kernels %.3f s in the simulator, %.3f s to load; %llu refused launches, %.1f MiB live)\n",
                   static_cast<unsigned long long>(r36tf_units), a == r36tf2::Answer::Go ? "the card from here on" : "the card is ruled out", r36tf_tally.ok_s, r36tf_tally.load_s,
                   static_cast<unsigned long long>(r36tf_tally.refused), r29r3_live() / 1048576.0);
    if (a == r36tf2::Answer::Go && r28route2->go(r27::kCard)) {
      r36tf_acted = r36tf_moved = true;
      r36tf_pred0 = r28route2->predicted_cpu();
      r36tf_changes0 = side.changes, r36tf_side0 = side.moved, r36tf_runs0 = stats.card_runs;
      r36tf_done();
      r36tf_state = R36Tf::Card;
      return;
    }
    r36tf_out = a == r36tf2::Answer::Out;
    if (r36tf_out) r28route2->card_out();
    r36tf_done();
  }
  // The card's verdict on a kernel seen: its image is read, nothing is loaded or moved.
  void r36tf_judge(R36TfKernel& k, MemoryManager& mem) {
    const auto t0 = std::chrono::steady_clock::now();
    InternalScope internal;
    const uint64_t read0 = ks.img_bytes;
    const void* const key = module_key(*k.fn);
    if (!module_cards.count(key)) r36tf_made.push_back(key);
    const R38Sb* const sb = r38sb_of(*k.fn, k.cfg.shared_bytes);   // (round 38 part H, patch 0225)
    k.ok = kernel_eligible(sb ? *sb->fn : *k.fn, k.cfg, k.args, mem).ok;
    k.judged = true;
    if (k.ok) {
      r36tf_tally.ok_s += k.sim_s;
      r36tf_tally.load_s += static_cast<double>(ks.img_bytes - read0) / 1048576.0 * r36tf2::load_s_per_mib(host_sm);
    } else {
      r36tf_tally.refused += k.n;
    }
    r36tf_judge_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  // The card images a judgement made are dropped when the run stays: the cold run's rules make them at their own time (EARLY_POLICY, ImageRent), as without
  // the switch.
  std::vector<const void*> r36tf_made;
  void r36tf_drop() {
    for (const void* key : r36tf_made) {
      const auto it = module_cards.find(key);
      if (it == module_cards.end()) continue;
      for (auto e = eligible.begin(); e != eligible.end();) e = e->first.first == key ? eligible.erase(e) : std::next(e);
      r27_kref.erase(&it->second);
      module_cards.erase(it);
    }
    r36tf_made.clear();
  }
  // Runtime::Impl::launch, a launch the card's image refuses, before the memory comes back for it.
  void r36tf_refused() {
    if (r36tf_state != R36Tf::Card || r36tf_back || !r36tf_live()) return;
    uint64_t held = 0;
    for (const auto& [b, a] : res) held += card_only_len(a);
    r36tf_moved_s += static_cast<double>(held) / r36tf2::kPullBytesPerS;
    if (r36tf2::back(r36tf_moved_s, r28route2->predicted_cpu() - r36tf_pred0)) r36tf_leave();
  }
  // (round 37 part K, patch 0205, Session::copies_back) Before a unit begins: a whole run on the card with nothing to end it, whose copies back alone cost more than
  // the program does elsewhere (mini-B with refused kernels: 792 s of copies in a steady run of 869 s).
  void r37cb_before() {
    if (!r28route2 || r34co_st.pull_s <= r28route2_cfg.cardback_floor_s || !r28route2->copies_back(r34co_st.pull_s, r28route2_wall())) return;
    std::fprintf(stderr, "host_gpu_cardback: left the card at unit %llu: %.3f s of copies back, %llu changes of side, %.1f MiB: today's rules from here on\n",
                 static_cast<unsigned long long>(r28route2->ended_at()), r34co_st.pull_s, static_cast<unsigned long long>(side.changes), side.moved / 1048576.0);
    r28route2_save(-1);
  }
  // r27_launch, before the unit begins. Kernels the card refuses (a simulated card newer than the real one) between ones it runs move the memory at every
  // change of side: patch 0119's rule ends the card policy here, whether or not VGPU_HOST_GPU_ALLBACK is on. Counted from where this rule took the card: a
  // cold run's own changes (held cuBLAS products between launches the size rules keep: 478 in the encoder) say nothing about the card policy.
  void r36tf_before() {
    r37cb_before();
    if (r36tf_state != R36Tf::Card || r36tf_back) return;
    const uint64_t changes = side.changes - r36tf_changes0, moved = side.moved - r36tf_side0;
    const bool paying = side.paying() && moved >= side.min_bytes && moved >= changes * side.min_bytes_per_change;
    if (!r32allback::backs_off(true, all_on, verify != 0, dead, changes, stats.card_runs - r36tf_runs0, paying)) return;
    r36tf_leave();
  }
  void r36tf_leave() {
    if (!(r36tf_moved ? r28route2->go_back() : r28route2->first_back())) return;
    r36tf_back = true;
    if (logging())
      std::fprintf(stderr, "host_gpu_torchfirst: %llu changes of side moved %.1f MiB (refused launches: %.3f s): today's rules from here on\n",
                   static_cast<unsigned long long>(side.changes), side.moved / 1048576.0, r36tf_moved_s);
  }
  void r36tf_summary() const {
    if (r36tf_on)
      std::fprintf(stderr, "host_gpu_torchfirst: on=1 acted=%d back=%d moved=%d out=%d at=%llu judged=%d judge_s=%.6f ok_s=%.6f load_s=%.3f refused=%llu card_sm=%d sm=%d\n", r36tf_acted ? 1 : 0,
                   r36tf_back ? 1 : 0, r36tf_moved ? 1 : 0, r36tf_out ? 1 : 0, static_cast<unsigned long long>(r36tf_at), r36tf_judged ? 1 : 0, r36tf_judge_s, r36tf_tally.ok_s,
                   r36tf_tally.load_s, static_cast<unsigned long long>(r36tf_tally.refused), host_sm, want_sm);
  }
