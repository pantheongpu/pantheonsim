  // ---- round 36 part M5 (patch 0177, docs/torchdec-r36.md; vgpu/host_gpu_r36_torchdec.hpp) ------------------------------------------------------------
  // Members of Runtime::Impl, included in its body. mu held by every caller but the summary.
  r36td::Answer r36td_answer;
  const bool r36td_follow = r36td::helpkeep_on() && r34krent::card_helpers_on();
  r36td::Helpers r36td_helpers;
  void r36td_set(const r36td::Track& t) {
    if (r28memtrack_sw.lazy != t.lazy) r28memtrack_sw.lazy = t.lazy;   // (a lazy chunk armed before stays its service thread's until it is read or taken back)
    if (r28memtrack_sw.exact != t.exact) r28memtrack_sw.exact = t.exact;
    if (r28memtrack_user_ok != t.user) r28memtrack_user_ok = t.user;
  }
  // r28memtrack_init's end: the policy may be in force already. Without VGPU_HOST_GPU_HELPKEEP too, what CARDHELP turned on before this stays on (round 37 part K,
  // patch 0205), and in such a run the two follow the router's policy as with the switch: a card trial that ends early goes on in the simulator, whose every
  // launch would leave the card's chunks there and take them back (mini-B, a10g simulated: 93,584 flips, 38 s).
  bool r36td_kept = false;
  void r36td_init_helpers() {
    const r36td::Track env{r28memtrack_sw.lazy, r28memtrack_sw.exact, r28memtrack_user_ok};
    const bool set_track = std::getenv("VGPU_HOST_GPU_MEMTRACK") != nullptr, set_user = std::getenv("VGPU_HOST_GPU_MEMTRACK_USER") != nullptr;
    r36td_kept = !r36td_follow && r34kr_helped;
    if (r36td_kept) r36td_helpers.policy(true);
    r36td_set(r36td_helpers.init(env, set_track, set_user));
  }
  // r27_apply, at every unit: the router's window (not the unit's own side: a unit the simulator must take in a card window changes nothing).
  void r36td_policy() {
    if (!r36td_follow && !r36td_kept) return;
    const bool card = r27->policy() == r27::kCard && !r32allback_done;
    if (card == r36td_helpers.card()) return;
    r36td_set(r36td_helpers.policy(card));
    if (r36td_helpers.enters() + r36td_helpers.leaves() <= 4 && (logging() || !quiet()))
      std::fprintf(stderr, "host_gpu_helpkeep: the router %s its card policy: memtrack=%d memtrack_user=%d\n", card ? "took" : "left", r28memtrack_sw.lazy ? 1 : 0, r28memtrack_user_ok ? 1 : 0);
  }
  // try_launch's question to the router: the short path's answer when it has asked already.
  bool r36td_route(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args) {
    if (const int a = r36td_answer.take(); a >= 0) {
      r27_kao = false;   // (as r27_launch leaves it)
      return a > 0;
    }
    return r27_launch(fn, cfg, args);
  }
  void r36td_summary() const {
    if (!r36td::launchrep_on() && !r36td::helpkeep_on()) return;
    const auto ull = [](const std::atomic<uint64_t>& v) { return static_cast<unsigned long long>(v.load(std::memory_order_relaxed)); };
    std::fprintf(stderr, "host_gpu_torchdec: helpkeep=%d launchrep=%d sent=%llu left=%llu kept=%llu memtrack=%d enters=%llu leaves=%llu flips=%llu flip_s=%.3f\n", r36td_follow ? 1 : 0, r36td::launchrep_on() ? 1 : 0,
                 ull(r36td::g_counts.sent), ull(r36td::g_counts.left), ull(r36td::g_counts.kept), r28memtrack_sw.exact ? 1 : 0,
                 static_cast<unsigned long long>(r36td_helpers.enters()), static_cast<unsigned long long>(r36td_helpers.leaves()), static_cast<unsigned long long>(r28memtrack_st.flips),
                 r28memtrack_st.flip_s);
  }
