  // ---- round 29 part A (patch 0091, docs/router3-r29.md): route3, the four missing route2 rules (vgpu/host_gpu_r29_router3.hpp) -------------------
  //
  // Included from host_gpu_r28_route2_members.inc (inside Runtime::Impl). VGPU_HOST_GPU_ROUTE3=1 turns route2 on with Config2::route3 (its own table,
  // <hex>.route3). Here: the switch, the time of the card's first push of each allocation (a one-time cost, out of busy time), the tracked bytes at each
  // checkpoint (where the steady part starts), what a cold run records of itself, and ERGOCARD implied under the router's card policy
  // (VGPU_HOST_GPU_ROUTE3_ERGOCARD, on with ROUTE3 unless =0). With the switch off every member below returns at once. mu held by the callers.
  bool r29r3_on = false;
  bool r29r3_ergo = false;
  double r29r3_first_push_s = 0;         // seconds of first pushes (each allocation's first push to the card, its share of the push's time)
  uint64_t r29r3_first_bytes = 0, r29r3_first_now = 0;
  std::unordered_set<uint64_t> r29r3_pushed;   // allocations (by base) pushed to the card at least once
  uint32_t r29r3_seen_ck = 0;

  static bool r29r3_env_on() { return r28route2::route3_switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_ROUTE3")); }   // (round 30 fold: on by default, 0090)
  // From r28route2_init, once the router is made.
  void r29r3_init() {
    if (!r29r3_env_on()) return;
    r29r3_on = true;
    const char* e = std::getenv("VGPU_HOST_GPU_ROUTE3_ERGOCARD");
    r29r3_ergo = !(e && e[0] == '0' && !e[1]);
  }
  // ERGOCARD under the router's card policy (r28ergocard_on: all_on comes from the router only when r27 is made; VGPU_HOST_GPU_ALL turns r27 off).
  bool r29r3_ergocard() const { return r29r3_on && r29r3_ergo && r27 != nullptr; }

  // try_launch's push (host_gpu.cpp, patch 0091's hunks): its start, each allocation's bytes, its end.
  double r29r3_push_begin() {
    if (!r29r3_on) return -1;
    r29r3_first_now = 0;
    return r27_now();
  }
  void r29r3_alloc_pushed(uint64_t base, uint64_t bytes) {
    if (!r29r3_on || !bytes) return;
    if (r29r3_pushed.insert(base).second) r29r3_first_now += bytes;
  }
  void r29r3_push_end(double t0, uint64_t bytes) {
    if (t0 < 0 || !bytes || !r29r3_first_now) return;
    const double share = std::min(1.0, static_cast<double>(r29r3_first_now) / static_cast<double>(bytes));
    r29r3_first_push_s += std::max(0.0, r27_now() - t0) * share;
    r29r3_first_bytes += r29r3_first_now;
    r29r3_first_now = 0;
  }

  uint64_t r29r3_live() const {
    uint64_t b = 0;
    for (const auto& [k, a] : res) b += a.size;
    return b;
  }
  // After each unit: at a new checkpoint, the tracked bytes (the steady part starts where they reach load_peak of their peak).
  void r29r3_after_unit() {
    if (!r29r3_on || !r28route2) return;
    const uint32_t ck = r28route2->meter().checkpoints();
    if (ck == r29r3_seen_ck) return;
    r29r3_seen_ck = ck;
    r28route2->meter_mut().note_live(r29r3_live());
  }
  // Before each save: the peak so far, a cold run's own record (card-eligible, its windows' scores, its incumbent), the changes of side.
  void r29r3_before_save() {
    if (!r29r3_on || !r28route2) return;
    r28route2::Meter& m = r28route2->meter_mut();
    m.note_live(r29r3_live());
    const double net = std::max(0.0, m.busy() - m.onetime());
    const bool elig = r27->rent_open() || r27->card_open() ||   // (round 39 part G, patches 0247 and 0254: the simulator's share says little once the launches went to the card)
                      (net > 0 &&   // (a refusal does not take eligibility away: rule 1, the trial's bound prices it; Qwen4 has two refused kernels)
                       stats.sim_seconds >= r28route2_cfg.elig_share * net);
    double sc[r28route2::kPure] = {};
    for (int p = 0; p < r28route2::kPure; ++p) sc[p] = r27->tried(p) ? r27->score(p) : 0;
    // (round 30 fold, ASFIXED: a score from fewer than cold_min_units of the policy's own units is unknown; vgpu/host_gpu_r30_router.hpp)
    const uint64_t own[r28route2::kPure] = {r27_default_units, r27_card_units, r27_cpu_units};
    for (int p = 0; p < r28route2::kPure; ++p) sc[p] = r30router::trusted_cold_score(sc[p], own[p], r28route2_cfg.cold_min_units);
    const int inc = r27->incumbent() == r27::kMix ? r27->base() : r27->incumbent();
    r28route2->set_cold_info(elig, sc, inc >= 0 && inc < r28route2::kPure ? inc : -1);
    r28route2->set_sides(side.changes, static_cast<double>(side.moved) / 1048576.0);
  }
  void r29r3_summary() {
    if (!r29r3_on || !r28route2) return;
    const r28route2::Meter& m = r28route2->meter();
    std::fprintf(stderr, "host_gpu_route3: on=1 first_push_s=%.3f first_push_mib=%.1f steady_s=%.6f net_busy_s=%.6f live_mib=%.1f sides=%llu side_mib=%.1f refused=%llu sim_s=%.3f ergocard=%d gate_cut=%d\n",
                 r29r3_first_push_s, r29r3_first_bytes / 1048576.0, m.steady(), std::max(0.0, m.busy() - m.onetime()), r29r3_live() / 1048576.0,
                 static_cast<unsigned long long>(side.changes), side.moved / 1048576.0, static_cast<unsigned long long>(stats.refused_kernel), stats.sim_seconds,
                 r29r3_ergocard() ? 1 : 0, r27 && r27->gate_cut() ? 1 : 0);
    if (r28route2->has_record()) {
      const r28route2::Record2& r = r28route2->record();
      std::fprintf(stderr, "host_gpu_route3_record: cold_wall=%.3f cold_busy=%.3f cold_units=%llu cold_inc=%s elig=%u refused=%u score=%.3f/%.3f/%.3f", r.cold_wall_s, r.cold_busy_s,
                   static_cast<unsigned long long>(r.cold_units), r.cold_inc >= 0 ? r27::policy_name(r.cold_inc) : "-", static_cast<unsigned>(r.cold_elig), static_cast<unsigned>(r.refused3),
                   r.cold_score[0], r.cold_score[1], r.cold_score[2]);
      for (int p = 0; p < r28route2::kPure; ++p)
        std::fprintf(stderr, " %s:steady=%.3f(%u),sides=%u", r27::policy_name(p), r.p[p].steady_s, r.p[p].steady_n, r.p[p].sides);
      std::fprintf(stderr, "\n");
    }
  }
