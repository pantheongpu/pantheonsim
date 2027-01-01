  // ---- round 28 part AD (patch 0086, docs/ergocard-r28.md): under VGPU_HOST_GPU_ALL, what the card can run goes to the card ---------------------------
  //
  // The rules and the census are in vgpu/host_gpu_r28_ergocard.hpp. With VGPU_HOST_GPU_ERGOCARD unset every hook below answers what the code did before
  // (r28ergocard_on() is false): the order switches keep as they did, ops_run brings the card's memory back first and asks its cost rule, lib_call asks
  // the measured rule. The census counts in turbo mode whatever the switch says (it changes no decision). mu is held by every caller.
  const bool r28ergocard_sw = r28ergocard_switch(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_ERGOCARD"));   // (round 29 fold: on when not set while ALL is on)
  bool r28ergocard_on() const { return r28ergocard_engaged(r28ergocard_sw || r29r3_ergocard(), all_on, dead); }   // (round 29 part A: implied under route3's card policy)
  struct R28ErgocardStats {
    uint64_t fp4_to_card = 0, ptxk_to_card = 0;           // launches an order switch would have kept, given to the card's path
    uint64_t ops_held = 0, ops_rule_skipped = 0;          // card operations run with the memory where it was; of them, the ones the cost rule would have kept
    uint64_t ops_kept_chunks = 0, ops_kept_mib_x = 0;     // operand chunks not pushed because the card held them (bytes in ops_kept_mib_x)
    uint64_t libs_rule_skipped = 0;                       // library calls the measured rule would have sent to the host
  } r28ergocard_ks;
  R28Census r28ergocard_census;

  R28Counters r28ergocard_counters() const {
    R28Counters c{};
    c[kR28Route] = r27_cpu_units;
    c[kR28FastKeep] = fast_hits;
    c[kR28OrderFp4] = order_kept_fp4;
    c[kR28OrderPtxk] = order_kept_ptxk;
    c[kR28History] = hist_kept;
    c[kR28Policy] = policy_kept + policy_cost_kept;
    c[kR28Size] = stats.refused_size;
    c[kR28Rent] = image_rent.kept + push_rent.kept + push_rent.kept_early;
    c[kR28Refused] = stats.refused_never + stats.refused_atomics + stats.refused_off + stats.refused_exact + stats.refused_launch;
    c[kR28Failed] = stats.failed;
    return c;
  }
  // try_launch, after the lock: notes why the launch stayed in the simulator, if it did (the destructor runs before the lock is let go).
  struct R28ErgocardLaunch {
    Impl& im;
    const ptx::EntryFn& fn;
    const bool on;
    uint64_t sim0 = 0;
    R28Counters c0{};
    R28ErgocardLaunch(Impl& i, const ptx::EntryFn& f) : im(i), fn(f), on(i.mode == Mode::Turbo) {
      if (!on) return;
      sim0 = im.stats.simulated;
      c0 = im.r28ergocard_counters();
    }
    ~R28ErgocardLaunch() {
      if (on && im.stats.simulated > sim0) im.r28ergocard_census.note(fn.name, r28ergocard_reason(c0, im.r28ergocard_counters()));
    }
  };

  // try_launch's round-18 MXFP4 order switch. True: the launch stays with the host's path (the simulator, patch 0030's host function).
  bool r28ergocard_keep_fp4(const ptx::EntryFn& fn, size_t nargs) {
    if (!fp4_order_host || !fn.sass || nargs != 6) return false;
    const bool candidate = fp4_kernel_is_candidate(fn);
    const bool engaged = r28ergocard_on();
    if (candidate && engaged) ++r28ergocard_ks.fp4_to_card;
    return r28ergocard_order_keeps(true, candidate, engaged);
  }
  // try_launch's round-18 PTX-kernel order switch (asked only when it is set to host): false sends the launch on to the card's path.
  bool r28ergocard_keep_ptxk(bool known) {
    if (known && r28ergocard_on()) {
      ++r28ergocard_ks.ptxk_to_card;
      return false;
    }
    return known;
  }

  // ops_run (host_gpu_cardops.inc): true when the operation runs with the memory where it is (nothing brought back first). The queued launches end and
  // their write map is read here, so that the residency the operand loop reads is current.
  bool r28ergocard_ops_held() {
    if (!r28ergocard_on() || !keeping()) return false;
    settle();
    ++r28ergocard_ks.ops_held;
    return true;
  }
  // ops_run's operand loops: whether chunk `c` of `a` is copied to the card before the operation (`tally`: the push loop, which counts what the card held).
  bool r28ergocard_op_pushes_chunk(bool held, const Res& a, uint64_t c, bool kept, bool tally) {
    const Where w = a.r.at(c);
    const bool push = r28ergocard_op_pushes(held, w == Where::Host ? R28Where::Host : w == Where::Card ? R28Where::Card : R28Where::Both, kept);
    if (tally && held && !kept && !push) {
      ++r28ergocard_ks.ops_kept_chunks;
      r28ergocard_ks.ops_kept_mib_x += chunk_len(a, c);
    }
    return push;
  }
  // A size/cost rule that would keep the work on the host: false (the rule is not obeyed) while engaged, and counted in `n`.
  bool r28ergocard_rule_keeps(uint64_t& n) {
    if (!r28ergocard_on()) return true;
    ++n;
    return false;
  }

  void r28ergocard_summary() const {
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    const R28Census& c = r28ergocard_census;
    std::string reasons;
    for (int r = 0; r < kR28Reasons; ++r) reasons += std::string(" ") + r28ergocard_reason_name(r) + "=" + std::to_string(c.total[static_cast<size_t>(r)]);
    const R28ErgocardStats& s = r28ergocard_ks;
    std::fprintf(stderr, "host_gpu_ergocard: on=%d engaged=%d sim=%llu%s fp4_to_card=%llu ptxk_to_card=%llu ops_held=%llu ops_rule_skipped=%llu ops_kept_mib=%.1f libs_rule_skipped=%llu kernels:%s\n",
                 r28ergocard_sw ? 1 : 0, r28ergocard_on() ? 1 : 0, ull(c.sum()), reasons.c_str(), ull(s.fp4_to_card), ull(s.ptxk_to_card), ull(s.ops_held),
                 ull(s.ops_rule_skipped), s.ops_kept_mib_x / 1048576.0, ull(s.libs_rule_skipped), c.top(8).c_str());
  }
