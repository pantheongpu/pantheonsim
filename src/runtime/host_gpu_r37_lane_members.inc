  // ---- round 37 part J (patch 0204, docs/qwen4bypass-r37.md; vgpu/host_gpu_r37_lane.hpp): the launch lane, the card's side ------------------
  // Members of Runtime::Impl, included in its body.
  static void r37lane_fold_cb(void* im) { static_cast<Impl*>(im)->r37lane_fold(); }
  __attribute__((noreturn)) static void r37lane_failed_cb(void* im, int r, const std::string* name) { static_cast<Impl*>(im)->r37lane_failed(r, name); }

  // The lane's launches since the last site launch go to the books: what r36lp_try writes for each (mu held, or no other thread left: the process's end).
  // The run is fixed on the card and past everything a unit could change (r36lp_router_ready held when the lane was opened, and nothing has had the lock
  // since). Their time is the last one's: a lane has no pauses. The trial's bound, a checkpoint's save and the live bytes are the next site launch's.
  void r37lane_fold() {
    r37lane::Lane& l = r37lane::g_lane;
    if (l.card.impl != this) return;
    const uint32_t n = l.n, np = l.np;
    l.n = l.np = 0;
    mu.lane_n.store(0, std::memory_order_relaxed);
    ++l.folds;
    if (np) {   // (r36lp_gemm's counts; what the library's calls took is not measured here)
      l.products_sent += np;
      r30libq_ks.queued += np;
      lks.items += np;
      lks.card[0] += np;
      r36lp::g_counts.gemm += np;
    }
    if (!n) return;
    l.sent += n;
    stats.card_runs += n;
    stats.offloaded += n;
    steady_hits += n;
    r26s.queued += n;
    r28passthru_state.fast += n;
    r28passthru_state.streak += n;
    r36lp::g_counts.sent += n;
    r30launch_setcur_count(1).fetch_add(n, std::memory_order_relaxed);
    if (l.telemetry) l.telemetry(l.d, n);
    if (!r27) return;
    for (uint32_t i = 0; i < n; ++i) r36lp::ahead(l.keys[i], r36lp::kKeyLines);
    const double t = r37lane::time_at(l.last, l.tick0, l.t0, r37lane::ticks(), r27_now());
    r35cr_tick();
    const double cpu = r28route2->wants_cpu(t) ? r28route2_clock(CLOCK_PROCESS_CPUTIME_ID) : -1, one = r28route2_onetime();
    for (uint32_t i = 0; i < n; ++i) {
      r27->begin_known(*static_cast<r27::KeyStat*>(l.keys[i]), t);
      r28route2->unit_kept(t, i ? -1 : cpu, r28route2_wait_s, one);
      r27->queued();
    }
    r27_card_units += n;
  }

  // At the end of a site launch that was sent (mu held, and let go right after): what the next launch may rely on. The shim opens the lane.
  void r37lane_card(MemoryManager& mem, bool host, std::chrono::steady_clock::time_point now) {
    r37lane::Lane& l = r37lane::g_lane;
    if (const void* o = l.owner.load(std::memory_order_acquire); o != this)
      if (o || !l.owner.compare_exchange_strong(o, this, std::memory_order_acq_rel)) return;
    l.thread.store(0, std::memory_order_relaxed);
    r37lane::CardHalf& c = l.card;
    c.gate.store(nullptr, std::memory_order_relaxed);
    if (host || r27_log || !inflight || !r30launch_on || r28launchq_prof().on || r34lc::on() || (watchdog.limit_s > 0 && !watchdog.started) || !r36lp_router_ready() || r38sp_host) return;   // (r38sp_host: round 38 part B, patch 0218; the lane launches without mu, under which the split counts and moves)
    mu.lane_fold = &r37lane_fold_cb;
    mu.lane_ctx = this;
    c.mem = &mem;
    c.gate_gen = mu.generation() + 1;   // (this hold's end)
    c.layout = r36lp_layout;
    c.blockers = r36lp_blockers;
    c.residency = steady_epoch;
    if (c.router != reinterpret_cast<uintptr_t>(r27.get()) || c.table_writes != pcs.table_writes || c.wmap != wmap || c.enters != r28passthru_state.enters || c.impl != this) {
      ++l.answers;
      c.router = reinterpret_cast<uintptr_t>(r27.get());
      c.table_writes = pcs.table_writes;
      c.wmap = wmap;
      c.enters = r28passthru_state.enters;
      c.impl = this;
    }
    c.ctx = ctx;
    c.ctx_note = r30launch::CurrentNote::note();
    c.launch = reinterpret_cast<decltype(c.launch)>(api.cuLaunchKernel);
    c.watch_name = &watchdog.kept_kernel;
    c.last_name = &inflight_kernel;
    c.trap_queued = &r26_queued_trap;
    c.failed = &r37lane_failed_cb;
    l.tick0 = l.last = r37lane::ticks();
    l.t0 = std::chrono::duration<double>(now - r27_t0).count();
    c.gate.store(&mu, std::memory_order_release);
  }
  // A product went to the card with nothing else changed (r36lp_gemm; mu held): the lane stays open past this hold, if it was open up to it.
  void r37lane_keep(const LibCall& call) {
    r37lane::Lane& l = r37lane::g_lane;
    r37lane::CardHalf& c = l.card;
    if (l.owner.load(std::memory_order_acquire) != this || c.gate.load(std::memory_order_relaxed) != &mu || c.gate_gen != mu.generation() - 1 || !r36lp_router_ready()) return;
    c.gate_gen = mu.generation() + 1;
    const LibGemm& g = call.gemms[0];
    if (g.batch != 1 || call.regions.size() != 3 || !l.tables || r26_map_due.load(std::memory_order_acquire)) return;
    r37lane::Product p;
    p.key.ops = r37lane::product_ops(g.ta, g.tb, call.math_mode);
    p.key.compute = g.compute;
    p.key.types[0] = g.atype, p.key.types[1] = g.btype, p.key.types[2] = g.ctype;
    const int64_t d[6] = {g.m, g.n, g.k, g.lda, g.ldb, g.ldc};
    for (int i = 0; i < 6; ++i) p.key.dims[i] = static_cast<int32_t>(d[i]);
    p.key.alpha = static_cast<float>(g.alpha), p.key.beta = static_cast<float>(g.beta);
    p.key.ws = call.ws;
    const uint64_t at[3] = {g.a, g.b, g.c};
    for (int i = 0; i < 3; ++i) {
      if (call.regions[i].addr != at[i]) return;
      p.span[i] = call.regions[i].span();
      if (const Res* r = entry_of(at[i], p.span[i])) l.tables->spans.note(at[i], r->base, r->size, r37lane_layout());
    }
    const int sk = lib_scalar_kind(g.compute);
    lib_scalar(sk, g.alpha, p.alpha);
    lib_scalar(sk, g.beta, p.beta);
    p.answers = l.answers;
    l.tables->products[r37lane::product_slot(p.key)] = p;
    c.product = [](void* im, const r37lane::Product& q, uint64_t a, uint64_t b, uint64_t x) { return static_cast<Impl*>(im)->r37lane_product(q, a, b, x); };
  }
  // The allocations as the card's side knows them (never 0): `res` changes only with it.
  uint64_t r37lane_layout() const { return (r28passthru_gen << 1) | 1; }

  // One product by the lane: r36lp_gemm's questions that the open lane and the entry do not answer, and lib_run's call.
  int r37lane_product(const r37lane::Product& p, uint64_t a, uint64_t b, uint64_t c) {
    r37lane::Lane& l = r37lane::g_lane;
    if (r26_map_due.load(std::memory_order_acquire) || dead || !libs_ok || g_r36h) return -1;
    if (!r37lane::apart(c, p.span[2], a, p.span[0]) || !r37lane::apart(c, p.span[2], b, p.span[1])) return -1;
    const uint64_t at[3] = {a, b, c}, gen = r37lane_layout();
    for (int i = 0; i < 3; ++i)
      if (!l.tables->spans.holds(at[i], p.span[i], gen)) {
        const Res* const r = entry_of(at[i], p.span[i]);
        if (!r) return -1;
        l.tables->spans.note(at[i], r->base, r->size, gen);
      }
    InternalScope internal;
    void* blas = nullptr;
    const r37lane::ProductKey& k = p.key;
    if (lib_blas.get(lf, k.ws, static_cast<int>(k.ops >> 8) - 1, lib_ws, lib_ws_bytes, &blas)) return -1;
    const auto vp = [](uint64_t x) { return reinterpret_cast<void*>(x); };
    if (const int r = lf.gemm(blas, k.ops & 15, k.ops >> 4 & 15, k.dims[0], k.dims[1], k.dims[2], p.alpha, vp(a), k.types[0], k.dims[3], vp(b), k.types[1], k.dims[4], p.beta, vp(c), k.types[2], k.dims[5], k.compute, -1))
      return r;
    static const std::string* const what = r36lp::kept("a cuBLAS call");
    inflight_kernel.keep(what);
    return 0;
  }

  // The driver refused a lane's launch: as r36lp_try.
  [[noreturn]] void r37lane_failed(int r, const std::string* name) {
    std::lock_guard<GateLock> g(mu);
    if (!inflight) watchdog.disarm();
    dead = true;
    ++stats.failed;
    throw Error(Err::Internal, "host_gpu: " + *name + " failed on the card (error " + std::to_string(r) + "), which holds data from earlier launches that the simulator does not, so the simulator "
                "cannot take the launch over and the process ends (VGPU_HOST_GPU_PASSTHRU=0 keeps the per-launch path, docs/passthru-r28.md)");
  }
  // At the process's end, where other threads may still launch: the books are written under the lock, which is waited for a second at most.
  void r37lane_fold_at_exit() {
    if (!r37lane::on() || r37lane::g_lane.owner.load(std::memory_order_acquire) != this) return;
    int got = 0;
    for (int i = 0; i < 1000 && !(got = mu.lane_try()); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (got && mu.lane_n) r37lane_fold();
    if (got > 0) mu.lane_unlock();
  }
  // The card side goes: no launch takes the lane any more.
  void r37lane_gone() {
    r37lane::Lane& l = r37lane::g_lane;
    if (l.owner.load(std::memory_order_acquire) != this) return;
    l.thread.store(0, std::memory_order_relaxed);
    l.card.gate.store(nullptr, std::memory_order_relaxed);
  }
  void r37lane_summary() const {
    if (!r37lane::on() || (r37lane::g_lane.owner.load(std::memory_order_acquire) && r37lane::g_lane.owner.load(std::memory_order_acquire) != this)) return;
    char b[400];
    r37lane::line(r37lane::g_lane, b, sizeof b);
    std::fprintf(stderr, "%s\n", b);
  }
