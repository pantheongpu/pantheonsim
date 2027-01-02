  // ---- round 38 part B (docs/split-r38.md, patch 0218): VGPU_HOST_GPU_SPLIT, what does not fit the card lies in host memory (vgpu/host_gpu_r38_split.hpp) ----------------
  //
  // Included in Runtime::Impl after the UNBACK members, whose pieces it shares. mu is held and the context current in all of it but the launch tap's own count.
  bool r38sp_ready = false, r38sp_broken = false, r38sp_moving = false, r38sp_gave_up = false, r38sp_dropping = false;
  uint64_t r38sp_card_total = 0, r38sp_host_total = 0, r38sp_host = 0, r38sp_host_most = 0;   // host memory it may take, takes, took at most
  uint64_t r38sp_launches = 0, r38sp_libs = 0, r38sp_next = r38sp::sw().after, r38sp_rounds = 0, r38sp_in = 0, r38sp_away = 0;
  double r38sp_s = 0;
  CUdeviceptr r38sp_scratch = 0;
  r38sp::Heat r38sp_heat;
  r38sp::Seen r38sp_seen;
  std::map<void*, std::vector<uint32_t>> r38sp_params;   // a function's parameters' sizes
  CUresult (*r38sp_param_info)(CUfunction, size_t, size_t*, size_t*) = nullptr;
  decltype(Api::cuLaunchKernel) r38sp_real_launch = nullptr;
  static Impl*& r38sp_self() {
    static Impl* p = nullptr;
    return p;
  }

  static void r38sp_meminfo(uint64_t* total, uint64_t* avail) {
    *total = *avail = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
      char line[160];
      unsigned long long k = 0;
      while (std::fgets(line, sizeof line, f)) {
        if (std::sscanf(line, "MemTotal: %llu", &k) == 1) *total = k << 10;
        else if (std::sscanf(line, "MemAvailable: %llu", &k) == 1) *avail = k << 10;
      }
      std::fclose(f);
    }
  }
  // The driver has started: the card's limit grows by the host's part, so the launch rules that ask whether the live memory fits say yes.
  void r38sp_begin() {
    if (r38sp_ready || !r38sp::sw().on) return;
    r38sp::cannot() = true;   // (until all of this has worked)
    if (!r36ub_can() || slot != 0) return;
    uint64_t total = 0, avail = 0;
    r38sp_meminfo(&total, &avail);
    r38sp_host_total = r38sp::host_budget(r38sp::sw(), total);
    if (!r38sp_host_total || !limits.memory_total) return;
    r38sp_ready = true;
    if (r39sg_marked_lost()) return;   // (round 39 part b: an earlier run gave up; patch 0217's rule from the start)
    r38sp::cannot() = false;
    r38sp_card_total = r38sp::sw().card_max ? std::min(r38sp::sw().card_max, limits.memory_total) : limits.memory_total;
    if (r27_table_on && r27::make_dirs(r27_dir)) (void)r38sp::write_size(r38sp_size_path(), limits.memory_total);
    limits.memory_total = r38sp_card_total + r38sp_host_total;
    r38sp_param_info = reinterpret_cast<decltype(r38sp_param_info)>(dlsym(api.lib, "cuFuncGetParamInfo"));
    if (r38sp::sw().move && r38sp_param_info && !r38sp_self()) {
      r38sp_self() = this;
      r38sp_real_launch = api.cuLaunchKernel;
      api.cuLaunchKernel = &r38sp_launch;
    }
  }
  bool r38sp_on() const { return r38sp_ready && !r38sp::cannot().load(std::memory_order_relaxed); }
  // An overflow that cannot be backed: from here on, in this process, the card is as large as it is, and other rules (patch 0217's) say what a program does that does not fit it.
  void r38sp_give_up(uint64_t need) {
    if (!r38sp_on()) return;
    r38sp::cannot() = true;
    r38sp_gave_up = true;
    limits.memory_total = r38sp_card_total;
    if (logging())
      std::fprintf(stderr, "host_gpu: split: %.1f GiB do not fit the card (%.1f GiB) and the host memory it may take (%.1f GiB): given up\n", need / 1073741824.0, r38sp_card_total / 1073741824.0, r38sp_host_total / 1073741824.0);
#ifdef VGPU_R38SP_NOTICE
    r38nt::say(r38nt::Cause::kNoFit, r38nt::no_fit(need, r38sp_card_total, r38sp_card_free()));
#endif
  }
  // ---- round 39 part b (docs/splitgive-r39.md, patch 0242): the changes of side a refused launch makes, their time, and giving up for it ----
  //
  // A trip begins in Runtime::before_simulated (the memory's way back: r39sg_leave, r39sg_left), and ends in Impl::launch when the memory is pushed (r39sg_side before the first of its
  // bookkeeping, r39sg_returned after the push). What the simulator's launch touches is read from the card while it runs: those reads have their own clocks.
  r38sp::Loss r39sg_loss;
  r38sp::Refused r39sg_share;   // (of the launches made while host memory is held)
  uint64_t r39sg_refused() const { return r38sp::refused(stats, r30sn_kept); }
  r38sp::Pace r39sg_before, r39sg_after;
  r38sp::Mark r38sp_mark = r38sp::Mark::None;
  uint64_t r39sg_sig = 0, r39sg_judge_at = 0;   // the program the mark was looked for
  double r39sg_t = 0, r39sg_lost = 0, r39sg_reads0 = 0, r39sg_once0 = 0;
  enum class Trip : uint8_t { None, Out, Side } r39sg_trip = Trip::None;
  bool r39sg_gave = false, r39sg_judged = false;
  std::string r39sg_path() const { return r27_table_on ? r27_table_path() + ".split" : std::string(); }
  uint64_t r39sg_launches() const { return stats.card_runs + stats.simulated; }
  double r39sg_reads() const { return r34co_st.pull_s + (r28memtrack_lazy ? r28memtrack_lazy->stats().fill_s : 0); }
  double r39sg_once() const { return ks.mod_load_s + r29r3_first_push_s; }   // (a kernel's load, an allocation's first push: every way of running the program has them)
  bool r39sg_counts() const { return r38sp::sw().loss && r38sp_host && r38sp_on() && r38sp_mark != r38sp::Mark::Keep; }
  // The program's mark, looked for again when its signature has changed (a late key).
  bool r39sg_marked_lost() {
    if (!r38sp::sw().loss || r39sg_sig == r27_sig) return r38sp_mark == r38sp::Mark::Lost;
    r39sg_sig = r27_sig;
    r38sp_mark = r38sp::mark_of(r39sg_path(), r27_sig);
    return r38sp_mark == r38sp::Mark::Lost;
  }
  void r39sg_leave() {
    if (r39sg_trip != Trip::None || !r39sg_counts() || dead) return;
    {   // (the card's queue is waited for first: that is the launches' time)
      InternalScope internal;
      settle();
    }
    r39sg_trip = Trip::Out;
    r39sg_lost = 0;
    r39sg_t = r27_now();
  }
  void r39sg_left() {
    if (r39sg_trip != Trip::Out || r39sg_lost > 0) return;
    r39sg_lost = std::max(r27_now() - r39sg_t, 1e-9);
    r39sg_reads0 = r39sg_reads();
  }
  void r39sg_side() {
    if (r39sg_trip == Trip::None) return;
    if (r39sg_trip == Trip::Out) r39sg_lost += std::max(0.0, r39sg_reads() - r39sg_reads0);
    r39sg_trip = Trip::Side;
    r39sg_t = r27_now();
    r39sg_once0 = r39sg_once();
  }
  void r39sg_returned() {
    if (r39sg_trip != Trip::Side) return;
    r39sg_trip = Trip::None;
    const double now = r27_now();
    r39sg_loss.trip(now, r39sg_lost + std::max(0.0, now - r39sg_t - (r39sg_once() - r39sg_once0)));
    r39sg_before.at(now, r39sg_launches());
  }
  // Between two units, from r38sp_route.
  void r39sg_check() {
    if (r39sg_gave) {
      if (r39sg_judged) return;
      const uint64_t n = r39sg_launches();
      if (n < r39sg_judge_at) return;   // (a look each 64 launches)
      r39sg_judge_at = n + 64;
      r39sg_after.at(r27_now(), n);
      if (r39sg_after.n - r39sg_after.n0 < r38sp::kPaceLaunches) return;
      r39sg_judged = true;
      if (r38sp::judge(r39sg_before, r39sg_after) == r38sp::Mark::Keep) (void)r38sp::write_mark(r39sg_path(), r27_sig, r38sp_mark = r38sp::Mark::Keep);
      return;
    }
    if (!r39sg_counts()) return;
    r39sg_share.at(r39sg_launches(), r39sg_refused());
    if (r39sg_trip != Trip::None || !(r39sg_loss.give_up(r38sp::sw().loss_floor) || r39sg_share.give_up(r39sg_loss.trips))) return;
    r39sg_gave = true;
    r38sp_mark = r38sp::Mark::Lost;
    if (r27_table_on && r27::make_dirs(r27_dir)) (void)r38sp::write_mark(r39sg_path(), r27_sig, r38sp_mark);
    if (logging())
      std::fprintf(stderr, "host_gpu: split: %llu launches the card refused took %.1f s of the last %.1f s to move the memory, and %llu of %llu launches were refused: given up\n", static_cast<unsigned long long>(r39sg_loss.trips),
                   r39sg_loss.lost_s, r39sg_loss.run_s, static_cast<unsigned long long>(r39sg_share.r), static_cast<unsigned long long>(r39sg_share.n));
    r38sp_give_up(layout.total);
  }
  // The router set aside (r38sp::route). `over`: the overflow was seen (r38sp_judge, or here); try_repeat, try_launch and a graph's replay act on it, between two units.
  std::unique_ptr<r27::Router> r38sp_r27;
  bool r38sp_over = false;
  uint64_t r38sp_asides = 0;
  uint64_t r38sp_route_used = 0;
  static bool r38sp_routes() {   // (the policy is not the user's)
    static const bool y = r27::route_setting(std::getenv("VGPU_HOST_GPU_ROUTE")) < 0;
    return y;
  }
  // (round 39 part b) What this run's checkpoints wrote while the program still fitted is undone: the record is as the run found it.
  r38sp::Found<r28route2::Record2> r39sg_found;
  size_t r39sg_undone = 0;
  void r39sg_put_back() {
    if (!r28route2 || !r27_table_on || !r27_table_read) return;
    r38rf::File t(r28route2_path(), r29r3_on, r38rf_on);
    if (const size_t n = r39sg_found.put_back(t); n && t.write(r27_dir)) r39sg_undone += n;
  }
  void r38sp_saw(uint64_t live) {
    if (r38sp_over || r38sp::route(r38sp_on(), false, !r38sp_routes(), live, r38sp::room(r38sp_card_total, kWindowReserve), r38sp_host) != r38sp::Route::Aside) return;
    r38sp_over = true;
    r39sg_put_back();   // (round 39 part b)
    r27_table_read = false;   // (nothing of this run is recorded: r27_save, r28route2_save)
  }
  // The card's size as the last run that started the driver wrote it (r38sp::read_size); 0 unknown.
  uint64_t r38sp_card_asked = r38sp::sw().card_max;
  bool r38sp_asked = r38sp::sw().card_max != 0;
  std::string r38sp_size_path() const { return r27_table_on ? r27_table_path() + ".card" : std::string(); }
  // (round 39 part b) After giving up the program runs by patch 0217's rule, under no policy, so its record goes as it does there: also what a checkpoint of this run wrote while the program
  // still fitted. The next run would else try the CPU against that record, and with no card patch 0217's rule never begins. A split that holds leaves the record as it found it.
  void r39sg_forget() {
    const bool read = std::exchange(r27_table_read, r27_table_on);
    r38br_forget_run();
    r27_table_read = read;
  }
  // Before a unit is routed. True: this launch is the simulator's after all, its checks were left to it (keeps_at_once, asked under the policy that ends here).
  bool r38sp_route(const MemoryManager& mem) {
    if (!r38sp::sw().on || dead) return false;
    r39sg_check();   // (round 39 part b)
    if (r38sp_r27) {
      if (r38sp::route(r38sp_on(), true, false, 0, 0, 0) != r38sp::Route::Back) return false;
      r38sp_over = false;
      if (r27) return false;
      r27 = std::move(r38sp_r27);
      r27_kao = false;
      r27_apply(r27->policy());
      r39sg_forget();
      if (r39sg_gave && gate_mem) (void)synced_layout(*gate_mem, vmm);   // (round 39 part b: the host memory goes now, and patch 0217's rule is asked, whatever the router says next)
      return false;
    }
    if (!r27 || !r38sp_routes() || r38sp_gave_up) return false;
    if (const uint64_t live = mem.used(); !r38sp_over && live != r38sp_route_used) {
      r38sp_route_used = live;
      if (!start_ready && !start_failed && !r38sp_asked && live >= r38sp::kBig) {
        r38sp_card_asked = r38sp::read_size(r38sp_size_path());
        r38sp_asked = true;
      }
      if (r38sp::must_start(start_ready || start_failed, live, r38sp_card_asked, kWindowReserve)) (void)await_start();   // (a record may have planned a run without the card)
      r38sp_saw(live);
    }
    if (!r38sp_over || dead) return false;
    if (r39sg_marked_lost()) {   // (round 39 part b: the mark was not found before the program's files were known)
      r38sp_over = false;
      r38sp_give_up(layout.total);
      r39sg_forget();
      return false;
    }
    const bool kept = std::exchange(r27_kao, false);
    r27_apply(r27::kCard);
    r27_cpu_now = r27_cpu_work = false;
    r38sp_r27 = std::move(r27);
    ++r38sp_asides;
    if (logging()) std::fprintf(stderr, "host_gpu: split: the program does not fit the card: every launch is the card's from here on, not the router's\n");
    if (!kept) return false;
    ++stats.simulated;
    r36td_answer.take();
    return true;
  }
  // From synced_layout, before a launch asks whether the live memory fits. After giving up the host memory goes, once: what the card alone holds comes back to the simulator first.
  void r38sp_judge(const LayoutCache& l) {
    if (!r38sp_ready) return;
    if (r38sp_on() && r38sp::outgrown(l.total, r38sp_card_total, r38sp_host_total)) r38sp_give_up(l.total);
    if (r27) r38sp_saw(l.total);
    if (!r38sp_gave_up || !r38sp_host || r38sp_dropping || dead || r36ub_broken) return;
    r38sp_dropping = true;   // (what follows may ask for the layout)
    InternalScope internal;
    api.cuCtxSetCurrent(ctx);
    if (gate_mem && gate_mem->card_resident_count().load(std::memory_order_relaxed) > 0) {
      r28memtrack_card_side();
      const bool lazy = std::exchange(r28memtrack_sw.lazy, false);
      reset_for_simulator();
      r28memtrack_sw.lazy = lazy;
    }
    if (!dead && !api.cuCtxSynchronize()) r38sp_drop();
    r38sp_dropping = false;
  }
  void r38sp_drop() {
    std::vector<std::pair<uint64_t, uint64_t>> go;
    for (const auto& [lo, p] : r36ub_pieces.all())
      if (p.host) go.push_back({lo, p.hi});
    for (const auto& [lo, hi] : go) {
      auto it = res.upper_bound(lo);
      if (it != res.begin()) --it;
      for (; it != res.end() && it->first < hi; ++it) {   // (before the unmap: what the card kept of these chunks is not valid any more)
        Res& a = it->second;
        if (a.base + a.size <= lo) continue;
        if (a.slot->load(std::memory_order_relaxed) != 0) {
          (void)a.r.sim_launch();   // (nothing is the card's alone any more)
          update_slot(a);
        }
        const auto k = keeps.find(a.base);
        if (k == keeps.end()) continue;
        const uint64_t s = std::max(lo, a.base), e = std::min(hi, a.base + a.size);
        for (uint64_t c = (s - a.base) / kChunkSize; c <= (e - 1 - a.base) / kChunkSize && c < k->second.state.size(); ++c) k->second.lapse(c);
      }
      const CUhandle h = r36ub_pieces.at(lo)->handle;
      if (r36ub_unmap(lo, hi - lo)) {
        r36ub_broken = true;
        break;
      }
      r36ub_release(h);
      r36ub_pieces.remove(lo);
      backing.remove(lo, hi);
      r38sp_host -= hi - lo;
    }
    steady_epoch = ~0ull;
    home_backed_syncs = 0;
  }
  static CUresult r38sp_launch(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned sh, void* s, void** p, void** x) {
    Impl& im = *r38sp_self();
    if (im.r38sp_host && p) im.r38sp_note(f, p, static_cast<uint64_t>(gx) * gy * gz * bx * by * bz);   // (nothing is counted for a program that fits)
    return im.r38sp_real_launch(f, gx, gy, gz, bx, by, bz, sh, s, p, x);
  }
  void r38sp_note(CUfunction f, void** p, uint64_t threads) {
    auto it = r38sp_params.find(f);
    if (it == r38sp_params.end()) {
      std::vector<uint32_t> sizes;
      size_t off = 0, n = 0;
      while (sizes.size() < 256 && r38sp_param_info(f, sizes.size(), &off, &n) == 0) sizes.push_back(static_cast<uint32_t>(n));
      it = r38sp_params.emplace(f, std::move(sizes)).first;
    }
    for (size_t i = 0; i < it->second.size(); ++i)
      for (uint32_t at = 0; at + 8 <= it->second[i]; at += 8) {
        uint64_t v;
        std::memcpy(&v, static_cast<const uint8_t*>(p[i]) + at, 8);
        if (v >= window_base && v < layout.hi) r38sp_heat.use(v, threads);
      }
    r38sp_count();
  }
  // A library call (its launches are the library's own, not seen here): its operands are read whole.
  template <class Regions>
  void r38sp_note_lib(const Regions& regions) {
    if (!r38sp_real_launch || !r38sp_host) return;
    for (const auto& r : regions) r38sp_heat.use(r.addr, r.span() / r38sp::kPerThread + 1);
    ++r38sp_libs;
    r38sp_count();
  }
  // What a graph's replay makes again on the card is not seen launch by launch: it counts as more of what was seen (r38sp::Seen).
  void r38sp_count() {
    r38sp_seen.launch(r26s.replay_nodes);
    r38sp_look();
  }
  void r38sp_note_replay() {   // (a decode may be nothing but replays)
    if (!r38sp_real_launch || !r38sp_host) return;
    r38sp_seen.replays(r26s.replay_nodes);
    r38sp_look();
  }
  r38sp::Told r38sp_told;
  void r38sp_tell(bool last) {
    if (r38sp_gave_up || !r38sp_told.now(r38sp_host, last)) return;
#ifdef VGPU_R38SP_NOTICE
    if (r38nt::on()) r38nt::emit(STDERR_FILENO, r38nt::line(r38sp::hosted_text(r38sp_card_total, r36ub_pieces.bytes(false), r38sp_host)));
#endif
  }
  void r38sp_look() {
    r38sp_launches = r38sp_seen.all();
    if (r38sp_launches < r38sp_next || r38sp_moving) return;
    r38sp_tell(false);
    r38sp_next = r38sp::next_look(r38sp_launches);
    r38sp_rebalance();
  }

  uint64_t r38sp_card_free() const {
    size_t freeb = 0, total = 0;
    api.cuMemGetInfo(&freeb, &total);
    if (const uint64_t m = r38sp::sw().card_max) {
      const uint64_t used = r36ub_pieces.bytes(false);
      return std::min<uint64_t>(freeb, m > used ? m - used : 0);
    }
    return freeb;
  }
  uint64_t r38sp_host_free() const {
    uint64_t total = 0, avail = 0;
    r38sp_meminfo(&total, &avail);
    const uint64_t left = r38sp_host_total > r38sp_host ? r38sp_host_total - r38sp_host : 0;
    return std::min(left, avail > r38sp::kHostFloor ? avail - r38sp::kHostFloor : 0);
  }
  CUresult r38sp_create(CUhandle* h, uint64_t bytes, bool host) {
    CUmemAllocationProp prop = {};
    prop.type = 1;                       // CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = host ? 2 : 1;   // CU_MEM_LOCATION_TYPE_HOST, _DEVICE
    prop.location.id = host ? 0 : card_dev;
    return api.cuMemCreate(h, bytes, &prop, 0);
  }
  CUresult r38sp_map(uint64_t at, uint64_t bytes, CUhandle h) {
    CUmemAccessDesc ad = {};
    ad.location.type = 1;
    ad.location.id = card_dev;
    ad.flags = 3;
    CUresult r = api.cuMemMap(at, bytes, 0, h, 0);
    if (!r && (r = api.cuMemSetAccess(at, bytes, &ad, 1))) r36ub_unmap(at, bytes);
    return r;
  }
  // r36ub_back when the switch is on: all of [lo, hi) or nothing (the shared blocks are gone from it already).
  bool r38sp_back(uint64_t lo, uint64_t hi) {
    std::vector<r38sp::Part> parts;
    if (!r38sp::place(lo, hi, kGranule, r38sp_card_total, r38sp_card_free(), kWindowReserve, r38sp_host_free(), &parts)) {
      r36ub_collect(1);
      r37fill_holes();
      if (!r38sp::place(lo, hi, kGranule, r38sp_card_total, r38sp_card_free(), kWindowReserve, r38sp_host_free(), &parts)) {
        r38sp_give_up(backing.bytes() + hi - lo);
        return false;
      }
    }
    size_t done = 0;
    for (; done < parts.size(); ++done) {
      r38sp::Part& p = parts[done];
      CUhandle h;
      CUresult r = r38sp_create(&h, p.hi - p.lo, p.host);
      if (r && !p.host && r38sp_host_free() >= p.hi - p.lo) {   // (another process took the card's room meanwhile)
        p.host = true;
        r = r38sp_create(&h, p.hi - p.lo, true);
      }
      if (!r && (r = r38sp_map(p.lo, p.hi - p.lo, h))) r36ub_release(h);
      if (r) {
        if (logging()) std::fprintf(stderr, "host_gpu: mapping 0x%llx + %llu MiB of %s memory failed (%d)\n", static_cast<unsigned long long>(p.lo), static_cast<unsigned long long>((p.hi - p.lo) >> 20), p.host ? "host" : "card", r);
        break;
      }
      r36ub_pieces.add(p.lo, p.hi, h, p.host);
      if (p.host) r38sp_host += p.hi - p.lo;
    }
    if (done < parts.size()) {
      for (size_t k = 0; k < done; ++k) {
        const r38sp::Part& p = parts[k];
        const CUhandle h = r36ub_pieces.at(p.lo)->handle;
        if (r36ub_unmap(p.lo, p.hi - p.lo)) r36ub_broken = true;
        r36ub_release(h);
        r36ub_pieces.remove(p.lo);
        if (p.host) r38sp_host -= p.hi - p.lo;
      }
      r38sp_give_up(backing.bytes() + hi - lo);
      return false;
    }
    r38sp_host_most = std::max(r38sp_host_most, r38sp_host);
    api.cuMemsetD8(lo, 0, hi - lo);
    r36ub_mapped += hi - lo;
    r36ub_most = std::max(r36ub_most, backing.bytes() + hi - lo);
    return true;
  }

  // The part at p changes place with its bytes (the card has been waited for). False: it is where it was; r38sp_broken: nothing more is moved.
  bool r38sp_move(const r38sp::Part& p) {
    const uint64_t n = p.hi - p.lo;
    if (!r38sp_scratch && api.cuMemAddressReserve(&r38sp_scratch, r38sp::kBig, 0, 0, 0)) {
      r38sp_scratch = 0;
      r38sp_broken = true;
      return false;
    }
    CUhandle h;
    if (r38sp_create(&h, n, !p.host)) return false;
    if (r38sp_map(r38sp_scratch, n, h)) {
      r36ub_release(h);
      return false;
    }
    CUresult r = api.cuMemcpyDtoD(r38sp_scratch, p.lo, n);
    if (!r) r = api.cuCtxSynchronize();
    if (r36ub_unmap(r38sp_scratch, n)) r38sp_broken = true;
    if (r || r38sp_broken) {
      r38sp_broken = true;
      r36ub_release(h);
      return false;
    }
    const CUhandle old = r36ub_pieces.at(p.lo)->handle;
    if (r36ub_unmap(p.lo, n)) {
      r38sp_broken = true;
      r36ub_release(h);
      return false;
    }
    if (r38sp_map(p.lo, n, h)) {   // (the old memory goes back in its place)
      r38sp_broken = true;
      r36ub_release(h);
      if (r38sp_map(p.lo, n, old)) throw Error(Err::Internal, "host_gpu: a part of the program's memory could not be mapped on the card again (VGPU_HOST_GPU_SPLIT_MOVE=0 moves none)");
      return false;
    }
    r36ub_release(old);
    r36ub_pieces.add(p.lo, p.hi, h, !p.host);
    if (p.host) r38sp_host -= n;
    else r38sp_host += n;
    return true;
  }
  void r38sp_rebalance() {
    if (!r38sp_on() || r38sp_broken || r36ub_broken || !r36ub_can() || !layout.known) return;
    const auto t0 = std::chrono::steady_clock::now();
    r38sp_moving = true;
    std::vector<r38sp::Part> parts;
    for (const auto& [lo, p] : r36ub_pieces.all())
      if (lo >= backing.run_end && p.hi - lo <= r38sp::kBig) parts.push_back({lo, p.hi, p.host});
    auto live = layout.ranges;
    std::sort(live.begin(), live.end());
    const uint64_t freeb = r38sp_card_free(), keep = std::max<uint64_t>(kWindowReserve, r38sp::settled(r38sp_card_total));
    const r38sp::Moves m = r38sp::plan(parts, r38sp_heat.of(parts, live, r38sp_seen.weight()), freeb > keep ? freeb - keep : 0);
    r38sp_heat.halve();
    r38sp_seen.halve();
    const uint64_t in0 = r38sp_in, away0 = r38sp_away;
    if (!m.in.empty() && !api.cuCtxSynchronize()) {
      size_t a = 0;
      for (const size_t i : m.in) {   // (room is made as it is needed)
        const uint64_t need = parts[i].hi - parts[i].lo;
        while (!r38sp_broken && a < m.away.size() && r38sp_card_free() < need + keep) {
          const r38sp::Part& p = parts[m.away[a++]];
          if (r38sp_move(p)) r38sp_away += p.hi - p.lo;
        }
        if (r38sp_broken) break;
        if (r38sp_move(parts[i])) r38sp_in += need;
      }
      r38sp_host_most = std::max(r38sp_host_most, r38sp_host);
    }
    ++r38sp_rounds;
    r38sp_moving = false;
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    r38sp_s += s;
    if (logging())
      std::fprintf(stderr, "host_gpu: split: after %llu launches %.1f MiB to the card, %.1f MiB to the host, %zu addresses, %.3f s\n", static_cast<unsigned long long>(r38sp_launches), (r38sp_in - in0) / 1048576.0,
                   (r38sp_away - away0) / 1048576.0, r38sp_heat.size(), s);
  }
  void r38sp_summary() {
    if (!r38sp_ready) return;
    r38sp_tell(true);
    std::fprintf(stderr, "host_gpu_window_split: on=1 host_mib=%.1f host_most_mib=%.1f host_max_mib=%.1f card_mib=%.1f launches=%llu library_calls=%llu addresses=%zu rounds=%llu to_card_mib=%.1f to_host_mib=%.1f move_s=%.3f broken=%d gave_up=%d aside=%llu trips=%llu lost_s=%.3f trips_run_s=%.3f lost=%d mark=%s pace=%.1f/%.1f refused=%llu/%llu undone=%zu\n",
                 r38sp_host / 1048576.0, r38sp_host_most / 1048576.0, r38sp_host_total / 1048576.0, r36ub_pieces.bytes(false) / 1048576.0, static_cast<unsigned long long>(r38sp_launches),
                 static_cast<unsigned long long>(r38sp_libs), r38sp_heat.size(), static_cast<unsigned long long>(r38sp_rounds), r38sp_in / 1048576.0, r38sp_away / 1048576.0, r38sp_s, r38sp_broken ? 1 : 0, r38sp_gave_up ? 1 : 0,
                 static_cast<unsigned long long>(r38sp_asides), static_cast<unsigned long long>(r39sg_loss.trips), r39sg_loss.lost_s, r39sg_loss.run_s, r39sg_gave ? 1 : 0,
                 r38sp_mark == r38sp::Mark::Lost ? "lost" : r38sp_mark == r38sp::Mark::Keep ? "keep" : "none", r39sg_before.rate(), r39sg_after.rate(),
                 static_cast<unsigned long long>(r39sg_share.r), static_cast<unsigned long long>(r39sg_share.n), r39sg_undone);
  }
