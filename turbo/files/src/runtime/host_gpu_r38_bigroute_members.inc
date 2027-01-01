  // ---- round 38 part A (docs/bigroute-r38.md, patch 0217): VGPU_HOST_GPU_BIGROUTE, a program larger than the card (vgpu/host_gpu_r38_bigroute.hpp) ----------------------
  //
  // Included in Runtime::Impl after the pieces of patch 0194, which it gives back. mu held in all of it.
  r38br::Fit r38br_fit;
  r38br::Worth r38br_worth;
  uint64_t r38br_seen = ~uint64_t{0}, r38br_live = 0, r38br_cap = 0;   // the layout judged last; the live bytes and the capacity when the driver was asked last
  int r38br_cards = 0;
  bool r38br_ever = false;
  std::vector<uint64_t> r38br_pins;   // the allocations of the call being made: nothing of theirs goes
  bool r38br_room = false;
  // Mappings are given back only inside this scope, which names the call's operands: backing the second must not take the first away. Without it the card is full, as before.
  struct R38Room {
    Runtime::Impl& im;
    template <class Ops>
    R38Room(Runtime::Impl& i, const Ops& ops) : im(i) {
      im.r38br_pins.clear();
      for (const auto& o : ops) im.r38br_pins.push_back(o.a->base);
      im.r38br_room = true;
    }
    ~R38Room() { im.r38br_room = false; }
    R38Room(const R38Room&) = delete;
    R38Room& operator=(const R38Room&) = delete;
  };
  double r38br_floor = -1;            // what the cheapest mappings are worth, a byte (-1: ask); a refused matrix is compared with it, and the pieces are listed only now and then
  uint32_t r38br_floor_age = 0;
  uint64_t r38br_kept = 0, r38br_swaps = 0, r38br_out = 0, r38br_out_bytes = 0, r38br_enters = 0;
  double r38br_s = 0, r38br_back_s = 0;
  uint64_t r38br_back = 0;   // what came back from the card when the program outgrew it

  bool r38br_big() const { return r38br_fit.big; }

  bool r38br_can() {
    if (mode != Mode::Turbo || !r38br::process_on() || !vmm || !start_ready || dead || !r36ub_can() || r38br::overflow_host_backed()) return false;
    if (!r38br_cards) {   // (several cards: patch 0063's spread, as before)
      spread_configure();
      int count = 1;
      if (spread.on && api.cuDeviceGetCount) api.cuDeviceGetCount(&count);
      r38br_cards = spread.on ? static_cast<int>(spread_order(card_dev, spread.has_list ? &spread.list : nullptr, count).size()) : 1;
    }
    return r38br_cards == 1;
  }
  uint64_t r38br_ask_capacity() {
    size_t freeb = 0, total = 0;
    api.cuCtxSetCurrent(ctx);
    if (api.cuMemGetInfo(&freeb, &total)) return 0;
    return std::max<uint64_t>(r38br::capacity(freeb, backing.bytes(), kWindowReserve), 1);   // (1: a card with nothing left; 0 is "the driver did not answer")
  }
  // The card is asked again at the next judgement: it had less than it said, or some time has passed.
  void r38br_again() { r38br_seen = ~uint64_t{0}, r38br_cap = 0; }
  // The one place that says whether the live memory fits: once for each layout, from synced_layout.
  void r38br_judge(const LayoutCache& l) {
    if (r38br_seen == l.syncs) return;
    if (!r38br_can()) {
      if (r38br_fit.big) r38br_fit.big = false;
      return;
    }
    r38br_seen = l.syncs;
    if (!r38br_cap || l.total > r38br_cap || (l.total > r38br_live ? l.total - r38br_live : r38br_live - l.total) > (512ull << 20)) r38br_cap = r38br_ask_capacity(), r38br_live = l.total;
    const bool was = r38br_fit.big;
    if (r38br_fit.update(l.total, r38br_cap) == was) return;
    steady_epoch = ~0ull;
    home_backed_syncs = 0;
    if (was) {
      if (logging()) std::fprintf(stderr, "host_gpu: the live memory (%.1f GiB) fits the card again\n", l.total / 1073741824.0);
      return;
    }
    ++r38br_enters;
    if (!r38br_ever) r38br_forget_run();
    r38br_ever = true;
    if (r36tf_state == R36Tf::Card) r36tf_leave();   // (patch 0183: a PyTorch program's first run began on the card; it pushed 39.8 GiB on a T4 and had 32,978 of 32,990 launches refused)
    r36tf_done();
    all_on = r27_cpu_work = false;
    // What the card holds comes back now, whole, and stays there as a kept copy. Left to its first touch (patch 0072) it came back page by page and then went to the card again.
    if (gate_mem && gate_mem->card_resident_count().load(std::memory_order_relaxed) > 0) {
      const uint64_t pulled = stats.pulled_bytes;
      const auto t0 = std::chrono::steady_clock::now();
      r28memtrack_card_side();
      const bool lazy = std::exchange(r28memtrack_sw.lazy, false);
      reset_for_simulator();
      r28memtrack_sw.lazy = lazy;
      r38br_back = stats.pulled_bytes - pulled;
      r38br_back_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    if (logging()) std::fprintf(stderr, "host_gpu: the live memory (%.1f GiB) does not fit the card (%.1f GiB): the kernels run in the simulator, the libraries' products in most use on the card\n",
                                l.total / 1073741824.0, r38br_cap / 1073741824.0);
    r38nt::say(r38nt::Cause::kNoFit, r38nt::no_fit(l.total, limits.memory_total, r38br_cap > backing.bytes() ? r38br_cap - backing.bytes() : 0));
  }
  // From the router, for every launch: the program may have freed memory since (only synced_layout sees that, and nothing else calls it while launches stay in the simulator).
  uint32_t r38br_ticks = 0;
  r27::Policy r38br_route(r27::Policy p) {
    if (!r38br_fit.big) return p;
    const uint32_t t = ++r38br_ticks;
    if ((t & 4095) == 0) r38br_again();   // (another process may have given memory back, or taken more)
    if ((t & 255) == 0 && gate_mem && (r38br_seen == ~uint64_t{0} || gate_mem->card_layout_generation() != layout.gen)) r38br_judge(synced_layout(*gate_mem, vmm));
    return r38br_fit.big ? r27::kCpu : p;
  }
  // The run measures neither policy: what an earlier checkpoint of it wrote goes from the router's record, and nothing is written later (r28route2_save).
  void r38br_forget_run() {
    if (!r28route2 || !r27 || !r27_table_on || !r27_table_read) return;
    r38rf::File t(r28route2_path(), r29r3_on, r38rf_on);   // (patch 0231: the other programs' records stay as they are, in their order)
    if (!t.find(r27_sig)) return;
    t.erase(r27_sig);
    (void)t.write(r27_dir);
  }

  uint64_t r38br_gap(uint64_t lo, uint64_t hi) const {
    lo = lo / kGranule * kGranule, hi = (hi + kGranule - 1) / kGranule * kGranule;
    uint64_t have = 0;
    auto it = backing.sparse.upper_bound(lo);
    if (it != backing.sparse.begin()) --it;
    for (; it != backing.sparse.end() && it->first < hi; ++it)
      if (it->second > lo) have += std::min(hi, it->second) - std::max(lo, it->first);
    return hi - lo - have;
  }
  template <class F>
  void r38br_allocs(uint64_t lo, uint64_t hi, F&& f) {   // the tracked allocations with a byte in [lo, hi)
    auto it = res.upper_bound(lo);
    if (it != res.begin()) --it;
    for (; it != res.end() && it->first < hi; ++it)
      if (it->first + it->second.size > lo) f(it->second);
  }
  std::vector<r38br::Piece> r38br_pieces() {
    std::vector<r38br::Piece> out;
    r36ub_pieces.each([&](uint64_t lo, uint64_t hi) {
      if (lo < backing.run_end) return;
      r38br::Piece p{lo, hi - lo, 0};
      bool pinned = false;
      r38br_allocs(lo, hi, [&](Res& a) {
        p.worth += r38br_worth.of(a.base);
        pinned = pinned || std::find(r38br_pins.begin(), r38br_pins.end(), a.base) != r38br_pins.end();
      });
      if (!pinned) out.push_back(p);
    });
    return out;
  }

  // A library product of a program that does not fit: 0 the CPU, 1 the measured rule decides, 2 the card (its matrix takes the place of others).
  // The matrix is the largest operand that is only read; the smaller ones always get room.
  template <class Spans>
  int r38br_admit(const Spans& spans, const RateBook& book, RatePath path, int64_t rows, double work) {
    if (!r38br_fit.big) return 1;
    const R38Room pins(*this, spans);
    const Res* a = nullptr;
    uint64_t most = 0;
    for (const auto& s : spans)
      if (s.r->read && !s.r->write && s.r->span() > most) a = s.a, most = s.r->span();
    if (!a) return 1;
    const RateCell& c = book.cell(path, rows, work);
    const double host_s = c.host.n ? c.host.estimate() * work : static_cast<double>(most) / 1e10;   // (not measured yet: the matrix read once by the CPU)
    r38br_worth.note(a->base, host_s - (c.card.n ? c.card.estimate() * work : 0));
    const uint64_t need = r38br_gap(a->base, a->base + a->size);
    if (!need) return 1;
    const uint64_t held = backing.bytes() + r38br::kRoom;
    if (held + need <= r38br_cap) return 1;
    if (need + r38br::kRoom > r38br_cap) return ++r38br_kept, 0;   // (larger than the card)
    const uint64_t lack = held + need - r38br_cap;
    const double mine = r38br_worth.of(a->base), copy_s = static_cast<double>(need) / book.move_per_s;
    if (r38br_floor < 0 || ++r38br_floor_age >= 64 || r38br::worth_swapping(mine, r38br_floor * static_cast<double>(lack), copy_s)) {
      double worth = 0;
      r38br::victims(r38br_pieces(), lack, &worth);
      r38br_floor = worth / static_cast<double>(lack);
      r38br_floor_age = 0;
    }
    if (!r38br::worth_swapping(mine, r38br_floor * static_cast<double>(lack), copy_s)) return ++r38br_kept, 0;
    ++r38br_swaps;
    return 2;
  }

  // From r36ub_back, when the card has no room for a range an admitted call needs: the mappings worth least go. What the card alone holds of them comes back first.
  bool r38br_make_room(uint64_t need) {
    if (!r38br_fit.big || !r38br_room) return r38br_again(), false;   // (a card that was judged large enough and is not any more)
    size_t freeb = 0, total = 0;
    api.cuMemGetInfo(&freeb, &total);
    if (window_fits(need, freeb)) return true;
    const auto t0 = std::chrono::steady_clock::now();
    double worth = 0;
    const auto go = r38br::victims(r38br_pieces(), need + kWindowReserve - freeb, &worth);
    pull_for_copy();
    if (dead || api.cuCtxSynchronize()) return false;
    for (const r38br::Piece& p : go) {
      const uint64_t lo = p.lo, hi = p.lo + p.bytes;
      const CUhandle h = r36ub_pieces.at(lo)->handle;
      r38br_allocs(lo, hi, [&](Res& a) {   // (before the unmap: whatever happens to it, these chunks are pushed again)
        if (a.slot->load(std::memory_order_relaxed) != 0) {
          (void)a.r.sim_launch();   // (nothing is the card's alone after pull_for_copy)
          update_slot(a);
        }
        const auto k = keeps.find(a.base);
        if (k == keeps.end()) return;
        const uint64_t s = std::max(lo, a.base), e = std::min(hi, a.base + a.size);
        for (uint64_t c = (s - a.base) / kChunkSize; c <= (e - 1 - a.base) / kChunkSize && c < k->second.state.size(); ++c) k->second.lapse(c);
      });
      if (r36ub_unmap(lo, hi - lo)) {
        r36ub_broken = true;
        break;
      }
      r36ub_release(h);
      r36ub_pieces.remove(lo);
      backing.remove(lo, hi);
      ++r38br_out;
      r38br_out_bytes += p.bytes;
    }
    steady_epoch = ~0ull;
    home_backed_syncs = 0;
    r38br_floor = -1;
    r38br_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    api.cuMemGetInfo(&freeb, &total);
    if (window_fits(need, freeb)) return true;
    return r38br_again(), false;
  }
  void r38br_summary() const {
    if (!r38br::process_on()) return;
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    std::fprintf(stderr, "host_gpu_bigroute: on=1 big=%d entered=%llu live_mib=%.1f capacity_mib=%.1f backed_mib=%.1f matrices=%zu kept=%llu swaps=%llu given_back=%llu given_back_mib=%.1f s=%.6f first_back_mib=%.1f first_back_s=%.6f\n", r38br_fit.big ? 1 : 0,
                 ull(r38br_enters), layout.total / 1048576.0, r38br_cap / 1048576.0, backing.bytes() / 1048576.0, r38br_worth.size(), ull(r38br_kept), ull(r38br_swaps), ull(r38br_out), r38br_out_bytes / 1048576.0, r38br_s, r38br_back / 1048576.0, r38br_back_s);
  }
