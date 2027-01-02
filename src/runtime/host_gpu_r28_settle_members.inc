  // ---- round 28 part W (patch 0079, docs/settle-r28.md): what comes back before a library call on the card -----------------------------------------
  //
  // vgpu/host_gpu_r28_settle.hpp holds the rule and the protocol (unit tested without a driver); here is the runtime's side of it: the tracked memory
  // as the protocol's `Ops`, and the five places lib_call (0061) and r28libs2_call (0073) ask it. With VGPU_HOST_GPU_SETTLE2 unset every one of them
  // is what the code did before: r28settle_enter is `settle(); reset_for_simulator();`, r28settle_held is `state == Keep::kKept`, r28settle_pre_run
  // is true, r28settle_stays is false and r28settle_exit returns its code. mu is held by every caller (Runtime::lib_call, Runtime::lib2_call).
  const R28SettleSwitches r28settle_sw = r28settle_switches([](const char* n) -> const char* { return vgpu::hostgpu::r28_env(n); });
  R28SettleCall r28settle_st;
  R28SettleStats r28settle_ks;
  CUdeviceptr r28settle_scr = 0;   // card memory for the copies aside of in-place operands (grows; the old one is freed)
  uint64_t r28settle_scr_bytes = 0;
  std::chrono::steady_clock::time_point r28settle_t0;
  bool r28settle_counting() const { return r28settle_sw.on || r28settle_sw.stat; }

  struct R28SettleOps {
    Impl& im;
    MemoryManager& mem;
    static constexpr uint64_t chunk = kChunkSize;
    Res* find(uint64_t addr, uint64_t len) { return len ? im.entry_of(addr, len) : nullptr; }
    static uint64_t base(const Res& a) { return a.base; }
    static uint64_t size(const Res& a) { return a.size; }
    static bool host_only(const Res& a, uint64_t c) { return a.r.at(c) == Where::Host; }
    static bool card_only(const Res& a, uint64_t c) { return a.r.at(c) == Where::Card; }
    bool kept(Res& a, uint64_t c) { return im.keep_of(a).state[c] == Keep::kKept; }
    void judge(Res& a, uint64_t first, uint64_t last) { im.settle_span(a, im.keep_of(a), first, last); }
    uint64_t pull(Res& a, uint64_t first, uint64_t last) {
      const uint64_t before = im.stats.pulled_bytes;
      im.pull_chunks(a, a.r.sim_read(first, last));   // (throws, as every pull does, when the card's memory cannot be read)
      return im.stats.pulled_bytes - before;
    }
    // (as lib_call's own push: each chunk is marked before its bytes are read, so that a write between the two is remembered)
    uint64_t push(Res& a, uint64_t first, uint64_t count) {
      Keep& k = im.keep_of(a);
      im.ptr_buf.resize(count);
      const int pk = mem.card_chunk_ptrs(a.base, first, count, im.ptr_buf.data());
      if (pk) im.ks.marked += keep_mark(im.watch, k, first, first + count - 1, im.ptr_buf.data(), kChunkSize, pk == 1);
      uint64_t pushed = 0;
      for (uint64_t c = first; c < first + count;) {
        const uint64_t n_chunks = std::min<uint64_t>(first + count - c, (32ull << 20) / kChunkSize);
        const uint64_t off = c * kChunkSize, bytes = std::min<uint64_t>(n_chunks * kChunkSize, a.size - off);
        if (!im.push_range(mem, a.base + off, bytes)) return ~uint64_t{0};
        im.stats.pushed_bytes += bytes;
        pushed += bytes;
        c += n_chunks;
      }
      return pushed;
    }
    bool push_finish() { return im.push_finish(); }
    void to_card(Res& a, uint64_t first, uint64_t last) {
      Keep& k = im.keep_of(a);
      for (uint64_t c = first; c <= last && c < k.state.size(); ++c) k.lapse(c);
      a.r.card_launched_writing(first, last);
    }
    void to_host(Res& a, uint64_t first, uint64_t last) {
      Keep& k = im.keep_of(a);
      for (uint64_t c = first; c <= last && c < a.r.chunks(); ++c) {
        if (c < k.state.size()) k.lapse(c);
        if (a.r.at(c) == Where::Both) a.r.set(c, Where::Host);
      }
    }
    // (as after a launch on the card: an allocation that had no card-valid chunk is taken out of the memory manager's lookup memories, so that the
    // next access asks the gate)
    void publish(Res& a) {
      const bool was = a.slot->load(std::memory_order_relaxed) > 0;
      im.update_slot(a);
      if (!was && a.slot->load(std::memory_order_relaxed) > 0) mem.card_void_lookups(std::vector<uint64_t>{a.base});
    }
    bool scratch(uint64_t bytes) {
      if (bytes <= im.r28settle_scr_bytes) return true;
      if (!im.api.cuMemAlloc) return false;
      const uint64_t want = std::max<uint64_t>(bytes, std::max<uint64_t>(im.r28settle_scr_bytes * 2, 4ull << 20));
      CUdeviceptr p = 0;
      if (im.api.cuMemAlloc(&p, want)) return false;
      if (im.r28settle_scr && im.lf.mem_free) im.lf.mem_free(im.r28settle_scr);
      im.r28settle_scr = p;
      im.r28settle_scr_bytes = want;
      return true;
    }
    bool snapshot(uint64_t addr, uint64_t bytes, uint64_t at) { return im.api.cuMemcpyDtoD(im.r28settle_scr + at, addr, bytes) == 0; }
    bool restore(uint64_t addr, uint64_t bytes, uint64_t at) { return im.api.cuMemcpyDtoD(addr, im.r28settle_scr + at, bytes) == 0; }
  };

  // Runtime::lib_call / lib2_call, before the call: its clock and a clean state (a call that threw left its own behind).
  void r28settle_begin() {
    r28settle_st = R28SettleCall{};
    if (!r28settle_counting()) return;
    ++r28settle_ks.calls;
    r28settle_t0 = std::chrono::steady_clock::now();
  }

  // lib_call / r28libs2_call, where the card alone holds chunks (card_resident_count > 0): in place of `settle(); reset_for_simulator();`.
  void r28settle_enter(MemoryManager& mem, const std::vector<LibRegion>& regions, bool verifying, const char* what) {
    if (!r28settle_counting() && !logging()) {
      settle();
      reset_for_simulator();
      return;
    }
    r30libq_settle();   // (queued launches end and their write map is read: the residency below is current; round 30 part F, VGPU_HOST_GPU_LIBQ: a queued call waits only for a due write map)
    R28SettleStats& s = r28settle_ks;
    uint64_t spans = 0, chunks = 0, card = 0;
    for (const LibRegion& r : regions) {
      Res* a = r.span() ? entry_of(r.addr, r.span()) : nullptr;
      if (!a) continue;
      spans += r.span();
      for (uint64_t c = (r.addr - a->base) / kChunkSize, last = (r.addr + r.span() - 1 - a->base) / kChunkSize; c <= last; ++c) {
        chunks += chunk_len(*a, c);
        if (a->r.at(c) == Where::Card) card += chunk_len(*a, c);
      }
    }
    const uint64_t pulled0 = stats.pulled_bytes;
    const auto t0 = std::chrono::steady_clock::now();
    if (r28settle_sw.on) {
      R28SettleOps o{*this, mem};
      vgpu::hostgpu::r28settle_enter(o, r28settle_st, regions, verifying);
      r28settle_st.pulled = 0;   // (counted below, from the pull's own counter)
      ++s.narrow_calls;
    } else {
      reset_for_simulator();
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ++s.held_calls;
    s.settle_s += sec;
    s.settled_bytes += stats.pulled_bytes - pulled0;
    s.operand_bytes += spans;
    s.operand_chunk_bytes += chunks;
    s.operand_card_bytes += card;
    if (logging())
      std::fprintf(stderr, "host_gpu_settle: %s call: %.3f MiB settled in %.3f ms%s; its operands span %.3f MiB (%.3f MiB of chunks, %.3f MiB the card's alone)\n", what,
                   (stats.pulled_bytes - pulled0) / 1048576.0, sec * 1e3, r28settle_sw.on ? " (by its operands)" : "", spans / 1048576.0, chunks / 1048576.0, card / 1048576.0);
  }

  // Whether the card holds chunk `c` of an operand (lib_call's preflight and its push).
  bool r28settle_held(const Res& a, const Keep& k, uint64_t c) const {
    return vgpu::hostgpu::r28settle_held(k.state[c] == Keep::kKept, a.r.at(c) == Where::Host, r28settle_st.narrow);
  }

  // After lib_call's push of the read regions, before the library runs. False: a copy to the card failed (the caller's `broken`).
  bool r28settle_pre_run(MemoryManager& mem, const std::vector<LibRegion>& regions) {
    if (!r28settle_st.narrow) return true;
    R28SettleOps o{*this, mem};
    return vgpu::hostgpu::r28settle_pre_run(o, r28settle_st, regions, r28settle_sw.snap);
  }

  // lib_call's pull loop, for each written region: true when the region stays on the card (`*pull`, the bytes the caller counts as pulled, loses it).
  bool r28settle_stays(MemoryManager& mem, Res& a, uint64_t first, uint64_t last, uint64_t span, uint64_t* pull) {
    if (!r28settle_st.narrow) return false;
    R28SettleOps o{*this, mem};
    if (!vgpu::hostgpu::r28settle_stays(o, r28settle_st, a, first, last, span)) return false;
    *pull -= std::min(*pull, span);
    return true;
  }

  // Runtime::lib_call / lib2_call, with what lib_call / r28libs2_call answered (returned unchanged).
  int r28settle_exit(MemoryManager& mem, const std::vector<LibRegion>& regions, int code) {
    R28SettleStats& s = r28settle_ks;
    R28SettleCall& st = r28settle_st;
    if (st.narrow) {
      InternalScope internal;
      if (dead) {
        // The card's context is gone (the caller's `broken`: a copy or the library's work failed on the card). A narrowed call left chunks the
        // card's alone: as a launch that fails on the card with such data, the process ends; with none, every chunk is the simulator's again.
        st.narrow = false;
        bool card_only_data = false;
        for (const auto& [b, a] : res) card_only_data = card_only_data || a.r.count(Where::Card) > 0;
        if (card_only_data) throw Error(Err::Internal, "host_gpu: a library call failed on the card, which holds data the simulator does not");
        reset_for_simulator();
      } else {
        if (code != 1 && code != 2) {   // (the host path computes: the pulls and the copies back are driver calls of this thread)
          r26_thread_enter();
          api.cuCtxSetCurrent(ctx);
        }
        R28SettleOps o{*this, mem};
        if (!vgpu::hostgpu::r28settle_exit(o, st, regions, code)) {
          dead = true;
          throw Error(Err::Internal, "host_gpu: an operand a refused library call wrote on the card could not be put back, and the card held the only copy");
        }
      }
      s.pushed_bytes += st.pushed;
      s.snapped_bytes += st.snapped;
      s.snaps += st.snapped ? 1 : 0;
      s.restored_bytes += st.restored;
      s.restores += st.restored ? 1 : 0;
      s.stayed_bytes += st.stayed;
      s.host_pulled_bytes += st.host_pulled;
      s.in_place_pulled_bytes += st.pulled;
      if (logging() && (st.pushed || st.snapped || st.restored || st.stayed || st.host_pulled || st.pulled))
        std::fprintf(stderr, "host_gpu_settle: code %d: %.3f MiB stay on the card, %.3f MiB pushed around a result, %.3f MiB copied aside, %.3f MiB put back, %.3f MiB pulled for an in-place "
                             "operand, %.3f MiB pulled for the host path\n",
                     code, st.stayed / 1048576.0, st.pushed / 1048576.0, st.snapped / 1048576.0, st.restored / 1048576.0, st.pulled / 1048576.0, st.host_pulled / 1048576.0);
    }
    if (r28settle_counting()) {
      ++(code == 1 || code == 2 ? s.card : s.host);
      s.call_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - r28settle_t0).count();
    }
    return code;
  }

  void r28settle_summary() const {
    if (!r28settle_counting()) return;
    const R28SettleStats& s = r28settle_ks;
    const auto ull = [](uint64_t x) { return static_cast<unsigned long long>(x); };
    const auto mib = [](uint64_t x) { return static_cast<double>(x) / 1048576.0; };
    std::fprintf(stderr,
                 "host_gpu_settle: on=%d snap=%d calls=%llu card=%llu host=%llu held_calls=%llu narrow_calls=%llu settle_s=%.6f call_s=%.6f settled_mib=%.3f operand_mib=%.3f "
                 "operand_chunk_mib=%.3f operand_card_only_mib=%.3f stayed_mib=%.3f edge_pushed_mib=%.3f snaps=%llu snapped_mib=%.3f restores=%llu restored_mib=%.3f "
                 "in_place_pulled_mib=%.3f host_pulled_mib=%.3f pulled_total_mib=%.3f pushed_total_mib=%.3f\n",
                 r28settle_sw.on ? 1 : 0, r28settle_sw.snap ? 1 : 0, ull(s.calls), ull(s.card), ull(s.host), ull(s.held_calls), ull(s.narrow_calls), s.settle_s, s.call_s,
                 mib(s.settled_bytes), mib(s.operand_bytes), mib(s.operand_chunk_bytes), mib(s.operand_card_bytes), mib(s.stayed_bytes), mib(s.pushed_bytes), ull(s.snaps),
                 mib(s.snapped_bytes), ull(s.restores), mib(s.restored_bytes), mib(s.in_place_pulled_bytes), mib(s.host_pulled_bytes), mib(stats.pulled_bytes),
                 mib(stats.pushed_bytes));
  }
