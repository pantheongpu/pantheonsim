  // ---- round 30 part E (patch 0104, docs/load-r30.md; vgpu/host_gpu_r30_load.hpp): a weight load straight to the card, read by several threads ----
  //
  // VGPU_HOST_GPU_WLOAD=1 / direct / par (off unless set). Called by the shim's cudaMemcpy (host to device) with the API lock held and mu not held, after
  // part C's write_direct declined the copy (VGPU_HOST_GPU_THIN: chunks the card holds already).
  bool r30load_on = false;
  struct R30LoadStats {
    uint64_t direct = 0, direct_bytes = 0, edge_bytes = 0, blocks = 0;   // (mu held, or this thread under the API lock)
    uint64_t left_state = 0, left_shape = 0, failed = 0;
    double direct_s = 0, read_s = 0, wait_s = 0;
  } r30load_st;
  // Pinned blocks of the direct path: the program's bytes are read into one by several threads while the other's copy to the card runs.
  static constexpr uint64_t kR30Block = 64ull << 20, kR30Slice = 4ull << 20;
  struct R30Pipe {
    bool tried = false, ok = false;
    void* buf[2] = {nullptr, nullptr};
    CUevent ev[2] = {nullptr, nullptr};
    bool busy[2] = {false, false};
  } r30load_pipe;
  void r30load_init() {
    const r30load::Switch& s = r30load::sw();
    r30load_on = mode == Mode::Turbo && (s.direct || s.par);
  }
  bool r30load_pipe_ready() {
    if (r30load_pipe.tried) return r30load_pipe.ok;
    r30load_pipe.tried = true;
    if (!api.cuMemHostAlloc || !api.cuMemcpyHtoDAsync || !api.cuEventCreate || !api.cuEventRecord || !api.cuEventSynchronize) return false;
    for (int k = 0; k < 2; ++k)
      if (api.cuMemHostAlloc(&r30load_pipe.buf[k], kR30Block, 0) || api.cuEventCreate(&r30load_pipe.ev[k], 2 /* CU_EVENT_DISABLE_TIMING */)) return false;
    r30load_pipe.ok = true;
    return true;
  }
  // The program's [src, src + n) to the card at `addr`, through the pinned blocks (or, without them, one copy the driver stages); every block's copy is finished when it returns. False: a driver call
  // failed (what reached the card is not vouched for; the caller leaves every chunk as it was and copies the old way).
  bool r30load_to_card(uint64_t addr, const uint8_t* src, uint64_t n) {
    if (!r30load_pipe_ready()) {   // (no pinned blocks: one copy from the program's buffer, which the driver stages itself)
      const auto r0 = std::chrono::steady_clock::now();
      const bool ok = api.cuMemcpyHtoD(addr, src, n) == 0;
      r30load_st.read_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - r0).count();
      return ok;
    }
    const unsigned threads = r30load::sw().threads;
    R30Pipe& p = r30load_pipe;
    int next = 0;
    bool ok = true;
    for (uint64_t at = 0; at < n && ok;) {
      const uint64_t len = std::min(n - at, kR30Block);
      const int k = next;
      next ^= 1;
      if (p.busy[k]) {
        p.busy[k] = false;
        const auto w0 = std::chrono::steady_clock::now();
        ok = api.cuEventSynchronize(p.ev[k]) == 0;
        r30load_st.wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
        if (!ok) break;
      }
      const auto r0 = std::chrono::steady_clock::now();
      uint8_t* dst = static_cast<uint8_t*>(p.buf[k]);
      const unsigned t = r30load::threads_for(len, threads, kR30Slice);
      if (t <= 1) {
        std::memcpy(dst, src + at, len);
      } else {
        exec::run_parallel(t, [&](unsigned i) {
          uint64_t lo = 0, hi = 0;
          r30load::piece(len, t, i, 4096, &lo, &hi);
          if (hi > lo) std::memcpy(dst + lo, src + at + lo, hi - lo);
        });
      }
      r30load_st.read_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - r0).count();
      if (api.cuMemcpyHtoDAsync(addr + at, dst, len, nullptr) || api.cuEventRecord(p.ev[k], nullptr)) {
        ok = false;
        break;
      }
      p.busy[k] = true;
      ++r30load_st.blocks;
      at += len;
    }
    for (int k = 0; k < 2; ++k)
      if (p.busy[k]) {
        p.busy[k] = false;
        const auto w0 = std::chrono::steady_clock::now();
        ok = api.cuEventSynchronize(p.ev[k]) == 0 && ok;
        r30load_st.wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
      }
    return ok;
  }
  r30load::Ask r30load_ask(const MemoryManager* mem, uint64_t len) const {
    r30load::Ask a;
    const r30load::Switch& s = r30load::sw();
    a.direct = r30load_on && s.direct, a.turbo = mode == Mode::Turbo, a.resident = resident, a.all = all_on, a.verify = verify != 0, a.dead = dead;
    a.sample_copy = exec::g_sample_copy.load(std::memory_order_relaxed);
    a.one_device = g_runtimes.load(std::memory_order_relaxed) == 1 && (!gate_mem || gate_mem == mem);
    a.len = len, a.min_bytes = s.min_bytes;
    return a;
  }
  // The direct path. True: the whole copy was made (the chunks it covers whole on the card, the card's alone; the pieces of chunks at its two ends in the
  // simulator's memory, which they share with bytes the copy does not write). False: nothing changed; the caller copies the old way.
  bool r30load_direct(MemoryManager* mem, uint64_t dst, const void* src, uint64_t len) {
    if (!r30load::direct_wanted(r30load_ask(mem, len))) return false;
    if (!await_start()) return false;
    std::lock_guard<GateLock> g(mu);
    if (dead || !r30load::direct_wanted(r30load_ask(mem, len)) || !start_ready) {
      ++r30load_st.left_state;
      return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    InternalScope internal;
    r26_thread_enter();
    api.cuCtxSetCurrent(ctx);
    settle();   // (a launch still queued may write these chunks on the card: it ends first)
    const LayoutCache& lay = synced_layout(*mem, vmm);
    Res* a = entry_of(dst, len);
    uint64_t first = 0, last = 0;
    if (!a || !r30load::whole_chunks(a->base, a->size, dst, len, &first, &last)) {
      ++r30load_st.left_shape;
      return false;
    }
    // The pieces at the two ends go to the simulator's memory: their chunks must be the simulator's alone (a chunk the card holds would need its
    // bytes first: the old way does that through the gate).
    const uint64_t lo = a->base + first * kChunkSize, hi = std::min(a->base + (last + 1) * kChunkSize, a->base + a->size);
    const ChunkSpan all = chunk_span(a->base, a->size, dst, len);
    if ((dst < lo && a->r.at(all.first) != Where::Host) || (dst + len > hi && a->r.at(all.last) != Where::Host)) {
      ++r30load_st.left_state;
      return false;
    }
    if (const auto k = keeps.find(a->base); k != keeps.end())   // (round 15/25: a kept or shared chunk has its host pages watched: the old way)
      for (uint64_t c = all.first; c <= all.last && c < k->second.state.size(); ++c)
        if (k->second.state[c] == Keep::kKept || k->second.state[c] == Keep::kShared) {
          ++r30load_st.left_state;
          return false;
        }
    // The card's memory for the allocation (as a launch on the card backs it).
    const uint64_t base = mem->va_base();
    const bool sparse_window = vmm && (mem->reserved_ranges() != 0 || r36ub::process_on());
    bool backed;
    if (sparse_window) backed = a->base >= base && ensure_range(a->base, a->base + a->size);
    else backed = lay.hi >= base && !(limits.memory_total && lay.hi - base > limits.memory_total) && ensure_mapped(lay.hi);
    if (!backed) {
      ++r30load_st.left_state;
      return false;
    }
    const uint8_t* s = static_cast<const uint8_t*>(src);
    if (!r30load_to_card(lo, s + (lo - dst), hi - lo)) {
      ++r30load_st.failed;
      return false;
    }
    r28memtrack_cancel(*a, first, last - first + 1);   // (round 28 part P: a lazy chunk is never read from the card now)
    if (dst < lo) mem->write(dst, s, lo - dst);   // (a Host chunk: written as the gate would let it be)
    if (dst + len > hi) mem->write(hi, s + (hi - dst), dst + len - hi);
    const bool was = a->slot->load(std::memory_order_relaxed) > 0;
    for (uint64_t c = first; c <= last; ++c) a->r.set(c, Where::Card);
    update_slot(*a);
    if (!was && a->slot->load(std::memory_order_relaxed) > 0) mem->card_void_lookups({a->base});
    ++r30load_st.direct;
    r30load_st.direct_bytes += hi - lo;
    r30load_st.edge_bytes += len - (hi - lo);
    stats.pushed_bytes += hi - lo;
    r30load_st.direct_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
  }
  void r30load_summary() const {
    if (!r30load_on) return;
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    const r30load::Switch& s = r30load::sw();
    std::fprintf(stderr, "host_gpu_wload: direct_on=%d par_on=%d threads=%u direct=%llu direct_mib=%.1f edge_mib=%.1f blocks=%llu direct_s=%.3f read_s=%.3f wait_s=%.3f "
                 "par=%llu par_mib=%.1f left_state=%llu left_shape=%llu failed=%llu pipe=%d\n",
                 s.direct ? 1 : 0, s.par ? 1 : 0, s.threads, ull(r30load_st.direct), r30load_st.direct_bytes / 1048576.0, r30load_st.edge_bytes / 1048576.0,
                 ull(r30load_st.blocks), r30load_st.direct_s, r30load_st.read_s, r30load_st.wait_s, ull(r30load::par_calls()), r30load::par_bytes() / 1048576.0, ull(r30load_st.left_state), ull(r30load_st.left_shape), ull(r30load_st.failed), r30load_pipe.ok ? 1 : 0);
  }
