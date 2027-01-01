  // ---- round 28 part AA (patch 0083, docs/prefill120-r28.md): a program's device-to-host copy answered by the card (vgpu/host_gpu_r28_prefill.hpp) ----
  //
  // VGPU_HOST_GPU_PREFILL120=1 (off unless set). Called by the shim's cudaMemcpy with the API lock held and mu not held (as the gate's before_access).
  bool r28pf_on = false;
  uint64_t r28pf_min = r28pf::kMinBytes;
  struct R28PfStats {
    uint64_t asked = 0, direct = 0, bytes = 0, largest = 0, failed = 0;   // (mu held)
    std::atomic<uint64_t> left_small{0}, left_state{0};   // (counted with mu not held, or shared)
    double s = 0;
  } r28pf_st;
  void r28pf_init() {
    r28pf_on = mode == Mode::Turbo && r28pf::switch_on(std::getenv("VGPU_HOST_GPU_PREFILL120"));
    r28pf_min = r28pf::min_bytes(std::getenv("VGPU_HOST_GPU_PREFILL120_MIN"));
  }
  // The allocation that holds all of [addr, addr + len) when the card may answer a copy of it (r28pf::card_answers). mu held, shared or not.
  Res* r28pf_span(uint64_t addr, uint64_t len, ChunkSpan* span) {
    auto it = res.upper_bound(addr);
    if (it == res.begin()) return nullptr;
    Res& a = std::prev(it)->second;
    if (a.slot->load(std::memory_order_relaxed) == 0 || !r28pf::inside(a.base, a.size, addr, len)) return nullptr;
    const ChunkSpan sp = chunk_span(a.base, a.size, addr, len);
    if (!sp.any || !r28pf::card_answers(sp.first, sp.last, a.r.chunks(), [&](uint64_t c) { return a.r.at(c); })) return nullptr;
    *span = sp;
    return &a;
  }
  // Round 38 part D (patch 0220, docs/ptdecode-r38.md; vgpu/host_gpu_r38_readq.hpp): the copy queued behind the launches, then the one wait for both.
  bool r38rq_on = false;
  r38rq::Stats r38rq_st;
  CUresult (*r38rq_copy)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
  void r38rq_init() { r38rq_on = r38rq::on_with([](const char* n) -> const char* { return std::getenv(n); }); }
  // True: the bytes are the program's. False: the launches have been waited for if the copy was asked for, and the caller copies as before. Throws as settle does. mu held.
  bool r38rq_read(uint64_t addr, void* dst, uint64_t len) {
    if (!r38rq_on) return false;
    if (!r38rq_copy && !(api.lib && (r38rq_copy = reinterpret_cast<decltype(r38rq_copy)>(dlsym(api.lib, "cuMemcpyDtoHAsync_v2"))))) return false;   // (the driver is loaded after r38rq_init)
    r38rq::Ask ask;
    ask.on = true, ask.inflight = inflight, ask.map_due = r26_map_due.load(std::memory_order_acquire), ask.helper = g_r36h != nullptr;
    if (!r38rq::queued(ask)) return false;
    api.cuCtxSetCurrent(ctx);
    const auto t0 = std::chrono::steady_clock::now();
    const CUresult r = r38rq_copy(dst, addr, len, nullptr);
    r27_wait(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());   // (into the program's pageable memory the driver may wait here: the queued units' time, as settle's)
    settle();
    ++(r ? r38rq_st.refused : r38rq_st.queued);
    return r == 0;
  }
  bool r28pf_read(MemoryManager* mem, uint64_t addr, void* dst, uint64_t len) {
    // (round 36 part U7, patch 0184, VGPU_HOST_GPU_LAUNCHPATH: while every launch is the card's, a copy of any size: the old way pulls the whole chunk and
    // the launch after it is an ordinary one. The fifth read of a chunk with no launch in between goes the old way, as part P's small reads do.)
    const bool all = r36lp_copies_stay();
    if (!r28pf_on && !all && !(r38pf_reg_on && r38pf_ranges.holds(reinterpret_cast<uintptr_t>(dst), len))) return false;   // (patch 0219: into a registered buffer, VGPU_HOST_GPU_HOSTREG)
    r28pf::Ask ask;
    ask.on = true, ask.turbo = mode == Mode::Turbo, ask.resident = resident && gate_mem == mem, ask.verify = verify, ask.dead = dead;
    ask.sample_copy = exec::g_sample_copy.load(std::memory_order_relaxed), ask.lazy = r28memtrack_lazy != nullptr && !all, ask.len = len, ask.min = all ? 1 : r28pf_min;   // (a chunk part P reads lazily says Host: not answered here)
    if (!r28pf::wanted(ask)) {
      if (len < r28pf_min) ++r28pf_st.left_small;
      return false;
    }
    if (r26_map_due.load(std::memory_order_acquire)) r26_settle_for_access();   // (as before_access: what queued recorded launches wrote is known first)
    ChunkSpan sp;
    {
      std::shared_lock<GateLock> g(mu);
      if (!r28pf_span(addr, len, &sp)) {
        ++r28pf_st.left_state;
        return false;
      }
    }
    std::lock_guard<GateLock> g(mu);
    if (all && len < r28pf_min) {
      const Res* a = r28pf_span(addr, len, &sp);
      if (!a || !r36lp_reads.take(a->base + sp.first * kChunkSize, stats.card_runs)) return false;
      ++r36lp::g_counts.reads;
    }
    ++r28pf_st.asked;
    const auto t0 = std::chrono::steady_clock::now();
    InternalScope internal;
    r26_thread_enter();
    if (all && len < r28pf_min && r38rq_read(addr, dst, len)) {   // (round 38 part D, patch 0220)
      ++r28pf_st.direct;
      r28pf_st.bytes += len;
      r28pf_st.largest = std::max<uint64_t>(r28pf_st.largest, len);
      r28pf_st.s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      return true;
    }
    settle();   // (the launches queued on the card end first; a failed one throws here, as at the gate's pull)
    if (dead || !r28pf_span(addr, len, &sp)) {   // (decided again: the settle may have marked chunks, another thread may have changed them)
      ++r28pf_st.left_state;
      return false;
    }
    api.cuCtxSetCurrent(ctx);
    if (r38sb_dtoh(dst, addr, len)) {   // (nothing of the runtime's changed: the old way reads the same bytes, and meets the card's error if it is one)
      ++r28pf_st.failed;
      return false;
    }
    ++r28pf_st.direct;
    r28pf_st.bytes += len;
    r28pf_st.largest = std::max<uint64_t>(r28pf_st.largest, len);
    r28pf_st.s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
  }
  void r28pf_summary() const {
    if (r38rq_on) {   // (patch 0220)
      char b[120];
      r38rq::line(r38rq_st, b, sizeof b);
      std::fprintf(stderr, "%s\n", b);
    }
    if (!r28pf_on) return;
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    const R28PfStats& s = r28pf_st;
    std::fprintf(stderr, "host_gpu_prefill120: on=1 min=%llu direct=%llu direct_mib=%.1f largest=%llu left_small=%llu left_state=%llu failed=%llu asked=%llu direct_s=%.6f\n", ull(r28pf_min),
                 ull(s.direct), static_cast<double>(s.bytes) / (1 << 20), ull(s.largest), ull(s.left_small.load()), ull(s.left_state.load()), ull(s.failed), ull(s.asked), s.s);
  }
