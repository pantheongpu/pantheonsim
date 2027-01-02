  // ---- round 29 part C (patch 0093, docs/thin-r29.md; vgpu/host_gpu_r29_thin.hpp): copies into and inside memory the card holds, on the card ----
  //
  // VGPU_HOST_GPU_THIN=1 (off unless set). Called by the shim's cudaMemcpy with the API lock held and mu not held (as the gate's before_access and part
  // AA's r28pf_read). The copy is queued on the card's default stream, where every launch, graph and library call of this runtime is queued, so it runs
  // after them and before anything queued later; nothing waits for the card here (no settle), and `inflight` is set, so the next access that needs the
  // card's bytes waits for it as for a queued launch.
  std::atomic<bool> r29thin_on{false};   // (atomic: round 36 part C4, the router's card policy may turn it on while another thread copies)
  struct R29ThinStats {
    uint64_t writes = 0, write_bytes = 0, copies = 0, copy_bytes = 0, both_to_card = 0, failed = 0, print_queued = 0;   // (mu held)
    uint64_t left_pulled = 0, pulled_back = 0, let_go = 0;   // (mu held) writes refused for a chunk the simulator read back; chunks this path wrote that a pull read
    std::atomic<uint64_t> left_state{0}, left_off{0};   // (counted with mu not held, or shared)
  } r29thin_st;
  // Chunks (by address) this path wrote on the card, and those of them a pull then brought back for the simulator (a launch it ran, a read of the
  // program's): a write to those goes the old way from then on, so the simulator's next read finds its own bytes instead of pulling them again.
  // (round 36 part C4, patch 0166: under VGPU_HOST_GPU_CARDSTAY's part `copy` not for good, vgpu/host_gpu_r36_cardstay.hpp PulledBack)
  std::unordered_set<uint64_t> r29thin_wrote;
  r36cs::PulledBack r29thin_back;
#include "host_gpu_r37_fwspeed_members.inc"   // (round 37 part G, patch 0201: VGPU_HOST_GPU_FWSPEED)
#include "host_gpu_r36_cardmem_members.inc"   // (round 36 part V7, patch 0185: VGPU_HOST_GPU_CARDMEM)
  void r29thin_pulled(const Res& a, const std::vector<uint64_t>& idx) {   // (pull_chunks, mu held)
    if (!r29thin_on || r29thin_wrote.empty()) return;
    if (r36cm::parts().bar && !r36cm_sim_pull) {   // (patch 0185: read by the program or by a call on the host, not by a launch of the simulator's)
      ++r36cm_st.not_barred;
      return;
    }
    for (uint64_t c : idx)
      if (r29thin_wrote.count(a.base + c * kChunkSize) && r29thin_back.pulled(a.base + c * kChunkSize)) ++r29thin_st.pulled_back;
  }
  bool r29thin_pulled_before(const Res& a, const ChunkSpan& sp) {
    if (r29thin_back.empty() || r36lp_copies_stay()) return false;   // (round 36 part U7, patch 0184)
    bool barred = false;
    for (uint64_t c = sp.first; c <= sp.last && !barred; ++c) barred = r29thin_back.barred(a.base + c * kChunkSize);
    if (barred)
      for (uint64_t c = sp.first; c <= sp.last; ++c) r29thin_st.let_go += r29thin_back.refused(a.base + c * kChunkSize, r36cs::copy_on()) ? 1 : 0;
    return barred;
  }
  void r29thin_note_wrote(const Res& a, const ChunkSpan& sp) {
    for (uint64_t c = sp.first; c <= sp.last; ++c) r29thin_wrote.insert(a.base + c * kChunkSize), r29thin_back.wrote(a.base + c * kChunkSize);
  }
  void r29thin_init() {
    if (mode == Mode::Turbo && r29thin::env_on()) r29thin_on = true;   // (else as it is: the router, made before this, may have chosen the card already)
  }
  // Round 36 part C4 (patch 0166, VGPU_HOST_GPU_CARDSTAY's part `copy`): the router's card policy brings this switch, as VGPU_HOST_GPU_ALL=1 does, and
  // takes it away when it leaves (a program back in the simulator would find its copies' chunks on the card and pull each one).
  bool r36cs_thin = false, r36cs_said = false;   // (mu held, or before the runtime has a second thread) on by this, said once
  void r36cs_card(bool card) {
    if (!card) {
      if (r36cs_thin) r36cs_thin = false, r29thin_on = false;
      return;
    }
    if (r29thin_on || mode != Mode::Turbo || !r36cs::copy_on() || std::getenv("VGPU_HOST_GPU_THIN")) return;
    r29thin_on = r36cs_thin = true;
    if (!r36cs_said && (logging() || !quiet())) std::fprintf(stderr, "host_gpu_cardstay: the card policy turned on thin=1\n");
    r36cs_said = true;
  }
  // A launch or a card graph whose kernels can print (ggml's reach vprintf on a path for GPUs they were not built for) is queued and not waited for: the
  // driver prints the card's lines at the next synchronisation (settle: the program's synchronize, an access of the simulator's, the process's end), which
  // is where CUDA prints them. Without the switch each such launch and replay was waited for at once, and the card idled while the host worked.
  // (round 36 part K5, docs/prefill-r36.md: VGPU_HOST_GPU_PRINTQ=1 asks for this without the copies below)
  const bool r36pf_printq = r36pf::printq_on();
  bool r29thin_print_queued() {
    if (!r29thin_on && !(r36pf_printq && mode == Mode::Turbo)) return false;
    ++r29thin_st.print_queued;
    return true;
  }
  r29thin::Ask r29thin_ask(const MemoryManager* mem, uint64_t len) const {
    r29thin::Ask ask;
    ask.on = r29thin_on, ask.turbo = mode == Mode::Turbo, ask.resident = resident && gate_mem == mem, ask.verify = verify != 0, ask.dead = dead;
    ask.sample_copy = exec::g_sample_copy.load(std::memory_order_relaxed), ask.lazy = r28memtrack_lazy != nullptr && !r36cm::parts().lazy;   // (round 37 part B: beside them, chunk by chunk)
    ask.len = len;
    return ask;
  }
  // The allocation that holds all of [addr, addr + len) when the card holds every chunk of it. mu held (shared or not).
  Res* r29thin_span(uint64_t addr, uint64_t len, ChunkSpan* span) {
    auto it = res.upper_bound(addr);
    if (it == res.begin()) return nullptr;
    Res& a = std::prev(it)->second;
    if (a.slot->load(std::memory_order_relaxed) == 0 || !r29thin::inside(a.base, a.size, addr, len)) return nullptr;
    const ChunkSpan sp = chunk_span(a.base, a.size, addr, len);
    if (!sp.any || !r29thin::card_holds(sp.first, sp.last, a.r.chunks(), [&](uint64_t c) { return a.r.at(c); })) return nullptr;
    const auto k = r36cm::parts().keep ? keeps.end() : keeps.find(a.base);   // (patch 0185: r29thin_mark lapses them; round 15/25: a chunk kept or shared has its host pages watched; the old way keeps that bookkeeping right)
    if (k != keeps.end())
      for (uint64_t c = sp.first; c <= sp.last && c < k->second.state.size(); ++c)
        if (k->second.state[c] == Keep::kKept || k->second.state[c] == Keep::kShared) return nullptr;
    *span = sp;
    return &a;
  }
  void r29thin_mark(Res& a, const ChunkSpan& sp) {
    r29thin_st.both_to_card += r29thin::mark_written(sp.first, sp.last, [&](uint64_t c) { return a.r.at(c); }, [&](uint64_t c, Where w) { a.r.set(c, w); });
    r36cm_lapse(a, sp);   // (round 36 part V7, patch 0185)
    update_slot(a);
  }
  bool r29thin_write(MemoryManager* mem, uint64_t dst, const void* src, uint64_t len) {
    if (!r29thin::wanted(r29thin_ask(mem, len)) || !api.cuMemcpyHtoDAsync) {
      ++r29thin_st.left_off;
      return false;
    }
    ChunkSpan sp;
    {
      std::shared_lock<GateLock> g(mu);
      if (!r29thin_span(dst, len, &sp)) {
        ++r29thin_st.left_state;
        return false;
      }
    }
    std::lock_guard<GateLock> g(mu);
    Res* a = r29thin_span(dst, len, &sp);   // (decided again under the exclusive lock: another thread may have changed the chunks)
    if (!a || dead || !r29thin::wanted(r29thin_ask(mem, len))) {
      ++r29thin_st.left_state;
      return false;
    }
    if (r29thin_pulled_before(*a, sp)) {
      ++r29thin_st.left_pulled;
      return false;
    }
    InternalScope internal;
    r26_thread_enter();
    api.cuCtxSetCurrent(ctx);
    if (api.cuMemcpyHtoDAsync(dst, r37fw_source(src, len), len, nullptr)) {   // (nothing of the runtime changed: the old way writes the same bytes)
      ++r29thin_st.failed;
      return false;
    }
    r29thin_mark(*a, sp);
    r29thin_note_wrote(*a, sp);
    if (!inflight) inflight_kernel = "a copy queued on the card (VGPU_HOST_GPU_THIN)";
    inflight = true;   // (the next access that reads the card waits for the copy, as for a queued launch: settle)
    ++r29thin_st.writes;
    r29thin_st.write_bytes += len;
    return true;
  }
  bool r29thin_copy(MemoryManager* mem, uint64_t dst, uint64_t src, uint64_t len) {
    if (!r29thin::wanted(r29thin_ask(mem, len)) || (dst < src + len && src < dst + len)) {   // (overlapping ranges: the old way, which reads all of the source first)
      ++r29thin_st.left_off;
      return false;
    }
    ChunkSpan sd, ss;
    {
      std::shared_lock<GateLock> g(mu);
      if (!r29thin_span(dst, len, &sd) || !r29thin_span(src, len, &ss)) {
        ++r29thin_st.left_state;
        return false;
      }
    }
    std::lock_guard<GateLock> g(mu);
    Res* ad = r29thin_span(dst, len, &sd);
    Res* as = r29thin_span(src, len, &ss);
    if (!ad || !as || dead || !r29thin::wanted(r29thin_ask(mem, len))) {
      ++r29thin_st.left_state;
      return false;
    }
    if (r29thin_pulled_before(*ad, sd)) {
      ++r29thin_st.left_pulled;
      return false;
    }
    InternalScope internal;
    r26_thread_enter();
    api.cuCtxSetCurrent(ctx);
    if (api.cuMemcpyDtoD(dst, src, len)) {   // (device to device on the default stream: queued after the work before it; the host does not wait)
      ++r29thin_st.failed;
      return false;
    }
    r29thin_mark(*ad, sd);
    r29thin_note_wrote(*ad, sd);
    if (!inflight) inflight_kernel = "a copy queued on the card (VGPU_HOST_GPU_THIN)";
    inflight = true;
    ++r29thin_st.copies;
    r29thin_st.copy_bytes += len;
    return true;
  }
  void r29thin_summary() const {
    r39tm_summary();   // (round 39, patch 0246)
    r37fw_summary();   // (round 37 part G, patch 0201)
    r36cm_summary();   // (round 36 part V7, patch 0185)
    if (r36pf_printq && mode == Mode::Turbo && !r29thin_on)
      std::fprintf(stderr, "host_gpu_printq: on=1 queued=%llu\n", static_cast<unsigned long long>(r29thin_st.print_queued));
    if (!r29thin_on && !r36cs_said && !r29thin_st.writes) return;   // (r36cs_said: on for a while under the card policy)
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    const R29ThinStats& s = r29thin_st;
    std::fprintf(stderr, "host_gpu_thin: on=1 writes=%llu write_mib=%.2f copies=%llu copy_mib=%.2f both_to_card=%llu left_state=%llu left_off=%llu failed=%llu print_queued=%llu left_pulled=%llu pulled_back=%llu", ull(s.writes),
                 static_cast<double>(s.write_bytes) / (1 << 20), ull(s.copies), static_cast<double>(s.copy_bytes) / (1 << 20), ull(s.both_to_card), ull(s.left_state.load()),
                 ull(s.left_off.load()), ull(s.failed), ull(s.print_queued), ull(s.left_pulled), ull(s.pulled_back));
    if (r36cs::copy_on()) std::fprintf(stderr, " let_go=%llu", ull(s.let_go));
    std::fprintf(stderr, "\n");
  }
