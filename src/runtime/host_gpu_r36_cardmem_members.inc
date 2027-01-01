  // ---- round 36 part V7 (patch 0185, docs/gcnfno-r36.md; vgpu/host_gpu_r36_cardmem.hpp): VGPU_HOST_GPU_CARDMEM ----
  // Included in Runtime::Impl's body by host_gpu_r29_thin_members.inc, whose path (r29thin_ask, r29thin_span, r29thin_mark) these use.
  struct R36CmStats {
    uint64_t fills = 0, fill_bytes = 0, fill_left = 0, kept_ok = 0, not_barred = 0;   // (mu held)
  } r36cm_st;
  int r36cm_sim_pull = 0;   // (mu held) a pull for a launch the simulator runs: the one that bars a chunk under the part `bar`
  struct R36CmSimPull {
    int& n;
    explicit R36CmSimPull(int& v) : n(v) { ++n; }
    ~R36CmSimPull() { --n; }
  };
  // The card wrote [first, last] by a copy or a fill: kept chunks lapse (R28SettleOps::to_card does so for a library's results).
  void r36cm_lapse(const Res& a, const ChunkSpan& sp) {
    if (!r36cm::parts().keep) return;
    const auto k = keeps.find(a.base);
    if (k == keeps.end()) return;
    for (uint64_t c = sp.first; c <= sp.last && c < k->second.state.size(); ++c)
      if (k->second.state[c] == Keep::kKept || k->second.state[c] == Keep::kShared) k->second.lapse(c), ++r36cm_st.kept_ok;
  }
  bool r36cm_exact_reads() const { return r29thin_on.load(std::memory_order_relaxed) && r36cm::parts().read; }
  bool r36cm_fill(MemoryManager* mem, uint64_t dst, uint8_t byte, uint64_t len) {
    if (!r29thin::wanted(r29thin_ask(mem, len)) || !api.cuMemsetD8) return false;
    ChunkSpan sp;
    {
      std::shared_lock<GateLock> g(mu);
      if (!r29thin_span(dst, len, &sp)) return false;
    }
    std::lock_guard<GateLock> g(mu);
    Res* a = r29thin_span(dst, len, &sp);   // (decided again under the exclusive lock, as r29thin_write)
    if (!a || dead || !r29thin::wanted(r29thin_ask(mem, len)) || r29thin_pulled_before(*a, sp)) {
      ++r36cm_st.fill_left;
      return false;
    }
    InternalScope internal;
    r26_thread_enter();
    api.cuCtxSetCurrent(ctx);
    if (api.cuMemsetD8(dst, byte, len)) {   // (nothing of the runtime changed: the old way fills the same bytes)
      ++r29thin_st.failed;
      return false;
    }
    r29thin_mark(*a, sp);
    r29thin_note_wrote(*a, sp);
    if (!inflight) inflight_kernel = "a fill queued on the card (VGPU_HOST_GPU_CARDMEM)";
    inflight = true;
    ++r36cm_st.fills;
    r36cm_st.fill_bytes += len;
    return true;
  }
  void r36cm_summary() const {
    const r36cm::Parts& p = r36cm::parts();
    if (!p.any()) return;
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    std::fprintf(stderr, "host_gpu_cardmem: on=1 keep=%d bar=%d fill=%d read=%d queue=%d lazy=%d fills=%llu fill_bytes=%llu fill_left=%llu kept_ok=%llu not_barred=%llu exact_reads=%llu\n", p.keep, p.bar, p.fill, p.read, p.queue, p.lazy,
                 ull(r36cm_st.fills), ull(r36cm_st.fill_bytes), ull(r36cm_st.fill_left), ull(r36cm_st.kept_ok), ull(r36cm_st.not_barred), ull(r28memtrack_st.exact_reads));
  }
