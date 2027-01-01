  // ---- round 28 part R (patch 0074, docs/load-r28.md): the card's PTX text prepared ahead of the first forward ---------------------------------------
  //
  // (vgpu/host_gpu_r28_load.hpp has the rules, the record and the workers.) Only with VGPU_HOST_GPU_LOAD=1, in turbo mode. The three calls below stand
  // where module_card and function_for (and part S's r28cold_module) called ptx_card_scan, scan_ptx_for_card and ptx_card_rewrite: each returns a
  // worker's result when one was made from the same text with the same arguments, and otherwise makes the call, as before. They also tell the
  // process's record which fatbins the card was given as PTX and with which arguments, for the next run. mu is held by every caller.
  bool r28load_on = false;
  struct R28LoadStats {
    uint64_t scans = 0, scans_ahead = 0, ptxscans = 0, ptxscans_ahead = 0, rewrites = 0, rewrites_ahead = 0;
    double own_s = 0;   // the calls this thread made itself
  } r28load_st;

  void r28load_init() {
    r28load_on = mode == Mode::Turbo && r28load::process().on;
    // (round 30 part B, patch 0101, VGPU_HOST_GPU_LOADALL: no record; the fatbins registered so far, and every later one, are prepared with the
    // arguments module_card and function_for will pass, as known now; vgpu/host_gpu_r30_ollbig.hpp)
    if (r28load_on && r28load::process().all_wants())
      r28load::process().all_params(r30ollbig::loadall_params(image_sm(), ptxcard_on, sw.printf_off, sw.ptx_vars_unreferenced, sw.assert_off, ptx_record && resident, va_base, kWmapCells));
  }
  struct R28LoadOwn {   // (times a call the launching thread makes itself)
    double& s;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    ~R28LoadOwn() { s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
  };
  // The module's job, if a worker has it: dropped while queued, waited for while it runs. And the module counts as used.
  void r28load_module(const ptx::EntryFn& fn) {
    if (!fn.card || !fn.card->fatbin) return;
    r28load::Process& p = r28load::process();
    p.store.settle(fn.card.get());
    if (uint64_t d = 0; r28load::fatbin_digest(fn.card->fatbin, &d)) p.note_used(d);
  }
  PtxCardScan r28load_scan(const ptx::EntryFn& fn, const std::string& text) {
    if (!r28load_on) return ptx_card_scan(text);
    r28load_module(fn);
    ++r28load_st.scans;
    if (PtxCardScan out; r28load::process().store.scan(text, &out)) {
      ++r28load_st.scans_ahead;
      return out;
    }
    R28LoadOwn own{r28load_st.own_s};
    return ptx_card_scan(text);
  }
  PtxScan r28load_ptxscan(const ptx::EntryFn& fn, const std::string& text, bool printf_off, bool retarget, bool unreferenced_ok, bool assert_off, const std::set<std::string>* at_sim) {
    if (!r28load_on) return scan_ptx_for_card(text, printf_off, retarget, unreferenced_ok, assert_off, at_sim);
    r28load_module(fn);
    r28load::process().note_scan(image_sm(), at_sim != nullptr, printf_off, unreferenced_ok, assert_off);
    ++r28load_st.ptxscans;
    if (PtxScan out; r28load::process().store.ptxscan(text, printf_off, retarget, unreferenced_ok, assert_off, at_sim, &out)) {
      ++r28load_st.ptxscans_ahead;
      if (logging()) std::fprintf(stderr, "host_gpu_load: the card's PTX of a module was read ahead by a worker (%zu bytes)\n", text.size());
      return out;
    }
    if (logging()) std::fprintf(stderr, "host_gpu_load: the card's PTX of a module is read by the launching thread (%zu bytes)\n", text.size());
    R28LoadOwn own{r28load_st.own_s};
    return scan_ptx_for_card(text, printf_off, retarget, unreferenced_ok, assert_off, at_sim);
  }
  PtxCardText r28load_rewrite(const std::string& text, bool record, uint64_t va_base, uint64_t cells) {
    if (!r28load_on) return ptx_card_rewrite(text, record, va_base, cells);
    r28load::process().note_rewrite(record, va_base, cells);
    ++r28load_st.rewrites;
    if (PtxCardText out; r28load::process().store.rewrite(text, record, va_base, cells, &out)) {
      ++r28load_st.rewrites_ahead;
      if (logging()) std::fprintf(stderr, "host_gpu_load: the card's PTX of a module was rewritten ahead by a worker (%zu bytes)\n", out.text.size());
      return out;
    }
    R28LoadOwn own{r28load_st.own_s};
    return ptx_card_rewrite(text, record, va_base, cells);
  }
  void r28load_summary() const {
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    r28load::Process& p = r28load::process();
    const r28load::Store::Stats s = p.store.stats();
    std::fprintf(stderr,
                 "host_gpu_load: on=1 record=%d record_modules=%zu ahead=%llu prepared=%llu dropped=%llu not_ptx=%llu waited=%llu wait_s=%.6f worker_s=%.6f scans=%llu scans_ahead=%llu "
                 "ptxscans=%llu ptxscans_ahead=%llu rewrites=%llu rewrites_ahead=%llu own_s=%.6f written=%llu\n",
                 p.old.valid ? 1 : 0, p.old.mods.size(), ull(s.submitted), ull(s.prepared), ull(s.cancelled), ull(s.not_ptx), ull(s.waited), s.wait_s, s.work_s, ull(r28load_st.scans),
                 ull(r28load_st.scans_ahead), ull(r28load_st.ptxscans), ull(r28load_st.ptxscans_ahead), ull(r28load_st.rewrites), ull(r28load_st.rewrites_ahead), r28load_st.own_s, ull(p.writes()));
    if (p.all)   // (round 30 part B)
      std::fprintf(stderr, "host_gpu_loadall: on=1 record=%d offered=%llu waiting=%zu threads=%zu no_ptx=%llu\n", p.old.valid ? 1 : 0, ull(p.all_offered()), p.all_waiting(),
                   p.store.threads(), ull(p.all_skipped()));
  }
