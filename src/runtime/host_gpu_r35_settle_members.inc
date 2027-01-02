  // ---- round 35 part B (patch 0146, vgpu/host_gpu_r35_settle.hpp, docs/qwen4b-r35.md): VGPU_HOST_GPU_SETTLESCAN and VGPU_HOST_GPU_SIMFLOOR ----
  // (members of Runtime::Impl, included in its body)
  const bool r35st_scan = r35st::settlescan_on();
  const double r35st_floor_s = r35st::simfloor_seconds();
  const bool r39_floor_again = r35st::flooragain_with([](const char* n) -> const char* { return std::getenv(n); });   // (round 39 part G, patch 0252)
  uint64_t r39_measured_sent = 0;   // ... launches the cost test let go on that time
  r35st::Stats r35st_stats;
  uint64_t r35st_floor_passed = 0, r35st_ioctls = 0, r35st_walks_timed = 0;
  double r35st_walk_s = 0;   // (settle_keeps_for_launch's judging loop, timed with the switch on or off)
  std::vector<r35st::Run> r35st_runs;
  std::vector<uint64_t> r35st_bases;   // the keeps the last walk judged (sorted): settle_keeps_for_launch's second loop finishes them

  // WriteWatch as settle_runs asks it.
  struct R35Watch {
    WriteWatch& w;
    uint64_t scans = 0;
    bool covers(uint64_t lo, uint64_t hi) const { return w.covers(lo, hi); }
    template <class F>
    bool scan_changed(uint64_t lo, uint64_t hi, F&& f) { return r35st::scan_changed(w.pagemap_fd(), w.page(), lo, hi, &scans, f); }
    template <class F>
    bool scan(const void* p, uint64_t len, F&& f) { return w.scan(p, len, f); }
  };

  // settle_span for every kept range at once (mu held; the slots are up): the runs of all keeps gathered, sorted and scanned in joined spans.
  void r35st_settle_all() {
    r35st_runs.clear();
    r35st_bases.clear();
    struct Before {
      Keep* k;
      uint64_t kept;
    };
    std::vector<Before> befores;
    for (auto& [base, k] : keeps) {
      if (!k.kept) continue;
      const auto it = res.find(base);
      if (it == res.end()) continue;
      Res& a = it->second;
      r35st_bases.push_back(base);
      befores.push_back({&k, k.kept});
      const uint64_t last = k.state.size() - 1;
      ptr_buf.resize(last + 1);
      if (!gate_mem->card_chunk_ptrs(a.base, 0, last + 1, ptr_buf.data())) {
        for (uint64_t c = 0; c <= last; ++c) k.lapse(c);
        continue;
      }
      r35st::collect_runs(k, 0, last, ptr_buf.data(), kChunkSize, &r35st_runs);
    }
    R35Watch w{watch};
    if (!r35st_runs.empty()) r35st::settle_runs(w, r35st_runs, kChunkSize, &r35st_stats);
    r35st_ioctls += w.scans;
    for (const Before& b : befores) {
      ++ks.settled;
      ks.still += b.k->kept;
      ks.lapsed += b.kept - b.k->kept;
    }
    std::sort(r35st_bases.begin(), r35st_bases.end());
  }
  bool r35st_judged(uint64_t base) const { return std::binary_search(r35st_bases.begin(), r35st_bases.end(), base); }

  // SIMFLOOR: a launch the size floor keeps passes it on its kernel's measured time.
  bool r35st_floor_passes(const std::string& kernel, uint64_t blocks) {
    if (r35st_floor_s <= 0) return false;
    const std::optional<double> p = sim_times.predict(kernel, blocks);
    if (!r35st::simfloor_passes(r35st_floor_s, p)) return false;
    ++r35st_floor_passed;
    if (logging())
      std::fprintf(stderr, "host_gpu: %s passes the size floor on its measured time (%.3f ms a launch, bound %.3f ms; SIMFLOOR)\n", kernel.c_str(), *p * 1e3,
                   r35st_floor_s * 1e3);
    return true;
  }
  void r35st_print() const {
    // (Named host_gpu_keepwalk, not host_gpu_settle*: run_host_gpu_r28_settle_stub.sh wants no line starting host_gpu_settle unless SETTLE2_STAT is set.)
    std::fprintf(stderr, "host_gpu_keepwalk: settlescan=%d walks=%llu runs=%llu spans=%llu span_ioctls=%llu fallback_runs=%llu changed_ranges=%llu timed_walks=%llu walk_s=%.6f simfloor_ms=%.3f floor_passed=%llu measured_sent=%llu\n",
                 r35st_scan ? 1 : 0, static_cast<unsigned long long>(r35st_stats.walks), static_cast<unsigned long long>(r35st_stats.runs),
                 static_cast<unsigned long long>(r35st_stats.spans), static_cast<unsigned long long>(r35st_ioctls),
                 static_cast<unsigned long long>(r35st_stats.fallback_runs), static_cast<unsigned long long>(r35st_stats.changed_ranges), static_cast<unsigned long long>(r35st_walks_timed), r35st_walk_s,
                 r35st_floor_s * 1e3, static_cast<unsigned long long>(r35st_floor_passed), static_cast<unsigned long long>(r39_measured_sent));
    if (const r36kh::Marks& m = watch.huge_marks(); watch.keephuge())   // (round 36 part S, patch 0154)
      std::fprintf(stderr, "host_gpu_keephuge: on=1 whole=%llu already=%llu parts=%llu blocks=%zu\n", static_cast<unsigned long long>(m.whole),
                   static_cast<unsigned long long>(m.already), static_cast<unsigned long long>(m.parts), m.armed.size());
  }
