  // ---- round 25 (patch 0058, docs/card-rows-r25.md): the kept chunks the card shares, not marked again ------------------------------------------------
  //
  // Every launch of the program's on the card shares every kept chunk with the Residency (settle_keeps_for_launch), and the simulator's next launch takes them
  // all back and marked them again (reset_for_simulator, keep_chunks): one write-protect call per run of chunks with contiguous host memory, every time. In
  // smollm2:135m's warm prefill that was 207 times 294 MiB, 68,000 calls (and as many PAGEMAP_SCAN calls), 78,000 when patch 0050's PushRent had held the
  // process's first launches back and the simulator had written its chunks in another order (more, shorter runs: that was PushRent's 5 to 6 %). A chunk
  // found unwritten and shared (Keep::kShared) still has its pages marked unless something wrote them, which the next scan reports: it is taken back as kept
  // without the call. A chunk the card wrote (pulled now) or the simulator's (written through the gate) is not kShared any more and is marked as before.
  // VGPU_HOST_GPU_SHARE_KEEP=0: every chunk is marked again, as before.
  bool share_keep = true;
  uint64_t share_trusted = 0, share_unshared = 0;
  // (mu held, before the pull of reset_for_simulator) A kShared chunk of `a` that is not shared now (Where::Card: the pull writes it; Where::Host: written
  // through the gate) lapses; the ones still shared are counted (keep_chunks takes them back without marking).
  void unshare_keeps(Res& a) {
    const auto it = keeps.find(a.base);
    if (it == keeps.end()) return;
    Keep& k = it->second;
    if (k.size != a.size || k.slot != a.slot || k.state.size() != a.r.chunks()) return;   // (keep_of shapes it anew: nothing of it is kShared then)
    share_trusted += keep_unshare(k, [&](uint64_t c) { return a.r.at(c) == Where::Both; }, &share_unshared);
  }
  // ---- round 25: the marks taken off before a pull overwrites chunks (WriteWatch::release) ----
  // A chunk the card wrote comes back into the simulator's memory (pull_chunks); its pages were marked when it was last kept, so the copy took a fault per
  // 4 KiB page (the kernel clearing each mark). The marks of the chunks about to be overwritten are taken off first, one call per run of contiguous memory:
  // the pages end as the copy would have left them (written), without the faults. VGPU_HOST_GPU_PULL_RELEASE=0: as before.
  bool pull_release = true;
  std::vector<const uint8_t*> release_ptrs;
  void release_chunks(const Res& a, uint64_t first, uint64_t count) {
    if (!pull_release || !keep_on || !count || !gate_mem || !watch.available()) return;
    release_ptrs.resize(count);
    if (!gate_mem->card_chunk_ptrs(a.base, first, count, release_ptrs.data())) return;
    for (uint64_t i = 0; i < count;) {
      const uint8_t* const p = release_ptrs[i];
      if (!chunk_has_memory(p)) {
        ++i;
        continue;
      }
      uint64_t e = i;
      while (e + 1 < count && release_ptrs[e + 1] == release_ptrs[e] + kChunkSize) ++e;
      watch.release(p, (e - i + 1) * kChunkSize);
      i = e + 1;
    }
  }
  void r25_summary() const {
    std::fprintf(stderr, "host_gpu_share: on=%d trusted=%llu unshared=%llu pull_release=%d watch_releases=%llu watch_arms=%llu watch_scans=%llu\n", share_keep ? 1 : 0,
                 static_cast<unsigned long long>(share_trusted), static_cast<unsigned long long>(share_unshared), pull_release ? 1 : 0,
                 static_cast<unsigned long long>(watch.releases()), static_cast<unsigned long long>(watch.arms()), static_cast<unsigned long long>(watch.scans()));
  }

