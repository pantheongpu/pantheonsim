  // ---- round 29 part B (patch 0092, docs/qwen4prefill-r29.md): VGPU_HOST_GPU_VERIFY_NARROW (vgpu/host_gpu_r29_verify.hpp) ----
  // A verify run copies back and compares the launch's own allocations; the others keep their card copy through the simulator's run (the gate makes what
  // the simulator writes there its own), and what the simulator wrote there is compared after the run. Members of Impl; mu is held by every caller.
  r29v::Switch r29v_sw = r29v::parse_switch(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_VERIFY_NARROW"));   // (round 29 fold: on when not set while VGPU_HOST_GPU_VERIFY is)
  r29v::Stats r29v_s;
  // VGPU_HOST_GPU_VERIFY_NARROW_MAX=<MiB> (default 64): the launch's own allocations up to this size are copied back whole. A larger one (PyTorch's
  // expandable segments make one reservation of every tensor: Qwen4's 55 GiB of weights are one allocation) is treated as the others.
  uint64_t r29v_max = r29v::parse_max(std::getenv("VGPU_HOST_GPU_VERIFY_NARROW_MAX"));
  bool r29v_active = false;                                  // this launch is verified the narrow way (set in try_launch, ended by note_simulated)
  std::vector<std::pair<uint64_t, uint64_t>> r29v_named;    // the launch's allocations (base, size), sorted
  std::vector<std::pair<uint64_t, uint64_t>> r29v_ranges;   // ... those with an entry of the same size: what is copied back and compared as before
  std::vector<uint8_t> r29v_card, r29v_sim;

  // try_launch, after the launch ran on the card and before the chunks are marked: the launch's allocations. Only for a verify run with resident memory.
  void r29v_begin(const std::vector<std::vector<uint8_t>>& args, const MemoryManager& mem) {
    r29v_active = verify && r29v_sw.on && resident && gate_mem == &mem;
    r29v_named.clear();
    if (!r29v_active) return;
    r29v_named = r29v::arg_allocations(args, [&](uint64_t v, uint64_t* b, uint64_t* s) { return mem.find_allocation(v, b, s); });
    r29v::drop_large(r29v_named, r29v_max);   // (an allocation larger than this is treated as the others: compared where the simulator wrote)
  }
  // Whether the launch left this allocation's chunks as they were (not the launch's own): it is not marked the card's and not given up.
  bool r29v_keeps(const Res& a) const { return r29v_active && !r29v::named(r29v_named, a.base); }
  // The ranges the verify branch copies back: the launch's own allocations (whole), in place of every live range.
  const std::vector<std::pair<uint64_t, uint64_t>>& r29v_pick(const std::vector<std::pair<uint64_t, uint64_t>>& live) {
    r29v_ranges.clear();
    for (const auto& [b, a] : res) {
      if (r29v::named(r29v_named, a.base)) {
        r29v_ranges.emplace_back(a.base, a.size);
        r29v_s.named_bytes += a.size;
      } else {
        r29v_s.kept_bytes += a.size;
      }
    }
    (void)live;
    return r29v_ranges;
  }

  // note_simulated, after the compare of the launch's own ranges (mu held, InternalScope set): the chunks of the other allocations that the simulator wrote
  // during its run (Host now; they were Both before it) are read from the card and compared; equal ones are shared again. With `check`, every chunk that
  // stayed Both is compared too, and one that differs (a card store the rule did not see) is given back to the simulator (Host: pushed again).
  template <class Same, class Differ>
  void r29v_after(const MemoryManager& mem, Same&& same, Differ&& differ) {
    if (!r29v_active) return;
    r29v_active = false;
    ++r29v_s.launches;
    std::vector<uint64_t> idx;
    const auto t0 = std::chrono::steady_clock::now();
    double copy_s = 0;
    // compares the byte runs of `a` over chunk list `idx`: `on_equal(c)` / `on_differ(c)` per chunk
    const auto compare_runs = [&](Res& a, const std::vector<uint64_t>& list, bool written) {
      for (const auto& [rb, rs] : r29v::chunk_byte_runs(a.base, a.size, list, kChunkSize)) {
        r29v_card.resize(rs);
        const auto c0 = std::chrono::steady_clock::now();
        for (uint64_t at = 0; at < rs; at += (32ull << 20))
          if (api.cuMemcpyDtoH(r29v_card.data() + at, rb + at, std::min<uint64_t>(rs - at, 32ull << 20))) return false;
        copy_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
        r29v_sim.resize(kChunkSize);
        for (uint64_t off = 0; off < rs; off += kChunkSize) {
          const uint64_t n = std::min<uint64_t>(kChunkSize, rs - off);
          mem.read(rb + off, r29v_sim.data(), n);
          const uint64_t c = (rb + off - a.base) / kChunkSize;
          if (std::memcmp(r29v_card.data() + off, r29v_sim.data(), n) == 0) {
            if (written) {
              a.r.set(c, Where::Both);
              same(rb + off, n);
            }
          } else if (written) {
            ++r29v_s.written_differ;
            differ(rb + off, r29v_card.data() + off, r29v_sim.data(), n);
          } else {
            ++r29v_s.missed;
            a.r.set(c, Where::Host);
            differ(rb + off, r29v_card.data() + off, r29v_sim.data(), n);
          }
        }
      }
      return true;
    };
    std::vector<uint64_t> newly;
    for (auto& [b, a] : res) {
      if (r29v::named(r29v_named, a.base)) continue;
      const bool was = a.slot->load(std::memory_order_relaxed) > 0;
      if (a.r.count(Where::Host)) {
        idx = a.r.host_chunks();
        r29v_s.written_chunks += idx.size();
        if (!compare_runs(a, idx, true)) break;
      }
      if (r29v_sw.check && a.r.count(Where::Both)) {
        idx.clear();
        for (uint64_t c = 0; c < a.r.chunks(); ++c)
          if (a.r.at(c) == Where::Both) idx.push_back(c);
        r29v_s.check_chunks += idx.size();
        if (!compare_runs(a, idx, false)) break;
      }
      update_slot(a);
      if (!was && a.slot->load(std::memory_order_relaxed) > 0) newly.push_back(a.base);
    }
    if (!newly.empty()) gate_mem->card_void_lookups(newly);
    r29v_s.copy_s += copy_s;
    r29v_s.compare_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() - copy_s;
  }

  void r29v_summary() const {
    if (!r29v_sw.on || !verify) return;
    std::fprintf(stderr, "host_gpu_verify_narrow: on=1 check=%d launches=%llu named_mib=%.1f kept_mib=%.1f written_chunks=%llu written_differ=%llu check_chunks=%llu missed=%llu copy_s=%.6f compare_s=%.6f\n",
                 r29v_sw.check ? 1 : 0, static_cast<unsigned long long>(r29v_s.launches), r29v_s.named_bytes / 1048576.0, r29v_s.kept_bytes / 1048576.0,
                 static_cast<unsigned long long>(r29v_s.written_chunks), static_cast<unsigned long long>(r29v_s.written_differ), static_cast<unsigned long long>(r29v_s.check_chunks),
                 static_cast<unsigned long long>(r29v_s.missed), r29v_s.copy_s, r29v_s.compare_s);
  }
