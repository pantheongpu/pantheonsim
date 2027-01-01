  // ---- round 36 part B7 (docs/unback-r36.md, patch 0194): VGPU_HOST_GPU_UNBACK, freed allocations' card memory given back (vgpu/host_gpu_r36_unback.hpp) ----------------
  //
  // Included in Runtime::Impl after back_gaps. mu is held and the context current in all of it, as in back_gaps. The live allocations are the layout's (synced_layout: every
  // caller of ensure_range has synced it).
  r36ub::Pieces r36ub_pieces;
  CUresult (*r36ub_unmap)(CUdeviceptr, size_t) = nullptr;
  CUresult (*r36ub_release)(CUhandle) = nullptr;
  bool r36ub_looked = false, r36ub_broken = false;
  uint64_t r36ub_seen = ~uint64_t{0};   // the layout looked at last
  uint64_t r36ub_mapped = 0, r36ub_given = 0, r36ub_given_bytes = 0, r36ub_waits = 0, r36ub_most = 0;
  double r36ub_s = 0;

  bool r36ub_can() {
    if (!r36ub::process_on() || mode != Mode::Turbo || r36ub_broken || g_r36h || spread.active || g_runtimes.load(std::memory_order_relaxed) > 1 || r29multi3_process_switches().on) return false;
    if (!r36ub_looked) {
      r36ub_looked = true;
      r36ub_unmap = reinterpret_cast<decltype(r36ub_unmap)>(dlsym(api.lib, "cuMemUnmap"));
      r36ub_release = reinterpret_cast<decltype(r36ub_release)>(dlsym(api.lib, "cuMemRelease"));
    }
    return r36ub_unmap && r36ub_release;
  }

  // ---- (round 37 part F, patch 0200, docs/queues-r37.md) what has no memory of its own shows a shared block ----
  r36ub::Fills r37fill;
  CUhandle r37fill_h[r36ub::kFills] = {};   // (a block a size: the driver maps a block whole or not at all, error 801)
  bool r37fill_made[r36ub::kFills] = {}, r37fill_broken = false;
  uint64_t r37fill_top = 0;   // the end of the highest allocation seen
  uint64_t r37fill_maps = 0, r37fill_moved = 0;
  double r37fill_s = 0;

  bool r37fill_drop(uint64_t lo, uint64_t hi) {   // (the card has been waited for)
    for (const auto& [a, b] : r37fill.touching(lo, hi)) {
      if (r36ub_unmap(a, b - a)) {
        r37fill_broken = true;
        return false;
      }
      r37fill.remove(a);
    }
    return true;
  }
  void r37fill_put(uint64_t lo, uint64_t hi) {
    if (r37fill_broken || lo >= hi) return;
    uint64_t at = lo, fresh[r36ub::kFills] = {};   // (where a block made here was mapped first)
    CUresult r = 0;
    while (at < hi) {
      const int k = r36ub::fill_block(hi - at, kGranule);
      const uint64_t n = kGranule << k;
      if (!r37fill_made[k]) {
        CUmemAllocationProp prop = {};
        prop.type = 1;
        prop.location.type = 1;
        prop.location.id = card_dev;
        if (api.cuMemCreate(&r37fill_h[k], n, &prop, 0)) break;   // (no room now: tried again at the next layout)
        r37fill_made[k] = true;
        fresh[k] = at;
      }
      if ((r = api.cuMemMap(at, n, 0, r37fill_h[k], 0))) {
        if (logging()) std::fprintf(stderr, "host_gpu: the shared block at 0x%llx + %llu MiB failed (%d)\n", static_cast<unsigned long long>(at), static_cast<unsigned long long>(n >> 20), r);
        break;
      }
      r37fill.add(at, at + n);
      ++r37fill_maps;
      at += n;
    }
    CUmemAccessDesc ad = {};
    ad.location.type = 1;
    ad.location.id = card_dev;
    ad.flags = 3;
    if (at > lo && api.cuMemSetAccess(lo, at - lo, &ad, 1)) {
      r37fill_drop(lo, at);   // (a range nobody may read is worse than none: a later mapping there would fail)
      r37fill_broken = true;
      return;
    }
    if (r) r37fill_broken = true;
    for (int k = 0; k < r36ub::kFills; ++k)
      if (fresh[k] && fresh[k] < at) api.cuMemsetD8(fresh[k], 0, kGranule << k);
  }
  // Up to the highest allocation there has been, as the one run of before; not while the program holds address reservations (nothing was behind those before, either).
  void r37fill_holes() {
    if (!r36ub::fill_on() || r37fill_broken || !layout.known || !r36ub_can() || !gate_mem || gate_mem->reserved_ranges() != 0) return;
    r37fill_top = std::max(r37fill_top, layout.hi);
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t hi = (r37fill_top + kGranule - 1) / kGranule * kGranule;
    for (const auto& [a, b] : r36ub::holes(std::max(backing.window_base, backing.run_end), hi, kGranule, backing.sparse, r37fill.covered(), layout.ranges)) r37fill_put(a, b);
    r37fill_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  // [lo, hi) is about to get memory of its own: the shared block goes from it (and stays beside it).
  bool r37fill_clear(uint64_t lo, uint64_t hi) {
    const r36ub::Spans t = r37fill.touching(lo, hi);
    if (t.empty()) return true;
    ++r37fill_moved;
    if (api.cuCtxSynchronize() || !r37fill_drop(lo, hi)) return false;
    r37fill_put(t.front().first, lo);
    r37fill_put(hi, t.back().second);
    return true;
  }
  // The window is about to be spread over several cards, which map it their own way.
  void r37fill_end() {
    if (r37fill.size() && !api.cuCtxSynchronize()) r37fill_drop(0, ~uint64_t{0});
    r37fill_broken = true;
  }

  // Gives back the mappings no live allocation touches, when they come to `least` bytes.
  void r36ub_collect(uint64_t least) {
    if (!layout.known || !r36ub_can()) return;
    uint64_t bytes = 0;
    const r36ub::Spans dead = r36ub_pieces.dead(layout.ranges, &bytes);
    if (dead.empty() || bytes < least) return;
    const auto t0 = std::chrono::steady_clock::now();
    ++r36ub_waits;
    if (api.cuCtxSynchronize()) return;   // (a launch failed: the next settle finds it; nothing is unmapped)
    for (const auto& [lo, hi] : dead) {
      if (lo < backing.run_end) continue;   // (a part of the one run of before: it stays)
      if (r36ub::fill_on() && hi >= r37fill_top && hi - lo <= kGranule) continue;   // (round 37 part F: the next allocation begins in it)
      const CUhandle h = r36ub_pieces.at(lo)->handle;
      if (r36ub_unmap(lo, hi - lo)) {
        r36ub_broken = true;   // (what is mapped is as recorded; nothing more is given back)
        break;
      }
      r36ub_release(h);
      if (r36ub_pieces.at(lo)->host) r38sp_host -= hi - lo;   // (round 38 part B, patch 0218)
      r36ub_pieces.remove(lo);
      backing.remove(lo, hi);
      ++r36ub_given;
      r36ub_given_bytes += hi - lo;
    }
    r36ub_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  // Before a range of the layout is backed: once per layout.
  void r36ub_tidy() {
    if (r36ub_seen == layout.syncs) return;
    r36ub_seen = layout.syncs;
    r37fill_top = std::max(r37fill_top, layout.hi);
    r36ub_collect(r36ub::kSlack);
    r37fill_holes();
  }
  // back_gaps with the mappings remembered: all of [lo, hi) or nothing.
  bool r36ub_back(uint64_t lo, uint64_t hi) {
    if (!r37fill_clear(lo, hi)) return false;   // (round 37 part F)
    if (r38sp_on()) return r38sp_back(lo, hi);   // (round 38 part B, patch 0218)
    size_t freeb = 0, total = 0;
    api.cuMemGetInfo(&freeb, &total);
    if (!window_fits(hi - lo, freeb)) {
      r36ub_collect(1);
      r37fill_holes();
      api.cuMemGetInfo(&freeb, &total);
      if (!window_fits(hi - lo, freeb) && !r38br_make_room(hi - lo)) return r38nt_unbacked(hi - lo, freeb, total), false;   // (round 38 part A, patch 0217; the notice: patch 0227)
    }
    CUmemAllocationProp prop = {};
    prop.type = 1;            // CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = 1;   // CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = card_dev;
    CUmemAccessDesc ad = {};
    ad.location = prop.location;
    ad.flags = 3;   // CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    std::vector<uint64_t> made;
    for (const auto& [a, b] : r36ub::cuts(lo, hi, kGranule)) {
      CUhandle h;
      CUresult r = api.cuMemCreate(&h, b - a, &prop, 0);
      if (!r) {
        r = api.cuMemMap(a, b - a, 0, h, 0);
        if (r) {
          r36ub_release(h);
        } else {
          r36ub_pieces.add(a, b, h);
          made.push_back(a);
          r = api.cuMemSetAccess(a, b - a, &ad, 1);
        }
      }
      if (r) {
        if (logging()) std::fprintf(stderr, "host_gpu: mapping 0x%llx + %llu MiB failed (%d)\n", static_cast<unsigned long long>(a), static_cast<unsigned long long>((b - a) >> 20), r);
        for (const uint64_t m : made) {
          const r36ub::Pieces::Piece p = *r36ub_pieces.at(m);
          if (r36ub_unmap(m, p.hi - m)) r36ub_broken = true;
          r36ub_release(p.handle);
          r36ub_pieces.remove(m);
        }
        return false;
      }
    }
    api.cuMemsetD8(lo, 0, hi - lo);
    r36ub_mapped += hi - lo;
    r36ub_most = std::max(r36ub_most, backing.bytes() + hi - lo);
    return true;
  }
  void r36ub_summary() const {
    if (!r36ub::process_on()) return;
    const auto mib = [](uint64_t b) { return static_cast<double>(b) / 1048576.0; };
    std::fprintf(stderr, "host_gpu_unback: on=1 backed_mib=%.1f most_mib=%.1f mapped_mib=%.1f given_back_mib=%.1f pieces=%zu given_back=%llu waits=%llu s=%.6f broken=%d\n", mib(backing.bytes()), mib(r36ub_most),
                 mib(r36ub_mapped), mib(r36ub_given_bytes), r36ub_pieces.size(), static_cast<unsigned long long>(r36ub_given), static_cast<unsigned long long>(r36ub_waits), r36ub_s, r36ub_broken ? 1 : 0);
    std::fprintf(stderr, "host_gpu_unback_fill: on=%d covered_mib=%.1f mappings=%zu made=%llu moved=%llu s=%.6f broken=%d\n", r36ub::fill_on() ? 1 : 0, mib(r37fill.bytes()), r37fill.size(),
                 static_cast<unsigned long long>(r37fill_maps), static_cast<unsigned long long>(r37fill_moved), r37fill_s, r37fill_broken ? 1 : 0);
  }
