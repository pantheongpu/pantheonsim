  // ---- round 26, part big (patch 0063, docs/card-big-r26.md): one simulated device on several cards (vgpu/host_gpu_r26_big.hpp) --------------------------
  //
  // Before: a product of the cuBLAS shim (patch 0029) was refused outright when the simulator's live window was larger than the card ("the live memory does
  // not fit the card"), so a model larger than one card ran on the host alone. Now such a product takes the spread path: the allocation its matrix lies in
  // is backed, whole, on one of the cards (the first with room, in fill order; the least recently used mappings are given back when every card is full),
  // the matrix is pushed there and kept by 0029's write watch as before, the other operands are copied into that card's scratch buffer, and the product runs
  // there. Each card has its own context, product module, pinned staging and scratch; select_card() swaps them into the fields the one-card code uses (ctx,
  // card_dev, gemm_mod, gemm_fn, pipe), and every call leaves card 0's in place again. Switches: VGPU_HOST_GPU_SPREAD=0 (off: the rule before),
  // VGPU_HOST_GPU_SPREAD_CARDS=a,b (the driver's devices to add to the simulated device's own card; default every card it shows), VGPU_HOST_GPU_SPREAD_MIB
  // (a cap per card, for tests and to measure the given-back path), VGPU_HOST_GPU_SPREAD_ALWAYS=1 (the spread path even when the window fits card 0).
  // Launches of the program's own kernels and patch 0034's card operations stay in the simulator / on the host while the window is spread.
  struct SpreadCard {
    int dev = -1;
    CUcontext ctx = nullptr;
    CUmodule gemm_mod = nullptr;
    CUfunction gemm_fn[4] = {nullptr, nullptr, nullptr, nullptr};
    PushPipe pipe;
    CUdeviceptr scratch = 0;
    uint64_t scratch_bytes = 0;
    uint64_t budget = 0;            // bytes the spread may back here
    bool ready = false, failed = false;
    uint64_t products = 0, pushed = 0;
    double kernel_s = 0;
  };
  struct Spread {
    bool configured = false, on = true, always = false, active = false, broken = false;
    uint64_t cap = 0;   // VGPU_HOST_GPU_SPREAD_MIB, bytes (0: the card's free memory less the reserve)
    std::vector<int> list;
    bool has_list = false;
    std::vector<SpreadCard> cards;   // [0] is the simulated device's own card (its fields live in Impl while it is selected)
    int cur = 0;
    SpreadMap map;
    uint64_t given_back = 0, given_back_bytes = 0, staged = 0, refused = 0, failed = 0, placed = 0, moved = 0;
    CUresult (*unmap)(CUdeviceptr, size_t) = nullptr;
    CUresult (*release)(CUhandle) = nullptr;
    CUresult (*mem_free)(CUdeviceptr) = nullptr;
  } spread;

  void spread_configure() {
    if (spread.configured) return;
    spread.configured = true;
    const char* v = std::getenv("VGPU_HOST_GPU_SPREAD");
    spread.on = !(v && v[0] == '0' && !v[1]);
    const char* a = std::getenv("VGPU_HOST_GPU_SPREAD_ALWAYS");
    spread.always = a && a[0] == '1';
    if (const char* m = std::getenv("VGPU_HOST_GPU_SPREAD_MIB"); m && *m) spread.cap = std::strtoull(m, nullptr, 10) << 20;
    if (!parse_spread_cards(std::getenv("VGPU_HOST_GPU_SPREAD_CARDS"), &spread.list, &spread.has_list)) {
      if (!quiet()) std::fprintf(stderr, "host_gpu: VGPU_HOST_GPU_SPREAD_CARDS is not a list of device numbers: the spread is off\n");
      spread.on = false;
    }
    // (several simulated devices each have their own card, section 17, and an explicit VGPU_HOST_GPU_DEVICES map says which: no spread then)
    if (g_runtimes.load(std::memory_order_relaxed) > 1 || has_list) spread.on = false;
  }

  // Whether this product takes the spread path (mu held, the driver up). Starts the spread the first time: the cards, and what card 0 backed before.
  bool spread_take(const LayoutCache& lay, uint64_t base, bool sparse = false) {
    spread_configure();
    if (!spread.on || spread.broken || mode != Mode::Turbo) return false;
    // (round 27, docs/card-eligible-r27.md section 4: under address reservations the card backs each live range alone, so what must fit is their sum, not the
    // span up to the highest address, which counts the reserved and unmapped space: ggml's pools made a 135M model "32.4 GiB" on a 23 GB card, and the
    // spread, once on, kept every launch in the simulator. VGPU_HOST_GPU_LIVE_SUM=0: the span, as before.)
    const uint64_t live = r27_window_live(sparse && r27_live_sum, lay.total, lay.hi, base);
    // (the one-card path refused when the live window was larger than the card; it also failed to back one that left less than the reserve free)
    const uint64_t first_total = limits.memory_total > kWindowReserve ? limits.memory_total - kWindowReserve : limits.memory_total;
    if (!spread_wanted(true, 1, spread.active, spread.always, live, first_total)) return false;
    if (spread.active) return true;
    int count = 1;
    if (api.cuDeviceGetCount) api.cuDeviceGetCount(&count);
    const std::vector<int> order = spread_order(card_dev, spread.has_list ? &spread.list : nullptr, count);
    if (order.empty()) return false;
    spread.unmap = reinterpret_cast<decltype(spread.unmap)>(dlsym(api.lib, "cuMemUnmap"));
    spread.release = reinterpret_cast<decltype(spread.release)>(dlsym(api.lib, "cuMemRelease"));
    spread.mem_free = reinterpret_cast<decltype(spread.mem_free)>(dlsym(api.lib, "cuMemFree_v2"));
    spread.cards.assign(order.size(), SpreadCard{});
    for (size_t i = 0; i < order.size(); ++i) spread.cards[i].dev = order[i];
    spread.cards[0].ready = true;   // (the simulated device's own card: started by begin_start; its context and modules are Impl's)
    spread.map = SpreadMap(order.size(), kGranule);
    r37fill_end();   // (round 37 part F, patch 0200)
    // What card 0 backed before (0029's run and ranges): fixed mappings of slot 0.
    if (backing.run_end > backing.window_base) spread.map.add(backing.window_base, backing.run_end, 0, 0, true);
    for (const auto& [lo, hi] : backing.sparse) spread.map.add(lo, hi, 0, 0, true);
    for (size_t i = 0; i < order.size(); ++i) {
      if (i > 0 && !spread_start_card(i)) continue;
      SpreadCard& c = spread.cards[i];
      size_t freeb = 0, total = 0;
      if (i > 0) api.cuCtxSetCurrent(c.ctx);
      api.cuMemGetInfo(&freeb, &total);
      const uint64_t room = freeb > kWindowReserve + (64ull << 20) ? freeb - kWindowReserve - (64ull << 20) : 0;   // (64 MiB: the scratch buffer)
      const uint64_t held = i == 0 ? spread.map.bytes[0] : 0;   // (what card 0 backed before is out of its free memory already)
      c.budget = (spread.cap ? std::min<uint64_t>(spread.cap, room + held) : room + held) / kGranule * kGranule;
    }
    api.cuCtxSetCurrent(ctx);
    spread.active = true;
    if (logging() || !quiet())
      std::fprintf(stderr, "host_gpu: the live memory (%.1f GiB) is spread over %zu card(s) for the cuBLAS products (VGPU_HOST_GPU_SPREAD=0 turns this off)\n", live / 1073741824.0,
                   spread_ready_cards());
    return true;
  }
  size_t spread_ready_cards() const {
    size_t n = 0;
    for (const SpreadCard& c : spread.cards) n += c.ready ? 1 : 0;
    return n;
  }
  // The context and product module of card `i` > 0 (on the calling thread, mu held). False: the card is not used.
  bool spread_start_card(size_t i) {
    SpreadCard& c = spread.cards[i];
    if (c.ready) return true;
    if (c.failed) return false;
    c.failed = true;
    CUdevice d;
    if (api.cuDeviceGet(&d, c.dev) || api.cuDevicePrimaryCtxRetain(&c.ctx, d) || api.cuCtxSetCurrent(c.ctx)) return false;
    if (api.cuModuleLoadData(&c.gemm_mod, kCardGemmPtx)) return false;
    static const char* const names[4] = {"vgpu_card_gemm_t_f16", "vgpu_card_gemm_t_bf16", "vgpu_card_gemm_n_f16", "vgpu_card_gemm_n_bf16"};
    for (int k = 0; k < 4; ++k)
      if (api.cuModuleGetFunction(&c.gemm_fn[k], c.gemm_mod, names[k])) return false;
    c.pipe.on = pipe.on;
    c.failed = false;
    c.ready = true;
    return true;
  }
  // Makes card `i` the one the one-card code works on (its context current on this thread).
  void select_card(int i) {
    if (i == spread.cur) {
      api.cuCtxSetCurrent(ctx);
      return;
    }
    const auto swap_in = [&](SpreadCard& c) {
      std::swap(ctx, c.ctx);
      std::swap(card_dev, c.dev);
      std::swap(gemm_mod, c.gemm_mod);
      for (int k = 0; k < 4; ++k) std::swap(gemm_fn[k], c.gemm_fn[k]);
      std::swap(pipe, c.pipe);
    };
    swap_in(spread.cards[spread.cur]);   // (Impl's fields back to their card)
    swap_in(spread.cards[i]);
    spread.cur = i;
    api.cuCtxSetCurrent(ctx);
  }
  // The selected card's scratch buffer, at least `bytes` (cuMemAlloc; the old one freed). 0: none.
  CUdeviceptr spread_scratch(uint64_t bytes) {
    SpreadCard& c = spread.cards[spread.cur];
    if (bytes <= c.scratch_bytes) return c.scratch;
    if (!api.cuMemAlloc) return 0;
    uint64_t size = std::max<uint64_t>(c.scratch_bytes * 2, 4ull << 20);
    while (size < bytes) size *= 2;
    if (c.scratch && spread.mem_free) spread.mem_free(c.scratch);
    c.scratch = 0;
    c.scratch_bytes = 0;
    CUdeviceptr p = 0;
    if (api.cuMemAlloc(&p, size)) return 0;
    c.scratch = p;
    c.scratch_bytes = size;
    return p;
  }
  // Gives back a mapping: its card memory is released, and every kept chunk of every allocation that lies in it lapses (pushed again, at full cost, when
  // a product needs it next).
  bool spread_give_back(uint64_t lo) {
    const SpreadMap::Map m = spread.map.remove(lo);
    if (!m.hi) return false;
    if (!spread.unmap || !spread.release || spread.unmap(lo, m.hi - lo) || spread.release(m.handle)) {
      spread.broken = true;
      return false;
    }
    for (auto it = res.upper_bound(lo); it != res.begin();) {   // (allocations that start before lo and reach into it, then those inside)
      --it;
      if (it->second.base + it->second.size <= lo) break;
      spread_lapse(it->second, lo, m.hi);
    }
    for (auto it = res.lower_bound(lo); it != res.end() && it->first < m.hi; ++it) spread_lapse(it->second, lo, m.hi);
    ++spread.given_back;
    spread.given_back_bytes += m.hi - lo;
    return true;
  }
  void spread_lapse(Res& a, uint64_t lo, uint64_t hi) {
    const auto kt = keeps.find(a.base);
    if (kt == keeps.end()) return;
    Keep& k = kt->second;
    const uint64_t s = std::max(lo, a.base), e = std::min(hi, a.base + a.size);
    if (s >= e) return;
    for (uint64_t c = (s - a.base) / kChunkSize; c <= (e - 1 - a.base) / kChunkSize && c < k.state.size(); ++c) k.lapse(c);
  }
  // Backs [lo, hi) of the window on card `slot` (mu held, that card selected).
  bool spread_back(uint64_t lo, uint64_t hi, int slot) {
    const uint64_t size = hi - lo;
    size_t freeb = 0, total = 0;
    api.cuMemGetInfo(&freeb, &total);
    if (!window_fits(size, freeb)) return false;
    CUmemAllocationProp prop = {};
    prop.type = 1;            // CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = 1;   // CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = card_dev;
    CUhandle h;
    CUresult r = api.cuMemCreate(&h, size, &prop, 0);
    if (r) return false;
    r = api.cuMemMap(lo, size, 0, h, 0);
    CUmemAccessDesc ad = {};
    ad.location = prop.location;
    ad.flags = 3;   // CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    if (!r) r = api.cuMemSetAccess(lo, size, &ad, 1);
    if (r) {
      if (logging()) std::fprintf(stderr, "host_gpu: spread: mapping 0x%llx + %llu MiB on device %d failed (%d)\n", static_cast<unsigned long long>(lo), static_cast<unsigned long long>(size >> 20), card_dev, r);
      if (spread.release) spread.release(h);
      return false;
    }
    spread.map.add(lo, hi, slot, h);
    ++spread.placed;
    return true;
  }
  // The card for the allocation [lo, hi) of a product's matrix, backed whole there; -1: none (the product stays on the host). `keep`: the product's
  // operands, never given back for it.
  int spread_home(uint64_t lo, uint64_t hi, const std::vector<std::pair<uint64_t, uint64_t>>& keep) {
    int slot = spread.map.slot_of(lo, hi);
    const uint64_t need = spread.map.gap_bytes(lo, hi);
    if (slot >= 0 && !spread.cards[slot].ready) return -1;
    std::vector<uint64_t> room(spread.cards.size(), 0), budget(spread.cards.size(), 0);
    for (size_t i = 0; i < spread.cards.size(); ++i) {
      if (!spread.cards[i].ready) continue;
      budget[i] = spread.cards[i].budget;
      room[i] = budget[i] > spread.map.bytes[i] ? budget[i] - spread.map.bytes[i] : 0;
    }
    if (need == 0 && slot >= 0) return slot;
    // A boundary granule placed it on a full card, or its granules are on two cards (neighbours that share a granule with it were placed apart): move it
    // whole to a card with room, when that is possible.
    if (slot == -2 || (slot >= 0 && room[slot] < need)) {
      const std::vector<std::pair<uint64_t, uint64_t>> others(keep.begin() + 1, keep.end());
      const int to = spread_move_slot(spread.map, room, lo, hi, others);
      if (to < 0 && slot == -2) return -1;
      if (to >= 0 && to != slot) {
        for (uint64_t v : spread.map.overlapping(lo, hi))
          if (!spread_give_back(v)) return -1;
        ++spread.moved;
        slot = to;
      }
    }
    const uint64_t need_now = spread.map.gap_bytes(lo, hi);
    if (slot < 0) slot = spread_place(room, need_now);
    if (slot >= 0) room[slot] = budget[slot] > spread.map.bytes[slot] ? budget[slot] - spread.map.bytes[slot] : 0;
    if (slot < 0 || room[slot] < need_now) {
      // Every card (or the one that holds part of it) is full: give back the least recently used mappings.
      if (slot < 0) slot = spread_evict_slot(spread.map, room, need_now, keep, budget);
      if (slot < 0) return -1;
      for (uint64_t v : spread.map.victims(slot, need_now - std::min(need_now, room[slot]), keep))
        if (!spread_give_back(v)) return -1;
    }
    select_card(slot);
    for (const auto& [a, b] : spread.map.gaps(lo, hi))
      if (!spread_back(a, b, slot)) return -1;
    return slot;
  }

  // The product on the card that holds its matrix (card_gemm after its cost rule and the driver's start; mu held). Operand 0 is the matrix, kept on the
  // card by the write watch as before; 1 and 2 (the other factor and the result) go through the card's scratch buffer. True: C holds the result.
  bool spread_gemm(MemoryManager& mem, const GemmCall& g, const GemmExtents& ex, Res* const* oa, Keep* const* ok, const uint64_t* first, const uint64_t* last, RatePath rpath,
                   double rwork, uint64_t push_again, uint64_t push_first) {
    struct Back {
      Impl& im;
      ~Back() { im.select_card(0); }
    } back{*this};
    const auto refuse = [&](const char* why) {
      ++ks.gemm_refused;
      ++spread.refused;
      if (logging()) std::fprintf(stderr, "host_gpu: gemm %dx%dx%d stays on the host: %s\n", g.m, g.n, g.k, why);
      return false;
    };
    const auto broken = [&](const char* why) {
      gemm_broken = true;
      keeps.clear();
      ++ks.gemm_failed;
      ++spread.failed;
      return refuse(why);
    };
    const std::vector<std::pair<uint64_t, uint64_t>> keep = {{oa[0]->base, oa[0]->base + oa[0]->size}, {oa[1]->base, oa[1]->base + oa[1]->size}, {oa[2]->base, oa[2]->base + oa[2]->size}};
    const int slot = spread_home(oa[0]->base, oa[0]->base + oa[0]->size, keep);
    if (slot < 0) return spread.broken ? broken("a card mapping could not be given back") : refuse("no card has room for its matrix");
    select_card(slot);
    SpreadCard& card = spread.cards[slot];
    // The two scratch operands, each at its own address's offset modulo 256 (the kernels see the alignment they would have seen).
    const uint64_t off_b = 0, b_at = off_b + (g.b & 255), off_c = (b_at + ex.b_bytes + 511) / 256 * 256, c_at = off_c + (g.c & 255);
    const CUdeviceptr scratch = spread_scratch(c_at + ex.c_bytes);
    if (!scratch) return refuse("no scratch buffer on the card");
    // Push the matrix as card_gemm does: each chunk marked BEFORE its bytes are read.
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t pushed_before = ks.gemm_pushed;
    std::vector<uint64_t> need;
    Res& a = *oa[0];
    Keep& k = *ok[0];
    for (uint64_t c = first[0]; c <= last[0]; ++c)
      if (k.state[c] != Keep::kKept) need.push_back(c);
    for (const auto& [f, count] : chunk_runs(need)) {
      ptr_buf.resize(count);
      const int kind = mem.card_chunk_ptrs(a.base, f, count, ptr_buf.data());
      for (uint64_t c = f; c < f + count; ++c)
        if (k.state[c] == Keep::kNever) ks.gemm_first += chunk_len(a, c);
      if (kind) ks.marked += keep_mark(watch, k, f, f + count - 1, ptr_buf.data(), kChunkSize, kind == 1);
      for (uint64_t c = f; c < f + count;) {
        const uint64_t n_chunks = std::min<uint64_t>(f + count - c, (32ull << 20) / kChunkSize);
        const uint64_t off = c * kChunkSize, bytes = std::min<uint64_t>(n_chunks * kChunkSize, a.size - off);
        if (!push_range(mem, a.base + off, bytes)) {
          push_finish();
          return broken("copying to the card failed");
        }
        stats.pushed_bytes += bytes;
        ks.gemm_pushed += bytes;
        card.pushed += bytes;
        c += n_chunks;
      }
    }
    if (!push_finish()) return broken("copying to the card failed");
    // The other factor, and the result when beta reads it.
    std::vector<uint8_t>& sb = push_buf;
    sb.resize(ex.b_bytes);
    mem.read(g.b, sb.data(), ex.b_bytes);
    if (api.cuMemcpyHtoD(scratch + b_at, sb.data(), ex.b_bytes)) return broken("copying to the card failed");
    spread.staged += ex.b_bytes;
    if (g.beta != 0.0f) {
      sb.resize(ex.c_bytes);
      mem.read(g.c, sb.data(), ex.c_bytes);
      if (api.cuMemcpyHtoD(scratch + c_at, sb.data(), ex.c_bytes)) return broken("copying to the card failed");
      spread.staged += ex.c_bytes;
    }
    CUdeviceptr pa = g.a, pb = scratch + b_at, pc = scratch + c_at;
    int m = g.m, n = g.n, kk = g.k, tb = g.tb ? 1 : 0;
    long long lda = g.lda, ldb = g.ldb, ldc = g.ldc;
    float alpha = g.alpha, beta = g.beta;
    void* params[] = {&pa, &pb, &pc, &m, &n, &kk, &lda, &ldb, &ldc, &tb, &alpha, &beta};
    const unsigned gy = static_cast<unsigned>((g.n + 7) / 8);
    const unsigned gx = g.ta ? static_cast<unsigned>(g.m) : static_cast<unsigned>((g.m + 15) / 16);
    const auto k0 = std::chrono::steady_clock::now();
    CUresult r = api.cuLaunchKernel(gemm_fn[(g.ta ? 0 : 2) + (g.bf16 ? 1 : 0)], gx, gy, 1, g.ta ? 128 : 256, 1, 1, 0, nullptr, params, nullptr);
    if (!r) r = api.cuCtxSynchronize();
    std::vector<uint8_t>& out = pull_buf;
    out.resize(ex.c_bytes);
    if (!r) r = api.cuMemcpyDtoH(out.data(), scratch + c_at, ex.c_bytes);
    const double kernel_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - k0).count();
    ks.gemm_kernel_s += kernel_s;
    card.kernel_s += kernel_s;
    if (r) {
      gemm_broken = true;
      keeps.clear();
      dead = true;
      ++ks.gemm_failed;
      ++spread.failed;
      ++stats.failed;
      if (!quiet()) std::fprintf(stderr, "host_gpu: a cuBLAS product failed on card %d (error %d): mode off, the host computes it\n", card_dev, r);
      return false;
    }
    if (slot == 0) {   // (the measured rule's samples are card 0's, as before)
      rates.note_card(rpath, g.n, rwork, kernel_s);
      rates.move_note(static_cast<double>(ks.gemm_pushed - pushed_before), std::chrono::duration<double>(k0 - t0).count());
    }
    spread.map.touch(a.base, a.base + a.size);
    release_chunks(*oa[2], first[2], last[2] - first[2] + 1);
    if (g.ldc == g.m) {
      mem.write(g.c, out.data(), ex.c_bytes);
    } else {
      for (int j = 0; j < g.n; ++j) {
        const uint64_t off = static_cast<uint64_t>(j) * static_cast<uint64_t>(g.ldc) * 2;
        mem.write(g.c + off, out.data() + off, static_cast<uint64_t>(g.m) * 2);
      }
    }
    for (uint64_t c = first[2]; c <= last[2]; ++c) ok[2]->lapse(c);
    stats.pulled_bytes += ex.c_bytes;
    ks.gemm_pulled += ex.c_bytes;
    ++ks.gemm_card;
    ++card.products;
    stats.card_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (logging())
      std::fprintf(stderr, "host_gpu: gemm %dx%dx%d%s%s on card %d (spread): %.2f MiB pushed again, %.2f MiB for the first time, %.3f ms\n", g.m, g.n, g.k, g.ta ? " A^T" : "",
                   g.bf16 ? " bf16" : " f16", card_dev, push_again / 1048576.0, push_first / 1048576.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3);
    return true;
  }

  void spread_summary() const {
    if (!spread.active && !spread.always) return;
    std::fprintf(stderr, "host_gpu_spread: active=%d cards=%zu placed=%llu moved=%llu given_back=%llu given_back_mib=%.1f staged_mib=%.1f refused=%llu failed=%llu", spread.active ? 1 : 0,
                 spread.cards.size(), static_cast<unsigned long long>(spread.placed), static_cast<unsigned long long>(spread.moved), static_cast<unsigned long long>(spread.given_back), spread.given_back_bytes / 1048576.0,
                 spread.staged / 1048576.0, static_cast<unsigned long long>(spread.refused), static_cast<unsigned long long>(spread.failed));
    for (size_t i = 0; i < spread.cards.size(); ++i) {
      const SpreadCard& c = spread.cards[i];
      // (card 0's fields are Impl's while it is selected, which is always the case here)
      std::fprintf(stderr, " card%zu=dev%d:%s:products=%llu:held_mib=%.1f:budget_mib=%.1f:pushed_mib=%.1f:kernel_s=%.6f", i, i == 0 ? card_dev : c.dev, c.ready ? "ready" : "off",
                   static_cast<unsigned long long>(c.products), (i < spread.map.bytes.size() ? spread.map.bytes[i] : 0) / 1048576.0, c.budget / 1048576.0, c.pushed / 1048576.0,
                   c.kernel_s);
    }
    std::fprintf(stderr, "\n");
  }
  bool spread_active() const { return spread.active; }
