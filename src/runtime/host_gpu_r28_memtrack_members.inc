  // ---- round 28 part P (patch 0072, docs/memtrack-r28.md): cheaper moving of memory between the simulator and the card (vgpu/host_gpu_r28_memtrack.hpp) ----
  //
  // VGPU_HOST_GPU_MEMTRACK=1 (off unless set). mu held by every caller but the service thread's read (r28memtrack_fetch), which holds nothing of ours.
  r28mt::Switches r28memtrack_sw;
  std::unique_ptr<r28mt::LazyPull> r28memtrack_lazy;
  bool r28memtrack_tried = false;
  bool r28memtrack_sim_side = false;   // the simulator ran a launch since the lazy chunks were last made the card's (their Residency says Host)
  r28mt::SmallReads r28memtrack_reads;
  struct R28MemtrackStats {
    uint64_t flips = 0, lazy_chunks = 0, lazy_bytes = 0, eager_bytes = 0, back_to_card = 0, touched_between = 0, exact_reads = 0, exact_bytes = 0, exact_left = 0, pull_cancels = 0;
    double flip_s = 0, exact_s = 0;
  } r28memtrack_st;
  std::vector<uint64_t> r28memtrack_eager, r28memtrack_valid;
  std::vector<const uint8_t*> r28memtrack_ptrs;
  std::vector<uint8_t> r28memtrack_buf;

  // What the service thread read from the card so far is counted with the bytes that came back (stats.pulled_bytes).
  uint64_t r28memtrack_accounted = 0;
  void r28memtrack_account() {
    if (!r28memtrack_lazy) return;
    const uint64_t f = r28memtrack_lazy->stats().fill_bytes;
    stats.pulled_bytes += f - r28memtrack_accounted;
    r28memtrack_accounted = f;
  }

  bool r28memtrack_user_ok = false;   // VGPU_HOST_GPU_MEMTRACK_USER=1: lazy pulls also where the kernel's own touches of a lazy chunk fail (EFAULT)
  void r28memtrack_init() {
    // (round 31 part A, patch 0112: both read through r28_env, on when not set while VGPU_HOST_GPU_ALL is on; kR29DefaultWith)
    r28memtrack_sw = r28mt::parse_switch(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_MEMTRACK"));
    const char* u = vgpu::hostgpu::r28_env("VGPU_HOST_GPU_MEMTRACK_USER");
    r28memtrack_user_ok = u && std::string_view(u) == "1";
    r36td_init_helpers();   // (round 36 part M5, patch 0177, VGPU_HOST_GPU_HELPKEEP: the card policy may be in force before this)
    const char* t = std::getenv("VGPU_HOST_GPU_MEMTRACK_TEST");
    r28memtrack_test_noside = t && std::string_view(t) == "noside";
  }
  // (round 34 part N, patch 0135, docs/qwen4speed-r34.md; vgpu/host_gpu_r34_krent.hpp) VGPU_HOST_GPU_CARDHELP: the router's card policy (route3's
  // kCard: a trial, a choice or the cold gate's prior) is VGPU_HOST_GPU_ALL for the launches, but ALL's helpers (patch 0112: BIGCARD, MEMTRACK,
  // MEMTRACK_USER) follow only the environment variable. Part N, Qwen4: the card trial without them pulled 5.2 TB back (ENDCOLLECTIVE topk/scan
  // refused, every one moving the memory), was ended at 224 s and made its run the slowest (warm 1110 s against ALL's 45 s). With the switch on, the
  // first time the router applies its card policy in a process the three are turned on for the rest of it, each only where the user did not set it.
  bool r34kr_helped = false;
  void r34kr_card_helpers() {
    if (r34kr_helped || !r34krent::card_helpers_on()) return;
    r34kr_helped = true;
    if (!std::getenv("VGPU_HOST_GPU_BIGCARD")) r28bigcard_on = true;
    if (!r36td_follow) {   // (round 36 part M5, patch 0177, VGPU_HOST_GPU_HELPKEEP: else r36td_policy turns these two on and off with the policy)
      if (!std::getenv("VGPU_HOST_GPU_MEMTRACK")) r28memtrack_sw.lazy = r28memtrack_sw.exact = true;
      if (!std::getenv("VGPU_HOST_GPU_MEMTRACK_USER")) r28memtrack_user_ok = true;
    }
    if (logging() || !quiet())
      std::fprintf(stderr, "host_gpu_cardhelp: the router's card policy turned on bigcard=%d memtrack=%d memtrack_user=%d\n", r28bigcard_on ? 1 : 0,
                   r28memtrack_sw.lazy ? 1 : 0, r28memtrack_user_ok ? 1 : 0);
  }
  // A test's knob (VGPU_HOST_GPU_MEMTRACK_TEST=noside, run_host_gpu_alt_stub.sh): a card launch does not hand the chunks still lazy back to the card
  // first, so that it finds them as the simulator's and pushes them: its own reads of them, made on the launch path with the gate's lock held and
  // between its driver calls, are then answered by the service thread. Slower and never useful; it shows that such a read does not wait for ever.
  bool r28memtrack_test_noside = false;
  // A chunk somebody waited for could not be read from the card (it was given zeros): the error a failed pull has, at the runtime's next step.
  void r28memtrack_check_lost() {
    if (!r28memtrack_lazy || !r28memtrack_lazy->lost() || r28memtrack_lost_said) return;
    r28memtrack_lost_said = true;
    dead = true;
    throw Error(Err::Internal, "host_gpu: reading the card's memory back failed: data only the card held is lost (VGPU_HOST_GPU_MEMTRACK: a chunk left on the card until its first use)");
  }
  bool r28memtrack_lost_said = false;

  // The service thread's read of a chunk (no lock of the runtime's: the thread that waits for the chunk may hold any of them). The driver orders the copy
  // after the launches queued on the card.
  static bool r28memtrack_fetch(void* owner, uint64_t card, void* dst, uint64_t n) {
    Impl* im = static_cast<Impl*>(owner);
    if (im->api.cuCtxSetCurrent(im->ctx)) return false;
    return im->api.cuMemcpyDtoH(dst, card, n) == 0;
  }
  // Whether a launch of the simulator's may leave chunks on the card now. Not in a verify run (the simulator's memory is the truth there), not without
  // the write watch's descriptor, not once the card has failed.
  bool r28memtrack_lazy_ready() {
    if (!r28memtrack_sw.lazy || verify || dead || !resident || !gate_mem || mode != Mode::Turbo) return false;
    if (!r28memtrack_tried) {
      r28memtrack_tried = true;
      if (watch.available()) {
        auto lz = std::make_unique<r28mt::LazyPull>();
        if (lz->start(watch.descriptor(), this, &Impl::r28memtrack_fetch) && !lz->kernel_touches() && !r28memtrack_user_ok) {
          // The descriptor answers only touches made in user mode (vm.unprivileged_userfaultfd=0 and no privilege): a system call given a lazy chunk
          // would fail with EFAULT. Nothing of the runtime's makes one, but the rule is: not unless asked for.
          lz->stop();
          if (logging())
            std::fprintf(stderr, "host_gpu: VGPU_HOST_GPU_MEMTRACK: no lazy pulls here (this process's userfaultfd answers no touch made by the kernel: vm.unprivileged_userfaultfd=1, "
                                 "CAP_SYS_PTRACE or VGPU_HOST_GPU_MEMTRACK_USER=1 allows them): a launch of the simulator's pulls what the card holds, as before\n");
        } else if (lz->running()) {
          if (r39fl_sw.on) lz->note_gone();   // (round 39 part b, patch 0242)
          r28memtrack_lazy = std::move(lz);
          backing::set_release_hook(&r28mt::LazyPull::release_hook);
          static std::once_flag once;
          std::call_once(once, [] { std::atexit([] { r28mt::LazyPull::exiting().store(true); }); });
        } else if (logging()) {
          std::fprintf(stderr, "host_gpu: VGPU_HOST_GPU_MEMTRACK: no lazy pulls here (%s): a launch of the simulator's pulls what the card holds, as before\n", lz->why());
        }
      } else if (logging()) {
        std::fprintf(stderr, "host_gpu: VGPU_HOST_GPU_MEMTRACK: no lazy pulls without the write watch (%s)\n", watch.why());
      }
    }
    return r28memtrack_lazy != nullptr;
  }

  // reset_for_simulator with lazy pulls (the same steps in the same order; mu held). A chunk only the card holds whose host memory is a heap chunk stays on
  // the card (LazyPull::arm); every other one is pulled as before. The Residency says Host for all of them and the slot goes to 0, as before: the lazy ones
  // are not kept (they are not marked for writes), so a launch on the card that finds one still Host would push it, which reads it, which pulls it: right,
  // and what r28memtrack_card_side is there to avoid. False: not in use, the caller runs the rule before.
  bool r28memtrack_reset() {
    r28memtrack_check_lost();
    if (!r28memtrack_lazy_ready()) return false;
    const auto t0 = std::chrono::steady_clock::now();
    r28memtrack_account();
    InternalScope internal;
    settle();
    card_ahead = false;
    const bool keep = keeping();
    const bool heap_only = backing::spill_bytes() == 0;   // (a spill file's chunks are not private memory: with any in use, everything is pulled)
    r28mt::LazyPull& lz = *r28memtrack_lazy;
    std::vector<uint64_t>& valid = r28memtrack_valid;
    std::vector<uint64_t>& eager = r28memtrack_eager;
    if (r39fl_sw.on) r39fl_take([](Res&, uint64_t) {});
    std::vector<uint64_t> r39_pull;
    for (auto& [b, a] : res) {
      if (a.slot->load(std::memory_order_relaxed) == 0) continue;
      const bool listed = heap_only && a.flip;   // (round 39 part b, patch 0242: only the chunks that are not live already are looked at)
      if (listed) {
        r39fl::out(*a.flip, a.r, Where::Card, Where::Both, &r39_pull, &valid);
        if (!keep) valid.clear();
        ++r39fl_outs;
      } else {
        a.flip.reset();
        valid.clear();
      }
      if (keep && !listed)
        for (uint64_t c = 0; c < a.r.chunks(); ++c)
          if (a.r.at(c) == Where::Both) valid.push_back(c);
      if (keep && share_keep) unshare_keeps(a);
      std::vector<uint64_t> pull;
      if (listed) {
        pull.swap(r39_pull);
        a.r.sim_all();
      } else {
        pull = a.r.sim_launch();
      }
      eager.clear();
      for (const auto& [first, count] : chunk_runs(pull)) {
        r28memtrack_ptrs.resize(count);
        const int kind = heap_only ? gate_mem->card_chunk_ptrs(a.base, first, count, r28memtrack_ptrs.data()) : 0;
        for (uint64_t i = 0; i < count;) {
          const uint8_t* const p = r28memtrack_ptrs[i];
          uint64_t e = i;
          bool lazy = false;
          if (kind == 1 && chunk_has_memory(p)) {
            while (e + 1 < count && r28memtrack_ptrs[e + 1] == r28memtrack_ptrs[e] + kChunkSize) ++e;
            lazy = lz.arm(p, e - i + 1, a.base, first + i, chunk_len(a, first + e));
          }
          for (uint64_t c = i; c <= e; ++c) {
            if (lazy) {
              ++r28memtrack_st.lazy_chunks;
              r28memtrack_st.lazy_bytes += chunk_len(a, first + c);
            } else {
              eager.push_back(first + c);
              r28memtrack_st.eager_bytes += chunk_len(a, first + c);
            }
          }
          i = e + 1;
        }
      }
      if (listed) a.flip->armed(pull, eager), a.flip->parked = true;
      pull_chunks(a, eager);
      if (r39fl_sw.on && heap_only && !listed) {
        r39fl_learn(a);
        r39fl_unlisted = r39fl_unlisted || (!a.flip && eager.size() < pull.size());
      }
      if (keep) {
        valid.insert(valid.end(), eager.begin(), eager.end());
        std::sort(valid.begin(), valid.end());
        if (!valid.empty()) keep_chunks(a, valid);
      }
      update_slot(a);
    }
    r28memtrack_sim_side = true;
    ++r28memtrack_st.flips;
    r28memtrack_st.flip_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
  }

  // A launch is about to be prepared for the card (mu held; before its sums, its kept chunks and its pushes): every chunk still lazy is the card's
  // again in the Residency (nobody touched it: the card's bytes are the truth still), so the launch does not push it. The slots go up first and the
  // chunks are looked at again after: one that was touched in between (an access that began before the gate guarded it) is the simulator's, as a
  // written kept chunk is.
  void r28memtrack_card_side() {
    r28memtrack_check_lost();
    if (!r28memtrack_sim_side) return;
    r28memtrack_sim_side = false;
    if (r28memtrack_test_noside) return;
    if (!r28memtrack_lazy || !r28memtrack_lazy->live() || !gate_mem) return;
    if (r39fl_back()) return;   // (round 39 part b, patch 0242)
    struct Was {
      Res* a;
      uint64_t idx;
      const uint8_t* host;
    };
    std::vector<Was> made;
    std::vector<Res*> changed;
    r28memtrack_lazy->for_live([&](uint64_t host, uint64_t base, uint64_t idx) {
      const auto it = res.find(base);
      if (it == res.end() || idx >= it->second.r.chunks() || it->second.r.at(idx) != Where::Host) return;
      it->second.r.card_launched_writing(idx, idx);
      made.push_back({&it->second, idx, reinterpret_cast<const uint8_t*>(host)});
      if (changed.empty() || changed.back() != &it->second) changed.push_back(&it->second);
    });
    std::sort(changed.begin(), changed.end());
    changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
    std::vector<uint64_t> raised;
    for (Res* a : changed) {
      if (a->slot->load(std::memory_order_relaxed) == 0) raised.push_back(a->base);
      update_slot(*a);
    }
    if (!raised.empty()) gate_mem->card_void_lookups(raised);
    for (const Was& w : made) {
      if (r28memtrack_lazy->is_live(w.host)) continue;
      (void)w.a->r.sim_write(w.idx, w.idx, true);   // touched since: the simulator's bytes are the truth (pushed by this launch)
      update_slot(*w.a);
      ++r28memtrack_st.touched_between;
    }
    r28memtrack_st.back_to_card += made.size();
  }

  // pull_chunks is about to write these chunks of `a` whole with the card's bytes: a lazy one is not answered first (that would be a second read of it).
  void r28memtrack_before_pull(Res& a, const std::vector<uint64_t>& idx) {
    if (!r28memtrack_lazy || !r28memtrack_lazy->live() || !gate_mem) return;
    for (const auto& [first, count] : chunk_runs(idx)) r28memtrack_cancel(a, first, count);
  }
  void r28memtrack_cancel(Res& a, uint64_t first, uint64_t count) {
    if (!r28memtrack_lazy || !r28memtrack_lazy->live()) return;
    r28memtrack_ptrs.resize(count);
    if (gate_mem->card_chunk_ptrs(a.base, first, count, r28memtrack_ptrs.data()) != 1) return;
    for (uint64_t i = 0; i < count; ++i)
      if (chunk_has_memory(r28memtrack_ptrs[i])) r28memtrack_st.pull_cancels += r28memtrack_lazy->cancel(r28memtrack_ptrs[i], 1);
  }

  // ---- exact reads ----
  // The allocation holding all of [addr, addr + len) when the read needs the card (a chunk of it is the card's alone) and may be answered with the card's
  // bytes (no chunk of it is the simulator's alone: the card's copy of such a chunk is stale). mu held, shared or not.
  Res* r28memtrack_card_read(uint64_t addr, uint64_t len, ChunkSpan* span) {
    auto it = res.upper_bound(addr);
    if (it == res.begin()) return nullptr;
    Res& a = std::prev(it)->second;
    if (a.slot->load(std::memory_order_relaxed) == 0 || addr - a.base >= a.size || len > a.size - (addr - a.base)) return nullptr;
    const ChunkSpan sp = chunk_span(a.base, a.size, addr, len);
    if (!sp.any) return nullptr;
    bool card = false;
    for (uint64_t c = sp.first; c <= sp.last && c < a.r.chunks(); ++c) {
      const Where w = a.r.at(c);
      if (w == Where::Host) return nullptr;
      card |= w == Where::Card;
    }
    if (!card) return nullptr;
    *span = sp;
    return &a;
  }
  // The gate's hook for a read (before_access, before the gate's own work). True: the bytes of [addr, addr + len) are in the simulator's memory now, read
  // from the card, and no chunk changed state (so nothing else has to be done for this access). False: the gate goes on as before.
  bool r28memtrack_exact_read(uint64_t addr, uint64_t len) {
    if (!len || len > r28mt::SmallReads::kMaxBytes || verify || dead || !gate_mem) return false;
    {   // (what the gate remembers of this thread's last accesses: a read that needs nothing is not looked at twice)
      const GateMemory& m = t_gate_memory;
      const uint64_t g0 = mu.generation();
      if (mu.cache_enabled && m.owner == &mu && m.gen == g0 && !(g0 & 1))
        for (unsigned i = 0; i < 4; ++i)
          if (addr >= m.lo[i] && addr < m.hi[i] && len <= m.hi[i] - addr) return false;
    }
    ChunkSpan sp;
    {
      std::shared_lock<GateLock> g(mu);
      if (!r28memtrack_card_read(addr, len, &sp)) return false;
    }
    std::lock_guard<GateLock> g(mu);
    Res* a = r28memtrack_card_read(addr, len, &sp);
    if (!a) return false;
    if (exec::g_sample_copy.load(std::memory_order_relaxed)) return false;   // (a sample's copy never calls the driver: the gate says so)
    if (!r28memtrack_reads.take(a->base + sp.first * kChunkSize, stats.card_runs)) {
      ++r28memtrack_st.exact_left;
      return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    InternalScope internal;
    r26_thread_enter();
    settle();
    api.cuCtxSetCurrent(ctx);
    r28memtrack_buf.resize(len);
    if (api.cuMemcpyDtoH(r28memtrack_buf.data(), addr, len)) {
      dead = true;
      throw Error(Err::Internal, "host_gpu: reading the card's memory back failed: data only the card held is lost");
    }
    r28memtrack_cancel(*a, sp.first, sp.last - sp.first + 1);   // (a lazy chunk is not read whole for these bytes)
    gate_mem->write(addr, r28memtrack_buf.data(), len);
    stats.pulled_bytes += len;
    ++r28memtrack_st.exact_reads;
    r28memtrack_st.exact_bytes += len;
    r28memtrack_st.exact_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
  }

  void r28memtrack_summary() {
    if (!r28memtrack_sw.lazy && !r28memtrack_sw.exact) return;
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    r28mt::LazyPull::Stats z;
    if (r28memtrack_lazy) z = r28memtrack_lazy->stats();
    const R28MemtrackStats& s = r28memtrack_st;
    std::fprintf(stderr,
                 "host_gpu_memtrack: lazy=%d exact=%d flips=%llu left_on_card_bytes=%llu left_chunks=%llu pulled_at_once_bytes=%llu armed_chunks=%llu filled_chunks=%llu filled_bytes=%llu "
                 "cancelled=%llu freed_unread=%llu freed=%llu back_to_card=%llu touched_between=%llu strays=%llu refused=%llu runs_registered=%llu flip_s=%.6f arm_s=%.6f fill_s=%.6f "
                 "exact_reads=%llu exact_bytes=%llu exact_left_to_gate=%llu exact_s=%.6f kernel_touches=%d lost=%llu fork_fills=%llu\n",
                 r28memtrack_lazy ? 1 : 0, r28memtrack_sw.exact ? 1 : 0, ull(s.flips), ull(s.lazy_bytes), ull(s.lazy_chunks), ull(s.eager_bytes), ull(z.armed_chunks), ull(z.fills),
                 ull(z.fill_bytes), ull(z.cancels), ull(z.released_live), ull(z.released), ull(s.back_to_card), ull(s.touched_between), ull(z.strays), ull(z.refused), ull(z.registered_runs),
                 s.flip_s, z.arm_s, z.fill_s, ull(s.exact_reads), ull(s.exact_bytes), ull(s.exact_left), s.exact_s, r28memtrack_lazy && r28memtrack_lazy->kernel_touches() ? 1 : 0, ull(z.lost),
                 ull(z.fork_fills));
  }
