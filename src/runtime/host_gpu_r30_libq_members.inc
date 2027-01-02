  // ---- round 30 part F (patch 0105, docs/torchk-r30.md): a narrow library call queued behind the launches (VGPU_HOST_GPU_LIBQ) ----------------------
  //
  // vgpu/host_gpu_r30_libq.hpp holds the switch and the rule (unit tested without a driver). Here: lib_call's and r28libs2_call's three places each. mu is held by every
  // caller (Runtime::lib_call, Runtime::lib2_call). r30libq_now is this call's answer, set at lib_call's start (R30LibqCall) and cleared when it returns or throws, so that
  // nothing else that shares r28settle_enter sees it.
  const R30LibqSwitches r30libq_sw = r30libq_switches([](const char* n) -> const char* { return std::getenv(n); });
  R30LibqStats r30libq_ks;
  bool r30libq_now = false;

  // Round 37 part H (patch 0202, vgpu/host_gpu_r37_libstay.hpp): whether a library call is settled by its operands. mu held.
  bool r37ls_by_operands(MemoryManager& mem) {
    const int32_t n = mem.card_resident_count().load(std::memory_order_relaxed);
    if (n > 0 || !r37ls::on()) return n > 0;
    return r37ls::by_operands(true, {n, all_on, r28settle_sw.on, verify != 0, dead, g_r36h != nullptr, start_ready});
  }
  // After r28settle_enter of a call settled by its operands: the chunks earlier calls pushed are shared (Where::Both) as a launch shares them, and the gate guards them from
  // here. Without it only the write watch knows that they are unwritten, and every library call asked the kernel about every page of its operands again.
  void r37ls_share() {
    if (r37ls::on() && r28settle_st.narrow) settle_keeps_for_launch();
  }

  struct R30LibqCall {
    Impl& im;
    // `queues`: r30libq_queues or r30libq_queues_lib2 of the call, given whether it will be narrow and the launch queue's answer for now.
    R30LibqCall(Impl& i, MemoryManager& mem, bool (*queues)(const R30LibqSwitches&, int32_t, bool, bool, bool), int32_t what, bool lib_verify) : im(i) {
      const bool narrow = im.r28settle_sw.on && im.r37ls_by_operands(mem);   // (what r28settle_enter will make it)
      im.r30libq_now = queues(im.r30libq_sw, what, narrow, lib_verify,
                              r28q::product_queued(im.r28launchq_on, im.r26_batch, im.verify != 0, g_runtimes.load(std::memory_order_relaxed) > 1));
    }
    ~R30LibqCall() { im.r30libq_now = false; }
    R30LibqCall(const R30LibqCall&) = delete;
    R30LibqCall& operator=(const R30LibqCall&) = delete;
  };

  // In place of lib_call's two waits for the queued launches (r28settle_enter's and the one before the library runs): for a queued call only when
  // their write map is due, as gemm_card_held (r28q::product_settles_first).
  void r30libq_settle() {
    if (!r30libq_now) return settle();
    if (r28q::product_settles_first(r28launchq_on, r26_map_due.load(std::memory_order_acquire))) {
      if (inflight) ++r30libq_ks.map_settles;
      return settle();
    }
    if (inflight) ++r30libq_ks.settles_skipped;
  }

  // In place of lib_call's wait for the library's kernels, right after the library was called: 0 (not waited for) for a queued call, whose kernels
  // the next settle waits for (whatever the library answered: of a call of several products some may be queued before one is refused).
  CUresult r30libq_wait(const char* what, bool lib2) {
    if (!r30libq_now) {
      if (r30libq_sw.on) ++r30libq_ks.waited;
      return api.cuCtxSynchronize();
    }
    inflight = true;
    inflight_kernel = std::string("a ") + what + " call";
    ++r30libq_ks.queued;
    if (lib2) ++r30libq_ks.queued2;
    return CUresult{};   // (0: success)
  }

  void r30libq_summary() const {
    if (!r30libq_sw.on && !logging()) return;
    const auto ull = [](uint64_t x) { return static_cast<unsigned long long>(x); };
    std::fprintf(stderr, "host_gpu_libq: on=%d lib2=%d queued=%llu queued_lib2=%llu waited=%llu settles_skipped=%llu map_settles=%llu\n", r30libq_sw.on ? 1 : 0,
                 r30libq_sw.lib2 ? 1 : 0, ull(r30libq_ks.queued), ull(r30libq_ks.queued2), ull(r30libq_ks.waited), ull(r30libq_ks.settles_skipped), ull(r30libq_ks.map_settles));
  }
