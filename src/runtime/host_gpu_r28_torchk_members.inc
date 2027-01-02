  // ---- round 28 part X (patch 0080, docs/torchk-r28.md): a program that hands library calls to the card runs its own kernels there too ---------------
  //
  // vgpu/host_gpu_r28_torchk.hpp holds the rules (unit tested without a driver). Here: the three places that ask them. mu is held by every caller
  // (Runtime::lib_call, Runtime::lib2_call, Runtime::card_gemm's question).
  const R28TorchkSwitches r28torchk_sw = r28torchk_switches([](const char* n) -> const char* { return vgpu::hostgpu::r28_env(n); });
  R28TorchkStats r28torchk_ks;
  bool r28torchk_engaged = false;

  // r27_libs_step_aside (patch 0067), asked first: true when the call stays on the card's library (0079 settles it by its operands).
  bool r28torchk_stay() {
    if (!r28torchk_libs_stay(r28torchk_sw, r28settle_sw.on, verify)) return false;
    ++r28torchk_ks.libs_stayed;
    return true;
  }

  // Runtime::lib_call / lib2_call, a call under min_work: true when the card takes it all the same.
  bool r28torchk_small(MemoryManager& mem) {
    if (!r28torchk_small_to_card(r28torchk_sw, r28settle_sw.on, verify, all_on, dead, mem.card_resident_count().load(std::memory_order_relaxed))) return false;
    ++r28torchk_ks.small_to_card;
    return true;
  }

  // lib_call / r28libs2_call, before the measured rule: true when the rule is not asked and the card takes the call.
  bool r28torchk_no_rule(MemoryManager& mem) {
    if (!r28torchk_skips_rule(r28torchk_sw, r28settle_sw.on, verify, all_on, dead, mem.card_resident_count().load(std::memory_order_relaxed))) return false;
    ++r28torchk_ks.rule_skipped;
    return true;
  }

  // (round 36 part Q6, patch 0180; vgpu/host_gpu_r36_torchhelp.hpp) The helpers of the router's card policy, for the admission below.
  void r36th_card_helpers() {
    if (!r36th::on() || !r34krent::card_helpers_on()) return;
    const bool big = r28bigcard_on;
    const r36th::Helpers h = r36th::brought({r28bigcard_on, r28memtrack_sw.lazy && r28memtrack_sw.exact, r28memtrack_user_ok}, std::getenv("VGPU_HOST_GPU_BIGCARD") != nullptr,
                                            std::getenv("VGPU_HOST_GPU_MEMTRACK") != nullptr, std::getenv("VGPU_HOST_GPU_MEMTRACK_USER") != nullptr);
    r28bigcard_on = h.bigcard;
    if (h.memtrack) r28memtrack_sw.lazy = r28memtrack_sw.exact = true;
    r28memtrack_user_ok = h.user;
    const uint64_t again = h.bigcard && !big ? r36th::forget_refused(eligible) : 0;
    if (logging() || !quiet())
      std::fprintf(stderr, "host_gpu_torchhelp: the library's card policy turned on bigcard=%d memtrack=%d memtrack_user=%d judged_again=%llu\n", h.bigcard ? 1 : 0, h.memtrack ? 1 : 0,
                   h.user ? 1 : 0, static_cast<unsigned long long>(again));
  }

  // Runtime::lib2_call, with the call's answer (returned unchanged): the first call the card computed starts the card-first admission.
  int r28torchk_lib(int code) {
    if (!r28torchk_engages(r28torchk_sw, r28settle_sw.on, verify, policy.active(), dead, r28torchk_engaged, code)) return code;
    r28torchk_engaged = true;
    r28torchk_ks.engaged_at = stats.offloaded + stats.simulated;
    if (r27) {   // (the router's choice ends here: as with VGPU_HOST_GPU_ALL set, each rule's own switch decides; its record of the run so far is not saved)
      r27->finish(r27_now());
      r27.reset();
    }
    r27_cpu_now = r27_cpu_work = false;
    all_on = !r32allback_done && !r38br_big();   // (round 32 part C: not after all-card backed off)
    r36cs_card(all_on);   // (round 36 part C4, patch 0166: this is a card policy too, and the router that would have said so is gone)
    if (all_on) r36th_card_helpers();   // (round 36 part Q6, patch 0180: and BIGCARD, MEMTRACK and MEMTRACK_USER, VGPU_HOST_GPU_TORCHHELP)
    steady_epoch = ~0ull;   // (0060's steady path starts from a mark made under this admission)
    if (r28passthru_state.on) r39ls_state(false);   // (round 39 part f, VGPU_HOST_GPU_LIBSTORES: a program that was in the pass-through state already)
    if (logging()) std::fprintf(stderr, "host_gpu_torchk: a library call ran on the card: the program's launches are admitted card-first from here on (after %llu launches)\n",
                                static_cast<unsigned long long>(r28torchk_ks.engaged_at));
    return code;
  }

  void r28torchk_summary() const {
    if (!r28torchk_sw.on && !logging()) return;
    const auto ull = [](uint64_t x) { return static_cast<unsigned long long>(x); };
    std::fprintf(stderr, "host_gpu_torchk: on=%d settle2=%d engage=%d small=%d engaged=%d engaged_at=%llu libs_stayed=%llu small_to_card=%llu all=%d no_rule=%d rule_skipped=%llu\n",
                 r28torchk_sw.on ? 1 : 0, r28settle_sw.on ? 1 : 0, r28torchk_sw.engage ? 1 : 0, r28torchk_sw.small ? 1 : 0, r28torchk_engaged ? 1 : 0, ull(r28torchk_ks.engaged_at),
                 ull(r28torchk_ks.libs_stayed), ull(r28torchk_ks.small_to_card), all_on ? 1 : 0, r28torchk_sw.no_rule ? 1 : 0, ull(r28torchk_ks.rule_skipped));
  }
