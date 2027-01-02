  // ---- round 38 part C (patch 0219, docs/prefill-r38.md; vgpu/host_gpu_r38_prefill.hpp): a replay cut at the nodes a card graph cannot hold ----
  // Members of Runtime::Impl, included in its body after the card graphs' (mu held where they are used).
  bool r38pf_seg_on = false, r38pf_reg_on = false;
  r38pf::Orphans r38pf_orphans;
  r38pf::Ranges r38pf_ranges;   // (the API lock held: the registrations and the program's copies)
  std::atomic<uint64_t> r38pf_replays{0}, r38pf_card{0}, r38pf_nodes{0}, r38pf_regs{0}, r38pf_reg_bytes{0}, r38pf_reg_ns{0};
  void r38pf_init() {
    r38pf_seg_on = mode == Mode::Turbo && r38pf::switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_GRAPHSEG"));
    r38pf_reg_on = mode == Mode::Turbo && r38pf::switch_on(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_HOSTREG"));
    if (r38pf_seg_on) r26_plans.limit = r38pf::kMaxPlans;
  }
  void r38pf_summary() const {
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    if (r38pf_seg_on)
      std::fprintf(stderr, "host_gpu_graphseg: on=1 replays=%llu card=%llu by_node=%llu card_graphs=%zu\n", ull(r38pf_replays.load()), ull(r38pf_card.load()), ull(r38pf_nodes.load()), r26_plans.size());
    if (r38pf_reg_on)
      std::fprintf(stderr, "host_gpu_hostreg: on=1 registered=%llu mib=%.1f ms=%.3f\n", ull(r38pf_regs.load()), static_cast<double>(r38pf_reg_bytes.load()) / (1 << 20), static_cast<double>(r38pf_reg_ns.load()) / 1e6);
  }
