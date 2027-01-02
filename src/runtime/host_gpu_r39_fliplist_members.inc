  // ---- round 39 part b (docs/splitgive-r39.md section 4, patch 0242): VGPU_HOST_GPU_FLIPLIST (vgpu/host_gpu_r39_fliplist.hpp) ----------------------------------------------
  //
  // Included in Runtime::Impl after the members of patch 0072, whose way out (r28memtrack_reset) and way back (r28memtrack_card_side) call it. mu held in all of it.
  const r39fl::Switch r39fl_sw = r39fl::switch_with([](const char* n) -> const char* { return std::getenv(n); });
  std::vector<std::pair<uint64_t, uint64_t>> r39fl_gone;
  uint64_t r39fl_outs = 0, r39fl_backs = 0, r39fl_looked = 0, r39fl_wrong = 0;
  bool r39fl_unlisted = false;   // some allocation has lazy chunks and no list: the way back walks the table too

  // What stopped being live since the last call goes to its allocation's list. f(allocation, chunk) for each.
  template <class F>
  void r39fl_take(F&& f) {
    r39fl_gone.clear();
    r28memtrack_lazy->take_gone(&r39fl_gone);
    for (const auto& [base, c] : r39fl_gone) {
      const auto it = res.find(base);
      if (it == res.end() || !it->second.flip || c >= it->second.r.chunks()) continue;
      it->second.flip->add(c);
      f(it->second, c);
    }
  }
  // The first way out of an allocation, after its walk: every chunk that is not live, by the table.
  void r39fl_learn(Res& a) {
    auto f = std::make_shared<r39fl::Flip>();
    const uint64_t n = a.r.chunks();
    r28memtrack_ptrs.resize(n);
    if (gate_mem->card_chunk_ptrs(a.base, 0, n, r28memtrack_ptrs.data()) != 1) return;   // (not heap chunks: never lazy, walked as before)
    r28memtrack_lazy->not_live(r28memtrack_ptrs.data(), n, a.base, &f->dead);
    f->tidied = f->parked = true;
    a.flip = std::move(f);
  }
  // The way back. False: some allocation with lazy chunks has no list: the caller walks the table.
  bool r39fl_back() {
    if (!r39fl_sw.on) return false;
    r39fl_take([](Res&, uint64_t) {});
    std::vector<uint64_t> raised;
    for (auto& [b, a] : res) {
      if (!a.flip || !a.flip->parked) continue;   // (no list: nothing of it is lazy, or r39fl_unlisted says so)
      a.flip->parked = false;
      r39fl_looked += a.flip->dead.size();
      r39fl::back(*a.flip, a.r);
      if (a.slot->load(std::memory_order_relaxed) == 0 && a.r.card_valid()) raised.push_back(a.base);
      update_slot(a);
    }
    if (!raised.empty()) gate_mem->card_void_lookups(raised);
    // Touched since the list was taken, before the gate guarded the allocation: the simulator's bytes are the truth.
    r39fl_take([&](Res& a, uint64_t c) {
      (void)a.r.sim_write(c, c, true);
      update_slot(a);
      ++r28memtrack_st.touched_between;
    });
    ++r39fl_backs;
    if (r39fl_sw.check) r39fl_check();
    return !r39fl_unlisted;
  }
  // "check": every live chunk is the card's, and every chunk of a listed allocation that is not on its list is live.
  void r39fl_check() {
    std::unordered_map<uint64_t, uint64_t> live;
    uint64_t wrong = 0;
    r28memtrack_lazy->for_live([&](uint64_t, uint64_t base, uint64_t idx) {
      const auto it = res.find(base);
      if (it == res.end() || idx >= it->second.r.chunks()) return;
      if (!it->second.flip) {
        wrong += !r39fl_unlisted;
        return;
      }
      ++live[base];
      if (it->second.r.at(idx) != Where::Card) {
        const auto& d = it->second.flip->tidy();
        wrong += !std::binary_search(d.begin(), d.end(), idx);
      }
    });
    for (auto& [b, a] : res)
      if (a.flip && live[b] + a.flip->tidy().size() < a.r.chunks()) wrong += a.r.chunks() - live[b] - a.flip->dead.size();
    r39fl_wrong += wrong;
    if (wrong) std::fprintf(stderr, "host_gpu: FLIPLIST CHECK: %llu chunks are not what their allocation's list says\n", static_cast<unsigned long long>(wrong));
  }
  void r39fl_summary() const {
    if (r39fl_sw.on)
      std::fprintf(stderr, "host_gpu_fliplist: on=1 outs=%llu backs=%llu looked=%llu wrong=%llu\n", static_cast<unsigned long long>(r39fl_outs), static_cast<unsigned long long>(r39fl_backs),
                   static_cast<unsigned long long>(r39fl_looked), static_cast<unsigned long long>(r39fl_wrong));
  }
