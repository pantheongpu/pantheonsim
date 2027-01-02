  // ---- round 38 part H (patch 0225, vgpu/host_gpu_r38_sibling.hpp, docs/pttrain-r38.md): VGPU_HOST_GPU_SIBLING ---------------------------------------
  // (Inside Runtime::Impl; mu held by the callers.) A launch of a kernel the card's build has only as a stub goes on as its sibling: from here to the card everything
  // (verdict, tables, function, pass-through) knows it by the sibling's name, through an EntryFn of its own that lives as long as the module. The router, before
  // this, and the simulator, after a refusal, have the program's kernel.
  const bool r38sb_on = r38sb::on([](const char* n) -> const char* { return std::getenv(n); });
  struct R38Sb {
    const void* key = nullptr;               // the module's (modkey_unloaded)
    uint32_t asked = 0;                      // the launch's shared memory the answer is for
    std::unique_ptr<ptx::EntryFn> fn;        // null: none
    uint32_t shared = 0;
    std::string of;                          // the program's kernel
    bool unfit = false;                      // the card has that one itself
  };
  std::unordered_map<const void*, R38Sb> r38sb_known;   // by the program's kernel (ModKey)
  std::unordered_map<const ptx::EntryFn*, R38Sb*> r38sb_as;   // by the sibling's EntryFn
  uint64_t r38sb_kernels = 0, r38sb_launches = 0, r38sb_sent = 0, r38sb_unfits = 0;

  // The sibling the launch goes on as, or null. The card's architecture is known once its driver is up; before that a launch is what it was.
  const R38Sb* r38sb_of(const ptx::EntryFn& fn, uint32_t shared) {
    if (!r38sb_on || mode != Mode::Turbo || !host_known || !fn.sass || fn.sass->sm == host_sm) return nullptr;
    const auto it = r38sb_known.find(fn.uid.key());
    if (it != r38sb_known.end() && it->second.asked == shared) return it->second.fn && !it->second.unfit ? &it->second : nullptr;
    R38Sb e;
    e.key = module_key(fn);
    e.asked = shared;
    const r38sb::Answer a = r38sb::sibling(fn.name, shared, fn.sass->sm, host_sm);
    if (!a.name.empty()) {
      e.fn = std::make_unique<ptx::EntryFn>(fn);
      e.fn->name = a.name;
      e.shared = a.shared;
      e.of = fn.name;
      // The size rules read a kernel's length in the simulator's image, where the sibling is a stub in its turn: the length of the one the program launched.
      const SimShape sh = sim_shape(fn);
      sim_shapes[std::make_pair(fn.sass->uid.key(), a.name)] = sh;
      ++r38sb_kernels;
    }
    if (logging() && (!a.name.empty() || *a.why))
      std::fprintf(stderr, "host_gpu_sibling: %s (%u bytes shared): %s\n", fn.name.c_str(), shared, a.name.empty() ? a.why : ("the card runs " + a.name).c_str());
    if (it != r38sb_known.end() && it->second.fn) r38sb_forget(it->second.fn.get());
    R38Sb& k = r38sb_known[fn.uid.key()] = std::move(e);
    if (!k.fn) return nullptr;
    r38sb_as[k.fn.get()] = &k;
    return &k;
  }
  // The verdict on `fn` in the image the card is given: why it may not stand in there, or null (it may, or is no sibling). It may when the program's kernel is refused in
  // that image as other code than the simulator's (host_gpu_r27_vars_members.inc; a stub's message is what the simulator's build lacks). An image of the simulated
  // architecture's code (one built for that alone, PTX) has it the other way round: there the program's kernel goes on under its own name, from the next launch.
  const char* r38sb_unfit(const void* mc, const ptx::EntryFn& fn) {
    const auto it = r38sb_as.find(&fn);
    if (it == r38sb_as.end() || r27_kernel_refused(mc, it->second->of)) return nullptr;
    it->second->unfit = true;
    ++r38sb_unfits;
    return "the card has the program's own kernel, not a stub of it (VGPU_HOST_GPU_SIBLING)";
  }
  template <class Gone>
  void r38sb_dropped(const Gone& gone) {   // modules the program unloaded (modkey_unloaded)
    for (auto it = r38sb_known.begin(); it != r38sb_known.end();) {
      if (!gone(it->second.key)) {
        ++it;
        continue;
      }
      r38sb_as.erase(it->second.fn.get());
      it = r38sb_known.erase(it);
    }
  }
  // The tables that know a kernel by its EntryFn's address, before that EntryFn goes.
  void r38sb_forget(const ptx::EntryFn* f) {
    fast_last = nullptr;
    fast_last_fn = nullptr;
    r28passthru_last = {};
    r38sb_as.erase(f);
    home_fns.erase(f);
    fast_keeps.erase(f);
    r28passthru_fns.erase(f);
  }
  void r38sb_summary() const {
    if (!r38sb_on) return;
    std::fprintf(stderr, "host_gpu_sibling: on=1 kernels=%llu launches=%llu sent=%llu unfit=%llu card_sm=%d sm=%d\n", static_cast<unsigned long long>(r38sb_kernels),
                 static_cast<unsigned long long>(r38sb_launches), static_cast<unsigned long long>(r38sb_sent), static_cast<unsigned long long>(r38sb_unfits), host_sm, want_sm);
  }
