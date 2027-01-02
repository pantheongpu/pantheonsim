  // ---- round 34 part Q (patch 0137, docs/kcache-r34.md): VGPU_HOST_GPU_SECONDRUN_AHEAD ------------------------------------------------------------
  //
  // (vgpu/host_gpu_r34_kahead.hpp has the rules.) r34ka_seen (try_launch, mu held) remembers each module a launch reaches, once; at exit
  // r34ka_finish makes the card image of each module the card never loaded and adds the Mercury ones to 0132's list (r34sr_noted), which 0132's exit
  // step queues for its helper. Only with 0132 on and turbo's own driver cache (r34sr_ready).
  struct R34kaRec {
    const void* key = nullptr;
    std::string name;
    std::shared_ptr<const sass::Module> sass;
    std::shared_ptr<const CardSource> card;
  };
  int r34ka_state = 0;   // 0 not asked, 1 on, -1 off
  std::set<const void*> r34ka_keys;
  std::vector<R34kaRec> r34ka_recs;
  r34ka::Stats r34ka_st;
  static std::vector<Impl*>& r34ka_impls() {   // (every device's Impl with the switch on; made before the exit handler is registered, so it outlives it)
    static std::vector<Impl*> v;
    return v;
  }
  static std::mutex& r34ka_impls_mu() {
    static std::mutex m;
    return m;
  }
  void r34ka_seen(const ptx::EntryFn& fn) {
    if (r34ka_state < 0) return;
    if (r34ka_state == 0) {
      r34ka_state = -1;
      if (mode != Mode::Turbo || !r34ka::on() || !r34sr_ready()) return;
      r34ka_state = 1;
      std::lock_guard<std::mutex> g(r34ka_impls_mu());
      std::vector<Impl*>& impls = r34ka_impls();   // (made before the handler is registered: its destructor runs after the handler)
      static bool registered = false;
      if (!registered) {
        registered = true;
        // (registered after the summary's handler, which for_device registers when the first runtime is made: so this one runs first, and the 0132
        // exit step in that handler sees what it adds. No lock is taken, as the summary's handler takes none: the program's threads are done.)
        std::atexit([] {
          for (Impl* im : r34ka_impls()) try { im->r34ka_finish(); } catch (...) {}
        });
      }
      impls.push_back(this);
    }
    if (!fn.sass || fn.sass->image.empty()) return;   // (only a module with the simulator's own cubin: its hash names the module across runs)
    const void* key = module_key(fn);
    if (!r34ka_keys.insert(key).second) return;
    r34ka_recs.push_back({key, fn.name, fn.sass, fn.card});
  }
  // Whether the card's image of a module would be PTX (module_card's pick, without making the image: its PTX path reads the function's body, which a
  // remembered module does not keep).
  bool r34ka_picks_ptx(const ptx::EntryFn& fn) {
    const std::vector<CardCandidate>* cands = fn.card ? &fn.card->list(image_sm()) : nullptr;
    if (cands && cands->empty() && fn.card->fill) cands = nullptr;
    if (!cands) return false;   // (the simulator's own cubin)
    const int pick = pick_card_image(*cands, image_sm());
    return pick < 0 || (*cands)[static_cast<size_t>(pick)].kind == CardCandidate::Ptx;   // (no plain pick: only a PTX retarget is left)
  }
  void r34ka_finish() {
    if (r34ka_state != 1) return;
    const auto t0 = std::chrono::steady_clock::now();
    const std::string done = r34sr_dir + "/done/";
    r34sr::mkdir1(r34sr_dir);
    r34sr::mkdir1(r34sr_dir + "/done");
    std::set<std::string> have;
    for (const r34sr::Noted& x : r34sr_noted) have.insert(x.hash);
    const uint64_t cap = r34ka::cap_bytes(std::getenv("VGPU_HOST_GPU_SECONDRUN_AHEAD_MIB"));
    uint64_t total = 0;
    // (module_card counts what it makes in the run's numbers, which the summary prints after this handler, and in ImageRent's rate, which the history
    // keeps: both are put back, so the switch changes neither)
    const auto ks_was = ks;
    const auto rent_was = image_rent;
    for (const R34kaRec& rec : r34ka_recs) {
      r34ka::Facts f;
      std::string mark;
      const sass::Module* sim = rec.sass.get();
      f.loaded = modules.count(rec.key) != 0;
      if (!f.loaded) {
        mark = "A" + r34sr::hash_text(sim->image.data(), sim->image.size());
        f.marked = r34sr::exists(done + mark);
      }
      f.no_card = !host_known;
      ptx::EntryFn light;   // (what module_card reads of a cubin module: its key's two pointers)
      light.name = rec.name;
      light.sass = rec.sass;
      light.card = rec.card;
      const void* bytes = nullptr;
      size_t n = 0;
      std::string h;
      if (!f.loaded && !f.marked && !f.no_card) {
        const auto it = module_cards.find(rec.key);
        f.ptx = it != module_cards.end() ? it->second.is_ptx : r34ka_picks_ptx(light);
        if (!f.ptx) {
          ModuleCard& mc = it != module_cards.end() ? it->second : module_card(light);
          f.ptx = mc.is_ptx;
          f.refused = !mc.refuse.empty() || mc.load_failed || (!mc.patched && !mc.use_own && !mc.view);
          if (!f.ptx && !f.refused) {
            bytes = mc.patched ? static_cast<const void*>(mc.image.bytes.data()) : mc.use_own ? static_cast<const void*>(mc.own.data()) : static_cast<const void*>(sim->image.data());
            n = mc.patched ? mc.image.bytes.size() : mc.use_own ? mc.own.size() : sim->image.size();   // (function_for's choice of bytes)
            f.mercury = r34sr::has_mercury(bytes, n);
            if (f.mercury) {
              h = r34sr::hash_text(bytes, n);
              f.done = r34sr::exists(done + h);
              f.dup = have.count(h) != 0;
              f.over_cap = total + n > cap;
            }
          }
        }
      }
      const r34ka::Act a = r34ka::decide(f);
      r34ka_st.count(a);
      if (a == r34ka::Act::Queue) {
        r34sr_noted.push_back({h, std::string(static_cast<const char*>(bytes), n)});
        have.insert(h);
        total += n;
        r34ka_st.queued_mib += static_cast<double>(n) / (1 << 20);
      }
      if (r34ka::marks(a) && !mark.empty())
        if (FILE* fp = std::fopen((done + mark).c_str(), "w")) std::fclose(fp);
    }
    ks = ks_was;
    image_rent = rent_was;
    r34ka_recs.clear();
    r34ka_st.s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    r34ka::print(r34ka_st);
  }
