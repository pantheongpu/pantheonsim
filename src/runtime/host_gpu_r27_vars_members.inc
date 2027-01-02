  // ---- round 27 part H (patch 0065, docs/card-eligible-r27.md section 3): a card image whose variables are laid out unlike the simulator's ----------------
  //
  // (vgpu/host_gpu_r27_vars.hpp has the rules.) module_variables refused every module whose card image is another build than the simulator's with its
  // variables at other offsets (PyTorch's sm_86 cubin on an L4 while a simulated H100 runs the sm_90 one: 26 elementwise kernels of mini-Ergo). Here each
  // variable of the card's image is matched with the simulator's one, by name, or by its bytes for a compiler-made literal, and every reference of the
  // card's code is patched with the address of the simulator's variable. A named variable that does not match, or a reference into no variable, refuses
  // the module as before. A string the simulator's build lacks is left to the driver, and each kernel that can read it (its code or a constant-bank slot
  // that holds its address) is refused alone (r27_kref): in PyTorch that string is the assert of a kernel the card's build has as a stub only, which
  // would fail on the card. VGPU_HOST_GPU_VARS_MOVE=0 turns it off (the refusal of round sp66).
  bool r27_vars = !r27_env_off("VGPU_HOST_GPU_VARS_MOVE");
  // (round 27 section 4) The spread of round 26 measures a window with address reservations by the sum of its live ranges (VGPU_HOST_GPU_LIVE_SUM=0: by its span).
  bool r27_live_sum = !r27_env_off("VGPU_HOST_GPU_LIVE_SUM");
  struct R27VarStats {
    uint64_t modules = 0, refused = 0, named = 0, literals = 0, literal_dups = 0, moved = 0, unmatched = 0, kernels_refused = 0, kernels_kept = 0;
  } r27v;
  // A module's card (ModuleCard) with strings left to the driver -> what its kernels can read, and each kernel's answer, worked out the first time the kernel
  // is judged (decoding every kernel of a PyTorch module up front cost mini-B 7 % of its prefill).
  struct R27Kref {
    const sass::Module* view = nullptr;
    R27Left left;
    std::string why_layout;
    std::map<std::string, std::string> answer;   // kernel -> its refusal ("" : none)
  };
  std::map<const void*, R27Kref> r27_kref;

  // The kernel's own refusal, or null.
  const std::string* r27_kernel_refused(const void* mc, const std::string& kernel) {
    const auto m = r27_kref.find(mc);
    if (m == r27_kref.end()) return nullptr;
    R27Kref& kr = m->second;
    auto k = kr.answer.find(kernel);
    if (k == kr.answer.end()) {
      std::string what, why;
      if (r27_kernel_reads(*kr.view, kernel, kr.left, &what)) {
        why = "module variables: " + kr.why_layout + "; the card's build of this kernel reads a string the simulator's build lacks (" + what +
              "): its code is another than the simulator's";
        ++r27v.kernels_refused;
      } else {
        ++r27v.kernels_kept;
      }
      k = kr.answer.emplace(kernel, std::move(why)).first;
    }
    return k->second.empty() ? nullptr : &k->second;
  }
  // Whether the kernel (its code and the functions it reaches) can read what `l` lists. Unknown reads (a bank picked by a register, an indexed LDC of a
  // listed bank, a function with no code here) count as reads.
  static bool r27_kernel_reads(const sass::Module& m, const std::string& kernel, const R27Left& l, std::string* what) {
    if (l.kernels.count(kernel)) return *what = "its constant bank", true;
    std::vector<std::string> fns = sass::reachable(m, kernel);   // (the functions it calls; the kernel itself first)
    fns.insert(fns.begin(), kernel);
    for (const std::string& f : fns) {
      const std::string sec = ".text." + f;
      if (l.code_sections.count(sec)) return *what = "its code (" + f + ")", true;
      const auto ci = m.code_index.find(sec);
      if (ci == m.code_index.end()) {   // (an external function the driver links, __assertfail or vprintf: it reads what the kernel passes it, which is scanned here)
        if (std::find(m.cubin.externs.begin(), m.cubin.externs.end(), f) != m.cubin.externs.end()) continue;
        return *what = "a function with no code (" + f + ")", true;
      }
      const sass::Code& code = m.code[ci->second];
      for (size_t i = 0; i < code.count; ++i) {
        const sass::Instr& ins = code.instr(i);
        for (const sass::Operand& o : ins.src) {
          if (o.kind == sass::Kind::UCBank && !l.bank_slots.empty()) return *what = "a constant bank chosen by a register", true;
          if (o.kind != sass::Kind::CBank || !l.bank_slots.count(o.reg)) continue;
          if (ins.mnemonic.rfind("LDC", 0) == 0) return *what = "an indexed load of constant bank " + std::to_string(o.reg), true;
          if (r27_reads_slot(l, o.reg, o.imm)) return *what = "c[" + std::to_string(o.reg) + "][" + std::to_string(o.imm) + "]", true;
        }
      }
    }
    return false;
  }

  // The module's card image with every reference at the simulator's variable. False: not done (mc.refuse says why, with `why_layout`, the layout check's reason).
  template <class MC>
  bool r27_vars_module(MC& mc, const sass::Module& sim, const sass::Module& view, const uint8_t* bytes, size_t n, const std::string& why_layout) {
    const R27VarMap vm = r27_match_vars(view.cubin, sim.cubin);
    std::string why = vm.why;
    for (const auto& [sec, v] : vm.by_section)
      for (const R27VarMap::Entry& e : v)
        if (why.empty() && !e.leave && !sim.section_va.count(e.sim_section)) why = "the simulator gave " + e.sim_section + " no address";
    if (!why.empty()) {
      ++r27v.refused;
      mc.refuse = "module variables: " + why_layout + " (" + why + ")";
      return false;
    }
    const std::function<std::optional<uint64_t>(const std::string&, uint64_t)> moved = [&](const std::string& sec, uint64_t off) -> std::optional<uint64_t> {
      const auto p = vm.at(sec, off);
      if (!p) return std::nullopt;
      if (p->leave) return kLeaveToDriver;
      return sim.section_va.at(p->section) + p->off;
    };
    mc.image = card_image_at_sim_addresses(
        bytes, n, [&](const std::string& sec) -> std::optional<uint64_t> { return vm.by_section.count(sec) ? std::optional<uint64_t>(0) : std::nullopt; }, &moved);
    if (!mc.image.ok) {
      ++r27v.refused;
      mc.refuse = "module variables: " + why_layout + " (" + mc.image.why + ")";
      return false;
    }
    const R27Left left = r27_sort_left(mc.image.left);
    if (!left.module_why.empty()) {
      ++r27v.refused;
      mc.refuse = "module variables: " + why_layout + " (" + left.module_why + ")";
      return false;
    }
    if (!left.empty()) r27_kref[&mc] = R27Kref{&view, left, why_layout, {}};
    mc.patched = true;
    for (const auto& [sec, v] : vm.by_section)   // (a bank's variables are where the simulator's are: r27_match_vars refused any other)
      if (sec.rfind(".nv.constant", 0) == 0) mc.banks.emplace_back(sec, sim.section_va.at(sec));
    ++r27v.modules;
    r27v.named += vm.named;
    r27v.literals += vm.literals;
    r27v.literal_dups += vm.literal_dups;
    r27v.moved += vm.moved;
    r27v.unmatched += vm.unmatched;
    return true;
  }
  void r27_vars_summary() const {
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    std::fprintf(stderr,
                 "host_gpu_vars: on=%d modules=%llu refused=%llu named=%llu literals=%llu literal_dups=%llu moved=%llu unmatched=%llu kernels_refused=%llu kernels_kept=%llu\n",
                 r27_vars ? 1 : 0, ull(r27v.modules), ull(r27v.refused), ull(r27v.named), ull(r27v.literals), ull(r27v.literal_dups), ull(r27v.moved), ull(r27v.unmatched),
                 ull(r27v.kernels_refused), ull(r27v.kernels_kept));
  }
