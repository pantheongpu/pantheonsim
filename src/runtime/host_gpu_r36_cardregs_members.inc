  // ---- round 36 part P6 (patch 0179, docs/granitetext-r36.md): the register count of a PTX kernel, from the card's driver ---------------------------
  // (vgpu/host_gpu_r36_cardregs.hpp has the rule.) mu is held by the caller, Runtime::card_registers.
  std::map<std::pair<const void*, std::string>, int> r36cr_known;   // by module_key and kernel; 0: the estimate stays
  struct R36CardregsStats {
    uint64_t asked = 0, answered = 0, whole = 0;
    double s = 0, start_s = 0;
  } r36cr_st;

  int r36cr_ask(const ptx::EntryFn& fn) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!await_start()) return 0;
    const auto t1 = std::chrono::steady_clock::now();
    r36cr_st.start_s += std::chrono::duration<double>(t1 - t0).count();
    if (!r36cr::asks(fn.sass != nullptr, host_sm, want_sm) || !api.cuFuncGetAttribute) return 0;
    const ModuleCard& mc = module_card(fn);
    if (!mc.is_ptx || !mc.use_own || mc.load_failed) return 0;   // (the card's image is a cubin, or the card takes none)
    bool cut = false;
    const std::string text = r36cr::question_text(mc.own, fn.name, &cut);
    r36cr_st.whole += !cut;
    ++r36cr_st.asked;
    api.cuCtxSetCurrent(ctx);
    CUmodule mod = nullptr;
    CUfunction f = nullptr;
    int regs = 0;
    const CUresult r = r27_load(&mod, text.c_str(), true);
    if (r == 0 && (api.cuModuleGetFunction(&f, mod, fn.name.c_str()) || api.cuFuncGetAttribute(&regs, kFuncAttrNumRegs, f))) regs = 0;
    if (r == 0 && api.cuModuleUnload) api.cuModuleUnload(mod);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    r36cr_st.s += s;
    r36cr_st.answered += regs > 0;
    if (logging())
      std::fprintf(stderr, "host_gpu: %s: %d registers on the card (%s, %.3f s%s)\n", fn.name.c_str(), regs, cut ? "this kernel compiled alone" : "the whole module compiled", s,
                   r ? ", the driver refused the text: the estimate stays" : "");
    return regs;
  }
  void r36cr_summary() const {
    if (!r36cr::on()) return;
    std::fprintf(stderr, "host_gpu_cardregs: asked=%llu answered=%llu whole=%llu compile_s=%.6f start_s=%.6f\n", static_cast<unsigned long long>(r36cr_st.asked),
                 static_cast<unsigned long long>(r36cr_st.answered), static_cast<unsigned long long>(r36cr_st.whole), r36cr_st.s, r36cr_st.start_s);
  }
