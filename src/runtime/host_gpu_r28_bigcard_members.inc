  // ---- round 28 part M (patch 0069, docs/bigcard-r28.md): card-local sm_90-and-later forms on the simulator's own image -------------------------
  //
  // (vgpu/host_gpu_r28_bigcard.hpp has the rule.) With VGPU_HOST_GPU_BIGCARD=1 an instruction turbo_class makes Never is class Extra when it is one of
  // the card-local forms and the card's image is byte for byte the simulator's. Summary line `host_gpu_bigcard:` (switch, instructions admitted, the
  // kernels they were in).
  bool r28bigcard_on = r28bigcard_env_on();
  uint64_t r28bigcard_insns = 0;
  std::set<std::string> r28bigcard_kernels;
  InsnClass r28bigcard_note(InsnClass c, const sass::Instr& ins, bool same_image, const std::string& kernel) {
    const InsnClass d = r28bigcard_class(c, ins.mnemonic, ins.mods, same_image, r28bigcard_on);
    if (d != c) {
      ++r28bigcard_insns;
      r28bigcard_kernels.insert(kernel);
    }
    return d;
  }
  void r28bigcard_summary() const {
    if (r28bigcard_on)
      std::fprintf(stderr, "host_gpu_bigcard: on=1 admitted_insns=%llu kernels=%zu\n", static_cast<unsigned long long>(r28bigcard_insns), r28bigcard_kernels.size());
  }
