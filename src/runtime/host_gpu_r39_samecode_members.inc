  // ---- round 39 part c (patch 0253, docs/splitbig-r39.md): VGPU_HOST_GPU_SAMECODE (vgpu/host_gpu_r39_samecode.hpp) ----
  //
  // Asked for an instruction of class Never where the card's image is not the simulator's file: whether the section is the simulator's all the same. Summary line `host_gpu_samecode:`
  // (the questions, the yeses).
  const bool r39sc_on = r39sc::on();
  uint64_t r39sc_asked = 0, r39sc_same = 0;
  bool r39sc_code(InsnClass c, const sass::Module* sim, const sass::Code& sec, bool ptx) {
    if (!r39sc_on || c != InsnClass::Never || ptx || !sim || !r28bigcard_on) return false;
    ++r39sc_asked;
    const auto it = sim->code_index.find(sec.section);
    const bool y = it != sim->code_index.end() && it->second < sim->code.size() && r39sc::same(sec, sim->code[it->second]);
    r39sc_same += y;
    return y;
  }
  void r39sc_summary() const {
    if (r39sc_on) std::fprintf(stderr, "host_gpu_samecode: on=1 asked=%llu same=%llu\n", static_cast<unsigned long long>(r39sc_asked), static_cast<unsigned long long>(r39sc_same));
  }
