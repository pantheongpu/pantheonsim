  // ---- round 39 part f (patch 0256, docs/frameworks-r39.md; vgpu/host_gpu_r39_rpcmov.hpp): VGPU_HOST_GPU_RPCMOV ----
  uint64_t r39rpc_kernels = 0, r39rpc_refused = 0;   // (code sections with an RPCMOV)
  // Whether this section's RPCMOVs are a spare register's, on the simulator's own image. Asked by the class scan, whose answer is kept for the kernel.
  InsnClass r39rpc_note(InsnClass c, const sass::Instr& ins, const ptx::EntryFn& fn, const ModuleCard& mc, const sass::Code& sec) {
    if (c != InsnClass::Never || ins.op != sass::Op::RPCMOV || !r39rpc::on()) return c;
    r39rpc::Image m;
    m.same_as_sim = mc.same_as_sim, m.ptx = mc.is_ptx, m.own_bytes = mc.use_own, m.patched = mc.patched;
    m.cut = fn.card && fn.card->whole && !mc.from_cut;
    m.image_sm = sec.sm, m.card_sm = host_known ? host_sm : 0, m.sim_sm = want_sm;
    const auto at = [&](size_t i) -> const sass::Instr& { return sec.instr(i); };
    const bool ok = r39rpc::own_image(m) && r39rpc::spare_register(r39rpc::classify(sec.count, at));
    size_t first = 0;
    while (first < sec.count && at(first).op != sass::Op::RPCMOV) ++first;
    if (first < sec.count && at(first).pc == ins.pc) ++(ok ? r39rpc_kernels : r39rpc_refused);   // (once a section)
    return ok ? InsnClass::Extra : c;
  }
  void r39rpc_summary() const {
    if (r39rpc::on()) std::fprintf(stderr, "host_gpu_rpcmov: on=1 kernels=%llu refused=%llu\n", static_cast<unsigned long long>(r39rpc_kernels), static_cast<unsigned long long>(r39rpc_refused));
  }
