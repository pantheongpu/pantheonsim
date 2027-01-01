  // ---- round 28 part AC (patch 0085, docs/qwen4call-r28.md): a register call to __assertfail right after another, on the simulator's own image -------
  //
  // (vgpu/host_gpu_r28_callabs.hpp has the rule.) With VGPU_HOST_GPU_CALLABS=1, a `CALL.ABS.NOINC Rt` that register_call_to_admitted_extern refused is
  // bounded across the return point of an earlier bounded call, when the card's image is byte for byte the simulator's. Summary line `host_gpu_callabs:`
  // (switch, calls admitted, the kernels they were in).
  bool r28callabs_on = r28callabs_env_on();
  uint64_t r28callabs_calls = 0;
  std::set<std::string> r28callabs_kernels;
  bool r28callabs_note(const sass::Module& m, const sass::Code& sec, size_t call, const TurboSwitches& sw, bool* assert_seen, bool same_image, const std::string& kernel) {
    if (!r28callabs_on || !same_image || !r28callabs_admit(m, sec, call, sw, assert_seen)) return false;
    ++r28callabs_calls;
    r28callabs_kernels.insert(kernel);
    return true;
  }
  void r28callabs_summary() const {
    if (r28callabs_on)
      std::fprintf(stderr, "host_gpu_callabs: on=1 admitted_calls=%llu kernels=%zu\n", static_cast<unsigned long long>(r28callabs_calls), r28callabs_kernels.size());
  }
