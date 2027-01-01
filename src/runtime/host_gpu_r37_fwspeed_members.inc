  // ---- round 37 part G (patch 0201, docs/fwspeed-r37.md; vgpu/host_gpu_r37_fwspeed.hpp): VGPU_HOST_GPU_FWSPEED ----
  // Included in Runtime::Impl's body by host_gpu_r29_thin_members.inc. mu held by every caller.
  struct R37FwStats {
    uint64_t spins = 0, spin_waits = 0, stamps = 0, elapsed = 0, scans = 0, scan_bytes = 0, scan_skipped = 0, scan_failed = 0, staged = 0;
    double spin_wait_s = 0, scan_s = 0;
  } r37fw_st;
  // The first library call: TensorFlow's products of reduced precision (it sets TF32 for every one) are the card library's from the first one on, whatever
  // their size (VGPU_HOST_GPU_LIBS_SAME_TF32, patch 0114, for these programs). A small one computed on the host has other bits than cuBLAS gives.
  bool r37fw_libs_seen = false;
  void r37fw_libs() {
    if (r37fw_libs_seen) return;
    r37fw_libs_seen = true;
    if (r37fw::parts().tf32 && r37fw::framework_loaded()) libs.same_tf32 = true;
  }
  bool r37fw_spinning = false;   // a delay kernel was queued and nothing has waited for the card since

  // XLA's delay kernel, queued (try_launch, before the launch is routed: it touches no device memory, so nothing is pushed and no chunk changes side).
  // False: an ordinary launch.
  bool r37fw_spin(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem) {
    if (!r37fw::parts().spin || mode != Mode::Turbo || dead || verify || fn.name != r37fw::kDelayKernel || cfg.cooperative) return false;
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    for (const MemoryManager::HostSpan& sp : mem.host_spans()) spans.emplace_back(sp.base, sp.len);
    if (!r37fw::is_delay_kernel(fn.name, cfg.grid.data(), cfg.block.data(), args, sim_shape(fn).loop, spans)) return false;
    InternalScope internal;
    if (!start_sh) begin_start();
    if (!await_start() || r36h_remote()) return false;
    settle();   // (one at a time; a launch that failed before this one is said here)
    if (dead || !kernel_eligible(fn, cfg, args, mem).ok) return false;
    api.cuCtxSetCurrent(ctx);
    if (!pin_host_maps(mem)) return false;
    CUfunction f = function_for(fn);
    if (!f) return false;
    void* params[2] = {const_cast<uint8_t*>(args[0].data()), const_cast<uint8_t*>(args[1].data())};
    watchdog.arm(fn.name);
    if (api.cuLaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, nullptr, params, nullptr)) {   // (refused, not run: the simulator has it)
      watchdog.disarm();
      return false;
    }
    inflight = r37fw_spinning = true;
    inflight_kernel = fn.name;
    ++stats.card_runs;
    ++r37fw_st.spins;
    return true;
  }
  // settle(), after its wait of `s` seconds.
  void r37fw_waited(double s) {
    if (!r37fw_spinning) return;
    r37fw_spinning = false;
    if (s > 0.05) ++r37fw_st.spin_waits, r37fw_st.spin_wait_s += s;   // (the kernel's time limit, not the program's flag, ended it)
  }

  // Events on the card. A ticket is an index into r37fw_events plus 1; 0: none.
  std::vector<CUevent> r37fw_events;
  std::vector<int64_t> r37fw_free;
  CUresult (*r37fw_elapsed_fn)(float*, CUevent, CUevent) = nullptr;
  bool r37fw_events_tried = false;
  int64_t r37fw_stamp(int64_t ticket) {
    if (!r37fw::parts().stamp || mode != Mode::Turbo || !start_ready || dead || verify || r36h_remote() || !api.cuEventCreate || !api.cuEventRecord) return 0;
    InternalScope internal;
    if (!r37fw_events_tried) {
      r37fw_events_tried = true;
      if (api.lib) {
        r37fw_elapsed_fn = reinterpret_cast<decltype(r37fw_elapsed_fn)>(dlsym(api.lib, "cuEventElapsedTime_v2"));
        if (!r37fw_elapsed_fn) r37fw_elapsed_fn = reinterpret_cast<decltype(r37fw_elapsed_fn)>(dlsym(api.lib, "cuEventElapsedTime"));
      }
    }
    if (!r37fw_elapsed_fn) return 0;
    api.cuCtxSetCurrent(ctx);
    if (!ticket) {
      if (!r37fw_free.empty()) ticket = r37fw_free.back(), r37fw_free.pop_back();
      else {
        CUevent e = nullptr;
        if (api.cuEventCreate(&e, 0)) return 0;
        r37fw_events.push_back(e);
        ticket = static_cast<int64_t>(r37fw_events.size());
      }
    }
    if (api.cuEventRecord(r37fw_events[static_cast<size_t>(ticket - 1)], nullptr)) {
      r37fw_free.push_back(ticket);
      return 0;
    }
    ++r37fw_st.stamps;
    return ticket;
  }
  void r37fw_unstamp(int64_t ticket) { if (ticket) r37fw_free.push_back(ticket); }
  bool r37fw_elapsed(int64_t a, int64_t b, float* ms) {
    if (!a || !b || dead || !r37fw_elapsed_fn) return false;
    InternalScope internal;
    settle();
    api.cuCtxSetCurrent(ctx);
    if (r37fw_elapsed_fn(ms, r37fw_events[static_cast<size_t>(a - 1)], r37fw_events[static_cast<size_t>(b - 1)])) return false;
    ++r37fw_st.elapsed;
    return true;
  }

  // Part `copy`: the source of a copy queued on the card. The driver stages a pageable source before cuMemcpyHtoDAsync returns, and reads one registered with
  // it (pin_host_maps) when the copy runs: the program, told by the simulator that its copy is done, may have written there again by then. Those go by a copy.
  const void* r37fw_source(const void* src, uint64_t len) {
    const uint64_t at = reinterpret_cast<uint64_t>(src);
    if (r38sb_st.pinned && r38sb::host_blocks().touches(at, len)) {   // (round 38 part S, patch 0229: a block of the program's registered for its reads)
      r37fw_staged.assign(static_cast<const uint8_t*>(src), static_cast<const uint8_t*>(src) + len);
      return r37fw_staged.data();
    }
    if (!r37fw::parts().copy || pinned.empty()) return src;
    auto it = pinned.lower_bound(at + len);
    if (it == pinned.begin() || (--it)->first + it->second <= at) return src;
    r37fw_staged.assign(static_cast<const uint8_t*>(src), static_cast<const uint8_t*>(src) + len);
    ++r37fw_st.staged;
    return r37fw_staged.data();
  }
  std::vector<uint8_t> r37fw_staged;

  // Part `zero`: a pull of `n` bytes of the entry at `base` from chunk `first` on, whole chunks and maybe a last short one. True: done, or `*runs` (byte offset and length) is what is left to copy.
  CUmodule r37fw_scan_mod = nullptr;
  CUfunction r37fw_scan_f = nullptr;
  CUdeviceptr r37fw_map = 0;
  uint64_t r37fw_map_cells = 0;
  bool r37fw_scan_off = false;
  std::vector<const uint8_t*> r37fw_ptrs;
  bool r37fw_pull_runs(uint64_t base, uint64_t first, uint64_t n, std::vector<std::pair<uint64_t, uint64_t>>* runs) {
    if (!r37fw::parts().zero || r37fw_scan_off || n < r37fw::kScanMin || !gate_mem || r36h_remote() || !api.cuMemAlloc) return false;
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t chunks = n / r37fw::kChunk, addr = base + first * r37fw::kChunk;
    std::vector<uint8_t> host_zero(chunks, 0);   // what the simulator holds: untouched, or set to zero as a whole
    bool some = false;
    r37fw_ptrs.resize(chunks);
    if (gate_mem->card_chunk_ptrs(base, first, chunks, r37fw_ptrs.data()) != 1) return false;
    for (uint64_t c = 0; c < chunks; ++c)
      if (r37fw::zero_chunk(r37fw_ptrs[c])) host_zero[c] = 1, some = true;
    if (!some) return false;
    const auto off = [&] {   // (not fatal: the pull copies everything, as before)
      r37fw_scan_off = true;
      ++r37fw_st.scan_failed;
      return false;
    };
    if (!r37fw_scan_f && (api.cuModuleLoadData(&r37fw_scan_mod, r37fw::kZeroScanPtx) || api.cuModuleGetFunction(&r37fw_scan_f, r37fw_scan_mod, "vgpu_zero_scan"))) return off();
    if (r37fw_map_cells < chunks) {   // (grown by doubling; the smaller one is kept until the process ends: this driver table has no free)
      const uint64_t want = std::max<uint64_t>(chunks, std::max<uint64_t>(r37fw_map_cells * 2, 1u << 16));
      if (api.cuMemAlloc(&r37fw_map, want)) return off();
      r37fw_map_cells = want;
    }
    std::vector<uint8_t> card(chunks, 1);
    CUdeviceptr src = addr, map = r37fw_map;
    void* params[2] = {&src, &map};
    if (api.cuMemsetD8(map, 0, chunks) || api.cuLaunchKernel(r37fw_scan_f, static_cast<unsigned>(chunks), 1, 1, 256, 1, 1, 0, nullptr, params, nullptr) || api.cuCtxSynchronize() ||
        api.cuMemcpyDtoH(card.data(), map, chunks))
      return off();
    uint64_t copied = 0;
    for (const auto& [c, k] : r37fw::copy_runs(card, host_zero)) runs->emplace_back(c * r37fw::kChunk, k * r37fw::kChunk), copied += k;
    if (const uint64_t tail = n - chunks * r37fw::kChunk) {
      if (!runs->empty() && runs->back().first + runs->back().second == n - tail) runs->back().second += tail;
      else runs->emplace_back(n - tail, tail);
    }
    ++r37fw_st.scans;
    r37fw_st.scan_bytes += n;
    r37fw_st.scan_skipped += (chunks - copied) * r37fw::kChunk;
    r37fw_st.scan_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
  }

  void r37fw_summary() const {
    const r37fw::Parts& p = r37fw::parts();
    if (!p.any()) return;
    const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    std::fprintf(stderr, "host_gpu_fwspeed: spin=%d stamp=%d zero=%d graph=%d first=%d adjoint=%d copy=%d fill=%d solver=%d plan=%d tf32=%d wheels=%d fills=%llu spins=%llu spin_timeouts=%llu spin_wait_s=%.6f stamps=%llu elapsed=%llu scans=%llu scan_mib=%.1f scan_skipped_mib=%.1f scan_failed=%llu scan_s=%.6f staged=%llu\n",
                 p.spin, p.stamp, p.zero, p.graph, p.first, p.adjoint, p.copy, p.fill, p.solver, p.plan, p.tf32, p.wheels, ull(r36cm_st.fills), ull(r37fw_st.spins), ull(r37fw_st.spin_waits), r37fw_st.spin_wait_s, ull(r37fw_st.stamps), ull(r37fw_st.elapsed), ull(r37fw_st.scans),
                 r37fw_st.scan_bytes / 1048576.0, r37fw_st.scan_skipped / 1048576.0, ull(r37fw_st.scan_failed), r37fw_st.scan_s, ull(r37fw_st.staged));
  }
