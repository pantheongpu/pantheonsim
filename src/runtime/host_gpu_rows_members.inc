  // ---- round 23 (patch 0050, docs/card-rows.md): copies to the card through pinned staging -------------------------------------------------------------
  //
  // Every copy to the card was one host thread reading the simulator's bytes into a pageable vector and cuMemcpyHtoD from it, which the driver copies
  // again into its own pinned buffer before the DMA: 4.5 to 5.3 GB/s measured on the RTX PRO 6000 (host_gpu_rates move_gbps), so a mini-Ergo h4096 first
  // forward spent 0.46 s pushing 2.4 GiB of weights. A copy of at least kPipeMin bytes now goes in kPipeBlock blocks through two pinned buffers: the
  // simulator's bytes are read into one by several host threads (exec::run_parallel, the simulator's own pool, idle while the launching thread pushes)
  // while the DMA of the other block runs (cuMemcpyHtoDAsync on the legacy stream, which every later launch and copy of this context is ordered after).
  // The same bytes reach the same addresses; only when they are read and how changes. push_finish waits for the last blocks, so a caller sees a failed
  // copy where it saw it before (before its launch). Without the driver's calls for it (an old driver), or VGPU_HOST_GPU_PIPE=0, the copy is as before.
  static constexpr uint64_t kPipeMin = 2ull << 20, kPipeBlock = 16ull << 20, kPipeSlice = 1ull << 20;
  static constexpr unsigned kPipeThreads = 6;
  unsigned pipe_threads = kPipeThreads;
  struct PushPipe {
    bool tried = false, ok = false, on = true;
    void* buf[2] = {nullptr, nullptr};
    CUevent ev[2] = {nullptr, nullptr};
    bool busy[2] = {false, false};
    int next = 0;
    uint64_t bytes = 0, blocks = 0;
    double s = 0, read_s = 0, wait_s = 0;
  } pipe;
  // (made by the driver's start thread once its context is current, so that pinning the buffers, about 10 ms, is not on a launch's clock, where it was
  // taken for a slow copy by the measured copy rate, RateBook::move_note; made here by the first copy if the start thread did not)
  bool pipe_ready() {
    if (pipe.tried) return pipe.ok;
    pipe.tried = true;
    if (!pipe.on || !api.cuMemHostAlloc || !api.cuMemcpyHtoDAsync || !api.cuEventCreate || !api.cuEventRecord || !api.cuEventSynchronize) return false;
    for (int k = 0; k < 2; ++k)
      if (api.cuMemHostAlloc(&pipe.buf[k], kPipeBlock, 0) || api.cuEventCreate(&pipe.ev[k], 2 /* CU_EVENT_DISABLE_TIMING */)) {
        if (logging()) std::fprintf(stderr, "host_gpu: no pinned staging for copies to the card: they go as before\n");
        return false;
      }
    pipe.ok = true;
    return true;
  }
  // The simulator's [addr, addr + n) into dst, by up to kPipeThreads host threads (MemoryManager::read takes the table's lock shared). The caller holds mu
  // and has made the range the simulator's (a pushed chunk is host-only), so the workers skip the access gate as the caller does (t_internal).
  static void read_split(MemoryManager& mem, uint64_t addr, uint8_t* dst, uint64_t n, unsigned threads) {
    const unsigned t = read_threads(n, threads, kPipeSlice);
    if (t <= 1) {
      mem.read(addr, dst, n);
      return;
    }
    exec::run_parallel(t, [&](unsigned i) {
      // (the mode's own read, as on the calling thread: without this a worker's read went through the access gate, which waits for the lock the
      // calling thread holds: Ollama hung at its first card push)
      InternalScope internal;
      uint64_t lo = 0, hi = 0;
      read_part(n, t, i, &lo, &hi);
      if (hi > lo) mem.read(addr + lo, dst + lo, hi - lo);
    });
  }
  // Copies the simulator's [addr, addr + n) to the same address on the card. False: the driver refused a copy (the caller's failure path, as before).
  bool push_range(MemoryManager& mem, uint64_t addr, uint64_t n) {
    if (bool r34co_ok = true; r34co_push(mem, addr, n, &r34co_ok)) return r34co_ok;   // (round 34 part U, patch 0141: VGPU_HOST_GPU_PUSHFILL)
    if (n < kPipeMin || !pipe_ready()) {
      push_buf.resize(n);
      mem.read(addr, push_buf.data(), n);
      return api.cuMemcpyHtoD(addr, push_buf.data(), n) == 0;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (uint64_t at = 0; at < n;) {
      const uint64_t len = std::min(n - at, kPipeBlock);
      const int k = pipe.next;
      pipe.next ^= 1;
      if (pipe.busy[k]) {
        pipe.busy[k] = false;
        const auto w0 = std::chrono::steady_clock::now();
        if (api.cuEventSynchronize(pipe.ev[k])) return false;
        pipe.wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
      }
      const auto r0 = std::chrono::steady_clock::now();
      read_split(mem, addr + at, static_cast<uint8_t*>(pipe.buf[k]), len, pipe_threads);
      pipe.read_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - r0).count();
      if (api.cuMemcpyHtoDAsync(addr + at, pipe.buf[k], len, nullptr) || api.cuEventRecord(pipe.ev[k], nullptr)) return false;
      pipe.busy[k] = true;
      ++pipe.blocks;
      at += len;
    }
    pipe.bytes += n;
    pipe.s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
  }
  // The copies push_range started are done (both buffers free). False: one of them failed.
  bool push_finish() {
    bool ok = true;
    const auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < 2; ++k)
      if (pipe.busy[k]) {
        pipe.busy[k] = false;
        ok = api.cuEventSynchronize(pipe.ev[k]) == 0 && ok;
      }
    pipe.s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return ok;
  }

  // Round 23: rent or buy for a module's card image (vgpu/host_gpu_rows.hpp ImageRent). rent_key: the module of the launch kept for it, whose simulator
  // time note_simulated credits.
  ImageRent image_rent;
  bool image_rent_on = true;   // VGPU_HOST_GPU_IMAGE_RENT
  const void* rent_key = nullptr;
  // Round 23: rent or buy for a recorded PTX kernel's first push (vgpu/host_gpu_rows.hpp PushRent). VGPU_HOST_GPU_PUSH_RENT=0: as before.
  PushRent push_rent;
  bool push_rent_on = true;
  bool ptx_first_push_done = false;   // (round 23: ptx_charged_push)
  int start_nice = 0;   // (round 23: the driver start thread's niceness, VGPU_HOST_GPU_START_NICE)

  // Round 23 (docs/card-rows.md): the early policy's keep (patch 0036, Impl::launch), again for a kernel it kept before, without the lookups by name. A
  // decode token of mini-Ergo h1024 is about 1,100 launches the early policy keeps; each went through four maps keyed by the kernel's name (a hundred
  // characters of a PyTorch name, copied into a key for two of them): about a microsecond a launch, 5 % of the token. The same tests on the same values,
  // the same counts; what can change the answer is checked each time (the module's card image made since, the size test on this launch's threads,
  // the switches), and anything else takes the full path. VGPU_HOST_GPU_FAST_KEEP=0: always the full path.
  struct FastKeep {
    const void* sass = nullptr;
    const void* key = nullptr;      // module_key(fn)
    std::string name;
    SimShape sh;
    history::Kernel* hk = nullptr;  // its hist_kernels entry (a std::map node: stays put)
    void* times = nullptr;          // its sim_times entry (the same)
    bool six_ok = false;            // a launch with six arguments was seen: the kernel is no MXFP4 candidate
  };
  std::unordered_map<const ptx::EntryFn*, FastKeep> fast_keeps;
  bool fast_on = true;
  bool early_kept_now = false;      // set by the early policy's keep in launch(), read by try_launch
  const FastKeep* fast_last = nullptr;   // the entry of the launch fast_keep kept last, for note_simulated (cleared by every other launch)
  const ptx::EntryFn* fast_last_fn = nullptr;
  uint64_t fast_hits = 0;
  bool fast_ready() const {
    return fast_on && early_policy && mode == Mode::Turbo && !verify && !dead && size_rules() && !logging() && !(hist_hold && !hist_released);
  }
  // The full path's answer, kept (true), or no answer (false: take the full path).
  const FastKeep* fast_would_keep(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args) const {
    if (!fast_ready() || !fn.sass) return nullptr;
    const auto it = fast_keeps.find(&fn);
    if (it == fast_keeps.end()) return nullptr;
    const FastKeep& f = it->second;
    if (f.sass != fn.sass->uid.key() || f.key != module_key(fn) || f.name != fn.name || (args.size() == 6 && !f.six_ok)) return nullptr;
    if (launch_shape_empty(cfg.grid.data(), cfg.block.data()) || module_cards.count(f.key)) return nullptr;   // (a made image: the verdict decides now)
    const uint64_t threads = uint64_t{cfg.grid[0]} * cfg.grid[1] * cfg.grid[2] * cfg.block[0] * cfg.block[1] * cfg.block[2];
    if (policy.admits(threads, 2 * f.sh.instrs, f.sh.loop)) return nullptr;
    // (round 39 part G, patch 0252: the kernel has been measured since)
    if (!r35st::keep_stands(r39_floor_again, r35st_floor_s, f.times, uint64_t{cfg.grid[0]} * cfg.grid[1] * cfg.grid[2])) return nullptr;
    return &f;
  }
  bool fast_keep(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args) {
    const FastKeep* const fp = fast_would_keep(fn, cfg, args);
    if (!fp) return false;
    const FastKeep& f = *fp;
    const uint64_t threads = uint64_t{cfg.grid[0]} * cfg.grid[1] * cfg.grid[2] * cfg.block[0] * cfg.block[1] * cfg.block[2];
    // What try_launch and launch() did on the way (the MXFP4 checks, the history's counts) and the keep's own counts.
    fp4_pending.k = nullptr;
    t_sample_hint = {};
    t_last_sample = {};
    last = {};
    rent_key = nullptr;
    pending.reset();
    if (hist_on) {
      history::Kernel& hk = *f.hk;
      ++hk.launches;
      hk.max_threads = std::max(hk.max_threads, threads);
      hist_threads += threads;
      if (!f.sh.loop) hist_loopfree_work += static_cast<double>(threads) * static_cast<double>(f.sh.instrs);
      hk.loop = f.sh.loop;
    }
    ++policy_kept;
    ++policy_early;
    ++stats.simulated;
    ++fast_hits;
    fast_last = &f;
    fast_last_fn = &fn;
    return true;
  }
  void fast_note(const ptx::EntryFn& fn, const std::vector<std::vector<uint8_t>>& args) {
    if (!fast_ready() || !fn.sass) return;
    FastKeep& f = fast_keeps[&fn];
    if (f.sass != fn.sass->uid.key() || f.name != fn.name) f = FastKeep{};
    f.sass = fn.sass->uid.key();
    f.key = module_key(fn);
    f.name = fn.name;
    f.sh = sim_shape(fn);
    f.hk = hist_on ? &hist_kernels[fn.name] : nullptr;
    f.times = sim_times.entry_of(fn.name);
    if (args.size() == 6) f.six_ok = !fp4_kernel_is_candidate(fn);   // (the entry try_launch's MXFP4 checks made)
  }
