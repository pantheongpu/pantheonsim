  // ---- round 34 part U (patch 0141, docs/copyoverlap-r34.md): pipelined pulls and filled pushes (vgpu/host_gpu_r34_copyov.hpp) ----------------------
  bool r34co_pull_on = r34co::pullpipe_on([](const char* n) -> const char* { return std::getenv(n); });
  bool r34co_fill_on = r34co::pushfill_on([](const char* n) -> const char* { return std::getenv(n); });
  bool r34co_in_fill = false;   // push_range called by r34co_push for a copy step: no second look
  bool r34co_tried = false;
  CUresult (*r34co_dtoh_async)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
  r34co::Stats r34co_st;
  std::vector<MemoryManager::ViewPiece> r34co_view;
  std::vector<r34co::Piece> r34co_pieces;

  // The pinned buffers and the asynchronous copy back. False: the pull goes as before.
  bool r34co_pipe_ready() {
    if (!r34co_tried) {
      r34co_tried = true;
      if (g_r36h) r34co_dtoh_async = [](void* h, CUdeviceptr p, size_t n, CUstream) { return g_r36h->dtoh_async(h, p, n); };   // (round 36 part V, patch 0158)
      else if (api.lib) r34co_dtoh_async = reinterpret_cast<decltype(r34co_dtoh_async)>(dlsym(api.lib, "cuMemcpyDtoHAsync_v2"));
    }
    return r34co_dtoh_async && pipe_ready();
  }

  // Patch 0141 (VGPU_HOST_GPU_PUSHFILL): a push of [addr, addr + n) whose uniform chunks are set on the card instead of copied. True: done here, and
  // *ok says whether the driver took every step (false: the caller's failure path, as for a refused copy). False: nothing done, the caller copies.
  bool r34co_push(MemoryManager& mem, uint64_t addr, uint64_t n, bool* ok) {
    if (!r34co_fill_on || r34co_in_fill || n < r34co::kMinPipe || !api.cuMemsetD8) return false;
    r34co_view.clear();
    if (!mem.view_run(addr, n, &r34co_view)) {
      ++r34co_st.view_refused;
      return false;
    }
    r34co_pieces.clear();
    for (const MemoryManager::ViewPiece& p : r34co_view) r34co_pieces.push_back(r34co::Piece{p.host != nullptr, p.len, p.fill});
    const std::vector<r34co::Step> steps = r34co::plan(r34co_pieces, n);
    const uint64_t filled = r34co::fill_bytes(steps);
    if (!filled) return false;   // (nothing to set: the copy as before)
    const auto t0 = std::chrono::steady_clock::now();
    r34co_in_fill = true;
    *ok = true;
    for (const r34co::Step& s : steps) {
      if (s.fill) *ok = api.cuMemsetD8(addr + s.off, s.byte, s.len) == 0;   // (the legacy stream, as the pipe's copies: a later launch is ordered after it)
      else *ok = push_range(mem, addr + s.off, s.len);
      if (!*ok) break;
      ++r34co_st.fill_steps;
    }
    r34co_in_fill = false;
    ++r34co_st.fill_ranges;
    r34co_st.fill_bytes += filled;
    r34co_st.fill_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
  }

  // Patch 0141 (VGPU_HOST_GPU_PULLPIPE): the card's [addr, addr + n) into the simulator's memory through the two pinned buffers, the DMA of one block
  // under the write of the other. True: done (a refused copy throws, as pull_chunks's own). False: nothing done, the caller copies as before.
  bool r34co_pull(uint64_t addr, uint64_t n) {
    if (!r34co_pull_on || n < r34co::kMinPipe || !r34co_pipe_ready()) return false;
    if (!push_finish()) {   // (both buffers free; a push's own failure was the push's, and is seen there)
      dead = true;
      throw Error(Err::Internal, "host_gpu: a copy to the card failed before data only the card held could be read back");
    }
    const auto failed = [&] {
      dead = true;
      throw Error(Err::Internal, "host_gpu: reading the card's memory back failed: data only the card held is lost");
    };
    uint64_t pending_at = 0, pending_len = 0;
    int pending = -1;
    const auto drain = [&] {
      if (pending < 0) return;
      const auto w0 = std::chrono::steady_clock::now();
      if (api.cuEventSynchronize(pipe.ev[pending])) failed();
      r34co_st.pull_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
      gate_mem->write(pending_at, static_cast<const uint8_t*>(pipe.buf[pending]), pending_len);
      pending = -1;
    };
    int k = 0;
    for (uint64_t at = 0; at < n; at += r34co::kBlock, k ^= 1) {
      const uint64_t len = std::min(n - at, r34co::kBlock);
      if (r34co_dtoh_async(pipe.buf[k], addr + at, len, nullptr) || api.cuEventRecord(pipe.ev[k], nullptr)) failed();
      drain();   // (the block before this one, in the other buffer, while this one's DMA runs)
      pending = k;
      pending_at = addr + at;
      pending_len = len;
      ++r34co_st.piped_blocks;
    }
    drain();
    r34co_st.piped_bytes += n;
    return true;
  }
