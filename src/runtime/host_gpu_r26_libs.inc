// Round 26 part D (patch 0061, docs/card-libs-r26.md): the library shims' calls on the card's own cuBLAS / cuBLASLt (host_gpu_r26_libs_members.inc).
// A part of host_gpu.cpp, after Runtime::Impl.

int Runtime::lib_call(MemoryManager& mem, const LibCall& c) {
  Impl& im = *impl_;
  // -2: not now and never in this process (the shim stops building calls for this device).
  if (!im.libs.on || im.dead || im.libs_refused) return -2;
  if ((c.kind == LibCall::kGemm && !im.libs.gemm) || (c.kind == LibCall::kLt && !im.libs.lt)) return -2;
  std::lock_guard<GateLock> lock(im.mu);
  im.r28route2_lib_check();   // (round 28 part V, patch 0078: a trial's bound, for a program of library calls and no launches; mu is held)
  if (im.r27_cpu() || im.r27_libs_step_aside(mem)) return -1;   // (round 27 part J: the CPU side's unit; card-first with the memory on the card: 0060's held product)
  im.r37fw_libs();   // (patch 0201)
  const bool r31forced = lib_forced(im.libs, c);   // (round 31 part C, patch 0114: VGPU_HOST_GPU_LIBS_SAME_TF32, a reduced-precision f32 product)
  if (r31forced && !im.libs.force) ++im.r31same_calls;
  const bool r33norule = r31forced || lib_norule(im.libs, c);   // (round 33 part C, patch 0123: VGPU_HOST_GPU_LIBS_TF32_WARM, no minimum work for the class either)
  if (r33norule && !r31forced) ++im.r33tw_calls;
  if (im.r33pw_on && r31st::call_reduced(c)) im.r33pw_note(c);   // (round 33 part C, patch 0123: VGPU_HOST_GPU_LIBS_TF32_PREWARM's record)
  if (c.work < im.libs.min_work && c.kind != LibCall::kTrsm && !im.r38wb_card() && !im.r28torchk_small(mem) && !r33norule) {   // (kTrsm, round 29 part B: its operands are on the card already)   // (not timed: the rule never sees these; round 28 part X: unless the card holds the memory card-first)
    ++im.lks.small;
    return -1;
  }
  if (int code = 0; im.r36lp_gemm(mem, c, &code)) return code;   // (round 36 part U7, patch 0184, VGPU_HOST_GPU_LAUNCHPATH)
  im.r28settle_begin();   // (round 28 part W, patch 0079)
  // (round 30 part B, patch 0101, VGPU_HOST_GPU_LIBSPAN: an operand across allocations, as pieces inside one each. The allocation table is brought up
  // to date first, under the conditions lib_call does it in, so a program whose first card work is this call finds its allocations.)
  if (im.r30libspan_sw && !im.dead && !im.verify && im.resident && im.mode == Mode::Turbo && !mem.card_blocker(im.vmm)) {
    im.synced_layout(mem, im.vmm);
    std::vector<LibRegion> cut;
    const auto find = [&im](uint64_t a, uint64_t* base, uint64_t* size) {
      const auto* r = im.entry_of(a, 1);
      if (!r) return false;
      *base = r->base, *size = r->size;
      return true;
    };
    if (r30ollbig::libspan_split(c.regions, find, cut)) {
      LibCall pieces = c;
      ++im.r30libspan_calls;
      im.r30libspan_regions += c.regions.size();
      im.r30libspan_pieces += cut.size();
      pieces.regions = std::move(cut);
      return im.r28settle_exit(mem, pieces.regions, im.lib_call(mem, pieces));
    }
  }
  return im.r28settle_exit(mem, c.regions, im.lib_call(mem, c));
}

void Runtime::lib_done(MemoryManager& mem, int code, int path, int64_t rows, double work, double seconds) {
  Impl& im = *impl_;
  std::lock_guard<GateLock> lock(im.mu);
  im.lib_done(mem, code, path, rows, work, seconds);
}
