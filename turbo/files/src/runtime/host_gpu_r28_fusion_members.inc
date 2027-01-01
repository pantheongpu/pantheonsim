// Round 28 part T (patch 0076, docs/fusion-r28.md), members of Runtime::Impl: the card side of vgpu/host_gpu_r28_fusion.hpp. A launch of one of ggml-cuda's
// fused kernels whose output overlaps its input, about to run on the card, gets a private copy of that input, made on the card: one device-to-device copy
// into a scratch buffer of the card's own (outside the window that mirrors the simulator's addresses, so nothing of it is tracked: it is read by that one
// launch only), queued ahead of the kernel on the same stream, and the kernel is given the scratch's address. The program's arguments, what the simulator
// tracks and what the write map records are unchanged: the kernel stores where the program said. In a card graph (patch 0062) the copy is a node ahead
// of the kernel's node.
//
// VGPU_HOST_GPU_FUSION=1 turns it on (vgpu/host_gpu_r28_fusion.hpp; off, the launch goes as the program gave it). A launch that needs the copy and cannot
// have it (no scratch on the card, an input over r28fusion::kMaxCopy) stays in the simulator, whose side makes the copy in simulated memory
// (vgpu/runtime/host_gpu_r28_fusion_cpu.hpp). A verify run (VGPU_HOST_GPU_VERIFY) never comes here with an overlap: Device::launch makes the simulator's
// copy first and both sides run on it.

struct R28FusionStats {
  uint64_t seen = 0, overlaps = 0, copies = 0, copied_bytes = 0, kept = 0, graph_copies = 0, failed = 0, scratch_made = 0;
} r28fusion_stats;
r28fusion::Plan r28fusion_plan;         // of the launch Impl::launch has in hand, when it needs the copy (overlap true), else empty
uint8_t r28fusion_arg[8] = {};          // the scratch's address, as the launch's argument
CUdeviceptr r28fusion_scratch = 0;      // card memory, never freed (a card graph may name it for as long as the process lives)
uint64_t r28fusion_scratch_bytes = 0;
bool r28fusion_tried = false;
void* r28fusion_dtod_async = nullptr;   // cuMemcpyDtoDAsync_v2 (not required: without it the copy is the synchronous one, and no card graph gets a copy)

int r28fusion_copy_call(CUdeviceptr dst, CUdeviceptr src, size_t n, void* stream) {
  if (r28fusion_dtod_async) return reinterpret_cast<int (*)(CUdeviceptr, CUdeviceptr, size_t, void*)>(r28fusion_dtod_async)(dst, src, n, stream);
  return stream ? 1 : api.cuMemcpyDtoD(dst, src, n);
}

// The scratch: card memory of its own, mapped as the card operations' scratch is (host_gpu_cardops.inc ops_scratch_ensure), in whole granules.
bool r28fusion_scratch_ensure(uint64_t bytes) {
  if (bytes <= r28fusion_scratch_bytes) return true;
  uint64_t size = std::max<uint64_t>(r28fusion_scratch_bytes * 2, kGranule);
  while (size < bytes) size *= 2;
  size_t freeb = 0, total = 0;
  api.cuMemGetInfo(&freeb, &total);
  if (!window_fits(size, freeb)) return false;
  CUdeviceptr at = 0;
  CUmemAllocationProp prop = {};
  prop.type = 1;            // CU_MEM_ALLOCATION_TYPE_PINNED
  prop.location.type = 1;   // CU_MEM_LOCATION_TYPE_DEVICE
  prop.location.id = card_dev;
  CUhandle h;
  CUresult r = api.cuMemAddressReserve(&at, size, 0, 0, 0);
  if (!r) r = api.cuMemCreate(&h, size, &prop, 0);
  if (!r) r = api.cuMemMap(at, size, 0, h, 0);
  CUmemAccessDesc ad = {};
  ad.location = prop.location;
  ad.flags = 3;   // CU_MEM_ACCESS_FLAGS_PROT_READWRITE
  if (!r) r = api.cuMemSetAccess(at, size, &ad, 1);
  if (r || !at) {
    if (logging()) std::fprintf(stderr, "host_gpu: the fusion copy's scratch buffer of %llu KiB could not be made on the card (%d)\n", static_cast<unsigned long long>(size >> 10), r);
    return false;
  }
  r28fusion_scratch = at;   // (the old one stays: a card graph made earlier copies into it)
  r28fusion_scratch_bytes = size;
  ++r28fusion_stats.scratch_made;
  return true;
}

// Impl::launch, once the launch is the card's to run and the driver is up (mu held, the context current). Null: go on (r28fusion_plan says whether the copy is
// made). Else why the launch stays in the simulator.
const char* r28fusion_begin(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args) {
  r28fusion_plan = {};
  const r28fusion::Mode m = r28fusion::mode();
  if (m == r28fusion::Mode::Off || mode != Mode::Turbo || fn.name.size() < 18 || fn.name[2] != '1' || fn.name[3] != '3') return nullptr;
  const r28fusion::Plan p = r28fusion::consider(fn.name, cfg.grid.data(), args);
  if (p.kind == r28fusion::Kind::None) return nullptr;
  ++r28fusion_stats.seen;
  r28fusion::count(r28fusion::kCardSeen);
  if (!p.overlap) return nullptr;
  ++r28fusion_stats.overlaps;
  r28fusion::count(r28fusion::kCardOverlaps);
  if (m == r28fusion::Mode::Report) {
    r28fusion::report_line("card", fn.name, p, cfg.grid.data());
    return nullptr;
  }
  if (!r28fusion_tried) {
    r28fusion_tried = true;
    if (api.lib) r28fusion_dtod_async = dlsym(api.lib, "cuMemcpyDtoDAsync_v2");
  }
  if (!r28fusion::wants_copy(p)) {
    ++r28fusion_stats.kept;
    r28fusion::count(r28fusion::kCardKept);
    return "fusion: the overlapped input is too large to copy";
  }
  if (!r28fusion_scratch_ensure(p.in_bytes)) {
    ++r28fusion_stats.kept;
    r28fusion::count(r28fusion::kCardKept);
    return "fusion: no scratch buffer on the card for the overlapped input's copy";
  }
  r28fusion_plan = p;
  return nullptr;
}

// Impl::launch, right before the kernel is launched: the copy, queued on the default stream ahead of it, and the kernel's argument. 0, or the driver's error
// (the launch then fails as a launch the driver refuses does).
int r28fusion_copy(std::vector<void*>& params) {
  if (!r28fusion_plan.overlap) return 0;
  if (const int r = r28fusion_copy_call(r28fusion_scratch, r28fusion_plan.in, r28fusion_plan.in_bytes, nullptr)) {
    ++r28fusion_stats.failed;
    r28fusion::count(r28fusion::kCardFailed);
    return r;
  }
  std::memcpy(r28fusion_arg, &r28fusion_scratch, 8);
  params[r28fusion_plan.arg] = r28fusion_arg;
  ++r28fusion_stats.copies;
  r28fusion_stats.copied_bytes += r28fusion_plan.in_bytes;
  r28fusion::count(r28fusion::kCardCopies);
  r28fusion::count(r28fusion::kCardCopiedBytes, r28fusion_plan.in_bytes);
  return 0;
}

// r26_note: the launch just noted for a card graph ran on its copy; the note's arguments name the scratch and the node gets the copy ahead of it.
template <class Note>
void r28fusion_note(Note& n) {
  if (!r28fusion_plan.overlap) return;
  n.r28fusion_src = r28fusion_plan.in;
  n.r28fusion_bytes = r28fusion_plan.in_bytes;
  n.r28fusion_dst = r28fusion_scratch;
  std::memcpy(n.params[r28fusion_plan.arg].data(), &r28fusion_scratch, 8);
}

// r26_build, ahead of a note's kernel while the card graph is captured on `stream`. 0, or an error (no graph is made: the replays stay node by node).
template <class Note>
int r28fusion_capture(const Note& n, void* stream) {
  if (!n.r28fusion_bytes) return 0;
  if (!r28fusion_dtod_async) return 1;
  const int r = r28fusion_copy_call(n.r28fusion_dst, n.r28fusion_src, n.r28fusion_bytes, stream);
  if (!r) {
    ++r28fusion_stats.graph_copies;
    r28fusion::count(r28fusion::kGraphCopyNodes);
  }
  return r;
}

void r28fusion_summary() {
  const auto ull = [](uint64_t v) { return static_cast<unsigned long long>(v); };
  const r28fusion::Mode m = r28fusion::mode();
  std::fprintf(stderr, "host_gpu_fusion: mode=%s card_seen=%llu card_overlaps=%llu card_copies=%llu card_copied_bytes=%llu card_kept=%llu graph_copy_nodes=%llu failed=%llu scratch_made=%llu async=%d\n",
               m == r28fusion::Mode::Guard ? "guard" : m == r28fusion::Mode::Report ? "report" : "off", ull(r28fusion_stats.seen), ull(r28fusion_stats.overlaps), ull(r28fusion_stats.copies),
               ull(r28fusion_stats.copied_bytes), ull(r28fusion_stats.kept), ull(r28fusion_stats.graph_copies), ull(r28fusion_stats.failed), ull(r28fusion_stats.scratch_made),
               r28fusion_dtod_async ? 1 : 0);
}
