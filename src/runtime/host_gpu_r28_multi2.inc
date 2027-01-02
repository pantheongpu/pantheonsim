// ---- round 28 part Z (patch 0082, docs/multi2-r28.md): copies between two devices' cards ---------------------------------------------------------
//
// vgpu/host_gpu_r28_multi2.hpp holds the rule (unit tested without a driver); this is the runtime's side: a registry of the devices' runtimes by
// slot (filled by Runtime::for_device), and r28multi2_copy, which the shim calls before the simulator's copy between two devices (cudaMemcpyPeer,
// a cudaMemcpy or cuMemcpyDtoD across windows). Included in host_gpu.cpp after the Impl and before Runtime::for_device.
namespace {
std::atomic<Runtime::Impl*> g_r28m2_by_slot[kDeviceVaWindows] = {};
std::mutex g_r28m2_mu;    // one card copy at a time; the two devices' gate locks are taken under it, in slot order
R28Multi2Stats g_r28m2;   // under g_r28m2_mu
void* g_r28m2_peer_fn = nullptr;   // cuMemcpyPeer of the real driver (null: cuMemcpyDtoD, which the driver routes by address under unified addressing)
bool g_r28m2_peer_looked = false;
std::atomic<uint64_t> g_r28m2_peer_admitted{0};   // (no lock: kernel_eligible holds its device's gate lock, which a copy takes under g_r28m2_mu)

void r28multi2_summary() {
  const R28Multi2Switches& sw = r28multi2_process_switches();
  if (!sw.on || (quiet() && !logging())) return;
  std::lock_guard<std::mutex> g(g_r28m2_mu);
  const R28Multi2Stats& s = g_r28m2;
  std::string why;
  for (unsigned i = 1; i < static_cast<unsigned>(R28M2Why::Count); ++i)
    if (s.why[i]) why += std::string(" why_") + r28multi2_why_name(static_cast<R28M2Why>(i)) + "=" + std::to_string(s.why[i]);
  std::fprintf(stderr, "host_gpu_multi2: on=1 peer=%s asked=%llu card=%llu card_mib=%.3f edge_pushes=%llu edge_push_mib=%.3f card_s=%.6f peer_admitted=%llu%s\n",
               sw.peer_trust ? "trust" : "0", static_cast<unsigned long long>(s.asked), static_cast<unsigned long long>(s.card), s.bytes / 1048576.0,
               static_cast<unsigned long long>(s.edge_pushes), s.edge_push_bytes / 1048576.0, s.seconds, static_cast<unsigned long long>(g_r28m2_peer_admitted.load(std::memory_order_relaxed)), why.c_str());
}

// Runtime::for_device, for every runtime it makes (turbo mode): its slot's entry. The summary line is printed at exit when the switch is on.
void r28multi2_register(int slot, Runtime::Impl* im) {
  if (slot < 0 || static_cast<uint64_t>(slot) >= kDeviceVaWindows) return;
  g_r28m2_by_slot[slot].store(im, std::memory_order_release);
  static std::once_flag said;
  if (r28multi2_process_switches().on) std::call_once(said, [] { std::atexit(r28multi2_summary); });
  r29m3_register();   // (round 29 part G, patch 0111: its summary line)
}
}  // namespace

// (b), Impl::kernel_eligible: counted here so that the summary line has it.
void r28multi2_note_peer_admitted() { g_r28m2_peer_admitted.fetch_add(1, std::memory_order_relaxed); }

bool r28multi2_copy(MemoryManager& smm, MemoryManager& dmm, uint64_t dst, uint64_t src, uint64_t n) {
  const R28Multi2Switches& sw = r28multi2_process_switches();
  if (!sw.on || n == 0) return false;   // (the switch off: one load, nothing else)
  if (&smm == &dmm) return false;       // (one device's own copy: not this patch's)
  std::lock_guard<std::mutex> big(g_r28m2_mu);
  R28Multi2Stats& st = g_r28m2;
  ++st.asked;
  const auto no = [&](R28M2Why w) {
    ++st.why[static_cast<unsigned>(w)];
    if (logging())
      std::fprintf(stderr, "host_gpu: copy of %llu bytes from device %d to device %d in the simulator: %s\n", static_cast<unsigned long long>(n), r28multi2_slot_of(smm.va_base()),
                   r28multi2_slot_of(dmm.va_base()), r28multi2_why_name(w));
    return false;
  };
  if (sw.memo) return no(R28M2Why::Off);
  if (n < sw.min_bytes) return no(R28M2Why::Small);
  const int ss = r28multi2_slot_of(smm.va_base()), ds = r28multi2_slot_of(dmm.va_base());
  if (ss < 0 || ds < 0) return no(R28M2Why::NoRuntime);
  if (ss == ds) return no(R28M2Why::SameDevice);
  Runtime::Impl* const S = g_r28m2_by_slot[ss].load(std::memory_order_acquire);
  Runtime::Impl* const D = g_r28m2_by_slot[ds].load(std::memory_order_acquire);
  if (!S || !D || S == D) return no(R28M2Why::NoRuntime);
  for (Runtime::Impl* im : {S, D})
    if (im->mode != Mode::Turbo || im->no_card || im->start_failed) return no(im->mode != Mode::Turbo ? R28M2Why::Mode : R28M2Why::NoRuntime);
  Runtime::Impl* const first = r28multi2_lock_first(S->slot, D->slot) ? S : D;
  Runtime::Impl* const second = first == S ? D : S;
  std::lock_guard<GateLock> g1(first->mu);
  std::lock_guard<GateLock> g2(second->mu);
  InternalScope internal;
  for (Runtime::Impl* im : {S, D})
    if (im->dead || im->verify || !im->resident) return no(R28M2Why::Mode);
  // (round 29 part G, patch 0111 (b): both devices price their pushes once from now on; round 34 part E, patch 0131: MULTIPOLICY too)
  if (r29m3_on() || r34mp::process_switches().on) r29m3_mark_endpoints(S, D);
  // The cards: the source's holds the data (its driver is up); the destination's start is waited for as a launch would wait (a prestart is running).
  if (!S->start_ready) return no(R28M2Why::SrcHost);   // (its driver never came up for a launch: nothing of the source is on its card)
  if (!D->await_start()) return no(R28M2Why::NoRuntime);
  // The residency of both sides as it is now: queued launches end and their write map is read, a lazily pulled chunk is the card's (patches 0062, 0072).
  for (Runtime::Impl* im : {S, D}) {
    im->r28memtrack_card_side();
    im->settle();
  }
  const LayoutCache& ls = S->synced_layout(smm, S->vmm);
  const LayoutCache& ld = D->synced_layout(dmm, D->vmm);
  (void)ls;
  Runtime::Impl::Res* const sa = S->entry_of(src, n);
  if (!sa) return no(R28M2Why::SrcRange);
  Runtime::Impl::Res* const da = D->entry_of(dst, n);
  if (!da) return no(R28M2Why::DstRange);
  const ChunkSpan sp = chunk_span(sa->base, sa->size, src, n), dp = chunk_span(da->base, da->size, dst, n);
  if (!sp.any) return no(R28M2Why::SrcRange);
  if (!dp.any) return no(R28M2Why::DstRange);
  std::vector<Where> sw_states, dw_states;
  for (uint64_t c = sp.first; c <= sp.last; ++c) sw_states.push_back(sa->r.at(c));
  for (uint64_t c = dp.first; c <= dp.last; ++c) dw_states.push_back(da->r.at(c));
  // (round 29 part G, patch 0111 (c): with VGPU_HOST_GPU_MULTI3 and no peer path between the cards, a destination that holds nothing on its card is the
  // simulator's copy; the peer path is looked up once per pair)
  bool r29_no_p2p = false;
  const bool r29_p2p = r29m3_on() && r29m3_pair_p2p(S, D);
  // (round 34 part E, patch 0131: with MULTIPOLICY, (c) only for a pair whose host copy was measured faster than its card copy: r34mp_c_ok)
  const R28M2Plan plan = r29m3_on() ? r29multi3_plan(sw_states, dw_states, dp.first_whole, dp.last_whole, da->r.card_valid(), r29_p2p || !r34mp_c_ok(S, D), &r29_no_p2p)
                                    : r28multi2_plan(sw_states, dw_states, dp.first_whole, dp.last_whole, da->r.card_valid());
  if (plan.why != R28M2Why::Card) {
    if (r29_no_p2p) r29m3_note_no_p2p();
    return no(plan.why);
  }
  const auto t0 = std::chrono::steady_clock::now();
  // The destination card backs the allocation, as a launch backs it (the window up to the highest address, or range by range under reservations).
  D->api.cuCtxSetCurrent(D->ctx);
  const uint64_t dbase = dmm.va_base();
  const bool sparse_window = D->vmm && (dmm.reserved_ranges() != 0 || r36ub::process_on());
  if (!sparse_window && ld.hi > dbase && D->limits.memory_total && ld.hi - dbase > D->limits.memory_total) return no(R28M2Why::DstRoom);
  const bool backed = sparse_window ? da->base >= dbase && D->ensure_range(da->base, da->base + da->size) : ld.hi >= dbase && D->ensure_mapped(ld.hi);
  if (!backed) return no(R28M2Why::DstRoom);
  // A destination chunk the copy covers in part and whose card copy is stale: its bytes go to the card first (they become Both).
  const auto push_chunk = [&](uint64_t c) {
    const uint64_t off = c * kChunkSize, bytes = Runtime::Impl::chunk_len(*da, c);
    if (!D->push_range(dmm, da->base + off, bytes)) return false;
    D->stats.pushed_bytes += bytes;
    ++st.edge_pushes;
    st.edge_push_bytes += bytes;
    da->r.set(c, Where::Both);
    return true;
  };
  bool pushed_ok = true;
  if (plan.push_first) pushed_ok = push_chunk(dp.first);
  if (pushed_ok && plan.push_last && dp.last != dp.first) pushed_ok = push_chunk(dp.last);
  if (pushed_ok) pushed_ok = D->push_finish();
  if (!pushed_ok) {   // (nothing the card alone held was touched: the pushed chunks go back to the simulator's)
    for (uint64_t c : {dp.first, dp.last})
      if (da->r.at(c) == Where::Both) da->r.set(c, Where::Host);
    D->update_slot(*da);
    return no(R28M2Why::Failed);
  }
  // The copy. cuMemcpyPeer takes both contexts; the driver uses the cards' peer-to-peer path when there is one and stages it through the host when there
  // is not (measured on four T4s with no peer-to-peer: tools/multicard/va_probe.cu step 5c). A copy between two devices may return before it is done
  // (measured on two L4s: 490 copies of 64 MiB "took" 0.15 s), and a later launch on the source's card, in another context, is not ordered after it: the
  // destination's context is synchronized before the copy counts as made.
  if (r29_p2p) r29m3_join(S, D);   // (round 29 part G, patch 0111 (a): each window granted to the other card, so the copy takes the peer path)
  if (!g_r28m2_peer_looked) {
    g_r28m2_peer_looked = true;
    if (S->api.lib) g_r28m2_peer_fn = dlsym(S->api.lib, "cuMemcpyPeer");
  }
  CUresult r;
  if (g_r28m2_peer_fn)
    r = reinterpret_cast<CUresult (*)(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, size_t)>(g_r28m2_peer_fn)(dst, D->ctx, src, S->ctx, n);
  else
    r = D->api.cuMemcpyDtoD(dst, src, n);
  if (!r) r = D->api.cuCtxSynchronize();
  if (r) {
    // The bytes the copy covers on the destination card may be half written. A chunk it covers whole is the simulator's again (the simulator's copy writes
    // it next); one it covers in part that only the card holds comes back first (its other bytes are the card's alone), as any pull: a dead card ends the
    // process there, as a failed launch does.
    for (uint64_t c = dp.first; c <= dp.last; ++c) {
      const bool whole = c == dp.first ? dp.first_whole : c == dp.last ? dp.last_whole : true;
      if (!whole && da->r.at(c) == Where::Card) D->pull_chunks(*da, da->r.sim_read(c, c));
      da->r.set(c, Where::Host);
    }
    D->update_slot(*da);
    if (logging()) std::fprintf(stderr, "host_gpu: the card copy from device %d to device %d failed (error %d); the simulator copies\n", ss, ds, r);
    return no(R28M2Why::Failed);
  }
  // The destination's chunks are the card's now, as after a launch that wrote them: a kept copy of theirs is not current, and an allocation that had no
  // card-valid chunk leaves the memory manager's lookup memories, so that the next access asks the gate (Impl::R28SettleOps::to_card and publish).
  if (const auto kit = D->keeps.find(da->base); kit != D->keeps.end())
    for (uint64_t c = dp.first; c <= dp.last && c < kit->second.state.size(); ++c) kit->second.lapse(c);
  da->r.card_launched_writing(dp.first, dp.last);
  const bool was = da->slot->load(std::memory_order_relaxed) > 0;
  D->update_slot(*da);
  if (!was && da->slot->load(std::memory_order_relaxed) > 0) dmm.card_void_lookups(std::vector<uint64_t>{da->base});
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  ++st.card;
  st.bytes += n;
  st.seconds += sec;
  ++st.why[static_cast<unsigned>(R28M2Why::Card)];
  if (logging())
    std::fprintf(stderr, "host_gpu: copy of %llu bytes from device %d to device %d card to card (%.3f ms%s)\n", static_cast<unsigned long long>(n), ss, ds, sec * 1e3,
                 plan.push_first || plan.push_last ? ", an edge chunk pushed first" : "");
  return true;
}
