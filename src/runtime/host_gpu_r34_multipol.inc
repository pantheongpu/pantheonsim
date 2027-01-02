// ---- round 34 part E (patch 0131, docs/multipol-r34.md): the launch policy of several devices on several cards, the runtime's side --------------
//
// vgpu/host_gpu_r34_multipol.hpp holds the rules (unit tested without a driver). This file: the per-kernel address check behind a peer link (Impl::
// r34mp_gate, called by kernel_eligible), the endpoint's cost test (Impl::r34mp_policy_keeps, called by try_launch), the pair probe that gates 0111 (c)
// (r34mp_c_ok, called by 0082's copy hook under g_r28m2_mu and both gate locks), the summary line. Included by host_gpu_r29_multi3.inc (after the Impl).
namespace {
std::atomic<uint64_t> g_r34mp_kernels{0}, g_r34mp_safe{0}, g_r34mp_refused{0}, g_r34mp_admitted{0}, g_r34mp_gated{0};
std::atomic<uint64_t> g_r34mp_by_price{0}, g_r34mp_by_rent{0}, g_r34mp_rent_kept{0};
// (round 34 part N, patch 0135) VGPU_HOST_GPU_KRENT's counts, every device's (each device's own accounts are its Impl's r34kr_rent).
std::atomic<uint64_t> g_r34kr_asked{0}, g_r34kr_by_price{0}, g_r34kr_by_rent{0}, g_r34kr_kept{0}, g_r34kr_kept_us{0}, g_r34kr_kernels{0};
std::atomic<uint64_t> g_r34kr_filling{0}, g_r34kr_barred{0};   // (round 36 part S: launches the guard kept)
uint64_t g_r34mp_c_pairs = 0, g_r34mp_c_allowed = 0;   // (under g_r28m2_mu)
double g_r34mp_host_gbps = 0, g_r34mp_card_gbps = 0;   // (the last probe's; under g_r28m2_mu)
int8_t g_r34mp_c[64][64] = {};                          // 0 not probed, 1 (c) allowed, 2 not (under g_r28m2_mu)

void r34mp_summary() {
  const r34mp::Switches& sw = r34mp::process_switches();
  if (!sw.on || (quiet() && !logging())) return;
  std::fprintf(stderr, "%son=1 peer=%d price=%d rent=%d gate_c=%d kernels=%llu safe=%llu refused=%llu peer_admitted=%llu peer_gated=%llu by_price=%llu by_rent=%llu rent_kept=%llu c_pairs=%llu c_allowed=%llu host_gbps=%.2f card_gbps=%.2f\n",
               r34mp::kSummaryPrefix, sw.peer ? 1 : 0, sw.price ? 1 : 0, sw.rent ? 1 : 0, sw.gate_c ? 1 : 0,
               static_cast<unsigned long long>(g_r34mp_kernels.load()), static_cast<unsigned long long>(g_r34mp_safe.load()), static_cast<unsigned long long>(g_r34mp_refused.load()),
               static_cast<unsigned long long>(g_r34mp_admitted.load()), static_cast<unsigned long long>(g_r34mp_gated.load()), static_cast<unsigned long long>(g_r34mp_by_price.load()),
               static_cast<unsigned long long>(g_r34mp_by_rent.load()), static_cast<unsigned long long>(g_r34mp_rent_kept.load()), static_cast<unsigned long long>(g_r34mp_c_pairs),
               static_cast<unsigned long long>(g_r34mp_c_allowed), g_r34mp_host_gbps, g_r34mp_card_gbps);
}

void r34kr_summary() {
  const r34krent::Scope sc = r34krent::process_scope();
  if (sc == r34krent::Scope::Off || (quiet() && !logging())) return;
  std::fprintf(stderr, "host_gpu_krent: scope=%s asked=%llu by_price=%llu by_rent=%llu kept=%llu kept_predicted_s=%.3f kernels=%llu guard=%d guard_filling=%llu guard_barred=%llu\n", r34krent::scope_name(sc),
               static_cast<unsigned long long>(g_r34kr_asked.load()), static_cast<unsigned long long>(g_r34kr_by_price.load()), static_cast<unsigned long long>(g_r34kr_by_rent.load()),
               static_cast<unsigned long long>(g_r34kr_kept.load()), g_r34kr_kept_us.load() / 1e6, static_cast<unsigned long long>(g_r34kr_kernels.load()),
               r34krent::guard_on() ? 1 : 0, static_cast<unsigned long long>(g_r34kr_filling.load()), static_cast<unsigned long long>(g_r34kr_barred.load()));
}

void r34mp_register() {
  static std::once_flag said;
  if (r34mp::process_switches().on) std::call_once(said, [] { std::atexit(r34mp_summary); });
  static std::once_flag said_kr;   // (round 34 part N, patch 0135)
  if (r34krent::process_scope() != r34krent::Scope::Off) std::call_once(said_kr, [] { std::atexit(r34kr_summary); });
}

// (4): one probe per pair of cards, 64 MiB each way it is measured. The host's: the first copy into a buffer just allocated (its pages untouched, as an
// allocation the simulator has not written yet is: the case (c) is for), from one already written. The driver's: cuMemcpyPeer between two cuMemAlloc
// blocks (staged through the host when the cards have no peer path), the second of two. Rates in bytes per second; 0 when a step failed. The current
// context is D's afterwards. (Round 34's first probe timed the host's second 16 MiB copy, cache-warm: 18.6 GB/s against the card's 11.3 on the A10G
// pair, which allowed (c) on a pair where round 33 measured (c) at a loss: the simulator's copies at 10.05 GB/s against the staged copy's 12.07, and p2p_thrasher
// at 1.01x with (c) against 1.20x without, docs/multi3-r33.md.)
void r34mp_probe(Runtime::Impl* S, Runtime::Impl* D, double* host_bps, double* card_bps) {
  constexpr size_t kBytes = 64u << 20;
  *host_bps = *card_bps = 0;
  {
    std::vector<uint8_t> a(kBytes, 1);
    std::unique_ptr<uint8_t[]> b(new uint8_t[kBytes]);   // (default-initialised: no page of it is touched before the copy)
    const auto t0 = std::chrono::steady_clock::now();
    std::memcpy(b.get(), a.data(), kBytes);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    a[0] = b[kBytes - 1];   // (the copy is used)
    if (s > 0) *host_bps = kBytes / s;
  }
  using AllocFn = CUresult (*)(CUdeviceptr*, size_t);
  using FreeFn = CUresult (*)(CUdeviceptr);
  using PeerFn = CUresult (*)(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, size_t);
  void* const lib = S->api.lib;
  const AllocFn alloc = lib ? reinterpret_cast<AllocFn>(dlsym(lib, "cuMemAlloc_v2")) : nullptr;
  const FreeFn free_ = lib ? reinterpret_cast<FreeFn>(dlsym(lib, "cuMemFree_v2")) : nullptr;
  const PeerFn peer = lib ? reinterpret_cast<PeerFn>(dlsym(lib, "cuMemcpyPeer")) : nullptr;
  if (!alloc || !free_ || !peer) return;
  CUdeviceptr src = 0, dst = 0;
  S->api.cuCtxSetCurrent(S->ctx);
  const bool sa = alloc(&src, kBytes) == 0;
  D->api.cuCtxSetCurrent(D->ctx);
  const bool da = alloc(&dst, kBytes) == 0;
  if (sa && da) {
    double s = 0;
    bool ok = true;
    for (int k = 0; k < 2 && ok; ++k) {
      const auto t0 = std::chrono::steady_clock::now();
      ok = peer(dst, D->ctx, src, S->ctx, kBytes) == 0 && D->api.cuCtxSynchronize() == 0;
      s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    if (ok && s > 0) *card_bps = kBytes / s;
  }
  if (da) free_(dst);
  if (sa) {
    S->api.cuCtxSetCurrent(S->ctx);
    free_(src);
  }
  D->api.cuCtxSetCurrent(D->ctx);
}

// Whether 0111 (c) may send a copy between S's and D's cards to the simulator: always with the switch (or its gate) off, else the pair's probe.
bool r34mp_c_ok(Runtime::Impl* S, Runtime::Impl* D) {
  const r34mp::Switches& sw = r34mp::process_switches();
  if (!sw.on || !sw.gate_c) return true;
  const int a = S->card_dev, b = D->card_dev;
  if (a < 0 || b < 0 || a >= 64 || b >= 64 || a == b) return false;
  int8_t& cell = g_r34mp_c[std::min(a, b)][std::max(a, b)];
  if (!cell) {
    double h = 0, c = 0;
    r34mp_probe(S, D, &h, &c);
    const bool ok = r34mp::c_allowed(h, c);
    cell = ok ? 1 : 2;
    ++g_r34mp_c_pairs;
    g_r34mp_c_allowed += ok;
    g_r34mp_host_gbps = h / 1e9;
    g_r34mp_card_gbps = c / 1e9;
    if (logging() || !quiet())
      std::fprintf(stderr, "host_gpu: cards %d and %d: host copy %.2f GB/s, card copy %.2f GB/s: %s\n", a, b, h / 1e9, c / 1e9,
                   ok ? "an untouched destination is the simulator's copy (0111 (c))" : "copies stay 0082's");
  }
  return cell == 1;
}
}  // namespace

// (2) kernel_eligible, at its two returns when the only blocker was a peer link (`blocker` not null): the launch keeps its verdict only when the
// kernel's own addresses cannot reach another device's memory.
Runtime::Impl::Decision Runtime::Impl::r34mp_gate(Decision d, const ptx::EntryFn& fn, const char* blocker) {
  if (!blocker || !d.ok) return d;
  if (r34mp_peer_safe(fn)) {
    g_r34mp_admitted.fetch_add(1, std::memory_order_relaxed);
    return d;
  }
  g_r34mp_gated.fetch_add(1, std::memory_order_relaxed);
  d.ok = false;
  d.runnable = false;   // (not even a verify run sends it)
  d.why = blocker;
  d.kind = Refused::Safety;
  return d;
}

bool Runtime::Impl::r34mp_peer_safe(const ptx::EntryFn& fn) {
  ModuleCard& mc = module_card(fn);
  const sass::Module* const mv = mc.is_ptx ? nullptr : mc.view;
  const auto key = std::make_pair(mv ? mv->uid.key() : nullptr, fn.name);
  auto it = r34mp_peer.find(key);
  if (it == r34mp_peer.end()) {
    r34mp::PeerVerdict v;
    if (mv)
      if (const auto ci = mv->code_index.find(".text." + fn.name); ci != mv->code_index.end()) {
        const sass::Code& code = mv->code[ci->second];
        std::vector<const sass::Instr*> ins;
        ins.reserve(code.count);
        for (size_t i = 0; i < code.count; ++i) ins.push_back(&code.instr(i));
        v = r34mp::peer_address_check(ins, code.sm);
      }
    it = r34mp_peer.emplace(key, v).first;
    g_r34mp_kernels.fetch_add(1, std::memory_order_relaxed);
    (v.safe ? g_r34mp_safe : g_r34mp_refused).fetch_add(1, std::memory_order_relaxed);
    if (logging() || !quiet())
      std::fprintf(stderr, "host_gpu_multipolicy_kernel: kernel=%s peer_safe=%d why=%s pc=0x%llx\n", fn.name.c_str(), v.safe ? 1 : 0, r34mp::peer_why_name(v.why),
                   static_cast<unsigned long long>(v.pc));
  }
  return it->second.safe;
}

// (3) try_launch's cost test: 0111's (r29m3_policy_keeps) unless the switch and its price are on and this device is an endpoint.
bool Runtime::Impl::r34mp_policy_keeps(const std::string& kernel, uint64_t blocks, uint32_t threads_per_block, uint64_t static_instrs, uint64_t policy_bytes, uint64_t push_bytes) {
  const r34mp::Switches& sw = r34mp::process_switches();
  if (!sw.on || !sw.price || !r29m3_endpoint) {
    const bool keep = r29m3_policy_keeps(blocks, threads_per_block, static_instrs, policy_bytes, push_bytes);
    if (keep && r39_floor_again && !r29m3_endpoint &&   // (round 39 part G, patch 0252: the kernel's measured time)
        r35st::measured_pays(r35st_floor_s, sim_times.predict(kernel, blocks), policy_bytes, start_sh != nullptr, stats.sim_seconds, costs)) {
      ++r39_measured_sent;
      return false;
    }
    // (round 34 part N, patch 0135: a launch kept here is priced again with its kernel's own rent, VGPU_HOST_GPU_KRENT)
    return keep && !r29m3_endpoint && (r34krent::applies(r34krent::process_scope(), static_instrs) || r35st::rents(r39_floor_again, r35st_floor_s, sim_times.predict(kernel, blocks)) /* round 39 part G */) ? r34kr_keeps(kernel, blocks, threads_per_block, static_instrs, policy_bytes, push_bytes)
                                                                                                    : keep;
  }
  const std::optional<double> p = sim_times.predict(kernel, blocks);
  const uint64_t kept_before = r34mp_rent.kept;
  const r34mp::PolicyVerdict v = r34mp::policy(true, sw.rent, blocks, threads_per_block, static_instrs, policy_bytes, push_bytes, p ? *p : -1.0, rates.move_per_s,
                                               start_sh != nullptr, costs, &r34mp_rent);
  if (v.by_price) g_r34mp_by_price.fetch_add(1, std::memory_order_relaxed);
  if (v.by_rent) g_r34mp_by_rent.fetch_add(1, std::memory_order_relaxed);
  if (r34mp_rent.kept != kept_before) g_r34mp_rent_kept.fetch_add(1, std::memory_order_relaxed);
  return v.keep;
}

// (round 34 part N, patch 0135, vgpu/host_gpu_r34_krent.hpp) A launch the cost test kept, on a device that is no endpoint: priced again by 0131 (3)'s rule
// with the rent of its own kernel. True: still kept.
bool Runtime::Impl::r34kr_keeps(const std::string& kernel, uint64_t blocks, uint32_t threads_per_block, uint64_t static_instrs, uint64_t policy_bytes, uint64_t push_bytes) {
  const std::optional<double> p = sim_times.predict(kernel, blocks);
  auto it = r34kr_rent.find(kernel);
  if (it == r34kr_rent.end()) {
    it = r34kr_rent.emplace(kernel, r34mp::Rent{}).first;
    g_r34kr_kernels.fetch_add(1, std::memory_order_relaxed);
  }
  r34mp::Rent& rent = it->second;
  const uint64_t kept_before = rent.kept;
  const double spent_before = rent.spent;
  // The cost test runs before the keeps are settled (try_launch), so `push_bytes` still counts every kept chunk as the host's: the card path then
  // pushes only those the simulator wrote since. Priced here: the push less the kept chunks (an estimate from below: a kept chunk written since is pushed).
  uint64_t kept_bytes = 0;
  if (resident && keeping())
    for (const auto& [b, k] : keeps) kept_bytes += std::min<uint64_t>(k.size, k.kept * kChunkSize);
  const uint64_t push_now = r34krent::push_after_keeps(push_bytes, kept_bytes);
  r34krent::Guard* const guard = r34krent::guard_on() ? &r34kr_guard[kernel] : nullptr;   // (round 36 part S)
  if (guard && r34krent::guard_barred(*guard, stats.pulled_bytes, rates.move_per_s)) {
    g_r34kr_asked.fetch_add(1, std::memory_order_relaxed);
    g_r34kr_barred.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  r34mp::PolicyVerdict v = r34krent::price(blocks, threads_per_block, static_instrs, policy_bytes, push_now, p ? *p : -1.0, rates.move_per_s, start_sh != nullptr, costs, &rent);
  if (guard) {
    if (v.keep) {
      if (rent.kept != kept_before) r34krent::guard_kept(*guard, backing::ram_bytes());
    } else if (r34krent::guard_send(*guard, push_now, backing::ram_bytes(), stats.pulled_bytes, p ? *p : 0.0, rates.move_per_s, &rent) != r34krent::GuardSays::Send) {
      v = r34mp::PolicyVerdict{};
      v.keep = true;
      g_r34kr_filling.fetch_add(1, std::memory_order_relaxed);
      if (logging()) std::fprintf(stderr, "host_gpu: %s stays in the simulator: KRENT's guard, memory is still being filled (%.1f MiB to push)\n", kernel.c_str(), push_now / 1048576.0);
    }
  }
  g_r34kr_asked.fetch_add(1, std::memory_order_relaxed);
  if (v.by_price) g_r34kr_by_price.fetch_add(1, std::memory_order_relaxed);
  if (v.by_rent) g_r34kr_by_rent.fetch_add(1, std::memory_order_relaxed);
  if (rent.kept != kept_before) {
    g_r34kr_kept.fetch_add(1, std::memory_order_relaxed);
    g_r34kr_kept_us.fetch_add(static_cast<uint64_t>((rent.spent - spent_before) * 1e6), std::memory_order_relaxed);
  }
  if (logging() && !v.keep)
    std::fprintf(stderr, "host_gpu: %s goes to the card by its own rent (KRENT, %s): %.1f MiB to push (%.1f MiB kept), predicted %.3f s, %llu launches kept before\n", kernel.c_str(),
                 v.by_rent ? "bought" : "priced", push_now / 1048576.0, kept_bytes / 1048576.0, p ? *p : -1.0, static_cast<unsigned long long>(kept_before));
  return v.keep;
}
