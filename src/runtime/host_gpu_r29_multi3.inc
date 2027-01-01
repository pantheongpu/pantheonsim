// ---- round 29 part G (patch 0111, docs/multi3-r29.md): several cards on a fast link, the runtime's side -------------------------------------------
//
// vgpu/host_gpu_r29_multi3.hpp holds the rules (unit tested without a driver). This file: the peer-path table of card pairs, the grants of one card's
// window to another (cuMemSetAccess), the device marks for peer pricing, the summary line. Called from 0082's copy hook (host_gpu_r28_multi2.inc, which
// holds g_r28m2_mu and both devices' gate locks when it calls r29m3_pair_p2p and r29m3_join) and from Impl::back_gaps (r29m3_on_backed, under the
// device's gate lock). Included in host_gpu.cpp after the Impl, before host_gpu_r28_multi2.inc.
#include "host_gpu_r33_multi3chk.inc"   // (round 33 part I, patch 0127: the peer path checked before the grant)
#include "host_gpu_r34_multipol.inc"     // (round 34 part E, patch 0131: the policy of several devices on several cards)
namespace {
std::atomic<uint64_t> g_r29m3_grants{0}, g_r29m3_grant_bytes{0}, g_r29m3_grant_failed{0}, g_r29m3_grant_ns{0}, g_r29m3_admitted_price{0};
std::atomic<uint64_t> g_r29m3_pairs_p2p{0}, g_r29m3_pairs_no_p2p{0}, g_r29m3_no_p2p_sim{0}, g_r29m3_endpoints{0};   // (changed under 0082's g_r28m2_mu; read at exit)
int8_t g_r29m3_pair[64][64] = {};   // 0 not looked up, 1 a peer path both ways, 2 none (only 0082's copy hook, under its g_r28m2_mu)
using R29M3CanFn = CUresult (*)(int*, CUdevice, CUdevice);
R29M3CanFn g_r29m3_can = nullptr;
bool g_r29m3_can_looked = false;

inline bool r29m3_on() { return r29multi3_process_switches().on; }

void r29m3_summary() {
  const R29Multi3Switches& sw = r29multi3_process_switches();
  if (!sw.on || (quiet() && !logging())) return;
  std::fprintf(stderr, "%son=1 p2p=%s grant=%d price=%d pairs_p2p=%llu pairs_no_p2p=%llu grants=%llu grant_mib=%.1f grant_failed=%llu grant_s=%.6f no_p2p_sim=%llu endpoints=%llu admitted_by_price=%llu\n",
               kR29M3SummaryPrefix, sw.p2p_override < 0 ? "driver" : sw.p2p_override ? "1" : "0", sw.grant ? 1 : 0, sw.price ? 1 : 0,
               static_cast<unsigned long long>(g_r29m3_pairs_p2p.load()), static_cast<unsigned long long>(g_r29m3_pairs_no_p2p.load()),
               static_cast<unsigned long long>(g_r29m3_grants.load()), g_r29m3_grant_bytes.load() / 1048576.0, static_cast<unsigned long long>(g_r29m3_grant_failed.load()),
               g_r29m3_grant_ns.load() / 1e9, static_cast<unsigned long long>(g_r29m3_no_p2p_sim.load()), static_cast<unsigned long long>(g_r29m3_endpoints.load()),
               static_cast<unsigned long long>(g_r29m3_admitted_price.load()));
}

// 0082's r28multi2_register, for every turbo runtime: the summary line is printed at exit when the switch is on.
void r29m3_register() {
  static std::once_flag said;
  if (r29m3_on()) std::call_once(said, [] { std::atexit(r29m3_summary); });
  r34mp_register();   // (round 34 part E, patch 0131: its summary line)
}

// Whether the cards of S and D have a peer path both ways (the override, else cuDeviceCanAccessPeer, looked up once per pair).
bool r29m3_pair_p2p(Runtime::Impl* S, Runtime::Impl* D) {
  const R29Multi3Switches& sw = r29multi3_process_switches();
  const int a = S->card_dev, b = D->card_dev;
  if (a < 0 || b < 0 || a >= 64 || b >= 64 || a == b) return false;
  int8_t& cell = g_r29m3_pair[std::min(a, b)][std::max(a, b)];
  if (!cell) {
    if (!g_r29m3_can_looked) {
      g_r29m3_can_looked = true;
      if (S->api.lib) g_r29m3_can = reinterpret_cast<R29M3CanFn>(dlsym(S->api.lib, "cuDeviceCanAccessPeer"));
    }
    int ab = -1, ba = -1;
    if (sw.p2p_override < 0 && g_r29m3_can) {
      if (g_r29m3_can(&ab, a, b)) ab = -1;
      if (g_r29m3_can(&ba, b, a)) ba = -1;
    }
    bool p2p = r29multi3_pair_p2p(sw.p2p_override, ab, ba);
    // (round 33 part I, patch 0127: a peer pair whose windows would be granted is first checked with scratch blocks; a pair whose copies disagree is a
    // "no peer path" pair, never granted)
    if (p2p && sw.grant && r33m3chk::process_switches().on && !r33m3chk::pair_keeps_p2p(r33m3_check_pair(S, D))) p2p = false;
    cell = p2p ? 1 : 2;
    (p2p ? g_r29m3_pairs_p2p : g_r29m3_pairs_no_p2p).fetch_add(1, std::memory_order_relaxed);
    if (logging()) std::fprintf(stderr, "host_gpu: cards %d and %d: %s (cuDeviceCanAccessPeer %d / %d%s)\n", a, b, p2p ? "a peer path" : "no peer path", ab, ba, sw.p2p_override >= 0 ? ", overridden" : "");
  }
  return cell == 1;
}

// (b): both ends of a copy between two carded devices price their launches' pushes once (under both gate locks).
void r29m3_mark_endpoints(Runtime::Impl* S, Runtime::Impl* D) {
  if (!r29multi3_process_switches().price) return;
  for (Runtime::Impl* im : {S, D})
    if (!im->r29m3_endpoint) {
      im->r29m3_endpoint = true;
      g_r29m3_endpoints.fetch_add(1, std::memory_order_relaxed);
    }
}

// (c): a copy the plan sent to the simulator because the cards have no peer path.
void r29m3_note_no_p2p() { g_r29m3_no_p2p_sim.fetch_add(1, std::memory_order_relaxed); }

// (a): each window granted to the other card (every range it has backed; later ranges in back_gaps). Under g_r28m2_mu and both gate locks. The current
// context is D's again afterwards (0082's copy issues the copy with it).
void r29m3_join(Runtime::Impl* S, Runtime::Impl* D) {
  if (!r29multi3_process_switches().grant) return;
  using Pair = std::pair<Runtime::Impl*, Runtime::Impl*>;
  for (const auto& [X, Y] : {Pair{S, D}, Pair{D, S}}) {
    if (r29multi3_mask_has(X->r29m3_granted, Y->card_dev)) continue;
    X->r29m3_granted = r29multi3_mask_add(X->r29m3_granted, Y->card_dev);
    X->api.cuCtxSetCurrent(X->ctx);
    for (const auto& [lo, size] : X->r29m3_backed) X->r29m3_grant(lo, size, X->r29m3_granted);
  }
  D->api.cuCtxSetCurrent(D->ctx);
}
}  // namespace

bool Runtime::Impl::r29m3_grant(uint64_t lo, uint64_t size, uint64_t mask) {
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<CUmemAccessDesc> ad;
  CUmemAccessDesc own = {};
  own.location.type = 1;   // CU_MEM_LOCATION_TYPE_DEVICE
  own.location.id = card_dev;
  own.flags = 3;           // CU_MEM_ACCESS_FLAGS_PROT_READWRITE
  ad.push_back(own);
  for (int c : r29multi3_mask_cards(mask))
    if (c != card_dev) {
      CUmemAccessDesc d = own;
      d.location.id = c;
      ad.push_back(d);
    }
  const CUresult r = api.cuMemSetAccess(lo, size, ad.data(), ad.size());
  g_r29m3_grant_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count()), std::memory_order_relaxed);
  if (r) {
    g_r29m3_grant_failed.fetch_add(1, std::memory_order_relaxed);
    if (logging()) std::fprintf(stderr, "host_gpu: granting 0x%llx + %llu MiB of card %d to its peers failed (%d)\n", static_cast<unsigned long long>(lo), static_cast<unsigned long long>(size >> 20), card_dev, r);
    return false;
  }
  g_r29m3_grants.fetch_add(1, std::memory_order_relaxed);
  g_r29m3_grant_bytes.fetch_add(size, std::memory_order_relaxed);
  return true;
}

bool Runtime::Impl::r29m3_policy_keeps(uint64_t blocks, uint32_t threads_per_block, uint64_t static_instrs, uint64_t policy_bytes, uint64_t push_bytes) {
  const R29Multi3Switches& sw = r29multi3_process_switches();
  const bool priced = sw.on && sw.price && r29m3_endpoint;
  const R29M3PolicyVerdict v = r29multi3_policy(priced, blocks, threads_per_block, static_instrs, policy_bytes, push_bytes, start_sh != nullptr, costs);
  if (v.admitted_by_price) g_r29m3_admitted_price.fetch_add(1, std::memory_order_relaxed);
  return v.keep;
}
