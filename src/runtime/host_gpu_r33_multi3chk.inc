// ---- round 33 part I (patch 0127, docs/multi3-r33.md): the peer path of a card pair is checked before 0111 grants the windows -----------------------
//
// vgpu/host_gpu_r33_multi3chk.hpp holds the rules and the pattern. This file: the check itself (two scratch blocks built as the windows are built, a
// pattern copied each way with a bounded wait, read back) and its summary line. Called from r29m3_pair_p2p (host_gpu_r29_multi3.inc) the first time a
// pair is looked up and would be a peer pair; that runs inside 0082's copy hook, under g_r28m2_mu and both devices' gate locks. Included by
// host_gpu_r29_multi3.inc, ahead of its own namespace.
namespace {
std::atomic<uint64_t> g_r33m3_checks{0}, g_r33m3_check_ns{0};
std::atomic<uint64_t> g_r33m3_verdicts[static_cast<unsigned>(r33m3chk::Verdict::Count)] = {};

void r33m3_summary() {
  if (g_r33m3_checks.load() == 0 || (quiet() && !logging())) return;
  using r33m3chk::Verdict;
  std::fprintf(stderr, "%schecks=%llu ok=%llu bad=%llu mismatch=%llu timeout=%llu driver_error=%llu no_symbols=%llu check_s=%.6f\n", r33m3chk::kSummaryPrefix,
               static_cast<unsigned long long>(g_r33m3_checks.load()), static_cast<unsigned long long>(g_r33m3_verdicts[0].load()),
               static_cast<unsigned long long>(g_r33m3_verdicts[1].load() + g_r33m3_verdicts[2].load() + g_r33m3_verdicts[3].load()),
               static_cast<unsigned long long>(g_r33m3_verdicts[static_cast<unsigned>(Verdict::Mismatch)].load()),
               static_cast<unsigned long long>(g_r33m3_verdicts[static_cast<unsigned>(Verdict::Timeout)].load()),
               static_cast<unsigned long long>(g_r33m3_verdicts[static_cast<unsigned>(Verdict::DriverError)].load()),
               static_cast<unsigned long long>(g_r33m3_verdicts[static_cast<unsigned>(Verdict::NoSymbols)].load()), g_r33m3_check_ns.load() / 1e9);
}

// The driver calls the check needs beyond the runtime's Api (looked up once, from the runtime's own driver handle).
struct R33M3Fns {
  CUresult (*peer_async)(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, size_t, CUstream) = nullptr;
  CUresult (*stream_create)(CUstream*, unsigned) = nullptr;
  CUresult (*stream_query)(CUstream) = nullptr;
  CUresult (*stream_destroy)(CUstream) = nullptr;
  CUresult (*unmap)(CUdeviceptr, size_t) = nullptr;
  CUresult (*release)(CUhandle) = nullptr;
  CUresult (*address_free)(CUdeviceptr, size_t) = nullptr;
  // (the three release calls are optional: without them the two scratch blocks of a pair, 4 MiB, stay mapped until exit)
  bool all() const { return peer_async && stream_create && stream_query && stream_destroy; }
};
const R33M3Fns& r33m3_fns(void* lib) {
  static R33M3Fns f;
  static bool looked = false;
  if (!looked && lib) {
    looked = true;
    const auto sym = [&](auto& fn, const char* a, const char* b = nullptr) {
      void* p = dlsym(lib, a);
      if (!p && b) p = dlsym(lib, b);
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(p);
    };
    sym(f.peer_async, "cuMemcpyPeerAsync");
    sym(f.stream_create, "cuStreamCreate");
    sym(f.stream_query, "cuStreamQuery");
    sym(f.stream_destroy, "cuStreamDestroy_v2", "cuStreamDestroy");
    sym(f.unmap, "cuMemUnmap");
    sym(f.release, "cuMemRelease");
    sym(f.address_free, "cuMemAddressFree");
  }
  return f;
}

// One scratch block on a card, granted to that card and the peer (as r29m3_join grants a window).
struct R33M3Block {
  Runtime::Impl* im = nullptr;
  CUdeviceptr p = 0;
  CUhandle h = 0;
  bool reserved = false, created = false, mapped = false;
};

CUresult r33m3_block(R33M3Block& b, int peer_card) {
  Runtime::Impl* X = b.im;
  X->api.cuCtxSetCurrent(X->ctx);
  CUresult r = X->api.cuMemAddressReserve(&b.p, r33m3chk::kBlockBytes, 0, 0, 0);
  if (r) return r;
  b.reserved = true;
  CUmemAllocationProp prop = {};
  prop.type = 1;            // CU_MEM_ALLOCATION_TYPE_PINNED
  prop.location.type = 1;   // CU_MEM_LOCATION_TYPE_DEVICE
  prop.location.id = X->card_dev;
  if ((r = X->api.cuMemCreate(&b.h, r33m3chk::kBlockBytes, &prop, 0))) return r;
  b.created = true;
  if ((r = X->api.cuMemMap(b.p, r33m3chk::kBlockBytes, 0, b.h, 0))) return r;
  b.mapped = true;
  CUmemAccessDesc ad[2] = {};
  ad[0].location = prop.location;
  ad[0].flags = 3;   // CU_MEM_ACCESS_FLAGS_PROT_READWRITE
  ad[1] = ad[0];
  ad[1].location.id = peer_card;
  return X->api.cuMemSetAccess(b.p, r33m3chk::kBlockBytes, ad, 2);
}

void r33m3_free(R33M3Block& b, const R33M3Fns& f) {
  if (!b.im) return;
  b.im->api.cuCtxSetCurrent(b.im->ctx);
  if (!f.unmap || !f.release || !f.address_free) return;
  if (b.mapped) f.unmap(b.p, r33m3chk::kBlockBytes);
  if (b.created) f.release(b.h);
  if (b.reserved) f.address_free(b.p, r33m3chk::kBlockBytes);
}

// One direction: the pattern into `from`'s block, 0xA5 into `to`'s, the copy on `st` (to's context) with a bounded wait, `to`'s block read back.
r33m3chk::Verdict r33m3_direction(R33M3Block& from, R33M3Block& to, CUstream st, uint32_t seed, const R33M3Fns& f, const r33m3chk::Switches& sw) {
  using r33m3chk::Verdict;
  const std::vector<uint32_t> pat = r33m3chk::pattern(r33m3chk::kCopyBytes, seed);
  from.im->api.cuCtxSetCurrent(from.im->ctx);
  if (from.im->api.cuMemcpyHtoD(from.p, pat.data(), r33m3chk::kCopyBytes) || from.im->api.cuCtxSynchronize()) return Verdict::DriverError;
  to.im->api.cuCtxSetCurrent(to.im->ctx);
  if (to.im->api.cuMemsetD8(to.p, 0xA5, r33m3chk::kCopyBytes) || to.im->api.cuCtxSynchronize()) return Verdict::DriverError;
  if (f.peer_async(to.p, to.im->ctx, from.p, from.im->ctx, r33m3chk::kCopyBytes, st)) return Verdict::DriverError;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(sw.timeout_ms);
  for (;;) {
    const CUresult q = f.stream_query(st);
    if (q == 0) break;
    if (q != r33m3chk::kNotReady) return Verdict::DriverError;
    if (std::chrono::steady_clock::now() > deadline) return Verdict::Timeout;
    std::this_thread::sleep_for(std::chrono::microseconds(20));
  }
  std::vector<uint32_t> got(r33m3chk::kCopyBytes / 4, 0);
  if (to.im->api.cuMemcpyDtoH(got.data(), to.p, r33m3chk::kCopyBytes)) return Verdict::DriverError;
  if (sw.fault) got[got.size() / 2] ^= 1u;
  const uint64_t bad = r33m3chk::first_mismatch(got, seed);
  if (bad != got.size()) {
    if (logging())
      std::fprintf(stderr, "host_gpu: peer check card %d to card %d: word %llu is 0x%08x, not 0x%08x\n", from.im->card_dev, to.im->card_dev,
                   static_cast<unsigned long long>(bad), got[bad], r33m3chk::word(bad, seed));
    return Verdict::Mismatch;
  }
  return Verdict::Ok;
}

// The check of the pair (S's card, D's card). Leaves D's context current (0082's copy issues with it).
r33m3chk::Verdict r33m3_check_pair(Runtime::Impl* S, Runtime::Impl* D) {
  using r33m3chk::Verdict;
  static std::once_flag said;
  std::call_once(said, [] { std::atexit(r33m3_summary); });
  const r33m3chk::Switches& sw = r33m3chk::process_switches();
  const auto t0 = std::chrono::steady_clock::now();
  const R33M3Fns& f = r33m3_fns(S->api.lib);
  Verdict v = Verdict::Ok;
  bool leak = false;
  R33M3Block a, b;
  a.im = S;
  b.im = D;
  CUstream st = nullptr;
  if (!f.all()) {
    v = Verdict::NoSymbols;
  } else if (r33m3_block(a, D->card_dev) || r33m3_block(b, S->card_dev)) {
    v = Verdict::DriverError;
  } else {
    D->api.cuCtxSetCurrent(D->ctx);
    if (f.stream_create(&st, 1 /* CU_STREAM_NON_BLOCKING */)) {
      st = nullptr;
      v = Verdict::DriverError;
    } else {
      v = r33m3_direction(a, b, st, 0x51A7u, f, sw);
      if (v == Verdict::Ok) v = r33m3_direction(b, a, st, 0xC0DEu, f, sw);
      leak = v == Verdict::Timeout;   // (a copy still running: its blocks and stream are left as they are, never reused)
    }
  }
  if (!leak) {
    if (st) {
      D->api.cuCtxSetCurrent(D->ctx);
      f.stream_destroy(st);
    }
    r33m3_free(a, f);
    r33m3_free(b, f);
  }
  D->api.cuCtxSetCurrent(D->ctx);
  g_r33m3_checks.fetch_add(1, std::memory_order_relaxed);
  g_r33m3_verdicts[static_cast<unsigned>(v)].fetch_add(1, std::memory_order_relaxed);
  g_r33m3_check_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count()), std::memory_order_relaxed);
  if (logging() || (!r33m3chk::pair_keeps_p2p(v) && !quiet()))
    std::fprintf(stderr, "host_gpu: peer check of cards %d and %d: %s%s\n", S->card_dev, D->card_dev, r33m3chk::verdict_name(v),
                 r33m3chk::pair_keeps_p2p(v) ? "" : " (the pair failed the peer check: its windows are not granted, its copies go staged)");
  return v;
}
}  // namespace
