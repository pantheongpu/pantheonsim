  // Enterprise turbo (round 19, patch 0037, docs/ergo-attn.md), included inside struct Runner in cudnn_backend.cpp.
  //
  // A forward attention operation that run_sdpa would compute, computed by vgpu::turbo_sdpa_exact with the same bits: the keys the masks keep
  // (or all of them) widened to double once per key/value head, one host thread per (batch, query head), the independent double chains eight
  // to a vector, nothing of the [batch, heads, rows, keys] rectangle made as vectors of doubles. Taken under CPU turbo when patch 0026's
  // single-precision path did not take the operation (smaller than its threshold, or switched off) and the operation is plain attention over
  // half or bfloat16 Q, K, V and output: no padding or sequence lengths, pages, sink, dropout, FP8, statistics or other extra outputs, dense
  // K and V, a score subgraph that is absent or nothing but minus-infinity band masks (patch 0022's planner gives each row's keys, checked
  // against the masks' own predicate). Returns false with nothing written when it does not apply, a copy fails, or an operand or a result is
  // not finite: run_op then goes on exactly as before. VGPU_TURBO_SDPA_EXACT=0 turns it off; VGPU_TURBO_SDPA_EXACT_TRACE=1 prints a line per use.
  bool try_sdpa_exact(const Op& op, cudnnStatus_t* status) {
    namespace tx = vgpu::turbo_sdpa_exact;
    static const bool on = [] {
      const char* o = std::getenv("VGPU_TURBO_SDPA_EXACT");
      return vgpu::simd::turbo::cpu_turbo_enabled() && !(o && std::strcmp(o, "0") == 0);
    }();
    if (!on || op.kind != Kind::SdpaFwd || op.dropout != 0.0) return false;
    for (int r : {kSeqQ, kSeqKV, kCuQ, kCuKV, kPageK, kPageV, kSink, kDescQ, kDescK, kDescV, kDescS, kScaleS, kScaleO})
      if (op.role[r] >= 0) return false;
    for (int r : {kStats, kMax, kSumExp, kRngDump, kAmaxS, kAmaxO})
      if (op.role[r] > 0) return false;
    if (op.role[kQ] < 0 || op.role[kK] < 0 || op.role[kV] < 0 || op.out.is_virtual) return false;
    const GTensor &tq = op.in[op.role[kQ]], &tk = op.in[op.role[kK]], &tv = op.in[op.role[kV]];
    const cudnnDataType_t io = tq.l.type;
    if ((io != CUDNN_DATA_HALF && io != CUDNN_DATA_BFLOAT16) || tk.l.type != io || tv.l.type != io || op.out.l.type != io || tq.l.rank != 4) return false;
    for (const GTensor* t : {&tk, &tv})
      if (t->ragged || t->vdim >= 0 || t->by_value || t->l.rank != 4 || t->l.strides[0] < 0 || t->l.strides[1] < 0 || t->l.strides[2] != t->l.dims[3] ||
          t->l.strides[3] != 1 || !ptr_of(t->uid))
        return false;
    tx::Shape s;
    s.f16 = io == CUDNN_DATA_HALF;
    s.B = tq.l.dims[0], s.Hq = tq.l.dims[1], s.Sq = tq.l.dims[2], s.D = tq.l.dims[3];
    s.Hk = tk.l.dims[1], s.Hv = tv.l.dims[1], s.Dv = tv.l.dims[3];
    const int64_t Skv = tk.l.dims[2];
    if (s.B < 1 || s.Hq < 1 || s.Sq < 1 || s.D < 1 || s.Dv < 1 || s.Hk < 1 || s.Hv < 1 || Skv < 1 || tk.l.dims[0] != s.B || tv.l.dims[0] != s.B ||
        tk.l.dims[3] != s.D || tv.l.dims[2] != Skv || s.Hq % s.Hk || s.Hq % s.Hv || op.out.l.count() != static_cast<size_t>(s.B * s.Hq * s.Sq * s.Dv))
      return false;
    SdpaWindow w;
    s.c0 = 0, s.c1 = Skv;
    if (op.sub && !op.sub->empty()) {
      bool rows_ok = false;
      plan_sdpa_window(op, &w, &rows_ok);
      if (!rows_ok || w.c1 <= w.c0) return false;
      s.c0 = w.c0, s.c1 = w.c1, s.lo = w.lo.data(), s.hi = w.hi.data();
    }
    const std::vector<double>* qv = nullptr;
    if (input(tq, &qv) != CUDNN_STATUS_SUCCESS || !qv || qv->size() != static_cast<size_t>(s.B * s.Hq * s.Sq * s.D)) return false;
    if (op.role[kScale] >= 0) {
      const std::vector<double>* sv = nullptr;
      if (input(op.in[op.role[kScale]], &sv) != CUDNN_STATUS_SUCCESS || !sv || sv->empty()) return false;
      s.scale = (*sv)[0];
    }
    // The kept keys of K and V, off the device on this thread (a library call on another thread would not have this thread's device).
    const int64_t band = s.c1 - s.c0;
    std::vector<uint16_t> kb(static_cast<size_t>(s.B * s.Hk * band * s.D)), vb(static_cast<size_t>(s.B * s.Hv * band * s.Dv));
    auto copy = [&](const GTensor& t, int64_t heads, int64_t dim, uint16_t* dst) {
      const uint8_t* base = static_cast<const uint8_t*>(ptr_of(t.uid));
      for (int64_t b = 0; b < s.B; ++b)
        for (int64_t h = 0; h < heads; ++h) {
          const uint8_t* from = base + static_cast<size_t>(b * t.l.strides[0] + h * t.l.strides[1] + s.c0 * t.l.strides[2]) * 2;
          if (cudaMemcpy(dst + static_cast<size_t>((b * heads + h) * band * dim), from, static_cast<size_t>(band * dim) * 2, cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        }
      return true;
    };
    if (!copy(tk, s.Hk, s.D, kb.data()) || !copy(tv, s.Hv, s.Dv, vb.data())) return false;
    std::vector<double> out(static_cast<size_t>(s.B * s.Hq * s.Sq * s.Dv));
    const uint64_t work = static_cast<uint64_t>(s.B * s.Hq * s.Sq) * static_cast<uint64_t>(band) * static_cast<uint64_t>(s.D + s.Dv);
    auto par = [&](int64_t items, auto&& body) {
      const unsigned n = vgpu::hostpar::plan(work, items, 1u << 16);
      if (n <= 1) {
        for (int64_t i = 0; i < items; ++i) body(i);
        return;
      }
      std::atomic<int64_t> next{0};
      vgpu::turbo_gemv::Pool::instance().run(n, [&] {
        for (int64_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < items;) body(i);
      });
    };
    // VGPU_TURBO_CPU_LEVEL=avx2 lowers the path to its scalar code (the bits are the same either way: the unit test holds both to run_sdpa's).
    const tx::Target target = vgpu::simd::turbo::detect().avx512f ? tx::Target::Best : tx::Target::Scalar;
    if (!tx::attention(s, qv->data(), kb.data(), vb.data(), [io](double x) { return vc::round_to(io, x); }, par, out.data(), target)) return false;
    if (std::getenv("VGPU_TURBO_SDPA_EXACT_TRACE"))   // for tests: the path says that it ran
      std::fprintf(stderr, "[sdpa-exact] attention on %s: %lld query rows, keys %lld to %lld of %lld\n", tx::target_name(target),
                   static_cast<long long>(s.B * s.Hq * s.Sq), static_cast<long long>(s.c0), static_cast<long long>(s.c1), static_cast<long long>(Skv));
    *status = store(op.out, std::move(out), 1.0, 0.0);
    return true;
  }
