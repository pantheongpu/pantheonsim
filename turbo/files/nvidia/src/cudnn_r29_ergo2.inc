  // Turbo with a host GPU, round 29 part D (patch 0094, docs/ergo2-r29.md, VGPU_HOST_GPU_ERGO2): a part of the cuDNN backend's Runner, asked by try_gattn
  // before it reads Q to the host. The attention is handed to the runtime with its device operands (vgpu/host_gpu_r29_ergo2.hpp, R29SdpaDev): when the
  // card holds the memory card-first, the runtime runs it there in place and writes O on the card, and this returns true with nothing read or stored here.
  // False (switch off, a shape or layout it does not take, the runtime declines) leaves everything as it was: try_gattn goes on with patch 0034's path.
  bool r29_ergo2_sdpa(const Op& op, const vgpu::turbo_sdpa::Shape& s, const GTensor& tq, const GTensor& tk, const GTensor& tv) {
    static const bool on = vgpu::hostgpu::r29ergo2_asked();   // (round 29 fold)
    if (!on) return false;
    if (op.role[kStats] > 0 || op.role[kMax] > 0 || op.role[kSumExp] > 0 || !op.more.empty()) return false;
    const GTensor& to = op.out;
    if (to.is_virtual || to.by_value || to.ragged || to.vdim >= 0 || to.l.rank != 4 || to.l.type != tq.l.type || tq.ragged || tq.vdim >= 0 || tq.by_value) return false;
    void *pq = ptr_of(tq.uid), *pk = ptr_of(tk.uid), *pv = ptr_of(tv.uid), *po = ptr_of(to.uid);
    if (!pq || !pk || !pv || !po) return false;
    if (to.l.dims[0] != s.B || to.l.dims[1] != s.Hq || to.l.dims[2] != s.Sq || to.l.dims[3] != s.Dv) return false;
    vgpu::hostgpu::R29SdpaDev a;
    a.bf16 = tq.l.type == CUDNN_DATA_BFLOAT16;
    a.B = s.B, a.Hq = s.Hq, a.Sq = s.Sq, a.D = s.D, a.Hk = s.Hk, a.Hv = s.Hv, a.Skv = s.Skv, a.Dv = s.Dv, a.c0 = s.c0, a.c1 = s.c1;
    a.lo = s.lo, a.hi = s.hi;
    a.scale = s.scale;
    if (op.role[kScale] >= 0) {
      const std::vector<double>* sv = nullptr;
      if (input(op.in[op.role[kScale]], &sv) != CUDNN_STATUS_SUCCESS || !sv || sv->empty()) return false;
      a.scale = (*sv)[0];
    }
    a.q = reinterpret_cast<uintptr_t>(pq), a.k = reinterpret_cast<uintptr_t>(pk), a.v = reinterpret_cast<uintptr_t>(pv), a.o = reinterpret_cast<uintptr_t>(po);
    for (int d = 0; d < 4; ++d) a.qs[d] = tq.l.strides[d], a.ks[d] = tk.l.strides[d], a.vs[d] = tv.l.strides[d], a.os[d] = to.l.strides[d];
    if (!vgpu::hostgpu::r29_sdpa_ok(a)) return false;
    vgpu::hostgpu::CardOp c;
    c.kind = vgpu::hostgpu::kR29SdpaDevKind;
    c.out = reinterpret_cast<float*>(&a);   // (the runtime reads it as the R29SdpaDev it is)
    int dev = 0;
    cudaGetDevice(&dev);
    if (vgpu_turbo_card_op_v1(dev, &c) != 1) return false;
    if (std::getenv("VGPU_TURBO_GATTN_TRACE"))
      std::fprintf(stderr, "[gattn] attention on the host GPU in place (round 29): %lld query rows, keys %lld to %lld of %lld\n", static_cast<long long>(s.B * s.Hq * s.Sq),
                   static_cast<long long>(s.c0), static_cast<long long>(s.c1), static_cast<long long>(s.Skv));
    return true;
  }
