// Round 17 (docs/ergo-cardops.md), a part of host_gpu.cpp: attention, product sums and the MXFP4 decode kernel on the card, with the memory they read kept
// there by patch 0029's write watch. Rules without a driver in them are in vgpu/host_gpu_cardops.hpp (unit tested); this is the driver side.

namespace {
#include "host_gpu_ops_ptx.inc"
inline unsigned long long ops_ull(uint64_t v) { return static_cast<unsigned long long>(v); }
}  // namespace

void Runtime::Impl::ops_configure(bool policy_on) {
  const auto sw = [&](const char* name, bool dflt) {
    const char* v = std::getenv(name);
    return v && *v ? std::string(v) != "0" : dflt;
  };
  // On with the products of patch 0029 (they need its write watch), each kind with its own switch for tests and for telling them apart.
  ops_on = gemm_on && sw("VGPU_HOST_GPU_OPS", policy_on);
  ops_kind_on[0] = sw("VGPU_HOST_GPU_SDPA", true);
  ops_kind_on[1] = sw("VGPU_HOST_GPU_SUMS", true);
  ops_kind_on[2] = sw("VGPU_HOST_GPU_FP4", true);
  if (const char* v = std::getenv("VGPU_HOST_GPU_OPS_MARGIN"); v && *v) {
    char* end = nullptr;
    const double m = std::strtod(v, &end);
    if (end != v && m >= 0)
      for (OpCosts& c : ops_costs) c.margin = m;
  }
  if (const char* v = std::getenv("VGPU_HOST_GPU_OPS_MIN_WORK"); v && *v) {   // (tests: 0 sends every operation the card can take)
    char* end = nullptr;
    const double w = std::strtod(v, &end);
    if (end != v && w >= 0)
      for (OpCosts& c : ops_costs) c.min_work = w;
  }
}

void Runtime::Impl::ops_summary() const {
  std::fprintf(stderr,
               "host_gpu_ops: on=%d sdpa=%llu/%llu/%llu sums=%llu/%llu/%llu fp4=%llu/%llu/%llu (card/cost/refused) failed=%llu nonfinite=%llu pushed_mib=%.1f first_mib=%.1f scratch_mib=%.1f "
               "sdpa_s=%.6f sums_s=%.6f fp4_s=%.6f kernel_s=%.6f decide_s=%.6f fp4_candidates=%llu fp4_learn_runs=%llu fp4_trusted=%llu fp4_rejected=%llu fp4_native=%llu\n",
               ops_on ? 1 : 0, ops_ull(os.card[0]), ops_ull(os.cost[0]), ops_ull(os.refused[0]), ops_ull(os.card[1]), ops_ull(os.cost[1]), ops_ull(os.refused[1]), ops_ull(os.card[2]), ops_ull(os.cost[2]), ops_ull(os.refused[2]),
               ops_ull(os.failed), ops_ull(os.nonfinite), os.pushed / 1048576.0, os.first / 1048576.0, ops_scratch_total / 1048576.0, os.card_s[0], os.card_s[1], os.card_s[2],
               os.kernel_s[0] + os.kernel_s[1] + os.kernel_s[2], os.decide_s, ops_ull(os.fp4_candidates), ops_ull(os.fp4_learn_runs), ops_ull(os.fp4_trusted), ops_ull(os.fp4_rejected), ops_ull(fp4_native_count));
}

bool Runtime::Impl::ops_usable() { return ops_on && !dead && !ops_broken && !gemm_broken && !verify && resident && mode == Mode::Turbo; }

// The scratch buffer: card memory of its own, outside the window that mirrors the simulator's addresses. It only grows (the driver table of this file has no
// call that gives a mapping back), by doubling, so what is left behind is less than what is in use; a request over 1 GiB is refused.
bool Runtime::Impl::ops_scratch_ensure(uint64_t bytes) {
  if (bytes <= ops_scratch_bytes) return true;
  if (bytes > (1ull << 30)) return false;
  uint64_t size = std::max<uint64_t>(ops_scratch_bytes * 2, 32ull << 20);
  while (size < bytes) size *= 2;
  size_t freeb = 0, total = 0;
  api.cuMemGetInfo(&freeb, &total);
  if (!window_fits(size, freeb)) {
    size = (bytes + kGranule - 1) / kGranule * kGranule;
    if (!window_fits(size, freeb)) return false;
  }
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
  if (r) {
    if (logging()) std::fprintf(stderr, "host_gpu: a scratch buffer of %llu MiB could not be made on the card (%d)\n", ops_ull(size >> 20), r);
    return false;
  }
  ops_scratch = at;
  ops_scratch_bytes = size;
  ops_scratch_total += size;
  return true;
}

// Runs a job (mu held). True: `job.down` holds the kernel's output. False: nothing was changed anywhere and the caller's host path computes the work.
bool Runtime::Impl::ops_run(MemoryManager& mem, CardJob& job) {
  Impl& im = *this;
  InternalScope internal;
  const auto refuse = [&](const char* why) {
    ++im.os.refused[job.kind];
    if (logging()) std::fprintf(stderr, "host_gpu: %s stays on the host: %s\n", job.what, why);
    return false;
  };
  if (!im.keeping()) return refuse("no write watch on this machine");
  if (im.start_failed) return refuse("the driver did not start");
  if (const char* blocker = mem.card_blocker(im.vmm)) return refuse(blocker);
  const LayoutCache& lay = im.synced_layout(mem, im.vmm);
  const bool r28held = im.r28ergocard_ops_held();   // (round 28 part AD: under VGPU_HOST_GPU_ERGOCARD with ALL the memory stays where it is)
  if (!r28held && mem.card_resident_count().load(std::memory_order_relaxed) > 0) {   // (as a product of patch 0029: what a launch of the program's left under the gate)
    im.settle();
    im.reset_for_simulator();
  }
  struct Operand {
    Res* a;
    Keep* k;
    uint64_t first, last;
  };
  Operand ops[3] = {};
  uint64_t push_first = 0, push_again = 0;
  for (int i = 0; i < job.nin; ++i) {
    Operand& o = ops[i];
    if (!job.in[i].bytes) return refuse("an operand is empty");
    o.a = im.entry_of(job.in[i].addr, job.in[i].bytes);
    if (!o.a) return refuse("an operand is not inside one device allocation");
    o.k = &im.keep_of(*o.a);
    o.first = (job.in[i].addr - o.a->base) / kChunkSize;
    o.last = (job.in[i].addr + job.in[i].bytes - 1 - o.a->base) / kChunkSize;
    im.settle_span(*o.a, *o.k, o.first, o.last);
  }
  // (counted after every operand is settled; a chunk two operands share is counted twice, which errs to the host)
  for (int i = 0; i < job.nin; ++i)
    for (uint64_t c = ops[i].first; c <= ops[i].last; ++c) {
      if (!im.r28ergocard_op_pushes_chunk(r28held, *ops[i].a, c, ops[i].k->state[c] == Keep::kKept, false)) continue;
      (ops[i].k->state[c] == Keep::kNever ? push_first : push_again) += chunk_len(*ops[i].a, c);
    }
  uint64_t other = job.down_bytes;
  for (const auto& u : job.up) other += u.second.second;
  OpCosts costs = im.ops_costs[job.kind];
  if (job.host_per_s > 0) costs.host_per_s = job.host_per_s;
  // Round 18 (patch 0036): the measured rule, but for attention under patch 0026's threshold, whose host path (the exact one) is not timed: that keeps 0034's rate.
  static const RatePath kOpPath[3] = {RatePath::Sdpa, RatePath::Sums, RatePath::Fp4};
  const bool measured = im.ops_rates && !(job.host_per_s > 0);
  if ((measured ? im.rates.choose(kOpPath[job.kind], job.rows, job.work, push_again + other, push_first) != RatePick::Card
                : !op_pays(job.work, push_again, push_first, other, costs)) &&
      im.r28ergocard_rule_keeps(im.r28ergocard_ks.ops_rule_skipped)) {   // (round 28 part AD: either rule, not under VGPU_HOST_GPU_ERGOCARD with ALL)
    ++im.os.cost[job.kind];
    if (logging())
      std::fprintf(stderr, "host_gpu: %s stays on the host: %.2f MiB to push again, %.2f MiB for the first time, %.2f MiB of its own\n", job.what, push_again / 1048576.0, push_first / 1048576.0,
                   other / 1048576.0);
    return false;
  }
  if (!im.await_start()) return refuse("the driver did not start");
  im.settle();
  im.api.cuCtxSetCurrent(im.ctx);
  if (!im.ops_mod) {
    if (const CUresult r = im.api.cuModuleLoadData(&im.ops_mod, kCardOpsPtx)) {
      im.ops_broken = true;
      if (logging() || !quiet()) std::fprintf(stderr, "host_gpu: the driver did not compile the round-17 kernels (error %d): attention, product sums and MXFP4 stay on the host\n", r);
      return refuse("the driver did not compile the kernels");
    }
    static const char* const names[7] = {"vgpu_card_sdpa_f16", "vgpu_card_sdpa_bf16", "vgpu_card_sums_t_f16", "vgpu_card_sums_t_bf16", "vgpu_card_sums_n_f16", "vgpu_card_sums_n_bf16", "vgpu_card_fp4_gemv"};
    for (int i = 0; i < 7; ++i)
      if (im.api.cuModuleGetFunction(&im.ops_fn[i], im.ops_mod, names[i])) {
        im.ops_broken = true;
        return refuse("a kernel is missing");
      }
  }
  const uint64_t base = mem.va_base();
  if (im.spread_active()) return refuse("the window is spread over several cards (round 26)");
  const bool sparse_window = im.vmm && (mem.reserved_ranges() != 0 || r36ub::process_on());
  if (!sparse_window && lay.hi > base && im.limits.memory_total && lay.hi - base > im.limits.memory_total) return refuse("the live memory does not fit the card");
  bool backed = true;
  if (sparse_window) {
    for (int i = 0; i < job.nin; ++i)
      if (ops[i].a->base < base || !im.ensure_range(ops[i].a->base, ops[i].a->base + ops[i].a->size)) backed = false;
  } else {
    backed = lay.hi >= base && im.ensure_mapped(lay.hi);
  }
  if (!backed) return refuse("the card could not back the operands");
  if (!im.ops_scratch_ensure(job.scratch_bytes)) return refuse("no room on the card for the scratch buffer");
  const auto t0 = std::chrono::steady_clock::now();
  const auto broken = [&](const char* why) {
    im.ops_broken = true;
    im.keeps.clear();   // (what the card holds is not known any more)
    ++im.os.failed;
    return refuse(why);
  };
  const uint64_t ops_pushed_before = im.os.pushed;
  // Push, as a product does: each chunk is marked BEFORE its bytes are read.
  std::vector<uint64_t> need;
  for (int i = 0; i < job.nin; ++i) {
    Operand& o = ops[i];
    need.clear();
    for (uint64_t c = o.first; c <= o.last; ++c)
      if (im.r28ergocard_op_pushes_chunk(r28held, *o.a, c, o.k->state[c] == Keep::kKept, true)) need.push_back(c);
    for (const auto& [first, count] : chunk_runs(need)) {
      im.ptr_buf.resize(count);
      const int kind = mem.card_chunk_ptrs(o.a->base, first, count, im.ptr_buf.data());
      for (uint64_t c = first; c < first + count; ++c)
        if (o.k->state[c] == Keep::kNever) im.os.first += chunk_len(*o.a, c);
      if (kind) im.ks.marked += keep_mark(im.watch, *o.k, first, first + count - 1, im.ptr_buf.data(), kChunkSize, kind == 1);
      for (uint64_t c = first; c < first + count;) {
        const uint64_t n_chunks = std::min<uint64_t>(first + count - c, (32ull << 20) / kChunkSize);
        const uint64_t off = c * kChunkSize, bytes = std::min<uint64_t>(n_chunks * kChunkSize, o.a->size - off);
        if (!im.push_range(mem, o.a->base + off, bytes)) {
          im.push_finish();
          return broken("copying to the card failed");
        }
        im.stats.pushed_bytes += bytes;
        im.os.pushed += bytes;
        c += n_chunks;
      }
    }
  }
  if (!im.push_finish()) return broken("copying to the card failed");   // (round 23: the last pinned blocks)
  for (const auto& u : job.up)
    if (u.second.second && im.api.cuMemcpyHtoD(im.ops_scratch + u.first, u.second.first, u.second.second)) return broken("copying to the card failed");
  std::vector<void*> params;
  job.params(im.ops_scratch, &params);
  const auto k0 = std::chrono::steady_clock::now();
  CUresult r = im.api.cuLaunchKernel(im.ops_fn[job.fn], job.grid[0], job.grid[1], 1, job.block, 1, 1, 0, nullptr, params.data(), nullptr);
  if (!r) r = im.api.cuCtxSynchronize();
  if (!r && job.down_bytes) r = im.api.cuMemcpyDtoH(job.down, im.ops_scratch + job.down_off, job.down_bytes);
  const auto t1 = std::chrono::steady_clock::now();
  im.os.kernel_s[job.kind] += std::chrono::duration<double>(t1 - k0).count();
  if (!r) {   // (round 18: the measured rule's samples, the copy to the card apart)
    im.rates.note_card(kOpPath[job.kind], job.rows, job.work, std::chrono::duration<double>(t1 - k0).count());
    im.rates.move_note(static_cast<double>(im.os.pushed - ops_pushed_before), std::chrono::duration<double>(k0 - t0).count());
  }
  if (r) {
    // Nothing of the simulator's memory was changed. The card's context may be gone (a fault is sticky): the mode ends, as after any kernel that fails there.
    im.ops_broken = true;
    im.keeps.clear();
    im.dead = true;
    ++im.os.failed;
    ++im.stats.failed;
    if (!quiet()) std::fprintf(stderr, "host_gpu: %s failed on the card (error %d): mode off, the host computes it\n", job.what, r);
    return false;
  }
  ++im.os.card[job.kind];
  im.stats.card_seconds += std::chrono::duration<double>(t1 - t0).count();
  if (logging())
    std::fprintf(stderr, "host_gpu: %s on the card: %.2f MiB pushed again, %.2f MiB for the first time, %.3f ms\n", job.what, push_again / 1048576.0, push_first / 1048576.0,
                 std::chrono::duration<double>(t1 - t0).count() * 1e3);
  return true;
}

// A shim's request (mu held).
bool Runtime::Impl::card_op(MemoryManager& mem, const CardOp& op) {
  Impl& im = *this;
  if (op.kind == kR29SdpaDevKind) return im.r29ergo2_sdpa(mem, *reinterpret_cast<const R29SdpaDev*>(op.out));   // (round 29 part D: out carries the hand-over)
  if (op.kind == kR29GemmC32Kind) return im.r29ergo2_gemm(mem, *reinterpret_cast<const R29GemmC32*>(op.out));   // (round 29 part D: a float-result product)
  CardJob job;
  char what[96];
  if (op.kind == CardOp::kSdpa) {
    if (!im.ops_kind_on[0] || !sdpa_shape_ok(op)) return false;
    const SdpaScratch sc = sdpa_scratch(op);
    if (sc.bytes > (1ull << 30)) return false;
    job.kind = 0;
    std::snprintf(what, sizeof what, "attention %lld rows x %lld keys", static_cast<long long>(sc.rows), static_cast<long long>(op.c1 - op.c0));
    job.what = what;
    job.in[0] = sdpa_span(op.k, op.B, op.Hk, op.D, op.ks, op.c0, op.c1);
    job.in[1] = sdpa_span(op.v, op.B, op.Hv, op.Dv, op.vs, op.c0, op.c1);
    job.nin = 2;
    job.work = sdpa_work(op);
    job.rows = op.Sq;
    if (op.host_exact) job.host_per_s = kSdpaHostExactPerS;
    job.scratch_bytes = sc.bytes;
    static const uint8_t zero[16] = {};
    std::vector<int32_t> rows;
    job.up.push_back({0, {zero, 16}});
    job.up.push_back({sc.q_off, {op.q, sc.rows * static_cast<uint64_t>(op.D) * 4}});
    if (op.lo) {
      rows.resize(static_cast<size_t>(op.Sq) * 2);
      for (int64_t i = 0; i < op.Sq; ++i) rows[static_cast<size_t>(2 * i)] = static_cast<int32_t>(op.lo[i]), rows[static_cast<size_t>(2 * i + 1)] = static_cast<int32_t>(op.hi[i]);
      job.up.push_back({sc.rows_off, {rows.data(), rows.size() * 4}});
    }
    std::vector<uint8_t>& down = im.fp4_buf;   // (a buffer kept across calls: the header and the result)
    down.resize(16 + sc.rows * static_cast<uint64_t>(op.Dv) * 4);
    job.down = down.data();
    job.down_off = 0;
    job.down_bytes = down.size();
    job.fn = op.bf16 ? 1 : 0;
    const uint64_t gx = std::min<uint64_t>(sc.rows, 32768);
    job.grid[0] = static_cast<unsigned>(gx);
    job.grid[1] = static_cast<unsigned>((sc.rows + gx - 1) / gx);
    job.block = 256;
    // (the kernel's parameters, in the order of tools/card-ops/host_gpu_ops.cu)
    CUdeviceptr pk = op.k, pv = op.v, pq = 0, prow = 0, pp = 0, po = 0, pflag = 0;
    long long nrows = static_cast<long long>(sc.rows), ks0 = op.ks[0], ks1 = op.ks[1], ks2 = op.ks[2], vs0 = op.vs[0], vs1 = op.vs[1], vs2 = op.vs[2];
    int Hq = static_cast<int>(op.Hq), Sq = static_cast<int>(op.Sq), D = static_cast<int>(op.D), Dv = static_cast<int>(op.Dv), gk = static_cast<int>(op.Hq / op.Hk),
        gv = static_cast<int>(op.Hq / op.Hv), c0 = static_cast<int>(op.c0), c1 = static_cast<int>(op.c1), has_rows = op.lo ? 1 : 0;
    double scale = op.scale;
    job.params = [&](CUdeviceptr s, std::vector<void*>* p) {
      pq = s + sc.q_off, prow = s + sc.rows_off, pp = s + sc.p_off, po = s + sc.out_off, pflag = s;
      *p = {&pk, &pv, &pq, &prow, &pp, &po, &pflag, &nrows, &Hq, &Sq, &D, &Dv, &gk, &gv, &ks0, &ks1, &ks2, &vs0, &vs1, &vs2, &c0, &c1, &scale, &has_rows};
    };
    const auto t0 = std::chrono::steady_clock::now();
    const bool sent = im.ops_run(mem, job);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!sent) {
      im.os.decide_s += s;
      return false;
    }
    im.os.card_s[0] += s;
    int32_t flag = 0;
    std::memcpy(&flag, down.data(), 4);
    if (flag) {   // an operand that is not finite: the host path decides what the result is, as it does for its own
      ++im.os.nonfinite;
      return false;
    }
    std::memcpy(op.out, down.data() + 16, down.size() - 16);
    return true;
  }
  if (op.kind == CardOp::kSums) {
    if (!im.ops_kind_on[1] || !sums_spans(op, &job.in[0], &job.in[1])) return false;
    job.kind = 1;
    std::snprintf(what, sizeof what, "sums %dx%dx%d%s", op.m, op.n, op.kk, op.ta ? " A^T" : "");
    job.what = what;
    job.nin = 2;
    job.work = static_cast<double>(op.m) * op.n * op.kk;
    job.rows = op.n;
    job.down_bytes = static_cast<uint64_t>(op.m) * static_cast<uint64_t>(op.n) * 4;
    job.scratch_bytes = 16 + job.down_bytes;
    job.down_off = 16;
    job.down = op.out;
    job.fn = (op.ta ? 2 : 4) + (op.bf16 ? 1 : 0);
    job.grid[0] = op.ta ? static_cast<unsigned>(op.m) : static_cast<unsigned>((op.m + 15) / 16);
    job.grid[1] = static_cast<unsigned>((op.n + 7) / 8);
    job.block = op.ta ? 128 : 256;
    CUdeviceptr pa = op.a, pb = op.b, po = 0;
    int m = op.m, n = op.n, k = op.kk, tb = op.tb ? 1 : 0;
    long long lda = op.lda, ldb = op.ldb;
    job.params = [&](CUdeviceptr s, std::vector<void*>* p) {
      po = s + 16;
      *p = {&pa, &pb, &po, &m, &n, &k, &lda, &ldb, &tb};
    };
    const auto t0 = std::chrono::steady_clock::now();
    const bool sent = im.ops_run(mem, job);
    (sent ? im.os.card_s[1] : im.os.decide_s) += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return sent;
  }
  return false;
}

bool Runtime::card_op(MemoryManager& mem, const CardOp& op) {
  Impl& im = *impl_;
  if (!im.ops_usable() || im.r27_cpu()) return false;   // (round 27 part J: the CPU side's unit)
  if (op.kind == CardOp::kSums && im.libs_take_lt()) return false;   // (round 26: the card's cuBLASLt takes the whole matmul, vgpu_turbo_lib_call_v1)
  std::lock_guard<GateLock> lock(im.mu);
  return im.card_op(mem, op);
}

// The kernel's entry (made the first time: whether its code has the E2M1 unpack). fn.sass must be set.
Runtime::Impl::Fp4Kernel& Runtime::Impl::fp4_kernel(const ptx::EntryFn& fn) {
  Impl& im = *this;
  const auto key = std::make_pair(fn.sass->uid.key(), fn.name);
  auto it = im.fp4_kernels.find(key);
  if (it == im.fp4_kernels.end()) {
    Fp4Kernel k;
    // A candidate has the E2M1 unpack in its code (F2FP.<F16|BF16>.E2M1.UNPACK_B: the instruction the host's card may not have).
    if (const auto ci = fn.sass->code_index.find(".text." + fn.name); ci != fn.sass->code_index.end()) {
      const sass::Code& code = fn.sass->code[ci->second];
      for (size_t i = 0; i < code.count && !k.candidate; ++i) {
        const sass::Instr& ins = code.instr(i);
        if (ins.mnemonic != "F2FP") continue;
        for (const std::string& m : ins.mods)
          if (m == "E2M1") k.candidate = true;
      }
    }
    if (k.candidate) ++im.os.fp4_candidates;
    it = im.fp4_kernels.emplace(key, std::move(k)).first;
  }
  return it->second;
}

// Round 18: the launch went to the card as the program's own kernel (patch 0029's path; on a card of sm_100 or later the program's sm_120a image runs there).
// A learning run fp4_before made for it would never be judged (the simulator does not run the launch), and was paid at every launch: 6 of 6 in the check
// on the RTX PRO 6000. The kernel is no longer learnt, and its later launches skip the table form.
void Runtime::Impl::fp4_native(const ptx::EntryFn& fn) {
  Impl& im = *this;
  im.fp4_note_work = 0;
  im.fp4_pending.k = nullptr;
  if (!fn.sass || !im.ops_kind_on[2] || !im.ops_on) return;
  Fp4Kernel& k = im.fp4_kernel(fn);
  if (!k.candidate || k.native) return;
  k.native = true;
  ++im.fp4_native_count;
}

// Before the simulator is asked to run a launch (mu held; the first thing try_launch does). True: the launch is the MXFP4 decode kernel, trusted, and the card
// ran it: y is written in the simulator's memory. False: the simulator runs it; when the kernel is being learned the card's result waits for fp4_after.
bool Runtime::Impl::fp4_before(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem) {
  Impl& im = *this;
  im.fp4_pending.k = nullptr;
  if (!im.ops_kind_on[2] || !im.ops_usable() || args.size() != 6 || !fn.sass) return false;
  Fp4Kernel& k = im.fp4_kernel(fn);
  if (!k.candidate || k.native || k.learn.state == Fp4Learn::kRejected) return false;
  const Fp4Launch f = fp4_launch(cfg.grid.data(), cfg.block.data(), args);
  if (!f.ok) return false;
  CardJob job;
  job.kind = 2;
  char what[96];
  std::snprintf(what, sizeof what, "MXFP4 product %dx%d (%s)", f.N, f.K, fn.name.c_str());
  job.what = what;
  job.in[0] = f.in[0], job.in[1] = f.in[1], job.in[2] = f.in[2];
  job.nin = 3;
  job.work = f.work;
  job.scratch_bytes = 16 + f.y_bytes;
  job.down_off = 16;
  job.down_bytes = f.y_bytes;
  std::vector<uint8_t>& out = k.learn.state == Fp4Learn::kTrusted ? im.fp4_buf : im.fp4_pending.card;
  out.resize(f.y_bytes);
  job.down = out.data();
  job.fn = 6;
  job.grid[0] = cfg.grid[0];
  job.block = cfg.block[0];
  CUdeviceptr pw = f.w, ps = f.s, px = f.x, py = 0;
  int N = f.N, K = f.K;
  job.params = [&](CUdeviceptr s, std::vector<void*>* p) {
    py = s + 16;
    *p = {&pw, &ps, &px, &py, &N, &K};
  };
  // y's allocation must be one the simulator's memory has (the card never sees it: the result comes back through the scratch buffer).
  if (!im.gate_mem && !mem.find_allocation(f.y, nullptr, nullptr)) return false;
  const auto t0 = std::chrono::steady_clock::now();
  const bool ran = im.ops_run(mem, job);
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (!ran) {
    im.os.decide_s += s;
    im.fp4_note_work = f.work;   // (round 18: the host side's time, from note_simulated)
    return false;
  }
  im.os.card_s[2] += s;
  if (k.learn.state == Fp4Learn::kTrusted) {
    InternalScope internal;
    mem.write(f.y, out.data(), f.y_bytes);   // (a write the watch sees, like any other of the simulator's)
    ++im.stats.offloaded;
    return true;
  }
  --im.os.card[2];   // (a learning run is not a launch the card took)
  ++im.os.fp4_learn_runs;
  im.fp4_note_work = f.work;   // (round 18: the simulator runs it as well; its time is the host side's)
  im.fp4_pending.k = &k;
  im.fp4_pending.y = f.y;
  return false;
}

// After the simulator ran the launch fp4_before computed on the card as well (mu held): the two results, byte for byte.
void Runtime::Impl::fp4_after(const MemoryManager* mem) {
  Impl& im = *this;
  Fp4Kernel* const k = im.fp4_pending.k;
  im.fp4_pending.k = nullptr;
  if (!k || !mem) return;
  InternalScope internal;
  std::vector<uint8_t>& sim = im.fp4_buf;
  sim.resize(im.fp4_pending.card.size());
  mem->read(im.fp4_pending.y, sim.data(), sim.size());
  const Fp4Learn::State was = k->learn.state;
  const Fp4Learn::State now = k->learn.judge(sim.data(), im.fp4_pending.card.data(), sim.size());
  if (now != was) {
    ++(now == Fp4Learn::kTrusted ? im.os.fp4_trusted : im.os.fp4_rejected);
    if (logging())
      std::fprintf(stderr, "host_gpu: the MXFP4 kernel pattern: %s\n",
                   now == Fp4Learn::kTrusted ? "the card's result was the simulator's in every byte; its launches go to the card from here" : "the card's result differs from the simulator's; the kernel stays in the simulator");
  }
}
