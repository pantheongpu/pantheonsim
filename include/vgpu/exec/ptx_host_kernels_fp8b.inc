// Turbo (patch 0047, docs/qwen4-fp8b.md): the Triton kernel w8a8_block_dynamic_fp8_matmul_batched_kernel (the finegrained-fp8 Hub kernel's
// batched expert matmul: what transformers' generate() decodes Qwen4-35B-A3B-FP8's routed experts with) run whole as host code. Included by
// src/exec/interpreter.cpp after ptx_host_kernels_fp8.inc (patch 0046), whose arithmetic it reuses: ptxf8::Engine (the interpreter's div.full
// and max), ptxf8::kChain, ptxf8::item_avx512 / item_scalar (a K block's 128 products, the scale FMA), ptxf8::e4m3_value and to_bf16.
// launch_grid asks ptxf8b::try_launch() after ptxf8::, and launch() calls ptxf8b::verify_pending() after the grid.
//
// THE KERNEL (finegrained-fp8 version 4 as the `kernels` package loads it, snapshot d46ff509, build/torch-cuda/batched.py; Triton 3.8.0 for
// sm_90, MMAv2): S activation rows of K bf16 values (one per routed token-expert pair), E experts of N x K FP8 E4M3 weights with one f32 scale
// per 128 x 128 block, ExpertIds[S] (int64), C = S x N bf16. Program (b, pid_n), grid S x N / 128, takes expert e = ExpertIds[b]; if
// e >= num_experts it returns without storing (the expert-parallel sentinel). Otherwise, for row b and columns 128 pid_n .. + 127, per K
// block of 128 it does what 0046's kernel does per row (BLOCK_SIZE_M is 1: the dot's M is padded to the mma's 16 rows, row 0 is the row):
//     amax  = max.f32 of abs.f32 of the row's 128 values; a_s = div.full.f32(amax, 448)
//     q[k]  = cvt.rn.satfinite.e4m3x2.f32(div.full.f32(a[k], max.f32(a_s, 1e-12)))
//     dot   = tl.dot(q, w): eight mma.sync.m16n8k16.f32.f16.f16.f32 chained from +0 per column, k in kChain's order (per 32 of k the first mma
//             takes k = 0 1 4 5 .. 28 29, the second 2 3 6 7 .. 30 31; MEASURED for this kernel by test_turbo_fp8_batched's order probe, for
//             each of the twelve builds, not assumed from 0046)
//     acc   = fma.rn.f32(mul.f32(a_s, dot), b_s, acc)
// and stores cvt.rn.bf16.f32(acc) to C[b][128 pid_n ..].
//
// SAME BITS AS THE SIMULATOR IN TURBO, for 0046's reasons (turbo's mma f16 is the sequential f32 FMA chain; every E4M3 x E4M3 product is
// exact in f32; div.full, max and the E4M3 encoder are the interpreter's own). Simple mode sums by the device's tensor-core model, so nothing
// here runs in simple mode. The first launches of every key (print, S, N, K, grid) also run in the simulator and the bytes are compared; one
// difference turns the path off for that build.
//
// ANY DOUBT IS THE SIMULATOR'S. A launch is handed back untouched when: the print is not a registered build; a diagnostic is on (0040's list);
// the launch is not plain; the block is not the variant's; the parameters are not the 17 of this specialisation; K is not a multiple of 128;
// an expert id is negative (the kernel would read before B); an activation is NaN or infinite, a weight byte is E4M3's NaN, a block scale is
// not finite, or a result is NaN; two rows of C would overlap (stride_cm under 128 x the grid's columns: the program order would show); an
// index the kernel computes in 32 bits would wrap; a stored row of C overlaps any byte the launch reads (row by row, tensor by tensor: no hull);
// memory is not what load_run / store_run serve. Nothing is written to device memory until the whole launch is computed.
//
// SWITCHES. VGPU_TURBO_FP8_BATCHED=0 off. VGPU_TURBO_FP8_BATCHED_CHECK=<n>|all (default 1; 0 trusts at once, for the unit test).
// VGPU_TURBO_FP8_BATCHED_TRACE=1 tally at exit and each check; =2 also each refusal with its source line. VGPU_TURBO_FP8_BATCHED_DUMP=<dir>
// writes the first 8 checked launches' host and simulator bytes. VGPU_TURBO_FP8_BATCHED_SCALAR=1 takes the scalar path on an AVX-512 host
// (tests). Rows that share an expert are summed together (up to 16 to an item, as 0046's tiles); items (rows of one expert, pid_n) go to the
// interpreter's workers (run_parallel), up to the launch's thread count. The launch's counters are not produced (blocks and warps only).

namespace ptxf8b {

constexpr char kName[] = "w8a8_block_dynamic_fp8_matmul_batched_kernel";

struct Variant {
  uint64_t print;   // ptxk::canonical_print
  uint32_t warps;   // num_warps (the block is 32 * warps threads)
  bool sm120 = false;   // an sm_120a build (patch 0233: ptxf8::item_sm120_*)
};
#include "vgpu/exec/ptx_host_kernels_fp8b_prints.inc"

inline bool off_print(uint64_t print, bool set = false) {
  static std::mutex mu;
  static std::vector<uint64_t> off;
  std::lock_guard<std::mutex> lock(mu);
  if (set) { off.push_back(print); return true; }
  return std::find(off.begin(), off.end(), print) != off.end();
}

struct Tally {
  std::atomic<uint64_t> taken{0}, checked_same{0}, checked_diff{0}, other_build{0}, diagnostics{0}, shape{0}, memory{0}, values{0}, off{0},
      rows{0}, sentinel{0};
  ~Tally() {
    if (const char* v = std::getenv("VGPU_TURBO_FP8_BATCHED_TRACE"); v && *v && *v != '0')
      std::fprintf(stderr,
                   "[vgpu][turbo] fp8 batched: %llu launches taken (%llu rows, %llu sentinel rows skipped), %llu checked the same, %llu checked "
                   "DIFFERENT; left to the simulator: %llu another build, %llu a diagnostic on, %llu shape, %llu memory, %llu values (NaN/inf), "
                   "%llu turned off\n",
                   (unsigned long long)taken.load(), (unsigned long long)rows.load(), (unsigned long long)sentinel.load(),
                   (unsigned long long)checked_same.load(), (unsigned long long)checked_diff.load(), (unsigned long long)other_build.load(),
                   (unsigned long long)diagnostics.load(), (unsigned long long)shape.load(), (unsigned long long)memory.load(),
                   (unsigned long long)values.load(), (unsigned long long)off.load());
  }
};
inline Tally& tally() {
  static Tally t;
  return t;
}
inline bool trace_on() {
  static const bool on = [] { const char* v = std::getenv("VGPU_TURBO_FP8_BATCHED_TRACE"); return v && *v && *v != '0'; }();
  return on;
}
inline bool trace_refusals() {
  static const bool on = [] { const char* v = std::getenv("VGPU_TURBO_FP8_BATCHED_TRACE"); return v && v[0] == '2'; }();
  return on;
}

inline const Variant* variant_of(const ptx::EntryFn& fn) {
  struct Seen { size_t body, params; uint64_t print; };
  static std::mutex mu;
  static std::unordered_map<const void*, Seen> seen;   // (patch 0193)
  uint64_t print;
  {
    std::lock_guard<std::mutex> lock(mu);
    auto it = seen.find(fn.uid.key());
    if (it != seen.end() && it->second.body == fn.body.size() && it->second.params == fn.params.size()) {
      print = it->second.print;
    } else {
      print = ptxk::canonical_print(fn);
      seen[fn.uid.key()] = {fn.body.size(), fn.params.size(), print};
      if (trace_on()) std::fprintf(stderr, "[vgpu][turbo] fp8 batched: %s canonical print 0x%016llx\n", kName, (unsigned long long)print);
    }
  }
  for (const Variant& v : kVariants)
    if (v.print == print) return &v;
  tally().other_build.fetch_add(1, std::memory_order_relaxed);
  return nullptr;
}

inline bool enabled() {
  const char* v = std::getenv("VGPU_TURBO_FP8_BATCHED");
  return !(v && v[0] == '0' && v[1] == '\0');
}
inline uint64_t check_count() {
  const char* v = std::getenv("VGPU_TURBO_FP8_BATCHED_CHECK");
  if (!v || !*v) return 1;
  if (std::strcmp(v, "all") == 0) return ~uint64_t{0};
  return static_cast<uint64_t>(std::strtoull(v, nullptr, 10));
}
inline bool use_avx512() {
#if defined(__x86_64__) && defined(__GNUC__)
  static const bool on = [] {
    const char* v = std::getenv("VGPU_TURBO_FP8_BATCHED_SCALAR");
    if (v && *v && *v != '0') return false;
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512dq");
  }();
  return on;
#else
  return false;
#endif
}

// The launch's arguments: this specialisation has stride_ak, stride_bk, stride_cn, stride_bs_k and stride_eid equal to 1 (Triton drops them
// from the signature), then Triton's two scratch pointers.
struct Args {
  uint64_t A = 0, B = 0, C = 0, Bs = 0, ids = 0;
  int32_t S = 0, N = 0, K = 0, stride_am = 0, stride_be = 0, stride_bn = 0, stride_cm = 0, stride_bs_e = 0, stride_bs_n = 0, num_experts = 0;
};
inline bool read_args(const ptx::EntryFn& fn, const std::vector<std::vector<uint8_t>>& args, Args& a) {
  if (fn.params.size() != 17 || args.size() != 17) return false;
  for (size_t i = 0; i < 17; ++i) {
    const uint32_t want = i < 5 || i >= 15 ? 8u : 4u;
    if (fn.params[i].size != want || args[i].size() != want || fn.params[i].local_mem) return false;
  }
  const auto u64 = [&](size_t i) { uint64_t v; std::memcpy(&v, args[i].data(), 8); return v; };
  const auto s32 = [&](size_t i) { int32_t v; std::memcpy(&v, args[i].data(), 4); return v; };
  a.A = u64(0), a.B = u64(1), a.C = u64(2), a.Bs = u64(3), a.ids = u64(4);
  a.S = s32(5), a.N = s32(6), a.K = s32(7), a.stride_am = s32(8), a.stride_be = s32(9), a.stride_bn = s32(10), a.stride_cm = s32(11);
  a.stride_bs_e = s32(12), a.stride_bs_n = s32(13), a.num_experts = s32(14);
  return true;
}

// Byte ranges [lo, hi), and whether any of `reads` meets any of `writes` (writes sorted and disjoint).
struct Span {
  uint64_t lo, hi;
};
inline bool meets(const std::vector<Span>& writes, const Span& r) {
  if (r.lo >= r.hi) return false;
  auto it = std::upper_bound(writes.begin(), writes.end(), r.lo, [](uint64_t v, const Span& s) { return v < s.lo; });
  if (it != writes.begin() && std::prev(it)->hi > r.lo) return true;   // a write that starts at or before r.lo and reaches past it
  return it != writes.end() && it->lo < r.hi;                          // a write that starts inside r
}

// One item: rows of one expert (up to 16) and one pid_n.
struct Work {
  int64_t expert;
  uint32_t first, count;   // into the launch's row list (rows sorted by expert)
  uint32_t pid_n;
};

struct Pending {
  bool armed = false;
  uint64_t print = 0;
  std::string key;
  std::vector<uint64_t> addr;    // one per (row, pid_n): 256 bytes at C
  std::vector<uint16_t> bytes;   // 128 bf16 per address
};
inline Pending& pending() {
  static thread_local Pending p;
  return p;
}
inline std::mutex& keys_mu() {
  static std::mutex mu;
  return mu;
}
inline std::unordered_map<std::string, uint64_t>& keys() {
  static std::unordered_map<std::string, uint64_t> k;
  return k;
}

inline void dump(const char* dir, uint64_t n, const char* what, const Pending& p, const std::vector<uint16_t>& v) {
  char path[4096];
  std::snprintf(path, sizeof path, "%s/launch%03llu.%s.bin", dir, (unsigned long long)n, what);
  if (std::FILE* f = std::fopen(path, "wb")) {
    std::fwrite(v.data(), 2, v.size(), f);
    std::fclose(f);
  }
  if (what[0] == 'h') {
    std::snprintf(path, sizeof path, "%s/launch%03llu.txt", dir, (unsigned long long)n);
    if (std::FILE* f = std::fopen(path, "w")) {
      std::fprintf(f, "key %s\nsegments %zu (each 128 bf16 at C)\n", p.key.c_str(), p.addr.size());
      std::fclose(f);
    }
  }
}

inline void verify_pending(const MemoryManager& mem) {
  Pending& p = pending();
  if (!p.armed) return;
  p.armed = false;
  std::vector<uint16_t> got(p.bytes.size());
  for (size_t i = 0; i < p.addr.size(); ++i) mem.read(p.addr[i], got.data() + 128 * i, 256);
  uint64_t bad = 0, first = 0;
  for (size_t i = 0; i < got.size(); ++i)
    if (got[i] != p.bytes[i]) {
      if (!bad) first = i;
      ++bad;
    }
  static std::atomic<uint64_t> dumped{0};
  if (const char* dir = std::getenv("VGPU_TURBO_FP8_BATCHED_DUMP"); dir && *dir) {
    const uint64_t n = dumped.fetch_add(1);
    if (n < 8) dump(dir, n, "host", p, p.bytes), dump(dir, n, "sim", p, got);
  }
  if (bad) {
    tally().checked_diff.fetch_add(1, std::memory_order_relaxed);
    off_print(p.print, true);
    std::fprintf(stderr,
                 "[vgpu][turbo] fp8 batched: the host result differs from the simulator's (%llu of %zu values, first at %llu: simulator 0x%04x, "
                 "host 0x%04x) for %s; the host path is off for this kernel build\n",
                 (unsigned long long)bad, got.size(), (unsigned long long)first, got[first], p.bytes[first], p.key.c_str());
  } else {
    tally().checked_same.fetch_add(1, std::memory_order_relaxed);
    if (trace_on()) std::fprintf(stderr, "[vgpu][turbo] fp8 batched: checked, same bytes (%zu values) for %s\n", got.size(), p.key.c_str());
  }
}

inline bool try_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                       const DeviceProfile& profile, const LaunchEnv& env, bool plain, unsigned nthreads, LaunchStats& stats) {
  if (fn.name.size() != sizeof kName - 1 || fn.name != kName) return false;
  pending().armed = false;
  if (!vgpu::simd::turbo::cpu_turbo_enabled() || !enabled()) return false;
  const Variant* var = variant_of(fn);
  if (!var) return false;
  Tally& t = tally();
  if (off_print(var->print)) { t.off.fetch_add(1, std::memory_order_relaxed); return false; }
  if (!plain || ptxkp::diagnostic_on(env, mem) || !vgpu::exec::tc86::turbo_cpu()) { t.diagnostics.fetch_add(1, std::memory_order_relaxed); return false; }
  if (var->sm120 && !ptxf8::sm120_sum_in_force(profile)) { t.diagnostics.fetch_add(1, std::memory_order_relaxed); return false; }   // (patch 0233)
  Args a;
  const auto no = [&](std::atomic<uint64_t>& why, int line = 0) {
    why.fetch_add(1, std::memory_order_relaxed);
    if (trace_refusals())
      std::fprintf(stderr,
                   "[vgpu][turbo] fp8 batched: refused at line %d: print=0x%016llx grid=%ux%ux%u block=%u S=%d N=%d K=%d stride_am=%d stride_be=%d "
                   "stride_bn=%d stride_cm=%d stride_bs_e=%d stride_bs_n=%d E=%d\n",
                   line, (unsigned long long)var->print, eff.grid[0], eff.grid[1], eff.grid[2], eff.block[0], a.S, a.N, a.K, a.stride_am, a.stride_be,
                   a.stride_bn, a.stride_cm, a.stride_bs_e, a.stride_bs_n, a.num_experts);
    return false;
  };
  if (!read_args(fn, args, a)) return no(t.shape, __LINE__);
  if (eff.block != std::array<uint32_t, 3>{32 * var->warps, 1, 1} || eff.grid[2] != 1 || (profile.warp_size && profile.warp_size != 32))
    return no(t.shape, __LINE__);
  if (a.K <= 0 || a.K % 128 || a.num_experts <= 0 || a.stride_bn < a.K || a.stride_am < 0 || a.stride_be < 0 || a.stride_bs_e < 0 || a.stride_bs_n < 0)
    return no(t.shape, __LINE__);
  const uint32_t gx = eff.grid[0], gy = eff.grid[1], KB = static_cast<uint32_t>(a.K) / 128;
  if (!gx || !gy || int64_t{a.stride_cm} < int64_t{gy} * 128) return no(t.shape, __LINE__);   // (rows of C that overlap: the program order would show)
  // The kernel's 32-bit products: batch_id * stride_am, batch_id * stride_cm, (column) * stride_bn + k, pid_n * stride_bs_n.
  if (int64_t{gx - 1} * a.stride_am > INT32_MAX || int64_t{gx - 1} * a.stride_cm + int64_t{gy} * 128 > INT32_MAX ||
      (int64_t{gy} * 128 - 1) * a.stride_bn + 127 > INT32_MAX || int64_t{gy - 1} * a.stride_bs_n > INT32_MAX)
    return no(t.shape, __LINE__);
  if ((a.A & 1) || (a.C & 1) || (a.Bs & 3) || (a.ids & 7)) return no(t.memory, __LINE__);

  // The programs that store: rows b whose expert is local (0 <= e < num_experts); e >= num_experts returns; e < 0 is left to the simulator.
  std::vector<int64_t> ids(gx);
  if (!mem.load_run(a.ids, ids.data(), uint64_t{8} * gx, 8)) return no(t.memory, __LINE__);
  std::vector<uint32_t> rows;   // batch ids that store, sorted by expert (then batch id)
  rows.reserve(gx);
  uint64_t sentinel = 0;
  for (uint32_t b = 0; b < gx; ++b) {
    if (ids[b] < 0) return no(t.shape, __LINE__);
    if (ids[b] >= a.num_experts) { ++sentinel; continue; }
    rows.push_back(b);
  }
  std::stable_sort(rows.begin(), rows.end(), [&](uint32_t x, uint32_t y) { return ids[x] < ids[y]; });
  const uint64_t nrows = rows.size();

  // The overlap test, exact: every stored row of C (sorted, disjoint by stride_cm >= 128 gy) against every range the launch reads.
  const uint64_t ldw = static_cast<uint64_t>(a.stride_bn);
  const uint64_t wspan = (uint64_t{gy} * 128 - 1) * ldw + static_cast<uint64_t>(a.K);
  const uint64_t bsspan = 4 * (uint64_t{gy - 1} * static_cast<uint64_t>(a.stride_bs_n) + KB);
  {
    std::vector<Span> writes;
    writes.reserve(nrows);
    for (uint32_t b : rows) {
      const uint64_t lo = a.C + uint64_t{2} * b * static_cast<uint64_t>(a.stride_cm);
      writes.push_back({lo, lo + uint64_t{256} * gy});
    }
    std::sort(writes.begin(), writes.end(), [](const Span& x, const Span& y) { return x.lo < y.lo; });
    if (meets(writes, {a.ids, a.ids + uint64_t{8} * gx})) return no(t.shape, __LINE__);
    int64_t last = -1;
    for (uint32_t b : rows) {
      const uint64_t alo = a.A + uint64_t{2} * b * static_cast<uint64_t>(a.stride_am);
      if (meets(writes, {alo, alo + uint64_t{2} * static_cast<uint64_t>(a.K)})) return no(t.shape, __LINE__);
      if (ids[b] == last) continue;
      last = ids[b];
      const uint64_t blo = a.B + static_cast<uint64_t>(ids[b]) * static_cast<uint64_t>(a.stride_be);
      if (meets(writes, {blo, blo + wspan})) return no(t.shape, __LINE__);
      const uint64_t slo = a.Bs + 4 * (static_cast<uint64_t>(ids[b]) * static_cast<uint64_t>(a.stride_bs_e));
      if (meets(writes, {slo, slo + bsspan})) return no(t.shape, __LINE__);
    }
  }

  // The rows, quantised per K block as the kernel does (0046's steps and helper: each distinct row once, round 23).
  ptxf8::Quant qu;
  std::vector<uint32_t> qrow;
  {
    std::vector<uint64_t> addr(nrows);
    for (uint64_t ri = 0; ri < nrows; ++ri) addr[ri] = a.A + uint64_t{2} * rows[ri] * static_cast<uint64_t>(a.stride_am);
    if (const int f = ptxf8::quantise_rows(mem, addr, static_cast<uint32_t>(a.K), nthreads, qu, qrow)) return no(f == 2 ? t.values : t.memory, __LINE__);
  }

  // The work: runs of up to 16 rows of one expert, by pid_n.
  std::vector<Work> work;
  for (uint32_t i = 0; i < nrows;) {
    uint32_t j = i + 1;
    while (j < nrows && j - i < 16 && ids[rows[j]] == ids[rows[i]]) ++j;
    for (uint32_t pn = 0; pn < gy; ++pn) work.push_back({ids[rows[i]], i, j - i, pn});
    i = j;
  }
  std::vector<uint32_t> res(nrows * uint64_t{gy} * 128);   // [row index][column]
  std::atomic<uint64_t> next{0};
  std::atomic<int> failed{0};   // 1 memory, 2 values
  const bool avx512 = use_avx512();
  const auto body = [&](unsigned) {
    try {
      std::vector<uint8_t> wbuf;
      std::vector<MemoryManager::ViewPiece> pieces;
      std::vector<float> bs(KB);
      uint32_t rq[16];
      std::vector<uint32_t> out(16 * 128);
      for (;;) {
        const uint64_t wi = next.fetch_add(1, std::memory_order_relaxed);
        if (wi >= work.size() || failed.load(std::memory_order_relaxed)) return;
        const Work& wk = work[wi];
        const uint64_t wlen = 127 * ldw + static_cast<uint64_t>(a.K);
        const uint64_t waddr = a.B + static_cast<uint64_t>(wk.expert) * static_cast<uint64_t>(a.stride_be) + uint64_t{wk.pid_n} * 128 * ldw;
        const uint8_t* w = nullptr;
        pieces.clear();
        if (mem.view_run(waddr, wlen, &pieces) && pieces.size() == 1 && pieces[0].host) {
          w = pieces[0].host;
        } else {
          wbuf.resize(wlen);
          if (!mem.load_run(waddr, wbuf.data(), wlen, 1)) return failed.store(1);
          w = wbuf.data();
        }
        const uint64_t bsaddr =
            a.Bs + 4 * (static_cast<uint64_t>(wk.expert) * static_cast<uint64_t>(a.stride_bs_e) + uint64_t{wk.pid_n} * static_cast<uint64_t>(a.stride_bs_n));
        if (!mem.load_run(bsaddr, bs.data(), uint64_t{4} * KB, 4)) return failed.store(1);
        for (float v : bs)
          if (!std::isfinite(v)) return failed.store(2);
        for (uint32_t r = 0; r < wk.count; ++r) rq[r] = qrow[wk.first + r];
        bool ok;
#if defined(__x86_64__) && defined(__GNUC__)
        if (avx512) ok = (var->sm120 ? ptxf8::item_sm120_avx512 : ptxf8::item_avx512)(w, ldw, bs.data(), qu, rq, wk.count, out.data());
        else
#endif
          ok = (var->sm120 ? ptxf8::item_sm120_scalar : ptxf8::item_scalar)(w, ldw, bs.data(), qu, rq, wk.count, out.data());
        if (!ok) return failed.store(2);
        for (uint32_t r = 0; r < wk.count; ++r)
          std::memcpy(res.data() + (uint64_t{wk.first + r} * gy + wk.pid_n) * 128, out.data() + r * 128, 512);
      }
    } catch (...) {
      failed.store(1);
    }
  };
  (void)avx512;
  const uint64_t macs = nrows * uint64_t{gy} * 128 * static_cast<uint64_t>(a.K);
  const unsigned threads = static_cast<unsigned>(std::min<uint64_t>({nthreads ? nthreads : 1u, work.size(), macs / (1u << 20) + 1}));
  if (threads <= 1) body(0);
  else run_parallel(threads, body);
  if (const int f = failed.load()) return no(f == 2 ? t.values : t.memory, __LINE__);

  std::vector<uint16_t> c16(res.size());
  for (size_t i = 0; i < res.size(); ++i) {
    if ((res[i] & 0x7FFFFFFFu) > 0x7F800000u) return no(t.values, __LINE__);
    c16[i] = ptxf8::to_bf16(res[i]);
  }
  if (const char* flip = std::getenv("VGPU_TURBO_FP8_BATCHED_TEST_FLIP"); flip && *flip == '1' && !c16.empty()) c16[0] ^= 1;   // (tests only)

  char keybuf[160];
  std::snprintf(keybuf, sizeof keybuf, "print=0x%016llx S=%d N=%d K=%d grid=%ux%u", (unsigned long long)var->print, a.S, a.N, a.K, gx, gy);
  bool check;
  {
    std::lock_guard<std::mutex> lock(keys_mu());
    check = keys()[keybuf]++ < check_count();
  }
  if (check) {
    Pending& p = pending();
    p.armed = true, p.print = var->print, p.key = keybuf;
    p.addr.clear();
    p.bytes = std::move(c16);
    for (uint64_t ri = 0; ri < nrows; ++ri)
      for (uint32_t pn = 0; pn < gy; ++pn)
        p.addr.push_back(a.C + uint64_t{2} * (uint64_t{rows[ri]} * static_cast<uint64_t>(a.stride_cm) + uint64_t{pn} * 128));
    return false;
  }
  for (uint64_t ri = 0; ri < nrows; ++ri)
    if (!mem.store_run(a.C + uint64_t{2} * rows[ri] * static_cast<uint64_t>(a.stride_cm), c16.data() + ri * uint64_t{gy} * 128, uint64_t{256} * gy, 2))
      return no(t.memory, __LINE__);   // (stores so far are the values the simulator now stores again)
  stats = LaunchStats{};
  stats.blocks = uint64_t{gx} * gy;
  stats.warps = stats.blocks * var->warps;
  t.taken.fetch_add(1, std::memory_order_relaxed);
  t.rows.fetch_add(nrows, std::memory_order_relaxed);
  t.sentinel.fetch_add(sentinel, std::memory_order_relaxed);
  return true;
}

}  // namespace ptxf8b
