// Turbo (patch 0040, docs/ergo-ptxpre.md): llama.cpp's PREFILL kernels run whole as host code. Included by src/exec/interpreter.cpp
// after ptx_host_kernels.inc (patch 0031, whose float rules, fingerprint, switches and diagnostics list this file uses); launch_grid asks
// ptxkp::try_launch() next to ptxk::try_launch(). Kept apart from 0031's file so that the decode kernels (round 19's llamadec part) and
// these can grow without touching each other.
//
// The kernels (Ollama v0.21.0, cuda_v13 libggml-cuda.so, sm_86 PTX), recognised like 0031's: the mangled name, then an FNV-1a fingerprint
// of the whole body (ptxk::fingerprint) that must be the one of that build. Any other build runs in the interpreter as before.
//
//   mul_mat_q<GGML_TYPE_Q8_0, mmq_x, need_check>            mmq.cuh: the prefill matrix product over Q8_0 weights, "stream-k" partition
//   mul_mat_q_stream_k_fixup<GGML_TYPE_Q8_0, mmq_x, need_check>  the partial sums of the tiles the partition split, added to dst
//   quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4>                quantize.cu: the activations as int8 blocks with one float scale per 32
//
// SAME BITS, mul_mat_q. The kernel's grid is nsm blocks; block b takes the k-block range [b*T/nsm, (b+1)*T/nsm) of the whole product
// (T = tiles * k-blocks per row, cut back to a multiple of 8), which the host code partitions exactly as the kernel does (same integer
// arithmetic), so every output tile is split into the same segments. Per segment and output element (row i, column j) the kernel does,
// for each Q8_0 block kb of the segment in rising order,
//     sum = fma.rn.ftz(mul.ftz(cvt.f32.f16(d_x[i][kb]), cvt.rn.f32.s32(C)), d_y[j][kb], sum),    sum starting at +0,
// where C is the exact integer dot product of the 32 int8 pairs (mma.sync.m16n8k32.s8: exact, no saturation). The host code does the
// same operations on the same operands in the same order (the integer part by any method: it is exact). A segment that reaches the end
// of its tile stores to dst; the last, partial segment of a block stores all 128 x mmq_x sums to the fixup buffer at block*mmq_x*128.
// mul_mat_q_stream_k_fixup then adds, per tile that was split, the earlier blocks' partial sums (sum = +0 + t[b-1] + t[b-2] ..., add.ftz)
// to dst (add.ftz). Every float operation is the IEEE one with the engine's two rules on the bits (ptxk::flush32, ptxk::canon_nan32),
// so no input gives other bits; tests/unit/test_turbo_ptx_prefill.cpp runs each kernel both ways over random shapes and data.
//
// SAME BITS, quantize_mmq_q8_1 (D4). Per 32 values: amax = the max.ftz of abs.ftz over the 32 (in the kernel's order: max over each
// thread's four, then the three butterfly steps; with no NaN among them the result is the plain maximum of the flushed absolute values),
// d_inv = div.approx.ftz(127, amax), q = cvt.rzi.ftz.s32(cvt.rzi(add.rz.ftz(mul.ftz(x, d_inv), copysign(0.5, .)))) stored as a byte, and
// d = rcp.approx.ftz(d_inv). The two approximate operations (the engine's model of the card's unit, which depends on the mode) are NOT
// rewritten: the kernel's own two instructions run in the interpreter over the block maxima (approx_text()), as 0031 does for its gate.
// The rest is exact: q is round-half-away-from-zero of the product (add.rz then truncation equal it for every finite product), a NaN
// product (amax 0 and d_inv infinite) gives 0, and the conversion saturates to int32 before the byte is taken. An input with a NaN or an
// infinity in it keeps the interpreter (max and abs of a NaN are left to it).
//
// NOT REPRODUCED: the launch's counters, as in 0031; the same diagnostics keep the interpreter (diagnostic_on below: 0031's list, except that
// VGPU_MEMO does so only while the result cache can record launches), and the same
// switches apply: VGPU_TURBO_PTX_KERNELS=0 | force | check, VGPU_TURBO_PTX_KERNELS_TRACE=1 (a tally at exit), VGPU_TURBO_PTX_KERNELS_LOG.
// VGPU_TURBO_PTX_PREFILL=0 turns off only this file's kernels (and ptx_host_kernels_elem.inc's), VGPU_TURBO_PTX_PREFILL_ELEM=0 only the latter. Nothing is written until the whole launch is computed; any address
// load_run/store_run will not serve, any index the kernel's 32-bit arithmetic would wrap, two stores to one element, or an output over an
// input hands the launch back to the interpreter untouched.

namespace ptxkp {

using ptxk::add_ftz;
using ptxk::canon_nan32;
using ptxk::flush32;
using ptxk::fma_ftz;
using ptxk::half_to_f32;
using ptxk::mul_ftz;

enum class Kind { None, Mmq, MmqFixup, QuantD4, BinMul, BinAdd, Rms256, Rms1024, Scale, CvtH2F, CvtF2H };

struct Known {
  Kind kind;
  uint32_t mmq_x;
  bool need_check;
  uint64_t print;
};

// Ollama v0.21.0 cuda_v13, sm_86 PTX (scripts/r19/llamapre_fingerprint.cpp). mmq_x 56, 72, 88, 104 and 120 are empty bodies there
// (NO_DEVICE_CODE: not a multiple of the granularity) and are left out.
inline const Known* known(Kind k, uint32_t x, bool nc) {
  static const Known table[] = {
      {Kind::Mmq, 8, false, 0x3d4e990cce41161full},       {Kind::Mmq, 8, true, 0xa0aa39fd87689815ull},
      {Kind::Mmq, 16, false, 0x131d6f61ea9e3be9ull},      {Kind::Mmq, 16, true, 0x0f5229858ebdbd85ull},
      {Kind::Mmq, 24, false, 0xf905bdb11ab6861cull},      {Kind::Mmq, 24, true, 0xae19eb18d25804f3ull},
      {Kind::Mmq, 32, false, 0xc011b10ea3958fefull},      {Kind::Mmq, 32, true, 0x12ee41338d6b657full},
      {Kind::Mmq, 40, false, 0xcec3f3982cb603f2ull},      {Kind::Mmq, 40, true, 0xec3d3e200ab8c5d5ull},
      {Kind::Mmq, 48, false, 0x53d489b7af27f34aull},      {Kind::Mmq, 48, true, 0x5a366d1941c6487full},
      {Kind::Mmq, 64, false, 0x793e59cb59077598ull},      {Kind::Mmq, 64, true, 0x214138ba33db6c51ull},
      {Kind::Mmq, 80, false, 0x4e4338832f62051eull},      {Kind::Mmq, 80, true, 0xb75dd4a3f1e3c1afull},
      {Kind::Mmq, 96, false, 0xc6edb26b2aafc2f4ull},      {Kind::Mmq, 96, true, 0xd1c044d3748157edull},
      {Kind::Mmq, 112, false, 0xadf18670c506cd12ull},     {Kind::Mmq, 112, true, 0xda950d6f4e56619dull},
      {Kind::Mmq, 128, false, 0x622e3467d0e54160ull},     {Kind::Mmq, 128, true, 0xe2f4c2046a5f324eull},
      {Kind::MmqFixup, 8, false, 0x2571218c01b4bea9ull},  {Kind::MmqFixup, 8, true, 0xaeb021b771a7deb6ull},
      {Kind::MmqFixup, 16, false, 0x833ff17f251747d6ull}, {Kind::MmqFixup, 16, true, 0xe7f97f9e0112315cull},
      {Kind::MmqFixup, 24, false, 0x8fd929c8b9b9e7aeull}, {Kind::MmqFixup, 24, true, 0x946d8de12b3c92d3ull},
      {Kind::MmqFixup, 32, false, 0x4d2c3da164d45117ull}, {Kind::MmqFixup, 32, true, 0xf9605135f1263706ull},
      {Kind::MmqFixup, 40, false, 0x961facf598f883caull}, {Kind::MmqFixup, 40, true, 0x3a1b1568b345346full},
      {Kind::MmqFixup, 48, false, 0xa0cbb6d666a9c7b7ull}, {Kind::MmqFixup, 48, true, 0x7c101b80195e5705ull},
      {Kind::MmqFixup, 64, false, 0x32eed5f283d42ab8ull}, {Kind::MmqFixup, 64, true, 0xe6d167acddc89d15ull},
      {Kind::MmqFixup, 80, false, 0x074ae8e6375b8daaull}, {Kind::MmqFixup, 80, true, 0x4c873f8ae9fd165bull},
      {Kind::MmqFixup, 96, false, 0xb0ce270130558d94ull}, {Kind::MmqFixup, 96, true, 0x4900498d39cc08f2ull},
      {Kind::MmqFixup, 112, false, 0x6f2e4d98faa973daull}, {Kind::MmqFixup, 112, true, 0x14302df5bb2bbcf3ull},
      {Kind::MmqFixup, 128, false, 0x8b5093e9147ae975ull}, {Kind::MmqFixup, 128, true, 0x03a8bb1a74c2f011ull},
      {Kind::QuantD4, 0, false, 0xfa0fb3a97b31aeb1ull},
      {Kind::BinMul, 0, false, 0x3ce27d8ee46c9887ull},           {Kind::BinAdd, 0, false, 0x7a0d7a01ad29c59cull},
      {Kind::Rms256, 0, false, 0x55e852525dec5c1eull},           {Kind::Rms1024, 0, false, 0xaeabac1cbb4465a8ull},
      {Kind::Scale, 0, false, 0x79e01a52ab00e2a8ull},             {Kind::CvtH2F, 0, false, 0x9a8d6a024e573bc0ull},
      {Kind::CvtF2H, 0, false, 0xa3cdf98e9ad62b36ull},
  };
  for (const Known& e : table)
    if (e.kind == k && e.mmq_x == x && e.need_check == nc) return &e;
  return nullptr;
}

constexpr char kMmqHead[] = "_Z9mul_mat_qIL9ggml_type8ELi";
constexpr char kMmqTail[] = "EEvPKcPKiS4_S4_PfS5_iiiiiiiiiiiiiiiii";
constexpr char kFixHead[] = "_Z24mul_mat_q_stream_k_fixupIL9ggml_type8ELi";
constexpr char kFixTail[] = "EEvPKiS2_PfPKfiiiiiiiii";
constexpr char kQuantD4[] = "_Z17quantize_mmq_q8_1IL18mmq_q8_1_ds_layout0EEvPKfPKiPvlllllii";

// "<head><mmq_x>ELb<0|1><tail>": mmq_x and need_check, or false.
inline bool parse_variant(const std::string& n, const char* head, size_t hl, const char* tail, size_t tl, uint32_t& x, bool& nc) {
  if (n.size() < hl + tl + 5 || n.compare(0, hl, head) != 0 || n.compare(n.size() - tl, tl, tail) != 0) return false;
  size_t p = hl;
  x = 0;
  while (p < n.size() && n[p] >= '0' && n[p] <= '9' && x < 1000) x = x * 10 + static_cast<uint32_t>(n[p++] - '0');
  if (n.compare(p, 3, "ELb") != 0 || p + 4 + tl != n.size()) return false;
  if (n[p + 3] != '0' && n[p + 3] != '1') return false;
  nc = n[p + 3] == '1';
  return true;
}

struct Tally {
  std::atomic<uint64_t> mmq{0}, fixup{0}, quant{0}, elem{0}, other_build{0}, diagnostics{0}, shape{0}, memory{0}, segments{0};
  ~Tally() {
    if (const char* v = std::getenv("VGPU_TURBO_PTX_KERNELS_TRACE"); v && *v && *v != '0')
      std::fprintf(stderr,
                   "[vgpu][turbo] ptx prefill kernels: taken %llu mul_mat_q (%llu segments), %llu stream-k fixups, %llu quantize_mmq, %llu element-wise; left to "
                   "the interpreter: %llu another build, %llu a diagnostic on, %llu shape, %llu memory\n",
                   static_cast<unsigned long long>(mmq.load()), static_cast<unsigned long long>(segments.load()),
                   static_cast<unsigned long long>(fixup.load()), static_cast<unsigned long long>(quant.load()), static_cast<unsigned long long>(elem.load()),
                   static_cast<unsigned long long>(other_build.load()), static_cast<unsigned long long>(diagnostics.load()),
                   static_cast<unsigned long long>(shape.load()), static_cast<unsigned long long>(memory.load()));
  }
};
inline Tally& tally() {
  static Tally t;
  return t;
}

inline const char* kind_name(Kind k) {
  switch (k) {
    case Kind::Mmq: return "mmq_q8_0";
    case Kind::MmqFixup: return "mmq_q8_0_fixup";
    case Kind::QuantD4: return "quantize_mmq_q8_1_d4";
    case Kind::BinMul: return "bin_bcast_mul";
    case Kind::BinAdd: return "bin_bcast_add";
    case Kind::Rms256: return "rms_norm_256";
    case Kind::Rms1024: return "rms_norm_1024";
    case Kind::Scale: return "scale_f32";
    case Kind::CvtH2F: return "convert_f16_f32";
    case Kind::CvtF2H: return "convert_f32_f16";
    default: return "?";
  }
}

// One line per launch of a known kernel, into 0031's log (VGPU_TURBO_PTX_KERNELS_LOG).
inline void log_line(const char* what, Kind k, uint32_t mmq_x, bool nc, const char* detail = "") {
  static const char* const path = std::getenv("VGPU_TURBO_PTX_KERNELS_LOG");
  if (!path || !*path) return;
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  if (std::FILE* f = std::fopen(path, "a")) {
    std::fprintf(f, "%s %s mmq_x=%u need_check=%d%s\n", what, kind_name(k), mmq_x, nc ? 1 : 0, detail);
    std::fclose(f);
  }
}

// check mode: what the host code computed, as runs of words, for the launch the interpreter is about to run.
struct Pending {
  bool armed = false;
  Kind kind = Kind::None;
  uint32_t mmq_x = 0;
  bool nc = false;
  std::vector<std::pair<uint64_t, std::vector<uint32_t>>> runs;   // 32-bit words
  std::vector<std::pair<uint64_t, std::vector<uint8_t>>> bytes;     // byte runs
};
inline Pending& pending() {
  static thread_local Pending p;
  return p;
}
inline std::atomic<uint64_t>& check_mismatches() {
  static std::atomic<uint64_t> n{0};
  return n;
}
inline void verify_pending(const MemoryManager& mem) {
  Pending& p = pending();
  if (!p.armed) return;
  p.armed = false;
  uint64_t bad = 0, total = 0;
  for (const auto& [addr, w] : p.runs) {
    std::vector<uint32_t> got(w.size());
    mem.read(addr, got.data(), 4 * w.size());
    for (size_t i = 0; i < w.size(); ++i, ++total)
      if (got[i] != w[i] && ++bad && check_mismatches().fetch_add(1) < 8)
        std::fprintf(stderr, "[vgpu][turbo] ptx prefill CHECK: %s at 0x%llx: interpreter 0x%08x, host 0x%08x\n", kind_name(p.kind),
                     static_cast<unsigned long long>(addr + 4 * i), got[i], w[i]);
  }
  for (const auto& [addr, w] : p.bytes) {
    std::vector<uint8_t> got(w.size());
    mem.read(addr, got.data(), w.size());
    for (size_t i = 0; i < w.size(); ++i, ++total)
      if (got[i] != w[i] && ++bad && check_mismatches().fetch_add(1) < 8)
        std::fprintf(stderr, "[vgpu][turbo] ptx prefill CHECK: %s at 0x%llx: interpreter 0x%02x, host 0x%02x\n", kind_name(p.kind),
                     static_cast<unsigned long long>(addr + i), got[i], w[i]);
  }
  char detail[96];
  std::snprintf(detail, sizeof detail, " words=%llu differing=%llu", static_cast<unsigned long long>(total), static_cast<unsigned long long>(bad));
  log_line(bad ? "CHECK-DIFFERENT" : "check-same", p.kind, p.mmq_x, p.nc, detail);
  p.runs.clear();
  p.bytes.clear();
}

// A run one allocation does not hold whole (llama.cpp's pool maps its physical buffers side by side in one address range, so a buffer
// can cross from one to the next) is split in halves until each piece is served, as the kernel's own loads and stores, one word at a time,
// are. A piece no allocation serves fails the run. (The kernels also load mmq_x ids past the id table's end in the last tiles.)
inline bool load_split(const MemoryManager& mem, uint64_t addr, void* dst, uint64_t len, uint32_t unit) {
  if (mem.load_run(addr, dst, len, unit)) return true;
  if (len <= unit) return false;
  const uint64_t h = len / unit / 2 * unit;
  return load_split(mem, addr, dst, h, unit) && load_split(mem, addr + h, static_cast<uint8_t*>(dst) + h, len - h, unit);
}
// Stores: every piece is first checked with a load, so a run is stored whole or not at all.
inline bool store_split(MemoryManager& mem, uint64_t addr, const void* src, uint64_t len, uint32_t unit) {
  if (mem.store_run(addr, src, len, unit)) return true;
  std::vector<uint8_t> probe(len);
  if (!load_split(mem, addr, probe.data(), len, unit)) return false;
  const auto put = [&](auto&& self, uint64_t off, uint64_t n) -> bool {
    if (mem.store_run(addr + off, static_cast<const uint8_t*>(src) + off, n, unit)) return true;
    if (n <= unit) return false;
    const uint64_t h = n / unit / 2 * unit;
    return self(self, off, h) && self(self, off + h, n - h);
  };
  return put(put, 0, len);
}

// 0031's diagnostics, with one difference: the launch-level result cache (VGPU_MEMO, which the vgpu-enterprise wrapper sets in both
// modes) keeps the interpreter only while it can record launches. On memory it cannot track (virtual-memory reservations and
// mappings, which llama.cpp's pool uses, handles, shared or peer memory: MemoryManager::memo_untrackable) it refuses every launch
// and stores nothing, so no entry can carry a taken launch's missing counters into a later run.
inline bool diagnostic_on(const LaunchEnv& env, const MemoryManager& mem) {
  const auto set = [](const char* v) { return v && *v && !(v[0] == '0' && v[1] == '\0'); };
  static const char* const names[] = {"VGPU_COUNTERS", "VGPU_COUNTERS_FILE", "VGPU_KERNEL_DIGEST", "VGPU_KERNEL_DIGEST_DUMP",
                                      "VGPU_HOSTGPU_CAPTURE", "VGPU_SASS_TRACE"};
  for (const char* n : names)
    if (set(std::getenv(n))) return true;
  if (set(std::getenv("VGPU_MEMO")) && !mem.memo_untrackable()) return true;
  return set(env.trace) || set(env.strict) || set(env.race) || set(env.max_steps) || set(env.fail_alloc) || set(env.fail_launch) ||
         set(env.fail_memcpy) || set(env.lockstep);
}

// ---- mul_mat_q<Q8_0>: arguments and the stream-k partition ---------------------------------------------------------------------------

struct MmqArgs {
  uint64_t x = 0, y = 0, ids = 0, eb = 0, dst = 0, fix = 0;
  int32_t ncols_x = 0, nrows_x = 0, ncols_dst = 0, stride_row_x = 0, ncols_y = 0, stride_col_dst = 0, channel_ratio = 0, nchannels_y = 0,
          stride_channel_x = 0, stride_channel_y = 0, stride_channel_dst = 0, sample_ratio = 0, nsamples_y = 0, stride_sample_x = 0,
          stride_sample_y = 0, stride_sample_dst = 0, ncols_max = 0;
};

inline bool read_mmq_args(const ptx::EntryFn& fn, const std::vector<std::vector<uint8_t>>& args, MmqArgs& a) {
  if (fn.params.size() != 23 || args.size() != 23) return false;
  for (size_t i = 0; i < 23; ++i) {
    const uint32_t want = i < 6 ? 8 : 4;
    if (fn.params[i].size != want || args[i].size() != want || fn.params[i].local_mem) return false;
  }
  uint64_t* p64[6] = {&a.x, &a.y, &a.ids, &a.eb, &a.dst, &a.fix};
  for (int i = 0; i < 6; ++i) std::memcpy(p64[i], args[i].data(), 8);
  int32_t* p32[17] = {&a.ncols_x, &a.nrows_x, &a.ncols_dst, &a.stride_row_x, &a.ncols_y, &a.stride_col_dst, &a.channel_ratio,
                      &a.nchannels_y, &a.stride_channel_x, &a.stride_channel_y, &a.stride_channel_dst, &a.sample_ratio, &a.nsamples_y,
                      &a.stride_sample_x, &a.stride_sample_y, &a.stride_sample_dst, &a.ncols_max};
  for (int i = 0; i < 17; ++i) std::memcpy(p32[i], args[6 + i].data(), 4);
  return true;
}

constexpr int64_t kMmqY = 128, kBlocksPerIter = 8, kQ80 = 34, kYBlock = 144;   // rows per tile, k-blocks per pass, bytes of a block_q8_0 / block_q8_1_mmq
inline bool fits32(int64_t v) { return v >= INT32_MIN && v <= INT32_MAX; }

// One segment: a block's k-range of one output tile.
struct Seg {
  int32_t it = 0, wt = 0, zt = 0, jt = 0, kb_s = 0, kb_e = 0, col_low = 0, col_diff = 0;
  uint32_t bidx = 0;
  bool fixup = false;
  // need_check and rows past the matrix: the kernel stores the rows it clamps into the last row's place, so the tile's rows past i_max
  // keep what the block's shared memory held (zero in a fresh block, else the row the block's last pass of an earlier tile put there).
  // stale[r - (i_max + 1)]: the x block index of that pass's first block for row r, or -1 for zero.
  std::vector<int64_t> stale;
};

// The tiles' and blocks' shape, shared by mul_mat_q and its fixup kernel.
struct Grid {
  int64_t ntx = 0, nty = 0, bpn = 0, T = 0, G = 0;
  int64_t kbc_of(int64_t b) const {   // (int64_t) b *nsamples_y*nchannels_y*ntx*nty*blocks_per_ne00 / gridDim.x, cut back to a pass
    int64_t k = b * T / G;
    return k - (k % bpn) % kBlocksPerIter;
  }
};

// The kernel's partition, as its code walks it. False: a shape this does not reproduce (the interpreter's).
inline bool partition(const MmqArgs& a, uint32_t mmq_x, uint32_t G, const MemoryManager& mem, Grid& g, std::vector<Seg>& segs, bool& mem_fail) {
  if (a.ncols_x <= 0 || a.ncols_x % 256 || a.nrows_x <= 0 || a.ncols_max <= 0 || a.nchannels_y <= 0 || a.nsamples_y <= 0 ||
      a.channel_ratio <= 0 || a.sample_ratio <= 0 || a.ncols_y < 0 || a.stride_row_x < 0 || G == 0)
    return false;
  g.ntx = (int64_t{a.ncols_max} + mmq_x - 1) / mmq_x;
  g.nty = (int64_t{a.nrows_x} + kMmqY - 1) / kMmqY;
  g.bpn = a.ncols_x / 32;
  g.G = G;
  g.T = int64_t{a.nsamples_y} * a.nchannels_y * g.ntx * g.nty * g.bpn;
  if (!fits32(g.ntx + mmq_x) || g.T > INT32_MAX) return false;   // (`int tmp = kbc` in the kernel; the products below stay in int)
  const int64_t per_it = int64_t{a.nsamples_y} * a.nchannels_y * g.ntx * g.bpn, per_wt = int64_t{a.nchannels_y} * g.ntx * g.bpn,
                per_zt = g.ntx * g.bpn;
  std::vector<int32_t> bounds;
  if (a.ids) {
    bounds.resize(static_cast<size_t>(a.nchannels_y) + 1);
    if (!load_split(mem, a.eb, bounds.data(), 4 * bounds.size(), 4)) return mem_fail = true, false;
  }
  for (uint32_t b = 0; b < G; ++b) {
    int64_t kbc = g.kbc_of(b), kbc_stop = g.kbc_of(int64_t{b} + 1);
    int64_t kb0_start = kbc % g.bpn, kb0_stop = std::min<int64_t>(g.bpn, kb0_start + kbc_stop - kbc);
    const auto tile = [&](int64_t k, bool fixup) -> int {   // 1: a segment, 0: a skipped tile (ids), -1: shape not taken
      int64_t tmp = k;
      Seg s;
      s.it = static_cast<int32_t>(tmp / per_it), tmp -= s.it * per_it;
      s.wt = static_cast<int32_t>(tmp / per_wt), tmp -= s.wt * per_wt;
      s.zt = static_cast<int32_t>(tmp / per_zt), tmp -= s.zt * per_zt;
      s.jt = static_cast<int32_t>(tmp / g.bpn);
      s.col_low = 0;
      s.col_diff = a.ncols_dst;
      if (a.ids) {
        s.col_low = bounds[s.zt];
        s.col_diff = bounds[s.zt + 1] - bounds[s.zt];
        if (int64_t{s.jt} * mmq_x >= s.col_diff) return 0;
      }
      s.kb_s = static_cast<int32_t>(kb0_start), s.kb_e = static_cast<int32_t>(kb0_stop), s.bidx = b, s.fixup = fixup;
      if (s.kb_s % kBlocksPerIter || s.kb_e % kBlocksPerIter || s.kb_s >= s.kb_e) return -1;
      segs.push_back(s);
      return 1;
    };
    while (kbc < kbc_stop && kb0_stop == g.bpn) {
      if (tile(kbc, false) < 0) return false;
      kbc += g.bpn;
      kbc -= kbc % g.bpn;
      kb0_start = 0;
      kb0_stop = std::min<int64_t>(g.bpn, kbc_stop - kbc);
    }
    if (kbc >= kbc_stop) continue;
    if (tile(kbc, true) < 0) return false;
  }
  return true;
}

// ---- the products --------------------------------------------------------------------------------------------------------------------

// A segment's operands, packed for the inner loop. Columns in groups of 16 (the last group padded with zero columns, whose sums are
// dropped): for k-block kb and quant word q (bytes 4q .. 4q+3 of the 32), yq[((g*nb + kb)*8 + q)*16 + c] is column 16g+c's word,
// ycorr = 128 * the sum of the column's 32 quants (the host product is taken with x + 128, unsigned), ydb = d_y, flushed (fma.ftz reads
// it flushed). Rows: xu[(r*nb + kb)*8 + q] = row r's quant word with each byte + 128, xd[r*nb + kb] = cvt.f32.f16 of the block's d.
struct Packed {
  uint32_t nb = 0, ng = 0;
  std::vector<uint32_t> yq, xu, xd;
  std::vector<int32_t> ycorr;
  std::vector<uint32_t> ydb;
};

inline void seg_scalar(const Packed& p, uint32_t r0, uint32_t nr, uint32_t g, uint32_t* out /* [16][nr] */) {
  for (uint32_t r = r0; r < r0 + nr; ++r)
    for (uint32_t c = 0; c < 16; ++c) {
      uint32_t s = 0;
      for (uint32_t kb = 0; kb < p.nb; ++kb) {
        int32_t dot = 0;
        for (uint32_t q = 0; q < 8; ++q) {
          const uint32_t xw = p.xu[(size_t{r} * p.nb + kb) * 8 + q], yw = p.yq[((size_t{g} * p.nb + kb) * 8 + q) * 16 + c];
          for (int b = 0; b < 4; ++b)
            dot += static_cast<int32_t>((xw >> (8 * b)) & 0xFF) * static_cast<int32_t>(static_cast<int8_t>(yw >> (8 * b)));
        }
        dot -= p.ycorr[(size_t{g} * p.nb + kb) * 16 + c];
        const uint32_t m = mul_ftz(p.xd[size_t{r} * p.nb + kb], std::bit_cast<uint32_t>(static_cast<float>(dot)));
        s = fma_ftz(m, p.ydb[(size_t{g} * p.nb + kb) * 16 + c], s);
      }
      out[size_t{c} * nr + (r - r0)] = s;
    }
}

#if defined(__x86_64__) && defined(__GNUC__)
#define VGPU_PTXKP_512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
// The engine's rules on 16 results: a NaN is 0x7FFFFFFF, a subnormal the zero of its sign.
VGPU_PTXKP_512 inline __m512 ptxkp_fix512(__m512 r) {
  const __mmask16 nan = _mm512_cmp_ps_mask(r, r, _CMP_UNORD_Q);
  __m512i ri = _mm512_mask_mov_epi32(_mm512_castps_si512(r), nan, _mm512_set1_epi32(0x7FFFFFFF));
  const __mmask16 tiny = _mm512_testn_epi32_mask(ri, _mm512_set1_epi32(0x7F800000));
  ri = _mm512_mask_and_epi32(ri, tiny, ri, _mm512_set1_epi32(static_cast<int>(0x80000000u)));
  return _mm512_castsi512_ps(ri);
}
// Rows r0 .. r0+3 (all four exist) against column group g: 16 columns per row, the kernel's sum order per element.
VGPU_PTXKP_512 inline void seg_avx512_4(const Packed& p, uint32_t r0, uint32_t g, uint32_t* out /* [16][4] */) {
  __m512 s[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
  const uint32_t* xu[4];
  const float* xd[4];
  for (int r = 0; r < 4; ++r) {
    xu[r] = p.xu.data() + size_t{r0 + r} * p.nb * 8;
    xd[r] = reinterpret_cast<const float*>(p.xd.data()) + size_t{r0 + r} * p.nb;
  }
  const uint32_t* yq = p.yq.data() + size_t{g} * p.nb * 8 * 16;
  const int32_t* yc = p.ycorr.data() + size_t{g} * p.nb * 16;
  const float* ydb = reinterpret_cast<const float*>(p.ydb.data()) + size_t{g} * p.nb * 16;
  for (uint32_t kb = 0; kb < p.nb; ++kb) {
    __m512i acc[4] = {_mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512()};
    for (uint32_t q = 0; q < 8; ++q) {
      const __m512i yv = _mm512_loadu_si512(yq + (size_t{kb} * 8 + q) * 16);
      for (int r = 0; r < 4; ++r)
        acc[r] = _mm512_dpbusd_epi32(acc[r], _mm512_set1_epi32(static_cast<int>(xu[r][size_t{kb} * 8 + q])), yv);
    }
    const __m512i corr = _mm512_loadu_si512(yc + size_t{kb} * 16);
    const __m512 db = _mm512_loadu_ps(ydb + size_t{kb} * 16);
    for (int r = 0; r < 4; ++r) {
      const __m512 c = _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r], corr));
      const __m512 m = ptxkp_fix512(_mm512_mul_ps(_mm512_set1_ps(xd[r][kb]), c));
      s[r] = ptxkp_fix512(_mm512_fmadd_ps(m, db, s[r]));
    }
  }
  // out[c * 4 + r]
  alignas(64) uint32_t tmp[4][16];
  for (int r = 0; r < 4; ++r) _mm512_store_si512(tmp[r], _mm512_castps_si512(s[r]));
  for (int c = 0; c < 16; ++c)
    for (int r = 0; r < 4; ++r) out[c * 4 + r] = tmp[r][c];
}
#undef VGPU_PTXKP_512
#endif

inline bool use_avx512() {
#if defined(__x86_64__) && defined(__GNUC__)
  static const bool on = [] {
    if (const char* v = std::getenv("VGPU_TURBO_PTX_KERNELS_SCALAR"); v && *v && *v != '0') return false;
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512vnni");
  }();
  return on;
#else
  return false;
#endif
}

// The 128 x mmq_x sums of one segment, out[j * 128 + i].
inline void seg_compute(const Packed& p, uint32_t mmq_x, uint32_t* out) {
  uint32_t buf[16 * 4];
  for (uint32_t g = 0; g < p.ng; ++g)
    for (uint32_t r0 = 0; r0 < kMmqY; r0 += 4) {
#if defined(__x86_64__) && defined(__GNUC__)
      if (use_avx512()) seg_avx512_4(p, r0, g, buf);
      else
#endif
        seg_scalar(p, r0, 4, g, buf);
      for (uint32_t c = 0; c < 16 && 16 * g + c < mmq_x; ++c)
        for (uint32_t r = 0; r < 4; ++r) out[size_t{16 * g + c} * kMmqY + r0 + r] = buf[c * 4 + r];
    }
}

// Where one segment reads and stores, from the kernel's index arithmetic (32-bit, as written there; a wrap is refused).
struct SegAddr {
  int64_t offset_x = 0, offset_y = 0, offset_dst = 0, i_max = 0, j_max = 0;
};
inline bool seg_addr(const MmqArgs& a, uint32_t mmq_x, const Seg& s, SegAddr& o) {
  const int64_t y_ch = a.ids ? 0 : int64_t{s.wt} * a.stride_sample_y + int64_t{s.zt} * a.stride_channel_y;
  const int64_t dst_ch = a.ids ? 0 : int64_t{s.wt} * a.stride_sample_dst + int64_t{s.zt} * a.stride_channel_dst + int64_t{s.jt} * mmq_x * a.stride_col_dst;
  o.offset_y = y_ch + (int64_t{s.col_low} + int64_t{s.jt} * mmq_x) * 36;
  o.offset_dst = dst_ch + int64_t{s.it} * kMmqY;
  o.i_max = int64_t{a.nrows_x} - int64_t{s.it} * kMmqY - 1;
  o.j_max = int64_t{s.col_diff} - int64_t{s.jt} * mmq_x - 1;
  o.offset_x = int64_t{s.wt / a.sample_ratio} * a.stride_sample_x + int64_t{s.zt / a.channel_ratio} * a.stride_channel_x +
               int64_t{s.it} * kMmqY * a.stride_row_x;
  return fits32(y_ch) && fits32(dst_ch) && fits32(o.offset_y) && fits32(o.offset_dst) && fits32(o.offset_x) && o.offset_x >= 0 &&
         o.offset_y >= 0 && fits32(o.offset_x + s.kb_e) && fits32(int64_t{kMmqY - 1} * a.stride_row_x);
}

struct Range {
  uint64_t lo = ~uint64_t{0}, hi = 0;
  void add(uint64_t a, uint64_t len) {
    if (!len) return;
    lo = std::min(lo, a);
    hi = std::max(hi, a + len);
  }
  bool overlaps(const Range& o) const { return lo < hi && o.lo < o.hi && lo < o.hi && o.lo < hi; }
};

inline bool mmq_launch(const ptx::EntryFn& fn, uint32_t mmq_x, bool nc, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args,
                       MemoryManager& mem, const DeviceProfile& profile, unsigned nthreads, bool check, LaunchStats& stats) {
  Tally& t = tally();
  const auto no = [&](std::atomic<uint64_t>& why, const char* what) {
    why.fetch_add(1, std::memory_order_relaxed);
    log_line(what, Kind::Mmq, mmq_x, nc);
    return false;
  };
  MmqArgs a;
  if (!read_mmq_args(fn, args, a)) return no(t.shape, "interpreter-shape");
  if (eff.block != std::array<uint32_t, 3>{32, 8, 1} || eff.grid[1] != 1 || eff.grid[2] != 1 || (profile.warp_size && profile.warp_size != 32))
    return no(t.shape, "interpreter-shape");
  const uint32_t G = eff.grid[0];
  Grid g;
  std::vector<Seg> segs;
  bool mem_fail = false;
  if (!partition(a, mmq_x, G, mem, g, segs, mem_fail)) return mem_fail ? no(t.memory, "interpreter-memory") : no(t.shape, "interpreter-shape");
  if ((a.x & 1) || (a.y & 3) || (a.dst & 3) || (a.fix & 3) || (a.ids & 3) || (a.eb & 3)) return no(t.memory, "interpreter-memory");

  // Addresses, ids and the store targets of every segment.
  const size_t nseg = segs.size();
  std::vector<SegAddr> addr(nseg);
  std::vector<std::vector<int32_t>> ids(nseg);
  Range r_x, r_y, r_ids, r_eb, r_dst, r_fix;
  if (a.ids) r_eb.add(a.eb, 4 * (uint64_t(a.nchannels_y) + 1));
  std::vector<std::pair<int64_t, int64_t>> used;   // (ids: the dst elements each stored column covers, which must not meet)
  for (size_t si = 0; si < nseg; ++si) {
    const Seg& s = segs[si];
    SegAddr& o = addr[si];
    if (!seg_addr(a, mmq_x, s, o)) return no(t.shape, "interpreter-shape");
    // x: rows (clamped to i_max when need_check), blocks kb_s .. kb_e.
    const int64_t rows_hi = nc ? std::min<int64_t>(kMmqY - 1, std::max<int64_t>(o.i_max, 0)) : kMmqY - 1;
    if (nc && o.i_max < 0) return no(t.shape, "interpreter-shape");
    r_x.add(a.x + uint64_t(kQ80) * uint64_t(o.offset_x + s.kb_s), uint64_t(kQ80) * uint64_t(rows_hi * a.stride_row_x + (s.kb_e - s.kb_s)));
    for (int64_t c = s.kb_s / 4; c < s.kb_e / 4; ++c)
      r_y.add(a.y + 4 * uint64_t(o.offset_y + 36 * c * int64_t{a.ncols_y}), uint64_t(kYBlock) * mmq_x);
    if (s.fixup) {
      r_fix.add(a.fix + 4 * uint64_t{s.bidx} * mmq_x * kMmqY, 4 * uint64_t{mmq_x} * kMmqY);
      continue;
    }
    if (a.ids) {
      ids[si].resize(mmq_x);
      const int64_t first = int64_t{s.col_low} + int64_t{s.jt} * mmq_x;
      if (!fits32(first) || first < 0 || !load_split(mem, a.ids + 4 * uint64_t(first), ids[si].data(), 4 * uint64_t{mmq_x}, 4))
        return no(t.memory, "interpreter-memory");
      r_ids.add(a.ids + 4 * uint64_t(first), 4 * uint64_t{mmq_x});
    }
    const int64_t jn = std::min<int64_t>(mmq_x - 1, o.j_max), in = nc ? std::min<int64_t>(kMmqY - 1, o.i_max) : kMmqY - 1;
    for (int64_t j = 0; j <= jn; ++j) {
      const int64_t col = a.ids ? ids[si][j] : j;
      const int64_t e = col * a.stride_col_dst;   // ids_dst[j]*stride + i, in int
      if (!fits32(e) || !fits32(e + in)) return no(t.shape, "interpreter-shape");
      const int64_t first = o.offset_dst + e;
      if (first < 0) return no(t.shape, "interpreter-shape");
      r_dst.add(a.dst + 4 * uint64_t(first), 4 * uint64_t(in + 1));
      if (a.ids) used.emplace_back(first, first + in + 1);
    }
  }
  // Two stores to one element would make the block order visible: dst columns (stride_col_dst apart, at most 128 rows a tile) must not
  // meet, and (without ids) channels and samples must not either.
  {
    const int64_t R = nc ? a.nrows_x : g.nty * kMmqY, scd = a.stride_col_dst;
    if (a.ids) {   // (one column id in two row tiles is two stores to different rows)
      std::sort(used.begin(), used.end());
      for (size_t i = 1; i < used.size(); ++i)
        if (used[i].first < used[i - 1].second) return no(t.shape, "interpreter-shape");
    } else {
      const int64_t span_cols = (int64_t{a.ncols_dst} - 1) * scd + R;
      if ((a.ncols_dst > 1 && scd < R) || (a.nchannels_y > 1 && a.stride_channel_dst < span_cols) ||
          (a.nsamples_y > 1 && a.stride_sample_dst < (int64_t{a.nchannels_y} - 1) * a.stride_channel_dst + span_cols))
        return no(t.shape, "interpreter-shape");
    }
  }
  for (const Range* in : {&r_x, &r_y, &r_ids, &r_eb})
    if (r_dst.overlaps(*in) || r_fix.overlaps(*in)) return no(t.shape, "interpreter-shape");
  if (r_dst.overlaps(r_fix)) return no(t.shape, "interpreter-shape");
  // The shared x tile of each block, row by row, as the block's passes leave it (need_check only: otherwise every pass writes every row).
  if (nc) {
    std::vector<int64_t> state(kMmqY, -1);
    uint32_t block = ~0u;
    for (size_t si = 0; si < nseg; ++si) {
      Seg& s = segs[si];
      const SegAddr& o = addr[si];
      if (s.bidx != block) block = s.bidx, std::fill(state.begin(), state.end(), -1);
      if (o.i_max < kMmqY - 1) s.stale.assign(state.begin() + (o.i_max + 1), state.end());
      for (int64_t r = 0; r <= std::min<int64_t>(kMmqY - 1, o.i_max); ++r) state[r] = o.offset_x + s.kb_e - kBlocksPerIter + r * a.stride_row_x;
    }
  }

  // The sums of every segment.
  std::vector<std::vector<uint32_t>> res(nseg);
  std::atomic<size_t> next{0};
  std::atomic<bool> failed{false};
  const uint64_t work = uint64_t{mmq_x} * kMmqY * uint64_t(g.bpn) * nseg / 4;
  const unsigned threads = static_cast<unsigned>(std::min<uint64_t>({nthreads ? nthreads : 1u, nseg, work / 65536 + 1}));
  const auto body = [&](unsigned) {
    try {
      Packed p;
      std::vector<uint8_t> ybuf, xbuf;
      for (;;) {
        const size_t si = next.fetch_add(1, std::memory_order_relaxed);
        if (si >= nseg || failed.load(std::memory_order_relaxed)) return;
        const Seg& s = segs[si];
        const SegAddr& o = addr[si];
        p.nb = static_cast<uint32_t>(s.kb_e - s.kb_s);
        p.ng = (mmq_x + 15) / 16;
        p.yq.assign(size_t{p.ng} * p.nb * 8 * 16, 0);
        p.ycorr.assign(size_t{p.ng} * p.nb * 16, 0);
        p.ydb.assign(size_t{p.ng} * p.nb * 16, 0);
        ybuf.resize(size_t(kYBlock) * mmq_x);
        for (int64_t c = s.kb_s / 4; c < s.kb_e / 4; ++c) {
          if (!load_split(mem, a.y + 4 * uint64_t(o.offset_y + 36 * c * int64_t{a.ncols_y}), ybuf.data(), ybuf.size(), 4)) return failed.store(true);
          for (uint32_t j = 0; j < mmq_x; ++j) {
            const uint8_t* yb = ybuf.data() + size_t{j} * kYBlock;
            const uint32_t gi = j / 16, cj = j % 16;
            for (uint32_t h = 0; h < 4; ++h) {   // the four Q8_0 blocks of this 128-value block
              const uint32_t kb = static_cast<uint32_t>(c * 4 + h - s.kb_s);
              uint32_t d;
              std::memcpy(&d, yb + 4 * h, 4);
              p.ydb[(size_t{gi} * p.nb + kb) * 16 + cj] = flush32(d);
              int32_t sum = 0;
              for (uint32_t q = 0; q < 8; ++q) {
                uint32_t w;
                std::memcpy(&w, yb + 16 + 32 * h + 4 * q, 4);
                p.yq[((size_t{gi} * p.nb + kb) * 8 + q) * 16 + cj] = w;
                for (int b = 0; b < 4; ++b) sum += static_cast<int8_t>(w >> (8 * b));
              }
              p.ycorr[(size_t{gi} * p.nb + kb) * 16 + cj] = 128 * sum;
            }
          }
        }
        p.xu.resize(size_t(kMmqY) * p.nb * 8);
        p.xd.resize(size_t(kMmqY) * p.nb);
        xbuf.resize(size_t{std::max<uint32_t>(p.nb, kBlocksPerIter)} * kQ80);
        for (int64_t i = 0; i < kMmqY; ++i) {
          const uint8_t* src = xbuf.data();
          uint32_t wrap = p.nb;   // (a stale row repeats one pass's 8 blocks)
          if (nc && i > o.i_max) {
            const int64_t at = s.stale[size_t(i - o.i_max - 1)];
            if (at < 0) {   // never written in this block: zero quants and a zero scale
              std::fill(&p.xu[size_t(i) * p.nb * 8], &p.xu[size_t(i) * p.nb * 8] + size_t{p.nb} * 8, 0x80808080u);
              std::fill(&p.xd[size_t(i) * p.nb], &p.xd[size_t(i) * p.nb] + p.nb, 0u);
              continue;
            }
            if (!load_split(mem, a.x + uint64_t(kQ80) * uint64_t(at), xbuf.data(), uint64_t(kQ80) * kBlocksPerIter, 2)) return failed.store(true);
            wrap = kBlocksPerIter;
          } else {
            const uint64_t at = a.x + uint64_t(kQ80) * uint64_t(o.offset_x + s.kb_s + i * a.stride_row_x);
            if (!load_split(mem, at, xbuf.data(), xbuf.size(), 2)) return failed.store(true);
          }
          for (uint32_t kb = 0; kb < p.nb; ++kb) {
            const uint8_t* xb = src + size_t{kb % wrap} * kQ80;
            uint16_t h;
            std::memcpy(&h, xb, 2);
            p.xd[size_t(i) * p.nb + kb] = half_to_f32(h);
            for (uint32_t q = 0; q < 8; ++q) {
              uint32_t w;
              std::memcpy(&w, xb + 2 + 4 * q, 4);
              p.xu[(size_t(i) * p.nb + kb) * 8 + q] = w ^ 0x80808080u;
            }
          }
        }
        res[si].resize(size_t{mmq_x} * kMmqY);
        seg_compute(p, mmq_x, res[si].data());
      }
    } catch (...) {
      failed.store(true);
    }
  };
  if (threads <= 1) body(0);
  else run_parallel(threads, body);
  if (failed.load()) return no(t.memory, "interpreter-memory");

  // The stores (after every result is in hand): runs of rows per column.
  Pending* pend = nullptr;
  if (check) {
    pend = &pending();
    pend->runs.clear();
    pend->bytes.clear();
  }
  const auto put = [&](uint64_t at, const uint32_t* w, size_t n) {
    if (pend) {
      pend->runs.emplace_back(at, std::vector<uint32_t>(w, w + n));
      return true;
    }
    return store_split(mem, at, w, 4 * n, 4);
  };
  for (size_t si = 0; si < nseg; ++si) {
    const Seg& s = segs[si];
    const SegAddr& o = addr[si];
    const uint32_t* r = res[si].data();
    if (s.fixup) {
      if (!put(a.fix + 4 * uint64_t{s.bidx} * mmq_x * kMmqY, r, size_t{mmq_x} * kMmqY)) return no(t.memory, "interpreter-memory");
      continue;
    }
    const int64_t jn = std::min<int64_t>(mmq_x - 1, o.j_max), in = nc ? std::min<int64_t>(kMmqY - 1, o.i_max) : kMmqY - 1;
    for (int64_t j = 0; j <= jn; ++j) {
      const int64_t col = a.ids ? ids[si][j] : j;
      if (!put(a.dst + 4 * uint64_t(o.offset_dst + col * a.stride_col_dst), r + j * kMmqY, size_t(in + 1)))
        return no(t.memory, "interpreter-memory");
    }
  }
  if (pend) {
    pend->armed = true, pend->kind = Kind::Mmq, pend->mmq_x = mmq_x, pend->nc = nc;
    return false;
  }
  stats = LaunchStats{};
  stats.blocks = G;
  stats.warps = uint64_t{G} * 8;
  t.mmq.fetch_add(1, std::memory_order_relaxed);
  t.segments.fetch_add(nseg, std::memory_order_relaxed);
  char detail[64];
  std::snprintf(detail, sizeof detail, " segments=%zu", nseg);
  log_line("taken", Kind::Mmq, mmq_x, nc, detail);
  return true;
}

// ---- mul_mat_q_stream_k_fixup<Q8_0> ------------------------------------------------------------------------------------------------------

inline bool fixup_launch(const ptx::EntryFn& fn, uint32_t mmq_x, bool nc, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args,
                         MemoryManager& mem, const DeviceProfile& profile, bool check, LaunchStats& stats) {
  Tally& t = tally();
  const auto no = [&](std::atomic<uint64_t>& why, const char* what) {
    why.fetch_add(1, std::memory_order_relaxed);
    log_line(what, Kind::MmqFixup, mmq_x, nc);
    return false;
  };
  // (ids_dst, expert_bounds, dst, tmp_last_tile, ncols_x, nrows_x, ncols_dst, stride_col_dst, nchannels_y, stride_channel_dst,
  //  nsamples_y, stride_sample_dst, ncols_max)
  if (fn.params.size() != 13 || args.size() != 13) return no(t.shape, "interpreter-shape");
  for (size_t i = 0; i < 13; ++i)
    if (fn.params[i].size != (i < 4 ? 8u : 4u) || args[i].size() != (i < 4 ? 8u : 4u) || fn.params[i].local_mem) return no(t.shape, "interpreter-shape");
  if (eff.block != std::array<uint32_t, 3>{32, 8, 1} || eff.grid[1] != 1 || eff.grid[2] != 1 || (profile.warp_size && profile.warp_size != 32))
    return no(t.shape, "interpreter-shape");
  uint64_t ids = 0, eb = 0, dst = 0, tmp = 0;
  std::memcpy(&ids, args[0].data(), 8), std::memcpy(&eb, args[1].data(), 8), std::memcpy(&dst, args[2].data(), 8), std::memcpy(&tmp, args[3].data(), 8);
  int32_t v[9];
  for (int i = 0; i < 9; ++i) std::memcpy(&v[i], args[4 + i].data(), 4);
  MmqArgs a;
  a.ids = ids, a.eb = eb, a.dst = dst, a.fix = tmp;
  a.ncols_x = v[0], a.nrows_x = v[1], a.ncols_dst = v[2], a.stride_col_dst = v[3], a.nchannels_y = v[4], a.stride_channel_dst = v[5],
  a.nsamples_y = v[6], a.stride_sample_dst = v[7], a.ncols_max = v[8];
  a.channel_ratio = a.sample_ratio = 1;
  if ((dst & 3) || (tmp & 3) || (ids & 3) || (eb & 3)) return no(t.memory, "interpreter-memory");
  const uint32_t G = eff.grid[0];
  // The same partition as mul_mat_q's, for its shape (ids are not needed to find the blocks).
  Grid g;
  if (a.ncols_x <= 0 || a.ncols_x % 256 || a.nrows_x <= 0 || a.ncols_max <= 0 || a.nchannels_y <= 0 || a.nsamples_y <= 0 || G == 0)
    return no(t.shape, "interpreter-shape");
  g.ntx = (int64_t{a.ncols_max} + mmq_x - 1) / mmq_x;
  g.nty = (int64_t{a.nrows_x} + kMmqY - 1) / kMmqY;
  g.bpn = a.ncols_x / 32;
  g.G = G;
  g.T = int64_t{a.nsamples_y} * a.nchannels_y * g.ntx * g.nty * g.bpn;
  if (g.T > INT32_MAX) return no(t.shape, "interpreter-shape");
  const int64_t per_it = int64_t{a.nsamples_y} * a.nchannels_y * g.ntx * g.bpn, per_wt = int64_t{a.nchannels_y} * g.ntx * g.bpn,
                per_zt = g.ntx * g.bpn;
  std::vector<int32_t> bounds;
  if (ids) {
    bounds.resize(size_t(a.nchannels_y) + 1);
    if (!load_split(mem, eb, bounds.data(), 4 * bounds.size(), 4)) return no(t.memory, "interpreter-memory");
  }
  struct Job {
    std::vector<uint32_t> prev;   // the blocks whose partial sums are added, in the kernel's order
    int64_t base = 0, i_max = 0, j_max = 0;
    std::vector<int32_t> cols;
  };
  std::vector<Job> jobs;
  Range r_dst, r_tmp, r_in;
  for (int64_t b0 = 0; b0 < G; ++b0) {
    const int64_t kbc0 = g.kbc_of(b0), kbc0_stop = g.kbc_of(b0 + 1);
    const bool none = kbc0 == kbc0_stop, began = kbc0 % g.bpn == 0,
               not_last = kbc0 / g.bpn == kbc0_stop / g.bpn && kbc0_stop % g.bpn != 0;
    if (none || began || not_last) continue;
    Job jb;
    int64_t bidx = b0 - 1, kbc_stop = kbc0;
    for (;;) {
      if (bidx < 0) return no(t.shape, "interpreter-shape");
      const int64_t kbc = g.kbc_of(bidx);
      if (kbc == kbc_stop) {
        --bidx;
        kbc_stop = kbc;
        continue;
      }
      jb.prev.push_back(static_cast<uint32_t>(bidx));
      if (kbc % g.bpn == 0 || kbc / g.bpn < kbc0 / g.bpn) break;
      --bidx;
      kbc_stop = kbc;
    }
    int64_t k = kbc0;
    const int64_t it = k / per_it;
    k -= it * per_it;
    const int64_t wt = k / per_wt;
    k -= wt * per_wt;
    const int64_t zt = k / per_zt;
    k -= zt * per_zt;
    const int64_t jt = k / g.bpn;
    jb.i_max = int64_t{a.nrows_x} - it * kMmqY - 1;
    if (!ids) {
      const int64_t off = wt * a.stride_sample_dst + zt * a.stride_channel_dst + jt * mmq_x * a.stride_col_dst + it * kMmqY;
      if (!fits32(off) || off < 0) return no(t.shape, "interpreter-shape");
      jb.base = off;
      jb.j_max = int64_t{a.ncols_dst} - jt * mmq_x - 1;
      for (int64_t j = 0; j <= std::min<int64_t>(mmq_x - 1, jb.j_max); ++j) jb.cols.push_back(static_cast<int32_t>(j));
    } else {
      const int64_t col_low = bounds[zt], col_diff = int64_t{bounds[zt + 1]} - bounds[zt];
      jb.base = it * kMmqY;
      jb.j_max = col_diff - jt * mmq_x - 1;
      const int64_t first = col_low + jt * mmq_x;
      std::vector<int32_t> idv(mmq_x);
      if (first < 0 || !fits32(first) || !load_split(mem, ids + 4 * uint64_t(first), idv.data(), 4 * uint64_t{mmq_x}, 4))
        return no(t.memory, "interpreter-memory");
      r_in.add(ids + 4 * uint64_t(first), 4 * uint64_t{mmq_x});
      for (int64_t j = 0; j <= std::min<int64_t>(mmq_x - 1, jb.j_max); ++j) jb.cols.push_back(idv[j]);
    }
    const int64_t in = nc ? std::min<int64_t>(kMmqY - 1, jb.i_max) : kMmqY - 1;
    if (in < 0 && !jb.cols.empty()) return no(t.shape, "interpreter-shape");
    for (int32_t c : jb.cols) {
      const int64_t e = int64_t{c} * a.stride_col_dst;
      if (!fits32(e) || !fits32(e + in) || jb.base + e < 0) return no(t.shape, "interpreter-shape");
      r_dst.add(dst + 4 * uint64_t(jb.base + e), 4 * uint64_t(in + 1));
    }
    for (uint32_t pb : jb.prev) r_tmp.add(tmp + 4 * uint64_t{pb} * mmq_x * kMmqY, 4 * uint64_t{mmq_x} * kMmqY);
    jobs.push_back(std::move(jb));
  }
  if (ids) r_in.add(eb, 4 * (uint64_t(a.nchannels_y) + 1));
  if (r_dst.overlaps(r_tmp) || r_dst.overlaps(r_in)) return no(t.shape, "interpreter-shape");
  // Each job's tile is a different one (one block finishes each split tile); its elements must not meet another job's.
  {
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    for (const Job& jb : jobs) {
      const int64_t in = nc ? std::min<int64_t>(kMmqY - 1, jb.i_max) : kMmqY - 1;
      for (int32_t c : jb.cols) spans.emplace_back(uint64_t(jb.base + int64_t{c} * a.stride_col_dst), uint64_t(jb.base + int64_t{c} * a.stride_col_dst + in + 1));
    }
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i)
      if (spans[i].first < spans[i - 1].second) return no(t.shape, "interpreter-shape");
  }
  // Compute: sum = +0 + t[prev0] + t[prev1] ... (add.ftz), then dst = sum + dst (add.ftz).
  Pending* pend = nullptr;
  if (check) {
    pend = &pending();
    pend->runs.clear();
    pend->bytes.clear();
  }
  std::vector<std::pair<uint64_t, std::vector<uint32_t>>> out;
  std::vector<uint32_t> part(size_t{mmq_x} * kMmqY), sum(size_t{mmq_x} * kMmqY);
  for (const Job& jb : jobs) {
    std::fill(sum.begin(), sum.end(), 0u);
    for (uint32_t pb : jb.prev) {
      if (!load_split(mem, tmp + 4 * uint64_t{pb} * mmq_x * kMmqY, part.data(), 4 * part.size(), 4)) return no(t.memory, "interpreter-memory");
      for (size_t e = 0; e < sum.size(); ++e) sum[e] = add_ftz(part[e], sum[e]);
    }
    const int64_t in = nc ? std::min<int64_t>(kMmqY - 1, jb.i_max) : kMmqY - 1;
    for (size_t jj = 0; jj < jb.cols.size(); ++jj) {
      const uint64_t at = dst + 4 * uint64_t(jb.base + int64_t{jb.cols[jj]} * a.stride_col_dst);
      std::vector<uint32_t> d(size_t(in + 1));
      if (!load_split(mem, at, d.data(), 4 * d.size(), 4)) return no(t.memory, "interpreter-memory");
      for (size_t i = 0; i < d.size(); ++i) d[i] = add_ftz(sum[jj * kMmqY + i], d[i]);
      out.emplace_back(at, std::move(d));
    }
  }
  if (pend) {
    pend->runs = std::move(out);
    pend->armed = true, pend->kind = Kind::MmqFixup, pend->mmq_x = mmq_x, pend->nc = nc;
    return false;
  }
  for (const auto& [at, d] : out)
    if (!store_split(mem, at, d.data(), 4 * d.size(), 4)) return no(t.memory, "interpreter-memory");
  stats = LaunchStats{};
  stats.blocks = G;
  stats.warps = uint64_t{G} * 8;
  t.fixup.fetch_add(1, std::memory_order_relaxed);
  log_line("taken", Kind::MmqFixup, mmq_x, nc);
  return true;
}

// ---- quantize_mmq_q8_1<D4> ---------------------------------------------------------------------------------------------------------------

// The kernel's two approximate operations, as its own instructions, over the block maxima: pd_inv[i] = div.approx.ftz(127, amax[i]),
// pd[i] = rcp.approx.ftz(pd_inv[i]).
inline const char* approx_text() {
  return R"(.version 9.0
.target sm_86
.address_size 64
.visible .entry vgpu_ptxkp_qapprox(.param .u64 pamax, .param .u64 pdinv, .param .u64 pd, .param .u32 pn)
{
.reg .pred %p<2>;
.reg .f32 %f<60>;
.reg .b32 %r<8>;
.reg .b64 %rd<8>;
ld.param.u64 %rd1, [pamax];
ld.param.u64 %rd2, [pdinv];
ld.param.u64 %rd3, [pd];
ld.param.u32 %r1, [pn];
mov.u32 %r2, %ctaid.x;
shl.b32 %r3, %r2, 5;
mov.u32 %r4, %tid.x;
add.s32 %r5, %r3, %r4;
setp.ge.u32 %p1, %r5, %r1;
@%p1 bra $L_end;
mul.wide.u32 %rd4, %r5, 4;
add.s64 %rd5, %rd1, %rd4;
add.s64 %rd6, %rd2, %rd4;
add.s64 %rd7, %rd3, %rd4;
ld.global.f32 %f30, [%rd5];
mov.f32 %f31, 0f42FE0000;
div.approx.ftz.f32 %f9, %f31, %f30;
rcp.approx.ftz.f32 %f49, %f9;
st.global.f32 [%rd6], %f9;
st.global.f32 [%rd7], %f49;
$L_end:
ret;
}
)";
}

inline bool quant_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                         const DeviceProfile& profile, unsigned nthreads, uint64_t grid_id, DeviceLaunches* dl, bool check, LaunchStats& stats) {
  Tally& t = tally();
  const auto no = [&](std::atomic<uint64_t>& why, const char* what) {
    why.fetch_add(1, std::memory_order_relaxed);
    log_line(what, Kind::QuantD4, 0, false);
    return false;
  };
  // (x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2)
  static constexpr uint32_t sizes[10] = {8, 8, 8, 8, 8, 8, 8, 8, 4, 4};
  if (fn.params.size() != 10 || args.size() != 10) return no(t.shape, "interpreter-shape");
  for (size_t i = 0; i < 10; ++i)
    if (fn.params[i].size != sizes[i] || args[i].size() != sizes[i] || fn.params[i].local_mem) return no(t.shape, "interpreter-shape");
  uint64_t x = 0, ids = 0, vy = 0;
  int64_t ne00 = 0, s01 = 0, s02 = 0, s03 = 0, ne0 = 0;
  int32_t ne1 = 0, ne2 = 0;
  std::memcpy(&x, args[0].data(), 8), std::memcpy(&ids, args[1].data(), 8), std::memcpy(&vy, args[2].data(), 8);
  std::memcpy(&ne00, args[3].data(), 8), std::memcpy(&s01, args[4].data(), 8), std::memcpy(&s02, args[5].data(), 8);
  std::memcpy(&s03, args[6].data(), 8), std::memcpy(&ne0, args[7].data(), 8), std::memcpy(&ne1, args[8].data(), 4), std::memcpy(&ne2, args[9].data(), 4);
  const uint32_t bx = eff.block[0];
  const uint64_t gx = eff.grid[0], gy = eff.grid[1], gz = eff.grid[2];
  if (eff.block[1] != 1 || eff.block[2] != 1 || bx == 0 || bx % 8 || (profile.warp_size && profile.warp_size != 32) || ne2 <= 0 || ne1 < 0)
    return no(t.shape, "interpreter-shape");
  if (ne0 <= 0 || ne0 % 128 || ne00 < 0 || ne00 > ne0 || ne00 % 4 || s01 < 0 || s02 < 0 || s03 < 0 || (x & 15) || (vy & 3) || (ids & 3))
    return no(t.shape, "interpreter-shape");
  // Threads cover i0 = 4 * (bx * ctaid.y + tid.x); the kernel leaves at i0 >= ne0. Every 32-value group lies in one warp's 8 threads.
  if (uint64_t{bx} * gy * 4 < uint64_t(ne0)) return no(t.shape, "interpreter-shape");
  const uint64_t groups_per_row = uint64_t(ne0) / 32, rows = gx * gz, ngroups = groups_per_row * rows;
  if (rows == 0 || ngroups > (uint64_t{1} << 28)) return no(t.shape, "interpreter-shape");
  // ib0 = blockIdx.z * (gridDim.x * gridDim.y * blockDim.x / 32): the channel's first block_q8_1_mmq; ib = ib0 + (i0 / 128) * ne1 + blockIdx.x.
  const uint64_t ib_ch = gx * gy * bx / 32;
  // Read the rows.
  std::vector<int64_t> row_src(rows);
  std::vector<uint64_t> row_ib(rows);
  Range r_in, r_out;
  for (uint64_t z = 0; z < gz; ++z)
    for (uint64_t r = 0; r < gx; ++r) {
      int64_t i01 = static_cast<int64_t>(r);
      if (ids) {
        int32_t v = 0;
        if (!load_split(mem, ids + 4 * r, &v, 4, 4)) return no(t.memory, "interpreter-memory");
        i01 = v;
        r_in.add(ids + 4 * r, 4);
      }
      const int64_t i2 = static_cast<int64_t>(z % uint64_t(ne2)), i3 = static_cast<int64_t>(z / uint64_t(ne2));
      const int64_t src = i3 * s03 + i2 * s02 + i01 * s01;   // in floats; the kernel's x4 index is (src + i00) / 4
      if (src < 0 || src % 4) return no(t.shape, "interpreter-shape");
      row_src[z * gx + r] = src;
      row_ib[z * gx + r] = z * ib_ch + r;
      if (ne00) r_in.add(x + 4 * uint64_t(src), 4 * uint64_t(ne00));
      for (uint64_t c = 0; c < uint64_t(ne0) / 128; ++c) r_out.add(vy + kYBlock * (z * ib_ch + c * uint64_t(ne1) + r), kYBlock);
    }
  if (r_out.overlaps(r_in)) return no(t.shape, "interpreter-shape");
  // Two rows that store to one block: refuse (only with ne1 < gridDim.x, which llama.cpp does not launch).
  if (uint64_t(ne1) < gx && uint64_t(ne0) > 128) return no(t.shape, "interpreter-shape");
  if (ib_ch < (uint64_t(ne0) / 128 - 1) * uint64_t(ne1) + gx && gz > 1) return no(t.shape, "interpreter-shape");

  // The values and each group's maximum (no NaN or infinity: else the interpreter).
  std::vector<float> vals(rows * uint64_t(ne0));
  std::vector<uint32_t> amax(ngroups);
  std::atomic<bool> bad{false}, failed{false};
  {
    std::atomic<uint64_t> next{0};
    const unsigned threads = static_cast<unsigned>(std::min<uint64_t>({nthreads ? nthreads : 1u, rows, rows * uint64_t(ne0) / 32768 + 1}));
    const auto body = [&](unsigned) {
      for (;;) {
        const uint64_t r = next.fetch_add(1, std::memory_order_relaxed);
        if (r >= rows || failed.load(std::memory_order_relaxed)) return;
        float* v = vals.data() + r * uint64_t(ne0);
        std::fill(v, v + ne0, 0.0f);
        if (ne00 && !load_split(mem, x + 4 * uint64_t(row_src[r]), v, 4 * uint64_t(ne00), 4)) return failed.store(true);
        for (uint64_t gi = 0; gi < groups_per_row; ++gi) {
          uint32_t m = 0;
          for (int e = 0; e < 32; ++e) {
            const uint32_t b = std::bit_cast<uint32_t>(v[gi * 32 + e]);
            if ((b & 0x7F800000u) == 0x7F800000u) {
              bad.store(true);
              return;
            }
            m = std::max(m, flush32(b & 0x7FFFFFFFu));   // abs.ftz then max: on non-negative floats the order of the bits is the order of the values
          }
          amax[r * groups_per_row + gi] = m;
        }
      }
    };
    if (threads <= 1) body(0);
    else run_parallel(threads, body);
  }
  if (failed.load()) return no(t.memory, "interpreter-memory");
  if (bad.load()) return no(t.shape, "interpreter-special");
  // d_inv and d by the kernel's own instructions.
  std::vector<uint32_t> dinv(ngroups), dd(ngroups);
  try {
    static const ptx::Module am = ptx::parse(approx_text());
    const ptx::EntryFn& afn = am.entries.at(0);
    const uint64_t bytes = ngroups * 4;
    MemoryManager scratch{std::max<uint64_t>(uint64_t{1} << 22, 3 * bytes + (uint64_t{1} << 20))};
    const uint64_t pa = scratch.alloc(bytes), pdi = scratch.alloc(bytes), pd = scratch.alloc(bytes);
    scratch.write(pa, amax.data(), bytes);
    const auto arg = [](uint64_t v, size_t size) {
      std::vector<uint8_t> b(size);
      std::memcpy(b.data(), &v, size);
      return b;
    };
    const std::vector<std::vector<uint8_t>> qargs = {arg(pa, 8), arg(pdi, 8), arg(pd, 8), arg(ngroups, 4)};
    LaunchConfig qcfg = eff;
    qcfg.grid = {static_cast<uint32_t>((ngroups + 31) / 32), 1, 1};
    qcfg.block = {32, 1, 1};
    qcfg.shared_bytes = 0;
    ParamBuffer pb = build_params(afn, qargs);
    LaunchStats qstats;
    Interpreter interp(afn, qcfg, pb, scratch, profile, nullptr, qstats, ProgressFn{});
    interp.set_grid_id(grid_id);
    interp.set_device_launches(dl);
    interp.run_grid();
    scratch.read(pdi, dinv.data(), bytes);
    scratch.read(pd, dd.data(), bytes);
  } catch (...) {
    return no(t.memory, "interpreter-memory");
  }
  // The blocks: 4 d floats then 128 quants per (row, 128 values).
  const uint64_t nchunks = uint64_t(ne0) / 128;
  std::vector<uint8_t> out(rows * nchunks * kYBlock);
  for (uint64_t r = 0; r < rows; ++r)
    for (uint64_t c = 0; c < nchunks; ++c) {
      uint8_t* blk = out.data() + (r * nchunks + c) * kYBlock;
      for (int h = 0; h < 4; ++h) {
        const uint64_t gi = r * groups_per_row + c * 4 + h;
        std::memcpy(blk + 4 * h, &dd[gi], 4);
        const uint32_t di = dinv[gi];
        for (int e = 0; e < 32; ++e) {
          const uint32_t p = mul_ftz(std::bit_cast<uint32_t>(vals[r * uint64_t(ne0) + c * 128 + h * 32 + e]), di);
          const float pf = std::bit_cast<float>(p);
          int32_t q;
          if (std::isnan(pf)) q = 0;
          else {
            const float rr = std::round(pf);   // add.rz(p, copysign(0.5, p)) then cvt.rzi: round half away from zero
            q = rr >= 2147483648.0f ? INT32_MAX : rr <= -2147483648.0f ? INT32_MIN : static_cast<int32_t>(rr);
          }
          blk[16 + 32 * h + e] = static_cast<uint8_t>(q);
        }
      }
    }
  Pending* pend = check ? &pending() : nullptr;
  if (pend) pend->runs.clear(), pend->bytes.clear();
  for (uint64_t z = 0; z < gz; ++z)
    for (uint64_t r = 0; r < gx; ++r)
      for (uint64_t c = 0; c < nchunks; ++c) {
        const uint64_t at = vy + kYBlock * (z * ib_ch + c * uint64_t(ne1) + r);
        const uint8_t* blk = out.data() + ((z * gx + r) * nchunks + c) * kYBlock;
        if (pend) pend->bytes.emplace_back(at, std::vector<uint8_t>(blk, blk + kYBlock));
        else if (!store_split(mem, at, blk, kYBlock, 4)) return no(t.memory, "interpreter-memory");
      }
  if (pend) {
    pend->armed = true, pend->kind = Kind::QuantD4, pend->mmq_x = 0, pend->nc = false;
    return false;
  }
  stats = LaunchStats{};
  stats.blocks = gx * gy * gz;
  stats.warps = stats.blocks * ((bx + 31) / 32);
  t.quant.fetch_add(1, std::memory_order_relaxed);
  log_line("taken", Kind::QuantD4, 0, false);
  return true;
}

#include "vgpu/exec/ptx_host_kernels_elem.inc"

// ---- the question --------------------------------------------------------------------------------------------------------------------

inline bool try_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                       const DeviceProfile& profile, const LaunchEnv& env, bool plain, unsigned nthreads, uint64_t grid_id,
                       DeviceLaunches* dl, LaunchStats& stats) {
  const std::string& n = fn.name;
  // (Every other kernel leaves after a look at two characters: the three families start "_Z9m", "_Z24m" and "_Z17q".)
  // (and the element-wise ones "_Z11k", "_Z12r", "_Z13c" and "_Z9s")
  if (n.size() < 20 || n[0] != '_' || n[1] != 'Z' ||
      !((n[2] == '9' && (n[3] == 'm' || n[3] == 's')) || (n[2] == '2' && n[3] == '4') ||
        (n[2] == '1' && ((n[3] == '7' && n[4] == 'q') || (n[3] == '1' && n[4] == 'k') || (n[3] == '2' && n[4] == 'r') || (n[3] == '3' && n[4] == 'c')))))
    return false;
  Kind kind = Kind::None;
  uint32_t mmq_x = 0;
  bool nc = false;
  if (parse_variant(n, kMmqHead, sizeof kMmqHead - 1, kMmqTail, sizeof kMmqTail - 1, mmq_x, nc)) kind = Kind::Mmq;
  else if (parse_variant(n, kFixHead, sizeof kFixHead - 1, kFixTail, sizeof kFixTail - 1, mmq_x, nc)) kind = Kind::MmqFixup;
  else if (n == kQuantD4) kind = Kind::QuantD4;
  else if (n == kBinMul) kind = Kind::BinMul;
  else if (n == kBinAdd) kind = Kind::BinAdd;
  else if (n == kRms1024) kind = Kind::Rms1024;
  else if (n == kRms256) kind = Kind::Rms256;
  else if (n == kScale) kind = Kind::Scale;
  else if (n == kCvtH2F) kind = Kind::CvtH2F;
  else if (n == kCvtF2H) kind = Kind::CvtF2H;
  if (kind == Kind::None) return false;
  if (!vgpu::simd::turbo::cpu_turbo_enabled()) return false;
  const int m = ptxk::mode();
  if (m == 0) return false;
  if (const char* v = std::getenv("VGPU_TURBO_PTX_PREFILL"); v && v[0] == '0' && v[1] == '\0') return false;
  if (kind >= Kind::BinMul)   // VGPU_TURBO_PTX_PREFILL_ELEM=0: only the element-wise kernels off (for measuring them apart)
    if (const char* v = std::getenv("VGPU_TURBO_PTX_PREFILL_ELEM"); v && v[0] == '0' && v[1] == '\0') return false;
  const Known* k = known(kind, mmq_x, nc);
  const uint64_t print = ptxk::fingerprint(fn);
  if (!k || (print != k->print && !ptxk::same_kernel(k->print, ptxk::canonical_of(fn)))) {
    if (const char* v = std::getenv("VGPU_TURBO_PTX_KERNELS_TRACE"); v && *v && *v != '0') {
      static std::atomic<int> said{0};
      if (said.fetch_add(1) < 8)
        std::fprintf(stderr, "[vgpu][turbo] ptx prefill kernels: %s has fingerprint 0x%016llx, not the known build's\n", n.c_str(),
                     static_cast<unsigned long long>(print));
    }
    tally().other_build.fetch_add(1, std::memory_order_relaxed);
    ptxk::note_other_build(n, ptxk::canonical_of(fn));
    log_line("interpreter-other-build", kind, mmq_x, nc);
    return false;
  }
  pending().armed = false;
  if (!plain || (m == 1 && diagnostic_on(env, mem))) {
    tally().diagnostics.fetch_add(1, std::memory_order_relaxed);
    log_line("interpreter-diagnostic", kind, mmq_x, nc);
    return false;
  }
  const bool check = m == 3;
  switch (kind) {
    case Kind::Mmq: return mmq_launch(fn, mmq_x, nc, eff, args, mem, profile, nthreads, check, stats);
    case Kind::MmqFixup: return fixup_launch(fn, mmq_x, nc, eff, args, mem, profile, check, stats);
    case Kind::QuantD4: return quant_launch(fn, eff, args, mem, profile, nthreads, grid_id, dl, check, stats);
    case Kind::BinMul:
    case Kind::BinAdd: return bin_launch(kind, fn, eff, args, mem, nthreads, check, stats);
    case Kind::Rms256:
    case Kind::Rms1024: return rms_launch(kind, fn, eff, args, mem, profile, nthreads, grid_id, dl, check, stats);
    case Kind::Scale: return scale_launch(fn, eff, args, mem, nthreads, check, stats);
    case Kind::CvtH2F:
    case Kind::CvtF2H: return cvt_launch(kind, fn, eff, args, mem, nthreads, check, stats);
    default: return false;
  }
}

}  // namespace ptxkp
