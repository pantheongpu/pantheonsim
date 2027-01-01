// Turbo (patch 0049, docs/ergo-flash.md): llama.cpp's one-column flash attention for head size 64 runs whole as host code. Included by
// src/exec/interpreter.cpp after ptx_host_kernels_fp8.inc; launch_grid asks ptxfa::try_launch() next to ptxk::, ptxkp:: and ptxf8::, and
// launch() calls ptxfa::verify_pending() after the grid. It uses 0031's float rules and canonical print, 0039's Engine (the interpreter's
// own ex2.approx, div.approx and max), 0040's list of diagnostics.
//
// The kernels (Ollama v0.21.0, cuda_v13 libggml-cuda.so, sm_86 PTX; tests/unit/ggml_flash_kernels.ptx.inc), recognised by the mangled
// name and the canonical print (ptx_kernel_match.inc: a rebuild that renames registers or labels is taken, a changed instruction is not):
//
//   flash_attn_ext_vec<64, 1, F16, F16, false>     fattn-vec.cuh: the decode step's attention when the K/V cache is F16 (smollm2:135m and
//                                                  smollm2:latest at A10G occupancy): one query column, 128 threads, K/V in tiles of 128 rows
//   flash_attn_combine_results<64>                 fattn-common.cuh: the parallel_blocks > 1 partial results of the one above combined
//   flash_attn_stream_k_fixup<64, n1, n2>          fattn-common.cuh: 21 instances (tests/unit/ggml_flash_fixup.ptx.inc), see below
//   flash_attn_ext_f16<64, 64, 64, 1> and          fattn-mma-f16.cuh: the 64-column mma.sync kernels of the prefill (smollm2) and of
//   flash_attn_ext_f16<64, 64, 32, 2>              granite's prefill (tests/unit/ggml_flash_mma.ptx.inc), see below; the other column
//                                                  counts (granite's decode <64, 64, 4, 2>) stay in the interpreter
//
// SAME BITS. Both kernels are written from their PTX, in its order of operations; every float operation is the interpreter's:
// fma.rn.ftz / mul.ftz / add.ftz / sub.ftz are 0031's and 0039's helpers (IEEE with the engine's flush and canonical NaN), ex2.approx.ftz,
// div.approx.ftz and max.ftz are the interpreter's own functions (ptxk::Engine), cvt.f32.f16 is the engine's table. The vector kernel per
// block, per tile of 128 key rows and per warp w (rows w*32 .. w*32+31 of the tile):
//   score[j] = fma(slope, mask[j], s0+s4 + s2+s6 + (s1+s5 + s3+s7))   (s_e: lane e's chain fma(K[8e+c], Q[8e+c]*scale, .) from +0, c = 0..7;
//                                                                      the butterfly 4, 2, 1 of the eight lanes; no mask: the sum alone)
//   m_g      = max(... max(M_w, score[8g] + ln 2) ..., score[8g+7] + ln 2)  for the four groups g, then max(max(m0, m1), max(m2, m3))
//   scale    = ex2((M_w - M_new) * log2 e),  p[j] = ex2((score[j] - M_new) * log2 e),  sum_l = fma(sum_l, scale, p[l])
//   acc_l[c] = fma(scale, acc_l[c], p[v] * V[v][8e+c]), then fma(p[v+4i], V[v+4i][8e+c], acc) for i = 1..7   (lane l = 8v + e)
// then the sink (block row 0, warp 0), the block maximum over the warps (butterfly), each warp's results scaled by ex2((M_w - G) log2 e),
// the row sum (two butterflies), the 16 partial results of an output element added from +0 in the kernel's order, and, with one block
// row (gridDim.y == 1), div.approx by the row sum. Every warp shuffle is a butterfly of an operation that gives the same bits for both
// orders of its operands (add.ftz: IEEE with canonical NaN; max: the engine's, +0 over -0 and a NaN losing), so all lanes agree and the
// host computes one value where the kernel has eight or 32. tests/unit/test_turbo_flash.cpp runs both kernels both ways over llama.cpp's
// shapes and random data with NaN, infinities, signed zeros and subnormals, masks with -inf, sinks and the KV_max bound.
//
// TRUST. The first launches of every key (kernel print, grid, KV length, which of mask, sinks and KV_max are there) also run in the
// interpreter and the bytes are compared (VGPU_TURBO_FLASH_CHECK=<n>|all, default 1; 0 trusts at once); one difference turns the host path
// off for that kernel print for the rest of the process. VGPU_TURBO_PTX_KERNELS=check checks every launch, =force ignores diagnostics, =0
// is off (0031's switch); VGPU_TURBO_FLASH=0 turns off only this file. VGPU_TURBO_FLASH_TRACE=1 prints a tally at exit.
//
// ANY DOUBT IS THE INTERPRETER'S. A launch is handed back untouched when: the print is not the known build's; a diagnostic is on (0040's
// list: counters, the result cache while it can record, trace, strict, race, a step limit, faults, lockstep); the launch is not plain; the
// block is not the kernel's (32 x 4, 64); alibi (max_bias > 0, lg2.approx) is asked for; the MUFU model is off (VGPU_MUFU_EXACT=0); a
// division the kernel makes is by zero; an address is not one load_run / store_run serves; two blocks store to one byte or a store lands
// in something the launch reads. Nothing is written before the whole launch is computed. NOT REPRODUCED: the counters (blocks, warps only).

namespace ptxfa {

using ptxk::add_ftz;
using ptxk::canon_nan32;
using ptxk::flush32;
using ptxk::fma_ftz;
using ptxk::half_to_f32;
using ptxk::mul_ftz;
using ptxk::sub_ftz;
using ptxk::Range;
using ptxk::Refuse;
using ptxk::wadd;
using ptxk::wmul;
using Engine = ptxk::Engine;

constexpr char kVecName[] = "_Z18flash_attn_ext_vecILi64ELi1EL9ggml_type1ELS0_1ELb0EEvPKcS2_S2_S2_S2_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil";
constexpr char kCombName[] = "_Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi";
// Canonical prints of Ollama v0.21.0's cuda_v13 libggml-cuda.so (sm_86 PTX), from tests/unit/ggml_flash_kernels.ptx.inc.
constexpr uint64_t kVecPrint = 0x593bd324b5873ccfull;
constexpr uint64_t kCombPrint = 0xdc62410cb3aac777ull;

constexpr uint32_t kLog2e = 0x3FB8AA3Bu, kLn2 = 0x3F316F00u, kHalfMaxNeg = 0xFEFFFFFFu, kOne = 0x3F800000u;

enum Which : int { kVec = 0, kComb = 1, kFix = 2, kMma = 3 };
constexpr int kKinds = 4;
inline const char* kind_name(int i) { return i == kVec ? "vec" : i == kComb ? "combine" : i == kFix ? "fixup" : "mma f16"; }

struct Tally {
  std::atomic<uint64_t> taken[kKinds]{}, checked_same[kKinds]{}, checked_diff[kKinds]{}, other_build[kKinds]{}, diagnostics[kKinds]{}, shape[kKinds]{},
      memory[kKinds]{}, off[kKinds]{};
  ~Tally() {
    if (const char* v = std::getenv("VGPU_TURBO_FLASH_TRACE"); v && *v && *v != '0')
      for (int i = 0; i < kKinds; ++i)
        std::fprintf(stderr,
                     "[vgpu][turbo] flash %s: %llu taken, %llu checked the same, %llu checked DIFFERENT; left to the interpreter: %llu another "
                     "build, %llu a diagnostic on, %llu shape, %llu memory, %llu turned off\n",
                     kind_name(i), (unsigned long long)taken[i].load(), (unsigned long long)checked_same[i].load(),
                     (unsigned long long)checked_diff[i].load(), (unsigned long long)other_build[i].load(),
                     (unsigned long long)diagnostics[i].load(), (unsigned long long)shape[i].load(), (unsigned long long)memory[i].load(),
                     (unsigned long long)off[i].load());
  }
};
inline Tally& tally() {
  static Tally t;
  return t;
}

inline bool enabled() {
  const char* v = std::getenv("VGPU_TURBO_FLASH");
  return !(v && v[0] == '0' && v[1] == '\0');
}
// Launches of a key run both ways before the host result is trusted (UINT64_MAX: all).
inline uint64_t check_count() {
  const char* v = std::getenv("VGPU_TURBO_FLASH_CHECK");
  if (!v || !*v) return 1;
  if (std::strcmp(v, "all") == 0) return ~uint64_t{0};
  return static_cast<uint64_t>(std::strtoull(v, nullptr, 10));
}
// A kernel print found different from the interpreter once: off for the rest of the process.
inline bool off_print(uint64_t print, bool set = false) {
  static std::mutex mu;
  static std::vector<uint64_t> off;
  std::lock_guard<std::mutex> lock(mu);
  if (set) {
    off.push_back(print);
    return true;
  }
  return std::find(off.begin(), off.end(), print) != off.end();
}
// The canonical print of a launch's entry, once per entry (the body's and the parameters' sizes guard against a reused address).
inline uint64_t print_of(const ptx::EntryFn& fn) {
  struct Seen {
    size_t body, params;
    uint64_t print;
  };
  static std::mutex mu;
  static std::unordered_map<const void*, Seen> seen;   // (patch 0193)
  std::lock_guard<std::mutex> lock(mu);
  auto it = seen.find(fn.uid.key());
  if (it != seen.end() && it->second.body == fn.body.size() && it->second.params == fn.params.size()) return it->second.print;
  const uint64_t p = ptxk::canonical_print(fn);
  seen[fn.uid.key()] = {fn.body.size(), fn.params.size(), p};
  return p;
}

// check: what the host computed for the launch the interpreter is about to run.
struct Pending {
  bool armed = false;
  int which = 0;
  uint64_t print = 0;
  std::string key;
  std::vector<std::pair<uint64_t, std::vector<uint8_t>>> runs;
};
inline Pending& pending() {
  static thread_local Pending p;
  return p;
}
inline std::unordered_map<std::string, uint64_t>& keys() {
  static std::unordered_map<std::string, uint64_t> k;
  return k;
}
inline std::mutex& keys_mu() {
  static std::mutex mu;
  return mu;
}

inline void verify_pending(const MemoryManager& mem) {
  Pending& p = pending();
  if (!p.armed) return;
  p.armed = false;
  uint64_t bad = 0, total = 0, first = 0;
  uint8_t fs = 0, fh = 0;
  std::vector<uint8_t> got;
  for (const auto& [addr, want] : p.runs) {
    got.resize(want.size());
    mem.read(addr, got.data(), got.size());
    for (size_t i = 0; i < want.size(); ++i)
      if (got[i] != want[i] && !bad++) first = addr + i, fs = got[i], fh = want[i];
    total += want.size();
  }
  Tally& t = tally();
  if (bad) {
    t.checked_diff[p.which].fetch_add(1, std::memory_order_relaxed);
    off_print(p.print, true);
    std::fprintf(stderr,
                 "[vgpu][turbo] flash: the host result differs from the interpreter's (%llu of %llu bytes, first at 0x%llx: interpreter 0x%02x, "
                 "host 0x%02x) for %s; the host path is off for this kernel build\n",
                 (unsigned long long)bad, (unsigned long long)total, (unsigned long long)first, fs, fh, p.key.c_str());
  } else {
    t.checked_same[p.which].fetch_add(1, std::memory_order_relaxed);
  }
  if (const char* path = std::getenv("VGPU_TURBO_PTX_KERNELS_LOG"); path && *path) {
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (std::FILE* f = std::fopen(path, "a")) {
      std::fprintf(f, "%s %s bytes=%llu differing=%llu\n", bad ? "CHECK-DIFFERENT" : "check-same", p.key.c_str(), (unsigned long long)total,
                   (unsigned long long)bad);
      std::fclose(f);
    }
  }
}

template <size_t N>
inline bool param_sizes_are(const ptx::EntryFn& fn, const std::vector<std::vector<uint8_t>>& args, const uint32_t (&sizes)[N]) {
  if (fn.params.size() != N || args.size() != N) return false;
  for (size_t i = 0; i < N; ++i)
    if (fn.params[i].size != sizes[i] || args[i].size() != sizes[i] || fn.params[i].local_mem) return false;
  return true;
}
inline uint64_t u64_at(const std::vector<std::vector<uint8_t>>& a, size_t i, size_t off = 0) {
  uint64_t v;
  std::memcpy(&v, a[i].data() + off, 8);
  return v;
}
inline uint32_t u32_at(const std::vector<std::vector<uint8_t>>& a, size_t i, size_t off = 0) {
  uint32_t v;
  std::memcpy(&v, a[i].data() + off, 4);
  return v;
}
inline uint64_t sx(int32_t v) { return static_cast<uint64_t>(static_cast<int64_t>(v)); }
inline uint32_t ex2_of_diff(uint32_t a, uint32_t b) { return Engine::ex2_ftz(mul_ftz(sub_ftz(a, b), kLog2e)); }
// lane 0's result of the warp's butterfly max (16, 8, 4, 2, 1), each lane taking max(own, other)
inline uint32_t butterfly_max_lane0(const uint32_t* v32) {
  uint32_t v[32];
  std::memcpy(v, v32, sizeof v);
  for (uint32_t half = 16; half >= 1; half >>= 1)
    for (uint32_t l = 0; l < half; ++l) v[l] = Engine::max_ftz(v[l], v[l + half]);
  return v[0];
}

// A span of device memory read once: the bytes of [lo, lo + n).
struct Span {
  uint64_t lo = 0;
  std::vector<uint8_t> b;
  bool load(MemoryManager& mem, uint64_t a, uint64_t n, uint32_t unit) {
    lo = a;
    b.resize(n);
    return mem.load_run(a, b.data(), n, unit);
  }
  const uint8_t* at(uint64_t a) const { return b.data() + (a - lo); }
};

// ---- flash_attn_ext_vec<64, 1, F16, F16, false> ------------------------------------------------------------------------------------

struct VecArgs {
  uint64_t Q, K, V, mask, sinks, kvmax, dst, meta;
  uint32_t scale, max_bias;
  int32_t ne02, ne01z, nb01, nb02, nb03, ne11, ne12, nb11, nb12, nb21, nb22, ne33, nb31;
  int64_t nb13, nb23, nb33;
};

// One block's 64 outputs and its (max, sum).
struct VecOut {
  uint32_t val[64];
  uint32_t meta[2];
  uint64_t dst_addr, meta_addr;
};

struct VecReads {
  Range q, k, v, mask, sinks, kvmax;
  static void join1(Range& a, const Range& b) {
    if (b.lo < b.hi) a.add(b.lo, b.hi - b.lo);
  }
  void join(const VecReads& o) {
    join1(q, o.q), join1(k, o.k), join1(v, o.v), join1(mask, o.mask), join1(sinks, o.sinks), join1(kvmax, o.kvmax);
  }
};

// The rows of a 128-row tile a lane reads, as the kernel's 32-bit offsets (then sign-extended) make them; `base` + offset[w][x][i] + 16 e.
inline void row_offsets(int32_t nb, bool v_rows, uint64_t (&off)[4][4][8]) {
  for (int32_t w = 0; w < 4; ++w)
    for (int32_t x = 0; x < 4; ++x) {
      // K: rows w*32 + 8x + i (x the group), i step nb; V: rows w*32 + x + 4i (x = lane / 8), i step 4 nb
      int32_t r = wmul(v_rows ? wadd(x, w * 32) : wadd(w * 32, 8 * x), nb);
      const int32_t step = v_rows ? ptxk::wshl(nb, 2) : nb;
      for (int32_t i = 0; i < 8; ++i) {
        off[w][x][i] = sx(r);
        r = wadd(r, step);
      }
    }
}

// Reads the 128 rows (128 bytes each) of a tile: one span when they are close, else row by row.
struct Rows {
  Span span;
  std::vector<std::vector<uint8_t>> each;
  uint64_t addr[4][4][8];
  bool one = false;
  bool load(MemoryManager& mem, uint64_t base, const uint64_t (&off)[4][4][8], Range& reads) {
    uint64_t lo = ~uint64_t{0}, hi = 0;
    for (int w = 0; w < 4; ++w)
      for (int x = 0; x < 4; ++x)
        for (int i = 0; i < 8; ++i) {
          const uint64_t a = base + off[w][x][i];
          addr[w][x][i] = a;
          if (a & 15) return false;
          lo = std::min(lo, a), hi = std::max(hi, a + 128);
          if (a + 128 < a) return false;
        }
    reads.add(lo, hi - lo);
    if (hi - lo <= (uint64_t{1} << 22)) {
      one = true;
      if (span.load(mem, lo, hi - lo, 8)) return true;
    }
    one = false;
    each.assign(128, std::vector<uint8_t>(128));
    for (int w = 0; w < 4; ++w)
      for (int x = 0; x < 4; ++x)
        for (int i = 0; i < 8; ++i)
          if (!mem.load_run(addr[w][x][i], each[(w * 4 + x) * 8 + i].data(), 128, 8)) return false;
    return true;
  }
  const uint16_t* row(int w, int x, int i) const {
    return reinterpret_cast<const uint16_t*>(one ? span.at(addr[w][x][i]) : each[(w * 4 + x) * 8 + i].data());
  }
};

// VGPU_TURBO_FLASH_TRACE=2: the source line of each launch handed back for memory (a load or store load_run / store_run would not serve).
inline bool miss(int line) {
  static const bool on = [] { const char* v = std::getenv("VGPU_TURBO_FLASH_TRACE"); return v && v[0] == '2'; }();
  if (on) std::fprintf(stderr, "[vgpu][turbo] flash: memory refused at line %d\n", line);
  return false;
}

// Runs block (bx, by, bz). Throws Refuse (shape) or returns false (memory).
inline bool vec_block(MemoryManager& mem, const VecArgs& a, uint32_t gx, uint32_t gy, uint32_t bx, uint32_t by, uint32_t bz, VecOut& out,
                      VecReads& rd) {
  if (a.ne02 == 0) throw Refuse{};
  const uint32_t r2 = bz / static_cast<uint32_t>(a.ne02);                      // div.u32 ctaid.z, ne02
  const uint32_t r3 = bz - r2 * static_cast<uint32_t>(a.ne02);
  const int32_t s2 = static_cast<int32_t>(r2), s3 = static_cast<int32_t>(r3), sbx = static_cast<int32_t>(bx);
  // Q: 64 floats at Q + sext(head*nb02 + seq*nb03 + col*nb01), times scale
  const int32_t r43 = wadd(wmul(s3, a.nb02), wadd(wmul(s2, a.nb03), wmul(sbx, a.nb01)));
  const uint64_t qa = a.Q + sx(r43);
  uint32_t q[64];
  if ((qa & 15) || !mem.load_run(qa, q, 256, 8)) return miss(__LINE__);
  rd.q.add(qa, 256);
  for (uint32_t& x : q) x = mul_ftz(x, a.scale);
  int32_t kmax = a.ne11;
  if (a.kvmax) {
    const uint64_t ka = a.kvmax + uint64_t{static_cast<uint32_t>(wadd(wmul(s2, static_cast<int32_t>(gx)), sbx))} * 4;
    if ((ka & 3) || !mem.load_run(ka, &kmax, 4, 4)) return miss(__LINE__);
    rd.kvmax.add(ka, 4);
  }
  uint32_t M[4], S[4][32], acc[4][32][8];
  for (int w = 0; w < 4; ++w) {
    M[w] = kHalfMaxNeg;
    for (int l = 0; l < 32; ++l) {
      S[w][l] = 0;
      for (int c = 0; c < 8; ++c) acc[w][l][c] = 0;
    }
  }
  uint32_t r606 = by << 7;
  if (static_cast<int32_t>(r606) < kmax) {
    const int32_t r66 = ptxk::div_s32(a.ne02, a.ne12), r67 = ptxk::div_s32(s3, r66);
    const uint32_t r69 = gy << 7;
    const uint64_t rd51 = sx(s2);
    uint64_t kb = a.K + (rd51 * static_cast<uint64_t>(a.nb13) + uint64_t{r606 * static_cast<uint32_t>(a.nb11)} + sx(wmul(r67, a.nb12)));
    uint64_t vb = a.V + (rd51 * static_cast<uint64_t>(a.nb23) + uint64_t{r606 * static_cast<uint32_t>(a.nb21)} + sx(wmul(r67, a.nb22)));
    const uint64_t kstep = uint64_t{r69 * static_cast<uint32_t>(a.nb11)}, vstep = uint64_t{r69 * static_cast<uint32_t>(a.nb21)};
    uint64_t mb = 0, mstep = uint64_t{r69} * 2;
    if (a.mask) {
      if (a.ne33 == 0) throw Refuse{};
      const int32_t r97 = ptxk::rem_s32(s2, a.ne33);
      mb = a.mask + (sx(r97) * static_cast<uint64_t>(a.nb33) + sx(wmul(sbx, a.nb31))) + uint64_t{r606} * 2;
    }
    uint64_t koff[4][4][8], voff[4][4][8];
    row_offsets(a.nb11, false, koff);
    row_offsets(a.nb21, true, voff);
    Rows kr, vr;
    uint64_t tiles = 0;
    do {
      if (++tiles > (uint64_t{1} << 24)) throw Refuse{};
      if (!kr.load(mem, kb, koff, rd.k) || !vr.load(mem, vb, voff, rd.v)) return miss(__LINE__);
      uint16_t mk[128];
      if (a.mask) {
        if ((mb & 1) || !mem.load_run(mb, mk, 256, 2)) return miss(__LINE__);   // rows w*32 + 8g + i: 128 contiguous halves
        rd.mask.add(mb, 256);
      }
      for (int w = 0; w < 4; ++w) {
        uint32_t score[32];
        for (int g = 0; g < 4; ++g)
          for (int i = 0; i < 8; ++i) {
            const uint16_t* kh = kr.row(w, g, i);
            uint32_t s[8];
            for (int e = 0; e < 8; ++e) {
              uint32_t c = 0;
              for (int j = 0; j < 8; ++j) c = fma_ftz(half_to_f32(kh[8 * e + j]), q[8 * e + j], c);
              s[e] = c;
            }
            uint32_t sum = add_ftz(add_ftz(add_ftz(s[0], s[4]), add_ftz(s[2], s[6])), add_ftz(add_ftz(s[1], s[5]), add_ftz(s[3], s[7])));
            if (a.mask) sum = fma_ftz(kOne, half_to_f32(mk[w * 32 + 8 * g + i]), sum);
            score[8 * g + i] = sum;
          }
        uint32_t m[4];
        for (int g = 0; g < 4; ++g) {
          m[g] = M[w];
          for (int i = 0; i < 8; ++i) m[g] = Engine::max_ftz(m[g], add_ftz(score[8 * g + i], kLn2));
        }
        const uint32_t mnew = Engine::max_ftz(Engine::max_ftz(m[0], m[1]), Engine::max_ftz(m[2], m[3]));
        const uint32_t sc = ex2_of_diff(M[w], mnew);
        uint32_t p[32];
        for (int j = 0; j < 32; ++j) p[j] = ex2_of_diff(score[j], mnew);
        for (int l = 0; l < 32; ++l) {
          S[w][l] = fma_ftz(S[w][l], sc, p[l]);
          const int v = l >> 3, e = l & 7;
          uint32_t* ac = acc[w][l];
          for (int i = 0; i < 8; ++i) {
            const uint16_t* vh = vr.row(w, v, i) + 8 * e;
            const uint32_t kq = p[v + 4 * i];
            if (i == 0)
              for (int c = 0; c < 8; ++c) ac[c] = fma_ftz(sc, ac[c], mul_ftz(kq, half_to_f32(vh[c])));
            else
              for (int c = 0; c < 8; ++c) ac[c] = fma_ftz(kq, half_to_f32(vh[c]), ac[c]);
          }
        }
        M[w] = mnew;
      }
      r606 += r69;
      kb += kstep, vb += vstep, mb += mstep;
    } while (static_cast<int32_t>(r606) < kmax);
  }
  if (by == 0 && a.sinks) {   // the sink: every thread loads it, warp 0 uses it
    const uint64_t sa = a.sinks + sx(s3) * 4;
    uint32_t sink;
    if ((sa & 3) || !mem.load_run(sa, &sink, 4, 4)) return miss(__LINE__);
    rd.sinks.add(sa, 4);
    const uint32_t f50 = Engine::max_ftz(sink, M[0]);
    const uint32_t e0 = ex2_of_diff(sink, f50), sc = ex2_of_diff(M[0], f50);
    for (int l = 0; l < 32; ++l) {
      for (int c = 0; c < 8; ++c) acc[0][l][c] = mul_ftz(sc, acc[0][l][c]);
      S[0][l] = fma_ftz(S[0][l], sc, l == 0 ? e0 : 0u);
    }
    M[0] = f50;
  }
  uint32_t xs[32];
  for (int l = 0; l < 32; ++l) xs[l] = l < 4 ? M[l] : kHalfMaxNeg;
  const uint32_t G = butterfly_max_lane0(xs);
  uint32_t sh[1024], T[32] = {};
  for (int w = 0; w < 4; ++w) {
    const uint32_t ks = ex2_of_diff(M[w], G);
    uint32_t t[32];
    for (int l = 0; l < 32; ++l) {
      for (int c = 0; c < 8; ++c) sh[w * 256 + (l >> 3) * 64 + (l & 7) * 8 + c] = mul_ftz(ks, acc[w][l][c]);
      t[l] = mul_ftz(S[w][l], ks);
    }
    T[w] = ptxk::butterfly_lane0(t);
  }
  const uint32_t U = ptxk::butterfly_lane0(T);
  for (int tid = 0; tid < 64; ++tid) {
    uint32_t d = add_ftz(sh[tid], 0u);
    for (int mm = 1; mm < 16; ++mm) d = add_ftz(d, sh[tid + 64 * mm]);
    if (gy == 1) d = Engine::div_approx_ftz(d, U);
    out.val[tid] = d;
  }
  out.meta[0] = G, out.meta[1] = U;
  const int32_t r571 = wadd(wmul(wadd(wmul(s2, a.ne01z), sbx), a.ne02), s3);
  const uint32_t r574 = static_cast<uint32_t>(wadd(wmul(r571, static_cast<int32_t>(gy)), static_cast<int32_t>(by))) << 6;
  if (r574 > 0xFFFFFFFFu - 63) throw Refuse{};   // (the 64 outputs would wrap the kernel's 32-bit index)
  out.dst_addr = a.dst + uint64_t{r574} * 4;
  const int32_t r581 = wadd(wmul(wadd(wmul(wadd(wmul(s2, a.ne01z), sbx), a.ne02), s3), static_cast<int32_t>(gy)), static_cast<int32_t>(by));
  out.meta_addr = a.meta + uint64_t{static_cast<uint32_t>(r581)} * 8;
  return true;
}

enum class Took { Yes, Shape, Memory };

inline Took vec_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                       unsigned nthreads, std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& runs, std::string& key) {
  static constexpr uint32_t sizes[37] = {8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4, 12, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8, 4, 4, 8, 4, 4, 4, 4, 4, 8};
  if (!param_sizes_are(fn, args, sizes)) return Took::Shape;
  if (eff.block != std::array<uint32_t, 3>{32, 4, 1} || eff.cluster[0] > 1) return Took::Shape;
  VecArgs a;
  a.Q = u64_at(args, 0), a.K = u64_at(args, 1), a.V = u64_at(args, 2), a.mask = u64_at(args, 3), a.sinks = u64_at(args, 4), a.kvmax = u64_at(args, 5);
  a.dst = u64_at(args, 6), a.meta = u64_at(args, 7), a.scale = u32_at(args, 8), a.max_bias = u32_at(args, 9);
  a.ne01z = static_cast<int32_t>(u32_at(args, 15, 8)), a.ne02 = static_cast<int32_t>(u32_at(args, 16));
  a.nb01 = static_cast<int32_t>(u32_at(args, 18)), a.nb02 = static_cast<int32_t>(u32_at(args, 19)), a.nb03 = static_cast<int32_t>(u32_at(args, 20));
  a.ne11 = static_cast<int32_t>(u32_at(args, 22)), a.ne12 = static_cast<int32_t>(u32_at(args, 23));
  a.nb11 = static_cast<int32_t>(u32_at(args, 25)), a.nb12 = static_cast<int32_t>(u32_at(args, 26)), a.nb13 = static_cast<int64_t>(u64_at(args, 27));
  a.nb21 = static_cast<int32_t>(u32_at(args, 28)), a.nb22 = static_cast<int32_t>(u32_at(args, 29)), a.nb23 = static_cast<int64_t>(u64_at(args, 30));
  a.ne33 = static_cast<int32_t>(u32_at(args, 33)), a.nb31 = static_cast<int32_t>(u32_at(args, 34)), a.nb33 = static_cast<int64_t>(u64_at(args, 36));
  // setp.le.ftz max_bias, 0 takes slope 1.0; otherwise the kernel computes an alibi slope with lg2.approx (not here).
  {
    const float mb = std::bit_cast<float>(flush32(a.max_bias));
    if (!(mb <= 0.0f)) return Took::Shape;
  }
  const uint32_t gx = eff.grid[0], gy = eff.grid[1], gz = eff.grid[2];
  const uint64_t blocks = uint64_t{gx} * gy * gz;
  if (!blocks || blocks > (uint64_t{1} << 22) || gy > (1u << 24)) return Took::Shape;
  char k[160];
  std::snprintf(k, sizeof k, "vec grid=%ux%ux%u ne11=%d mask=%d sinks=%d kvmax=%d", gx, gy, gz, a.ne11, a.mask != 0, a.sinks != 0, a.kvmax != 0);
  key = k;
  std::vector<VecOut> outs(blocks);
  std::vector<VecReads> reads(std::max(1u, nthreads));
  std::atomic<uint64_t> next{0};
  std::atomic<int> failed{0};   // 1 shape, 2 memory
  const auto body = [&](unsigned wi) {
    VecReads& rd = reads[wi];
    try {
      for (;;) {
        const uint64_t b = next.fetch_add(1, std::memory_order_relaxed);
        if (b >= blocks || failed.load(std::memory_order_relaxed)) return;
        const uint32_t bx = static_cast<uint32_t>(b % gx), by = static_cast<uint32_t>((b / gx) % gy), bz = static_cast<uint32_t>(b / (uint64_t{gx} * gy));
        if (!vec_block(mem, a, gx, gy, bx, by, bz, outs[b], rd)) return void(failed.store(2));
      }
    } catch (const Refuse&) {
      failed.store(1);
    } catch (...) {
      miss(__LINE__);
      failed.store(2);
    }
  };
  const unsigned threads = static_cast<unsigned>(std::min<uint64_t>(std::max(1u, nthreads), blocks));
  if (threads <= 1) body(0);
  else run_parallel(threads, body);
  if (failed.load()) return failed.load() == 1 ? Took::Shape : Took::Memory;
  VecReads all;
  for (const VecReads& r : reads) all.join(r);
  std::vector<std::pair<uint64_t, uint64_t>> writes;
  writes.reserve(blocks * 2);
  for (const VecOut& o : outs) {
    writes.emplace_back(o.dst_addr, 256);
    if (gy != 1) writes.emplace_back(o.meta_addr, 8);
  }
  if (!ptxk::disjoint(writes)) return Took::Shape;
  for (const Range* r : {&all.q, &all.k, &all.v, &all.mask, &all.sinks, &all.kvmax})
    if (ptxk::overlaps_any(writes, *r)) return Took::Shape;
  for (const VecOut& o : outs) {
    if ((o.dst_addr & 3) || (gy != 1 && (o.meta_addr & 7))) return Took::Memory;
    runs.emplace_back(o.dst_addr, std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(o.val), reinterpret_cast<const uint8_t*>(o.val) + 256));
    if (gy != 1)
      runs.emplace_back(o.meta_addr, std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(o.meta), reinterpret_cast<const uint8_t*>(o.meta) + 8));
  }
  return Took::Yes;
}

// ---- flash_attn_combine_results<64> ------------------------------------------------------------------------------------------------

inline Took comb_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                        std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& runs, std::string& key) {
  static constexpr uint32_t sizes[4] = {8, 8, 8, 4};
  if (!param_sizes_are(fn, args, sizes)) return Took::Shape;
  if (eff.block != std::array<uint32_t, 3>{64, 1, 1} || eff.cluster[0] > 1) return Took::Shape;
  const uint64_t parts = u64_at(args, 0), meta = u64_at(args, 1), dst = u64_at(args, 2);
  const int32_t pb = static_cast<int32_t>(u32_at(args, 3));
  if (pb < 1 || pb > 4096 || eff.shared_bytes < uint64_t{8} * static_cast<uint32_t>(pb)) return Took::Shape;
  const uint32_t gx = eff.grid[0], gy = eff.grid[1], gz = eff.grid[2];
  const uint64_t blocks = uint64_t{gx} * gy * gz;
  if (!blocks || blocks > (uint64_t{1} << 22)) return Took::Shape;
  char k[96];
  std::snprintf(k, sizeof k, "combine grid=%ux%ux%u pb=%d", gx, gy, gz, pb);
  key = k;
  Range r_parts, r_meta;
  std::vector<std::pair<uint64_t, uint64_t>> writes;
  std::vector<uint32_t> m(2 * static_cast<size_t>(pb)), part(64);
  for (uint32_t bz = 0; bz < gz; ++bz)
    for (uint32_t by = 0; by < gy; ++by)
      for (uint32_t bx = 0; bx < gx; ++bx) {
        const int32_t r1 = wadd(wmul(wadd(wmul(static_cast<int32_t>(bz), static_cast<int32_t>(gx)), static_cast<int32_t>(bx)), static_cast<int32_t>(gy)),
                                static_cast<int32_t>(by));
        const int32_t r2 = wmul(r1, pb);
        const uint64_t ma = meta + (sx(r2) << 3);
        if ((ma & 3) || !mem.load_run(ma, m.data(), uint64_t{8} * static_cast<uint32_t>(pb), 4)) return Took::Memory;
        r_meta.add(ma, uint64_t{8} * static_cast<uint32_t>(pb));
        uint32_t kq = m[0];
        for (int32_t l = 1; l < pb; ++l) kq = Engine::max_ftz(kq, m[2 * l]);
        uint32_t num[64] = {}, den[64] = {};
        const uint64_t rd2 = sx(ptxk::wshl(r2, 6));
        for (int32_t l = 0; l < pb; ++l) {
          const uint32_t s = ex2_of_diff(m[2 * l], kq);
          // part[tid] at parts + 4 * (rd2 + sext(tid + 64 l)): one run of 64 floats unless tid + 64 l wraps
          const int32_t r79 = wmul(64, l);
          if (r79 > INT32_MAX - 63) throw Refuse{};
          const uint64_t pa = parts + ((rd2 + sx(r79)) << 2);
          if ((pa & 3) || !mem.load_run(pa, part.data(), 256, 4)) return Took::Memory;
          r_parts.add(pa, 256);
          for (int t = 0; t < 64; ++t) {
            num[t] = fma_ftz(s, part[t], num[t]);
            den[t] = fma_ftz(s, m[2 * l + 1], den[t]);
          }
        }
        const uint64_t da = dst + ((sx(ptxk::wshl(r1, 6))) << 2);
        if (da & 3) return Took::Memory;
        std::vector<uint8_t> b(256);
        for (int t = 0; t < 64; ++t) {
          const uint32_t v = Engine::div_approx_ftz(num[t], den[t]);
          std::memcpy(b.data() + 4 * t, &v, 4);
        }
        writes.emplace_back(da, 256);
        runs.emplace_back(da, std::move(b));
      }
  if (!ptxk::disjoint(writes) || ptxk::overlaps_any(writes, r_parts) || ptxk::overlaps_any(writes, r_meta)) return Took::Shape;
  return Took::Yes;
}

// ---- flash_attn_stream_k_fixup<64, ncols1, ncols2> -----------------------------------------------------------------------------------
//
// fattn-common.cuh: after a stream-k launch of flash_attn_ext_f16 whose blocks ended inside a tile, the block that wrote a tile's last
// part combines it with the partial results (and their max, row sum) of the blocks before it. One instance per (ncols1, ncols2); 0039
// (ptx_host_kernels_dec.inc) takes <64, 4, 2>, this one the other 21 head-size-64 instances of the library, written once from the CUDA
// source with the PTX's operations (each instance's PTX is the same sequence with other constants; the unit test runs every instance
// both ways): the integer index arithmetic in 64-bit and refused where the kernel's 32-bit arithmetic would wrap, max.ftz, sub.ftz,
// setp.ltu.ftz against -20, ex2.approx.ftz of x * log2 e, val = fma.ftz(val, scale_val, mul.ftz(add, scale_add)) for the value and the row
// sum, div.approx.ftz at the end. The 64 threads of a block differ only in their address (no shuffles), so a block is 64 lanes in step.
struct FixInstance {
  int ncols1, ncols2;
  uint64_t print;
};
// Canonical prints of the library's sm_86 PTX (tests/unit/ggml_flash_fixup.ptx.inc; the same in every module that has the instance).
constexpr FixInstance kFixInstances[] = {
    {1, 1, 0x8e7b5154fdb9661bull},  {2, 1, 0x458dbfbe79e85e8bull},  {4, 1, 0x3556a81a7fda2ff1ull},  {8, 1, 0x074aaae5e1d40408ull},
    {16, 1, 0x33fd280a8c9a907bull}, {32, 1, 0xaed4a9aceeba7b23ull}, {64, 1, 0x970c97aeb4f5fc04ull}, {1, 2, 0xe4d879737c8e7088ull},
    {2, 2, 0x942ef0cc4dc6a9a2ull},  {8, 2, 0xf3c5164e63e73805ull},  {16, 2, 0xa4c2d412edc9593dull}, {32, 2, 0x995af1aa98bcd525ull},
    {1, 4, 0x2634d29bc1da382aull},  {2, 4, 0xb5cfa3bc23453149ull},  {4, 4, 0x0404b2e2be906021ull}, {8, 4, 0x13eabb25cc6c39eeull},
    {16, 4, 0xe402f45834ab3dc2ull}, {1, 8, 0x487dbbcad1abbcc6ull},  {2, 8, 0x9b97d414a1fd9356ull}, {4, 8, 0x9401e3da2e5135d1ull},
    {8, 8, 0x0b600de83a30c06eull},
};
inline std::string fix_name(int n1, int n2) {
  return "_Z25flash_attn_stream_k_fixupILi64ELi" + std::to_string(n1) + "ELi" + std::to_string(n2) + "EEvPfPK6float2iiiii";
}
// The instance a kernel name is (nullptr: another kernel, or <64, 4, 2>, which is 0039's).
inline const FixInstance* fix_instance(const std::string& n) {
  static const std::unordered_map<std::string, const FixInstance*> by_name = [] {
    std::unordered_map<std::string, const FixInstance*> m;
    for (const FixInstance& f : kFixInstances) m.emplace(fix_name(f.ncols1, f.ncols2), &f);
    return m;
  }();
  const auto it = by_name.find(n);
  return it == by_name.end() ? nullptr : it->second;
}

inline Took fix_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                       const FixInstance& in, std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& runs, std::string& key) {
  static constexpr uint32_t sizes[7] = {8, 8, 4, 4, 4, 4, 4};
  if (!param_sizes_are(fn, args, sizes)) return Took::Shape;
  if (eff.block != std::array<uint32_t, 3>{64, 1, 1} || eff.cluster[0] > 1) return Took::Shape;
  const uint64_t dst = u64_at(args, 0), fix = u64_at(args, 1);
  const int64_t ne01 = static_cast<int32_t>(u32_at(args, 2)), ne02 = static_cast<int32_t>(u32_at(args, 3)),
                ne03 = static_cast<int32_t>(u32_at(args, 4)), ne11 = static_cast<int32_t>(u32_at(args, 5)),
                nbatch = static_cast<int32_t>(u32_at(args, 6));
  const int64_t gx = eff.grid[0], gy = eff.grid[1], gz = eff.grid[2];
  if (gx < 1 || gx > (1 << 20) || gy > 4096 || gz > 4096) return Took::Shape;
  if ((dst & 3) || (fix & 7)) return Took::Memory;
  constexpr int64_t D = 64, I32 = INT32_MAX;
  const int64_t n1 = in.ncols1, n2 = in.ncols2, ncols = n1 * n2;
  // Every quantity the kernel forms must be one its 32-bit arithmetic forms the same way: non-negative and below 2^31 (else refused).
  const auto ok = [](int64_t v) { if (v < 0 || v > I32) throw Refuse{}; return v; };
  if (nbatch <= 0 || ne01 < 0 || ne02 < 0 || ne03 < 0 || ne11 < 0) return Took::Shape;
  const int64_t iter_k = ok(ne11 + nbatch - 1) / nbatch;
  const int64_t iter_j = ok(ne01 + n1 - 1) / n1;
  const int64_t r5 = ok(iter_k * iter_j), r6 = ok(r5 * (ne02 / n2)), total = ok(r6 * ne03);
  if (iter_k == 0 || r5 == 0 || r6 == 0) return Took::Shape;
  ok(gx * 4 * ncols * (D + 1));   // (the fixup buffer's indices)
  char k[192];
  std::snprintf(k, sizeof k, "fixup<64,%d,%d> grid=%lldx%lldx%lld ne01=%lld ne02=%lld ne03=%lld ne11=%lld nb=%lld", in.ncols1, in.ncols2,
                (long long)gx, (long long)gy, (long long)gz, (long long)ne01, (long long)ne02, (long long)ne03, (long long)ne11, (long long)nbatch);
  key = k;
  const auto kbc_of = [&](int64_t b) { return b * total / gx; };   // (b >= 0: the PTX's s64 and u32 divisions give this)
  std::vector<std::pair<uint64_t, uint64_t>> writes;
  Range reads_fix;
  std::vector<uint32_t> val(64), add(64);
  for (int64_t c = 0; c < gz; ++c)
    for (int64_t j = 0; j < gy; ++j)
      for (int64_t bx = 0; bx < gx; ++bx) {
        const int64_t jc = j * n2 + c;
        const int64_t kbc0 = kbc_of(bx), kbc0_stop = kbc_of(bx + 1);
        if (kbc0 == kbc0_stop || kbc0 % iter_k == 0 || (kbc0 / iter_k == kbc0_stop / iter_k && kbc0_stop % iter_k != 0)) continue;
        const int64_t sequence = kbc0 / r6, head = (kbc0 - r6 * sequence) / r5, jt = (kbc0 - r6 * sequence - r5 * head) / iter_k;
        if (jt * n1 + j >= ne01) continue;
        const int64_t off = ok(ok(ok(sequence * ne02) * ne01) * D + ok(jt * ne02) * (n1 * D) + head * (n2 * D) + ok(j * ne02 + c) * D);
        ok(off + 63);
        const uint64_t da = dst + static_cast<uint64_t>(off) * 4;
        if (!mem.load_run(da, val.data(), 256, 4)) return Took::Memory;
        const uint64_t ma0 = fix + static_cast<uint64_t>(ok(bx * ncols + jc)) * 8;
        uint32_t mr[2];
        if (!mem.load_run(ma0, mr, 8, 8)) return Took::Memory;
        reads_fix.add(ma0, 8);
        uint32_t max_val = mr[0], rowsum = mr[1];
        int64_t bidx = bx - 1, kbc_stop = kbc0;
        for (;;) {
          if (bidx < 0) return Took::Shape;   // (llama.cpp's launches always find a block before)
          const int64_t kbc = kbc_of(bidx);
          if (kbc == kbc_stop) {
            --bidx;
            kbc_stop = kbc;
            continue;
          }
          const uint64_t aa = fix + static_cast<uint64_t>(ok(gx * 4 * ncols + bidx * ncols * D + jc * D)) * 4;
          if (!mem.load_run(aa, add.data(), 256, 4)) return Took::Memory;
          reads_fix.add(aa, 256);
          const uint64_t ma = fix + static_cast<uint64_t>(ok((gx + bidx) * ncols + jc)) * 8;
          uint32_t t2[2];
          if (!mem.load_run(ma, t2, 8, 8)) return Took::Memory;
          reads_fix.add(ma, 8);
          const uint32_t mnew = Engine::max_ftz(max_val, t2[0]);
          const uint32_t dv = sub_ftz(max_val, mnew), da2 = sub_ftz(t2[0], mnew);
          constexpr uint32_t kMinus20 = 0xC1A00000u;
          const uint32_t sv = ptxk::ltu_ftz(dv, kMinus20) ? 0u : Engine::ex2_ftz(mul_ftz(dv, kLog2e));
          const uint32_t sa = ptxk::ltu_ftz(da2, kMinus20) ? 0u : Engine::ex2_ftz(mul_ftz(da2, kLog2e));
          for (int t = 0; t < 64; ++t) val[t] = fma_ftz(val[t], sv, mul_ftz(add[t], sa));
          rowsum = fma_ftz(rowsum, sv, mul_ftz(t2[1], sa));
          if (kbc % iter_k == 0 || kbc / iter_k < kbc0 / iter_k) break;
          max_val = mnew;
          --bidx;
          kbc_stop = kbc;
        }
        std::vector<uint8_t> b(256);
        for (int t = 0; t < 64; ++t) {
          const uint32_t v = Engine::div_approx_ftz(val[t], rowsum);
          std::memcpy(b.data() + 4 * t, &v, 4);
        }
        writes.emplace_back(da, 256);
        runs.emplace_back(da, std::move(b));
      }
  // Each block reads and writes its own 64 elements of dst; no two blocks write one byte, and dst is not read as fixup data.
  if (!ptxk::disjoint(writes) || ptxk::overlaps_any(writes, reads_fix)) return Took::Shape;
  return Took::Yes;
}

// ---- flash_attn_ext_f16<64, 64, ncols1, ncols2, false, false>, ncols1 * ncols2 = 64 ----------------------------------------------------
//
// fattn-mma-f16.cuh: the prefill's attention (and granite's with ncols2 = 2), 4 warps of 16 query columns, KV tiles of 64 rows, mma.sync
// m16n8k16 for K Q^T (f32 accumulator) and for V P (f16 accumulator), stream-k over the blocks (gridDim.x) with the fixup buffer. With 64
// columns np = 1: no warp combines with another. Written from the CUDA source with the PTX's operations, per column jc = j ncols2 + c (row
// jt ncols1 + j, head head0 + c) and KV tile (64 rows from kb0 64):
//   Q        = mul.f16x2(half(scale), cvt.rn.f16(Q))  (a row past ne01: zeros)
//   KQ[i]    = the f32 mma chain of the 64 products Q[k] K[i][k] from +0, k = 0 .. 63 (kKqChain), canonical NaN; then add.ftz of the mask
//              (fma.ftz(slope = 1, m, KQ) when ncols2 = 1: the same bits); a row past the KV length (ncols2 = 1, the last tile) left out
//   lane t's max: max.ftz(old, KQ[i] + 0.6931) over i = 16 b + {2t, 2t+1, 8+2t, 9+2t} (b = 0..3, in that order), then the butterfly 2, 1
//   P[i]     = ex2.approx.ftz((KQ[i] - M) log2 e) (0 out of bounds), lane t's add.ftz(P, .) from +0 over its 16 rows in the same order
//   scale    = ex2((old - M) log2 e), 0 unless old - M >= -20;  lane t's rowsum = fma.ftz(rowsum, scale, its add)
//   VKQ[d]   = mul.f16x2(VKQ[d], half(scale)), then per 16 rows the f16 mma: from the f16 accumulator, the f32 chain of half(P[i]) V[i][d]
//              in row order (kVkqChain), rounded to f16 once (canonical NaN)
// and at the end rowsum = (r0 + r2) + (r1 + r3) (add.ftz, the butterfly), out[d] = add.ftz(float(VKQ[d]), 0), divided (div.approx.ftz) by
// the rowsum when the block has the whole tile, else stored with (max, rowsum) for flash_attn_stream_k_fixup (needs_fixup: to dst and the
// meta at blockIdx.x, is_fixup: to the fixup data and the meta at gridDim.x + blockIdx.x). THE MMA ORDER is turbo's (the interpreter's
// mma.sync under CPU turbo: products of f16 summed by fma in k order from the accumulator, an f16 accumulator rounded once): measured, not
// assumed, by the unit test's order probes (VGPU_TURBO_FLASH_ORDER=1), which recover both chains from the interpreter for each instance.
// So the path is taken only under turbo's sum (tc86::turbo_cpu(): a VGPU_TC_EXACT the user set keeps the card's model, and the interpreter).
// Refused: sinks, alibi (ncols2 = 1 with max_bias > 0), no mask with ncols2 > 1, gridDim.y or .z > 1, a host without AVX2/FMA/F16C.
struct MmaInstance {
  int ncols1, ncols2;
  uint64_t print;
};
// Canonical prints of the library's sm_86 PTX (tests/unit/ggml_flash_mma.ptx.inc).
constexpr MmaInstance kMmaInstances[] = {{64, 1, 0x12fa182eb12b2b0cull}, {32, 2, 0x0bf7451961b329ceull}};
inline std::string mma_name(int n1, int n2) {
  return "_Z18flash_attn_ext_f16ILi64ELi64ELi" + std::to_string(n1) + "ELi" + std::to_string(n2) +
         "ELb0ELb0EEvPKcS1_S1_S1_S1_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil";
}
inline const MmaInstance* mma_instance(const std::string& n) {
  static const std::unordered_map<std::string, const MmaInstance*> by_name = [] {
    std::unordered_map<std::string, const MmaInstance*> m;
    for (const MmaInstance& f : kMmaInstances) m.emplace(mma_name(f.ncols1, f.ncols2), &f);
    return m;
  }();
  const auto it = by_name.find(n);
  return it == by_name.end() ? nullptr : it->second;
}
// The mma chains (measured: the unit test's order_probe). KQ: chain position p takes k = kKqChain(p) of the 64; VKQ: each mma of 16 rows
// takes row 16 b + kVkqChain(p).
constexpr int kKqChain(int p) { return p; }
constexpr int kVkqChain(int p) { return p; }

// mul.f16x2 as the interpreter makes it: the exact product rounded once (a NaN the canonical 0x7fff).
inline uint16_t f16_mul(uint16_t a, uint16_t b) {
  return Engine::cvt_rn_f16(std::bit_cast<uint32_t>(std::bit_cast<float>(half_to_f32(a)) * std::bit_cast<float>(half_to_f32(b))));
}

struct MmaArgs {
  uint64_t Q, K, V, mask, kvmax, dst, meta;
  uint32_t scale;
  uint32_t ne01_mp, ne01_l, ne01z;
  int64_t ne02, ne03, nb01, nb02, nb03, ne11, ne12, nb11, nb12, nb13, nb21, nb22, nb23, ne33, nb31, nb33;
  int64_t n1, n2, gx, iter_k, iter_j, total;
};
struct MmaReads {
  Range q, k, v, mask, kvmax;
  void join(const MmaReads& o) {
    for (auto [a, b] : {std::pair{&q, &o.q}, {&k, &o.k}, {&v, &o.v}, {&mask, &o.mask}, {&kvmax, &o.kvmax}})
      if (b->lo < b->hi) a->add(b->lo, b->hi - b->lo);
  }
};
// A worker's tiles: Q (halves as floats) [jc][k], K transposed [k][i], V [i][d], KQ then P [jc][i], the f16 VKQ [jc][d].
struct MmaWork {
  alignas(32) float q[64][64], kt[64][64], v[64][64], kq[64][64], ph[64][64];
  alignas(32) uint16_t vkq[64][64];
  uint32_t kqmax[64], rs[64][4];
  std::vector<uint16_t> row;
};

// The integer quantities the kernel forms in 32 bits must be non-negative and below 2^31 (else refused, as a wrap would differ).
inline int64_t ok32(int64_t v) {
  if (v < 0 || v > INT32_MAX) throw Refuse{};
  return v;
}

__attribute__((target("avx2,fma,f16c"))) inline void mma_kq(MmaWork& w) {
  for (int jc = 0; jc < 64; ++jc)
    for (int i0 = 0; i0 < 64; i0 += 8) {
      __m256 acc = _mm256_setzero_ps();
      for (int p = 0; p < 64; ++p) {
        const int k = kKqChain(p);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(w.q[jc][k]), _mm256_load_ps(&w.kt[k][i0]), acc);
      }
      const __m256 nan = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
      _mm256_store_ps(&w.kq[jc][i0], _mm256_blendv_ps(acc, nan, _mm256_cmp_ps(acc, acc, _CMP_UNORD_Q)));
    }
}
__attribute__((target("avx2,fma,f16c"))) inline void mma_vkq(MmaWork& w) {
  const __m256 nan = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  for (int jc = 0; jc < 64; ++jc)
    for (int d0 = 0; d0 < 64; d0 += 8) {
      __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&w.vkq[jc][d0]));
      for (int b = 0; b < 4; ++b) {
        __m256 acc = _mm256_cvtph_ps(h);
        for (int p = 0; p < 16; ++p) {
          const int i = 16 * b + kVkqChain(p);
          acc = _mm256_fmadd_ps(_mm256_set1_ps(w.ph[jc][i]), _mm256_load_ps(&w.v[i][d0]), acc);
        }
        h = _mm256_cvtps_ph(_mm256_blendv_ps(acc, nan, _mm256_cmp_ps(acc, acc, _CMP_UNORD_Q)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      }
      _mm_storeu_si128(reinterpret_cast<__m128i*>(&w.vkq[jc][d0]), h);
    }
}

// One process_tile: the 64 columns of tile jt of head group zt of `seq`, KV tiles kb0_start .. (at least one); its stores go to `runs`.
inline bool mma_tile(MemoryManager& mem, const MmaArgs& a, int64_t bx, int64_t seq, int64_t zt, int64_t jt, int64_t kb0_start, int64_t kb0_stop,
                     bool needs_fixup, bool is_fixup, MmaWork& w, MmaReads& rd, std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& runs) {
  constexpr uint32_t kMinus20 = 0xC1A00000u, kOff = 0x3F316F00u;   // SOFTMAX_FTZ_THRESHOLD, FATTN_KQ_MAX_OFFSET (0.6931f)
  const int64_t n1 = a.n1, n2 = a.n2, head0 = zt * n2;
  const int64_t gqa = a.ne02 / a.ne12;
  if (gqa <= 0) throw Refuse{};
  // Q: rows jt n1 + j of heads head0 + c, as the kernel's int offsets make them
  const uint64_t qbase = a.Q + static_cast<uint64_t>(ok32(a.nb03 * seq)) + static_cast<uint64_t>(ok32(a.nb02 * head0));
  const int64_t sq1 = a.nb01 / 8, sq2 = a.nb02 / 8;
  const uint16_t sh = Engine::cvt_rn_f16(a.scale);
  uint32_t qrow[64];
  for (int jc = 0; jc < 64; ++jc) {
    const int64_t j = jc / n2, c = jc % n2, row = ok32(jt * n1 + j);
    if (row < static_cast<int64_t>(static_cast<int32_t>(a.ne01z))) {
      const uint64_t qa = qbase + static_cast<uint64_t>(ok32(ok32(row * sq1) + ok32(c * sq2))) * 8;
      if ((qa & 7) || !mem.load_run(qa, qrow, 256, 8)) return miss(__LINE__);
      rd.q.add(qa, 256);
      for (int k = 0; k < 64; ++k) w.q[jc][k] = std::bit_cast<float>(half_to_f32(f16_mul(sh, Engine::cvt_rn_f16(qrow[k]))));
    } else {
      for (int k = 0; k < 64; ++k) w.q[jc][k] = 0.0f;
    }
    w.kqmax[jc] = kHalfMaxNeg;
    for (int t = 0; t < 4; ++t) w.rs[jc][t] = 0;
    for (int d = 0; d < 64; ++d) w.vkq[jc][d] = 0;
  }
  const int64_t kvh = head0 / gqa;
  const uint64_t kbase = a.K + static_cast<uint64_t>(a.nb13 * seq) + static_cast<uint64_t>(ok32(a.nb12 * kvh));
  const uint64_t vbase = a.V + static_cast<uint64_t>(a.nb23 * seq) + static_cast<uint64_t>(ok32(a.nb22 * kvh));
  const int64_t sk = a.nb11 / 4, sv = a.nb21 / 4, sm = a.nb31 / 2;
  const bool has_mask = a.mask != 0;
  const uint64_t mbase = has_mask ? a.mask + static_cast<uint64_t>(a.nb33 * (seq % a.ne33)) : 0;
  const bool oob = n2 == 1;
  const int64_t kb0_last = std::max(kb0_start, kb0_stop - 1);
  uint16_t mrow[64][64];
  for (int64_t kb0 = kb0_start; kb0 <= kb0_last; ++kb0) {
    const int64_t k0 = ok32(kb0 * 64);
    const int64_t sup = oob && kb0 == kb0_last ? a.ne11 - k0 : 64;
    const auto in = [&](int i) { return !oob || i < sup; };
    // K and V rows (zeros past the bound), the mask rows (zeros past the bound)
    for (int i = 0; i < 64; ++i) {
      if (!in(i)) {
        for (int k = 0; k < 64; ++k) w.kt[k][i] = 0.0f, w.v[i][k] = 0.0f;
        continue;
      }
      const uint64_t ka = kbase + static_cast<uint64_t>(k0 * sk + ok32(i * sk)) * 4, va = vbase + static_cast<uint64_t>(k0 * sv + ok32(i * sv)) * 4;
      uint16_t kr[64], vr[64];
      if ((ka & 3) || (va & 3) || !mem.load_run(ka, kr, 128, 4) || !mem.load_run(va, vr, 128, 4)) return miss(__LINE__);
      rd.k.add(ka, 128), rd.v.add(va, 128);
      for (int k = 0; k < 64; ++k) w.kt[k][i] = std::bit_cast<float>(half_to_f32(kr[k])), w.v[i][k] = std::bit_cast<float>(half_to_f32(vr[k]));
    }
    if (has_mask)
      for (int64_t j = 0; j < n1; ++j) {
        const uint32_t n = static_cast<uint32_t>(ok32(jt * n1 + j));
        const int64_t jv = n - ptxk::fastdiv(n, a.ne01_mp, a.ne01_l) * a.ne01z;
        const uint64_t ma = mbase + static_cast<uint64_t>(k0 + ok32(static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(jv))) * sm)) * 2;
        if ((ma & 1) || !mem.load_run(ma, mrow[j], 128, 2)) return miss(__LINE__);
        rd.mask.add(ma, 128);
        for (int i = 0; i < 64; ++i)
          if (!in(i)) mrow[j][i] = 0;
      }
    mma_kq(w);
    for (int jc = 0; jc < 64; ++jc) {
      uint32_t* kq = reinterpret_cast<uint32_t*>(w.kq[jc]);
      if (has_mask)
        for (int i = 0; i < 64; ++i) kq[i] = add_ftz(kq[i], half_to_f32(mrow[jc / n2][i]));
      uint32_t m[4];
      for (int t = 0; t < 4; ++t) {
        m[t] = w.kqmax[jc];
        for (int b = 0; b < 4; ++b)
          for (int e : {2 * t, 2 * t + 1, 8 + 2 * t, 9 + 2 * t})
            if (in(16 * b + e)) m[t] = Engine::max_ftz(m[t], add_ftz(kq[16 * b + e], kOff));
      }
      const uint32_t M = Engine::max_ftz(Engine::max_ftz(m[0], m[2]), Engine::max_ftz(m[1], m[3]));
      uint32_t add[4] = {0, 0, 0, 0};
      for (int t = 0; t < 4; ++t)
        for (int b = 0; b < 4; ++b)
          for (int e : {2 * t, 2 * t + 1, 8 + 2 * t, 9 + 2 * t}) {
            const int i = 16 * b + e;
            uint32_t p = 0;
            if (in(i)) p = ex2_of_diff(kq[i], M), add[t] = add_ftz(p, add[t]);
            w.ph[jc][i] = std::bit_cast<float>(half_to_f32(Engine::cvt_rn_f16(p)));
          }
      const uint32_t diff = sub_ftz(w.kqmax[jc], M);
      const uint32_t s = ptxk::ltu_ftz(diff, kMinus20) ? 0u : Engine::ex2_ftz(mul_ftz(diff, kLog2e));
      for (int t = 0; t < 4; ++t) w.rs[jc][t] = fma_ftz(w.rs[jc][t], s, add[t]);
      w.kqmax[jc] = M;
      const uint16_t hs = Engine::cvt_rn_f16(s);
      for (int d = 0; d < 64; ++d) w.vkq[jc][d] = f16_mul(w.vkq[jc][d], hs);
    }
    mma_vkq(w);
  }
  // the stores
  const uint64_t dbase = a.dst + uint64_t{static_cast<uint32_t>(static_cast<uint32_t>(seq) * a.ne01z * static_cast<uint32_t>(a.ne02) +
                                                                static_cast<uint32_t>(head0)) * 32u} * 8;
  if (a.ne01z > INT32_MAX || uint64_t{static_cast<uint64_t>(seq)} * a.ne01z * static_cast<uint64_t>(a.ne02) + static_cast<uint64_t>(head0) >= (uint64_t{1} << 27))
    throw Refuse{};
  for (int jc = 0; jc < 64; ++jc) {
    const uint32_t rowsum = add_ftz(add_ftz(w.rs[jc][0], w.rs[jc][2]), add_ftz(w.rs[jc][1], w.rs[jc][3]));
    const uint32_t meta[2] = {w.kqmax[jc], rowsum};
    if (needs_fixup || is_fixup) {
      const uint64_t ma = a.meta + static_cast<uint64_t>(ok32(((is_fixup ? a.gx : 0) + bx) * 64 + jc)) * 8;
      runs.emplace_back(ma, std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(meta), reinterpret_cast<const uint8_t*>(meta) + 8));
    }
    const int64_t j = jc / n2, c = jc % n2, row = jt * n1 + j;
    if (!is_fixup && row >= static_cast<int64_t>(static_cast<int32_t>(a.ne01z))) continue;
    uint32_t val[64];
    for (int d = 0; d < 64; ++d) {
      val[d] = add_ftz(half_to_f32(w.vkq[jc][d]), 0);
      if (!needs_fixup && !is_fixup) val[d] = Engine::div_approx_ftz(val[d], rowsum);
    }
    const uint64_t da = is_fixup ? a.meta + static_cast<uint64_t>(ok32(a.gx * 128 + bx * 64 * 32 + jc * 32)) * 8
                                 : dbase + static_cast<uint64_t>(ok32(ok32(row * a.ne02 + c) * 32)) * 8;
    runs.emplace_back(da, std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(val), reinterpret_cast<const uint8_t*>(val) + 256));
  }
  return true;
}

// The stream-k walk of one block (flash_attn_ext_f16's body).
inline bool mma_block(MemoryManager& mem, const MmaArgs& a, int64_t bx, MmaWork& w, MmaReads& rd,
                      std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& runs) {
  const int64_t r1 = a.iter_k * a.iter_j, r2 = r1 * (a.ne02 / a.n2);
  int64_t kbc = bx * a.total / a.gx;
  const int64_t kbc_stop = (bx + 1) * a.total / a.gx;
  int64_t kb0_start = kbc % a.iter_k, kb0_stop = std::min(a.iter_k, kb0_start + kbc_stop - kbc);
  const auto at = [&](int64_t& seq, int64_t& zt, int64_t& jt) {
    seq = kbc / r2;
    zt = (kbc - r2 * seq) / r1;
    jt = (kbc - r2 * seq - r1 * zt) / a.iter_k;
    if (a.kvmax) {
      const uint64_t ka = a.kvmax + static_cast<uint64_t>(ok32(seq * a.iter_j + jt)) * 4;
      int32_t v;
      if ((ka & 3) || !mem.load_run(ka, &v, 4, 4)) return false;
      rd.kvmax.add(ka, 4);
      kb0_stop = std::min<int64_t>(kb0_stop, v / 64);
    }
    return true;
  };
  while (kbc < kbc_stop && kb0_stop == a.iter_k) {
    int64_t seq, zt, jt;
    if (!at(seq, zt, jt)) return miss(__LINE__);
    if (!mma_tile(mem, a, bx, seq, zt, jt, kb0_start, kb0_stop, kb0_start != 0, false, w, rd, runs)) return false;
    kbc += a.iter_k;
    kbc -= kbc % a.iter_k;
    kb0_start = 0;
    kb0_stop = std::min(a.iter_k, kbc_stop - kbc);
  }
  if (kbc >= kbc_stop) return true;
  int64_t seq, zt, jt;
  if (!at(seq, zt, jt)) return miss(__LINE__);
  return mma_tile(mem, a, bx, seq, zt, jt, kb0_start, kb0_stop, false, true, w, rd, runs);
}

inline Took mma_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                       const MmaInstance& in, unsigned nthreads, std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& runs, std::string& key) {
  static constexpr uint32_t sizes[37] = {8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4, 12, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8, 4, 4, 8, 4, 4, 4, 4, 4, 8};
  if (!param_sizes_are(fn, args, sizes)) return Took::Shape;
  if (eff.block != std::array<uint32_t, 3>{32, 4, 1} || eff.cluster[0] > 1 || eff.grid[1] != 1 || eff.grid[2] != 1) return Took::Shape;
  static const bool cpu = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
  if (!cpu) return Took::Shape;
  MmaArgs a;
  a.Q = u64_at(args, 0), a.K = u64_at(args, 1), a.V = u64_at(args, 2), a.mask = u64_at(args, 3), a.kvmax = u64_at(args, 5);
  a.dst = u64_at(args, 6), a.meta = u64_at(args, 7), a.scale = u32_at(args, 8);
  if (u64_at(args, 4)) return Took::Shape;   // sinks
  const auto s32 = [&](size_t i, size_t off = 0) { return static_cast<int64_t>(static_cast<int32_t>(u32_at(args, i, off))); };
  a.ne01_mp = u32_at(args, 15), a.ne01_l = u32_at(args, 15, 4), a.ne01z = u32_at(args, 15, 8);
  a.ne02 = s32(16), a.ne03 = s32(17), a.nb01 = s32(18), a.nb02 = s32(19), a.nb03 = s32(20), a.ne11 = s32(22), a.ne12 = s32(23);
  a.nb11 = s32(25), a.nb12 = s32(26), a.nb13 = static_cast<int64_t>(u64_at(args, 27)), a.nb21 = s32(28), a.nb22 = s32(29);
  a.nb23 = static_cast<int64_t>(u64_at(args, 30)), a.ne33 = s32(33), a.nb31 = s32(34), a.nb33 = static_cast<int64_t>(u64_at(args, 36));
  a.n1 = in.ncols1, a.n2 = in.ncols2, a.gx = eff.grid[0];
  if (in.ncols2 == 1 && !(std::bit_cast<float>(flush32(u32_at(args, 9))) <= 0.0f)) return Took::Shape;   // alibi
  if (in.ncols2 > 1 && !a.mask) return Took::Shape;
  if (a.mask && a.ne33 <= 0) return Took::Shape;
  if (a.ne02 <= 0 || a.ne03 <= 0 || a.ne12 <= 0 || a.ne11 <= 0 || a.ne01z == 0 || a.ne01z > INT32_MAX || a.ne02 % a.n2 || a.gx < 1)
    return Took::Shape;
  if (a.nb01 < 0 || a.nb02 < 0 || a.nb03 < 0 || a.nb11 < 0 || a.nb12 < 0 || a.nb13 < 0 || a.nb21 < 0 || a.nb22 < 0 || a.nb23 < 0 || a.nb31 < 0 ||
      a.nb33 < 0)
    return Took::Shape;
  // the mask row a launch reads must be what fastmodulo makes of it: the ne01 the kernel was given with its own magic numbers
  try {
    a.iter_k = ok32(a.ne11 + 63) / 64;
    a.iter_j = (int64_t{a.ne01z} + a.n1 - 1) / a.n1;
    a.total = ok32(ok32(ok32(a.iter_k * a.iter_j) * (a.ne02 / a.n2)) * a.ne03);
  } catch (const Refuse&) {
    return Took::Shape;
  }
  if (!a.total) return Took::Shape;
  char k[200];
  std::snprintf(k, sizeof k, "mma<64,%d,%d> grid=%lld ne01=%u ne02=%lld ne03=%lld ne11=%lld mask=%d kvmax=%d", in.ncols1, in.ncols2,
                (long long)a.gx, a.ne01z, (long long)a.ne02, (long long)a.ne03, (long long)a.ne11, a.mask != 0, a.kvmax != 0);
  key = k;
  const uint64_t blocks = eff.grid[0];
  std::vector<std::vector<std::pair<uint64_t, std::vector<uint8_t>>>> outs(blocks);
  const unsigned threads = static_cast<unsigned>(std::min<uint64_t>(std::max(1u, nthreads), blocks));
  std::vector<MmaReads> reads(threads);
  std::atomic<uint64_t> next{0};
  std::atomic<int> failed{0};   // 1 shape, 2 memory
  const auto body = [&](unsigned wi) {
    auto w = std::make_unique<MmaWork>();
    try {
      for (;;) {
        const uint64_t b = next.fetch_add(1, std::memory_order_relaxed);
        if (b >= blocks || failed.load(std::memory_order_relaxed)) return;
        if (!mma_block(mem, a, static_cast<int64_t>(b), *w, reads[wi], outs[b])) return void(failed.store(2));
      }
    } catch (const Refuse&) {
      failed.store(1);
    } catch (...) {
      miss(__LINE__);
      failed.store(2);
    }
  };
  if (threads <= 1) body(0);
  else run_parallel(threads, body);
  if (failed.load()) return failed.load() == 1 ? Took::Shape : Took::Memory;
  MmaReads all;
  for (const MmaReads& r : reads) all.join(r);
  std::vector<std::pair<uint64_t, uint64_t>> writes;
  for (const auto& o : outs)
    for (const auto& [addr, bytes] : o) {
      if (addr & 7) return Took::Memory;
      writes.emplace_back(addr, bytes.size());
    }
  if (!ptxk::disjoint(writes)) return Took::Shape;
  for (const Range* r : {&all.q, &all.k, &all.v, &all.mask, &all.kvmax})
    if (ptxk::overlaps_any(writes, *r)) return Took::Shape;
  for (auto& o : outs)
    for (auto& run : o) runs.push_back(std::move(run));
  return Took::Yes;
}

// ---- the question --------------------------------------------------------------------------------------------------------------------

inline bool try_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                       const DeviceProfile& profile, const LaunchEnv& env, bool plain, unsigned nthreads, LaunchStats& stats) {
  const std::string& n = fn.name;
  // (every other kernel leaves after a look at four characters)
  if (n.size() < 40 || n[0] != '_' || n[1] != 'Z' || !((n[2] == '1' && n[3] == '8') || (n[2] == '2' && (n[3] == '6' || n[3] == '5'))))
    return false;
  const FixInstance* fx = n[3] == '5' ? fix_instance(n) : nullptr;
  const MmaInstance* mx = n[3] == '8' && n[19] == 'f' ? mma_instance(n) : nullptr;
  const int which = n == kVecName ? kVec : n == kCombName ? kComb : fx ? kFix : mx ? kMma : -1;
  if (which < 0) return false;
  pending().armed = false;
  if (!vgpu::simd::turbo::cpu_turbo_enabled() || !enabled()) return false;
  const int m = ptxk::mode();
  if (m == 0) return false;
  Tally& t = tally();
  const uint64_t print = print_of(fn);
  const bool proved = ptxk::same_kernel(which == kVec ? kVecPrint : which == kComb ? kCombPrint : fx ? fx->print : mx->print, print);
  if (!proved && !ptxk::try_other_builds()) {
    ptxk::note_other_build(n, print);
    t.other_build[which].fetch_add(1, std::memory_order_relaxed);
    if (const char* v = std::getenv("VGPU_TURBO_FLASH_TRACE"); v && *v && *v != '0') {
      static std::atomic<int> said{0};
      if (said.fetch_add(1) < 8)
        std::fprintf(stderr, "[vgpu][turbo] flash: %s has canonical print 0x%016llx, not the known build's\n", n.c_str(), (unsigned long long)print);
    }
    return false;
  }
  if (off_print(print)) {
    t.off[which].fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  if (!plain || (m == 1 && ptxkp::diagnostic_on(env, mem)) || !vgpu::mufu::enabled() || (profile.warp_size && profile.warp_size != 32) ||
      (mx && !vgpu::exec::tc86::turbo_cpu())) {   // (the mma's sum must be turbo's: a VGPU_TC_EXACT the user set keeps the card's model)
    t.diagnostics[which].fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  std::vector<std::pair<uint64_t, std::vector<uint8_t>>> runs;
  std::string key;
  Took took = Took::Shape;
  try {
    took = which == kVec    ? vec_launch(fn, eff, args, mem, nthreads, runs, key)
           : which == kComb ? comb_launch(fn, eff, args, mem, runs, key)
           : fx             ? fix_launch(fn, eff, args, mem, *fx, runs, key)
                            : mma_launch(fn, eff, args, mem, *mx, nthreads, runs, key);
  } catch (const Refuse&) {
    took = Took::Shape;
  } catch (...) {
    took = Took::Memory;
  }
  if (took != Took::Yes) {
    (took == Took::Shape ? t.shape[which] : t.memory[which]).fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  if (const char* v = std::getenv("VGPU_TURBO_FLASH_TEST_FLIP"); v && v[0] == '1' && !runs.empty() && !runs[0].second.empty())
    runs[0].second[0] ^= 1;   // (tests only: a host result made wrong on purpose, which the check must catch)
  char pk[32];
  std::snprintf(pk, sizeof pk, "print=%016llx ", (unsigned long long)print);
  key = pk + key;
  bool check = m == 3;
  if (!check) {
    std::lock_guard<std::mutex> lock(keys_mu());
    check = ptxk::check_launch(keys()[key]++, check_count(), proved);
  }
  if (check) {   // the interpreter runs the launch; verify_pending compares
    Pending& p = pending();
    p.armed = true, p.which = which, p.print = print, p.key = key, p.runs = std::move(runs);
    return false;
  }
  for (const auto& [addr, bytes] : runs)
    if (!mem.store_run(addr, bytes.data(), bytes.size(), 4)) {   // (checked above: the first store fails or none)
      t.memory[which].fetch_add(1, std::memory_order_relaxed);
      return false;
    }
  stats = LaunchStats{};
  stats.blocks = uint64_t{eff.grid[0]} * eff.grid[1] * eff.grid[2];
  stats.warps = stats.blocks * ((uint64_t{eff.block[0]} * eff.block[1] * eff.block[2] + 31) / 32);
  t.taken[which].fetch_add(1, std::memory_order_relaxed);
  return true;
}

}  // namespace ptxfa
