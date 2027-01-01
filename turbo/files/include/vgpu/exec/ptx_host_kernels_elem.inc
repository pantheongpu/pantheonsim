// Turbo (patch 0040, docs/ergo-ptxpre.md): the small llama.cpp kernels a prefill step runs between its matrix products, as host code.
// Included by ptx_host_kernels_prefill.inc inside namespace ptxkp (its recognition, switches, diagnostics, check mode, log and memory
// helpers apply unchanged). Ollama v0.21.0, cuda_v13 libggml-cuda.so, sm_86 PTX; each is taken only with its fingerprint.
//
//   k_bin_bcast<op_mul | op_add, float, float, float, const float*>   binbcast.cu: dst = src0 (op) src1, src1 broadcast
//   rms_norm_f32<256 | 1024, do_multiply = true, do_add = false>      norm.cu: dst = x * rsqrt(mean(x^2) + eps) * mul, mul broadcast
//   scale_f32                                                        scale.cu: dst = x * scale + bias
//   convert_unary<half, float> and <float, half>                     convert.cu: dst = (float) src, (half) src
//
// SAME BITS. Each element is the kernel's own operations on the same operands in the same order, with the engine's float rules on the
// bits (ptxk::mul_ftz, add_ftz, fma_ftz: .ftz flushes, a NaN result is 0x7FFFFFFF):
//   k_bin_bcast    mul.ftz(a, b) / add.ftz(a, b); a = 0 when src0 is null (the kernel's own test), b = src1[i0 mod ne10 + offset].
//   scale_f32      fma.rn.ftz(x, scale, bias).
//   convert_unary  cvt.f32.f16 (ptxk::half_to_f32, 0031's) and cvt.rn.f16.f32 (f32_to_f16_rn below: round to nearest even, subnormal
//                  halves kept, 65520 and above to infinity, a NaN to 0x7FFF: the interpreter's double_to_f16 of the float).
//   rms_norm_f32   per thread t of the block, s_t = fma.rn.ftz(x, x, s_t) over x[t], x[t + B], ... in rising order from +0; the warp's
//                  butterfly (xor 16, 8, 4, 2, 1; add.ftz) gives lane 0's value, which goes to s_sum[warp]; then every warp reads
//                  s_sum[lane] (B = 256: lanes 8 to 31 read 0) and does the butterfly again. scale = rsqrt.approx.ftz(add.ftz(
//                  div.approx.ftz(sum, cvt.rn.f32.s32(ncols)), eps)) is NOT rewritten: the kernel's own four instructions run in the
//                  interpreter over the rows' sums (rms_scale_text()), as 0031 does for its activation. dst = mul.ftz(mul.ftz(scale, x),
//                  mul[...]).
// The integer index arithmetic is the kernel's, widths included (32-bit wrap where it computes in 32 bits; ggml's fastdiv, ptxk::fastdiv).
// Two elements stored to one address, an output over an input other than element-for-element in place (each element read and then
// written by one thread, which is what in-place ggml ops do), or an index that would wrap where the kernel's would not: the interpreter.

constexpr char kBinMul[] =
    "_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_mulEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3_";
constexpr char kBinAdd[] =
    "_Z11k_bin_bcastIXadL_ZN42_INTERNAL_0c5e4959_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_iii5uint3SB_SB_SB_SB_iiiiiiiiiDpT3_";
constexpr char kRms1024[] = "_Z12rms_norm_f32ILi1024ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_";
constexpr char kRms256[] = "_Z12rms_norm_f32ILi256ELb1ELb0EEvPKfPfilllfS1_lll5uint3S3_S3_S3_S1_lllS3_S3_S3_S3_";
constexpr char kScale[] = "_Z9scale_f32PKfPfffl";
constexpr char kCvtH2F[] = "_Z13convert_unaryI6__halffEvPKvPT0_llllll";
constexpr char kCvtF2H[] = "_Z13convert_unaryIf6__halfEvPKvPT0_llllll";

// cvt.rn.f16.f32 as the interpreter does it (double_to_f16 of the float, nearest even).
inline uint16_t f32_to_f16_rn(uint32_t b) {
  const uint32_t sign = (b >> 16) & 0x8000u, mag = b & 0x7FFFFFFFu;
  if (mag > 0x7F800000u) return 0x7FFF;
  if (mag >= 0x477FF000u) return static_cast<uint16_t>(sign | 0x7C00u);   // 65520 and above, infinity
  const uint32_t e = mag >> 23;
  if (e >= 113) {   // a normal half before rounding
    uint32_t m = (mag & 0x7FFFFFu) >> 13, e16 = e - 112;
    const uint32_t rest = mag & 0x1FFFu;
    if (rest > 0x1000u || (rest == 0x1000u && (m & 1))) ++m;
    if (m == 1024) m = 0, ++e16;
    if (e16 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (e16 << 10) | m);
  }
  // Subnormal half or zero: units of 2^-24, nearest even (exact in double; a result of 1024 is the smallest normal's encoding).
  const double q = std::nearbyint(static_cast<double>(std::bit_cast<float>(mag)) * 16777216.0);
  return static_cast<uint16_t>(sign | static_cast<uint32_t>(q));
}

struct Fd {   // ggml's uint3 fastdiv values: (multiplier, shift, divisor)
  uint32_t mp = 0, l = 0, d = 0;
};
inline Fd read_fd(const std::vector<uint8_t>& a) {
  Fd f;
  std::memcpy(&f.mp, a.data(), 4), std::memcpy(&f.l, a.data() + 4, 4), std::memcpy(&f.d, a.data() + 8, 4);
  return f;
}
inline uint32_t fd_div(uint32_t n, const Fd& f) { return ptxk::fastdiv(n, f.mp, f.l); }
inline uint32_t fd_mod(uint32_t n, const Fd& f) { return n - fd_div(n, f) * f.d; }

inline bool params_are(const ptx::EntryFn& fn, const std::vector<std::vector<uint8_t>>& args, std::initializer_list<uint32_t> sizes) {
  if (fn.params.size() != sizes.size() || args.size() != sizes.size()) return false;
  size_t i = 0;
  for (uint32_t s : sizes) {
    if (fn.params[i].size != s || args[i].size() != s || fn.params[i].local_mem) return false;
    ++i;
  }
  return true;
}
template <class T>
inline T arg_as(const std::vector<std::vector<uint8_t>>& args, size_t i) {
  T v{};
  std::memcpy(&v, args[i].data(), sizeof v);
  return v;
}

// A list of output runs [addr, addr + len) that must not meet each other, and input runs they must not meet unless the very same run.
struct Spans {
  std::vector<std::pair<uint64_t, uint64_t>> out;            // (addr, len) in bytes
  struct In {
    uint64_t addr, len;
    int64_t same;   // the output run it may equal (element for element in place), or -1
  };
  std::vector<In> in;
  bool ok() {
    std::vector<std::pair<uint64_t, uint64_t>> o = out;
    std::sort(o.begin(), o.end());
    for (size_t i = 1; i < o.size(); ++i)
      if (o[i].first < o[i - 1].first + o[i - 1].second) return false;
    for (const In& e : in) {
      const uint64_t a = e.addr, len = e.len;
      const int64_t same = e.same;
      if (!len) continue;
      if (same >= 0 && out[size_t(same)].first == a && out[size_t(same)].second == len) continue;
      // binary search the sorted outputs for one that meets [a, a + len)
      auto it = std::upper_bound(o.begin(), o.end(), std::make_pair(a + len, uint64_t{0}));
      if (it != o.begin()) {
        --it;
        if (it->first + it->second > a && it->second) return false;
      }
    }
    return true;
  }
};

// Element-wise work is cheap: rows in parallel only when there are many elements.
template <class F>
inline void for_rows(unsigned nthreads, uint64_t rows, uint64_t elems, F&& f) {
  const unsigned threads = static_cast<unsigned>(std::min<uint64_t>({nthreads ? nthreads : 1u, rows, elems / 65536 + 1}));
  if (threads <= 1) {
    for (uint64_t r = 0; r < rows; ++r) f(r);
    return;
  }
  std::atomic<uint64_t> next{0};
  run_parallel(threads, [&](unsigned) {
    for (uint64_t r; (r = next.fetch_add(1, std::memory_order_relaxed)) < rows;) f(r);
  });
}

// The common tail: the computed runs stored (or handed to check mode), the launch's stats.
inline bool finish_elem(Kind kind, MemoryManager& mem, const LaunchConfig& eff, bool check, LaunchStats& stats,
                        std::vector<std::pair<uint64_t, std::vector<uint32_t>>>& words,
                        std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& bytes) {
  Tally& t = tally();
  if (check) {
    Pending& p = pending();
    p.runs = std::move(words), p.bytes = std::move(bytes);
    p.armed = true, p.kind = kind, p.mmq_x = 0, p.nc = false;
    return false;
  }
  for (const auto& [at, w] : words)
    if (!w.empty() && !store_split(mem, at, w.data(), 4 * w.size(), 4)) {
      t.memory.fetch_add(1, std::memory_order_relaxed);
      log_line("interpreter-memory", kind, 0, false);
      return false;
    }
  for (const auto& [at, b] : bytes)
    if (!b.empty() && !store_split(mem, at, b.data(), b.size(), 2)) {
      t.memory.fetch_add(1, std::memory_order_relaxed);
      log_line("interpreter-memory", kind, 0, false);
      return false;
    }
  stats = LaunchStats{};
  stats.blocks = uint64_t{eff.grid[0]} * eff.grid[1] * eff.grid[2];
  stats.warps = stats.blocks * ((uint64_t{eff.block[0]} * eff.block[1] * eff.block[2] + 31) / 32);
  t.elem.fetch_add(1, std::memory_order_relaxed);
  log_line("taken", kind, 0, false);
  return true;
}

// ---- k_bin_bcast<op, float, float, float, const float*> --------------------------------------------------------------------------------

inline bool bin_launch(Kind kind, const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args,
                       MemoryManager& mem, unsigned nthreads, bool check, LaunchStats& stats) {
  Tally& t = tally();
  const auto no = [&](std::atomic<uint64_t>& why, const char* what) {
    why.fetch_add(1, std::memory_order_relaxed);
    log_line(what, kind, 0, false);
    return false;
  };
  // (src0, src1 (not read: the pack's pointer is), dst, ne0, ne1, ne2, ne3 fd, ne10 fd, ne11 fd, ne12 fd, ne13 fd,
  //  s1, s2, s3, s01, s02, s03, s11, s12, s13, src1 of the pack)
  if (!params_are(fn, args, {8, 8, 8, 4, 4, 4, 12, 12, 12, 12, 12, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8})) return no(t.shape, "interpreter-shape");
  const uint64_t src0 = arg_as<uint64_t>(args, 0), dst = arg_as<uint64_t>(args, 2), src1 = arg_as<uint64_t>(args, 20);
  const uint32_t ne0u = arg_as<uint32_t>(args, 3), ne1 = arg_as<uint32_t>(args, 4), ne2 = arg_as<uint32_t>(args, 5);
  const Fd fz = read_fd(args[6]), f10 = read_fd(args[7]), f11 = read_fd(args[8]), f12 = read_fd(args[9]), f13 = read_fd(args[10]);
  uint32_t s[9];
  for (int i = 0; i < 9; ++i) s[i] = arg_as<uint32_t>(args, 11 + size_t(i));
  const int32_t n0 = static_cast<int32_t>(ne0u);
  const uint64_t tx = uint64_t{eff.block[0]} * eff.grid[0], ty = uint64_t{eff.block[1]} * eff.grid[1], tz = uint64_t{eff.block[2]} * eff.grid[2];
  // 32-bit thread indices that do not wrap, and an i0 loop that does not (i0 + stride stays below 2^31).
  if (tx == 0 || tx > INT32_MAX || ty > INT32_MAX || tz > INT32_MAX || (n0 > 0 && uint64_t(n0) + tx > uint64_t{INT32_MAX}))
    return no(t.shape, "interpreter-shape");
  if ((src0 & 3) || (dst & 3) || (src1 & 3)) return no(t.memory, "interpreter-memory");
  struct Row {
    uint32_t off0, off1, offd;
  };
  std::vector<Row> rows;
  if (n0 > 0)
    for (uint64_t iz = 0; iz < tz; ++iz) {
      // i2 = z / ne3 and i3 = z mod ne3 (the kernel's fastdiv of blockIdx.z * blockDim.z + threadIdx.z)
      const uint32_t z = static_cast<uint32_t>(iz), i2 = fd_div(z, fz), i3 = z - i2 * fz.d;
      if (i2 >= ne2 || i3 >= fz.d) continue;
      for (uint64_t iy = 0; iy < std::min<uint64_t>(ty, ne1); ++iy) {
        const uint32_t i1 = static_cast<uint32_t>(iy);
        const uint32_t i11 = fd_mod(i1, f11), i12 = fd_mod(i2, f12), i13 = fd_mod(i3, f13);
        rows.push_back({i1 * s[3] + i2 * s[4] + i3 * s[5], i11 * s[6] + i12 * s[7] + i13 * s[8], i1 * s[0] + i2 * s[1] + i3 * s[2]});
      }
    }
  if (rows.size() > (uint64_t{1} << 26)) return no(t.shape, "interpreter-shape");
  // src1's column of each i0 (the kernel's fastdiv), and how far into src1's row it reaches.
  std::vector<uint32_t> col(n0 > 0 ? size_t(n0) : 0);
  uint32_t ncol = 0;
  for (int32_t i0 = 0; i0 < n0; ++i0) col[size_t(i0)] = fd_mod(static_cast<uint32_t>(i0), f10), ncol = std::max(ncol, col[size_t(i0)] + 1);
  Spans sp;
  const uint64_t rb = 4 * uint64_t(std::max(n0, 0));
  for (size_t r = 0; r < rows.size(); ++r) {
    const Row& w = rows[r];
    sp.out.emplace_back(dst + 4 * uint64_t{w.offd}, rb);
    const bool null0 = src0 == 0 || src0 + 4 * uint64_t{w.off0} == 0;
    if (!null0) sp.in.push_back({src0 + 4 * uint64_t{w.off0}, rb, int64_t(r)});
    sp.in.push_back({src1 + 4 * uint64_t{w.off1}, 4 * uint64_t{ncol}, -1});
  }
  if (!sp.ok()) return no(t.shape, "interpreter-shape");
  std::vector<std::pair<uint64_t, std::vector<uint32_t>>> words(rows.size());
  std::vector<std::pair<uint64_t, std::vector<uint8_t>>> bytes;
  std::atomic<bool> failed{false};
  const bool mul = kind == Kind::BinMul;
  for_rows(nthreads, rows.size(), rows.size() * uint64_t(std::max(n0, 0)), [&](uint64_t r) {
    if (failed.load(std::memory_order_relaxed)) return;
    const Row& w = rows[r];
    std::vector<uint32_t> a(static_cast<size_t>(n0), 0u), b(ncol), out(static_cast<size_t>(n0));
    const bool null0 = src0 == 0 || src0 + 4 * uint64_t{w.off0} == 0;
    if (!null0 && !load_split(mem, src0 + 4 * uint64_t{w.off0}, a.data(), 4 * a.size(), 4)) return failed.store(true);
    if (!load_split(mem, src1 + 4 * uint64_t{w.off1}, b.data(), 4 * b.size(), 4)) return failed.store(true);
    for (int32_t i0 = 0; i0 < n0; ++i0) {
      const uint32_t x = a[size_t(i0)], y = b[col[size_t(i0)]];
      out[size_t(i0)] = mul ? mul_ftz(x, y) : add_ftz(x, y);
    }
    words[r] = {dst + 4 * uint64_t{w.offd}, std::move(out)};
  });
  if (failed.load()) return no(t.memory, "interpreter-memory");
  return finish_elem(kind, mem, eff, check, stats, words, bytes);
}

// ---- scale_f32 -------------------------------------------------------------------------------------------------------------------------

inline bool scale_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                         unsigned nthreads, bool check, LaunchStats& stats) {
  Tally& t = tally();
  const auto no = [&](std::atomic<uint64_t>& why, const char* what) {
    why.fetch_add(1, std::memory_order_relaxed);
    log_line(what, Kind::Scale, 0, false);
    return false;
  };
  if (!params_are(fn, args, {8, 8, 4, 4, 8})) return no(t.shape, "interpreter-shape");
  const uint64_t x = arg_as<uint64_t>(args, 0), dst = arg_as<uint64_t>(args, 1);
  const uint32_t sc = arg_as<uint32_t>(args, 2), bias = arg_as<uint32_t>(args, 3);
  const int64_t n = arg_as<int64_t>(args, 4);
  const uint64_t threads = uint64_t{eff.block[0]} * eff.grid[0];
  // Thread i takes i, i + stride, ... (stride = blockDim.x * gridDim.x); with y and z of 1 every element is taken once.
  if (eff.block[1] != 1 || eff.block[2] != 1 || eff.grid[1] != 1 || eff.grid[2] != 1 || threads == 0 || n > (int64_t{1} << 40))
    return no(t.shape, "interpreter-shape");
  if ((x & 3) || (dst & 3)) return no(t.memory, "interpreter-memory");
  const uint64_t ne = n > 0 ? uint64_t(n) : 0;
  Spans sp;
  sp.out.emplace_back(dst, 4 * ne);
  sp.in.push_back({x, 4 * ne, 0});
  if (!sp.ok()) return no(t.shape, "interpreter-shape");
  constexpr uint64_t kChunk = 1 << 16;
  const uint64_t nchunks = (ne + kChunk - 1) / kChunk;
  std::vector<std::pair<uint64_t, std::vector<uint32_t>>> words(nchunks);
  std::vector<std::pair<uint64_t, std::vector<uint8_t>>> bytes;
  std::atomic<bool> failed{false};
  for_rows(nthreads, nchunks, ne, [&](uint64_t c) {
    const uint64_t lo = c * kChunk, len = std::min(kChunk, ne - lo);
    std::vector<uint32_t> v(len);
    if (!load_split(mem, x + 4 * lo, v.data(), 4 * len, 4)) return failed.store(true);
    for (uint32_t& e : v) e = fma_ftz(e, sc, bias);
    words[c] = {dst + 4 * lo, std::move(v)};
  });
  if (failed.load()) return no(t.memory, "interpreter-memory");
  return finish_elem(Kind::Scale, mem, eff, check, stats, words, bytes);
}

// ---- convert_unary<half, float> / <float, half> ----------------------------------------------------------------------------------------

inline bool cvt_launch(Kind kind, const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args,
                       MemoryManager& mem, unsigned nthreads, bool check, LaunchStats& stats) {
  Tally& t = tally();
  const auto no = [&](std::atomic<uint64_t>& why, const char* what) {
    why.fetch_add(1, std::memory_order_relaxed);
    log_line(what, kind, 0, false);
    return false;
  };
  // (vx, y, ne00, ne01, ne02, s01, s02, s03)
  if (!params_are(fn, args, {8, 8, 8, 8, 8, 8, 8, 8})) return no(t.shape, "interpreter-shape");
  const uint64_t vx = arg_as<uint64_t>(args, 0), y = arg_as<uint64_t>(args, 1);
  const int64_t ne00 = arg_as<int64_t>(args, 2), ne01 = arg_as<int64_t>(args, 3), ne02 = arg_as<int64_t>(args, 4), s01 = arg_as<int64_t>(args, 5),
                s02 = arg_as<int64_t>(args, 6), s03 = arg_as<int64_t>(args, 7);
  const bool h2f = kind == Kind::CvtH2F;
  const uint64_t isz = h2f ? 2 : 4, osz = h2f ? 4 : 2;
  // i00 = blockDim.x * blockIdx.x + threadIdx.x (64-bit), i01 = blockIdx.y, blockIdx.z = i03 * ne02 + i02. threadIdx.y and z are not
  // read: more than one would store the same element twice (the same value; not taken, to keep the rule simple).
  if (eff.block[1] != 1 || eff.block[2] != 1 || ne02 <= 0 || ne00 > (int64_t{1} << 40) || ne01 < 0 || ne01 > (int64_t{1} << 31) ||
      std::abs(s01) > (int64_t{1} << 40) || std::abs(s02) > (int64_t{1} << 40) || std::abs(s03) > (int64_t{1} << 40))
    return no(t.shape, "interpreter-shape");
  if ((vx % isz) || (y % osz)) return no(t.memory, "interpreter-memory");
  const int64_t n = std::min<int64_t>(ne00, int64_t{eff.block[0]} * eff.grid[0]);
  const uint64_t gy = eff.grid[1], gz = eff.grid[2];
  struct Row {
    int64_t src, dst;
  };
  std::vector<Row> rows;
  if (n > 0)
    for (uint64_t z = 0; z < gz; ++z)
      for (uint64_t yy = 0; yy < gy; ++yy) {
        const int64_t i03 = int64_t(z) / ne02, i02 = int64_t(z) % ne02;
        rows.push_back({int64_t(yy) * s01 + i02 * s02 + i03 * s03, ((i03 * ne02 + i02) * ne01 + int64_t(yy)) * ne00});
      }
  if (rows.size() > (uint64_t{1} << 26)) return no(t.shape, "interpreter-shape");
  Spans sp;
  for (const Row& r : rows) {
    sp.out.emplace_back(y + osz * uint64_t(r.dst), osz * uint64_t(n));
    sp.in.push_back({vx + isz * uint64_t(r.src), isz * uint64_t(n), -1});
  }
  if (!sp.ok()) return no(t.shape, "interpreter-shape");
  std::vector<std::pair<uint64_t, std::vector<uint32_t>>> words;
  std::vector<std::pair<uint64_t, std::vector<uint8_t>>> bytes;
  if (h2f) words.resize(rows.size());
  else bytes.resize(rows.size());
  std::atomic<bool> failed{false};
  for_rows(nthreads, rows.size(), rows.size() * uint64_t(n), [&](uint64_t r) {
    const uint64_t src = vx + isz * uint64_t(rows[r].src), out = y + osz * uint64_t(rows[r].dst);
    if (h2f) {
      std::vector<uint16_t> h(static_cast<size_t>(n));
      if (!load_split(mem, src, h.data(), 2 * h.size(), 2)) return failed.store(true);
      std::vector<uint32_t> f(static_cast<size_t>(n));
      for (size_t i = 0; i < f.size(); ++i) f[i] = ptxk::half_to_f32(h[i]);
      words[r] = {out, std::move(f)};
    } else {
      std::vector<uint32_t> f(static_cast<size_t>(n));
      if (!load_split(mem, src, f.data(), 4 * f.size(), 4)) return failed.store(true);
      std::vector<uint8_t> h(2 * size_t(n));
      for (size_t i = 0; i < f.size(); ++i) {
        const uint16_t v = f32_to_f16_rn(f[i]);
        std::memcpy(h.data() + 2 * i, &v, 2);
      }
      bytes[r] = {out, std::move(h)};
    }
  });
  if (failed.load()) return no(t.memory, "interpreter-memory");
  return finish_elem(kind, mem, eff, check, stats, words, bytes);
}

// ---- rms_norm_f32<B, true, false> ------------------------------------------------------------------------------------------------------

// The kernel's own instructions from the block's sum to the scale (div.approx, add, rsqrt.approx), around a load and a store.
inline const char* rms_scale_text() {
  return R"(.version 9.0
.target sm_86
.address_size 64
.visible .entry vgpu_ptxkp_rmsscale(.param .u64 psum, .param .u64 pout, .param .u32 pn, .param .u32 pncols, .param .f32 peps)
{
.reg .pred %p<2>;
.reg .f32 %f<70>;
.reg .b32 %r<40>;
.reg .b64 %rd<8>;
ld.param.u64 %rd1, [psum];
ld.param.u64 %rd2, [pout];
ld.param.u32 %r1, [pn];
ld.param.u32 %r29, [pncols];
ld.param.f32 %f66, [peps];
mov.u32 %r2, %ctaid.x;
shl.b32 %r3, %r2, 5;
mov.u32 %r4, %tid.x;
add.s32 %r5, %r3, %r4;
setp.ge.u32 %p1, %r5, %r1;
@%p1 bra $L_end;
mul.wide.u32 %rd4, %r5, 4;
add.s64 %rd5, %rd1, %rd4;
add.s64 %rd6, %rd2, %rd4;
ld.global.f32 %f42, [%rd5];
cvt.rn.f32.s32 %f43, %r29;
div.approx.ftz.f32 %f44, %f42, %f43;
add.ftz.f32 %f45, %f44, %f66;
rsqrt.approx.ftz.f32 %f9, %f45;
st.global.f32 [%rd6], %f9;
$L_end:
ret;
}
)";
}

// The five butterfly steps of a warp; every lane ends with the same value (each step adds the same two values, in either order).
inline uint32_t warp_sum(uint32_t* v /* [32], overwritten */) {
  for (int off = 16; off >= 1; off >>= 1) {
    uint32_t n[32];
    for (int l = 0; l < 32; ++l) n[l] = add_ftz(v[l], v[l ^ off]);
    std::memcpy(v, n, sizeof n);
  }
  return v[0];
}

inline bool rms_launch(Kind kind, const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args,
                       MemoryManager& mem, const DeviceProfile& profile, unsigned nthreads, uint64_t grid_id, DeviceLaunches* dl, bool check,
                       LaunchStats& stats) {
  Tally& t = tally();
  const auto no = [&](std::atomic<uint64_t>& why, const char* what) {
    why.fetch_add(1, std::memory_order_relaxed);
    log_line(what, kind, 0, false);
    return false;
  };
  const uint32_t B = kind == Kind::Rms1024 ? 1024 : 256;
  // (x, dst, ncols, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel, mul_stride_sample,
  //  mul_ncols fd, mul_nrows fd, mul_nchannels fd, mul_nsamples fd, add ..., not read with do_add false)
  if (!params_are(fn, args, {8, 8, 4, 8, 8, 8, 4, 8, 8, 8, 8, 12, 12, 12, 12, 8, 8, 8, 8, 12, 12, 12, 12})) return no(t.shape, "interpreter-shape");
  if (eff.block != std::array<uint32_t, 3>{B, 1, 1} || (profile.warp_size && profile.warp_size != 32)) return no(t.shape, "interpreter-shape");
  const uint64_t x = arg_as<uint64_t>(args, 0), dst = arg_as<uint64_t>(args, 1), mulp = arg_as<uint64_t>(args, 7);
  const int32_t ncols = arg_as<int32_t>(args, 2);
  const int64_t sr = arg_as<int64_t>(args, 3), sc = arg_as<int64_t>(args, 4), ss = arg_as<int64_t>(args, 5);
  const uint32_t eps = arg_as<uint32_t>(args, 6);
  const int64_t msr = arg_as<int64_t>(args, 8), msc = arg_as<int64_t>(args, 9), mss = arg_as<int64_t>(args, 10);
  const Fd fcol = read_fd(args[11]), frow = read_fd(args[12]), fch = read_fd(args[13]), fsa = read_fd(args[14]);
  const uint64_t gx = eff.grid[0], gy = eff.grid[1], gz = eff.grid[2], nrows = gx * gy * gz;
  if ((x & 3) || (dst & 3) || (mulp & 3)) return no(t.memory, "interpreter-memory");
  if (nrows == 0 || nrows > (uint64_t{1} << 26) || std::abs(sr) > (int64_t{1} << 40) || std::abs(sc) > (int64_t{1} << 40) ||
      std::abs(ss) > (int64_t{1} << 40) || std::abs(msr) > (int64_t{1} << 40) || std::abs(msc) > (int64_t{1} << 40) ||
      std::abs(mss) > (int64_t{1} << 40))
    return no(t.shape, "interpreter-shape");
  const uint32_t n = ncols > 0 ? uint32_t(ncols) : 0;
  // mul's column of each t (t mod mul_ncols, the kernel's fastdiv, as a signed 32-bit index) and how far it reaches.
  std::vector<int32_t> mcol(n);
  int64_t mlo = 0, mhi = 0;
  for (uint32_t i = 0; i < n; ++i) {
    mcol[i] = static_cast<int32_t>(fd_mod(i, fcol));
    mlo = std::min<int64_t>(mlo, mcol[i]), mhi = std::max<int64_t>(mhi, int64_t{mcol[i]} + 1);
  }
  struct Row {
    int64_t xb, db, mb;
  };
  std::vector<Row> rows(nrows);
  Spans sp;
  for (uint64_t cz = 0; cz < gz; ++cz)
    for (uint64_t cy = 0; cy < gy; ++cy)
      for (uint64_t cx = 0; cx < gx; ++cx) {
        const uint64_t r = (cz * gy + cy) * gx + cx;
        // dst's row: (((z * nctaid.y + y) * nctaid.x + x) * ncols) in 32 bits, then sign-extended.
        const int32_t drow = static_cast<int32_t>(static_cast<uint32_t>(r) * static_cast<uint32_t>(ncols));
        if (int64_t(r) * ncols != drow) return no(t.shape, "interpreter-shape");
        const uint64_t m = uint64_t{fd_mod(uint32_t(cx), frow)} * uint64_t(msr) + uint64_t{fd_mod(uint32_t(cy), fch)} * uint64_t(msc) +
                           uint64_t{fd_mod(uint32_t(cz), fsa)} * uint64_t(mss);
        rows[r] = {int64_t(cz) * ss + int64_t(cy) * sc + int64_t(cx) * sr, drow, static_cast<int64_t>(m)};
        sp.out.emplace_back(dst + 4 * uint64_t(rows[r].db), 4 * uint64_t{n});
        sp.in.push_back({x + 4 * uint64_t(rows[r].xb), 4 * uint64_t{n}, int64_t(r)});
        if (n) sp.in.push_back({mulp + 4 * uint64_t(rows[r].mb + mlo), 4 * uint64_t(mhi - mlo), -1});
      }
  if (!sp.ok()) return no(t.shape, "interpreter-shape");
  // The rows' values and block sums.
  std::vector<uint32_t> xs(nrows * n), sums(nrows);
  std::atomic<bool> failed{false};
  for_rows(nthreads, nrows, nrows * n, [&](uint64_t r) {
    uint32_t* v = xs.data() + r * n;
    if (n && !load_split(mem, x + 4 * uint64_t(rows[r].xb), v, 4 * uint64_t{n}, 4)) return failed.store(true);
    std::vector<uint32_t> s(B, 0u);
    for (uint32_t i = 0; i < n; ++i) s[i % B] = fma_ftz(v[i], v[i], s[i % B]);
    uint32_t ssum[32] = {};
    for (uint32_t w = 0; w < B / 32; ++w) ssum[w] = warp_sum(s.data() + 32 * w);
    uint32_t lanes[32];
    for (uint32_t l = 0; l < 32; ++l) lanes[l] = l < B / 32 ? ssum[l] : 0u;
    sums[r] = warp_sum(lanes);
  });
  if (failed.load()) return no(t.memory, "interpreter-memory");
  // The scales by the kernel's own instructions.
  std::vector<uint32_t> scale(nrows);
  try {
    static const ptx::Module sm = ptx::parse(rms_scale_text());
    const ptx::EntryFn& sfn = sm.entries.at(0);
    const uint64_t bytes = nrows * 4;
    MemoryManager scratch{std::max<uint64_t>(uint64_t{1} << 22, 2 * bytes + (uint64_t{1} << 20))};
    const uint64_t ps = scratch.alloc(bytes), po = scratch.alloc(bytes);
    scratch.write(ps, sums.data(), bytes);
    const auto arg = [](uint64_t v, size_t size) {
      std::vector<uint8_t> b(size);
      std::memcpy(b.data(), &v, size);
      return b;
    };
    const std::vector<std::vector<uint8_t>> sargs = {arg(ps, 8), arg(po, 8), arg(nrows, 4), arg(uint32_t(ncols), 4), arg(eps, 4)};
    LaunchConfig scfg = eff;
    scfg.grid = {static_cast<uint32_t>((nrows + 31) / 32), 1, 1};
    scfg.block = {32, 1, 1};
    scfg.shared_bytes = 0;
    ParamBuffer pb = build_params(sfn, sargs);
    LaunchStats sstats;
    Interpreter interp(sfn, scfg, pb, scratch, profile, nullptr, sstats, ProgressFn{});
    interp.set_grid_id(grid_id);
    interp.set_device_launches(dl);
    interp.run_grid();
    scratch.read(po, scale.data(), bytes);
  } catch (...) {
    return no(t.memory, "interpreter-memory");
  }
  std::vector<std::pair<uint64_t, std::vector<uint32_t>>> words(nrows);
  std::vector<std::pair<uint64_t, std::vector<uint8_t>>> bytes;
  for_rows(nthreads, nrows, nrows * n, [&](uint64_t r) {
    if (failed.load(std::memory_order_relaxed)) return;
    std::vector<uint32_t> m(static_cast<size_t>(mhi - mlo)), out(n);
    if (n && !load_split(mem, mulp + 4 * uint64_t(rows[r].mb + mlo), m.data(), 4 * m.size(), 4)) return failed.store(true);
    const uint32_t* v = xs.data() + r * n;
    for (uint32_t i = 0; i < n; ++i) out[i] = mul_ftz(mul_ftz(scale[r], v[i]), m[size_t(int64_t{mcol[i]} - mlo)]);
    words[r] = {dst + 4 * uint64_t(rows[r].db), std::move(out)};
  });
  if (failed.load()) return no(t.memory, "interpreter-memory");
  return finish_elem(kind, mem, eff, check, stats, words, bytes);
}
