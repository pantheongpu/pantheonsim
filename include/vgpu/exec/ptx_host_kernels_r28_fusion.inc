// Round 28 part T (patch 0076, docs/fusion-r28.md): llama.cpp's FUSED F16 matrix-vector product as host code under turbo. Included by
// ptx_host_kernels_oll.inc inside namespace ptxol, before its try_launch(), which asks mmvhf_instance() / mmvhf_launch() as it asks the other
// kinds; 0057's rules are unchanged (the mangled name and the canonical print, the first launch of a key checked against the interpreter, a
// difference turns the kernel's build off, any doubt is the interpreter's, nothing is written before the whole launch is computed).
//
// The kernel (Ollama v0.21.0, cuda_v13 libggml-cuda.so, sm_86 PTX; tests/unit/ggml_mmvf_half_fused.ptx.inc):
//
//   mul_mat_vec_f<half, float, 1, B, true>, B = 32, 64, ..., 256     mmvf.cu with ggml-cuda's fusion on (GGML_CUDA_DISABLE_FUSION unset): the
//                                                                    up and gate products of a feed-forward block and their GLU in one
//                                                                    launch, or a product and its bias (smollm2:135m's decode: 28 launches
//                                                                    a token, B = 160)
//
//   mul_mat_vec_f<half, half, 1, B, true>, the same B                the same with f16 sums (smollm2:135m's decode: 51 launches a token,
//                                                                    B = 160 and 256)
//
// The first is NOT 0057's mul_mat_vec_f<half, half, 1, B, false> with something added: the sums are f32 (0057's are f16), there are two of
// them, and the end has approximate operations. The second has 0057's f16x2 chains (mmvh_row, used here as it is) and the same end.
// Written from the PTX, in its order. <half, float>: block (row, channel_dst, sample_dst), thread t of B, t < ncols2:
//   up   = +0; for col2 = t, t + B, ... < ncols2:  up   = fma.rn.ftz(f32(x[2 col2]),    y[2 col2],     up)
//                                                  up   = fma.rn.ftz(f32(x[2 col2 + 1]), y[2 col2 + 1], up)
//   gate = the same over the gate matrix's row (fusion.gate, the same offsets as x), when there is one
// (cvt.f32.f16 is exact; the loop the compiler unrolled by four is the same chain). Then for each of the two: the warp's butterfly add.ftz
// 16, 8, 4, 2, 1, with B > 32 each warp's result in data_mmv (gate's at +128; zeros for the warps past B / 32) and the butterfly again.
// Thread 0:
//   up   = add.ftz(up, x_bias[row])            when fusion.x_bias
//   gate = add.ftz(gate, gate_bias[row])       when fusion.gate and fusion.gate_bias
//   glu_op 2 (SWIGLU):  up = mul.ftz(up, div.approx.ftz(gate, add.ftz(ex2.approx.ftz(mul.ftz(gate, -log2 e)), 1)))
//   dst[row] = up
// The host makes the chains in f32 with FMA (eight threads at a time; fma.ftz's flushed operands and result and the canonical NaN as 0039's
// ptxk_flush_in256 / ptxk_fix256), the reductions with ptxk::butterfly_lane0, and the end with the engine's own ex2 and div (ptxk::Engine).
//
// Refused (the interpreter's): a gate with a glu_op other than 2 (GEGLU's tanh and SWIGLU_OAI are not written here), a fusion argument
// with neither a gate nor a bias, the block not (B, 1, 1), less shared memory than the kernel uses (128 bytes, 256 with a gate, B > 32), a
// host without AVX2, FMA and F16C, a directed rounding mode, and, as for every kind, AN OUTPUT THAT LIES ON AN INPUT. That last one is the
// launch Ollama v0.21.0 makes for smollm2:135m (dst is y: docs/fusion-r28.md): the host code takes it only when VGPU_HOST_GPU_FUSION=1 has
// given the launch its own copy of y (host_gpu_r28_fusion_cpu.hpp), since without the copy the result depends on the order of the blocks.

struct MmvhfInstance {
  int block;
  bool acc_half;   // <half, half, ...>: 0057's f16x2 chains; else <half, float, ...>: f32 chains
  uint64_t print;
};
// Canonical prints of the library's sm_86 PTX (tests/unit/ggml_mmvf_half_fused.ptx.inc).
constexpr MmvhfInstance kMmvhfInstances[] = {
    {32, false, 0xe9a7266b56069360ull},  {64, false, 0xe4bb9ec277c70e98ull},  {96, false, 0x5e5fb490b539a9e3ull},  {128, false, 0x488b41b037d35757ull},
    {160, false, 0x390521139651624aull}, {192, false, 0x3294fbba3ec16e2dull}, {224, false, 0xc48df354556f7d3dull}, {256, false, 0xc865d2153eda0c96ull},
    {32, true, 0xb36f8cb8dfa30181ull},   {64, true, 0x209961ac07f0462bull},   {96, true, 0xe46cf28637d7e4c6ull},   {128, true, 0x83b9819838e1fcc4ull},
    {160, true, 0x7c5d1f618df85af5ull},  {192, true, 0x18dee57625d1c578ull},  {224, true, 0xd5ba8e0cd1837a06ull},  {256, true, 0xe4e2f0092d56cb99ull},
};
inline std::string mmvhf_name(int b, bool acc_half) {
  return std::string("_Z13mul_mat_vec_fI6__half") + (acc_half ? "S0_" : "f") + "Li1ELi" + std::to_string(b) +
         "ELb1EEvPKT_PKfPKi31ggml_cuda_mm_fusion_args_devicePfiiiii5uint3iiiSA_iii";
}
inline const MmvhfInstance* mmvhf_instance(const std::string& n) {
  static const std::unordered_map<std::string, const MmvhfInstance*> by_name = [] {
    std::unordered_map<std::string, const MmvhfInstance*> m;
    for (const MmvhfInstance& f : kMmvhfInstances) m.emplace(mmvhf_name(f.block, f.acc_half), &f);
    return m;
  }();
  const auto it = by_name.find(n);
  return it == by_name.end() ? nullptr : it->second;
}

#if defined(__x86_64__) && defined(__GNUC__)
#define VGPU_R28F_FMA __attribute__((target("avx2,fma,f16c")))
// One pass: acc[t] = fma(f32(x[2t + 1]), y[2t + 1], fma(f32(x[2t]), y[2t], acc[t])) for t < n (x: 2n halves, y: 2n floats, as bits).
VGPU_R28F_FMA inline void mmvhf_pass(uint32_t* acc, const uint16_t* x, const uint32_t* y, uint32_t n) {
  const float* yf = reinterpret_cast<const float*>(y);
  float* af = reinterpret_cast<float*>(acc);
  const __m256i order = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
  uint32_t t = 0;
  for (; t + 8 <= n; t += 8) {
    const __m256 xa = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + 2 * t)));
    const __m256 xb = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x + 2 * t + 8)));
    const __m256 ya = _mm256_loadu_ps(yf + 2 * t), yb = _mm256_loadu_ps(yf + 2 * t + 8);
    // evens / odds of the 16, in the order 0 1 4 5 | 2 3 6 7 of the threads; put back to 0 .. 7
    const __m256 x0 = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(xa, xb, 0x88), order);
    const __m256 x1 = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(xa, xb, 0xDD), order);
    const __m256 y0 = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(ya, yb, 0x88), order);
    const __m256 y1 = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(ya, yb, 0xDD), order);
    __m256 s = _mm256_loadu_ps(af + t);
    s = ptxk::ptxk_fix256(_mm256_fmadd_ps(x0, ptxk::ptxk_flush_in256(y0), s));   // (a half as f32 is never subnormal; s is flushed already)
    s = ptxk::ptxk_fix256(_mm256_fmadd_ps(x1, ptxk::ptxk_flush_in256(y1), s));
    _mm256_storeu_ps(af + t, s);
  }
  for (; t < n; ++t) {
    uint32_t v = acc[t];
    v = ptxk::fma_ftz(half_to_f32(x[2 * t]), y[2 * t], v);
    v = ptxk::fma_ftz(half_to_f32(x[2 * t + 1]), y[2 * t + 1], v);
    acc[t] = v;
  }
}
#undef VGPU_R28F_FMA
#endif

// One row's sum: the B threads' f32 chains over x (2 ncols2 halves) and y (the same count of floats), then the reductions.
inline uint32_t mmvhf_row(const uint16_t* x, const uint32_t* y, uint32_t ncols2, uint32_t B, uint32_t* acc) {
  std::fill(acc, acc + B, uint32_t{0});
#if defined(__x86_64__) && defined(__GNUC__)
  for (uint32_t base = 0; base < ncols2; base += B) mmvhf_pass(acc, x + 2 * base, y + 2 * base, std::min(B, ncols2 - base));
#endif
  if (B == 32) return ptxk::butterfly_lane0(acc);
  uint32_t warp[32] = {};   // data_mmv: zeros, then each warp's lane 0
  for (uint32_t w = 0; w < B / 32; ++w) warp[w] = ptxk::butterfly_lane0(acc + 32 * w);
  return ptxk::butterfly_lane0(warp);
}

inline Took mmvhf_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                         const MmvhfInstance& in, unsigned nthreads, std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& runs, std::string& key) {
  static constexpr uint32_t sizes[18] = {8, 8, 8, 32, 8, 4, 4, 4, 4, 4, 12, 4, 4, 4, 12, 4, 4, 4};
  if (!param_sizes_are(fn, args, sizes)) return Took::Shape;
  const uint32_t B = static_cast<uint32_t>(in.block);
  const uint64_t px = u64_at(args, 0), py = u64_at(args, 1), pids = u64_at(args, 2), pdst = u64_at(args, 4);
  const uint64_t pbias = u64_at(args, 3, 0), pgate = u64_at(args, 3, 8), pgbias_arg = u64_at(args, 3, 16);
  const uint32_t glu = u32_at(args, 3, 24);
  const uint64_t pgbias = pgate ? pgbias_arg : 0;   // (a gate bias with no gate is not read)
  if (!pgate && !pbias) return Took::Shape;
  if (pgate && glu != 2) return Took::Shape;
  if (eff.block != std::array<uint32_t, 3>{B, 1, 1} || eff.cluster[0] > 1 || (B > 32 && eff.shared_bytes < (pgate ? 256u : 128u))) return Took::Shape;
#if defined(__x86_64__) && defined(__GNUC__)
  static const bool cpu = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
  static const bool cpu = false;
#endif
  if (!cpu || g_directed_rounding.load(std::memory_order_relaxed) != 0) return Took::Shape;
  const int32_t ncols2 = static_cast<int32_t>(u32_at(args, 5)), nchan_y = static_cast<int32_t>(u32_at(args, 6)),
                stride_row = static_cast<int32_t>(u32_at(args, 7));
  const uint32_t cr_mp = u32_at(args, 10, 0), cr_l = u32_at(args, 10, 4);
  const int32_t s_chan_x = static_cast<int32_t>(u32_at(args, 11)), s_chan_y = static_cast<int32_t>(u32_at(args, 12)),
                s_chan_dst = static_cast<int32_t>(u32_at(args, 13));
  const uint32_t sr_mp = u32_at(args, 14, 0), sr_l = u32_at(args, 14, 4);
  const int32_t s_samp_x = static_cast<int32_t>(u32_at(args, 15)), s_samp_y = static_cast<int32_t>(u32_at(args, 16)),
                s_samp_dst = static_cast<int32_t>(u32_at(args, 17));
  const uint32_t gx = eff.grid[0], gy = eff.grid[1], gz = eff.grid[2];
  const uint64_t rows = uint64_t{gx} * gy * gz;
  if (rows == 0 || rows > (uint64_t{1} << 28) || gx > 0x7FFFFFFFu || gy > 0x7FFFFFFFu || gz > 0x7FFFFFFFu) return Took::Shape;
  if (ncols2 > (1 << 24)) return Took::Shape;
  const uint32_t n2 = ncols2 > 0 ? static_cast<uint32_t>(ncols2) : 0;   // threads below ncols2 have a chain
  if ((pdst & 3) || (pids & 3) || (pbias & 3) || (pgbias & 3) || (px & 1) || (pgate & 1)) return Took::Memory;
  char k[200];
  std::snprintf(k, sizeof k, in.acc_half ? "mmvf<half,half,1,%u,fused> grid=%ux%ux%u ncols2=%d ids=%d gate=%d bias=%d gate_bias=%d" : "mmvf<half,float,1,%u,fused> grid=%ux%ux%u ncols2=%d ids=%d gate=%d bias=%d gate_bias=%d", B, gx, gy, gz, ncols2, pids != 0,
                pgate != 0, pbias != 0, pgbias != 0);
  key = k;
  struct Chan {
    int64_t x_off, y_off;   // in elements (halves of x and of the gate, floats of y), without the row's term (x) / the thread's (both)
    int64_t dst_off;        // floats, without the row
    int64_t bias_off;       // floats, without the row (x_bias and gate_bias)
  };
  std::vector<Chan> chans(uint64_t{gy} * gz);
  try {
    for (uint32_t z = 0; z < gz; ++z)
      for (uint32_t yb = 0; yb < gy; ++yb) {
        const int32_t r2 = static_cast<int32_t>(yb), r45 = static_cast<int32_t>(z);
        int32_t r178, r179;
        if (pids) {
          uint32_t id;
          if (!mem.load_run(pids + static_cast<uint64_t>(int64_t{r2} * 4), &id, 4, 4)) return Took::Memory;
          r178 = static_cast<int32_t>(id);
          r179 = ptxk::rem_s32(r2, nchan_y);
        } else {
          r178 = static_cast<int32_t>(ptxk::fastdiv(static_cast<uint32_t>(r2), cr_mp, cr_l));
          r179 = r2;
        }
        const int32_t r48 = static_cast<int32_t>(ptxk::fastdiv(static_cast<uint32_t>(r45), sr_mp, sr_l));
        Chan& c = chans[uint64_t{z} * gy + yb];
        // x and the gate: rd5 + rd6 (+ rd7, the row) + 2t; y: rd8 * rd9 + rd10 + 2t; dst: sext(r2 * r36) + rd11 (+ the row);
        // the biases: rd11 + sext((ids ? r178 : r2) * r36) (+ the row)
        const uint64_t rd11 = static_cast<uint64_t>(int64_t{s_samp_dst} * int64_t{r45});
        c.x_off = static_cast<int64_t>(static_cast<uint64_t>(int64_t{r48} * int64_t{s_samp_x}) + static_cast<uint64_t>(int64_t{wmul(r178, s_chan_x)}));
        c.y_off = static_cast<int64_t>(static_cast<uint64_t>(int64_t{r45}) * static_cast<uint64_t>(int64_t{s_samp_y}) +
                                       static_cast<uint64_t>(int64_t{wmul(r179, s_chan_y)}));
        c.dst_off = static_cast<int64_t>(static_cast<uint64_t>(int64_t{wmul(r2, s_chan_dst)}) + rd11);
        c.bias_off = static_cast<int64_t>(rd11 + static_cast<uint64_t>(int64_t{wmul(pids ? r178 : r2, s_chan_dst)}));
      }
  } catch (const Refuse&) {
    return Took::Shape;
  }
  const auto sane = [](int64_t v) { return v > -(int64_t{1} << 60) && v < (int64_t{1} << 60); };
  std::vector<std::pair<uint64_t, uint64_t>> outs;
  outs.reserve(rows);
  Range r_x, r_g, r_y, r_ids, r_b, r_gb;
  if (pids) r_ids.add(pids, uint64_t{4} * gy);
  for (const Chan& c : chans) {
    if (!sane(c.x_off) || !sane(c.y_off) || !sane(c.dst_off) || !sane(c.bias_off)) return Took::Shape;
    for (uint32_t r = 0; r < gx; ++r) {
      const int64_t row = int64_t{wmul(static_cast<int32_t>(r), stride_row)};
      outs.emplace_back(pdst + static_cast<uint64_t>((c.dst_off + int64_t{static_cast<int32_t>(r)}) * 4), 4);
      if (n2) r_x.add(px + static_cast<uint64_t>((c.x_off + row) * 2), uint64_t{n2} * 4);
      if (n2 && pgate) r_g.add(pgate + static_cast<uint64_t>((c.x_off + row) * 2), uint64_t{n2} * 4);
    }
    if (n2) r_y.add(py + static_cast<uint64_t>(c.y_off * 4), uint64_t{n2} * 8);
    if (pbias) r_b.add(pbias + static_cast<uint64_t>(c.bias_off * 4), uint64_t{gx} * 4);
    if (pgbias) r_gb.add(pgbias + static_cast<uint64_t>(c.bias_off * 4), uint64_t{gx} * 4);
  }
  if (!ptxk::disjoint(outs)) return Took::Shape;
  for (const Range* r : {&r_x, &r_g, &r_y, &r_ids, &r_b, &r_gb})
    if (ptxk::overlaps_any(outs, *r)) return Took::Shape;

  // y and the biases, once per channel
  std::vector<std::vector<uint16_t>> yh(in.acc_half ? chans.size() : 0);   // (<half, half>: y as the kernel's cvt.rn.f16.f32 makes it, the interpreter's own)
  std::vector<std::vector<uint32_t>> yf(chans.size()), bias(pbias ? chans.size() : 0), gbias(pgbias ? chans.size() : 0);
  for (uint64_t ci = 0; ci < chans.size(); ++ci) {
    if (n2) {
      yf[ci].resize(size_t{n2} * 2 + 16);
      const uint64_t ya = py + static_cast<uint64_t>(chans[ci].y_off * 4);
      if ((ya & 7) || !mem.load_run(ya, yf[ci].data(), uint64_t{n2} * 8, 8)) return miss(__LINE__), Took::Memory;
      if (in.acc_half) {
        yh[ci].resize(size_t{n2} * 2 + 16);
        for (size_t i = 0; i < size_t{n2} * 2; ++i) yh[ci][i] = Engine::cvt_rn_f16(yf[ci][i]);
      }
    }
    if (pbias) {
      bias[ci].resize(gx);
      if (!mem.load_run(pbias + static_cast<uint64_t>(chans[ci].bias_off * 4), bias[ci].data(), uint64_t{gx} * 4, 4)) return miss(__LINE__), Took::Memory;
    }
    if (pgbias) {
      gbias[ci].resize(gx);
      if (!mem.load_run(pgbias + static_cast<uint64_t>(chans[ci].bias_off * 4), gbias[ci].data(), uint64_t{gx} * 4, 4)) return miss(__LINE__), Took::Memory;
    }
  }
  std::vector<uint32_t> res(rows);
  std::atomic<uint64_t> next{0};
  std::atomic<bool> failed{false};
  constexpr uint64_t kChunk = 16;
  const uint64_t chunks = (rows + kChunk - 1) / kChunk;
  const uint64_t work = rows * (uint64_t{n2} * (pgate ? 4 : 2) + 64);
  const unsigned threads = static_cast<unsigned>(std::min<uint64_t>({nthreads ? nthreads : 1u, chunks, work / 32768 + 1}));
  constexpr uint32_t kMinusLog2e = 0xBFB8AA3Bu, kOne = 0x3F800000u;
  const auto body = [&](unsigned) {
    try {
      std::vector<uint16_t> xb(size_t{n2} * 2 + 16);
      std::vector<uint32_t> acc(256);
      std::vector<uint16_t> acc16(2 * 256);
      const auto sum = [&](uint64_t ci) {
        return in.acc_half ? mmvh_row(xb.data(), n2 ? yh[ci].data() : nullptr, n2, B, acc16.data())
                           : mmvhf_row(xb.data(), n2 ? yf[ci].data() : nullptr, n2, B, acc.data());
      };
      for (;;) {
        const uint64_t ch = next.fetch_add(1, std::memory_order_relaxed);
        if (ch >= chunks || failed.load(std::memory_order_relaxed)) return;
        for (uint64_t i = ch * kChunk, end = std::min(rows, i + kChunk); i < end; ++i) {
          const uint64_t ci = i / gx;
          const uint32_t r = static_cast<uint32_t>(i % gx);
          const int64_t row = int64_t{wmul(static_cast<int32_t>(r), stride_row)};
          const uint64_t xoff = static_cast<uint64_t>((chans[ci].x_off + row) * 2);
          if (n2 && (((px + xoff) & 3) || !mem.load_run(px + xoff, xb.data(), uint64_t{n2} * 4, 4))) return void(miss(__LINE__)), failed.store(true);
          uint32_t up = sum(ci);
          uint32_t gate = 0;
          if (pgate) {
            if (n2 && (((pgate + xoff) & 3) || !mem.load_run(pgate + xoff, xb.data(), uint64_t{n2} * 4, 4))) return void(miss(__LINE__)), failed.store(true);
            gate = sum(ci);
          }
          if (pbias) up = add_ftz(up, bias[ci][r]);
          if (pgate) {
            if (pgbias) gate = add_ftz(gate, gbias[ci][r]);
            const uint32_t den = add_ftz(Engine::ex2_ftz(ptxk::mul_ftz(gate, kMinusLog2e)), kOne);
            up = ptxk::mul_ftz(up, Engine::div_approx_ftz(gate, den));
          }
          res[i] = up;
        }
      }
    } catch (...) {
      failed.store(true);
    }
  };
  if (threads <= 1) body(0);
  else run_parallel(threads, body);
  if (failed.load()) return Took::Memory;
  // (one run per channel: its rows' results are contiguous, dst_off + row)
  for (uint64_t ci = 0; ci < chans.size(); ++ci) {
    std::vector<uint8_t> b(uint64_t{gx} * 4);
    std::memcpy(b.data(), res.data() + ci * gx, b.size());
    runs.emplace_back(pdst + static_cast<uint64_t>(chans[ci].dst_off * 4), std::move(b));
  }
  return Took::Yes;
}
