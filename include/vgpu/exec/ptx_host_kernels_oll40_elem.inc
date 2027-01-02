// Turbo (patch 0248, docs/cpuollama-r39.md): the small elementwise kernels of an Ollama v0.40.21 decode step. Included by ptx_host_kernels_oll40.inc
// inside namespace ptxo40, whose switches, checks and rules it follows.
//
//   unary_gated_op_kernel<op_silu | op_sigmoid, float>   unary.cu: dst[i] = op(x[i1 o0 + i0]) * g[i1 o1 + i0], i1 = i / ne0, i0 = i % ne0
//       silu(x) = div.approx.ftz(x, 1 + e), sigmoid(x) = rcp.approx.ftz(1 + e), e = ex2.approx.ftz(mul.ftz(x, -log2 e))
//   concat_cont<uint, 0>                                 concat.cu: rows of src0 (ne00 values) and of src1 (the rest) side by side; copies
//   cpy_scalar<cpy_1_scalar<float, float>>               cpy.cu: element i of one layout to element i of another; copies
//   ssm_conv_f32<true, 128, 4>                           ssm-conv.cu: per row x[t .. t + 3] . w from +0 by fma.ftz, the bias added, silu
//   k_bin_bcast<op_add | op_mul, float, float, float>    binbcast.cu: 0044's (ptx_host_kernels_elem.inc) with a stride for the first index
//   rms_norm_mul_rope_f32<64 | 256, 0, float | half, 1>  norm.cu: a row over its RMS, times a weight, then rope.cu's rotation (pairs side by side, or
//       halves apart with one position or, for mrope, a position by section)
//
// The approximate operations are the interpreter's own (Engine). An output may be an input row for row (ggml's in-place forms: an element is read
// and then written by one thread); any other overlap is refused.

struct ElemInstance {
  enum Kind : uint8_t { Silu, Sigmoid, Concat, Copy, Conv, Add, Mul, NormRope, MatVecF } kind;
  const char* name;   // '?': any character (the translation unit's hashes)
  uint64_t print;
  uint32_t threads = 0;   // NormRope: a block's
  bool half = false;      // NormRope: stores halves
};
#define VGPU_O40_BIN(op) \
  "_Z11k_bin_bcastIXadL_ZN42_INTERNAL_????????_11_binbcast_cu_????????6" op "EffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3_"
#define VGPU_O40_GATED(op) "_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_????????_8_unary_cu_????????" op "EfEEfEvPKT0_S3_PS1_llll"
// Canonical prints of the library's sm_86 PTX (tests/unit/ggml_elem40.ptx.inc).
constexpr ElemInstance kElemInstances[] = {
    {ElemInstance::Silu, VGPU_O40_GATED("7op_silu"), 0x06ca7c789ce7b8e1ull},
    {ElemInstance::Sigmoid, VGPU_O40_GATED("10op_sigmoid"), 0xf416dd4f92013c8full},
    {ElemInstance::Concat, "_Z11concat_contIjLi0EEvPKT_S2_PS0_llllll", 0x025bf88782b2e2d1ull},
    {ElemInstance::Copy, "_Z10cpy_scalarIXadL_ZN36_INTERNAL_????????_6_cpy_cu_????????12cpy_1_scalarIffEEvPKcPcEEEvS3_S4_lllllllllllllll", 0x2d39b27a79020d66ull},
    {ElemInstance::Conv, "_Z12ssm_conv_f32ILb1ELm128ELm4EEvPKfS1_S1_iiiiPfiiil", 0xd9939df274ee9676ull},
    {ElemInstance::Add, VGPU_O40_BIN("op_add"), 0x162be13adaf9afd6ull},
    {ElemInstance::Mul, VGPU_O40_BIN("op_mul"), 0x1e062e85ec30fd8bull},
    {ElemInstance::NormRope, "_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb", 0xc35688c460b0f88aull, 64, false},
    {ElemInstance::NormRope, "_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb", 0xfe653dc9c25e8319ull, 64, true},
    {ElemInstance::NormRope, "_Z21rms_norm_mul_rope_f32ILi256ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb", 0xeb13d03c822833f3ull, 256, false},
    {ElemInstance::NormRope, "_Z21rms_norm_mul_rope_f32ILi256ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb", 0x08764f44e25b7c18ull, 256, true},
    {ElemInstance::MatVecF, "_Z13mul_mat_vec_fIffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSA_iiiSA_iiii", 0x901d0b2f39becd43ull},
};
#undef VGPU_O40_BIN
#undef VGPU_O40_GATED
inline const ElemInstance* elem_instance(const std::string& n) {
  for (const ElemInstance& f : kElemInstances) {
    if (std::strncmp(n.c_str(), f.name, 12) != 0) continue;
    size_t i = 0;
    while (i < n.size() && f.name[i] && (f.name[i] == '?' || f.name[i] == n[i])) ++i;
    if (i == n.size() && !f.name[i]) return &f;
  }
  return nullptr;
}

inline uint32_t gate_op(bool silu, uint32_t x) {
  const uint32_t d = add_ftz(Engine::ex2_ftz(mul_ftz(x, 0xBFB8AA3Bu)), 0x3F800000u);
  return silu ? Engine::div_approx_ftz(x, d) : ptxol::Engine::approx_ftz(ptx::MathOp::Rcp, d);
}

// a[i] = gate_op(silu, a[i]), by the wide units (mufu_wide.hpp: the same bits) where the machine has them
inline void gate_many(bool silu, uint32_t* a, size_t n) {
  size_t i = 0;
#if defined(__x86_64__) && defined(__GNUC__)
  if (isa() >= 2)
    for (; i + 8 <= n; i += 8) {
      uint32_t d[8];
      for (int l = 0; l < 8; ++l) d[l] = mul_ftz(a[i + l], 0xBFB8AA3Bu);
      mufu::wide::ex2_8(d);
      for (int l = 0; l < 8; ++l) d[l] = add_ftz(d[l], 0x3F800000u);
      mufu::wide::rcp8(d);
      for (int l = 0; l < 8; ++l) a[i + l] = silu ? mul_ftz(d[l], a[i + l]) : ptxk::flush32(ptxk::canon_nan32(d[l]));
    }
#endif
  for (; i < n; ++i) a[i] = gate_op(silu, a[i]);
}

// The plane of positions (0 .. 3: time, height, width, the rest) pair k of an mrope section cycle takes
inline int64_t rope_plane(int64_t k, const int64_t (&sec)[4], bool interleaved) {
  if (!interleaved) return k < sec[0] ? 0 : k < sec[0] + sec[1] ? 1 : k < sec[0] + sec[1] + sec[2] ? 2 : 3;
  const int64_t m = k % 3;
  return k < 3 * sec[m] ? m : 3;
}

// The sum of a row's squares as rms_norm_mul_rope's T threads make it: thread t takes x[t], x[t + T], ... by fma, then the warp's butterfly, then
// the warps' sums in lanes of one warp.
inline uint32_t strided_squares_scalar(const uint32_t* x, uint32_t n, uint32_t T) {
  uint32_t s[256] = {}, w[32] = {};
  for (uint32_t i = 0; i < n; ++i) s[i % T] = fma_ftz(x[i], x[i], s[i % T]);
  for (uint32_t k = 0; k < T / 32; ++k) w[k] = bfly_add(s + 32 * k, 32);
  return bfly_add(w, 32);
}
VGPU_O40_AVX2 inline uint32_t strided_squares_avx2(const uint32_t* xw, uint32_t n, uint32_t T) {   // n % 8 == 0
  const float* const x = reinterpret_cast<const float*>(xw);
  alignas(32) float s[256] = {};
  for (uint32_t i = 0; i < n; i += 8) {
    const __m256 v = vfl(_mm256_loadu_ps(x + i));
    _mm256_store_ps(s + i % T, vfma(v, v, _mm256_load_ps(s + i % T)));
  }
  uint32_t w[32] = {}, u[256];
  for (uint32_t i = 0; i < T; i += 8) _mm256_storeu_ps(reinterpret_cast<float*>(u + i), vcanon(_mm256_load_ps(s + i)));
  for (uint32_t k = 0; k < T / 32; ++k) w[k] = bfly_add(u + 32 * k, 32);
  return bfly_add(w, 32);
}
VGPU_O40_AVX2 inline void scale_weigh_avx2(const uint32_t* x, uint32_t f, const uint32_t* w, uint32_t n, uint32_t* out) {   // (x f) w
  const __m256 fv = _mm256_set1_ps(std::bit_cast<float>(f));
  for (uint32_t i = 0; i < n; i += 8)
    _mm256_storeu_ps(reinterpret_cast<float*>(out + i), vcanon(vfl(_mm256_mul_ps(vfl(_mm256_mul_ps(vfl(_mm256_loadu_ps(reinterpret_cast<const float*>(x + i))), fv)),
                                                                                   vfl(_mm256_loadu_ps(reinterpret_cast<const float*>(w + i)))))));
}

// (c x0 - s x1, x1 c + x0 s) of every pair, 4 at a time: both fused on the cosine's product (rope_norm's second is fused on the sine's)
VGPU_O40_AVX2 inline int64_t norm_rope_pairs_avx2(const uint32_t* t, const uint32_t* x, int64_t pairs, uint32_t* out) {
  const __m256 neg = _mm256_castsi256_ps(_mm256_set1_epi64x(0x80000000));
  int64_t q = 0;
  for (; q + 4 <= pairs; q += 4) {
    const __m256 cs = _mm256_loadu_ps(reinterpret_cast<const float*>(t + 2 * q)), v = vfl(_mm256_loadu_ps(reinterpret_cast<const float*>(x + 2 * q)));
    const __m256 u = _mm256_xor_ps(vfl(_mm256_mul_ps(_mm256_movehdup_ps(cs), _mm256_permute_ps(v, 0xB1))), neg);   // -(s x1), s x0
    _mm256_storeu_ps(reinterpret_cast<float*>(out + 2 * q), vcanon(vfma(_mm256_moveldup_ps(cs), v, u)));
  }
  return q;
}

// rms_norm_mul_rope_f32: (x, dst, n, ny, nz, sx, sy, sz, dx, dy, dz, eps, w, wx, wy, wz, n fd, wx fd, wy fd, wz fd, n_dims, pos, freq_scale, ext, attn,
// corr[2], theta, (unused), sections[4], rows, set_rows, neox, mrope, interleaved)
inline Took norm_rope_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem, const ElemInstance& in,
                             unsigned nthreads, Runs& runs, std::string& key) {
  using MathOp = ptx::MathOp;
  using ptxk::sub_ftz;
  static constexpr uint32_t sizes[34] = {8, 8, 4, 4, 4, 8, 8, 8, 8, 8, 8, 4, 8, 8, 8, 8, 12, 12, 12, 12, 4, 8, 4, 4, 4, 8, 4, 8, 16, 8, 4, 1, 1, 1};
  if (!param_sizes_are(fn, args, sizes) || eff.block != std::array<uint32_t, 3>{in.threads, 1, 1} || eff.cluster[0] > 1 || !vgpu::mufu::enabled() ||
      g_directed_rounding.load(std::memory_order_relaxed) != 0)
    return VGPU_O40_SHAPE();
  const auto s32 = [&](size_t i, size_t off = 0) { return static_cast<int64_t>(static_cast<int32_t>(u32_at(args, i, off))); };
  const uint64_t px = u64_at(args, 0), pd = u64_at(args, 1), pw = u64_at(args, 12), ppos = u64_at(args, 21), prow = u64_at(args, 29);
  const int64_t n = s32(2), ny = s32(3), nz = s32(4), nx = eff.grid[0], nd = s32(20), set = s32(30);
  int64_t st[9];
  for (size_t i = 0; i < 6; ++i) st[i] = i64_at(args, 5 + i);   // sx sy sz dx dy dz
  for (size_t i = 0; i < 3; ++i) st[6 + i] = i64_at(args, 13 + i);
  const bool mrope = args[32][0] != 0, inter = args[33][0] != 0, apart = args[31][0] != 0 || mrope;
  int64_t sec[4], total = 0;
  for (size_t i = 0; i < 4; ++i) {
    sec[i] = s32(28, 4 * i), total += sec[i];
    if (sec[i] < 0 || sec[i] > (1 << 20)) return VGPU_O40_SHAPE();
  }
  if (n < 8 || n > 4096 || n % 8 || nd < 0 || nd > n || nd % 2 || ny < 1 || nz < 1 || nx < 1 || eff.grid[1] < 1 || eff.grid[2] < 1 || (mrope && total < 1)) return VGPU_O40_SHAPE();
  if (ny > (1 << 20) || nz > (1 << 20) || nx * ny * nz > (1 << 20) || !small64({st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7], st[8]})) return VGPU_O40_SHAPE();
  const uint32_t esz = in.half ? 2 : 4;
  if ((px & 3) || (pd & (esz - 1)) || (pw & 3) || (ppos & 3) || (prow & 7)) return VGPU_O40_MEMORY();
  const FastDiv fn0 = fastdiv_at(args, 16), fx = fastdiv_at(args, 17), fy = fastdiv_at(args, 18), fz = fastdiv_at(args, 19);
  for (const FastDiv* f : {&fn0, &fx, &fy, &fz})
    if (f->d < 1 || f->d > INT32_MAX) return VGPU_O40_SHAPE();
  const auto mod = [](int64_t v, const FastDiv& f) { return static_cast<uint32_t>(v) - f.div(static_cast<uint32_t>(v)) * f.d; };
  const char* ce = std::getenv("VGPU_PTX_CONTRACT");
  const bool contract = !(ce && ce[0] == '0');
  char k[200];
  std::snprintf(k, sizeof k, "norm_rope<%u,%s> rows=%lldx%lldx%lld n=%lld nd=%lld mode=%d%d%d set_rows=%d", in.threads, in.half ? "half" : "float", (long long)nx, (long long)ny, (long long)nz,
                (long long)n, (long long)nd, apart, mrope, inter, set != 0);
  key = k;
  const int64_t npos = mrope ? 4 * ny : ny, rot = nd / 2;
  std::vector<int32_t> pos(static_cast<size_t>(npos));
  std::vector<int64_t> ids(set ? static_cast<size_t>(ny) : 0);
  if (mrope) {   // only the planes some pair takes are read
    bool used[4] = {};
    for (int64_t q = 0; q < rot; ++q) used[rope_plane(q % total, sec, inter)] = true;
    for (int64_t p = 0; p < 4; ++p)
      if (used[p] && !ptxkp::load_split(mem, ppos + static_cast<uint64_t>(p * ny) * 4, &pos[static_cast<size_t>(p * ny)], static_cast<uint64_t>(ny) * 4, 4)) return VGPU_O40_MEMORY();
  } else if (rot && !ptxkp::load_split(mem, ppos, pos.data(), static_cast<uint64_t>(ny) * 4, 4)) {
    return VGPU_O40_MEMORY();
  }
  if (set && !ptxkp::load_split(mem, prow, ids.data(), static_cast<uint64_t>(ny) * 8, 8)) return VGPU_O40_MEMORY();
  ptxkp::Spans sp;
  std::vector<uint64_t> wa;
  for (int64_t z = 0; z < nz; ++z)
    for (int64_t y = 0; y < ny; ++y)
      for (int64_t x = 0; x < nx; ++x) {
        const int64_t o = x * st[3] + (set ? static_cast<int64_t>(static_cast<uint64_t>(ids[static_cast<size_t>(y)]) * static_cast<uint64_t>(set)) : z * st[5] + y * st[4]);
        const int64_t r = static_cast<int64_t>(sp.out.size());
        sp.out.emplace_back(pd + static_cast<uint64_t>(o) * esz, static_cast<uint64_t>(n) * esz);
        sp.in.push_back({px + static_cast<uint64_t>(x * st[0] + y * st[1] + z * st[2]) * 4, static_cast<uint64_t>(n) * 4, r});
        wa.push_back(pw + static_cast<uint64_t>(mod(x, fx) * st[6] + mod(y, fy) * st[7] + mod(z, fz) * st[8]) * 4);
      }
  const size_t rows = sp.out.size();
  const int64_t nw = std::min<int64_t>(n, fn0.d);
  for (uint64_t a : wa) sp.in.push_back({a, static_cast<uint64_t>(nw) * 4, -1});
  sp.in.push_back({ppos, static_cast<uint64_t>(npos) * 4, -1});
  if (set) sp.in.push_back({prow, static_cast<uint64_t>(ny) * 8, -1});
  if (!sp.ok()) return VGPU_O40_SHAPE();
  runs.resize(rows);
  for (size_t i = 0; i < rows; ++i) runs[i].first = sp.out[i].first, runs[i].second.resize(sp.out[i].second);

  // cos and sin of every (y, pair): 0057's and rope_norm's formulas, the frequency factor 1
  const uint32_t freq_scale = u32_at(args, 22), ext = u32_at(args, 23), attn = u32_at(args, 24), corr0 = u32_at(args, 25, 0), corr1 = u32_at(args, 25, 4);
  const bool yarn = (ptxk::flush32(ext) & 0x7FFFFFFFu) != 0;
  const uint32_t lg = ptxol::Engine::approx_ftz(MathOp::Lg2, u32_at(args, 26));
  const auto f32 = [](int64_t v) { return std::bit_cast<uint32_t>(static_cast<float>(static_cast<int32_t>(v))); };
  std::vector<uint32_t> cs(static_cast<size_t>(ny * rot * 2));
  constexpr int64_t kPairs = 32;
  const int64_t per = (rot + kPairs - 1) / kPairs;
  if (rot && !each_item(static_cast<uint64_t>(ny * per), static_cast<uint64_t>(ny * rot) * 256, nthreads, [&](uint64_t item) {
        const int64_t y = static_cast<int64_t>(item) / per, first = static_cast<int64_t>(item) % per * kPairs;
        for (int64_t q = first; q < std::min(rot, first + kPairs); ++q) {
          const int64_t p = mrope ? rope_plane(q % total, sec, inter) * ny + y : y;
          const uint32_t f21 = Engine::ex2_ftz(mul_ftz(Engine::div_approx_ftz(f32(2 * q), 0x40000000u), lg));
          const uint32_t f1 = Engine::div_approx_ftz(mul_ftz(f21, f32(pos[static_cast<size_t>(p)])), 0x3F800000u);
          uint32_t theta = mul_ftz(f1, freq_scale), msc = attn;
          if (yarn) {
            const uint32_t f29 = Engine::div_approx_ftz(sub_ftz(f32(q), corr0), Engine::max_ftz(0x3A83126Fu, sub_ftz(corr1, corr0)));
            const uint32_t f33 = ptxol::Engine::min_ftz(0x3F800000u, Engine::max_ftz(0u, f29)), f35 = mul_ftz(sub_ftz(0x3F800000u, f33), ext);
            theta = fma_ftz(f1, f35, mul_ftz(theta, sub_ftz(0x3F800000u, f35)));
            const uint32_t f40 = mul_ftz(ptxol::Engine::approx_ftz(MathOp::Lg2, ptxol::Engine::approx_ftz(MathOp::Rcp, freq_scale)), 0x3F317218u);
            msc = mul_ftz(fma_ftz(f40, 0x3DCCCCCDu, 0x3F800000u), msc);
          }
          uint32_t* const o = &cs[static_cast<size_t>((y * rot + q) * 2)];
          o[0] = mul_ftz(msc, ptxol::Engine::approx_ftz(MathOp::Cos, theta)), o[1] = mul_ftz(msc, ptxol::Engine::approx_ftz(MathOp::Sin, theta));
        }
        return true;
      }))
    return VGPU_O40_MEMORY();

  const int level = isa();
  const uint32_t eps = u32_at(args, 11), nf = f32(n);
  if (!each_item(rows, rows * static_cast<uint64_t>(n) * 8, nthreads, [&](uint64_t i) {
        uint32_t x[4096], w[4096], v[4096], pr[4096], ro[4096];
        if (!ptxkp::load_split(mem, sp.in[i].addr, x, static_cast<uint64_t>(n) * 4, 4) || !ptxkp::load_split(mem, wa[i], w, static_cast<uint64_t>(nw) * 4, 4)) return false;
        for (int64_t e = nw; e < n; ++e) w[e] = w[e - nw];   // (e % nw)
        const uint32_t un = static_cast<uint32_t>(n), sum = level >= 2 ? strided_squares_avx2(x, un, in.threads) : strided_squares_scalar(x, un, in.threads);
        const uint32_t f = Engine::rsqrt_ftz(add_ftz(Engine::div_approx_ftz(sum, nf), eps));
        if (level >= 2) scale_weigh_avx2(x, f, w, un, v);
        else
          for (int64_t e = 0; e < n; ++e) v[e] = mul_ftz(mul_ftz(f, x[e]), w[e]);
        // the rotated pairs
        const uint32_t* const t = &cs[0] + (static_cast<int64_t>(i) / nx % ny) * rot * 2;
        const uint32_t* a = v;
        if (apart) {
          for (int64_t q = 0; q < rot; ++q) pr[2 * q] = v[q], pr[2 * q + 1] = v[q + rot];
          a = pr;
        }
        int64_t q = level >= 2 && contract && rot ? norm_rope_pairs_avx2(t, a, rot, ro) : 0;
        for (; q < rot; ++q) {
          const uint32_t co = t[2 * q], si = t[2 * q + 1], a0 = a[2 * q], a1 = a[2 * q + 1];
          ro[2 * q] = contract ? fma_ftz(co, a0, mul_ftz(si, a1) ^ 0x80000000u) : sub_ftz(mul_ftz(co, a0), mul_ftz(si, a1));
          ro[2 * q + 1] = fma_ftz(a1, co, mul_ftz(a0, si));
        }
        for (q = 0; q < rot; ++q) v[apart ? q : 2 * q] = ro[2 * q], v[apart ? q + rot : 2 * q + 1] = ro[2 * q + 1];
        if (!in.half) return std::memcpy(runs[i].second.data(), v, static_cast<size_t>(n) * 4), true;
        uint16_t* const h = reinterpret_cast<uint16_t*>(runs[i].second.data());
        for (int64_t e = 0; e < n; ++e) h[e] = Engine::cvt_rn_f16(v[e]);
        return true;
      }))
    return VGPU_O40_MEMORY();
  return Took::Yes;
}

// mul_mat_vec_f<float, float, 1, 256, 0, 0, float>: a block a row of P5 pairs of floats. Thread t sums the pairs c = t, t + 256, ... : fma(fma(s, x0, y0), x1, y1);
// each warp adds its 32 sums by a butterfly, and thread 0's warp adds the eight warps' (and 24 zeros) by another. (.ftz: a subnormal operand or result is a zero.)
constexpr uint32_t kMvfThreads = 256;
inline void mvf_scalar(const uint32_t* x, const uint32_t* y, int64_t from, int64_t n, uint32_t* acc) {
  for (int64_t c = from; c < n; ++c) {
    uint32_t& a = acc[c % kMvfThreads];
    a = fma_ftz(x[2 * c + 1], y[2 * c + 1], fma_ftz(x[2 * c], y[2 * c], a));
  }
}
VGPU_O40_AVX2 inline int64_t mvf_avx2(const uint32_t* xw, const uint32_t* yw, int64_t n, uint32_t* acc) {
  const float *const x = reinterpret_cast<const float*>(xw), *const y = reinterpret_cast<const float*>(yw);
  float* const s = reinterpret_cast<float*>(acc);
  const int64_t m = n & ~int64_t{7};
  for (int64_t c = 0; c < m; c += 8) {   // (the sums stay in the order the shuffle leaves until the end)
    const __m256 x0 = vfl(_mm256_loadu_ps(x + 2 * c)), x1 = vfl(_mm256_loadu_ps(x + 2 * c + 8));
    const __m256 y0 = vfl(_mm256_loadu_ps(y + 2 * c)), y1 = vfl(_mm256_loadu_ps(y + 2 * c + 8));
    float* const at = s + c % kMvfThreads;
    const __m256 a = vfma(_mm256_shuffle_ps(x0, x1, 0x88), _mm256_shuffle_ps(y0, y1, 0x88), _mm256_loadu_ps(at));
    _mm256_storeu_ps(at, vfma(_mm256_shuffle_ps(x0, x1, 0xDD), _mm256_shuffle_ps(y0, y1, 0xDD), a));
  }
  for (uint32_t t = 0; t < kMvfThreads; t += 8)
    _mm256_storeu_ps(s + t, vcanon(_mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_loadu_ps(s + t)), 0xD8))));
  return m;
}
inline uint32_t mvf_butterfly(uint32_t* v) {   // thread 0's value after the steps 16, 8, 4, 2, 1
  for (uint32_t h = 16; h; h /= 2)
    for (uint32_t i = 0; i < h; ++i) v[i] = add_ftz(v[i], v[i + h]);
  return v[0];
}
inline Took mvf_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem, unsigned nthreads, Runs& runs,
                       std::string& key) {
  static constexpr uint32_t sizes[19] = {8, 8, 8, 80, 8, 4, 12, 4, 4, 4, 12, 4, 4, 4, 12, 4, 4, 4, 4};
  if (!param_sizes_are(fn, args, sizes) || eff.cluster[0] > 1 || g_directed_rounding.load(std::memory_order_relaxed) != 0) return VGPU_O40_SHAPE();
  if (eff.block != std::array<uint32_t, 3>{kMvfThreads, 1, 1} || eff.shared_bytes < 128) return VGPU_O40_SHAPE();
  const uint64_t px = u64_at(args, 0), py = u64_at(args, 1), pids = u64_at(args, 2), pdst = u64_at(args, 4);
  constexpr uint32_t kMost = 1u << 30;
  for (const size_t i : {5, 7, 11, 12, 13, 15, 16, 17, 18})
    if (u32_at(args, i) > kMost) return VGPU_O40_SHAPE();
  const int64_t n = u32_at(args, 5), s_row = u32_at(args, 7), s_chan_x = u32_at(args, 11), s_chan_y = u32_at(args, 12), s_chan_dst = u32_at(args, 13);
  const int64_t s_samp_x = u32_at(args, 15), s_samp_y = u32_at(args, 16), s_samp_dst = u32_at(args, 17);
  const uint32_t s_ids = u32_at(args, 18), gx = eff.grid[0], gy = eff.grid[1], gz = eff.grid[2];
  const uint64_t planes = uint64_t{gy} * gz;
  if (n < 1 || n > (1 << 24) || gx < 1 || planes < 1 || planes > (1u << 16) || planes * gx > (1u << 26)) return VGPU_O40_SHAPE();
  if ((px | py) & 7 || (pids | pdst) & 3) return VGPU_O40_MEMORY();
  struct Plane {
    uint64_t x, y;
  };
  std::vector<Plane> at;
  ptxkp::Spans sp;
  for (uint32_t z = 0; z < gz; ++z)
    for (uint32_t c = 0; c < gy; ++c) {
      uint32_t cx = 0, cy = c;
      const uint32_t zz = pids ? 0 : z;
      if (pids) {
        const uint64_t a = pids + uint64_t{4} * static_cast<uint32_t>(z * s_ids + c);
        if (!ptxkp::load_split(mem, a, &cx, 4, 4)) return VGPU_O40_MEMORY();
        sp.in.push_back({a, 4, -1});
        cy = c - ptxk::fastdiv(c, u32_at(args, 6, 0), u32_at(args, 6, 4)) * u32_at(args, 6, 8);
      } else {
        cx = ptxk::fastdiv(c, u32_at(args, 10, 0), u32_at(args, 10, 4));
      }
      const int64_t zx = ptxk::fastdiv(zz, u32_at(args, 14, 0), u32_at(args, 14, 4));
      if (cx > kMost || cy > kMost || zx > kMost) return VGPU_O40_SHAPE();
      const auto u = [](int64_t v) { return static_cast<uint64_t>(v) * 4; };
      at.push_back({px + u(cx * s_chan_x) + u(zx * s_samp_x), py + u(cy * s_chan_y) + u(zz * s_samp_y)});
      sp.out.emplace_back(pdst + u(c * s_chan_dst) + u(zz * s_samp_dst), uint64_t{gx} * 4);
      sp.in.push_back({at.back().x, u((gx - 1) * s_row + 2 * n), -1}), sp.in.push_back({at.back().y, u(2 * n), -1});
    }
  if (!sp.ok()) return VGPU_O40_SHAPE();
  char k[160];
  std::snprintf(k, sizeof k, "mul_mat_vec_f n=%lld grid=%ux%ux%u ids=%d", (long long)n, gx, gy, gz, pids != 0);
  key = k;
  runs.resize(planes);
  for (size_t i = 0; i < planes; ++i) runs[i].first = sp.out[i].first, runs[i].second.resize(sp.out[i].second);
  const bool wide = isa() >= 2;
  constexpr uint32_t kRows = 8;
  const uint64_t per = (gx + kRows - 1) / kRows;
  if (!each_item(planes * per, planes * gx * static_cast<uint64_t>(n + 128) / 4, nthreads, [&](uint64_t item) {
        const uint64_t p = item / per;
        std::vector<uint32_t> y(static_cast<size_t>(2 * n)), x(static_cast<size_t>(2 * n));
        if (!ptxkp::load_split(mem, at[p].y, y.data(), y.size() * 4, 8)) return false;
        for (uint32_t row = static_cast<uint32_t>(item % per) * kRows, end = std::min(gx, row + kRows); row < end; ++row) {
          if (!ptxkp::load_split(mem, at[p].x + static_cast<uint64_t>(row * s_row) * 4, x.data(), x.size() * 4, 8)) return false;
          uint32_t acc[kMvfThreads] = {}, warps[32] = {};
          mvf_scalar(x.data(), y.data(), wide ? mvf_avx2(x.data(), y.data(), n, acc) : 0, n, acc);
          for (uint32_t w = 0; w < kMvfThreads / 32; ++w) warps[w] = mvf_butterfly(acc + 32 * w);
          const uint32_t v = mvf_butterfly(warps);
          std::memcpy(runs[p].second.data() + row * 4, &v, 4);
        }
        return true;
      }))
    return VGPU_O40_MEMORY();
  return Took::Yes;
}

inline Took elem_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem, const ElemInstance& in,
                        unsigned nthreads, Runs& runs, std::string& key) {
  if (in.kind == ElemInstance::MatVecF) return mvf_launch(fn, eff, args, mem, nthreads, runs, key);
  if (in.kind == ElemInstance::NormRope) return norm_rope_launch(fn, eff, args, mem, in, nthreads, runs, key);
  using ptxfa::ok32;
  using EI = ElemInstance;
  if (eff.cluster[0] > 1 || !vgpu::mufu::enabled() || g_directed_rounding.load(std::memory_order_relaxed) != 0) return VGPU_O40_SHAPE();
  const auto s64 = [&](size_t i) { return i64_at(args, i); };
  const auto s32 = [&](size_t i) { return static_cast<int64_t>(static_cast<int32_t>(u32_at(args, i))); };
  const bool line = eff.block[1] == 1 && eff.block[2] == 1 && eff.grid[1] == 1 && eff.grid[2] == 1;
  const int64_t threads = static_cast<int64_t>(uint64_t{eff.grid[0]} * eff.block[0]);
  char k[240];
  ptxkp::Spans sp;
  constexpr int64_t kMost = int64_t{1} << 32;   // elements
  const auto load = [&](uint64_t a, void* to, int64_t n) { return ptxkp::load_split(mem, a, to, static_cast<uint64_t>(n) * 4, 4); };
  // The runs' addresses, checked before any work
  const auto place = [&] {
    if (!sp.ok()) return false;
    runs.resize(sp.out.size());
    for (size_t i = 0; i < runs.size(); ++i) runs[i].first = sp.out[i].first, runs[i].second.resize(sp.out[i].second);
    return true;
  };

  if (in.kind == EI::Silu || in.kind == EI::Sigmoid) {
    static constexpr uint32_t sizes[7] = {8, 8, 8, 8, 8, 8, 8};
    if (!param_sizes_are(fn, args, sizes) || !line) return VGPU_O40_SHAPE();
    const uint64_t x = u64_at(args, 0), g = u64_at(args, 1), dst = u64_at(args, 2);
    const int64_t n = std::min(s64(3), threads), ne0 = s64(4), o0 = s64(5), o1 = s64(6);
    if (n < 1 || n > kMost || ne0 < 1 || !small64({ne0, o0, o1})) return VGPU_O40_SHAPE();
    if ((x | g | dst) & 3) return VGPU_O40_MEMORY();
    const int64_t rows = (n + ne0 - 1) / ne0;
    std::snprintf(k, sizeof k, "%s n=%lld ne0=%lld apart=%d", in.kind == EI::Silu ? "gated_silu" : "gated_sigmoid", (long long)n, (long long)ne0, o0 != o1);
    key = k;
    const auto len = [&](int64_t r) { return std::min(ne0, n - r * ne0); };
    for (int64_t r = 0; r < rows; ++r) {
      const uint64_t b = static_cast<uint64_t>(len(r)) * 4;
      sp.out.emplace_back(dst + static_cast<uint64_t>(r * ne0) * 4, b);
      sp.in.push_back({x + static_cast<uint64_t>(r * o0) * 4, b, r}), sp.in.push_back({g + static_cast<uint64_t>(r * o1) * 4, b, r});
    }
    if (!place()) return VGPU_O40_SHAPE();
    // (chunks, so that one long row uses every host thread)
    constexpr int64_t kChunk = 1024;
    const int64_t per = (ne0 + kChunk - 1) / kChunk;
    const bool silu = in.kind == EI::Silu;
    if (!each_item(static_cast<uint64_t>(rows * per), static_cast<uint64_t>(n) * 48, nthreads, [&](uint64_t item) {
          const int64_t r = static_cast<int64_t>(item) / per, lo = static_cast<int64_t>(item) % per * kChunk, m = std::min(kChunk, len(r) - lo);
          if (m <= 0) return true;
          uint32_t a[kChunk], b[kChunk];
          const size_t ri = static_cast<size_t>(r);
          if (!load(sp.in[2 * ri].addr + static_cast<uint64_t>(lo) * 4, a, m) || !load(sp.in[2 * ri + 1].addr + static_cast<uint64_t>(lo) * 4, b, m)) return false;
          gate_many(silu, a, static_cast<size_t>(m));
          for (int64_t i = 0; i < m; ++i) a[i] = mul_ftz(a[i], b[i]);
          std::memcpy(runs[ri].second.data() + lo * 4, a, static_cast<size_t>(m) * 4);
          return true;
        }))
      return VGPU_O40_MEMORY();
    return Took::Yes;
  }

  if (in.kind == EI::Concat) {
    static constexpr uint32_t sizes[9] = {8, 8, 8, 8, 8, 8, 8, 8, 8};
    if (!param_sizes_are(fn, args, sizes) || !line) return VGPU_O40_SHAPE();
    const uint64_t a = u64_at(args, 0), b = u64_at(args, 1), dst = u64_at(args, 2);
    const int64_t ne00 = s64(3), ne0 = s64(6), ne1 = s64(7), ne2 = s64(8);
    if (!small64({ne00, ne0, ne1, ne2}) || ne0 < 1 || ne00 > ne0 || ne1 > kMost || ne2 > kMost || ne1 * ne2 > kMost / ne0 || ne1 * ne2 < 1) return VGPU_O40_SHAPE();
    if ((a | b | dst) & 3) return VGPU_O40_MEMORY();
    const int64_t rows = ne1 * ne2, ne10 = ne0 - ne00;
    std::snprintf(k, sizeof k, "concat0 rows=%lld ne=%lld+%lld", (long long)rows, (long long)ne00, (long long)ne10);
    key = k;
    sp.out.emplace_back(dst, static_cast<uint64_t>(rows * ne0) * 4);
    sp.in.push_back({a, static_cast<uint64_t>(rows * ne00) * 4, -1}), sp.in.push_back({b, static_cast<uint64_t>(rows * ne10) * 4, -1});
    if (!sp.ok()) return VGPU_O40_SHAPE();
    // (runs of whole rows, about 64 KiB each)
    const int64_t per = std::max<int64_t>(1, 16384 / ne0), items = (rows + per - 1) / per;
    runs.resize(static_cast<size_t>(items));
    if (!each_item(static_cast<uint64_t>(items), static_cast<uint64_t>(rows * ne0) / 8, nthreads, [&](uint64_t item) {
          const int64_t r0 = static_cast<int64_t>(item) * per, m = std::min(per, rows - r0);
          std::vector<uint32_t> x(static_cast<size_t>(m * ne00)), y(static_cast<size_t>(m * ne10));
          if ((ne00 && !load(a + static_cast<uint64_t>(r0 * ne00) * 4, x.data(), m * ne00)) || (ne10 && !load(b + static_cast<uint64_t>(r0 * ne10) * 4, y.data(), m * ne10))) return false;
          std::vector<uint8_t>& o = runs[item].second;
          o.resize(static_cast<size_t>(m * ne0) * 4), runs[item].first = dst + static_cast<uint64_t>(r0 * ne0) * 4;
          for (int64_t r = 0; r < m; ++r) {
            if (ne00) std::memcpy(o.data() + r * ne0 * 4, x.data() + r * ne00, static_cast<size_t>(ne00) * 4);
            if (ne10) std::memcpy(o.data() + (r * ne0 + ne00) * 4, y.data() + r * ne10, static_cast<size_t>(ne10) * 4);
          }
          return true;
        }))
      return VGPU_O40_MEMORY();
    return Took::Yes;
  }

  if (in.kind == EI::Copy) {
    static constexpr uint32_t sizes[17] = {8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8};
    if (!param_sizes_are(fn, args, sizes) || !line) return VGPU_O40_SHAPE();
    const uint64_t src = u64_at(args, 0), dst = u64_at(args, 1);
    const int64_t n = std::min(s64(2), threads);
    const int64_t e[3] = {s64(3), s64(4), s64(5)}, sb[4] = {s64(6), s64(7), s64(8), s64(9)}, f[3] = {s64(10), s64(11), s64(12)}, db[4] = {s64(13), s64(14), s64(15), s64(16)};
    if (n < 1 || n > kMost || !small64({sb[0], sb[1], sb[2], sb[3], db[0], db[1], db[2], db[3]}) || db[0] != 4) return VGPU_O40_SHAPE();
    for (int i = 0; i < 3; ++i)
      if (e[i] < 1 || f[i] < 1 || e[i] > kMost || f[i] > kMost) return VGPU_O40_SHAPE();
    if (e[0] * e[1] > kMost || f[0] * f[1] > kMost || ((src | dst) & 3) || ((sb[0] | sb[1] | sb[2] | sb[3] | db[1] | db[2] | db[3]) & 3)) return VGPU_O40_SHAPE();
    if (e[0] * e[1] > kMost / e[2] * 4 || f[0] * f[1] > kMost / f[2] * 4) return VGPU_O40_SHAPE();
    std::snprintf(k, sizeof k, "cpy_f32 n=%lld src=%lldx%lldx%lld/%lld dst=%lldx%lldx%lld", (long long)n, (long long)e[0], (long long)e[1], (long long)e[2], (long long)sb[0], (long long)f[0],
                  (long long)f[1], (long long)f[2]);
    key = k;
    // The pieces that lie in one source row and one destination row; those that follow each other in the destination make one run, up to 4096 values.
    struct Piece {
      uint64_t from;
      int64_t count;
    };
    struct Run {
      uint64_t to, lo, hi;   // the source bytes lie in [lo, hi)
      int64_t count;
      size_t first, pieces;
    };
    struct Walk {   // element i's address, i rising
      const int64_t *ne, *nb;
      int64_t c[4] = {};
      uint64_t at = 0;
      int64_t left() const { return ne[0] - c[0]; }
      void step(int64_t n) {
        if ((c[0] += n) == ne[0]) {
          c[0] = 0;
          if (++c[1] == ne[1]) {
            c[1] = 0;
            if (++c[2] == ne[2]) c[2] = 0, ++c[3];
          }
        }
        at = static_cast<uint64_t>(c[0] * nb[0] + c[1] * nb[1] + c[2] * nb[2] + c[3] * nb[3]);
      }
    };
    Walk from{e, sb}, to{f, db};
    std::vector<Piece> pieces;
    std::vector<Run> rs;
    for (int64_t i = 0; i < n;) {
      const int64_t c = std::min({n - i, from.left(), to.left(), int64_t{4096}});
      const uint64_t a = src + from.at, d = dst + to.at, z = a + static_cast<uint64_t>((c - 1) * sb[0]) + 4;
      if (!rs.empty() && rs.back().to + static_cast<uint64_t>(rs.back().count) * 4 == d && rs.back().count + c <= 4096) {
        Run& r = rs.back();
        r.lo = std::min(r.lo, a), r.hi = std::max(r.hi, z), r.count += c, ++r.pieces;
      } else {
        rs.push_back({d, a, z, c, pieces.size(), 1});
      }
      pieces.push_back({a, c});
      if (pieces.size() > (size_t{1} << 22)) return VGPU_O40_SHAPE();
      from.step(c), to.step(c), i += c;
    }
    for (const Run& r : rs) {
      sp.out.emplace_back(r.to, static_cast<uint64_t>(r.count) * 4);
      sp.in.push_back({r.lo, r.hi - r.lo, static_cast<int64_t>(sp.out.size()) - 1});
    }
    if (!place()) return VGPU_O40_SHAPE();
    if (!each_item(rs.size(), static_cast<uint64_t>(n) + pieces.size() * 8, nthreads, [&](uint64_t i) {
          const Run& r = rs[i];
          uint8_t* o = runs[i].second.data();
          if (r.pieces == 1 && sb[0] == 4) return ptxkp::load_split(mem, r.lo, o, runs[i].second.size(), 4);
          // The whole stretch of the source at once where it is not much more than what is wanted (and is there), else value by value.
          std::vector<uint8_t> row;
          if (r.hi - r.lo <= static_cast<uint64_t>(r.count) * 64) {
            row.resize(r.hi - r.lo);
            if (!mem.load_run(r.lo, row.data(), row.size(), 4)) row.clear();
          }
          for (size_t q = r.first; q < r.first + r.pieces; ++q) {
            const Piece& p = pieces[q];
            if (!row.empty()) {
              const uint8_t* const x = row.data() + (p.from - r.lo);
              if (sb[0] == 4) std::memcpy(o, x, static_cast<size_t>(p.count) * 4);
              else
                for (int64_t j = 0; j < p.count; ++j) std::memcpy(o + 4 * j, x + j * sb[0], 4);
            } else {
              for (int64_t j = 0; j < p.count; ++j)
                if (!mem.load_run(p.from + static_cast<uint64_t>(j * sb[0]), o + 4 * j, 4, 4)) return false;
            }
            o += p.count * 4;
          }
          return true;
        }))
      return VGPU_O40_MEMORY();
    return Took::Yes;
  }

  if (in.kind == EI::Conv) {
    static constexpr uint32_t sizes[12] = {8, 8, 8, 4, 4, 4, 4, 8, 4, 4, 4, 8};
    if (!param_sizes_are(fn, args, sizes) || eff.block != std::array<uint32_t, 3>{128, 1, 1} || eff.grid[2] != 1) return VGPU_O40_SHAPE();
    const uint64_t x = u64_at(args, 0), w = u64_at(args, 1), bias = u64_at(args, 2), dst = u64_at(args, 7);
    const int64_t xr = s32(4), xs = s32(5), wr = s32(6), d0 = s32(8), d1 = s32(9), d2 = s32(10), nt = s64(11), ns = eff.grid[0], nr = 128 * static_cast<int64_t>(eff.grid[1]);
    if (nt < 1 || nt > (1 << 24) || xr < 0 || xs < 0 || wr < 0 || d0 != 4 || d1 < 0 || d2 < 0 || ((xr | xs | wr | d1 | d2) & 3) || nr * ns > (1 << 26)) return VGPU_O40_SHAPE();
    if ((x | w | bias | dst) & 3) return VGPU_O40_MEMORY();
    ok32(ns * xs), ok32(ns * d2), ok32(nr * wr / 4), ok32(128 * (xr / 4));   // (what the kernel makes in 32 bits)
    std::snprintf(k, sizeof k, "ssm_conv<4> grid=%lldx%u nt=%lld bias=%d", (long long)ns, eff.grid[1], (long long)nt, bias != 0);
    key = k;
    for (int64_t s = 0; s < ns; ++s)
      for (int64_t t = 0; t < nt; ++t) sp.out.emplace_back(dst + static_cast<uint64_t>(s * d2 + t * d1), static_cast<uint64_t>(nr) * 4);
    for (int64_t s = 0; s < ns; ++s) sp.in.push_back({x + static_cast<uint64_t>(s * xs), static_cast<uint64_t>((nr - 1) * xr + (nt + 3) * 4), -1});
    sp.in.push_back({w, static_cast<uint64_t>((nr - 1) * wr) + 16, -1});
    if (bias) sp.in.push_back({bias, static_cast<uint64_t>(nr) * 4, -1});
    if (!place()) return VGPU_O40_SHAPE();
    if (!each_item(static_cast<uint64_t>(ns * nr / 64), static_cast<uint64_t>(ns * nr * nt) * 64, nthreads, [&](uint64_t item) {
          const int64_t s = static_cast<int64_t>(item) / (nr / 64), r0 = static_cast<int64_t>(item) % (nr / 64) * 64;
          std::vector<uint32_t> v(static_cast<size_t>(nt) + 3), out(static_cast<size_t>(nt) * 64);   // out: 64 rows of each t
          uint32_t c[4], b[64] = {};
          if (bias && !load(bias + static_cast<uint64_t>(r0) * 4, b, 64)) return false;
          for (int64_t r = r0; r < r0 + 64; ++r) {
            if (!load(w + static_cast<uint64_t>(r * wr), c, 4) || !load(x + static_cast<uint64_t>(s * xs + r * xr), v.data(), nt + 3)) return false;
            for (int64_t t = 0; t < nt; ++t) {
              uint32_t sum = 0;
              for (int j = 0; j < 4; ++j) sum = fma_ftz(v[static_cast<size_t>(t + j)], c[j], sum);
              out[static_cast<size_t>(t * 64 + r - r0)] = add_ftz(b[r - r0], sum);
            }
          }
          gate_many(true, out.data(), out.size());
          for (int64_t t = 0; t < nt; ++t) std::memcpy(runs[static_cast<size_t>(s * nt + t)].second.data() + 4 * r0, out.data() + t * 64, 256);
          return true;
        }))
      return VGPU_O40_MEMORY();
    return Took::Yes;
  }

  // k_bin_bcast: (src0, src1 (not read), dst, ne0, ne1, ne2, ne3 fd, ne10 .. ne13 fd, s1, s2, s3, s00, s01, s02, s03, s10, s11, s12, s13, src1)
  static constexpr uint32_t sizes[23] = {8, 8, 8, 4, 4, 4, 12, 12, 12, 12, 12, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8};
  if (!param_sizes_are(fn, args, sizes)) return VGPU_O40_SHAPE();
  const uint64_t src0 = u64_at(args, 0), dst = u64_at(args, 2), src1 = u64_at(args, 22);
  const int64_t ne0 = u32_at(args, 3), ne1 = u32_at(args, 4), ne2 = u32_at(args, 5);
  const FastDiv fz = fastdiv_at(args, 6), f10 = fastdiv_at(args, 7), f11 = fastdiv_at(args, 8), f12 = fastdiv_at(args, 9), f13 = fastdiv_at(args, 10);
  int64_t s[11];
  for (size_t i = 0; i < 11; ++i) s[i] = u32_at(args, 11 + i);
  const int64_t ty = static_cast<int64_t>(uint64_t{eff.block[1]} * eff.grid[1]), tz = static_cast<int64_t>(uint64_t{eff.block[2]} * eff.grid[2]);
  if (ne0 < 1 || ne0 + threads > INT32_MAX || ty > INT32_MAX || tz > INT32_MAX || s[3] != 1 || (s[7] != 1 && s[7] != 0) || (src0 & 3) || (src1 & 3) || (dst & 3)) return VGPU_O40_SHAPE();
  for (const FastDiv* f : {&fz, &f10, &f11, &f12, &f13})
    if (f->d < 1 || f->d > INT32_MAX) return VGPU_O40_SHAPE();
  const int64_t ncol = std::min<int64_t>(ne0, f10.d), rows1 = std::min(ty, ne1);
  if (rows1 * std::min<int64_t>(tz, ne2 * int64_t{fz.d}) > (1 << 24) || ne2 > INT32_MAX) return VGPU_O40_SHAPE();
  std::snprintf(k, sizeof k, "bin_%s ne=%lldx%lldx%lldx%u by=%ux%ux%ux%u s10=%lld", in.kind == EI::Add ? "add" : "mul", (long long)ne0, (long long)ne1, (long long)ne2, fz.d, f10.d, f11.d, f12.d, f13.d,
                (long long)s[7]);
  key = k;
  for (int64_t iz = 0; iz < tz; ++iz) {
    const uint32_t z = static_cast<uint32_t>(iz), i2 = fz.div(z), i3 = z - i2 * fz.d;
    if (i2 >= ne2 || i3 >= fz.d) continue;
    for (int64_t i1 = 0; i1 < rows1; ++i1) {
      const uint32_t y = static_cast<uint32_t>(i1);
      const int64_t j1 = y - f11.div(y) * f11.d, j2 = i2 - f12.div(i2) * f12.d, j3 = i3 - f13.div(i3) * f13.d, r = static_cast<int64_t>(sp.out.size());
      const uint64_t a = src0 + static_cast<uint64_t>(i3 * s[6] + i2 * s[5] + i1 * s[4]) * 4;
      if (src0 && !a) return VGPU_O40_SHAPE();
      sp.out.emplace_back(dst + static_cast<uint64_t>(i3 * s[2] + i2 * s[1] + i1 * s[0]) * 4, static_cast<uint64_t>(ne0) * 4);
      sp.in.push_back({a, src0 ? static_cast<uint64_t>(ne0) * 4 : 0, r});
      sp.in.push_back({src1 + static_cast<uint64_t>(j3 * s[10] + j2 * s[9] + j1 * s[8]) * 4, static_cast<uint64_t>(s[7] ? ncol : 1) * 4, s[7] && ncol == ne0 ? r : -1});
    }
  }
  if (!place()) return VGPU_O40_SHAPE();
  const bool add = in.kind == EI::Add;
  if (!each_item(runs.size(), runs.size() * static_cast<uint64_t>(ne0), nthreads, [&](uint64_t r) {
        std::vector<uint32_t> a(static_cast<size_t>(ne0), 0u), b(static_cast<size_t>(s[7] ? ncol : 1));
        if (src0 && !load(sp.in[2 * r].addr, a.data(), ne0)) return false;
        if (!load(sp.in[2 * r + 1].addr, b.data(), static_cast<int64_t>(b.size()))) return false;
        for (int64_t i = 0, j = 0; i < ne0; ++i, j = j + 1 == ncol ? 0 : j + 1) {   // j = i % ne10
          const uint32_t y = b[static_cast<size_t>(s[7] ? j : 0)], v = a[static_cast<size_t>(i)];
          a[static_cast<size_t>(i)] = add ? add_ftz(v, y) : mul_ftz(v, y);
        }
        std::memcpy(runs[r].second.data(), a.data(), a.size() * 4);
        return true;
      }))
    return VGPU_O40_MEMORY();
  return Took::Yes;
}
