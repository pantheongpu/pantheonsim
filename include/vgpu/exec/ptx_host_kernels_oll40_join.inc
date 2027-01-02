// Turbo (patch 0248, docs/cpuollama-r39.md): the small kernels that join partial results in Ollama v0.40.21, and its rotary embedding. Included
// by ptx_host_kernels_oll40.inc inside namespace ptxo40, whose switches, checks and rules it follows.
//
//   flash_attn_combine_results<D>, D = 128, 256              fattn-common.cuh: the KV rows of one column split over blocks (0049's <64>)
//   flash_attn_stream_k_fixup_uniform<D, n1, n2>             fattn-common.cuh: every tile split into P7 parts of equal length
//   mul_mat_q_stream_k_fixup<Q4_K | Q6_K, X, false, 0>       mmq.cuh: adds the partial tiles of a stream-k split
//   rope_norm<true, true, float, float | half>               rope.cu: the rotary embedding with frequency factors (0057 has <true, false>)
//
// Written from the sm_86 PTX with its operations in its order. New against the v0.21.0 forms:
//   combine      the result is 0 where the value and the row sum are both 0
//   uniform      the parts of tile t are the blocks t P7 ... t P7 + P7 - 1: the last one's value is in dst, its (max, row sum) in the fixup
//                buffer; the others are taken from the last to the first: M = max.ftz(M, m), the two scales ex2((old - M) log2 e), 0 unless
//                >= -20, val = fma.ftz(val, scale, mul.ftz(part, its scale)), the row sum the same; then as combine
//   mmq fixup    acc = add.ftz(part, acc) from +0, block by block backwards while the block before it did not end the tile, then
//                dst = add.ftz(acc, dst), all 128 rows of the tile; an id table (MoE) is refused
//   rope         0057's formulas with i0 - n_offs for i0, each frequency divided by its factor, three strides, and samples; the "in place" flag
//                (pairs outside the rotated range left alone) is refused where there are such pairs
// Index sums are made in 64 bits and refused where the kernel's 32-bit ones would wrap.

// acc = fma(s, x, acc); acc = fma(acc, s, x p); acc = acc + x. (x comes from memory and is flushed first, as the kernels' operations flush it: a
// negative subnormal times 1 plus +0 is +0, not -0.)
VGPU_O40_AVX2 inline void row_fma_avx2(uint32_t s, const uint32_t* x, uint32_t* acc, int n) {
  const __m256 v = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(s)));
  for (int i = 0; i < n; i += 8) {
    float *const a = reinterpret_cast<float*>(acc + i);
    _mm256_storeu_ps(a, vfma(v, vfl(_mm256_loadu_ps(reinterpret_cast<const float*>(x + i))), _mm256_loadu_ps(a)));
  }
}
VGPU_O40_AVX2 inline void row_mix_avx2(uint32_t s, uint32_t p, const uint32_t* x, uint32_t* acc, int n) {
  const __m256 sv = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(s))), pv = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(p)));
  for (int i = 0; i < n; i += 8) {
    float *const a = reinterpret_cast<float*>(acc + i);
    _mm256_storeu_ps(a, vfma(vfl(_mm256_loadu_ps(a)), sv, vfl(_mm256_mul_ps(vfl(_mm256_loadu_ps(reinterpret_cast<const float*>(x + i))), pv))));
  }
}
VGPU_O40_AVX2 inline void row_add_avx2(const uint32_t* x, uint32_t* acc, int n) {   // (one fixed NaN: the results are stored)
  for (int i = 0; i < n; i += 8) {
    float *const a = reinterpret_cast<float*>(acc + i);
    _mm256_storeu_ps(a, vcanon(vfl(_mm256_add_ps(_mm256_loadu_ps(a), vfl(_mm256_loadu_ps(reinterpret_cast<const float*>(x + i)))))));
  }
}
inline void row_fma(int level, uint32_t s, const uint32_t* x, uint32_t* acc, int n) {
  if (level >= 2) return row_fma_avx2(s, x, acc, n);
  for (int i = 0; i < n; ++i) acc[i] = fma_ftz(s, x[i], acc[i]);
}
inline void row_mix(int level, uint32_t s, uint32_t p, const uint32_t* x, uint32_t* acc, int n) {
  if (level >= 2) return row_mix_avx2(s, p, x, acc, n);
  for (int i = 0; i < n; ++i) acc[i] = fma_ftz(acc[i], s, mul_ftz(x[i], p));
}
inline void row_add(int level, const uint32_t* x, uint32_t* acc, int n) {
  if (level >= 2) return row_add_avx2(x, acc, n);
  for (int i = 0; i < n; ++i) acc[i] = add_ftz(x[i], acc[i]);
}
inline void quotient(const uint32_t* val, uint32_t sum, int n, std::vector<uint8_t>& out) {
  const bool zero = sum << 1 == 0;   // (both sums are flushed)
  out.resize(static_cast<size_t>(n) * 4);
  for (int i = 0; i < n; ++i) {
    const uint32_t v = zero && val[i] << 1 == 0 ? 0u : Engine::div_approx_ftz(val[i], sum);
    std::memcpy(out.data() + 4 * i, &v, 4);
  }
}

struct JoinInstance {
  enum Kind : uint8_t { Combine, Uniform, Mmq, Rope } kind;
  int a, b, c;   // Combine: D; Uniform: D, n1, n2; Mmq: type, X; Rope: 1 for half
  uint64_t print;
};
// Canonical prints of the library's sm_86 PTX.
constexpr JoinInstance kJoinInstances[] = {
    {JoinInstance::Combine, 128, 0, 0, 0xca773460c54e1b50ull}, {JoinInstance::Combine, 256, 0, 0, 0xe3374d84e8449feeull},
    {JoinInstance::Uniform, 128, 2, 1, 0xd4f35e21fbec96ffull}, {JoinInstance::Uniform, 128, 2, 2, 0xecdf15a5ba43881bull},
    {JoinInstance::Uniform, 128, 2, 4, 0xd8ef701a97d29324ull}, {JoinInstance::Uniform, 128, 2, 8, 0xb635e0ccd8ab2ff5ull},
    {JoinInstance::Uniform, 128, 2, 16, 0xe7152e37198be524ull}, {JoinInstance::Uniform, 128, 16, 1, 0x851b63f156ca4a5full},
    {JoinInstance::Uniform, 128, 16, 2, 0xf58569b704f2a3bbull}, {JoinInstance::Uniform, 128, 16, 4, 0xe95170d450f96ed3ull},
    {JoinInstance::Uniform, 256, 2, 1, 0x45b3a6a7970d6cd0ull}, {JoinInstance::Uniform, 256, 2, 2, 0xf7327f10279add40ull},
    {JoinInstance::Uniform, 256, 2, 4, 0x7e7bd55975a05bd5ull}, {JoinInstance::Uniform, 256, 2, 8, 0x63104b1081d1ea1cull},
    {JoinInstance::Uniform, 256, 2, 32, 0x2779a3f5099b7eb3ull}, {JoinInstance::Uniform, 256, 16, 1, 0x016baaeb8ab15a54ull},
    {JoinInstance::Uniform, 256, 16, 2, 0xb80f3c0b0f265e6aull}, {JoinInstance::Uniform, 256, 16, 4, 0x664574a50cf88c60ull},
    {JoinInstance::Mmq, 12, 8, 0, 0xdec8dec62e31d313ull}, {JoinInstance::Mmq, 12, 16, 0, 0xdcd3118829b77390ull},
    {JoinInstance::Mmq, 12, 24, 0, 0x339bbcd9ca0b9c87ull}, {JoinInstance::Mmq, 12, 32, 0, 0x67d166fe3d0373f1ull},
    {JoinInstance::Mmq, 12, 40, 0, 0xf4a77fdd91a981e0ull}, {JoinInstance::Mmq, 12, 48, 0, 0xd66fea97aa253875ull},
    {JoinInstance::Mmq, 12, 56, 0, 0xa1c2c9783401d72bull}, {JoinInstance::Mmq, 12, 64, 0, 0x2eedec958951d8aaull},
    {JoinInstance::Mmq, 12, 72, 0, 0x27d1c7ed4e47228dull}, {JoinInstance::Mmq, 12, 80, 0, 0xa5d8fbc2c241fce9ull},
    {JoinInstance::Mmq, 12, 88, 0, 0xd0cd08eadb78c8e1ull}, {JoinInstance::Mmq, 12, 96, 0, 0xa98c25f704f10d31ull},
    {JoinInstance::Mmq, 12, 104, 0, 0xd8901dcf6e51cc78ull}, {JoinInstance::Mmq, 12, 112, 0, 0x498a051d964ef1e7ull},
    {JoinInstance::Mmq, 12, 120, 0, 0x32dac4979a7f0791ull}, {JoinInstance::Mmq, 12, 128, 0, 0xc9a0cb512f0be27dull},
    {JoinInstance::Mmq, 14, 8, 0, 0xd991fd8009cb61fdull}, {JoinInstance::Mmq, 14, 16, 0, 0x8ca8c3c711e0101eull},
    {JoinInstance::Mmq, 14, 24, 0, 0x0f8d9a56d4e88091ull}, {JoinInstance::Mmq, 14, 32, 0, 0xc0859040eb862a3full},
    {JoinInstance::Mmq, 14, 40, 0, 0x88da4d34b2b7998aull}, {JoinInstance::Mmq, 14, 48, 0, 0x391681d96a827947ull},
    {JoinInstance::Mmq, 14, 56, 0, 0x54088ceff1e65989ull}, {JoinInstance::Mmq, 14, 64, 0, 0x0638de8a1b39cea0ull},
    {JoinInstance::Mmq, 14, 72, 0, 0xcc75a85f4335886full}, {JoinInstance::Mmq, 14, 80, 0, 0x926d9a76fad69723ull},
    {JoinInstance::Mmq, 14, 88, 0, 0x9fe806dc87113d5full}, {JoinInstance::Mmq, 14, 96, 0, 0xbc60033ed7ba8b27ull},
    {JoinInstance::Mmq, 14, 104, 0, 0xfbdedfa6c8d13eb2ull}, {JoinInstance::Mmq, 14, 112, 0, 0x40dfdf35970e0b11ull},
    {JoinInstance::Mmq, 14, 120, 0, 0x65aeedb9baba70d7ull}, {JoinInstance::Mmq, 14, 128, 0, 0x22058a27ea719683ull},
    {JoinInstance::Rope, 0, 0, 0, 0x0a85da9302e505c2ull}, {JoinInstance::Rope, 1, 0, 0, 0x289e439df60ec620ull},
};
inline std::string join_name(const JoinInstance& f) {
  const auto s = [](int v) { return std::to_string(v); };
  switch (f.kind) {
    case JoinInstance::Combine: return "_Z26flash_attn_combine_resultsILi" + s(f.a) + "EEvPKfPK6float2Pfi";
    case JoinInstance::Uniform: return "_Z33flash_attn_stream_k_fixup_uniformILi" + s(f.a) + "ELi" + s(f.b) + "ELi" + s(f.c) + "EEvPfPK6float2iiiiii5uint3S4_S4_";
    case JoinInstance::Mmq:
      return "_Z24mul_mat_q_stream_k_fixupIL9ggml_type" + s(f.a) + "ELi" + s(f.b) + "ELb0EL9ggml_prec30EEvPKiPK25ggml_cuda_mm_id_tile_specPfS7_5uint3iiiS8_iS8_iS8_";
    default: return std::string("_Z9rope_normILb1ELb1Ef") + (f.a ? "6__half" : "f") + "EvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib";
  }
}
inline const JoinInstance* join_instance(const std::string& n) {
  static const std::unordered_map<std::string, const JoinInstance*> by_name = [] {
    std::unordered_map<std::string, const JoinInstance*> m;
    for (const JoinInstance& f : kJoinInstances) m.emplace(join_name(f), &f);
    return m;
  }();
  const auto it = by_name.find(n);
  return it == by_name.end() ? nullptr : it->second;
}

inline Took combine_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem, int D,
                           unsigned nthreads, Runs& runs, std::string& key) {
  using ptxfa::ok32;
  static constexpr uint32_t sizes[4] = {8, 8, 8, 4};
  if (!param_sizes_are(fn, args, sizes) || eff.block != std::array<uint32_t, 3>{static_cast<uint32_t>(D), 1, 1}) return VGPU_O40_SHAPE();
  const uint64_t parts = u64_at(args, 0), meta = u64_at(args, 1), dst = u64_at(args, 2), blocks = uint64_t{eff.grid[0]} * eff.grid[1] * eff.grid[2];
  const int64_t pb = static_cast<int32_t>(u32_at(args, 3));
  if (pb < 1 || pb > 4096 || eff.shared_bytes < 8 * static_cast<uint64_t>(pb) || blocks < 1 || blocks > (uint64_t{1} << 22)) return VGPU_O40_SHAPE();
  if ((parts | meta | dst) & 3) return VGPU_O40_MEMORY();
  ok32(static_cast<int64_t>(blocks) * pb * D);
  key = "combine<" + std::to_string(D) + "> grid=" + std::to_string(eff.grid[0]) + "x" + std::to_string(eff.grid[1]) + "x" + std::to_string(eff.grid[2]) + " pb=" + std::to_string(pb);
  const int level = isa();
  runs.resize(blocks);
  // (block (x, y, z) is row (z gx + x) gy + y: every row once)
  if (!each_item(blocks, blocks * static_cast<uint64_t>(pb * D), nthreads, [&](uint64_t row) {
        std::vector<uint32_t> m(static_cast<size_t>(2 * pb)), part(static_cast<size_t>(pb * D)), num(static_cast<size_t>(D));
        if (!ptxkp::load_split(mem, meta + row * static_cast<uint64_t>(pb) * 8, m.data(), m.size() * 4, 4)) return false;
        if (!ptxkp::load_split(mem, parts + row * static_cast<uint64_t>(pb * D) * 4, part.data(), part.size() * 4, 4)) return false;
        uint32_t top = m[0], den = 0;
        for (int64_t l = 1; l < pb; ++l) top = Engine::max_ftz(top, m[static_cast<size_t>(2 * l)]);
        for (int64_t l = 0; l < pb; ++l) {
          const uint32_t s = ptxfa::ex2_of_diff(m[static_cast<size_t>(2 * l)], top);
          row_fma(level, s, &part[static_cast<size_t>(l * D)], num.data(), D);
          den = fma_ftz(s, m[static_cast<size_t>(2 * l + 1)], den);
        }
        runs[row].first = dst + row * static_cast<uint64_t>(D) * 4;
        quotient(num.data(), den, D, runs[row].second);
        return true;
      }))
    return VGPU_O40_MEMORY();
  Range r_parts, r_meta;
  r_parts.add(parts, blocks * static_cast<uint64_t>(pb * D) * 4), r_meta.add(meta, blocks * static_cast<uint64_t>(pb) * 8);
  return any_overlap(runs, {&r_parts, &r_meta}) ? VGPU_O40_SHAPE() : Took::Yes;
}

struct FastDiv {
  uint32_t mul, shift, d;
  uint32_t div(uint32_t v) const { return shift < 32 ? (static_cast<uint32_t>((uint64_t{v} * mul) >> 32) + v) >> shift : 0; }
};
inline FastDiv fastdiv_at(const std::vector<std::vector<uint8_t>>& args, size_t i) { return {u32_at(args, i, 0), u32_at(args, i, 4), u32_at(args, i, 8)}; }

inline Took uniform_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                           const JoinInstance& in, unsigned nthreads, Runs& runs, std::string& key) {
  using ptxfa::ok32;
  static constexpr uint32_t sizes[11] = {8, 8, 4, 4, 4, 4, 4, 4, 12, 12, 12};
  const int D = in.a;
  if (!param_sizes_are(fn, args, sizes) || eff.block != std::array<uint32_t, 3>{static_cast<uint32_t>(D), 1, 1}) return VGPU_O40_SHAPE();
  const uint64_t dst = u64_at(args, 0), fix = u64_at(args, 1);
  const auto s32 = [&](size_t i) { return static_cast<int64_t>(static_cast<int32_t>(u32_at(args, i))); };
  const int64_t ne01 = s32(2), ne02 = s32(3), total = s32(5), gqa = s32(6), per = s32(7), n1 = in.b, n2 = in.c, cols = n1 * n2;
  const FastDiv f1 = fastdiv_at(args, 8), f2 = fastdiv_at(args, 9), f3 = fastdiv_at(args, 10);
  const int64_t gx = eff.grid[0], gy = eff.grid[1], gz = eff.grid[2];
  if (gx < 1 || gx > (1 << 20) || gy < 1 || gy > n1 || gz < 1 || gz > n2 || ne01 < 1 || ne02 < 1 || total < 1 || gqa < 1 || per < 1 || per > 4096) return VGPU_O40_SHAPE();
  if ((dst & 3) || (fix & 7)) return VGPU_O40_MEMORY();
  ok32(gx * per), ok32(total * cols * 4 + gx * per * cols * D), ok32((total + gx * per) * cols);   // (every index into the buffer)
  char k[160];
  std::snprintf(k, sizeof k, "uniform<%d,%d,%d> grid=%lldx%lldx%lld ne01=%lld ne02=%lld gqa=%lld per=%lld", D, in.b, in.c, (long long)gx, (long long)gy, (long long)gz,
                (long long)ne01, (long long)ne02, (long long)gqa, (long long)per);
  key = k;
  Range r_fix;
  for (int64_t t = 0; t < gx; ++t) {
    const uint32_t v = static_cast<uint32_t>(t), sq = f1.div(v), v1 = v - sq * f1.d, kvh = f2.div(v1), v2 = v1 - kvh * f2.d, ht = f3.div(v2), jt = v2 - ht * f3.d;
    ok32(sq), ok32(kvh), ok32(ht), ok32(jt);
    if (int64_t{jt} * n1 > INT32_MAX - n1 || int64_t{ht} * n2 > INT32_MAX - n2) throw Refuse{};
    for (int64_t j = 0; j < gy && jt * n1 + j < ne01; ++j)
      for (int64_t c = 0; c < gz && ht * n2 + c < gqa; ++c) {
        const int64_t off = ok32(ok32(ok32(sq * ne01 + j) * ne02 + ok32(kvh * gqa) + ht * n2 + c) * D + ok32(jt * ok32(ne02 * n1 * D)) + D - 1) - (D - 1);
        // (the work is found again from the run's place: t, j and c)
        runs.emplace_back(dst + static_cast<uint64_t>(off) * 4, std::vector<uint8_t>());
        const uint64_t w = static_cast<uint64_t>(t) << 32 | static_cast<uint64_t>(j * n2 + c);
        runs.back().second.assign(reinterpret_cast<const uint8_t*>(&w), reinterpret_cast<const uint8_t*>(&w) + 8);
      }
  }
  const int level = isa();
  if (!each_item(runs.size(), runs.size() * static_cast<uint64_t>(per * D), nthreads, [&](uint64_t i) {
        uint64_t w;
        std::memcpy(&w, runs[i].second.data(), 8);
        const int64_t first = static_cast<int64_t>(w >> 32) * per, jc = static_cast<int64_t>(w & 0xFFFFFFFFu);
        uint32_t val[256], part[256], mr[2], t2[2];
        if (!ptxkp::load_split(mem, runs[i].first, val, static_cast<uint64_t>(D) * 4, 4)) return false;
        if (!ptxkp::load_split(mem, fix + static_cast<uint64_t>((first + per - 1) * cols + jc) * 8, mr, 8, 8)) return false;
        for (int64_t b = first + per - 2; b >= first; --b) {
          if (!ptxkp::load_split(mem, fix + static_cast<uint64_t>(total * cols * 4 + b * cols * D + jc * D) * 4, part, static_cast<uint64_t>(D) * 4, 4)) return false;
          if (!ptxkp::load_split(mem, fix + static_cast<uint64_t>((total + b) * cols + jc) * 8, t2, 8, 8)) return false;
          const uint32_t m = Engine::max_ftz(mr[0], t2[0]), dv = ptxk::sub_ftz(mr[0], m), da = ptxk::sub_ftz(t2[0], m);
          const uint32_t sv = ptxk::ltu_ftz(dv, 0xC1A00000u) ? 0u : Engine::ex2_ftz(mul_ftz(dv, 0x3FB8AA3Bu)), sa = ptxk::ltu_ftz(da, 0xC1A00000u) ? 0u : Engine::ex2_ftz(mul_ftz(da, 0x3FB8AA3Bu));
          row_mix(level, sv, sa, part, val, D);
          mr[1] = fma_ftz(mr[1], sv, mul_ftz(t2[1], sa)), mr[0] = m;
        }
        for (int d = 0; d < D; ++d) val[d] = ptxk::flush32(val[d]);   // (one part: the comparison with 0 flushes, and so does the quotient)
        quotient(val, ptxk::flush32(mr[1]), D, runs[i].second);
        return true;
      }))
    return VGPU_O40_MEMORY();
  if (!runs.empty()) r_fix.add(fix, static_cast<uint64_t>(total * cols * 4 + gx * per * cols * D) * 4), r_fix.add(fix, static_cast<uint64_t>((total + gx * per) * cols) * 8);
  return any_overlap(runs, {&r_fix}) ? VGPU_O40_SHAPE() : Took::Yes;
}

inline Took mmqfix_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem,
                          const JoinInstance& in, unsigned nthreads, Runs& runs, std::string& key) {
  using ptxfa::ok32;
  static constexpr uint32_t sizes[13] = {8, 8, 8, 8, 12, 4, 4, 4, 12, 4, 12, 4, 12};
  if (!param_sizes_are(fn, args, sizes) || eff.block != std::array<uint32_t, 3>{32, 4, 1} || eff.grid[1] > 4 || eff.grid[2] != 1) return VGPU_O40_SHAPE();
  if (u64_at(args, 0)) return VGPU_O40_SHAPE();   // an id table
  const uint64_t dst = u64_at(args, 2), tmp = u64_at(args, 3);
  const auto s32 = [&](size_t i) { return static_cast<int64_t>(static_cast<int32_t>(u32_at(args, i))); };
  const int64_t X = in.b, nrows = s32(5), ncols = s32(6), nb1 = s32(7), nb2 = s32(9), nb3 = s32(11), gx = eff.grid[0], rows = 32 * static_cast<int64_t>(eff.grid[1]);
  const FastDiv fb = fastdiv_at(args, 4), f8 = fastdiv_at(args, 8), f10 = fastdiv_at(args, 10), f12 = fastdiv_at(args, 12);
  if (nrows < 1 || nrows > INT32_MAX - 127 || ncols < 1 || nb1 < 0 || nb2 < 0 || nb3 < 0 || gx < 1 || gx > (1 << 20) || rows < 32) return VGPU_O40_SHAPE();
  for (const FastDiv* f : {&fb, &f8, &f10, &f12})
    if (f->d < 1 || f->d > INT32_MAX) return VGPU_O40_SHAPE();
  const int64_t total = ok32(ok32(ok32(ok32((nrows + 127) / 128 * fb.d) * f8.d) * f10.d) * f12.d);
  ok32(gx * X * 128);
  if ((dst | tmp) & 3) return VGPU_O40_MEMORY();
  char k[200];
  std::snprintf(k, sizeof k, "mmqfix<%d,%lld> grid=%lldx%u rows=%lld cols=%lld ncb=%u chan=%u/%u/%u", in.a, (long long)X, (long long)gx, eff.grid[1], (long long)nrows, (long long)ncols,
                fb.d, f8.d, f10.d, f12.d);
  key = k;
  const auto kbc_of = [&](int64_t b) { return static_cast<uint32_t>(b * total / gx); };
  struct Item {
    int64_t bx, col;
    uint32_t tile;
  };
  std::vector<Item> items;
  for (int64_t bx = 0; bx < gx; ++bx) {
    const uint32_t k0 = kbc_of(bx), k1 = kbc_of(bx + 1), t0 = fb.div(k0), t1 = fb.div(k1);
    if (k0 == k1 || t0 * fb.d == k0 || (t0 == t1 && t0 * fb.d != k1)) continue;
    const uint32_t a = f12.div(t0), tx = t0 - a * f12.d, b = f8.div(a), z = a - b * f8.d, ty = f10.div(b), w = b - ty * f10.d;
    ok32(tx), ok32(z), ok32(w);
    const int64_t at = w * nb3 + z * nb2 + ok32(ok32(nb1 * X) * tx) + ok32(int64_t{ty} * 128);
    for (int64_t c = 0; c < X && tx * X + c < ncols; ++c) {
      ok32(c * nb1 + 127);
      runs.emplace_back(dst + static_cast<uint64_t>(at + c * nb1) * 4, std::vector<uint8_t>());
      items.push_back({bx, c, t0});
    }
  }
  if (nb2 > (int64_t{1} << 30) || nb3 > (int64_t{1} << 30)) return VGPU_O40_SHAPE();
  const int level = isa();
  if (!each_item(items.size(), items.size() * 512, nthreads, [&](uint64_t i) {
        const Item& it = items[i];
        uint32_t acc[128] = {}, x[128];
        uint32_t stop = kbc_of(it.bx);
        for (int64_t b = it.bx - 1;; --b) {
          if (b < 0) return false;   // (llama.cpp's launches always find a block before)
          const uint32_t kb = kbc_of(b);
          if (kb == stop) continue;
          stop = kb;
          if (!ptxkp::load_split(mem, tmp + static_cast<uint64_t>((b * X + it.col) * 128) * 4, x, static_cast<uint64_t>(rows) * 4, 4)) return false;
          row_add(level, x, acc, static_cast<int>(rows));
          const uint32_t t = fb.div(kb);
          if (t * fb.d == kb || t < it.tile) break;
        }
        std::vector<uint8_t>& out = runs[i].second;
        out.resize(static_cast<size_t>(rows) * 4);
        if (!ptxkp::load_split(mem, runs[i].first, x, static_cast<uint64_t>(rows) * 4, 4)) return false;
        row_add(level, x, acc, static_cast<int>(rows));
        std::memcpy(out.data(), acc, out.size());
        return true;
      }))
    return VGPU_O40_MEMORY();
  Range r_tmp;
  if (!runs.empty()) r_tmp.add(tmp, static_cast<uint64_t>(gx * X * 128) * 4);
  return any_overlap(runs, {&r_tmp}) ? VGPU_O40_SHAPE() : Took::Yes;
}

// t: (c, s) of every pair; x and out: pairs
VGPU_O40_AVX2 inline int64_t rope_pairs_avx2(const uint32_t* t, const uint32_t* x, int64_t pairs, bool half, uint8_t* out) {
  const __m256 neg = _mm256_castsi256_ps(_mm256_set1_epi64x(0x80000000));
  int64_t q = 0;
  for (; q + 4 <= pairs; q += 4) {
    const __m256 cs = _mm256_loadu_ps(reinterpret_cast<const float*>(t + 2 * q)), v = vfl(_mm256_loadu_ps(reinterpret_cast<const float*>(x + 2 * q)));
    const __m256 u = _mm256_xor_ps(vfl(_mm256_mul_ps(_mm256_permute_ps(cs, 0xB1), _mm256_movehdup_ps(v))), neg);   // -(s x1), c x1
    const __m256 r = vcanon(vfma(cs, _mm256_moveldup_ps(v), u));
    if (half) _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 4 * q), _mm256_cvtps_ph(r, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    else _mm256_storeu_ps(reinterpret_cast<float*>(out + 8 * q), r);
  }
  return q;
}

inline Took rope40_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem, bool half,
                          unsigned nthreads, Runs& runs, std::string& key) {
  using MathOp = ptx::MathOp;
  using ptxfa::ok32;
  using ptxk::sub_ftz;
  static constexpr uint32_t sizes[23] = {8, 8, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8, 4, 4, 4, 8, 4, 8, 8, 4, 1};
  if (!param_sizes_are(fn, args, sizes)) return VGPU_O40_SHAPE();
  if (eff.block[2] != 1 || eff.grid[2] != 1 || eff.cluster[0] > 1 || !vgpu::mufu::enabled() || g_directed_rounding.load(std::memory_order_relaxed) != 0) return VGPU_O40_SHAPE();
  const auto s32 = [&](size_t i) { return static_cast<int64_t>(static_cast<int32_t>(u32_at(args, i))); };
  const uint64_t px = u64_at(args, 0), pdst = u64_at(args, 1), ppos = u64_at(args, 13), pff = u64_at(args, 19), prow = u64_at(args, 20);
  const int64_t ne0 = s32(2), ne1 = s32(3), ne2 = s32(4), s1 = s32(5), s2 = s32(6), s3 = s32(7), d1 = s32(8), d2 = s32(9), d3 = s32(10), n_dims = s32(11), n_offs = s32(12), srs = s32(21);
  const uint32_t freq_scale = u32_at(args, 14), ext = u32_at(args, 15), attn = u32_at(args, 16), corr0 = u32_at(args, 17, 0), corr1 = u32_at(args, 17, 4), theta_scale = u32_at(args, 18);
  const uint64_t nrow = uint64_t{eff.grid[0]} * eff.block[0], npair = uint64_t{eff.grid[1]} * eff.block[1];
  if (nrow < 1 || npair < 1 || nrow > (uint64_t{1} << 28) || npair > (uint64_t{1} << 28) || ne0 < 0 || ne1 < 1 || ne2 < 1 || n_dims < 0 || n_offs < 0) return VGPU_O40_SHAPE();
  if (!small64({s1, s2, s3, d1, d2, d3, srs})) return VGPU_O40_SHAPE();
  const int64_t n12 = ok32(ne1 * ne2), pairs = std::min<int64_t>(static_cast<int64_t>(npair), (ne0 + 1) / 2);
  if (n_offs & 1) return VGPU_O40_SHAPE();
  const int64_t q0 = std::min(n_offs / 2, pairs), q1 = std::min((ok32(n_dims + n_offs) + 1) / 2, pairs), rot = q1 - q0;   // the rotated pairs
  if (args[22][0] && rot != pairs) return VGPU_O40_SHAPE();
  const uint32_t esz = half ? 2 : 4;
  const char* ce = std::getenv("VGPU_PTX_CONTRACT");
  const bool contract = !(ce && ce[0] == '0');
  char k[200];
  std::snprintf(k, sizeof k, "rope40<%s> grid=%ux%u block=%ux%u ne0=%lld ne1=%lld ne2=%lld n_dims=%lld n_offs=%lld set_rows=%d", half ? "half" : "float", eff.grid[0], eff.grid[1],
                eff.block[0], eff.block[1], (long long)ne0, (long long)ne1, (long long)ne2, (long long)n_dims, (long long)n_offs, srs != 0);
  key = k;
  if (pairs < 1) return Took::Yes;
  // The channels and samples the rows meet
  const uint64_t nch = static_cast<uint64_t>(std::min<int64_t>((static_cast<int64_t>(nrow) + ne1 - 1) / ne1, ne2));
  Range r_x, r_pos, r_ff, r_ids;
  std::vector<int32_t> pos(nch);
  std::vector<uint32_t> ff(static_cast<size_t>(std::max<int64_t>(rot, 0)));
  std::vector<int64_t> ids(srs ? nch : 0);
  if ((px & 3) || (pdst & 3) || (ppos & 3) || (pff & 3)) return VGPU_O40_MEMORY();
  if (rot > 0) {
    if (!ptxkp::load_split(mem, ppos, pos.data(), nch * 4, 4) || !ptxkp::load_split(mem, pff, ff.data(), ff.size() * 4, 4)) return VGPU_O40_MEMORY();
    r_pos.add(ppos, nch * 4), r_ff.add(pff, ff.size() * 4);
  }
  if (srs) {
    if ((prow & 7) || !ptxkp::load_split(mem, prow, ids.data(), nch * 8, 8)) return VGPU_O40_MEMORY();
    r_ids.add(prow, nch * 8);
  }
  // c and s of every (channel, pair)
  std::vector<uint32_t> cs(rot > 0 ? nch * static_cast<uint64_t>(rot) * 2 : 0);
  const auto f32 = [](int64_t v) { return std::bit_cast<uint32_t>(static_cast<float>(static_cast<int32_t>(v))); };
  const bool yarn = (ptxk::flush32(ext) & 0x7FFFFFFFu) != 0;   // (a NaN is not equal to 0)
  const uint32_t lg = ptxol::Engine::approx_ftz(MathOp::Lg2, theta_scale);
  if (rot > 0 && !each_item(nch, cs.size() * 32, nthreads, [&](uint64_t c) {
        const uint32_t p = f32(pos[c]);
        for (int64_t q = 0; q < rot; ++q) {
          const uint32_t f21 = Engine::ex2_ftz(mul_ftz(Engine::div_approx_ftz(f32(2 * q), 0x40000000u), lg));
          const uint32_t f1 = Engine::div_approx_ftz(mul_ftz(f21, p), ff[static_cast<size_t>(q)]);
          uint32_t theta = mul_ftz(f1, freq_scale), msc = attn;
          if (yarn) {
            const uint32_t f29 = Engine::div_approx_ftz(sub_ftz(f32(q), corr0), Engine::max_ftz(0x3A83126Fu, sub_ftz(corr1, corr0)));
            const uint32_t f33 = ptxol::Engine::min_ftz(0x3F800000u, Engine::max_ftz(0u, f29)), f35 = mul_ftz(sub_ftz(0x3F800000u, f33), ext);
            theta = fma_ftz(f1, f35, mul_ftz(theta, sub_ftz(0x3F800000u, f35)));
            const uint32_t f40 = mul_ftz(ptxol::Engine::approx_ftz(MathOp::Lg2, ptxol::Engine::approx_ftz(MathOp::Rcp, freq_scale)), 0x3F317218u);
            msc = mul_ftz(fma_ftz(f40, 0x3DCCCCCDu, 0x3F800000u), msc);
          }
          uint32_t* const o = &cs[(c * static_cast<uint64_t>(rot) + static_cast<uint64_t>(q)) * 2];
          o[0] = mul_ftz(msc, ptxol::Engine::approx_ftz(MathOp::Cos, theta));
          o[1] = mul_ftz(msc, ptxol::Engine::approx_ftz(MathOp::Sin, theta));
        }
        return true;
      }))
    return VGPU_O40_MEMORY();
  const uint64_t span = static_cast<uint64_t>(pairs) * 2;
  std::vector<uint64_t> xa(nrow);
  runs.resize(nrow);
  for (uint64_t i = 0; i < nrow; ++i) {
    const int64_t row = static_cast<int64_t>(i), i3 = row / n12, r = row % n12, i2 = r / ne1, i1 = r % ne1;
    int64_t base = 0;
    if (srs) {
      const int64_t id = static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(ids[static_cast<size_t>(i2)])));
      base = ok32(ok32(id) * srs);
    } else {
      base = ok32(ok32(i3 * d3) + ok32(i2 * d2));
    }
    const int64_t x = ok32(ok32(ok32(i3 * s3) + ok32(i2 * s2)) + ok32(i1 * s1) + static_cast<int64_t>(span)) - static_cast<int64_t>(span);
    const int64_t d = ok32(base + ok32(i1 * d1) + static_cast<int64_t>(span)) - static_cast<int64_t>(span);
    xa[i] = px + static_cast<uint64_t>(x) * 4;
    r_x.add(xa[i], span * 4);
    runs[i].first = pdst + static_cast<uint64_t>(d) * esz;
    if (runs[i].first & (half ? 3 : 7)) return VGPU_O40_MEMORY();   // (a pair is stored at once)
    runs[i].second.resize(span * esz);
  }
  if (any_overlap(runs, {&r_x, &r_pos, &r_ff, &r_ids})) return VGPU_O40_SHAPE();
  const int level = isa();
  if (!each_item(nrow, nrow * span, nthreads, [&](uint64_t i) {
        std::vector<uint32_t> x(span);
        if (!ptxkp::load_split(mem, xa[i], x.data(), span * 4, 4)) return false;
        uint8_t* const out = runs[i].second.data();
        const uint64_t c = (i % static_cast<uint64_t>(n12)) / static_cast<uint64_t>(ne1);
        const uint32_t* const t = rot > 0 ? &cs[c * static_cast<uint64_t>(rot) * 2] : nullptr;
        const int64_t wide = level >= 2 && contract && rot > 0 ? q0 + rope_pairs_avx2(t, x.data() + 2 * q0, rot, half, out + static_cast<uint64_t>(2 * q0) * esz) : q0;
        for (int64_t q = 0; q < pairs; ++q) {
          if (q >= q0 && q < wide) continue;
          uint32_t v0 = x[static_cast<size_t>(2 * q)], v1 = x[static_cast<size_t>(2 * q + 1)];
          if (q >= q0 && q < q1) {
            const uint32_t co = t[2 * (q - q0)], si = t[2 * (q - q0) + 1], a0 = v0, a1 = v1;
            v0 = contract ? fma_ftz(co, a0, mul_ftz(si, a1) ^ 0x80000000u) : sub_ftz(mul_ftz(co, a0), mul_ftz(si, a1));
            v1 = fma_ftz(a0, si, mul_ftz(co, a1));
          }
          if (half) {
            const uint16_t h[2] = {Engine::cvt_rn_f16(v0), Engine::cvt_rn_f16(v1)};
            std::memcpy(out + 4 * q, h, 4);
          } else {
            const uint32_t f[2] = {v0, v1};
            std::memcpy(out + 8 * q, f, 8);
          }
        }
        return true;
      }))
    return VGPU_O40_MEMORY();
  return Took::Yes;
}

inline Took join_launch(const ptx::EntryFn& fn, const LaunchConfig& eff, const std::vector<std::vector<uint8_t>>& args, MemoryManager& mem, const JoinInstance& in,
                        unsigned nthreads, Runs& runs, std::string& key) {
  if (eff.cluster[0] > 1 || !vgpu::mufu::enabled() || g_directed_rounding.load(std::memory_order_relaxed) != 0) return VGPU_O40_SHAPE();
  switch (in.kind) {
    case JoinInstance::Combine: return combine_launch(fn, eff, args, mem, in.a, nthreads, runs, key);
    case JoinInstance::Uniform: return uniform_launch(fn, eff, args, mem, in, nthreads, runs, key);
    case JoinInstance::Mmq: return mmqfix_launch(fn, eff, args, mem, in, nthreads, runs, key);
    default: return rope40_launch(fn, eff, args, mem, in.a != 0, nthreads, runs, key);
  }
}
