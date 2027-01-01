// CPU turbo, patch 0041 (docs/ergo-moe-route.md): the routing kernels of a PyTorch MoE expert loop as host operations
// (include/vgpu/runtime/turbo_route.hpp). No nvcc, no driver. The kernels' meaning is written out here from their source (PyTorch 2.14.1
// aten/src/ATen/native/cuda/Nonzero.cu, ScatterGatherKernel.cu and TmaScatterAddKernel.cu, torch/headeronly/cuda/KernelUtils.h fastSpecializedAtomicAdd, CCCL's
// DeviceCompactInitKernel and ScanTileState::InitializeStatus) and run thread by thread over a MemoryManager, with the half, bfloat16 and float
// adds written out here too (IEEE sums, correctly rounded; the canonical NaN; f32 with flush to zero), so the test does not lean on the
// simulator's functions the host path calls. The host path must leave the same bytes, or decline. What the test cannot say is that the
// machine code in a PyTorch wheel is that source: that is what the first launches of every kernel check at run time (exercised here with a
// wrong "simulator" result) and what scripts/r19/moe_prove.sh checks on every launch of mini-Ergo.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "vgpu/memory.hpp"
#include "vgpu/runtime/turbo_route.hpp"
#include "vtest.hpp"

using namespace vgpu;
namespace tr = vgpu::turbo_route;

namespace {
const int g_env = (setenv("VGPU_TURBO_ROUTE_VERIFY", "0", 1), unsetenv("VGPU_COUNTERS"), unsetenv("VGPU_COUNTERS_FILE"), unsetenv("VGPU_TURBO_ROUTE"), 0);

// Names as PyTorch 2.14.1+cu130 has them (from a mini-Ergo run).
const std::string kCount =
    "_ZN14at_cuda_detail3cub6detail6reduce28DeviceReduceSingleTileKernelINS2_10policy_hubIiyN4cuda3std3__44plusIvEEE10Policy1000EN6thrust45THRUST_300001_SM_750_800_860_900_1000_1200_NS18transform_iteratorIN2at6native43_GLOBAL__N__a7e516da_10_Nonzero_cu_cba1aaa09NonZeroOpIbEEPKbNSD_11use_defaultESM_EEPiyS9_iiNS7_10__identityEEEvT0_T1_T2_T3_T4_T6_";
const std::string kInit = "_ZN14at_cuda_detail3cub6detail4scan23DeviceCompactInitKernelINS0_13ScanTileStateIiLb1EEEPiEEvT_iT0_";
const std::string kSelect =
    "_ZN14at_cuda_detail3cub6detail6select23DeviceSelectSweepKernelINS2_10policy_hubIlbiLb0ELNS0_10SelectImplE0EE10Policy1000EN6thrust45THRUST_300001_SM_750_800_860_900_1000_1200_NS17counting_iteratorIlNS9_11use_defaultESB_SB_EENS9_18transform_iteratorIN2at6native43_GLOBAL__N__a7e516da_10_Nonzero_cu_cba1aaa09NonZeroOpIbEEPKbSB_SB_EEPlPiNS0_13ScanTileStateIiLb1EEENS0_8NullTypeESQ_iNS2_19streaming_context_tIlLb1EEELS5_0EEEvT0_T1_T2_T3_T4_T5_T6_T7_iT8_NS1_7vsmem_tE";
const std::string kIndices = "_ZN2at6native43_GLOBAL__N__a7e516da_10_Nonzero_cu_cba1aaa013write_indicesIlEEvPlNS1_10TensorDimsIT_EEiS5_S3_l";
const std::string kTmaHalf = "_ZN2at6native22tma_scatter_add_kernelIN3c104HalfElEEvPT_PKS4_PKT0_iilllii";
std::string tma_name(int t, bool i32) {   // t: 0 half, 1 bfloat16, 2 float, 3 double
  static const char* const ty[] = {"N3c104HalfE", "N3c108BFloat16E", "f", "d"};
  return std::string("_ZN2at6native22tma_scatter_add_kernelI") + ty[t] + (i32 ? "i" : "l") + (t < 2 ? "EEvPT_PKS4_PKT0_iilllii" : "EEvPT_PKS2_PKT0_iilllii");
}
std::string scatter_name(const char* type) {
  return std::string("_ZN2at6native34_scatter_gather_elementwise_kernelILi128ELi8EZNS0_36_cuda_scatter_gather_internal_kernelILb1E") + type +
         "lEclINS0_9ReduceAddEEEvRNS_14TensorIteratorElllRKT_EUliE_EEviT1_";
}
std::string with_flag_type(std::string name, char t) {
  const size_t m = name.find("9NonZeroOpIb");
  name[m + 11] = t;
  name[m + 16] = t;
  return name;
}

struct Launch {
  uint32_t grid[3] = {1, 1, 1}, block[3] = {1, 1, 1};
  std::vector<std::vector<uint8_t>> args;
};
template <class T>
std::vector<uint8_t> arg(T v, size_t size = sizeof(T)) {
  std::vector<uint8_t> a(size, 0x5a);
  std::memcpy(a.data(), &v, sizeof(T));
  return a;
}
std::vector<uint8_t> bytes_at(const MemoryManager& mm, uint64_t addr, uint64_t len) {
  std::vector<uint8_t> v(len);
  mm.read(addr, v.data(), len);
  return v;
}
void randomize(MemoryManager& mm, std::mt19937_64& rng, uint64_t addr, uint64_t len) {
  std::vector<uint8_t> v(len);
  for (auto& b : v) b = static_cast<uint8_t>(rng());
  mm.write(addr, v.data(), len);
}
template <class T>
T ld(const MemoryManager& mm, uint64_t a) {
  T v;
  mm.read(a, &v, sizeof(T));
  return v;
}
template <class T>
void st(MemoryManager& mm, uint64_t a, T v) {
  mm.write(a, &v, sizeof(T));
}

// ---- the kernels, from their source --------------------------------------------------------------------------------------------------------

// DeviceReduceSingleTileKernel over transform_iterator<NonZeroOp<T>>: init + sum of (x != 0).
void ref_count(MemoryManager& mm, uint64_t in, uint64_t out, uint64_t n, int32_t init, uint32_t es) {
  int32_t s = init;
  for (uint64_t i = 0; i < n; ++i) {
    std::vector<uint8_t> e = bytes_at(mm, in + i * es, es);
    bool nz = false;
    for (uint8_t b : e) nz = nz || b;
    s += nz;
  }
  st(mm, out, s);
}
// DeviceCompactInitKernel: tile_state.InitializeStatus(num_tiles), then *d_num_selected_out = 0, thread by thread.
void ref_init(MemoryManager& mm, const Launch& L, uint64_t desc, int32_t tiles, uint64_t nsel) {
  for (uint32_t b = 0; b < L.grid[0]; ++b)
    for (uint32_t t = 0; t < L.block[0]; ++t) {
      const int64_t tile_idx = int64_t{b} * L.block[0] + t;
      uint64_t val = 0;   // TxnWord val = TxnWord()
      if (tile_idx < tiles) {
        const uint32_t status = 99;   // SCAN_TILE_INVALID
        std::memcpy(&val, &status, 4);
        st(mm, desc + (32 + static_cast<uint64_t>(tile_idx)) * 8, val);
      }
      if (b == 0 && t < 32) {
        const uint32_t status = 0;   // SCAN_TILE_OOB
        std::memcpy(&val, &status, 4);
        st(mm, desc + uint64_t{t} * 8, val);
      }
      if (b == 0 && t == 0) st<int32_t>(mm, nsel, 0);
    }
}
// DeviceSelectSweepKernel, one tile, one partition: a block-wide exclusive scan of the flags gives each selected item its place.
void ref_select(MemoryManager& mm, int64_t start, uint64_t flags, uint32_t es, uint64_t out, uint64_t nsel, int32_t n) {
  int32_t place = 0;
  for (int32_t i = 0; i < n; ++i) {
    std::vector<uint8_t> e = bytes_at(mm, flags + static_cast<uint64_t>(i) * es, es);
    bool nz = false;
    for (uint8_t b : e) nz = nz || b;
    if (nz) st<int64_t>(mm, out + 8 * static_cast<uint64_t>(place++), start + i);
  }
  st(mm, nsel, place);
}
// write_indices<long>, thread by thread (blocks of 256), as in Nonzero.cu.
void ref_indices(MemoryManager& mm, const Launch& L, uint64_t inp, const int64_t* sizes, int ndim, int64_t n, uint64_t total, int64_t fill) {
  for (uint32_t b = 0; b < L.grid[0]; ++b)
    for (uint32_t t = 0; t < L.block[0]; ++t) {
      const int64_t index = t + int64_t{b} * L.block[0];
      const bool cond = total == 0 || index < ld<int64_t>(mm, total);
      if (index < n && cond) {
        int64_t div = 1;
        const int64_t idx_flat = ld<int64_t>(mm, inp + 8 * static_cast<uint64_t>(index));
        for (int dim = 25; dim >= 0; dim--) {
          if (dim > ndim - 1) continue;
          const int64_t dim_size = sizes[dim];
          st<int64_t>(mm, inp + 8 * static_cast<uint64_t>(index + dim * n), (idx_flat / div) % dim_size);
          div *= dim_size;
        }
      } else if (index < n) {
        for (int dim = ndim - 1; dim > 0; dim--) st<int64_t>(mm, inp + 8 * static_cast<uint64_t>(index + dim * n), fill);
      }
    }
}

// Half and bfloat16 written out: to double exactly, and from double to nearest even.
double h2d(uint16_t h) {
  const int e = (h >> 10) & 31, m = h & 1023;
  const double v = e == 0 ? std::ldexp(m, -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(1024 + m, e - 25);
  return (h & 0x8000) ? -v : v;
}
double b2d(uint16_t b) {
  const uint32_t w = uint32_t{b} << 16;
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}
uint16_t d2h(double v) {
  if (v != v) return 0x7fff;
  const uint16_t sign = std::signbit(v) ? 0x8000 : 0;
  v = std::fabs(v);
  if (v >= 65520.0) return sign | 0x7c00;
  // Every half is a multiple of 2^-24 below 2^-14 and of 2^(e-10) in binade e: scale to an integer of the right ulp and round to even.
  int e;
  std::frexp(v, &e);   // v in [2^(e-1), 2^e)
  const int ulp = std::max(e - 1 - 10, -24);
  double q = std::nearbyint(std::ldexp(v, -ulp));   // (round to nearest even: the default mode)
  double r = std::ldexp(q, ulp);
  if (r == 0) return sign;
  int re;
  std::frexp(r, &re);
  const int exp = re - 1;   // r in [2^exp, 2^(exp+1))
  if (exp < -14) return sign | static_cast<uint16_t>(std::ldexp(r, 24));
  return sign | static_cast<uint16_t>(((exp + 15) << 10) | (static_cast<int>(std::ldexp(r, 10 - exp)) - 1024));
}
// To bfloat16, nearest even: through float (exact enough: rounding to 53, then 24, then 8 bits is rounding once, as 53 >= 2 * 24 + 2 and
// 24 >= 2 * 8 + 2), then to nearest even on the low 16 bits.
uint16_t d2b(double v) {
  if (v != v) return 0x7fff;
  const float f = static_cast<float>(v);
  uint32_t w;
  std::memcpy(&w, &f, 4);
  const uint32_t lsb = (w >> 16) & 1;
  w += 0x7fff + lsb;
  return static_cast<uint16_t>(w >> 16);
}
// The sum of two 16-bit values, correctly rounded (a sum of two halves is exact in double; for bfloat16, double then 16 bits is rounding once).
uint16_t add16(uint16_t a, uint16_t b, bool bf) { return bf ? d2b(b2d(a) + b2d(b)) : d2h(h2d(a) + h2d(b)); }
float ftz(float x) { return std::fpclassify(x) == FP_SUBNORMAL ? std::copysign(0.0f, x) : x; }

enum class T { Half, BF16, F32, F64 };
uint32_t tbytes(T t) { return t == T::F32 ? 4 : t == T::F64 ? 8 : 2; }

// One atomic add of fastSpecializedAtomicAdd, at element `index` of `tensor` (as the device does it, on memory).
void ref_atomic(MemoryManager& mm, T t, uint64_t tensor, int64_t index, int64_t numel, uint64_t value) {
  const uint32_t es = tbytes(t);
  const uint64_t at = tensor + static_cast<uint64_t>(index) * es;
  if (t == T::F32) {
    float o, v;
    const uint32_t vb = static_cast<uint32_t>(value);
    o = ld<float>(mm, at);
    std::memcpy(&v, &vb, 4);
    const float r = ftz(ftz(o) + ftz(v));
    st<uint32_t>(mm, at, r != r ? 0x7fffffffu : [&] { uint32_t w; std::memcpy(&w, &r, 4); return w; }());
    return;
  }
  if (t == T::F64) {
    const double o = ld<double>(mm, at);
    double v;
    std::memcpy(&v, &value, 8);
    st<double>(mm, at, std::isnan(v) ? v : std::isnan(o) ? o : o + v);
    return;
  }
  const bool bf = t == T::BF16;
  const uint16_t v = static_cast<uint16_t>(value);
  const bool low_byte = at % 4 == 0;
  if (low_byte && index < numel - 1) {
    st<uint16_t>(mm, at, add16(ld<uint16_t>(mm, at), v, bf));
    st<uint16_t>(mm, at + 2, add16(ld<uint16_t>(mm, at + 2), 0, bf));
  } else if (!low_byte && index > 0) {
    st<uint16_t>(mm, at - 2, add16(ld<uint16_t>(mm, at - 2), 0, bf));
    st<uint16_t>(mm, at, add16(ld<uint16_t>(mm, at), v, bf));
  } else {
    st<uint16_t>(mm, at, add16(ld<uint16_t>(mm, at), v, bf));
  }
}

// The scatter lambda's bytes: OffsetCalculator<3> (dims, IntDivider sizes_[25], strides_[25][3]) and the captures, the rest noise.
struct IntDiv {
  uint32_t divisor, m1, shift;
  explicit IntDiv(uint32_t d) : divisor(d) {
    for (shift = 0; shift < 32; shift++)
      if ((1U << shift) >= divisor) break;
    const uint64_t one = 1;
    m1 = static_cast<uint32_t>(((one << 32) * ((one << shift) - divisor)) / divisor + 1);
  }
};
struct Scatter {
  std::vector<uint32_t> sizes;
  std::vector<std::array<uint32_t, 3>> strides;   // bytes: self, src, index
  uint64_t index_ptr, self, src;
  int64_t index_size, index_stride, numel;
  int32_t N;
};
Launch scatter_launch(std::mt19937_64& rng, const Scatter& s) {
  std::vector<uint8_t> a(664);
  for (auto& b : a) b = static_cast<uint8_t>(rng());
  const int32_t dims = static_cast<int32_t>(s.sizes.size());
  std::memcpy(a.data(), &dims, 4);
  for (size_t d = 0; d < s.sizes.size(); ++d) {
    const IntDiv v(s.sizes[d]);
    std::memcpy(a.data() + 4 + 12 * d, &v, 12);
    for (int g = 0; g < 3; ++g) std::memcpy(a.data() + 304 + (d * 3 + static_cast<size_t>(g)) * 4, &s.strides[d][static_cast<size_t>(g)], 4);
  }
  std::memcpy(a.data() + 608, &s.index_ptr, 8);
  std::memcpy(a.data() + 616, &s.index_size, 8);
  std::memcpy(a.data() + 632, &s.self, 8);
  std::memcpy(a.data() + 640, &s.index_stride, 8);
  std::memcpy(a.data() + 648, &s.numel, 8);
  std::memcpy(a.data() + 656, &s.src, 8);
  Launch L;
  L.block[0] = 128;
  L.grid[0] = static_cast<uint32_t>((s.N + 1023) / 1024);
  L.args = {arg(s.N), a};
  return L;
}
// _scatter_gather_elementwise_kernel<128, 8>: block b, step i, thread t hands idx = 1024 b + t + 128 i to the lambda; the threads' order on the
// card is the simulator's to pick, so the reference takes them in an order of its own (a permutation of the elements).
void ref_scatter(MemoryManager& mm, T t, const Scatter& s, const std::vector<int32_t>& order) {
  for (int32_t i : order) {
    uint32_t lin = static_cast<uint32_t>(i), off[3] = {0, 0, 0};
    for (size_t d = 0; d < s.sizes.size(); ++d) {
      const uint32_t q = lin / s.sizes[d], r = lin % s.sizes[d];
      for (int g = 0; g < 3; ++g) off[g] += r * s.strides[d][static_cast<size_t>(g)];
      lin = q;
    }
    const int64_t idx = ld<int64_t>(mm, s.index_ptr + off[2]);
    uint64_t v = 0;
    mm.read(s.src + off[1], &v, tbytes(t));
    ref_atomic(mm, t, s.self + off[0], idx * s.index_stride, s.numel, v);
  }
}


// tma_scatter_add_kernel, from its source: entry e (warp e % entries_per_block of block e / entries_per_block) adds row e of src into row
// idx[e] of self, chunk by chunk (block y takes chunks y, y + gridDim.y, ...), each chunk one cp.reduce.async.bulk: an add per element
// (.noftz half and bfloat16 correctly rounded, the canonical NaN; float and double IEEE adds). The reference takes the entries, chunks and
// elements in an order of its own.
struct Tma {
  uint64_t self, src, idx;
  int32_t num_ind, D;
  int64_t dim_size, self_stride, src_stride;
  int32_t epb, chunk;
};
Launch tma_launch(const Tma& m, int t, bool i32) {
  (void)t;
  (void)i32;
  Launch L;
  L.block[0] = static_cast<uint32_t>(m.epb) * 32;
  L.grid[0] = static_cast<uint32_t>((m.num_ind + m.epb - 1) / m.epb);
  const int32_t chunks = (m.D + m.chunk - 1) / m.chunk;
  L.grid[1] = static_cast<uint32_t>(std::max(1, chunks / 4));
  L.args = {arg(m.self), arg(m.src), arg(m.idx), arg(m.num_ind), arg(m.D), arg(m.dim_size), arg(m.self_stride), arg(m.src_stride), arg(m.epb), arg(m.chunk)};
  return L;
}
void ref_tma(MemoryManager& mm, int t, bool i32, const Tma& m, std::mt19937_64& rng) {
  const uint32_t es = t == 2 ? 4 : t == 3 ? 8 : 2;
  std::vector<std::pair<int32_t, int32_t>> work;   // (entry, element)
  for (int32_t e = 0; e < m.num_ind; ++e)
    for (int32_t o = 0; o < m.D; ++o) work.push_back({e, o});
  std::shuffle(work.begin(), work.end(), rng);
  for (const auto& [e, o] : work) {
    const int64_t ind = i32 ? ld<int32_t>(mm, m.idx + 4 * static_cast<uint64_t>(e)) : ld<int64_t>(mm, m.idx + 8 * static_cast<uint64_t>(e));
    const uint64_t d = m.self + (static_cast<uint64_t>(ind) * static_cast<uint64_t>(m.self_stride) + static_cast<uint64_t>(o)) * es;
    const uint64_t s = m.src + (static_cast<uint64_t>(e) * static_cast<uint64_t>(m.src_stride) + static_cast<uint64_t>(o)) * es;
    if (es == 2) st<uint16_t>(mm, d, add16(ld<uint16_t>(mm, d), ld<uint16_t>(mm, s), t == 1));
    else if (es == 4) st<float>(mm, d, static_cast<float>(static_cast<double>(ld<float>(mm, d)) + static_cast<double>(ld<float>(mm, s))));
    else st<double>(mm, d, ld<double>(mm, d) + ld<double>(mm, s));
  }
}

enum class Took { Declined, Same, Differs };
// The host path against a reference: the result consider() works out, written, is what `ref` leaves (from the same memory).
template <class Ref>
Took host_vs(MemoryManager& mm, const std::string& name, const Launch& L, uint64_t watch, uint64_t watch_len, Ref&& ref) {
  tr::Result r;
  const std::vector<uint8_t> before = bytes_at(mm, watch, watch_len);
  if (tr::consider(name, &mm, L.grid, L.block, L.args, mm, &r) != tr::Outcome::Host) return bytes_at(mm, watch, watch_len) == before ? Took::Declined : Took::Differs;
  tr::apply(name, r, mm);
  const std::vector<uint8_t> host = bytes_at(mm, watch, watch_len);
  mm.write(watch, before.data(), watch_len);
  ref();
  const bool same = bytes_at(mm, watch, watch_len) == host;
  return same ? Took::Same : Took::Differs;
}

// Interesting 16-bit values: zeros of both signs, subnormals, the largest finite, infinities, NaNs, and ordinary ones.
uint16_t value16(std::mt19937_64& rng, bool bf) {
  static const uint16_t kHalf[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0x7c01, 0xfe55, 0x3c00, 0xbc00, 0x0400};
  static const uint16_t kBf[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc0, 0x7f81, 0xffaa, 0x3f80, 0xbf80, 0x0080};
  if (rng() % 4 == 0) return bf ? kBf[rng() % 15] : kHalf[rng() % 15];
  const double v = std::ldexp(static_cast<double>(static_cast<int64_t>(rng() % 20001) - 10000), -static_cast<int>(rng() % 20));
  return bf ? d2b(static_cast<float>(v)) : d2h(v);
}
}  // namespace

VTEST(kernels_are_taken_by_name_and_only_the_routing_templates) {
  VCHECK(tr::classify(kCount).kind == tr::Kind::NzCount && tr::classify(kCount).elem == tr::Elem::Bool);
  VCHECK(tr::classify(kInit).kind == tr::Kind::NzInit);
  VCHECK(tr::classify(kSelect).kind == tr::Kind::NzSelect && tr::classify(kSelect).elem == tr::Elem::Bool);
  VCHECK(tr::classify(kIndices).kind == tr::Kind::NzIndices);
  VCHECK(tr::classify(with_flag_type(kCount, 'l')).elem == tr::Elem::I64);
  VCHECK(tr::classify(with_flag_type(kSelect, 'h')).elem == tr::Elem::U8);
  // Floating flags (their != 0 depends on flushing subnormals) are not taken.
  VCHECK(tr::classify(with_flag_type(kCount, 'f')).kind == tr::Kind::None);
  VCHECK(tr::classify(with_flag_type(kSelect, 'd')).kind == tr::Kind::None);
  // The name exactly as a mini-Ergo run launched it (an earlier version of this test built its names with one letter too many, and the
  // host path then took no launch of the kernel at all).
  VCHECK(scatter_name("N3c104HalfE") ==
         "_ZN2at6native34_scatter_gather_elementwise_kernelILi128ELi8EZNS0_36_cuda_scatter_gather_internal_kernelILb1EN3c104HalfElEclINS0_9ReduceAddEEEvRNS_14TensorIteratorElllRKT_EUliE_EEviT1_");
  const tr::Family h = tr::classify(scatter_name("N3c104HalfE"));
  VCHECK(h.kind == tr::Kind::ScatterAdd && h.elem == tr::Elem::Half && h.nt == 128 && h.vt == 8);
  VCHECK(tr::classify(scatter_name("N3c108BFloat16E")).elem == tr::Elem::BF16);
  VCHECK(tr::classify(scatter_name("f")).elem == tr::Elem::F32);
  VCHECK(tr::classify(scatter_name("d")).elem == tr::Elem::F64);
  const tr::Family th = tr::classify(kTmaHalf);
  VCHECK(th.kind == tr::Kind::TmaAdd && th.elem == tr::Elem::Half && th.nt == 8);
  VCHECK(tr::classify("_ZN2at6native22tma_scatter_add_kernelIN3c108BFloat16EiEEvPT_PKS4_PKT0_iilllii").elem == tr::Elem::BF16);
  VCHECK(tr::classify("_ZN2at6native22tma_scatter_add_kernelIN3c108BFloat16EiEEvPT_PKS4_PKT0_iilllii").nt == 4);
  VCHECK(tr::classify("_ZN2at6native22tma_scatter_add_kernelIflEEvPT_PKS2_PKT0_iilllii").elem == tr::Elem::F32);
  VCHECK(tr::classify("_ZN2at6native22tma_scatter_add_kernelIdiEEvPT_PKS2_PKT0_iilllii").elem == tr::Elem::F64);
  VCHECK(tr::classify("_ZN2at6native22tma_scatter_add_kernelIilEEvPT_PKS2_PKT0_iilllii").kind == tr::Kind::None);
  VCHECK(tr::classify("_ZN2at6native22tma_scatter_add_kernelIflEEvPT_PKS2_PKT0_iillliiPfPKfPKliillliiE5__tmp").kind == tr::Kind::None);
  VCHECK(tr::classify("_ZN2at6native29vectorized_scatter_add_kernelILl16EflEEvPT0_PKS2_PT1_illll").kind == tr::Kind::None);
  // Not taken: the other reductions of the scatter kernel, integer and complex adds, the gather (TensorAssign), other cub reductions.
  VCHECK(tr::classify(scatter_name("i")).kind == tr::Kind::None);
  std::string mul = scatter_name("N3c104HalfE");
  mul.replace(mul.find("9ReduceAdd"), 10, "14ReduceMultiply");
  VCHECK(tr::classify(mul).kind == tr::Kind::None);
  VCHECK(tr::classify("_ZN2at6native34_scatter_gather_elementwise_kernelILi128ELi8EZNS0_36_cuda_scatter_gather_internal_kernelILb0ENS0_10OpaqueTypeILi4EEElEclINS0_12TensorAssignEEEvRNS_14TensorIteratorElllRKT_EUliE_EEviT1_").kind ==
         tr::Kind::None);
  std::string sum = kCount;
  sum.replace(sum.find("4cuda3std3__44plusIvEE"), 22, "4cuda3std3__43maxIvEEE");
  VCHECK(tr::classify(sum).kind == tr::Kind::None);
  VCHECK(tr::classify("_ZN14at_cuda_detail3cub6detail4scan23DeviceCompactInitKernelINS0_13ScanTileStateIlLb1EEEPiEEvT_iT0_").kind == tr::Kind::None);
  VCHECK(tr::classify("_ZN2at6native43_GLOBAL__N__a7e516da_10_Nonzero_cu_cba1aaa016write_fill_valueEPlS2_ll").kind == tr::Kind::None);
}

VTEST(nonzero_count_init_and_select_leave_the_bytes_the_kernels_leave) {
  std::mt19937_64 rng(0x41);
  MemoryManager mm{1ull << 26};
  const uint64_t flags = mm.alloc(1 << 16), out = mm.alloc(1 << 16), small = mm.alloc(4096);
  int count_taken = 0, select_taken = 0;
  for (int iter = 0; iter < 400; ++iter) {
    static const struct {
      char code;
      uint32_t es;
    } kTypes[] = {{'b', 1}, {'h', 1}, {'i', 4}, {'l', 8}};
    const auto& ty = kTypes[iter % 4];
    const int32_t n = static_cast<int32_t>(iter % 50 == 0 ? 0 : 1 + rng() % 2000);
    // Flags: sparse, dense, or none set; any bytes for the integer types (one set byte makes an element non-zero), 0 or 1 for bool.
    std::vector<uint8_t> f(static_cast<size_t>(n) * ty.es);
    const uint32_t density = static_cast<uint32_t>(rng() % 5);
    for (int32_t i = 0; i < n; ++i)
      if (rng() % 4 < density) {
        if (ty.code == 'b') f[static_cast<size_t>(i)] = 1;
        else f[static_cast<size_t>(i) * ty.es + rng() % ty.es] = static_cast<uint8_t>(1 + rng() % 255);
      }
    if (n) mm.write(flags, f.data(), f.size());
    randomize(mm, rng, out, 1 << 16);
    randomize(mm, rng, small, 4096);
    // The count.
    Launch C;
    C.block[0] = 256;
    const uint64_t cout = small + 4 * (rng() % 100);
    const int32_t init = iter % 3 == 0 ? 7 : 0;
    C.args = {arg(flags, 16), arg(cout), arg(static_cast<uint64_t>(n)), arg<uint8_t>(0), arg(init), arg<uint8_t>(0)};
    const Took c = host_vs(mm, with_flag_type(kCount, ty.code), C, small, 4096, [&] { ref_count(mm, flags, cout, static_cast<uint64_t>(n), init, ty.es); });
    VCHECK(c == Took::Same);
    count_taken += c == Took::Same;
    // The select (one tile), into `out`, its count into `small`.
    Launch S;
    S.block[0] = 320;
    const int64_t start = iter % 7 == 0 ? (int64_t{1} << 30) : 0;
    const uint64_t nsel = small + 512 + 4 * (rng() % 100);
    std::vector<uint8_t> ctx(40, 0x33);
    ctx[0] = 1, ctx[1] = 1;
    const int64_t total = n, prev = 0;
    std::memcpy(ctx.data() + 8, &total, 8);
    std::memcpy(ctx.data() + 16, &prev, 8);
    S.args = {arg(start), arg(flags, 16), arg(out), arg(nsel), arg(small + 2048), arg<uint8_t>(0), arg<uint8_t>(0), arg(n), arg<int32_t>(1), ctx, arg(small + 3072)};
    Took s = host_vs(mm, with_flag_type(kSelect, ty.code), S, out, 1 << 16, [&] { ref_select(mm, start, flags, ty.es, out, nsel, n); });
    VCHECK(s == Took::Same);
    select_taken += s == Took::Same;
    s = host_vs(mm, with_flag_type(kSelect, ty.code), S, small, 4096, [&] { ref_select(mm, start, flags, ty.es, out, nsel, n); });
    VCHECK(s == Took::Same);
  }
  VCHECK(count_taken == 400 && select_taken == 400);
  // The init, at several tile counts and grid shapes.
  for (int32_t tiles : {1, 2, 31, 128, 129, 1000}) {
    for (uint32_t bx : {128u, 256u}) {
      randomize(mm, rng, out, 1 << 16);
      Launch I;
      I.block[0] = bx;
      I.grid[0] = static_cast<uint32_t>((tiles + static_cast<int32_t>(bx) - 1) / static_cast<int32_t>(bx));
      const uint64_t nsel = out + 60000;
      I.args = {arg(out + 64), arg(tiles), arg(nsel)};
      VCHECK(host_vs(mm, kInit, I, out, 1 << 16, [&] { ref_init(mm, I, out + 64, tiles, nsel); }) == Took::Same);
    }
  }
}

VTEST(nonzero_launches_the_closed_form_does_not_cover_are_left_to_the_simulator) {
  std::mt19937_64 rng(0x42);
  MemoryManager mm{1ull << 26};
  const uint64_t flags = mm.alloc(4096), out = mm.alloc(4096), small = mm.alloc(4096);
  std::vector<uint8_t> f(64, 0);
  f[3] = 1, f[9] = 1;
  mm.write(flags, f.data(), 64);
  const auto declined = [&](const std::string& name, const Launch& L) {
    tr::Result r;
    return tr::consider(name, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::No;
  };
  Launch C;
  C.block[0] = 256;
  C.args = {arg(flags, 16), arg(small), arg(uint64_t{64}), arg<uint8_t>(0), arg<int32_t>(0), arg<uint8_t>(0)};
  VCHECK(!declined(kCount, C));
  Launch c2 = C;
  c2.grid[0] = 2;   // more than one block
  VCHECK(declined(kCount, c2));
  c2 = C;
  c2.args[1] = arg(flags + 4);   // the count over the flags
  VCHECK(declined(kCount, c2));
  c2 = C;
  c2.args.pop_back();   // short arguments
  VCHECK(declined(kCount, c2));
  c2 = C;
  c2.args[0] = arg(uint64_t{0x1234}, 16);   // not device memory
  VCHECK(declined(kCount, c2));
  f[20] = 2;   // a bool byte that is neither 0 nor 1
  mm.write(flags, f.data(), 64);
  VCHECK(declined(kCount, C));
  f[20] = 0;
  mm.write(flags, f.data(), 64);
  // The select: more than one tile, another partition, the output over the flags.
  std::vector<uint8_t> ctx(40, 0);
  ctx[0] = 1, ctx[1] = 1;
  const int64_t total = 64;
  std::memcpy(ctx.data() + 8, &total, 8);
  Launch S;
  S.block[0] = 320;
  S.args = {arg(int64_t{0}), arg(flags, 16), arg(out), arg(small), arg(small + 64), arg<uint8_t>(0), arg<uint8_t>(0), arg<int32_t>(64), arg<int32_t>(1), ctx, arg(small + 128)};
  VCHECK(!declined(kSelect, S));
  Launch s2 = S;
  s2.args[8] = arg<int32_t>(2);
  VCHECK(declined(kSelect, s2));
  s2 = S;
  s2.args[9][0] = 0;   // not the first partition
  VCHECK(declined(kSelect, s2));
  s2 = S;
  s2.args[9][1] = 0;   // not the last
  VCHECK(declined(kSelect, s2));
  s2 = S;
  s2.args[2] = arg(flags);
  VCHECK(declined(kSelect, s2));
  s2 = S;
  s2.args[3] = arg(out + 8);   // the count inside the selected items
  VCHECK(declined(kSelect, s2));
  // The init: no tiles, a block narrower than the padding, a grid that does not cover the tiles, the count inside the descriptors.
  Launch I;
  I.block[0] = 128;
  I.args = {arg(out), arg<int32_t>(1), arg(small)};
  VCHECK(!declined(kInit, I));
  Launch i2 = I;
  i2.args[1] = arg<int32_t>(0);
  VCHECK(declined(kInit, i2));
  i2 = I;
  i2.block[0] = 16;
  VCHECK(declined(kInit, i2));
  i2 = I;
  i2.args[1] = arg<int32_t>(200);
  VCHECK(declined(kInit, i2));
  i2 = I;
  i2.args[2] = arg(out + 16);
  VCHECK(declined(kInit, i2));
  (void)rng;
}

VTEST(write_indices_leaves_the_bytes_the_kernel_leaves) {
  std::mt19937_64 rng(0x43);
  MemoryManager mm{1ull << 26};
  const uint64_t buf = mm.alloc(1 << 20), tot = mm.alloc(64);
  int taken = 0;
  for (int iter = 0; iter < 300; ++iter) {
    const int ndim = 1 + static_cast<int>(rng() % 5);
    int64_t sizes[25];
    std::vector<uint8_t> dims(200);
    for (auto& b : dims) b = static_cast<uint8_t>(rng());
    int64_t numel = 1;
    for (int d = 0; d < ndim; ++d) sizes[d] = 1 + static_cast<int64_t>(rng() % 9), numel *= sizes[d];
    std::memcpy(dims.data(), sizes, 8 * static_cast<size_t>(ndim));
    const int64_t n = 1 + static_cast<int64_t>(rng() % 3000);
    if (static_cast<uint64_t>(n) * 8 * static_cast<uint64_t>(ndim) > (1 << 20)) continue;
    randomize(mm, rng, buf, 1 << 20);
    // The flat positions (as the select leaves them: ascending, inside the tensor; some runs past it and negative ones too).
    for (int64_t i = 0; i < n; ++i) {
      const int64_t v = iter % 10 == 0 ? static_cast<int64_t>(rng()) : static_cast<int64_t>(rng() % static_cast<uint64_t>(numel));
      st(mm, buf + 8 * static_cast<uint64_t>(i), v);
    }
    const bool with_total = iter % 4 == 0;
    st<int64_t>(mm, tot, static_cast<int64_t>(rng() % static_cast<uint64_t>(n + 1)));
    Launch L;
    L.block[0] = 256;
    L.grid[0] = static_cast<uint32_t>((n + 255) / 256);
    const int64_t fill = -1;
    L.args = {arg(buf), dims, arg(ndim), arg(n), arg(with_total ? tot : uint64_t{0}), arg(fill)};
    const Took t = host_vs(mm, kIndices, L, buf, 1 << 20, [&] { ref_indices(mm, L, buf, sizes, ndim, n, with_total ? tot : 0, fill); });
    VCHECK(t == Took::Same);
    taken += t == Took::Same;
  }
  VCHECK(taken > 250);
  // Declined: a zero size (the kernel divides by it), the total inside the written range, a grid that does not cover n.
  int64_t sizes[25] = {4, 0};
  std::vector<uint8_t> dims(200, 0);
  std::memcpy(dims.data(), sizes, 16);
  Launch L;
  L.block[0] = 256;
  L.args = {arg(buf), dims, arg<int32_t>(2), arg<int64_t>(8), arg(uint64_t{0}), arg<int64_t>(-1)};
  tr::Result r;
  VCHECK(tr::consider(kIndices, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::No);
  sizes[1] = 3;
  std::memcpy(dims.data(), sizes, 16);
  L.args[1] = dims;
  VCHECK(tr::consider(kIndices, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::Host);
  L.args[4] = arg(buf + 8);
  VCHECK(tr::consider(kIndices, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::No);
  L.args[4] = arg(uint64_t{0});
  L.args[3] = arg<int64_t>(300);
  VCHECK(tr::consider(kIndices, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::No);
}

VTEST(scatter_add_leaves_the_bytes_the_kernel_leaves_in_any_order_of_its_threads) {
  std::mt19937_64 rng(0x44);
  MemoryManager mm{1ull << 28};
  const uint64_t self = mm.alloc(1 << 20), src = mm.alloc(1 << 20), index = mm.alloc(1 << 16);
  int taken = 0, tries = 0;
  for (int iter = 0; iter < 600; ++iter) {
    const T t = static_cast<T>(iter % 4);
    const uint32_t es = tbytes(t);
    const char* tname = t == T::Half ? "N3c104HalfE" : t == T::BF16 ? "N3c108BFloat16E" : t == T::F32 ? "f" : "d";
    // out[rows, H].index_add_(0, rows_idx, y[n, H]): rows distinct (as one expert's tokens are), H odd or even, out at an odd element
    // sometimes (a view), one row in a third of the cases (a decode step: index 0, every odd column the plain add).
    const int64_t rows = 1 + static_cast<int64_t>(rng() % 70);
    const int64_t H = 1 + static_cast<int64_t>(rng() % 300);
    const int64_t n = iter % 3 == 0 ? 1 : 1 + static_cast<int64_t>(rng() % static_cast<uint64_t>(rows));
    if (static_cast<uint64_t>(rows * H) * es + 64 > (1 << 20) || static_cast<uint64_t>(n * H) * es > (1 << 20)) continue;
    const uint64_t base = self + es * (rng() % 4);
    std::vector<int64_t> pick(static_cast<size_t>(rows));
    std::iota(pick.begin(), pick.end(), 0);
    std::shuffle(pick.begin(), pick.end(), rng);
    pick.resize(static_cast<size_t>(n));
    if (iter % 3 == 0) pick[0] = 0;
    for (int64_t i = 0; i < n; ++i) st(mm, index + 8 * static_cast<uint64_t>(i), pick[static_cast<size_t>(i)]);
    // Values with the special ones among them.
    for (int64_t i = 0; i < (rows * H + 4); ++i) {
      if (es == 2) st<uint16_t>(mm, self + 2 * static_cast<uint64_t>(i), value16(rng, t == T::BF16));
      else if (es == 4) st<float>(mm, self + 4 * static_cast<uint64_t>(i), rng() % 8 == 0 ? std::ldexp(1.0f, -140) * static_cast<float>(rng() % 3) : static_cast<float>(static_cast<int>(rng() % 2001) - 1000) / 64.0f);
      else st<double>(mm, self + 8 * static_cast<uint64_t>(i), static_cast<double>(static_cast<int>(rng() % 2001) - 1000) / 1024.0);
    }
    for (int64_t i = 0; i < n * H; ++i) {
      if (es == 2) st<uint16_t>(mm, src + 2 * static_cast<uint64_t>(i), value16(rng, t == T::BF16));
      else if (es == 4) st<float>(mm, src + 4 * static_cast<uint64_t>(i), rng() % 8 == 0 ? -std::ldexp(1.0f, -135) : static_cast<float>(static_cast<int>(rng() % 2001) - 1000) / 32.0f);
      else st<double>(mm, src + 8 * static_cast<uint64_t>(i), static_cast<double>(static_cast<int>(rng() % 2001) - 1000) / 7.0);
    }
    // TensorIterator's layout for scatter_add_(0, idx.view(n, 1).expand(n, H), y): dimension 0 the columns (self, src contiguous, index
    // stride 0), dimension 1 the n rows (self stride 0, src H elements, index 8 bytes); one row collapses to one dimension.
    Scatter s;
    if (n == 1) {
      s.sizes = {static_cast<uint32_t>(H)};
      s.strides = {{es, es, 0}};
    } else {
      s.sizes = {static_cast<uint32_t>(H), static_cast<uint32_t>(n)};
      s.strides = {{es, es, 0}, {0, static_cast<uint32_t>(H * es), 8}};
    }
    s.index_ptr = index, s.self = base, s.src = src, s.index_size = rows, s.index_stride = H, s.numel = rows * H, s.N = static_cast<int32_t>(n * H);
    const Launch L = scatter_launch(rng, s);
    std::vector<int32_t> order(static_cast<size_t>(s.N));
    std::iota(order.begin(), order.end(), 0);
    if (iter % 2) std::shuffle(order.begin(), order.end(), rng);
    if (iter % 5 == 0) std::reverse(order.begin(), order.end());
    const Took got = host_vs(mm, scatter_name(tname), L, self, 1 << 20, [&] { ref_scatter(mm, t, s, order); });
    // (Declined: a compare-and-swap add whose sum is a NaN, left to the simulator; never a different result.)
    VCHECK(got != Took::Differs);
    taken += got == Took::Same;
    ++tries;
  }
  std::printf("scatter_add: %d of %d launches taken\n", taken, tries);
  VCHECK(taken > 150);
}

VTEST(scatter_add_launches_the_closed_form_does_not_cover_are_left_to_the_simulator) {
  std::mt19937_64 rng(0x45);
  MemoryManager mm{1ull << 26};
  const uint64_t self = mm.alloc(1 << 16), src = mm.alloc(1 << 16), index = mm.alloc(4096);
  randomize(mm, rng, self, 1 << 16);
  randomize(mm, rng, src, 1 << 16);
  const int64_t H = 64;
  const auto setup = [&](std::vector<int64_t> rows) {
    for (size_t i = 0; i < rows.size(); ++i) st(mm, index + 8 * i, rows[i]);
    Scatter s;
    s.sizes = {static_cast<uint32_t>(H), static_cast<uint32_t>(rows.size())};
    s.strides = {{2, 2, 0}, {0, static_cast<uint32_t>(H * 2), 8}};
    s.index_ptr = index, s.self = self, s.src = src, s.index_size = 16, s.index_stride = H, s.numel = 16 * H, s.N = static_cast<int32_t>(H * static_cast<int64_t>(rows.size()));
    return s;
  };
  const std::string name = scatter_name("N3c104HalfE");
  tr::Result r;
  Scatter s = setup({3, 7, 1});
  Launch L = scatter_launch(rng, s);
  VCHECK(tr::consider(name, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::Host);
  // Row 0: the odd columns take the compare-and-swap add (index 0, high half); a NaN sum there is left to the simulator (turbo's
  // HADD2 keeps the host's NaN payload), a number is not.
  s = setup({0});
  for (int64_t c = 0; c < H; ++c) st<uint16_t>(mm, src + 2 * static_cast<uint64_t>(c), 0x3c00), st<uint16_t>(mm, self + 2 * static_cast<uint64_t>(c), 0x3c00);
  L = scatter_launch(rng, s);
  VCHECK(tr::consider(name, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::Host);
  st<uint16_t>(mm, src + 2, 0x7e00);
  VCHECK(tr::consider(name, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::No);
  // Two values for one place (a repeated row): the order of the adds would matter.
  s = setup({3, 7, 3});
  L = scatter_launch(rng, s);
  VCHECK(tr::consider(name, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::No);
  // A row out of range (the kernel asserts), and a negative one.
  s = setup({3, 16});
  L = scatter_launch(rng, s);
  VCHECK(tr::consider(name, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::No);
  s = setup({-1});
  L = scatter_launch(rng, s);
  VCHECK(tr::consider(name, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::No);
  // The values to add inside the places they are added to.
  s = setup({3, 7});
  s.src = self + 2 * 7 * H;
  L = scatter_launch(rng, s);
  VCHECK(tr::consider(name, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::No);
  // A grid or block that is not the launcher's, more elements than the shape, an odd address, a divider that is not PyTorch's.
  s = setup({3, 7});
  L = scatter_launch(rng, s);
  Launch l2 = L;
  l2.grid[0] = 2;
  VCHECK(tr::consider(name, &mm, l2.grid, l2.block, l2.args, mm, &r) == tr::Outcome::No);
  l2 = L;
  l2.block[0] = 256;
  VCHECK(tr::consider(name, &mm, l2.grid, l2.block, l2.args, mm, &r) == tr::Outcome::No);
  l2 = L;
  const int32_t more = s.N + 1;
  l2.args[0] = arg(more);
  VCHECK(tr::consider(name, &mm, l2.grid, l2.block, l2.args, mm, &r) == tr::Outcome::No);
  s.self = self + 1;
  L = scatter_launch(rng, s);
  VCHECK(tr::consider(name, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::No);
  s = setup({3, 7});
  L = scatter_launch(rng, s);
  L.args[1][8] ^= 1;   // dimension 0's multiplier
  VCHECK(tr::consider(name, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::No);
  L = scatter_launch(rng, s);
  L.args[1].pop_back();
  VCHECK(tr::consider(name, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::No);
}

VTEST(tma_scatter_add_leaves_the_bytes_the_kernel_leaves) {
  std::mt19937_64 rng(0x47);
  MemoryManager mm{1ull << 28};
  const uint64_t self = mm.alloc(1 << 20), src = mm.alloc(1 << 20), index = mm.alloc(1 << 16);
  int taken = 0;
  for (int iter = 0; iter < 400; ++iter) {
    const int t = iter % 4;
    const bool i32 = iter % 7 == 3;
    const uint32_t es = t == 2 ? 4 : t == 3 ? 8 : 2;
    // out[rows, H].index_add_(0, picks, y[n, H]): H a multiple of 16 bytes, rows distinct, one row in a third of the cases (a decode step).
    const int32_t D = static_cast<int32_t>((16 / es) * (1 + rng() % 40));
    const int64_t rows = 1 + static_cast<int64_t>(rng() % 60);
    const int32_t n = iter % 3 == 0 ? 1 : static_cast<int32_t>(1 + rng() % static_cast<uint64_t>(rows));
    const int64_t pitch = D + static_cast<int64_t>(16 / es) * static_cast<int64_t>(rng() % 3 == 0 ? rng() % 4 : 0);
    if (static_cast<uint64_t>(rows * pitch) * es > (1 << 20) || static_cast<uint64_t>(n) * static_cast<uint64_t>(pitch) * es > (1 << 20)) continue;
    std::vector<int64_t> pick(static_cast<size_t>(rows));
    std::iota(pick.begin(), pick.end(), 0);
    std::shuffle(pick.begin(), pick.end(), rng);
    for (int32_t i = 0; i < n; ++i) {
      if (i32) st<int32_t>(mm, index + 4 * static_cast<uint64_t>(i), static_cast<int32_t>(pick[static_cast<size_t>(i)]));
      else st<int64_t>(mm, index + 8 * static_cast<uint64_t>(i), pick[static_cast<size_t>(i)]);
    }
    for (int64_t i = 0; i < rows * pitch; ++i) {
      if (es == 2) st<uint16_t>(mm, self + 2 * static_cast<uint64_t>(i), value16(rng, t == 1));
      else if (es == 4) st<float>(mm, self + 4 * static_cast<uint64_t>(i), rng() % 8 == 0 ? std::ldexp(1.0f, -140) * static_cast<float>(rng() % 3) : static_cast<float>(static_cast<int>(rng() % 2001) - 1000) / 64.0f);
      else st<double>(mm, self + 8 * static_cast<uint64_t>(i), static_cast<double>(static_cast<int>(rng() % 2001) - 1000) / 1024.0);
    }
    for (int64_t i = 0; i < n * pitch; ++i) {
      if (es == 2) st<uint16_t>(mm, src + 2 * static_cast<uint64_t>(i), value16(rng, t == 1));
      else if (es == 4) st<float>(mm, src + 4 * static_cast<uint64_t>(i), rng() % 8 == 0 ? -std::ldexp(1.0f, -135) : rng() % 16 == 0 ? NAN : static_cast<float>(static_cast<int>(rng() % 2001) - 1000) / 32.0f);
      else st<double>(mm, src + 8 * static_cast<uint64_t>(i), static_cast<double>(static_cast<int>(rng() % 2001) - 1000) / 7.0);
    }
    Tma m{self, src, index, n, D, rows, pitch, pitch, 8, std::min(D, static_cast<int32_t>(512 / es))};
    if (rng() % 4 == 0) m.chunk = static_cast<int32_t>(16 / es);   // many chunks: several blocks in y
    const Launch L = tma_launch(m, t, i32);
    const Took got = host_vs(mm, tma_name(t, i32), L, self, 1 << 20, [&] { ref_tma(mm, t, i32, m, rng); });
    VCHECK(got == Took::Same);
    taken += got == Took::Same;
  }
  VCHECK(taken > 300);
}

VTEST(tma_scatter_add_launches_the_closed_form_does_not_cover_are_left_to_the_simulator) {
  std::mt19937_64 rng(0x48);
  MemoryManager mm{1ull << 26};
  const uint64_t self = mm.alloc(1 << 16), src = mm.alloc(1 << 16), index = mm.alloc(4096);
  randomize(mm, rng, self, 1 << 16);
  randomize(mm, rng, src, 1 << 16);
  const auto setup = [&](std::vector<int64_t> rows) {
    for (size_t i = 0; i < rows.size(); ++i) st(mm, index + 8 * i, rows[i]);
    return Tma{self, src, index, static_cast<int32_t>(rows.size()), 64, 16, 64, 64, 8, 64};
  };
  const std::string name = tma_name(0, false);
  tr::Result r;
  Tma m = setup({3, 7, 1});
  Launch L = tma_launch(m, 0, false);
  VCHECK(tr::consider(name, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::Host);
  m = setup({3, 7, 3});   // a repeated row
  L = tma_launch(m, 0, false);
  VCHECK(tr::consider(name, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::No);
  m = setup({3, 16});   // out of range (the kernel asserts), and negative
  L = tma_launch(m, 0, false);
  VCHECK(tr::consider(name, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::No);
  m = setup({-1});
  L = tma_launch(m, 0, false);
  VCHECK(tr::consider(name, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::No);
  m = setup({3, 4});   // rows that overlap (a stride below the row)
  m.self_stride = 32;
  L = tma_launch(m, 0, false);
  VCHECK(tr::consider(name, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::No);
  m = setup({3, 7});   // the rows added into meet the values
  m.src = self + 2 * 7 * 64;
  L = tma_launch(m, 0, false);
  VCHECK(tr::consider(name, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::No);
  m = setup({3, 7});   // not 16-byte aligned
  m.self = self + 2;
  L = tma_launch(m, 0, false);
  VCHECK(tr::consider(name, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::No);
  m = setup({3, 7});
  m.D = 60;
  L = tma_launch(m, 0, false);
  VCHECK(tr::consider(name, &mm, L.grid, L.block, L.args, mm, &r) == tr::Outcome::No);
  // A grid or block that is not the launcher's (an entry left out, a block of another size), an argument of another size.
  m = setup({3, 7, 1});
  L = tma_launch(m, 0, false);
  Launch l2 = L;
  l2.block[0] = 128;
  VCHECK(tr::consider(name, &mm, l2.grid, l2.block, l2.args, mm, &r) == tr::Outcome::No);
  l2 = L;
  l2.grid[0] = 2;
  VCHECK(tr::consider(name, &mm, l2.grid, l2.block, l2.args, mm, &r) == tr::Outcome::No);
  l2 = L;
  l2.args[4].push_back(0);
  VCHECK(tr::consider(name, &mm, l2.grid, l2.block, l2.args, mm, &r) == tr::Outcome::No);
}

VTEST(a_kernel_whose_host_result_differs_from_the_simulators_is_turned_off) {
  std::mt19937_64 rng(0x46);
  MemoryManager mm{1ull << 26};
  const uint64_t out = mm.alloc(4096), small = mm.alloc(4096);
  const std::string name = with_flag_type(kCount, 's');   // a kernel no other case uses: the record is per kernel
  std::vector<uint8_t> f(64, 0);
  f[6] = 1;
  mm.write(out, f.data(), 64);
  Launch C;
  C.block[0] = 256;
  C.args = {arg(out, 16), arg(small), arg(uint64_t{32}), arg<uint8_t>(0), arg<int32_t>(0), arg<uint8_t>(0)};
  tr::Result r;
  VCHECK(tr::consider(name, &mm, C.grid, C.block, C.args, mm, &r) == tr::Outcome::Host);
  // A simulator that left what the kernel leaves: the record stays good.
  ref_count(mm, out, small, 32, 0, 2);
  tr::check(name, r, mm);
  VCHECK(tr::consider(name, &mm, C.grid, C.block, C.args, mm, &r) == tr::Outcome::Host);
  // One that left another count.
  st<int32_t>(mm, small, 5);
  tr::check(name, r, mm);
  VCHECK(tr::consider(name, &mm, C.grid, C.block, C.args, mm, &r) == tr::Outcome::No);
  VCHECK(tr::consider(name, &mm, C.grid, C.block, C.args, mm, &r) == tr::Outcome::No);
  // Other kernels are not touched by that.
  VCHECK(tr::consider(kCount, &mm, C.grid, C.block, C.args, mm, &r) == tr::Outcome::Host);
  (void)rng;
}

VTEST_MAIN
