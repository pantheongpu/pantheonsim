// CPU turbo, patch 0041 (round 19, docs/ergo-moe-route.md): the routing kernels of a PyTorch MoE expert loop as host operations.
//
// After patch 0033 the largest part of the mini-Ergo decode that is still simulated is the expert loop's bookkeeping: for each expert,
// `rows, slot = torch.nonzero(idx == e, as_tuple=True)` (four kernels: cub's DeviceReduce::Sum counts the set flags, the count goes to the
// host, cub's DeviceSelect::Flagged writes their positions, and write_indices turns the flat positions into (row, slot) pairs) and
// `out.index_add_(0, rows, y)` (one kernel: on sm_90 and later PyTorch's tma_scatter_add_kernel, a bulk reduction a row; else scatter_add's
// elementwise kernel with ReduceAdd, an atomic add per element). That was about 45% and 10% of the decode's warp instructions after 0033
// (docs/ergo-ri.md, "Not done").
//
// As in patch 0033 nothing is inferred from machine code: a kernel is taken by its mangled name (a "family": one template of PyTorch's or
// CUB's source whose meaning is fixed by that source), its arguments are read by the layout that template gives them (read off PyTorch
// 2.14.1+cu130's launches), and every launch must pass the checks below, which admit only launches whose result has a closed form that does
// not depend on the order of the kernel's threads; anything else is simulated as before. The launch's result is worked out on the host from
// device memory as it is before the launch, as a list of byte runs to write.
//
// Families (T the element type of the input; the flags are `x != 0`):
//   NzCount    cub::detail::reduce::DeviceReduceSingleTileKernel<..., transform_iterator<NonZeroOp<T>, const T*>, int*, OffsetT, plus,
//              int, int, identity>(in, out, num_items, op, init, transform): *out = init + the number of non-zero elements (one block).
//   NzInit     cub::detail::scan::DeviceCompactInitKernel<ScanTileState<int, true>, int*>(tile_state, num_tiles, num_selected_out): the
//              32 padding descriptors of the tile state {OOB = 0, 0}, the num_tiles tile descriptors {INVALID = 99, 0}, *num_selected_out = 0.
//   NzSelect   cub::detail::select::DeviceSelectSweepKernel<..., counting_iterator<long>, transform_iterator<NonZeroOp<T>, const T*>, long*,
//              int*, ScanTileState<int, true>, NullType, NullType, int, streaming_context_t<long, true>, ...>: with ONE tile and one
//              partition only (a tile that is the last writes no tile state): out[j] = start + i for the j-th set flag i, *num_selected = j.
//   NzIndices  at::native::write_indices<long>(long* inp, TensorDims<long> dims, int ndim, long n, long* total, long fill): the flat
//              positions inp[0 .. n) to one coordinate per dimension, inp[index + dim * n] = (flat / prod(sizes after dim)) % sizes[dim].
//   ScatterAdd at::native::_scatter_gather_elementwise_kernel<nt, vt, _cuda_scatter_gather_internal_kernel<true, T, long>::...<ReduceAdd>
//              lambda>(int N, lambda), T half, bfloat16, float or double: for each element i, fastAtomicAdd(self + offset0(i), idx * stride,
//              numel, src[offset1(i)]) with idx = index[offset2(i)]. For half and bfloat16 PyTorch pairs the element with a zero in the other
//              half of its 32-bit word (a packed atomic add, ATOM.ADD.F16x2 / BF16x2) unless that would leave the tensor; the else branch
//              is a compare-and-swap loop over HADD2 (a launch where that loop's sum is a NaN is left to the simulator: see
//              plan_scatter_add). Every add is the simulator's own rule (vgpu/exec/sass_atomics.hpp, exec::atom_word):
//              an f16 or bf16 sum correctly rounded, a NaN result the canonical one; f32 with .FTZ.
//              The order of the adds is the threads' order on the card; it does not matter when no place receives two values (a place
//              that also receives the zero of a neighbour's pair gets x + 0, which is x but for -0, which becomes +0, whichever comes first).
//              A launch in which one place would receive two values is left to the simulator.
//   TmaAdd     at::native::tma_scatter_add_kernel<T, I>(self, src, idx, num_ind, D, self_dim_size, self_stride, src_stride,
//              entries_per_block, chunk_elems), T half, bfloat16, float or double, I int or long (aten/src/ATen/native/cuda/
//              TmaScatterAddKernel.cu, index_add_ and scatter_add_ along dimension 0 of contiguous rows): row idx[e] of self += row e of src
//              for every e < num_ind, element by element by cp.reduce.async.bulk (.noftz for half and bfloat16), each add the simulator's
//              exec::reduce_value. Distinct rows only, as above.
//
// The first launches of every kernel (two by default, VGPU_TURBO_ROUTE_VERIFY=<n>|all) are simulated and the bytes the host would have
// written are compared with what the simulator wrote; one differing byte turns the path off for that kernel for the rest of the process.
// The host result of such a launch is worked out before it is simulated (index_add_ adds into its output, so the bytes before the launch are
// needed). Only the bytes the closed form writes are compared: what the simulator writes beside them is checked by scripts/r19/moe_prove.sh
// (whole runs, final logits bit for bit, with every launch verified and with the path off).
//
// Counters: a launch taken here reports none; with VGPU_COUNTERS or VGPU_COUNTERS_FILE set the path is off. VGPU_TURBO_ROUTE=0 turns it off;
// VGPU_TURBO_ROUTE_TRACE=1 prints, at exit, what was taken, verified and declined per kernel.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

#include "vgpu/exec/numerics.hpp"
#include "vgpu/exec/sass_atomics.hpp"
#include "vgpu/memory.hpp"

namespace vgpu::turbo_route {

inline constexpr int kMaxDims = 25;                 // at::cuda::detail MAX_DIMS
inline constexpr uint64_t kMaxSpan = 64ull << 20;   // a launch that reads or writes more than this is left to the simulator
inline constexpr uint32_t kTilePadding = 32;        // cub's TILE_STATUS_PADDING (one warp)
inline constexpr uint32_t kTileOob = 0, kTileInvalid = 99;   // cub's ScanTileStatus SCAN_TILE_OOB, SCAN_TILE_INVALID

enum class Kind : uint8_t { None, NzCount, NzInit, NzSelect, NzIndices, ScatterAdd, TmaAdd };

// Element types: of the flags (NonZeroOp<T>) or of the scattered values.
enum class Elem : uint8_t { None, Bool, I8, U8, I16, U16, I32, U32, I64, U64, Half, BF16, F32, F64 };

inline uint32_t elem_bytes(Elem e) {
  switch (e) {
    case Elem::Bool: case Elem::I8: case Elem::U8: return 1;
    case Elem::I16: case Elem::U16: case Elem::Half: case Elem::BF16: return 2;
    case Elem::I32: case Elem::U32: case Elem::F32: return 4;
    case Elem::I64: case Elem::U64: case Elem::F64: return 8;
    default: return 0;
  }
}

struct Family {
  Kind kind = Kind::None;
  Elem elem = Elem::None;
  uint32_t nt = 0, vt = 0;   // ScatterAdd: threads a block, elements a thread. TmaAdd: nt the bytes of an index (4 or 8)
};

// The integer flag types NonZeroOp<T> is taken for, by their one-letter mangled code (floating types are not: their `!= 0` depends on the
// flush of subnormals, which this file does not model).
inline Elem flag_elem(char c) {
  switch (c) {
    case 'b': return Elem::Bool;
    case 'a': return Elem::I8;
    case 'h': return Elem::U8;
    case 's': return Elem::I16;
    case 't': return Elem::U16;
    case 'i': return Elem::I32;
    case 'j': return Elem::U32;
    case 'l': return Elem::I64;
    case 'm': return Elem::U64;
    default: return Elem::None;
  }
}

inline bool starts(std::string_view s, std::string_view p) { return s.substr(0, p.size()) == p; }
inline bool ends(std::string_view s, std::string_view p) { return s.size() >= p.size() && s.substr(s.size() - p.size()) == p; }

// The T of "9NonZeroOpI<T>EEPK<T>" in a name (one letter), and that the flags are read through it from a pointer of the same type.
inline Elem nonzero_flag_type(std::string_view name) {
  constexpr std::string_view mark = "9NonZeroOpI";
  const size_t m = name.find(mark);
  if (m == std::string_view::npos || m + mark.size() + 6 > name.size()) return Elem::None;
  const char c = name[m + mark.size()];
  if (name.substr(m + mark.size() + 1, 4) != "EEPK" || name[m + mark.size() + 5] != c) return Elem::None;
  return flag_elem(c);
}

inline bool parse_li(std::string_view s, size_t* at, uint32_t* out) {
  size_t i = *at;
  if (s.substr(i, 2) != "Li") return false;
  i += 2;
  uint64_t v = 0;
  size_t digits = 0;
  while (i < s.size() && s[i] >= '0' && s[i] <= '9' && digits < 9) v = v * 10 + static_cast<uint64_t>(s[i++] - '0'), ++digits;
  if (!digits || i >= s.size() || s[i] != 'E') return false;
  *at = i + 1;
  *out = static_cast<uint32_t>(v);
  return true;
}

// The family of a kernel, from its mangled name alone.
inline Family classify(std::string_view name) {
  Family f;
  // cub, as PyTorch builds it (namespace at_cuda_detail::cub), the nonzero instantiations: the anonymous namespace of Nonzero.cu holds NonZeroOp.
  constexpr std::string_view reduce = "_ZN14at_cuda_detail3cub6detail6reduce28DeviceReduceSingleTileKernelI";
  constexpr std::string_view reduce_tail = "EEPiyS9_iiNS7_10__identityEEEvT0_T1_T2_T3_T4_T6_";
  constexpr std::string_view select = "_ZN14at_cuda_detail3cub6detail6select23DeviceSelectSweepKernelI";
  constexpr std::string_view select_tail =
      "EEPlPiNS0_13ScanTileStateIiLb1EEENS0_8NullTypeESQ_iNS2_19streaming_context_tIlLb1EEELS5_0EEEvT0_T1_T2_T3_T4_T5_T6_T7_iT8_NS1_7vsmem_tE";
  constexpr std::string_view init = "_ZN14at_cuda_detail3cub6detail4scan23DeviceCompactInitKernelINS0_13ScanTileStateIiLb1EEEPiEEvT_iT0_";
  constexpr std::string_view windices_tail = "13write_indicesIlEEvPlNS1_10TensorDimsIT_EEiS5_S3_l";
  constexpr std::string_view scatter = "_ZN2at6native34_scatter_gather_elementwise_kernelI";
  constexpr std::string_view tma = "_ZN2at6native22tma_scatter_add_kernelI";
  if (name == init) {
    f.kind = Kind::NzInit;
    return f;
  }
  if (starts(name, reduce) && ends(name, reduce_tail) && name.find("_Nonzero_cu_") != std::string_view::npos &&
      name.find("18transform_iteratorIN2at6native") != std::string_view::npos && name.find("4cuda3std3__44plusIvEE") != std::string_view::npos) {
    if ((f.elem = nonzero_flag_type(name)) != Elem::None) f.kind = Kind::NzCount;
    return f;
  }
  if (starts(name, select) && ends(name, select_tail) && name.find("_Nonzero_cu_") != std::string_view::npos &&
      name.find("17counting_iteratorIlNS9_11use_defaultESB_SB_EENS9_18transform_iteratorIN2at6native") != std::string_view::npos) {
    if ((f.elem = nonzero_flag_type(name)) != Elem::None) f.kind = Kind::NzSelect;
    return f;
  }
  if (starts(name, "_ZN2at6native") && ends(name, windices_tail) && name.find("_10_Nonzero_cu_") != std::string_view::npos &&
      name.size() == 13 + 2 + 43 + windices_tail.size() && name.substr(13, 14) == "43_GLOBAL__N__") {
    // _ZN2at6native, then "43" and the 43 characters _GLOBAL__N__<8>_10_Nonzero_cu_<8>, then the rest
    f.kind = Kind::NzIndices;
    return f;
  }
  if (starts(name, tma)) {
    // tma_scatter_add_kernel<T, I>(T*, const T*, const I*, int, int, long, long, long, int, int); T's own code and then I's, the rest fixed
    // but for the back-reference to T (S2_ for a builtin T, S4_ for c10::Half or c10::BFloat16).
    std::string_view rest = name.substr(tma.size());
    Elem e = Elem::None;
    for (const auto& [code, el] : {std::pair<std::string_view, Elem>{"N3c104HalfE", Elem::Half}, {"N3c108BFloat16E", Elem::BF16}, {"f", Elem::F32}, {"d", Elem::F64}})
      if (starts(rest, code)) e = el, rest = rest.substr(code.size());
    if (e == Elem::None || rest.empty() || (rest[0] != 'l' && rest[0] != 'i')) return f;
    const uint32_t ib = rest[0] == 'l' ? 8 : 4;
    const std::string_view want = (e == Elem::Half || e == Elem::BF16) ? "EEvPT_PKS4_PKT0_iilllii" : "EEvPT_PKS2_PKT0_iilllii";
    if (rest.substr(1) != want) return f;
    f.kind = Kind::TmaAdd, f.elem = e, f.nt = ib;
    return f;
  }
  if (starts(name, scatter)) {
    size_t at = scatter.size();
    uint32_t nt = 0, vt = 0;
    if (!parse_li(name, &at, &nt) || !parse_li(name, &at, &vt)) return f;
    constexpr std::string_view head = "ZNS0_36_cuda_scatter_gather_internal_kernelILb1E";
    constexpr std::string_view tail = "lEclINS0_9ReduceAddEEEvRNS_14TensorIteratorElllRKT_EUliE_EEviT1_";   // (index type long)
    if (name.substr(at, head.size()) != head || !ends(name, tail)) return f;
    const std::string_view type = name.substr(at + head.size(), name.size() - tail.size() - at - head.size());
    const Elem e = type == "N3c104HalfE" ? Elem::Half : type == "N3c108BFloat16E" ? Elem::BF16 : type == "f" ? Elem::F32 : type == "d" ? Elem::F64 : Elem::None;
    if (e == Elem::None || !nt || nt > 1024 || !vt || vt > 16) return f;
    f.kind = Kind::ScatterAdd, f.elem = e, f.nt = nt, f.vt = vt;
    return f;
  }
  return f;
}

// ---- reading device memory ---------------------------------------------------------------------------------------------------------------

inline uint32_t rd32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}
inline uint64_t rd64(const uint8_t* p) {
  uint64_t v;
  std::memcpy(&v, p, 8);
  return v;
}

// [addr, addr + len) as view_run gives it (one ordinary allocation, no fault armed, no host mapping, no trial), copied to `out`. False where
// view_run declines: the launch is then left to the simulator, which raises whatever error the access deserves.
inline bool read_dev(const MemoryManager& mem, uint64_t addr, uint64_t len, uint8_t* out) {
  if (!len) return true;
  if (len > kMaxSpan || addr + len < addr) return false;
  thread_local std::vector<MemoryManager::ViewPiece> pieces;
  if (!mem.view_run(addr, len, &pieces)) return false;
  for (const MemoryManager::ViewPiece& v : pieces) {
    if (v.host) std::memcpy(out, v.host, v.len);
    else std::memset(out, v.fill, v.len);
    out += v.len;
  }
  return true;
}
inline bool view_ok(const MemoryManager& mem, uint64_t addr, uint64_t len) {
  if (!len) return true;
  if (len > kMaxSpan || addr + len < addr) return false;
  thread_local std::vector<MemoryManager::ViewPiece> pieces;
  return mem.view_run(addr, len, &pieces);
}
inline bool overlap(uint64_t a, uint64_t alen, uint64_t b, uint64_t blen) { return alen && blen && a < b + blen && b < a + alen; }

// What a launch leaves: byte runs to write, in order (they do not overlap).
struct Result {
  struct Span {
    uint64_t addr;
    size_t at, len;   // bytes [at, at + len) of `data`
  };
  std::vector<Span> spans;
  std::vector<uint8_t> data;
  void clear() { spans.clear(), data.clear(); }
  uint8_t* add(uint64_t addr, size_t len) {
    spans.push_back({addr, data.size(), len});
    data.resize(data.size() + len);
    return data.data() + spans.back().at;
  }
  bool disjoint() const {
    std::vector<std::pair<uint64_t, uint64_t>> r;
    r.reserve(spans.size());
    for (const Span& s : spans) r.push_back({s.addr, s.addr + s.len});
    std::sort(r.begin(), r.end());
    for (size_t i = 1; i < r.size(); ++i)
      if (r[i].first < r[i - 1].second) return false;
    return true;
  }
};

// Whether flag i of a NonZeroOp input is set; false in `ok` for a bool byte that is neither 0 nor 1 (how the kernel's compare treats such a
// byte is the compiler's choice, not the source's: that launch is left to the simulator).
inline bool flag_at(const uint8_t* p, uint32_t es, Elem e, bool* ok) {
  if (e == Elem::Bool) {
    if (*p > 1) *ok = false;
    return *p != 0;
  }
  for (uint32_t b = 0; b < es; ++b)
    if (p[b]) return true;
  return false;
}

inline bool one_block(const uint32_t grid[3], const uint32_t block[3]) {
  return grid[0] == 1 && grid[1] == 1 && grid[2] == 1 && block[0] >= 1 && block[1] == 1 && block[2] == 1;
}

// NzCount: args {in iterator (pointer + the empty functor, 16 bytes), int* out, OffsetT num_items (8 bytes), plus (1), int init, identity (1)}.
inline bool plan_count(const Family& f, const uint32_t grid[3], const uint32_t block[3], const std::vector<std::vector<uint8_t>>& args,
                       const MemoryManager& mem, Result* r) {
  if (args.size() != 6 || args[0].size() != 16 || args[1].size() != 8 || args[2].size() != 8 || args[4].size() != 4) return false;
  if (!one_block(grid, block)) return false;
  const uint64_t in = rd64(args[0].data()), out = rd64(args[1].data()), n = rd64(args[2].data());
  const int32_t init = static_cast<int32_t>(rd32(args[4].data()));
  const uint32_t es = elem_bytes(f.elem);
  if (n > kMaxSpan / es || out % 4) return false;
  if (overlap(in, n * es, out, 4)) return false;
  thread_local std::vector<uint8_t> flags;
  flags.resize(n * es);
  if (!read_dev(mem, in, n * es, flags.data()) || !view_ok(mem, out, 4)) return false;
  bool ok = true;
  int64_t count = init;
  for (uint64_t i = 0; i < n; ++i) count += flag_at(flags.data() + i * es, es, f.elem, &ok) ? 1 : 0;
  if (!ok || count > INT32_MAX || count < INT32_MIN) return false;
  const int32_t v = static_cast<int32_t>(count);
  std::memcpy(r->add(out, 4), &v, 4);
  return true;
}

// NzInit: args {ScanTileState<int, true> (the descriptor array, 8 bytes), int num_tiles, int* num_selected_out}. Thread t of the grid
// writes tile descriptor t when t < num_tiles; the first kTilePadding threads of block 0 write the padding descriptors; thread 0 writes
// *num_selected_out = 0. A descriptor is {uint32 status, int value} as one 8-byte word made from a zeroed TxnWord.
inline bool plan_init(const uint32_t grid[3], const uint32_t block[3], const std::vector<std::vector<uint8_t>>& args, const MemoryManager& mem,
                      Result* r) {
  if (args.size() != 3 || args[0].size() != 8 || args[1].size() != 4 || args[2].size() != 8) return false;
  if (grid[1] != 1 || grid[2] != 1 || block[1] != 1 || block[2] != 1 || grid[0] < 1 || block[0] < kTilePadding) return false;
  const uint64_t desc = rd64(args[0].data()), nsel = rd64(args[2].data());
  const int32_t tiles = static_cast<int32_t>(rd32(args[1].data()));
  if (tiles < 1 || uint64_t{grid[0]} * block[0] < static_cast<uint64_t>(tiles) || tiles > (1 << 22) || desc % 8 || nsel % 4) return false;
  const uint64_t bytes = (uint64_t{kTilePadding} + static_cast<uint64_t>(tiles)) * 8;
  if (overlap(desc, bytes, nsel, 4) || !view_ok(mem, desc, bytes) || !view_ok(mem, nsel, 4)) return false;
  uint8_t* d = r->add(desc, bytes);
  std::memset(d, 0, bytes);
  for (uint64_t t = 0; t < static_cast<uint64_t>(tiles); ++t) {
    const uint32_t st = kTileInvalid;
    std::memcpy(d + (kTilePadding + t) * 8, &st, 4);
  }
  for (uint32_t t = 0; t < kTilePadding; ++t) {
    const uint32_t st = kTileOob;
    std::memcpy(d + t * 8, &st, 4);
  }
  std::memset(r->add(nsel, 4), 0, 4);
  return true;
}

// NzSelect: args {counting_iterator<long> (its value), flags iterator (16), long* out, int* num_selected, ScanTileState (8), NullType,
// NullType, int num_items, int num_tiles, streaming_context_t<long, true> (40: bool first, bool last, long total_num_items, long
// total_previous_num_items, long* num_selected_in, long* num_selected_out), vsmem (8)}. One tile and one partition: the tile is the first and
// the last, so it writes no tile state, only the selected items and the count.
inline bool plan_select(const Family& f, const uint32_t grid[3], const uint32_t block[3], const std::vector<std::vector<uint8_t>>& args,
                        const MemoryManager& mem, Result* r) {
  static constexpr size_t sizes[11] = {8, 16, 8, 8, 8, 1, 1, 4, 4, 40, 8};
  if (args.size() != 11) return false;
  for (size_t i = 0; i < 11; ++i)
    if (args[i].size() != sizes[i]) return false;
  if (!one_block(grid, block)) return false;
  const int64_t start = static_cast<int64_t>(rd64(args[0].data()));
  const uint64_t flags_at = rd64(args[1].data()), out = rd64(args[2].data()), nsel = rd64(args[3].data());
  const int32_t n = static_cast<int32_t>(rd32(args[7].data())), tiles = static_cast<int32_t>(rd32(args[8].data()));
  const uint8_t* ctx = args[9].data();
  if (tiles != 1 || n < 0 || ctx[0] != 1 || ctx[1] != 1 || static_cast<int64_t>(rd64(ctx + 8)) != n || rd64(ctx + 16) != 0) return false;
  const uint32_t es = elem_bytes(f.elem);
  if (out % 8 || nsel % 4 || static_cast<uint64_t>(n) * es > kMaxSpan) return false;
  thread_local std::vector<uint8_t> flags;
  flags.resize(static_cast<size_t>(n) * es);
  if (!read_dev(mem, flags_at, flags.size(), flags.data())) return false;
  bool ok = true;
  thread_local std::vector<int64_t> picked;
  picked.clear();
  for (int32_t i = 0; i < n; ++i)
    if (flag_at(flags.data() + static_cast<size_t>(i) * es, es, f.elem, &ok)) picked.push_back(start + i);
  if (!ok) return false;
  const uint64_t out_bytes = picked.size() * 8;
  if (overlap(out, out_bytes, nsel, 4) || overlap(out, out_bytes, flags_at, flags.size()) || overlap(nsel, 4, flags_at, flags.size())) return false;
  if (!view_ok(mem, out, out_bytes) || !view_ok(mem, nsel, 4)) return false;
  if (out_bytes) std::memcpy(r->add(out, out_bytes), picked.data(), out_bytes);
  const int32_t count = static_cast<int32_t>(picked.size());
  std::memcpy(r->add(nsel, 4), &count, 4);
  return true;
}

// NzIndices: args {long* inp, TensorDims<long> (25 sizes), int ndim, long n, long* total, long fill_value}. Thread `index` (< n) reads
// inp[index] and writes inp[index + dim * n] for dim = ndim - 1 .. 0 (the last write is its own slot); with `total` set, an index at or past
// *total writes fill_value to dims 1 .. ndim - 1 instead. No thread reads another's writes (the reads are inp[0 .. n), the other writes
// at n and above), so the order of the threads does not matter.
inline bool plan_indices(const uint32_t grid[3], const uint32_t block[3], const std::vector<std::vector<uint8_t>>& args, const MemoryManager& mem,
                         Result* r) {
  if (args.size() != 6 || args[0].size() != 8 || args[1].size() != 200 || args[2].size() != 4 || args[3].size() != 8 || args[4].size() != 8 ||
      args[5].size() != 8)
    return false;
  if (grid[1] != 1 || grid[2] != 1 || block[1] != 1 || block[2] != 1) return false;
  const uint64_t inp = rd64(args[0].data()), total_at = rd64(args[4].data());
  const int32_t ndim = static_cast<int32_t>(rd32(args[2].data()));
  const int64_t n = static_cast<int64_t>(rd64(args[3].data())), fill = static_cast<int64_t>(rd64(args[5].data()));
  if (ndim < 1 || ndim > kMaxDims || n < 1 || static_cast<uint64_t>(n) > kMaxSpan / 8 / static_cast<uint64_t>(ndim) || inp % 8) return false;
  if (uint64_t{grid[0]} * block[0] < static_cast<uint64_t>(n)) return false;   // (the dispatcher's grid covers n)
  int64_t sizes[kMaxDims];
  int64_t prod = 1;
  for (int d = 0; d < ndim; ++d) {
    sizes[d] = static_cast<int64_t>(rd64(args[1].data() + 8 * d));
    if (sizes[d] < 1 || sizes[d] > (int64_t{1} << 40)) return false;   // a zero size divides by zero in the kernel
    if (prod > (int64_t{1} << 62) / sizes[d]) return false;
    prod *= sizes[d];
  }
  const uint64_t bytes = static_cast<uint64_t>(n) * 8 * static_cast<uint64_t>(ndim);
  int64_t total = INT64_MAX;
  if (total_at) {
    if (overlap(total_at, 8, inp, bytes)) return false;
    uint8_t t[8];
    if (!read_dev(mem, total_at, 8, t)) return false;
    total = static_cast<int64_t>(rd64(t));
  }
  uint8_t* o = r->add(inp, bytes);
  if (!read_dev(mem, inp, bytes, o)) return false;   // starts as the memory is; every thread's writes go over it
  for (int64_t index = 0; index < n; ++index) {
    if (index < total) {
      int64_t flat;
      std::memcpy(&flat, o + 8 * index, 8);
      int64_t div = 1;
      for (int dim = ndim - 1; dim >= 0; --dim) {
        const int64_t v = (flat / div) % sizes[dim];
        std::memcpy(o + 8 * (index + dim * n), &v, 8);
        div *= sizes[dim];
      }
    } else {
      for (int dim = ndim - 1; dim > 0; --dim) std::memcpy(o + 8 * (index + dim * n), &fill, 8);
    }
  }
  return true;
}

// The OffsetCalculator<3, uint32_t> of the scatter lambda: dims, IntDivider sizes_[25] (canonical, so div() is the quotient), strides_[25][3].
inline bool divider_is_canonical(uint32_t divisor, uint32_t m1, uint32_t shift) {
  if (divisor < 1 || divisor > 0x7fffffffu) return false;
  uint32_t s = 0;
  for (; s < 32; ++s)
    if ((1u << s) >= divisor) break;
  if (s >= 32) return false;
  const uint64_t one = 1;
  const uint64_t magic = ((one << 32) * ((one << s) - divisor)) / divisor + 1;
  return magic <= 0xffffffffull && m1 == static_cast<uint32_t>(magic) && shift == s;
}

inline constexpr size_t kScatterIndexPtr = 608, kScatterIndexSize = 616, kScatterSelf = 632, kScatterIndexStride = 640, kScatterNumel = 648,
                        kScatterSrc = 656, kScatterBytes = 664;

// ScatterAdd: args {int N, lambda (664 bytes): OffsetCalculator<3> (604, padded to 608), char* index_ptr, int64 index_size, ReduceAdd (1,
// padded to 8), char* self_ptr, int64 index_stride, int64 numel, char* src_ptr}. The kernel's thread layout: block nt, grid ceil(N / (nt vt)).
inline bool plan_scatter_add(const Family& f, const uint32_t grid[3], const uint32_t block[3], const std::vector<std::vector<uint8_t>>& args,
                             const MemoryManager& mem, Result* r) {
  if (args.size() != 2 || args[0].size() != 4 || args[1].size() != kScatterBytes) return false;
  const int32_t N = static_cast<int32_t>(rd32(args[0].data()));
  const uint64_t nv = uint64_t{f.nt} * f.vt;
  if (N < 1 || block[0] != f.nt || block[1] != 1 || block[2] != 1 || grid[0] != (static_cast<uint64_t>(N) + nv - 1) / nv || grid[1] != 1 || grid[2] != 1)
    return false;
  const uint8_t* a = args[1].data();
  const int32_t dims = static_cast<int32_t>(rd32(a));
  if (dims < 1 || dims > kMaxDims) return false;
  uint32_t size[kMaxDims], stride[kMaxDims][3];
  uint64_t shape = 1;
  for (int d = 0; d < dims; ++d) {
    const uint8_t* s = a + 4 + 12 * d;
    if (!divider_is_canonical(rd32(s), rd32(s + 4), rd32(s + 8))) return false;
    size[d] = rd32(s);
    shape *= size[d];
    if (shape > 0xffffffffull) return false;
    for (int g = 0; g < 3; ++g) stride[d][g] = rd32(a + 4 + size_t{kMaxDims} * 12 + (static_cast<size_t>(d) * 3 + static_cast<size_t>(g)) * 4);
  }
  if (static_cast<uint64_t>(N) > shape) return false;
  const uint64_t index_ptr = rd64(a + kScatterIndexPtr), self = rd64(a + kScatterSelf), src = rd64(a + kScatterSrc);
  const int64_t index_size = static_cast<int64_t>(rd64(a + kScatterIndexSize)), index_stride = static_cast<int64_t>(rd64(a + kScatterIndexStride)),
                numel = static_cast<int64_t>(rd64(a + kScatterNumel));
  if (index_size < 1 || index_size > (int64_t{1} << 40) || index_stride < 0 || index_stride > (int64_t{1} << 40) || numel < 1) return false;
  const uint32_t es = elem_bytes(f.elem);
  // Offsets of every element (the OffsetCalculator's 32-bit sums), and the ranges the launch reads.
  thread_local std::vector<uint32_t> off;
  off.resize(static_cast<size_t>(N) * 3);
  uint64_t reach[3] = {0, 0, 0};
  for (int d = 0; d < dims; ++d)
    for (int g = 0; g < 3; ++g) reach[g] += uint64_t{size[d] - 1} * stride[d][g];
  for (int g = 0; g < 3; ++g)
    if (reach[g] + 8 > 0xffffffffull) return false;   // an offset could wrap in 32 bits
  for (int32_t i = 0; i < N; ++i) {
    uint32_t lin = static_cast<uint32_t>(i), o[3] = {0, 0, 0};
    for (int d = 0; d < dims; ++d) {
      const uint32_t q = lin / size[d], rm = lin - q * size[d];
      for (int g = 0; g < 3; ++g) o[g] += rm * stride[d][g];
      lin = q;
    }
    std::memcpy(&off[static_cast<size_t>(i) * 3], o, 12);
  }
  thread_local std::vector<uint8_t> idx_bytes, src_bytes;
  idx_bytes.resize(reach[2] + 8), src_bytes.resize(reach[1] + es);
  if (!read_dev(mem, index_ptr, idx_bytes.size(), idx_bytes.data()) || !read_dev(mem, src, src_bytes.size(), src_bytes.data())) return false;
  // The adds: (element address, the 16-bit or wider value, how): 0 a packed add at the element's word (value in the low half), 1 a packed
  // add at the word below the element (value in the high half), 2 the compare-and-swap of the element's half alone, 3 a plain f32 or f64 add.
  struct Add {
    uint64_t at;
    uint64_t v;
    uint8_t how;
  };
  thread_local std::vector<Add> adds;
  adds.clear();
  uint64_t lo = ~0ull, hi = 0;
  for (int32_t i = 0; i < N; ++i) {
    const uint32_t* o = &off[static_cast<size_t>(i) * 3];
    int64_t idx;
    std::memcpy(&idx, idx_bytes.data() + o[2], 8);
    if (idx < 0 || idx >= index_size) return false;   // the kernel asserts
    const int64_t index = idx * index_stride;
    const uint64_t tensor = self + o[0];
    const uint64_t at = tensor + static_cast<uint64_t>(index) * es;
    if (at % es) return false;
    uint64_t v = 0;
    std::memcpy(&v, src_bytes.data() + o[1], es);
    uint8_t how = 3;
    uint64_t w = at, wl = es;
    if (es == 2) {
      const bool low = at % 4 == 0;
      if (low && index < numel - 1) how = 0, wl = 4;
      else if (!low && index > 0) how = 1, w = at - 2, wl = 4;
      else how = 2, w = at & ~3ull, wl = 4;
    }
    adds.push_back({at, v, how});
    lo = std::min(lo, w), hi = std::max(hi, w + wl);
  }
  if (hi - lo > kMaxSpan) return false;
  if (overlap(lo, hi - lo, index_ptr, idx_bytes.size()) || overlap(lo, hi - lo, src, src_bytes.size())) return false;
  // One value to a place at most (else the order of the adds, the threads' order on the card, would matter).
  thread_local std::vector<uint64_t> places;
  places.clear();
  for (const Add& d : adds) places.push_back(d.at);
  std::sort(places.begin(), places.end());
  if (std::adjacent_find(places.begin(), places.end()) != places.end()) return false;
  thread_local std::vector<uint8_t> img;
  img.resize(hi - lo);
  if (!read_dev(mem, lo, hi - lo, img.data())) return false;
  // The words the launch changes, in address order; untouched words in between are not written.
  thread_local std::vector<uint8_t> touched;
  const uint64_t unit = es == 8 ? 8 : 4;
  touched.assign((hi - lo + unit - 1) / unit, 0);
  if (lo % unit) return false;
  const unsigned type = f.elem == Elem::Half ? 4 : f.elem == Elem::BF16 ? 7 : f.elem == Elem::F32 ? 3 : 6;
  for (const Add& d : adds) {
    if (d.how == 3) {
      uint64_t old = 0, nw = 0;
      std::memcpy(&old, img.data() + (d.at - lo), es);
      if (!exec::sassatom::apply(0, type, false, false, old, d.v, 0, nw)) return false;
      std::memcpy(img.data() + (d.at - lo), &nw, es);
      touched[(d.at - lo) / unit] = 1;
      continue;
    }
    const uint64_t w = d.how == 1 ? d.at - 2 : d.at & ~3ull;
    uint32_t old;
    std::memcpy(&old, img.data() + (w - lo), 4);
    uint32_t nw;
    if (d.how == 2) {
      // HADD2 of the word and the value in both halves, then the element's half of that and the other half as it was (PRMT): the add is
      // the same correctly rounded half (or bf16) sum. Not a NaN sum: turbo runs HADD2 with its own packed kernel (simd hfma2_m of
      // the turbo table), whose NaN keeps the payload the host's arithmetic leaves (0x7E00 for a NaN added to a number, measured with
      // VGPU_TURBO_ROUTE_VERIFY=all), where the atomics and the general rule write 0x7FFF; such a launch is left to the simulator.
      const uint32_t both = static_cast<uint32_t>(d.v) | (static_cast<uint32_t>(d.v) << 16);
      const uint32_t sum = exec::atom_word(ptx::AtomOp::Add, type == 7 ? 2 : 1, old, both);
      const uint32_t half = (d.at & 2) ? sum >> 16 : sum & 0xffffu;
      if ((half & 0x7fffu) > (type == 7 ? 0x7f80u : 0x7c00u)) return false;
      nw = (d.at & 2) ? ((sum & 0xffff0000u) | (old & 0xffffu)) : ((sum & 0xffffu) | (old & 0xffff0000u));
    } else {
      const uint32_t pair = d.how == 0 ? static_cast<uint32_t>(d.v) : static_cast<uint32_t>(d.v) << 16;
      uint64_t out = 0;
      if (!exec::sassatom::apply(0, type, false, false, old, pair, 0, out)) return false;
      nw = static_cast<uint32_t>(out);
    }
    std::memcpy(img.data() + (w - lo), &nw, 4);
    touched[(w - lo) / unit] = 1;
  }
  for (size_t u = 0; u < touched.size();) {
    if (!touched[u]) {
      ++u;
      continue;
    }
    size_t e = u;
    while (e < touched.size() && touched[e]) ++e;
    std::memcpy(r->add(lo + u * unit, (e - u) * unit), img.data() + u * unit, (e - u) * unit);
    u = e;
  }
  return true;
}

// The adds of a row of half or bfloat16 values, d[i] = d[i] + s[i] for i < n, with exec::reduce_value's bits (a sum correctly rounded to
// nearest even, subnormals kept, a NaN the canonical 0x7FFF), eight at a time: the float sum of two halves or two bfloat16 values,
// rounded to the 16-bit format, is the correctly rounded sum (float's 24 bits are at least twice the format's 11 or 8, plus two: rounding
// twice is rounding once), and F16C's conversion rounds to nearest even with subnormals. False where the host lacks AVX2 or F16C.
#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2,f16c"))) inline __m256 widen_bf8(__m128i h) {
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
}
__attribute__((target("avx2,f16c"))) inline void add_row16_avx2(bool bf, uint16_t* d, const uint16_t* s, size_t n) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(d + i)), b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i));
    const __m256 sum = bf ? _mm256_add_ps(widen_bf8(a), widen_bf8(b)) : _mm256_add_ps(_mm256_cvtph_ps(a), _mm256_cvtph_ps(b));
    __m128i r;
    if (bf) {
      // Round to nearest even on the 16 bits dropped (as exec's double_to_bf16 does for a sum that is a float).
      const __m256i w = _mm256_castps_si256(sum);
      const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(w, 16), _mm256_set1_epi32(1));
      const __m256i rd = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(w, _mm256_set1_epi32(0x7fff)), lsb), 16);
      r = _mm_packus_epi32(_mm256_castsi256_si128(rd), _mm256_extracti128_si256(rd, 1));
    } else {
      r = _mm256_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    }
    // NaN sums: the canonical 0x7FFF.
    const __m256 un = _mm256_cmp_ps(sum, sum, _CMP_UNORD_Q);
    const __m128i un16 = _mm_packs_epi32(_mm256_castsi256_si128(_mm256_castps_si256(un)), _mm256_extracti128_si256(_mm256_castps_si256(un), 1));
    r = _mm_blendv_epi8(r, _mm_set1_epi16(0x7fff), un16);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i), r);
  }
  for (; i < n; ++i) {
    float x, y;
    if (bf) {
      const uint32_t xa = uint32_t{d[i]} << 16, ya = uint32_t{s[i]} << 16;
      std::memcpy(&x, &xa, 4), std::memcpy(&y, &ya, 4);
    } else {
      x = _cvtsh_ss(d[i]), y = _cvtsh_ss(s[i]);
    }
    const float t = x + y;
    if (t != t) {
      d[i] = 0x7fff;
    } else if (bf) {
      uint32_t w;
      std::memcpy(&w, &t, 4);
      d[i] = static_cast<uint16_t>((w + 0x7fffu + ((w >> 16) & 1u)) >> 16);
    } else {
      d[i] = _cvtss_sh(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    }
  }
}
inline bool add_row16(bool bf, uint16_t* d, const uint16_t* s, size_t n) {
  static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
  if (!ok) return false;
  add_row16_avx2(bf, d, s, n);
  return true;
}
#else
inline bool add_row16(bool, uint16_t*, const uint16_t*, size_t) { return false; }
#endif

// TmaAdd: args {T* self, const T* src, const I* idx, int num_ind, int D, long self_dim_size, long self_stride, long src_stride (elements),
// int entries_per_block, int chunk_elems}; a warp an entry (entry = blockIdx.x * entries_per_block + warp), blockIdx.y the first chunk.
// Each entry e < num_ind adds src[e * src_stride + 0 .. D) into self[idx[e] * self_stride + 0 .. D) by cp.reduce.async.bulk: element by
// element, each the simulator's reduce_value (an f16 or bf16 sum correctly rounded with subnormals kept, .noftz; f32 and f64 as IEEE adds).
// Taken only when the grid and block are the launcher's (every entry and every chunk is visited), the bulk copies' 16-byte alignment holds,
// no element receives two values (distinct indices whose rows do not overlap), and the rows added into meet neither src nor idx.
inline bool plan_tma_add(const Family& f, const uint32_t grid[3], const uint32_t block[3], const std::vector<std::vector<uint8_t>>& args,
                         const MemoryManager& mem, Result* r) {
  static constexpr size_t kSizes[10] = {8, 8, 8, 4, 4, 8, 8, 8, 4, 4};
  if (args.size() != 10) return false;
  for (size_t i = 0; i < 10; ++i)
    if (args[i].size() != kSizes[i]) return false;
  const uint64_t self = rd64(args[0].data()), src = rd64(args[1].data()), idx = rd64(args[2].data());
  const int32_t num_ind = static_cast<int32_t>(rd32(args[3].data())), D = static_cast<int32_t>(rd32(args[4].data()));
  const int64_t dim_size = static_cast<int64_t>(rd64(args[5].data())), self_stride = static_cast<int64_t>(rd64(args[6].data())),
                src_stride = static_cast<int64_t>(rd64(args[7].data()));
  const int32_t epb = static_cast<int32_t>(rd32(args[8].data())), chunk = static_cast<int32_t>(rd32(args[9].data()));
  const uint32_t es = elem_bytes(f.elem), ib = f.nt;
  if (num_ind < 1 || D < 1 || dim_size < 1 || self_stride < 0 || src_stride < 0 || epb < 1 || epb > 32 || chunk < 1) return false;
  if (block[0] != static_cast<uint32_t>(epb) * 32 || block[1] != 1 || block[2] != 1 || grid[1] < 1 || grid[2] != 1) return false;
  if (uint64_t{grid[0]} * static_cast<uint64_t>(epb) < static_cast<uint64_t>(num_ind) || uint64_t{grid[0] - 1} * static_cast<uint64_t>(epb) >= static_cast<uint64_t>(num_ind))
    return false;
  if (self % 16 || src % 16 || (static_cast<uint64_t>(self_stride) * es) % 16 || (static_cast<uint64_t>(src_stride) * es) % 16 ||
      (static_cast<uint64_t>(chunk) * es) % 16 || (static_cast<uint64_t>(D) * es) % 16)
    return false;
  const uint64_t row = static_cast<uint64_t>(D) * es;
  if (static_cast<uint64_t>(num_ind) * row > kMaxSpan || self_stride > (int64_t{1} << 40) || src_stride > (int64_t{1} << 40)) return false;
  thread_local std::vector<uint8_t> ib_bytes, sv, dv;
  ib_bytes.resize(static_cast<size_t>(num_ind) * ib);
  if (!read_dev(mem, idx, ib_bytes.size(), ib_bytes.data())) return false;
  const uint64_t src_span = (static_cast<uint64_t>(num_ind) - 1) * static_cast<uint64_t>(src_stride) * es + row;
  if (src_span > kMaxSpan || !view_ok(mem, src, src_span)) return false;
  const ptx::Type ty{f.elem == Elem::BF16 ? ptx::Type::Kind::BF : ptx::Type::Kind::F, es * 8};
  sv.resize(row), dv.resize(row);
  for (int32_t e = 0; e < num_ind; ++e) {
    int64_t ind;
    if (ib == 8) std::memcpy(&ind, ib_bytes.data() + static_cast<size_t>(e) * 8, 8);
    else {
      int32_t i32;
      std::memcpy(&i32, ib_bytes.data() + static_cast<size_t>(e) * 4, 4);
      ind = i32;
    }
    if (ind < 0 || ind >= dim_size) return false;   // the kernel asserts
    const uint64_t s_at = src + static_cast<uint64_t>(e) * static_cast<uint64_t>(src_stride) * es;
    const uint64_t d_at = self + static_cast<uint64_t>(ind) * static_cast<uint64_t>(self_stride) * es;
    if (overlap(d_at, row, src, src_span) || overlap(d_at, row, idx, ib_bytes.size())) return false;
    if (!read_dev(mem, s_at, row, sv.data()) || !read_dev(mem, d_at, row, dv.data())) return false;
    uint8_t* out = r->add(d_at, row);
    if (es == 2 && add_row16(f.elem == Elem::BF16, reinterpret_cast<uint16_t*>(dv.data()), reinterpret_cast<const uint16_t*>(sv.data()), D)) {
      std::memcpy(out, dv.data(), row);
      continue;
    }
    for (uint64_t o = 0; o < row; o += es) {
      uint64_t a = 0, b = 0;
      std::memcpy(&a, dv.data() + o, es);
      std::memcpy(&b, sv.data() + o, es);
      const uint64_t v = exec::reduce_value(ptx::AtomOp::Add, ty, a, b);
      std::memcpy(out + o, &v, es);
    }
  }
  return true;   // (plan() turns down rows that overlap: Result::disjoint)
}

// ---- the runtime's side: the per-kernel record, the switches -----------------------------------------------------------------------------

struct Stats {
  uint64_t taken = 0, verified = 0, declined = 0;
  uint64_t plan_ns = 0, elems = 0;   // (the trace's: time spent working out results, and the elements they cover)
  bool bad = false;
};

struct Entry {
  Family family;
  const void* module = nullptr;
  uint64_t verified = 0;
  Stats st;
};

struct State {
  std::mutex mu;
  std::map<std::string, Entry, std::less<>> kernels;
  bool on = true, trace = false;
  uint64_t verify = 2;
  State() {
    if (const char* e = std::getenv("VGPU_TURBO_ROUTE"); e && e[0] == '0') on = false;
    if (const char* e = std::getenv("VGPU_COUNTERS"); e && e[0] && e[0] != '0') on = false;
    if (const char* e = std::getenv("VGPU_COUNTERS_FILE"); e && e[0]) on = false;
    if (const char* e = std::getenv("VGPU_TURBO_ROUTE_TRACE"); e && e[0] && e[0] != '0') trace = true;
    if (const char* e = std::getenv("VGPU_TURBO_ROUTE_VERIFY"); e && e[0]) verify = std::strcmp(e, "all") == 0 ? ~0ull : std::strtoull(e, nullptr, 10);
  }
  ~State() {
    if (!trace) return;
    static const char* const names[] = {"none", "nz_count", "nz_init", "nz_select", "nz_indices", "scatter_add", "tma_add"};
    for (const auto& [name, e] : kernels) {
      if (e.family.kind == Kind::None) continue;
      std::fprintf(stderr, "[vgpu] turbo_route: %s taken=%llu verified=%llu declined=%llu host_ms=%.1f bytes=%llu%s  %.160s\n",
                   names[static_cast<int>(e.family.kind)], static_cast<unsigned long long>(e.st.taken), static_cast<unsigned long long>(e.st.verified),
                   static_cast<unsigned long long>(e.st.declined), e.st.plan_ns / 1e6, static_cast<unsigned long long>(e.st.elems),
                   e.st.bad ? " OFF(mismatch)" : "", name.c_str());
    }
  }
};
inline State& state() {
  static State s;
  return s;
}

// The result of a launch of family `f` from device memory as it is now; false: not a launch this file can answer for (simulate it).
inline bool plan(const Family& f, const uint32_t grid[3], const uint32_t block[3], const std::vector<std::vector<uint8_t>>& args,
                 const MemoryManager& mem, Result* r) {
  r->clear();
  bool ok = false;
  switch (f.kind) {
    case Kind::NzCount: ok = plan_count(f, grid, block, args, mem, r); break;
    case Kind::NzInit: ok = plan_init(grid, block, args, mem, r); break;
    case Kind::NzSelect: ok = plan_select(f, grid, block, args, mem, r); break;
    case Kind::NzIndices: ok = plan_indices(grid, block, args, mem, r); break;
    case Kind::ScatterAdd: ok = plan_scatter_add(f, grid, block, args, mem, r); break;
    case Kind::TmaAdd: ok = plan_tma_add(f, grid, block, args, mem, r); break;
    default: break;
  }
  return ok && r->disjoint();
}

enum class Outcome : uint8_t { No, Host, Verify };

// Called before a launch is simulated (turbo only). Host: `r` holds the launch's result (the caller makes the launch checks the simulator
// would make, then calls apply()). Verify: simulate the launch, then call check() with `r`. No: simulate.
inline Outcome consider(const std::string& name, const void* module, const uint32_t grid[3], const uint32_t block[3],
                        const std::vector<std::vector<uint8_t>>& args, const MemoryManager& mem, Result* r) {
  State& s = state();
  if (!s.on) return Outcome::No;
  Family fam;
  bool verify = false;
  {
    std::lock_guard<std::mutex> g(s.mu);
    auto it = s.kernels.find(name);
    if (it == s.kernels.end()) it = s.kernels.emplace(name, Entry{classify(name), module, 0, {}}).first;
    Entry& e = it->second;
    if (e.family.kind == Kind::None || e.st.bad) return Outcome::No;
    if (e.module != module) e.module = module, e.verified = 0;   // another module's kernel of this name: verified again
    fam = e.family;
    verify = e.verified < s.verify;
  }
  const auto t0 = std::chrono::steady_clock::now();
  const bool ok = plan(fam, grid, block, args, mem, r);
  if (s.trace) {
    const uint64_t ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    std::lock_guard<std::mutex> g(s.mu);
    Stats& st = s.kernels.find(name)->second.st;
    st.plan_ns += ns, st.elems += ok ? r->data.size() : 0;
  }
  if (!ok) {
    std::lock_guard<std::mutex> g(s.mu);
    ++s.kernels.find(name)->second.st.declined;
    return Outcome::No;
  }
  return verify ? Outcome::Verify : Outcome::Host;
}

// Writes a result consider() answered Host for.
inline void apply(const std::string& name, const Result& r, MemoryManager& mem) {
  for (const Result::Span& sp : r.spans) mem.write(sp.addr, r.data.data() + sp.at, sp.len);
  State& s = state();
  std::lock_guard<std::mutex> g(s.mu);
  ++s.kernels.find(name)->second.st.taken;
}

// After the simulator ran a launch consider() answered Verify for: the host result against what the simulator wrote.
inline void check(const std::string& name, const Result& r, const MemoryManager& mem) {
  thread_local std::vector<uint8_t> got;
  bool same = true;
  for (const Result::Span& sp : r.spans) {
    got.resize(sp.len);
    try {
      mem.read(sp.addr, got.data(), got.size());
    } catch (...) {
      return;
    }
    if (std::memcmp(got.data(), r.data.data() + sp.at, sp.len) != 0) same = false;
  }
  State& s = state();
  std::lock_guard<std::mutex> g(s.mu);
  Entry& e = s.kernels.find(name)->second;
  if (same) {
    ++e.verified, ++e.st.verified;
    return;
  }
  if (!e.st.bad)
    std::fprintf(stderr, "[vgpu] turbo_route: the host result of %s differs from the simulator's; the kernel is simulated from here on (please report this)\n",
                 name.c_str());
  e.st.bad = true;
}

}  // namespace vgpu::turbo_route
