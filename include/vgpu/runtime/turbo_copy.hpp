// CPU turbo, patch 0033 (round 17, docs/ergo-ri.md): PyTorch's pure copy kernels as host memory operations.
//
// A launch of a kernel that only moves elements (out[i] = in[f(i)], no arithmetic on the value) costs the simulator the kernel's address
// arithmetic for every element: repeat_interleave of a KV cache was 49% of the warp instructions of the mini-Ergo decode. Under --mode turbo
// such a launch is not simulated: the bytes are moved on the host, and device memory ends with the bytes the kernel would have left.
//
// Nothing is inferred from machine code. A kernel is taken by its mangled name (a "family": one template of PyTorch's source whose meaning is
// fixed by that source), its arguments are read by the layout that template gives them, and every launch must pass the checks of plan_*()
// below, which admit only the launches for which the closed form here is the kernel's result whatever the block order: anything else is left
// to the simulator, which then also raises whatever error the launch deserves. On top of that the first launches of every kernel (two by
// default, VGPU_TURBO_COPY_VERIFY=<n>|all) are simulated as before and the host result is compared with what the simulator wrote; one
// differing byte turns the path off for that kernel for the rest of the process and says so on stderr.
//
// Families:
//   DirectCopy   at::native::elementwise_kernel<nt, vt, gpu_kernel_impl_nocast<direct_copy_kernel_cuda's [](T x) { return x; }>::lambda(int)>
//                (int N, lambda): TensorIterator's copy between two tensors of one dtype where one is not contiguous (expand().clone(),
//                repeat_interleave, transpose().reshape(), .contiguous()). The lambda holds an OffsetCalculator<2, uint32_t> (dims,
//                IntDivider sizes_[25], strides_[25][2] in bytes, argument 0 the output) and the two data pointers.
//   IndexGather  at::native::index_elementwise_kernel<nt, vt, gpu_index_kernel<index_kernel_impl<OpaqueType<es>>'s lambda>::lambda(int)>
//                (int64_t N, lambda): x[idx] with one or more index tensors (advanced indexing, index_select through index). The lambda holds
//                an OffsetCalculator<3, uint32_t>, the output, input and index pointers, and the sizes and strides of the indexed dimensions.
//
//   CatVector    at::native::(anonymous)::CatArrayBatchedCopy_vectorized<OpaqueType<es>, unsigned, Dims, batch, 1, alignment, elems_per_vec>
//                (char* output, CatArrInputTensorMetadata inputs, TensorSizeStride os, int concatDim, unsigned trailingSize): torch.cat of
//                contiguous, aligned tensors (a KV cache growing by a token), one input per blockIdx.y, moved `alignment` bytes at a time.
//
// Round 23 (docs/qwen4-ops.md), two families that compute, each with a closed form whose bits are fixed by PyTorch's source (and checked
// against the simulator's first launches like the rest):
//   CastCopy     at::native::unrolled_elementwise_kernel<direct_copy_kernel_cuda's [](float x) { return x; }, array<char*, 2>, 4,
//                TrivialOffsetCalculator<1>, TrivialOffsetCalculator<1>, LoadWithCast<1>, StoreWithCast<1>>: a contiguous copy between two
//                dtypes (x.to(torch.float32) of a bfloat16 tensor). Every element is read as its dtype, made a float, and stored as the output's
//                dtype. Taken for bfloat16, half or float in and float or bfloat16 out.
//   BinaryMul    at::native::elementwise_kernel<128, vt, gpu_kernel_impl_nocast<BinaryFunctor<T, T, T, MulFunctor<float>>>::lambda(int)>:
//                a * b with a broadcast or a strided side (the contiguous case is the vectorized kernel, not taken here), T bfloat16 or float.
//                The lambda is {OffsetCalculator<3>, char* data[3], the functor}; out = T(float(a) * float(b)), the product rounded to nearest
//                even in float and, for bfloat16, to nearest even again.
//   A NaN anywhere in a result sends the launch to the simulator (its NaN bits are the simulated card's), as does an output that overlaps
//   an input.
//
// Counters: a launch taken here reports none (as a launch that turbo runs on the host card reports none). With VGPU_COUNTERS or
// VGPU_COUNTERS_FILE set the path is off, so a profile is whole. VGPU_TURBO_COPY=0 turns the path off; VGPU_TURBO_COPY_TRACE=1 prints, at exit,
// what was taken, verified and declined per kernel; =2 also each launch a plan declines.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "vgpu/memory.hpp"
#include "vgpu/runtime/turbo_reduce.hpp"

namespace vgpu::turbo_copy {

inline constexpr int kMaxDims = 25;   // at::cuda::detail MAX_DIMS (OffsetCalculator.cuh, TensorInfo.cuh)

enum class Kind : uint8_t { None, DirectCopy, IndexGather, CatVector, CastCopy, BinaryMul, Reduce };
// Element types of the computing families (round 23), as c10::ScalarType numbers them. Int and Long (round 25) are CastCopy inputs only.
enum class Dt : uint8_t { None = 0, Int = 3, Long = 4, Half = 5, Float = 6, BFloat16 = 15 };
inline uint32_t dt_bytes(Dt d) { return d == Dt::Long ? 8 : d == Dt::Float || d == Dt::Int ? 4 : d == Dt::Half || d == Dt::BFloat16 ? 2 : 0; }

struct Family {
  Kind kind = Kind::None;
  uint32_t nt = 0, vt = 0;   // threads a block and elements a thread (the kernel template's two integers)
  uint32_t es = 0;           // element bytes
  // CatVector: the template's Dims, batch size, alignment (the bytes of one vector) and elements per vector.
  uint32_t cat_dims = 0, cat_batch = 0, cat_align = 0, cat_epv = 0;
  Dt dt = Dt::None;   // BinaryMul: T
  turbo_reduce::Family red;   // Reduce (round 25)
};

// "Li<digits>E" at `at`: the number, and `at` moved past it. False for anything else.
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

// The bytes of the element type whose mangled name starts at s[0] (the parameter of the copy lambda), 0 for a type not in the list.
// bool is left out on purpose: the kernel loads a bool through c10::load<bool>, which makes any non-zero byte a 1, so its copy is not a move
// of bytes.
inline uint32_t mangled_type_bytes(std::string_view s) {
  struct T {
    std::string_view name;
    uint32_t bytes;
  };
  static constexpr T types[] = {
      {"N3c104HalfEE_", 2}, {"N3c108BFloat16EE_", 2}, {"N3c107complexIfEEE_", 8}, {"N3c107complexIdEEE_", 16},
      {"fE_", 4}, {"dE_", 8}, {"lE_", 8}, {"iE_", 4}, {"sE_", 2}, {"aE_", 1}, {"hE_", 1}, {"tE_", 2}, {"jE_", 4}, {"mE_", 8},
  };
  for (const T& t : types)
    if (s.substr(0, t.name.size()) == t.name) return t.bytes;
  return 0;
}

// The family of a kernel, from its mangled name alone.
inline Family classify(std::string_view name) {
  Family f;
  // Round 25 (turbo_reduce.hpp): reduce_kernel of a float sum or a bool any/all.
  if (const turbo_reduce::Family r = turbo_reduce::classify(name); r.op != turbo_reduce::Op::None) {
    f.kind = Kind::Reduce, f.red = r;
    return f;
  }
  // Round 23 (first: the copy families below return at the first mismatch of their own prefix):
  //           _ZN2at6native27unrolled_elementwise_kernelIZZZNS0_23direct_copy_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE<a>_clEvENKUlvE<b>_clEvEUlfE_
  //           St5arrayIPcLm2EELi4E23TrivialOffsetCalculatorILi1EjESB_NS0_6memory12LoadWithCastILi1EEENSC_13StoreWithCastILi1EEEEEviT_T0_T2_T3_T4_T5_
  {
    constexpr std::string_view head = "_ZN2at6native27unrolled_elementwise_kernelIZZZNS0_23direct_copy_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE";
    constexpr std::string_view tail =
        "_clEvEUlfE_St5arrayIPcLm2EELi4E23TrivialOffsetCalculatorILi1EjESB_NS0_6memory12LoadWithCastILi1EEENSC_13StoreWithCastILi1EEEEEviT_T0_T2_T3_T4_T5_";
    if (name.substr(0, head.size()) == head && name.size() > head.size() + tail.size() && name.substr(name.size() - tail.size()) == tail) {
      // between them: <a>_clEvENKUlvE<b>
      const std::string_view mid = name.substr(head.size(), name.size() - head.size() - tail.size());
      const size_t k = mid.find("_clEvENKUlvE");
      const auto digits = [](std::string_view d) { return !d.empty() && d.size() <= 3 && d.find_first_not_of("0123456789") == std::string_view::npos; };
      if (k != std::string_view::npos && digits(mid.substr(0, k)) && digits(mid.substr(k + 12))) {
        f.kind = Kind::CastCopy, f.nt = 128, f.vt = 4;
        return f;
      }
    }
  }
  // Round 23: _ZN2at6native18elementwise_kernelILi128ELi<vt>EZNS0_22gpu_kernel_impl_nocastINS0_13BinaryFunctorI<T><T><T>NS0_15binary_internal10
  //           MulFunctorIfEEEEEEvRNS_18TensorIteratorBaseERKT_EUliE_EEviT1_ with T bfloat16 (N3c108BFloat16E, then S5_ S5_) or float (f f f).
  {
    constexpr std::string_view head = "_ZN2at6native18elementwise_kernelILi128ELi";
    constexpr std::string_view mid = "EZNS0_22gpu_kernel_impl_nocastINS0_13BinaryFunctorI";
    constexpr std::string_view tail = "NS0_15binary_internal10MulFunctorIfEEEEEEvRNS_18TensorIteratorBaseERKT_EUliE_EEviT1_";
    if (name.substr(0, head.size()) == head && name.size() > tail.size() && name.substr(name.size() - tail.size()) == tail) {
      size_t at = head.size() - 8;   // at "Li128E"
      uint32_t nt = 0, vt = 0;
      // parse_li leaves `at` past the E of Li<vt>E, which is also the first byte of `mid`
      if (parse_li(name, &at, &nt) && parse_li(name, &at, &vt) && nt == 128 && name.substr(at - 1, mid.size()) == mid &&
          at - 1 + mid.size() <= name.size() - tail.size()) {
        const std::string_view t = name.substr(at - 1 + mid.size(), name.size() - tail.size() - (at - 1 + mid.size()));
        Dt dt = Dt::None;
        if (t == "N3c108BFloat16ES5_S5_" && vt == 4) dt = Dt::BFloat16;
        else if (t == "fff" && vt == 2) dt = Dt::Float;
        if (dt != Dt::None) {
          f.kind = Kind::BinaryMul, f.nt = nt, f.vt = vt, f.dt = dt, f.es = dt_bytes(dt);
          return f;
        }
      }
    }
  }
  constexpr std::string_view dc = "_ZN2at6native18elementwise_kernelI";
  constexpr std::string_view ig = "_ZN2at6native24index_elementwise_kernelI";
  if (name.substr(0, dc.size()) == dc) {
    size_t at = dc.size();
    uint32_t nt = 0, vt = 0;
    if (!parse_li(name, &at, &nt) || !parse_li(name, &at, &vt)) return f;
    // ...ZNS0_22gpu_kernel_impl_nocastIZZZNS0_23direct_copy_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE<a>_clEvENKUlvE<b>_clEvEUl<T>E_EEv...EUliE_EEviT1_
    constexpr std::string_view head = "ZNS0_22gpu_kernel_impl_nocastIZZZNS0_23direct_copy_kernel_cudaERNS_18TensorIteratorBaseEENKUlv";
    constexpr std::string_view tail = "EUliE_EEviT1_";
    if (name.substr(at, head.size()) != head) return f;
    if (name.size() < tail.size() || name.substr(name.size() - tail.size()) != tail) return f;
    // The element type is the parameter of the innermost lambda: the text after the last "clEvEUl".
    constexpr std::string_view mark = "clEvEUl";
    const size_t m = name.rfind(mark);
    if (m == std::string_view::npos || m < at) return f;
    const uint32_t es = mangled_type_bytes(name.substr(m + mark.size()));
    if (!es || !nt || !vt || nt > 1024 || vt > 16) return f;
    f.kind = Kind::DirectCopy, f.nt = nt, f.vt = vt, f.es = es;
    return f;
  }
  // _ZN2at6native<n>_GLOBAL__N__<hash>_8_Shape_cu_<hash>30CatArrayBatchedCopy_vectorizedINS1_10OpaqueTypeILj<es>EEEjLi<Dims>ELi<batch>ELi1ELi<align>ELi<epv>EEEvPc...
  constexpr std::string_view cat = "30CatArrayBatchedCopy_vectorizedINS1_10OpaqueTypeILj";
  if (const size_t c = name.find(cat); c != std::string_view::npos && name.substr(0, 13) == "_ZN2at6native" && name.find("_Shape_cu_") < c) {
    size_t at = c + cat.size();
    uint64_t es = 0;
    size_t digits = 0;
    while (at < name.size() && name[at] >= '0' && name[at] <= '9' && digits < 3) es = es * 10 + static_cast<uint64_t>(name[at++] - '0'), ++digits;
    if (!digits || name.substr(at, 4) != "EEEj") return f;
    at += 4;
    uint32_t dims = 0, batch = 0, strides = 0, align = 0, epv = 0;
    if (!parse_li(name, &at, &dims) || !parse_li(name, &at, &batch) || !parse_li(name, &at, &strides) || !parse_li(name, &at, &align) || !parse_li(name, &at, &epv)) return f;
    if (name.substr(at, 5) != "EEvPc") return f;
    if (dims < 1 || dims > 4 || batch < 1 || batch > 1024 || strides != 1 || !(align == 8 || align == 16) || !es || uint64_t{epv} * es != align) return f;
    f.kind = Kind::CatVector, f.es = static_cast<uint32_t>(es), f.cat_dims = dims, f.cat_batch = batch, f.cat_align = align, f.cat_epv = epv;
    return f;
  }
  if (name.substr(0, ig.size()) == ig) {
    size_t at = ig.size();
    uint32_t nt = 0, vt = 0;
    if (!parse_li(name, &at, &nt) || !parse_li(name, &at, &vt)) return f;
    // ...ZNS0_16gpu_index_kernelIZNS0_17index_kernel_implINS0_10OpaqueTypeILi<es>EEEEEvRNS_18TensorIteratorBaseE...EUlPcPKclE_EEv...EUliE_EEvlT1_
    constexpr std::string_view head = "ZNS0_16gpu_index_kernelIZNS0_17index_kernel_implINS0_10OpaqueTypeI";
    constexpr std::string_view tail = "EUliE_EEvlT1_";
    if (name.substr(at, head.size()) != head) return f;
    at += head.size();
    uint32_t es = 0;
    if (!parse_li(name, &at, &es)) return f;
    if (name.size() < tail.size() || name.substr(name.size() - tail.size()) != tail) return f;
    if (name.find("EUlPcPKclE_", at) == std::string_view::npos) return f;
    if (!(es == 1 || es == 2 || es == 4 || es == 8 || es == 16) || !nt || !vt || nt > 1024 || vt > 16) return f;
    f.kind = Kind::IndexGather, f.nt = nt, f.vt = vt, f.es = es;
    return f;
  }
  return f;
}

// One admitted launch: out[i] = in[offset(i)] for i < n, the output contiguous from `dst`, `offset` the mixed-radix sum of the dimensions
// below (dimension 0 the fastest), plus, for an index gather, the offset the index tensors give.
struct Plan {
  Kind kind = Kind::None;
  uint32_t es = 0;
  uint64_t n = 0;          // elements
  uint64_t dst = 0;        // device address of out[0]
  uint64_t src = 0;        // device address the input offsets are from (the lowest byte the gather can read)
  uint64_t src_span = 0;   // bytes from `src` the gather can read
  int dims = 0;
  uint32_t size[kMaxDims] = {};
  uint32_t in_stride[kMaxDims] = {};
  // IndexGather only: the index tensors (int64 elements, read at one offset pattern, idx_stride, as the kernel reads them) and the indexed
  // dimensions of the input: element i is at src + (the mixed-radix offset) + sum over k of index_k * index_stride[k].
  int indices = 0;
  uint64_t index_ptr[kMaxDims] = {};
  int64_t index_size[kMaxDims] = {};
  int64_t index_stride[kMaxDims] = {};
  uint32_t idx_stride[kMaxDims] = {};   // the index tensors' byte stride per iterator dimension
  uint64_t idx_span = 0;                // bytes of each index tensor the launch can read
  // CatVector only: vector v of input y goes to dst + (slot - first_slot) * es, es being the bytes of a vector here. The vectors are kept
  // as runs (round 23): `len` vectors of input `input` from its vector `first` on go to consecutive slots from `slot` (relative to dst), and
  // the launch writes each slot of [first_slot, first_slot + n) exactly once.
  struct CatInput {
    uint64_t ptr = 0;
    uint64_t vectors = 0;
  };
  struct CatRun {
    uint64_t slot = 0, len = 0;
    uint32_t input = 0;
    uint64_t first = 0;
  };
  std::vector<CatInput> cat_inputs;
  std::vector<CatRun> cat_runs;
  // CastCopy and BinaryMul (round 23): the element types; BinaryMul's second input (src2, its byte strides in in2_stride, its span).
  Dt in_dt = Dt::None, out_dt = Dt::None;
  uint64_t src2 = 0, src2_span = 0;
  uint32_t in2_stride[kMaxDims] = {};
  turbo_reduce::Plan red;   // Reduce (round 25): n outputs of es bytes at dst, reading src_span bytes from src
};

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

// IntDivider<unsigned int> as PyTorch's constructor makes it for `divisor`: only then is its div() the quotient (for n < 2^31).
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

// The OffsetCalculator<nargs, uint32_t> at `a` (dims, sizes_[25], strides_[25][nargs]), checked: canonical dividers, the output (argument 0)
// contiguous in the iterator's order (so out offset = i * es), n elements inside the iterator's shape, no 32-bit wrap in any offset.
// Fills dims/size and strides[arg][dim]; returns the bytes of the calculator.
inline size_t read_offset_calc(const uint8_t* a, size_t len, int nargs, uint32_t es, uint64_t n, int* dims_out, uint32_t* size, uint32_t (*strides)[kMaxDims]) {
  const size_t bytes = 4 + size_t{kMaxDims} * 12 + size_t{kMaxDims} * static_cast<size_t>(nargs) * 4;
  if (len < bytes) return 0;
  const int32_t dims = static_cast<int32_t>(rd32(a));
  if (dims < 1 || dims > kMaxDims) return 0;
  uint64_t running = es;   // the stride a contiguous output has at this dimension
  uint64_t shape = 1;
  for (int d = 0; d < dims; ++d) {
    const uint8_t* s = a + 4 + 12 * d;
    const uint32_t divisor = rd32(s), m1 = rd32(s + 4), shift = rd32(s + 8);
    if (!divider_is_canonical(divisor, m1, shift)) return 0;
    size[d] = divisor;
    for (int g = 0; g < nargs; ++g) strides[g][d] = rd32(a + 4 + size_t{kMaxDims} * 12 + (static_cast<size_t>(d) * static_cast<size_t>(nargs) + static_cast<size_t>(g)) * 4);
    if (divisor > 1 && strides[0][d] != running) return 0;
    running *= divisor;
    shape *= divisor;
    if (running > 0xffffffffull) return 0;   // an output offset could wrap in 32 bits
  }
  if (n > shape) return 0;
  for (int g = 1; g < nargs; ++g) {
    uint64_t reach = 0;
    for (int d = 0; d < dims; ++d) reach += uint64_t{size[d] - 1} * strides[g][d];
    if (reach + 16 > 0xffffffffull) return 0;   // an input offset could wrap in 32 bits
  }
  *dims_out = dims;
  return bytes;
}

inline bool launch_shape_ok(const Family& f, const uint32_t grid[3], const uint32_t block[3], uint64_t n) {
  const uint64_t nv = uint64_t{f.nt} * f.vt;
  if (n < 1 || n > 0x7fffffffull) return false;   // the kernel's index is an int
  return block[0] == f.nt && block[1] == 1 && block[2] == 1 && grid[0] == (n + nv - 1) / nv && grid[1] == 1 && grid[2] == 1;
}

// Dimensions of size 1 dropped, and neighbours the input walks as one run merged, so the gather's inner run is as long as it can be.
inline void compact(Plan* p) {
  int k = 0;
  for (int d = 0; d < p->dims; ++d) {
    if (p->size[d] == 1) continue;
    if (k > 0 && p->kind == Kind::DirectCopy && uint64_t{p->in_stride[k - 1]} * p->size[k - 1] == p->in_stride[d] &&
        uint64_t{p->size[k - 1]} * p->size[d] <= 0x7fffffffull) {
      p->size[k - 1] *= p->size[d];
      continue;
    }
    p->size[k] = p->size[d], p->in_stride[k] = p->in_stride[d], p->idx_stride[k] = p->idx_stride[d];
    ++k;
  }
  if (k == 0) p->size[0] = 1, p->in_stride[0] = 0, p->idx_stride[0] = 0, k = 1;
  p->dims = k;
}

// elementwise_kernel<nt, vt, gpu_kernel_impl_nocast<copy lambda>::lambda>(int N, lambda): arguments {N (4 bytes), lambda}. The lambda is
// {OffsetCalculator<2> (504 bytes), char* data[2]}.
inline bool plan_direct_copy(const Family& f, const uint32_t grid[3], const uint32_t block[3], const std::vector<std::vector<uint8_t>>& args, Plan* p) {
  if (f.kind != Kind::DirectCopy || args.size() != 2 || args[0].size() != 4) return false;
  const int32_t n = static_cast<int32_t>(rd32(args[0].data()));
  if (n < 1 || !launch_shape_ok(f, grid, block, static_cast<uint64_t>(n))) return false;
  const std::vector<uint8_t>& a = args[1];
  uint32_t strides[2][kMaxDims];
  *p = Plan{};
  const size_t oc = read_offset_calc(a.data(), a.size(), 2, f.es, static_cast<uint64_t>(n), &p->dims, p->size, strides);
  if (!oc || a.size() < oc + 16) return false;
  p->kind = Kind::DirectCopy, p->es = f.es, p->n = static_cast<uint64_t>(n);
  p->dst = rd64(a.data() + oc), p->src = rd64(a.data() + oc + 8);
  p->src_span = f.es;
  for (int d = 0; d < p->dims; ++d) p->in_stride[d] = strides[1][d], p->src_span += uint64_t{p->size[d] - 1} * strides[1][d];
  const uint64_t out_bytes = p->n * f.es;
  if (p->dst + out_bytes < p->dst || p->src + p->src_span < p->src) return false;
  if (p->dst < p->src + p->src_span && p->src < p->dst + out_bytes) return false;   // the two overlap: the order of the stores would matter
  compact(p);
  return true;
}

// index_elementwise_kernel<nt, vt, gpu_index_kernel<...>::lambda>(int64_t N, lambda): arguments {N (8 bytes), lambda}. The lambda is
// {OffsetCalculator<3> (604 bytes: out, in, index; padded to 608), char* out, char* in, size_t num_indices, char* index_ptrs[25],
// int64_t sizes[25], int64_t strides[25]}: for element i, every index tensor is read at the index offset of i, checked against its size
// (the kernel asserts; a launch with an index out of range is left to the simulator, see compute()), wrapped if negative, and the element
// is read from in + (the input offset of i) + sum(index * stride).
inline constexpr size_t kIndexOut = 608, kIndexIn = 616, kIndexCount = 624, kIndexPtrs = 632, kIndexSizes = 832, kIndexStrides = 1032, kIndexBytes = 1232;

inline bool plan_index_gather(const Family& f, const uint32_t grid[3], const uint32_t block[3], const std::vector<std::vector<uint8_t>>& args, Plan* p) {
  if (f.kind != Kind::IndexGather || args.size() != 2 || args[0].size() != 8) return false;
  const uint64_t n = rd64(args[0].data());
  if (!launch_shape_ok(f, grid, block, n)) return false;
  const std::vector<uint8_t>& a = args[1];
  if (a.size() < kIndexBytes) return false;
  uint32_t strides[3][kMaxDims];
  *p = Plan{};
  if (!read_offset_calc(a.data(), a.size(), 3, f.es, n, &p->dims, p->size, strides)) return false;
  p->kind = Kind::IndexGather, p->es = f.es, p->n = n;
  p->dst = rd64(a.data() + kIndexOut), p->src = rd64(a.data() + kIndexIn);
  const uint64_t count = rd64(a.data() + kIndexCount);
  if (count < 1 || count > kMaxDims) return false;
  p->indices = static_cast<int>(count);
  uint64_t reach = 0;   // the furthest input byte offset an element can start at
  p->idx_span = 8;
  for (int d = 0; d < p->dims; ++d) {
    p->in_stride[d] = strides[1][d], p->idx_stride[d] = strides[2][d];
    reach += uint64_t{p->size[d] - 1} * strides[1][d];
    p->idx_span += uint64_t{p->size[d] - 1} * strides[2][d];
  }
  const uint64_t out_bytes = n * f.es;
  if (p->dst + out_bytes < p->dst) return false;
  const auto overlaps_out = [&](uint64_t lo, uint64_t len) { return lo + len < lo || (p->dst < lo + len && lo < p->dst + out_bytes); };
  for (int k = 0; k < p->indices; ++k) {
    p->index_ptr[k] = rd64(a.data() + kIndexPtrs + 8 * static_cast<size_t>(k));
    p->index_size[k] = static_cast<int64_t>(rd64(a.data() + kIndexSizes + 8 * static_cast<size_t>(k)));
    p->index_stride[k] = static_cast<int64_t>(rd64(a.data() + kIndexStrides + 8 * static_cast<size_t>(k)));
    if (p->index_size[k] < 1 || p->index_size[k] > 0x7fffffffll || p->index_stride[k] < 0 || p->index_stride[k] > 0x7fffffffll) return false;
    reach += static_cast<uint64_t>(p->index_size[k] - 1) * static_cast<uint64_t>(p->index_stride[k]);
    if (reach > (1ull << 40)) return false;
    if (overlaps_out(p->index_ptr[k], p->idx_span)) return false;   // the kernel would read indices it had written
  }
  p->src_span = reach + f.es;
  if (overlaps_out(p->src, p->src_span)) return false;
  compact(p);
  return true;
}

// CatArrayBatchedCopy_vectorized: arguments {char* output, CatArrInputTensorMetadata<T, unsigned, batch, 1> (input[batch], offset[batch],
// dimSize[batch], nElements[batch], isContiguous[batch], one TensorSizeStride), TensorSizeStride<unsigned, 4> os, int concatDim, unsigned
// trailingSize}. Block (x, y) works on input y; its threads share the input's vectors by a grid-stride loop, so every vector of every input
// is moved once whatever the grid's x. All of the kernel's index arithmetic is unsigned 32-bit and is repeated here as it is. The launch is
// admitted when the vectors' destinations are one run of slots, each written once (then no order of the stores matters), every pointer is
// aligned to a vector, and no input overlaps the output.
inline bool plan_cat_vector(const Family& f, const uint32_t grid[3], const uint32_t block[3], const std::vector<std::vector<uint8_t>>& args, Plan* p) {
  if (f.kind != Kind::CatVector || args.size() != 5 || args[0].size() != 8 || args[2].size() != 32 || args[3].size() != 4 || args[4].size() != 4) return false;
  const size_t n = f.cat_batch;
  const size_t meta = (8 * n + 12 * n + n + 3) / 4 * 4 + 32;
  if (args[1].size() != (meta + 7) / 8 * 8) return false;
  if (grid[0] < 1 || grid[1] < 1 || grid[1] > n || grid[2] != 1 || block[0] < 1 || block[1] != 1 || block[2] != 1) return false;
  const uint8_t* in = args[1].data();
  const uint8_t* os = args[2].data();
  const uint32_t concat = rd32(args[3].data()), trailing = rd32(args[4].data());
  const uint32_t align = f.cat_align, epv = f.cat_epv;
  *p = Plan{};
  p->kind = Kind::CatVector, p->es = align;
  const uint64_t output = rd64(args[0].data());
  if (output % align) return false;
  uint64_t lo = ~0ull, hi = 0, total = 0;
  for (uint32_t y = 0; y < grid[1]; ++y) {
    const uint64_t ptr = rd64(in + 8 * y);
    const uint32_t vectors = rd32(in + 8 * n + 8 * n + 4 * y) / epv;
    const uint32_t offset = static_cast<uint32_t>(rd32(in + 8 * n + 4 * y) * trailing) / epv;
    const uint32_t dim_size = static_cast<uint32_t>(rd32(in + 8 * n + 4 * n + 4 * y) * trailing) / epv;
    if (vectors > 0x7fffffffu / align) return false;   // tid += stride could wrap; a byte offset could leave 32 bits
    if (vectors && ptr % align) return false;
    total += vectors;
    if (total > (1u << 26)) return false;
    p->cat_inputs.push_back({ptr, vectors});
    // CatArrIndexToOffset<unsigned, Dims>::compute(os.tensorSize, os.tensorStride, dimSize, concatDim, tid), in unsigned 32-bit arithmetic as
    // the kernel has it. Round 23: worked out once a run instead of once a vector. Along the innermost dimension (Dims - 1, or the only one)
    // tid + 1 is the next slot when that dimension's stride is 1, so the slots of a row of it are one run; a launch whose offsets could
    // leave 32 bits (where the kernel's arithmetic would wrap) is left to the simulator, so 64-bit sums here are the kernel's.
    if (!vectors) continue;   // no thread of this input's blocks does anything: the kernel divides by nothing
    const uint32_t last = f.cat_dims - 1;
    const uint32_t row = last >= 1 ? (last == concat ? dim_size : rd32(os + 4 * last)) : 0xffffffffu;   // the innermost size (none: one row)
    const uint32_t row_stride = rd32(os + 16 + 4 * last);
    if (!row) return false;   // the kernel would divide by zero
    uint64_t reach = 0;   // the largest e any tid of this input can give, in 64 bits
    {
      uint64_t lin = vectors ? vectors - 1 : 0;
      for (uint32_t i = f.cat_dims - 1; i >= 1; --i) {
        const uint32_t cur = i == concat ? dim_size : rd32(os + 4 * i);
        if (!cur) return false;
        reach += uint64_t{std::min<uint64_t>(cur - 1, lin)} * rd32(os + 16 + 4 * i);
        lin /= cur;
      }
      reach += lin * rd32(os + 16);
    }
    if (uint64_t{offset} + reach > 0xffffffffull) return false;
    for (uint64_t tid = 0; tid < vectors;) {
      uint64_t e = 0, linear = tid;
      for (uint32_t i = f.cat_dims - 1; i >= 1; --i) {
        const uint32_t cur = i == concat ? dim_size : rd32(os + 4 * i);
        const uint64_t next = linear / cur;
        e += (linear - uint64_t{cur} * next) * rd32(os + 16 + 4 * i);
        linear = next;
      }
      e += linear * rd32(os + 16);
      uint64_t len = 1;
      if (row_stride == 1) len = std::min<uint64_t>(vectors - tid, row == 0xffffffffu ? vectors - tid : row - tid % row);
      const uint64_t slot = uint64_t{offset} + e;   // output + (int64)offset * alignment + (int64)e * alignment, in vectors
      if (!p->cat_runs.empty() && p->cat_runs.back().input == y && p->cat_runs.back().slot + p->cat_runs.back().len == slot)
        p->cat_runs.back().len += len;   // this run follows the last one: one copy
      else
        p->cat_runs.push_back({slot, len, y, tid});
      if (p->cat_runs.size() > (1u << 24)) return false;
      lo = std::min(lo, slot), hi = std::max(hi, slot + len - 1);
      tid += len;
    }
  }
  if (!total || hi - lo + 1 != total) return false;
  // Every slot of [lo, hi] written once: the runs, in slot order, must tile it with no gap and no overlap.
  {
    thread_local std::vector<std::pair<uint64_t, uint64_t>> order;
    order.clear();
    for (Plan::CatRun& r : p->cat_runs) r.slot -= lo, order.push_back({r.slot, r.len});
    std::sort(order.begin(), order.end());
    uint64_t at = 0;
    for (const auto& [slot, len] : order) {
      if (slot != at) return false;   // two vectors for one place (or a gap, which the hull check makes impossible with no overlap)
      at += len;
    }
    if (at != total) return false;
  }
  p->n = total;
  p->dst = output + lo * align;
  const uint64_t out_bytes = total * align;
  if (p->dst < output || p->dst + out_bytes < p->dst) return false;
  for (const Plan::CatInput& c : p->cat_inputs) {
    const uint64_t len = c.vectors * align;
    if (c.ptr + len < c.ptr || (len && p->dst < c.ptr + len && c.ptr < p->dst + out_bytes)) return false;
  }
  return true;
}

// Round 23. unrolled_elementwise_kernel<copy lambda (float), array<char*, 2>, 4, TrivialOffsetCalculator<1> x 2, LoadWithCast<1>,
// StoreWithCast<1>>(int N, lambda f, array data, inp_calc, out_calc, loader, storer): seven arguments, {N}, {f (empty)}, {data[0] = out,
// data[1] = in}, {}, {}, {ScalarType dtypes[1], uint32_t element_sizes[1]} for the input, the same for the output. Element i is read at
// in + i * in_size and written at out + i * out_size; grid (N + 511) / 512 of 128 threads (thread_work_size 4).
inline bool plan_cast_copy(const Family& f, const uint32_t grid[3], const uint32_t block[3], const std::vector<std::vector<uint8_t>>& args, Plan* p) {
  if (f.kind != Kind::CastCopy || args.size() != 7 || args[0].size() != 4 || args[2].size() != 16 || args[5].size() != 8 || args[6].size() != 8) return false;
  const int32_t n = static_cast<int32_t>(rd32(args[0].data()));
  if (n < 1 || !launch_shape_ok(f, grid, block, static_cast<uint64_t>(n))) return false;
  const Dt in = static_cast<Dt>(args[5][0]), out = static_cast<Dt>(args[6][0]);
  if (!(in == Dt::BFloat16 || in == Dt::Half || in == Dt::Float || ((in == Dt::Long || in == Dt::Int) && out == Dt::Float)) || !(out == Dt::Float || out == Dt::BFloat16))
    return false;   // round 25: int64 and int32 to float too (position ids made float: static_cast, rounded to nearest)
  if (rd32(args[5].data() + 4) != dt_bytes(in) || rd32(args[6].data() + 4) != dt_bytes(out)) return false;
  *p = Plan{};
  p->kind = Kind::CastCopy, p->in_dt = in, p->out_dt = out, p->es = dt_bytes(out), p->n = static_cast<uint64_t>(n);
  p->dst = rd64(args[2].data()), p->src = rd64(args[2].data() + 8);
  p->src_span = p->n * dt_bytes(in);
  const uint64_t out_bytes = p->n * p->es;
  if (p->dst + out_bytes < p->dst || p->src + p->src_span < p->src) return false;
  if (p->dst < p->src + p->src_span && p->src < p->dst + out_bytes) return false;   // in place or overlapping: left to the simulator
  return true;
}

// Round 23. elementwise_kernel<128, vt, gpu_kernel_impl_nocast<BinaryFunctor<T, T, T, MulFunctor<float>>>::lambda>(int N, lambda): the
// lambda is {OffsetCalculator<3> (604 bytes, padded to 608), char* data[3] (out, a, b), the functor (empty)}.
inline constexpr size_t kBinData = 608;
inline bool plan_binary_mul(const Family& f, const uint32_t grid[3], const uint32_t block[3], const std::vector<std::vector<uint8_t>>& args, Plan* p) {
  if (f.kind != Kind::BinaryMul || args.size() != 2 || args[0].size() != 4) return false;
  const int32_t n = static_cast<int32_t>(rd32(args[0].data()));
  if (n < 1 || !launch_shape_ok(f, grid, block, static_cast<uint64_t>(n))) return false;
  const std::vector<uint8_t>& a = args[1];
  if (a.size() < kBinData + 24) return false;
  uint32_t strides[3][kMaxDims];
  *p = Plan{};
  if (!read_offset_calc(a.data(), a.size(), 3, f.es, static_cast<uint64_t>(n), &p->dims, p->size, strides)) return false;
  p->kind = Kind::BinaryMul, p->es = f.es, p->n = static_cast<uint64_t>(n), p->in_dt = p->out_dt = f.dt;
  p->dst = rd64(a.data() + kBinData), p->src = rd64(a.data() + kBinData + 8), p->src2 = rd64(a.data() + kBinData + 16);
  p->src_span = p->src2_span = f.es;
  for (int d = 0; d < p->dims; ++d) {
    p->in_stride[d] = strides[1][d], p->in2_stride[d] = strides[2][d];
    p->src_span += uint64_t{p->size[d] - 1} * strides[1][d], p->src2_span += uint64_t{p->size[d] - 1} * strides[2][d];
  }
  const uint64_t out_bytes = p->n * f.es;
  if (p->dst + out_bytes < p->dst || p->src + p->src_span < p->src || p->src2 + p->src2_span < p->src2) return false;
  if ((p->dst < p->src + p->src_span && p->src < p->dst + out_bytes) || (p->dst < p->src2 + p->src2_span && p->src2 < p->dst + out_bytes)) return false;
  return true;
}

// Round 25: reduce_kernel (turbo_reduce.hpp). Its output is num_outputs contiguous elements at dst0.
inline bool plan_reduce(const Family& f, const uint32_t grid[3], const uint32_t block[3], const std::vector<std::vector<uint8_t>>& args, Plan* p) {
  if (f.kind != Kind::Reduce) return false;
  *p = Plan{};
  if (!turbo_reduce::plan(f.red, grid, block, args, &p->red)) return false;
  p->kind = Kind::Reduce, p->es = p->red.out_es, p->n = static_cast<uint64_t>(p->red.cfg.num_outputs);
  p->dst = p->red.dst, p->src = p->red.src, p->src_span = p->red.in_span;
  return true;
}

// The arithmetic of the two (round 23), as PyTorch's device code does it: a 16-bit float widened exactly, the product of two floats rounded
// to nearest even (no flush of subnormals: PyTorch's kernels are built without it), a float narrowed to bfloat16 to nearest even
// (__float2bfloat16). NaN never reaches these: compute() declines it first.
inline float f32_of_bits(uint32_t b) {
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}
inline uint32_t bits_of_f32(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  return b;
}
inline float half_to_f32(uint16_t h) {   // exact
  const uint32_t sign = uint32_t{h & 0x8000u} << 16, e = (h >> 10) & 0x1f, m = h & 0x3ffu;
  if (e == 0x1f) return f32_of_bits(sign | 0x7f800000u | (m << 13));
  if (e) return f32_of_bits(sign | ((e + 112) << 23) | (m << 13));
  if (!m) return f32_of_bits(sign);
  return (sign ? -1.0f : 1.0f) * static_cast<float>(m) * 0x1p-24f;   // a subnormal half: m * 2^-24, exact in float
}
inline uint16_t f32_to_bf16_rne(uint32_t b) { return static_cast<uint16_t>((b + 0x7fffu + ((b >> 16) & 1u)) >> 16); }
inline bool is_nan_bits(uint32_t b) { return (b & 0x7fffffffu) > 0x7f800000u; }
inline float load_dt(Dt d, const uint8_t* p) {
  if (d == Dt::Long) {   // round 25: cvt.rn.f32.s64 (the host's conversion rounds by MXCSR, set to nearest by HostFpScope)
    int64_t v;
    std::memcpy(&v, p, 8);
    return static_cast<float>(v);
  }
  if (d == Dt::Int) {
    int32_t v;
    std::memcpy(&v, p, 4);
    return static_cast<float>(v);
  }
  if (d == Dt::Float) {
    float f;
    std::memcpy(&f, p, 4);
    return f;
  }
  uint16_t h;
  std::memcpy(&h, p, 2);
  return d == Dt::BFloat16 ? f32_of_bits(uint32_t{h} << 16) : half_to_f32(h);
}
// False on a NaN.
inline bool store_dt(Dt d, float v, uint8_t* p) {
  const uint32_t b = bits_of_f32(v);
  if (is_nan_bits(b)) return false;
  if (d == Dt::Float) {
    std::memcpy(p, &b, 4);
    return true;
  }
  const uint16_t h = f32_to_bf16_rne(b);
  std::memcpy(p, &h, 2);
  return true;
}
// The host's floating-point environment for the arithmetic: round to nearest, no flush to zero, no denormals-are-zero (x86's MXCSR); put
// back after.
struct HostFpScope {
#if defined(__x86_64__) || defined(__i386__)
  unsigned saved;
  HostFpScope() {
    __asm__ volatile("stmxcsr %0" : "=m"(saved));
    unsigned want = (saved & ~0x8040u & ~0x6000u) | 0x1f80u;   // FTZ (bit 15), DAZ (bit 6) and rounding (bits 13-14) cleared; exceptions masked
    __asm__ volatile("ldmxcsr %0" : : "m"(want));
  }
  ~HostFpScope() { __asm__ volatile("ldmxcsr %0" : : "m"(saved)); }
#endif
};

// The gather of a DirectCopy plan: n elements to `out` (n * es bytes) from `src` (src_span bytes, the bytes at Plan::src).
inline void gather(const Plan& p, const uint8_t* src, uint8_t* out) {
  const uint32_t es = p.es;
  const uint64_t n0 = p.size[0];
  const uint64_t st0 = p.in_stride[0];
  uint32_t c[kMaxDims] = {};
  uint64_t off = 0;
  for (uint64_t done = 0; done < p.n;) {
    const uint64_t run = std::min<uint64_t>(n0, p.n - done);
    const uint8_t* s = src + off;
    uint8_t* o = out + done * es;
    if (st0 == es) {
      std::memcpy(o, s, run * es);
    } else {
      switch (es) {
        case 1: for (uint64_t j = 0; j < run; ++j) o[j] = s[j * st0]; break;
        case 2: for (uint64_t j = 0; j < run; ++j) std::memcpy(o + 2 * j, s + j * st0, 2); break;
        case 4: for (uint64_t j = 0; j < run; ++j) std::memcpy(o + 4 * j, s + j * st0, 4); break;
        case 8: for (uint64_t j = 0; j < run; ++j) std::memcpy(o + 8 * j, s + j * st0, 8); break;
        default: for (uint64_t j = 0; j < run; ++j) std::memcpy(o + es * j, s + j * st0, es); break;
      }
    }
    done += run;
    for (int d = 1; d < p.dims; ++d) {
      if (++c[d] < p.size[d]) {
        off += p.in_stride[d];
        break;
      }
      off -= uint64_t{p.size[d] - 1} * p.in_stride[d];
      c[d] = 0;
    }
  }
}

// Round 25 (docs/qwen4-qgen.md): the broadcast multiply run by run along dimension 0, with loops the compiler vectorizes for the shapes
// generate()'s linear attention has ([1, 32, 128, 128] times [1, 32, 128, 1], [1, 32, 1, 1] or an outer product): both sides contiguous,
// or one of them one value. The arithmetic is the same float product rounded to nearest (and, for bfloat16, the same narrowing) as
// load_dt/store_dt; a vector multiply rounds each lane as the scalar one does. A NaN anywhere declines the launch, as before.
inline float mul_ld(bool bf, const uint8_t* p) {
  if (bf) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return f32_of_bits(uint32_t{h} << 16);
  }
  float f;
  std::memcpy(&f, p, 4);
  return f;
}
template <bool Bf>
inline uint32_t mul_run(const uint8_t* a, uint32_t sa, const uint8_t* b, uint32_t sb, uint8_t* o, uint64_t len) {
  constexpr uint32_t es = Bf ? 2 : 4;
  uint32_t nan = 0;
  const auto put = [&](uint64_t j, float prod) {
    const uint32_t pb = bits_of_f32(prod);
    nan |= static_cast<uint32_t>((pb & 0x7fffffffu) > 0x7f800000u);
    if constexpr (Bf) {
      const uint16_t h = f32_to_bf16_rne(pb);
      std::memcpy(o + 2 * j, &h, 2);
    } else {
      std::memcpy(o + 4 * j, &pb, 4);
    }
  };
  if (sa == es && sb == es) {
    for (uint64_t j = 0; j < len; ++j) put(j, mul_ld(Bf, a + es * j) * mul_ld(Bf, b + es * j));
  } else if (sa == es && sb == 0) {
    const float y = mul_ld(Bf, b);
    for (uint64_t j = 0; j < len; ++j) put(j, mul_ld(Bf, a + es * j) * y);
  } else if (sa == 0 && sb == es) {
    const float x = mul_ld(Bf, a);
    for (uint64_t j = 0; j < len; ++j) put(j, x * mul_ld(Bf, b + es * j));
  } else {
    for (uint64_t j = 0; j < len; ++j) put(j, mul_ld(Bf, a + uint64_t{sa} * j) * mul_ld(Bf, b + uint64_t{sb} * j));
  }
  return nan;
}
template <bool Bf>
inline bool mul_runs(const Plan& p, const uint8_t* sa, const uint8_t* sb, uint8_t* out) {
  const uint64_t n0 = p.size[0];
  uint32_t c[kMaxDims] = {};
  uint64_t oa = 0, ob = 0;
  uint32_t nan = 0;
  for (uint64_t done = 0; done < p.n;) {
    const uint64_t run = std::min<uint64_t>(n0, p.n - done);
    nan |= mul_run<Bf>(sa + oa, p.in_stride[0], sb + ob, p.in2_stride[0], out + done * p.es, run);
    if (nan) return false;
    done += run;
    for (int d = 1; d < p.dims; ++d) {
      if (++c[d] < p.size[d]) {
        oa += p.in_stride[d], ob += p.in2_stride[d];
        break;
      }
      oa -= uint64_t{p.size[d] - 1} * p.in_stride[d], ob -= uint64_t{p.size[d] - 1} * p.in2_stride[d];
      c[d] = 0;
    }
  }
  return true;
}

// ---- the runtime's side: device memory, the per-kernel record, the switches ------------------------------------------------------------

struct Stats {
  uint64_t taken = 0, bytes = 0, verified = 0, declined_plan = 0, declined_memory = 0;
  bool bad = false;
};

struct Entry {
  Family family;
  const void* module = nullptr;   // the module the verified launches belonged to
  uint64_t verified = 0;
  Stats st;
};

struct State {
  std::mutex mu;
  std::map<std::string, Entry, std::less<>> kernels;
  bool on = true, trace = false;
  int trace_level = 0;   // round 25: 2 also prints each launch a plan declines (the kernel, grid, block and the arguments' first bytes; 3: all bytes)
  uint64_t verify = 2;   // launches of a kernel that are simulated and compared before the host result is trusted; ~0 = every launch
  State() {
    if (const char* e = std::getenv("VGPU_TURBO_COPY"); e && e[0] == '0') on = false;
    // A counters run is a profile of the kernels: they all run.
    if (const char* e = std::getenv("VGPU_COUNTERS"); e && e[0] && e[0] != '0') on = false;
    if (const char* e = std::getenv("VGPU_COUNTERS_FILE"); e && e[0]) on = false;
    if (const char* e = std::getenv("VGPU_TURBO_COPY_TRACE"); e && e[0] && e[0] != '0') trace = true, trace_level = e[0] == '2' || e[0] == '3' ? e[0] - '0' : 1;
    if (const char* e = std::getenv("VGPU_TURBO_COPY_VERIFY"); e && e[0]) verify = std::strcmp(e, "all") == 0 ? ~0ull : std::strtoull(e, nullptr, 10);
  }
  ~State() {
    if (!trace) return;
    for (const auto& [name, e] : kernels) {
      if (e.family.kind == Kind::None) continue;
      std::fprintf(stderr, "[vgpu] turbo_copy: %s taken=%llu bytes=%llu verified=%llu declined_plan=%llu declined_memory=%llu%s  %.160s\n",
                   e.family.kind == Kind::DirectCopy ? "copy" : e.family.kind == Kind::IndexGather ? "index" : e.family.kind == Kind::CatVector ? "cat" : e.family.kind == Kind::CastCopy ? "castcopy" : e.family.kind == Kind::Reduce ? "reduce" : "mul", static_cast<unsigned long long>(e.st.taken), static_cast<unsigned long long>(e.st.bytes),
                   static_cast<unsigned long long>(e.st.verified), static_cast<unsigned long long>(e.st.declined_plan),
                   static_cast<unsigned long long>(e.st.declined_memory), e.st.bad ? " OFF(mismatch)" : "", name.c_str());
    }
  }
};
inline State& state() {
  static State s;
  return s;
}

// The bytes of [addr, addr + len) for a reader, as view_run gives them: in place when the range is one real piece, else assembled in `tmp`.
// Null when view_run declines (the caller then leaves the launch to the simulator).
inline const uint8_t* view_bytes(const MemoryManager& mem, uint64_t addr, uint64_t len, std::vector<uint8_t>& tmp) {
  thread_local std::vector<MemoryManager::ViewPiece> pieces;
  if (!mem.view_run(addr, len, &pieces)) return nullptr;
  if (pieces.size() == 1 && pieces[0].host) return pieces[0].host;
  tmp.resize(len);
  uint64_t at = 0;
  for (const MemoryManager::ViewPiece& v : pieces) {
    if (v.host) std::memcpy(tmp.data() + at, v.host, v.len);
    else std::memset(tmp.data() + at, v.fill, v.len);
    at += v.len;
  }
  return tmp.data();
}

inline constexpr uint64_t kMaxSpan = 1ull << 30;   // a launch that writes or reads a longer range than this is left to the simulator

// view_run's pieces of a range, read an element at a time (an index gather reads a few elements of a table: the table is not copied).
struct PieceReader {
  const std::vector<MemoryManager::ViewPiece>* pieces = nullptr;
  uint64_t first = 0;   // the bytes of piece 0; every later piece but the last is a whole chunk
  void get(uint64_t at, uint32_t bytes, uint8_t* out) const {
    while (bytes) {
      const size_t i = at < first ? 0 : 1 + static_cast<size_t>((at - first) / kChunkSize);
      const uint64_t in = at < first ? at : (at - first) % kChunkSize;
      const MemoryManager::ViewPiece& v = (*pieces)[i];
      const uint32_t take = static_cast<uint32_t>(std::min<uint64_t>(bytes, v.len - in));
      if (v.host) std::memcpy(out, v.host + in, take);
      else std::memset(out, v.fill, take);
      out += take, at += take, bytes -= take;
    }
  }
};

// A CatVector plan's runs, input by input: put(slot, source bytes, byte count) for each. False when view_run declines an input (nothing put
// for it or after it).
template <class Put>
inline bool cat_runs(const Plan& p, const MemoryManager& mem, Put&& put) {
  thread_local std::vector<uint8_t> src_tmp;
  size_t at = 0;
  for (uint32_t y = 0; y < p.cat_inputs.size(); ++y) {
    const Plan::CatInput& c = p.cat_inputs[y];
    if (!c.vectors) continue;
    const uint8_t* src = view_bytes(mem, c.ptr, c.vectors * p.es, src_tmp);
    if (!src) return false;
    for (; at < p.cat_runs.size() && p.cat_runs[at].input == y; ++at) {
      const Plan::CatRun& r = p.cat_runs[at];
      put(r.slot, src + r.first * p.es, r.len * p.es);
    }
  }
  return true;
}

// What the launch would leave in its output, in `out` (n * es bytes). False where device memory does not let the host path answer for the
// simulator: a range view_run declines (a fault armed, a host mapping, a trial, not one ordinary allocation), or an index out of its bounds
// (the kernel asserts there).
inline bool compute(const Plan& p, const MemoryManager& mem, std::vector<uint8_t>& out) {
  thread_local std::vector<uint8_t> src_tmp;
  thread_local std::vector<MemoryManager::ViewPiece> pieces;
  const uint64_t out_bytes = p.n * p.es;
  if (out_bytes > kMaxSpan) return false;
  if (!mem.view_run(p.dst, out_bytes, &pieces)) return false;   // the stores would all land in one ordinary allocation, no fault armed
  if (p.kind == Kind::DirectCopy) {
    if (p.src_span > kMaxSpan) return false;
    const uint8_t* src = view_bytes(mem, p.src, p.src_span, src_tmp);
    if (!src) return false;
    out.resize(out_bytes);
    gather(p, src, out.data());
    return true;
  }
  if (p.kind == Kind::CatVector) {
    out.resize(out_bytes);
    return cat_runs(p, mem, [&](uint64_t slot, const uint8_t* src, uint64_t bytes) { std::memcpy(out.data() + slot * p.es, src, bytes); });
  }
  if (p.kind == Kind::CastCopy) {
    if (p.src_span > kMaxSpan) return false;
    const uint8_t* src = view_bytes(mem, p.src, p.src_span, src_tmp);
    if (!src) return false;
    out.resize(out_bytes);
    const HostFpScope fp;
    const uint32_t ies = dt_bytes(p.in_dt);
    for (uint64_t i = 0; i < p.n; ++i)
      if (!store_dt(p.out_dt, load_dt(p.in_dt, src + i * ies), out.data() + i * p.es)) return false;
    return true;
  }
  if (p.kind == Kind::BinaryMul) {
    thread_local std::vector<uint8_t> src2_tmp;
    if (p.src_span > kMaxSpan || p.src2_span > kMaxSpan) return false;
    const uint8_t* sa = view_bytes(mem, p.src, p.src_span, src_tmp);
    if (!sa) return false;
    const uint8_t* sb = view_bytes(mem, p.src2, p.src2_span, src2_tmp);
    if (!sb) return false;
    out.resize(out_bytes);
    const HostFpScope fp;
    return p.in_dt == Dt::BFloat16 ? mul_runs<true>(p, sa, sb, out.data()) : mul_runs<false>(p, sa, sb, out.data());
  }
  if (p.kind == Kind::Reduce) {   // round 25 (turbo_reduce.hpp)
    if (p.src_span > kMaxSpan) return false;
    const uint8_t* src = view_bytes(mem, p.src, p.src_span, src_tmp);
    if (!src) return false;
    out.resize(out_bytes);
    const HostFpScope fp;
    return p.red.fam.op == turbo_reduce::Op::SumF32 ? turbo_reduce::compute_sum(p.red, src, out.data()) : turbo_reduce::compute_bool(p.red, src, out.data());
  }
  if (p.kind == Kind::IndexGather) {
    thread_local std::vector<std::vector<uint8_t>> idx_tmp;
    if (p.idx_span > kMaxSpan) return false;
    if (idx_tmp.size() < static_cast<size_t>(p.indices)) idx_tmp.resize(static_cast<size_t>(p.indices));
    const uint8_t* idx[kMaxDims];
    for (int k = 0; k < p.indices; ++k)
      if (!(idx[k] = view_bytes(mem, p.index_ptr[k], p.idx_span, idx_tmp[static_cast<size_t>(k)]))) return false;
    if (!mem.view_run(p.src, p.src_span, &pieces) || pieces.empty()) return false;
    const PieceReader in{&pieces, pieces[0].len};
    out.resize(out_bytes);
    uint32_t c[kMaxDims] = {};
    uint64_t in_off = 0, idx_off = 0;
    for (uint64_t i = 0; i < p.n; ++i) {
      uint64_t offset = in_off;
      for (int k = 0; k < p.indices; ++k) {
        int64_t index;
        std::memcpy(&index, idx[k] + idx_off, 8);
        if (index < -p.index_size[k] || index >= p.index_size[k]) return false;
        if (index < 0) index += p.index_size[k];
        offset += static_cast<uint64_t>(index) * static_cast<uint64_t>(p.index_stride[k]);
      }
      in.get(offset, p.es, out.data() + i * p.es);
      for (int d = 0; d < p.dims; ++d) {
        if (++c[d] < p.size[d]) {
          in_off += p.in_stride[d], idx_off += p.idx_stride[d];
          break;
        }
        in_off -= uint64_t{p.size[d] - 1} * p.in_stride[d], idx_off -= uint64_t{p.size[d] - 1} * p.idx_stride[d];
        c[d] = 0;
      }
    }
    return true;
  }
  return false;
}

enum class Outcome : uint8_t { No, Host, Verify };

// Called before a launch is simulated (turbo only). Host: the launch is one run() can do (the caller makes the launch checks the simulator
// would make, then calls run()). Verify: simulate the launch, then call check() with the same plan. No: simulate.
inline Outcome consider(const std::string& name, const void* module, const uint32_t grid[3], const uint32_t block[3],
                        const std::vector<std::vector<uint8_t>>& args, Plan* plan) {
  State& s = state();
  if (!s.on) return Outcome::No;
  Family fam;
  bool verify = false;
  std::lock_guard<std::mutex> g(s.mu);
  auto it = s.kernels.find(name);
  if (it == s.kernels.end()) it = s.kernels.emplace(name, Entry{classify(name), module, 0, {}}).first;
  Entry& e = it->second;
  if (e.family.kind == Kind::None || e.st.bad) return Outcome::No;
  if (e.module != module) e.module = module, e.verified = 0;   // another module's kernel of this name: verified again
  fam = e.family;
  verify = e.verified < s.verify;
  bool ok = false;
  if (fam.kind == Kind::DirectCopy) ok = plan_direct_copy(fam, grid, block, args, plan);
  else if (fam.kind == Kind::IndexGather) ok = plan_index_gather(fam, grid, block, args, plan);
  else if (fam.kind == Kind::CatVector) ok = plan_cat_vector(fam, grid, block, args, plan);
  else if (fam.kind == Kind::CastCopy) ok = plan_cast_copy(fam, grid, block, args, plan);
  else if (fam.kind == Kind::BinaryMul) ok = plan_binary_mul(fam, grid, block, args, plan);
  else if (fam.kind == Kind::Reduce) ok = plan_reduce(fam, grid, block, args, plan);
  if (!ok) {
    ++e.st.declined_plan;
    if (s.trace_level >= 2) {
      std::string head;
      for (size_t i = 0; i < args.size() && i < 8; ++i) {
        char b[48];
        const std::vector<uint8_t>& a = args[i];
        std::snprintf(b, sizeof b, " a%zu[%zu]=", i, a.size());
        head += b;
        for (size_t k = 0; k < a.size() && (k < 16 || s.trace_level >= 3); ++k) std::snprintf(b, sizeof b, "%02x", a[k]), head += b;
      }
      std::fprintf(stderr, "[vgpu] turbo_copy: declined grid=%u,%u,%u block=%u,%u,%u%s  %.120s\n", grid[0], grid[1], grid[2], block[0], block[1], block[2], head.c_str(),
                   name.c_str());
    }
    return Outcome::No;
  }
  return verify ? Outcome::Verify : Outcome::Host;
}

// The launch of a plan consider() answered Host for. True: device memory holds the launch's result. False: nothing was written, simulate.
inline bool run(const std::string& name, const Plan& plan, MemoryManager& mem) {
  State& s = state();
  thread_local std::vector<uint8_t> out;
  bool ok = false;
  if (plan.kind == Kind::CatVector) {
    // Round 23 (docs/qwen4-ops.md): straight from each input's bytes to the output, run by run, with no staging buffer: a cat of a model's
    // expert weights at load moves hundreds of MB a launch. The inputs do not overlap the output (plan_cat_vector), so reading an input
    // after part of the output is written reads what the kernel reads. Every input is viewed first, so a declined view writes nothing.
    thread_local std::vector<MemoryManager::ViewPiece> pieces;
    ok = plan.n * plan.es <= kMaxSpan && mem.view_run(plan.dst, plan.n * plan.es, &pieces);
    for (const Plan::CatInput& c : plan.cat_inputs)
      if (ok && c.vectors && !mem.view_run(c.ptr, c.vectors * plan.es, &pieces)) ok = false;
    if (ok) ok = cat_runs(plan, mem, [&](uint64_t slot, const uint8_t* src, uint64_t bytes) { mem.write(plan.dst + slot * plan.es, src, bytes); });
    std::lock_guard<std::mutex> g(s.mu);
    Stats& st = s.kernels.find(name)->second.st;
    if (ok) ++st.taken, st.bytes += plan.n * plan.es;
    else ++st.declined_memory;
    return ok;
  }
  ok = compute(plan, mem, out);
  if (ok) mem.write(plan.dst, out.data(), out.size());
  std::lock_guard<std::mutex> g(s.mu);
  Stats& st = s.kernels.find(name)->second.st;
  if (ok) ++st.taken, st.bytes += out.size();
  else ++st.declined_memory;
  return ok;
}

// After the simulator ran a launch consider() answered Verify for: the host result against what the simulator wrote.
inline void check(const std::string& name, const Plan& plan, const MemoryManager& mem) {
  State& s = state();
  thread_local std::vector<uint8_t> want, got;
  if (!compute(plan, mem, want)) return;   // not a launch the host path would have taken: it proves nothing either way
  got.resize(want.size());
  try {
    mem.read(plan.dst, got.data(), got.size());
  } catch (...) {
    return;
  }
  const bool same = std::memcmp(want.data(), got.data(), want.size()) == 0;
  std::lock_guard<std::mutex> g(s.mu);
  Entry& e = s.kernels.find(name)->second;
  if (same) {
    ++e.verified, ++e.st.verified;
    return;
  }
  if (!e.st.bad)
    std::fprintf(stderr, "[vgpu] turbo_copy: the host result of %s differs from the simulator's; the kernel is simulated from here on (please report this)\n",
                 name.c_str());
  e.st.bad = true;
}

}  // namespace vgpu::turbo_copy
