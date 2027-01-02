// CPU turbo, patch 0033 (docs/ergo-ri.md): PyTorch's pure copy kernels as host memory operations (include/vgpu/runtime/turbo_copy.hpp).
// No nvcc, no driver. The kernels' meaning is written out here from PyTorch's source (Loops.cuh elementwise_kernel, IndexKernel.cu
// index_elementwise_kernel and gpu_index_kernel, OffsetCalculator.cuh, IntegerDivider.cuh) and run thread by thread over a MemoryManager;
// the host path must leave the same bytes, or decline. What the test cannot say is that the machine code in a PyTorch wheel is that source:
// that is what the first launches of every kernel check at run time (turbo_copy::check, exercised here with a wrong "simulator" result) and
// what scripts/r17/ri_prove.sh checks on every launch of mini-Ergo.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "vgpu/memory.hpp"
#include "vgpu/runtime/turbo_copy.hpp"
#include "vgpu/runtime/turbo_reduce.hpp"
#include "vtest.hpp"

using namespace vgpu;
namespace tc = vgpu::turbo_copy;

namespace {
// The switches are read once, by the first call: no verification launches in this test (check() is called by hand), counters unset.
const int g_env = (setenv("VGPU_TURBO_COPY_VERIFY", "0", 1), unsetenv("VGPU_COUNTERS"), unsetenv("VGPU_COUNTERS_FILE"), unsetenv("VGPU_TURBO_COPY"), 0);

// Names as PyTorch 2.14.1+cu130 has them (from a mini-Ergo run), and the same templates with other element types.
const std::string kCopyHalf =
    "_ZN2at6native18elementwise_kernelILi128ELi4EZNS0_22gpu_kernel_impl_nocastIZZZNS0_23direct_copy_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE1_clEvENKUlvE8_clEvEUlN3c104HalfEE_EEvS4_RKT_EUliE_EEviT1_";
std::string copy_name(const char* type, int vt, int tag = 5) {
  return "_ZN2at6native18elementwise_kernelILi128ELi" + std::to_string(vt) +
         "EZNS0_22gpu_kernel_impl_nocastIZZZNS0_23direct_copy_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE1_clEvENKUlvE" + std::to_string(tag) + "_clEvEUl" + type +
         "E_EEvS4_RKT_EUliE_EEviT1_";
}
std::string index_name(int es) {
  return "_ZN2at6native24index_elementwise_kernelILi128ELi4EZNS0_16gpu_index_kernelIZNS0_17index_kernel_implINS0_10OpaqueTypeILi" + std::to_string(es) +
         "EEEEEvRNS_18TensorIteratorBaseEN3c108ArrayRefIlEESA_EUlPcPKclE_EEvS7_SA_SA_RKT_bEUliE_EEvlT1_";
}

// IntegerDivider.cuh, IntDivider<unsigned int>.
struct IntDiv {
  uint32_t divisor, m1, shift;
  explicit IntDiv(uint32_t d) : divisor(d) {
    for (shift = 0; shift < 32; shift++)
      if ((1U << shift) >= divisor) break;
    const uint64_t one = 1;
    const uint64_t magic = ((one << 32) * ((one << shift) - divisor)) / divisor + 1;
    m1 = static_cast<uint32_t>(magic);
  }
};
uint32_t ref_div(uint32_t divisor_m1, uint32_t shift, uint32_t n) {
  const uint32_t t = static_cast<uint32_t>((uint64_t{n} * divisor_m1) >> 32);   // __umulhi
  return (t + n) >> shift;
}

// An OffsetCalculator<nargs, uint32_t> as bytes: dims, sizes_[25], strides_[25][nargs]; the entries past dims are noise, as on a stack.
std::vector<uint8_t> offset_calc(std::mt19937_64& rng, int nargs, const std::vector<uint32_t>& sizes, const std::vector<std::vector<uint32_t>>& strides) {
  std::vector<uint8_t> a(4 + 25 * 12 + 25 * static_cast<size_t>(nargs) * 4);
  for (auto& b : a) b = static_cast<uint8_t>(rng());
  const int32_t dims = static_cast<int32_t>(sizes.size());
  std::memcpy(a.data(), &dims, 4);
  for (size_t d = 0; d < sizes.size(); ++d) {
    const IntDiv v(sizes[d]);
    std::memcpy(a.data() + 4 + 12 * d, &v, 12);
    for (int g = 0; g < nargs; ++g) std::memcpy(a.data() + 304 + (d * static_cast<size_t>(nargs) + static_cast<size_t>(g)) * 4, &strides[static_cast<size_t>(g)][d], 4);
  }
  return a;
}
// OffsetCalculator::get.
void ref_offsets(const uint8_t* a, int nargs, uint32_t linear, uint32_t* offsets) {
  for (int g = 0; g < nargs; ++g) offsets[g] = 0;
  const int32_t dims = static_cast<int32_t>(tc::rd32(a));
  for (int dim = 0; dim < 25; ++dim) {
    if (dim == dims) break;
    const uint32_t divisor = tc::rd32(a + 4 + 12 * dim), m1 = tc::rd32(a + 8 + 12 * dim), shift = tc::rd32(a + 12 + 12 * dim);
    const uint32_t q = ref_div(m1, shift, linear), mod = linear - q * divisor;
    linear = q;
    for (int g = 0; g < nargs; ++g) offsets[g] += mod * tc::rd32(a + 304 + (static_cast<size_t>(dim) * static_cast<size_t>(nargs) + static_cast<size_t>(g)) * 4);
  }
}
// Loops.cuh elementwise_kernel / IndexKernel.cu index_elementwise_kernel: which idx each thread of each block hands to f.
template <class F>
void ref_threads(int64_t n, uint32_t nt, uint32_t vt, uint32_t grid, F f) {
  for (uint32_t b = 0; b < grid; ++b)
    for (uint32_t tid = 0; tid < nt; ++tid) {
      int64_t idx = int64_t{nt} * vt * b + tid;
      for (uint32_t i = 0; i < vt; ++i)
        if (idx < n) {
          f(static_cast<int>(idx));
          idx += nt;
        }
    }
}

struct Launch {
  uint32_t grid[3], block[3];
  std::vector<std::vector<uint8_t>> args;
};
Launch shape(uint64_t n, uint32_t vt) { return {{static_cast<uint32_t>((n + 128 * vt - 1) / (128 * vt)), 1, 1}, {128, 1, 1}, {}}; }

// The copy lambda of gpu_kernel_impl_nocast: {offset_calc, data[0] (out), data[1] (in)}.
Launch copy_launch(std::mt19937_64& rng, uint32_t vt, const std::vector<uint32_t>& sizes, const std::vector<uint32_t>& out_strides, const std::vector<uint32_t>& in_strides,
                   uint64_t out, uint64_t in, int32_t n) {
  Launch L = shape(static_cast<uint64_t>(n), vt);
  std::vector<uint8_t> a = offset_calc(rng, 2, sizes, {out_strides, in_strides});
  a.resize(536);
  for (size_t i = 504; i < 536; ++i) a[i] = static_cast<uint8_t>(rng());
  std::memcpy(a.data() + 504, &out, 8);
  std::memcpy(a.data() + 512, &in, 8);
  std::vector<uint8_t> nb(4);
  std::memcpy(nb.data(), &n, 4);
  L.args = {nb, a};
  return L;
}
void ref_copy(MemoryManager& mm, const Launch& L, uint32_t vt, uint32_t es) {
  const uint8_t* a = L.args[1].data();
  const uint64_t out = tc::rd64(a + 504), in = tc::rd64(a + 512);
  ref_threads(static_cast<int32_t>(tc::rd32(L.args[0].data())), 128, vt, L.grid[0], [&](int idx) {
    uint32_t off[2];
    ref_offsets(a, 2, static_cast<uint32_t>(idx), off);
    uint8_t v[16];
    mm.read(in + off[1], v, es);
    mm.write(out + off[0], v, es);
  });
}

// The lambda of gpu_index_kernel: {offset_calc<3>, out, in, num_indices, index_ptrs[25], sizes[25], strides[25]}.
Launch index_launch(std::mt19937_64& rng, const std::vector<uint32_t>& sizes, const std::vector<std::vector<uint32_t>>& strides, uint64_t out, uint64_t in,
                    const std::vector<uint64_t>& index_ptrs, const std::vector<int64_t>& isz, const std::vector<int64_t>& istr, int64_t n) {
  Launch L = shape(static_cast<uint64_t>(n), 4);
  std::vector<uint8_t> a = offset_calc(rng, 3, sizes, strides);
  a.resize(1240, 0);
  const uint64_t count = index_ptrs.size();
  std::memcpy(a.data() + 608, &out, 8);
  std::memcpy(a.data() + 616, &in, 8);
  std::memcpy(a.data() + 624, &count, 8);
  for (size_t k = 0; k < index_ptrs.size(); ++k) {
    std::memcpy(a.data() + 632 + 8 * k, &index_ptrs[k], 8);
    std::memcpy(a.data() + 832 + 8 * k, &isz[k], 8);
    std::memcpy(a.data() + 1032 + 8 * k, &istr[k], 8);
  }
  std::vector<uint8_t> nb(8);
  std::memcpy(nb.data(), &n, 8);
  L.args = {nb, a};
  return L;
}
// False when the kernel's assert would fire.
bool ref_index(MemoryManager& mm, const Launch& L, uint32_t es) {
  const uint8_t* a = L.args[1].data();
  const uint64_t out = tc::rd64(a + 608), in = tc::rd64(a + 616), count = tc::rd64(a + 624);
  bool ok = true;
  ref_threads(static_cast<int64_t>(tc::rd64(L.args[0].data())), 128, 4, L.grid[0], [&](int idx) {
    uint32_t off[3];
    ref_offsets(a, 3, static_cast<uint32_t>(idx), off);
    int64_t offset = 0;
    for (uint64_t i = 0; i < count; ++i) {
      int64_t index;
      mm.read(tc::rd64(a + 632 + 8 * i) + off[2], &index, 8);
      const int64_t size = static_cast<int64_t>(tc::rd64(a + 832 + 8 * i));
      if (!(-size <= index && index < size)) {
        ok = false;
        return;
      }
      if (index < 0) index += size;
      offset += index * static_cast<int64_t>(tc::rd64(a + 1032 + 8 * i));
    }
    uint8_t v[16];
    mm.read(in + off[1] + static_cast<uint64_t>(offset), v, es);
    mm.write(out + off[0], v, es);
  });
  return ok;
}

// Shape.cu CatArrayBatchedCopy_vectorized<OpaqueType<es>, unsigned, Dims, 128, 1, align, epv>, every thread of every block.
std::string cat_name(uint32_t es, uint32_t dims, uint32_t align) {
  return "_ZN2at6native40_GLOBAL__N__f1f992fe_8_Shape_cu_49f7391c30CatArrayBatchedCopy_vectorizedINS1_10OpaqueTypeILj" + std::to_string(es) + "EEEjLi" +
         std::to_string(dims) + "ELi128ELi1ELi" + std::to_string(align) + "ELi" + std::to_string(align / es) +
         "EEEvPcNS1_25CatArrInputTensorMetadataIT_T0_XT2_EXT3_EEENS1_16TensorSizeStrideIS8_Lj4EEEiS8_";
}
uint32_t ref_cat_offset(const uint32_t* size, const uint32_t* stride, uint32_t dim_size, uint32_t concat, uint32_t linear, int dims) {
  uint32_t offset = 0;
  for (int i = dims - 1; i >= 1; --i) {
    const uint32_t cur = static_cast<uint32_t>(i) == concat ? dim_size : size[i];
    const uint32_t next = linear / cur;
    offset += (linear - cur * next) * stride[i];
    linear = next;
  }
  return offset + linear * stride[0];
}
void ref_cat(MemoryManager& mm, const Launch& L, int dims, uint32_t align, uint32_t epv) {
  const uint64_t output = tc::rd64(L.args[0].data());
  const uint8_t* in = L.args[1].data();
  uint32_t os[8];
  std::memcpy(os, L.args[2].data(), 32);
  const uint32_t concat = tc::rd32(L.args[3].data()), trailing = tc::rd32(L.args[4].data());
  for (uint32_t by = 0; by < L.grid[1]; ++by)
    for (uint32_t bx = 0; bx < L.grid[0]; ++bx)
      for (uint32_t t = 0; t < L.block[0]; ++t) {
        uint32_t tid = bx * L.block[0] + t;
        const uint32_t n = tc::rd32(in + 16 * 128 + 4 * by) / epv;
        if (tid >= n) continue;
        const uint64_t data = tc::rd64(in + 8 * by);
        const uint32_t offset = tc::rd32(in + 8 * 128 + 4 * by) * trailing / epv;
        const uint32_t dim_size = tc::rd32(in + 12 * 128 + 4 * by) * trailing / epv;
        const int64_t data_offset = static_cast<int64_t>(offset) * align;
        const uint32_t stride = L.grid[0] * L.block[0];
        while (tid < n) {
          const int64_t element = static_cast<int64_t>(ref_cat_offset(os, os + 4, dim_size, concat, tid, dims)) * align;
          uint8_t v[16];
          mm.read(data + uint64_t{align} * tid, v, align);
          mm.write(output + static_cast<uint64_t>(data_offset + element), v, align);
          tid += stride;
        }
      }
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

// The host path on a launch: Host and run() true, and the output is what the reference leaves.
enum class Took { Declined, Same, Differs };
Took host_copy(MemoryManager& mm, const std::string& name, const Launch& L, uint32_t vt, uint32_t es, uint64_t out, uint64_t out_bytes) {
  tc::Plan plan;
  const std::vector<uint8_t> before = bytes_at(mm, out, out_bytes);
  if (tc::consider(name, &mm, L.grid, L.block, L.args, &plan) != tc::Outcome::Host) return Took::Declined;
  if (!tc::run(name, plan, mm)) return bytes_at(mm, out, out_bytes) == before ? Took::Declined : Took::Differs;
  const std::vector<uint8_t> host = bytes_at(mm, out, out_bytes);
  mm.write(out, before.data(), out_bytes);
  ref_copy(mm, L, vt, es);
  return bytes_at(mm, out, out_bytes) == host ? Took::Same : Took::Differs;
}
}  // namespace

VTEST(kernels_are_taken_by_name_and_only_the_copy_templates) {
  tc::Family f = tc::classify(kCopyHalf);
  VCHECK(f.kind == tc::Kind::DirectCopy && f.nt == 128 && f.vt == 4 && f.es == 2);
  struct T { const char* type; uint32_t es; };
  for (const T t : {T{"f", 4}, T{"d", 8}, T{"l", 8}, T{"i", 4}, T{"s", 2}, T{"a", 1}, T{"h", 1}, T{"N3c108BFloat16E", 2}, T{"N3c107complexIfEE", 8}, T{"N3c107complexIdEE", 16}}) {
    f = tc::classify(copy_name(t.type, t.es >= 4 ? 2 : 4));
    VCHECK(f.kind == tc::Kind::DirectCopy && f.es == t.es && f.vt == (t.es >= 4 ? 2u : 4u));
  }
  for (int es : {1, 2, 4, 8, 16}) {
    f = tc::classify(index_name(es));
    VCHECK(f.kind == tc::Kind::IndexGather && f.es == static_cast<uint32_t>(es) && f.nt == 128 && f.vt == 4);
  }
  // The bool copy is not a move of bytes (c10::load<bool> makes any non-zero byte a 1): not taken.
  VCHECK(tc::classify(copy_name("b", 4)).kind == tc::Kind::None);
  // Kernels of the same templates that compute, cast, or store through an index: never taken.
  // (the casting copy, unrolled_elementwise_kernel<direct_copy lambda, ..., LoadWithCast, StoreWithCast>, was in this list until round 23:
  // it is not a pure copy, and since round 23 it is the CastCopy family, tested below)
  for (const char* no : {
           "_ZN2at6native18elementwise_kernelILi128ELi4EZNS0_22gpu_kernel_impl_nocastINS0_13BinaryFunctorIN3c104HalfES5_S5_NS0_15binary_internal10MulFunctorIfEEEEEEvRNS_18TensorIteratorBaseERKT_EUliE_EEviT1_",
           "_ZN2at6native18elementwise_kernelILi128ELi4EZNS0_22gpu_kernel_impl_nocastIZZZNS0_44_GLOBAL__N__b23ef953_11_Indexing_cu_89862edb18masked_fill_kernelERNS_14TensorIteratorERKN3c106ScalarEENKUlvE_clEvENKUlvE9_clEvEUlNS6_4HalfEbE_EEvRNS_18TensorIteratorBaseERKT_EUliE_EEviT1_",
           "_ZN2at6native29vectorized_elementwise_kernelILi4EZNS0_24float16_copy_kernel_cudaERNS_18TensorIteratorBaseEEUlfE_St5arrayIPcLm2EELb0EEEviT0_T1_",
           "_ZN2at6native18elementwise_kernelILi128ELi4EZNS0_15gpu_kernel_implIZZZNS0_23direct_copy_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE1_clEvENKUlvE8_clEvEUlN3c104HalfEE_EEvS4_RKT_EUliE_EEviT1_",
           "_ZN2at6native18elementwise_kernelILi128ELi4EZNS0_22gpu_kernel_impl_nocastIZZZNS0_21neg_conj_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE1_clEvENKUlvE8_clEvEUlN3c104HalfEE_EEvS4_RKT_EUliE_EEviT1_",
           "_ZN2at6native18elementwise_kernelILi128ELi4EZNS0_22gpu_kernel_impl_nocastIZZZNS0_23direct_copy_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE1_clEvENKUlvE8_clEvEUlN3c104HalfES5_E_EEvS4_RKT_EUliE_EEviT1_",
           "_ZN2at6native24index_elementwise_kernelILi128ELi4EZNS0_16gpu_index_kernelIZNS0_21index_put_kernel_implINS0_10OpaqueTypeILi2EEEEEvRNS_18TensorIteratorBaseEN3c108ArrayRefIlEESA_EUlPcPKclE_EEvS7_SA_SA_RKT_bEUliE_EEvlT1_",
           "_ZN2at6native34_scatter_gather_elementwise_kernelILi128ELi8EZNS0_36_cuda_scatter_gather_internal_kernelILb0ENS0_10OpaqueTypeILi4EEElEclINS0_12TensorAssignEEEvRNS_14TensorIteratorElllRKT_EUliE_EEviT1_",
           "", "_ZN2at6native18elementwise_kernelI", "copy"})
    VCHECK(tc::classify(no).kind == tc::Kind::None);
}

VTEST(the_copy_kernel_on_the_host_leaves_the_bytes_the_kernel_leaves) {
  std::mt19937_64 rng(0x33);
  MemoryManager mm{1ull << 28};
  const uint64_t kStore = 5 * kChunkSize;
  const uint64_t store = mm.alloc(kStore), out = mm.alloc(1 << 20);
  randomize(mm, rng, store, kStore);
  const uint8_t pat = 0xA7;
  mm.fill(store + kChunkSize, &pat, 1, kChunkSize);   // one uniform chunk in the source: pieces that are not real
  int taken = 0;
  for (int iter = 0; iter < 1500; ++iter) {
    static const struct { const char* type; uint32_t es; } kTypes[] = {{"N3c104HalfE", 2}, {"f", 4}, {"l", 8}, {"h", 1}, {"N3c107complexIdEE", 16}};
    const auto& t = kTypes[rng() % 5];
    const uint32_t es = t.es, vt = es >= 4 ? 2 : 4;
    // A view of the stored tensor: a shape, each dimension with a stride of its own (a permutation, a step, an expanded dimension of stride 0).
    const size_t nd = 1 + rng() % 5;
    std::vector<uint32_t> sizes(nd), in_strides(nd), out_strides(nd);
    uint64_t numel = 1, reach = 0, running = es;
    for (size_t d = 0; d < nd; ++d) {
      sizes[d] = 1 + static_cast<uint32_t>(rng() % (iter % 7 == 0 ? 40 : 9));
      numel *= sizes[d];
    }
    std::vector<size_t> order(nd);
    for (size_t d = 0; d < nd; ++d) order[d] = d;
    std::shuffle(order.begin(), order.end(), rng);
    uint64_t next = es;
    for (size_t d : order) {
      const uint32_t kind = static_cast<uint32_t>(rng() % 8);
      in_strides[d] = kind == 0 ? 0 : static_cast<uint32_t>(next * (kind == 1 ? 3 : 1));
      if (in_strides[d]) next = uint64_t{in_strides[d]} * sizes[d];
      reach += uint64_t{sizes[d] - 1} * in_strides[d];
    }
    for (size_t d = 0; d < nd; ++d) out_strides[d] = static_cast<uint32_t>(running), running *= sizes[d];
    if (reach + es > kStore - 64 || numel * es > (1 << 20)) continue;
    const uint64_t in = store + es * (rng() % ((kStore - reach - es) / es + 1));
    const Launch L = copy_launch(rng, vt, sizes, out_strides, in_strides, out, in, static_cast<int32_t>(numel));
    VCHECK(host_copy(mm, copy_name(t.type, static_cast<int>(vt)), L, vt, es, out, numel * es) == Took::Same);
    ++taken;
  }
  VCHECK(taken > 1000);
  // The shape the first measurement was made on: repeat_interleave(4) of a [2, 64, 64] half cache (TensorIterator's order: 64, 64, 4, 2).
  const Launch ri = copy_launch(rng, 4, {64, 64, 4, 2}, {2, 128, 8192, 32768}, {2, 256, 0, 128}, out, store, 32768);
  VCHECK(host_copy(mm, kCopyHalf, ri, 4, 2, out, 65536) == Took::Same);
}

VTEST(launches_the_closed_form_does_not_cover_are_left_to_the_simulator) {
  std::mt19937_64 rng(0x34);
  MemoryManager mm{1ull << 26};
  const uint64_t store = mm.alloc(1 << 16), out = mm.alloc(1 << 16);
  randomize(mm, rng, store, 1 << 16);
  const std::vector<uint32_t> sizes = {8, 6, 5}, os = {2, 16, 96}, is = {2, 0, 16};
  const auto declined = [&](Launch L) { return host_copy(mm, kCopyHalf, L, 4, 2, out, 480) == Took::Declined; };
  const Launch good = copy_launch(rng, 4, sizes, os, is, out, store, 240);
  VCHECK(host_copy(mm, kCopyHalf, good, 4, 2, out, 480) == Took::Same);
  Launch L = good;
  L.grid[0] = 2;   // more blocks than the elements need
  VCHECK(declined(L));
  L = good, L.grid[1] = 2;
  VCHECK(declined(L));
  L = good, L.block[0] = 64;
  VCHECK(declined(L));
  L = good, L.block[1] = 2;
  VCHECK(declined(L));
  VCHECK(declined(copy_launch(rng, 4, sizes, os, is, out, store, 241)));        // more elements than the shape
  VCHECK(declined(copy_launch(rng, 4, sizes, os, is, out, store, 0)));
  VCHECK(declined(copy_launch(rng, 4, sizes, os, is, out, store, -5)));
  VCHECK(declined(copy_launch(rng, 4, sizes, {2, 32, 192}, is, out, store, 240)));   // an output that is not contiguous
  VCHECK(declined(copy_launch(rng, 4, sizes, {4, 32, 192}, is, out, store, 240)));
  VCHECK(declined(copy_launch(rng, 4, sizes, os, is, out, out + 64, 240)));          // the input overlaps the output
  VCHECK(declined(copy_launch(rng, 4, sizes, os, is, store + 16, store, 240)));
  VCHECK(declined(copy_launch(rng, 4, sizes, os, {2, 0, 0x40000000}, out, store, 240)));   // an input offset that would wrap in 32 bits
  VCHECK(declined(copy_launch(rng, 4, sizes, os, is, out + (1 << 16) - 100, store, 240)));   // the output runs off its allocation
  VCHECK(declined(copy_launch(rng, 4, sizes, os, is, out, store + (1 << 16) - 40, 240)));    // the input does
  VCHECK(declined(copy_launch(rng, 4, sizes, os, is, 0x10, store, 240)));                    // not device memory
  // The calculator itself: a dimension count outside 1..25, a divider that is not the one PyTorch makes for its divisor.
  for (int32_t dims : {0, -1, 26}) {
    L = good;
    std::memcpy(L.args[1].data(), &dims, 4);
    VCHECK(declined(L));
  }
  for (size_t field : {size_t{8}, size_t{12}}) {   // m1 and shift of dimension 0
    L = good;
    L.args[1][field] ^= 1;
    VCHECK(declined(L));
  }
  L = good;
  std::memset(L.args[1].data() + 4, 0, 4);   // a divisor of 0
  VCHECK(declined(L));
  L = good, L.args[1].resize(510);   // a lambda too short to hold the pointers
  VCHECK(declined(L));
  L = good, L.args[0].resize(8);
  VCHECK(declined(L));
  L = good, L.args.push_back({});
  VCHECK(declined(L));
  // A copy that is fewer elements than its shape (the last block is cut): still the kernel's bytes.
  VCHECK(host_copy(mm, kCopyHalf, copy_launch(rng, 4, {8, 6, 5}, os, is, out, store, 239), 4, 2, out, 480) == Took::Same);
  // Dimensions of size 1 carry any stride.
  VCHECK(host_copy(mm, kCopyHalf, copy_launch(rng, 4, {8, 1, 6, 1, 5}, {2, 77, 16, 0, 96}, {2, 12345, 0, 999, 16}, out, store, 240), 4, 2, out, 480) == Took::Same);
}

VTEST(the_index_gather_on_the_host_leaves_the_bytes_the_kernel_leaves_and_declines_an_index_out_of_range) {
  std::mt19937_64 rng(0x35);
  MemoryManager mm{1ull << 28};
  const uint64_t kTable = 4 * kChunkSize;
  const uint64_t table = mm.alloc(kTable), idx0 = mm.alloc(1 << 16), idx1 = mm.alloc(1 << 16), out = mm.alloc(1 << 20);
  randomize(mm, rng, table, kChunkSize + 4096);   // the rest of the table is a uniform chunk and untouched chunks
  const uint8_t pat = 0x3C;
  mm.fill(table + 2 * kChunkSize, &pat, 1, kChunkSize);
  int same = 0, asserted = 0;
  for (int iter = 0; iter < 600; ++iter) {
    const uint32_t es = 1u << (rng() % 5);
    const std::string name = index_name(static_cast<int>(es));
    const bool two = iter % 2;
    const int64_t n = 1 + static_cast<int64_t>(rng() % 700);
    Launch L;
    uint64_t out_bytes;
    int64_t rows, cols;
    if (two) {
      // t[i0, i1] of a [rows, cols] table: one iterator dimension (the n index pairs).
      rows = 1 + static_cast<int64_t>(rng() % 300), cols = 1 + static_cast<int64_t>(rng() % 50);
      if (static_cast<uint64_t>(rows * cols) * es > kTable) continue;
      L = index_launch(rng, {static_cast<uint32_t>(n)}, {{es}, {0}, {8}}, out, table, {idx0, idx1}, {rows, cols}, {cols * es, es}, n);
      out_bytes = static_cast<uint64_t>(n) * es;
    } else {
      // t[i0] of a [rows, cols] table, whole rows: iterator dimensions (cols, n).
      rows = 1 + static_cast<int64_t>(rng() % 300), cols = 1 + static_cast<int64_t>(rng() % 20);
      if (static_cast<uint64_t>(rows * cols) * es > kTable) continue;
      L = index_launch(rng, {static_cast<uint32_t>(cols), static_cast<uint32_t>(n)}, {{es, static_cast<uint32_t>(cols * es)}, {es, 0}, {0, 8}}, out, table, {idx0}, {rows},
                       {cols * es}, n * cols);
      out_bytes = static_cast<uint64_t>(n * cols) * es;
    }
    const bool bad = iter % 9 == 0;
    std::vector<int64_t> i0(static_cast<size_t>(n)), i1(static_cast<size_t>(n));
    for (int64_t j = 0; j < n; ++j) {
      i0[static_cast<size_t>(j)] = static_cast<int64_t>(rng() % static_cast<uint64_t>(2 * rows)) - rows;   // negative indices count from the end
      i1[static_cast<size_t>(j)] = static_cast<int64_t>(rng() % static_cast<uint64_t>(2 * cols)) - cols;
    }
    if (bad) i0[static_cast<size_t>(rng() % static_cast<uint64_t>(n))] = rng() % 2 ? rows : -rows - 1;
    mm.write(idx0, i0.data(), static_cast<uint64_t>(n) * 8);
    mm.write(idx1, i1.data(), static_cast<uint64_t>(n) * 8);
    randomize(mm, rng, out, out_bytes);
    const std::vector<uint8_t> before = bytes_at(mm, out, out_bytes);
    tc::Plan plan;
    VCHECK(tc::consider(name, &mm, L.grid, L.block, L.args, &plan) == tc::Outcome::Host);
    const bool ran = tc::run(name, plan, mm);
    const std::vector<uint8_t> host = bytes_at(mm, out, out_bytes);
    mm.write(out, before.data(), out_bytes);
    const bool ref_ok = ref_index(mm, L, es);
    VCHECK(ref_ok == !bad);
    VCHECK(ran == ref_ok);
    if (ran) {
      VCHECK(host == bytes_at(mm, out, out_bytes));
      ++same;
    } else {
      VCHECK(host == before);   // declined: nothing written
      ++asserted;
    }
  }
  VCHECK(same > 300 && asserted > 30);
  // Declined plans: a stride below zero, a size of zero, more index tensors than dimensions can be, an index tensor the output overlaps.
  const std::string name = index_name(2);
  const auto planned = [&](const Launch& L) {
    tc::Plan plan;
    return tc::consider(name, &mm, L.grid, L.block, L.args, &plan) == tc::Outcome::Host;
  };
  VCHECK(planned(index_launch(rng, {10}, {{2}, {0}, {8}}, out, table, {idx0}, {5}, {2}, 10)));
  VCHECK(!planned(index_launch(rng, {10}, {{2}, {0}, {8}}, out, table, {idx0}, {5}, {-2}, 10)));
  VCHECK(!planned(index_launch(rng, {10}, {{2}, {0}, {8}}, out, table, {idx0}, {0}, {2}, 10)));
  VCHECK(!planned(index_launch(rng, {10}, {{2}, {0}, {8}}, out, table, {}, {}, {}, 10)));
  VCHECK(!planned(index_launch(rng, {10}, {{2}, {0}, {8}}, out, table, {out + 8}, {5}, {2}, 10)));
  VCHECK(!planned(index_launch(rng, {10}, {{2}, {0}, {8}}, out, out + 4, {idx0}, {5}, {2}, 10)));
  VCHECK(!planned(index_launch(rng, {10}, {{4}, {0}, {8}}, out, table, {idx0}, {5}, {2}, 10)));   // output not contiguous
}

VTEST(the_vectorized_cat_on_the_host_leaves_the_bytes_the_kernel_leaves) {
  std::mt19937_64 rng(0x37);
  MemoryManager mm{1ull << 28};
  const uint64_t pool = mm.alloc(4 << 20), out = mm.alloc(4 << 20);
  randomize(mm, rng, pool, 4 << 20);
  int same = 0, declined = 0;
  for (int iter = 0; iter < 400; ++iter) {
    const uint32_t es = 1u << (rng() % 4), align = es == 8 || rng() % 2 ? 16 : 8, epv = align / es;
    // torch.cat of k tensors along dimension d of an nd-dimensional output, as Shape.cu's parallel_cat sets the launch up when every pointer
    // and every input's bytes are multiples of the vector.
    const int nd = 1 + static_cast<int>(rng() % 4), d = static_cast<int>(rng() % static_cast<uint64_t>(nd));
    uint32_t shape[4] = {1, 1, 1, 1};
    for (int i = 0; i < nd; ++i) shape[i] = 1 + static_cast<uint32_t>(rng() % 6);
    uint32_t trailing = 1;
    for (int i = d + 1; i < nd; ++i) trailing *= shape[i];
    // make the bytes of one step along d a multiple of the vector
    if (d + 1 < nd) {
      trailing /= shape[nd - 1];
      shape[nd - 1] = epv * (1 + static_cast<uint32_t>(rng() % 3));
      trailing *= shape[nd - 1];
    }
    const uint32_t k = 1 + static_cast<uint32_t>(rng() % 5);
    std::vector<uint32_t> part(k);
    uint32_t along = 0;
    for (auto& c : part) c = (d + 1 < nd ? 1 : epv) * (iter % 11 == 0 && &c != &part[0] ? 0 : 1 + static_cast<uint32_t>(rng() % 4)), along += c;
    shape[d] = along;
    uint32_t stride[4], numel = 1, outer = 1;
    for (int i = nd - 1; i >= 0; --i) stride[i] = numel, numel *= shape[i];
    for (int i = 0; i < d; ++i) outer *= shape[i];
    uint32_t os[8] = {shape[0], shape[1], shape[2], shape[3], stride[0], stride[1], stride[2], stride[3]};
    os[d] = (d == 0 ? numel : stride[d - 1]) / epv;
    os[4 + d] = 1;
    for (int i = 0; i < d; ++i) os[4 + i] /= epv;
    Launch L;
    L.grid[0] = 1 + static_cast<uint32_t>(rng() % 9), L.grid[1] = k, L.grid[2] = 1, L.block[0] = 128, L.block[1] = L.block[2] = 1;
    std::vector<uint8_t> meta(2720);
    for (auto& b : meta) b = static_cast<uint8_t>(rng());
    uint32_t offset = 0;
    uint64_t at = pool;
    for (uint32_t y = 0; y < k; ++y) {
      const uint32_t elems = outer * part[y] * trailing;
      std::memcpy(meta.data() + 8 * y, &at, 8);
      std::memcpy(meta.data() + 1024 + 4 * y, &offset, 4);
      std::memcpy(meta.data() + 1536 + 4 * y, &part[y], 4);
      std::memcpy(meta.data() + 2048 + 4 * y, &elems, 4);
      offset += part[y];
      at += (uint64_t{elems} * es + 15) / 16 * 16 + 16 * (rng() % 3);
    }
    std::vector<uint8_t> o8(8), osb(32), cd(4), tr(4);
    std::memcpy(o8.data(), &out, 8), std::memcpy(osb.data(), os, 32), std::memcpy(cd.data(), &d, 4), std::memcpy(tr.data(), &trailing, 4);
    L.args = {o8, meta, osb, cd, tr};
    const std::string name = cat_name(es, static_cast<uint32_t>(d + 1), align);
    const uint64_t out_bytes = uint64_t{numel} * es;
    randomize(mm, rng, out, out_bytes + 64);
    const std::vector<uint8_t> before = bytes_at(mm, out, out_bytes + 64);
    tc::Plan plan;
    if (tc::consider(name, &mm, L.grid, L.block, L.args, &plan) != tc::Outcome::Host || !tc::run(name, plan, mm)) {
      VCHECK(bytes_at(mm, out, out_bytes + 64) == before);
      ++declined;
      continue;
    }
    const std::vector<uint8_t> host = bytes_at(mm, out, out_bytes + 64);
    mm.write(out, before.data(), out_bytes + 64);
    ref_cat(mm, L, d + 1, align, epv);
    VCHECK(bytes_at(mm, out, out_bytes + 64) == host);
    ++same;
    if (iter % 50 == 0) {
      // Declined: an input that overlaps the output, a pointer off the vector's alignment, a zero size the kernel would divide by, a grid
      // with more inputs than the batch holds, two inputs sent to one place.
      Launch M = L;
      std::memcpy(M.args[1].data(), &out, 8);
      VCHECK(tc::consider(name, &mm, M.grid, M.block, M.args, &plan) != tc::Outcome::Host);
      M = L;
      const uint64_t odd = out + es;
      std::memcpy(M.args[0].data(), &odd, 8);
      VCHECK(tc::consider(name, &mm, M.grid, M.block, M.args, &plan) != tc::Outcome::Host);
      M = L, M.grid[1] = 129;
      VCHECK(tc::consider(name, &mm, M.grid, M.block, M.args, &plan) != tc::Outcome::Host);
      M = L, M.block[1] = 2;
      VCHECK(tc::consider(name, &mm, M.grid, M.block, M.args, &plan) != tc::Outcome::Host);
      if (k > 1 && part[1]) {
        M = L;
        std::memset(M.args[1].data() + 1024 + 4, 0, 4);   // the second input's offset: it lands on the first
        VCHECK(tc::consider(name, &mm, M.grid, M.block, M.args, &plan) != tc::Outcome::Host);
      }
      if (d >= 1) {
        M = L;
        std::memset(M.args[1].data() + 1536, 0, 4);   // dimSize of input 0
        VCHECK(tc::consider(name, &mm, M.grid, M.block, M.args, &plan) != tc::Outcome::Host);
      }
    }
  }
  VCHECK(same > 300 && declined == 0);
  // The names: only the vectorized kernel with one stride record, and a vector that is a whole number of elements.
  VCHECK(tc::classify(cat_name(2, 3, 16)).kind == tc::Kind::CatVector);
  VCHECK(tc::classify("_ZN2at6native40_GLOBAL__N__f1f992fe_8_Shape_cu_49f7391c19CatArrayBatchedCopyINS1_10OpaqueTypeILj2EEEjLi4ELi64ELi64EEEvPT_NS1_25CatArrInputTensorMetadataIS5_T0_XT2_EXT3_EEENS1_16TensorSizeStrideIS8_Lj4EEEiS8_").kind == tc::Kind::None);
  VCHECK(tc::classify("_ZN2at6native40_GLOBAL__N__f1f992fe_8_Shape_cu_49f7391c30CatArrayBatchedCopy_vectorizedINS1_10OpaqueTypeILj2EEEjLi3ELi128ELi2ELi16ELi8EEEvPcNS1_25CatArrInputTensorMetadataIT_T0_XT2_EXT3_EEENS1_16TensorSizeStrideIS8_Lj4EEEiS8_").kind == tc::Kind::None);
  VCHECK(tc::classify("_ZN2at6native40_GLOBAL__N__f1f992fe_8_Shape_cu_49f7391c30CatArrayBatchedCopy_vectorizedINS1_10OpaqueTypeILj2EEEjLi3ELi128ELi1ELi16ELi4EEEvPcNS1_25CatArrInputTensorMetadataIT_T0_XT2_EXT3_EEENS1_16TensorSizeStrideIS8_Lj4EEEiS8_").kind == tc::Kind::None);
}

// Round 23 (docs/qwen4-ops.md): transformers stacks a model's expert weights at load with torch.cat (torch.stack: a cat along a new outer
// dimension) of 1-byte FP8 tensors, hundreds of MB a launch. The plan is then a few runs, not one entry a vector, and the bytes go straight
// from the inputs to the output: the same bytes as the kernel, a plan whose size does not grow with the data.
VTEST(a_large_cat_is_planned_as_runs_and_leaves_the_bytes_the_kernel_leaves) {
  std::mt19937_64 rng(0x38);
  MemoryManager mm{1ull << 30};
  // 8 inputs of 64 x 2048 bytes stacked along dimension 0 (Dims 1, as the random case above sets os up), and the same inputs concatenated
  // along dimension 1 of a [2, 256, 2048] output (Dims 2), two runs an input.
  for (int variant = 0; variant < 2; ++variant) {
    const uint32_t es = 1, align = 16, epv = 16, k = 8, rows = 64, cols = 2048;
    const uint64_t in_bytes = uint64_t{rows} * cols;
    const uint64_t pool = mm.alloc(k * in_bytes + 4096), out = mm.alloc(k * in_bytes + 4096);
    randomize(mm, rng, pool, k * in_bytes + 4096);
    Launch L;
    L.grid[0] = 4, L.grid[1] = k, L.grid[2] = 1, L.block[0] = 128, L.block[1] = L.block[2] = 1;
    std::vector<uint8_t> meta(2720);
    for (auto& b : meta) b = static_cast<uint8_t>(rng());
    uint32_t os[8];
    uint32_t d, trailing;
    if (variant == 0) {
      d = 0, trailing = rows * cols;   // output [k, rows, cols]
      const uint32_t o[8] = {k * rows * cols / epv, rows, cols / epv, 1, 1, cols / epv, 1, 1};
      std::memcpy(os, o, 32);
    } else {
      d = 1, trailing = cols;   // output [2, k * rows / 2, cols] (Dims 2): two outer rows, each input half the rows of each
      const uint32_t o[8] = {2, k * rows / 2 * cols / epv, 1, 1, k * rows / 2 * cols / epv, 1, 1, 1};
      std::memcpy(os, o, 32);
    }
    for (uint32_t y = 0; y < k; ++y) {
      const uint64_t at = pool + y * in_bytes;
      const uint32_t offset = variant == 0 ? y : y * rows / 2, part = variant == 0 ? 1 : rows / 2, elems = static_cast<uint32_t>(in_bytes);
      std::memcpy(meta.data() + 8 * y, &at, 8);
      std::memcpy(meta.data() + 1024 + 4 * y, &offset, 4);
      std::memcpy(meta.data() + 1536 + 4 * y, &part, 4);
      std::memcpy(meta.data() + 2048 + 4 * y, &elems, 4);
    }
    std::vector<uint8_t> o8(8), osb(32), cd(4), tr(4);
    std::memcpy(o8.data(), &out, 8), std::memcpy(osb.data(), os, 32), std::memcpy(cd.data(), &d, 4), std::memcpy(tr.data(), &trailing, 4);
    L.args = {o8, meta, osb, cd, tr};
    const std::string name = cat_name(es, variant == 0 ? 1 : 2, align);
    const uint64_t out_bytes = k * in_bytes;
    randomize(mm, rng, out, out_bytes + 64);
    const std::vector<uint8_t> before = bytes_at(mm, out, out_bytes + 64);
    tc::Plan plan;
    VCHECK(tc::consider(name, &mm, L.grid, L.block, L.args, &plan) == tc::Outcome::Host);
    VCHECK(plan.cat_runs.size() == (variant == 0 ? k : 2 * k));   // one run an input, or one an input and outer row
    VCHECK(tc::run(name, plan, mm));
    const std::vector<uint8_t> host = bytes_at(mm, out, out_bytes + 64);
    // the check() path (the staged copy) agrees with run()
    std::vector<uint8_t> staged;
    VCHECK(tc::compute(plan, mm, staged) && staged.size() == out_bytes && std::memcmp(staged.data(), host.data(), out_bytes) == 0);
    mm.write(out, before.data(), out_bytes + 64);
    ref_cat(mm, L, variant == 0 ? 1 : 2, align, epv);
    VCHECK(bytes_at(mm, out, out_bytes + 64) == host);
  }
}

// ---- round 23: the computing families (CastCopy, BinaryMul), against PyTorch's source written out independently ----------------------
namespace {
const std::string kCastCopy =
    "_ZN2at6native27unrolled_elementwise_kernelIZZZNS0_23direct_copy_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE1_clEvENKUlvE5_clEvEUlfE_St5arrayIPcLm2EELi4E23TrivialOffsetCalculatorILi1EjESB_NS0_6memory12LoadWithCastILi1EEENSC_13StoreWithCastILi1EEEEEviT_T0_T2_T3_T4_T5_";
const std::string kMulBf16 =
    "_ZN2at6native18elementwise_kernelILi128ELi4EZNS0_22gpu_kernel_impl_nocastINS0_13BinaryFunctorIN3c108BFloat16ES5_S5_NS0_15binary_internal10MulFunctorIfEEEEEEvRNS_18TensorIteratorBaseERKT_EUliE_EEviT1_";
const std::string kMulF32 =
    "_ZN2at6native18elementwise_kernelILi128ELi2EZNS0_22gpu_kernel_impl_nocastINS0_13BinaryFunctorIfffNS0_15binary_internal10MulFunctorIfEEEEEEvRNS_18TensorIteratorBaseERKT_EUliE_EEviT1_";

// The reference's own arithmetic: values as doubles (every bfloat16, half and float is one exactly, and so is the product of two floats),
// rounded to float by the host's conversion and to bfloat16 by choosing the nearer of the two neighbours (ties: the even one).
double ref_value(int dt, const uint8_t* p) {   // dt: 15 bfloat16, 5 half, 6 float
  if (dt == 6) {
    float f;
    std::memcpy(&f, p, 4);
    return f;
  }
  uint16_t h;
  std::memcpy(&h, p, 2);
  if (dt == 15) {
    const uint32_t b = uint32_t{h} << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
  }
  const int e = (h >> 10) & 31, m = h & 1023;
  const double s = (h & 0x8000) ? -1.0 : 1.0;
  if (e == 31) return m ? std::nan("") : s * INFINITY;
  return e ? s * std::ldexp(1024.0 + m, e - 25) : s * std::ldexp(static_cast<double>(m), -24);
}
uint16_t ref_bf16(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  const uint32_t lo = b & 0xffff0000u, hi = lo + 0x10000u;
  float flo, fhi;
  std::memcpy(&flo, &lo, 4);
  std::memcpy(&fhi, &hi, 4);
  if ((b & 0x7f800000u) == 0x7f800000u) return static_cast<uint16_t>(b >> 16);   // inf (no NaN reaches here)
  // Past the largest finite bfloat16 the upper neighbour is infinity, which IEEE rounding places at 2^128 for this choice.
  const double up = (hi & 0x7fffffffu) == 0x7f800000u ? std::copysign(std::ldexp(1.0, 128), static_cast<double>(f)) : static_cast<double>(fhi);
  const double dl = std::fabs(static_cast<double>(f) - flo), dh = std::fabs(up - f);
  if (dl < dh) return static_cast<uint16_t>(lo >> 16);
  if (dh < dl) return static_cast<uint16_t>(hi >> 16);
  return static_cast<uint16_t>(((lo >> 16) & 1) ? hi >> 16 : lo >> 16);
}
void ref_store(int dt, double v, uint8_t* p) {
  const float f = static_cast<float>(v);
  if (dt == 6) {
    std::memcpy(p, &f, 4);
    return;
  }
  const uint16_t h = ref_bf16(f);
  std::memcpy(p, &h, 2);
}
// A value that is interesting to multiply: normal, tiny, huge, zero of either sign, a tie for the rounding.
float spicy(std::mt19937_64& rng) {
  switch (rng() % 8) {
    case 0: return 0.0f;
    case 1: return -0.0f;
    case 2: return std::ldexp(static_cast<float>(rng() % 255 + 1), -140);      // float subnormals
    case 3: return std::ldexp(static_cast<float>(rng() % 255 + 1), 100 + static_cast<int>(rng() % 20));   // products that overflow
    case 4: return static_cast<float>(rng() % 512) * 0.0078125f + 1.0f;       // ties when narrowed
    default: return std::ldexp(static_cast<float>(static_cast<int>(rng() % 2000001) - 1000000), -static_cast<int>(rng() % 30));
  }
}
void put_value(MemoryManager& mm, int dt, uint64_t at, float v) {
  uint8_t b[4];
  if (dt == 6) std::memcpy(b, &v, 4);
  else {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint16_t h = static_cast<uint16_t>(u >> 16);   // truncated: any bfloat16 will do
    std::memcpy(b, &h, 2);
  }
  mm.write(at, b, dt == 6 ? 4 : 2);
}
}  // namespace

VTEST(the_broadcast_mul_on_the_host_leaves_the_bytes_the_kernel_leaves) {
  std::mt19937_64 rng(0x48);
  MemoryManager mm{1ull << 28};
  const uint64_t pa = mm.alloc(1 << 18), pb = mm.alloc(1 << 18), out = mm.alloc(1 << 20);
  int same = 0, nan_declined = 0;
  for (int iter = 0; iter < 800; ++iter) {
    const bool bf = iter % 2 == 0;
    const int dt = bf ? 15 : 6;
    const uint32_t es = bf ? 2 : 4, vt = bf ? 4 : 2;
    // A broadcast: each dimension of a and b is either the output's (stride = the dense stride of that tensor) or 1 (stride 0).
    const size_t nd = 1 + rng() % 4;
    std::vector<uint32_t> sizes(nd), so(nd), sa(nd), sb(nd);
    uint64_t numel = 1;
    for (size_t d = 0; d < nd; ++d) sizes[d] = 1 + static_cast<uint32_t>(rng() % (iter % 5 == 0 ? 64 : 9)), numel *= sizes[d];
    uint64_t ra = es, rb = es, ro = es;
    for (size_t d = 0; d < nd; ++d) {
      so[d] = static_cast<uint32_t>(ro), ro *= sizes[d];
      const bool ba = rng() % 3 == 0, bb = rng() % 3 == 0;
      sa[d] = ba ? 0 : static_cast<uint32_t>(ra), sb[d] = bb ? 0 : static_cast<uint32_t>(rb);
      if (!ba) ra *= sizes[d];
      if (!bb) rb *= sizes[d];
    }
    if (numel * es > (1 << 20) || ra > (1 << 18) || rb > (1 << 18)) continue;
    for (uint64_t i = 0; i < ra / es; ++i) put_value(mm, dt, pa + i * es, spicy(rng));
    for (uint64_t i = 0; i < rb / es; ++i) put_value(mm, dt, pb + i * es, spicy(rng));
    const bool with_nan = iter % 37 == 5;
    if (with_nan) {
      const uint32_t qnan = 0x7fc00000u;
      float nanf;
      std::memcpy(&nanf, &qnan, 4);
      put_value(mm, dt, pa, nanf);   // a[0] is read by output element 0 whatever the strides
    }
    Launch L{{static_cast<uint32_t>((numel + 128 * vt - 1) / (128 * vt)), 1, 1}, {128, 1, 1}, {}};
    std::vector<uint8_t> a = offset_calc(rng, 3, sizes, {so, sa, sb});
    a.resize(640);
    for (size_t i = 604; i < 640; ++i) a[i] = static_cast<uint8_t>(rng());
    std::memcpy(a.data() + 608, &out, 8), std::memcpy(a.data() + 616, &pa, 8), std::memcpy(a.data() + 624, &pb, 8);
    std::vector<uint8_t> nb(4);
    const int32_t n = static_cast<int32_t>(numel);
    std::memcpy(nb.data(), &n, 4);
    L.args = {nb, a};
    const std::string& name = bf ? kMulBf16 : kMulF32;
    randomize(mm, rng, out, numel * es + 16);
    const std::vector<uint8_t> before = bytes_at(mm, out, numel * es + 16);
    tc::Plan plan;
    VCHECK(tc::consider(name, &mm, L.grid, L.block, L.args, &plan) == tc::Outcome::Host);
    const bool ran = tc::run(name, plan, mm);
    if (with_nan) {
      VCHECK(!ran && bytes_at(mm, out, numel * es + 16) == before);   // a NaN result: the simulator's to give
      ++nan_declined;
      continue;
    }
    VCHECK(ran);
    const std::vector<uint8_t> host = bytes_at(mm, out, numel * es + 16);
    // The reference: Loops.cuh's thread loop, OffsetCalculator::get, invoke(MulFunctor<float>) and the store as T.
    mm.write(out, before.data(), numel * es + 16);
    ref_threads(n, 128, vt, L.grid[0], [&](int idx) {
      uint32_t off[3];
      ref_offsets(a.data(), 3, static_cast<uint32_t>(idx), off);
      uint8_t x[4], y[4], z[4];
      mm.read(pa + off[1], x, es), mm.read(pb + off[2], y, es);
      ref_store(dt, static_cast<double>(static_cast<float>(ref_value(dt, x))) * static_cast<float>(ref_value(dt, y)), z);
      mm.write(out + off[0], z, es);
    });
    VCHECK(bytes_at(mm, out, numel * es + 16) == host);
    ++same;
  }
  VCHECK(same > 600 && nan_declined > 10);
  // Declined: an output that overlaps an input (in place), a grid that is not the launcher's.
  {
    const std::vector<uint32_t> sizes = {64, 4}, so = {2, 128}, sa = {2, 0}, sb = {0, 2};
    std::vector<uint8_t> a = offset_calc(rng, 3, sizes, {so, sa, sb});
    a.resize(640);
    std::memcpy(a.data() + 608, &pa, 8), std::memcpy(a.data() + 616, &pa, 8), std::memcpy(a.data() + 624, &pb, 8);
    std::vector<uint8_t> nb(4);
    const int32_t n = 256;
    std::memcpy(nb.data(), &n, 4);
    Launch L{{1, 1, 1}, {128, 1, 1}, {nb, a}};
    tc::Plan plan;
    VCHECK(tc::consider(kMulBf16, &mm, L.grid, L.block, L.args, &plan) == tc::Outcome::No);
    std::memcpy(L.args[1].data() + 608, &out, 8);
    VCHECK(tc::consider(kMulBf16, &mm, L.grid, L.block, L.args, &plan) == tc::Outcome::Host);
    L.grid[0] = 2;
    VCHECK(tc::consider(kMulBf16, &mm, L.grid, L.block, L.args, &plan) == tc::Outcome::No);
  }
}

VTEST(the_casting_copy_on_the_host_leaves_the_bytes_the_kernel_leaves) {
  std::mt19937_64 rng(0x49);
  MemoryManager mm{1ull << 28};
  const uint64_t in = mm.alloc(1 << 18), out = mm.alloc(1 << 18);
  int same = 0;
  struct Pair {
    int from, to;
  };
  for (const Pair pr : {Pair{15, 6}, Pair{5, 6}, Pair{6, 15}, Pair{6, 6}, Pair{15, 15}})
    for (int iter = 0; iter < 40; ++iter) {
      const uint32_t ies = pr.from == 6 ? 4 : 2, oes = pr.to == 6 ? 4 : 2;
      const int32_t n = 1 + static_cast<int32_t>(rng() % (iter % 4 == 0 ? 20000 : 700));
      for (int32_t i = 0; i < n; ++i) {
        if (pr.from == 5) {
          uint16_t h = static_cast<uint16_t>(rng());
          if (((h >> 10) & 31) == 31) h &= 0xfbff;   // no half NaN or infinity here (they are tested below)
          mm.write(in + uint64_t(i) * 2, &h, 2);
        } else {
          put_value(mm, pr.from, in + uint64_t(i) * ies, spicy(rng));
        }
      }
      std::vector<uint8_t> nb(4), f(1, 0), data(16), ic(1), oc(1), ld(8, 0), sd(8, 0);
      std::memcpy(nb.data(), &n, 4);
      std::memcpy(data.data(), &out, 8), std::memcpy(data.data() + 8, &in, 8);
      ld[0] = static_cast<uint8_t>(pr.from), sd[0] = static_cast<uint8_t>(pr.to);
      std::memcpy(ld.data() + 4, &ies, 4), std::memcpy(sd.data() + 4, &oes, 4);
      Launch L{{static_cast<uint32_t>((n + 511) / 512), 1, 1}, {128, 1, 1}, {nb, f, data, ic, oc, ld, sd}};
      randomize(mm, rng, out, uint64_t(n) * oes + 16);
      const std::vector<uint8_t> before = bytes_at(mm, out, uint64_t(n) * oes + 16);
      tc::Plan plan;
      VCHECK(tc::consider(kCastCopy, &mm, L.grid, L.block, L.args, &plan) == tc::Outcome::Host);
      VCHECK(tc::run(kCastCopy, plan, mm));
      const std::vector<uint8_t> host = bytes_at(mm, out, uint64_t(n) * oes + 16);
      mm.write(out, before.data(), uint64_t(n) * oes + 16);
      for (int32_t i = 0; i < n; ++i) {   // fetch_and_cast<float>, cast_and_store<float>
        uint8_t x[4], z[4];
        mm.read(in + uint64_t(i) * ies, x, ies);
        ref_store(pr.to, static_cast<float>(ref_value(pr.from, x)), z);
        mm.write(out + uint64_t(i) * oes, z, oes);
      }
      VCHECK(bytes_at(mm, out, uint64_t(n) * oes + 16) == host);
      ++same;
      if (iter == 0) {
        // Declined: a dtype the path does not take (half out, double), a size that is not the dtype's, a grid that is not the launcher's,
        // in place.
        Launch M = L;
        M.args[6][0] = 5;
        VCHECK(tc::consider(kCastCopy, &mm, M.grid, M.block, M.args, &plan) == tc::Outcome::No);
        M = L, M.args[5][0] = 7;
        VCHECK(tc::consider(kCastCopy, &mm, M.grid, M.block, M.args, &plan) == tc::Outcome::No);
        M = L, M.args[5][4] = 8;
        VCHECK(tc::consider(kCastCopy, &mm, M.grid, M.block, M.args, &plan) == tc::Outcome::No);
        M = L, M.grid[0] += 1;
        VCHECK(tc::consider(kCastCopy, &mm, M.grid, M.block, M.args, &plan) == tc::Outcome::No);
        M = L, std::memcpy(M.args[2].data() + 8, &out, 8);
        VCHECK(tc::consider(kCastCopy, &mm, M.grid, M.block, M.args, &plan) == tc::Outcome::No);
      }
    }
  VCHECK(same == 200);
  // A NaN in (bfloat16 to float): left to the simulator, nothing written. Half infinity widens to float infinity.
  {
    const uint16_t nan_bf = 0x7fc1, inf_h = 0x7c00, ninf_h = 0xfc00;
    mm.write(in, &nan_bf, 2);
    std::vector<uint8_t> nb(4), f(1, 0), data(16), ic(1), oc(1), ld(8, 0), sd(8, 0);
    int32_t n = 1;
    uint32_t two = 2, four = 4;
    std::memcpy(nb.data(), &n, 4), std::memcpy(data.data(), &out, 8), std::memcpy(data.data() + 8, &in, 8);
    ld[0] = 15, sd[0] = 6, std::memcpy(ld.data() + 4, &two, 4), std::memcpy(sd.data() + 4, &four, 4);
    Launch L{{1, 1, 1}, {128, 1, 1}, {nb, f, data, ic, oc, ld, sd}};
    tc::Plan plan;
    VCHECK(tc::consider(kCastCopy, &mm, L.grid, L.block, L.args, &plan) == tc::Outcome::Host);
    VCHECK(!tc::run(kCastCopy, plan, mm));
    mm.write(in, &inf_h, 2), mm.write(in + 2, &ninf_h, 2);
    n = 2, std::memcpy(L.args[0].data(), &n, 4), L.args[5][0] = 5;
    VCHECK(tc::consider(kCastCopy, &mm, L.grid, L.block, L.args, &plan) == tc::Outcome::Host);
    VCHECK(tc::run(kCastCopy, plan, mm));
    float r[2];
    mm.read(out, r, 8);
    VCHECK(r[0] == INFINITY && r[1] == -INFINITY);
  }
  // The names: only these templates (the vectorized bfloat16 copy and the contiguous mul are other kernels; add is another functor).
  VCHECK(tc::classify(kCastCopy).kind == tc::Kind::CastCopy);
  VCHECK(tc::classify(kMulBf16).kind == tc::Kind::BinaryMul && tc::classify(kMulBf16).dt == tc::Dt::BFloat16);
  VCHECK(tc::classify(kMulF32).kind == tc::Kind::BinaryMul && tc::classify(kMulF32).dt == tc::Dt::Float);
  for (const char* no : {
           "_ZN2at6native29vectorized_elementwise_kernelILi8EZNS0_25bfloat16_copy_kernel_cudaERNS_18TensorIteratorBaseEEUlfE_St5arrayIPcLm2EELb0EEEviT0_T1_",
           "_ZN2at6native29vectorized_elementwise_kernelILi8ENS0_13BinaryFunctorIN3c108BFloat16ES4_S4_NS0_15binary_internal10MulFunctorIfEEEESt5arrayIPcLm3EELb0EEEviT0_T1_",
           "_ZN2at6native18elementwise_kernelILi128ELi4EZNS0_22gpu_kernel_impl_nocastINS0_13BinaryFunctorIN3c108BFloat16ES5_S5_NS0_15binary_internal10DivFunctorIfEEEEEEvRNS_18TensorIteratorBaseERKT_EUliE_EEviT1_",
           "_ZN2at6native18elementwise_kernelILi128ELi2EZNS0_22gpu_kernel_impl_nocastINS0_13BinaryFunctorIN3c108BFloat16ES5_S5_NS0_15binary_internal10MulFunctorIfEEEEEEvRNS_18TensorIteratorBaseERKT_EUliE_EEviT1_",
           "_ZN2at6native18elementwise_kernelILi128ELi4EZNS0_22gpu_kernel_impl_nocastINS0_13BinaryFunctorIN3c104HalfES5_S5_NS0_15binary_internal10MulFunctorIfEEEEEEvRNS_18TensorIteratorBaseERKT_EUliE_EEviT1_",
           "_ZN2at6native27unrolled_elementwise_kernelIZZZNS0_23direct_copy_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE1_clEvENKUlvE5_clEvEUldE_St5arrayIPcLm2EELi4E23TrivialOffsetCalculatorILi1EjESB_NS0_6memory12LoadWithCastILi1EEENSC_13StoreWithCastILi1EEEEEviT_T0_T2_T3_T4_T5_"})
    VCHECK(tc::classify(no).kind == tc::Kind::None);
}

// ---- round 25 (docs/qwen4-qgen.md, turbo_reduce.hpp) ---------------------------------------------------------------------------------------
namespace {
const std::string kSumF32 =
    "_ZN2at6native13reduce_kernelILi128ELi4ENS0_8ReduceOpIfNS0_14func_wrapper_tIfZNS0_11sum_functorIfffEclERNS_14TensorIteratorEEUlffE_EEjfLi4ELi4EEEEEvT1_";
std::string sum_name(int nt, int ovs) {
  return "_ZN2at6native13reduce_kernelILi" + std::to_string(nt) + "ELi" + std::to_string(ovs) +
         "ENS0_8ReduceOpIfNS0_14func_wrapper_tIfZNS0_11sum_functorIfffEclERNS_14TensorIteratorEEUlffE_EEjfLi4ELi4EEEEEvT1_";
}
const std::string kAnyBool =
    "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIbNS0_14func_wrapper_tIbZZZNS0_14or_kernel_cudaERNS_14TensorIteratorEENKUlvE_clEvENKUlvE10_clEvEUlbbE_EEjbLi4ELi4EEEEEvT1_";
std::string bool_name(bool any, int nt, int ovs) {
  return std::string("_ZN2at6native13reduce_kernelILi") + std::to_string(nt) + "ELi" + std::to_string(ovs) + "ENS0_8ReduceOpIbNS0_14func_wrapper_tIbZZZNS0_" +
         (any ? "14or" : "15and") + "_kernel_cudaERNS_14TensorIteratorEENKUlvE_clEvENKUlvE10_clEvEUlbbE_EEjbLi4ELi4EEEEEvT1_";
}

// Reduce.cuh's ReduceConfig as setReduceConfig makes it on an H100 (132 SMs, 2048 threads an SM, warp 32, MAX_NUM_THREADS 512), written
// out again here from the source. A reduction is described the way TensorIterator hands it over: shape[] with the reduced dimensions first,
// the input's byte strides, the output's (0 on the reduced dimensions).
struct RCfg {
  int32_t esb, ni, no, step_in = 1, step_out = 1, ctas = 1, im[3] = {0, 0, 0}, om[2] = {0, 0}, bw = 0, bh = 0, nthreads = 0;
  bool vec_in = false;
  int32_t ovs = 1;
};
int last_pow2(int n) {
  n |= n >> 1, n |= n >> 2, n |= n >> 4, n |= n >> 8, n |= n >> 16;
  return std::max(1, n - (n >> 1));
}
RCfg reduce_config(int esb, uint32_t es, int nr, const std::vector<uint32_t>& shape, const std::vector<uint32_t>& in_st, uint64_t in_addr) {
  int64_t numel = 1, no = 1;
  for (size_t d = 0; d < shape.size(); ++d) numel *= shape[d], no *= d >= size_t(nr) ? shape[d] : 1;
  RCfg c{esb, int32_t(numel / no), int32_t(no)};
  const int nd = int(shape.size());
  const bool fastest = nr == nd || in_st[0] < in_st[size_t(nr)];
  int64_t dim0 = fastest ? c.ni : c.no, dim1 = fastest ? c.no : c.ni;
  const uint32_t fms = fastest ? in_st[0] : in_st[size_t(nr)];
  if (fms == es) {
    if (fastest && dim0 >= 128 && nr == 1) {
      c.vec_in = true, dim0 /= 4;
    } else if (!fastest) {
      int v = 4;
      const auto upd = [&](uint64_t n) {
        while (n % uint64_t(v)) v /= 2;
      };
      upd(in_addr / es), upd(shape[size_t(nr)]);
      for (int d = 0; d < nd; ++d)
        if (d != nr) upd(in_st[size_t(d)] / es);
      c.ovs = v, dim0 /= v;
    }
  }
  const int maxt = 512 / c.ovs;
  const int d0 = dim0 < maxt ? last_pow2(int(dim0)) : maxt, d1 = dim1 < maxt ? last_pow2(int(dim1)) : maxt;
  c.bw = std::min(d0, 32), c.bh = std::min(d1, maxt / c.bw), c.bw = std::min(d0, maxt / c.bh), c.nthreads = c.bw * c.bh;
  const auto split_in = [&](int par) {
    const int st = c.step_in;
    c.step_in *= par;
    return st;
  };
  const auto split_out = [&](int par) {
    const int st = c.step_out;
    c.step_out *= par;
    return st;
  };
  if (fastest) c.im[0] = split_in(c.bw);
  else c.om[0] = split_out(c.bw);
  const int vpt = (c.ni + c.step_in - 1) / c.step_in;
  if (vpt >= std::min(c.bh * 16, 256)) c.im[1] = split_in(c.bh);
  else c.om[1] = split_out(c.bh);
  const int grid = int(((c.no / c.ovs) + c.step_out - 1) / c.step_out);
  const int target = 132 * (2048 / c.nthreads);
  const int vpt2 = (c.ni + c.step_in - 1) / c.step_in;
  if (c.im[1] != 0 && vpt2 >= 256 && grid <= target) {
    const int c1 = (target + grid - 1) / grid, c2 = (vpt2 + 15) / 16, c3 = (vpt2 + 255) / 256;
    c.ctas = std::clamp(c1, c3, c2);
    if (c.ctas > 1) c.im[2] = split_in(c.ctas);
  }
  return c;
}

// The ReduceOp argument bytes (turbo_reduce::layout), the calculators with noise past their dims.
struct RLaunch {
  Launch L;
  RCfg c;
  uint64_t in = 0, out = 0;
};
RLaunch reduce_launch(std::mt19937_64& rng, bool fbool, uint32_t ident, int nr, const std::vector<uint32_t>& shape, const std::vector<uint32_t>& in_st,
                      uint64_t in, uint64_t out) {
  const uint32_t es = fbool ? 1 : 4;
  RLaunch R;
  R.c = reduce_config(int(es), es, nr, shape, in_st, in);
  R.in = in, R.out = out;
  const vgpu::turbo_reduce::Layout lay = vgpu::turbo_reduce::layout(es);
  std::vector<uint8_t> a(lay.total);
  for (auto& b : a) b = uint8_t(rng());
  std::memcpy(a.data() + lay.ident, &ident, es);
  const RCfg& c = R.c;
  const int32_t w[14] = {c.esb, c.ni, c.no, c.step_in, c.step_out, c.ctas, c.im[0], c.im[1], c.im[2], c.om[0], c.om[1], c.bw, c.bh, c.nthreads};
  std::memcpy(a.data() + lay.config, w, 56);
  a[lay.config + 56] = c.vec_in ? 1 : 0;
  std::memcpy(a.data() + lay.config + 60, &c.ovs, 4);
  std::vector<uint32_t> rs(shape.begin(), shape.begin() + nr), rst(in_st.begin(), in_st.begin() + nr);
  std::vector<uint32_t> os(shape.begin() + nr, shape.end()), ost_in(in_st.begin() + nr, in_st.end()), ost_out;
  uint64_t run = es;
  for (uint32_t s : os) ost_out.push_back(uint32_t(run)), run *= s;
  const std::vector<uint8_t> ic = offset_calc(rng, 1, rs, {rst}), oc = offset_calc(rng, 2, os, {ost_out, ost_in});
  std::memcpy(a.data() + lay.in_calc, ic.data(), ic.size());
  std::memcpy(a.data() + lay.out_calc, oc.data(), oc.size());
  const uint64_t zero = 0;
  std::memcpy(a.data() + lay.src, &in, 8), std::memcpy(a.data() + lay.dst0, &out, 8), std::memcpy(a.data() + lay.acc_buf, &zero, 8);
  a[lay.accumulate] = 0, a[lay.final_output] = 1;
  const int32_t one = 1;
  std::memcpy(a.data() + lay.noutputs, &one, 4);
  R.L.grid[0] = uint32_t(((c.no / c.ovs) + c.step_out - 1) / c.step_out), R.L.grid[1] = uint32_t(c.ctas), R.L.grid[2] = 1;
  R.L.block[0] = uint32_t(c.bw), R.L.block[1] = uint32_t(c.bh), R.L.block[2] = 1;
  R.L.args = {a};
  return R;
}

// The kernel, block by block, every thread in lockstep: thread_reduce (both forms), block_x_reduce with its shared memory and the warp's
// __shfl_down_sync over the block's linear thread ids (a lane past 31 keeps its value), block_y_reduce, the stores. A thread with no inputs
// starts from a NaN (its value is undefined on the card): a stored NaN then says the launch must be declined.
template <class T, class Comb>
void ref_reduce(MemoryManager& mm, const RLaunch& R, T ident, Comb comb) {
  const RCfg& c = R.c;
  const uint8_t* a = R.L.args[0].data();
  const vgpu::turbo_reduce::Layout lay = vgpu::turbo_reduce::layout(sizeof(T));
  const uint8_t* icalc = a + lay.in_calc;
  const uint8_t* ocalc = a + lay.out_calc;
  const uint32_t es = sizeof(T), ovs = uint32_t(c.ovs), bw = uint32_t(c.bw), bh = uint32_t(c.bh), nt = bw * bh;
  const T undef = sizeof(T) == 4 ? T(NAN) : T(0x55);
  const auto ld = [&](uint64_t addr) {
    T v;
    mm.read(addr, &v, es);
    return v;
  };
  const int32_t in_dims = int32_t(tc::rd32(icalc));
  const uint32_t in_stride0 = tc::rd32(icalc + 304);
  for (uint32_t bx = 0; bx < R.L.grid[0]; ++bx) {
    std::vector<std::array<T, 4>> val(nt);
    for (uint32_t t = 0; t < nt; ++t) {
      const uint32_t tx = t % bw, ty = t / bw;
      const uint32_t oi = (tx * uint32_t(c.om[0]) + ty * uint32_t(c.om[1]) + bx * uint32_t(c.step_out)) * ovs;
      const uint32_t ii = tx * uint32_t(c.im[0]) + ty * uint32_t(c.im[1]);
      uint32_t off[2];
      ref_offsets(ocalc, 2, oi, off);
      for (auto& v : val[t]) v = undef;
      if (!(oi < uint32_t(c.no) && ii < uint32_t(c.ni))) continue;
      const uint64_t slice = R.in + off[1];
      const bool tail_ok = c.im[1] == 0 || ty == 0;
      if (c.vec_in) {
        uint64_t data = slice;
        uint32_t end = uint32_t(c.ni);
        T value = ident;
        uint32_t shift = uint32_t(data % (4 * es)) / es;
        if (shift > 0) {
          data -= shift * es, end += shift;
          if (tx >= shift && tx < 4 && tail_ok) value = comb(value, ld(data + tx * es));
          end -= 4, data += 4 * es, shift = 4 - shift;
        }
        T vl[4] = {value, ident, ident, ident};
        for (uint32_t idx = ii; idx * 4 + 3 < end; idx += uint32_t(c.step_in))
          for (uint32_t i = 0; i < 4; ++i) vl[i] = comb(vl[i], ld(data + (uint64_t(idx) * 4 + i) * es));
        if (tail_ok && end - end % 4 + tx < end) vl[0] = comb(vl[0], ld(data + uint64_t(end - end % 4 + tx) * es));
        for (int i = 1; i < 4; ++i) vl[0] = comb(vl[0], vl[i]);
        val[t][0] = vl[0];
      } else {
        const uint32_t estride = in_stride0 / es;
        const auto calc = [&](uint32_t idx) -> uint64_t {
          if (in_dims == 1 && estride == 1) return idx;
          if (in_dims == 1) return uint32_t(idx * estride);
          uint32_t o1[1];
          ref_offsets(icalc, 1, idx, o1);
          return o1[0] / es;
        };
        T vl[4][4];
        for (auto& r : vl)
          for (auto& x : r) x = ident;
        uint32_t idx = ii;
        const uint32_t st = uint32_t(c.step_in), end = uint32_t(c.ni);
        while (idx + 3 * st < end) {
          T ldv[4][4];
          for (uint32_t i = 0; i < 4; ++i)
            for (uint32_t j = 0; j < ovs; ++j) ldv[i][j] = ld(slice + (calc(idx + i * st) / ovs * ovs + j) * es);
          for (uint32_t i = 0; i < 4; ++i)
            for (uint32_t j = 0; j < ovs; ++j) vl[i][j] = comb(vl[i][j], ldv[i][j]);
          idx += st * 4;
        }
        for (uint32_t i = 0; i < 4 && idx < end; ++i, idx += st)
          for (uint32_t j = 0; j < ovs; ++j) vl[i][j] = comb(vl[i][j], ld(slice + (calc(idx) / ovs * ovs + j) * es));
        for (uint32_t i = 1; i < 4; ++i)
          for (uint32_t j = 0; j < ovs; ++j) vl[0][j] = comb(vl[0][j], vl[i][j]);
        for (uint32_t j = 0; j < ovs; ++j) val[t][j] = vl[0][j];
      }
    }
    std::vector<std::array<T, 4>> sh(nt);
    if (c.im[0] != 0) {   // block_x_reduce
      uint32_t dim_x = bw;
      if (dim_x > 32) {
        for (uint32_t t = 0; t < nt; ++t) sh[t] = val[t];
        for (uint32_t offset = dim_x / 2; offset >= 32; offset >>= 1) {
          const std::vector<std::array<T, 4>> snap = sh;
          for (uint32_t t = 0; t < nt; ++t) {
            const uint32_t tx = t % bw;
            if (tx < offset && tx + offset < bw) {
              for (uint32_t j = 0; j < ovs; ++j) val[t][j] = comb(val[t][j], snap[t + offset][j]);
              sh[t] = val[t];
            }
          }
        }
        dim_x = 32;
      }
      for (uint32_t offset = dim_x >> 1; offset > 0; offset >>= 1) {
        const std::vector<std::array<T, 4>> snap = val;
        for (uint32_t t = 0; t < nt; ++t) {
          const uint32_t lane = t % 32;
          const auto& other = lane + offset < 32 && t + offset < nt ? snap[t + offset] : snap[t];
          for (uint32_t j = 0; j < ovs; ++j) val[t][j] = comb(val[t][j], other[j]);
        }
      }
    }
    if (c.im[1] != 0) {   // block_y_reduce
      for (uint32_t t = 0; t < nt; ++t) sh[t] = val[t];
      for (uint32_t offset = bh / 2; offset > 0; offset >>= 1) {
        const std::vector<std::array<T, 4>> snap = sh;
        for (uint32_t t = 0; t < nt; ++t) {
          const uint32_t tx = t % bw, ty = t / bw;
          if (ty < offset && ty + offset < bh) {
            for (uint32_t j = 0; j < ovs; ++j) val[t][j] = comb(val[t][j], snap[tx + (ty + offset) * bw][j]);
            sh[t] = val[t];
          }
        }
      }
    }
    for (uint32_t t = 0; t < nt; ++t) {
      const uint32_t tx = t % bw, ty = t / bw;
      const uint32_t oi = (tx * uint32_t(c.om[0]) + ty * uint32_t(c.om[1]) + bx * uint32_t(c.step_out)) * ovs;
      if (oi >= uint32_t(c.no) || (c.im[0] && tx) || (c.im[1] && ty)) continue;
      for (uint32_t j = 0; j < ovs; ++j) {
        uint32_t off[2];
        ref_offsets(ocalc, 2, oi + j, off);
        T v = val[t][j];
        if constexpr (sizeof(T) == 1) v = T(v != 0);   // project: (bool) arg
        mm.write(R.out + off[0], &v, es);
      }
    }
  }
}

// A reduction shape: the tensor's sizes and which dimensions are summed, made into TensorIterator's form (reduced dimensions first, each
// group in the order of increasing input stride, neighbours merged where the input and output both allow it).
struct RShape {
  int nr;
  std::vector<uint32_t> shape, in_st;
  uint64_t in_elems;
};
RShape iter_shape(const std::vector<uint32_t>& sizes, const std::vector<bool>& red, uint32_t es) {
  // contiguous input, row-major: stride of dim d = product of sizes after d
  const size_t n = sizes.size();
  std::vector<uint64_t> st(n);
  uint64_t r = es;
  for (size_t d = n; d-- > 0;) st[d] = r, r *= sizes[d];
  std::vector<std::pair<uint32_t, uint64_t>> rd, od;   // (size, input stride), innermost first
  for (size_t d = n; d-- > 0;) {
    if (sizes[d] == 1) continue;
    (red[d] ? rd : od).push_back({sizes[d], st[d]});
  }
  const auto merge = [](std::vector<std::pair<uint32_t, uint64_t>>& v) {
    std::vector<std::pair<uint32_t, uint64_t>> m;
    for (auto& e : v) {
      if (!m.empty() && m.back().second * m.back().first == e.second) m.back().first *= e.first;
      else m.push_back(e);
    }
    v = m;
  };
  merge(rd);
  RShape s;
  if (rd.empty()) rd.push_back({1, es});
  s.nr = int(rd.size());
  for (auto& e : rd) s.shape.push_back(e.first), s.in_st.push_back(uint32_t(e.second));
  // the output dims: merged only where both the input and the (contiguous) output are dense across them
  std::vector<std::pair<uint32_t, uint64_t>> om;
  for (auto& e : od) {
    if (!om.empty() && om.back().second * om.back().first == e.second) om.back().first *= e.first;
    else om.push_back(e);
  }
  for (auto& e : om) s.shape.push_back(e.first), s.in_st.push_back(uint32_t(e.second));
  s.in_elems = r / es;
  return s;
}
}  // namespace

VTEST(the_float_sum_on_the_host_adds_in_the_kernels_order) {
  std::mt19937_64 rng(0x55);
  MemoryManager mm{1ull << 28};
  const uint64_t in = mm.alloc(1 << 23), out = mm.alloc(1 << 20);
  int same = 0, declined = 0, order_sensitive = 0, long_sums = 0, vec = 0, xr = 0, yr = 0, ovs4 = 0, wide_x = 0;
  struct Case {
    std::vector<uint32_t> sizes;
    std::vector<bool> red;
  };
  std::vector<Case> cases = {
      {{1, 32, 128, 128}, {false, false, true, false}},   // generate()'s (state * k).sum(dim=-2)
      {{1, 32, 1, 128}, {false, false, false, true}},     // a sum over a row
      {{1, 8, 2048}, {false, true, false}},               // the routed experts' sum
      {{32, 128}, {false, true}},
      {{4096, 4}, {false, true}},
      {{3, 1000}, {false, true}},
      {{7, 33, 5}, {true, false, true}},                   // two reduced dimensions
      {{2, 300, 6}, {false, true, false}},
      {{70000}, {true}},                                   // one output: a global reduction, declined
  };
  for (int iter = 0; iter < 160; ++iter) {
    Case cs;
    if (iter < int(cases.size())) {
      cs = cases[size_t(iter)];
    } else {
      const size_t nd = 1 + rng() % 3;
      for (size_t d = 0; d < nd; ++d) cs.sizes.push_back(1 + uint32_t(rng() % (iter % 3 == 0 ? 300 : 40))), cs.red.push_back(rng() % 2 == 0);
    }
    const RShape s = iter_shape(cs.sizes, cs.red, 4);
    if (s.in_elems * 4 > (1 << 22)) continue;
    const uint64_t in_at = in + 4 * (rng() % 4);   // misaligned slices exercise the vectorized head
    for (uint64_t i = 0; i < s.in_elems; ++i) {
      // magnitudes from 2^-20 to 2^20 and both signs: the sum's value depends on the order of the additions
      const float v = std::ldexp(float(int(rng() % 2001) - 1000) / 1000.0f, int(rng() % 41) - 20);
      mm.write(in_at + 4 * i, &v, 4);
    }
    const RLaunch R = reduce_launch(rng, false, 0, s.nr, s.shape, s.in_st, in_at, out);
    const uint64_t ob = uint64_t(R.c.no) * 4;
    randomize(mm, rng, out, ob + 16);
    const std::vector<uint8_t> before = bytes_at(mm, out, ob + 16);
    tc::Plan plan;
    const std::string name = sum_name(512 / R.c.ovs, R.c.ovs);
    const tc::Outcome oc = tc::consider(name, &mm, R.L.grid, R.L.block, R.L.args, &plan);
    if (R.c.ctas > 1) {   // a global reduction is the simulator's
      VCHECK(oc == tc::Outcome::No);
      ++declined;
      continue;
    }
    VCHECK(oc == tc::Outcome::Host);
    VCHECK(tc::run(name, plan, mm));
    const std::vector<uint8_t> host = bytes_at(mm, out, ob + 16);
    mm.write(out, before.data(), ob + 16);
    ref_reduce<float>(mm, R, 0.0f, [](float x, float y) { return x + y; });
    VCHECK(bytes_at(mm, out, ob + 16) == host);
    ++same;
    vec += R.c.vec_in, xr += R.c.im[0] != 0, yr += R.c.im[1] != 0, ovs4 += R.c.ovs == 4, wide_x += R.c.bw > 32 && R.c.im[0] != 0;
    // The sum in plain index order differs for most of these shapes: so a host path with another order would fail here.
    if (R.c.ni >= 16) {
      std::vector<uint8_t> seq(ob);
      uint32_t off[2];
      const uint8_t* a = R.L.args[0].data();
      const vgpu::turbo_reduce::Layout lay = vgpu::turbo_reduce::layout(4);
      for (int32_t o = 0; o < R.c.no; ++o) {
        ref_offsets(a + lay.out_calc, 2, uint32_t(o), off);
        float acc = 0.0f;
        for (int32_t r = 0; r < R.c.ni; ++r) {
          uint32_t io[1];
          ref_offsets(a + lay.in_calc, 1, uint32_t(r), io);
          float v;
          mm.read(in_at + off[1] + io[0], &v, 4);
          acc += v;
        }
        std::memcpy(seq.data() + off[0], &acc, 4);
      }
      ++long_sums;
      order_sensitive += std::memcmp(seq.data(), host.data(), ob) != 0;
    }
  }
  VCHECK(same > 80 && declined >= 1);
  VCHECK(vec >= 3 && xr >= 10 && yr >= 3 && ovs4 >= 2 && wide_x >= 1);
  VCHECK(long_sums >= 20 && order_sensitive * 10 >= long_sums * 8);   // another order of the additions would fail these cases
  // Declines on the model's shape: NaN in, a wrong grid, accumulate, an accumulation buffer, a second output, overlap.
  const RShape s = iter_shape({1, 32, 128, 128}, {false, false, true, false}, 4);
  for (uint64_t i = 0; i < s.in_elems; ++i) {
    const float v = float(int(rng() % 200) - 100);
    mm.write(in + 4 * i, &v, 4);
  }
  const RLaunch R = reduce_launch(rng, false, 0, s.nr, s.shape, s.in_st, in, out);
  const vgpu::turbo_reduce::Layout lay = vgpu::turbo_reduce::layout(4);
  tc::Plan plan;
  VCHECK(tc::consider(kSumF32, &mm, R.L.grid, R.L.block, R.L.args, &plan) == tc::Outcome::Host);   // kSumF32 is <128, 4>: the model's
  {
    RLaunch M = R;
    M.L.grid[0] += 1;
    VCHECK(tc::consider(kSumF32, &mm, M.L.grid, M.L.block, M.L.args, &plan) == tc::Outcome::No);
    M = R, M.L.args[0][lay.accumulate] = 1;
    VCHECK(tc::consider(kSumF32, &mm, M.L.grid, M.L.block, M.L.args, &plan) == tc::Outcome::No);
    M = R, M.L.args[0][lay.final_output] = 0;
    VCHECK(tc::consider(kSumF32, &mm, M.L.grid, M.L.block, M.L.args, &plan) == tc::Outcome::No);
    M = R, std::memcpy(M.L.args[0].data() + lay.acc_buf, &out, 8);
    VCHECK(tc::consider(kSumF32, &mm, M.L.grid, M.L.block, M.L.args, &plan) == tc::Outcome::No);
    M = R, M.L.args[0][lay.noutputs] = 2;
    VCHECK(tc::consider(kSumF32, &mm, M.L.grid, M.L.block, M.L.args, &plan) == tc::Outcome::No);
    M = R, std::memcpy(M.L.args[0].data() + lay.dst0, &in, 8);
    VCHECK(tc::consider(kSumF32, &mm, M.L.grid, M.L.block, M.L.args, &plan) == tc::Outcome::No);
    M = R, M.L.args[0].resize(lay.total + 8);
    VCHECK(tc::consider(kSumF32, &mm, M.L.grid, M.L.block, M.L.args, &plan) == tc::Outcome::No);
  }
  {
    const uint32_t qnan = 0x7fc00000u;
    mm.write(in + 4 * 777, &qnan, 4);
    randomize(mm, rng, out, 4096 * 4);
    const std::vector<uint8_t> before = bytes_at(mm, out, 4096 * 4);
    VCHECK(tc::consider(kSumF32, &mm, R.L.grid, R.L.block, R.L.args, &plan) == tc::Outcome::Host);
    VCHECK(!tc::run(kSumF32, plan, mm) && bytes_at(mm, out, 4096 * 4) == before);   // a NaN: the simulator's
  }
  // Names: only the float sum and the bool or/and.
  VCHECK(tc::classify(kSumF32).kind == tc::Kind::Reduce && tc::classify(kAnyBool).kind == tc::Kind::Reduce);
  VCHECK(tc::classify(bool_name(false, 512, 1)).red.op == vgpu::turbo_reduce::Op::AndBool);
  for (const char* no : {
           "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIlNS0_14func_wrapper_tIlZNS0_11sum_functorIlllEclERNS_14TensorIteratorEEUlllE_EEjlLi4ELi4EEEEEvT1_",
           "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIfNS0_14func_wrapper_tIfZNS0_11sum_functorIfffEclERNS_14TensorIteratorEEUlffE_EEmfLi4ELi4EEEEEvT1_",
           "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIN3c108BFloat16ENS0_14func_wrapper_tIfZNS0_11sum_functorIS4_ffEclERNS_14TensorIteratorEEUlffE_EEjfLi4ELi4EEEEEvT1_"})
    VCHECK(tc::classify(no).kind == tc::Kind::None);
}

VTEST(the_bool_any_and_all_on_the_host_leave_the_kernels_bytes) {
  std::mt19937_64 rng(0x56);
  MemoryManager mm{1ull << 28};
  const uint64_t in = mm.alloc(1 << 21), out = mm.alloc(1 << 20);
  int same = 0, declined = 0;
  struct Case {
    std::vector<uint32_t> sizes;
    std::vector<bool> red;
  };
  std::vector<Case> cases = {
      {{248320, 2}, {false, true}},   // isin(vocab, two eos ids): the any(-1) of generate()'s min-new-tokens processor
      {{2, 3000}, {true, false}},
      {{64, 64}, {false, true}},
      {{9, 7, 5}, {true, false, true}},
      {{4, 512}, {false, true}},   // a vectorized input: declined for bool
  };
  for (int iter = 0; iter < 120; ++iter) {
    Case cs;
    if (iter < int(cases.size())) {
      cs = cases[size_t(iter)];
    } else {
      const size_t nd = 1 + rng() % 3;
      for (size_t d = 0; d < nd; ++d) cs.sizes.push_back(1 + uint32_t(rng() % (iter % 3 == 0 ? 200 : 30))), cs.red.push_back(rng() % 2 == 0);
    }
    const bool any = iter % 2 == 0;
    const RShape s = iter_shape(cs.sizes, cs.red, 1);
    if (s.in_elems > (1 << 20)) continue;
    const uint64_t in_at = in + rng() % 8;
    const uint32_t density = 1 + uint32_t(rng() % 64);
    std::vector<uint8_t> bytes(s.in_elems);
    for (auto& b : bytes) b = uint8_t(any ? rng() % (density * 4) == 0 : rng() % (density * 4) != 0);
    mm.write(in_at, bytes.data(), bytes.size());
    const RLaunch R = reduce_launch(rng, true, any ? 0 : 1, s.nr, s.shape, s.in_st, in_at, out);
    const uint64_t ob = uint64_t(R.c.no);
    randomize(mm, rng, out, ob + 16);
    const std::vector<uint8_t> before = bytes_at(mm, out, ob + 16);
    tc::Plan plan;
    const std::string name = bool_name(any, 512 / R.c.ovs, R.c.ovs);
    const tc::Outcome oc = tc::consider(name, &mm, R.L.grid, R.L.block, R.L.args, &plan);
    if (R.c.ctas > 1 || R.c.vec_in) {
      VCHECK(oc == tc::Outcome::No);
      ++declined;
      continue;
    }
    VCHECK(oc == tc::Outcome::Host);
    VCHECK(tc::run(name, plan, mm));
    const std::vector<uint8_t> host = bytes_at(mm, out, ob + 16);
    mm.write(out, before.data(), ob + 16);
    if (any) ref_reduce<uint8_t>(mm, R, 0, [](uint8_t x, uint8_t y) { return uint8_t(x || y); });
    else ref_reduce<uint8_t>(mm, R, 1, [](uint8_t x, uint8_t y) { return uint8_t(x && y); });
    VCHECK(bytes_at(mm, out, ob + 16) == host);
    ++same;
  }
  VCHECK(same > 60 && declined >= 1);
  // A byte that is not a bool: the simulator's.
  {
    const RShape s = iter_shape({248320, 2}, {false, true}, 1);
    std::vector<uint8_t> bytes(s.in_elems, 0);
    bytes[1001] = 2;
    mm.write(in, bytes.data(), bytes.size());
    const RLaunch R = reduce_launch(rng, true, 0, s.nr, s.shape, s.in_st, in, out);
    tc::Plan plan;
    VCHECK(R.L.grid[0] == 970 && R.L.block[0] == 2 && R.L.block[1] == 256);   // the launch the model makes
    VCHECK(tc::consider(kAnyBool, &mm, R.L.grid, R.L.block, R.L.args, &plan) == tc::Outcome::Host);
    VCHECK(!tc::run(kAnyBool, plan, mm));
  }
}

VTEST(the_broadcast_mul_on_generate_shapes_and_integer_casts) {
  std::mt19937_64 rng(0x57);
  MemoryManager mm{1ull << 28};
  const uint64_t pa = mm.alloc(1 << 22), pb = mm.alloc(1 << 22), out = mm.alloc(1 << 22);
  // The three products of torch_recurrent_gated_delta_rule's decode step, as TensorIterator hands them over (coalesced, dimension 0
  // fastest): state * k[..., None] ([1,32,128,128] by [1,32,128,1]), state * decay[..., None, None] ([1,32,1,1]), k[..., None] * delta[..., None, :].
  struct M {
    std::vector<uint32_t> sizes, so, sa, sb;
  };
  const std::vector<M> ms = {
      {{128, 4096}, {4, 512}, {4, 512}, {0, 4}},
      {{16384, 32}, {4, 65536}, {4, 65536}, {0, 4}},
      {{128, 128, 32}, {4, 512, 65536}, {0, 4, 512}, {4, 0, 512}},
      {{2048, 4}, {4, 8192}, {4, 8192}, {4, 8192}},   // same shape through the broadcast kernel (strided output elsewhere)
      {{100, 7}, {4, 400}, {12, 1200}, {8, 800}},     // strided both sides: the general loop
  };
  for (int bf = 0; bf < 2; ++bf)
    for (const M& m : ms) {
      const uint32_t es = bf ? 2 : 4, vt = bf ? 4 : 2;
      const int dt = bf ? 15 : 6;
      std::vector<uint32_t> so = m.so, sa = m.sa, sb = m.sb;
      for (auto* v : {&so, &sa, &sb})
        for (auto& x : *v) x = x / 4 * es;
      uint64_t numel = 1, ra = es, rb = es;
      for (size_t d = 0; d < m.sizes.size(); ++d) numel *= m.sizes[d], ra += uint64_t(m.sizes[d] - 1) * sa[d], rb += uint64_t(m.sizes[d] - 1) * sb[d];
      for (uint64_t i = 0; i < ra / es; ++i) put_value(mm, dt, pa + i * es, spicy(rng));
      for (uint64_t i = 0; i < rb / es; ++i) put_value(mm, dt, pb + i * es, spicy(rng));
      Launch L{{static_cast<uint32_t>((numel + 128 * vt - 1) / (128 * vt)), 1, 1}, {128, 1, 1}, {}};
      std::vector<uint8_t> a = offset_calc(rng, 3, m.sizes, {so, sa, sb});
      a.resize(640);
      std::memcpy(a.data() + 608, &out, 8), std::memcpy(a.data() + 616, &pa, 8), std::memcpy(a.data() + 624, &pb, 8);
      std::vector<uint8_t> nb(4);
      const int32_t n = static_cast<int32_t>(numel);
      std::memcpy(nb.data(), &n, 4);
      L.args = {nb, a};
      const std::string& name = bf ? kMulBf16 : kMulF32;
      randomize(mm, rng, out, numel * es + 16);
      const std::vector<uint8_t> before = bytes_at(mm, out, numel * es + 16);
      tc::Plan plan;
      VCHECK(tc::consider(name, &mm, L.grid, L.block, L.args, &plan) == tc::Outcome::Host);
      VCHECK(tc::run(name, plan, mm));
      const std::vector<uint8_t> host = bytes_at(mm, out, numel * es + 16);
      mm.write(out, before.data(), numel * es + 16);
      ref_threads(n, 128, vt, L.grid[0], [&](int idx) {
        uint32_t off[3];
        ref_offsets(a.data(), 3, static_cast<uint32_t>(idx), off);
        uint8_t x[4], y[4], z[4];
        mm.read(pa + off[1], x, es), mm.read(pb + off[2], y, es);
        ref_store(dt, static_cast<double>(static_cast<float>(ref_value(dt, x))) * static_cast<float>(ref_value(dt, y)), z);
        mm.write(out + off[0], z, es);
      });
      VCHECK(bytes_at(mm, out, numel * es + 16) == host);
    }
  // int64 and int32 to float: static_cast rounds to nearest even (2^24 + 1 is a tie, 2^53 + 1 rounds down).
  {
    const uint64_t in = pa;
    const int64_t v64[] = {0, -1, 3, 16777217, -16777219, (int64_t(1) << 53) + 1, INT64_MIN, INT64_MAX, 123456789012345};
    const int32_t v32[] = {0, -7, 16777217, 16777219, INT32_MIN, INT32_MAX};
    for (int k = 0; k < 2; ++k) {
      const int32_t n = k == 0 ? 9 : 6;
      const uint32_t ies = k == 0 ? 8 : 4;
      if (k == 0) mm.write(in, v64, sizeof v64);
      else mm.write(in, v32, sizeof v32);
      std::vector<uint8_t> nb(4), f(1, 0), data(16), ic(1), oc(1), ld(8, 0), sd(8, 0);
      std::memcpy(nb.data(), &n, 4), std::memcpy(data.data(), &out, 8), std::memcpy(data.data() + 8, &in, 8);
      const uint32_t four = 4;
      ld[0] = k == 0 ? 4 : 3, sd[0] = 6, std::memcpy(ld.data() + 4, &ies, 4), std::memcpy(sd.data() + 4, &four, 4);
      Launch L{{1, 1, 1}, {128, 1, 1}, {nb, f, data, ic, oc, ld, sd}};
      tc::Plan plan;
      VCHECK(tc::consider(kCastCopy, &mm, L.grid, L.block, L.args, &plan) == tc::Outcome::Host);
      VCHECK(tc::run(kCastCopy, plan, mm));
      float r[9];
      mm.read(out, r, 4 * size_t(n));
      for (int32_t i = 0; i < n; ++i) {
        const float want = k == 0 ? static_cast<float>(static_cast<long double>(v64[i])) : static_cast<float>(static_cast<double>(v32[i]));
        VCHECK(std::memcmp(&r[i], &want, 4) == 0);
      }
      VCHECK(k != 0 || (r[3] == 16777216.0f && r[5] == 9007199254740992.0f));
      // int to bfloat16 is not taken
      L.args[6][0] = 15;
      const uint32_t two = 2;
      std::memcpy(L.args[6].data() + 4, &two, 4);
      VCHECK(tc::consider(kCastCopy, &mm, L.grid, L.block, L.args, &plan) == tc::Outcome::No);
    }
  }
}

VTEST(a_kernel_whose_host_result_differs_from_the_simulators_is_turned_off) {
  std::mt19937_64 rng(0x36);
  MemoryManager mm{1ull << 26};
  const uint64_t store = mm.alloc(1 << 16), out = mm.alloc(1 << 16);
  randomize(mm, rng, store, 1 << 16);
  const std::string name = copy_name("s", 4, 3);   // a kernel no other case uses: the record is per kernel
  const Launch L = copy_launch(rng, 4, {8, 6, 5}, {2, 16, 96}, {2, 0, 16}, out, store, 240);
  tc::Plan plan;
  VCHECK(tc::consider(name, &mm, L.grid, L.block, L.args, &plan) == tc::Outcome::Host);
  // A simulator that left what the kernel leaves: the record stays good.
  ref_copy(mm, L, 4, 2);
  tc::check(name, plan, mm);
  VCHECK(tc::consider(name, &mm, L.grid, L.block, L.args, &plan) == tc::Outcome::Host);
  // One that left one other byte (as if the kernel were not the copy the name says).
  uint8_t b;
  mm.read(out + 301, &b, 1);
  b ^= 0x80;
  mm.write(out + 301, &b, 1);
  tc::check(name, plan, mm);
  VCHECK(tc::consider(name, &mm, L.grid, L.block, L.args, &plan) == tc::Outcome::No);
  VCHECK(tc::consider(name, &mm, L.grid, L.block, L.args, &plan) == tc::Outcome::No);
  // Other kernels are not touched by that.
  VCHECK(tc::consider(kCopyHalf, &mm, L.grid, L.block, L.args, &plan) == tc::Outcome::Host);
}

VTEST_MAIN
