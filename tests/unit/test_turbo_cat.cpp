// CPU turbo, patch 0053 (docs/qwen4-cat.md): torch.cat's CatArrayBatchedCopy, _contig and _alignedK_contig kernels as host memory
// operations (include/vgpu/runtime/turbo_cat.hpp). No nvcc, no driver. The kernels are written out here from PyTorch 2.14.1's Shape.cu,
// every thread of every block with its own loop (the alignedK kernel's vector loop and its tail included), and run over a MemoryManager; the
// host path must leave the same bytes, or decline. What the test cannot say is that the machine code in a PyTorch wheel is that source: that
// is what the first launches of every kernel check at run time (turbo_cat::check, exercised here with a wrong "simulator" result) and what
// the VGPU_TURBO_CAT_VERIFY=all run of docs/qwen4-cat.md checked on every launch of a Qwen4 generate().
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "vgpu/memory.hpp"
#include "vgpu/runtime/turbo_cat.hpp"
#include "vtest.hpp"

using namespace vgpu;
namespace tk = vgpu::turbo_cat;

namespace {
// The switches are read once, by the first call: no verification launches in this test (check() is called by hand), counters unset.
const int g_env = (setenv("VGPU_TURBO_CAT_VERIFY", "0", 1), unsetenv("VGPU_COUNTERS"), unsetenv("VGPU_COUNTERS_FILE"), unsetenv("VGPU_TURBO_CAT"), 0);

constexpr const char* kPrefix = "_ZN2at6native40_GLOBAL__N__f1f992fe_8_Shape_cu_49f7391c";
constexpr const char* kTail = "EEvPT_NS1_25CatArrInputTensorMetadataIS5_T0_XT2_EXT3_EEENS1_16TensorSizeStrideIS8_Lj4EEEiS8_";

// Names as libtorch_cuda.so of PyTorch 2.14.1+cu130 has them.
std::string name_of(tk::Kind k, uint32_t es, uint32_t dims, uint32_t batch, uint32_t strides, uint32_t vec = 16) {
  std::string s = kPrefix;
  s += k == tk::Kind::Plain ? "19CatArrayBatchedCopy" : k == tk::Kind::Contig ? "26CatArrayBatchedCopy_contig" : "35CatArrayBatchedCopy_alignedK_contig";
  s += "INS1_10OpaqueTypeILj" + std::to_string(es) + "EEEjLi" + std::to_string(dims) + "ELi" + std::to_string(batch) + "ELi" + std::to_string(strides) + "E";
  if (k == tk::Kind::AlignedK) s += "Li" + std::to_string(vec) + "E";
  return s + kTail;
}

struct Launch {
  uint32_t grid[3], block[3];
  std::vector<std::vector<uint8_t>> args;
};

// Shape.cu CatArrIndexToOffset<unsigned, Dims>::compute.
uint32_t ref_offset(const uint32_t* size, const uint32_t* stride, uint32_t dim_size, int concat, uint32_t linear, int dims) {
  uint32_t offset = 0;
  for (int i = dims - 1; i >= 1; --i) {
    const uint32_t cur = i == concat ? dim_size : size[i];
    const uint32_t next = linear / cur;
    offset += (linear - cur * next) * stride[i];
    linear = next;
  }
  return offset + linear * stride[0];
}

// The three kernels, thread by thread (blockIdx.y the input), from Shape.cu.
void ref_kernel(MemoryManager& mm, const tk::Family& f, const Launch& L, uint32_t vec) {
  const uint64_t output = tk::rd64(L.args[0].data());
  const uint8_t* in = L.args[1].data();
  const size_t n = f.batch;
  uint32_t os[8];
  std::memcpy(os, L.args[2].data(), 32);
  const int concat = static_cast<int32_t>(tk::rd32(L.args[3].data()));
  const uint32_t dim_stride = tk::rd32(L.args[4].data());
  const int dims = static_cast<int>(f.dims);
  const uint32_t es = f.es;
  const auto move = [&](uint64_t from, uint64_t to) {
    uint8_t v[16];
    mm.read(from, v, es);
    mm.write(to, v, es);
  };
  for (uint32_t by = 0; by < L.grid[1]; ++by)
    for (uint32_t bx = 0; bx < L.grid[0]; ++bx)
      for (uint32_t t = 0; t < L.block[0]; ++t) {
        const uint64_t data = tk::rd64(in + 8 * by);
        const uint32_t offset = tk::rd32(in + 8 * n + 4 * by), dim_size = tk::rd32(in + 12 * n + 4 * by), n_el = tk::rd32(in + 16 * n + 4 * by);
        const uint32_t data_offset = offset * dim_stride;
        const auto out_at = [&](uint32_t idx) { return output + uint64_t{static_cast<uint32_t>(data_offset + idx)} * es; };
        if (f.kind == tk::Kind::AlignedK) {
          const uint32_t ilp = vec / es > 0 ? vec / es : 16 / es;
          uint32_t input_offset = (bx * L.block[0] + t) * ilp;
          const uint32_t input_stride = L.grid[0] * L.block[0] * ilp;
          if (input_offset >= n_el) continue;
          while (input_offset + ilp <= n_el) {
            std::vector<uint32_t> e(ilp);
            for (uint32_t i = 0; i < ilp; ++i) e[i] = ref_offset(os, os + 4, dim_size, concat, input_offset + i, dims);
            VCHECK((data + uint64_t{input_offset} * es) % (uint64_t{ilp} * es) == 0);   // the aligned vector load
            for (uint32_t i = 0; i < ilp; ++i) move(data + uint64_t{input_offset + i} * es, out_at(e[i]));
            input_offset += input_stride;
          }
          while (input_offset < n_el) {
            move(data + uint64_t{input_offset} * es, out_at(ref_offset(os, os + 4, dim_size, concat, input_offset, dims)));
            input_offset++;
          }
          continue;
        }
        uint32_t tid = bx * L.block[0] + t;
        if (tid >= n_el) continue;
        const uint8_t* ins = in + (21 * n + 3) / 4 * 4 + 32 * (f.strides > 1 ? by : 0);
        uint32_t isz[4], ist[4];
        std::memcpy(isz, ins, 16), std::memcpy(ist, ins + 16, 16);
        const bool contig = f.kind == tk::Kind::Contig || in[20 * n + by];
        const uint32_t stride = L.grid[0] * L.block[0];
        while (tid < n_el) {
          const uint32_t e = ref_offset(os, os + 4, dim_size, concat, tid, dims);
          const uint32_t s = contig ? tid : ref_offset(isz, ist, dim_size, concat, tid, dims);
          move(data + uint64_t{s} * es, out_at(e));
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

// A torch.cat as Shape.cu's parallel_cat sets it up: k inputs along dimension d of an nd-dimensional contiguous output. Contiguous inputs
// (stride_size 1) or, for the plain kernel with stride_size = batch, inputs that are views (a slice of the last dimension, or a transpose)
// with their own sizes and strides.
struct Case {
  tk::Kind kind;
  uint32_t es, dims, batch, strides, vec;
  Launch L;
  uint64_t out, out_bytes;
};
Case make_case(std::mt19937_64& rng, MemoryManager& mm, uint64_t pool, uint64_t pool_bytes, uint64_t out, int iter) {
  Case c{};
  const int pick = static_cast<int>(rng() % 4);
  c.kind = pick == 0 ? tk::Kind::Contig : pick == 1 ? tk::Kind::AlignedK : tk::Kind::Plain;
  c.es = 1u << (rng() % 5);
  c.vec = rng() % 2 ? 16 : 8;
  const bool views = c.kind == tk::Kind::Plain && pick == 3;   // the non-contiguous cat: batch 64, a stride record per input
  c.batch = views ? 64 : 128;
  c.strides = views ? 64 : 1;
  const int nd = 1 + static_cast<int>(rng() % 4), d = static_cast<int>(rng() % static_cast<uint64_t>(nd));
  c.dims = static_cast<uint32_t>(nd);
  const uint32_t ilp = c.kind == tk::Kind::AlignedK ? (c.vec / c.es > 0 ? c.vec / c.es : 16 / c.es) : 1;
  uint32_t shape[4] = {1, 1, 1, 1};
  for (int i = 0; i < nd; ++i) shape[i] = 1 + static_cast<uint32_t>(rng() % 7);
  const uint32_t k = 1 + static_cast<uint32_t>(rng() % 5);
  std::vector<uint32_t> part(k);
  uint32_t along = 0;
  for (auto& p : part) p = iter % 13 == 0 && &p != &part[0] ? 0 : 1 + static_cast<uint32_t>(rng() % 5), along += p;
  shape[d] = along;
  uint32_t stride[4] = {1, 1, 1, 1}, numel = 1;
  for (int i = nd - 1; i >= 0; --i) stride[i] = numel, numel *= shape[i];
  uint32_t os[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  for (int i = 0; i < nd; ++i) os[i] = shape[i], os[4 + i] = stride[i];
  std::vector<uint8_t> meta(((21 * c.batch + 3) / 4 * 4 + 32 * c.strides + 7) / 8 * 8);
  for (auto& b : meta) b = static_cast<uint8_t>(rng());
  const size_t n = c.batch;
  uint32_t offset = 0;
  uint64_t at = pool;
  for (uint32_t y = 0; y < k; ++y) {
    uint32_t isz[4] = {1, 1, 1, 1}, ist[4] = {0, 0, 0, 0}, elems = 1;
    for (int i = 0; i < nd; ++i) isz[i] = i == d ? part[y] : shape[i], elems *= isz[i];
    uint64_t span = uint64_t{elems} * c.es;
    if (views) {
      // A view: either the first isz[nd-1] columns of a wider tensor (a slice, as q[..., rot:] is), or a transposed pair of dimensions.
      const uint32_t wide = isz[nd - 1] + static_cast<uint32_t>(rng() % 4);
      uint32_t s = 1;
      for (int i = nd - 1; i >= 0; --i) ist[i] = s, s *= (i == nd - 1 ? wide : isz[i]);
      if (nd >= 2 && rng() % 2) {
        // transpose the last two dimensions of a contiguous tensor of the swapped shape
        const uint32_t a = isz[nd - 2], b = isz[nd - 1];
        s = 1;
        uint32_t t[4];
        uint32_t tsz[4] = {isz[0], isz[1], isz[2], isz[3]};
        tsz[nd - 2] = b, tsz[nd - 1] = a;
        for (int i = nd - 1; i >= 0; --i) t[i] = s, s *= tsz[i];
        for (int i = 0; i < nd; ++i) ist[i] = t[i];
        std::swap(ist[nd - 2], ist[nd - 1]);
      }
      span = uint64_t{s} * c.es;
    }
    const uint8_t flag = views ? 0 : 1;
    std::memcpy(meta.data() + 8 * y, &at, 8);
    std::memcpy(meta.data() + 8 * n + 4 * y, &offset, 4);
    std::memcpy(meta.data() + 12 * n + 4 * y, &part[y], 4);
    const uint32_t ne = part[y] ? elems : 0;
    std::memcpy(meta.data() + 16 * n + 4 * y, &ne, 4);
    meta[20 * n + y] = flag;
    if (views) {
      std::memcpy(meta.data() + (21 * n + 3) / 4 * 4 + 32 * y, isz, 16);
      std::memcpy(meta.data() + (21 * n + 3) / 4 * 4 + 32 * y + 16, ist, 16);
    }
    offset += part[y];
    const uint64_t a = uint64_t{ilp} * c.es;
    at += (span + a - 1) / a * a + a * (rng() % 3);
  }
  VCHECK(at <= pool + pool_bytes);
  c.L.grid[0] = 1 + static_cast<uint32_t>(rng() % 9), c.L.grid[1] = k, c.L.grid[2] = 1;
  c.L.block[0] = c.kind == tk::Kind::AlignedK ? 128 : (rng() % 2 ? 512 : 32), c.L.block[1] = c.L.block[2] = 1;
  std::vector<uint8_t> o8(8), osb(32), cd(4), ds(4);
  const int32_t concat = d;
  std::memcpy(o8.data(), &out, 8), std::memcpy(osb.data(), os, 32), std::memcpy(cd.data(), &concat, 4), std::memcpy(ds.data(), &stride[d], 4);
  c.L.args = {o8, meta, osb, cd, ds};
  c.out = out, c.out_bytes = uint64_t{numel} * c.es;
  (void)mm;
  return c;
}
}  // namespace

VTEST(the_three_cat_kernels_are_taken_by_name) {
  for (uint32_t es : {1u, 2u, 4u, 8u, 16u})
    for (uint32_t dims = 1; dims <= 4; ++dims) {
      tk::Family f = tk::classify(name_of(tk::Kind::Plain, es, dims, 64, 64));
      VCHECK(f.kind == tk::Kind::Plain && f.es == es && f.dims == dims && f.batch == 64 && f.strides == 64 && f.ilp == 1);
      f = tk::classify(name_of(tk::Kind::Contig, es, dims, 128, 1));
      VCHECK(f.kind == tk::Kind::Contig && f.es == es && f.batch == 128 && f.strides == 1);
      f = tk::classify(name_of(tk::Kind::AlignedK, es, dims, 128, 1, 8));
      VCHECK(f.kind == tk::Kind::AlignedK && f.ilp == (8 / es > 0 ? 8 / es : 16 / es));
      f = tk::classify(name_of(tk::Kind::AlignedK, es, dims, 128, 1, 16));
      VCHECK(f.kind == tk::Kind::AlignedK && f.ilp == 16 / es);
    }
  // The vectorized kernel is 0033's; other kernels, other element sizes and odd template values are not taken.
  VCHECK(tk::classify("_ZN2at6native40_GLOBAL__N__f1f992fe_8_Shape_cu_49f7391c30CatArrayBatchedCopy_vectorizedINS1_10OpaqueTypeILj2EEEjLi3ELi128ELi1ELi16ELi8EEEvPcNS1_25CatArrInputTensorMetadataIT_T0_XT2_EXT3_EEENS1_16TensorSizeStrideIS8_Lj4EEEiS8_").kind == tk::Kind::None);
  VCHECK(tk::classify(name_of(tk::Kind::Plain, 3, 2, 128, 1)).kind == tk::Kind::None);
  VCHECK(tk::classify(name_of(tk::Kind::Plain, 2, 5, 128, 1)).kind == tk::Kind::None);
  VCHECK(tk::classify(name_of(tk::Kind::Plain, 2, 2, 128, 7)).kind == tk::Kind::None);
  VCHECK(tk::classify(name_of(tk::Kind::AlignedK, 2, 2, 128, 1, 4)).kind == tk::Kind::None);
  VCHECK(tk::classify(name_of(tk::Kind::Contig, 2, 2, 128, 1) + "x").kind == tk::Kind::None);
  VCHECK(tk::classify(std::string(kPrefix) + "19CatArrayBatchedCopyINS1_10OpaqueTypeILj2EEEjLi2ELi128ELi1EEEvPT_").kind == tk::Kind::None);
  // The kernel's __tmp/__handle symbols that sit next to it in the library are not kernels.
  VCHECK(tk::classify(name_of(tk::Kind::Contig, 2, 2, 128, 1) + "PN2at6native40_GLOBAL__N__f1f992fe_8_Shape_cu_49f7391c10OpaqueTypeILj2EEERNS1_25CatArrInputTensorMetadataIS3_jLi128ELi1EEERNS1_16TensorSizeStrideIjLj4EEEijE5__tmp").kind == tk::Kind::None);
}

VTEST(the_cat_on_the_host_leaves_the_bytes_the_kernels_leave) {
  std::mt19937_64 rng(0x53);
  MemoryManager mm{1ull << 28};
  const uint64_t pool_bytes = 8 << 20;
  const uint64_t pool = mm.alloc(pool_bytes), out = mm.alloc(4 << 20);
  randomize(mm, rng, pool, pool_bytes);
  int same[4] = {}, declined = 0, views = 0;
  for (int iter = 0; iter < 600; ++iter) {
    Case c = make_case(rng, mm, pool, pool_bytes, out, iter);
    const std::string name = name_of(c.kind, c.es, c.dims, c.batch, c.strides, c.vec);
    const tk::Family f = tk::classify(name);
    VCHECK(f.kind == c.kind);
    randomize(mm, rng, out, c.out_bytes + 64);
    const std::vector<uint8_t> before = bytes_at(mm, out, c.out_bytes + 64);
    tk::Plan plan;
    if (tk::consider(name, &mm, c.L.grid, c.L.block, c.L.args, &plan) != tk::Outcome::Host || !tk::run(name, plan, mm)) {
      VCHECK(bytes_at(mm, out, c.out_bytes + 64) == before);
      ++declined;
      continue;
    }
    const std::vector<uint8_t> host = bytes_at(mm, out, c.out_bytes + 64);
    mm.write(out, before.data(), c.out_bytes + 64);
    ref_kernel(mm, f, c.L, c.vec);
    VCHECK(bytes_at(mm, out, c.out_bytes + 64) == host);
    ++same[static_cast<int>(c.kind)];
    views += c.strides > 1;
  }
  VCHECK(declined == 0);
  VCHECK(same[static_cast<int>(tk::Kind::Plain)] > 200 && same[static_cast<int>(tk::Kind::Contig)] > 100 && same[static_cast<int>(tk::Kind::AlignedK)] > 100 && views > 100);
}

// The launches of Qwen4's decode (docs/qwen4-cat.md), at their shapes: the convolution state of a linear-attention layer (bf16
// [1, C, 3] ++ [1, C, 1] along the last dimension: slices of 6 and 2 bytes), and the partial rotary embedding (the rotated quarter of a head
// ++ the rest, which is a slice of q).
VTEST(the_decode_launches_of_qwen4) {
  std::mt19937_64 rng(0x54);
  MemoryManager mm{1ull << 28};
  const uint64_t a = mm.alloc(1 << 20), b = mm.alloc(1 << 20), out = mm.alloc(1 << 20);
  randomize(mm, rng, a, 1 << 20), randomize(mm, rng, b, 1 << 20);
  struct Q {
    tk::Kind kind;
    uint32_t c, w0, w1, wide0;   // channels; widths along the last dimension; the row length input 0 is a slice of (0: contiguous)
  };
  for (const Q q : {Q{tk::Kind::AlignedK, 8192, 3, 1, 0}, Q{tk::Kind::Contig, 8192, 3, 1, 0}, Q{tk::Kind::Plain, 16 * 2, 64, 192, 256}}) {
    const bool views = q.wide0 != 0;
    const uint32_t batch = views ? 64 : 128, strides = views ? 64 : 1, es = 2;
    const std::string name = name_of(q.kind, es, 3, batch, strides, 8);
    const tk::Family f = tk::classify(name);
    VCHECK(f.kind == q.kind);
    Launch L;
    L.grid[0] = 264, L.grid[1] = 2, L.grid[2] = 1, L.block[0] = q.kind == tk::Kind::AlignedK ? 128 : 512, L.block[1] = L.block[2] = 1;
    std::vector<uint8_t> meta(((21 * batch + 3) / 4 * 4 + 32 * strides + 7) / 8 * 8, 0xA5);
    const uint32_t w = q.w0 + q.w1, offs[2] = {0, q.w0}, dimsz[2] = {q.w0, q.w1}, ne[2] = {q.c * q.w0, q.c * q.w1};
    const uint64_t ptr[2] = {a, b};
    for (int y = 0; y < 2; ++y) {
      std::memcpy(meta.data() + 8 * y, &ptr[y], 8);
      std::memcpy(meta.data() + 8 * batch + 4 * y, &offs[y], 4);
      std::memcpy(meta.data() + 12 * batch + 4 * y, &dimsz[y], 4);
      std::memcpy(meta.data() + 16 * batch + 4 * y, &ne[y], 4);
      meta[20 * batch + y] = views ? 0 : 1;
      if (views) {
        const uint32_t isz[4] = {1, q.c, dimsz[y], 1}, ist[4] = {q.c * (y == 0 ? q.wide0 : q.w1), y == 0 ? q.wide0 : q.w1, 1, 1};
        std::memcpy(meta.data() + (21 * batch + 3) / 4 * 4 + 32 * y, isz, 16);
        std::memcpy(meta.data() + (21 * batch + 3) / 4 * 4 + 32 * y + 16, ist, 16);
      }
    }
    const uint32_t os[8] = {1, q.c, w, 1, q.c * w, w, 1, 1};
    const int32_t concat = 2;
    const uint32_t dim_stride = 1;
    std::vector<uint8_t> o8(8), osb(32), cd(4), ds(4);
    std::memcpy(o8.data(), &out, 8), std::memcpy(osb.data(), os, 32), std::memcpy(cd.data(), &concat, 4), std::memcpy(ds.data(), &dim_stride, 4);
    L.args = {o8, meta, osb, cd, ds};
    const uint64_t out_bytes = uint64_t{q.c} * w * es;
    randomize(mm, rng, out, out_bytes + 64);
    const std::vector<uint8_t> before = bytes_at(mm, out, out_bytes + 64);
    tk::Plan plan;
    VCHECK(tk::consider(name, &mm, L.grid, L.block, L.args, &plan) == tk::Outcome::Host);
    VCHECK(tk::run(name, plan, mm));
    const std::vector<uint8_t> host = bytes_at(mm, out, out_bytes + 64);
    mm.write(out, before.data(), out_bytes + 64);
    ref_kernel(mm, f, L, 8);
    VCHECK(bytes_at(mm, out, out_bytes + 64) == host);
  }
}

VTEST(launches_the_host_path_cannot_answer_for_are_left_to_the_simulator) {
  std::mt19937_64 rng(0x55);
  MemoryManager mm{1ull << 28};
  const uint64_t pool_bytes = 8 << 20;
  const uint64_t pool = mm.alloc(pool_bytes), out = mm.alloc(4 << 20);
  randomize(mm, rng, pool, pool_bytes);
  int tried = 0;
  for (int iter = 1; tried < 40; ++iter) {
    Case c = make_case(rng, mm, pool, pool_bytes, out, iter);
    const std::string name = name_of(c.kind, c.es, c.dims, c.batch, c.strides, c.vec);
    tk::Plan plan;
    if (tk::consider(name, &mm, c.L.grid, c.L.block, c.L.args, &plan) != tk::Outcome::Host) continue;
    const size_t n = c.batch;
    const auto no = [&](const Launch& M) { return tk::consider(name, &mm, M.grid, M.block, M.args, &plan) != tk::Outcome::Host; };
    // An input that overlaps the output.
    Launch M = c.L;
    std::memcpy(M.args[1].data(), &out, 8);
    VCHECK(no(M));
    // An output pointer off the element's alignment (es > 1), an input pointer off the vector's (alignedK).
    if (c.es > 1) {
      M = c.L;
      const uint64_t odd = out + 1;
      std::memcpy(M.args[0].data(), &odd, 8);
      VCHECK(no(M));
    }
    if (c.kind == tk::Kind::AlignedK && tk::classify(name).ilp > 1) {
      M = c.L;
      const uint64_t p = tk::rd64(M.args[1].data()) + c.es;
      std::memcpy(M.args[1].data(), &p, 8);
      VCHECK(no(M));
    }
    // More inputs than the batch holds, a 2-D block, a metadata of the wrong size.
    M = c.L, M.grid[1] = static_cast<uint32_t>(n) + 1;
    VCHECK(no(M));
    M = c.L, M.block[1] = 2;
    VCHECK(no(M));
    M = c.L, M.args[1].resize(M.args[1].size() + 8);
    VCHECK(no(M));
    // Two inputs sent to one place (the second input's offset set to the first's).
    if (c.L.grid[1] > 1 && tk::rd32(c.L.args[1].data() + 16 * n + 4) && tk::rd32(c.L.args[1].data() + 16 * n)) {
      M = c.L;
      std::memset(M.args[1].data() + 8 * n + 4, 0, 4);
      VCHECK(no(M));
    }
    // A zero size the kernel would divide by (the cat dimension of input 0, when it is not the outermost one).
    if (tk::rd32(c.L.args[3].data()) >= 1 && tk::rd32(c.L.args[1].data() + 16 * n)) {
      M = c.L;
      std::memset(M.args[1].data() + 12 * n, 0, 4);
      VCHECK(no(M));
    }
    // An index that would wrap: a grid so wide that tid + stride leaves 32 bits.
    M = c.L, M.grid[0] = 0xffffffffu / M.block[0] + 1;
    VCHECK(no(M));
    // An isContiguous flag that is not a bool.
    M = c.L, M.args[1][20 * n] = 2;
    if (tk::rd32(c.L.args[1].data() + 16 * n)) VCHECK(no(M));
    ++tried;
  }
}

VTEST(a_kernel_whose_host_result_differs_from_the_simulators_is_turned_off) {
  std::mt19937_64 rng(0x56);
  MemoryManager mm{1ull << 28};
  const uint64_t pool_bytes = 8 << 20;
  const uint64_t pool = mm.alloc(pool_bytes), out = mm.alloc(4 << 20);
  randomize(mm, rng, pool, pool_bytes);
  Case c;
  tk::Plan plan;
  std::string name;
  for (int iter = 1;; ++iter) {
    c = make_case(rng, mm, pool, pool_bytes, out, iter);
    if (c.kind != tk::Kind::Contig || c.out_bytes < 8) continue;
    name = name_of(c.kind, c.es, c.dims, c.batch, c.strides) + "";
    if (tk::consider(name, &mm, c.L.grid, c.L.block, c.L.args, &plan) == tk::Outcome::Host) break;
  }
  // A simulator that left what the kernel leaves: the record stays good.
  ref_kernel(mm, tk::classify(name), c.L, c.vec);
  tk::check(name, plan, mm);
  VCHECK(tk::consider(name, &mm, c.L.grid, c.L.block, c.L.args, &plan) == tk::Outcome::Host);
  // One that left one other byte.
  uint8_t b;
  mm.read(plan.dst + 3, &b, 1);
  b ^= 0x80;
  mm.write(plan.dst + 3, &b, 1);
  tk::check(name, plan, mm);
  VCHECK(tk::consider(name, &mm, c.L.grid, c.L.block, c.L.args, &plan) == tk::Outcome::No);
  // Other kernels are not touched by that.
  const std::string other = name_of(tk::Kind::Plain, c.es, c.dims, 128, 1);
  VCHECK(tk::classify(other).kind == tk::Kind::Plain);
  VCHECK(tk::state().kernels.find(other) == tk::state().kernels.end() || !tk::state().kernels.find(other)->second.st.bad);
}

VTEST_MAIN
