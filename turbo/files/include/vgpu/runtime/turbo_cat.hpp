// CPU turbo, patch 0053 (round 22, docs/qwen4-cat.md): PyTorch's three other torch.cat kernels as host memory operations.
//
// Patch 0033 (turbo_copy.hpp) takes CatArrayBatchedCopy_vectorized, the cat whose every input and output slice is a multiple of 16 bytes.
// The other three kernels of Shape.cu's parallel_cat stayed in the simulator: in Qwen4's generate() decode they are the cats of a
// linear-attention layer's convolution state (conv_state + one new column, slices of 6 or 8 bytes) and of the partial rotary embedding (a
// non-contiguous half of q and k). Each is a pure move of elements: out[dataOffset + f(tid)] = in[g(tid)], no arithmetic on the value.
//
// The approach is 0033's, and so is the code it reuses (turbo_copy::view_bytes, rd32/rd64, kMaxSpan). A kernel is taken by its mangled
// name; its arguments are read by the layout the template gives them; a launch is admitted only when every element's destination is
// written once, the destinations are one run, no input overlaps the output, and no index wraps; anything else is left to the simulator. The
// first launches of every kernel (two by default, VGPU_TURBO_CAT_VERIFY=<n>|all) are simulated as before and the host result is compared
// with what the simulator wrote; one differing byte turns the path off for that kernel for the rest of the process and says so on stderr.
//
// Families (PyTorch 2.14.1 aten/src/ATen/native/cuda/Shape.cu; T is OpaqueType<es>, IndexType unsigned):
//   Plain     CatArrayBatchedCopy<T, unsigned, Dims, batch, stride_size>: an input is read at CatArrIndexToOffset of its own sizes and
//             strides unless its isContiguous flag is set. The non-contiguous cat (stride_size 64, batch 64) and the contiguous one whose
//             inputs are not 16-byte aligned.
//   Contig    CatArrayBatchedCopy_contig<T, unsigned, Dims, batch, stride_size>: input element tid is data[tid].
//   AlignedK  CatArrayBatchedCopy_alignedK_contig<T, unsigned, Dims, batch, stride_size, vec>: as Contig, kILP elements a thread at a time
//             (one aligned vector load), then the tail one at a time. The same element map; the vector load needs a kILP*es aligned input.
// All three are (T* output, CatArrInputTensorMetadata<T, unsigned, batch, stride_size> inputs, TensorSizeStride<unsigned, 4> os,
// int concatDim, unsigned dimStride); block (x, y) works on input y; the threads share its elements by a grid-stride loop, so every
// element of every input is moved once whatever the grid's x.
//
// Counters: a launch taken here reports none. With VGPU_COUNTERS or VGPU_COUNTERS_FILE set the path is off, so a profile is whole.
// VGPU_TURBO_CAT=0 turns the path off; VGPU_TURBO_CAT_TRACE=1 prints, at exit, what was taken, verified and declined per kernel.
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
#include "vgpu/runtime/turbo_copy.hpp"

namespace vgpu::turbo_cat {

using turbo_copy::kMaxSpan;
using turbo_copy::parse_li;
using turbo_copy::rd32;
using turbo_copy::rd64;
using turbo_copy::view_bytes;

enum class Kind : uint8_t { None, Plain, Contig, AlignedK };

struct Family {
  Kind kind = Kind::None;
  uint32_t es = 0;        // element bytes (OpaqueType<es>)
  uint32_t dims = 0;      // the template's Dims (the loop of CatArrIndexToOffset)
  uint32_t batch = 0;     // inputs the metadata holds
  uint32_t strides = 0;   // stride_size: TensorSizeStride records the metadata holds
  uint32_t ilp = 1;       // AlignedK: elements a thread moves at a time (kILP)
};

inline const char* kind_name(Kind k) { return k == Kind::Plain ? "plain" : k == Kind::Contig ? "contig" : k == Kind::AlignedK ? "alignedK" : "none"; }

// The family of a kernel, from its mangled name alone:
// _ZN2at6native<n>_GLOBAL__N__<hash>_8_Shape_cu_<hash><len><kernel>INS1_10OpaqueTypeILj<es>EEEjLi<Dims>ELi<batch>ELi<strides>E[Li<vec>E]EEvPT_<tail>
inline Family classify(std::string_view name) {
  Family f;
  if (name.substr(0, 13) != "_ZN2at6native") return f;
  struct K {
    std::string_view mark;
    Kind kind;
  };
  static constexpr K kernels[] = {
      {"19CatArrayBatchedCopyINS1_10OpaqueTypeILj", Kind::Plain},
      {"26CatArrayBatchedCopy_contigINS1_10OpaqueTypeILj", Kind::Contig},
      {"35CatArrayBatchedCopy_alignedK_contigINS1_10OpaqueTypeILj", Kind::AlignedK},
  };
  constexpr std::string_view tail = "EEvPT_NS1_25CatArrInputTensorMetadataIS5_T0_XT2_EXT3_EEENS1_16TensorSizeStrideIS8_Lj4EEEiS8_";
  for (const K& k : kernels) {
    const size_t c = name.find(k.mark);
    if (c == std::string_view::npos || name.find("_Shape_cu_") > c) continue;
    size_t at = c + k.mark.size();
    uint64_t es = 0;
    size_t digits = 0;
    while (at < name.size() && name[at] >= '0' && name[at] <= '9' && digits < 3) es = es * 10 + static_cast<uint64_t>(name[at++] - '0'), ++digits;
    if (!digits || name.substr(at, 4) != "EEEj") return f;
    at += 4;
    uint32_t dims = 0, batch = 0, strides = 0, vec = 0;
    if (!parse_li(name, &at, &dims) || !parse_li(name, &at, &batch) || !parse_li(name, &at, &strides)) return f;
    if (k.kind == Kind::AlignedK && !parse_li(name, &at, &vec)) return f;
    if (name.substr(at) != tail) return f;
    if (!(es == 1 || es == 2 || es == 4 || es == 8 || es == 16) || dims < 1 || dims > 4 || batch < 1 || batch > 1024) return f;
    if (!(strides == 1 || strides == batch)) return f;
    uint32_t ilp = 1;
    if (k.kind == Kind::AlignedK) {
      if (!(vec == 8 || vec == 16)) return f;
      // constexpr int kILP = aligned_vec_load_bytes / sizeof(T) > 0 ? aligned_vec_load_bytes / sizeof(T) : ALIGNED_VEC_LOAD_BYTES_16/sizeof(T);
      ilp = vec / es > 0 ? vec / static_cast<uint32_t>(es) : 16 / static_cast<uint32_t>(es);
    }
    f.kind = k.kind, f.es = static_cast<uint32_t>(es), f.dims = dims, f.batch = batch, f.strides = strides, f.ilp = ilp;
    return f;
  }
  return f;
}

// The bytes of CatArrInputTensorMetadata<T, unsigned, batch, strides>: input[batch] (8), offset, dimSize, nElements[batch] (4 each),
// isContiguous[batch] (1), then tensorStride[strides] (TensorSizeStride<unsigned, 4>: 32 bytes, 4-aligned); the struct is 8-aligned.
inline size_t meta_bytes(const Family& f) { return ((size_t{21} * f.batch + 3) / 4 * 4 + size_t{32} * f.strides + 7) / 8 * 8; }
inline size_t stride_at(const Family& f) { return (size_t{21} * f.batch + 3) / 4 * 4; }

// CatArrIndexToOffset<unsigned, Dims>::compute, in the kernel's unsigned 32-bit arithmetic. False where the kernel would divide by zero.
inline bool cat_offset(const uint32_t* size, const uint32_t* stride, uint32_t dims, uint32_t dim_size, int32_t concat, uint32_t linear, uint32_t* out) {
  uint32_t offset = 0;
  for (int i = static_cast<int>(dims) - 1; i >= 1; --i) {
    const uint32_t cur = i == concat ? dim_size : size[i];
    if (!cur) return false;
    const uint32_t next = linear / cur;
    offset += (linear - cur * next) * stride[i];
    linear = next;
  }
  *out = offset + linear * stride[0];
  return true;
}

// One admitted launch: element j of input y goes from in[y] + src[k] * es to dst + slot[k] * es (k counting the elements input after
// input); the slots are a permutation of [0, n).
struct Plan {
  Kind kind = Kind::None;
  uint32_t es = 0;
  uint64_t n = 0;     // elements written
  uint64_t dst = 0;   // device address of the lowest element written
  struct Input {
    uint64_t ptr = 0;
    uint32_t count = 0;   // elements moved
    uint64_t span = 0;    // bytes from ptr the launch reads
  };
  std::vector<Input> inputs;
  std::vector<uint32_t> slot, src;
};

inline bool plan_cat(const Family& f, const uint32_t grid[3], const uint32_t block[3], const std::vector<std::vector<uint8_t>>& args, Plan* p) {
  if (f.kind == Kind::None || args.size() != 5 || args[0].size() != 8 || args[1].size() != meta_bytes(f) || args[2].size() != 32 || args[3].size() != 4 ||
      args[4].size() != 4)
    return false;
  if (grid[0] < 1 || grid[1] < 1 || grid[1] > f.batch || grid[2] != 1 || block[0] < 1 || block[0] > 1024 || block[1] != 1 || block[2] != 1) return false;
  const uint64_t step = uint64_t{grid[0]} * block[0] * f.ilp;   // what a thread's index grows by each turn of the loop
  if (step > 0xffffffffull) return false;
  const uint8_t* m = args[1].data();
  const size_t nb = f.batch;
  uint32_t os[8];
  std::memcpy(os, args[2].data(), 32);
  const int32_t concat = static_cast<int32_t>(rd32(args[3].data()));
  const uint32_t dim_stride = rd32(args[4].data());
  const uint64_t output = rd64(args[0].data());
  const uint32_t es = f.es;
  if (output % es) return false;
  *p = Plan{};
  p->kind = f.kind, p->es = es;
  uint64_t lo = ~0ull, hi = 0, total = 0;
  for (uint32_t y = 0; y < grid[1]; ++y) {
    const uint64_t ptr = rd64(m + 8 * y);
    const uint32_t offset = rd32(m + 8 * nb + 4 * y), dim_size = rd32(m + 12 * nb + 4 * y), count = rd32(m + 16 * nb + 4 * y);
    const uint8_t contig_flag = m[20 * nb + y];
    Plan::Input in{ptr, count, 0};
    if (!count) {
      p->inputs.push_back(in);
      continue;
    }
    if (uint64_t{count} + step > 0xffffffffull) return false;   // a thread's index could wrap
    if (ptr % (uint64_t{es} * f.ilp)) return false;              // the kernel's loads would be misaligned
    // Only the plain kernel reads the input's own sizes and strides, and only when isContiguous is false.
    if (contig_flag > 1) return false;
    const bool gather = f.kind == Kind::Plain && !contig_flag;
    uint32_t ins[8];
    std::memcpy(ins, m + stride_at(f) + 32 * (f.strides > 1 ? y : 0), 32);
    const uint32_t data_offset = offset * dim_stride;
    total += count;
    if (total > (1u << 26)) return false;
    uint32_t max_src = 0;
    for (uint32_t tid = 0; tid < count; ++tid) {
      uint32_t e = 0, s = tid;
      if (!cat_offset(os, os + 4, f.dims, dim_size, concat, tid, &e)) return false;
      if (gather && !cat_offset(ins, ins + 4, f.dims, dim_size, concat, tid, &s)) return false;
      const uint32_t slot = data_offset + e;   // output[dataOffset + elementOffset]: an unsigned 32-bit index
      p->slot.push_back(slot);
      p->src.push_back(s);
      lo = std::min<uint64_t>(lo, slot), hi = std::max<uint64_t>(hi, slot), max_src = std::max(max_src, s);
    }
    in.span = (uint64_t{max_src} + 1) * es;
    p->inputs.push_back(in);
  }
  if (!total || hi - lo + 1 != total) return false;
  thread_local std::vector<uint8_t> seen;
  seen.assign(total, 0);
  for (uint32_t& slot : p->slot) {
    slot -= static_cast<uint32_t>(lo);
    if (seen[slot]++) return false;   // two elements for one place
  }
  p->n = total;
  p->dst = output + lo * es;
  const uint64_t out_bytes = total * es;
  if (p->dst < output || p->dst + out_bytes < p->dst) return false;
  for (const Plan::Input& c : p->inputs) {
    if (!c.count) continue;
    if (c.ptr + c.span < c.ptr || (p->dst < c.ptr + c.span && c.ptr < p->dst + out_bytes)) return false;   // an input overlaps the output
  }
  return true;
}

// What the launch would leave in its output, in `out` (n * es bytes). False where device memory does not let the host path answer for the
// simulator (a range view_run declines: a fault armed, a host mapping, not one ordinary allocation).
inline bool compute(const Plan& p, const MemoryManager& mem, std::vector<uint8_t>& out) {
  thread_local std::vector<uint8_t> src_tmp;
  thread_local std::vector<MemoryManager::ViewPiece> pieces;
  const uint64_t out_bytes = p.n * p.es;
  if (out_bytes > kMaxSpan) return false;
  if (!mem.view_run(p.dst, out_bytes, &pieces)) return false;
  out.resize(out_bytes);
  const uint32_t es = p.es;
  size_t at = 0;
  for (const Plan::Input& c : p.inputs) {
    if (!c.count) continue;
    if (c.span > kMaxSpan) return false;
    const uint8_t* src = view_bytes(mem, c.ptr, c.span, src_tmp);
    if (!src) return false;
    for (uint32_t v = 0; v < c.count;) {
      // A run of elements whose places and sources both follow one another is one copy.
      uint32_t run = 1;
      while (v + run < c.count && p.slot[at + run] == p.slot[at] + run && p.src[at + run] == p.src[at] + run) ++run;
      std::memcpy(out.data() + uint64_t{p.slot[at]} * es, src + uint64_t{p.src[at]} * es, uint64_t{run} * es);
      v += run, at += run;
    }
  }
  return true;
}

// ---- the runtime's side: the per-kernel record and the switches (as 0033) -------------------------------------------------------------

struct Stats {
  uint64_t taken = 0, bytes = 0, verified = 0, declined_plan = 0, declined_memory = 0;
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
    if (const char* e = std::getenv("VGPU_TURBO_CAT"); e && e[0] == '0') on = false;
    if (const char* e = std::getenv("VGPU_COUNTERS"); e && e[0] && e[0] != '0') on = false;
    if (const char* e = std::getenv("VGPU_COUNTERS_FILE"); e && e[0]) on = false;
    if (const char* e = std::getenv("VGPU_TURBO_CAT_TRACE"); e && e[0] && e[0] != '0') trace = true;
    if (const char* e = std::getenv("VGPU_TURBO_CAT_VERIFY"); e && e[0]) verify = std::strcmp(e, "all") == 0 ? ~0ull : std::strtoull(e, nullptr, 10);
  }
  ~State() {
    if (!trace) return;
    for (const auto& [name, e] : kernels) {
      if (e.family.kind == Kind::None) continue;
      std::fprintf(stderr, "[vgpu] turbo_cat: %s taken=%llu bytes=%llu verified=%llu declined_plan=%llu declined_memory=%llu%s  %.200s\n", kind_name(e.family.kind),
                   static_cast<unsigned long long>(e.st.taken), static_cast<unsigned long long>(e.st.bytes), static_cast<unsigned long long>(e.st.verified),
                   static_cast<unsigned long long>(e.st.declined_plan), static_cast<unsigned long long>(e.st.declined_memory), e.st.bad ? " OFF(mismatch)" : "",
                   name.c_str());
    }
  }
};
inline State& state() {
  static State s;
  return s;
}

enum class Outcome : uint8_t { No, Host, Verify };

// As turbo_copy::consider: Host, the caller makes the simulator's launch checks and calls run(); Verify, simulate and then check(); No.
inline Outcome consider(const std::string& name, const void* module, const uint32_t grid[3], const uint32_t block[3], const std::vector<std::vector<uint8_t>>& args,
                        Plan* plan) {
  State& s = state();
  if (!s.on) return Outcome::No;
  std::lock_guard<std::mutex> g(s.mu);
  auto it = s.kernels.find(name);
  if (it == s.kernels.end()) it = s.kernels.emplace(name, Entry{classify(name), module, 0, {}}).first;
  Entry& e = it->second;
  if (e.family.kind == Kind::None || e.st.bad) return Outcome::No;
  if (e.module != module) e.module = module, e.verified = 0;   // another module's kernel of this name: verified again
  const bool verify = e.verified < s.verify;
  if (!plan_cat(e.family, grid, block, args, plan)) {
    ++e.st.declined_plan;
    return Outcome::No;
  }
  return verify ? Outcome::Verify : Outcome::Host;
}

// The launch of a plan consider() answered Host for. True: device memory holds the launch's result. False: nothing was written, simulate.
inline bool run(const std::string& name, const Plan& plan, MemoryManager& mem) {
  State& s = state();
  thread_local std::vector<uint8_t> out;
  const bool ok = compute(plan, mem, out);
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
  if (!compute(plan, mem, want)) return;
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
    std::fprintf(stderr, "[vgpu] turbo_cat: the host result of %s differs from the simulator's; the kernel is simulated from here on (please report this)\n",
                 name.c_str());
  e.st.bad = true;
}

}  // namespace vgpu::turbo_cat
