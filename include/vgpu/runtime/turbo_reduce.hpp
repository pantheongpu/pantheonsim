// CPU turbo, patch 0055 (round 25, docs/qwen4-qgen.md): PyTorch's reduce_kernel for a float sum and a bool any/all, on the host.
//
// transformers' generate() decodes Qwen4's linear-attention layers through torch_recurrent_gated_delta_rule, whose
// (state * k).sum(dim=-2) and (state * q).sum(dim=-2) are reduce_kernel launches over [1, 32, 128, 128] floats (60 a token), and its
// MinNewTokensLengthLogitsProcessor builds an isin() over the 248,320-token vocabulary each step, an any(-1) over [248320, 2] bools. In
// turbo both ran in the simulator (78 ms a token each at 16 threads). This file is the arithmetic of those launches; turbo_copy.hpp
// recognises them, reads their arguments, checks the first launches against the simulator and writes the result.
//
// The kernel: at::native::reduce_kernel<nt, output_vec_size, ReduceOp<scalar_t, func_wrapper_t<...>, unsigned, out_t, vt0,
// input_vec_size>>(ReduceOp) of ATen/native/cuda/Reduce.cuh (PyTorch 2.14.1, read from the wheel's headers). Its one argument is the
// ReduceOp object: {ops (an empty functor), arg_t ident, ReduceConfig (14 ints, bool vectorize_input, int output_vec_size),
// OffsetCalculator<1, uint32_t> input_calc, OffsetCalculator<2, uint32_t> output_calc, src, dst[2], acc_buf, cta_buf, semaphores,
// int64 base_idx, bool accumulate, bool final_output, int noutputs}. Nothing is inferred: the launch's own config says how the threads
// split the inputs and outputs, and the host does what each thread does, in the order Reduce.cuh gives:
//   - thread_reduce: input_vectorized_thread_reduce_impl (the aligned head, input_vec_size accumulators over vectors, the tail) or
//     thread_reduce_impl (vt0 accumulators of output_vec_size lanes, each loading calc(idx)/output_vec_size as a vector, the tail), then
//     the accumulators combined 0, 1, 2, ... in turn;
//   - block_x_reduce: the shared-memory halving down to a warp when blockDim.x > 32, then the shuffle tree (offsets dim_x/2 ... 1);
//   - block_y_reduce: the shared-memory halving over threadIdx.y;
//   - the store of the threads with threadIdx.x == 0 (x reduction) and threadIdx.y == 0 (y reduction).
// So a float sum gets the kernel's own order of additions, not an assumed one. A bool any/all is order-free (|| and && are exact), so it
// is computed as the OR (AND) of every input of an output, after checking that the config's threads cover every input once.
//
// Left to the simulator (plan() false): a global (cross-block) reduction (ctas_per_output > 1, its staging buffer and semaphores), an
// accumulation buffer, accumulate, a non-final output, two outputs, a grid or block that is not the config's, an output that is not
// contiguous, an input or output offset that could leave 31 bits, a thread with no inputs that would take part in a reduction (its
// value is undefined), and, for bool, a vectorized input. compute() further declines a NaN in a float result (the device's NaN payload
// is not modelled) and a bool input byte that is not 0 or 1.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

namespace vgpu::turbo_reduce {

inline constexpr int kMaxDims = 25;

enum class Op : uint8_t { None, SumF32, OrBool, AndBool };

struct Family {
  Op op = Op::None;
  uint32_t nt = 0, ovs = 0, vt0 = 0, ivs = 0;   // reduce_kernel<nt, ovs>, ReduceOp<..., vt0, input_vec_size>
};

inline bool parse_num(std::string_view s, size_t* at, uint32_t* out) {
  size_t i = *at;
  uint64_t v = 0;
  size_t digits = 0;
  while (i < s.size() && s[i] >= '0' && s[i] <= '9' && digits < 6) v = v * 10 + static_cast<uint64_t>(s[i++] - '0'), ++digits;
  if (!digits) return false;
  *at = i;
  *out = static_cast<uint32_t>(v);
  return true;
}
inline bool eat(std::string_view s, size_t* at, std::string_view lit) {
  if (s.substr(*at, lit.size()) != lit) return false;
  *at += lit.size();
  return true;
}

// _ZN2at6native13reduce_kernelILi<nt>ELi<ovs>ENS0_8ReduceOpI<body>EEEEEvT1_ with body
//   fNS0_14func_wrapper_tIfZNS0_11sum_functorIfffEclERNS_14TensorIteratorEEUlffE_EEjfLi<vt0>ELi<ivs>
//   bNS0_14func_wrapper_tIbZZZNS0_14or_kernel_cudaERNS_14TensorIteratorEENKUlvE_clEvENKUlvE<k>_clEvEUlbbE_EEjbLi<vt0>ELi<ivs>   (and_kernel_cuda: 15and)
inline Family classify(std::string_view name) {
  Family f;
  size_t at = 0;
  uint32_t nt = 0, ovs = 0, vt0 = 0, ivs = 0;
  if (!eat(name, &at, "_ZN2at6native13reduce_kernelILi") || !parse_num(name, &at, &nt) || !eat(name, &at, "ELi") || !parse_num(name, &at, &ovs) ||
      !eat(name, &at, "ENS0_8ReduceOpI"))
    return f;
  Op op = Op::None;
  if (eat(name, &at, "fNS0_14func_wrapper_tIfZNS0_11sum_functorIfffEclERNS_14TensorIteratorEEUlffE_EEjfLi")) {
    op = Op::SumF32;
  } else {
    bool is_or = false;
    if (eat(name, &at, "bNS0_14func_wrapper_tIbZZZNS0_14or_kernel_cudaERNS_14TensorIteratorEENKUlvE_clEvENKUlvE")) is_or = true;
    else if (!eat(name, &at, "bNS0_14func_wrapper_tIbZZZNS0_15and_kernel_cudaERNS_14TensorIteratorEENKUlvE_clEvENKUlvE")) return f;
    uint32_t k = 0;
    if (!parse_num(name, &at, &k) || !eat(name, &at, "_clEvEUlbbE_EEjbLi")) return f;
    op = is_or ? Op::OrBool : Op::AndBool;
  }
  if (!parse_num(name, &at, &vt0) || !eat(name, &at, "ELi") || !parse_num(name, &at, &ivs) || !eat(name, &at, "EEEEEvT1_") || at != name.size()) return f;
  if (!(ovs == 1 || ovs == 2 || ovs == 4) || !(vt0 >= 1 && vt0 <= 8) || !(ivs == 1 || ivs == 2 || ivs == 4 || ivs == 8) || nt < 32 || nt > 1024) return f;
  f.op = op, f.nt = nt, f.ovs = ovs, f.vt0 = vt0, f.ivs = ivs;
  return f;
}

// OffsetCalculator<nargs, uint32_t>: dims, IntDivider sizes_[25] {divisor, m1, shift}, strides_[25][nargs] (bytes).
struct Calc {
  int dims = 0;
  uint32_t size[kMaxDims] = {};
  uint32_t stride[kMaxDims][2] = {};
  uint64_t reach[2] = {};   // the largest offset get() can give, per argument
  // OffsetCalculator::get(idx)[arg] for idx < 2^31 (the dividers are checked canonical, so div() is the quotient); uint32 as the kernel.
  uint32_t get(uint32_t idx, int arg) const {
    uint32_t off = 0;
    for (int d = 0; d < dims; ++d) {
      const uint32_t q = idx / size[d];
      off += (idx - q * size[d]) * stride[d][arg];
      idx = q;
    }
    return off;
  }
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
inline bool divider_ok(uint32_t divisor, uint32_t m1, uint32_t shift) {
  if (divisor < 1 || divisor > 0x7fffffffu) return false;
  uint32_t s = 0;
  for (; s < 32; ++s)
    if ((1u << s) >= divisor) break;
  if (s >= 32) return false;
  const uint64_t one = 1;
  const uint64_t magic = ((one << 32) * ((one << s) - divisor)) / divisor + 1;
  return magic <= 0xffffffffull && m1 == static_cast<uint32_t>(magic) && shift == s;
}
// False for a calculator whose dividers are not PyTorch's, or whose offsets could leave 31 bits.
inline bool read_calc(const uint8_t* a, int nargs, bool allow_zero_dims, Calc* c) {
  const int32_t dims = static_cast<int32_t>(rd32(a));
  if (dims < (allow_zero_dims ? 0 : 1) || dims > kMaxDims) return false;
  c->dims = dims;
  c->reach[0] = c->reach[1] = 0;
  for (int d = 0; d < dims; ++d) {
    const uint8_t* s = a + 4 + 12 * d;
    if (!divider_ok(rd32(s), rd32(s + 4), rd32(s + 8))) return false;
    c->size[d] = rd32(s);
    for (int g = 0; g < nargs; ++g) {
      c->stride[d][g] = rd32(a + 4 + kMaxDims * 12 + (static_cast<size_t>(d) * static_cast<size_t>(nargs) + static_cast<size_t>(g)) * 4);
      c->reach[g] += uint64_t{c->size[d] - 1} * c->stride[d][g];
      if (c->reach[g] > 0x3fffffffull) return false;
    }
  }
  return true;
}
inline constexpr size_t calc_bytes(int nargs) { return 4 + size_t{kMaxDims} * 12 + size_t{kMaxDims} * static_cast<size_t>(nargs) * 4; }

// ReduceConfig.
struct Config {
  int32_t element_size_bytes = 0, num_inputs = 0, num_outputs = 0, step_input = 0, step_output = 0, ctas_per_output = 0;
  int32_t input_mult[3] = {}, output_mult[2] = {};
  int32_t block_width = 0, block_height = 0, num_threads = 0;
  bool vectorize_input = false;
  int32_t output_vec_size = 0;
};

struct Plan {
  Family fam;
  Config cfg;
  Calc in, out;
  uint32_t es = 0, out_es = 0;   // bytes of an input element (scalar_t) and of an output element (out_t)
  uint32_t ident_bits = 0;       // arg_t ident: a float's bits, or the bool byte
  uint64_t src = 0, dst = 0;     // device addresses of the input and output
  uint64_t in_span = 0;          // bytes from src the launch can read
  uint32_t grid_x = 0;
  bool xr = false, yr = false;   // block_x_reduce, block_y_reduce
};

// The byte offsets of the ReduceOp fields for an arg_t of `a` bytes (ops is an empty functor at 0, ident at a, the config at the next
// multiple of 4, the two calculators, then the pointers at the next multiple of 8).
struct Layout {
  size_t ident, config, in_calc, out_calc, src, dst0, dst1, acc_buf, cta_buf, sem, base_idx, accumulate, final_output, noutputs, total;
};
inline Layout layout(size_t a) {
  Layout l{};
  l.ident = a;
  l.config = (2 * a + 3) / 4 * 4;
  l.in_calc = l.config + 64;
  l.out_calc = l.in_calc + calc_bytes(1);
  l.src = (l.out_calc + calc_bytes(2) + 7) / 8 * 8;
  l.dst0 = l.src + 8, l.dst1 = l.src + 16, l.acc_buf = l.src + 24, l.cta_buf = l.src + 32, l.sem = l.src + 40, l.base_idx = l.src + 48;
  l.accumulate = l.src + 56, l.final_output = l.src + 57, l.noutputs = l.src + 60, l.total = l.src + 64;
  return l;
}

inline bool plan(const Family& f, const uint32_t grid[3], const uint32_t block[3], const std::vector<std::vector<uint8_t>>& args, Plan* p) {
  if (f.op == Op::None || args.size() != 1) return false;
  const size_t asz = f.op == Op::SumF32 ? 4 : 1;
  const Layout L = layout(asz);
  const std::vector<uint8_t>& a = args[0];
  if (a.size() != L.total) return false;
  *p = Plan{};
  p->fam = f;
  p->es = p->out_es = static_cast<uint32_t>(asz);
  p->ident_bits = asz == 4 ? rd32(a.data() + L.ident) : a[L.ident];
  Config& c = p->cfg;
  const uint8_t* cb = a.data() + L.config;
  int32_t w[14];
  for (int i = 0; i < 14; ++i) w[i] = static_cast<int32_t>(rd32(cb + 4 * i));
  c.element_size_bytes = w[0], c.num_inputs = w[1], c.num_outputs = w[2], c.step_input = w[3], c.step_output = w[4], c.ctas_per_output = w[5];
  c.input_mult[0] = w[6], c.input_mult[1] = w[7], c.input_mult[2] = w[8], c.output_mult[0] = w[9], c.output_mult[1] = w[10];
  c.block_width = w[11], c.block_height = w[12], c.num_threads = w[13];
  if (cb[56] > 1) return false;
  c.vectorize_input = cb[56] == 1;
  c.output_vec_size = static_cast<int32_t>(rd32(cb + 60));
  // The config must be one setReduceConfig makes for this kernel, and launched as it says.
  if (c.element_size_bytes != static_cast<int32_t>(asz) || c.output_vec_size != static_cast<int32_t>(f.ovs)) return false;
  if (c.num_inputs < 1 || c.num_outputs < 1 || c.step_input < 1 || c.step_output < 1 || c.num_outputs % c.output_vec_size) return false;
  if (c.ctas_per_output != 1 || c.input_mult[2] != 0) return false;   // a global reduction: left to the simulator
  if (c.block_width < 1 || c.block_height < 1 || c.num_threads != c.block_width * c.block_height || c.num_threads > static_cast<int32_t>(f.nt)) return false;
  if ((c.block_width & (c.block_width - 1)) || (c.block_height & (c.block_height - 1))) return false;
  for (int k = 0; k < 2; ++k)
    if (c.input_mult[k] < 0 || c.output_mult[k] < 0 || (c.input_mult[k] && c.output_mult[k])) return false;
  const uint64_t gx = (uint64_t(c.num_outputs / c.output_vec_size) + uint64_t(c.step_output) - 1) / uint64_t(c.step_output);
  if (block[0] != uint32_t(c.block_width) || block[1] != uint32_t(c.block_height) || block[2] != 1 || grid[0] != gx || grid[1] != 1 || grid[2] != 1) return false;
  p->grid_x = grid[0];
  p->xr = c.input_mult[0] != 0, p->yr = c.input_mult[1] != 0;
  // The threads of one output must take input indices 0 .. step_input - 1, each once, and the threads of a block output indices 0 ..
  // step_output - 1, each once: then every input of every output is read by exactly one thread (the loops step by step_input).
  {
    std::vector<uint8_t> in_seen(static_cast<size_t>(c.step_input), 0), out_seen(static_cast<size_t>(c.step_output), 0);
    for (int32_t ty = 0; ty < c.block_height; ++ty)
      for (int32_t tx = 0; tx < c.block_width; ++tx) {
        const int64_t ii = int64_t(tx) * c.input_mult[0] + int64_t(ty) * c.input_mult[1];
        const int64_t oi = int64_t(tx) * c.output_mult[0] + int64_t(ty) * c.output_mult[1];
        if (ii >= c.step_input || oi >= c.step_output) return false;
        // a thread is one of the input split (same output) or of the output split (same input index), per dimension
        if ((tx == 0 || c.input_mult[0]) && (ty == 0 || c.input_mult[1])) {
          if (oi != 0 || in_seen[size_t(ii)]++) return false;
        }
        if ((tx == 0 || c.output_mult[0]) && (ty == 0 || c.output_mult[1])) {
          if (ii != 0 || out_seen[size_t(oi)]++) return false;
        }
      }
    for (uint8_t s : in_seen)
      if (s != 1) return false;
    for (uint8_t s : out_seen)
      if (s != 1) return false;
  }
  // A thread with no inputs leaves its value undefined; one that takes part in a reduction would spoil it.
  if ((p->xr || p->yr) && c.step_input > c.num_inputs) return false;
  if (!read_calc(a.data() + L.in_calc, 1, false, &p->in) || !read_calc(a.data() + L.out_calc, 2, true, &p->out)) return false;
  // The output: contiguous, out[o] at o * out_es, exactly num_outputs of them.
  {
    uint64_t running = p->out_es, shape = 1;
    for (int d = 0; d < p->out.dims; ++d) {
      if (p->out.size[d] > 1 && p->out.stride[d][0] != running) return false;
      running *= p->out.size[d], shape *= p->out.size[d];
    }
    if (shape != uint64_t(c.num_outputs)) return false;
  }
  uint64_t in_shape = 1;
  for (int d = 0; d < p->in.dims; ++d) in_shape *= p->in.size[d];
  if (in_shape != uint64_t(c.num_inputs)) return false;
  for (int d = 0; d < p->in.dims; ++d)
    if (p->in.stride[d][0] % p->es) return false;   // the kernel divides the input offsets by sizeof(scalar_t)
  if (c.vectorize_input) {
    // input_vectorized_thread_reduce_impl reads num_inputs contiguous elements from each output's slice
    if (f.op != Op::SumF32 || c.output_vec_size != 1 || p->in.dims != 1 || p->in.stride[0][0] != p->es) return false;
  }
  const uint64_t a0 = rd64(a.data() + L.acc_buf);
  if (a0 != 0 || a[L.accumulate] != 0 || a[L.final_output] != 1 || static_cast<int32_t>(rd32(a.data() + L.noutputs)) != 1) return false;
  p->src = rd64(a.data() + L.src), p->dst = rd64(a.data() + L.dst0);
  // The last element an output's inputs can be is at output_calc[1]'s reach plus input_calc's; compute() checks every read against it.
  p->in_span = p->out.reach[1] + p->in.reach[0] + p->es;
  const uint64_t out_bytes = uint64_t(c.num_outputs) * p->out_es;
  if (p->src + p->in_span < p->src || p->dst + out_bytes < p->dst) return false;
  if (p->dst < p->src + p->in_span && p->src < p->dst + out_bytes) return false;   // the output overlaps the input
  return true;
}

inline float f32(uint32_t b) {
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}
inline uint32_t bits(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  return b;
}

// The float sum, thread by thread. `in` holds in_span bytes from Plan::src; `out` gets num_outputs floats. False: leave the launch to the
// simulator (a NaN result, a read outside the span). The caller sets the host's rounding to nearest with no flush to zero.
inline bool compute_sum(const Plan& p, const uint8_t* in, uint8_t* out) {
  const Config& c = p.cfg;
  const uint32_t ovs = p.fam.ovs, vt0 = p.fam.vt0, ivs = p.fam.ivs, bw = uint32_t(c.block_width), bh = uint32_t(c.block_height);
  const float ident = f32(p.ident_bits);
  const uint64_t span = p.in_span;
  bool bad = false;
  const auto load = [&](uint64_t byte) -> float {
    if (byte + 4 > span) {
      bad = true;
      return 0.0f;
    }
    float v;
    std::memcpy(&v, in + byte, 4);
    return v;
  };
  const uint32_t element_stride = p.in.stride[0][0] / 4;
  const bool contiguous = p.in.dims == 1 && element_stride == 1;
  const auto calc = [&](uint32_t idx) -> uint64_t {   // thread_reduce's offset functor, in elements
    if (contiguous) return idx;
    if (p.in.dims == 1) return uint32_t(idx * element_stride);
    return p.in.get(idx, 0) / 4;
  };
  std::vector<float> val(size_t(bw) * bh * ovs);
  std::vector<uint8_t> written(size_t(c.num_outputs), 0);
  float acc[8][4];
  for (uint32_t bx = 0; bx < p.grid_x; ++bx) {
    for (uint32_t ty = 0; ty < bh; ++ty)
      for (uint32_t tx = 0; tx < bw; ++tx) {
        float* v = &val[(size_t(ty) * bw + tx) * ovs];
        const uint32_t out_idx = (tx * uint32_t(c.output_mult[0]) + ty * uint32_t(c.output_mult[1]) + bx * uint32_t(c.step_output)) * ovs;
        const uint32_t in_idx = tx * uint32_t(c.input_mult[0]) + ty * uint32_t(c.input_mult[1]);
        for (uint32_t j = 0; j < ovs; ++j) v[j] = ident;
        if (!(out_idx < uint32_t(c.num_outputs) && in_idx < uint32_t(c.num_inputs))) continue;   // not stored (see plan())
        const uint64_t base = p.out.get(out_idx, 1);   // bytes from src: the thread's input slice
        const bool tail_ok = !p.yr || ty == 0;           // should_reduce_tail (no global reduction here)
        if (c.vectorize_input) {
          // input_vectorized_thread_reduce_impl (ovs is 1)
          uint64_t data = p.src + base;   // a device address: its alignment decides the head
          uint32_t end = uint32_t(c.num_inputs);
          float value = ident;
          const uint32_t align_elements = ivs, align_bytes = 4 * ivs;
          uint32_t shift = uint32_t(data % align_bytes) / 4;
          if (shift > 0) {
            data -= uint64_t{shift} * 4;
            end += shift;
            if (tx >= shift && tx < align_elements && tail_ok) value = value + load(data - p.src + uint64_t{tx} * 4);
            if (end < align_elements) return false;   // the kernel's unsigned end would wrap (plan() cannot see the address's alignment)
            end -= align_elements;
            data += uint64_t{align_elements} * 4;
            shift = align_elements - shift;
          }
          for (uint32_t i = 0; i < ivs; ++i) acc[i][0] = i == 0 ? value : ident;
          uint32_t idx = in_idx;
          const uint32_t stride = uint32_t(c.step_input);
          while (idx * ivs + ivs - 1 < end) {
            const uint64_t at = data - p.src + uint64_t{idx} * ivs * 4;
            for (uint32_t i = 0; i < ivs; ++i) acc[i][0] = acc[i][0] + load(at + 4 * i);
            idx += stride;
          }
          const uint32_t tail_start = end - end % ivs;
          if (tail_ok) {
            const uint32_t k = tail_start + tx;
            if (k < end) acc[0][0] = acc[0][0] + load(data - p.src + uint64_t{k} * 4);
          }
          for (uint32_t i = 1; i < ivs; ++i) acc[0][0] = acc[0][0] + acc[i][0];
          v[0] = acc[0][0];
        } else {
          // thread_reduce_impl<ovs>
          for (uint32_t i = 0; i < vt0; ++i)
            for (uint32_t j = 0; j < ovs; ++j) acc[i][j] = ident;
          uint32_t idx = in_idx;
          const uint32_t end = uint32_t(c.num_inputs), stride = uint32_t(c.step_input);
          float loaded[8][4];
          while (idx + (vt0 - 1) * stride < end) {
            for (uint32_t i = 0; i < vt0; ++i) {
              const uint64_t off = calc(idx + i * stride) / ovs;
              for (uint32_t j = 0; j < ovs; ++j) loaded[i][j] = load(base + (off * ovs + j) * 4);
            }
            for (uint32_t i = 0; i < vt0; ++i)
              for (uint32_t j = 0; j < ovs; ++j) acc[i][j] = acc[i][j] + loaded[i][j];
            idx += stride * vt0;
          }
          for (uint32_t i = 0; i < vt0 && idx < end; ++i, idx += stride) {
            const uint64_t off = calc(idx) / ovs;
            for (uint32_t j = 0; j < ovs; ++j) acc[i][j] = acc[i][j] + load(base + (off * ovs + j) * 4);
          }
          for (uint32_t i = 1; i < vt0; ++i)
            for (uint32_t j = 0; j < ovs; ++j) acc[0][j] = acc[0][j] + acc[i][j];
          for (uint32_t j = 0; j < ovs; ++j) v[j] = acc[0][j];
        }
        if (bad) return false;
      }
    // block_x_reduce, row by row: the shared-memory halving to a warp, then the shuffle tree. Lane 0 is all that is stored; lanes past the
    // row's width only ever feed lanes that are not.
    if (p.xr) {
      for (uint32_t ty = 0; ty < bh; ++ty) {
        float* row = &val[size_t(ty) * bw * ovs];
        uint32_t dim_x = bw;
        if (dim_x > 32) {
          for (uint32_t offset = dim_x / 2; offset >= 32; offset >>= 1)
            for (uint32_t tx = 0; tx < offset && tx + offset < bw; ++tx)
              for (uint32_t j = 0; j < ovs; ++j) row[tx * ovs + j] = row[tx * ovs + j] + row[(tx + offset) * ovs + j];
          dim_x = 32;
        }
        for (uint32_t offset = dim_x >> 1; offset > 0; offset >>= 1)
          for (uint32_t l = 0; l + offset < dim_x; ++l)
            for (uint32_t j = 0; j < ovs; ++j) row[l * ovs + j] = row[l * ovs + j] + row[(l + offset) * ovs + j];
      }
    }
    // block_y_reduce, column by column.
    if (p.yr) {
      for (uint32_t tx = 0; tx < bw; ++tx)
        for (uint32_t offset = bh / 2; offset > 0; offset >>= 1)
          for (uint32_t ty = 0; ty < offset && ty + offset < bh; ++ty)
            for (uint32_t j = 0; j < ovs; ++j)
              val[(size_t(ty) * bw + tx) * ovs + j] = val[(size_t(ty) * bw + tx) * ovs + j] + val[(size_t(ty + offset) * bw + tx) * ovs + j];
    }
    // The stores.
    for (uint32_t ty = 0; ty < bh; ++ty)
      for (uint32_t tx = 0; tx < bw; ++tx) {
        if ((p.xr && tx != 0) || (p.yr && ty != 0)) continue;
        const uint32_t out_idx = (tx * uint32_t(c.output_mult[0]) + ty * uint32_t(c.output_mult[1]) + bx * uint32_t(c.step_output)) * ovs;
        if (out_idx >= uint32_t(c.num_outputs)) continue;
        const float* v = &val[(size_t(ty) * bw + tx) * ovs];
        for (uint32_t j = 0; j < ovs; ++j) {
          const uint32_t o = out_idx + j;
          const uint32_t b = bits(v[j]);
          if ((b & 0x7fffffffu) > 0x7f800000u) return false;   // NaN: the simulator's to give
          if (written[o]++) return false;
          std::memcpy(out + uint64_t{p.out.get(o, 0)}, &b, 4);
        }
      }
  }
  for (uint8_t w : written)
    if (w != 1) return false;
  return true;
}

// A bool any (all): the OR (AND) of each output's inputs, which plan() checked the threads cover. The inputs are read as the kernel's
// thread_reduce_impl reads them (ovs elements at calc(idx) / ovs * ovs); a byte other than 0 or 1 is declined.
inline bool compute_bool(const Plan& p, const uint8_t* in, uint8_t* out) {
  const Config& c = p.cfg;
  const uint32_t ovs = p.fam.ovs;
  const bool is_or = p.fam.op == Op::OrBool;
  const uint8_t ident = static_cast<uint8_t>(p.ident_bits);
  if (ident > 1 || c.vectorize_input) return false;
  const uint32_t element_stride = p.in.stride[0][0];
  const bool one_dim = p.in.dims == 1;
  for (uint32_t o0 = 0; o0 < uint32_t(c.num_outputs); o0 += ovs) {
    const uint64_t base = p.out.get(o0, 1);
    for (uint32_t j = 0; j < ovs; ++j) {
      uint8_t acc = ident, any_bad = 0;
      for (uint32_t r = 0; r < uint32_t(c.num_inputs); ++r) {
        const uint64_t e = one_dim ? uint64_t(uint32_t(r * element_stride)) : uint64_t(p.in.get(r, 0));
        const uint64_t byte = base + (e / ovs * ovs + j);
        if (byte >= p.in_span) return false;
        const uint8_t x = in[byte];
        any_bad |= x;
        acc = is_or ? uint8_t(acc | x) : uint8_t(acc & x);
      }
      if (any_bad > 1) return false;
      out[p.out.get(o0 + j, 0)] = acc;
    }
  }
  return true;
}

}  // namespace vgpu::turbo_reduce
