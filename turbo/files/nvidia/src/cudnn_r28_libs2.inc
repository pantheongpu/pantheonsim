// Round 28 part Q (patch 0073, docs/libs2-r28.md): the graph API's convolutions offered to the card's own cuDNN (turbo with a host GPU,
// VGPU_HOST_GPU_LIBS2=1). A part of cudnn_backend.cpp, after Runner. PyTorch's convolutions come this way (one graph of one convolution operation, forward,
// backward data or backward filter); the card runs them through cuDNN's legacy entry points, which take the same tensors, with the algorithm its
// heuristics rank first, so the bits are the card's.

int r28_dnn_type(cudnnDataType_t t) {
  using namespace vgpu::hostgpu;
  switch (t) {
    case CUDNN_DATA_FLOAT: return kLibF32;
    case CUDNN_DATA_DOUBLE: return kLibF64;
    case CUDNN_DATA_HALF: return kLibF16;
    case CUDNN_DATA_BFLOAT16: return kLibBf16;
    default: return -1;
  }
}
bool r28_dnn_tensor(const vc::Layout& l, const void* p, vgpu::hostgpu::Lib2Tensor* t) {
  const int ty = r28_dnn_type(l.type);
  if (ty < 0 || !p || l.rank < 1 || l.rank > vgpu::hostgpu::kL2MaxRank || !l.count()) return false;
  t->addr = reinterpret_cast<uint64_t>(p);
  t->type = ty;
  t->rank = l.rank;
  for (int i = 0; i < l.rank; ++i) {
    if (l.strides[i] <= 0) return false;
    t->dims[i] = l.dims[i];
    t->strides[i] = l.strides[i];
  }
  return true;
}

// A convolution operation whose three tensors are plain device memory the program gave pointers for (no virtual tensor, no value, no vectorized or ragged
// layout) and whose result no later operation of the graph reads.
bool r28_conv(R28Try& t, const Runner& rn, const Op& op) {
  using namespace vgpu::hostgpu;
  if (op.kind != Kind::ConvFwd && op.kind != Kind::ConvData && op.kind != Kind::ConvFilter) return false;
  if (!r28_wanted(kL2Conv) || op.in.size() != 2 || !op.more.empty() || !op.gap.empty()) return false;
  const GTensor* g[3] = {&op.in[0], &op.in[1], &op.out};
  if (op.kind == Kind::ConvFilter) std::swap(g[0], g[1]);   // in = {dy, x}: the card's order is {x, dy, dw}
  Lib2Call c;
  c.family = kL2Conv;
  c.op = op.kind == Kind::ConvFwd ? kL2ConvFwd : op.kind == Kind::ConvData ? kL2ConvData : kL2ConvFilter;
  c.t.resize(3);
  for (int k = 0; k < 3; ++k) {
    const GTensor& x = *g[k];
    if (x.is_virtual || x.by_value || x.ragged || x.vdim >= 0 || x.int8x32_reordered || rn.values.count(x.uid)) return false;
    if (!r28_dnn_tensor(x.l, rn.ptr_of(x.uid), &c.t[static_cast<size_t>(k)])) return false;
  }
  if (rn.consumed.count(op.out.uid)) return false;
  const vc::ConvGeom& G = op.geom;
  const int nsp = c.t[0].rank - 2;
  if (nsp < 1 || nsp > 3 || c.t[1].rank != nsp + 2 || c.t[2].rank != nsp + 2) return false;
  const int wi = op.kind == Kind::ConvFilter ? 2 : 1;
  const int fmt = lib2_filter_format(c.t[static_cast<size_t>(wi)]);
  if (fmt < 0) return false;
  // FP32 tensors: the plan's engine says whether the inputs are read as TF32 (CUDNN_DEFAULT_MATH lets an Ampere and later card do that; CUDNN_FMA_MATH
  // does not). 16-bit tensors: the tensor cores (CUDNN_TENSOR_OP_MATH).
  const bool f32 = c.t[0].type == kLibF32, f64 = c.t[0].type == kLibF64;
  c.i = {nsp, G.G, G.flip ? 1 : 0, f32 ? (op.tf32 ? 0 : 3) : f64 ? 0 : 1};
  for (int k = 0; k < nsp; ++k) c.i.push_back(G.pad[3 - nsp + k]);
  for (int k = 0; k < nsp; ++k) c.i.push_back(G.str[3 - nsp + k]);
  for (int k = 0; k < nsp; ++k) c.i.push_back(G.dil[3 - nsp + k]);
  c.i.push_back(fmt);
  c.d = {op.alpha, op.beta};
  lib2_regions(c, 0x3u | (op.beta != 0.0 ? 0x4u : 0u), 0x4u);
  c.work = static_cast<double>(G.N) * static_cast<double>(G.K) * static_cast<double>(G.out[0] * G.out[1] * G.out[2]) * static_cast<double>(G.Cg) *
           static_cast<double>(G.flt[0] * G.flt[1] * G.flt[2]);
  c.rows = 1;
  return t.offer(c);
}
