// Round 36 part J5 (patch 0174, docs/libaudit-r36.md): cuDNN's CTC loss and spatial transformer on the card's own cuDNN (VGPU_HOST_GPU_LIBS2_MORE=1). A part of
// cudnn_api.cpp. Each is offered after the shim's argument checks, once the handle's stream has been waited for.
namespace {

bool r36_dnn_on() { return vgpu::hostgpu::r36lm::process().dnn && r28_wanted(vgpu::hostgpu::kL2Dnn); }
bool r36_dnn_tensor(const Layout& l, const void* p, vgpu::hostgpu::Lib2Tensor* t) {
  using namespace vgpu::hostgpu;
  *t = Lib2Tensor{};
  if (!p) return true;
  if ((l.type != CUDNN_DATA_FLOAT && l.type != CUDNN_DATA_DOUBLE) || l.rank < 1 || l.rank > kL2MaxRank || !l.count()) return false;
  t->addr = reinterpret_cast<uint64_t>(p);
  t->type = l.type == CUDNN_DATA_FLOAT ? kLibF32 : kLibF64;
  t->rank = l.rank;
  for (int i = 0; i < l.rank; ++i) {
    if (l.strides[i] <= 0) return false;
    t->dims[i] = l.dims[i];
    t->strides[i] = l.strides[i];
  }
  return true;
}
bool r36_dnn_go(R28Try& t, vgpu::hostgpu::Lib2Call& c, int op, uint32_t rd, uint32_t wr, double work) {
  c.family = vgpu::hostgpu::kL2Dnn;
  c.op = op;
  c.work = work;
  vgpu::hostgpu::lib2_regions(c, rd, wr);
  return t.offer(c);
}

// The labels and lengths are in host memory here (cudnnCTCLoss_v8's device arrays have been read): the card gets cudnnCTCLoss.
// (Desc: cudnn_api.cpp's CtcDesc, which it defines further down.)
template <class Desc>
bool r36_ctc(R28Try& t, cudnnHandle_t h, cudnnCTCLossAlgo_t algo, const Desc& D, const TensorDesc* P, const void* probs, const std::vector<int>& labels,
             const std::vector<int>& label_len, const std::vector<int>& input_len, void* costs, const TensorDesc* G, void* grads) {
  using namespace vgpu::hostgpu;
  if (!r36_dnn_on() || !costs || !probs || P->l.rank != 3 || P->l.dims[1] < 1 || labels.empty() || (grads && (!G || G->l.type != P->l.type))) return false;
  if (P->l.type != CUDNN_DATA_FLOAT) return false;   // (cudnnCTCLoss takes single precision)
  const int64_t N = P->l.dims[1];
  // The shim checks these itself, after this: what it refuses it must go on refusing.
  size_t total = 0;
  int longest = 0;
  for (int64_t n = 0; n < N; ++n) {
    const size_t k = static_cast<size_t>(n);
    if (label_len[k] < 0 || label_len[k] > D.max_label || input_len[k] < 0 || input_len[k] > P->l.dims[0]) return false;
    total += static_cast<size_t>(label_len[k]);
    longest = std::max(longest, label_len[k]);
  }
  if (labels.size() < total) return false;
  for (size_t k = 0; k < total; ++k)
    if (labels[k] < 1 || labels[k] >= P->l.dims[2]) return false;
  sync_handle(h);
  Lib2Call c;
  c.t.resize(3);
  if (!r36_dnn_tensor(P->l, probs, &c.t[0]) || (grads && !r36_dnn_tensor(G->l, grads, &c.t[2]))) return false;
  c.t[1] = lib2_span(reinterpret_cast<uint64_t>(costs), kLibF32, static_cast<uint64_t>(N));
  c.i = {static_cast<int64_t>(algo), static_cast<int64_t>(D.type), static_cast<int64_t>(D.norm), static_cast<int64_t>(D.grad), D.max_label};
  for (const std::vector<int>* v : {&labels, &label_len, &input_len}) c.flat.args.push_back(r36lm::fi(static_cast<int64_t>(reinterpret_cast<intptr_t>(v->data()))));
  return r36_dnn_go(t, c, kL2Ctc, 0x1u | 0x4u, 0x2u | 0x4u, static_cast<double>(P->l.count()) * (2 * longest + 1));   // (a sequence too short for its label may leave its gradient alone)
}

bool r36_st(R28Try& t, cudnnHandle_t h, const StDesc& D, int op, const std::vector<std::pair<Layout, const void*>>& tensors, std::vector<double> d, uint32_t rd, uint32_t wr) {
  using namespace vgpu::hostgpu;
  if (!r36_dnn_on()) return false;
  Lib2Call c;
  c.t.resize(tensors.size());
  double work = 0;
  for (size_t k = 0; k < tensors.size(); ++k) {
    if (!tensors[k].second || tensors[k].first.type != D.type || !r36_dnn_tensor(tensors[k].first, tensors[k].second, &c.t[k])) return false;
    work += static_cast<double>(tensors[k].first.count());
  }
  sync_handle(h);
  c.i = {static_cast<int64_t>(D.sampler), static_cast<int64_t>(D.type), D.n, D.c, D.h, D.w};
  c.d = std::move(d);
  return r36_dnn_go(t, c, op, rd, wr, work);
}

}  // namespace
