// Round 36 part J5 (patch 0174, docs/libaudit-r36.md): cuDNN's recurrent passes offered to the card's own cuDNN (turbo with a host GPU, VGPU_HOST_GPU_LIBS2_MORE=1).
// A part of cudnn_rnn.cpp, inside its anonymous namespace, after resolve(). The card keeps in the reserve space what its forward pass leaves for the backward
// passes, in its own layout: g_r36_res names the reserve spaces it holds. A backward pass of one of those goes to the card whatever the measured rule says
// (Lib2Call::must); should the card not take it (the mode ended in between), the forward pass is computed again on the host, from the same operands, to fill
// the reserve in this library's layout.

struct R36Fwd {   // a training forward pass the card ran
  Rnn r;
  Data x;
  const void *xp, *hx, *cx, *w;
  bool dropout;
};
std::mutex g_r36_mu;
std::map<const void*, R36Fwd> g_r36_res;

bool r36_rnn_on() { return vgpu::hostgpu::r36lm::process().dnn && r28_wanted(vgpu::hostgpu::kL2Dnn); }
bool r36_res_card(const void* reserve) {
  if (!r36_rnn_on()) return false;
  std::lock_guard<std::mutex> l(g_r36_mu);
  return g_r36_res.count(reserve) != 0;
}
void r36_res_drop(const void* reserve) {
  if (!r36_rnn_on()) return;
  std::lock_guard<std::mutex> l(g_r36_mu);
  g_r36_res.erase(reserve);
}
void r36_res_keep(const Rnn& r, const Data& x, const void* xp, const void* hx, const void* cx, const void* w, const void* reserve) {
  std::lock_guard<std::mutex> l(g_r36_mu);
  g_r36_res[reserve] = R36Fwd{r, x, xp, hx, cx, w, r.layers > 1 && r.dropout() > 0.0};
}

int r36_type(cudnnDataType_t t) {
  using namespace vgpu::hostgpu;
  return t == CUDNN_DATA_FLOAT ? kLibF32 : t == CUDNN_DATA_DOUBLE ? kLibF64 : t == CUDNN_DATA_HALF ? kLibF16 : t == CUDNN_DATA_BFLOAT16 ? kLibBf16 : -1;
}
vgpu::hostgpu::Lib2Tensor r36_span(const void* p, int type, size_t elems) {
  return p && elems ? vgpu::hostgpu::lib2_span(reinterpret_cast<uint64_t>(p), type, elems) : vgpu::hostgpu::Lib2Tensor{};
}
// The parts of the call every pass has: the numbers. False: not a network the card is given (cell clipping, no steps at all).
bool r36_rnn_call(vgpu::hostgpu::Lib2Call& c, int op, const Rnn& r, int pass, const Data& x, const Data& y, size_t rsize, bool training) {
  using namespace vgpu::hostgpu;
  if (r36_type(r.type) < 0 || r.clip != CUDNN_RNN_CLIP_NONE) return false;
  double steps = 0;
  for (int l : x.len) {
    if (l < 1) return false;
    steps += l;
  }
  c.family = kL2Dnn;
  c.op = op;
  c.i = {r.algo, r.mode, r.bias, r.dirs, r.input, r.type, r.math_prec, r.math_type, r.in, r.hid, r.proj, r.layers, static_cast<int64_t>(r.aux), pass,
         x.layout, y.layout, x.T, x.B, x.V, y.V, x.has_fill, y.has_fill, static_cast<int64_t>(r.weights()), static_cast<int64_t>(rsize)};
  for (int l : x.len) c.i.push_back(l);
  const int G = r.gates(), H = r.hid, O = r.out();
  for (int pl = 0; pl < r.layers * r.dirs; ++pl) {   // (as cudnnGetRNNWeightParams below)
    const Rnn::Offsets q = r.offsets(pl);
    for (int lin = 0; lin < 2 * G; ++lin) {
      const int g = lin % G;
      const size_t b = lin < G ? q.bW : q.bR;
      c.i.push_back(static_cast<int64_t>((lin < G ? q.W : q.R) + static_cast<size_t>(g) * H * (lin < G ? r.layer_in(pl / r.dirs) : O)));
      c.i.push_back(b == Rnn::npos ? -1 : static_cast<int64_t>(b + static_cast<size_t>(g) * H));
    }
    c.i.push_back(q.Pj == Rnn::npos ? -1 : static_cast<int64_t>(q.Pj));
    c.i.push_back(-1);
  }
  c.d = {x.fill, y.fill, r.layers > 1 && training ? r.dropout() : 0.0};
  c.work = r36lm::rnn_work(r.mode, r.in, H, O, r.layers, r.dirs, steps);
  c.rows = 1;
  return true;
}
// The dropout generators' states, when this network draws (their layout is the hardware's: cudnn_common.hpp). False: it draws and has none on the device.
bool r36_states(const Rnn& r, bool training, vgpu::hostgpu::Lib2Tensor* t) {
  *t = {};
  if (!training || r.layers < 2 || r.dropout() <= 0.0) return true;
  if (!r.drop_alive() || !r.drop->states) return false;
  *t = r36_span(r.drop->states, vgpu::hostgpu::kLibI32, r.drop->state_bytes / 4);
  return true;
}
bool r36_forward(R28Try& t, const Rnn& r, bool training, const Data& xd, const void* x, const Data& yd, void* y, const void* hx, void* hy, const void* cx, void* cy, const void* w,
                 size_t rsize, void* reserve) {
  using namespace vgpu::hostgpu;
  if (!r36_rnn_on()) return false;
  Lib2Call c;
  if (!r36_rnn_call(c, kL2RnnForward, r, training ? CUDNN_FWD_MODE_TRAINING : CUDNN_FWD_MODE_INFERENCE, xd, yd, training ? rsize : 0, training)) return false;
  const int ty = r36_type(r.type);
  const bool lstm = r.mode == CUDNN_LSTM;
  const size_t hs = static_cast<size_t>(r.layers) * r.dirs * xd.B * r.out(), cs = static_cast<size_t>(r.layers) * r.dirs * xd.B * r.hid;
  c.t = {r36_span(x, ty, xd.elements()), r36_span(y, ty, yd.elements()), r36_span(hx, ty, hs), r36_span(hy, ty, hs), r36_span(lstm ? cx : nullptr, ty, cs),
         r36_span(lstm ? cy : nullptr, ty, cs), r36_span(w, ty, r.weights()), r36_span(training ? reserve : nullptr, kLibI32, rsize / 4), {}};
  if (!r36_states(r, training, &c.t[8])) return false;
  // Padding the library leaves as it was (no fill value) must come back as the program's bytes.
  const bool pad = yd.layout != CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED && std::any_of(yd.len.begin(), yd.len.end(), [&](int l) { return l != yd.T; });
  lib2_regions(c, r36lm::kFwdReads | (pad ? 0x2u : 0u), r36lm::fwd_writes(training));
  return t.offer(c);
}
bool r36_backward_data(R28Try& t, const Rnn& r, const Data& xd, void* dx, const Data& yd, const void* y, const void* dy, const void* hx, const void* dhy, void* dhx, const void* cx,
                       const void* dcy, void* dcx, const void* w, size_t rsize, void* reserve) {
  using namespace vgpu::hostgpu;
  Lib2Call c;
  if (!r36_rnn_call(c, kL2RnnBackData, r, 0, xd, yd, rsize, true)) return false;
  const int ty = r36_type(r.type);
  const bool lstm = r.mode == CUDNN_LSTM;
  const size_t hs = static_cast<size_t>(r.layers) * r.dirs * xd.B * r.out(), cs = static_cast<size_t>(r.layers) * r.dirs * xd.B * r.hid;
  const auto cell = [&](const void* p) { return r36_span(lstm ? p : nullptr, ty, cs); };
  c.t = {r36_span(y, ty, yd.elements()), r36_span(dy, ty, yd.elements()), r36_span(dx, ty, xd.elements()), r36_span(hx, ty, hs), r36_span(dhy, ty, hs), r36_span(dhx, ty, hs),
         cell(cx), cell(dcy), cell(dcx), r36_span(w, ty, r.weights()), r36_span(reserve, kLibI32, rsize / 4), {}};
  if (!r36_states(r, true, &c.t[11])) return false;
  const bool pad = xd.layout != CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED && std::any_of(xd.len.begin(), xd.len.end(), [&](int l) { return l != xd.T; });
  lib2_regions(c, r36lm::kDataReads | (pad ? 0x4u : 0u), r36lm::kDataWrites);
  c.must = true;
  return t.offer(c);
}
bool r36_backward_weights(R28Try& t, const Rnn& r, bool add, const Data& xd, const void* x, const Data& yd, const void* y, const void* hx, void* dw, size_t rsize, void* reserve) {
  using namespace vgpu::hostgpu;
  Lib2Call c;
  if (!r36_rnn_call(c, kL2RnnBackWeights, r, add ? CUDNN_WGRAD_MODE_ADD : CUDNN_WGRAD_MODE_SET, xd, yd, rsize, true)) return false;
  const int ty = r36_type(r.type);
  const size_t hs = static_cast<size_t>(r.layers) * r.dirs * xd.B * r.out();
  c.t = {r36_span(x, ty, xd.elements()), r36_span(hx, ty, hs), r36_span(y, ty, yd.elements()), r36_span(dw, ty, r.weights()), r36_span(reserve, kLibI32, rsize / 4), {}};
  if (!r36_states(r, true, &c.t[5])) return false;
  lib2_regions(c, r36lm::weight_reads(add), r36lm::kWeightWrites);
  c.must = true;
  return t.offer(c);
}
// The card did not take the backward pass of a forward pass it ran: the reserve space in this library's layout, by the host's forward pass over the same
// operands. Not for a network that drew dropout (its masks are in the card's reserve only).
bool r36_refill(void* reserve) {
  R36Fwd f;
  {
    std::lock_guard<std::mutex> l(g_r36_mu);
    const auto it = g_r36_res.find(reserve);
    if (it == g_r36_res.end()) return true;
    f = it->second;
    g_r36_res.erase(it);
  }
  if (f.dropout) {
    std::fprintf(stderr, "[vgpu] cudnnRNN: the card stopped between a forward pass with dropout and its backward pass: the gradient cannot be computed\n");
    return false;
  }
  const Rnn& r = f.r;
  const Reserve rv(r, f.x.T, f.x.B);
  const size_t hs = static_cast<size_t>(r.layers) * r.dirs * f.x.B * r.out(), cs = static_cast<size_t>(r.layers) * r.dirs * f.x.B * r.hid;
  std::vector<real> y, hy(hs, 0.0), cy(cs, 0.0), res(rv.total, 0.0);
  const auto hx = f.hx ? fetch(f.hx, hs, r.type) : std::vector<real>(hs, 0.0);
  const auto cx = r.mode == CUDNN_LSTM && f.cx ? fetch(f.cx, cs, r.type) : std::vector<real>(cs, 0.0);
  if (!forward(r, f.x, unpack(f.x, f.xp), fetch(f.w, r.weights(), r.type), hx, cx, &y, &hy, &cy, &res, rv)) return false;
  store_res(reserve, res);
  return true;
}
