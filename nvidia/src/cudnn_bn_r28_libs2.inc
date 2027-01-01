// Round 28 part Q (patch 0073, docs/libs2-r28.md): batch normalization (inference and the training forward pass; PyTorch calls both through cuDNN's
// legacy entry points) offered to the card's own cuDNN. A part of cudnn_api.cpp, before bn_forward_training. Not the fused forms (an added tensor, an
// activation) and not a vectorized layout: those stay on the host.

bool r28_bn_tensor(const TensorDesc* d, const void* p, vgpu::hostgpu::Lib2Tensor* t) {
  using namespace vgpu::hostgpu;
  *t = Lib2Tensor{};
  if (!p) return true;   // (an absent optional tensor: address 0)
  if (!d || d->vect) return false;
  const Layout& l = d->l;
  int ty;
  switch (l.type) {
    case CUDNN_DATA_FLOAT: ty = kLibF32; break;
    case CUDNN_DATA_DOUBLE: ty = kLibF64; break;
    case CUDNN_DATA_HALF: ty = kLibF16; break;
    case CUDNN_DATA_BFLOAT16: ty = kLibBf16; break;
    default: return false;
  }
  if (l.rank < 1 || l.rank > kL2MaxRank || !l.count()) return false;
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

// tensors: {x, y, scale, bias, mean, var} (inference) or {x, y, scale, bias, running_mean, running_var, save_mean, save_inv_var} (training forward).
bool r28_bn(R28Try& t, bool training, cudnnBatchNormMode_t mode, double alpha, double beta, const TensorDesc* X, const void* x, const TensorDesc* Y, void* y,
            const TensorDesc* B, const void* scale, const void* bias, const TensorDesc* M, const void* m0, const void* m1, const void* s0, const void* s1, double eps,
            double factor, bool fused) {
  using namespace vgpu::hostgpu;
  if (fused || !r28_wanted(kL2Norm)) return false;
  Lib2Call c;
  c.family = kL2Norm;
  c.op = training ? kL2BnTraining : kL2BnInference;
  c.t.resize(training ? 8 : 6);
  if (!r28_bn_tensor(X, x, &c.t[0]) || !r28_bn_tensor(Y, y, &c.t[1]) || !r28_bn_tensor(B, scale, &c.t[2]) || !r28_bn_tensor(B, bias, &c.t[3]) ||
      !r28_bn_tensor(M, m0, &c.t[4]) || !r28_bn_tensor(M, m1, &c.t[5]))
    return false;
  if (!c.t[0].addr || !c.t[1].addr || !c.t[2].addr || !c.t[3].addr) return false;
  if (training && (!r28_bn_tensor(M, s0, &c.t[6]) || !r28_bn_tensor(M, s1, &c.t[7]))) return false;
  if (!training && (!c.t[4].addr || !c.t[5].addr)) return false;
  if (training && (!c.t[4].addr) != (!c.t[5].addr)) return false;
  c.i = {static_cast<int64_t>(mode)};
  c.d = {alpha, beta, eps};
  if (training) c.d.push_back(factor);
  // Read: x, scale, bias, the statistics (training: the running ones are updated in place); y when beta blends it. Written: y; training: the running
  // and the saved statistics.
  const uint32_t rd = 0x1u | 0x4u | 0x8u | 0x10u | 0x20u | (beta != 0.0 ? 0x2u : 0u);
  const uint32_t wr = 0x2u | (training ? 0x10u | 0x20u | 0x40u | 0x80u : 0u);
  lib2_regions(c, rd, wr);
  c.work = static_cast<double>(c.t[0].count());
  c.rows = 1;
  return t.offer(c);
}

// Round 36 part D4 (patch 0167, docs/train-r36.md): the training backward pass, with VGPU_HOST_GPU_TRAIN. Tensors {x, dy, dx, scale, dscale, dbias, save_mean,
// save_inv_var}. Not the fused forms, not in place, and only with both parameter gradients asked for (the library's call has no form without them).
bool r36_bn_backward(R28Try& t, cudnnBatchNormMode_t mode, double alpha, double beta, double alpha_param, double beta_param, const TensorDesc* X, const void* x,
                     const TensorDesc* DY, const void* dy, const TensorDesc* DX, void* dx, const TensorDesc* B, const void* scale, void* dscale, void* dbias, double eps,
                     const void* s0, const void* s1, bool fused) {
  using namespace vgpu::hostgpu;
  if (fused || !r36tr::bn_on() || !r28_wanted(kL2Norm)) return false;
  if (!dscale || !dbias || !s0 != !s1 || eps < CUDNN_BN_MIN_EPSILON || dx == x || dx == dy) return false;
  Lib2Call c;
  c.family = kL2Norm;
  c.op = kL2BnBackward;
  c.t.resize(8);
  if (!r28_bn_tensor(X, x, &c.t[0]) || !r28_bn_tensor(DY, dy, &c.t[1]) || !r28_bn_tensor(DX, dx, &c.t[2]) || !r28_bn_tensor(B, scale, &c.t[3]) ||
      !r28_bn_tensor(B, dscale, &c.t[4]) || !r28_bn_tensor(B, dbias, &c.t[5]) || !r28_bn_tensor(B, s0, &c.t[6]) || !r28_bn_tensor(B, s1, &c.t[7]))
    return false;
  c.i = {static_cast<int64_t>(mode)};
  c.d = {alpha, beta, eps, alpha_param, beta_param};
  lib2_regions(c, r36tr::bn_reads(beta, beta_param), r36tr::kBnWrites);
  c.work = static_cast<double>(c.t[0].count());
  c.rows = 1;
  return t.offer(c);
}
