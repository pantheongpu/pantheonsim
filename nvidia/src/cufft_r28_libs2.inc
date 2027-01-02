// Round 28 part Q (patch 0073, docs/libs2-r28.md): a cuFFT transform offered to the card's own cuFFT (turbo with a host GPU, VGPU_HOST_GPU_LIBS2=1).
// A part of cufft_api.cpp, before exec_plan. Single and double precision, one device, no LTO callbacks; the card's plan is made from the program's own
// plan parameters (cufftMakePlanMany64) and kept by the runtime, so the bits are the card's.
// `plan` is the program's plan, `g` the geometry of the layout this call reads and writes (the padded one for an in-place real transform).
bool r28_fft(R28Try& t, const Plan& plan, const Geometry& g, const void* idata, void* odata, int direction) {
  using namespace vgpu::hostgpu;
  if (!r28_wanted(kL2Fft) || (plan.prec != 32 && plan.prec != 64 && !(plan.prec == 16 && r36lm::process().flat)) || plan.gpus.size() > 1 || plan.jit_module || !plan.jit.empty()) return false;
  const int rank = static_cast<int>(plan.n.size());
  if (rank < 1 || rank > 3 || plan.batch < 1 || !idata || !odata) return false;
  const bool in_place = idata == odata;
  if (plan.iembed.empty() != plan.oembed.empty()) return false;
  Lib2Call c;
  c.family = kL2Fft;
  c.op = kL2FftExec;
  const int ty = plan.prec == 64 ? kLibF64 : plan.prec == 16 ? kLibF16 : kLibF32;   // (half: round 36 part J5)
  // Flat spans of reals: what the whole call touches on each side (the same span on both sides in place).
  uint64_t in_reals = g.in_span * g.ie.size() / (plan.prec / 8), out_reals = g.out_span * g.oe.size() / (plan.prec / 8);
  if (in_place) in_reals = out_reals = std::max(in_reals, out_reals);
  c.t = {lib2_span(reinterpret_cast<uint64_t>(idata), ty, in_reals), lib2_span(reinterpret_cast<uint64_t>(odata), ty, out_reals)};
  const bool advanced = !plan.iembed.empty();
  c.i = {rank, static_cast<int64_t>(plan.type), direction, plan.batch, advanced ? plan.istride : 1, advanced ? plan.idist : 0, advanced ? plan.ostride : 1, advanced ? plan.odist : 0};
  for (int k = 0; k < rank; ++k) c.i.push_back(plan.n[static_cast<size_t>(k)]);
  for (int k = 0; k < rank; ++k) c.i.push_back(advanced ? plan.iembed[static_cast<size_t>(k)] : 0);   // (0: no embed, the packed layout)
  for (int k = 0; k < rank; ++k) c.i.push_back(advanced ? plan.oembed[static_cast<size_t>(k)] : 0);
  // The output is read too when its layout leaves gaps (an advanced layout) or it is the input.
  lib2_regions(c, 0x1u | (advanced || in_place ? 0x2u : 0u), 0x2u);
  double points = static_cast<double>(plan.batch);
  for (int n : plan.n) points *= n;
  c.work = points * lib2_log2(points / static_cast<double>(plan.batch));
  c.rows = 1;
  return t.offer(c);
}
