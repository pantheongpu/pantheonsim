// The turbo special-function kernels (MUFU RCP, RSQ, SQRT, EX2, LG2, SIN, COS, TANH) on one vector width. Included twice by
// lanes_turbo_sfu.cpp, once per width, with the vector type, the lane count and the instruction wrappers (a mask `M`, `sel`, the
// rounding and conversion forms) defined by the includer. Written once so that the two widths cannot drift apart.
//
// What each function computes, and how far it is from the true value (all measured by tools/turbo-error, bounds in test_turbo_sfu.cpp):
//   RCP    one Newton step on the 14-bit estimate (AVX-512), two on the 12-bit one (AVX2): within 1.5 ulp
//   RSQ    the same                                                                    : within 1.5 ulp
//   SQRT   the IEEE instruction, correctly rounded
//   EX2    2^n * p(f), n the nearest integer to x, p a degree 6 polynomial on [-1/2, 1/2]: within 1 ulp (the polynomial's own error is 1e-9)
//   LG2    e + 2/ln2 * atanh(s), s = (m - 1) / (m + 1), m in [sqrt(1/2), sqrt(2)): within 3 ulp
//   SIN, COS  the argument is in turns: x - round(x), reduced to an eighth of a turn with the quadrant kept, then a polynomial
//          in t^2 (relative error 3e-9 for sin, 6e-11 for cos): within 2 ulp of the true value; the unit is up to 2^-22 absolute from it
//   TANH   below 0.5625 an odd polynomial in x, above it (1 - u) / (1 + u) with u = 2^(-2 |x| / ln 2): within 2 ulp
// Class, not bits, is what the unit and turbo share: a zero, a subnormal (flushed, as the unit does; TANH keeps it), an infinity
// or a NaN go to the answer the unit gives it (the canonical NaN 0x7fffffff), a result below the smallest normal number is a zero
// with its sign, and a lane in one of those classes never reaches the arithmetic (it is given 1.0 or 0), so no lane raises a
// floating-point exception or meets a subnormal operand (a microcode assist on some cores).

constexpr uint32_t kQNaN = 0x7fffffffu, kInf = 0x7f800000u, kSignBit = 0x80000000u;

inline VI I(VF x) { return bits_of(x); }
inline VF F(VI x) { return float_of(x); }

struct Classes { VI au, sg; M small, big, nan, inf, neg_normal; };
// small: a zero or a subnormal; big: an infinity or a NaN; neg_normal: a negative number that is neither small nor a NaN (an infinity too).
inline Classes classify(VI u) {
  Classes c;
  c.au = and_i(u, set1i(0x7fffffff));
  c.sg = and_i(u, set1i(static_cast<int>(kSignBit)));
  c.small = gt_i(set1i(0x00800000), c.au);
  c.big = gt_i(c.au, set1i(0x7f7fffff));
  c.nan = gt_i(c.au, set1i(0x7f800000));
  c.inf = m_and_not(c.nan, c.big);
  c.neg_normal = m_and_not(c.small, gt_i(zero_i(), u));
  c.neg_normal = m_and_not(c.nan, c.neg_normal);
  return c;
}

inline VI finish_nan(const Classes& c, VI r) { return seli(c.nan, set1i(static_cast<int>(kQNaN)), r); }

inline VI rcp_v(VI u) {
  const Classes c = classify(u);
  // An operand from 2^100 up is scaled down first: the estimate instructions flush a result just below the smallest normal number to zero,
  // and 1 / 2^126 is exactly that number.
  const VF scale = sel(gt_i(c.au, set1i(0x71ffffff)), set1f(0x1p-24f), set1f(1.0f));
  const VF x = sel(m_or(c.small, c.big), set1f(1.0f), vmul(F(u), scale));
  VF y = rcp_est(x);
  for (int k = 0; k < kNewtonSteps; ++k) y = vfma(y, vfnmadd(x, y, set1f(1.0f)), y);
  VI r = I(vmul(y, scale));
  r = seli(gt_i(set1i(0x00800000), and_i(r, set1i(0x7fffffff))), c.sg, r);   // below the smallest normal number: a zero
  r = seli(c.small, or_i(c.sg, set1i(static_cast<int>(kInf))), r);
  r = seli(c.inf, c.sg, r);
  return finish_nan(c, r);
}

inline VI rsq_v(VI u) {
  const Classes c = classify(u);
  const VF x = sel(m_or(m_or(c.small, c.big), c.neg_normal), set1f(1.0f), F(u));
  VF y = rsqrt_est(x);
  for (int k = 0; k < kNewtonSteps; ++k) y = vfma(vmul(y, set1f(0.5f)), vfnmadd(vmul(x, y), y, set1f(1.0f)), y);
  VI r = I(y);
  r = seli(m_and_not(gt_i(zero_i(), u), c.inf), zero_i(), r);               // +infinity: zero
  r = seli(c.neg_normal, set1i(static_cast<int>(kQNaN)), r);
  r = seli(c.small, or_i(c.sg, set1i(static_cast<int>(kInf))), r);           // 1 / sqrt(+-0): an infinity of the sign
  return finish_nan(c, r);
}

inline VI sqrt_v(VI u) {
  const Classes c = classify(u);
  const VF x = sel(m_or(m_or(c.small, c.big), c.neg_normal), set1f(1.0f), F(u));
  VI r = I(sqrt_ps(x));
  r = seli(m_and_not(gt_i(zero_i(), u), c.inf), set1i(static_cast<int>(kInf)), r);   // sqrt(+infinity)
  r = seli(c.neg_normal, set1i(static_cast<int>(kQNaN)), r);
  r = seli(c.small, c.sg, r);
  return finish_nan(c, r);
}

// 2^x for x in [-126, 129]: any x in range, no special classes.
inline VF exp2_core(VF x) {
  const VF n = round_ne(x), f = vsub(x, n);
  VF p = set1f(1.534580857985423e-4f);
  p = vfma(p, f, set1f(1.3399931192035613e-3f));
  p = vfma(p, f, set1f(9.618488969846240e-3f));
  p = vfma(p, f, set1f(5.550328777049843e-2f));
  p = vfma(p, f, set1f(2.402264689051642e-1f));
  p = vfma(p, f, set1f(6.931472057372139e-1f));
  p = vfma(p, f, set1f(1.0f));
  // 2^n in two halves: n reaches 129, one past the largest exponent of a float.
  const VI ni = cvt_i(n), n1 = sra1(ni), n2 = sub_i(ni, n1);
  const VF s1 = F(slli23(add_i(n1, set1i(127)))), s2 = F(slli23(add_i(n2, set1i(127))));
  return vmul(vmul(p, s1), s2);
}

inline VI ex2_v(VI u) {
  const Classes c = classify(u);
  const VF x = F(u);
  const M low = lt_f(x, set1f(-126.0f));   // the result is below the smallest normal number: the unit flushes it
  VI r = I(exp2_core(minf(maxf(x, set1f(-126.0f)), set1f(129.0f))));
  r = seli(low, zero_i(), r);
  return finish_nan(c, r);
}

inline VI lg2_v(VI u) {
  const Classes c = classify(u);
  const VF x = sel(m_or(m_or(c.small, c.big), c.neg_normal), set1f(1.0f), F(u));
  // x = m * 2^e with m in [sqrt(1/2), sqrt(2)): shift the bits so that the exponent field rolls over at sqrt(2).
  const VI iu = sub_i(I(x), set1i(0x3f3504f3));
  const VF e = cvt_f(sra23(iu)), m = F(add_i(and_i(iu, set1i(0x7fffff)), set1i(0x3f3504f3)));
  const VF s = divf(vsub(m, set1f(1.0f)), vadd(m, set1f(1.0f))), z = vmul(s, s);
  VF p = set1f(0.32059889797532520f);   // 2/ln2 / 9
  p = vfma(p, z, set1f(0.4121985831111324f));      // 2/ln2 / 7
  p = vfma(p, z, set1f(0.57707801635558536f));   // 2/ln2 / 5
  p = vfma(p, z, set1f(0.96179669392597560f));   // 2/ln2 / 3
  p = vfma(p, z, set1f(2.8853900817779268f));    // 2/ln2
  VI r = I(vfma(s, p, e));
  r = seli(c.inf, u, r);
  r = seli(c.neg_normal, set1i(static_cast<int>(kQNaN)), r);
  r = seli(c.small, set1i(static_cast<int>(0xff800000u)), r);
  return finish_nan(c, r);
}

// sin(2 pi x) or cos(2 pi x), x in turns.
inline VI sincos_v(VI u, bool cos) {
  const Classes c = classify(u);
  const VF x = sel(m_or(c.small, c.big), zero_f(), F(u));
  const VF r = vsub(x, round_ne(x));                      // exact; |x| >= 2^23 is an integer: zero
  // The nearest quarter turn. Rounded with the mode in the instruction, then converted (exact): the conversion alone follows the host's rounding mode,
  // which is the launching program's (vgpu/exec/host_fp.hpp), and a directed mode would leave t up to a quarter turn out of the polynomials' range.
  const VI q = cvt_i(round_ne(vmul(r, set1f(4.0f))));
  const VF t = vfnmadd(cvt_f(q), set1f(0.25f), r);        // exact, |t| <= 1/8
  const VF z = vmul(t, t);
  VF sp = set1f(-7.539359997994801e1f);
  sp = vfma(sp, z, set1f(8.159235457218006e1f));
  sp = vfma(sp, z, set1f(-4.134166146287596e1f));
  sp = vfma(sp, z, set1f(6.283185286848828f));
  const VF S = vmul(t, sp);
  VF cp = set1f(5.920288971678893e1f);
  cp = vfma(cp, z, set1f(-8.544230132337243e1f));
  cp = vfma(cp, z, set1f(6.493931078479982e1f));
  cp = vfma(cp, z, set1f(-1.973920863321633e1f));
  cp = vfma(cp, z, set1f(1.0f));
  // sin: quadrant k = q mod 4: S, C, -S, -C. cos is sin a quarter turn on: k + 1.
  const VI k = and_i(add_i(q, set1i(cos ? 1 : 0)), set1i(3));
  const M use_c = eq_i(and_i(k, set1i(1)), set1i(1));
  VI res = xor_i(I(sel(use_c, cp, S)), slli30(and_i(k, set1i(2))));
  res = seli(gt_i(set1i(0x00800000), and_i(res, set1i(0x7fffffff))), and_i(res, set1i(static_cast<int>(kSignBit))), res);
  // The unit's phase has 25 fraction bits: within 2^-25 turn of a zero of the function (where the result is sin of that distance) it gives
  // a zero, and so does turbo, which keeps the class of the tiny argument of sin (and 1 - 2^-26 turns of cos) instead of making it a number.
  res = seli(m_and_not(use_c, lt_f(abs_f(t), set1f(0x1p-25f))), and_i(res, set1i(static_cast<int>(kSignBit))), res);
  if (!cos) res = seli(c.small, c.sg, res);              // sin of a zero (or a subnormal): a zero of its sign
  return seli(c.big, set1i(static_cast<int>(kQNaN)), res);
}

inline VI tanh_v(VI u) {
  const Classes c = classify(u);
  const M tiny = gt_i(set1i(0x39800000), c.au);          // |x| < 2^-12: tanh x = x to 2^-25, and subnormals stay what they are
  const VF x = sel(m_or(tiny, c.big), zero_f(), F(u));
  const VF ax = abs_f(x);
  const VF z = vmul(x, x);
  VF p = set1f(-6.159269611939864e-3f);
  p = vfma(p, z, set1f(2.098671084036805e-2f));
  p = vfma(p, z, set1f(-5.382999087237657e-2f));
  p = vfma(p, z, set1f(1.333233802833617e-1f));
  p = vfma(p, z, set1f(-3.333330689797169e-1f));
  p = vfma(p, z, set1f(9.999999988572286e-1f));
  const VF small_x = vmul(x, p);
  const VF uu = exp2_core(vmul(minf(ax, set1f(12.0f)), set1f(-2.8853900817779268f)));
  const VF large = divf(vsub(set1f(1.0f), uu), vadd(set1f(1.0f), uu));
  VI r = or_i(I(large), c.sg);
  r = seli(lt_f(ax, set1f(0.5625f)), I(small_x), r);
  r = seli(gt_i(c.au, set1i(0x410fffff)), or_i(c.sg, set1i(0x3f800000)), r);   // |x| >= 9: one
  r = seli(tiny, u, r);
  r = seli(c.inf, or_i(c.sg, set1i(0x3f800000)), r);
  return finish_nan(c, r);
}

template <unsigned Op>
inline void run(uint32_t* r, const uint32_t* a) {
  for (unsigned i = 0; i < 32; i += kLanes) {
    const VI u = load_i(a + i);
    VI v;
    if constexpr (Op == 0) v = sincos_v(u, true);
    else if constexpr (Op == 1) v = sincos_v(u, false);
    else if constexpr (Op == 2) v = ex2_v(u);
    else if constexpr (Op == 3) v = lg2_v(u);
    else if constexpr (Op == 4) v = rcp_v(u);
    else if constexpr (Op == 5) v = rsq_v(u);
    else if constexpr (Op == 8) v = sqrt_v(u);
    else v = tanh_v(u);
    store_i(r + i, v);
  }
}

// Kinds below kTurboKind are the host-precision ones (4, 5, 8): the table's own kernel.
void kernel(unsigned kind, uint32_t* r, const uint32_t* a) {
  switch (kind - vgpu::mufu::kTurboKind) {
    case 0: run<0>(r, a); return;
    case 1: run<1>(r, a); return;
    case 2: run<2>(r, a); return;
    case 3: run<3>(r, a); return;
    case 4: run<4>(r, a); return;
    case 5: run<5>(r, a); return;
    case 8: run<8>(r, a); return;
    case 9: run<9>(r, a); return;
    default: host_mufu()(kind, r, a); return;
  }
}
