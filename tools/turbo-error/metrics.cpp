// The error metrics of tools/turbo-error: class, relative error and error in ulps (turbo_error.hpp).
#include <cstdio>

#include "turbo_error.hpp"
#include "vgpu/simd/fp16.hpp"

namespace turbo_error {
namespace {

struct FmtInfo { int mant; int emin; };   // stored mantissa bits, exponent of the smallest normal number
FmtInfo info(Fmt f) {
  switch (f) {
    case Fmt::F16: return {10, -14};
    case Fmt::BF16: return {7, -126};
    case Fmt::F64: return {52, -1022};
    default: return {23, -126};
  }
}

const char* cls_name(Cls c) {
  switch (c) {
    case Cls::Zero: return "zero";
    case Cls::PosInf: return "+inf";
    case Cls::NegInf: return "-inf";
    case Cls::Nan: return "nan";
    default: return "finite";
  }
}

std::string describe(double in, double ref, double got) {
  char buf[200];
  std::snprintf(buf, sizeof buf, "in=%.9g ref=%.9g got=%.9g", in, ref, got);
  return buf;
}

}  // namespace

Cls classify(double v) {
  if (std::isnan(v)) return Cls::Nan;
  if (std::isinf(v)) return v > 0 ? Cls::PosInf : Cls::NegInf;
  return v == 0 ? Cls::Zero : Cls::Finite;
}

double ulp_of(double x, Fmt f) {
  const FmtInfo i = info(f);
  x = std::fabs(x);
  const int e = x == 0 ? i.emin : std::ilogb(x);
  return std::ldexp(1.0, (e < i.emin ? i.emin : e) - i.mant);
}

void Acc::add(double in, double ref, double got) {
  ++n_;
  bool bad = false;
  const Cls cr = classify(ref), cg = classify(got);
  if (cr != cg) {
    // A result of zero for a subnormal reference is a flush, which a bound may allow.
    const bool flush = cr == Cls::Finite && cg == Cls::Zero && b_.allow_flush && std::fabs(ref) < std::ldexp(1.0, info(fmt_).emin);
    if (!flush) {
      ++cls_bad_;
      bad = true;
      if (examples_.size() < 5) examples_.push_back(std::string("class ") + cls_name(cr) + " became " + cls_name(cg) + ": " + describe(in, ref, got));
    }
  } else if (cr == Cls::Zero && std::signbit(ref) != std::signbit(got)) {
    ++zsign_;
    if (b_.check_zero_sign) {
      bad = true;
      if (examples_.size() < 5) examples_.push_back("zero sign: " + describe(in, ref, got));
    }
  }
  if (cr == Cls::Finite && cg == Cls::Finite) {
    const double err = std::fabs(got - ref);
    const double ulps = err / ulp_of(ref, fmt_);
    const double rel = err / std::fabs(ref);
    if (ulps > worst_ulp_) { worst_ulp_ = ulps; at_ulp_ = describe(in, ref, got); }
    if (rel > worst_rel_) worst_rel_ = rel;
    if (err > worst_abs_) worst_abs_ = err;
    if (err > b_.abs_floor && ulps > worst_held_) worst_held_ = ulps;
    if (err > b_.abs_floor && (ulps > b_.max_ulp || rel > b_.max_rel)) {
      bad = true;
      if (examples_.size() < 5) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.3g ulp: ", ulps);
        examples_.push_back(buf + describe(in, ref, got));
      }
    }
  }
  if (bad) ++fails_;
}

void Acc::add_f16(float in, uint16_t ref_bits, uint16_t got_bits) {
  add(in, vgpu::simd::f16_to_f32(ref_bits), vgpu::simd::f16_to_f32(got_bits));
}

void Acc::add_bf16(float in, uint16_t ref_bits, uint16_t got_bits) {
  add(in, vgpu::simd::bf16_to_f32(ref_bits), vgpu::simd::bf16_to_f32(got_bits));
}

}  // namespace turbo_error
