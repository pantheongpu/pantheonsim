// A case of the harness's own, so it can be run before the kernel workstreams deliver theirs: binary32 -> binary16 through the table's
// f32_to_f16 (turbo against the scalar conversion of simd/fp16.hpp, which is what the exact table gives), every special-value class and a
// random spread. Turbo may speed this entry up but its rounding is the exact one's: bound 0, so any change fails.
#include "turbo_error.hpp"
#include "vgpu/simd/fp16.hpp"

namespace {

void f32_to_f16(turbo_error::Acc& a, const turbo_error::Target& t) {
  const auto in = turbo_error::gen::all_f32(100000, 1);
  std::vector<float> x;
  for (const auto& s : in) x.push_back(s.v);
  std::vector<uint16_t> got(x.size());
  t.turbo.f32_to_f16(x.data(), got.data(), x.size());
  for (size_t i = 0; i < x.size(); ++i) a.add_f16(x[i], vgpu::simd::f32_to_f16_bits(x[i]), got[i]);
}

void f16_to_f32(turbo_error::Acc& a, const turbo_error::Target& t) {
  std::vector<uint16_t> h(65536);
  for (uint32_t i = 0; i < 65536; ++i) h[i] = static_cast<uint16_t>(i);
  std::vector<float> got(h.size());
  t.turbo.f16_to_f32(h.data(), got.data(), h.size());
  for (size_t i = 0; i < h.size(); ++i) a.add_f32(static_cast<float>(i), vgpu::simd::f16_to_f32(h[i]), got[i]);
}

turbo_error::Register r1{"smoke.f32_to_f16", turbo_error::Fmt::F16, {.max_ulp = 0}, f32_to_f16};
turbo_error::Register r2{"smoke.f16_to_f32", turbo_error::Fmt::F32, {.max_ulp = 0}, f16_to_f32};

}  // namespace
