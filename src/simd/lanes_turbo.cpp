// CPU turbo (include/vgpu/simd/turbo.hpp, docs/turbo-cpu.md): what the CPU can do, and the table that uses it. Built for the baseline
// x86-64: the kernels are in lanes_turbo_<name>.cpp, each under its own target pragma, and this file only decides which of them may run.
#include "vgpu/simd/turbo.hpp"
#if __has_include("vgpu/simd/turbo_bf16.hpp")
#include "vgpu/simd/turbo_bf16.hpp"
#endif

#include <cstdlib>
#include <initializer_list>
#include <list>
#include <mutex>
#include <utility>
#include <cstring>

#if defined(__x86_64__) && defined(__GNUC__)
#include <cpuid.h>
#define VGPU_TURBO_X86 1
#endif

namespace vgpu::simd::turbo {
namespace {

#ifdef VGPU_TURBO_X86
struct CpuId { unsigned a = 0, b = 0, c = 0, d = 0; };
CpuId cpuid(unsigned leaf, unsigned sub) {
  CpuId r;
  __cpuid_count(leaf, sub, r.a, r.b, r.c, r.d);
  return r;
}
// The registers the operating system saves and restores (XCR0). Valid only when cpuid says OSXSAVE; reading it otherwise faults.
unsigned long long xgetbv0() {
  unsigned lo, hi;
  __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(0));
  return (static_cast<unsigned long long>(hi) << 32) | lo;
}
Caps probe() {
  Caps c;
  const CpuId l0 = cpuid(0, 0);
  if (l0.a < 1) return c;
  const CpuId l1 = cpuid(1, 0);
  const bool osxsave = (l1.c >> 27) & 1;
  if (!osxsave) return c;
  const unsigned long long xcr0 = xgetbv0();
  const bool ymm = (xcr0 & 0x6) == 0x6;                    // SSE and AVX state
  const bool zmm = ymm && (xcr0 & 0xe0) == 0xe0;           // opmask, ZMM0-15 upper halves, ZMM16-31
  c.fma = ymm && ((l1.c >> 12) & 1);
  c.f16c = ymm && ((l1.c >> 29) & 1);
  if (l0.a < 7) return c;
  const CpuId l7 = cpuid(7, 0);
  c.avx2 = ymm && ((l7.b >> 5) & 1);
  const bool avx512 = c.avx2 && zmm;
  c.avx512f = avx512 && ((l7.b >> 16) & 1);
  c.avx512dq = c.avx512f && ((l7.b >> 17) & 1);
  c.avx512bw = c.avx512f && ((l7.b >> 30) & 1);
  c.avx512vl = c.avx512f && ((l7.b >> 31) & 1);
  c.avx512vnni = c.avx512f && ((l7.c >> 11) & 1);
  c.avx512fp16 = c.avx512f && c.avx512bw && c.avx512vl && ((l7.d >> 23) & 1);
  if (l7.a >= 1) c.avx512bf16 = c.avx512f && ((cpuid(7, 1).a >> 5) & 1);
  // (AMX is not probed and its permission is never requested: vgpu/simd/turbo.hpp says why.)
  return c;
}
#else
Caps probe() { return Caps{}; }
#endif

}  // namespace

CpuLevel cpu_level_of(const Caps& c) {
  if (c.avx512bf16 || c.avx512vnni || c.avx512fp16) return CpuLevel::Bf16;
  if (c.avx512f && c.avx512bw && c.avx512vl && c.avx512dq) return CpuLevel::Avx512;
  return CpuLevel::Avx2;
}

Caps limit(const Caps& c, CpuLevel l) {
  Caps r = c;
  if (l < CpuLevel::Bf16) r.avx512bf16 = r.avx512vnni = r.avx512fp16 = false;
  if (l < CpuLevel::Avx512) r.avx512f = r.avx512bw = r.avx512vl = r.avx512dq = false;
  return r;
}

const char* cpu_level_name(CpuLevel l) {
  return l == CpuLevel::Bf16 ? "bf16" : l == CpuLevel::Avx512 ? "avx512" : "avx2";
}

bool parse_level(const char* text, CpuLevel& out) {
  if (!text) return false;
  for (CpuLevel l : {CpuLevel::Avx2, CpuLevel::Avx512, CpuLevel::Bf16})
    if (std::strcmp(text, cpu_level_name(l)) == 0) { out = l; return true; }
  return false;
}

const Caps& detect_hardware() {
  static const Caps hw = probe();
  return hw;
}

const Caps& detect() {
  static const Caps caps = [] {
    CpuLevel l;
    const Caps& hw = detect_hardware();
    return parse_level(std::getenv("VGPU_TURBO_CPU_LEVEL"), l) ? limit(hw, l) : hw;
  }();
  return caps;
}

// A hook with no file of its own yet does nothing. CMake defines VGPU_TURBO_HAVE_<NAME> when lanes_turbo_<name>.cpp exists: the definition
// there is then the one the linker needs. (A weak default here would not do: the static library pulls a member only to resolve an
// undefined symbol, so a weak definition would keep the owner's file out of the link.)
#ifndef VGPU_TURBO_HAVE_TENSOR
void install_tensor(Kernels&, const Caps&) {}
#endif
#ifndef VGPU_TURBO_HAVE_HALF
void install_half(Kernels&, const Caps&) {}
#endif
#ifndef VGPU_TURBO_HAVE_BF16
void install_bf16(Kernels&, const Caps&) {}
#if __has_include("vgpu/simd/turbo_bf16.hpp")
// The executor's conversion entry points (patches/0005) stay null, which is the exact code, when the bf16 file is not built (a compiler without
// AVX512-BF16 target pragmas).
F2fpPackFn f2fp_pack = nullptr;
F2fNarrowFn f2f_narrow32 = nullptr;
F2fWidenFn f2f_widen16 = nullptr;
#endif
#endif
#ifndef VGPU_TURBO_HAVE_SFU
void install_sfu(Kernels&, const Caps&) {}
#endif

Kernels make_turbo(const Kernels& base, const Caps& caps) {
  Kernels k = base;
  // Below AVX2 + FMA + F16C there is nothing to gain over the exact baseline: keep its table as it is.
  if (!(caps.avx2 && caps.fma && caps.f16c)) return k;
  install_tensor(k, caps);
  install_half(k, caps);
  install_bf16(k, caps);
  install_sfu(k, caps);
  return k;
}

Kernels make_turbo(const Kernels& base) { return make_turbo(base, detect()); }

bool gate_allows(const char* enterprise_mode, const char* debug_opt_out) {
  return enterprise_mode && std::strcmp(enterprise_mode, "turbo") == 0 && !(debug_opt_out && std::strcmp(debug_opt_out, "0") == 0);
}

bool cpu_turbo_enabled() {
  static const bool on = gate_allows(std::getenv("VGPU_ENTERPRISE_MODE"), std::getenv("VGPU_TURBO_CPU"));
  return on;
}

const Kernels& table_for(const Kernels& exact) {
  if (!cpu_turbo_enabled()) return exact;
  // The engine's own check of the host's F16C conversions (simd.cpp makes it on the first call of an F16C entry). Every turbo kernel uses F16C and the
  // turbo table replaces entries that would have made the check, so it is made here first; a host whose F16C disagrees keeps the exact tables.
  static const bool f16c_ok = (static_cast<void>(kernels_for(Level::Avx2)), f16c_state() != F16cState::Disagrees);
  if (!f16c_ok) return exact;
  static std::mutex mu;
  // A list: the references handed out stay valid. Never destroyed: a thread still running kernels while the process exits reads these tables.
  static auto& tables = *new std::list<std::pair<const Kernels*, Kernels>>;
  std::lock_guard<std::mutex> lock(mu);
  for (const auto& t : tables)
    if (t.first == &exact) return t.second;
  tables.emplace_back(&exact, make_turbo(exact));
  return tables.back().second;
}

}  // namespace vgpu::simd::turbo
