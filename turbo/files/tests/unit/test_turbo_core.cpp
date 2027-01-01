// CPU turbo's infrastructure (include/vgpu/simd/turbo.hpp, src/simd/lanes_turbo.cpp and the choice in src/simd/simd.cpp): the CPU detection agrees with the
// compiler's, VGPU_TURBO_CPU_LEVEL only lowers, the kernel table is the turbo one exactly under --mode turbo (VGPU_ENTERPRISE_MODE=turbo), and a CPU without AVX2 gets the table it had.
// CMake runs it three times: no variable, VGPU_ENTERPRISE_MODE=simple, and VGPU_ENTERPRISE_MODE=turbo (also with VGPU_TURBO_CPU_LEVEL=avx2).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__linux__) && defined(__x86_64__)
#include <sys/syscall.h>
#endif
#include <unistd.h>

#include "vgpu/exec/tc_ampere.hpp"
#include "vgpu/runtime/memo.hpp"
#include "vgpu/simd/simd.hpp"
#include "vgpu/simd/turbo.hpp"
#include "vtest.hpp"

using namespace vgpu::simd;
using namespace vgpu::simd::turbo;

namespace {
Caps all_caps() {
  Caps c;
  c.fma = c.f16c = c.avx2 = c.avx512f = c.avx512bw = c.avx512vl = c.avx512dq = c.avx512bf16 = c.avx512vnni = c.avx512fp16 = true;
  return c;
}
}  // namespace

VTEST(detection_agrees_with_the_compiler_runtime_check) {
  __builtin_cpu_init();
  const Caps& hw = detect_hardware();
  // The compiler's check also asks the operating system for the register state, so it is the reference for what may run.
  VCHECK_EQ(hw.avx2, static_cast<bool>(__builtin_cpu_supports("avx2")));
  VCHECK_EQ(hw.fma, static_cast<bool>(__builtin_cpu_supports("fma")));
  VCHECK_EQ(hw.f16c, static_cast<bool>(__builtin_cpu_supports("f16c")));
  VCHECK_EQ(hw.avx512f, static_cast<bool>(__builtin_cpu_supports("avx512f")));
  VCHECK_EQ(hw.avx512bw, static_cast<bool>(__builtin_cpu_supports("avx512bw")));
  VCHECK_EQ(hw.avx512vl, static_cast<bool>(__builtin_cpu_supports("avx512vl")));
  VCHECK_EQ(hw.avx512dq, static_cast<bool>(__builtin_cpu_supports("avx512dq")));
  VCHECK_EQ(hw.avx512vnni, static_cast<bool>(__builtin_cpu_supports("avx512vnni")));
  VCHECK_EQ(hw.avx512bf16, static_cast<bool>(__builtin_cpu_supports("avx512bf16")));
  VCHECK_EQ(hw.avx512fp16, static_cast<bool>(__builtin_cpu_supports("avx512fp16")));
}

VTEST(every_bit_implies_what_it_needs) {
  const Caps& hw = detect_hardware();
  if (hw.avx512f || hw.avx512bw || hw.avx512vl || hw.avx512dq) VCHECK(hw.avx2 && hw.fma);
  if (hw.avx512bw || hw.avx512vl || hw.avx512dq || hw.avx512bf16 || hw.avx512vnni || hw.avx512fp16) VCHECK(hw.avx512f);
  if (hw.avx512fp16) VCHECK(hw.avx512bw && hw.avx512vl);
}

VTEST(a_level_only_lowers) {
  const Caps all = all_caps();
  VCHECK(cpu_level_of(all) == CpuLevel::Bf16);
  VCHECK(cpu_level_of(limit(all, CpuLevel::Bf16)) == CpuLevel::Bf16);
  VCHECK(cpu_level_of(limit(all, CpuLevel::Avx512)) == CpuLevel::Avx512);
  VCHECK(cpu_level_of(limit(all, CpuLevel::Avx2)) == CpuLevel::Avx2);
  const Caps hw = detect_hardware();
  for (CpuLevel l : {CpuLevel::Avx2, CpuLevel::Avx512, CpuLevel::Bf16}) {
    const Caps c = limit(hw, l);
    VCHECK(cpu_level_of(c) <= l);
    VCHECK(cpu_level_of(c) <= cpu_level_of(hw));
    if (l >= cpu_level_of(hw)) VCHECK(cpu_level_of(c) == cpu_level_of(hw));
    VCHECK(!c.avx2 || hw.avx2);
    VCHECK(!c.avx512fp16 || hw.avx512fp16);
  }
}

VTEST(the_environment_level_lowers_detect) {
  CpuLevel want;
  const Caps& d = detect();
  const Caps& hw = detect_hardware();
  VCHECK(cpu_level_of(d) <= cpu_level_of(hw));
  if (parse_level(std::getenv("VGPU_TURBO_CPU_LEVEL"), want)) {
    VCHECK(cpu_level_of(d) <= want);
    if (want >= cpu_level_of(hw)) VCHECK(cpu_level_of(d) == cpu_level_of(hw));
  } else {
    VCHECK(cpu_level_of(d) == cpu_level_of(hw));
  }
}

// Turbo must not ask Linux for the AMX tile state: with the permission granted the kernel refuses a later sigaltstack below about 12 KB (ENOMEM;
// measured, docs/turbo-cpu.md), so a customer program with an 8 KB alternate stack would break, and no kernel here uses AMX.
VTEST(detection_does_not_request_the_tile_permission) {
#if defined(__linux__) && defined(__x86_64__)
  (void)detect_hardware();
  (void)detect();
  (void)make_turbo(kernels_for(Level::Avx2), detect_hardware());
  constexpr long kArchGetXcompPerm = 0x1022;
  unsigned long long permitted = 0;
  if (::syscall(SYS_arch_prctl, kArchGetXcompPerm, &permitted) != 0) {
    std::printf("  [ SKIP ] this kernel has no ARCH_GET_XCOMP_PERM (before Linux 5.16): there is no tile permission to hold\n");
    return;
  }
  VCHECK_EQ((permitted >> 18) & 1, 0ull);   // XFEATURE_XTILEDATA
  // On a CPU without AMX the kernel would have refused the request anyway: say so, so that a pass there is not read as coverage.
  if (!__builtin_cpu_supports("amx-tile")) std::printf("  [ INFO ] skipped: no AMX on this CPU, so this pass proves nothing; the check is real on an AMX host\n");
  CpuLevel l;
  VCHECK(!parse_level("amx", l));           // no such level: VGPU_TURBO_CPU_LEVEL=amx changes nothing
#else
  std::printf("  [ SKIP ] not Linux on x86-64\n");
#endif
}

VTEST(only_the_enterprise_turbo_mode_turns_it_on) {
  VCHECK(gate_allows("turbo", nullptr));
  VCHECK(!gate_allows(nullptr, nullptr));
  VCHECK(!gate_allows("simple", nullptr));
  VCHECK(!gate_allows("simple", "1"));      // no other variable turns it on
  VCHECK(!gate_allows("turbo", "0"));       // the debug opt-out
  VCHECK(gate_allows("turbo", "1"));
}

VTEST(a_cpu_below_avx2_keeps_its_table) {
  const Kernels& base = kernels_for(Level::Base);
  const Kernels t = make_turbo(base, Caps{});
  VCHECK(std::memcmp(&t, &base, sizeof t) == 0);
}

VTEST(the_table_in_use_is_turbo_exactly_when_asked) {
  if (level() != Level::Avx2) return;   // turbo is built on the AVX2 tables
  // The F16C entries check the CPU on their first call and then publish the final table: make that call, then compare.
  const uint16_t h = 0x3C00;
  float f = 0;
  kernels().f16_to_f32(&h, &f, 1);
  VCHECK(f == 1.0f);
  const Kernels& in_use = kernels();
  const Kernels& exact = kernels_for(in_use.level);
  const char* mode = std::getenv("VGPU_ENTERPRISE_MODE");
  const char* off = std::getenv("VGPU_TURBO_CPU");
  const bool want = mode && std::strcmp(mode, "turbo") == 0 && !(off && std::strcmp(off, "0") == 0);
  VCHECK_EQ(cpu_turbo_enabled(), want);
  if (want) VCHECK(&in_use != &exact);
  else VCHECK(&in_use == &exact);
  VCHECK(in_use.level == exact.level);
}

// docs/modes.md, "Setting one yourself wins": a VGPU_TC_EXACT the user set to keep the card's tensor-core model keeps it under turbo too. No turbo
// kind bit, the device's sum model, and tile kernels that give the exact table's bits. Unset or 0 is turbo's own sum.
VTEST(a_users_tc_exact_keeps_the_cards_tensor_model) {
  using namespace vgpu::exec::tc86;
  if (level() != Level::Avx2) return;
  const uint16_t h = 0x3C00;
  float f = 0;
  kernels().f16_to_f32(&h, &f, 1);   // (the final table, as above)
  const Kernels& in_use = kernels();
  const Kernels& exact = kernels_for(in_use.level);
  const bool on = cpu_turbo_enabled();
  vgpu::DeviceProfile p;
  p.numerics.tensor_sum = vgpu::TensorSum::Hopper;
  refresh_exact(nullptr);
  VCHECK_EQ(kernel_kind_bits(p), on ? kKindTurbo : kKindHopper);
  VCHECK(sum_model(p) == (on ? SumModel::Sequential : SumModel::Hopper));
  refresh_exact("0");
  VCHECK_EQ(kernel_kind_bits(p), on ? kKindTurbo : 0u);
  VCHECK(sum_model(p) == SumModel::Sequential);
  // General f32 data: a product is not exact in f32, so a fused sum and the exact table's mul then add differ in some element.
  constexpr unsigned M = 8, N = 32, K = 16;
  std::vector<float> A(M * K), B(K * N), C(M * N), want(M * N), got(M * N);
  uint32_t s = 12345;
  const auto fill = [&](std::vector<float>& m) {
    for (float& x : m) {
      s = s * 1664525u + 1013904223u;
      x = static_cast<float>(static_cast<int32_t>(s >> 8) - (1 << 23)) / 8388608.0f;
    }
  };
  fill(A);
  fill(B);
  fill(C);
  for (const char* keep : {"1", "force", "published"}) {
    refresh_exact(keep);
    VCHECK_EQ(kernel_kind_bits(p), kKindHopper);
    VCHECK(sum_model(p) == SumModel::Hopper);
    for (int canon = 0; canon < 2; ++canon) {
      (canon ? exact.tile_f32c : exact.tile_f32)(M, N, K, A.data(), B.data(), C.data(), N, want.data(), N);
      (canon ? in_use.tile_f32c : in_use.tile_f32)(M, N, K, A.data(), B.data(), C.data(), N, got.data(), N);
      VCHECK(std::memcmp(want.data(), got.data(), want.size() * sizeof(float)) == 0);
    }
  }
  refresh_exact(nullptr);
}

// The result cache (patches/0015): its key reads the environment at every launch, the turbo table is chosen once. A process that started in turbo and
// then changed VGPU_ENTERPRISE_MODE still computes with the turbo kernels, so what it stores must not be under the key of a simple run. The key of a
// real simple run comes from this executable started again with the changed environment (`--env-key`, below).
namespace {
std::string key_text(const vgpu::memo::Hash128& h) {
  char b[40];
  std::snprintf(b, sizeof b, "%016llx%016llx", static_cast<unsigned long long>(h.a), static_cast<unsigned long long>(h.b));
  return b;
}
// What a fresh process with this process's environment as it is now has for a key.
std::string fresh_process_key() {
  char exe[4096];
  const ssize_t n = ::readlink("/proc/self/exe", exe, sizeof exe - 1);
  if (n <= 0) return "";
  exe[n] = 0;
  std::string out;
  if (std::FILE* f = ::popen((std::string("'") + exe + "' --env-key").c_str(), "r")) {
    char line[80];
    if (std::fgets(line, sizeof line, f)) out = line;
    ::pclose(f);
  }
  while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
  return out;
}
}  // namespace

VTEST(the_cache_key_of_a_turbo_process_is_never_a_simple_one) {
  using vgpu::memo::DeviceMemo;
  const char* mode = std::getenv("VGPU_ENTERPRISE_MODE");
  const std::string saved = mode ? mode : "";
  const std::string here = key_text(DeviceMemo::env_key());
  VCHECK_EQ(fresh_process_key(), here);   // the same environment and the same decision at start: the same key (the comparison below means something)
  // The process changes its mind: whatever it latched at start, the environment now says simple.
  setenv("VGPU_ENTERPRISE_MODE", "simple", 1);
  const std::string changed = key_text(DeviceMemo::env_key()), simple = fresh_process_key();
  if (mode) setenv("VGPU_ENTERPRISE_MODE", saved.c_str(), 1);
  else unsetenv("VGPU_ENTERPRISE_MODE");
  VCHECK(simple.size() == 32);
  if (cpu_turbo_enabled()) VCHECK(changed != simple);   // turbo kernels are in use here: not a simple run's key
  else VCHECK_EQ(changed, simple);                      // no turbo: the key is the environment's alone, as in the public engine
}

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--env-key") == 0) {
    std::puts(key_text(vgpu::memo::DeviceMemo::env_key()).c_str());
    return 0;
  }
  return ::vtest::run_all(argc, argv);
}
