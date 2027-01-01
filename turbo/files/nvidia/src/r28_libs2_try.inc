// Round 28 part Q (patch 0073, docs/libs2-r28.md): a library shim's call offered to the card's own library (turbo with a host GPU, VGPU_HOST_GPU_LIBS2=1).
// Included by each shim that offers calls (inside its anonymous namespace's file scope, after its CUDA headers). Each hooked routine makes one R28Try
// before its host path: when the card takes the call the routine returns at once; otherwise the host path runs as before and, when it ends, R28Try tells
// the runtime what it took (the measured rule) or has it compare the two results (VGPU_HOST_GPU_LIBS2_VERIFY=1).
#include <atomic>
#include <chrono>

#include "vgpu/host_gpu_r28_libs2.hpp"
extern "C" int vgpu_turbo_lib2_call_v1(int device, const void* call);
extern "C" void vgpu_turbo_lib2_done_v1(int device, int code, int family, long long rows, double work, double seconds);

namespace {

thread_local int t_r28_depth = 0;   // inside an offered call: what it calls on the host is not offered again
std::atomic<uint32_t> g_r28_never[vgpu::hostgpu::kL2Families];   // devices (a bit per ordinal under 32) for which the runtime said -2 for the family

bool r28_wanted(int family) {
  static const vgpu::hostgpu::Lib2Switches s = vgpu::hostgpu::lib2_switches([](const char* n) -> const char* { return std::getenv(n); });
  static const bool turbo = [] {
    const char* v = std::getenv("VGPU_HOST_GPU");
    return v && std::string(v) == "turbo";
  }();
  return turbo && s.on && s.family[family] && t_r28_depth == 0;
}
double r28_min_work() {
  static const double w = vgpu::hostgpu::lib2_switches([](const char* n) -> const char* { return std::getenv(n); }).min_work;
  return w;
}

struct R28Try {
  int code = -1, dev = 0, family = 0;
  long long rows = 1;
  double work = 0;
  bool entered = false;
  std::chrono::steady_clock::time_point t0;
  R28Try() = default;
  R28Try(const R28Try&) = delete;
  R28Try& operator=(const R28Try&) = delete;
  ~R28Try() {
    if (entered) --t_r28_depth;
    if (code == 0 || code == 2)
      vgpu_turbo_lib2_done_v1(dev, code, family, rows, work, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  // True when the card did the call (the results are in the simulator's memory).
  bool offer(vgpu::hostgpu::Lib2Call& c) {
    if (t_r28_depth > 0 || c.regions.empty() || c.work < r28_min_work()) return false;
    ++t_r28_depth;
    entered = true;
    cudaGetDevice(&dev);
    const uint32_t bit = dev >= 0 && dev < 32 ? 1u << dev : 0u;
    if (g_r28_never[c.family].load(std::memory_order_relaxed) & bit) return false;
    code = vgpu_turbo_lib2_call_v1(dev, &c);
    if (code == -2) {
      g_r28_never[c.family].fetch_or(bit, std::memory_order_relaxed);
      code = -1;
    }
    family = c.family;
    rows = c.rows;
    work = c.work;
    t0 = std::chrono::steady_clock::now();
    return code == 1;
  }
};

}  // namespace
