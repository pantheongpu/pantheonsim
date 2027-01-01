// Round 28 part Q (patch 0073, docs/libs2-r28.md): a library shim's call offered to the card's own library (turbo with a host GPU, VGPU_HOST_GPU_LIBS2=1).
// Included by each shim that offers calls (inside its anonymous namespace's file scope, after its CUDA headers). Each hooked routine makes one R28Try
// before its host path: when the card takes the call the routine returns at once; otherwise the host path runs as before and, when it ends, R28Try tells
// the runtime what it took (the measured rule) or has it compare the two results (VGPU_HOST_GPU_LIBS2_VERIFY=1).
#include <atomic>
#include <chrono>

#include "vgpu/host_gpu_r28_libs2.hpp"
#include "vgpu/host_gpu_r28_torchk.hpp"   // (round 28 part X, patch 0080)
extern "C" int vgpu_turbo_lib2_call_v1(int device, const void* call);
extern "C" int vgpu_turbo_lib2_engines_v1(int device, void* query, long long plan);   // (round 36 part N6, patch 0178)
extern "C" void vgpu_turbo_lib2_engines_drop_v1(int device, long long id);           // (round 36 part B7, patch 0190)
extern "C" void vgpu_turbo_lib2_done_v1(int device, int code, int family, long long rows, double work, double seconds);

namespace {

thread_local int t_r28_depth = 0;   // inside an offered call: what it calls on the host is not offered again
std::atomic<uint32_t> g_r28_never[vgpu::hostgpu::kL2Families];   // devices (a bit per ordinal under 32) for which the runtime said -2 for the family

bool r28_wanted(int family) {
  static const vgpu::hostgpu::Lib2Switches s = vgpu::hostgpu::lib2_switches([](const char* n) -> const char* { return vgpu::hostgpu::r28_env(n); });
  static const bool turbo = [] {
    const char* v = std::getenv("VGPU_HOST_GPU");
    return v && std::string(v) == "turbo";
  }();
  return turbo && s.on && s.family[family] && t_r28_depth == 0;
}
double r28_min_work() {
  static const double w = vgpu::hostgpu::lib2_switches([](const char* n) -> const char* { return vgpu::hostgpu::r28_env(n); }).min_work;
  return w;
}

// Round 28 part X (patch 0080, docs/torchk-r28.md): with VGPU_HOST_GPU_TORCHK=1 a call under min_work is offered too; the runtime takes it only while
// the card holds the program's memory card-first (Runtime::lib2_call), and answers -1 otherwise, as this file did by itself.
bool r28_torchk_offers_small() {
  static const bool on = [] {
    const vgpu::hostgpu::R28TorchkSwitches s = vgpu::hostgpu::r28torchk_switches([](const char* n) -> const char* { return vgpu::hostgpu::r28_env(n); });
    return s.on && s.small;
  }();
  return on;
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
    if (t_r28_depth > 0 || c.regions.empty() || (c.work < r28_min_work() && !c.must && !r28_torchk_offers_small())) return false;
    ++t_r28_depth;
    entered = true;
    cudaGetDevice(&dev);
    if (c.card_cfg) c.card_cfg = (c.card_cfg >> 48) == dev + 1 ? c.card_cfg & ((1ll << 48) - 1) : 0;   // (round 36 part N6: a configuration belongs to one device)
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

#include "vgpu/host_gpu_r36_cardmem.hpp"   // (round 36 part V7, patch 0185)
#include "vgpu/host_gpu_r37_libstay.hpp"   // (round 37 part H, patch 0202)
extern "C" int vgpu_turbo_stream_wait_sim_v1(void* stream);

namespace {
// The wait before an offered call. With VGPU_HOST_GPU_CARDMEM's part `queue` only the simulator's work is waited for, as before cuDNN's calls (patch 0105): a call
// that is queued (r36cm::queue_family) needs no more, any other waits for the card in the runtime, and a host path reads through the gate, which waits.
[[maybe_unused]] inline void r36cm_wait(cudaStream_t s) {
  if (vgpu::hostgpu::r36cm::shim_queues() || vgpu::hostgpu::r37ls::shim_queues()) vgpu_turbo_stream_wait_sim_v1(s);
  else cudaStreamSynchronize(s);
}
}  // namespace
