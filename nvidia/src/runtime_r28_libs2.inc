// Round 36 part B7 (patch 0190, vgpu/host_gpu_r36_plancache.hpp): the shim's descriptors let go of one of the card's configurations. Called from destructors, the
// program's exit included: the box is never destroyed and no other lock is taken; r36_drops hands its content to the runtime at a later call.
static vgpu::hostgpu::r36pc::Drops& r36_drops_box() {
  static auto* const b = new vgpu::hostgpu::r36pc::Drops;
  return *b;
}
extern "C" __attribute__((visibility("default"))) void vgpu_turbo_lib2_engines_drop_v1(int device, long long id) { r36_drops_box().put(device, id); }
static void r36_drops(State& s, int device) {   // (s.mu held, initialized)
  if (!r36_drops_box().ready(device, vgpu::hostgpu::r36pc::kDropBatch)) return;
  vgpu::hostgpu::r36cp::Query q;
  q.dropped = r36_drops_box().take(device);
  s.rt->device(device).lib2_engines(&q, 0);
}
// Round 28 part Q (enterprise turbo, patch 0073, docs/libs2-r28.md): a library shim's call (`call` is a vgpu::hostgpu::Lib2Call) on the host GPU's own cuDNN /
// cuFFT / cuSOLVER / cuSPARSE. A part of runtime_api.cpp. Codes as vgpu_turbo_lib_call_v1: 1 done; 0 the host computes it and then reports its time
// (vgpu_turbo_lib2_done_v1); 2 verify, the host computes it and then has the two compared; -1 the host computes it, nothing to report; -2 never for this
// device and family.
extern "C" __attribute__((visibility("default"))) int vgpu_turbo_lib2_call_v1(int device, const void* call) {
  static const bool wanted = [] {
    const char* v = std::getenv("VGPU_HOST_GPU");
    return v && std::string(v) == "turbo" && vgpu::hostgpu::lib_env_flag(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_LIBS2"), false);
  }();
  if (!wanted || !call) return -2;
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  try {
    ensure_init(s);
    r36_drops(s, device);
    return s.rt->device(device).lib2_call(*static_cast<const vgpu::hostgpu::Lib2Call*>(call));
  } catch (const std::exception&) {
    return -1;
  }
}
// Round 36 part N6 (patch 0178, vgpu/host_gpu_r36_convplan.hpp): the card's engine configurations for a heuristics query (`query` is a vgpu::hostgpu::r36cp::Query:
// 1 filled, 0 the simulator's engines), or, with no query, the plan of configuration `plan` (0 there, over 0 cuDNN's status, -1 none).
extern "C" __attribute__((visibility("default"))) int vgpu_turbo_lib2_engines_v1(int device, void* query, long long plan) {
  auto* q = static_cast<vgpu::hostgpu::r36cp::Query*>(query);
  const int none = q ? 0 : -1;
  if (!vgpu::hostgpu::r36cp::process_on()) return none;
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  try {
    ensure_init(s);
    r36_drops(s, device);
    return s.rt->device(device).lib2_engines(q, plan);
  } catch (const std::exception&) {
    return none;
  }
}
extern "C" __attribute__((visibility("default"))) void vgpu_turbo_lib2_done_v1(int device, int code, int family, long long rows, double work, double seconds) {
  static const bool wanted = [] {
    const char* v = std::getenv("VGPU_HOST_GPU");
    return v && std::string(v) == "turbo" && vgpu::hostgpu::lib_env_flag(vgpu::hostgpu::r28_env("VGPU_HOST_GPU_LIBS2"), false);
  }();
  if (!wanted) return;
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  try {
    ensure_init(s);
    s.rt->device(device).lib2_done(code, family, rows, work, seconds);
  } catch (const std::exception&) {
  }
}
