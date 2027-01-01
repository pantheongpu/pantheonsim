// Round 28 part Q (enterprise turbo, patch 0073, docs/libs2-r28.md): a library shim's call (`call` is a vgpu::hostgpu::Lib2Call) on the host GPU's own cuDNN /
// cuFFT / cuSOLVER / cuSPARSE. A part of runtime_api.cpp. Codes as vgpu_turbo_lib_call_v1: 1 done; 0 the host computes it and then reports its time
// (vgpu_turbo_lib2_done_v1); 2 verify, the host computes it and then has the two compared; -1 the host computes it, nothing to report; -2 never for this
// device and family.
extern "C" __attribute__((visibility("default"))) int vgpu_turbo_lib2_call_v1(int device, const void* call) {
  static const bool wanted = [] {
    const char* v = std::getenv("VGPU_HOST_GPU");
    return v && std::string(v) == "turbo" && vgpu::hostgpu::lib_env_flag(std::getenv("VGPU_HOST_GPU_LIBS2"), false);
  }();
  if (!wanted || !call) return -2;
  State& s = st();
  std::lock_guard<std::recursive_mutex> lock(s.mu);
  try {
    ensure_init(s);
    return s.rt->device(device).lib2_call(*static_cast<const vgpu::hostgpu::Lib2Call*>(call));
  } catch (const std::exception&) {
    return -1;
  }
}
extern "C" __attribute__((visibility("default"))) void vgpu_turbo_lib2_done_v1(int device, int code, int family, long long rows, double work, double seconds) {
  static const bool wanted = [] {
    const char* v = std::getenv("VGPU_HOST_GPU");
    return v && std::string(v) == "turbo" && vgpu::hostgpu::lib_env_flag(std::getenv("VGPU_HOST_GPU_LIBS2"), false);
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
